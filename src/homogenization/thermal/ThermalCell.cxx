// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file ThermalCell.cxx
 * \brief The M4 steady scalar cell solver: the implementation.
 * \author Tommaso Barani
 */
#include "alouette/homogenization/thermal/ThermalCell.h"

#include "alouette/core/CellSupport.h"
#include "alouette/core/Collective.h"
#include "../CellFft.h"
#include "../../core/ExecSpace.h"
#include "../../core/FieldAccess.h"
#include "../../core/FieldOps.h"
#include "../../core/MpiComm.h"

#include <mpi.h>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {
namespace homogenization {
namespace thermal {

namespace {

/// \cond INTERNAL
#ifdef ALOUETTE_HAVE_GPU
#define ALOUETTE_THERMAL_INLINE KOKKOS_INLINE_FUNCTION
#define ALOUETTE_MATH(fn) Kokkos::fn
#else
#define ALOUETTE_THERMAL_INLINE inline
#define ALOUETTE_MATH(fn) std::fn
#endif
/// \endcond

ALOUETTE_THERMAL_INLINE bool spd_2x2(double xx, double yy, double xy) {
  return ALOUETTE_MATH(isfinite)(xx) && ALOUETTE_MATH(isfinite)(yy) &&
         ALOUETTE_MATH(isfinite)(xy) && xx > 0.0 && (xx * yy - xy * xy) > 0.0;
}

ALOUETTE_THERMAL_INLINE bool spd_3x3(double xx, double yy, double zz, double xy,
                                     double xz, double yz) {
  if (!ALOUETTE_MATH(isfinite)(xx) || !ALOUETTE_MATH(isfinite)(yy) ||
      !ALOUETTE_MATH(isfinite)(zz) || !ALOUETTE_MATH(isfinite)(xy) ||
      !ALOUETTE_MATH(isfinite)(xz) || !ALOUETTE_MATH(isfinite)(yz)) {
    return false;
  }
  const double m1 = xx;
  const double m2 = xx * yy - xy * xy;
  const double det3 = xx * (yy * zz - yz * yz) -
                      xy * (xy * zz - yz * xz) +
                      xz * (xy * yz - yy * xz);
  return m1 > 0.0 && m2 > 0.0 && det3 > 0.0;
}

ALOUETTE_THERMAL_INLINE void eigs_2x2(double xx, double yy, double xy,
                                      double& emin, double& emax) {
  const double tr2 = 0.5 * (xx + yy);
  const double diff = 0.5 * (xx - yy);
  const double rad = ALOUETTE_MATH(sqrt)(diff * diff + xy * xy);
  emin = tr2 - rad;
  emax = tr2 + rad;
}

ALOUETTE_THERMAL_INLINE void eigs_3x3(double a00, double a11, double a22,
                                      double a01, double a02, double a12,
                                      double& emin, double& emax) {
  const double p1 = a01 * a01 + a02 * a02 + a12 * a12;
  if (p1 == 0.0) {
    double lo = (a00 < a11) ? a00 : a11;
    if (a22 < lo) lo = a22;
    double hi = (a00 > a11) ? a00 : a11;
    if (a22 > hi) hi = a22;
    emin = lo;
    emax = hi;
    return;
  }
  const double q = (a00 + a11 + a22) / 3.0;
  const double b00 = a00 - q;
  const double b11 = a11 - q;
  const double b22 = a22 - q;
  const double p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * p1;
  const double p = ALOUETTE_MATH(sqrt)(p2 / 6.0);
  if (!(p > 0.0)) {
    emin = q;
    emax = q;
    return;
  }
  const double invp = 1.0 / p;
  const double c00 = b00 * invp;
  const double c11 = b11 * invp;
  const double c22 = b22 * invp;
  const double c01 = a01 * invp;
  const double c02 = a02 * invp;
  const double c12 = a12 * invp;
  const double detB = c00 * (c11 * c22 - c12 * c12) -
                      c01 * (c01 * c22 - c12 * c02) +
                      c02 * (c01 * c12 - c11 * c02);
  double r = 0.5 * detB;
  if (r < -1.0) r = -1.0;
  else if (r > 1.0) r = 1.0;
  const double phi = ALOUETTE_MATH(acos)(r) / 3.0;
  constexpr double kPi = 3.14159265358979323846;
  const double e1 = q + 2.0 * p * ALOUETTE_MATH(cos)(phi);
  const double e3 = q + 2.0 * p * ALOUETTE_MATH(cos)(phi + (2.0 * kPi / 3.0));
  const double e2 = 3.0 * q - e1 - e3;
  double lo = (e1 < e2) ? e1 : e2;
  if (e3 < lo) lo = e3;
  double hi = (e1 > e2) ? e1 : e2;
  if (e3 > hi) hi = e3;
  emin = lo;
  emax = hi;
}

#undef ALOUETTE_MATH
#undef ALOUETTE_THERMAL_INLINE

#ifdef ALOUETTE_HAVE_GPU
using detail::DeviceExec;
using detail::FieldAccess;
using detail::FieldOps;
using Range = detail::RangePolicy<DeviceExec>;
using Real = detail::RealView<DeviceExec>;

struct PackFirstFace {
  Real src, dst;
  std::size_t stride;
  int extent;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t q) const {
    dst(q) = src((q / stride) * stride * extent + q % stride);
  }
};

struct ThermalPolarization {
  Real conductivity, gradient, dst;
  double reference;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
    dst(i) = (conductivity(i) - reference) * gradient(i);
  }
};

struct CurrentSum {
  Real l, e;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, double& s) const { s += l(i) * e(i); }
};

struct AnisotropicPolarization {
  Kokkos::Array<Real::const_type, 6> k;
  Kokkos::Array<Real::const_type, 3> eps;
  Kokkos::Array<Real, 3> p;
  int d;
  double lambda0;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
    if (d == 2) {
      const double e0 = eps[0](i), e1 = eps[1](i);
      const double kxx = k[0](i), kyy = k[1](i), kxy = k[2](i);
      p[0](i) = (kxx - lambda0) * e0 + kxy * e1;
      p[1](i) = kxy * e0 + (kyy - lambda0) * e1;
    } else {
      const double e0 = eps[0](i), e1 = eps[1](i), e2 = eps[2](i);
      const double kxx = k[0](i), kyy = k[1](i), kzz = k[2](i);
      const double kxy = k[3](i), kxz = k[4](i), kyz = k[5](i);
      p[0](i) = (kxx - lambda0) * e0 + kxy * e1 + kxz * e2;
      p[1](i) = kxy * e0 + (kyy - lambda0) * e1 + kyz * e2;
      p[2](i) = kxz * e0 + kyz * e1 + (kzz - lambda0) * e2;
    }
  }
};

struct AnisotropicCurrentSum {
  using value_type = double[];
  int value_count = 3;
  Kokkos::Array<Real::const_type, 6> k;
  Kokkos::Array<Real::const_type, 3> eps;
  int d;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, double* out) const {
    if (d == 2) {
      const double e0 = eps[0](i), e1 = eps[1](i);
      out[0] += k[0](i) * e0 + k[2](i) * e1;
      out[1] += k[2](i) * e0 + k[1](i) * e1;
    } else {
      const double e0 = eps[0](i), e1 = eps[1](i), e2 = eps[2](i);
      out[0] += k[0](i) * e0 + k[3](i) * e1 + k[4](i) * e2;
      out[1] += k[3](i) * e0 + k[1](i) * e1 + k[5](i) * e2;
      out[2] += k[4](i) * e0 + k[5](i) * e1 + k[2](i) * e2;
    }
  }
};

KOKKOS_INLINE_FUNCTION void aniso_voxel_eigs(
    const Kokkos::Array<Real::const_type, 6>& k, std::size_t n_in, int d,
    std::size_t i, double& emin, double& emax) {
  if (d == 2) {
    const double kxy = (n_in == 3) ? k[2](i) : k[3](i);
    eigs_2x2(k[0](i), k[1](i), kxy, emin, emax);
  } else {
    eigs_3x3(k[0](i), k[1](i), k[2](i), k[3](i), k[4](i), k[5](i), emin, emax);
  }
}

struct AnisotropicSpdCheck {
  Kokkos::Array<Real::const_type, 6> k;
  std::size_t n_in;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, std::size_t& bad) const {
    const bool ok = (n_in == 3)
        ? spd_2x2(k[0](i), k[1](i), k[2](i))
        : spd_3x3(k[0](i), k[1](i), k[2](i), k[3](i), k[4](i), k[5](i));
    if (!ok) ++bad;
  }
};

struct AnisotropicEigMin {
  Kokkos::Array<Real::const_type, 6> k;
  std::size_t n_in;
  int d;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, double& lo) const {
    double emin = 0.0, emax = 0.0;
    aniso_voxel_eigs(k, n_in, d, i, emin, emax);
    if (emin < lo) lo = emin;
  }
};

struct AnisotropicEigMax {
  Kokkos::Array<Real::const_type, 6> k;
  std::size_t n_in;
  int d;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, double& hi) const {
    double emin = 0.0, emax = 0.0;
    aniso_voxel_eigs(k, n_in, d, i, emin, emax);
    if (emax > hi) hi = emax;
  }
};
#endif

/// The AA(m) history depth (D7: five residual pairs is the design default).
constexpr int kAndersonM = 5;

/// A01 (the 2026-11-09 audit): the monitor is evaluated BEFORE the projection
/// (`apply_operator_with_E_mode()`), so the iterate at `it == 0` is the
/// CALLER's seed. A seed can be divergence-free yet carry a wrong mean or a
/// curl-incompatible mode: `eta <= eta_tol` alone is then not sufficient.
/// The convergence exit is therefore permitted only from the first PROJECTED
/// iterate. A genuinely converged seed costs one extra iteration; the
/// converged answer is unchanged.
constexpr int kFirstProjectedIteration = 1;

/// MPI tag of the "first slice of my slab" ring shift (see exchange_halo).
constexpr int kTagFirstSlice = 102;

/**
 * \brief The first voxel of the local slab that is not positive and finite,
 *        as a refusal message, or `""` when every voxel is physical.
 *
 * A05 (the 2026-11-09 audit): `global_minmax` cannot make this check. Every
 * comparison against NaN is false, so a NaN voxel is silently excluded from
 * the extents, and a mostly-negative field can still produce a positive
 * midpoint. An explicit `lambda_ref` bypasses the midpoint test entirely.
 * The scan is the `IsotropicLaw::check_positive_finite` standard, applied to
 * the scalar cell.
 *
 * \param voxels The per-voxel conductivity (this rank's local slab).
 * \return The refusal message naming the first bad voxel, or `""`.
 */
std::string first_non_physical_voxel(const Field<double>& voxels) {
  for (int k = 0; k < voxels.extent(2); ++k) {
    for (int j = 0; j < voxels.extent(1); ++j) {
      for (int i = 0; i < voxels.extent(0); ++i) {
        const double value = voxels.host(i, j, k);
        // `!(value > 0.0)` catches NaN (every comparison is false), zero and
        // negative values in one expression; `!isfinite` catches +inf, which
        // is > 0.
        if (!(value > 0.0) || !std::isfinite(value)) {
          return "ThermalCell: lambda_voxels(" + std::to_string(i) + ", " +
                 std::to_string(j) + ", " + std::to_string(k) + ") = " +
                 std::to_string(value) +
                 " is not positive and finite (a non-physical conductivity "
                 "is a loud refusal, not a NaN that propagates into lambda*)";
        }
      }
    }
  }
  return "";
}

/**
 * \brief The conductance of one bond: the face rule applied to the two voxels
 *        the bond joins.
 *
 * The harmonic mean is the rule the 1D network computation forces (design note
 * section 3(b)): for a voxel-aligned laminate the series composition is then
 * reproduced exactly. The arithmetic mean is the documented negative control
 * (`m4.laminate_teeth`) and is deliberately kept reachable behind the switch.
 *
 * \param left  Conductivity of the voxel the face belongs to.
 * \param right Conductivity of the neighbouring voxel across the face.
 * \param rule  Which face rule to apply.
 * \return The bond conductance.
 */
#ifdef ALOUETTE_HAVE_GPU
KOKKOS_INLINE_FUNCTION
#endif
double face_conductance(double left, double right, FaceRule rule) {
  if (rule == FaceRule::ArithmeticMean) {
    return 0.5 * (left + right);
  }
  const double sum = left + right;
  if (sum == 0.0) {
    return 0.0;  // the harmonic mean of two zero-conductance voxels
  }
  return 2.0 * left * right / sum;
}

#ifdef ALOUETTE_HAVE_GPU
struct FaceConductance {
  Real src, ghost, dst;
  std::size_t stride;
  int extent;
  bool split;
  FaceRule rule;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
    const std::size_t axis_index = (i / stride) % extent;
    double next;
    if (axis_index + 1 < static_cast<std::size_t>(extent))
      next = src(i + stride);
    else if (split)
      next = ghost((i / (stride * extent)) * stride + i % stride);
    else
      next = src(i - axis_index * stride);
    dst(i) = face_conductance(src(i), next, rule);
  }
};
#endif

void local_host_current_sums(const std::vector<Field<double>>& lambda_face,
                             const std::vector<Field<double>>& eps, int d,
                             double* out) {
  for (int a = 0; a < d; ++a) {
    const std::size_t au = static_cast<std::size_t>(a);
    const Field<double>& lf = lambda_face[au];
    const Field<double>& ep = eps[au];
    const int nx = lf.extent(0);
    const int ny = lf.extent(1);
    const int nz = lf.extent(2);
    double sum = 0.0;
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          sum += lf.host(i, j, k) * ep.host(i, j, k);
        }
      }
    }
    out[a] = sum;
  }
}

/**
 * \brief Pack the depth-1 slice of `src` at coordinate `fixed` along `axis`
 *        into a flat buffer.
 *
 * The traversal order (k, j, i with the axis coordinate fixed) is the order
 * the receiving rank unpacks with, so the two sides agree because the extents
 * along the axes other than the split axis are identical on every rank (a
 * single-axis decomposition never splits them).
 *
 * \param src   The slab to slice (the construction-time voxel seed).
 * \param axis  The axis the slice is normal to.
 * \param fixed The local coordinate along `axis` the slice is taken at.
 * \param flat  OUT: the flat slice, `src.size() / extent(axis)` elements.
 */
void pack_slice(const Field<double>& src, int axis, int fixed,
                std::vector<double>& flat) {
  std::size_t out = 0;
  const int nx = src.extent(0);
  const int ny = src.extent(1);
  const int nz = src.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const int coord = (axis == 0) ? i : ((axis == 1) ? j : k);
        if (coord == fixed) {
          flat[out++] = src.host(i, j, k);
        }
      }
    }
  }
}

/**
 * \brief Unpack a flat slice into a ghost field (depth 1 along its axis).
 *
 * The traversal order matches `pack_slice`.
 *
 * \param flat  The flat slice (the received neighbour slice).
 * \param ghost OUT: the ghost field, overwritten in its own traversal order.
 */
void unpack_ghost(const std::vector<double>& flat, Field<double>& ghost) {
  std::size_t in = 0;
  const int nx = ghost.extent(0);
  const int ny = ghost.extent(1);
  const int nz = ghost.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        ghost.host(i, j, k) = flat[in++];
      }
    }
  }
}

void local_host_aniso_current_sums(const std::vector<Field<double>>& kappa,
                                   const std::vector<Field<double>>& eps, int d,
                                   double* out) {
  const int nx = eps[0].extent(0);
  const int ny = eps[0].extent(1);
  const int nz = eps[0].extent(2);
  for (int a = 0; a < d; ++a) out[a] = 0.0;
  if (d == 2) {
    const Field<double>& kxx = kappa[0];
    const Field<double>& kyy = kappa[1];
    const Field<double>& kxy = kappa[2];
    const Field<double>& e0 = eps[0];
    const Field<double>& e1 = eps[1];
    double s0 = 0.0, s1 = 0.0;
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double g0 = e0.host(i, j, k);
          const double g1 = e1.host(i, j, k);
          s0 += kxx.host(i, j, k) * g0 + kxy.host(i, j, k) * g1;
          s1 += kxy.host(i, j, k) * g0 + kyy.host(i, j, k) * g1;
        }
      }
    }
    out[0] = s0;
    out[1] = s1;
  } else {
    const Field<double>& kxx = kappa[0];
    const Field<double>& kyy = kappa[1];
    const Field<double>& kzz = kappa[2];
    const Field<double>& kxy = kappa[3];
    const Field<double>& kxz = kappa[4];
    const Field<double>& kyz = kappa[5];
    const Field<double>& e0 = eps[0];
    const Field<double>& e1 = eps[1];
    const Field<double>& e2 = eps[2];
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double g0 = e0.host(i, j, k);
          const double g1 = e1.host(i, j, k);
          const double g2 = e2.host(i, j, k);
          s0 += kxx.host(i, j, k) * g0 + kxy.host(i, j, k) * g1 +
                kxz.host(i, j, k) * g2;
          s1 += kxy.host(i, j, k) * g0 + kyy.host(i, j, k) * g1 +
                kyz.host(i, j, k) * g2;
          s2 += kxz.host(i, j, k) * g0 + kyz.host(i, j, k) * g1 +
                kzz.host(i, j, k) * g2;
        }
      }
    }
    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
  }
}

/**
 * \brief Verify that all ranks agree on whether lambda_ref is NaN (auto) or explicit.
 *
 * \param lambda_ref Caller-supplied reference conductivity (NaN for midpoint auto).
 * \param comm       MPI communicator shared across ranks.
 * \throws std::invalid_argument If some ranks pass NaN and others pass an explicit value.
 */
void check_lambda_ref_auto_agreement(double lambda_ref, MPI_Comm comm) {
  const int local_auto = std::isnan(lambda_ref) ? 1 : 0;
  int min_auto = local_auto;
  int max_auto = local_auto;
  MPI_Allreduce(&local_auto, &min_auto, 1, MPI_INT, MPI_MIN, comm);
  MPI_Allreduce(&local_auto, &max_auto, 1, MPI_INT, MPI_MAX, comm);
  if (min_auto != max_auto) {
    throw std::invalid_argument(
        "ThermalCell: lambda_ref must either be NaN on every rank or an "
        "explicit value on every rank");
  }
}

/**
 * \brief Collectively validate an explicit reference conductivity and rank agreement.
 *
 * \param lambda_ref Explicit (non-NaN) reference conductivity on this rank.
 * \param mpi_comm   Opaque communicator pointer for collective_failure.
 * \param comm       MPI communicator for MPI_Bcast.
 * \return Validated, rank-identical reference conductivity.
 * \throws std::invalid_argument If non-positive, non-finite, or mismatched across ranks.
 */
double validate_explicit_lambda_ref(double lambda_ref, void* mpi_comm,
                                    MPI_Comm comm) {
  const std::string refusal = core::collective_failure(
      lambda_ref > 0.0 && std::isfinite(lambda_ref),
      "ThermalCell: lambda_ref must be positive and finite", mpi_comm);
  if (!refusal.empty()) {
    throw std::invalid_argument(refusal);
  }
  double root_ref = lambda_ref;
  MPI_Bcast(&root_ref, 1, MPI_DOUBLE, 0, comm);
  const std::string mismatch = core::collective_failure(
      lambda_ref == root_ref,
      "ThermalCell: lambda_ref must match on all ranks", mpi_comm);
  if (!mismatch.empty()) {
    throw std::invalid_argument(mismatch);
  }
  return lambda_ref;
}

}  // namespace

/**
 * \brief Construct the cell solver: backend first, then the operator, the
 *        faces and the buffers.
 *
 * Parameter documentation lives on the declaration in ThermalCell.h: repeating
 * it here would create a second parameter section for the same argument, which
 * Doxygen reports as a warning. The construction order is load-bearing: the
 * backend is built first because its inbox is the only authority on the local
 * slab, and lambda0 is resolved before the Green operator, which consumes it.
 *
 * \throws std::invalid_argument On a null communicator, non-positive extents,
 *         a lambda_voxels slab mismatch, or a non-positive/-finite reference
 *         (explicit or midpoint).
 */
ThermalCell::ThermalCell(const SpectralGrid& grid, void* mpi_comm,
                         const Field<double>& lambda_voxels,
                         GreenOperatorKind kind, FaceRule face_rule,
                         double lambda_ref, bool use_anderson,
                         FftKind fft_kind, ExecutionKind execution, CudaTransport transport)
    : mpi_comm_(mpi_comm),
      d_((grid.Nz > 1) ? 3 : 2),
      kind_(kind),
      face_rule_(face_rule),
      lambda0_(0.0),
      E_{0.0, 0.0, 0.0},
      nx_(0),
      ny_(0),
      nz_(0),
      sx_(0),
      sy_(0),
      sz_(0),
      Nx_(grid.Nx),
      Ny_(grid.Ny),
      Nz_(grid.Nz),
      n_ranks_(1),
      my_rank_(0),
      is_anisotropic_(false) {
  if (mpi_comm_ == nullptr) {
    throw std::invalid_argument("ThermalCell: mpi_comm must not be null");
  }
  if (Nx_ <= 0 || Ny_ <= 0 || Nz_ <= 0) {
    throw std::invalid_argument("ThermalCell: grid extents must be positive");
  }
  MPI_Comm comm = core::to_mpi_comm(mpi_comm_);
  MPI_Comm_rank(comm, &my_rank_);
  MPI_Comm_size(comm, &n_ranks_);

  // The backend owns the pencil decomposition; its inbox is the only authority
  // on how much REAL data this rank holds, its outbox on how much SPECTRAL
  // data (docs/DESIGN_R2C.md A1/A2: under an r2c transform the spectral box
  // is halved along x, and its low corner still equals the inbox one because
  // x is never split). Build it first: every extent below is its box.
  fft_ = std::make_unique<detail::CellFft>(fft_kind, std::array{Nx_, Ny_, Nz_},
                                           mpi_comm_, execution, transport);
  const auto low = fft_->origin();
  const auto s_low = fft_->spectral_origin();
  const auto real = fft_->real_shape();
  const auto spectral = fft_->spectral_shape();
  const auto residency = fft_->residency();
  nx_ = real[0]; ny_ = real[1]; nz_ = real[2];
  sx_ = spectral[0]; sy_ = spectral[1]; sz_ = spectral[2];

  // The conductivity must be exactly this rank's slab: a field built on the
  // global grid would be silently misindexed at np > 1. The check reads THIS
  // rank's extents, so a refusal is coordinated BEFORE the first reduction
  // below (global_minmax): pre-fix, one rank threw while its peers walked
  // into the reduction (the 2026-11-09 audit, A03).
  core::collective_guard(mpi_comm_, "ThermalCell", [&] {
    if (lambda_voxels.extent(0) != nx_ || lambda_voxels.extent(1) != ny_ ||
        lambda_voxels.extent(2) != nz_) {
      throw std::invalid_argument(
          "lambda_voxels has local shape (" +
          std::to_string(lambda_voxels.extent(0)) + ", " +
          std::to_string(lambda_voxels.extent(1)) + ", " +
          std::to_string(lambda_voxels.extent(2)) +
          ") but this rank's backend slab is (" + std::to_string(nx_) + ", " +
          std::to_string(ny_) + ", " + std::to_string(nz_) + ")");
    }
    if (residency == FieldResidency::Host) (void)lambda_voxels.data();
#ifdef ALOUETTE_HAVE_GPU
    else if (lambda_voxels.residency() == FieldResidency::Cuda) FieldAccess::check<DeviceExec>(lambda_voxels);
    else (void)lambda_voxels.data();
#endif
  });

  // A05 (the 2026-11-09 audit): refuse a non-physical conductivity voxel
  // BEFORE the first reduction (global_minmax). The scan reads THIS rank's
  // data, so the verdict is reduced through core::collective_failure and
  // every rank throws the SAME std::invalid_argument. It runs
  // unconditionally: an explicit positive lambda_ref does not make a
  // negative, zero or NaN voxel physical.
  std::string local_bad_lambda;
  std::array<double, 2> mm{std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()};
#ifdef ALOUETTE_HAVE_GPU
  if (lambda_voxels.residency() == FieldResidency::Cuda) {
    mm = FieldOps::positive_extrema(lambda_voxels);
    if (!(mm[0] > 0.0)) local_bad_lambda = "ThermalCell: non-physical CUDA conductivity voxel";
  } else
#endif
  {
    local_bad_lambda = first_non_physical_voxel(lambda_voxels);
    if (local_bad_lambda.empty()) {
      const double* data = lambda_voxels.host_data();
      const std::size_t n_voxels = lambda_voxels.size();
      for (std::size_t c = 0; c < n_voxels; ++c) {
        const double v = data[c];
        if (v < mm[0]) mm[0] = v;
        if (v > mm[1]) mm[1] = v;
      }
    }
  }
  const std::string lambda_refusal = core::collective_failure(
      local_bad_lambda.empty(), local_bad_lambda, mpi_comm_);
  if (!lambda_refusal.empty()) {
    throw std::invalid_argument(lambda_refusal);
  }

  // The operator's own grid: the GLOBAL extents (physical wave numbers) plus
  // this rank's global-mode offsets. The Green operator reads global modes at
  // local indices (the M2 offset rule), so a local-index-only symbol would
  // collapse the operator at np = Ny. The offsets are the OUTBOX's low corner
  // (docs/DESIGN_R2C.md A1/A3): x is never split, so ox0 is 0 either way, and
  // the y/z offsets are the same as the inbox's.
  const SpectralGrid g(Nx_, Ny_, Nz_, grid.Lx, grid.Ly, grid.Lz, s_low[0],
                       s_low[1], s_low[2]);

  // lambda0: the midpoint of the field's extremes (D4, Willot eq. 12) unless
  // the caller pinned one. Both extents are GLOBAL reductions so every rank
  // executes the exact same packed MPI_Allreduce regardless of residency.
  double packed[2] = {mm[0], -mm[1]};
  MPI_Allreduce(MPI_IN_PLACE, packed, 2, MPI_DOUBLE, MPI_MIN, comm);
  mm[0] = packed[0];
  mm[1] = -packed[1];
  check_lambda_ref_auto_agreement(lambda_ref, comm);
  if (std::isnan(lambda_ref)) {
    lambda0_ = 0.5 * (mm[0] + mm[1]);
    if (!(lambda0_ > 0.0) || !std::isfinite(lambda0_)) {
      throw std::invalid_argument(
          "ThermalCell: the midpoint of the field's extremes is not positive "
          "and finite; pass an explicit lambda_ref");
    }
  } else {
    lambda0_ = validate_explicit_lambda_ref(lambda_ref, mpi_comm_, comm);
  }

  green_op_ = std::make_unique<GreenOperator>(sx_, sy_, sz_, g, d_, kind_,
                                               lambda0_, fft_->half_axis(), residency);

  // Multi-axis split detection and periodic neighbor discovery via MPI_Allgather
  // of every rank's real inbox (ox, oy, oz, nx, ny, nz).
  const int global_ext[3] = {Nx_, Ny_, Nz_};
  const int my_box[6] = {low[0], low[1], low[2], nx_, ny_, nz_};
  std::vector<int> all_boxes(static_cast<std::size_t>(n_ranks_) * 6);
  MPI_Allgather(my_box, 6, MPI_INT, all_boxes.data(), 6, MPI_INT, comm);
  for (int a = 0; a < d_; ++a) {
    axis_is_split_[static_cast<std::size_t>(a)] = (real[a] < global_ext[a]);
    if (!axis_is_split_[static_cast<std::size_t>(a)]) {
      neighbor_plus_[static_cast<std::size_t>(a)] = my_rank_;
      neighbor_minus_[static_cast<std::size_t>(a)] = my_rank_;
      continue;
    }
    const int b = (a + 1) % 3;
    const int c = (a + 2) % 3;
    const int target_plus = (low[a] + real[a]) % global_ext[a];
    for (int q = 0; q < n_ranks_; ++q) {
      const int* qb = &all_boxes[static_cast<std::size_t>(q) * 6];
      if (qb[b] == low[b] && qb[3 + b] == real[b] &&
          qb[c] == low[c] && qb[3 + c] == real[c]) {
        if (qb[a] == target_plus) {
          neighbor_plus_[static_cast<std::size_t>(a)] = q;
        }
        if ((qb[a] + qb[3 + a]) % global_ext[a] == low[a]) {
          neighbor_minus_[static_cast<std::size_t>(a)] = q;
        }
      }
    }
    if (neighbor_plus_[static_cast<std::size_t>(a)] < 0 ||
        neighbor_minus_[static_cast<std::size_t>(a)] < 0) {
      throw std::runtime_error(
          "ThermalCell: could not locate periodic neighbor rank along split axis " +
          std::to_string(a));
    }
  }

  // Every REAL buffer is the LOCAL slab, never the global grid; every
  // SPECTRAL buffer is the backend's OUTBOX (the same box for c2c, halved
  // along x for r2c -- docs/DESIGN_R2C.md A2/A3).
  lambda_face_.reserve(d_);
  P_.reserve(d_);
  eps_.reserve(d_);
  eps_hat_.reserve(d_);
  P_hat_.reserve(d_);
  g_eps_.reserve(d_);
  fp_residual_.reserve(d_);
  for (int a = 0; a < d_; ++a) {
    const std::string tag = std::to_string(a);
    lambda_face_.emplace_back("lambda_face_" + tag, nx_, ny_, nz_, residency);
    P_.emplace_back("P_" + tag, nx_, ny_, nz_, residency);
    eps_.emplace_back("eps_" + tag, nx_, ny_, nz_, residency);
    eps_hat_.emplace_back("eps_hat_" + tag, sx_, sy_, sz_, residency);
    P_hat_.emplace_back("P_hat_" + tag, sx_, sy_, sz_, residency);
    g_eps_.emplace_back("g_eps_" + tag, nx_, ny_, nz_, residency);
    fp_residual_.emplace_back("fp_residual_" + tag, nx_, ny_, nz_, residency);
  }

  if (residency == FieldResidency::Cuda) {
    compute_cuda_faces(lambda_voxels);
  } else {
  // Ghost slices (D9): depth 1 along their own axis, the local slab extent
  // along the other two. Only the split axis's halo is ever read; the others
  // are allocated so the per-axis indexing stays uniform.
  halo_plus_.reserve(d_);
  for (int a = 0; a < d_; ++a) {
    const int gx = (a == 0) ? 1 : nx_;
    const int gy = (a == 1) ? 1 : ny_;
    const int gz = (a == 2) ? 1 : nz_;
    const std::string tag = std::to_string(a);
    halo_plus_.push_back(
        std::make_unique<Field<double>>("halo_plus_" + tag, gx, gy, gz));
  }

  // The per-iteration buffers start clean. eps_ = 0 is the "no load yet"
  // state; set_applied_gradient() establishes the real one.
  const auto zero_real = [&](Field<double>& f) {
    Runtime::for_each_3d(nx_, ny_, nz_, [&f](Index3D c) {
      f.host(c.i, c.j, c.k) = 0.0;
    });
  };
  const auto zero_cplx = [&](Field<std::complex<double>>& f) {
    Runtime::for_each_3d(sx_, sy_, sz_, [&f](Index3D c) {
      f.host(c.i, c.j, c.k) = std::complex<double>(0.0, 0.0);
    });
  };
  for (int a = 0; a < d_; ++a) {
    zero_real(P_[static_cast<std::size_t>(a)]);
    zero_real(eps_[static_cast<std::size_t>(a)]);
    zero_real(g_eps_[static_cast<std::size_t>(a)]);
    zero_real(fp_residual_[static_cast<std::size_t>(a)]);
    zero_cplx(eps_hat_[static_cast<std::size_t>(a)]);
    zero_cplx(P_hat_[static_cast<std::size_t>(a)]);
  }

  // The face conductances (D2/D9). The frozen header gives the voxel field no
  // member, so it is seeded into lambda_face_[0]: exchange_halo() exchanges
  // the seed's ghost slices along the split axis, and
  // compute_face_conductances() consumes the seed, overwriting lambda_face_[0]
  // with the axis-0 faces.
  lambda_face_[0] = lambda_voxels;
  exchange_halo();
  compute_face_conductances();
  }

  if (use_anderson) {
    anderson_ = std::make_unique<alouette::core::Anderson>(nx_, ny_, nz_, d_,
                                                           kAndersonM,
                                                            mpi_comm_, residency);
  }
}

ThermalCell::ThermalCell(const SpectralGrid& grid, void* mpi_comm,
                         const std::vector<Field<double>>& kappa_tensor,
                         GreenOperatorKind kind, double lambda_ref,
                         bool use_anderson, FftKind fft_kind,
                         ExecutionKind execution, CudaTransport transport)
    : mpi_comm_(mpi_comm),
      d_((grid.Nz > 1) ? 3 : 2),
      kind_(kind),
      face_rule_(FaceRule::HarmonicMean),
      lambda0_(0.0),
      E_{0.0, 0.0, 0.0},
      nx_(0),
      ny_(0),
      nz_(0),
      sx_(0),
      sy_(0),
      sz_(0),
      Nx_(grid.Nx),
      Ny_(grid.Ny),
      Nz_(grid.Nz),
      n_ranks_(1),
      my_rank_(0),
      is_anisotropic_(true) {
  if (mpi_comm_ == nullptr) {
    throw std::invalid_argument("ThermalCell: mpi_comm must not be null");
  }
  if (Nx_ <= 0 || Ny_ <= 0 || Nz_ <= 0) {
    throw std::invalid_argument("ThermalCell: grid extents must be positive");
  }
  MPI_Comm comm = core::to_mpi_comm(mpi_comm_);
  MPI_Comm_rank(comm, &my_rank_);
  MPI_Comm_size(comm, &n_ranks_);

  fft_ = std::make_unique<detail::CellFft>(fft_kind, std::array{Nx_, Ny_, Nz_},
                                           mpi_comm_, execution, transport);
  const auto s_low = fft_->spectral_origin();
  const auto real = fft_->real_shape();
  const auto spectral = fft_->spectral_shape();
  const auto residency = fft_->residency();
  nx_ = real[0]; ny_ = real[1]; nz_ = real[2];
  sx_ = spectral[0]; sy_ = spectral[1]; sz_ = spectral[2];

  core::collective_guard(mpi_comm_, "ThermalCell", [&] {
    const bool valid_count =
        (d_ == 2) ? (kappa_tensor.size() == 3 || kappa_tensor.size() == 6)
                  : (kappa_tensor.size() == 6);
    if (!valid_count) {
      throw std::invalid_argument(
          "ThermalCell: anisotropic kappa_tensor requires 3 or 6 components in "
          "2D, and 6 components in 3D");
    }
    for (std::size_t c = 0; c < kappa_tensor.size(); ++c) {
      const Field<double>& f = kappa_tensor[c];
      if (f.extent(0) != nx_ || f.extent(1) != ny_ || f.extent(2) != nz_) {
        throw std::invalid_argument(
            "kappa_tensor[" + std::to_string(c) + "] has local shape (" +
            std::to_string(f.extent(0)) + ", " + std::to_string(f.extent(1)) +
            ", " + std::to_string(f.extent(2)) +
            ") but this rank's backend slab is (" + std::to_string(nx_) + ", " +
            std::to_string(ny_) + ", " + std::to_string(nz_) + ")");
      }
      if (residency == FieldResidency::Host) (void)f.data();
#ifdef ALOUETTE_HAVE_GPU
      else if (f.residency() == FieldResidency::Cuda) FieldAccess::check<DeviceExec>(f);
      else (void)f.data();
#endif
    }
  });

  check_lambda_ref_auto_agreement(lambda_ref, comm);

#ifdef ALOUETTE_HAVE_GPU
  if (residency == FieldResidency::Cuda) {
    std::vector<Field<double>> dev_in;
    dev_in.reserve(kappa_tensor.size());
    for (std::size_t c = 0; c < kappa_tensor.size(); ++c) {
      dev_in.emplace_back("kappa_in_" + std::to_string(c), nx_, ny_, nz_,
                          FieldResidency::Cuda);
      dev_in.back().copy_from(kappa_tensor[c]);
    }
    const std::size_t n_voxels = dev_in[0].size();
    Kokkos::Array<Real::const_type, 6> kv{};
    for (std::size_t c = 0; c < dev_in.size(); ++c) {
      kv[c] = FieldAccess::view<DeviceExec>(dev_in[c], true);
    }
    const std::size_t n_in = dev_in.size();
    std::size_t bad_count = 0;
    const DeviceExec exec;
    Kokkos::parallel_reduce("aniso thermal spd check", Range(exec, 0, n_voxels),
                            AnisotropicSpdCheck{kv, n_in}, bad_count);
    const std::string local_err =
        (bad_count > 0)
            ? "ThermalCell: non-finite or non-SPD CUDA conductivity tensor voxel"
            : "";
    const std::string refusal =
        core::collective_failure(local_err.empty(), local_err, mpi_comm_);
    if (!refusal.empty()) {
      throw std::invalid_argument(refusal);
    }

    if (std::isnan(lambda_ref)) {
      double local_min = std::numeric_limits<double>::infinity();
      double local_max = -std::numeric_limits<double>::infinity();
      Kokkos::parallel_reduce("aniso thermal min eig", Range(exec, 0, n_voxels),
                              AnisotropicEigMin{kv, n_in, d_},
                              Kokkos::Min<double>(local_min));
      Kokkos::parallel_reduce("aniso thermal max eig", Range(exec, 0, n_voxels),
                              AnisotropicEigMax{kv, n_in, d_},
                              Kokkos::Max<double>(local_max));
      double gmin = 0.0, gmax = 0.0;
      MPI_Allreduce(&local_min, &gmin, 1, MPI_DOUBLE, MPI_MIN, comm);
      MPI_Allreduce(&local_max, &gmax, 1, MPI_DOUBLE, MPI_MAX, comm);
      lambda0_ = 0.5 * (gmin + gmax);
      if (!(lambda0_ > 0.0) || !std::isfinite(lambda0_)) {
        throw std::invalid_argument(
            "ThermalCell: eigenvalue midpoint is not positive and finite; pass "
            "an explicit lambda_ref");
      }
    } else {
      lambda0_ = validate_explicit_lambda_ref(lambda_ref, mpi_comm_, comm);
    }

    if (d_ == 2) {
      kappa_tensor_.push_back(std::move(dev_in[0]));
      kappa_tensor_.push_back(std::move(dev_in[1]));
      kappa_tensor_.push_back(std::move(dev_in[n_in == 3 ? 2 : 3]));
    } else {
      kappa_tensor_ = std::move(dev_in);
    }
  } else
#endif
  {
    std::string local_err;
    double local_min = std::numeric_limits<double>::infinity();
    double local_max = -std::numeric_limits<double>::infinity();
    const std::size_t n_in = kappa_tensor.size();
    for (int k = 0; k < nz_ && local_err.empty(); ++k) {
      for (int j = 0; j < ny_ && local_err.empty(); ++j) {
        for (int i = 0; i < nx_; ++i) {
          bool ok = false;
          double emin = 0.0, emax = 0.0;
          if (n_in == 3) {
            const double kxx = kappa_tensor[0].host(i, j, k);
            const double kyy = kappa_tensor[1].host(i, j, k);
            const double kxy = kappa_tensor[2].host(i, j, k);
            ok = spd_2x2(kxx, kyy, kxy);
            if (ok) eigs_2x2(kxx, kyy, kxy, emin, emax);
          } else {
            const double kxx = kappa_tensor[0].host(i, j, k);
            const double kyy = kappa_tensor[1].host(i, j, k);
            const double kzz = kappa_tensor[2].host(i, j, k);
            const double kxy = kappa_tensor[3].host(i, j, k);
            const double kxz = kappa_tensor[4].host(i, j, k);
            const double kyz = kappa_tensor[5].host(i, j, k);
            ok = spd_3x3(kxx, kyy, kzz, kxy, kxz, kyz);
            if (ok) {
              if (d_ == 2) eigs_2x2(kxx, kyy, kxy, emin, emax);
              else eigs_3x3(kxx, kyy, kzz, kxy, kxz, kyz, emin, emax);
            }
          }
          if (!ok) {
            local_err = "ThermalCell: kappa_tensor(" + std::to_string(i) +
                        ", " + std::to_string(j) + ", " + std::to_string(k) +
                        ") is not finite and symmetric positive definite";
            break;
          }
          if (emin < local_min) local_min = emin;
          if (emax > local_max) local_max = emax;
        }
      }
    }
    const std::string refusal =
        core::collective_failure(local_err.empty(), local_err, mpi_comm_);
    if (!refusal.empty()) {
      throw std::invalid_argument(refusal);
    }

    if (std::isnan(lambda_ref)) {
      double gmin = 0.0, gmax = 0.0;
      MPI_Allreduce(&local_min, &gmin, 1, MPI_DOUBLE, MPI_MIN, comm);
      MPI_Allreduce(&local_max, &gmax, 1, MPI_DOUBLE, MPI_MAX, comm);
      lambda0_ = 0.5 * (gmin + gmax);
      if (!(lambda0_ > 0.0) || !std::isfinite(lambda0_)) {
        throw std::invalid_argument(
            "ThermalCell: eigenvalue midpoint is not positive and finite; pass "
            "an explicit lambda_ref");
      }
    } else {
      lambda0_ = validate_explicit_lambda_ref(lambda_ref, mpi_comm_, comm);
    }

    if (d_ == 2) {
      const std::size_t idx[3] = {0, 1, (n_in == 3) ? 2u : 3u};
      kappa_tensor_.reserve(3);
      for (int c = 0; c < 3; ++c) {
        kappa_tensor_.emplace_back("kappa_" + std::to_string(c), nx_, ny_, nz_);
        kappa_tensor_.back().copy_from(kappa_tensor[idx[c]]);
      }
    } else {
      kappa_tensor_.reserve(6);
      for (std::size_t c = 0; c < 6; ++c) {
        kappa_tensor_.emplace_back("kappa_" + std::to_string(c), nx_, ny_, nz_);
        kappa_tensor_.back().copy_from(kappa_tensor[c]);
      }
    }
  }

  const SpectralGrid g(Nx_, Ny_, Nz_, grid.Lx, grid.Ly, grid.Lz, s_low[0],
                       s_low[1], s_low[2]);
  green_op_ = std::make_unique<GreenOperator>(sx_, sy_, sz_, g, d_, kind_,
                                               lambda0_, fft_->half_axis(), residency);

  P_.reserve(d_);
  eps_.reserve(d_);
  eps_hat_.reserve(d_);
  P_hat_.reserve(d_);
  g_eps_.reserve(d_);
  fp_residual_.reserve(d_);
  for (int a = 0; a < d_; ++a) {
    const std::string tag = std::to_string(a);
    P_.emplace_back("P_" + tag, nx_, ny_, nz_, residency);
    eps_.emplace_back("eps_" + tag, nx_, ny_, nz_, residency);
    eps_hat_.emplace_back("eps_hat_" + tag, sx_, sy_, sz_, residency);
    P_hat_.emplace_back("P_hat_" + tag, sx_, sy_, sz_, residency);
    g_eps_.emplace_back("g_eps_" + tag, nx_, ny_, nz_, residency);
    fp_residual_.emplace_back("fp_residual_" + tag, nx_, ny_, nz_, residency);
  }
  if (residency == FieldResidency::Host) {
    for (int a = 0; a < d_; ++a) {
      Runtime::for_each_3d(nx_, ny_, nz_, [&](Index3D c) {
        P_[static_cast<std::size_t>(a)].host(c.i, c.j, c.k) = 0.0;
        eps_[static_cast<std::size_t>(a)].host(c.i, c.j, c.k) = 0.0;
        g_eps_[static_cast<std::size_t>(a)].host(c.i, c.j, c.k) = 0.0;
        fp_residual_[static_cast<std::size_t>(a)].host(c.i, c.j, c.k) = 0.0;
      });
      Runtime::for_each_3d(sx_, sy_, sz_, [&](Index3D c) {
        eps_hat_[static_cast<std::size_t>(a)].host(c.i, c.j, c.k) =
            std::complex<double>(0.0, 0.0);
        P_hat_[static_cast<std::size_t>(a)].host(c.i, c.j, c.k) =
            std::complex<double>(0.0, 0.0);
      });
    }
  }

  if (use_anderson) {
    anderson_ = std::make_unique<alouette::core::Anderson>(nx_, ny_, nz_, d_,
                                                           kAndersonM,
                                                            mpi_comm_, residency);
  }
}

ThermalCell::~ThermalCell() = default;
ThermalCell::ThermalCell(ThermalCell&&) noexcept = default;
ThermalCell& ThermalCell::operator=(ThermalCell&&) noexcept = default;

/**
 * \brief The dimensionality (2 or 3).
 * \return 2 when the grid is a single plane, 3 otherwise.
 */
int ThermalCell::d() const { return d_; }

/**
 * \brief Set the applied macroscopic unit load and reset the iterate.
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in ThermalCell.h. The reset is load-specific: eps = E and its transform are
 * re-established, and the Anderson history is cleared, so a fresh load never
 * inherits the previous load's mixing.
 */
void ThermalCell::set_applied_gradient(const std::array<double, 3>& E) {
  const int loaded_axis = alouette::core::cell::unit_load_index(
      E.data(), 3, "ThermalCell::set_applied_gradient");
  if (loaded_axis >= d_) {
    throw std::invalid_argument(
        "ThermalCell::set_applied_gradient: the loaded component is outside "
        "this d-dimensional cell");
  }
  applied_j_ = loaded_axis;
  E_ = E;

#ifdef ALOUETTE_HAVE_GPU
  if (fft_->residency() == FieldResidency::Cuda) {
    core::collective_guard(mpi_comm_, "ThermalCell::set_applied_gradient", [&] {
      for (int a = 0; a < d_; ++a) FieldAccess::check<DeviceExec>(eps_[a]);
    });
  }
#endif
  // Reset the iterate to eps = E, and re-establish the invariant
  // eps_hat = FFT(eps) with the d forward transforms: write the component
  // first, then transform it.
  for (int a = 0; a < d_; ++a) {
#ifdef ALOUETTE_HAVE_GPU
    if (fft_->residency() == FieldResidency::Cuda) FieldOps::fill(eps_[a], E_[a]);
    else
#endif
    Runtime::for_each_3d(nx_, ny_, nz_, [&](Index3D c) {
      eps_[static_cast<std::size_t>(a)].host(c.i, c.j, c.k) =
          E_[static_cast<std::size_t>(a)];
    });
    fft_->forward(eps_[a], eps_hat_[a]);
  }

  // The mixed sequence is load-specific: a fresh load must not inherit the
  // previous load's history.
  if (anderson_) {
    anderson_->reset();
  }
}

/**
 * \brief Run the fixed-point iteration to the monitor tolerance.
 *
 * Parameter documentation lives on the declaration in ThermalCell.h; the
 * declaration also documents the \return value.
 *
 * \throws std::runtime_error If no applied gradient was set.
 */
bool ThermalCell::solve(int max_iter, double eta_tol) {
  if (applied_j_ < 0) {
    throw std::runtime_error(
        "ThermalCell::solve: no applied gradient -- call "
        "set_applied_gradient() first");
  }
  MPI_Comm comm = core::to_mpi_comm(mpi_comm_);
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);

#ifdef ALOUETTE_HAVE_GPU
  if (fft_->residency() == FieldResidency::Cuda) {
    core::collective_guard(mpi_comm_, "ThermalCell::solve", [&] {
      for (int a = 0; a < d_; ++a) FieldAccess::check<DeviceExec>(eps_[a]);
    });
  }
#endif
  // The iterate is writable through gradient(int): a caller that perturbed it
  // (the checks' noisy initial condition) leaves eps_hat_ stale -- it is still
  // the transform of the PRE-perturbation iterate, and the first monitor
  // reading would then mix two different states. Re-establish the invariant
  // defensively (d forward transforms, once per solve): the monitor and the
  // polarisation must describe one and the same iterate.
  for (int a = 0; a < d_; ++a) {
    fft_->forward(eps_[a], eps_hat_[a]);
  }

  for (int it = 0; it < max_iter; ++it) {
    assemble_polarisation();
    run_fft_pair();

    // ---- the monitor (Willot 2014's eta_1, L2 form) -----------------------
    // ||div J||_2 / ||<J>||_2, evaluated from the (eps_hat, P_hat) pair of the
    // CURRENT iterate; the residual symbols live in the GreenOperator, so the
    // monitor is independent of the operator kind. The local sums are serial
    // loops and every reduction is global (house rule 8).
    double packed[4] = {0.0, 0.0, 0.0, 0.0};
    packed[0] = green_op_->residual_norm2_local(eps_hat_, P_hat_);
#ifdef ALOUETTE_HAVE_GPU
    if (fft_->residency() == FieldResidency::Cuda) {
      if (is_anisotropic_) {
        AnisotropicCurrentSum sum_op{};
        sum_op.d = d_;
        for (std::size_t c = 0; c < kappa_tensor_.size(); ++c) {
          sum_op.k[c] = FieldAccess::view<DeviceExec>(kappa_tensor_[c], true);
        }
        for (int a = 0; a < d_; ++a) {
          sum_op.eps[a] = FieldAccess::view<DeviceExec>(eps_[a], true);
        }
        double loc[3] = {0.0, 0.0, 0.0};
        Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> output(loc, 3);
        Kokkos::parallel_reduce("thermal aniso mean current",
                                Range(0, eps_[0].size()), sum_op, output);
        for (int a = 0; a < d_; ++a) packed[1 + a] = loc[a];
      } else {
        for (int a = 0; a < d_; ++a) {
          const auto l = FieldAccess::view<DeviceExec>(lambda_face_[a], true);
          const auto e = FieldAccess::view<DeviceExec>(eps_[a], true);
          Kokkos::parallel_reduce("thermal mean current", Range(0, e.size()),
                                  CurrentSum{l, e}, packed[1 + a]);
        }
      }
    } else
#endif
    {
      if (is_anisotropic_) {
        local_host_aniso_current_sums(kappa_tensor_, eps_, d_, packed + 1);
      } else {
        local_host_current_sums(lambda_face_, eps_, d_, packed + 1);
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, packed, 1 + d_, MPI_DOUBLE, MPI_SUM, comm);
    const double r2 = packed[0];

    for (int a = 0; a < d_; ++a) {
      mean_current_[static_cast<std::size_t>(a)] = packed[1 + a] / ntot;
    }
    for (int a = d_; a < 3; ++a) {
      mean_current_[static_cast<std::size_t>(a)] = 0.0;
    }

    double jnorm2 = 0.0;
    for (int a = 0; a < d_; ++a) {
      jnorm2 += mean_current_[a] * mean_current_[a];
    }
    const double jnorm = std::sqrt(jnorm2);
    // A zero mean current cannot occur for a positive load on a positive
    // conductivity field, but eta must not divide by zero if it ever does.
    const double jscale = (jnorm > 0.0) ? jnorm : lambda0_;

    // Parseval under the unnormalised forward transform:
    // rms(r) = sqrt(sum_q |r_hat|^2) / Ntot (design note section 3(c)).
    const double eta = std::sqrt(r2) / (ntot * jscale);
    residual_ = eta;
    iterations_ = it + 1;
    // A01 (the 2026-11-09 audit): eta only measures div J; the mean pin and
    // kinematic compatibility arrive with the projection below. Do not let
    // the pre-projection monitor terminate the solve (see
    // kFirstProjectedIteration). On the allowed exit the reported lambda* and
    // mean current are recomputed below from THIS iterate, so they describe
    // the returned field.
    if (it >= kFirstProjectedIteration && eta <= eta_tol) {
      compute_lambda_star_and_mean_current();
      return true;
    }

    // The inverse half of the FFT pair: the Green operator application (the
    // forward half ran in run_fft_pair), the E-mode injection at k = 0, then
    // the transform back into the candidate next iterate.
    apply_operator_with_E_mode();

    if (anderson_) {
      for (int a = 0; a < d_; ++a) {
        fft_->inverse(eps_hat_[a], g_eps_[a]);
      }
      for (int a = 0; a < d_; ++a) {
        const Field<double>& g = g_eps_[static_cast<std::size_t>(a)];
        const Field<double>& x = eps_[static_cast<std::size_t>(a)];
        Field<double>& f = fp_residual_[static_cast<std::size_t>(a)];
#ifdef ALOUETTE_HAVE_GPU
        if (fft_->residency() == FieldResidency::Cuda) {
          f.copy_from(g);
          FieldOps::axpy(f, -1.0, x);
          continue;
        }
#endif
        Runtime::for_each_3d(nx_, ny_, nz_, [&](Index3D c) {
          f.host(c.i, c.j, c.k) =
              g.host(c.i, c.j, c.k) - x.host(c.i, c.j, c.k);
        });
      }
      std::vector<Field<double>*> xs;
      std::vector<Field<double>*> gs;
      std::vector<Field<double>*> fs;
      xs.reserve(d_);
      gs.reserve(d_);
      fs.reserve(d_);
      for (int a = 0; a < d_; ++a) {
        xs.push_back(&eps_[static_cast<std::size_t>(a)]);
        gs.push_back(&g_eps_[static_cast<std::size_t>(a)]);
        fs.push_back(&fp_residual_[static_cast<std::size_t>(a)]);
      }
      // AA(m) writes the MIXED next iterate into eps_ (on the first call,
      // with only one live history entry, it writes g(x_0) unchanged).
      anderson_->step(xs, gs, fs);
      // Re-establish the invariant: before the next monitor reads eps_hat_ it
      // must be the transform of the new eps_.
      for (int a = 0; a < d_; ++a) {
        fft_->forward(eps_[a], eps_hat_[a]);
      }
    } else {
      // The inverse re-establishes the invariant for free: eps is IFFT of the
      // transformed state, exactly.
      for (int a = 0; a < d_; ++a) {
        fft_->inverse(eps_hat_[a], eps_[a]);
      }
    }
  }

  // Budget exhausted: still report what the final iterate gives (best effort).
  //
  // A02 (the 2026-11-09 audit): `residual_` is the monitor value measured
  // BEFORE the last `apply_operator_with_E_mode()` update. It is NOT the
  // residual of the field returned here, and `residual()` must not be read
  // that way: the monitor is only ever valid for the iterate it measured,
  // which is the documented M4 convention. The lambda* and the mean current
  // below DO describe the returned iterate.
  compute_lambda_star_and_mean_current();
  return false;
}

/**
 * \brief The iterate along one axis, read-only.
 * \param axis The axis to read (0 .. d() - 1).
 * \return The iterate field.
 * \throws std::invalid_argument If the axis is out of range.
 */
const Field<double>& ThermalCell::gradient(int axis) const {
  if (axis < 0 || axis >= d_) {
    throw std::invalid_argument(
        "ThermalCell::gradient: axis out of range for a " +
        std::to_string(d_) + "-dimensional cell");
  }
  return eps_[static_cast<std::size_t>(axis)];
}

/**
 * \brief The iterate along one axis, writable (initial conditions).
 * \param axis The axis to read (0 .. d() - 1).
 * \return The iterate field.
 * \throws std::invalid_argument If the axis is out of range.
 */
Field<double>& ThermalCell::gradient(int axis) {
  if (axis < 0 || axis >= d_) {
    throw std::invalid_argument(
        "ThermalCell::gradient: axis out of range for a " +
        std::to_string(d_) + "-dimensional cell");
  }
  return eps_[static_cast<std::size_t>(axis)];
}

/**
 * \brief Exchange the one-layer +a ghost slice of the voxel conductivity along
 *        every split axis (construction-time).
 *
 * The seed read here is the constructor's copy in `lambda_face_[0]`. For each
 * split axis `a`, `MPI_Sendrecv` exchanges the depth-1 `+a` face with
 * `neighbor_minus_[a]` / `neighbor_plus_[a]`, filling `halo_plus_[a]`.
 */
void ThermalCell::exchange_halo() {
  if (n_ranks_ <= 1) {
    return;  // np = 1: no exchange, all axes are fully local
  }
  MPI_Comm comm = core::to_mpi_comm(mpi_comm_);
  const Field<double>& src = lambda_face_[0];
  for (int axis = 0; axis < d_; ++axis) {
    if (!axis_is_split_[static_cast<std::size_t>(axis)]) {
      continue;
    }
    const int na = (axis == 0) ? nx_ : ((axis == 1) ? ny_ : nz_);
    const int n_face = (nx_ * ny_ * nz_) / na;
    const int nb_plus = neighbor_plus_[static_cast<std::size_t>(axis)];
    const int nb_minus = neighbor_minus_[static_cast<std::size_t>(axis)];

    std::vector<double> send_first(static_cast<std::size_t>(n_face));
    std::vector<double> recv_first(static_cast<std::size_t>(n_face));
    pack_slice(src, axis, 0, send_first);

    MPI_Sendrecv(send_first.data(), n_face, MPI_DOUBLE, nb_minus,
                 kTagFirstSlice + axis, recv_first.data(), n_face, MPI_DOUBLE,
                 nb_plus, kTagFirstSlice + axis, comm, MPI_STATUS_IGNORE);

    unpack_ghost(recv_first, *halo_plus_[static_cast<std::size_t>(axis)]);
  }
}

/**
 * \brief Build the per-axis face conductances from the voxel seed and the
 *        ghosts (construction-time).
 */
void ThermalCell::compute_face_conductances() {
  const Field<double> src = lambda_face_[0];
  for (int a = 0; a < d_; ++a) {
    Field<double>& dst = lambda_face_[static_cast<std::size_t>(a)];
    const int na = (a == 0) ? nx_ : ((a == 1) ? ny_ : nz_);
    const bool split = axis_is_split_[static_cast<std::size_t>(a)];
    for (int k = 0; k < nz_; ++k) {
      for (int j = 0; j < ny_; ++j) {
        for (int i = 0; i < nx_; ++i) {
          const double here = src.host(i, j, k);
          const int ia = (a == 0) ? i : ((a == 1) ? j : k);
          double next = 0.0;
          if (split && ia + 1 == na) {
            const int gi = (a == 0) ? 0 : i;
            const int gj = (a == 1) ? 0 : j;
            const int gk = (a == 2) ? 0 : k;
            next = halo_plus_[static_cast<std::size_t>(a)]->host(gi, gj, gk);
          } else {
            const int ip1 = (a == 0) ? (i + 1) % nx_ : i;
            const int jp1 = (a == 1) ? (j + 1) % ny_ : j;
            const int kp1 = (a == 2) ? (k + 1) % nz_ : k;
            next = src.host(ip1, jp1, kp1);
          }
          dst.host(i, j, k) = face_conductance(here, next, face_rule_);
        }
      }
    }
  }
}

void ThermalCell::compute_cuda_faces(const Field<double>& voxels) {
#ifdef ALOUETTE_HAVE_GPU
  std::unique_ptr<Field<double>> uploaded;
  if (voxels.residency() == FieldResidency::Host) {
    uploaded = std::make_unique<Field<double>>("conductivity", nx_, ny_, nz_,
                                               FieldResidency::Cuda);
    uploaded->copy_from(voxels);
  }
  const auto src = FieldAccess::view<DeviceExec>(uploaded ? *uploaded : voxels, true);
  const auto shape = fft_->real_shape();
  const std::array<std::size_t, 3> strides{
      1, static_cast<std::size_t>(nx_), static_cast<std::size_t>(nx_) * ny_};
  std::array<Real, 3> ghosts;
  MPI_Comm comm = core::to_mpi_comm(mpi_comm_);
  const DeviceExec exec;
  for (int a = 0; a < d_; ++a) {
    if (!axis_is_split_[static_cast<std::size_t>(a)]) {
      continue;
    }
    const std::size_t stride = strides[a];
    const int extent = shape[a];
    const std::size_t count = src.size() / extent;
    core::collective_guard(mpi_comm_, "ThermalCell: face packing", [&] {
      if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("face size exceeds an MPI count");
    });
    Real send("thermal first face", count);
    ghosts[a] = Real("thermal plus face", count);
    Kokkos::parallel_for("thermal halo pack", Range(exec, 0, count),
                         PackFirstFace{src, send, stride, extent});
    auto send_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, send);
    auto recv_host = Kokkos::create_mirror_view(ghosts[a]);
    const int prev = neighbor_minus_[static_cast<std::size_t>(a)];
    const int next = neighbor_plus_[static_cast<std::size_t>(a)];
    const int n_face = static_cast<int>(count);
    MPI_Sendrecv(send_host.data(), n_face, MPI_DOUBLE, prev, kTagFirstSlice + a,
                 recv_host.data(), n_face, MPI_DOUBLE, next, kTagFirstSlice + a,
                 comm, MPI_STATUS_IGNORE);
    Kokkos::deep_copy(ghosts[a], recv_host);
  }
  const auto rule = face_rule_;
  for (int a = 0; a < d_; ++a) {
    const auto dst = FieldAccess::view<DeviceExec>(lambda_face_[a], false);
    const std::size_t stride = strides[a];
    const int extent = shape[a];
    const bool split = axis_is_split_[static_cast<std::size_t>(a)];
    Kokkos::parallel_for("thermal face conductivity", Range(exec, 0, src.size()),
                         FaceConductance{src, ghosts[a], dst, stride, extent, split, rule});
    FieldAccess::mark_written<DeviceExec>(lambda_face_[a]);
  }
#else
  (void)voxels;
  throw std::logic_error("ThermalCell: CUDA was not compiled");
#endif
}

/**
 * \brief Assemble the real-space polarisation pointwise (one pass per iteration).
 */
void ThermalCell::assemble_polarisation() {
  if (is_anisotropic_) {
#ifdef ALOUETTE_HAVE_GPU
    if (fft_->residency() == FieldResidency::Cuda) {
      AnisotropicPolarization op{};
      op.d = d_;
      op.lambda0 = lambda0_;
      for (std::size_t c = 0; c < kappa_tensor_.size(); ++c) {
        op.k[c] = FieldAccess::view<DeviceExec>(kappa_tensor_[c], true);
      }
      for (int a = 0; a < d_; ++a) {
        op.eps[a] = FieldAccess::view<DeviceExec>(eps_[a], true);
        op.p[a] = FieldAccess::view<DeviceExec>(P_[a], false);
      }
      const DeviceExec exec;
      Kokkos::parallel_for("anisotropic thermal polarization",
                           Range(exec, 0, P_[0].size()), op);
      for (auto& field : P_) FieldAccess::mark_written<DeviceExec>(field);
      return;
    }
#endif
    if (d_ == 2) {
      const Field<double>& kxx = kappa_tensor_[0];
      const Field<double>& kyy = kappa_tensor_[1];
      const Field<double>& kxy = kappa_tensor_[2];
      const Field<double>& e0 = eps_[0];
      const Field<double>& e1 = eps_[1];
      Field<double>& p0 = P_[0];
      Field<double>& p1 = P_[1];
      Runtime::for_each_3d(nx_, ny_, nz_, [&](Index3D c) {
        const double g0 = e0.host(c.i, c.j, c.k);
        const double g1 = e1.host(c.i, c.j, c.k);
        const double kx = kxx.host(c.i, c.j, c.k);
        const double ky = kyy.host(c.i, c.j, c.k);
        const double k12 = kxy.host(c.i, c.j, c.k);
        p0.host(c.i, c.j, c.k) = (kx - lambda0_) * g0 + k12 * g1;
        p1.host(c.i, c.j, c.k) = k12 * g0 + (ky - lambda0_) * g1;
      });
    } else {
      const Field<double>& kxx = kappa_tensor_[0];
      const Field<double>& kyy = kappa_tensor_[1];
      const Field<double>& kzz = kappa_tensor_[2];
      const Field<double>& kxy = kappa_tensor_[3];
      const Field<double>& kxz = kappa_tensor_[4];
      const Field<double>& kyz = kappa_tensor_[5];
      const Field<double>& e0 = eps_[0];
      const Field<double>& e1 = eps_[1];
      const Field<double>& e2 = eps_[2];
      Field<double>& p0 = P_[0];
      Field<double>& p1 = P_[1];
      Field<double>& p2 = P_[2];
      Runtime::for_each_3d(nx_, ny_, nz_, [&](Index3D c) {
        const double g0 = e0.host(c.i, c.j, c.k);
        const double g1 = e1.host(c.i, c.j, c.k);
        const double g2 = e2.host(c.i, c.j, c.k);
        const double a00 = kxx.host(c.i, c.j, c.k);
        const double a11 = kyy.host(c.i, c.j, c.k);
        const double a22 = kzz.host(c.i, c.j, c.k);
        const double a01 = kxy.host(c.i, c.j, c.k);
        const double a02 = kxz.host(c.i, c.j, c.k);
        const double a12 = kyz.host(c.i, c.j, c.k);
        p0.host(c.i, c.j, c.k) = (a00 - lambda0_) * g0 + a01 * g1 + a02 * g2;
        p1.host(c.i, c.j, c.k) = a01 * g0 + (a11 - lambda0_) * g1 + a12 * g2;
        p2.host(c.i, c.j, c.k) = a02 * g0 + a12 * g1 + (a22 - lambda0_) * g2;
      });
    }
    return;
  }

  for (int a = 0; a < d_; ++a) {
    const Field<double>& lf = lambda_face_[static_cast<std::size_t>(a)];
    const Field<double>& x = eps_[static_cast<std::size_t>(a)];
    Field<double>& p = P_[static_cast<std::size_t>(a)];
#ifdef ALOUETTE_HAVE_GPU
    if (fft_->residency() == FieldResidency::Cuda) {
      const auto conductivity = FieldAccess::view<DeviceExec>(lf, true);
      const auto gradient = FieldAccess::view<DeviceExec>(x, true);
      const auto dst = FieldAccess::view<DeviceExec>(p, false);
      const double reference = lambda0_;
      const DeviceExec exec;
      Kokkos::parallel_for("thermal polarization", Range(exec, 0, dst.size()),
                           ThermalPolarization{conductivity, gradient, dst, reference});
      FieldAccess::mark_written<DeviceExec>(p);
      continue;
    }
#endif
    Runtime::for_each_3d(nx_, ny_, nz_, [&](Index3D c) {
      p.host(c.i, c.j, c.k) =
          (lf.host(c.i, c.j, c.k) - lambda0_) * x.host(c.i, c.j, c.k);
    });
  }
}

/**
 * \brief Apply the Green operator and pin the k = 0 mode to the applied load.
 *
 * `eps_hat_ <- -G_op * P_hat` (the operator zeroes k = 0 itself), then the
 * E-mode: the unique rank whose box starts at the global origin sets the DC
 * mode to `Ntot * E`. Under the unnormalised forward transform the DC value of
 * the real field is `eps_hat(0)/Ntot`, so this is exactly `<eps> = E`.
 */
void ThermalCell::apply_operator_with_E_mode() {
  green_op_->apply_operator(P_hat_, eps_hat_);

  // The OUTBOX low corner: it is the low corner of the spectral buffers, and
  // mode (0,0,0) lives in the box that starts at the global origin. It
  // equals the inbox one under the D2 invariant (x is never split).
  const auto low = fft_->spectral_origin();
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);
#ifdef ALOUETTE_HAVE_GPU
  if (fft_->residency() == FieldResidency::Cuda) {
    if (low != std::array{0, 0, 0}) return;
    for (int a = 0; a < d_; ++a) FieldOps::set_dc(eps_hat_[a], ntot * E_[a]);
    return;
  }
#endif
  alouette::core::cell::inject_mean_mode(low, eps_hat_, E_.data(), d_, ntot);
}

/**
 * \brief The forward half of the per-iteration FFT pair: `P_hat = FFT(P)` for
 *        every axis.
 *
 * The inverse half is driven by solve(), which chooses its destination (the
 * iterate directly, or the Anderson candidate `g`) and re-establishes the
 * eps/eps_hat invariant afterwards.
 */
void ThermalCell::run_fft_pair() {
  for (int a = 0; a < d_; ++a) {
    fft_->forward(P_[a], P_hat_[a]);
  }
}

/**
 * \brief Recompute the mean currents from the final iterate and write the
 *        effective-conductivity column of the last applied load.
 *
 * solve() writes exactly one column: row `i` of column `applied_j_` becomes
 * `<J_i>`. The other columns are left as an earlier solve left them (the
 * caller fills the matrix by sweeping the loads; the header documents that).
 */
void ThermalCell::compute_lambda_star_and_mean_current() {
  const auto jmean = mean_currents();
  for (int a = 0; a < 3; ++a) {
    mean_current_[a] = jmean[a];
  }
  for (int i = 0; i < d_; ++i) {
    lambda_star_[i * 3 + applied_j_] = mean_current_[i];
  }
}

std::array<double, 3> ThermalCell::mean_currents() const {
  MPI_Comm comm = core::to_mpi_comm(mpi_comm_);
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);
  std::array<double, 3> sum{};
#ifdef ALOUETTE_HAVE_GPU
  if (fft_->residency() == FieldResidency::Cuda) {
    if (is_anisotropic_) {
      AnisotropicCurrentSum sum_op{};
      sum_op.d = d_;
      for (std::size_t c = 0; c < kappa_tensor_.size(); ++c) {
        sum_op.k[c] = FieldAccess::view<DeviceExec>(kappa_tensor_[c], true);
      }
      for (int a = 0; a < d_; ++a) {
        sum_op.eps[a] = FieldAccess::view<DeviceExec>(eps_[a], true);
      }
      Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> output(
          sum.data(), 3);
      Kokkos::parallel_reduce("thermal aniso mean current",
                              Range(0, eps_[0].size()), sum_op, output);
    } else {
      for (int a = 0; a < d_; ++a) {
        const auto l = FieldAccess::view<DeviceExec>(lambda_face_[a], true);
        const auto e = FieldAccess::view<DeviceExec>(eps_[a], true);
        Kokkos::parallel_reduce("thermal mean current", Range(0, e.size()),
                                CurrentSum{l, e}, sum[a]);
      }
    }
  } else
#endif
  {
    if (is_anisotropic_) {
      local_host_aniso_current_sums(kappa_tensor_, eps_, d_, sum.data());
    } else {
      local_host_current_sums(lambda_face_, eps_, d_, sum.data());
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, sum.data(), d_, MPI_DOUBLE, MPI_SUM, comm);
  for (int a = 0; a < d_; ++a) {
    sum[static_cast<std::size_t>(a)] /= ntot;
  }
  return sum;
}

}  // namespace thermal
}  // namespace homogenization
}  // namespace alouette
