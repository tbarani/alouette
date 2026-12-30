// SPDX-License-Identifier: BSD-3-Clause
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
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace homogenization {
namespace thermal {

namespace {

/// Map field residency to its matching Kokkos execution kind.
ExecutionKind execOf(FieldResidency residency) noexcept {
  return residency == FieldResidency::Host ? ExecutionKind::Host
                                           : ExecutionKind::Device;
}

void forwardDim(detail::CellFft& fft, const std::vector<Field<double>>& ins,
                std::vector<Field<std::complex<double>>>& outs, int d) {
  std::array<const Field<double>*, 3> in_ptrs{};
  std::array<Field<std::complex<double>>*, 3> out_ptrs{};
  for (int a = 0; a < d; ++a) {
    const auto au = static_cast<std::size_t>(a);
    in_ptrs[au] = &ins[au];
    out_ptrs[au] = &outs[au];
  }
  const auto count = static_cast<std::size_t>(d);
  fft.forwardBatch(std::span<const Field<double>* const>(in_ptrs.data(), count),
                   std::span<Field<std::complex<double>>* const>(out_ptrs.data(), count));
}

void inverseDim(detail::CellFft& fft,
                const std::vector<Field<std::complex<double>>>& ins,
                std::vector<Field<double>>& outs, int d) {
  std::array<const Field<std::complex<double>>*, 3> in_ptrs{};
  std::array<Field<double>*, 3> out_ptrs{};
  for (int a = 0; a < d; ++a) {
    const auto au = static_cast<std::size_t>(a);
    in_ptrs[au] = &ins[au];
    out_ptrs[au] = &outs[au];
  }
  const auto count = static_cast<std::size_t>(d);
  fft.inverseBatch(std::span<const Field<std::complex<double>>* const>(in_ptrs.data(), count),
                   std::span<Field<double>* const>(out_ptrs.data(), count));
}

/// Convert a flat x-fastest linear index back to local voxel coordinates `(i, j, k)`.
void decodeCoords(std::size_t idx, int nx, int ny, int& i, int& j,
                   int& k) noexcept {
  const std::size_t unx = static_cast<std::size_t>(nx);
  const std::size_t uny = static_cast<std::size_t>(ny);
  i = static_cast<int>(idx % unx);
  j = static_cast<int>((idx / unx) % uny);
  k = static_cast<int>(idx / (unx * uny));
}

/// Read one scalar value from `view(idx)` onto the host for error reporting.
template <class Exec>
double readScalarAt(const detail::ConstRealView<Exec>& view,
                      std::size_t idx) {
  double val = 0.0;
  const Kokkos::View<double, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>
      host_val(&val);
  const Exec exec;
  Kokkos::deep_copy(exec, host_val, Kokkos::subview(view, idx));
  exec.fence();
  return val;
}

KOKKOS_INLINE_FUNCTION bool spd2x2(double xx, double yy, double xy) {
  return Kokkos::isfinite(xx) && Kokkos::isfinite(yy) &&
         Kokkos::isfinite(xy) && xx > 0.0 && (xx * yy - xy * xy) > 0.0;
}

KOKKOS_INLINE_FUNCTION bool spd3x3(double xx, double yy, double zz, double xy,
                                    double xz, double yz) {
  if (!Kokkos::isfinite(xx) || !Kokkos::isfinite(yy) ||
      !Kokkos::isfinite(zz) || !Kokkos::isfinite(xy) ||
      !Kokkos::isfinite(xz) || !Kokkos::isfinite(yz)) {
    return false;
  }
  const double m1 = xx;
  const double m2 = xx * yy - xy * xy;
  const double det3 = xx * (yy * zz - yz * yz) -
                      xy * (xy * zz - yz * xz) +
                      xz * (xy * yz - yy * xz);
  return m1 > 0.0 && m2 > 0.0 && det3 > 0.0;
}

KOKKOS_INLINE_FUNCTION void eigs2x2(double xx, double yy, double xy,
                                     double& emin, double& emax) {
  const double tr2 = 0.5 * (xx + yy);
  const double diff = 0.5 * (xx - yy);
  const double rad = Kokkos::sqrt(diff * diff + xy * xy);
  emin = tr2 - rad;
  emax = tr2 + rad;
}

KOKKOS_INLINE_FUNCTION void eigs3x3(double a00, double a11, double a22,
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
  const double p = Kokkos::sqrt(p2 / 6.0);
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
  const double phi = Kokkos::acos(r) / 3.0;
  constexpr double kPi = 3.14159265358979323846;
  const double e1 = q + 2.0 * p * Kokkos::cos(phi);
  const double e3 = q + 2.0 * p * Kokkos::cos(phi + (2.0 * kPi / 3.0));
  const double e2 = 3.0 * q - e1 - e3;
  double lo = (e1 < e2) ? e1 : e2;
  if (e3 < lo) lo = e3;
  double hi = (e1 > e2) ? e1 : e2;
  if (e3 > hi) hi = e3;
  emin = lo;
  emax = hi;
}

template <class Exec>
KOKKOS_INLINE_FUNCTION void anisoVoxelEigs(
    const Kokkos::Array<detail::ConstRealView<Exec>, 6>& k, std::size_t n_in,
    int d, std::size_t i, double& emin, double& emax) {
  if (d == 2) {
    const double kxy = (n_in == 3) ? k[2](i) : k[3](i);
    eigs2x2(k[0](i), k[1](i), kxy, emin, emax);
  } else {
    eigs3x3(k[0](i), k[1](i), k[2](i), k[3](i), k[4](i), k[5](i), emin, emax);
  }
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
KOKKOS_INLINE_FUNCTION double faceConductance(double left, double right,
                                               FaceRule rule) {
  if (rule == FaceRule::ArithmeticMean) {
    return 0.5 * (left + right);
  }
  const double sum = left + right;
  if (sum == 0.0) {
    return 0.0;  // the harmonic mean of two zero-conductance voxels
  }
  return 2.0 * left * right / sum;
}

template <class Exec>
struct FirstBadVoxel {
  detail::ConstRealView<Exec> v;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i,
                                         std::size_t& min_idx) const {
    const double value = v(i);
    // `!(value > 0.0)` catches NaN (every comparison is false), zero and
    // negative values in one expression; `!isfinite` catches +inf, which
    // is > 0.
    if (!(value > 0.0) || !Kokkos::isfinite(value)) {
      if (i < min_idx) min_idx = i;
    }
  }
};

template <class Exec>
struct PackFirstFace {
  detail::ConstRealView<Exec> src;
  detail::RealView<Exec> dst;
  std::size_t stride;
  int extent;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t q) const {
    dst(q) = src((q / stride) * stride * static_cast<std::size_t>(extent) +
                 q % stride);
  }
};

template <class Exec>
struct FaceConductance {
  detail::ConstRealView<Exec> src;
  detail::ConstRealView<Exec> ghost;
  detail::RealView<Exec> dst;
  std::size_t stride;
  int extent;
  bool split;
  FaceRule rule;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
    const std::size_t ext = static_cast<std::size_t>(extent);
    const std::size_t axis_index = (i / stride) % ext;
    double next = 0.0;
    if (axis_index + 1 < ext) {
      next = src(i + stride);
    } else if (split) {
      next = ghost((i / (stride * ext)) * stride + i % stride);
    } else {
      next = src(i - axis_index * stride);
    }
    dst(i) = faceConductance(src(i), next, rule);
  }
};

template <class Exec>
struct ThermalPolarization {
  detail::ConstRealView<Exec> conductivity;
  detail::ConstRealView<Exec> gradient;
  detail::RealView<Exec> dst;
  double reference;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
    dst(i) = (conductivity(i) - reference) * gradient(i);
  }
};

template <class Exec>
struct CurrentSum {
  detail::ConstRealView<Exec> l;
  detail::ConstRealView<Exec> e;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, double& s) const {
    s += l(i) * e(i);
  }
};

template <class Exec>
struct AnisotropicPolarization {
  Kokkos::Array<detail::ConstRealView<Exec>, 6> k;
  Kokkos::Array<detail::ConstRealView<Exec>, 3> eps;
  Kokkos::Array<detail::RealView<Exec>, 3> p;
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

template <class Exec>
struct AnisotropicCurrentSum {
  using value_type = double[];
  int value_count = 3;
  Kokkos::Array<detail::ConstRealView<Exec>, 6> k;
  Kokkos::Array<detail::ConstRealView<Exec>, 3> eps;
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

template <class Exec>
struct AnisotropicSpdCheck {
  Kokkos::Array<detail::ConstRealView<Exec>, 6> k;
  std::size_t n_in;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i,
                                         std::size_t& min_bad) const {
    const bool ok = (n_in == 3)
        ? spd2x2(k[0](i), k[1](i), k[2](i))
        : spd3x3(k[0](i), k[1](i), k[2](i), k[3](i), k[4](i), k[5](i));
    if (!ok && i < min_bad) {
      min_bad = i;
    }
  }
};

template <class Exec>
struct AnisotropicEigMinMax {
  Kokkos::Array<detail::ConstRealView<Exec>, 6> k;
  std::size_t n_in;
  int d;
  KOKKOS_INLINE_FUNCTION void operator()(
      std::size_t i, Kokkos::MinMaxScalar<double>& mm) const {
    double emin = 0.0, emax = 0.0;
    anisoVoxelEigs<Exec>(k, n_in, d, i, emin, emax);
    if (emin < mm.min_val) mm.min_val = emin;
    if (emax > mm.max_val) mm.max_val = emax;
  }
};

template <class Exec>
struct FieldDiff {
  detail::ConstRealView<Exec> g;
  detail::ConstRealView<Exec> x;
  detail::RealView<Exec> f;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
    f(i) = g(i) - x(i);
  }
};

/// The AA(m) history depth (D7: five residual pairs is the design default).
constexpr int kAndersonM = 5;

/// A01 (the 2026-11-09 audit): the monitor is evaluated BEFORE the projection
/// (`applyOperatorWithEMode()`), so the iterate at `it == 0` is the
/// CALLER's seed. A seed can be divergence-free yet carry a wrong mean or a
/// curl-incompatible mode: `eta <= eta_tol` alone is then not sufficient.
/// The convergence exit is therefore permitted only from the first PROJECTED
/// iterate. A genuinely converged seed costs one extra iteration; the
/// converged answer is unchanged.
constexpr int kFirstProjectedIteration = 1;

/// MPI tag of the "first slice of my slab" ring shift (see computeFaces).
constexpr int kTagFirstSlice = 102;

template <class Exec>
void checkFieldsImpl(const detail::CellFft& fft,
                     const std::vector<Field<double>>& fields, int count) {
  for (int a = 0; a < count; ++a) {
    fft.checkIterate(fields[static_cast<std::size_t>(a)], "gradient", a);
    detail::FieldAccess::check<Exec>(fields[static_cast<std::size_t>(a)]);
  }
}

template <class Exec>
std::pair<std::string, std::array<double, 2>> validateAndMinmaxScalarImpl(
    const Field<double>& voxels) {
  detail::FieldAccess::check<Exec>(voxels);
  std::array<double, 2> mm{std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()};
  const std::size_t n = voxels.size();
  if (n == 0) {
    return {"", mm};
  }
  const detail::ConstRealView<Exec> v =
      detail::FieldAccess::view<Exec>(voxels, true);
  const Exec exec;
  std::size_t first_bad = n;
  Kokkos::parallel_reduce(
      "ThermalCell::first_bad_voxel",
      detail::RangePolicy<Exec>(exec, 0, n),
      FirstBadVoxel<Exec>{v},
      Kokkos::Min<std::size_t>(first_bad));
  if (first_bad < n) {
    int i = 0, j = 0, k = 0;
    decodeCoords(first_bad, voxels.extent(0), voxels.extent(1), i, j, k);
    const double value = readScalarAt<Exec>(v, first_bad);
    return {"ThermalCell: lambda_voxels(" + std::to_string(i) + ", " +
                std::to_string(j) + ", " + std::to_string(k) + ") = " +
                std::to_string(value) +
                " is not positive and finite (a non-physical conductivity "
                "is a loud refusal, not a NaN that propagates into lambda*)",
            mm};
  }
  Kokkos::MinMaxScalar<double> limits{};
  Kokkos::parallel_reduce(
      "ThermalCell::scalar_minmax",
      detail::RangePolicy<Exec>(exec, 0, n),
      KOKKOS_LAMBDA(std::size_t idx, Kokkos::MinMaxScalar<double>& r) {
        const double val = v(idx);
        if (val < r.min_val) r.min_val = val;
        if (val > r.max_val) r.max_val = val;
      },
      Kokkos::MinMax<double>(limits));
  mm[0] = limits.min_val;
  mm[1] = limits.max_val;
  return {"", mm};
}

template <class Exec>
void validateAndMinmaxAnisoImpl(
    const std::vector<Field<double>>& kappa, int d, bool need_eigs,
    std::string& local_err, double& local_min, double& local_max) {
  local_err.clear();
  local_min = std::numeric_limits<double>::infinity();
  local_max = -std::numeric_limits<double>::infinity();
  const std::size_t n_in = kappa.size();
  const std::size_t n_voxels = kappa[0].size();
  if (n_voxels == 0) {
    return;
  }
  Kokkos::Array<detail::ConstRealView<Exec>, 6> kv{};
  for (std::size_t c = 0; c < n_in; ++c) {
    detail::FieldAccess::check<Exec>(kappa[c]);
    kv[c] = detail::FieldAccess::view<Exec>(kappa[c], true);
  }
  const Exec exec;
  std::size_t first_bad = n_voxels;
  Kokkos::parallel_reduce(
      "aniso thermal spd check",
      detail::RangePolicy<Exec>(exec, 0, n_voxels),
      AnisotropicSpdCheck<Exec>{kv, n_in},
      Kokkos::Min<std::size_t>(first_bad));
  if (first_bad < n_voxels) {
    int i = 0, j = 0, k = 0;
    decodeCoords(first_bad, kappa[0].extent(0), kappa[0].extent(1), i, j, k);
    local_err = "ThermalCell: kappa_tensor(" + std::to_string(i) + ", " +
                std::to_string(j) + ", " + std::to_string(k) +
                ") is not finite and symmetric positive definite";
    return;
  }
  if (need_eigs) {
    Kokkos::MinMaxScalar<double> limits{};
    Kokkos::parallel_reduce(
        "aniso thermal eig minmax",
        detail::RangePolicy<Exec>(exec, 0, n_voxels),
        AnisotropicEigMinMax<Exec>{kv, n_in, d},
        Kokkos::MinMax<double>(limits));
    local_min = limits.min_val;
    local_max = limits.max_val;
  }
}

template <class Exec>
void computeFacesImpl(const Field<double>& voxels,
                        std::vector<Field<double>>& lambda_face,
                        int d, int nx, int ny, int nz,
                        const std::array<bool, 3>& axis_is_split,
                        const std::array<int, 3>& neighbor_minus,
                        const std::array<int, 3>& neighbor_plus,
                        FaceRule face_rule, void* mpi_comm,
                        FieldResidency residency) {
  std::unique_ptr<Field<double>> uploaded;
  if (voxels.residency() != residency) {
    uploaded = std::make_unique<Field<double>>("conductivity", nx, ny, nz,
                                               residency);
    uploaded->copyFrom(voxels);
  }
  const Field<double>& src_field = uploaded ? *uploaded : voxels;
  detail::FieldAccess::check<Exec>(src_field);
  const detail::ConstRealView<Exec> src =
      detail::FieldAccess::view<Exec>(src_field, true);

  const std::array<int, 3> shape{nx, ny, nz};
  const std::array<std::size_t, 3> strides{
      1, static_cast<std::size_t>(nx),
      static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny)};
  std::array<detail::RealView<Exec>, 3> ghosts;
  MPI_Comm comm = core::toMpiComm(mpi_comm);
  const Exec exec;

  for (int a = 0; a < d; ++a) {
    const std::size_t au = static_cast<std::size_t>(a);
    if (!axis_is_split[au]) {
      continue;
    }
    const std::size_t stride = strides[au];
    const int extent = shape[au];
    const std::size_t count =
        (extent > 0) ? (src.size() / static_cast<std::size_t>(extent)) : 0;
    core::collectiveGuard(mpi_comm, "ThermalCell: face packing", [&] {
      if (count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("face size exceeds an MPI count");
      }
    });
    detail::RealView<Exec> send("thermal first face", count);
    ghosts[au] = detail::RealView<Exec>("thermal plus face", count);
    if (count > 0) {
      Kokkos::parallel_for("thermal halo pack",
                           detail::RangePolicy<Exec>(exec, 0, count),
                           PackFirstFace<Exec>{src, send, stride, extent});
    }
    exec.fence();
    auto send_host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, send);
    auto recv_host = Kokkos::create_mirror_view(ghosts[au]);
    const int prev = neighbor_minus[au];
    const int next = neighbor_plus[au];
    const int n_face = static_cast<int>(count);
    MPI_Sendrecv(send_host.data(), n_face, MPI_DOUBLE, prev,
                 kTagFirstSlice + a, recv_host.data(), n_face, MPI_DOUBLE, next,
                 kTagFirstSlice + a, comm, MPI_STATUS_IGNORE);
    if (count > 0 && ghosts[au].data() != recv_host.data()) {
      Kokkos::deep_copy(ghosts[au], recv_host);
    }
  }

  const std::size_t n = src.size();
  for (int a = 0; a < d; ++a) {
    const std::size_t au = static_cast<std::size_t>(a);
    detail::FieldAccess::check<Exec>(lambda_face[au]);
    if (n > 0) {
      const detail::RealView<Exec> dst =
          detail::FieldAccess::view<Exec>(lambda_face[au], false);
      const std::size_t stride = strides[au];
      const int extent = shape[au];
      const bool split = axis_is_split[au];
      Kokkos::parallel_for(
          "thermal face conductivity", detail::RangePolicy<Exec>(exec, 0, n),
          FaceConductance<Exec>{src, ghosts[au], dst, stride, extent, split,
                                face_rule});
    }
    detail::FieldAccess::markWritten<Exec>(lambda_face[au]);
  }
}

template <class Exec>
void assemblePolarisationImpl(
    bool is_anisotropic, int d, double lambda0,
    const std::vector<Field<double>>& kappa_tensor,
    const std::vector<Field<double>>& lambda_face,
    const std::vector<Field<double>>& eps, std::vector<Field<double>>& P) {
  const std::size_t n = P[0].size();
  const Exec exec;
  if (is_anisotropic) {
    AnisotropicPolarization<Exec> op{};
    op.d = d;
    op.lambda0 = lambda0;
    for (std::size_t c = 0; c < kappa_tensor.size(); ++c) {
      detail::FieldAccess::check<Exec>(kappa_tensor[c]);
      op.k[c] = detail::FieldAccess::view<Exec>(kappa_tensor[c], true);
    }
    for (int a = 0; a < d; ++a) {
      const std::size_t au = static_cast<std::size_t>(a);
      detail::FieldAccess::check<Exec>(eps[au]);
      detail::FieldAccess::check<Exec>(P[au]);
      op.eps[au] = detail::FieldAccess::view<Exec>(eps[au], true);
      op.p[au] = detail::FieldAccess::view<Exec>(P[au], false);
    }
    if (n > 0) {
      Kokkos::parallel_for("anisotropic thermal polarization",
                           detail::RangePolicy<Exec>(exec, 0, n), op);
    }
    for (auto& field : P) {
      detail::FieldAccess::markWritten<Exec>(field);
    }
    return;
  }

  for (int a = 0; a < d; ++a) {
    const std::size_t au = static_cast<std::size_t>(a);
    detail::FieldAccess::check<Exec>(lambda_face[au]);
    detail::FieldAccess::check<Exec>(eps[au]);
    detail::FieldAccess::check<Exec>(P[au]);
    if (n > 0) {
      const detail::ConstRealView<Exec> conductivity =
          detail::FieldAccess::view<Exec>(lambda_face[au], true);
      const detail::ConstRealView<Exec> gradient =
          detail::FieldAccess::view<Exec>(eps[au], true);
      const detail::RealView<Exec> dst =
          detail::FieldAccess::view<Exec>(P[au], false);
      Kokkos::parallel_for(
          "thermal polarization", detail::RangePolicy<Exec>(exec, 0, n),
          ThermalPolarization<Exec>{conductivity, gradient, dst, lambda0});
    }
    detail::FieldAccess::markWritten<Exec>(P[au]);
  }
}

template <class Exec>
void localCurrentSumsImpl(bool is_anisotropic,
                             const std::vector<Field<double>>& kappa_tensor,
                             const std::vector<Field<double>>& lambda_face,
                             const std::vector<Field<double>>& eps, int d,
                             double* out) {
  for (int a = 0; a < 3; ++a) {
    out[a] = 0.0;
  }
  const std::size_t n_voxels = eps[0].size();
  if (n_voxels == 0) {
    return;
  }
  const Exec exec;
  if (is_anisotropic) {
    AnisotropicCurrentSum<Exec> sum_op{};
    sum_op.d = d;
    for (std::size_t c = 0; c < kappa_tensor.size(); ++c) {
      detail::FieldAccess::check<Exec>(kappa_tensor[c]);
      sum_op.k[c] = detail::FieldAccess::view<Exec>(kappa_tensor[c], true);
    }
    for (int a = 0; a < d; ++a) {
      const std::size_t au = static_cast<std::size_t>(a);
      detail::FieldAccess::check<Exec>(eps[au]);
      sum_op.eps[au] = detail::FieldAccess::view<Exec>(eps[au], true);
    }
    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> output(
        out, 3);
    Kokkos::parallel_reduce("thermal aniso mean current",
                            detail::RangePolicy<Exec>(exec, 0, n_voxels),
                            sum_op, output);
  } else {
    for (int a = 0; a < d; ++a) {
      const std::size_t au = static_cast<std::size_t>(a);
      detail::FieldAccess::check<Exec>(lambda_face[au]);
      detail::FieldAccess::check<Exec>(eps[au]);
      const detail::ConstRealView<Exec> l =
          detail::FieldAccess::view<Exec>(lambda_face[au], true);
      const detail::ConstRealView<Exec> e =
          detail::FieldAccess::view<Exec>(eps[au], true);
      Kokkos::parallel_reduce("thermal mean current",
                              detail::RangePolicy<Exec>(exec, 0, n_voxels),
                              CurrentSum<Exec>{l, e}, out[a]);
    }
  }
}

template <class Exec>
void computeFpResidualsImpl(const std::vector<Field<double>>& g_eps,
                               const std::vector<Field<double>>& eps,
                               std::vector<Field<double>>& fp_residual,
                               int d) {
  const Exec exec;
  for (int a = 0; a < d; ++a) {
    const std::size_t au = static_cast<std::size_t>(a);
    const std::size_t n = fp_residual[au].size();
    detail::FieldAccess::check<Exec>(g_eps[au]);
    detail::FieldAccess::check<Exec>(eps[au]);
    detail::FieldAccess::check<Exec>(fp_residual[au]);
    if (n > 0) {
      const detail::ConstRealView<Exec> g =
          detail::FieldAccess::view<Exec>(g_eps[au], true);
      const detail::ConstRealView<Exec> x =
          detail::FieldAccess::view<Exec>(eps[au], true);
      const detail::RealView<Exec> f =
          detail::FieldAccess::view<Exec>(fp_residual[au], false);
      Kokkos::parallel_for("ThermalCell::fp_residual",
                           detail::RangePolicy<Exec>(exec, 0, n),
                           FieldDiff<Exec>{g, x, f});
    }
    detail::FieldAccess::markWritten<Exec>(fp_residual[au]);
  }
}

/**
 * \brief Verify that all ranks agree on whether lambda_ref is NaN (auto) or explicit.
 *
 * \param lambda_ref Caller-supplied reference conductivity (NaN for midpoint auto).
 * \param comm       MPI communicator shared across ranks.
 * \throws std::invalid_argument If some ranks pass NaN and others pass an explicit value.
 */
void checkLambdaRefAutoAgreement(double lambda_ref, MPI_Comm comm) {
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
 * \param mpi_comm   Opaque communicator pointer for collectiveFailure.
 * \param comm       MPI communicator for MPI_Bcast.
 * \return Validated, rank-identical reference conductivity.
 * \throws std::invalid_argument If non-positive, non-finite, or mismatched across ranks.
 */
double validateExplicitLambdaRef(double lambda_ref, void* mpi_comm,
                                    MPI_Comm comm) {
  const std::string refusal = core::collectiveFailure(
      lambda_ref > 0.0 && std::isfinite(lambda_ref),
      "ThermalCell: lambda_ref must be positive and finite", mpi_comm);
  if (!refusal.empty()) {
    throw std::invalid_argument(refusal);
  }
  double root_ref = lambda_ref;
  MPI_Bcast(&root_ref, 1, MPI_DOUBLE, 0, comm);
  const std::string mismatch = core::collectiveFailure(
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
      Lx_(grid.Lx),
      Ly_(grid.Ly),
      Lz_(grid.Lz),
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
  MPI_Comm comm = core::toMpiComm(mpi_comm_);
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
  const auto s_low = fft_->spectralOrigin();
  const auto real = fft_->realShape();
  const auto spectral = fft_->spectralShape();
  const auto residency = fft_->residency();
  nx_ = real[0]; ny_ = real[1]; nz_ = real[2];
  sx_ = spectral[0]; sy_ = spectral[1]; sz_ = spectral[2];

  // The conductivity must be exactly this rank's slab: a field built on the
  // global grid would be silently misindexed at np > 1. The check reads THIS
  // rank's extents, so a refusal is coordinated BEFORE the first reduction
  // below (globalMinmax): pre-fix, one rank threw while its peers walked
  // into the reduction (the 2026-11-09 audit, A03).
  core::collectiveGuard(mpi_comm_, "ThermalCell", [&] {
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
    if (residency == FieldResidency::Host) {
      detail::FieldAccess::check<detail::HostExec>(lambda_voxels);
    } else {
      detail::dispatchExec(execOf(lambda_voxels.residency()), [&](auto tag) {
        detail::FieldAccess::check<typename decltype(tag)::type>(lambda_voxels);
      });
    }
  });

  // A05 (the 2026-11-09 audit): refuse a non-physical conductivity voxel
  // BEFORE the first reduction (globalMinmax). The scan reads THIS rank's
  // data, so the verdict is reduced through core::collectiveFailure and
  // every rank throws the SAME std::invalid_argument. It runs
  // unconditionally: an explicit positive lambda_ref does not make a
  // negative, zero or NaN voxel physical.
  auto [local_bad_lambda, mm] = detail::dispatchExec(
      execOf(lambda_voxels.residency()), [&](auto tag) {
        return validateAndMinmaxScalarImpl<typename decltype(tag)::type>(
            lambda_voxels);
      });
  const std::string lambda_refusal = core::collectiveFailure(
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
  checkLambdaRefAutoAgreement(lambda_ref, comm);
  if (std::isnan(lambda_ref)) {
    lambda0_ = 0.5 * (mm[0] + mm[1]);
    if (!(lambda0_ > 0.0) || !std::isfinite(lambda0_)) {
      throw std::invalid_argument(
          "ThermalCell: the midpoint of the field's extremes is not positive "
          "and finite; pass an explicit lambda_ref");
    }
  } else {
    lambda0_ = validateExplicitLambdaRef(lambda_ref, mpi_comm_, comm);
  }

  green_op_ = std::make_unique<GreenOperator>(sx_, sy_, sz_, g, d_, kind_,
                                               lambda0_, fft_->halfAxis(), residency);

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

  computeFaces(lambda_voxels);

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
      Lx_(grid.Lx),
      Ly_(grid.Ly),
      Lz_(grid.Lz),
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
  MPI_Comm comm = core::toMpiComm(mpi_comm_);
  MPI_Comm_rank(comm, &my_rank_);
  MPI_Comm_size(comm, &n_ranks_);

  fft_ = std::make_unique<detail::CellFft>(fft_kind, std::array{Nx_, Ny_, Nz_},
                                           mpi_comm_, execution, transport);
  const auto s_low = fft_->spectralOrigin();
  const auto real = fft_->realShape();
  const auto spectral = fft_->spectralShape();
  const auto residency = fft_->residency();
  nx_ = real[0]; ny_ = real[1]; nz_ = real[2];
  sx_ = spectral[0]; sy_ = spectral[1]; sz_ = spectral[2];

  core::collectiveGuard(mpi_comm_, "ThermalCell", [&] {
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
      if (residency == FieldResidency::Host) {
        detail::FieldAccess::check<detail::HostExec>(f);
      } else {
        detail::dispatchExec(execOf(f.residency()), [&](auto tag) {
          detail::FieldAccess::check<typename decltype(tag)::type>(f);
        });
      }
    }
  });

  checkLambdaRefAutoAgreement(lambda_ref, comm);

  bool all_same_as_target = true;
  for (const auto& f : kappa_tensor) {
    if (f.residency() != residency) {
      all_same_as_target = false;
      break;
    }
  }
  std::vector<Field<double>> staged_in;
  if (!all_same_as_target) {
    staged_in.reserve(kappa_tensor.size());
    for (std::size_t c = 0; c < kappa_tensor.size(); ++c) {
      staged_in.emplace_back("kappa_in_" + std::to_string(c), nx_, ny_, nz_,
                             residency);
      staged_in.back().copyFrom(kappa_tensor[c]);
    }
  }
  const std::vector<Field<double>>& validated_in =
      all_same_as_target ? kappa_tensor : staged_in;

  std::string local_err;
  double local_min = std::numeric_limits<double>::infinity();
  double local_max = -std::numeric_limits<double>::infinity();
  const bool need_eigs = std::isnan(lambda_ref);
  detail::dispatchExec(execOf(residency), [&](auto tag) {
    validateAndMinmaxAnisoImpl<typename decltype(tag)::type>(
        validated_in, d_, need_eigs, local_err, local_min, local_max);
  });
  const std::string refusal =
      core::collectiveFailure(local_err.empty(), local_err, mpi_comm_);
  if (!refusal.empty()) {
    throw std::invalid_argument(refusal);
  }

  if (need_eigs) {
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
    lambda0_ = validateExplicitLambdaRef(lambda_ref, mpi_comm_, comm);
  }

  const std::size_t n_in = kappa_tensor.size();
  if (!staged_in.empty()) {
    if (d_ == 2) {
      kappa_tensor_.push_back(std::move(staged_in[0]));
      kappa_tensor_.push_back(std::move(staged_in[1]));
      kappa_tensor_.push_back(std::move(staged_in[n_in == 3 ? 2 : 3]));
    } else {
      kappa_tensor_ = std::move(staged_in);
    }
  } else if (d_ == 2) {
    const std::size_t idx[3] = {0, 1, (n_in == 3) ? 2u : 3u};
    kappa_tensor_.reserve(3);
    for (int c = 0; c < 3; ++c) {
      kappa_tensor_.emplace_back("kappa_" + std::to_string(c), nx_, ny_, nz_,
                                 residency);
      kappa_tensor_.back().copyFrom(kappa_tensor[idx[c]]);
    }
  } else {
    kappa_tensor_.reserve(6);
    for (std::size_t c = 0; c < 6; ++c) {
      kappa_tensor_.emplace_back("kappa_" + std::to_string(c), nx_, ny_, nz_,
                                 residency);
      kappa_tensor_.back().copyFrom(kappa_tensor[c]);
    }
  }

  const SpectralGrid g(Nx_, Ny_, Nz_, grid.Lx, grid.Ly, grid.Lz, s_low[0],
                       s_low[1], s_low[2]);
  green_op_ = std::make_unique<GreenOperator>(sx_, sy_, sz_, g, d_, kind_,
                                               lambda0_, fft_->halfAxis(), residency);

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
void ThermalCell::setAppliedGradient(const std::array<double, 3>& E) {
  const int loaded_axis = alouette::core::cell::unitLoadIndex(
      E.data(), 3, "ThermalCell::setAppliedGradient");
  if (loaded_axis >= d_) {
    throw std::invalid_argument(
        "ThermalCell::setAppliedGradient: the loaded component is outside "
        "this d-dimensional cell");
  }
  applied_j_ = loaded_axis;
  E_ = E;

  core::collectiveGuard(mpi_comm_, "ThermalCell::setAppliedGradient", [&] {
    detail::dispatchExec(execOf(fft_->residency()), [&](auto tag) {
      checkFieldsImpl<typename decltype(tag)::type>(*fft_, eps_, d_);
    });
  });

  // Reset the iterate to eps = E, and re-establish the invariant
  // eps_hat = FFT(eps) with the d forward transforms: write the component
  // first, then transform it.
  for (int a = 0; a < d_; ++a) {
    const std::size_t au = static_cast<std::size_t>(a);
    detail::FieldOps::fill(eps_[au], E_[au]);
  }
  forwardDim(*fft_, eps_, eps_hat_, d_);

  // The mixed sequence is load-specific: a fresh load must not inherit the
  // previous load's history.
  if (anderson_) {
    anderson_->reset();
  }
}

/**
 * \brief Set an arbitrary macroscopic gradient, optionally warm-starting.
 *
 * Parameter documentation lives on the declaration in ThermalCell.h.
 */
void ThermalCell::setMacroGradient(const std::array<double, 3>& E,
                                   bool reset_iterate) {
  for (int a = 0; a < 3; ++a) {
    const double val = E[static_cast<std::size_t>(a)];
    if (!std::isfinite(val)) {
      throw std::invalid_argument(
          "ThermalCell::setMacroGradient: gradient component " +
          std::to_string(a) + " must be finite");
    }
    if (a >= d_ && val != 0.0) {
      throw std::invalid_argument(
          "ThermalCell::setMacroGradient: inactive axis " +
          std::to_string(a) + " must be 0.0");
    }
  }
  // Any valid column index lets solve() run; effective() is not meaningful
  // for a general load (documented on the declaration).
  applied_j_ = 0;
  E_ = E;

  if (reset_iterate) {
    core::collectiveGuard(mpi_comm_, "ThermalCell::setMacroGradient", [&] {
      detail::dispatchExec(execOf(fft_->residency()), [&](auto tag) {
        checkFieldsImpl<typename decltype(tag)::type>(*fft_, eps_, d_);
      });
    });
    for (int a = 0; a < d_; ++a) {
      const std::size_t au = static_cast<std::size_t>(a);
      detail::FieldOps::fill(eps_[au], E_[au]);
    }
    forwardDim(*fft_, eps_, eps_hat_, d_);
  }
  if (anderson_) {
    anderson_->reset();
  }
}

/**
 * \brief Replace the voxel conductivity, then refresh lambda0, the Green
 *        operator and the face conductances.
 *
 * Parameter documentation lives on the declaration in ThermalCell.h. The
 * validation and reduction sequence mirrors the scalar constructor so every
 * rank executes the same collectives.
 */
void ThermalCell::updateConductivity(const Field<double>& lambda_voxels,
                                     double lambda_ref) {
  if (is_anisotropic_) {
    throw std::invalid_argument(
        "ThermalCell::updateConductivity: not supported on an anisotropic "
        "ThermalCell");
  }
  MPI_Comm comm = core::toMpiComm(mpi_comm_);
  const auto residency = fft_->residency();

  core::collectiveGuard(mpi_comm_, "ThermalCell::updateConductivity", [&] {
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
    detail::dispatchExec(execOf(lambda_voxels.residency()), [&](auto tag) {
      detail::FieldAccess::check<typename decltype(tag)::type>(lambda_voxels);
    });
  });

  auto [local_bad_lambda, mm] = detail::dispatchExec(
      execOf(lambda_voxels.residency()), [&](auto tag) {
        return validateAndMinmaxScalarImpl<typename decltype(tag)::type>(
            lambda_voxels);
      });
  const std::string lambda_refusal = core::collectiveFailure(
      local_bad_lambda.empty(), local_bad_lambda, mpi_comm_);
  if (!lambda_refusal.empty()) {
    throw std::invalid_argument(lambda_refusal);
  }

  double packed[2] = {mm[0], -mm[1]};
  MPI_Allreduce(MPI_IN_PLACE, packed, 2, MPI_DOUBLE, MPI_MIN, comm);
  mm[0] = packed[0];
  mm[1] = -packed[1];
  checkLambdaRefAutoAgreement(lambda_ref, comm);
  double new_lambda0 = 0.0;
  if (std::isnan(lambda_ref)) {
    new_lambda0 = 0.5 * (mm[0] + mm[1]);
    if (!(new_lambda0 > 0.0) || !std::isfinite(new_lambda0)) {
      throw std::invalid_argument(
          "ThermalCell::updateConductivity: the midpoint of the field's "
          "extremes is not positive and finite; pass an explicit lambda_ref");
    }
  } else {
    new_lambda0 = validateExplicitLambdaRef(lambda_ref, mpi_comm_, comm);
  }
  lambda0_ = new_lambda0;

  const auto s_low = fft_->spectralOrigin();
  const SpectralGrid g(Nx_, Ny_, Nz_, Lx_, Ly_, Lz_, s_low[0], s_low[1],
                       s_low[2]);
  green_op_ = std::make_unique<GreenOperator>(
      sx_, sy_, sz_, g, d_, kind_, lambda0_, fft_->halfAxis(), residency);

  computeFaces(lambda_voxels);

  if (anderson_) {
    anderson_->reset();
  }
}

/**
 * \brief Inclusive global low corner of this rank's real slab.
 * \return The backend inbox origin.
 */
std::array<int, 3> ThermalCell::localLow() const { return fft_->origin(); }

/**
 * \brief Inclusive global high corner of this rank's real slab.
 * \return The origin plus the local extents minus one.
 */
std::array<int, 3> ThermalCell::localHigh() const {
  const auto low = fft_->origin();
  return {low[0] + nx_ - 1, low[1] + ny_ - 1, low[2] + nz_ - 1};
}

/**
 * \brief The local heat-flux component of the current iterate.
 *
 * Parameter documentation lives on the declaration in ThermalCell.h.
 */
Field<double> ThermalCell::flux(int axis) const {
  if (axis < 0 || axis >= d_) {
    throw std::invalid_argument(
        "ThermalCell::flux: axis out of range for a " + std::to_string(d_) +
        "-dimensional cell");
  }
  const bool on_host = (fft_->residency() == FieldResidency::Host);
  // Host view of a solver field: the field itself on Host, a staged copy
  // otherwise (the staged copies live in `staged`).
  std::vector<Field<double>> staged;
  staged.reserve(9);
  auto hostOf = [&](const Field<double>& f) -> const Field<double>& {
    if (on_host) {
      return f;
    }
    staged.emplace_back("thermal_flux_staging", nx_, ny_, nz_);
    staged.back().copyFrom(f);
    return staged.back();
  };

  Field<double> out("thermal_flux_" + std::to_string(axis), nx_, ny_, nz_);
  const auto au = static_cast<std::size_t>(axis);
  if (!is_anisotropic_) {
    const Field<double>& lf = hostOf(lambda_face_[au]);
    const Field<double>& e = hostOf(eps_[au]);
    for (int k = 0; k < nz_; ++k) {
      for (int j = 0; j < ny_; ++j) {
        for (int i = 0; i < nx_; ++i) {
          out.host(i, j, k) = lf.host(i, j, k) * e.host(i, j, k);
        }
      }
    }
    return out;
  }

  // Stored tensor layout: 2D (xx, yy, xy); 3D (xx, yy, zz, xy, xz, yz).
  static constexpr int kIdx2[2][2] = {{0, 2}, {2, 1}};
  static constexpr int kIdx3[3][3] = {{0, 3, 4}, {3, 1, 5}, {4, 5, 2}};
  std::vector<const Field<double>*> kcomp(static_cast<std::size_t>(d_));
  std::vector<const Field<double>*> ecomp(static_cast<std::size_t>(d_));
  for (int b = 0; b < d_; ++b) {
    const int kc = (d_ == 2) ? kIdx2[axis][b] : kIdx3[axis][b];
    kcomp[static_cast<std::size_t>(b)] =
        &hostOf(kappa_tensor_[static_cast<std::size_t>(kc)]);
  }
  for (int b = 0; b < d_; ++b) {
    ecomp[static_cast<std::size_t>(b)] =
        &hostOf(eps_[static_cast<std::size_t>(b)]);
  }
  for (int k = 0; k < nz_; ++k) {
    for (int j = 0; j < ny_; ++j) {
      for (int i = 0; i < nx_; ++i) {
        double s = 0.0;
        for (int b = 0; b < d_; ++b) {
          const auto bu = static_cast<std::size_t>(b);
          s += kcomp[bu]->host(i, j, k) * ecomp[bu]->host(i, j, k);
        }
        out.host(i, j, k) = s;
      }
    }
  }
  return out;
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
  iterations_ = 0;
  residual_ = std::numeric_limits<double>::infinity();
  if (applied_j_ < 0) {
    throw std::runtime_error(
        "ThermalCell::solve: no applied gradient -- call "
        "setAppliedGradient() first");
  }
  MPI_Comm comm = core::toMpiComm(mpi_comm_);
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);

  core::collectiveGuard(mpi_comm_, "ThermalCell::solve", [&] {
    detail::dispatchExec(execOf(fft_->residency()), [&](auto tag) {
      checkFieldsImpl<typename decltype(tag)::type>(*fft_, eps_, d_);
    });
  });
  // The iterate is writable through gradient(int): a caller that perturbed it
  // (the checks' noisy initial condition) leaves eps_hat_ stale -- it is still
  // the transform of the PRE-perturbation iterate, and the first monitor
  // reading would then mix two different states. Re-establish the invariant
  // defensively (d forward transforms, once per solve): the monitor and the
  // polarisation must describe one and the same iterate.
  forwardDim(*fft_, eps_, eps_hat_, d_);

  for (int it = 0; it < max_iter; ++it) {
    assemblePolarisation();
    runFftPair();

    // ---- the monitor (Willot 2014's eta_1, L2 form) -----------------------
    // ||div J||_2 / ||<J>||_2, evaluated from the (eps_hat, P_hat) pair of the
    // CURRENT iterate; the residual symbols live in the GreenOperator, so the
    // monitor is independent of the operator kind. Every reduction is global
    // (house rule 8).
    double packed[4] = {0.0, 0.0, 0.0, 0.0};
    packed[0] = green_op_->residualNorm2Local(eps_hat_, P_hat_);
    localCurrentSums(packed + 1);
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
      computeLambdaStarAndMeanCurrent();
      return true;
    }

    // The inverse half of the FFT pair: the Green operator application (the
    // forward half ran in runFftPair), the E-mode injection at k = 0, then
    // the transform back into the candidate next iterate.
    applyOperatorWithEMode();

    if (anderson_) {
      inverseDim(*fft_, eps_hat_, g_eps_, d_);
      detail::dispatchExec(execOf(fft_->residency()), [&](auto tag) {
        computeFpResidualsImpl<typename decltype(tag)::type>(
            g_eps_, eps_, fp_residual_, d_);
      });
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
      forwardDim(*fft_, eps_, eps_hat_, d_);
    } else {
      // The inverse re-establishes the invariant for free: eps is IFFT of the
      // transformed state, exactly.
      inverseDim(*fft_, eps_hat_, eps_, d_);
    }
  }

  // Budget exhausted: still report what the final iterate gives (best effort).
  //
  // A02 (the 2026-11-09 audit): `residual_` is the monitor value measured
  // BEFORE the last `applyOperatorWithEMode()` update. It is NOT the
  // residual of the field returned here, and `residual()` must not be read
  // that way: the monitor is only ever valid for the iterate it measured,
  // which is the documented M4 convention. The lambda* and the mean current
  // below DO describe the returned iterate.
  computeLambdaStarAndMeanCurrent();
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
 * \brief Exchange the one-layer +a ghost slice along every split axis and
 *        build the per-axis face conductances (construction-time).
 *
 * \param voxels The voxel conductivity field (this rank's local slab).
 */
void ThermalCell::computeFaces(const Field<double>& voxels) {
  const FieldResidency residency = fft_->residency();
  detail::dispatchExec(execOf(residency), [&](auto tag) {
    computeFacesImpl<typename decltype(tag)::type>(
        voxels, lambda_face_, d_, nx_, ny_, nz_, axis_is_split_,
        neighbor_minus_, neighbor_plus_, face_rule_, mpi_comm_, residency);
  });
}

/**
 * \brief Assemble the real-space polarisation pointwise (one pass per iteration).
 */
void ThermalCell::assemblePolarisation() {
  detail::dispatchExec(execOf(fft_->residency()), [&](auto tag) {
    assemblePolarisationImpl<typename decltype(tag)::type>(
        is_anisotropic_, d_, lambda0_, kappa_tensor_, lambda_face_, eps_, P_);
  });
}

/**
 * \brief Apply the Green operator and pin the k = 0 mode to the applied load.
 *
 * `eps_hat_ <- -G_op * P_hat` (the operator zeroes k = 0 itself), then the
 * E-mode: the unique rank whose box starts at the global origin sets the DC
 * mode to `Ntot * E`. Under the unnormalised forward transform the DC value of
 * the real field is `eps_hat(0)/Ntot`, so this is exactly `<eps> = E`.
 */
void ThermalCell::applyOperatorWithEMode() {
  green_op_->applyOperator(P_hat_, eps_hat_);

  // The OUTBOX low corner: it is the low corner of the spectral buffers, and
  // mode (0,0,0) lives in the box that starts at the global origin. It
  // equals the inbox one under the D2 invariant (x is never split).
  const auto low = fft_->spectralOrigin();
  if (low != std::array{0, 0, 0}) {
    return;
  }
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);
  for (int a = 0; a < d_; ++a) {
    const std::size_t au = static_cast<std::size_t>(a);
    if (eps_hat_[au].size() > 0) {
      detail::FieldOps::setDc(eps_hat_[au], ntot * E_[au]);
    }
  }
}

/**
 * \brief The forward half of the per-iteration FFT pair: `P_hat = FFT(P)` for
 *        every axis.
 *
 * The inverse half is driven by solve(), which chooses its destination (the
 * iterate directly, or the Anderson candidate `g`) and re-establishes the
 * eps/eps_hat invariant afterwards.
 */
void ThermalCell::runFftPair() {
  forwardDim(*fft_, P_, P_hat_, d_);
}

/**
 * \brief Recompute the mean currents from the final iterate and write the
 *        effective-conductivity column of the last applied load.
 *
 * solve() writes exactly one column: row `i` of column `applied_j_` becomes
 * `<J_i>`. The other columns are left as an earlier solve left them (the
 * caller fills the matrix by sweeping the loads; the header documents that).
 */
void ThermalCell::computeLambdaStarAndMeanCurrent() {
  const auto jmean = meanCurrents();
  for (int a = 0; a < 3; ++a) {
    mean_current_[a] = jmean[a];
  }
  for (int i = 0; i < d_; ++i) {
    lambda_star_[i * 3 + applied_j_] = mean_current_[i];
  }
}

void ThermalCell::localCurrentSums(double* out) const {
  detail::dispatchExec(execOf(fft_->residency()), [&](auto tag) {
    localCurrentSumsImpl<typename decltype(tag)::type>(
        is_anisotropic_, kappa_tensor_, lambda_face_, eps_, d_, out);
  });
}

std::array<double, 3> ThermalCell::meanCurrents() const {
  MPI_Comm comm = core::toMpiComm(mpi_comm_);
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);
  std::array<double, 3> sum{};
  localCurrentSums(sum.data());
  MPI_Allreduce(MPI_IN_PLACE, sum.data(), d_, MPI_DOUBLE, MPI_SUM, comm);
  for (int a = 0; a < d_; ++a) {
    sum[static_cast<std::size_t>(a)] /= ntot;
  }
  return sum;
}

}  // namespace thermal
}  // namespace homogenization
}  // namespace alouette
