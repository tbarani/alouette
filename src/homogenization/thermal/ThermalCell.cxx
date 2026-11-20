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
#include "../../core/FieldOps.h"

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

#ifdef ALOUETTE_HAVE_GPU
using detail::FieldOps;
using Range = Kokkos::RangePolicy<Kokkos::Cuda, Kokkos::IndexType<std::size_t>>;
using Real = Kokkos::View<double*, Kokkos::CudaSpace>;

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

/// MPI tag of the "last slice of my slab" ring shift (see exchange_halo).
constexpr int kTagLastSlice = 101;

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

/**
 * \brief The global mean currents `<J_i> = <lambda_face_i * eps_i>`.
 *
 * The elementwise product and the reduction are delegated to
 * `core::cell::global_mean_product`, which keeps the original serial loop
 * (k, then j, then i) and one `MPI_Allreduce` per axis: house rule 8 forbids
 * per-rank sums, and a `Runtime::for_each_3d` (a Kokkos parallel loop on an
 * OpenMP host build) would race on the accumulator. The wrapper itself keeps
 * its MPI_Comm signature and its 3-component shape for the two call sites.
 *
 * \param lambda_face Per-axis face conductances (local slab).
 * \param eps         Per-axis iterate (local slab, same shape).
 * \param d           Number of axes (2 or 3).
 * \param ntot        Global cell count `Nx*Ny*Nz`, as a double.
 * \param comm        The communicator to reduce over.
 * \return `<J_0>, <J_1>, <J_2>`; entries at or beyond `d` are 0.
 */
std::array<double, 3> global_mean_currents(
    const std::vector<Field<double>>& lambda_face,
    const std::vector<Field<double>>& eps, int d, double ntot, MPI_Comm comm) {
  std::array<double, 3> out{0.0, 0.0, 0.0};
  // The sanctioned MPI_Comm <-> void* boundary, in reverse (CellSupport.h):
  // the helper owns the reduction, this wrapper only adapts the call.
  void* const opaque_comm = reinterpret_cast<void*>(comm);
  for (int a = 0; a < d; ++a) {
    const std::size_t au = static_cast<std::size_t>(a);
    out[au] = alouette::core::cell::global_mean_product(
        lambda_face[au], eps[au], opaque_comm, ntot);
  }
  return out;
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
 *         a lambda_voxels slab mismatch, a non-positive/-finite reference
 *         (explicit or midpoint), or a multi-axis decomposition (v1).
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
      split_axis_(-1) {
  if (mpi_comm_ == nullptr) {
    throw std::invalid_argument("ThermalCell: mpi_comm must not be null");
  }
  if (Nx_ <= 0 || Ny_ <= 0 || Nz_ <= 0) {
    throw std::invalid_argument("ThermalCell: grid extents must be positive");
  }
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(mpi_comm_);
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
    else if (lambda_voxels.residency() == FieldResidency::Cuda) FieldOps::check(lambda_voxels);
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
  std::array<double, 2> mm{};
#ifdef ALOUETTE_HAVE_GPU
  if (lambda_voxels.residency() == FieldResidency::Cuda) {
    mm = FieldOps::positive_extrema(lambda_voxels);
    if (!(mm[0] > 0.0)) local_bad_lambda = "ThermalCell: non-physical CUDA conductivity voxel";
  } else
#endif
    local_bad_lambda = first_non_physical_voxel(lambda_voxels);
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
  // the caller pinned one. Both extents are GLOBAL reductions (in the
  // core::cell helper): a rank-local midpoint would differ from rank to rank
  // and the operator would not be one operator anymore.
  if (lambda_voxels.residency() == FieldResidency::Host) {
    mm = alouette::core::cell::global_minmax(lambda_voxels, mpi_comm_);
  } else {
    MPI_Allreduce(MPI_IN_PLACE, mm.data(), 1, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(MPI_IN_PLACE, mm.data() + 1, 1, MPI_DOUBLE, MPI_MAX, comm);
  }
  if (std::isnan(lambda_ref)) {
    lambda0_ = 0.5 * (mm[0] + mm[1]);
    if (!(lambda0_ > 0.0) || !std::isfinite(lambda0_)) {
      throw std::invalid_argument(
          "ThermalCell: the midpoint of the field's extremes is not positive "
          "and finite; pass an explicit lambda_ref");
    }
  } else {
    if (!(lambda_ref > 0.0) || !std::isfinite(lambda_ref)) {
      throw std::invalid_argument(
          "ThermalCell: lambda_ref must be positive and finite");
    }
    lambda0_ = lambda_ref;
  }

  green_op_ = std::make_unique<GreenOperator>(sx_, sy_, sz_, g, d_, kind_,
                                               lambda0_, fft_->half_axis(), residency);

  // Split-axis detection (D9). The offsets above are THIS rank's; their
  // maximum over the communicator names the axes the decomposition spans.
  // v1 halos along one axis only, so more than one split axis is refused
  // rather than silently haloed incompletely.
  int offset[3] = {low[0], low[1], low[2]};
  int offset_max[3] = {0, 0, 0};
  for (int a = 0; a < 3; ++a) {
    MPI_Allreduce(&offset[a], &offset_max[a], 1, MPI_INT, MPI_MAX, comm);
  }
  int n_split_axes = 0;
  for (int a = 0; a < d_; ++a) {
    if (offset_max[a] > 0) {
      ++n_split_axes;
      split_axis_ = a;
    }
  }
  if (n_split_axes > 1) {
    throw std::invalid_argument(
        "ThermalCell: v1 supports single-axis decompositions only (the "
        "face-precompute halo is single-axis; multi-axis is refused — see "
        "docs/DESIGN_M4_HOMOGENIZATION.md section 8, D9)");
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
  // along the other two. Only the split axis's pair is ever read; the others
  // are allocated so the per-axis indexing stays uniform.
  halo_plus_.reserve(d_);
  halo_minus_.reserve(d_);
  for (int a = 0; a < d_; ++a) {
    const int gx = (a == 0) ? 1 : nx_;
    const int gy = (a == 1) ? 1 : ny_;
    const int gz = (a == 2) ? 1 : nz_;
    const std::string tag = std::to_string(a);
    halo_plus_.push_back(
        std::make_unique<Field<double>>("halo_plus_" + tag, gx, gy, gz));
    halo_minus_.push_back(
        std::make_unique<Field<double>>("halo_minus_" + tag, gx, gy, gz));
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
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(mpi_comm_);
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);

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
    const double local_r2 = green_op_->residual_norm2_local(eps_hat_, P_hat_);
    double r2 = 0.0;
    MPI_Allreduce(&local_r2, &r2, 1, MPI_DOUBLE, MPI_SUM, comm);

    const auto jmean = mean_currents();
    for (int a = 0; a < 3; ++a) {
      mean_current_[a] = jmean[a];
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
 * \brief Exchange the one-layer ghost slices of the voxel conductivity along
 *        the split axis (construction-time, D9).
 *
 * The seed read here is the constructor's copy in `lambda_face_[0]` (all the
 * face fields are still identical at this point). One ring shift fills
 * `halo_minus_` with the previous rank's LAST slice; the other fills
 * `halo_plus_` with the next rank's FIRST slice. At np = 1 there is no halo
 * at all: every axis is fully local and the faces wrap within the slab.
 */
void ThermalCell::exchange_halo() {
  if (split_axis_ < 0 || n_ranks_ <= 1) {
    return;  // np = 1: no exchange, all axes are fully local
  }
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(mpi_comm_);
  const int axis = split_axis_;
  const int na = (axis == 0) ? nx_ : ((axis == 1) ? ny_ : nz_);
  const int n_face = (nx_ * ny_ * nz_) / na;
  const int nb_plus = (my_rank_ + 1) % n_ranks_;
  const int nb_minus = (my_rank_ - 1 + n_ranks_) % n_ranks_;

  // The construction-time seed (see the constructor).
  const Field<double>& src = lambda_face_[0];

  std::vector<double> send_last(static_cast<std::size_t>(n_face));
  std::vector<double> recv_last(static_cast<std::size_t>(n_face));
  std::vector<double> send_first(static_cast<std::size_t>(n_face));
  std::vector<double> recv_first(static_cast<std::size_t>(n_face));
  pack_slice(src, axis, na - 1, send_last);
  pack_slice(src, axis, 0, send_first);

  // Two ring shifts, each a SYMMETRIC exchange (send to one neighbour,
  // receive from the other). That is the deadlock-free Sendrecv pattern: the
  // message a rank receives is the one its partner sends in the SAME call,
  // so all sends and receives pair up within one phase. Pairing the receives
  // across the two calls instead (send to and receive from the same neighbour
  // in one call) makes every rank's first call depend on its neighbour's
  // second call, which hangs once the messages outgrow the eager protocol.
  //
  //   shift 1: my LAST  -> neighbour+, neighbour-'s LAST  -> halo_minus_
  //   shift 2: my FIRST -> neighbour-, neighbour+'s FIRST -> halo_plus_
  MPI_Sendrecv(send_last.data(), n_face, MPI_DOUBLE, nb_plus, kTagLastSlice,
               recv_last.data(), n_face, MPI_DOUBLE, nb_minus, kTagLastSlice,
               comm, MPI_STATUS_IGNORE);
  MPI_Sendrecv(send_first.data(), n_face, MPI_DOUBLE, nb_minus, kTagFirstSlice,
               recv_first.data(), n_face, MPI_DOUBLE, nb_plus, kTagFirstSlice,
               comm, MPI_STATUS_IGNORE);

  unpack_ghost(recv_last, *halo_minus_[static_cast<std::size_t>(axis)]);
  unpack_ghost(recv_first, *halo_plus_[static_cast<std::size_t>(axis)]);
}

/**
 * \brief Build the per-axis face conductances from the voxel seed and the
 *        ghosts (construction-time, D2/D9).
 *
 * For every cell and axis, the face conductance is the rule applied to the
 * cell's value and its `+e_a` neighbour's. Along a non-split axis the local
 * extent IS the global extent, so the neighbour wraps periodically within the
 * slab; along the split axis the top edge reads `halo_plus_` (the next rank's
 * first slice). The lowest edge needs no ghost: it is the previous rank's face
 * to compute.
 */
void ThermalCell::compute_face_conductances() {
  // The source is a local deep copy of the seed: computing axis 0 in place
  // would corrupt the periodic wrap, whose LAST cell reads index 0 -- the
  // first cell overwritten.
  const Field<double> src = lambda_face_[0];
  for (int a = 0; a < d_; ++a) {
    Field<double>& dst = lambda_face_[static_cast<std::size_t>(a)];
    const int na = (a == 0) ? nx_ : ((a == 1) ? ny_ : nz_);
    for (int k = 0; k < nz_; ++k) {
      for (int j = 0; j < ny_; ++j) {
        for (int i = 0; i < nx_; ++i) {
          const double here = src.host(i, j, k);
          const int ia = (a == 0) ? i : ((a == 1) ? j : k);
          double next = 0.0;
          if (a == split_axis_ && ia + 1 == na) {
            // The +a neighbour crosses the slab boundary: the ghost holds
            // neighbour+'s first slice.
            const int gi = (a == 0) ? 0 : i;
            const int gj = (a == 1) ? 0 : j;
            const int gk = (a == 2) ? 0 : k;
            next = halo_plus_[static_cast<std::size_t>(a)]->host(gi, gj, gk);
          } else {
            // A local neighbour; the modulo only ever wraps on a non-split
            // axis (along the split axis the top edge took the ghost branch).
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
  const auto src = FieldOps::view(uploaded ? *uploaded : voxels, true);
  const auto shape = fft_->real_shape();
  const std::array<std::size_t, 3> strides{
      1, static_cast<std::size_t>(nx_), static_cast<std::size_t>(nx_) * ny_};
  FieldOps::View ghost;
  if (split_axis_ >= 0) {
    // Only the first face is needed by the predecessor. The packed face,
    // not the entire conductivity slab, travels through host MPI buffers.
    const std::size_t stride = strides[split_axis_];
    const int extent = shape[split_axis_];
    const std::size_t count = src.size() / extent;
    core::collective_guard(mpi_comm_, "ThermalCell: face packing", [&] {
      if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("face size exceeds an MPI count");
    });
    FieldOps::View send("thermal first face", count);
    ghost = FieldOps::View("thermal plus face", count);
    Kokkos::parallel_for("thermal halo pack", Range(0, count),
                         PackFirstFace{src, send, stride, extent});
    auto send_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, send);
    auto recv_host = Kokkos::create_mirror_view(ghost);
    const int prev = (my_rank_ + n_ranks_ - 1) % n_ranks_;
    const int next = (my_rank_ + 1) % n_ranks_;
    MPI_Comm comm = reinterpret_cast<MPI_Comm>(mpi_comm_);
    const int n_face = static_cast<int>(count);
    MPI_Sendrecv(send_host.data(), n_face, MPI_DOUBLE, prev, kTagFirstSlice,
                 recv_host.data(), n_face, MPI_DOUBLE, next, kTagFirstSlice,
                 comm, MPI_STATUS_IGNORE);
    Kokkos::deep_copy(ghost, recv_host);
  }
  const auto rule = face_rule_;
  const Kokkos::Cuda exec;
  for (int a = 0; a < d_; ++a) {
    const auto dst = FieldOps::view(lambda_face_[a], false);
    const std::size_t stride = strides[a];
    const int extent = shape[a];
    const bool split = a == split_axis_;
    Kokkos::parallel_for("thermal face conductivity", Range(exec, 0, src.size()),
                         FaceConductance{src, ghost, dst, stride, extent, split, rule});
    exec.fence();
    FieldOps::device_written(lambda_face_[a]);
  }
#else
  (void)voxels;
  throw std::logic_error("ThermalCell: CUDA was not compiled");
#endif
}

/**
 * \brief Assemble the real-space polarisation `P_a = (lambda_face_a - lambda0)
 *        * eps_a`, pointwise (one pass per iteration).
 */
void ThermalCell::assemble_polarisation() {
  for (int a = 0; a < d_; ++a) {
    const Field<double>& lf = lambda_face_[static_cast<std::size_t>(a)];
    const Field<double>& x = eps_[static_cast<std::size_t>(a)];
    Field<double>& p = P_[static_cast<std::size_t>(a)];
#ifdef ALOUETTE_HAVE_GPU
    if (fft_->residency() == FieldResidency::Cuda) {
      const auto conductivity = FieldOps::view(lf, true);
      const auto gradient = FieldOps::view(x, true);
      const auto dst = FieldOps::view(p, false);
      const double reference = lambda0_;
      const Kokkos::Cuda exec;
      Kokkos::parallel_for("thermal polarization", Range(exec, 0, dst.size()),
                           ThermalPolarization{conductivity, gradient, dst, reference});
      exec.fence();
      FieldOps::device_written(p);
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
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(mpi_comm_);
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);
#ifdef ALOUETTE_HAVE_GPU
  if (fft_->residency() == FieldResidency::Cuda) {
    std::array<double, 3> sum{};
    for (int a = 0; a < d_; ++a) {
      const auto l = FieldOps::view(lambda_face_[a], true);
      const auto e = FieldOps::view(eps_[a], true);
      Kokkos::parallel_reduce("thermal mean current", Range(0, e.size()),
                              CurrentSum{l, e}, sum[a]);
    }
    MPI_Allreduce(MPI_IN_PLACE, sum.data(), d_, MPI_DOUBLE, MPI_SUM, comm);
    for (auto& s : sum) s /= ntot;
    return sum;
  }
#endif
  return global_mean_currents(lambda_face_, eps_, d_, ntot, comm);
}

}  // namespace thermal
}  // namespace homogenization
}  // namespace alouette
