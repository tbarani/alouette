// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PhaseFieldMap.cxx
 * \brief The M6 composite precompute (band, lever fraction, spectral normal,
 *        scalar property maps): the implementation.
 * \author Tommaso Barani
 */
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "../CellFft.h"
#include "../../core/ExecSpace.h"
#include "../../core/FieldAccess.h"
#include "../../core/FieldOps.h"
#include "../../core/MpiComm.h"

#include "alouette/core/Collective.h"
#include "alouette/fft/FftBackend.h"

#include <mpi.h>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>

namespace alouette {

namespace homogenization {
namespace composite {

namespace {

ExecutionKind exec_of(FieldResidency residency) noexcept {
  return residency == FieldResidency::Host ? ExecutionKind::Host : ExecutionKind::Device;
}

template <class Exec>
struct GeometryPass {
  using value_type = long[];
  int value_count = 3;
  detail::ConstRealView<Exec> phi, gx, gy, gz;
  detail::RealView<Exec> f, nx, ny, nz;
  double lo, hi, mid, width, floor, tolerance;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, long* count) const {
    const double v = phi(i);
    double fraction = v >= hi ? 1.0 : 0.0;
    double x = 0.0, y = 0.0, z = 0.0;
    if (v > lo && v < hi) {
      ++count[0];
      const double a = gx(i), b = gy(i), c = gz(i);
      const double norm = Kokkos::hypot(Kokkos::hypot(a, b), c);
      if (norm < floor) {
        ++count[1];
        fraction = v > mid ? 1.0 : 0.0;
      } else {
        fraction = (v - lo) / width;
        if (!Kokkos::isfinite(fraction)) {
          ++count[2];
        } else if (fraction <= 0.0) {
          fraction = 0.0;
          x = 0.0;
          y = 0.0;
          z = 0.0;
        } else if (fraction >= 1.0) {
          fraction = 1.0;
          x = 0.0;
          y = 0.0;
          z = 0.0;
        } else {
          x = a / norm;
          y = b / norm;
          z = c / norm;
          if (!(Kokkos::abs(x * x + y * y + z * z - 1.0) <= tolerance)) {
            ++count[2];
          }
        }
      }
    }
    f(i) = fraction;
    nx(i) = x;
    ny(i) = y;
    nz(i) = z;
  }
};

// Apply i * k_axis on the local spectral slab, zeroing any Nyquist mode.
template <class Exec>
void spectral_derivative(const Field<std::complex<double>>& phi_hat,
                         Field<std::complex<double>>& deriv_hat,
                         int sx, int sy, int axis, int offset, int n, double dk) {
  detail::FieldAccess::check<Exec>(phi_hat);
  detail::FieldAccess::check<Exec>(deriv_hat);
  const std::size_t count = phi_hat.size();
  if (count == 0) {
    detail::FieldAccess::mark_written<Exec>(deriv_hat);
    return;
  }
  const Exec exec;
  const std::size_t sx_u = static_cast<std::size_t>(sx);
  const std::size_t sy_u = static_cast<std::size_t>(sy);
  const std::size_t plane_u = sx_u * sy_u;
  const detail::ConstComplexSpan<Exec> in =
      detail::FieldAccess::const_complex_span<Exec>(phi_hat, true);
  const detail::ComplexSpan<Exec> out =
      detail::FieldAccess::complex_span<Exec>(deriv_hat, false);
  Kokkos::parallel_for(
      "alouette::composite::spectral_derivative", detail::RangePolicy<Exec>(exec, 0, count),
      KOKKOS_LAMBDA(std::size_t idx) {
        const int coord = static_cast<int>(
            axis == 0 ? idx % sx_u : axis == 1 ? (idx / sx_u) % sy_u : idx / plane_u);
        const int g = offset + coord;
        const int m = g <= (n - 1) / 2 ? g : g - n;
        // The only real odd derivative of a sampled Nyquist wave is zero.
        const double wave = (n % 2 == 0 && g == n / 2) ? 0.0 : dk * m;
        const Kokkos::complex<double> v = in.load(idx);
        out.store(idx, Kokkos::complex<double>(-wave * v.imag(), wave * v.real()));
      });
  detail::FieldAccess::mark_written<Exec>(deriv_hat);
}

/**
 * \brief The pinned `|grad(phi)|` floor of the sub-floor fallback (R7).
 *
 * A NOISE floor, with the units of the snapshot's inverse length. Two measured
 * anchors fix it, and the driver carries both:
 *
 * - At a band voxel that is genuinely flat (a Gaussian crest landing on a grid
 *   point, where the sampled field is symmetric) the spectral gradient is a
 *   cancellation of the transform's roundoff: measured `|grad| ~ 1e-14` for a
 *   field of unit amplitude on a 64x64 grid -- consistent with
 *   `eps * |phi| * k_max` (about 1e-15 here).
 * - A resolved interface carries `|grad phi| ~ (c2 - c1)/w`, which for the
 *   check's wells and widths is of order one (measured 0.3 to 6 on the
 *   fixtures).
 *
 * The floor sits four decades above the roundoff anchor and nine decades below
 * the physical one, so the fallback fires on noise and never on a resolvable
 * slope. It is deliberately ABSOLUTE rather than relative to the field's own
 * maximum: a relative floor would hand every voxel of a barely perturbed
 * uniform state a normal made of noise. Validity domain, stated rather than
 * assumed: `|phi|` of order one and a `k_max = pi*N/L` no larger than about
 * 1e5 (i.e. the composition and length units of the milestone's snapshots);
 * beyond that the roundoff anchor grows and this constant must be re-pinned
 * from a fresh measurement, which is what the fallback count is there to
 * detect.
 */
constexpr double kGradFloor = 1e-10;

/**
 * \brief The tolerance on `|n|^2 - 1` after the normalisation.
 *
 * `x / hypot(x, y, z)` is unit to a few ulps, so this check is the header's
 * "the normal fails to normalise" refusal and it is expected never to fire;
 * it exists so that a future change to the normalisation (an overflow, a mixed
 * convention, a truncated component set) is a named refusal rather than a
 * silently non-unit normal that would silently rescale the laminate's
 * acoustic tensor.
 */
constexpr double kUnitNormalTolerance = 1e-12;

/// The midpoint fraction of the threshold map (the exact monotone image of
/// `phi > (c1 + c2)/2`, because the lever rule is affine in `phi`).
constexpr double kMidFraction = 0.5;

/// The Moelans quintic's `x^2` coefficient, `h(x) = x^3 (6x^2 - 15x + 10)`.
constexpr double kQuinticQuadratic = 6.0;
/// The Moelans quintic's `x` coefficient (negative: the smoothstep shape).
constexpr double kQuinticLinear = -15.0;
/// The Moelans quintic's constant term (makes `h(0) = 0`, `h(1) = 1` exact).
constexpr double kQuinticConstant = 10.0;

/// The Moelans quintic `h(x) = x^3 (6x^2 - 15x + 10)` (the phase-field
/// standard; `ThermalPhaseField` uses the same interpolation family for
/// `alpha(phi)`). Its defining endpoints are EXACT in this form: `h(0) = 0`
/// and `h(1) = 1` reproduce the pure phases bit-for-bit.
///
/// \param x The fraction (0 to 1).
/// \return The weight of phase 2.
KOKKOS_INLINE_FUNCTION
double quintic_weight(double x) {
  return x * x * x *
         (kQuinticQuadratic * x * x + kQuinticLinear * x + kQuinticConstant);
}

KOKKOS_INLINE_FUNCTION
double mapped_property(double f, ScalarMap map, double lambda1, double lambda2) {
  if (f == 0.0) return lambda1;
  if (f == 1.0) return lambda2;
  switch (map) {
    case ScalarMap::Threshold: return f > kMidFraction ? lambda2 : lambda1;
    case ScalarMap::HInterpolation: {
      const double weight = quintic_weight(f);
      return weight * lambda2 + (1.0 - weight) * lambda1;
    }
    case ScalarMap::ReussMixture: return 1.0 / (f / lambda2 + (1.0 - f) / lambda1);
    case ScalarMap::VoigtMixture: return f * lambda2 + (1.0 - f) * lambda1;
  }
  return 0.0; // callers validate the enum before entering the kernel
}

/**
 * \brief The local shape of a field, for the refusal messages.
 *
 * \param f The field to describe.
 * \return `"(Nx, Ny, Nz)"` of the LOCAL slab.
 */
std::string shape_of(const Field<double>& f) {
  return "(" + std::to_string(f.extent(0)) + ", " +
         std::to_string(f.extent(1)) + ", " + std::to_string(f.extent(2)) + ")";
}

template <class Exec>
std::size_t count_invalid_fraction_impl(const Field<double>& f2) {
  detail::FieldAccess::check<Exec>(f2);
  if (f2.size() == 0) return 0;
  const detail::ConstRealView<Exec> in = detail::FieldAccess::view<Exec>(f2, true);
  const Exec exec;
  std::size_t bad = 0;
  Kokkos::parallel_reduce(
      "alouette::composite::validate_fraction",
      detail::RangePolicy<Exec>(exec, 0, in.size()),
      KOKKOS_LAMBDA(std::size_t i, std::size_t& sum) {
        if (!(in(i) >= 0.0 && in(i) <= 1.0)) ++sum;
      },
      bad);
  return bad;
}

template <class Exec>
void scalar_property_impl(const Field<double>& f2, Field<double>& property,
                          ScalarMap map, double lambda1, double lambda2) {
  detail::FieldAccess::check<Exec>(f2);
  detail::FieldAccess::check<Exec>(property);
  if (f2.size() == 0) {
    detail::FieldAccess::mark_written<Exec>(property);
    return;
  }
  const detail::ConstRealView<Exec> in = detail::FieldAccess::view<Exec>(f2, true);
  const detail::RealView<Exec> out = detail::FieldAccess::view<Exec>(property, false);
  const Exec exec;
  Kokkos::parallel_for(
      "alouette::composite::scalar_property",
      detail::RangePolicy<Exec>(exec, 0, in.size()),
      KOKKOS_LAMBDA(std::size_t i) {
        out(i) = mapped_property(in(i), map, lambda1, lambda2);
      });
  detail::FieldAccess::mark_written<Exec>(property);
}

}  // namespace

/**
 * \brief Construct the precompute: the backend, its spectral context and the
 *        coexistence pair.
 *
 * Parameter documentation lives on the declaration in PhaseFieldMap.h;
 * repeating it here would create a second parameter section for the same
 * argument, which Doxygen reports as a warning. The construction order is
 * load-bearing: the backend is built FIRST because its inbox is the only
 * authority on how much REAL data this rank holds and its outbox on the
 * SPECTRAL scratch (the M2 rule), and `grid_` is then rewritten to the
 * backend's extents and outbox low corner -- the global-mode offsets of the
 * M2 offset rule -- so the spectral derivative cannot collapse to local
 * indices at `np > 1`.
 *
 * \throws std::invalid_argument On a null communicator, non-positive extents,
 *         or a coexistence pair that does not satisfy `c1 < c2` (a NaN pair is
 *         refused by the same predicate). The extents/pair refusals are
 *         COORDINATED over the communicator (F07): the reductions run before
 *         the backend -- a collective -- is constructed, so a rank that got
 *         its arguments wrong cannot strand its peers inside heFFTe.
 */
PhaseFieldMap::PhaseFieldMap(const SpectralGrid& grid, void* mpi_comm, double c1,
                             double c2, FftKind kind,
                             ExecutionKind execution, CudaTransport transport)
    : c1_(c1),
      c2_(c2),
      grid_(grid),
      mpi_comm_(mpi_comm),
      nx_(0),
      ny_(0),
      nz_(0),
      sx_(0),
      sy_(0),
      sz_(0) {
  if (mpi_comm == nullptr) {
    // The one deliberate local refusal in this constructor: a null
    // communicator leaves nothing to reduce over, and a caller that passes a
    // valid communicator to some ranks and null to others has broken the
    // SPMD contract at the level of the collective mechanism itself.
    throw std::invalid_argument("PhaseFieldMap: mpi_comm must not be null");
  }
  // F07 (the 2026-10-18 audit): the argument validations below are
  // collected into ONE coordinated check BEFORE the backend is constructed
  // (`make_heffte_backend_c2c` is a collective). Each is local: a rank can
  // pass extents or a pair its peers did not. The check reduces the local
  // verdict first; every rank then throws the first failing rank's message.
  bool local_ok = true;
  std::string local_message;
  if (grid.Nx <= 0 || grid.Ny <= 0 || grid.Nz <= 0) {
    local_ok = false;
    local_message =
        "PhaseFieldMap: grid extents must be positive (got " +
        std::to_string(grid.Nx) + "x" + std::to_string(grid.Ny) + "x" +
        std::to_string(grid.Nz) + ")";
  }
  // `!(c1 < c2)` rather than `c1 >= c2`: it refuses NaN too (every comparison
  // with NaN is false), and a silent clamp of an inconsistent pair would be a
  // wrong composite that looks self-consistent -- the M3-kernel failure class.
  if (local_ok && (!(c1_ < c2_) || !std::isfinite(c2_ - c1_))) {
    local_ok = false;
    local_message =
        "PhaseFieldMap: the coexistence pair must satisfy c1 < c2 (got c1 = " +
        std::to_string(c1_) + ", c2 = " + std::to_string(c2_) +
        "); an inverted or degenerate pair is refused, never clamped";
  }
  const std::string failure =
      core::collective_failure(local_ok, local_message, mpi_comm);
  if (!failure.empty()) {
    throw std::invalid_argument(failure);
  }

  // The backend owns the pencil decomposition; its inbox is the only authority
  // on the local real slab, its outbox on the spectral scratch (the same box
  // for c2c, halved along x for r2c -- docs/DESIGN_R2C.md A1/A2).
  auto backend = std::make_unique<detail::CellFft>(kind, std::array{grid.Nx, grid.Ny, grid.Nz},
                                                  mpi_comm, execution, transport);
  const auto shape = backend->real_shape();
  const auto spectral = backend->spectral_shape();
  const auto s_low = backend->spectral_origin();
  nx_ = shape[0]; ny_ = shape[1]; nz_ = shape[2];
  sx_ = spectral[0]; sy_ = spectral[1]; sz_ = spectral[2];

  // The gradient's grid: the GLOBAL extents and lengths (physical wave
  // numbers) plus THIS rank's global-mode offsets, taken from the OUTBOX low
  // corner (docs/DESIGN_R2C.md A1/A3). A local-extent grid here would make
  // `ksq`/`apply_d*` index the wrong modes, and so would a zero-offset one at
  // np > 1: the backend's outbox is the authority.
  grid_ = SpectralGrid(grid.Nx, grid.Ny, grid.Nz, grid.Lx, grid.Ly, grid.Lz,
                       s_low[0], s_low[1], s_low[2]);
  fft_ = std::move(backend);
}

/// Move construction: the members (the backend included) move; the source is
/// left without a backend, so `compute()` on it refuses.
PhaseFieldMap::PhaseFieldMap(PhaseFieldMap&&) noexcept = default;

/**
 * \brief Move assignment: as the move constructor; the destination's old
 *        backend is destroyed.
 *
 * \return This object, holding the source's members.
 */
PhaseFieldMap& PhaseFieldMap::operator=(PhaseFieldMap&&) noexcept = default;

/// Destruction: the owned backend releases the transform plan; the remaining
/// members release with the object.
PhaseFieldMap::~PhaseFieldMap() = default;

/**
 * \brief One precompute pass over the snapshot field.
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in PhaseFieldMap.h. The implementation decisions a reader needs are in the
 * file header: the pair-parameterised band, the physical wave numbers, the
 * pinned floor, and the global (not per-rank) monitors.
 *
 * \throws std::invalid_argument On a slab-shape mismatch or a non-finite phase
 *         value. Both are COORDINATED over the communicator (F07): every rank
 *         throws the FIRST failing rank's message, prefixed `"rank <N>: "`,
 *         before the first collective.
 * \throws std::runtime_error On a moved-from object (there is no backend to
 *         transform with -- a construction bug, the same family as the
 *         band-definition refusals below, and `std::runtime_error` is the type
 *         the header's declaration documents; this one stays LOCAL, see the
 *         file header) or a band voxel whose lever
 *         fraction leaves `(0, 1)` or whose normal fails to normalise.
 */
InterfaceGeometry PhaseFieldMap::compute(const Field<double>& phi) {
  if (!fft_) {
    // A plain LOCAL refusal, deliberately NOT coordinated (F07's boundary):
    // a moved-from object on SOME ranks only is a caller bug outside the SPMD
    // contract -- the peers need not even be inside `compute()` -- so there is
    // no promise to reduce over. The refusal is loud on the rank that made
    // the mistake.
    throw std::runtime_error(
        "PhaseFieldMap::compute: this object was moved from (it owns no "
        "backend); recompute on the destination object instead");
  }

  // F07 (the 2026-10-18 audit): the two PRE-collective validations
  // -- the slab-shape check and the non-finite scan -- are collected into ONE
  // coordinated check placed BEFORE the first `fft_->forward`. Each inspects
  // local data that can be bad on one rank alone (a NaN in one rank's slab --
  // the audit's concrete source -- or a wrong-shaped field a single caller
  // passed). Throwing rank-locally used to strand the peers inside heFFTe;
  // the check reduces the verdict first, so EVERY rank throws the first
  // failing rank's message below, before any collective is entered.
  bool local_ok = true;
  std::string local_message;
  const auto residency = fft_->residency();
  if (phi.extent(0) != nx_ || phi.extent(1) != ny_ || phi.extent(2) != nz_) {
    local_ok = false;
    local_message =
        "PhaseFieldMap::compute: the phase field has local shape " +
        shape_of(phi) + " but this rank's backend slab is (" +
        std::to_string(nx_) + ", " + std::to_string(ny_) + ", " +
        std::to_string(nz_) +
        ") -- the checked-convention rule: a field on another decomposition "
        "would be silently misindexed";
  }

  if (local_ok && phi.residency() != residency) {
    local_ok = false;
    local_message = "PhaseFieldMap::compute: input residency does not match execution";
  }

  // The loud refusal of a non-finite snapshot, naming the first offending
  // voxel on Host so the coordinated message stays actionable.
  if (local_ok) {
    try {
      if (!detail::FieldOps::finite(phi)) {
        local_ok = false;
        if (residency == FieldResidency::Host) {
          for (int k = 0; k < nz_ && local_message.empty(); ++k) {
            for (int j = 0; j < ny_ && local_message.empty(); ++j) {
              for (int i = 0; i < nx_; ++i) {
                const double value = phi.host(i, j, k);
                if (!std::isfinite(value)) {
                  local_message =
                      "PhaseFieldMap::compute: phi(" + std::to_string(i) + ", " +
                      std::to_string(j) + ", " + std::to_string(k) + ") = " +
                      std::to_string(value) +
                      " is not finite (a loud refusal, never a silent band reading)";
                  break;
                }
              }
            }
          }
        }
        if (local_message.empty()) {
          local_message =
              "PhaseFieldMap::compute: phase field is not finite (a loud refusal, never a silent band reading)";
        }
      }
    } catch (const std::exception& error) {
      local_ok = false;
      local_message = error.what();
    }
  }

  const std::string failure =
      core::collective_failure(local_ok, local_message, mpi_comm_);
  if (!failure.empty()) {
    throw std::invalid_argument(failure);
  }

  // ---- the spectral gradient: one forward, three i*k multiplies, three
  // inverses (the house's needs_gradients pattern) -------------------------
  // The spectral scratch is OUTBOX-sized (docs/DESIGN_R2C.md A2/A3): the
  // real-space gradient fields stay on the inbox slab.
  Field<std::complex<double>> phi_hat("composite_phi_hat", sx_, sy_, sz_, residency);
  Field<std::complex<double>> deriv_hat("composite_deriv_hat", sx_, sy_, sz_, residency);
  // Real in, half/full spectrum out: the backend does any embedding.
  fft_->forward(phi, phi_hat);

  Field<double> grad_x("composite_grad_x", nx_, ny_, nz_, residency);
  Field<double> grad_y("composite_grad_y", nx_, ny_, nz_, residency);
  Field<double> grad_z("composite_grad_z", nx_, ny_, nz_, residency);
  Field<double>* const grads[3] = {&grad_x, &grad_y, &grad_z};
  const auto global = std::array{grid_.Nx, grid_.Ny, grid_.Nz};
  const auto lo = fft_->spectral_origin();
  const std::array lengths{grid_.Lx, grid_.Ly, grid_.Lz};
  const ExecutionKind exec_kind = exec_of(residency);
  for (int axis = 0; axis < 3; ++axis) {
    const int n = global[axis], offset = lo[axis];
    const double dk = 2.0 * std::numbers::pi / lengths[axis];
    detail::dispatch_exec(exec_kind, [&](auto tag) {
      spectral_derivative<typename decltype(tag)::type>(
          phi_hat, deriv_hat, sx_, sy_, axis, offset, n, dk);
    });
    fft_->inverse(deriv_hat, *grads[axis]);
  }

  // ---- the band, the lever rule, the normal, the fallback ----------------
  Field<double> f2("composite_f2", nx_, ny_, nz_, residency);
  Field<double> normal_x("composite_nx", nx_, ny_, nz_, residency);
  Field<double> normal_y("composite_ny", nx_, ny_, nz_, residency);
  Field<double> normal_z("composite_nz", nx_, ny_, nz_, residency);
  long band_voxels = 0;
  long fallback_voxels = 0;
  const double midpoint = kMidFraction * (c1_ + c2_);
  const double width = c2_ - c1_;

  std::string bad_geometry;
  try {
    std::array<long, 3> counts{};
    detail::dispatch_exec(exec_kind, [&](auto tag) {
      using Exec = typename decltype(tag)::type;
      detail::FieldAccess::check<Exec>(phi);
      detail::FieldAccess::check<Exec>(grad_x);
      detail::FieldAccess::check<Exec>(grad_y);
      detail::FieldAccess::check<Exec>(grad_z);
      detail::FieldAccess::check<Exec>(f2);
      detail::FieldAccess::check<Exec>(normal_x);
      detail::FieldAccess::check<Exec>(normal_y);
      detail::FieldAccess::check<Exec>(normal_z);
      if (phi.size() == 0) {
        detail::FieldAccess::mark_written<Exec>(f2);
        detail::FieldAccess::mark_written<Exec>(normal_x);
        detail::FieldAccess::mark_written<Exec>(normal_y);
        detail::FieldAccess::mark_written<Exec>(normal_z);
        return;
      }
      Kokkos::View<long*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> output(
          counts.data(), counts.size());
      const Exec exec;
      Kokkos::parallel_reduce(
          "alouette::composite::geometry", detail::RangePolicy<Exec>(exec, 0, phi.size()),
          GeometryPass<Exec>{3,
                             detail::FieldAccess::view<Exec>(phi, true),
                             detail::FieldAccess::view<Exec>(grad_x, true),
                             detail::FieldAccess::view<Exec>(grad_y, true),
                             detail::FieldAccess::view<Exec>(grad_z, true),
                             detail::FieldAccess::view<Exec>(f2, false),
                             detail::FieldAccess::view<Exec>(normal_x, false),
                             detail::FieldAccess::view<Exec>(normal_y, false),
                             detail::FieldAccess::view<Exec>(normal_z, false),
                             c1_, c2_, midpoint, width, kGradFloor, kUnitNormalTolerance},
          output);
      detail::FieldAccess::mark_written<Exec>(f2);
      detail::FieldAccess::mark_written<Exec>(normal_x);
      detail::FieldAccess::mark_written<Exec>(normal_y);
      detail::FieldAccess::mark_written<Exec>(normal_z);
    });
    band_voxels = counts[0];
    fallback_voxels = counts[1];
    if (counts[2] != 0) {
      bad_geometry = "PhaseFieldMap::compute: invalid lever fraction or non-unit normal";
    }
  } catch (const std::exception& error) {
    bad_geometry = error.what();
  }
  const auto geometry_failure = core::collective_failure(bad_geometry.empty(), bad_geometry, mpi_comm_);
  if (!geometry_failure.empty()) throw std::runtime_error(geometry_failure);

  // The monitors are GLOBAL (house rule 8): the results JSON records one count
  // per snapshot, and a per-rank count would differ from rank to rank.
  MPI_Comm comm = core::to_mpi_comm(mpi_comm_);
  long local_counts[2] = {band_voxels, fallback_voxels};
  long global_counts[2] = {0, 0};
  MPI_Allreduce(local_counts, global_counts, 2, MPI_LONG, MPI_SUM, comm);
  const long band_global = global_counts[0];
  const long fallback_global = global_counts[1];

  return InterfaceGeometry{std::move(f2),        std::move(normal_x),
                           std::move(normal_y),  std::move(normal_z),
                           band_global,          fallback_global};
}

/**
 * \brief The scalar property field under the selected map.
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in PhaseFieldMap.h. Two implementation decisions are worth stating here:
 *
 * - **The pure voxels are branched on explicitly, not left to the algebra.**
 *   The mixtures reproduce the pure value only to within an ulp (`1/(1/lam2)`
 *   is not `lam2` for every double), and the header's contract says the pure
 *   voxels get the phase's EXACT property and that all four maps agree there.
 *   The explicit branch is what makes that bit-exact, and it is why the
 *   pure-voxel-closure check passes exactly rather than to a tolerance.
 * - **The threshold map is `f > 1/2`, not `phi > (c1+c2)/2`.** The lever rule
 *   is affine and increasing in `phi`, so the two predicates are the same set;
 *   taking it on the fraction is what lets this function stay independent of
 *   the snapshot field (it is handed the geometry, not `phi`).
 *
 * \throws std::invalid_argument On a non-positive or non-finite property pair,
 *         a geometry field whose slab disagrees with this grid's, a fraction
 *         outside `[0, 1]`, or an unknown `ScalarMap` value.
 */
Field<double> PhaseFieldMap::scalar_property(const InterfaceGeometry& geometry,
                                             ScalarMap map, double lambda1,
                                             double lambda2) const {
  if (!fft_) throw std::logic_error("PhaseFieldMap::scalar_property: map was moved from");

  bool local_ok = true;
  std::string local_message;
  if (!(lambda1 > 0.0) || !std::isfinite(lambda1) || !(lambda2 > 0.0) ||
      !std::isfinite(lambda2)) {
    local_ok = false;
    local_message =
        "PhaseFieldMap::scalar_property: the property pair must be positive "
        "and finite (got lambda1 = " + std::to_string(lambda1) +
        ", lambda2 = " + std::to_string(lambda2) + ")";
  }

  const auto residency = fft_->residency();
  if (local_ok) {
    const std::array<const Field<double>*, 4> geometry_fields = {
        &geometry.f2, &geometry.nx, &geometry.ny, &geometry.nz};
    const std::array<const char*, 4> geometry_names = {"f2", "nx", "ny", "nz"};
    for (std::size_t a = 0; a < geometry_fields.size(); ++a) {
      const Field<double>& field = *geometry_fields[a];
      if (field.residency() != residency) {
        local_ok = false;
        local_message = "PhaseFieldMap::scalar_property: wrong geometry residency";
        break;
      }
      if (field.extent(0) != nx_ || field.extent(1) != ny_ ||
          field.extent(2) != nz_) {
        local_ok = false;
        local_message =
            "PhaseFieldMap::scalar_property: the geometry's " +
            std::string(geometry_names[a]) + " has local shape " +
            shape_of(field) + " but this precompute's slab is (" +
            std::to_string(nx_) + ", " + std::to_string(ny_) + ", " +
            std::to_string(nz_) + ")";
        break;
      }
    }
  }

  // The map must be one of the four named rules; an out-of-range enum value is
  // a caller bug refused up front (the kernel cannot throw).
  if (local_ok) {
    switch (map) {
      case ScalarMap::Threshold:
      case ScalarMap::HInterpolation:
      case ScalarMap::ReussMixture:
      case ScalarMap::VoigtMixture:
        break;
      default:
        local_ok = false;
        local_message =
            "PhaseFieldMap::scalar_property: unknown ScalarMap value " +
            std::to_string(static_cast<int>(map));
        break;
    }
  }

  // The fraction is the geometry's contract; a value outside [0, 1] (or a NaN)
  // means the geometry did not come from compute()'s band definition.
  const ExecutionKind exec_kind = exec_of(residency);
  if (local_ok) {
    try {
      const std::size_t bad = detail::dispatch_exec(exec_kind, [&](auto tag) {
        return count_invalid_fraction_impl<typename decltype(tag)::type>(geometry.f2);
      });
      if (bad != 0) {
        local_ok = false;
        if (residency == FieldResidency::Host) {
          for (int k = 0; k < nz_ && local_message.empty(); ++k) {
            for (int j = 0; j < ny_ && local_message.empty(); ++j) {
              for (int i = 0; i < nx_; ++i) {
                const double f = geometry.f2.host(i, j, k);
                if (!(f >= 0.0 && f <= 1.0)) {
                  local_message =
                      "PhaseFieldMap::scalar_property: the geometry's f2(" +
                      std::to_string(i) + ", " + std::to_string(j) + ", " +
                      std::to_string(k) + ") = " + std::to_string(f) +
                      " is outside [0, 1] (the geometry is inconsistent with the band "
                      "definition -- a loud refusal)";
                  break;
                }
              }
            }
          }
        }
        if (local_message.empty()) {
          local_message =
              "PhaseFieldMap::scalar_property: the geometry's f2 is outside [0, 1] "
              "(the geometry is inconsistent with the band definition -- a loud refusal)";
        }
      }
    } catch (const std::exception& error) {
      local_ok = false;
      local_message = error.what();
    }
  }

  const std::string failure =
      core::collective_failure(local_ok, local_message, mpi_comm_);
  if (!failure.empty()) {
    throw std::invalid_argument(failure);
  }

  Field<double> property("composite_property", nx_, ny_, nz_, residency);
  detail::dispatch_exec(exec_kind, [&](auto tag) {
    scalar_property_impl<typename decltype(tag)::type>(
        geometry.f2, property, map, lambda1, lambda2);
  });
  return property;
}

}  // namespace composite
}  // namespace homogenization
}  // namespace alouette
