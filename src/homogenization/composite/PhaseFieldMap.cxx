// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PhaseFieldMap.cxx
 * \brief The M6 composite precompute (band, lever fraction, spectral normal,
 *        scalar property maps): the implementation.
 * \author Tommaso Barani
 *
 * docs/DESIGN_M6_PIPELINE.md D2/D3. The pass is one snapshot's worth of work,
 * and six decisions in it are worth reading before the body:
 *
 * - **The band and the fraction come from the coexistence pair, never from a
 *   `[0,1]` reading of the field.** The gate's own models have wells at +-1
 *   (`spinodal_ch`) and 0.3/0.7 (`pfhub_bm1`); a `[0,1]` reading would produce
 *   a smooth, self-consistent, wrong composite on exactly those models. The
 *   band is `{x : c1 < phi(x) < c2}` STRICTLY, the fraction is the lever rule
 *   `f_2 = (phi - c1)/(c2 - c1)`, and outside the band the fraction is the
 *   exact double `0.0` or `1.0` so every downstream consumer sees a pure voxel
 *   (the laminate law's pure branch, the scalar maps' exact branch).
 *
 * - **The normal is the SPECTRAL gradient**, the convention
 *   `fft.spectral_derivative` pins: one forward transform, three `i*k_c`
 *   multiplies, three inverse transforms, with the PHYSICAL wave numbers
 *   `k_c = 2*pi*n/L_c` of the `SpectralGrid` and the GLOBAL mode index
 *   (`ox0 + i`, the M2 offset rule). One consistent convention on all three
 *   axes is load-bearing: the normal is a DIRECTION, so an overall scale
 *   cancels in the normalisation, but a per-axis scale choice (the pixel-unit
 *   `2*pi*n/N` symbols, or a mixed pair) rotates it. AGENTS.md records that
 *   exact failure on the M4 residual monitor. In 2D (`Nz = 1`) the `kz` table
 *   is identically zero, so the `z` transform of the spectrum is EXACTLY zero
 *   and `n = (nx, ny, 0)` holds bitwise (asserted by the gate, not assumed).
 *
 * - **The spectral context is member state, read directly.** The header holds
 *   the grid (`grid_`) and the opaque communicator (`mpi_comm_`): the physical
 *   wave numbers need the domain lengths at `compute()` time, and the counts
 *   need the communicator (house rule 8: a monitor is a GLOBAL quantity, a
 *   per-rank count would differ from rank to rank). The constructor stores the
 *   caller's GLOBAL extents and lengths and overwrites the offsets with THIS
 *   rank's global-mode ones, taken from the backend's OUTBOX low corner --
 *   the spectral buffers' origin, and the only authority on it (the M2 rule;
 *   x is never split, so it equals the inbox one on every rank, the
 *   docs/DESIGN_R2C.md A1/D2 invariant), exactly as `StabilizedSemiImplicit`
 *   fills its own `grid_`. A local-only mode index would collapse the symbols
 *   to k = 0 at np > 1, which is why the offsets are derived here rather than
 *   trusted from a caller that reasonably passes a serial grid. The transform
 *   kind is a trailing constructor argument (`FftKind::C2C` default,
 *   `FftKind::R2C` opt-in, docs/DESIGN_R2C.md A5): the spectral scratch is
 *   sized from the outbox, the real fields from the inbox.
 *
 * - **The sub-floor fallback is loud and counted** (R7). A band voxel whose
 *   `|grad(phi)|` falls below the pinned floor takes the NEAREST well's phase
 *   (exact `f = 0` or `f = 1`, so downstream still sees a pure voxel), the
 *   count is reported, and the count is the monitor. The floor is a NOISE
 *   floor, not a physics threshold: at a genuinely flat band voxel the spectral
 *   gradient is a cancellation of the transform's roundoff (measured ~1e-14 in
 *   the driver's Gaussian-crest fixture, see `kGradFloor`'s own comment), while
 *   a resolved interface carries `|grad phi| ~ (c2 - c1)/w` of order one. The
 *   nudge from the literature would be to "snap" such a voxel to a well
 *   silently; a silent value in a physical map is exactly what the house
 *   refuses.
 *
 * - **Every throw completes serially.** The detection pass is a serial triple
 *   loop, deliberately: `Runtime::for_each_3d` is a Kokkos parallel region on
 *   this build and a throw out of one is undefined behaviour (the
 *   `IsotropicLaw` precedent). The parallel kernels here cannot throw.
 *
 * - **The pre-collective refusals are COLLECTIVE-SAFE (F07,
 *   docs/CODE_AUDIT_2026-10-18.md).** The slab-shape check, the non-finite
 *   scan and the constructor's argument validations run on LOCAL data and can
 *   fail on one rank alone -- and they precede collectives (the first
 *   `fft_->forward`, the backend construction). A plain rank-local throw
 *   there strands the peers inside heFFTe (measured pre-fix: a 2-rank hang,
 *   exit 124 under `timeout`, for one NaN in one local slab). They are
 *   therefore collected into `core::collective_failure`, which reduces the
 *   local verdict first and hands EVERY rank the first failing rank's
 *   message, prefixed `"rank <N>: "`; all ranks then throw the same
 *   `std::invalid_argument` before the collective. Two refusals stay LOCAL,
 *   each for a stated reason: the moved-from check (an object-lifecycle bug
 *   outside the SPMD contract -- the peers need not be inside `compute()`),
 *   and the band-pass refusals below (a fraction outside `(0, 1)`, a
 *   non-unit normal). The band-pass ones fire only on construction bugs --
 *   the header expects them never to -- and sit AFTER the spectrum exists;
 *   they are deliberately not converted here (a second gate would run on
 *   every snapshot for a refusal that cannot fire) and are recorded as a
 *   residual of the audit lane rather than silently half-converted.
 */
#include "alouette/homogenization/composite/PhaseFieldMap.h"

#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"
#include "alouette/fft/FftBackend.h"

#include <mpi.h>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace alouette {

namespace homogenization {
namespace composite {

namespace {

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
 *   gate's wells and widths is of order one (measured 0.3 to 6 on the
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
double quintic_weight(double x) {
  return x * x * x *
         (kQuinticQuadratic * x * x + kQuinticLinear * x + kQuinticConstant);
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
                             double c2, FftKind kind)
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
  // F07 (docs/CODE_AUDIT_2026-10-18.md): the argument validations below are
  // collected into ONE coordinated gate BEFORE the backend is constructed
  // (`make_heffte_backend_c2c` is a collective). Each is local: a rank can
  // pass extents or a pair its peers did not. The gate reduces the local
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
  if (local_ok && !(c1_ < c2_)) {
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
  auto backend = make_heffte_backend(kind, grid.Nx, grid.Ny, grid.Nz, mpi_comm);
  const std::array<int, 3> low = backend->inbox_low();
  const std::array<int, 3> high = backend->inbox_high();
  nx_ = high[0] - low[0] + 1;
  ny_ = high[1] - low[1] + 1;
  nz_ = high[2] - low[2] + 1;
  const std::array<int, 3> s_low = backend->outbox_low();
  const std::array<int, 3> s_high = backend->outbox_high();
  sx_ = s_high[0] - s_low[0] + 1;
  sy_ = s_high[1] - s_low[1] + 1;
  sz_ = s_high[2] - s_low[2] + 1;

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

  // F07 (docs/CODE_AUDIT_2026-10-18.md): the two PRE-collective validations
  // -- the slab-shape check and the non-finite scan -- are collected into ONE
  // coordinated gate placed BEFORE the first `fft_->forward`. Each inspects
  // local data that can be bad on one rank alone (a NaN in one rank's slab --
  // the audit's concrete source -- or a wrong-shaped field a single caller
  // passed). Throwing rank-locally used to strand the peers inside heFFTe;
  // the gate reduces the verdict first, so EVERY rank throws the first
  // failing rank's message below, before any collective is entered.
  bool local_ok = true;
  std::string local_message;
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

  // The loud refusal of a non-finite snapshot (serial: collecting into the
  // gate must not escape a parallel region), naming the first offending voxel
  // OF THIS RANK -- the message that reaches every rank is the first FAILING
  // rank's.
  for (int k = 0; k < nz_ && local_ok; ++k) {
    for (int j = 0; j < ny_ && local_ok; ++j) {
      for (int i = 0; i < nx_; ++i) {
        const double value = phi.host(i, j, k);
        if (!std::isfinite(value)) {
          local_ok = false;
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

  const std::string failure =
      core::collective_failure(local_ok, local_message, mpi_comm_);
  if (!failure.empty()) {
    throw std::invalid_argument(failure);
  }

  // ---- the spectral gradient: one forward, three i*k multiplies, three
  // inverses (the house's needs_gradients pattern) -------------------------
  // The spectral scratch is OUTBOX-sized (docs/DESIGN_R2C.md A2/A3): the
  // real-space gradient fields stay on the inbox slab.
  Field<std::complex<double>> phi_hat("composite_phi_hat", sx_, sy_, sz_);
  Field<std::complex<double>> deriv_hat("composite_deriv_hat", sx_, sy_, sz_);
  // Real in, half/full spectrum out: the backend does any embedding.
  fft_->forward(phi.data(), phi_hat.data());

  Field<double> grad_x("composite_grad_x", nx_, ny_, nz_);
  Field<double> grad_y("composite_grad_y", nx_, ny_, nz_);
  Field<double> grad_z("composite_grad_z", nx_, ny_, nz_);
  Field<double>* const grads[3] = {&grad_x, &grad_y, &grad_z};
  for (int axis = 0; axis < 3; ++axis) {
    Runtime::for_each_3d(sx_, sy_, sz_, [&](Index3D c) {
      deriv_hat.host(c.i, c.j, c.k) = phi_hat.host(c.i, c.j, c.k);
    });
    if (axis == 0) {
      grid_.apply_dx(deriv_hat);
    } else if (axis == 1) {
      grid_.apply_dy(deriv_hat);
    } else {
      grid_.apply_dz(deriv_hat);
    }
    fft_->inverse(deriv_hat.data(), grads[axis]->data());
  }

  // ---- the band, the lever rule, the normal, the fallback ----------------
  Field<double> f2("composite_f2", nx_, ny_, nz_);
  Field<double> normal_x("composite_nx", nx_, ny_, nz_);
  Field<double> normal_y("composite_ny", nx_, ny_, nz_);
  Field<double> normal_z("composite_nz", nx_, ny_, nz_);
  long band_voxels = 0;
  long fallback_voxels = 0;
  const double midpoint = kMidFraction * (c1_ + c2_);
  const double width = c2_ - c1_;

  for (int k = 0; k < nz_; ++k) {
    for (int j = 0; j < ny_; ++j) {
      for (int i = 0; i < nx_; ++i) {
        const double value = phi.host(i, j, k);
        double fraction = 0.0;
        double nx = 0.0;
        double ny = 0.0;
        double nz = 0.0;
        if (value > c1_ && value < c2_) {
          // The band is strict: the pure voxels are everything else, and they
          // need no normal (their fraction is the exact double 0 or 1).
          ++band_voxels;
          const double gx = grad_x.host(i, j, k);
          const double gy = grad_y.host(i, j, k);
          const double gz = grad_z.host(i, j, k);
          const double magnitude = std::hypot(gx, gy, gz);
          if (magnitude < kGradFloor) {
            // The loud, counted fallback (R7): the nearest well, and the
            // downstream consumers see a PURE voxel. The exact midpoint ties
            // to phase 1, a deterministic (not arbitrary) choice stated once.
            ++fallback_voxels;
            fraction = (value > midpoint) ? 1.0 : 0.0;
          } else {
            fraction = (value - c1_) / width;
            if (!(fraction > 0.0 && fraction < 1.0)) {
              throw std::runtime_error(
                  "PhaseFieldMap::compute: phi(" + std::to_string(i) + ", " +
                  std::to_string(j) + ", " + std::to_string(k) +
                  ") is inside the band but its lever fraction is " +
                  std::to_string(fraction) +
                  " (outside (0, 1)): the band definition and the coexistence "
                  "pair are inconsistent -- a construction bug, refused");
            }
            nx = gx / magnitude;
            ny = gy / magnitude;
            nz = gz / magnitude;
            const double norm2 = nx * nx + ny * ny + nz * nz;
            if (!(std::abs(norm2 - 1.0) <= kUnitNormalTolerance)) {
              throw std::runtime_error(
                  "PhaseFieldMap::compute: the normal at (" +
                  std::to_string(i) + ", " + std::to_string(j) + ", " +
                  std::to_string(k) + ") has |n|^2 = " +
                  std::to_string(norm2) +
                  " (not unit): the gradient convention is inconsistent -- a "
                  "construction bug, refused");
            }
          }
        } else {
          fraction = (value >= c2_) ? 1.0 : 0.0;
        }
        f2.host(i, j, k) = fraction;
        normal_x.host(i, j, k) = nx;
        normal_y.host(i, j, k) = ny;
        normal_z.host(i, j, k) = nz;
      }
    }
  }

  // The monitors are GLOBAL (house rule 8): the results JSON records one count
  // per snapshot, and a per-rank count would differ from rank to rank.
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(mpi_comm_);
  long band_global = 0;
  long fallback_global = 0;
  MPI_Allreduce(&band_voxels, &band_global, 1, MPI_LONG, MPI_SUM, comm);
  MPI_Allreduce(&fallback_voxels, &fallback_global, 1, MPI_LONG, MPI_SUM, comm);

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
 *   The explicit branch is what makes that bit-exact, and it is why the gate's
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
  if (!(lambda1 > 0.0) || !std::isfinite(lambda1) || !(lambda2 > 0.0) ||
      !std::isfinite(lambda2)) {
    throw std::invalid_argument(
        "PhaseFieldMap::scalar_property: the property pair must be positive "
        "and finite (got lambda1 = " + std::to_string(lambda1) +
        ", lambda2 = " + std::to_string(lambda2) + ")");
  }

  const std::array<const Field<double>*, 4> geometry_fields = {
      &geometry.f2, &geometry.nx, &geometry.ny, &geometry.nz};
  const std::array<const char*, 4> geometry_names = {"f2", "nx", "ny", "nz"};
  for (std::size_t a = 0; a < geometry_fields.size(); ++a) {
    const Field<double>& field = *geometry_fields[a];
    if (field.extent(0) != nx_ || field.extent(1) != ny_ ||
        field.extent(2) != nz_) {
      throw std::invalid_argument(
          "PhaseFieldMap::scalar_property: the geometry's " +
          std::string(geometry_names[a]) + " has local shape " +
          shape_of(field) + " but this precompute's slab is (" +
          std::to_string(nx_) + ", " + std::to_string(ny_) + ", " +
          std::to_string(nz_) + ")");
    }
  }

  // The map must be one of the four named rules; an out-of-range enum value is
  // a caller bug refused up front (the kernel cannot throw).
  switch (map) {
    case ScalarMap::Threshold:
    case ScalarMap::HInterpolation:
    case ScalarMap::ReussMixture:
    case ScalarMap::VoigtMixture:
      break;
    default:
      throw std::invalid_argument(
          "PhaseFieldMap::scalar_property: unknown ScalarMap value " +
          std::to_string(static_cast<int>(map)));
  }

  // The fraction is the geometry's contract; a value outside [0, 1] (or a NaN)
  // means the geometry did not come from compute()'s band definition.
  for (int k = 0; k < nz_; ++k) {
    for (int j = 0; j < ny_; ++j) {
      for (int i = 0; i < nx_; ++i) {
        const double f = geometry.f2.host(i, j, k);
        if (!(f >= 0.0 && f <= 1.0)) {
          throw std::invalid_argument(
              "PhaseFieldMap::scalar_property: the geometry's f2(" +
              std::to_string(i) + ", " + std::to_string(j) + ", " +
              std::to_string(k) + ") = " + std::to_string(f) +
              " is outside [0, 1] (the geometry is inconsistent with the band "
              "definition -- a loud refusal)");
        }
      }
    }
  }

  Field<double> property("composite_property", nx_, ny_, nz_);
  Runtime::for_each_3d(nx_, ny_, nz_, [&](Index3D c) {
    const double f = geometry.f2.host(c.i, c.j, c.k);
    double value = 0.0;
    if (f == 0.0) {
      value = lambda1;  // the pure voxels: exact, and all four maps agree
    } else if (f == 1.0) {
      value = lambda2;
    } else {
      switch (map) {
        case ScalarMap::Threshold:
          value = (f > kMidFraction) ? lambda2 : lambda1;
          break;
        case ScalarMap::HInterpolation: {
          const double weight = quintic_weight(f);
          value = weight * lambda2 + (1.0 - weight) * lambda1;
          break;
        }
        case ScalarMap::ReussMixture:
          value = 1.0 / (f / lambda2 + (1.0 - f) / lambda1);
          break;
        case ScalarMap::VoigtMixture:
          value = f * lambda2 + (1.0 - f) * lambda1;
          break;
      }
    }
    property.host(c.i, c.j, c.k) = value;
  });
  return property;
}

}  // namespace composite
}  // namespace homogenization
}  // namespace alouette
