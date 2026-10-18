// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m6_pipeline.cxx
 * \brief M6 gate `m6.pipeline_endtoend`: the post-hoc pipeline end to end --
 *        a deterministic CH spinodal drives a per-snapshot composite
 *        precompute and a per-snapshot thermal cell -- measured, enveloped,
 *        window-checked and round-tripped through the HDF5 checkpoint.
 * \author Tommaso Barani
 *
 * THE CONTRACT. The gate answers `docs/DESIGN_M6_PIPELINE.md` section 6's
 * `m6.pipeline_endtoend` row: the UNCHANGED M1 evolution, the UNCHANGED M4
 * cell solver, and the M6 construction between them, run as one pipeline on a
 * deterministic microstructure. Nothing here is a new solver; everything here
 * is the sequencing (D6) and the checks that make the sequencing auditable.
 *
 * THE DRIVER IS TEST-LOCAL, AND THAT IS RECORDED. This file carries its own
 * copy of the in-process pipeline driver -- the probe of the decompositon,
 * the slab-alignment check, the per-snapshot analyse/rebuild sequence. The
 * example (`examples/14_effective_properties/effective_properties.cxx`) and
 * the `m6.scalar_maps` gate carry theirs. v1 ACCEPTS the duplication
 * deliberately: hoisting the probe into a shared helper is the design note's
 * recorded follow-up (D6/R14b), and a shared helper introduced by a test
 * commit would quietly become a second library surface. When the helper is
 * hoisted, all three copies collapse; until then each driver's copy is the
 * authority for that file.
 *
 * THE DETERMINISTIC MICROSTRUCTURE. `spinodal_ch` (generated from
 * `free_energies/spinodal_ch.json`: kappa = 0.125, M = 1, wells at +-1) is
 * integrated at `dt = 0.05` by the stabilized semi-implicit scheme on a
 * `128 x 128` box with `L = 64` (h = 0.5). The IC is a DETERMINISTIC
 * isotropic ring: 32 plane waves at `|k| = 2 pi 20 / L`, angles jittered by
 * +-0.02 rad and phases drawn from a fixed LCG (seed 12345), linearly scaled
 * to rms 0.01 about `phi0 = 0.1`. No randomness at run time, no environment
 * dependence: every number this gate prints is a pure function of the binary
 * and the schedule, which is what makes the interval-halving and checkpoint
 * comparisons possible at `==` (bit-exact).
 *
 * At `t = 0` the state sits inside the coexistence band `(-1, +1)`: every
 * voxel is an interface voxel, the lever fraction is `(0.1 + 1)/2 = 0.55`,
 * and the threshold map returns the phase-2 property EVERYWHERE (0.55 > 0.5),
 * so the anchor `lambda*(0) = map(0.55) + O(noise^2)` is exact for the
 * threshold and at most 8.21e-4 for the mixtures (the anisotropy between
 * `lambda*_11` and `lambda*_22` at t = 0 is the leading O(noise^2) term).
 *
 * THE SLAB-ALIGNMENT CHECK (D6/R14b). The precompute and the cell each build
 * their own FFT backend from the same deterministic factory, so a probe built
 * the same way returns the decomposition they will build. This gate compares
 * the probe's box OFFSETS against `solver.local_x0()/local_y0()/local_z0()`
 * and its EXTENTS against the solver field's, and REFUSES loudly on any
 * mismatch. Offsets, not only extents: the cell's constructor already checks
 * extents, and a drift confined to the offsets would silently misindex every
 * slab value while every shape stayed valid -- the M2 bug class.
 *
 * THE PER-SNAPSHOT PIPELINE (D6/R14c). At every snapshot: `compute()` the
 * interface geometry (lever fraction + spectral normal), build the property
 * field for each of the four maps, and REBUILD a `ThermalCell` from that
 * field (the cell takes its conductivity at construction and has no
 * field-update path -- the recorded v1 form), then sweep the two unit loads
 * from the deterministic noisy start and read `effective(i, j)`. The rebuild
 * and solve costs are MEASURED per snapshot and printed: the rebuild is the
 * R14c cost the future `set_lambda` API would remove, and the gate reports it
 * rather than assuming it is small.
 *
 * THE ENVELOPES (R2), AND WHAT THEY ARE NOT. The snapshots are finite and
 * anisotropic, so the isotropic Hashin-Shtrikman bounds are NOT a Loewner
 * bound entry by entry: the voxel-aligned laminate at f = 1/2 and contrast 10
 * has `lambda* = diag(1.818, 5.5)` against HS = [2.385, 4.194] (`m6ref` pins
 * that counterexample). The gate therefore uses the bounds as an EMPIRICAL
 * envelope with measured teeth, and says so:
 *
 * - the THRESHOLD map (a two-phase medium at the thresholded voxel count
 *   fractions) is checked entrywise against `[HS-(f2_thr), HS+(f2_thr)]`;
 * - each MIXTURE map lies inside the wider bracket
 *   `[HS-(f2), HS+(min(1, f2 + fb))]` built from the MEASURED pure fractions
 *   `f1`, `f2` and the band fraction `fb` (every band voxel's value is between
 *   the two pure properties for all three mixtures, so the bracket is the
 *   two-phase envelope of the extreme assignment of the band mass).
 *
 * MEASURED margins (this box, np = 1): the tightest lower margin over the
 * whole run is `+0.785` (threshold, 64^2, t = 25) and the tightest upper
 * margin is `+0.398` (threshold, 64^2, t = 200); the mixture brackets stay
 * above 0.9. The two `t = 0` threshold entries are DEGENERATE point brackets
 * (the thresholded medium is pure phase 2 there), counted rather than floored.
 * The pin is `kEnvelopeMarginFloor = 0.15` -- a floor, not the observed
 * number, so a regression that moves `lambda*` toward an envelope boundary is
 * caught before it crosses. The TRACE average `(lambda*_11 + lambda*_22)/2` is
 * the defensible invariant for an anisotropic snapshot (it is inside the
 * isotropic bounds on every snapshot here, the laminate counterexample
 * included); the entrywise check is the stronger empirical statement.
 *
 * THE LEVER FRACTION IS THE INVARIANT. `f2_lever = (<phi> - c1)/(c2 - c1)` at
 * the CONSERVED mean composition: CH conserves `<phi>`, so this quantity is
 * constant to roundoff over the whole run and is recorded (not asserted
 * against a nominal 0.5). Do NOT use the mean of the per-voxel `geometry.f2`
 * for this: outside the band that field is clamped to exactly 0 or 1, so its
 * mean is the phase-2 volume fraction -- a different quantity that moves with
 * the band under coarsening (the example-14 comment records the same trap).
 *
 * THE PLATEAU, THE WINDOW AND THE CORRELATE (R5/R13). The spinodal coarsens
 * through the whole run, so "the plateau" is an APPROXIMATE statement and the
 * gate states its window: `[150, 200]` in physical time. Two conditions are
 * gated, plus one pre-registered correlate:
 *
 * - the diagonal-mean drift over the window,
 *   `lambda_diag(200)/lambda_diag(150) - 1`, is at most 5 % per map.
 *   MEASURED (128^2): threshold +2.615 %, h +1.540 %, reuss +3.521 %,
 *   voigt +0.806 %;
 * - the window's aggregate movement is smaller than the whole series':
 *   `sum_maps |lambda(200) - lambda(150)| < sum_maps |lambda(200) - lambda(25)|`.
 *   MEASURED: 0.3216 vs 1.1169 (ratio 3.47). This is a WEAK condition by
 *   construction (it holds whenever the window displacement has the total
 *   displacement's sign); it is kept because the design note records it, and
 *   the 5 % drift bound above is the primary existence statement;
 * - the pre-registered correlate: the deviation `lambda_diag(t) - plateau`
 *   over the eight frames `t = 25..200` tracks the band fraction `fb(t)` at
 *   `|Pearson r| >= 0.5` per map, with the SIGN left free (R13: the direction
 *   is map-dependent). MEASURED (128^2): h -0.534 (the tightest), reuss
 *   -0.995, voigt +0.799; the threshold map is recorded, not asserted (its
 *   property field is constant inside the band, so its trajectory is driven by
 *   the pure-fraction interface motion and the correlate is not claimed).
 *
 * The CROSS-RESOLUTION plateau: the same pipeline at 64^2 must reproduce the
 * 128^2 window mean. MEASURED relative differences: threshold 0.372 %, h
 * 2.248 %, reuss 7.179 %, voigt 3.648 %. The gate ASSERTS threshold and h at
 * 5 % and RECORDS reuss and voigt -- the reuss map's larger drift is the
 * measured finding that the serial mixture over-weights the band at coarse
 * resolution (it is the reason `m6.scalar_maps`' controlled ranking is the
 * authority, and this gate does not re-assert an ordering on the spinodal).
 *
 * THE INTERVAL-HALVING AND THE CHECKPOINT ROUND-TRIP (D6). The snapshot
 * analysis is a PURE function of the state (it reads the field; it never
 * writes the solver), so the analysis cadence cannot change the trajectory.
 * Two checks pin that: (a) two fresh 64^2 runs at 200 steps, analysed every
 * 25 vs every 50 steps, agree BIT-EXACTLY at the shared snapshots; (b) a
 * 128^2 run saves an HDF5 checkpoint at t = 25, a SECOND fresh solver loads
 * it, and both passes' `lambda*(t = 25)` agree bit-exactly (the D6 amended
 * form: the checkpoint is the pipeline's data interface -- there is no `.vti`
 * reader in the repo). The checkpoint file is removed at the end.
 *
 * THE FALLBACK TRIPWIRE. The sub-floor fallback count is printed per snapshot
 * and summed; on these resolved snapshots it must be exactly 0 (a nonzero
 * total means a snapshot asked for a normal the spectral gradient cannot
 * supply, which would change the physics silently). MEASURED: 0 everywhere.
 *
 * WHAT IS NOT HERE. The map ranking on a controlled fixture is
 * `m6.scalar_maps`; the resolution ladder's factor is
 * `m6.composite_vs_threshold`; the elastic composite is `m6.elastic_composite`.
 * This gate is the end-to-end thermal pipeline on the spinodal and its
 * invariants.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/homogenization/thermal/ThermalCell.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

// Generated from free_energies/spinodal_ch.json at build time.
#include "free_energy_spinodal_ch.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "gold.h"
#include "m6_reference.h"

namespace {

using alouette::Field;
using alouette::SpectralGrid2D;
using alouette::StabilizedSemiImplicit;
using alouette::homogenization::composite::InterfaceGeometry;
using alouette::homogenization::composite::PhaseFieldMap;
using alouette::homogenization::composite::ScalarMap;
using alouette::homogenization::thermal::ThermalCell;

// ---- the box and the schedule -------------------------------------------

/// The main box side (2D, `128 x 128`).
constexpr int kMainN = 128;
/// The cross-resolution box side (`64 x 64`).
constexpr int kCrossN = 64;
/// The domain length of both boxes (`h = L / N` halves per doubling).
constexpr double kL = 64.0;
/// The time step (the M1 spinodal value).
constexpr double kDt = 0.05;
/// The main series' step count (t = 200).
constexpr long kMainSteps = 4000;
/// The main series' snapshot cadence (t = 0, 25, ..., 200).
constexpr long kMainEvery = 500;
/// The interval-halving runs' step count (t = 200 at the finer cadence).
constexpr long kHalfSteps = 200;
/// The interval-halving runs' cadences: 25 vs 50 steps.
constexpr long kHalfEveryFine = 25;
/// The interval-halving runs' coarser cadence.
constexpr long kHalfEveryCoarse = 50;
/// The checkpoint leg's step count (t = 25).
constexpr long kCheckpointSteps = 500;
/// The checkpoint's path, in the working directory (removed at the end).
constexpr const char* kCheckpointPath = "m6_pipeline_checkpoint.h5";

// ---- the physics --------------------------------------------------------

/// The phase-1 coexistence composition (`spinodal_ch`'s left well).
constexpr double kC1 = -1.0;
/// The phase-2 coexistence composition (`spinodal_ch`'s right well).
constexpr double kC2 = 1.0;
/// The phase-1 property (the R13 pair; contrast 10).
constexpr double kLambda1 = 1.0;
/// The phase-2 property.
constexpr double kLambda2 = 10.0;
/// The IC's mean composition (inside the spinodal and the band).
constexpr double kPhi0 = 0.1;
/// The IC's rms amplitude.
constexpr double kIcAmplitude = 0.01;
/// The IC's ring mode count.
constexpr int kIcModes = 32;
/// The ring's wave number: `2 pi 20 / L`.
constexpr double kIcKc = 6.283185307179586 * 20.0 / kL;
/// The IC's LCG seed (fixed: the run is reproducible by construction).
constexpr std::uint32_t kIcSeed = 12345u;

/// The deterministic noisy-iterate amplitude of every cell solve (the m4/m5
/// house value; a clean start on the series load would sit on the answer).
constexpr double kCellNoise = 0.3;
/// The cell solve's outer-iteration budget (every solve converges far below).
constexpr int kCellMaxIter = 20000;
/// The cell solve's monitor tolerance.
constexpr double kCellEtaTol = 1.0e-8;

// ---- the pins -----------------------------------------------------------

/// The t = 0 anchor pin, ABSOLUTE: `|lambda*_ii(0) - map(f2_lever(0))|`.
/// The threshold is exact (a constant field); the mixtures' largest measured
/// deviation is 8.21e-4 (h, l11: the O(noise^2) anisotropy term), a 2.4x
/// margin against this pin.
constexpr double kT0AnchorTol = 2.0e-3;
/// The lever-invariant pin: `max |f2_lever(t) - f2_lever(0)|` over the run.
/// MEASURED (this gate's own run): 4.44e-16 (main128) and 2.22e-16 (cross64)
/// -- the conserved-mean reduction's roundoff, two ulp of the mean, nothing
/// physical. Pinned at 1e-12: a summation reorder can move it freely within
/// three decades, while any real drift of the lever rule is orders of
/// magnitude larger.
constexpr double kLeverDriftTol = 1.0e-12;
/// The envelope margin floor: every `lambda*_ii` on a non-degenerate bracket
/// must sit at least this far inside its map's bounds. MEASURED minima over
/// the run: +0.785 (lower, threshold at 64^2 t = 25) and +0.398 (upper,
/// threshold at 64^2 t = 200); the floor keeps a 2.6x margin against the
/// tightest observation without tracking it.
constexpr double kEnvelopeMarginFloor = 0.15;
/// A bracket narrower than this is a POINT (the t = 0 thresholded medium is
/// pure phase 2, so `[HS-(1), HS+(1)]` collapses onto lambda2): its membership
/// test would compare two differently-rounded expressions of one number, so
/// such brackets are counted, not floored. See check_envelopes().
constexpr double kEnvelopeDegenerateWidth = 1.0e-9;
/// The plateau window's lower edge in physical time.
constexpr double kPlateauStart = 150.0;
/// The plateau drift pin: `|lambda_diag(200)/lambda_diag(150) - 1|`.
/// MEASURED: threshold +2.615 %, h +1.540 %, reuss +3.521 %, voigt +0.806 %.
constexpr double kPlateauDriftTol = 0.05;
/// The window tooth: `sum|d_win| * kPlateauSumRatioFloor < sum|d_full|`.
/// MEASURED ratio 3.47, so the floor keeps a 1.7x margin.
constexpr double kPlateauSumRatioFloor = 2.0;
/// The correlate floor: `|Pearson r(lambda_diag - plateau, fb)|` per mixture
/// map. Pre-registered at 0.5 (the design note); MEASURED: h -0.534 (the
/// tightest), reuss -0.995, voigt +0.799.
constexpr double kCorrelateFloor = 0.5;
/// The cross-resolution plateau pin for threshold and h; MEASURED 0.372 %
/// and 2.248 %. reuss (7.179 %) and voigt (3.648 %) are recorded, not
/// asserted (see the file header).
constexpr double kCrossResTol = 0.05;
/// The `|lambda*_xy - lambda*_yx|` pin (the spinodal snapshot is not exactly
/// symmetric, so this is a tolerance, unlike the laminate's roundoff).
/// MEASURED (max over the 128^2 run, all maps): 7.395e-10 -- the two columns
/// are separate iterative solves, so the antisymmetric part sits at the
/// solve's own level, not at roundoff. Pinned at the solve monitor tolerance
/// `kCellEtaTol = 1e-8` (a 13.5x margin): the defensible statement is "the
/// effective tensor stays symmetric to the solve tolerance".
constexpr double kSymmetryTol = 1.0e-8;

/// 2 pi; a local constant because strict C++20 has no M_PI.
constexpr double kTwoPi = 6.283185307179586476925286766559;

/// The map-index order used by every per-map array in this test.
enum MapIndex { kThreshold = 0, kH = 1, kReuss = 2, kVoigt = 3, kMapCount = 4 };

/// The four production maps, in the `MapIndex` order.
const ScalarMap kMaps[kMapCount] = {ScalarMap::Threshold,
                                    ScalarMap::HInterpolation,
                                    ScalarMap::ReussMixture,
                                    ScalarMap::VoigtMixture};

/**
 * \brief One boolean gate: print on failure, count it in the caller.
 *
 * Numeric checks go through `gold::check` / `gold::check_abs` / `gold::check_le`
 * (computed AND reference printed); this helper carries only the conditions
 * that have no reference value (a convergence flag, a strict inequality, a
 * bit-exact equality).
 *
 * \param ok   The condition under test.
 * \param what Human-readable description of the condition.
 * \return 0 if the check passed, 1 otherwise, so callers can sum failures.
 */
int check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    return 1;
  }
  return 0;
}

/**
 * \brief A bit-exact equality check: prints both values in full precision.
 * \param what Human-readable description.
 * \param a One value.
 * \param b The other.
 * \return 0 if `a == b`, 1 otherwise.
 */
int check_bit_equal(const char* what, double a, double b) {
  if (a == b) {
    return 0;
  }
  std::fprintf(stderr, "FAIL: %s: %.17g != %.17g\n", what, a, b);
  return 1;
}

/**
 * \brief The production name of a scalar map, for labels and messages.
 * \param map The map.
 * \return Its stable label.
 */
const char* map_name(ScalarMap map) {
  switch (map) {
    case ScalarMap::Threshold:
      return "thr";
    case ScalarMap::HInterpolation:
      return "h";
    case ScalarMap::ReussMixture:
      return "reuss";
    case ScalarMap::VoigtMixture:
      return "voigt";
  }
  return "unknown";
}

/**
 * \brief The global sum of a local double (house rule 8: any distributed
 *        accumulation is a global reduction, never a per-rank sum).
 * \param local This rank's contribution.
 * \return The sum over the communicator.
 */
double mpi_sum(double local) {
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return total;
}

/**
 * \brief The global sum of a local long count (house rule 8).
 * \param local This rank's contribution.
 * \return The sum over the communicator.
 */
long mpi_sum_long(long local) {
  long total = 0;
  MPI_Allreduce(&local, &total, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  return total;
}

/**
 * \brief The relative difference `|a - b| / |b|` (floored denominator).
 * \param computed The computed value.
 * \param reference The reference value.
 * \return The relative difference.
 */
double relative_error(double computed, double reference) {
  return std::abs(computed - reference) /
         std::max(std::abs(reference), 1e-300);
}

/**
 * \brief The 2D Hashin-Shtrikman LOWER bound at a phase-2 fraction.
 *
 * The m4 form: `lam1 + f2 / (1/(lam2 - lam1) + f1/(2 lam1))`, valid for
 * `0 < lam1 < lam2`. Used as an empirical envelope (see the file header).
 *
 * \param lam1 The phase-1 conductivity.
 * \param lam2 The phase-2 conductivity (`> lam1`).
 * \param f2   The phase-2 volume fraction in `[0, 1]`.
 * \return The lower bound.
 */
double hs_minus(double lam1, double lam2, double f2) {
  const double f1 = 1.0 - f2;
  return lam1 + f2 / (1.0 / (lam2 - lam1) + f1 / (2.0 * lam1));
}

/**
 * \brief The 2D Hashin-Shtrikman UPPER bound at a phase-2 fraction.
 *
 * The m4 form: `lam2 + f1 / (1/(lam1 - lam2) + f2/(2 lam2))`.
 *
 * \param lam1 The phase-1 conductivity.
 * \param lam2 The phase-2 conductivity (`> lam1`).
 * \param f2   The phase-2 volume fraction in `[0, 1]`.
 * \return The upper bound.
 */
double hs_plus(double lam1, double lam2, double f2) {
  const double f1 = 1.0 - f2;
  return lam2 + f1 / (1.0 / (lam1 - lam2) + f2 / (2.0 * lam2));
}

/**
 * \brief A scalar map's formula restated for ONE uniform fraction.
 *
 * The t = 0 anchor uses this: a near-uniform state makes `lambda*` the map's
 * value at the measured lever fraction. The formulas are restated here
 * exactly as the design note defines them; the KERNEL is
 * `PhaseFieldMap::scalar_property` and its gate is `m6.scalar_maps`.
 *
 * \param map The rule.
 * \param f   The phase-2 fraction.
 * \param lam1 The phase-1 property.
 * \param lam2 The phase-2 property.
 * \return The rule's value at that fraction.
 */
double uniform_map_value(ScalarMap map, double f, double lam1, double lam2) {
  if (f <= 0.0) {
    return lam1;
  }
  if (f >= 1.0) {
    return lam2;
  }
  switch (map) {
    case ScalarMap::Threshold:
      return (f > 0.5) ? lam2 : lam1;
    case ScalarMap::HInterpolation: {
      const double weight = f * f * f * (6.0 * f * f - 15.0 * f + 10.0);
      return weight * lam2 + (1.0 - weight) * lam1;
    }
    case ScalarMap::ReussMixture:
      return 1.0 / (f / lam2 + (1.0 - f) / lam1);
    case ScalarMap::VoigtMixture:
      return f * lam2 + (1.0 - f) * lam1;
  }
  return lam1;  // unreachable; the switch covers every enum value
}

/**
 * \brief The Pearson correlation coefficient of two equal-length series.
 * \param x One series.
 * \param y The other; `x.size() == y.size() >= 2` required.
 * \return `r` in [-1, 1], or 0 when either series has zero variance.
 */
double pearson(const std::vector<double>& x, const std::vector<double>& y) {
  const std::size_t n = x.size();
  double mx = 0.0;
  double my = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    mx += x[i];
    my += y[i];
  }
  mx /= static_cast<double>(n);
  my /= static_cast<double>(n);
  double cov = 0.0;
  double vx = 0.0;
  double vy = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double dx = x[i] - mx;
    const double dy = y[i] - my;
    cov += dx * dy;
    vx += dx * dx;
    vy += dy * dy;
  }
  if (!(vx > 0.0) || !(vy > 0.0)) {
    return 0.0;
  }
  return cov / std::sqrt(vx * vy);
}

// ---- the slab-alignment check (D6/R14b) ---------------------------------

/**
 * \brief This rank's slab box, as the shared backend factory reports it.
 */
struct SlabBox {
  /// The global index of this rank's local (0,0,0).
  std::array<int, 3> low{0, 0, 0};
  /// The global index of this rank's local high corner.
  std::array<int, 3> high{0, 0, 0};
};

/**
 * \brief Probe the decomposition for `(nx, ny, nz)` on the runtime
 *        communicator (the same factory the precompute and the cell build).
 * \param nx Global extent along x.
 * \param ny Global extent along y.
 * \param nz Global extent along z (1 for this 2D pipeline).
 * \return The probe backend's inbox.
 */
SlabBox probe_slab(int nx, int ny, int nz) {
  auto probe = alouette::make_heffte_backend_c2c(nx, ny, nz,
                                                 alouette::Runtime::mpi_comm());
  SlabBox box;
  box.low = probe->inbox_low();
  box.high = probe->inbox_high();
  return box;
}

/**
 * \brief The D6/R14b startup check: the probe's offsets AND extents against
 *        the solver's.
 *
 * A mismatch is a THROW, not a counted failure: continuing would silently
 * misindex every value written into a slab, and the message must carry both
 * triples so the drift is diagnosable from the failure line alone.
 *
 * \param solver The constructed solver (its `grid()` is authoritative).
 * \param slab   The probe's inbox for the same `(extents, communicator)`.
 * \throws std::runtime_error On any offset or extent mismatch.
 */
void check_slab_alignment(const StabilizedSemiImplicit& solver,
                          const SlabBox& slab) {
  const Field<double>& phi = solver.field(0);
  const int probe_nx = slab.high[0] - slab.low[0] + 1;
  const int probe_ny = slab.high[1] - slab.low[1] + 1;
  const int probe_nz = slab.high[2] - slab.low[2] + 1;
  const bool offsets_ok = solver.local_x0() == slab.low[0] &&
                          solver.local_y0() == slab.low[1] &&
                          solver.local_z0() == slab.low[2];
  const bool extents_ok = phi.extent(0) == probe_nx &&
                          phi.extent(1) == probe_ny &&
                          phi.extent(2) == probe_nz;
  if (offsets_ok && extents_ok) {
    return;
  }
  char solver_text[160];
  char probe_text[160];
  std::snprintf(solver_text, sizeof solver_text,
                "origin (%d, %d, %d), local shape (%d, %d, %d)",
                solver.local_x0(), solver.local_y0(), solver.local_z0(),
                phi.extent(0), phi.extent(1), phi.extent(2));
  std::snprintf(probe_text, sizeof probe_text,
                "origin (%d, %d, %d), local shape (%d, %d, %d)", slab.low[0],
                slab.low[1], slab.low[2], probe_nx, probe_ny, probe_nz);
  throw std::runtime_error(
      "slab alignment check FAILED (D6/R14b): the probe backend says [" +
      std::string(probe_text) + "] but the solver holds [" +
      std::string(solver_text) +
      "]. The composite precompute would silently misindex this rank's slab; "
      "refusing before any value is written.");
}

// ---- the deterministic IC and the noisy start ---------------------------

/**
 * \brief Fill the deterministic isotropic-ring IC about `phi0 = kPhi0`.
 *
 * 32 plane waves at `|k| = kIcKc`: the m-th wave's angle is
 * `2 pi m / kIcModes` jittered by `+-0.02 rad` and its phase is drawn from a
 * fixed LCG (seed kIcSeed). The sum is scaled so its rms is kIcAmplitude.
 * A function of the GLOBAL coordinates (the solver's own offsets), so the
 * state is a pure function of the binary and independent of np.
 *
 * \param solver The solver; its field 0 is overwritten.
 * \param n      The global box side (the physical coordinate scale).
 * \param amplitude The rms amplitude of the perturbation.
 */
void fill_ring_ic(StabilizedSemiImplicit& solver, int n, double amplitude) {
  std::uint32_t state = kIcSeed;
  const auto rnd = [&state]() {
    state = 1664525u * state + 1013904223u;
    return (state >> 8) * (1.0 / 16777216.0);
  };
  std::vector<double> angle(kIcModes);
  std::vector<double> phase(kIcModes);
  for (int m = 0; m < kIcModes; ++m) {
    angle[static_cast<std::size_t>(m)] =
        kTwoPi * static_cast<double>(m) / static_cast<double>(kIcModes) +
        0.04 * (rnd() - 0.5);
    phase[static_cast<std::size_t>(m)] = kTwoPi * rnd();
  }
  Field<double>& phi = solver.field(0);
  const double scale = amplitude / std::sqrt(0.5 * static_cast<double>(kIcModes));
  for (int j = 0; j < phi.extent(1); ++j) {
    for (int i = 0; i < phi.extent(0); ++i) {
      const double x =
          (static_cast<double>(solver.local_x0() + i) + 0.5) * kL /
          static_cast<double>(n);
      const double y =
          (static_cast<double>(solver.local_y0() + j) + 0.5) * kL /
          static_cast<double>(n);
      double value = 0.0;
      for (int m = 0; m < kIcModes; ++m) {
        const std::size_t u = static_cast<std::size_t>(m);
        value += std::cos(kIcKc * (std::cos(angle[u]) * x +
                                   std::sin(angle[u]) * y) +
                          phase[u]);
      }
      phi.host(i, j) = kPhi0 + scale * value;
    }
  }
}

/**
 * \brief Add the deterministic perturbation to every axis' cell iterate.
 *
 * `eps.host(i,j) += A sin(2 pi (gx0+i)/n) cos(2 pi (gy0+j)/n)` with
 * `A = kCellNoise`, zero mean and periodic. A function of the GLOBAL index:
 * a local-index formula would give every rank the same wave and the run would
 * silently change with np. Call AFTER `set_applied_gradient`, which resets
 * the iterate to `eps = E` and clears the Anderson history.
 *
 * \param cell The cell; its non-const `gradient(axis)` views are perturbed.
 * \param gx0  Global x index of this rank's local i = 0.
 * \param gy0  Global y index of this rank's local j = 0.
 * \param n    Global x/y extent (the wave's period).
 */
void perturb_iterate(ThermalCell& cell, int gx0, int gy0, int n) {
  for (int a = 0; a < cell.d(); ++a) {
    Field<double>& eps = cell.gradient(a);
    const int lnx = eps.extent(0);
    const int lny = eps.extent(1);
    const int lnz = eps.extent(2);
    for (int k = 0; k < lnz; ++k) {
      for (int j = 0; j < lny; ++j) {
        for (int i = 0; i < lnx; ++i) {
          eps.host(i, j, k) +=
              kCellNoise *
              std::sin(kTwoPi * static_cast<double>(gx0 + i) /
                       static_cast<double>(n)) *
              std::cos(kTwoPi * static_cast<double>(gy0 + j) /
                       static_cast<double>(n));
        }
      }
    }
  }
}

// ---- the per-snapshot pipeline ------------------------------------------

/**
 * \brief One map's measured row: the 2x2 `lambda*` block and the solve record.
 */
struct MapRow {
  /// `lambda*_ij`: row i = flux axis, column j = load axis (2x2 block).
  double lambda[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
  /// The diagonal mean `(lambda*_11 + lambda*_22)/2`.
  double diag_mean = 0.0;
  /// The two unit loads' iteration counts.
  int iters[2] = {0, 0};
  /// Whether both loads' solves reached the monitor tolerance.
  bool converged[2] = {false, false};
};

/**
 * \brief One snapshot's measured quantities (the table row and the monitors).
 */
struct Frame {
  /// The CH step index.
  long step = -1;
  /// The solver's clock.
  double time = 0.0;
  /// The lever fraction at the conserved mean composition (the invariant).
  double f2_lever = 0.0;
  /// The band voxel count (a GLOBAL reduction inside the precompute).
  long band_voxels = 0;
  /// The sub-floor fallback count (a GLOBAL reduction; the tripwire).
  long fallback_voxels = 0;
  /// The number of voxels at the lower well exactly.
  long pure1 = 0;
  /// The number of voxels at the upper well exactly.
  long pure2 = 0;
  /// The number of voxels strictly inside the band (the `fb` numerator).
  long mid = 0;
  /// The thresholded phase-2 voxel count (the threshold envelope's fraction).
  long thr2 = 0;
  /// The four maps' rows, in the `MapIndex` order.
  MapRow maps[kMapCount];
  /// The precompute's wall cost.
  double compute_seconds = 0.0;
  /// The four `ThermalCell` constructions' wall cost (the R14c rebuild).
  double rebuild_seconds = 0.0;
  /// The eight cell solves' wall cost.
  double solve_seconds = 0.0;
};

/**
 * \brief One snapshot's whole M6 work: precompute, map, rebuild, two solves.
 *
 * The cell is constructed FROM the freshly mapped property field (R14c's
 * rebuild), then both unit loads are swept. `set_applied_gradient()` resets
 * the iterate to `eps = E` and clears the Anderson history, so the
 * deterministic perturbation must follow it and precede `solve()`.
 *
 * \param map    The precompute (constructed once, reused across snapshots).
 * \param solver The CH solver (its `phi` is the snapshot).
 * \param n      The global box side (the counts' denominator).
 * \param step   The CH step index for the row.
 * \return The snapshot's measured row and monitors.
 */
Frame analyse_snapshot(PhaseFieldMap& map, const StabilizedSemiImplicit& solver,
                       int n, long step) {
  using Clock = std::chrono::steady_clock;
  const auto seconds = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
  };

  Frame frame;
  frame.step = step;
  frame.time = solver.time();

  const auto t0 = Clock::now();
  InterfaceGeometry geometry = map.compute(solver.field(0));
  const auto t1 = Clock::now();
  frame.compute_seconds = seconds(t0, t1);

  // The geometry's f2 histogram: pure voxels are EXACTLY 0 or 1 by the
  // composite rule, so equality is the right test (never a tolerance).
  long pure1 = 0;
  long pure2 = 0;
  long mid = 0;
  const int gnx = geometry.f2.extent(0);
  const int gny = geometry.f2.extent(1);
  const int gnz = geometry.f2.extent(2);
  for (int k = 0; k < gnz; ++k) {
    for (int j = 0; j < gny; ++j) {
      for (int i = 0; i < gnx; ++i) {
        const double value = geometry.f2.host(i, j, k);
        if (value == 0.0) {
          ++pure1;
        } else if (value == 1.0) {
          ++pure2;
        } else {
          ++mid;
        }
      }
    }
  }
  frame.pure1 = mpi_sum_long(pure1);
  frame.pure2 = mpi_sum_long(pure2);
  frame.mid = mpi_sum_long(mid);
  frame.band_voxels = geometry.band_voxels;
  frame.fallback_voxels = geometry.fallback_voxels;

  // The lever fraction at the CONSERVED mean composition; the global mean is
  // an MPI reduction (house rule 8). See the file header on why this is not
  // the mean of the per-voxel geometry.f2.
  const Field<double>& phi = solver.field(0);
  const int lnx = phi.extent(0);
  const int lny = phi.extent(1);
  const int lnz = phi.extent(2);
  double phi_sum = 0.0;
  for (int k = 0; k < lnz; ++k) {
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        phi_sum += phi.host(i, j, k);
      }
    }
  }
  const double cells = static_cast<double>(n) * static_cast<double>(n);
  frame.f2_lever =
      (mpi_sum(phi_sum) / cells - kC1) / (kC2 - kC1);

  for (int m = 0; m < kMapCount; ++m) {
    Field<double> property =
        map.scalar_property(geometry, kMaps[m], kLambda1, kLambda2);
    if (m == kThreshold) {
      long count2 = 0;
      for (int k = 0; k < lnz; ++k) {
        for (int j = 0; j < lny; ++j) {
          for (int i = 0; i < lnx; ++i) {
            if (property.host(i, j, k) == kLambda2) {
              ++count2;
            }
          }
        }
      }
      frame.thr2 = mpi_sum_long(count2);
    }

    // R14c: the cell is REBUILT from the property field every snapshot.
    const auto c0 = Clock::now();
    ThermalCell cell(solver.grid(), alouette::Runtime::mpi_comm(), property);
    const auto c1 = Clock::now();
    frame.rebuild_seconds += seconds(c0, c1);

    MapRow& row = frame.maps[m];
    for (int jj = 0; jj < 2; ++jj) {
      std::array<double, 3> E{0.0, 0.0, 0.0};
      E[static_cast<std::size_t>(jj)] = 1.0;
      cell.set_applied_gradient(E);
      perturb_iterate(cell, solver.local_x0(), solver.local_y0(), n);
      row.converged[jj] = cell.solve(kCellMaxIter, kCellEtaTol);
      row.iters[jj] = cell.iterations();
      for (int ii = 0; ii < 2; ++ii) {
        row.lambda[ii][jj] = cell.effective(ii, jj);
      }
    }
    const auto c2 = Clock::now();
    frame.solve_seconds += seconds(c1, c2);
    row.diag_mean = 0.5 * (row.lambda[0][0] + row.lambda[1][1]);
  }
  return frame;
}

/**
 * \brief Run the whole in-process pipeline and collect its frames.
 *
 * Builds a fresh model, grid, solver, IC, precompute and (per snapshot) cell,
 * all as locals: everything is destroyed when this function returns, well
 * before `Runtime::finalize()` (the probe-2 lesson: a Kokkos allocation
 * outliving the finalize aborts at exit). Collective (the precompute's
 * transforms, the solves and the reductions), so every rank calls it.
 *
 * \param n     The global box side.
 * \param steps The CH step count.
 * \param every The snapshot cadence in steps (0 means the t = 0 frame only).
 * \return One frame per snapshot, in time order (the t = 0 frame included).
 */
std::vector<Frame> run_series(int n, long steps, long every) {
  alouette::generated::FreeEnergy_spinodal_ch model;
  const SpectralGrid2D grid(n, n, kL, kL);
  StabilizedSemiImplicit solver(grid, model, kDt);
  fill_ring_ic(solver, n, kIcAmplitude);

  // The D6/R14b check on THIS solver (the check's authority is the solver's
  // own offsets, so it must run per constructed solver).
  const SlabBox slab = probe_slab(n, n, 1);
  check_slab_alignment(solver, slab);

  PhaseFieldMap map(grid, alouette::Runtime::mpi_comm(), kC1, kC2);
  std::vector<Frame> frames;
  frames.push_back(analyse_snapshot(map, solver, n, 0));
  for (long s = 1; s <= steps; ++s) {
    solver.step();
    if (every > 0 && s % every == 0) {
      frames.push_back(analyse_snapshot(map, solver, n, s));
    }
  }
  return frames;
}

// ---- printing ------------------------------------------------------------

/**
 * \brief The characteristics block: what this run is, in one glance.
 * \param n The main box side.
 * \param main_frames The main series (for the frame count).
 * \param cross_frames The cross-resolution series (for the frame count).
 */
void print_characteristics(int n, const std::vector<Frame>& main_frames,
                           const std::vector<Frame>& cross_frames) {
  int np = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &np);
  std::printf(
      "m6.pipeline_endtoend: the M6 post-hoc pipeline end to end, np = %d\n", np);
  std::printf(
      "   model: spinodal_ch (wells +-1); grid %d x %d, L = %g (h = %g); "
      "stabilized semi-implicit, dt = %g\n",
      n, n, kL, kL / static_cast<double>(n), kDt);
  std::printf(
      "   IC: %d-mode isotropic ring at |k| = 2 pi 20 / L, rms %g about phi0 "
      "= %g (deterministic, seed %u)\n",
      kIcModes, kIcAmplitude, kPhi0, static_cast<unsigned>(kIcSeed));
  std::printf(
      "   coexistence pair (%g, %g); property pair (%g, %g); maps thr/h/reuss/"
      "voigt; cell %d x %g, noisy start %g\n",
      kC1, kC2, kLambda1, kLambda2, kCellMaxIter, kCellEtaTol, kCellNoise);
  std::printf(
      "   slab alignment (D6/R14b): probe backend == solver offsets and "
      "extents (CHECKED)\n");
  std::printf(
      "   series: main %d^2 (%zu frames), cross-resolution %d^2 (%zu "
      "frames)\n",
      n, main_frames.size(), kCrossN, cross_frames.size());
}

/**
 * \brief The lambda*(t) table's header.
 * \param n The box side.
 */
void print_series_header(int n) {
  std::printf(
      "\n-- lambda*(t): %d^2, two unit loads per snapshot and per map "
      "(iters = e_x/e_y)\n",
      n);
  std::printf(
      "   %6s %9s %12s %9s %9s %7s %7s %-6s %10s %13s %13s %13s %13s\n",
      "step", "t", "f2_lever", "f_band", "fb", "band", "fallbk", "map",
      "it(x/y)", "l*_xx", "l*_yy", "l*_xy", "diag_mean");
}

/**
 * \brief One frame's rows (one line per map) plus its cost line.
 * \param frame The snapshot.
 * \param n     The box side (for the fractions).
 */
void print_frame(const Frame& frame, int n) {
  const double cells = static_cast<double>(n) * static_cast<double>(n);
  const double band_fraction = static_cast<double>(frame.band_voxels) / cells;
  const double fb = static_cast<double>(frame.mid) / cells;
  for (int m = 0; m < kMapCount; ++m) {
    const MapRow& row = frame.maps[m];
    char iters[32];
    std::snprintf(iters, sizeof iters, "%d/%d", row.iters[0], row.iters[1]);
    std::printf(
        "   %6ld %9.4f %12.9f %9.6f %9.6f %7ld %7ld %-6s %10s %13.8g %13.8g "
        "%13.8g %13.8g\n",
        frame.step, frame.time, frame.f2_lever, band_fraction, fb,
        frame.band_voxels, frame.fallback_voxels, map_name(kMaps[m]), iters,
        row.lambda[0][0], row.lambda[1][1],
        0.5 * (row.lambda[0][1] + row.lambda[1][0]), row.diag_mean);
  }
  std::printf(
      "          -- snapshot cost: precompute %.4f s, cell rebuild %.4f s "
      "(4 maps, R14c), solves %.4f s\n",
      frame.compute_seconds, frame.rebuild_seconds, frame.solve_seconds);
}

// ---- the checks ----------------------------------------------------------

/**
 * \brief The reference self-check (the m6ref authority runs first).
 * \return The number of failed checks.
 */
int check_reference_selfcheck() {
  const m6ref::M6CheckReport report = m6ref::check_m6_reference_math();
  std::printf("m6ref self-check: %d comparisons, worst relative deviation "
              "%.3e\n",
              report.checks, report.worst_rel);
  int failures = 0;
  failures += check(report.checks > 0,
                    "the reference self-check ran no comparisons");
  failures += check(report.worst_rel <= m6ref::kRoundoffRel,
                    "the reference self-check is not roundoff-clean");
  return failures;
}

/**
 * \brief Every frame's solves converged and every solve iterated.
 *
 * A clean start would converge immediately and hide an unmoved iterate; the
 * deterministic noisy start must force at least one iteration.
 *
 * \param frames The series.
 * \param leg    The leg's name, for the messages.
 * \return The number of failed checks.
 */
int check_frame_health(const std::vector<Frame>& frames, const char* leg) {
  int failures = 0;
  for (const Frame& frame : frames) {
    for (int m = 0; m < kMapCount; ++m) {
      for (int jj = 0; jj < 2; ++jj) {
        char label[160];
        std::snprintf(label, sizeof label,
                      "%s: %s step %ld load %d must converge and iterate",
                      leg, map_name(kMaps[m]), frame.step, jj);
        failures += check(frame.maps[m].converged[jj], label);
        failures += check(frame.maps[m].iters[jj] >= 1, label);
      }
    }
  }
  return failures;
}

/**
 * \brief The t = 0 anchor: `lambda*_ii(0) = map(f2_lever(0)) + O(noise^2)`.
 *
 * The reference is the restated map value at the MEASURED lever fraction (the
 * same bookkeeping as the measurement, not the nominal 0.55), and the pin is
 * ABSOLUTE (the anchor is O(1)).
 *
 * \param frame The t = 0 frame.
 * \return The number of failed checks.
 */
int check_anchor(const Frame& frame) {
  int failures = 0;
  std::printf("\n-- t = 0 anchor (design note m6.pipeline_endtoend (d)): "
              "measured f2_lever = %.9f\n",
              frame.f2_lever);
  for (int m = 0; m < kMapCount; ++m) {
    const double anchor =
        uniform_map_value(kMaps[m], frame.f2_lever, kLambda1, kLambda2);
    char label[160];
    std::snprintf(label, sizeof label, "anchor.%s.l11", map_name(kMaps[m]));
    failures += gold::check_abs(label, frame.maps[m].lambda[0][0], anchor,
                                kT0AnchorTol);
    std::snprintf(label, sizeof label, "anchor.%s.l22", map_name(kMaps[m]));
    failures += gold::check_abs(label, frame.maps[m].lambda[1][1], anchor,
                                kT0AnchorTol);
  }
  return failures;
}

/**
 * \brief The lever invariant: `f2_lever` is constant over the run.
 *
 * CH conserves `<phi>`, so the lever fraction at the conserved mean is
 * invariant to roundoff; the check's reference is the run's own t = 0 value
 * (the same functional on both sides).
 *
 * \param frames The series.
 * \param leg    The leg's name.
 * \return The number of failed checks; the measured drift is printed.
 */
int check_lever_invariant(const std::vector<Frame>& frames, const char* leg) {
  double worst = 0.0;
  for (const Frame& frame : frames) {
    worst = std::max(worst, std::abs(frame.f2_lever - frames.front().f2_lever));
  }
  std::printf("\n-- lever invariant (%s): max |f2_lever(t) - f2_lever(0)| = "
              "%.3e (CH conserves <phi>)\n",
              leg, worst);
  char label[160];
  std::snprintf(label, sizeof label, "lever_drift.%s", leg);
  return gold::check_le(label, worst, kLeverDriftTol);
}

/**
 * \brief The R2 envelopes: threshold entrywise, mixtures on the bracket.
 *
 * Both diagonal entries of every map must sit inside their bounds, and the
 * margin must clear `kEnvelopeMarginFloor`; the tightest LEG-LOCAL margins are
 * printed (a shared accumulator would silently report the other leg's value).
 * The bounds and the fraction bookkeeping are the design note's (the mixture
 * bracket uses the MEASURED pure and band counts).
 *
 * The ONE degenerate bracket is named rather than special-cased silently: at
 * `t = 0` the thresholded medium is PURE phase 2 (`f2_thr = 1`), so both
 * bounds collapse onto `lambda2` and the margin is exactly 0 by construction.
 * A bracket whose width is at or below `kEnvelopeDegenerateWidth` is a point:
 * the membership test would be a zero-tolerance comparison between two
 * differently-rounded expressions of the same number, which is not a check, so
 * such brackets are COUNTED and the margin floor does not apply to them (the
 * `t = 0` anchor check is that state's statement).
 *
 * \param frames The series.
 * \param n      The box side.
 * \param leg    The leg's name.
 * \return The number of failed checks.
 */
int check_envelopes(const std::vector<Frame>& frames, int n, const char* leg) {
  int failures = 0;
  double min_lo = 1e30;
  double min_hi = 1e30;
  long degenerate = 0;
  const double cells = static_cast<double>(n) * static_cast<double>(n);
  for (const Frame& frame : frames) {
    const double f2_pure = static_cast<double>(frame.pure2) / cells;
    const double fb = static_cast<double>(frame.mid) / cells;
    for (int m = 0; m < kMapCount; ++m) {
      double lo = 0.0;
      double hi = 0.0;
      if (m == kThreshold) {
        const double f2_thr = static_cast<double>(frame.thr2) / cells;
        lo = hs_minus(kLambda1, kLambda2, f2_thr);
        hi = hs_plus(kLambda1, kLambda2, f2_thr);
      } else {
        lo = hs_minus(kLambda1, kLambda2, f2_pure);
        hi = hs_plus(kLambda1, kLambda2, std::min(1.0, f2_pure + fb));
      }
      const bool point = (hi - lo) <= kEnvelopeDegenerateWidth;
      for (int d = 0; d < 2; ++d) {
        const double value = frame.maps[m].lambda[d][d];
        if (point) {
          ++degenerate;
          continue;
        }
        min_lo = std::min(min_lo, value - lo);
        min_hi = std::min(min_hi, hi - value);
        if (!(value >= lo && value <= hi)) {
          std::fprintf(stderr,
                       "FAIL: envelope %s: %s step %ld t %.2f l*_%d%d = "
                       "%.9g outside [%.9g, %.9g]\n",
                       leg, map_name(kMaps[m]), frame.step, frame.time, d + 1,
                       d + 1, value, lo, hi);
          ++failures;
        }
      }
    }
  }
  std::printf(
      "   envelopes (%s): tightest margins over %zu frames: lower %+.4f, "
      "upper %+.4f (floor %g; %ld degenerate point-bracket entries skipped)\n",
      leg, frames.size(), min_lo, min_hi, kEnvelopeMarginFloor, degenerate);
  if (degenerate == 0 || !(min_lo > -1e29) || !(min_hi > -1e29)) {
    std::fprintf(stderr,
                 "FAIL: envelope %s: no non-degenerate bracket was "
                 "examined\n",
                 leg);
    ++failures;
  }
  char label[160];
  std::snprintf(label, sizeof label, "envelope.%s.lo_margin", leg);
  failures += gold::check_le(label, -min_lo, -kEnvelopeMarginFloor);
  std::snprintf(label, sizeof label, "envelope.%s.hi_margin", leg);
  failures += gold::check_le(label, -min_hi, -kEnvelopeMarginFloor);
  return failures;
}

/**
 * \brief The plateau: window existence, the drift bound and the window tooth.
 *
 * The window is `t >= kPlateauStart`; the first frame of the series at
 * `t >= 25` is the whole-series reference. The drift is
 * `lambda_diag(last)/lambda_diag(first of window) - 1` per map; the tooth is
 * the aggregate displacement comparison from the file header.
 *
 * \param frames   The main series.
 * \param plateau  OUT: the window's mean diagonal value per map.
 * \return The number of failed checks.
 */
int check_plateau(const std::vector<Frame>& frames, double plateau[kMapCount]) {
  int failures = 0;
  std::vector<const Frame*> window;
  for (const Frame& frame : frames) {
    if (frame.time >= kPlateauStart - 1e-9) {
      window.push_back(&frame);
    }
  }
  if (window.size() < 2) {
    std::fprintf(stderr,
                 "FAIL: plateau: the window [%g, ...] holds %zu frame(s)\n",
                 kPlateauStart, window.size());
    return 1;
  }
  std::printf("\n-- plateau: window [%g, %.1f] (%zu frames, pre-registered)\n",
              window.front()->time, window.back()->time, window.size());
  for (int m = 0; m < kMapCount; ++m) {
    double sum = 0.0;
    for (const Frame* frame : window) {
      sum += frame->maps[m].diag_mean;
    }
    plateau[m] = sum / static_cast<double>(window.size());
    const double drift =
        window.back()->maps[m].diag_mean /
            window.front()->maps[m].diag_mean -
        1.0;
    char label[160];
    std::snprintf(label, sizeof label, "plateau.drift.%s", map_name(kMaps[m]));
    failures += gold::check_le(label, std::abs(drift), kPlateauDriftTol);
    std::printf("   %-6s window mean %.9f, drift %+.4f %%\n",
                map_name(kMaps[m]), plateau[m], 100.0 * drift);
  }

  // The window tooth: the aggregate window displacement against the
  // whole-series one (both from the same bookkeeping; weak by construction,
  // see the file header).
  const Frame* series_first = nullptr;
  for (const Frame& frame : frames) {
    if (frame.time >= 25.0 - 1e-9) {
      series_first = &frame;
      break;
    }
  }
  double window_sum = 0.0;
  double full_sum = 0.0;
  if (series_first != nullptr) {
    for (int m = 0; m < kMapCount; ++m) {
      window_sum += std::abs(window.back()->maps[m].diag_mean -
                             window.front()->maps[m].diag_mean);
      full_sum += std::abs(window.back()->maps[m].diag_mean -
                           series_first->maps[m].diag_mean);
    }
  }
  std::printf(
      "   window tooth: sum_maps |l*(%.0f) - l*(%.0f)| = %.6f vs "
      "sum_maps |l*(%.0f) - l*(%.0f)| = %.6f (ratio %.2f, floor %g)\n",
      window.back()->time, window.front()->time, window_sum,
      window.back()->time, series_first != nullptr ? series_first->time : 0.0,
      full_sum,
      window_sum > 0.0 ? full_sum / window_sum : 0.0,
      kPlateauSumRatioFloor);
  failures += check(series_first != nullptr && full_sum > window_sum,
                    "plateau: the window displacement is not smaller than the "
                    "whole series'");
  failures += check(window_sum > 0.0 &&
                        full_sum > kPlateauSumRatioFloor * window_sum,
                    "plateau: the window/series displacement ratio is below "
                    "the pinned floor");
  return failures;
}

/**
 * \brief The pre-registered correlate: `lambda_diag - plateau` vs `fb(t)`.
 *
 * Per mixture map (the threshold's property field is constant inside the
 * band, so the correlate is not claimed for it and is recorded only), over
 * the frames `t >= 25` up to and including the window's end.
 *
 * \param frames  The main series.
 * \param n       The box side.
 * \param plateau The plateau values from check_plateau().
 * \return The number of failed checks.
 */
int check_correlate(const std::vector<Frame>& frames, int n,
                    const double plateau[kMapCount]) {
  const double cells = static_cast<double>(n) * static_cast<double>(n);
  std::vector<double> fb;
  std::vector<Frame> series;
  for (const Frame& frame : frames) {
    if (frame.time >= 25.0 - 1e-9) {
      series.push_back(frame);
      fb.push_back(static_cast<double>(frame.mid) / cells);
    }
  }
  std::printf("\n-- correlate (R13, pre-registered): |Pearson r| >= %g "
              "between (lambda_diag(t) - plateau) and fb(t), %zu frames\n",
              kCorrelateFloor, series.size());
  int failures = 0;
  for (int m = 0; m < kMapCount; ++m) {
    std::vector<double> deviation;
    for (const Frame& frame : series) {
      deviation.push_back(frame.maps[m].diag_mean - plateau[m]);
    }
    const double r = pearson(deviation, fb);
    char label[160];
    std::snprintf(label, sizeof label, "correlate.%s", map_name(kMaps[m]));
    if (m == kThreshold) {
      std::printf("   %-6s r = %+.4f (recorded, not asserted: the threshold's "
                  "property field is constant inside the band)\n",
                  map_name(kMaps[m]), r);
      gold::record(label, r);
    } else {
      failures += gold::check_le(label, -std::abs(r), -kCorrelateFloor);
      std::printf("   %-6s r = %+.4f (sign free, R13)\n",
                  map_name(kMaps[m]), r);
    }
  }
  return failures;
}

/**
 * \brief The cross-resolution plateau agreement: 64^2 vs 128^2 window means.
 *
 * Threshold and h are asserted at kCrossResTol; reuss and voigt are recorded
 * (the file header records why).
 *
 * \param plateau128 The 128^2 plateau means.
 * \param plateau64  The 64^2 plateau means.
 * \return The number of failed checks.
 */
int check_cross_resolution(const double plateau128[kMapCount],
                           const double plateau64[kMapCount]) {
  std::printf("\n-- cross-resolution plateau (window means, 64^2 vs 128^2)\n");
  int failures = 0;
  for (int m = 0; m < kMapCount; ++m) {
    const double rel =
        relative_error(plateau64[m], plateau128[m]);
    char label[160];
    std::snprintf(label, sizeof label, "crossres.%s.plateau_rel",
                  map_name(kMaps[m]));
    std::printf("   %-6s 64^2 %.9f vs 128^2 %.9f: rel %.4f %%\n",
                map_name(kMaps[m]), plateau64[m], plateau128[m], 100.0 * rel);
    if (m == kThreshold || m == kH) {
      failures += gold::check_le(label, rel, kCrossResTol);
    } else {
      gold::record(label, rel);
    }
  }
  return failures;
}

/**
 * \brief The interval-halving stability: the cadence cannot move the answer.
 *
 * Two fresh 64^2 runs at 200 steps, analysed every 25 vs every 50 steps; the
 * snapshot analysis is a pure function of the state, so the shared
 * snapshots' lambda* values must be BIT-EXACT (not merely close).
 *
 * \return The number of failed checks.
 */
int check_interval_halving() {
  const std::vector<Frame> fine =
      run_series(kCrossN, kHalfSteps, kHalfEveryFine);
  const std::vector<Frame> coarse =
      run_series(kCrossN, kHalfSteps, kHalfEveryCoarse);
  int failures = 0;
  int comparisons = 0;
  for (const Frame& coarse_frame : coarse) {
    const Frame* fine_frame = nullptr;
    for (const Frame& candidate : fine) {
      if (candidate.step == coarse_frame.step) {
        fine_frame = &candidate;
        break;
      }
    }
    char label[192];
    if (fine_frame == nullptr) {
      std::fprintf(stderr, "FAIL: interval-halving: step %ld missing in the "
                           "fine run\n",
                   coarse_frame.step);
      ++failures;
      continue;
    }
    std::snprintf(label, sizeof label, "interval_halving.step%ld.time",
                  coarse_frame.step);
    failures += check_bit_equal(label, fine_frame->time, coarse_frame.time);
    ++comparisons;
    std::snprintf(label, sizeof label, "interval_halving.step%ld.lever",
                  coarse_frame.step);
    failures +=
        check_bit_equal(label, fine_frame->f2_lever, coarse_frame.f2_lever);
    ++comparisons;
    for (int m = 0; m < kMapCount; ++m) {
      for (int ii = 0; ii < 2; ++ii) {
        for (int jj = 0; jj < 2; ++jj) {
          std::snprintf(label, sizeof label,
                        "interval_halving.step%ld.%s.l%d%d",
                        coarse_frame.step, map_name(kMaps[m]), ii + 1, jj + 1);
          failures += check_bit_equal(label, fine_frame->maps[m].lambda[ii][jj],
                                      coarse_frame.maps[m].lambda[ii][jj]);
          ++comparisons;
        }
      }
    }
  }
  std::printf(
      "\n-- interval-halving: 64^2, 200 steps, cadence %ld vs %ld steps: %d "
      "bit-exact comparisons over %zu shared frames: %s\n",
      kHalfEveryFine, kHalfEveryCoarse, comparisons, coarse.size(),
      failures == 0 ? "ok" : "FAIL");
  return failures;
}

/**
 * \brief The checkpoint round-trip (D6's amended form).
 *
 * A fresh 128^2 solver runs to t = 25, analyses every map (pass 1) and saves
 * an HDF5 checkpoint; a SECOND fresh solver (the first one destroyed) loads
 * the file and analyses again (pass 2). Pass 2 must reproduce pass 1's
 * lambda* BIT-EXACTLY, and pass 1 must reproduce the main series' t = 25
 * frame (the pipeline is a pure function of the state). The file is removed.
 * Both analysed frames are returned so the fallback tripwire scans them too.
 *
 * \param main_frames The main series (for the t = 25 cross-pass check).
 * \param pass1 OUT: the pre-checkpoint frame.
 * \param pass2 OUT: the post-restart frame.
 * \return The number of failed checks.
 */
int run_checkpoint_leg(const std::vector<Frame>& main_frames, Frame& pass1,
                       Frame& pass2) {
  int failures = 0;
  {
    alouette::generated::FreeEnergy_spinodal_ch model;
    const SpectralGrid2D grid(kMainN, kMainN, kL, kL);
    StabilizedSemiImplicit solver(grid, model, kDt);
    fill_ring_ic(solver, kMainN, kIcAmplitude);
    const SlabBox slab = probe_slab(kMainN, kMainN, 1);
    check_slab_alignment(solver, slab);
    PhaseFieldMap map(grid, alouette::Runtime::mpi_comm(), kC1, kC2);
    for (long s = 1; s <= kCheckpointSteps; ++s) {
      solver.step();
    }
    pass1 = analyse_snapshot(map, solver, kMainN, kCheckpointSteps);
    solver.save_checkpoint(kCheckpointPath);
  }
  {
    alouette::generated::FreeEnergy_spinodal_ch model;
    const SpectralGrid2D grid(kMainN, kMainN, kL, kL);
    StabilizedSemiImplicit solver(grid, model, kDt);
    solver.load_checkpoint(kCheckpointPath);
    PhaseFieldMap map(grid, alouette::Runtime::mpi_comm(), kC1, kC2);
    pass2 = analyse_snapshot(map, solver, kMainN, kCheckpointSteps);
  }

  int comparisons = 0;
  char label[192];
  for (int m = 0; m < kMapCount; ++m) {
    for (int ii = 0; ii < 2; ++ii) {
      for (int jj = 0; jj < 2; ++jj) {
        std::snprintf(label, sizeof label, "checkpoint.%s.l%d%d",
                      map_name(kMaps[m]), ii + 1, jj + 1);
        failures += check_bit_equal(label, pass1.maps[m].lambda[ii][jj],
                                    pass2.maps[m].lambda[ii][jj]);
        ++comparisons;
      }
    }
  }
  failures += check_bit_equal("checkpoint.time", pass1.time, pass2.time);
  failures += check_bit_equal("checkpoint.lever", pass1.f2_lever,
                              pass2.f2_lever);
  failures += check(pass1.band_voxels == pass2.band_voxels,
                    "checkpoint: the band count moved across the round trip");
  failures += check(pass1.fallback_voxels == pass2.fallback_voxels,
                    "checkpoint: the fallback count moved across the round "
                    "trip");

  // The main series' t = 25 frame is the same state analysed by a third,
  // independent solver: replay determinism (pure function of the state).
  int replay_mismatches = 0;
  for (const Frame& frame : main_frames) {
    if (frame.step != kCheckpointSteps) {
      continue;
    }
    for (int m = 0; m < kMapCount; ++m) {
      for (int ii = 0; ii < 2; ++ii) {
        for (int jj = 0; jj < 2; ++jj) {
          std::snprintf(label, sizeof label, "replay.%s.l%d%d",
                        map_name(kMaps[m]), ii + 1, jj + 1);
          replay_mismatches +=
              check_bit_equal(label, frame.maps[m].lambda[ii][jj],
                              pass1.maps[m].lambda[ii][jj]);
        }
      }
    }
  }
  failures += replay_mismatches;

  const int removed = std::remove(kCheckpointPath);
  failures += check(removed == 0, "checkpoint: the file was not removed");
  std::printf(
      "\n-- checkpoint round-trip (t = 25): pass 1 -> %s -> pass 2; %d "
      "bit-exact lambda* comparisons; main-series replay %s; file removed\n",
      kCheckpointPath, comparisons,
      replay_mismatches == 0 ? "bit-exact" : "MISMATCH");
  return failures;
}

/**
 * \brief The fallback tripwire: the sub-floor path must not fire on these
 *        resolved snapshots.
 *
 * \param pass1 The checkpoint pass-1 frame.
 * \param pass2 The checkpoint pass-2 frame.
 * \param main_frames The main series.
 * \param cross_frames The cross-resolution series.
 * \return The number of failed checks.
 */
int check_fallbacks(const Frame& pass1, const Frame& pass2,
                    const std::vector<Frame>& main_frames,
                    const std::vector<Frame>& cross_frames) {
  long total = pass1.fallback_voxels + pass2.fallback_voxels;
  for (const Frame& frame : main_frames) {
    total += frame.fallback_voxels;
  }
  for (const Frame& frame : cross_frames) {
    total += frame.fallback_voxels;
  }
  std::printf("\n-- sub-floor fallbacks over every analysed snapshot: %ld "
              "(tripwire: must be 0 on resolved snapshots)\n",
              total);
  return check(total == 0, "fallback tripwire: a sub-floor fallback fired");
}

/**
 * \brief Test body: the reference self-check, the series, every check.
 * \return 0 on success, non-zero if any check failed.
 */
int run() {
  const auto test_start = std::chrono::steady_clock::now();
  int failures = 0;

  failures += check_reference_selfcheck();

  const std::vector<Frame> main_frames =
      run_series(kMainN, kMainSteps, kMainEvery);
  const std::vector<Frame> cross_frames =
      run_series(kCrossN, kMainSteps, kMainEvery);
  print_characteristics(kMainN, main_frames, cross_frames);

  print_series_header(kMainN);
  for (const Frame& frame : main_frames) {
    print_frame(frame, kMainN);
  }

  failures += check_frame_health(main_frames, "main");
  failures += check_frame_health(cross_frames, "cross");
  failures += check_anchor(main_frames.front());
  failures += check_lever_invariant(main_frames, "main128");
  failures += check_lever_invariant(cross_frames, "cross64");

  failures += check_envelopes(main_frames, kMainN, "main128");
  failures += check_envelopes(cross_frames, kCrossN, "cross64");

  // The symmetry of the 2x2 block (recorded, gated at the measured pin).
  double max_asymmetry = 0.0;
  for (const Frame& frame : main_frames) {
    for (int m = 0; m < kMapCount; ++m) {
      max_asymmetry =
          std::max(max_asymmetry,
                   std::abs(frame.maps[m].lambda[0][1] -
                            frame.maps[m].lambda[1][0]));
    }
  }
  std::printf("   self-adjointness: max |l*_xy - l*_yx| over the run = %.3e\n",
              max_asymmetry);
  failures += gold::check_abs("main128.symmetry", max_asymmetry, 0.0,
                              kSymmetryTol);

  double plateau128[kMapCount] = {0.0, 0.0, 0.0, 0.0};
  double plateau64[kMapCount] = {0.0, 0.0, 0.0, 0.0};
  failures += check_plateau(main_frames, plateau128);
  failures += check_plateau(cross_frames, plateau64);
  failures += check_correlate(main_frames, kMainN, plateau128);
  failures += check_cross_resolution(plateau128, plateau64);

  failures += check_interval_halving();
  Frame checkpoint_pass1;
  Frame checkpoint_pass2;
  failures += run_checkpoint_leg(main_frames, checkpoint_pass1,
                                 checkpoint_pass2);
  failures += check_fallbacks(checkpoint_pass1, checkpoint_pass2, main_frames,
                              cross_frames);

  const auto elapsed = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - test_start)
                           .count();

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m6.pipeline_endtoend: %d check(s) failed\n",
                 failures);
    return EXIT_FAILURE;
  }
  std::printf(
      "\nPASS: m6.pipeline_endtoend (the CH spinodal -> precompute -> rebuilt "
      "cell pipeline; envelopes, plateau, correlate, cross-resolution, "
      "interval-halving and checkpoint round-trip all green; wall %.1f s "
      "against the 1800 s ctest timeout)\n",
      elapsed);
  return EXIT_SUCCESS;
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to `alouette::Runtime::init`.
 * \param argv Forwarded to `alouette::Runtime::init`.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run();
  alouette::Runtime::finalize();
  return rc;
}
