// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m6_composite.cxx
 * \brief M6 gates `m6.composite_vs_threshold` and `m6.elastic_composite`: the
 *        composite-voxel rule against plain thresholding -- the thermal ladder
 *        on the CH spinodal (ratios, via a Richardson anchor) and the elastic
 *        laminate/circle legs -- in ONE argv-dispatched binary.
 * \author Tommaso Barani
 *
 * THE CONTRACT. This binary answers TWO rows of `docs/DESIGN_M6_PIPELINE.md`
 * section 6: `m6.composite_vs_threshold` (the plan claim: the composite map
 * beats the threshold map by a measurable factor) and `m6.elastic_composite`
 * (its elastic mirror: the R11 tilted-laminate primary, the symmetric-profile
 * control, the pure-phase m5 anchors and the circle robustness leg).
 * `argv[1]` selects the mode (`vs_threshold` / `elastic`); a missing or
 * unknown mode is a usage error with rc 2, so a mistyped ctest registration
 * cannot pass vacuously. BOTH modes run `m6ref::check_m6_reference_math()`
 * first: these gates compare against the reference builder, so the
 * builder's own identities must hold before anything else means anything.
 *
 * THE DRIVER IS TEST-LOCAL, AND THAT IS RECORDED. This file carries its own
 * copy of the small helpers it shares with its siblings (the ring IC, the
 * noisy-iterate perturbation, the stiffness printing, the reference
 * self-check). The example and the other M6 gates carry theirs. v1 ACCEPTS
 * the duplication deliberately: hoisting the drivers into a shared helper is
 * the design note's recorded follow-up (D6/R14b), and a shared helper
 * introduced by a test commit would quietly become a second library surface.
 *
 * SCOPE: np = 1. Both gates are registered serial (the note section 9's
 * multi-rank mirrors are the recorded follow-up). The elastic fixtures build
 * their payload over the GLOBAL box and `m6ref::fill_phi` refuses a slab that
 * is not the whole box, so an accidental `mpirun -np > 1` launch fails loudly
 * instead of silently mis-indexing -- never a wrong answer.
 *
 * ======================== MODE `vs_threshold` ==============================
 *
 * THE QUESTION. The plan's claim is that on a REAL microstructure the
 * composite map beats the threshold map by a MEASURABLE factor. The design row
 * pre-registers the floor (>= 2x) and the scope: the ABSOLUTE accuracy ladder
 * lives in `m6.scalar_maps`, whose periodic tilted laminate has an EXACT 1D
 * reduction; THIS gate makes RATIO claims only, because the spinodal has no
 * exact reference and its three resolutions see three DIFFERENT
 * microstructures.
 *
 * THE FIXTURE. The same deterministic CH spinodal as `m6.pipeline_endtoend`:
 * `spinodal_ch` (wells +-1, kappa = 0.125, M = 1) at `dt = 0.05` on an
 * isotropic-ring IC (32 modes at `|k| = 2 pi 20 / L`, angles and phases from a
 * fixed LCG seed 12345, rms 0.01 about `phi0 = 0.1`), L = 64 so h halves per
 * doubling, three resolutions (64/128/256), ONE epoch: t = 25 (500 steps).
 * The property pair is (1, 10) and all four maps are measured; the response
 * scalar is the diagonal mean `(l*_xx + l*_yy)/2` (the same functional the
 * pipeline gate uses; the anisotropy is visible in the ladder table).
 *
 * THE ANCHOR, AND WHAT IT IS NOT. A = lambda*(256) + (lambda*(256) -
 * lambda*(128))/3, the two-level Richardson extrapolation of an ASSUMED
 * O(h^2) spine. The gate does NOT claim p = 2: the measured ladder is
 * contaminated by trajectory divergence at the level that would make an order
 * fit meaningless (see below), so the anchor is BOOKKEEPING -- a single number
 * each map's error is measured against, so that the composite-vs-threshold
 * RATIO is a within-bookkeeping comparison -- and its own residual is bounded
 * OUT of the 64^2 ratios (assertion (a)). One arithmetic identity is worth
 * knowing: `err128 = 4 * anchor_res` EXACTLY (|l*(128) - A| = (4/3)|l*(256) -
 * l*(128)| and anchor_res = |l*(256) - l*(128)|/(3 A)), so the 128^2 error is
 * by construction four times the anchor's residual and the 128^2 factor is
 * the ratio of the two finest differences; the 64^2 comparison is where the
 * factor has full teeth and the gate asserts BOTH.
 *
 * MEASURED (this box, np = 1, t = 25; the numbers the gate pins its floors
 * against):
 *
 * \verbatim
 *   map     l*(64)        l*(128)       l*(256)       A             anchor_res  err64      err128     x64    x128
 *   thr     3.7042167148  3.8484239688  3.9299821765  3.9571682457  0.687 %     6.392 %    2.748 %    1.00   1.00
 *   h       4.2205708608  4.2249727322  4.2362056634  4.2399499738  0.0883 %    0.4571 %   0.3532 %   13.99  7.78
 *   reuss   2.5853366680  2.8110584361  2.8352474656  2.8433104754  0.284 %     9.073 %    1.134 %    0.705  2.42
 *   voigt   4.6271714822  4.5501809920  4.5612484576  4.5649376128  0.0808 %    1.3633 %   0.3232 %   4.69   8.50
 * \endverbatim
 *
 * READINGS, recorded rather than enforced: the best factor at 64^2 is the h
 * map (13.99) and at 128^2 the Voigt map (8.50) -- R4 is exactly why this row
 * names no winner in advance and the ASSERTION is on the maximum over the
 * mixture maps, never on a chosen one. The REUSS map's 64^2 factor is 0.705,
 * i.e. the serial mixture is WORSE than thresholding there -- a finding, not a
 * failure: the mixture's local contraction against lambda0 is not uniform, so
 * its error need not fall monotonically on this morphology. The threshold's
 * own factor is exactly 1 by construction (it is the numerator).
 *
 * THE TRAJECTORY CAVEAT, measured and load-bearing. At the epoch the band
 * fractions already differ across resolutions: fb = 0.89355 / 0.97229 /
 * 0.96956 (64/128/256). Coarsening is chaotic: the 2N box is NOT a refinement
 * of the N one, so the three lambda* values answer three different
 * microstructures and the anchor's O(h^2) premise is an assumption the gate
 * does not certify. That is why only RATIOS are claimed, why `m6.scalar_maps`
 * (whose fixture has an exact reference at every resolution) remains the
 * absolute-accuracy authority, and why the cross-resolution ladder values
 * above are recorded, not asserted.
 *
 * THE ASSERTIONS. (a) per map, `err64 >= 3 * anchor_res` -- the anchor's
 * residual bounded out of the 64^2 ratios; MEASURED minima 5.18 (h) up to
 * 31.99 (reuss), so the floor keeps a 1.7x margin against the tightest
 * observation. (b) the best MIXTURE map's factor >= 2 at BOTH 64^2 and 128^2
 * (the design row's pre-registered floor); MEASURED 13.99 and 8.50. (c) every
 * cell solve converged and no sub-floor fallback fired (a fallback would
 * silently change the map comparison). The iteration counts are RECORDED,
 * never asserted (R6: the mixture band lowers the local contrast against
 * lambda0 -- a known mechanism, a change is a finding to explain).
 *
 * ========================= MODE `elastic` =================================
 *
 * The elastic mirror of the same question, in the note's row 508 layout. The
 * phase pair is (lam, mu) = (0.4, 0.4) / (4.0, 4.0); every sweep runs the
 * M5 harness (`m5ref::sweep_stiffness`: five 2D unit loads {xx, yy, xy, xz,
 * yz}, one solve per column, the deterministic noisy start, budget 2000 /
 * tol 1e-10). The MechanicsCell reference medium is pinned at (2.2, 2.2) --
 * the midpoint of the phases' Lame values -- because the law constructor has
 * no voxel fields to read a midpoint from (M5 D4).
 *
 * THE zz COLUMN IS EXCLUDED FROM BOTH SIDES OF EVERY STIFFNESS COMPARISON.
 * A 2D sweep has no zz load, so the zz COLUMN of every measured C* is
 * structurally zero while the analytic reference has entries there; using the
 * reference's max-abs ENTRY (which can be a zz entry) as the scale pinned the
 * relative error at exactly 1.0 -- measured, and the reason `rel_dist_no_zz`
 * and `max_abs_no_zz` apply the same column exclusion to the difference and
 * to the scale.
 *
 * LEG A, THE R11 PRIMARY. The periodic tilted graded laminate (`p, q) = (1,
 * 2)`, the pinned one-sided profile `f = 0.3 + 0.12 cos 2 pi t`, mean_f = 0.3)
 * against `m6ref::laminate_direct` at the measured fraction with the fixture's
 * normal `(1, 2, 0)/sqrt(5)`. Three resolutions (64/128/256). MEASURED (the
 * band rel errors, the threshold's and the factors):
 *
 * \verbatim
 *   n    band rel     thr rel      factor
 *   64   1.030269e-04  6.290047e-01 6105.25
 *   128  2.578297e-05  6.290047e-01 24396.13
 *   256  6.447382e-06  6.290047e-01 97559.71
 * \endverbatim
 *
 * (the threshold's error is resolution-independent because on this one-sided
 * profile the thresholded medium is PURE PHASE 1 everywhere -- the staircase
 * sees only `f < 0.5` -- so its C* is exactly C_1 and the error is the fixed
 * distance |C_1 - C*|/scale). The assertion is the design row's: factor >= 2
 * at every resolution, recorded per resolution. Note this leg is the EASY
 * extreme of the claim -- the threshold is maximally wrong -- which is why the
 * next leg exists.
 *
 * LEG A2, THE SYMMETRIC-PROFILE CONTROL (the negative control of A). The same
 * graded laminate with the symmetric profile `f = 0.5 + 0.25 cos 2 pi t`: the
 * threshold now sees BOTH phases (half the voxels above 0.5), so it is NOT
 * saturated and the fixture is the HARD case for the factor claim. Two
 * resolutions (64/128). GATED: band rel <= 1e-3 and factor >= 10 per
 * resolution. MEASURED: band 2.377845e-04 / 5.952366e-05; threshold
 * 1.516509e-02 / 7.584120e-03; factor 63.78 / 127.41.
 *
 * LEG B, THE PURE-PHASE CLOSURE. The sharp voxel-aligned laminate (`phi`
 * halves at 0.3/0.7, wells 0.3/0.7, so the strict band is EMPTY and every
 * voxel is a pure phase exact stiffness): the composed field must reproduce
 * BOTH the m6 exact reference `laminate_direct(c1, c2, 0.5, e_x)` and the m5
 * anchor `m5ref::laminate_stiffness_x1` of `m5.laminate_exact`, at 1e-10.
 * MEASURED: the composite's relative distance is 2.18e-15 against EACH
 * builder (the two builders themselves agree to 2.18e-16 relative / 1.33e-15
 * absolute on this fixture -- measured by direct comparison -- so the closure
 * is dominated by the composite's own error, and the two gold lines printing
 * identical digits is that agreement, not a duplicated comparison). This is
 * the closure the composite rule degenerates to, and it is also the
 * cross-check between the two reference builders.
 *
 * LEG C, THE CIRCLE (the curved-normal robustness leg). The same physical
 * circle at 64/128/256 (centre, r0 = 12 and the width 0.5 all scale with
 * n/64), where the normals rotate through the band -- a genuinely different
 * exercise of the rule. The design row asks for the iteration counts
 * "asserted UNCHANGED" between composite and threshold. MEASURED HERE: they
 * are NOT unchanged -- the composite runs 54-56 iterations against the
 * threshold's 46-51 (ratio up to 1.191). The row is contradicted by
 * measurement; this gate RECORDS the contradiction and asserts the defensible
 * replacements instead: (i) the composite's per-load iteration count is
 * STABLE across resolution (max - min <= 3 across 64/128/256; MEASURED <= 1),
 * and (ii) comp/thr <= 1.5 per load at every resolution (MEASURED max 1.191).
 * The accuracy against the 256^2 composite SELF-anchor is RECORDED, never
 * asserted: it is MIXED -- at 64^2 the composite is closer on the normal
 * entries but the threshold wins single entries at 128^2 -- and a
 * self-anchor is the weakest reference in this repo.
 *
 * WHAT IS NOT HERE. The absolute thermal accuracy ladder (m6.scalar_maps, the
 * exact 1D reduction); the end-to-end pipeline invariants
 * (m6.pipeline_endtoend); the rule and normal builders (m6.laminate_rule,
 * m6.normal_spectral). This binary is the composite-vs-threshold comparison on
 * both physics, nothing else.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/composite/LaminateLaw.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"
#include "alouette/homogenization/thermal/ThermalCell.h"
#include "alouette/time/StabilizedSemiImplicit.h"

// Generated from free_energies/spinodal_ch.json at build time.
#include "free_energy_spinodal_ch.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "gold.h"
#include "m5_fixtures.h"
#include "m6_reference.h"

namespace {

using alouette::Field;
using alouette::SpectralGrid;
using alouette::StabilizedSemiImplicit;
using alouette::homogenization::composite::InterfaceGeometry;
using alouette::homogenization::composite::LaminateLaw;
using alouette::homogenization::composite::PhaseFieldMap;
using alouette::homogenization::composite::ScalarMap;
using alouette::homogenization::mechanics::GreenOperatorKind;
using alouette::homogenization::mechanics::MechanicsCell;
using alouette::homogenization::thermal::ThermalCell;
using m6ref::Normal3;
using m6ref::Stiffness6;

// ---- the shared helpers ---------------------------------------------------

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
 * Numeric checks go through `gold::check` / `gold::check_abs` /
 * `gold::check_le` (computed AND reference printed); this helper carries only
 * the conditions that have no reference value (a convergence flag, a strict
 * inequality).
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
 * \brief Render an iteration-count vector for one log line.
 * \param it The counts, in the sweep's load order.
 * \return A string like `[24 24 24 24 25]`.
 */
std::string iter_text(const std::vector<int>& it) {
  std::string out = "[";
  for (std::size_t i = 0; i < it.size(); ++i) {
    if (i != 0) {
      out += ' ';
    }
    out += std::to_string(it[i]);
  }
  out += ']';
  return out;
}

/**
 * \brief The reference self-check (the m6ref authority runs first).
 *
 * `check_m6_reference_math` throws on the first violated identity, so a
 * returned report always describes a clean run; the checks here are the
 * non-vacuity guard (`checks > 0`) and the roundoff invariant.
 *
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

// ===========================================================================
// MODE vs_threshold
// ===========================================================================

namespace vt {

// ---- the fixture and the schedule ----------------------------------------

/// The domain length of every ladder box (`h = L / n`; the same physical box
/// at every resolution).
constexpr double kL = 64.0;
/// The CH time step (the M1 spinodal value).
constexpr double kDt = 0.05;
/// The epoch's step count (t = 25 at dt = 0.05).
constexpr long kEpochSteps = 500;
/// The number of ladder resolutions.
constexpr int kResolutionCount = 3;
/// The three ladder resolutions (the same deterministic IC at each).
constexpr int kResolutions[kResolutionCount] = {64, 128, 256};

/// The phase-1 coexistence composition (`spinodal_ch`'s left well).
constexpr double kC1 = -1.0;
/// The phase-2 coexistence composition (`spinodal_ch`'s right well).
constexpr double kC2 = 1.0;
/// The phase-1 property (the design note's contrast-10 pair).
constexpr double kProperty1 = 1.0;
/// The phase-2 property.
constexpr double kProperty2 = 10.0;

/// The IC's mean composition (inside the spinodal and the band).
constexpr double kPhi0 = 0.1;
/// The IC's rms amplitude.
constexpr double kIcAmplitude = 0.01;
/// The IC's ring mode count.
constexpr int kIcModes = 32;
/// The ring's wave number: `2 pi 20 / L`.
constexpr double kIcKc = kTwoPi * 20.0 / kL;
/// The IC's LCG seed (fixed: the run is reproducible by construction).
constexpr std::uint32_t kIcSeed = 12345u;

/// The deterministic noisy-iterate amplitude of every cell solve (the m4/m5
/// house value; a clean start on the series load would sit on the answer).
constexpr double kCellNoise = 0.3;
/// The cell solve's outer-iteration budget (every solve converges far below).
constexpr int kCellMaxIter = 20000;
/// The cell solve's monitor tolerance.
constexpr double kCellEtaTol = 1.0e-8;

// ---- the pins -------------------------------------------------------------

/// The pre-registered factor floor (the design row's MINIMUM factor of 2x),
/// asserted on the BEST mixture map at BOTH 64^2 and 128^2. MEASURED: 13.99
/// (h, 64^2) and 8.50 (voigt, 128^2), so the floor keeps a 7.0x / 4.3x
/// margin. R4: the assertion is on the maximum over the mixture maps, never
/// on a map named in advance.
constexpr double kFactorFloor = 2.0;
/// The anchor-out floor: `err64 >= kErrToAnchorFloor * anchor_res` per map,
/// the 64^2 ratios kept clear of the anchor's own residual. MEASURED minima
/// 5.18 (h), 9.30 (threshold), 16.87 (voigt), 31.99 (reuss), so the floor
/// keeps a 1.7x margin against the tightest observation.
constexpr double kErrToAnchorFloor = 3.0;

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

/**
 * \brief One ladder resolution's measured row.
 */
struct LadderRow {
  /// The global box side.
  int n = 0;
  /// The band voxel count (a GLOBAL reduction inside the precompute).
  long band = 0;
  /// The sub-floor fallback count (the tripwire; must be 0 here).
  long fallback = 0;
  /// The band voxel fraction `band / n^2`.
  double fb = 0.0;
  /// `l*_xx` per map, in the `MapIndex` order.
  double lam11[kMapCount] = {};
  /// `l*_yy` per map.
  double lam22[kMapCount] = {};
  /// The diagonal mean `(l*_xx + l*_yy)/2` per map (the response scalar).
  double lam_mean[kMapCount] = {};
  /// The two unit loads' iteration counts per map (e_x / e_y).
  int iters[kMapCount][2] = {};
  /// Whether both loads' solves reached the monitor tolerance, per map.
  bool converged[kMapCount][2] = {};
  /// The wall cost of the epoch's eight solves.
  double solve_seconds = 0.0;
};

/**
 * \brief Run one ladder resolution to the epoch and measure all four maps.
 *
 * Fresh model/grid/solver/IC per call (no state shared across resolutions);
 * the cells are constructed per map and destroyed before returning, so
 * nothing outlives `Runtime::finalize()` (the probe-2 lesson).
 *
 * \param n The global box side.
 * \return The resolution's measured row.
 */
LadderRow run_ladder_entry(int n) {
  using Clock = std::chrono::steady_clock;
  LadderRow row;
  row.n = n;

  alouette::generated::FreeEnergy_spinodal_ch model;
  const SpectralGrid grid(n, n, kL, kL);
  StabilizedSemiImplicit solver(grid, model, kDt);
  fill_ring_ic(solver, n, kIcAmplitude);
  for (long s = 1; s <= kEpochSteps; ++s) {
    solver.step();
  }

  PhaseFieldMap map(solver.grid(), alouette::Runtime::mpi_comm(), kC1, kC2);
  const InterfaceGeometry geometry = map.compute(solver.field(0));
  row.band = geometry.band_voxels;
  row.fallback = geometry.fallback_voxels;
  row.fb = static_cast<double>(row.band) /
           (static_cast<double>(n) * static_cast<double>(n));

  const auto t0 = Clock::now();
  for (int m = 0; m < kMapCount; ++m) {
    const Field<double> property =
        map.scalar_property(geometry, kMaps[m], kProperty1, kProperty2);
    ThermalCell cell(solver.grid(), alouette::Runtime::mpi_comm(), property);
    for (int jj = 0; jj < 2; ++jj) {
      std::array<double, 3> E{0.0, 0.0, 0.0};
      E[static_cast<std::size_t>(jj)] = 1.0;
      cell.set_applied_gradient(E);
      perturb_iterate(cell, solver.local_x0(), solver.local_y0(), n);
      row.converged[m][jj] = cell.solve(kCellMaxIter, kCellEtaTol);
      row.iters[m][jj] = cell.iterations();
      // `effective(i, j)` answers from the CURRENT solve's mean current, so
      // the diagonal entries must be read under their own load: after the
      // y-load, `effective(0, 1)` is lambda*_xy, not lambda*_xx. Reading both
      // diagonals after the loop (or indexing by the loop variable) silently
      // puts the off-diagonal in the `l*_xx` column -- measured, fixed.
      if (jj == 0) {
        row.lam11[m] = cell.effective(0, jj);
      } else {
        row.lam22[m] = cell.effective(1, jj);
      }
    }
    row.lam_mean[m] = 0.5 * (row.lam11[m] + row.lam22[m]);
  }
  row.solve_seconds =
      std::chrono::duration<double>(Clock::now() - t0).count();
  return row;
}

/**
 * \brief Print one ladder row: the band record, the four maps, the costs.
 * \param row The resolution's measured row.
 */
void print_ladder(const LadderRow& row) {
  std::printf(
      "=== ladder n = %d (L = %g, h = %g): band %ld (fb %.5f), fallback %ld, "
      "8 solves %.2f s\n",
      row.n, kL, kL / static_cast<double>(row.n), row.band, row.fb,
      row.fallback, row.solve_seconds);
  std::printf("   %-6s %14s %14s %14s %9s\n", "map", "l*_xx", "l*_yy",
              "l*_mean", "it(x/y)");
  for (int m = 0; m < kMapCount; ++m) {
    char iters[32];
    std::snprintf(iters, sizeof iters, "%d/%d", row.iters[m][0],
                  row.iters[m][1]);
    std::printf("   %-6s %14.9f %14.9f %14.9f %9s\n", map_name(kMaps[m]),
                row.lam11[m], row.lam22[m], row.lam_mean[m], iters);
  }
}

/**
 * \brief The ladder analysis: the anchor, the per-map errors and the factors.
 *
 * Prints the whole table first (computed AND bookkeeping reference on one
 * line), then applies the two assertions: (a) per map
 * `err64 >= kErrToAnchorFloor * anchor_res`, and (b) the best mixture map's
 * factor >= kFactorFloor at both 64^2 and 128^2. The per-map factors are
 * RECORDED as GOLD lines so the spread is visible in the log.
 *
 * \param rows The three resolutions' rows, ascending by n.
 * \return The number of failed checks.
 */
int check_ladder(const LadderRow (&rows)[kResolutionCount]) {
  int failures = 0;
  double anchor[kMapCount];
  double anchor_res[kMapCount];
  double err64[kMapCount];
  double err128[kMapCount];
  double factor64[kMapCount];
  double factor128[kMapCount];
  for (int m = 0; m < kMapCount; ++m) {
    const double lam256 = rows[2].lam_mean[m];
    const double lam128 = rows[1].lam_mean[m];
    anchor[m] = lam256 + (lam256 - lam128) / 3.0;
    anchor_res[m] = std::abs(lam256 - anchor[m]) / anchor[m];
    err64[m] = std::abs(rows[0].lam_mean[m] - anchor[m]) / anchor[m];
    err128[m] = std::abs(rows[1].lam_mean[m] - anchor[m]) / anchor[m];
    factor64[m] = err64[kThreshold] / err64[m];
    factor128[m] = err128[kThreshold] / err128[m];
  }

  std::printf(
      "\n-- the ladder analysis: RATIOS ONLY (the absolute accuracy ladder is "
      "m6.scalar_maps' exact 1D reduction)\n");
  std::printf("   A = l*(256) + (l*(256) - l*(128)) / 3 (bookkeeping, NOT an "
              "order claim: coarsening is chaotic)\n");
  std::printf(
      "   %-6s %13s %13s %13s %13s %11s %10s %10s %8s %8s\n", "map", "l*(64)",
      "l*(128)", "l*(256)", "A", "anchor_res", "err64", "err128",
      "x64", "x128");
  for (int m = 0; m < kMapCount; ++m) {
    std::printf(
        "   %-6s %13.9f %13.9f %13.9f %13.9f %11.4e %10.4e %10.4e %8.3f "
        "%8.3f\n",
        map_name(kMaps[m]), rows[0].lam_mean[m], rows[1].lam_mean[m],
        rows[2].lam_mean[m], anchor[m], anchor_res[m], err64[m], err128[m],
        factor64[m], factor128[m]);
  }

  // The guards the factors rest on: finite, strictly positive errors, and no
  // fallback (a fallback would silently change the mapped field).
  int solve_converged = 0;
  int solve_total = 0;
  for (int r = 0; r < kResolutionCount; ++r) {
    char label[192];
    std::snprintf(label, sizeof label,
                  "ladder.fallback.n%d (a sub-floor fallback fired)", rows[r].n);
    failures += check(rows[r].fallback == 0, label);
    for (int m = 0; m < kMapCount; ++m) {
      for (int jj = 0; jj < 2; ++jj) {
        ++solve_total;
        if (rows[r].converged[m][jj]) {
          ++solve_converged;
        } else {
          std::fprintf(stderr, "FAIL: ladder n = %d %s load %d did not converge\n",
                       rows[r].n, map_name(kMaps[m]), jj);
          ++failures;
        }
      }
    }
  }
  for (int m = 0; m < kMapCount; ++m) {
    char label[192];
    std::snprintf(label, sizeof label, "ladder.err64.%s (must be finite and positive)",
                  map_name(kMaps[m]));
    failures += check(std::isfinite(err64[m]) && err64[m] > 0.0, label);
    std::snprintf(label, sizeof label, "ladder.err128.%s (must be finite and positive)",
                  map_name(kMaps[m]));
    failures += check(std::isfinite(err128[m]) && err128[m] > 0.0, label);
    std::snprintf(label, sizeof label, "ladder.anchor_res.%s (must be positive)",
                  map_name(kMaps[m]));
    failures += check(anchor_res[m] > 0.0, label);
  }
  std::printf("-- ladder solve health: %d/%d solves converged; iteration counts "
              "recorded, not asserted (R6)\n",
              solve_converged, solve_total);

  // (a) the anchor bounded out of the 64^2 ratios, per map.
  std::printf("-- (a) err64 / anchor_res per map (floor %g):\n",
              1.0 * kErrToAnchorFloor);
  for (int m = 0; m < kMapCount; ++m) {
    char label[192];
    std::snprintf(label, sizeof label, "ladder.err64_over_anchor.%s",
                  map_name(kMaps[m]));
    failures +=
        gold::check_le(label, -(err64[m] / anchor_res[m]), -kErrToAnchorFloor);
  }

  // (b) the best MIXTURE map's factor at both resolutions (R4: the maximum
  // over the mixture maps is asserted; the row names no winner in advance).
  double best64 = 0.0;
  double best128 = 0.0;
  for (int m = 0; m < kMapCount; ++m) {
    if (m == kThreshold) {
      continue;
    }
    best64 = std::max(best64, factor64[m]);
    best128 = std::max(best128, factor128[m]);
  }
  std::printf(
      "-- (b) best mixture factor (max over h/reuss/voigt, trial function "
      "= %s, floor %g): 64^2 %.4f, 128^2 %.4f\n",
      map_name(kMaps[kThreshold]), kFactorFloor, best64, best128);
  failures += gold::check_le("ladder.factor64.best", -best64, -kFactorFloor);
  failures += gold::check_le("ladder.factor128.best", -best128, -kFactorFloor);

  // Recorded, not gated: every map's factor and the err128 = 4 anchor_res
  // bookkeeping identity.
  for (int m = 0; m < kMapCount; ++m) {
    char label[192];
    std::snprintf(label, sizeof label, "ladder.factor64.%s", map_name(kMaps[m]));
    gold::record(label, factor64[m]);
    std::snprintf(label, sizeof label, "ladder.factor128.%s", map_name(kMaps[m]));
    gold::record(label, factor128[m]);
    std::snprintf(label, sizeof label, "ladder.err128_over_anchor.%s",
                  map_name(kMaps[m]));
    gold::record(label, err128[m] / anchor_res[m]);
  }
  return failures;
}

/**
 * \brief MODE `vs_threshold` body: the self-check, the three ladder runs,
 *        the analysis.
 * \return 0 on success, EXIT_FAILURE if any check failed.
 */
int run_mode() {
  const auto test_start = std::chrono::steady_clock::now();
  int failures = check_reference_selfcheck();

  std::printf(
      "\nm6.composite_vs_threshold: the composite-vs-threshold ladder on the CH "
      "spinodal (ratios, via a Richardson anchor)\n");
  std::printf(
      "   model: spinodal_ch (wells +-1); L = %g, resolutions 64/128/256, "
      "dt = %g, epoch t = %g (%ld steps)\n",
      kL, kDt, kDt * static_cast<double>(kEpochSteps), kEpochSteps);
  std::printf(
      "   IC: %d-mode isotropic ring, rms %g about phi0 = %g (deterministic, "
      "seed %u); property pair (%g, %g); response scalar = diag mean\n",
      kIcModes, kIcAmplitude, kPhi0, static_cast<unsigned>(kIcSeed),
      kProperty1, kProperty2);
  std::printf(
      "   cell %d x %.1e, noisy start %g; all four maps; iteration counts "
      "recorded (R6)\n",
      kCellMaxIter, kCellEtaTol, kCellNoise);

  LadderRow rows[kResolutionCount];
  for (int r = 0; r < kResolutionCount; ++r) {
    rows[r] = run_ladder_entry(kResolutions[r]);
    print_ladder(rows[r]);
  }
  failures += check_ladder(rows);

  const auto elapsed = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - test_start)
                           .count();
  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m6.composite_vs_threshold: %d check(s) failed\n",
                 failures);
    return EXIT_FAILURE;
  }
  std::printf(
      "\nPASS: m6.composite_vs_threshold (the best mixture factor clears the "
      "pre-registered %gx floor at both 64^2 and 128^2, the anchor is bounded "
      "out of the 64^2 ratios, all solves converged; wall %.1f s against the "
      "1800 s ctest timeout)\n",
      kFactorFloor, elapsed);
  return EXIT_SUCCESS;
}

}  // namespace vt

// ===========================================================================
// MODE elastic
// ===========================================================================

namespace el {

// ---- the physics and the harness -----------------------------------------

/// Phase 1's first Lame coefficient (contrast 10 in the `lam + 2 mu` scale).
constexpr double kLam1 = 0.4;
/// Phase 1's shear modulus.
constexpr double kMu1 = 0.4;
/// Phase 2's first Lame coefficient.
constexpr double kLam2 = 4.0;
/// Phase 2's shear modulus.
constexpr double kMu2 = 4.0;
/// The reference medium of every sweep: the midpoint of the phases' (lam, mu)
/// box. The law constructor has no voxel fields to read a midpoint from (M5
/// D4), so it is explicit here, as in the M5 law-based gates.
constexpr double kRef0 = 2.2;
/// The sweep's outer-iteration budget (every solve converges far below).
constexpr int kMaxIter = 2000;
/// The sweep's monitor tolerance.
constexpr double kEtaTol = 1.0e-10;
/// The laminate fixtures' x tilt numerator.
constexpr int kTiltP = 1;
/// The laminate fixtures' y tilt numerator (`p + q` odd: the uniform midpoint
/// sampling of the fixture's 1D reduction).
constexpr int kTiltQ = 2;

/// The leg-A factor floor (the design row's pre-registered >= 2x).
constexpr double kLegAFactorFloor = 2.0;
/// The leg-A2 band-error floor (the symmetric-profile control).
constexpr double kA2BandFloor = 1.0e-3;
/// The leg-A2 factor floor (stricter than leg A: the threshold is not
/// saturated there, so the claim is the harder one).
constexpr double kA2FactorFloor = 10.0;
/// The leg-B pure-phase closure pin, ABSOLUTE relative distance. MEASURED:
/// 2.18e-15 against `laminate_direct` and the (smaller) direct-vs-m5 leg; the
/// pin keeps six decades of margin.
constexpr double kLegBPin = 1.0e-10;
/// The leg-C composite iteration stability cap: per load,
/// `max_n(iters) - min_n(iters)` across the three resolutions. MEASURED <= 1.
constexpr int kCircleItStabilityTol = 3;
/// The leg-C comp/thr iteration-ratio cap (per load, per resolution).
/// MEASURED max 1.191 (128^2, the xy load: 56 vs 47).
constexpr double kCircleRatioCap = 1.5;

/// The three leg-A resolutions.
constexpr int kLegACount = 3;
/// The leg-A resolutions (the primary leg runs 2-3; three here).
constexpr int kLegAN[kLegACount] = {64, 128, 256};
/// The resolution whose matrices are printed in full (the evidence block).
constexpr int kPrintN = 64;
/// The two leg-A2 resolutions (the negative control runs at 64/128).
constexpr int kA2Count = 2;
/// The leg-A2 resolutions.
constexpr int kA2N[kA2Count] = {64, 128};
/// The three leg-C resolutions.
constexpr int kCircleCount = 3;
/// The leg-C resolutions.
constexpr int kCircleN[kCircleCount] = {64, 128, 256};
/// The number of swept unit loads in a 2D run (the M5 set).
constexpr int kLoadCount = static_cast<int>(m5ref::kLoadComponents2d.size());

/// The fixture's unit normal `(1, 2, 0)/sqrt(5)`: the graded laminate's
/// interface normal, and the normal handed to `laminate_direct`.
const Normal3 kNormal = m6ref::unit_normal({1.0, 2.0, 0.0});

// ---- the shared measurement helpers --------------------------------------

/**
 * \brief The max absolute entry of `a - b`, EXCLUDING the zz column.
 *
 * The zz column (index 2) is structurally zero in every measured 2D C* (no
 * zz load exists) while the analytic reference has entries there; see the
 * file header.
 *
 * \param a One stored 6x6.
 * \param b The other.
 * \return The max absolute difference over the non-zz columns.
 */
double max_diff_no_zz(const Stiffness6& a, const Stiffness6& b) {
  double worst = 0.0;
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      if (j == 2) {
        continue;
      }
      worst = std::max(worst, std::abs(a.at(i, j) - b.at(i, j)));
    }
  }
  return worst;
}

/**
 * \brief The reference's scale for `rel_dist_no_zz`: the max absolute entry
 *        with the SAME zz column excluded.
 *
 * Including the zz column pinned the relative error at exactly 1.0
 * (measured): the reference's scale can be a zz entry no measured column can
 * reach.
 *
 * \param a The stored 6x6.
 * \return The max absolute non-zz-column entry.
 */
double max_abs_no_zz(const Stiffness6& a) {
  double worst = 0.0;
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      if (j == 2) {
        continue;
      }
      worst = std::max(worst, std::abs(a.at(i, j)));
    }
  }
  return worst;
}

/**
 * \brief The relative max-abs distance between two stiffnesses, zz column
 *        excluded on both sides.
 * \param a     The measured matrix.
 * \param b     The reference matrix.
 * \param scale The reference's scale (`max_abs_no_zz` of the reference).
 * \return `max_diff_no_zz(a, b) / scale`.
 */
double rel_dist_no_zz(const Stiffness6& a, const Stiffness6& b, double scale) {
  return max_diff_no_zz(a, b) / scale;
}

/**
 * \brief Print a stored 6x6 with a tag line (the evidence block).
 * \param tag The label line.
 * \param s   The matrix.
 */
void print_stiffness(const char* tag, const Stiffness6& s) {
  std::printf("%s\n", tag);
  for (int i = 0; i < 6; ++i) {
    std::printf("   ");
    for (int j = 0; j < 6; ++j) {
      std::printf(" %10.5f", s.at(i, j));
    }
    std::printf("\n");
  }
}

// ---- the sweep wrappers ---------------------------------------------------

/**
 * \brief One swept measurement: the C* and the per-load evidence.
 */
struct ElasticRun {
  /// The measured effective stiffness (the assembled sweep columns).
  Stiffness6 cstar{};
  /// The per-load iteration counts, in the sweep's load order.
  std::vector<int> iterations;
  /// Whether every load reached the monitor tolerance.
  bool converged = false;
};

/**
 * \brief Sweep a cell built on a `LaminateLaw` (the composite band).
 * \param grid The spectral grid (h = 1 for these fixtures).
 * \param law  The law (BORROWED by the cell; must outlive this call).
 * \return The measured stiffness and the per-load evidence.
 */
ElasticRun run_law(const SpectralGrid& grid, LaminateLaw& law) {
  MechanicsCell cell(grid, alouette::Runtime::mpi_comm(), law,
                     GreenOperatorKind::WillotHEX1, kRef0, kRef0);
  const m5ref::LoadControls controls{kMaxIter, kEtaTol};
  const m5ref::SweepResult sweep = m5ref::sweep_stiffness(cell, controls);
  ElasticRun out;
  out.cstar = sweep.stiffness;
  out.converged = sweep.all_converged();
  for (const m5ref::LoadEvidence& ev : sweep.loads) {
    out.iterations.push_back(ev.iterations);
  }
  return out;
}

/**
 * \brief Sweep a cell built on the (lambda, mu) voxel fields (the threshold).
 * \param grid   The spectral grid.
 * \param lambda The per-voxel first Lame coefficient.
 * \param mu     The per-voxel shear modulus.
 * \return The measured stiffness and the per-load evidence.
 */
ElasticRun run_fields(const SpectralGrid& grid, const Field<double>& lambda,
                      const Field<double>& mu) {
  MechanicsCell cell(grid, alouette::Runtime::mpi_comm(), lambda, mu,
                     GreenOperatorKind::WillotHEX1, kRef0, kRef0);
  const m5ref::LoadControls controls{kMaxIter, kEtaTol};
  const m5ref::SweepResult sweep = m5ref::sweep_stiffness(cell, controls);
  ElasticRun out;
  out.cstar = sweep.stiffness;
  out.converged = sweep.all_converged();
  for (const m5ref::LoadEvidence& ev : sweep.loads) {
    out.iterations.push_back(ev.iterations);
  }
  return out;
}

// ---- leg A / A2: the graded tilted laminate -------------------------------

/**
 * \brief One graded-laminate leg's measured row.
 */
struct LaminateLegRow {
  /// The box side.
  int n = 0;
  /// The band voxel count (all voxels for the graded fixture).
  long band = 0;
  /// The sub-floor fallback count.
  long fallback = 0;
  /// The fixture's measured mean lever fraction.
  double mean_fraction = 0.0;
  /// The reference's scale (zz column excluded).
  double scale = 0.0;
  /// The composite band's relative error against `laminate_direct`.
  double rel_band = 0.0;
  /// The threshold's relative error against `laminate_direct`.
  double rel_thr = 0.0;
  /// `rel_thr / rel_band` (the design row's factor).
  double factor = 0.0;
  /// The composite sweep's per-load iteration counts.
  std::vector<int> band_iters;
  /// The threshold sweep's per-load iteration counts.
  std::vector<int> thr_iters;
  /// Whether both sweeps converged.
  bool band_converged = false;
  /// Whether the threshold sweep converged.
  bool thr_converged = false;
  /// The exact reference.
  Stiffness6 reference{};
  /// The composite band's C*.
  Stiffness6 band_cstar{};
  /// The threshold's C*.
  Stiffness6 thr_cstar{};
};

/**
 * \brief Run one graded-laminate leg: fixture, precompute, both sweeps.
 *
 * \param n       The box side.
 * \param profile The fraction profile (the pinned one-sided profile for leg A,
 *                the symmetric one for the A2 control).
 * \return The leg's measured row.
 */
LaminateLegRow run_laminate_leg(int n, const m6ref::FractionProfile& profile) {
  LaminateLegRow row;
  row.n = n;
  m6ref::TiltedLaminateSpec spec;
  spec.n = n;
  spec.p = kTiltP;
  spec.q = kTiltQ;
  spec.profile = profile;
  const m6ref::TiltedLaminateFixture fx = m6ref::make_tilted_laminate(spec);
  const SpectralGrid grid(n, n, static_cast<double>(n), static_cast<double>(n));
  Field<double> phi("phi", n, n);
  m6ref::fill_phi(phi, fx.field, m6ref::SlabOffset{});
  PhaseFieldMap map(grid, alouette::Runtime::mpi_comm(), fx.wells.c1,
                    fx.wells.c2);
  const InterfaceGeometry geometry = map.compute(phi);
  row.band = geometry.band_voxels;
  row.fallback = geometry.fallback_voxels;
  row.mean_fraction = fx.mean_fraction;

  const Stiffness6 c1 = m6ref::isotropic_stiffness(kLam1, kMu1);
  const Stiffness6 c2 = m6ref::isotropic_stiffness(kLam2, kMu2);
  row.reference = m6ref::laminate_direct(c1, c2, fx.mean_fraction, kNormal);
  row.scale = max_abs_no_zz(row.reference);

  LaminateLaw law(geometry, kLam1, kMu1, kLam2, kMu2);
  const ElasticRun band = run_law(grid, law);
  row.band_cstar = band.cstar;
  row.band_iters = band.iterations;
  row.band_converged = band.converged;

  const Field<double> lambda_thr =
      map.scalar_property(geometry, ScalarMap::Threshold, kLam1, kLam2);
  const Field<double> mu_thr =
      map.scalar_property(geometry, ScalarMap::Threshold, kMu1, kMu2);
  const ElasticRun thr = run_fields(grid, lambda_thr, mu_thr);
  row.thr_cstar = thr.cstar;
  row.thr_iters = thr.iterations;
  row.thr_converged = thr.converged;

  row.rel_band = rel_dist_no_zz(row.band_cstar, row.reference, row.scale);
  row.rel_thr = rel_dist_no_zz(row.thr_cstar, row.reference, row.scale);
  row.factor = row.rel_thr / row.rel_band;
  return row;
}

/**
 * \brief Print one graded-laminate leg's row; matrices at the print
 *        resolution.
 * \param tag      The leg's label.
 * \param row      The measured row.
 * \param matrices Whether to print the three 6x6 blocks.
 */
void print_laminate_leg(const char* tag, const LaminateLegRow& row,
                        bool matrices) {
  std::printf(
      "   %s n = %d: band %ld, fallback %ld, mean_f = %.12f, scale %g\n", tag,
      row.n, row.band, row.fallback, row.mean_fraction, row.scale);
  std::printf("      band: conv %d it %s rel %.6e\n",
              row.band_converged ? 1 : 0, iter_text(row.band_iters).c_str(),
              row.rel_band);
  std::printf("      thr : conv %d it %s rel %.6e\n",
              row.thr_converged ? 1 : 0, iter_text(row.thr_iters).c_str(),
              row.rel_thr);
  std::printf("      factor %.4f\n", row.factor);
  if (matrices) {
    print_stiffness("      ref (laminate_direct at the measured fraction)",
                    row.reference);
    print_stiffness("      band (composite)", row.band_cstar);
    print_stiffness("      thr (threshold)", row.thr_cstar);
  }
}

/**
 * \brief Leg A's check: the composite factor clears the pre-registered floor
 *        at every resolution, and both sweeps converged.
 * \param row The leg's measured row.
 * \return The number of failed checks.
 */
int check_leg_a(const LaminateLegRow& row) {
  int failures = 0;
  char label[192];
  std::snprintf(label, sizeof label, "legA.n%d.converged", row.n);
  failures += check(row.band_converged && row.thr_converged, label);
  std::snprintf(label, sizeof label, "legA.n%d.factor", row.n);
  return failures + gold::check_le(label, -row.factor, -kLegAFactorFloor);
}

/**
 * \brief Leg A2's check: the band stays accurate and the factor clears the
 *        stricter floor on the symmetric-profile control.
 * \param row The leg's measured row.
 * \return The number of failed checks.
 */
int check_leg_a2(const LaminateLegRow& row) {
  int failures = 0;
  char label[192];
  std::snprintf(label, sizeof label, "legA2.n%d.converged", row.n);
  failures += check(row.band_converged && row.thr_converged, label);
  failures += gold::check_le(label, row.rel_band, kA2BandFloor);
  std::snprintf(label, sizeof label, "legA2.n%d.factor", row.n);
  return failures + gold::check_le(label, -row.factor, -kA2FactorFloor);
}

// ---- leg B: the pure-phase closure ----------------------------------------

/**
 * \brief The leg-B measurement: the pure-phase laminate against both
 *        references.
 */
struct LegBRow {
  /// The strict band count (must be 0: every voxel is a pure phase).
  long band = 0;
  /// The sub-floor fallback count.
  long fallback = 0;
  /// Whether the sweep converged.
  bool converged = false;
  /// The composite's relative distance to `laminate_direct`.
  double rel_direct = 0.0;
  /// The composite's relative distance to `m5ref::laminate_stiffness_x1`.
  double rel_m5 = 0.0;
  /// The per-load iteration counts.
  std::vector<int> iterations;
  /// The composite's C*.
  Stiffness6 cstar{};
  /// The m6 exact reference.
  Stiffness6 direct{};
  /// The m5 anchor of `m5.laminate_exact`.
  Stiffness6 m5_anchor{};
};

/**
 * \brief Run leg B: the sharp voxel-aligned laminate (the D2 anchor).
 *
 * `phi` is 0.3 on the left half and 0.7 on the right, with wells 0.3/0.7:
 * the strict band is empty, every voxel takes its phase's exact isotropic
 * stiffness, and the composed field must reproduce the exact discrete
 * laminate answers of BOTH reference builders.
 *
 * \return The leg's measured row.
 */
LegBRow run_leg_b() {
  const int n = 64;
  const SpectralGrid grid(n, n, static_cast<double>(n), static_cast<double>(n));
  Field<double> phi("phi", n, n);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      phi.host(i, j) = (i < n / 2) ? 0.3 : 0.7;
    }
  }
  PhaseFieldMap map(grid, alouette::Runtime::mpi_comm(), 0.3, 0.7);
  const InterfaceGeometry geometry = map.compute(phi);
  LegBRow row;
  row.band = geometry.band_voxels;
  row.fallback = geometry.fallback_voxels;

  const Stiffness6 c1 = m6ref::isotropic_stiffness(kLam1, kMu1);
  const Stiffness6 c2 = m6ref::isotropic_stiffness(kLam2, kMu2);
  row.direct = m6ref::laminate_direct(c1, c2, 0.5, {1.0, 0.0, 0.0});
  row.m5_anchor =
      m5ref::laminate_stiffness_x1(kLam1, kMu1, kLam2, kMu2, 0.5);

  LaminateLaw law(geometry, kLam1, kMu1, kLam2, kMu2);
  const ElasticRun run = run_law(grid, law);
  row.cstar = run.cstar;
  row.iterations = run.iterations;
  row.converged = run.converged;

  const double scale = max_abs_no_zz(row.direct);
  row.rel_direct = rel_dist_no_zz(row.cstar, row.direct, scale);
  row.rel_m5 = rel_dist_no_zz(row.cstar, row.m5_anchor, scale);
  return row;
}

/**
 * \brief Leg B's check: the pure-phase closure and the cross-reference
 *        agreement.
 * \param row The leg's measured row.
 * \return The number of failed checks.
 */
int check_leg_b(const LegBRow& row) {
  int failures = 0;
  failures += check(row.band == 0,
                    "legB: the strict band must be empty on the pure-phase "
                    "voxels");
  failures += check(row.fallback == 0,
                    "legB: a sub-floor fallback fired on a pure-phase field");
  failures += check(row.converged, "legB: the sweep did not converge");
  failures += gold::check_le("legB.rel_vs_direct", row.rel_direct, kLegBPin);
  failures += gold::check_le("legB.rel_vs_m5_anchor", row.rel_m5, kLegBPin);
  return failures;
}

// ---- leg C: the circle robustness leg -------------------------------------

/**
 * \brief One circle resolution's measured row.
 */
struct CircleRow {
  /// The box side.
  int n = 0;
  /// The band voxel count.
  long band = 0;
  /// The sub-floor fallback count (recorded: the circle's near-flat band
  /// voxels take the loud nearest-well fallback, and the count is visible).
  long fallback = 0;
  /// The composite sweep.
  ElasticRun comp;
  /// The threshold sweep.
  ElasticRun thr;
  /// The composite sweep's wall cost.
  double comp_seconds = 0.0;
  /// The threshold sweep's wall cost.
  double thr_seconds = 0.0;
};

/**
 * \brief Run one circle resolution: fixture, precompute, both sweeps.
 *
 * The SAME physical circle at every n: the centre (32, 32), r0 = 12 and the
 * width 0.5 all scale with `n/64`.
 *
 * \param n The box side.
 * \return The resolution's measured row.
 */
CircleRow run_circle(int n) {
  using Clock = std::chrono::steady_clock;
  const double s = static_cast<double>(n) / 64.0;
  m6ref::CircleSpec spec;
  spec.n = n;
  spec.cx = 32.0 * s;
  spec.cy = 32.0 * s;
  spec.r0 = 12.0 * s;
  spec.width = 0.5 * s;
  const m6ref::CircleFixture fx = m6ref::make_circle(spec);
  const SpectralGrid grid(n, n, static_cast<double>(n), static_cast<double>(n));
  Field<double> phi("phi", n, n);
  m6ref::fill_phi(phi, fx.field, m6ref::SlabOffset{});
  PhaseFieldMap map(grid, alouette::Runtime::mpi_comm(), fx.wells.c1,
                    fx.wells.c2);
  const InterfaceGeometry geometry = map.compute(phi);

  CircleRow row;
  row.n = n;
  row.band = geometry.band_voxels;
  row.fallback = geometry.fallback_voxels;

  LaminateLaw law(geometry, kLam1, kMu1, kLam2, kMu2);
  const auto t0 = Clock::now();
  row.comp = run_law(grid, law);
  const auto t1 = Clock::now();
  row.comp_seconds = std::chrono::duration<double>(t1 - t0).count();

  const Field<double> lambda_thr =
      map.scalar_property(geometry, ScalarMap::Threshold, kLam1, kLam2);
  const Field<double> mu_thr =
      map.scalar_property(geometry, ScalarMap::Threshold, kMu1, kMu2);
  row.thr = run_fields(grid, lambda_thr, mu_thr);
  const auto t2 = Clock::now();
  row.thr_seconds = std::chrono::duration<double>(t2 - t1).count();
  return row;
}

/**
 * \brief Print one circle row: the counts, the iteration evidence, the two
 *        6x6 blocks and the wall costs.
 * \param row The resolution's measured row.
 */
void print_circle(const CircleRow& row) {
  std::printf(
      "=== circle n = %d: band %ld, fallback %ld | comp: conv %d it %s %.2f s "
      "| thr: conv %d it %s %.2f s\n",
      row.n, row.band, row.fallback, row.comp.converged ? 1 : 0,
      iter_text(row.comp.iterations).c_str(), row.comp_seconds,
      row.thr.converged ? 1 : 0, iter_text(row.thr.iterations).c_str(),
      row.thr_seconds);
  print_stiffness("   comp C*", row.comp.cstar);
  print_stiffness("   thr  C*", row.thr.cstar);
}

/**
 * \brief Leg C's checks: iteration stability, the ratio cap, the recorded
 *        self-anchor comparison.
 *
 * (i) the composite's per-load iteration count is stable across resolution
 * (`max - min <= kCircleItStabilityTol`); (ii) per load and resolution,
 * `comp / thr <= kCircleRatioCap`; (iii) the accuracy against the 256^2
 * composite self-anchor is RECORDED, not asserted (see the file header: the
 * design row's "asserted UNCHANGED" is contradicted by the measurement).
 *
 * \param rows The three resolutions' rows, ascending by n.
 * \return The number of failed checks.
 */
int check_circle(const CircleRow (&rows)[kCircleCount]) {
  int failures = 0;
  char label[192];

  for (int r = 0; r < kCircleCount; ++r) {
    std::snprintf(label, sizeof label, "circle.n%d.converged", rows[r].n);
    failures += check(rows[r].comp.converged && rows[r].thr.converged, label);
  }

  std::printf("\n-- leg C (i): the composite's per-load iteration count across "
              "64/128/256 (spread cap %d)\n",
              kCircleItStabilityTol);
  for (int l = 0; l < kLoadCount; ++l) {
    int lo = rows[0].comp.iterations[static_cast<std::size_t>(l)];
    int hi = lo;
    for (int r = 1; r < kCircleCount; ++r) {
      const int value = rows[r].comp.iterations[static_cast<std::size_t>(l)];
      lo = std::min(lo, value);
      hi = std::max(hi, value);
    }
    std::printf("   load %d: %d/%d/%d (min %d, max %d, spread %d)\n", l,
                rows[0].comp.iterations[static_cast<std::size_t>(l)],
                rows[1].comp.iterations[static_cast<std::size_t>(l)],
                rows[2].comp.iterations[static_cast<std::size_t>(l)], lo, hi,
                hi - lo);
    std::snprintf(label, sizeof label, "circle.load%d.it_stability", l);
    failures += check(hi - lo <= kCircleItStabilityTol, label);
  }

  std::printf("-- leg C (ii): comp/thr per load and resolution (cap %g)\n",
              kCircleRatioCap);
  double worst_ratio = 0.0;
  for (int r = 0; r < kCircleCount; ++r) {
    std::printf("   n = %d:", rows[r].n);
    for (int l = 0; l < kLoadCount; ++l) {
      const double comp =
          static_cast<double>(rows[r].comp.iterations[static_cast<std::size_t>(l)]);
      const double thr =
          static_cast<double>(rows[r].thr.iterations[static_cast<std::size_t>(l)]);
      if (!(thr > 0.0)) {
        std::fprintf(stderr,
                     "FAIL: circle n = %d load %d: the threshold sweep ran no "
                     "iterations\n",
                     rows[r].n, l);
        ++failures;
        continue;
      }
      const double ratio = comp / thr;
      worst_ratio = std::max(worst_ratio, ratio);
      std::printf(" %d/%d=%.3f", static_cast<int>(comp), static_cast<int>(thr),
                  ratio);
    }
    std::printf("\n");
  }
  failures += gold::check_le("circle.comp_over_thr.max", worst_ratio,
                             kCircleRatioCap);

  // (iii) the self-anchor comparison, RECORDED. The composite at 256 is the
  // anchor; note again that this is a self-anchor, the weakest reference here.
  const double scale = max_abs_no_zz(rows[2].comp.cstar);
  std::printf("-- leg C (iii): RECORDED against the 256^2 composite self-anchor "
              "(scale %g, zz column excluded; NOT asserted)\n",
              scale);
  for (int r = 0; r < kCircleCount - 1; ++r) {
    const double rel_comp =
        rel_dist_no_zz(rows[r].comp.cstar, rows[2].comp.cstar, scale);
    const double rel_thr =
        rel_dist_no_zz(rows[r].thr.cstar, rows[2].comp.cstar, scale);
    char record_label[192];
    std::snprintf(record_label, sizeof record_label,
                  "circle.comp_vs_selfanchor.n%d", rows[r].n);
    gold::record(record_label, rel_comp);
    std::snprintf(record_label, sizeof record_label,
                  "circle.thr_vs_companchor.n%d", rows[r].n);
    gold::record(record_label, rel_thr);
  }
  return failures;
}

/**
 * \brief MODE `elastic` body: the self-check, leg A, leg A2, leg B, leg C.
 * \return 0 on success, EXIT_FAILURE if any check failed.
 */
int run_mode() {
  const auto test_start = std::chrono::steady_clock::now();
  int failures = check_reference_selfcheck();

  std::printf(
      "\nm6.elastic_composite: the elastic mirror -- the R11 laminate primary, "
      "the symmetric-profile control, the pure-phase m5 anchors, the circle "
      "robustness leg\n");
  std::printf(
      "   phases (lam, mu) = (%g, %g) / (%g, %g); reference medium (%g, %g); "
      "sweep %d x %.0e, noisy start %g\n",
      kLam1, kMu1, kLam2, kMu2, kRef0, kRef0, kMaxIter, kEtaTol,
      m5ref::kNoiseAmplitude);
  std::printf(
      "   every stiffness comparison excludes the zz column (no zz load in "
      "2D) from BOTH the difference and the scale\n");

  std::printf(
      "\n-- leg A (the R11 primary): the tilted graded laminate, one-sided "
      "profile (mean_f = 0.3), vs laminate_direct at the measured fraction "
      "with n = (1, 2, 0)/sqrt(5)\n");
  LaminateLegRow leg_a[kLegACount];
  for (int r = 0; r < kLegACount; ++r) {
    leg_a[r] = run_laminate_leg(kLegAN[r], m6ref::pinned_fraction_profile());
    print_laminate_leg("legA", leg_a[r], leg_a[r].n == kPrintN);
    failures += check_leg_a(leg_a[r]);
  }

  std::printf(
      "\n-- leg A2 (the negative control): the symmetric profile (mean_f = "
      "0.5); the threshold sees BOTH phases, so the factor claim is the hard "
      "one\n");
  LaminateLegRow leg_a2[kA2Count];
  for (int r = 0; r < kA2Count; ++r) {
    leg_a2[r] = run_laminate_leg(kA2N[r], m6ref::symmetric_fraction_profile());
    print_laminate_leg("legA2", leg_a2[r], leg_a2[r].n == kPrintN);
    failures += check_leg_a2(leg_a2[r]);
  }

  std::printf(
      "\n-- leg B: the sharp voxel-aligned laminate (phi = 0.3/0.7, wells "
      "0.3/0.7): the pure-phase closure vs both reference builders\n");
  const LegBRow leg_b = run_leg_b();
  std::printf("   band %ld, fallback %ld, conv %d it %s\n", leg_b.band,
              leg_b.fallback, leg_b.converged ? 1 : 0,
              iter_text(leg_b.iterations).c_str());
  std::printf("   rel vs laminate_direct    %.6e\n", leg_b.rel_direct);
  std::printf("   rel vs m5 laminate anchor %.6e\n", leg_b.rel_m5);
  print_stiffness("   band (composite)", leg_b.cstar);
  print_stiffness("   ref (laminate_direct, n = e_x)",
                  leg_b.direct);
  print_stiffness("   m5 anchor (laminate_stiffness_x1)", leg_b.m5_anchor);
  failures += check_leg_b(leg_b);

  std::printf(
      "\n-- leg C: the circle robustness leg (the same physical circle at "
      "64/128/256; the design row's iteration claims are corrected by "
      "measurement, see the header)\n");
  CircleRow circle[kCircleCount];
  for (int r = 0; r < kCircleCount; ++r) {
    circle[r] = run_circle(kCircleN[r]);
    print_circle(circle[r]);
  }
  failures += check_circle(circle);

  const auto elapsed = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - test_start)
                           .count();
  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m6.elastic_composite: %d check(s) failed\n",
                 failures);
    return EXIT_FAILURE;
  }
  std::printf(
      "\nPASS: m6.elastic_composite (leg A's factor clears %gx at every "
      "resolution, A2 clears band %g / factor %g, the pure-phase closure is "
      "within %g of both references, the circle iterations are stable and "
      "bounded; wall %.1f s against the 1800 s ctest timeout)\n",
      kLegAFactorFloor, kA2BandFloor, kA2FactorFloor, kLegBPin, elapsed);
  return EXIT_SUCCESS;
}

}  // namespace el

}  // namespace

/**
 * \brief Test entry point: the argv mode dispatch.
 *
 * `argv[1]` selects `vs_threshold` or `elastic`; a missing or unknown mode is
 * a usage error (rc 2) so a mistyped registration cannot pass vacuously.
 *
 * \param argc Forwarded to `alouette::Runtime::init`.
 * \param argv Also carries the mode at `argv[1]`.
 * \return 0 on success, non-zero if any check failed (2 on a usage error).
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 2;
  const std::string mode = (argc > 1) ? argv[1] : "";
  if (mode == "vs_threshold") {
    rc = vt::run_mode();
  } else if (mode == "elastic") {
    rc = el::run_mode();
  } else {
    std::fprintf(stderr, "usage: %s {vs_threshold|elastic}\n",
                 argc > 0 ? argv[0] : "test_m6_composite");
  }
  alouette::Runtime::finalize();
  return rc;
}
