// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m5_laminate.cxx
 * \brief The M5 laminate gate family: `m5.laminate_exact` (EVERY component of
 *        the full 6x6 continuum closed form, from a noisy start),
 *        `m5.laminate_teeth` (the harmonic-face free-entry sampling must pass
 *        the scalars and FAIL the coupling loads -- all three on the
 *        mixed-nu fixture), `m5.antiplane_reduction` (the M4 continuation
 *        proof, two codes one number) and `m5.monitor_equilibrium` (the
 *        discrete-equilibrium residual on the nu != 0.25 disk).
 * \author Tommaso Barani
 *
 * ONE binary, FOUR modes, selected by `argv[1]` -- the four ctest entries
 * wired in `tests/CMakeLists.txt`. They share one theme: the VOXEL-CENTERED
 * constitutive sampling (docs/DESIGN_M5_ELASTICITY.md section 3(b) v3) and
 * the discrete-equilibrium monitor that referees what the laminate gates
 * PROVABLY cannot.
 *
 * MODE `exact`. The exactness theorem: for a laminate with layers normal to
 * x1, the exact continuum solution -- per-layer constant `eps_11`, uniform
 * tractions `sigma_i1`, uniform transverse strains -- sampled at voxel
 * centres satisfies the voxel-centered scheme IDENTICALLY, so the discrete
 * `C*` IS the continuum laminate stiffness with ZERO interface corrections
 * (every component, every load, every contrast). The gate therefore
 * compares every MEASURED component of the 2D sweep against
 * `m5ref::laminate_stiffness_x1` at the MEASURED fraction: a RELATIVE gold
 * check at `kExactTol` on the structural (nonzero) entries, an ABSOLUTE
 * check at `kZeroFloor` on the closed form's structural zeros (a pure
 * relative bound on a residue near zero is ill-posed -- the
 * `m4.rank_invariance` precedent). Six fixtures: the two-layer and the
 * five-layer stack at contrasts 10, 100 and 1e4 (`kWillotPhases` scaled;
 * the table's `lambda == mu` coincidence is the Willot convention and is
 * deliberately kept). Every solve starts from the m5ref noisy iterate, so a
 * solve must FIND the answer rather than start on it (the m4 discipline).
 *
 * MODE `teeth`. The negative control for the interface-sampling decision:
 * a test-local law that keeps the normal SELF-terms voxel-sampled but takes
 * the LAME CROSS-COUPLING from the harmonic mean of `lambda` on the x1-face.
 * The full M4-style bond structure is not pointwise-expressible through the
 * LocalLaw seam, so this law isolates exactly the FREE-ENTRY sampling: the
 * cross terms at the interface bonds use a harmonic mean that
 * `harmonic(lam + 2 mu) != harmonic(lam) + 2 harmonic(mu)` cannot make
 * consistent (design note 3(b) v3). The scalars stay exact (they never see
 * a transverse strain in the exact solution); the detecting coupling
 * entries deviate at O(1/N). FOUR legs, one narrative -- WHICH entries
 * bite is a property of the PHASE PAIR, not of the load:
 *  - LEG 1: the four scalars, exact on every fixture.
 *  - LEG 2a/2b: on the nu = 0.25 `kWillotPhases` fixture, `C*_1122` is
 *    PROVABLY blind -- the closed form's `B/A` reduces to `1/<1/lam>`, the
 *    very value the face rule substitutes, so the two coincide IDENTICALLY
 *    (measured 9.16e-16; derived at the LEG 2a site) -- while `C*_2222` /
 *    `C*_3322` deviate (measured 2.51e-3 / 1.795e-2).
 *  - LEG 2c: on the nu = 0.3 `kOffNuPhases` pair, `C*_1122` is STILL blind:
 *    the teeth deviation on that entry vanishes identically whenever the
 *    two phases share a Poisson ratio (derived at the LEG 2c/2d helper),
 *    and this pair is an exact 10x scaling (nu = 0.3 in both phases).
 *    Measured 4.88e-16 -- so a nu != 0.25 fixture alone does NOT un-blind
 *    the entry; that is a measured refinement of the design note's
 *    "fails the coupling loads" row, not a tolerance.
 *  - LEG 2d: the mixed-nu pair (`kWillotPhases[0]` / `kOffNuPhases[1]`,
 *    nu = 0.25 vs 0.3) -- the FULL coupling bite: ALL THREE coupling
 *    entries deviate (measured C*_1122 3.51e-3, C*_2222 5.25e-3,
 *    C*_3322 2.22e-2), closing the design note's row for `C*_1122`.
 *
 * MODE `antiplane`. The M4 continuation: a test-local anti-plane law
 * (`sigma_13 = 2 mu_t eps_13`, `sigma_23 = 2 mu_t eps_23`, everything else
 * identically zero) on the contrast-10 shear pair, driven by the LAW-path
 * constructor. The anchors are the closed form's own entries:
 * `C*_1313 = 2 mu_series`, `C*_2323 = 2 <mu>`. The strong part is the
 * cross-check: M4's `ThermalCell` on the SAME mu field must return
 * `lambda*_11 = C*_1313 / 2` and `lambda*_22 = C*_2323 / 2` -- two codes,
 * one number. The block's `(1/2)` bookkeeping (design note 3(a): the strain
 * symmetrization's `1/2` cancels the `2` of `g = 2 eps_i3`) is PRINTED and
 * asserted, never "corrected".
 *
 * THIS MODE FOUND A DRIVER DEFECT AND NOW COVERS ITS FIX. As first shipped
 * it was RED by design: the 2D monitor (`GreenOperator::residual_norm2_local`)
 * checked only the equilibrium rows `i < d_` and omitted the third row --
 * the anti-plane equilibrium `k*_0 sigma_13 + k*_1 sigma_23` -- in a 2D
 * run. For this law the CHECKED rows were identically zero (sigma_11 =
 * sigma_12 = sigma_22 = 0), so the monitor read `eta = 1.057e-16` at
 * iteration 0 and the E13 solve stopped after ONE iteration on its initial
 * iterate, returning `2 <mu> = 6.6` where the series anchor is
 * `2 mu_series = 2.18181818`. (The E23 load returned 6.6 "correctly" only
 * because its parallel anchor IS `2 <mu>`, so the defect was invisible
 * there.) The anchors below are the TRUE ones and were kept at their TRUE
 * values through the red period -- this gate is the regression cover. A
 * forced-iteration scratch probe (`eta_tol = 0`, 400 iterations) had
 * already proven the OPERATOR correct (`C*_1313 = 2.1818181818180591`), so
 * the fix belonged in the monitor's row range, and the library now checks
 * all three force rows (found by `m5.antiplane_reduction`; the fix's
 * comment sits at the row loop in `src/mechanics/GreenOperator.cxx`).
 * Measured green: E13 iterations = 7 (`eta = 1.02e-14`), `C*_1313` at rel
 * 1.15e-13, cross zeros ~1e-18.
 *
 * MODE `monitor`. The gate the review proved necessary: the 2D disk at
 * `kOffNuPhases`, where `nu != 0.25` makes the derived reference
 * `lambda0 = 4.125 != mu0 = 2.75`. The `nu = 0.25` convention is BLIND to
 * the eq. (24) transposition error class (the printed and corrected
 * assemblies coincide at `lambda0 == mu0`, and on the laminate's 1D spectral
 * support they coincide identically -- which is why `m5.laminate_exact`
 * PROVABLY cannot referee it). `eta` IS the discrete-equilibrium residual:
 * every operator-assembly error class violates it at a measurable scale
 * (the shear-column factor 2: 0.43; the eq. (24) transposition: 8.3e-2).
 * The gate asserts every load converged within budget and every `eta_final`
 * below `kMonitorEtaFloor`.
 *
 * THE PINS (measured on the scratch runs of this gate; the teeth coupling
 * deviations and the antiplane numbers re-measured after the library's
 * monitor row-range fix, which turned `m5.antiplane_reduction` green -- the
 * numbers below are the post-fix values; the M4 section 8 discipline:
 * pre-register, then record where the run landed):
 *
 * - `m5.laminate_exact`: worst RELATIVE miss on the structural entries
 *   6.219e-10 (the five-layer contrast-1e4 fixture; 5.038e-15 at contrast
 *   10), so `kExactTol = 1e-8` keeps 16x headroom -- the 1e4 misses are the
 *   solve's own eta floor at a stress scale of 400, not the scheme. Worst
 *   ABSOLUTE residue on the structural zeros: 1.5596e-11 (same fixture;
 *   3.464e-18 at the two-layer 1e4). A `kZeroFloor = 1e-20` is UNREACHABLE
 *   at contrast 1e4 -- the zeros there are solve-level, not bit-level -- so
 *   the floor is pinned at 1e-9 (64x the worst measured; the contrast-10/100
 *   zeros are ~1e-22..1e-25 and pass trivially). Unchanged by the monitor
 *   fix (re-measured identical: only in-flight transients of the anti-plane
 *   rows moved, not this gate's converged numbers).
 * - `m5.laminate_teeth`: measured coupling deviations, per leg -- nu = 0.25:
 *   `C*_2222 2.51e-3`, `C*_3322 1.795e-2`; `kOffNuPhases` (nu = 0.3):
 *   `C*_2222 4.38e-3`, `C*_3322 1.68e-2`; mixed-nu: `C*_1122 3.51e-3`,
 *   `C*_2222 5.25e-3`, `C*_3322 2.22e-2`. The floor is pinned at
 *   `kTeethDeviationFloor = 1e-4` (>=25x below the smallest measured across
 *   all legs; the m4 teeth precedent pinned 1e-3 against 3.2e-2). `C*_1122`
 *   measured 9.16e-16 (nu = 0.25) and 4.88e-16 (`kOffNuPhases`) -- EXACT,
 *   not a near-miss: the teeth deviation on this entry vanishes identically
 *   whenever the two phases share a Poisson ratio (derived at the LEG 2c/2d
 *   helper), and BOTH fixtures do; the mixed-nu pair breaks the identity and
 *   is the leg where all three coupling entries are teeth-bearing. The
 *   design note's "the coupling loads fail" row is closed by the union of
 *   the legs.
 * - `m5.antiplane_reduction`: GREEN since the monitor fix. Measured:
 *   `C*_1313` tensor rel 1.15e-13, `C*_2323` rel 0.0, cross zeros 1.01e-18
 *   and 1.48e-18, `tensor/2` rel 3.11e-12 (E13) and 3.59e-14 (E23), the M4
 *   scalars rel 3.00e-12 / 3.59e-14; E13 7 iterations (`eta = 1.02e-14`),
 *   E23 7 (`eta = 3.84e-15`), the two M4 solves 19 / 15 iterations. The
 *   red-period history is at the mode site: E13 stopped at iteration 1
 *   (eta = 1.057e-16) returning `2 <mu> = 6.6` (rel 2.02 on the anchor),
 *   while the forced-iteration probe already gave
 *   `C*_1313 = 2.1818181818180591` -- operator correct, monitor blind. The
 *   cross zeros are gated at `kAntiplaneZeroFloor = 1e-12` (6 orders over
 *   the worst measured, 12 under any O(1) block leakage).
 * - `m5.monitor_equilibrium`: worst measured `eta_final` 9.831e-11 across
 *   the five loads (51 iterations); the floor is pinned at
 *   `kMonitorEtaFloor = 1e-9` (10x the worst measured, and still 8 orders
 *   below the 8.3e-2 the eq. (24) transposition error would show). With the
 *   solve's own `eta_tol = 1e-10` this floor line is a printed confirmation;
 *   the independent bite is `converged` -- a stalled monitor exhausts the
 *   budget (the m4 pixel-unit precedent stalled at 9.4e-2).
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/mechanics/LocalLaw.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "gold.h"
#include "laminate_stiffness.h"
#include "m5_fixtures.h"

namespace {

// ---------------------------------------------------------------------------
// The shared fixture constants (h = 1, np = 1; the fixtures are local-slab)
// ---------------------------------------------------------------------------

/// Cells along x; the laminate layers are voxel-aligned along this axis.
constexpr int kNx = 64;
/// Cells along y; the laminate invariant direction.
constexpr int kNy = 64;
/// Domain length along x (h = 1 with kNx = 64).
constexpr double kLx = static_cast<double>(kNx);
/// Domain length along y (h = 1 with kNy = 64).
constexpr double kLy = static_cast<double>(kNy);

/// Convergence tolerance on the monitor eta (pre-registered, the m4 value).
constexpr double kEtaTol = 1e-10;
/// Outer-iteration budget per solve (pre-registered, the m4 value).
constexpr int kMaxIter = 2000;

/// Relative GOLD margin on the structural (nonzero) entries of the closed
/// form (pre-registered, the m4 `kRelTol` precedent). The section 3b v3
/// theorem says the discrete answer is EXACT, so only the solve tolerance
/// and the mean-stress summation remain; the measured worst is 6.219e-10
/// (the five-layer contrast-1e4 fixture; 5.038e-15 at contrast 10 -- the
/// 1e4 misses are the solve's own eta floor at a stress scale of 400), so
/// this leaves 16x headroom.
constexpr double kExactTol = 1e-8;

/// Absolute floor for the closed form's structural ZERO entries. A pure
/// relative bound on a residue near zero is ill-posed (the
/// `m4.rank_invariance` precedent, where the structural cross terms are
/// ~1e-15 against a matrix of order 1); the measured worst here is
/// 1.5596e-11 (the five-layer contrast-1e4 fixture -- solve-level, because
/// the fixed point is reached only to `eta_tol = 1e-10` at a stress scale
/// of 400), so the floor is pinned at 1e-9, 64x the worst measured. A
/// 1e-20 floor (the first draft's value) is unreachable at contrast 1e4: it
/// is the bit-level scale of the contrast-10/100 fixtures, whose zeros
/// measure ~1e-22..1e-25.
constexpr double kZeroFloor = 1e-9;

/// Two-layer laminate split: voxels with `i < kTwoLayerSplit` are phase 1.
constexpr int kTwoLayerSplit = kNx / 2;

/// Phase 1 of every laminate fixture: `kWillotPhases[0]` = (0.4, 0.4).
constexpr double kLam1 = m5ref::kWillotPhases[0].lambda;
/// Phase 1 shear modulus (the table's `lambda == mu` Willot convention).
constexpr double kMu1 = m5ref::kWillotPhases[0].mu;

/// The contrast ladder: phase 2 is `kWillotPhases[1]` scaled by the contrast
/// (contrast 10 -> (4, 4), 100 -> (40, 40), 1e4 -> (400, 400)).
constexpr int kContrastCount = 3;
constexpr double kContrasts[kContrastCount] = {10.0, 100.0, 1e4};

/// Five-layer stack widths (the m4 `fill_five_layer` precedent), voxel
/// aligned and tiling kNx exactly.
constexpr int kFiveLayerCount = 5;
constexpr int kFiveLayerWidths[kFiveLayerCount] = {8, 16, 8, 16, 16};
/// Five-layer phase assignment: a TWO-phase stack (the closed form is
/// two-phase), so the stack has 32 voxels of each phase (measured f2 = 0.5).
constexpr int kFiveLayerPhases[kFiveLayerCount] = {1, 2, 1, 2, 1};
static_assert(kFiveLayerWidths[0] + kFiveLayerWidths[1] +
                      kFiveLayerWidths[2] + kFiveLayerWidths[3] +
                      kFiveLayerWidths[4] ==
                  kNx,
              "the five-layer widths must tile the whole x extent exactly");

// ---------------------------------------------------------------------------
// The teeth fixture (the free-entry face-sampling negative control)
// ---------------------------------------------------------------------------

/// The teeth fixture's explicit C0 (the law path requires one, note D4):
/// the midpoint of the `kWillotPhases` extremes, `(0.4 + 4.0)/2 = 2.2` for
/// BOTH references (that table has `lambda == mu`). C0 is a preconditioner,
/// not a physical parameter: any positive-definite reference converges to
/// the same fixed point, and this one follows the D4 rule exactly.
constexpr double kTeethLambda0 = 2.2;
/// The teeth fixture's mu0 (see above).
constexpr double kTeethMu0 = 2.2;

/// The detectability floor of the teeth's coupling deviations, shared by
/// every detecting leg: pinned an order below the SMALLEST measured
/// deviation across all of them (nu = 0.25: `C*_2222 2.51e-3`,
/// `C*_3322 1.795e-2`; kOffNuPhases: `C*_2222 4.38e-3`, `C*_3322 1.68e-2`;
/// mixed-nu: `C*_1122 3.51e-3`, `C*_2222 5.25e-3`, `C*_3322 2.22e-2`), so
/// 1e-4 keeps >=25x headroom against the smallest -- the m4
/// `m4.laminate_teeth` precedent pinned 1e-3 against 3.2e-2. `C*_1122`
/// does NOT deviate on the two equal-nu fixtures (it is provably blind
/// there and is asserted exact; see the LEG 2a and LEG 2c/2d derivations)
/// -- it deviates only on the mixed-nu fixture (LEG 2d).
constexpr double kTeethDeviationFloor = 1e-4;

/// The LEG 2c fixture's explicit C0: the D4 midpoints of the `kOffNuPhases`
/// extremes, `(0.75 + 7.5)/2 = 4.125` and `(0.5 + 5.0)/2 = 2.75` (the same
/// derivation the monitor fixture's derived reference carries; spelled out
/// here so the teeth section reads self-contained).
constexpr double kOffNuTeethLambda0 =
    0.5 * (m5ref::kOffNuPhases[0].lambda + m5ref::kOffNuPhases[1].lambda);
/// The LEG 2c fixture's mu0 (see above).
constexpr double kOffNuTeethMu0 =
    0.5 * (m5ref::kOffNuPhases[0].mu + m5ref::kOffNuPhases[1].mu);

/// The LEG 2d fixture: the MIXED-nu pair -- phase 1 is `kWillotPhases[0]`
/// (nu = 0.25), phase 2 is `kOffNuPhases[1]` (nu = 0.3). The mixture breaks
/// the equal-nu cancellation that keeps `C*_1122` blind (derived at the
/// LEG 2c/2d helper): this is the fixture on which ALL THREE coupling
/// entries become teeth-bearing. Its phases are passed as the existing
/// named constants (`kLam1`/`kMu1`, `kOffNuLambda2`/`kOffNuMu2`).
constexpr double kMixedNuLambda0 =
    0.5 * (m5ref::kWillotPhases[0].lambda + m5ref::kOffNuPhases[1].lambda);
/// The LEG 2d fixture's derived mu0 (the D4 rule on its own extremes).
constexpr double kMixedNuMu0 =
    0.5 * (m5ref::kWillotPhases[0].mu + m5ref::kOffNuPhases[1].mu);

// ---------------------------------------------------------------------------
// The anti-plane fixture (the M4 continuation proof)
// ---------------------------------------------------------------------------

/// Phase 1 first Lame coefficient of the anti-plane fixture. UNUSED by the
/// anti-plane law -- it only exists so `fill_layers_x1` can write both
/// columns; the closed form's 1313/2323 entries are lambda-independent.
constexpr double kAntiLambda1 = kLam1;
/// Phase 2 first Lame coefficient (unused, see above).
constexpr double kAntiLambda2 = kLam1 * kContrasts[0];
/// Phase 1 shear modulus: the contrast-10 shear pair (0.6, 6.0).
constexpr double kAntiMu1 = 0.6;
/// Phase 2 shear modulus.
constexpr double kAntiMu2 = 6.0;
/// The anti-plane fixture's explicit lambda0: ARBITRARY, documented as such
/// -- it multiplies only the in-plane block of C0, which the anti-plane
/// loads never excite at the fixed point. The value is chosen positive and
/// finite (the constructor's only requirement).
constexpr double kAntiLambda0 = 1.0;
/// The anti-plane fixture's mu0: the midpoint of the mu extremes,
/// `(0.6 + 6.0)/2 = 3.3` (the D4 rule; the law path requires it explicit).
constexpr double kAntiMu0 = 0.5 * (kAntiMu1 + kAntiMu2);

/// Absolute floor for the anti-plane block's cross zeros (`C*_2313` from the
/// E13 load, `C*_1323` from E23): the anti-plane law's in-plane block is
/// identically zero, so these are structural zeros. Measured 1.01e-18 and
/// 1.48e-18 with the fixed three-row monitor (the pre-fix premature-stop
/// state measured 1.18e-17..1.11e-16, and a forced-iteration scratch probe
/// ~7e-34); the floor is pinned at 1e-12 -- 6 orders above the worst
/// measured and 12 below any O(1) block leakage.
constexpr double kAntiplaneZeroFloor = 1e-12;

// ---------------------------------------------------------------------------
// The monitor fixture (the nu != 0.25 disk)
// ---------------------------------------------------------------------------

/// Nominal disk area fraction (the m4 disk precedent: radius
/// `N sqrt(area/pi)` at the centre, so the cell-centre raster lands near
/// 25 %; the gate uses the MEASURED fraction, never this).
constexpr double kDiskAreaFraction = 0.25;
/// pi, from the shared 2 pi (strict -std=c++20 has no M_PI).
constexpr double kPi = 0.5 * m5ref::kTwoPi;

/// Phase 1 of the monitor fixture: `kOffNuPhases[0]` = (0.75, 0.5), nu = 0.3.
constexpr double kOffNuLambda1 = m5ref::kOffNuPhases[0].lambda;
/// Phase 1 shear modulus.
constexpr double kOffNuMu1 = m5ref::kOffNuPhases[0].mu;
/// Phase 2: `kOffNuPhases[1]` = (7.5, 5.0), the same contrast 10.
constexpr double kOffNuLambda2 = m5ref::kOffNuPhases[1].lambda;
/// Phase 2 shear modulus.
constexpr double kOffNuMu2 = m5ref::kOffNuPhases[1].mu;

/// The derived reference C0 of the monitor fixture: the midpoint of the
/// voxel extremes (the D4 rule). `lambda0 != mu0` is the whole point: at
/// `lambda0 == mu0` the printed eq. (24) and its transpose coincide, so a
/// nu = 0.25 fixture cannot referee the transposition error class.
constexpr double kMonitorLambda0 =
    0.5 * (kOffNuLambda1 + kOffNuLambda2);
/// The monitor fixture's derived mu0 (`!= kMonitorLambda0`, see above).
constexpr double kMonitorMu0 = 0.5 * (kOffNuMu1 + kOffNuMu2);

/// The monitor gate's eta floor: pinned from the measured run (worst
/// `eta_final` 9.831e-11 over the five loads, 51 iterations, re-measured
/// with the fixed three-row monitor), so 1e-9 keeps 10x headroom and still
/// sits 8 orders below the 8.3e-2 the eq. (24) transposition error shows.
/// With the solve's own `eta_tol = 1e-10` this line is a printed
/// confirmation; the independent bite is `converged` -- a stalled monitor
/// exhausts the budget (the m4 pixel-unit precedent stalled at 9.4e-2). The
/// `m4.anisotropic_monitor` precedent.
constexpr double kMonitorEtaFloor = 1e-9;

/// The component names, TFEL order (for the printed lines).
constexpr const char* kComponentNames[alouette::homogenization::mechanics::kStrainComponents] =
    {"xx", "yy", "zz", "xy", "xz", "yz"};

}  // namespace

/**
 * \brief A single boolean gate: print on failure, count it in the caller.
 *
 * Every numeric check goes through gold::check / gold::check_abs /
 * gold::check_le (computed AND reference printed); this helper carries only
 * the conditions that have no reference value, e.g. "the solve converged".
 *
 * \param ok   The condition under test.
 * \param what Human-readable description of the condition.
 * \return 0 if the check passed, 1 otherwise, so callers can sum failures.
 */
static int check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    return 1;
  }
  return 0;
}

/**
 * \brief Voxel-weighted harmonic mean `N / Sum(1 / value_voxel)`, recomputed
 *        independently from the fixture array.
 *
 * This is the exact discrete answer for a series (layer-normal) load: the
 * laminate's anti-plane series limit is `mu_series = <1/mu>^{-1}`, and the
 * M4 scalar path's series limit on the same field is the same number (the
 * `m4.laminate_2d` bookkeeping).
 *
 * \param field The voxel field (any extents; the fixture is kNx x kNy x 1).
 * \return `N / Sum(1 / value_voxel)` over all cells of the field.
 */
static double harmonic_mean(const alouette::Field<double>& field) {
  double inv_sum = 0.0;
  long long count = 0;
  for (int k = 0; k < field.extent(2); ++k) {
    for (int j = 0; j < field.extent(1); ++j) {
      for (int i = 0; i < field.extent(0); ++i) {
        inv_sum += 1.0 / field.host(i, j, k);
        ++count;
      }
    }
  }
  return static_cast<double>(count) / inv_sum;
}

/**
 * \brief Voxel-weighted arithmetic mean `Sum(value_voxel) / N`, recomputed
 *        independently from the fixture array.
 *
 * This is the exact discrete answer for a parallel (layer-tangential) load:
 * the transverse shear `C*_2323 = 2 <mu>` and M4's parallel scalar limit
 * `<mu>` share this mean.
 *
 * \param field The voxel field (any extents; the fixture is kNx x kNy x 1).
 * \return `Sum(value_voxel) / N` over all cells of the field.
 */
static double arithmetic_mean(const alouette::Field<double>& field) {
  double sum = 0.0;
  long long count = 0;
  for (int k = 0; k < field.extent(2); ++k) {
    for (int j = 0; j < field.extent(1); ++j) {
      for (int i = 0; i < field.extent(0); ++i) {
        sum += field.host(i, j, k);
        ++count;
      }
    }
  }
  return sum / static_cast<double>(count);
}

/**
 * \brief Add the m4 deterministic noise to every axis' iterate.
 *
 * `gradient(a).host(i,j,k) += A sin(2 pi i / Nx) cos(2 pi j / Ny) cos(2 pi k
 * / Nz)` with A = `m5ref::kNoiseAmplitude`. Periodic and exactly zero-mean
 * in exact arithmetic, so it moves the iterate OFF the answer without
 * confounding the k = 0 bookkeeping. Call AFTER `set_applied_gradient`,
 * which resets the iterate to eps = E. The m4 test's local perturber,
 * transcribed for the same noisy-start discipline on the M4 side of the
 * anti-plane cross-check.
 *
 * \param cell The solver; its non-const gradient(axis) views are perturbed.
 */
static void perturb_thermal_iterate(alouette::homogenization::thermal::ThermalCell& cell) {
  for (int a = 0; a < cell.d(); ++a) {
    alouette::Field<double>& eps = cell.gradient(a);
    const int nz = eps.extent(2);
    const int ny = eps.extent(1);
    const int nx = eps.extent(0);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          eps.host(i, j, k) +=
              m5ref::kNoiseAmplitude *
              std::sin(m5ref::kTwoPi * static_cast<double>(i) /
                       static_cast<double>(nx)) *
              std::cos(m5ref::kTwoPi * static_cast<double>(j) /
                       static_cast<double>(ny)) *
              std::cos(m5ref::kTwoPi * static_cast<double>(k) /
                       static_cast<double>(nz));
        }
      }
    }
  }
}

/**
 * \brief The free-entry face-sampling law: the `m5.laminate_teeth` negative
 *        control.
 *
 * The normal SELF-terms stay voxel-sampled (`lam + 2 mu` at the voxel), and
 * the LAME CROSS-COUPLING takes the harmonic mean of `lambda` on the x1-face
 * (the interface-crossing direction for an x1-laminate, periodic wrap):
 *
 * \verbatim
 *   sigma_11(x) = (lam + 2 mu)(x) eps_11(x) + lam_h(x) (eps_22 + eps_33)(x)
 *   sigma_22(x) = (lam + 2 mu)(x) eps_22(x) + lam_h(x) (eps_11 + eps_33)(x)
 *   sigma_33(x) = (lam + 2 mu)(x) eps_33(x) + lam_h(x) (eps_11 + eps_22)(x)
 *   sigma_12(x) = 2 mu(x) eps_12(x),  sigma_13(x) = 2 mu(x) eps_13(x),
 *   sigma_23(x) = 2 mu(x) eps_23(x)
 * \endverbatim
 *
 * THE EMULATION IS PARTIAL, AND HONESTLY SO: the full M4-style bond
 * structure is not pointwise-expressible through the LocalLaw seam (the
 * stress would need a face-neighbour halo and a bond-centred field layout
 * the seam does not carry). What this law isolates is exactly the FREE-ENTRY
 * sampling -- the lambda cross-coupling -- which design note 3(b) v3 showed
 * cannot be made consistent: `harmonic(lam + 2 mu)` is not
 * `harmonic(lam) + 2 harmonic(mu)`, and ANY face sampling of the cross terms
 * mismatches at the interface bonds. The normal self-terms keep the exact
 * voxel values, so the series/parallel scalars remain exact while the
 * coupling family fails at O(1/N) -- the two-legged verdict the gate pins.
 *
 * The face is the periodic x1-face `lam(x + e_1)`: the fixture is the
 * x1-laminate, so e_1 is the direction the interfaces cross. The law is
 * serial-frame by construction (a product of the field's own indices, the
 * m5ref frame note); the gate runs at np = 1.
 */
class HarmonicFaceCrossLaw : public alouette::homogenization::mechanics::LocalLaw {
 public:
  /**
   * \brief Construct the law from the per-voxel Lame fields (borrowed).
   * \param lambda The per-voxel first Lame coefficient (local slab).
   * \param mu     The per-voxel shear modulus (local slab).
   */
  HarmonicFaceCrossLaw(const alouette::Field<double>& lambda,
                       const alouette::Field<double>& mu)
      : lambda_(lambda), mu_(mu) {}

  /**
   * \brief Evaluate the free-entry face-sampling stress over the local slab.
   * \param strain The six per-voxel strain components (read-only).
   * \param sigma  OUT: the six per-voxel stress components (overwritten).
   * \throws std::runtime_error On a non-finite strain value (the seam
   *         contract's loud refusal).
   */
  void stress(const std::vector<alouette::Field<double>>& strain,
              std::vector<alouette::Field<double>>& sigma) override {
    const int nx = lambda_.extent(0);
    const int ny = lambda_.extent(1);
    const int nz = lambda_.extent(2);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double e0 = strain[0].host(i, j, k);
          const double e1 = strain[1].host(i, j, k);
          const double e2 = strain[2].host(i, j, k);
          const double e3 = strain[3].host(i, j, k);
          const double e4 = strain[4].host(i, j, k);
          const double e5 = strain[5].host(i, j, k);
          if (!std::isfinite(e0) || !std::isfinite(e1) ||
              !std::isfinite(e2) || !std::isfinite(e3) ||
              !std::isfinite(e4) || !std::isfinite(e5)) {
            throw std::runtime_error(
                "HarmonicFaceCrossLaw: non-finite strain at voxel (" +
                std::to_string(i) + ", " + std::to_string(j) + ", " +
                std::to_string(k) + ")");
          }
          const double lam = lambda_.host(i, j, k);
          const double mu = mu_.host(i, j, k);
          // The periodic x1-face: the harmonic mean of lam(x) and lam(x+e_1).
          const double lam_next = lambda_.host((i + 1) % nx, j, k);
          const double lam_h = 2.0 * lam * lam_next / (lam + lam_next);
          const double l2m = lam + 2.0 * mu;
          sigma[0].host(i, j, k) = l2m * e0 + lam_h * (e1 + e2);
          sigma[1].host(i, j, k) = l2m * e1 + lam_h * (e0 + e2);
          sigma[2].host(i, j, k) = l2m * e2 + lam_h * (e0 + e1);
          sigma[3].host(i, j, k) = 2.0 * mu * e3;
          sigma[4].host(i, j, k) = 2.0 * mu * e4;
          sigma[5].host(i, j, k) = 2.0 * mu * e5;
        }
      }
    }
  }

 private:
  /// The borrowed first Lame field (must outlive the law).
  const alouette::Field<double>& lambda_;
  /// The borrowed shear-modulus field (must outlive the law).
  const alouette::Field<double>& mu_;
};

/**
 * \brief The anti-plane law: the `m5.antiplane_reduction` continuation
 *        fixture.
 *
 * \verbatim
 *   sigma_13(x) = 2 mu_t(x) eps_13(x)
 *   sigma_23(x) = 2 mu_t(x) eps_23(x)
 * \endverbatim
 *
 * and ALL other stress components identically zero. In the true-component
 * symmetric storage this medium's stiffness is `C_1313 = C_2323 = 2 mu_t`
 * (the stored coefficient multiplies `eps_13` directly; the factor 2 is
 * stated here so the fixture is unambiguous -- design note section 6, the
 * `m5.antiplane_reduction` row). The law reads the `mu` field only; the
 * fixture's lambda column is a placeholder it never touches. The anti-plane
 * block of C0 (`2 mu0`) is the only reference the loads exercise; `lambda0`
 * multiplies the in-plane block, which stays identically zero at the fixed
 * point (the initial iterate and every correction preserve it).
 */
class AntiplaneLaw : public alouette::homogenization::mechanics::LocalLaw {
 public:
  /**
   * \brief Construct the law from the per-voxel shear modulus (borrowed).
   * \param mu The per-voxel shear modulus field (local slab).
   */
  explicit AntiplaneLaw(const alouette::Field<double>& mu) : mu_(mu) {}

  /**
   * \brief Evaluate the anti-plane stress over the local slab.
   * \param strain The six per-voxel strain components (read-only).
   * \param sigma  OUT: the six per-voxel stress components (overwritten).
   * \throws std::runtime_error On a non-finite strain value (the seam
   *         contract's loud refusal).
   */
  void stress(const std::vector<alouette::Field<double>>& strain,
              std::vector<alouette::Field<double>>& sigma) override {
    const int nx = mu_.extent(0);
    const int ny = mu_.extent(1);
    const int nz = mu_.extent(2);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double e4 = strain[4].host(i, j, k);
          const double e5 = strain[5].host(i, j, k);
          if (!std::isfinite(e4) || !std::isfinite(e5)) {
            throw std::runtime_error(
                "AntiplaneLaw: non-finite strain at voxel (" +
                std::to_string(i) + ", " + std::to_string(j) + ", " +
                std::to_string(k) + ")");
          }
          const double mu = mu_.host(i, j, k);
          sigma[0].host(i, j, k) = 0.0;
          sigma[1].host(i, j, k) = 0.0;
          sigma[2].host(i, j, k) = 0.0;
          sigma[3].host(i, j, k) = 0.0;
          sigma[4].host(i, j, k) = 2.0 * mu * e4;
          sigma[5].host(i, j, k) = 2.0 * mu * e5;
        }
      }
    }
  }

 private:
  /// The borrowed shear-modulus field (must outlive the law).
  const alouette::Field<double>& mu_;
};

/**
 * \brief One `m5.laminate_exact` fixture: build, sweep, compare EVERY
 *        component against the closed form at the MEASURED fraction.
 *
 * \param grid               The spectral grid (64 x 64, h = 1).
 * \param tag                The gold-name prefix (e.g. "2l_c10").
 * \param five_layer         `true` for the five-layer stack, `false` for the
 *                           two-layer split.
 * \param contrast           The phase-2 contrast (phase 2 = 0.4 * contrast).
 * \param overall_worst_rel  IN/OUT: running worst relative miss on the
 *                           structural entries (updated in place).
 * \param overall_worst_zero IN/OUT: running worst absolute residue on the
 *                           structural zeros (updated in place).
 * \return Number of failed checks (0 when every component matched).
 */
static int run_exact_fixture(const alouette::SpectralGrid& grid,
                             const char* tag, bool five_layer, double contrast,
                             double* overall_worst_rel,
                             double* overall_worst_zero) {
  int failures = 0;
  const double lam2 = kLam1 * contrast;
  const double mu2 = kMu1 * contrast;

  alouette::Field<double> lambda("lambda_exact", kNx, kNy);
  alouette::Field<double> mu("mu_exact", kNx, kNy);
  m5ref::VoxelFractions frac;
  if (five_layer) {
    const std::vector<int> widths(kFiveLayerWidths,
                                  kFiveLayerWidths + kFiveLayerCount);
    const std::vector<int> phases(kFiveLayerPhases,
                                  kFiveLayerPhases + kFiveLayerCount);
    frac = m5ref::fill_layers_x1(lambda, mu, widths, phases, kLam1, kMu1, lam2,
                                 mu2);
  } else {
    frac = m5ref::fill_layers_x1(lambda, mu, kLam1, kMu1, lam2, mu2,
                                 kTwoLayerSplit);
  }

  // The reference takes the MEASURED fraction, never the nominal (the m4
  // discipline): the fixture is voxel-aligned so f2 is exactly 0.5 here,
  // but the gate must not depend on that.
  const m5ref::Stiffness6 ref =
      m5ref::laminate_stiffness_x1(kLam1, kMu1, lam2, mu2, frac.f2);

  std::printf("\n-- %s: %s laminate, phase 2 = (%g, %g), contrast %g\n", tag,
              five_layer ? "five-layer" : "two-layer", lam2, mu2, contrast);
  std::printf("   measured fractions: count1=%lld count2=%lld f2=%.17g\n",
              frac.count1, frac.count2, frac.f2);

  alouette::homogenization::mechanics::MechanicsCell cell(grid, alouette::Runtime::mpi_comm(),
                                          lambda, mu);
  const m5ref::LoadControls controls{kMaxIter, kEtaTol};
  const m5ref::SweepResult sweep = m5ref::sweep_stiffness(cell, controls);

  for (const m5ref::LoadEvidence& ev : sweep.loads) {
    std::printf("   load %-2s iterations=%-5d eta=%.3e converged=%s\n",
                kComponentNames[ev.component], ev.iterations, ev.eta,
                ev.converged ? "yes" : "no");
    failures += check(ev.converged,
                      (std::string(tag) + ": the " +
                       kComponentNames[ev.component] +
                       " load must converge from the noisy iterate")
                          .c_str());
    failures += check(ev.iterations >= 1,
                      (std::string(tag) +
                       ": the noisy start must force at least one iteration")
                          .c_str());
  }
  failures += check(sweep.all_converged(),
                    (std::string(tag) + ": every load must converge").c_str());

  // EVERY measured component: the five loaded columns (the zz column has no
  // load in a 2D run; the zz ROW is measured -- sigma_zz is a reaction).
  double worst_rel = 0.0;
  double worst_zero = 0.0;
  for (const int kl : m5ref::kLoadComponents2d) {
    for (int ij = 0; ij < alouette::homogenization::mechanics::kStrainComponents; ++ij) {
      const double measured = sweep.stiffness.at(ij, kl);
      const double expected = ref.at(ij, kl);
      char name[64];
      std::snprintf(name, sizeof(name), "%s.C%d%d", tag, ij + 1, kl + 1);
      if (expected != 0.0) {
        failures += gold::check(name, measured, expected, kExactTol);
        const double rel = std::abs(measured - expected) / std::abs(expected);
        worst_rel = std::max(worst_rel, rel);
      } else {
        // The closed form's structural zero: an absolute floor, because a
        // relative bound on a residue near zero is ill-posed.
        failures += gold::check_abs(name, measured, 0.0, kZeroFloor);
        worst_zero = std::max(worst_zero, std::abs(measured));
      }
    }
  }

  std::printf("   SUMMARY %s: worst structural rel=%.3e, worst structural "
              "zero=%.3e\n",
              tag, worst_rel, worst_zero);
  gold::record((std::string(tag) + ".worst_rel").c_str(), worst_rel);
  gold::record((std::string(tag) + ".worst_zero").c_str(), worst_zero);
  *overall_worst_rel = std::max(*overall_worst_rel, worst_rel);
  *overall_worst_zero = std::max(*overall_worst_zero, worst_zero);
  return failures;
}

/**
 * \brief Mode `exact`: the six fixtures, two shapes x three contrasts.
 * \return 0 on success, non-zero if any check failed.
 */
static int run_exact() {
  int failures = 0;
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  double overall_worst_rel = 0.0;
  double overall_worst_zero = 0.0;
  for (int c = 0; c < kContrastCount; ++c) {
    char tag2[32];
    char tag5[32];
    std::snprintf(tag2, sizeof(tag2), "2l_c%g", kContrasts[c]);
    std::snprintf(tag5, sizeof(tag5), "5l_c%g", kContrasts[c]);
    failures += run_exact_fixture(grid, tag2, false, kContrasts[c],
                                  &overall_worst_rel, &overall_worst_zero);
    failures += run_exact_fixture(grid, tag5, true, kContrasts[c],
                                  &overall_worst_rel, &overall_worst_zero);
  }
  std::printf("\n== m5.laminate_exact: overall worst rel=%.3e, overall worst "
              "zero=%.3e\n",
              overall_worst_rel, overall_worst_zero);
  gold::record("exact.worst_rel_overall", overall_worst_rel);
  gold::record("exact.worst_zero_overall", overall_worst_zero);
  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m5.laminate_exact: %d check(s) failed\n",
                 failures);
    return 1;
  }
  std::printf("PASS: m5.laminate_exact (the full 6x6 closed form, every "
              "component, from a noisy start)\n");
  return 0;
}

/**
 * \brief One teeth-coupling fixture: the same free-entry face law on a
 *        two-layer x1-laminate, the three coupling entries measured against
 *        the closed form at the measured fraction.
 *
 * WHY THE OFF-NU PAIR IS STILL BLIND, AND WHAT UN-BLINDS IT (derivation
 * recorded before the runs, then measured). Under the `E_22` load the
 * teeth fixed point has `sigma_11` uniform with `U' = <lam_h/(lam + 2 mu)> /
 * <1/(lam + 2 mu)>` (`lam_h` the harmonic x1-face mean of `lambda`), while
 * the closed form is `B/A` with the SAME denominator and `B = <lam/(lam +
 * 2 mu)>`. The difference reduces to the two interface voxels alone:
 *
 * \verbatim
 *   Delta  ~  (L - lam1)/(lam1 + 2 mu1) + (L - lam2)/(lam2 + 2 mu2),
 *   L = harmonic(lam1, lam2),
 * \endverbatim
 *
 * and that sum vanishes IDENTICALLY iff
 * `(lam1 + 2 mu1)/lam1 == (lam2 + 2 mu2)/lam2`, i.e. `mu1/lam1 ==
 * mu2/lam2`, i.e. THE TWO PHASES SHARE A POISSON RATIO -- at any nu. The
 * nu = 0.25 pair is one instance (LEG 2a); `kOffNuPhases` is another (an
 * exact 10x scaling, nu = 0.3 in both phases), so `C*_1122` stays blind
 * there too (measured 4.88e-16) and its `B/A` is also exactly the harmonic
 * mean of `lambda` (15/11 both ways). A nu != 0.25 fixture alone therefore
 * does NOT un-blind the entry. The mixed-nu pair (nu = 0.25 vs 0.3) breaks
 * the identity and is the fixture on which `C*_1122` becomes teeth-bearing
 * (measured 3.51e-3).
 *
 * \param grid         The spectral grid (64 x 64, h = 1).
 * \param tag          The gold-name prefix (e.g. "teeth_offnu").
 * \param lam1         Phase 1 first Lame coefficient (layers `i < split`).
 * \param mu1          Phase 1 shear modulus.
 * \param lam2         Phase 2 first Lame coefficient.
 * \param mu2          Phase 2 shear modulus.
 * \param lambda0      The fixture's explicit C0 first Lame coefficient (D4).
 * \param mu0          The fixture's explicit C0 shear modulus (D4).
 * \param expect_blind `true` when the pair shares a Poisson ratio (then
 *                     `C*_1122` is asserted EXACT); `false` when it is
 *                     mixed (then `C*_1122` is asserted deviating).
 * \param worst_dev    IN/OUT: running worst coupling deviation across legs.
 * \return Number of failed checks (0 when the fixture behaved as measured).
 */
static int run_teeth_coupling_fixture(
    const alouette::SpectralGrid& grid, const char* tag, double lam1,
    double mu1, double lam2, double mu2, double lambda0, double mu0,
    bool expect_blind, double* worst_dev) {
  int failures = 0;
  alouette::Field<double> lambda("lambda_teeth_coupling", kNx, kNy);
  alouette::Field<double> mu("mu_teeth_coupling", kNx, kNy);
  const m5ref::VoxelFractions frac =
      m5ref::fill_layers_x1(lambda, mu, lam1, mu1, lam2, mu2, kTwoLayerSplit);
  const m5ref::Stiffness6 ref =
      m5ref::laminate_stiffness_x1(lam1, mu1, lam2, mu2, frac.f2);

  std::printf("\n-- %s: two-layer laminate, phases (%g, %g)/(%g, %g), "
              "f2=%.17g, C0=(%g, %g)\n",
              tag, lam1, mu1, lam2, mu2, frac.f2, lambda0, mu0);

  HarmonicFaceCrossLaw law(lambda, mu);
  alouette::homogenization::mechanics::MechanicsCell cell(
      grid, alouette::Runtime::mpi_comm(), law,
      alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1, lambda0, mu0, true);
  const m5ref::LoadControls controls{kMaxIter, kEtaTol};
  const m5ref::SweepResult sweep = m5ref::sweep_stiffness(cell, controls);

  for (const m5ref::LoadEvidence& ev : sweep.loads) {
    std::printf("   load %-2s iterations=%-5d eta=%.3e converged=%s\n",
                kComponentNames[ev.component], ev.iterations, ev.eta,
                ev.converged ? "yes" : "no");
    failures += check(ev.converged,
                      (std::string(tag) + ": the " +
                       kComponentNames[ev.component] +
                       " load must converge from the noisy iterate")
                          .c_str());
  }
  failures += check(sweep.all_converged(),
                    (std::string(tag) + ": every load must converge").c_str());

  // The scalars stay exact on every fixture: the series/parallel structure
  // is lambda-sampling-independent, because the law's normal self-terms are
  // voxel-sampled (the harmonic face enters only the cross coupling).
  failures += gold::check((std::string(tag) + ".C1111").c_str(),
                          sweep.stiffness.at(0, 0), ref.at(0, 0), kExactTol);
  failures += gold::check((std::string(tag) + ".C1212").c_str(),
                          sweep.stiffness.at(3, 3), ref.at(3, 3), kExactTol);
  failures += gold::check((std::string(tag) + ".C1313").c_str(),
                          sweep.stiffness.at(4, 4), ref.at(4, 4), kExactTol);
  failures += gold::check((std::string(tag) + ".C2323").c_str(),
                          sweep.stiffness.at(5, 5), ref.at(5, 5), kExactTol);

  // The three coupling entries of the `E_22` load: the sigma_xx / sigma_yy /
  // sigma_zz responses to eps_yy.
  const int coupling_ij[3] = {m5ref::kCompXX, m5ref::kCompYY, m5ref::kCompZZ};
  for (int e = 0; e < 3; ++e) {
    const double measured = sweep.stiffness.at(coupling_ij[e], m5ref::kCompYY);
    const double expected = ref.at(coupling_ij[e], m5ref::kCompYY);
    const double dev = std::abs(measured - expected) / std::abs(expected);
    char name[64];
    std::snprintf(name, sizeof(name), "%s.C%d%d", tag, coupling_ij[e] + 1,
                  m5ref::kCompYY + 1);
    if (expect_blind && coupling_ij[e] == m5ref::kCompXX) {
      // The blind entry: exact by the equal-nu identity derived above.
      failures += gold::check((std::string(tag) + ".C1122_blind_exact").c_str(),
                              measured, expected, kExactTol);
      continue;
    }
    std::printf("  TEETH %-16s computed=%-19.12g reference=%-19.12g "
                "rel_dev=%-9.2e\n",
                name, measured, expected, dev);
    failures += check(dev > kTeethDeviationFloor,
                      (std::string(name) +
                       ": the coupling entry must deviate from the closed "
                       "form by more than the detectability floor")
                          .c_str());
    *worst_dev = std::max(*worst_dev, dev);
  }
  return failures;
}

/**
 * \brief Mode `teeth`: the free-entry face sampling passes the scalars and
 *        fails the detecting coupling entries -- `C*_2222`/`C*_3322` on the
 *        equal-nu fixtures, ALL THREE (including `C*_1122`) on the mixed-nu
 *        fixture; `C*_1122` is provably blind on the equal-nu pairs.
 * \return 0 on success, non-zero if any check failed.
 */
static int run_teeth() {
  int failures = 0;
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  const double lam2 = kLam1 * kContrasts[0];
  const double mu2 = kMu1 * kContrasts[0];

  alouette::Field<double> lambda("lambda_teeth", kNx, kNy);
  alouette::Field<double> mu("mu_teeth", kNx, kNy);
  const m5ref::VoxelFractions frac = m5ref::fill_layers_x1(
      lambda, mu, kLam1, kMu1, lam2, mu2, kTwoLayerSplit);
  const m5ref::Stiffness6 ref =
      m5ref::laminate_stiffness_x1(kLam1, kMu1, lam2, mu2, frac.f2);

  std::printf("\n-- teeth: two-layer laminate, phase 2 = (%g, %g), contrast "
              "%g, f2=%.17g\n",
              lam2, mu2, kContrasts[0], frac.f2);
  std::printf("   the free-entry face law: self terms voxel-sampled, lambda "
              "cross terms harmonic on the x1-face\n");

  HarmonicFaceCrossLaw law(lambda, mu);
  alouette::homogenization::mechanics::MechanicsCell cell(
      grid, alouette::Runtime::mpi_comm(), law,
      alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1, kTeethLambda0,
      kTeethMu0, true);
  const m5ref::LoadControls controls{kMaxIter, kEtaTol};
  const m5ref::SweepResult sweep = m5ref::sweep_stiffness(cell, controls);

  for (const m5ref::LoadEvidence& ev : sweep.loads) {
    std::printf("   load %-2s iterations=%-5d eta=%.3e converged=%s\n",
                kComponentNames[ev.component], ev.iterations, ev.eta,
                ev.converged ? "yes" : "no");
    failures += check(ev.converged,
                      (std::string("teeth: the ") + kComponentNames[ev.component] +
                       " load must converge from the noisy iterate")
                          .c_str());
  }
  failures += check(sweep.all_converged(),
                    "teeth: every load must converge");

  // LEG 1 -- the scalars stay exact. They never see a transverse strain in
  // the exact solution, so the face sampling of the cross terms cannot move
  // them: the series/parallel limits are the same numbers the shipped
  // voxel-centered structure produces.
  failures += gold::check("teeth.C1111", sweep.stiffness.at(0, 0), ref.at(0, 0),
                          kExactTol);
  failures += gold::check("teeth.C1212", sweep.stiffness.at(3, 3), ref.at(3, 3),
                          kExactTol);
  failures += gold::check("teeth.C1313", sweep.stiffness.at(4, 4), ref.at(4, 4),
                          kExactTol);
  failures += gold::check("teeth.C2323", sweep.stiffness.at(5, 5), ref.at(5, 5),
                          kExactTol);

  // LEG 2a -- `C*_1122` is BLIND on this fixture and must be EXACT. At
  // nu = 0.25 (kWillotPhases) the closed form's `B/A` reduces to the
  // harmonic mean of the layer moduli, EXACTLY, for any fraction:
  //
  //   B = < lam/(lam + 2 mu) > = < 1/3 > = 1/3        (pointwise)
  //   A = < 1/(lam + 2 mu) >   = (1/3) < 1/lam >
  //   B/A = 1/< 1/lam > = harmonic(lam1, lam2)
  //
  // and the face rule substitutes precisely that harmonic value for the lam
  // cross term (with the measured f2 = 0.5, the interface face carries
  // harmonic(lam1, lam2) itself), so the free-entry sampling coincides with
  // the closed form on this entry IDENTICALLY -- measured 9.16e-16, i.e.
  // exact. The fixture cannot referee the sampling here, so asserting a
  // deviation would assert a falsehood. LEG 2c generalizes the condition
  // (equal Poisson ratio across the phases -- the nu = 0.25 case is one
  // instance) and LEG 2d is the pair that breaks it; the derivation is at
  // the coupling-fixture helper's doc above. The design note's "the
  // coupling loads fail" row is closed by the union of the legs: two of the
  // three fail here (LEG 2b), this one is provably blind; the mixed-nu
  // fixture makes all three fail (LEG 2d).
  failures += gold::check("teeth.C1122_blind_exact",
                          sweep.stiffness.at(m5ref::kCompXX, m5ref::kCompYY),
                          ref.at(m5ref::kCompXX, m5ref::kCompYY), kExactTol);

  // LEG 2b -- the two DETECTING coupling entries DEVIATE. The closed form's
  // `B^2/A - Cc + <...>` combinations carry the per-layer products the
  // harmonic substitution of the cross terms cannot reproduce, and the
  // deviation is O(1/N) at the interface bonds; each must exceed the
  // detectability floor.
  const int coupling_ij[2] = {m5ref::kCompYY, m5ref::kCompZZ};
  const int coupling_kl[2] = {m5ref::kCompYY, m5ref::kCompYY};
  double worst_dev = 0.0;
  for (int e = 0; e < 2; ++e) {
    const double measured = sweep.stiffness.at(coupling_ij[e], coupling_kl[e]);
    const double expected = ref.at(coupling_ij[e], coupling_kl[e]);
    const double dev = std::abs(measured - expected) / std::abs(expected);
    char name[64];
    std::snprintf(name, sizeof(name), "teeth.C%d%d", coupling_ij[e] + 1,
                  coupling_kl[e] + 1);
    std::printf("  TEETH %-12s computed=%-19.12g reference=%-19.12g "
                "rel_dev=%-9.2e\n",
                name, measured, expected, dev);
    failures += check(dev > kTeethDeviationFloor,
                      (std::string(name) +
                       ": the coupling entry must deviate from the closed form "
                       "by more than the detectability floor")
                          .c_str());
    worst_dev = std::max(worst_dev, dev);
  }

  // LEG 2c -- the off-nu pair (`kOffNuPhases`, nu = 0.3): the `C*_1122`
  // blindness is NOT a nu = 0.25 accident. The general condition (the
  // helper's doc: the teeth deviation on this entry vanishes iff the two
  // phases share a Poisson ratio) holds here too -- the pair is an exact
  // 10x scaling -- so the entry is asserted EXACT again (measured 4.88e-16)
  // while C2222/C3322 still deviate, re-measured because their O(1/N) scale
  // is a different functional from the nu = 0.25 legs'.
  failures += run_teeth_coupling_fixture(
      grid, "teeth_offnu", kOffNuLambda1, kOffNuMu1, kOffNuLambda2, kOffNuMu2,
      kOffNuTeethLambda0, kOffNuTeethMu0, true, &worst_dev);

  // LEG 2d -- the mixed-nu pair (nu = 0.25 vs 0.3): the FULL coupling bite.
  // All three coupling entries must now deviate, `C*_1122` included -- the
  // entry the design note 3(b) rejection argument is about.
  failures += run_teeth_coupling_fixture(
      grid, "teeth_mixednu", kLam1, kMu1, kOffNuLambda2, kOffNuMu2,
      kMixedNuLambda0, kMixedNuMu0, false, &worst_dev);

  std::printf("   SUMMARY teeth: worst coupling deviation=%.3e across all "
              "legs (floor %.1e); C1122 blind on the equal-nu pairs "
              "(2a/2c), teeth-bearing on the mixed-nu pair (2d)\n",
              worst_dev, kTeethDeviationFloor);
  gold::record("teeth.worst_deviation", worst_dev);

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m5.laminate_teeth: %d check(s) failed\n",
                 failures);
    return 1;
  }
  std::printf("PASS: m5.laminate_teeth (the free-entry face sampling passes "
              "the scalars; fails C2222/C3322 on every fixture and C1122 on "
              "the mixed-nu fixture; C1122 is provably blind on the equal-nu "
              "pairs)\n");
  return 0;
}

/**
 * \brief Mode `antiplane`: the tensor anti-plane block, the M4 scalar path
 *        on the same field, and the (1/2) bookkeeping between them.
 *
 * GREEN SINCE THE MONITOR FIX THIS GATE FORCED. As first shipped the mode
 * was RED by design: the 2D monitor's row range omitted the anti-plane
 * equilibrium row, so the E13 solve stopped at iteration 1 and the tensor
 * anchor check failed (rel 2.02) -- the failure output named the defect
 * with its numbers, and the anchors below stayed at their TRUE values
 * through the red period as the regression cover. The library now checks
 * all three force rows and the mode passes; the red-period story is in the
 * file header. Do not relax the anchors: they are the fix's cover.
 *
 * \return 0 on success, non-zero if any check failed.
 */
static int run_antiplane() {
  int failures = 0;
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);

  alouette::Field<double> lambda("lambda_anti", kNx, kNy);
  alouette::Field<double> mu("mu_anti", kNx, kNy);
  const m5ref::VoxelFractions frac = m5ref::fill_layers_x1(
      lambda, mu, kAntiLambda1, kAntiMu1, kAntiLambda2, kAntiMu2,
      kTwoLayerSplit);

  // The analytic anchors, recomputed from the fixture array (same
  // bookkeeping as the thing measured): the anti-plane SERIES along x1 is
  // `2 mu_series`, the TRANSVERSE shear is `2 <mu>`.
  const double mu_series = harmonic_mean(mu);
  const double mu_bar = arithmetic_mean(mu);
  const double anchor_1313 = 2.0 * mu_series;
  const double anchor_2323 = 2.0 * mu_bar;

  std::printf("\n-- antiplane: two-layer laminate, mu pair (%g, %g), "
              "contrast %g, f2=%.17g\n",
              kAntiMu1, kAntiMu2, kAntiMu2 / kAntiMu1, frac.f2);
  std::printf("   anchors from the voxel array: 2*mu_series=%.17g "
              "2*<mu>=%.17g\n",
              anchor_1313, anchor_2323);

  // The closed form's own entries must reproduce the anchors (the fixture is
  // an x1-laminate, so its 1313/2323 entries are lambda-independent and the
  // lambda column above is a placeholder).
  const m5ref::Stiffness6 ref = m5ref::laminate_stiffness_x1(
      kAntiLambda1, kAntiMu1, kAntiLambda2, kAntiMu2, frac.f2);
  failures += gold::check("antiplane.ref_C1313",
                          ref.at(m5ref::kCompXZ, m5ref::kCompXZ), anchor_1313,
                          kExactTol);
  failures += gold::check("antiplane.ref_C2323",
                          ref.at(m5ref::kCompYZ, m5ref::kCompYZ), anchor_2323,
                          kExactTol);

  AntiplaneLaw law(mu);
  alouette::homogenization::mechanics::MechanicsCell cell(
      grid, alouette::Runtime::mpi_comm(), law,
      alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1, kAntiLambda0,
      kAntiMu0, true);
  const m5ref::LoadControls controls{kMaxIter, kEtaTol};

  // The tensor path: the E13 and E23 unit loads, each from a noisy start.
  const m5ref::LoadEvidence ev13 =
      m5ref::run_one_load(cell, m5ref::kCompXZ, controls);
  const m5ref::LoadEvidence ev23 =
      m5ref::run_one_load(cell, m5ref::kCompYZ, controls);
  std::printf("   tensor E13: iterations=%-5d eta=%.3e converged=%s\n",
              ev13.iterations, ev13.eta, ev13.converged ? "yes" : "no");
  std::printf("   tensor E23: iterations=%-5d eta=%.3e converged=%s\n",
              ev23.iterations, ev23.eta, ev23.converged ? "yes" : "no");
  failures += check(ev13.converged, "antiplane: the E13 load must converge");
  failures += check(ev23.converged, "antiplane: the E23 load must converge");

  const double tensor_1313 = ev13.mean_stress[m5ref::kCompXZ];
  const double tensor_2323 = ev23.mean_stress[m5ref::kCompYZ];
  failures += gold::check("antiplane.C1313_tensor", tensor_1313, anchor_1313,
                          kExactTol);
  failures += gold::check("antiplane.C2323_tensor", tensor_2323, anchor_2323,
                          kExactTol);
  // The anti-plane block decouples: the off-block means must vanish. At the
  // fixed point these residues are solve-level roundoff (~1e-18 measured
  // with the library's three-row monitor; the pre-fix premature-stop state
  // measured ~1e-16..1e-17, and a forced-iteration probe ~7e-34).
  failures += gold::check_abs("antiplane.C2313_tensor",
                              ev13.mean_stress[m5ref::kCompYZ], 0.0,
                              kAntiplaneZeroFloor);
  failures += gold::check_abs("antiplane.C1323_tensor",
                              ev23.mean_stress[m5ref::kCompXZ], 0.0,
                              kAntiplaneZeroFloor);

  // The M4 cross-check: the SAME mu field as M4's conductivity, e_1 (series)
  // and e_2 (parallel) unit loads, each from M4's own noisy perturber.
  alouette::homogenization::thermal::ThermalCell m4(grid, alouette::Runtime::mpi_comm(), mu);
  m4.set_applied_gradient({1.0, 0.0, 0.0});
  perturb_thermal_iterate(m4);
  const bool m4_conv1 = m4.solve(kMaxIter, kEtaTol);
  const double m4_11 = m4.effective(0, 0);
  std::printf("   m4 E1: iterations=%-5d eta=%.3e converged=%s\n",
              m4.iterations(), m4.residual(), m4_conv1 ? "yes" : "no");
  m4.set_applied_gradient({0.0, 1.0, 0.0});
  perturb_thermal_iterate(m4);
  const bool m4_conv2 = m4.solve(kMaxIter, kEtaTol);
  const double m4_22 = m4.effective(1, 1);
  std::printf("   m4 E2: iterations=%-5d eta=%.3e converged=%s\n",
              m4.iterations(), m4.residual(), m4_conv2 ? "yes" : "no");
  failures += check(m4_conv1 && m4_conv2,
                    "antiplane: both M4 solves must converge");

  // The three-way statement: the tensor values hit the anchors, the M4
  // scalars hit the same anchors, hence tensor/2 == the M4 value.
  failures += gold::check("antiplane.m4_lambda11", m4_11, mu_series,
                          kExactTol);
  failures += gold::check("antiplane.m4_lambda22", m4_22, mu_bar, kExactTol);
  failures += gold::check("antiplane.tensor_half_1313", 0.5 * tensor_1313,
                          m4_11, kExactTol);
  failures += gold::check("antiplane.tensor_half_2323", 0.5 * tensor_2323,
                          m4_22, kExactTol);

  std::printf("   three-way: tensor C1313=%.17g (anchor %.17g), tensor "
              "C2323=%.17g (anchor %.17g)\n",
              tensor_1313, anchor_1313, tensor_2323, anchor_2323);
  std::printf("   three-way: m4 lambda11=%.17g (anchor %.17g), m4 "
              "lambda22=%.17g (anchor %.17g)\n",
              m4_11, mu_series, m4_22, mu_bar);
  std::printf("   three-way: tensor/2 C1313=%.17g C2323=%.17g -- two codes, "
              "one number\n",
              0.5 * tensor_1313, 0.5 * tensor_2323);
  std::printf("   (1/2) bookkeeping: the strain symmetrization's 1/2 "
              "cancels the 2 of g = 2 eps_i3 (design note 3(a)); ASSERTED, "
              "never \"corrected\".\n");

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m5.antiplane_reduction: %d check(s) failed\n",
                 failures);
    return 1;
  }
  std::printf("PASS: m5.antiplane_reduction (the tensor anti-plane block, "
              "the M4 scalar path, one number)\n");
  return 0;
}

/**
 * \brief Mode `monitor`: the five-load sweep on the nu != 0.25 disk, with
 *        every eta_final below the pinned floor.
 * \return 0 on success, non-zero if any check failed.
 */
static int run_monitor() {
  int failures = 0;
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  const double radius = static_cast<double>(kNx) *
                        std::sqrt(kDiskAreaFraction / kPi);
  const double centre = 0.5 * static_cast<double>(kNx);

  alouette::Field<double> lambda("lambda_monitor", kNx, kNy);
  alouette::Field<double> mu("mu_monitor", kNx, kNy);
  const m5ref::VoxelFractions frac =
      m5ref::fill_disk(lambda, mu, kOffNuLambda1, kOffNuMu1, kOffNuLambda2,
                       kOffNuMu2, centre, centre, radius);

  std::printf("\n-- monitor: disk radius %.6g at (%.1f, %.1f), phases "
              "(%g, %g)/(%g, %g), nu=0.3, f2=%.17g\n",
              radius, centre, centre, kOffNuLambda1, kOffNuMu1, kOffNuLambda2,
              kOffNuMu2, frac.f2);

  alouette::homogenization::mechanics::MechanicsCell cell(grid, alouette::Runtime::mpi_comm(),
                                          lambda, mu);
  std::printf("   derived reference C0: lambda0=%.17g mu0=%.17g\n",
              cell.lambda0(), cell.mu0());
  failures += gold::check_abs("monitor.lambda0", cell.lambda0(),
                              kMonitorLambda0, kZeroFloor);
  failures += gold::check_abs("monitor.mu0", cell.mu0(), kMonitorMu0,
                              kZeroFloor);
  // The blinding condition: at lambda0 == mu0 the eq. (24) transposition is
  // invisible, so the fixture MUST have lambda0 != mu0.
  failures += check(cell.lambda0() != cell.mu0(),
                    "monitor: the fixture must have lambda0 != mu0, or the "
                    "gate is blind to the eq. (24) transposition class");

  const m5ref::LoadControls controls{kMaxIter, kEtaTol};
  const m5ref::SweepResult sweep = m5ref::sweep_stiffness(cell, controls);

  double worst_eta = 0.0;
  for (const m5ref::LoadEvidence& ev : sweep.loads) {
    std::printf("   load %-2s iterations=%-5d eta_final=%.3e converged=%s\n",
                kComponentNames[ev.component], ev.iterations, ev.eta,
                ev.converged ? "yes" : "no");
    char name[64];
    std::snprintf(name, sizeof(name), "monitor.eta_%s",
                  kComponentNames[ev.component]);
    failures += check(ev.converged,
                      (std::string("monitor: the ") +
                       kComponentNames[ev.component] +
                       " load must converge within the budget")
                          .c_str());
    // eta IS the discrete-equilibrium residual: the quantity every
    // operator-assembly error class violates at a measurable scale.
    failures += gold::check_le(name, ev.eta, kMonitorEtaFloor);
    worst_eta = std::max(worst_eta, ev.eta);
  }
  std::printf("   SUMMARY monitor: worst eta_final=%.3e (floor %.1e)\n",
              worst_eta, kMonitorEtaFloor);
  gold::record("monitor.worst_eta", worst_eta);

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m5.monitor_equilibrium: %d check(s) failed\n",
                 failures);
    return 1;
  }
  std::printf("PASS: m5.monitor_equilibrium (the discrete-equilibrium "
              "residual on the nu != 0.25 disk)\n");
  return 0;
}

/**
 * \brief Test entry point: dispatch on `argv[1]`.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init; `argv[1]` selects the
 *             mode: `exact`, `teeth`, `antiplane` or `monitor`.
 * \return 0 on success, 1 on a failed check, 2 on an unknown mode.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const std::string mode = argc > 1 ? argv[1] : "";
  int rc = 2;
  if (mode == "exact") {
    rc = run_exact();
  } else if (mode == "teeth") {
    rc = run_teeth();
  } else if (mode == "antiplane") {
    rc = run_antiplane();
  } else if (mode == "monitor") {
    rc = run_monitor();
  } else {
    std::fprintf(stderr,
                 "usage: %s [exact|teeth|antiplane|monitor]\n", argv[0]);
  }
  alouette::Runtime::finalize();
  return rc;
}
