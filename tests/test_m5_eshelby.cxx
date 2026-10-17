// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m5_eshelby.cxx
 * \brief The M5 Eshelby family: `m5.eshelby` (the dilute-inclusion analytic
 *        reference, dimension-dispatched: the 2D cylinder at two resolutions
 *        plus the 3D sphere) and `m5.checkerboard` (the inclusion-INTERIOR
 *        uniformity index of the two operator kinds on the disk at
 *        `f2 ~ 20 %`; the v1 band index's pre-registration is recorded and
 *        REFUTED below, and the v2 is the ruling that replaced it).
 * \author Tommaso Barani
 *
 * ONE binary, TWO modes, selected by `argv[1]` -- the two ctest entries wired
 * in `tests/CMakeLists.txt` (`test_m5_eshelby dilute` / `test_m5_eshelby
 * checkerboard`, both TIMEOUT 600). Both modes run 2D first (the milestone
 * rule) and print computed AND reference on every gated number.
 *
 * MODE `dilute`. The only analytic finite-contrast reference available here:
 * the dilute-inclusion formula
 * \verbatim
 *   C*_dilute = C_m + phi (C_i - C_m) : A,
 *   A = [ I + S : C_m^{-1} : (C_i - C_m) ]^{-1},                       (1)
 * \endverbatim
 * built IN THE TEST from the textbook Eshelby tensor `S(nu_m)`, dimension
 * dispatched (docs/DESIGN_M5_ELASTICITY.md section 3e) -- a sphere reference
 * on a cylinder fixture is the dimension trap in other clothes. The gate
 * FIRST runs and PRINTS the two reference-math self-checks
 * (`m5ref::check_eshelby_reference_math`, `m5ref::check_hs_reference_math`):
 * if the reference itself is broken, the gate must say so instead of
 * comparing against it. The phase pair is `kWillotPhases` (contrast 10,
 * `lambda == mu`, the paper's `nu = 0.25` convention), the inclusion raster
 * is `fill_disk` / `fill_sphere` at `phi <= 2 %`, and the reference takes the
 * MEASURED fraction, never the nominal (the m4 discipline). Every solve
 * starts from the m5ref noisy iterate, so a solve must FIND the answer.
 * Both resolutions' fields are compared against the formula at their OWN
 * measured `f2`, and the printed pair also reports the observed order of the
 * periodic finite-size bias (section 3e: measured, not assumed at an order).
 *
 * MODE `checkerboard`. The local-field index of the two operator kinds on the
 * DISK at `f2 ~ 20 %`, in TWO acts: the v1 pre-registration, REFUTED by its
 * first measurement, and the v2 the ruling produced. Both stay recorded here
 * (the M4 pixel-unit-monitor precedent): a refuted pre-registration with its
 * evidence is a result.
 *
 * THE V1, RECORDED AND REFUTED (do not resurrect it without reading this).
 * The index was
 * \verbatim
 *   X_c = || eps_c - S(eps_c) ||_2 / || eps_c ||_2
 * \endverbatim
 * on the INTERFACE BAND (`S` the four in-plane axis neighbours' mean), on the
 * chi = 10 disk at `f2 ~ 2 %`, with the ratio criterion `X_continuum /
 * X_hex1 >= 3`. Measured: 0.984531 (xx), 0.984531 (yy), 0.929289 (xy),
 * 0.912597 (xz, yz) -- INVERTED, not thin. The refutation is an
 * INDEX-VALIDITY finding, not a thin-ratio one (design note section 3(i)):
 * the v1 index measured the PHYSICAL jump -- `X ~ jump / (2 ||eps||) ~
 * 0.43-0.45` for BOTH schemes (the measured 0.4475 reproduced by the oracle's
 * model to 6 %), so the scheme difference was a few-percent perturbation
 * under an O(1) physical floor. Willot 2015 section 5.1, re-fetched: its
 * oscillations are documented at `chi = 10^3` at a singular square CORNER
 * (not the chi = 10 disk), and they SURVIVE local averaging -- the v1's `S`
 * operator is precisely that averaging. The direction: the Continuum kind's
 * spectral-collocation fixed point IS the smoother object (the implemented
 * Nyquist convention `G = (C0)^{-1}` is Willot's own measured-smoother
 * choice, his eq. 14 vs 15), and its band 2h deficit is its ERROR -- under
 * the kind-independent HEX1-symbol monitor it settles with an eta floor of
 * 1.581688e-1 at chi = 10 on this fixture (the v1 note's 4.6e-2 was the
 * `f2 ~ 2 %` raster), a discrete-equilibrium violation the continuum's own
 * bookkeeping cannot see. The lesson: the reference must share the
 * bookkeeping of the thing measured; the v1 reference (a 2h-smoothed field)
 * shared its bookkeeping with the jump, so the index rewarded the
 * continuum's diffused wrongness.
 *
 * THE V2 (the ruling; every number below is measured by this gate). The
 * index
 * \verbatim
 *   X_c = || eps_c - <eps_c>_mask ||_2 / ||E||
 * \endverbatim
 * on the inclusion-INTERIOR mask -- the inclusion voxels whose Chebyshev-2
 * ball lies fully inside the phase (`kCheckerMaskMargin`: every strain
 * stencil plus one bond of margin) -- under the paper's own eq. (42) PURE
 * IN-PLANE SHEAR (`eps_12 = 1`), measuring the channels xx, yy, xy. WHAT IT
 * MEASURES: the deviation of the interior from EXACT UNIFORMITY. For a
 * circular inhomogeneity the exact interior strain `eps_int = A:E` is
 * uniform at ANY contrast (the classical circular-inhomogeneity result); the
 * physical jump lives only at the interface, and the mask excludes every
 * voxel whose stencil can see it -- so the index has ZERO physical content
 * BY CONSTRUCTION and every measured bit is numerical (the paper's own
 * inside-the-inclusion observation, sections 5.1/5.2, made quantitative).
 * Under the shear load the exact interior is `eps_xy` uniform and
 * `eps_xx = eps_yy = 0`; the index subtracts each channel's own mask mean,
 * so the uniform part is removed whatever the discrete problem makes of it,
 * and the fluctuation is all that remains. `||E|| = 1` (the unit load's
 * magnitude): for the zero-interior channels the pre-registration's
 * `||E_c||` would divide by zero, and the load amplitude is the only
 * normalisation that keeps them defined -- recorded, not silently
 * substituted.
 *
 * The fixture is the DISK at `f2 ~ 20 %` (r ~ 16.1 voxels, a 580-voxel
 * mask): the dilute-`phi` requirement belongs to `m5.eshelby`, not here (the
 * two gates' fixtures are deliberately decoupled), and the v1 raster -- 80
 * inclusion voxels at `f2 ~ 2 %` -- cannot carry an interior statistic. NOT
 * the square: its corner's singular field is the physical contamination the
 * v1 died of.
 *
 * The contrast is scanned {10, 30, 100, 300, 1000} (`kCheckerContrasts`)
 * with the STAGNATION CONTRACT applied to BOTH kinds -- a 100-iteration
 * continuation must move the field by <= `kStagnationBound` -- and the
 * criterion is pinned at the HIGHEST stagnating contrast. Measured: all five
 * stagnate, so the pin is `chi = 1000`. THE CONTRACT'S BOUND IS A PIN, NOT A
 * PRE-REGISTRATION: the pre-registered 1e-15 sits inside the roundoff floor
 * of a max over 6 x 4096 values (a few ULPs; the measured settled deltas
 * span 2.0e-15..3.810e-13, the largest the Continuum's at the pinned
 * contrast, still descending when its chunk crossed the bound), and is
 * pinned at 1e-12 -- the v1 stagnation pin -- with the measured worst
 * margins printed by every verdict. One measured fact the contract exposes:
 * the house tolerance stop (eta = 1e-10) bounds the RESIDUAL, not the
 * iterate's MOVEMENT -- HEX1 needs +200..+300 iterations past the stop
 * before its 100-chunk movement is under the bound (its first continuation
 * chunk moves by ~2.8e-10..5.6e-10). That is what "both solves STAGNATE"
 * means here.
 *
 * The Continuum's stopping criterion is STAGNATION, never the discrete eta:
 * under the kind-independent monitor (always the HEX1 backward symbols) its
 * settled eta is a FLOOR, recorded as a gate output per scan point --
 * 1.581688e-1 (chi = 10), 2.726899e-1 (30), 5.233133e-1 (100),
 * 9.282187e-1 (300), 1.565897 (1000). It is the DISCRETE-EQUILIBRIUM
 * VIOLATION of the continuum fixed point, the free datum the negative
 * control cannot provide.
 *
 * THE PINNED CRITERION (kept at the pre-registration because it is MET):
 * `X_continuum / X_hex1 >= 3` per criterion component at the pinned
 * contrast, measured 9.4069 (xx), 9.4069 (yy), 9.4975 (xy) -- the oracle's
 * pre-registered expectation (R ~ 3-10 at chi = 100..10^3) reproduced, with
 * 3.1x headroom; the ratio rises with the contrast (1.1041/1.2302 at 10,
 * 1.6455/1.7200 at 30, 3.0091/3.0555 at 100, 5.3357/5.4857 at 300), which
 * is why the pin goes to the TOP stagnating contrast. HEX1's own index is
 * bounded at `kHex1InteriorBound = 1e-2` (measured worst 2.941579e-3 at the
 * pin, 3.4x headroom) -- the ratio's sanity floor, so an exploding HEX1 side
 * cannot pass it trivially. The three UNLOADED channels (zz, xz, yz: `eps =
 * 0` exactly in the shear problem's interior) are excluded by an executable
 * check against `kExcludedChannelFloor = 1e-12` (measured worst 8.366e-14,
 * the Continuum's xz at the pin), never by silence.
 *
 * The pinned-contrast evidence (all printed by the gate): HEX1 solves to the
 * house tolerance in 800 iterations (eta = 9.502e-11) and stagnates +300
 * later (delta 2.661e-13); the Continuum settles in 4900 iterations (delta
 * 3.810e-13). The scan's caps are pinned from that measurement (Continuum
 * `kContinuumCap = 8000`, HEX1 solve `kMaxIter`, settle `kHex1SettleCap =
 * 600`). The anti-plane loads are NOT run -- the note's row pins the load
 * set to the single eq. (42) shear, and the criterion's channels are its
 * xx/yy/xy -- recorded here rather than silently dropped.
 *
 * THE PINS (the M4 section 8 discipline: pre-register, then record where the
 * first measured run landed; every constant below carries its measured value
 * at its site).
 *
 * - `m5.eshelby` 2D, structural entries: worst RELATIVE miss 1.798387e-3
 *   (N = 64, the xz shear entry) and 1.125916e-3 (N = 128, the same entry)
 *   -- the observed order is p = 0.676, printed by the gate. The tolerance
 *   is `kDiluteRelTol2d = 3e-3` (1.67x the coarse-resolution worst).
 * - `m5.eshelby` 2D, structural zeros: worst ABSOLUTE residue 6.921913e-4
 *   (N = 64) and 3.623977e-4 (N = 128) against a reference matrix of order
 *   1.23; the floor is `kDiluteZeroTol2d = 1.5e-3` (2.2x the worst).
 * - `m5.eshelby` 3D: worst relative 2.387365e-3 and worst zero 7.514997e-4
 *   (N = 32); `kDiluteRelTol3d = 4e-3` (1.68x) and
 *   `kDiluteZeroTol3d = 1.5e-3` (2.0x).
 * - `m5.checkerboard` (the v2): the pinned contrast chi = 1000 (all five scan
 *   points stagnate); X_hex1 = 2.792211e-3 (xx, yy) / 2.941579e-3 (xy),
 *   pinned at `kHex1InteriorBound = 1e-2` (3.4x); ratios 9.4069 / 9.4069 /
 *   9.4975 against the pre-registered `kPreRegisteredRatio = 3` (3.1x
 *   headroom); the stagnation bound `kStagnationBound = 1e-12` -- a PIN, the
 *   pre-registered 1e-15 sits inside the roundoff floor -- against the
 *   measured worst settled delta 3.810e-13 (Continuum) and 2.661e-13 (HEX1);
 *   the Continuum's eta floor at the pin recorded 1.565897 (the
 *   discrete-equilibrium violation, 1.581688e-1 at chi = 10); the
 *   excluded-channel floor `kExcludedChannelFloor = 1e-12` against the
 *   measured worst 8.366e-14.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "eshelby_dilute.h"
#include "gold.h"
#include "hs_bounds.h"
#include "m5_fixtures.h"

namespace {

// ---------------------------------------------------------------------------
// Shared solve constants (the m4/laminate values; tolerances are h = 1
// numbers, the M5 D6 bookkeeping)
// ---------------------------------------------------------------------------

/// Convergence tolerance on the monitor eta (pre-registered, the m4 value).
constexpr double kEtaTol = 1e-10;
/// Outer-iteration budget per solve (pre-registered, the m4 value).
constexpr int kMaxIter = 2000;
/// The nominal inclusion area fraction (pre-registered `phi <= 2 %`); the
/// raster radius derives from it and every reference uses the MEASURED
/// fraction instead (design note section 3e).
constexpr double kPhiTarget = 0.02;
/// `2 pi / 2`; a named constant because strict `-std=c++20` has no `M_PI`
/// (the m5ref convention, reused verbatim).
constexpr double kPi = 0.5 * m5ref::kTwoPi;

// ---------------------------------------------------------------------------
// The dilute-mode pins (first measured run of this gate; see the file header)
// ---------------------------------------------------------------------------

/// The 2D resolutions: the coarse one drives the pin, the pair prints the
/// observed order of the periodic finite-size bias (section 3e).
constexpr int kN2dCoarse = 64;
/// The fine 2D resolution (see above).
constexpr int kN2dFine = 128;
/// The 3D resolution: 32^3 keeps the 2 % sphere at 672 voxels while the
/// six-load sweep stays cheap (the design note's 64^3 sizing is for the
/// sphere gates that need a converged high-contrast solve; the dilute 3D
/// solve converges in ~50 iterations at every load).
constexpr int kN3d = 32;

/// Relative GOLD margin on the structural entries of the 2D dilute
/// reference. Measured worst: 1.798387e-3 (N = 64, the xz shear entry) and
/// 1.125916e-3 (N = 128, the same entry) -- 1.67x headroom at the coarse
/// resolution. The reference is the dilute ESTIMATE, so the budget is the
/// FINITE-SIZE bias at `f2 ~ 2 %`, not a solve error (the solve lands at
/// `eta ~ 1e-10` in ~50 iterations at every load).
constexpr double kDiluteRelTol2d = 3.0e-3;
/// Absolute floor for the 2D structural zeros (a pure relative bound on a
/// residue near zero is ill-posed, the `m4.rank_invariance` precedent).
/// Measured worst 6.921913e-4 (N = 64) and 3.623977e-4 (N = 128) against a
/// reference matrix of order 1.23; pinned at 1.5e-3, 2.2x the worst.
constexpr double kDiluteZeroTol2d = 1.5e-3;

/// Relative GOLD margin on the structural entries of the 3D dilute
/// reference. Measured worst 2.387365e-3 (N = 32, the xx/yy diagonal
/// entries), 1.68x headroom.
constexpr double kDiluteRelTol3d = 4.0e-3;
/// Absolute floor for the 3D structural zeros: measured worst 7.514997e-4;
/// pinned at 1.5e-3, 2.0x the worst.
constexpr double kDiluteZeroTol3d = 1.5e-3;

// ---------------------------------------------------------------------------
// The checkerboard-mode constants (the v2 pins; see the file header)
// ---------------------------------------------------------------------------

/// The fixture resolution (the design note's `m5.checkerboard` fixture: the
/// disk 64 x 64).
constexpr int kNCheck = 64;
/// The v2 fixture's nominal inclusion fraction. DECOUPLED from the dilute
/// gate's `kPhiTarget = 2 %` on purpose: the v2 needs an interior mask with a
/// statistic (measured 580 voxels at the 16.1-voxel radius), and the
/// dilute-phi requirement belongs to `m5.eshelby` alone.
constexpr double kCheckerPhi = 0.20;
/// The mask's Chebyshev margin: an inclusion voxel is masked iff every
/// in-plane voxel within `|u - v|_inf <= kCheckerMaskMargin` is inclusion
/// phase -- every strain stencil plus one bond of margin.
constexpr int kCheckerMaskMargin = 2;
/// The scan's contrasts: the criterion is pinned at the highest at which BOTH
/// kinds stagnate. Measured: all five stagnate, so the pin is the last one.
constexpr std::array<double, 5> kCheckerContrasts = {10.0, 30.0, 100.0,
                                                     300.0, 1000.0};
/// The stagnation chunk: the contract's continuation length (100 iterations).
constexpr int kStagnationChunk = 100;
/// The stagnation bound: a `kStagnationChunk`-iteration continuation may move
/// the field by at most this. PRE-REGISTERED at 1e-15; PINNED at 1e-12 -- the
/// v1 pin -- because 1e-15 sits inside the roundoff floor of a max over
/// 6 x 4096 values. Measured settled worst: 3.810e-13 (Continuum) and
/// 2.661e-13 (HEX1), both at the pinned contrast.
constexpr double kStagnationBound = 1e-12;
/// The Continuum's settle cap. Measured settling to `kStagnationBound`:
/// 200 / 300 / 800 / 2000 / 4900 iterations (chi = 10 / 30 / 100 / 300 /
/// 1000), so the cap is 1.6x the worst.
constexpr int kContinuumCap = 8000;
/// HEX1's settle cap after the house tolerance stop. Measured: +200 / +200 /
/// +300 / +300 / +300 iterations, so the cap is 2x the worst. The stop itself
/// bounds the RESIDUAL (eta), not the iterate's movement -- the first
/// continuation chunk moves by ~2.8e-10..5.6e-10 -- so the settle is what
/// makes the v2's "both solves STAGNATE" contract true.
constexpr int kHex1SettleCap = 600;
/// The pre-registered ratio: `X_continuum / X_hex1 >= 3` per criterion
/// component (design note section 6). KEPT at its pre-registered value -- v2
/// is the ruling that makes it MET (measured 9.4069 / 9.4069 / 9.4975 at the
/// pinned contrast, 3.1x headroom); a ratio pinned to the measured value
/// would gate nothing.
constexpr double kPreRegisteredRatio = 3.0;
/// HEX1's own absolute interior bound at the pinned contrast (the ratio's
/// sanity floor, so an exploding HEX1 side cannot pass it trivially).
/// Measured worst 2.941579e-3 (xy; xx/yy 2.792211e-3), pinned at 1e-2 (3.4x
/// headroom).
constexpr double kHex1InteriorBound = 1.0e-2;
/// The floor for the three UNLOADED channels (zz, xz, yz), whose exact
/// interior is zero under the shear load: their mask L2 deviation must stay
/// at roundoff. Measured worst 8.366e-14 (the Continuum's xz at the pinned
/// contrast), pinned at 1e-12 (12x headroom). The v1's zz 0/0 exclusion,
/// generalised and kept executable.
constexpr double kExcludedChannelFloor = 1e-12;

/// The component names, TFEL order (for the printed lines and the gold
/// labels).
constexpr const char* kComponentNames[alouette::homogenization::mechanics::kStrainComponents] =
    {"xx", "yy", "zz", "xy", "xz", "yz"};

/// The three criterion components: the shear load's in-plane channels. xx and
/// yy are the channels whose exact interior is identically zero (any interior
/// content is the artifact itself); xy is the driven channel (its exact
/// interior is the uniform `A:E`).
constexpr std::array<int, 3> kCriterionComponents = {0, 1, 3};
/// The three UNLOADED channels excluded from the criterion: exact interior
/// zero under the shear load, proved at `kExcludedChannelFloor`.
constexpr std::array<int, 3> kExcludedChannels = {2, 4, 5};

}  // namespace

/**
 * \brief A single boolean gate: print on failure, count it in the caller.
 *
 * Every numeric check goes through gold::check / gold::check_abs /
 * gold::check_le (computed AND reference printed); this helper carries only
 * the conditions that have no reference value, e.g. "the solve converged" or
 * "the two solves started from the same iterate".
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
 * \brief The interface-band mask of a two-phase voxel fixture.
 *
 * A voxel is ON the band iff at least one of its four in-plane (periodic)
 * axis neighbours carries the OTHER phase's value. The fixture writes exactly
 * the two phase values into `lambda`, so a value comparison IS the phase
 * comparison (no tolerance, no epsilon: a third value cannot occur by
 * construction of `fill_disk`). The v2 mode uses this as the DISJOINTNESS
 * partner of its interior mask (`build_mask`): the mask must not touch the
 * band, and the gate asserts it executably.
 *
 * \param lambda The per-voxel first Lame coefficient (this rank's slab).
 * \param nx     The slab extent along x.
 * \param ny     The slab extent along y.
 * \param band   OUT: `nx * ny` flags, 1 for a band voxel (resized).
 * \return The number of band voxels.
 */
static long long build_band(const alouette::Field<double>& lambda, int nx,
                            int ny, std::vector<char>& band) {
  band.assign(static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny), 0);
  long long count = 0;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double v = lambda.host(i, j, 0);
      const bool on_band =
          v != lambda.host((i + 1) % nx, j, 0) ||
          v != lambda.host((i - 1 + nx) % nx, j, 0) ||
          v != lambda.host(i, (j + 1) % ny, 0) ||
          v != lambda.host(i, (j - 1 + ny) % ny, 0);
      if (on_band) {
        band[static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
             static_cast<std::size_t>(i)] = 1;
        ++count;
      }
    }
  }
  return count;
}

/**
 * \brief The v2 interior mask: the inclusion voxels whose Chebyshev-`margin`
 *        ball lies fully inside the inclusion phase.
 *
 * The phase test is a value comparison against the inclusion value the raster
 * wrote (exact equality -- `fill_disk` writes exactly two values); the ball's
 * offsets are periodic, so the test is total rather than silently truncated
 * at the boundary (this fixture's inclusion does not touch it).
 *
 * \param lambda    The per-voxel first Lame coefficient (this rank's slab).
 * \param nx        The slab extent along x.
 * \param ny        The slab extent along y.
 * \param inclusion The phase value of the inclusion (the raster wrote it).
 * \param margin    The Chebyshev radius of the ball (`kCheckerMaskMargin`).
 * \param mask      OUT: `nx * ny` flags, 1 for a masked voxel (resized).
 * \return The number of masked voxels.
 */
static long long build_mask(const alouette::Field<double>& lambda, int nx,
                            int ny, double inclusion, int margin,
                            std::vector<char>& mask) {
  mask.assign(static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny), 0);
  long long count = 0;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      if (lambda.host(i, j, 0) != inclusion) {
        continue;
      }
      bool inside = true;
      for (int dj = -margin; dj <= margin && inside; ++dj) {
        for (int di = -margin; di <= margin && inside; ++di) {
          if (lambda.host((i + di + nx) % nx, (j + dj + ny) % ny, 0) !=
              inclusion) {
            inside = false;
          }
        }
      }
      if (inside) {
        mask[static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
             static_cast<std::size_t>(i)] = 1;
        ++count;
      }
    }
  }
  return count;
}

/**
 * \brief The mask-restricted mean and uniformity deviation, per component.
 *
 * `mean[c] = <eps_c>_mask` and `l2_dev[c] = || eps_c - mean[c] ||_2` over the
 * mask -- equation (3)'s numerator. It is deliberately NOT normalised here:
 * the denominator is the applied load's magnitude (`||E|| = 1` for the unit
 * loads), and the caller states that rather than dividing silently (the
 * pre-registration's `||E_c||` would divide by zero on the zero-interior
 * channels).
 */
struct MaskIndex {
  /// Per-component `<eps_c>_mask`.
  std::array<double, alouette::homogenization::mechanics::kStrainComponents> mean{};
  /// Per-component `|| eps_c - <eps_c>_mask ||_2` over the mask.
  std::array<double, alouette::homogenization::mechanics::kStrainComponents> l2_dev{};
};

/**
 * \brief Accumulate the six components' mask means and deviations from the
 *        cell's current iterate (a serial real-space pass over the slab's
 *        host storage).
 * \param cell       The solver; its six `strain(a)` views are read.
 * \param mask       The interior mask (`build_mask`).
 * \param mask_count The number of masked voxels (nonzero).
 * \return The per-component means and L2 deviations.
 */
static MaskIndex compute_mask_index(alouette::homogenization::mechanics::MechanicsCell& cell,
                                    const std::vector<char>& mask,
                                    long long mask_count) {
  const int nx = cell.strain(0).extent(0);
  const int ny = cell.strain(0).extent(1);
  MaskIndex out;
  for (int c = 0; c < alouette::homogenization::mechanics::kStrainComponents; ++c) {
    const alouette::Field<double>& f = cell.strain(c);
    double sum = 0.0;
    double sum2 = 0.0;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        if (!mask[static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
                  static_cast<std::size_t>(i)]) {
          continue;
        }
        const double v = f.host(i, j, 0);
        sum += v;
        sum2 += v * v;
      }
    }
    const double n = static_cast<double>(mask_count);
    out.mean[static_cast<std::size_t>(c)] = sum / n;
    out.l2_dev[static_cast<std::size_t>(c)] =
        std::sqrt(std::max(0.0, sum2 - sum * sum / n));
  }
  return out;
}

/**
 * \brief Snapshot the six strain components of this rank's slab.
 * \param cell The solver to read.
 * \return `6 * nx * ny * nz` values, component-major, i fastest.
 */
static std::vector<double> snapshot(alouette::homogenization::mechanics::MechanicsCell& cell) {
  const int nx = cell.strain(0).extent(0);
  const int ny = cell.strain(0).extent(1);
  const int nz = cell.strain(0).extent(2);
  std::vector<double> out;
  out.reserve(static_cast<std::size_t>(alouette::homogenization::mechanics::kStrainComponents) *
              static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) *
              static_cast<std::size_t>(nz));
  for (int c = 0; c < alouette::homogenization::mechanics::kStrainComponents; ++c) {
    const alouette::Field<double>& f = cell.strain(c);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          out.push_back(f.host(i, j, k));
        }
      }
    }
  }
  return out;
}

/**
 * \brief The largest `|a - b|` over two snapshots of the same cell.
 * \param a One snapshot.
 * \param b The other snapshot (same size).
 * \return `max |a_i - b_i|` (0 for empty input).
 */
static double max_abs_difference(const std::vector<double>& a,
                                 const std::vector<double>& b) {
  double worst = 0.0;
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    worst = std::max(worst, std::fabs(a[i] - b[i]));
  }
  return worst;
}

/**
 * \brief The settled evidence of one stagnated iterate.
 */
struct SettleResult {
  /// The continuation iterations actually run.
  int iterations = 0;
  /// The last chunk's `max |delta|` over the six components.
  double delta = 0.0;
  /// Whether `delta <= bound` was reached within the cap.
  bool quiet = false;
};

/**
 * \brief Iterate a cell in `kStagnationChunk`-sized chunks until the last
 *        chunk moved the field by at most `bound`, or the cap is reached.
 *
 * The chunk delta IS the stagnation contract's quantity: the movement of a
 * 100-iteration continuation. The driver's monitor (`eta`) is deliberately
 * NOT the stop here -- it is kind-INDEPENDENT bookkeeping (always the HEX1
 * backward symbols, judging the discrete equilibrium), so it cannot certify
 * the Continuum kind's own fixed point; movement is the kind-free quantity
 * (see the file header).
 *
 * \param cell  The solver (a `solve()` with `eta_tol = 0.0` runs a full
 *              chunk).
 * \param cap   The iteration cap.
 * \param bound The stagnation bound (`kStagnationBound`).
 * \return The iterations run, the last chunk's delta and the quiet flag.
 */
static SettleResult settle(alouette::homogenization::mechanics::MechanicsCell& cell, int cap,
                           double bound) {
  SettleResult out;
  std::vector<double> prev = snapshot(cell);
  while (out.iterations < cap) {
    cell.solve(kStagnationChunk, 0.0);
    out.iterations += kStagnationChunk;
    const std::vector<double> cur = snapshot(cell);
    out.delta = max_abs_difference(prev, cur);
    prev = cur;
    if (out.delta <= bound) {
      out.quiet = true;
      break;
    }
  }
  return out;
}

/**
 * \brief Compare every measured component of one dilute sweep against the
 *        in-test reference, gold-style.
 *
 * The structural (nonzero reference) entries get a RELATIVE gold check; the
 * reference's structural zeros get an ABSOLUTE one (a pure relative bound on
 * a residue near zero is ill-posed, the `m4.rank_invariance` precedent).
 *
 * \param tag        The gold label prefix, e.g. `eshelby.2d64`.
 * \param measured   The sweep's stiffness matrix.
 * \param ref        The dilute reference at the fixture's MEASURED fraction.
 * \param loads      The load components of the sweep (5 in 2D, 6 in 3D).
 * \param n_loads    The number of loads.
 * \param rel_tol    The relative margin for the structural entries.
 * \param zero_tol   The absolute floor for the structural zeros.
 * \param worst_rel  OUT: the worst relative deviation seen.
 * \param worst_zero OUT: the worst absolute residue on a zero seen.
 * \return 0 if every gold check passed, the number of failures otherwise.
 */
static int compare_dilute_entries(const char* tag,
                                  const m5ref::Stiffness6& measured,
                                  const m5ref::Stiffness6& ref,
                                  const int* loads, int n_loads, double rel_tol,
                                  double zero_tol, double* worst_rel,
                                  double* worst_zero) {
  int failures = 0;
  double wr = 0.0;
  double wz = 0.0;
  for (int il = 0; il < n_loads; ++il) {
    const int kl = loads[il];
    for (int ij = 0; ij < alouette::homogenization::mechanics::kStrainComponents; ++ij) {
      char name[64];
      std::snprintf(name, sizeof(name), "%s.%s%s", tag, kComponentNames[ij],
                    kComponentNames[kl]);
      const double m = measured.at(ij, kl);
      const double e = ref.at(ij, kl);
      if (e != 0.0) {
        failures += gold::check(name, m, e, rel_tol);
        wr = std::max(wr, std::fabs(m - e) / std::fabs(e));
      } else {
        failures += gold::check_abs(name, m, 0.0, zero_tol);
        wz = std::max(wz, std::fabs(m));
      }
    }
  }
  *worst_rel = wr;
  *worst_zero = wz;
  return failures;
}

/**
 * \brief The 2D dilute run at one resolution: raster, reference, five-load
 *        sweep, comparison.
 *
 * \param n            The grid extent (square, `h = 1`).
 * \param worst_rel    OUT: the worst relative miss of the structural entries.
 * \param worst_zero   OUT: the worst absolute residue on a structural zero.
 * \return 0 if every check passed, the number of failures otherwise.
 */
static int run_dilute_2d(int n, double* worst_rel, double* worst_zero) {
  int failures = 0;
  const double ln = static_cast<double>(n);
  const alouette::SpectralGrid grid(n, n, ln, ln);
  const double radius = ln * std::sqrt(kPhiTarget / kPi);
  const double centre = 0.5 * ln;
  const double lam1 = m5ref::kWillotPhases[0].lambda;
  const double mu1 = m5ref::kWillotPhases[0].mu;
  const double lam2 = m5ref::kWillotPhases[1].lambda;
  const double mu2 = m5ref::kWillotPhases[1].mu;

  alouette::Field<double> lambda("lambda_dilute", n, n);
  alouette::Field<double> mu("mu_dilute", n, n);
  const m5ref::VoxelFractions frac = m5ref::fill_disk(
      lambda, mu, lam1, mu1, lam2, mu2, centre, centre, radius);

  // The reference takes the MEASURED fraction, never the nominal phi (the m4
  // discipline; the raster's own count is the authority).
  const m5ref::Stiffness6 ref =
      m5ref::eshelby_dilute_stiffness_2d(lam1, mu1, lam2, mu2, frac.f2);

  std::printf("\n-- dilute 2D N=%d: disk radius %.9g at (%.1f, %.1f), phases "
              "(%g, %g)/(%g, %g)\n",
              n, radius, centre, centre, lam1, mu1, lam2, mu2);
  std::printf("   measured: count1=%lld count2=%lld f2=%.17g\n", frac.count1,
              frac.count2, frac.f2);
  std::printf("   reference (2D dilute, the in-test formula): C1111=%.10g "
              "C1122=%.10g C1212=%.10g C1313=%.10g C3311=%.10g\n",
              ref.at(0, 0), ref.at(0, 1), ref.at(3, 3), ref.at(4, 4),
              ref.at(2, 0));

  alouette::homogenization::mechanics::MechanicsCell cell(grid, alouette::Runtime::mpi_comm(),
                                          lambda, mu);
  std::printf("   derived reference C0: lambda0=%.17g mu0=%.17g\n",
              cell.lambda0(), cell.mu0());

  const m5ref::LoadControls controls{kMaxIter, kEtaTol};
  const m5ref::SweepResult sweep = m5ref::sweep_stiffness(cell, controls);

  for (const m5ref::LoadEvidence& ev : sweep.loads) {
    std::printf("   load %-2s iterations=%-5d eta=%.3e converged=%s\n",
                kComponentNames[ev.component], ev.iterations, ev.eta,
                ev.converged ? "yes" : "no");
    failures += check(
        ev.converged,
        (std::string("dilute 2D N=") + std::to_string(n) + ": the " +
         kComponentNames[ev.component] +
         " load must converge from the noisy iterate")
            .c_str());
    failures += check(
        ev.iterations >= 1,
        (std::string("dilute 2D N=") + std::to_string(n) +
         ": the noisy start must force at least one iteration")
            .c_str());
  }
  failures += check(sweep.all_converged(),
                    (std::string("dilute 2D N=") + std::to_string(n) +
                     ": every load must converge")
                        .c_str());

  char tag[32];
  std::snprintf(tag, sizeof(tag), "eshelby.2d%d", n);
  failures += compare_dilute_entries(
      tag, sweep.stiffness, ref, m5ref::kLoadComponents2d.data(),
      static_cast<int>(m5ref::kLoadComponents2d.size()), kDiluteRelTol2d,
      kDiluteZeroTol2d, worst_rel, worst_zero);
  std::printf("   SUMMARY dilute 2D N=%d: worst_rel=%.6e worst_zero=%.6e\n", n,
              *worst_rel, *worst_zero);
  return failures;
}

/**
 * \brief The 3D dilute run: sphere raster, reference, six-load sweep,
 *        comparison.
 *
 * \param n            The grid extent (cubic, `h = 1`).
 * \param worst_rel    OUT: the worst relative miss of the structural entries.
 * \param worst_zero   OUT: the worst absolute residue on a structural zero.
 * \return 0 if every check passed, the number of failures otherwise.
 */
static int run_dilute_3d(int n, double* worst_rel, double* worst_zero) {
  int failures = 0;
  const double ln = static_cast<double>(n);
  const alouette::SpectralGrid grid(n, n, n, ln, ln, ln);
  const double radius = ln * std::cbrt(3.0 * kPhiTarget / (4.0 * kPi));
  const double centre = 0.5 * ln;
  const double lam1 = m5ref::kWillotPhases[0].lambda;
  const double mu1 = m5ref::kWillotPhases[0].mu;
  const double lam2 = m5ref::kWillotPhases[1].lambda;
  const double mu2 = m5ref::kWillotPhases[1].mu;

  alouette::Field<double> lambda("lambda_dilute", n, n, n);
  alouette::Field<double> mu("mu_dilute", n, n, n);
  const m5ref::VoxelFractions frac = m5ref::fill_sphere(
      lambda, mu, lam1, mu1, lam2, mu2, centre, centre, centre, radius);

  const m5ref::Stiffness6 ref =
      m5ref::eshelby_dilute_stiffness_3d(lam1, mu1, lam2, mu2, frac.f2);

  std::printf("\n-- dilute 3D N=%d: sphere radius %.9g at (%.1f, %.1f, %.1f), "
              "phases (%g, %g)/(%g, %g)\n",
              n, radius, centre, centre, centre, lam1, mu1, lam2, mu2);
  std::printf("   measured: count1=%lld count2=%lld f2=%.17g\n", frac.count1,
              frac.count2, frac.f2);
  std::printf("   reference (3D dilute, the in-test formula): C1111=%.10g "
              "C1122=%.10g C1212=%.10g\n",
              ref.at(0, 0), ref.at(0, 1), ref.at(3, 3));

  alouette::homogenization::mechanics::MechanicsCell cell(grid, alouette::Runtime::mpi_comm(),
                                          lambda, mu);
  std::printf("   derived reference C0: lambda0=%.17g mu0=%.17g\n",
              cell.lambda0(), cell.mu0());

  const m5ref::LoadControls controls{kMaxIter, kEtaTol};
  const m5ref::SweepResult sweep = m5ref::sweep_stiffness(cell, controls);

  for (const m5ref::LoadEvidence& ev : sweep.loads) {
    std::printf("   load %-2s iterations=%-5d eta=%.3e converged=%s\n",
                kComponentNames[ev.component], ev.iterations, ev.eta,
                ev.converged ? "yes" : "no");
    failures += check(
        ev.converged,
        (std::string("dilute 3D N=") + std::to_string(n) + ": the " +
         kComponentNames[ev.component] +
         " load must converge from the noisy iterate")
            .c_str());
    failures += check(
        ev.iterations >= 1,
        (std::string("dilute 3D N=") + std::to_string(n) +
         ": the noisy start must force at least one iteration")
            .c_str());
  }
  failures += check(sweep.all_converged(),
                    (std::string("dilute 3D N=") + std::to_string(n) +
                     ": every load must converge")
                        .c_str());

  char tag[32];
  std::snprintf(tag, sizeof(tag), "eshelby.3d%d", n);
  failures += compare_dilute_entries(
      tag, sweep.stiffness, ref, m5ref::kLoadComponents3d.data(),
      static_cast<int>(m5ref::kLoadComponents3d.size()), kDiluteRelTol3d,
      kDiluteZeroTol3d, worst_rel, worst_zero);
  std::printf("   SUMMARY dilute 3D N=%d: worst_rel=%.6e worst_zero=%.6e\n", n,
              *worst_rel, *worst_zero);
  return failures;
}

/**
 * \brief Mode `dilute`: the reference-math self-checks, then the 2D cylinder
 *        at two resolutions and the 3D sphere against the in-test dilute
 *        formula.
 * \return 0 on success, 1 on any failed check or reference-math failure.
 */
static int run_dilute() {
  int failures = 0;

  // The reference is validated BEFORE it is used: a broken reference must be
  // reported as a reference-math failure, not as a gate mismatch against it.
  std::printf("== reference math (before any solve) ==\n");
  try {
    const m5ref::EshelbyCheckReport rep = m5ref::check_eshelby_reference_math();
    std::printf("   m5ref::check_eshelby_reference_math(): %d checks, worst "
                "%.4g (units of its own gating tolerance; 1.0 would be a "
                "violation)\n",
                rep.checks, rep.worst_rel);
  } catch (const std::exception& e) {
    std::fprintf(stderr,
                 "FAIL: REFERENCE-MATH FAILURE in "
                 "m5ref::check_eshelby_reference_math: %s\n",
                 e.what());
    return 1;
  }
  try {
    const m5ref::HsCheckReport rep = m5ref::check_hs_reference_math();
    std::printf("   m5ref::check_hs_reference_math(): %d checks, worst %.4g "
                "(the same units, the dilute-consistency slope ties "
                "included)\n",
                rep.checks, rep.worst_rel);
  } catch (const std::exception& e) {
    std::fprintf(stderr,
                 "FAIL: REFERENCE-MATH FAILURE in "
                 "m5ref::check_hs_reference_math: %s\n",
                 e.what());
    return 1;
  }

  double coarse_rel = 0.0;
  double coarse_zero = 0.0;
  double fine_rel = 0.0;
  double fine_zero = 0.0;
  failures += run_dilute_2d(kN2dCoarse, &coarse_rel, &coarse_zero);
  failures += run_dilute_2d(kN2dFine, &fine_rel, &fine_zero);

  // The observed order of the periodic finite-size bias (section 3e: printed,
  // not assumed at an order). Only meaningful while both runs produce a
  // nonzero deviation.
  if (coarse_rel > 0.0 && fine_rel > 0.0) {
    const double order = std::log(coarse_rel / fine_rel) / std::log(2.0);
    std::printf("\n   observed order (worst rel, N=%d -> N=%d): p=%.4f "
                "(%.6e -> %.6e)\n",
                kN2dCoarse, kN2dFine, order, coarse_rel, fine_rel);
    gold::record("eshelby.2d.observed_order", order);
  }

  double three_d_rel = 0.0;
  double three_d_zero = 0.0;
  failures += run_dilute_3d(kN3d, &three_d_rel, &three_d_zero);

  std::printf("\n   SUMMARY dilute: 2D worst_rel %.6e / %.6e (N=%d/%d), 3D "
              "worst_rel %.6e (N=%d)\n",
              coarse_rel, fine_rel, kN2dCoarse, kN2dFine, three_d_rel, kN3d);
  gold::record("eshelby.2d.worst_rel_coarse", coarse_rel);
  gold::record("eshelby.2d.worst_rel_fine", fine_rel);
  gold::record("eshelby.3d.worst_rel", three_d_rel);
  (void)coarse_zero;
  (void)fine_zero;
  (void)three_d_zero;

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m5.eshelby: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf("PASS: m5.eshelby (the dilute-inclusion reference, 2D at two "
              "resolutions + 3D)\n");
  return 0;
}

/**
 * \brief Mode `checkerboard`: the v2 interior-uniformity index of both
 *        operator kinds on the disk at `f2 ~ 20 %`.
 *
 * The structure: build the disk fixture once (the phase pattern is
 * contrast-independent) with its interior mask and interface band; then scan
 * the contrasts, solving at each one the SAME shear load with both kinds from
 * the SAME noisy start (the bitwise comparison below makes "same"
 * executable), settling BOTH to their stagnation contract -- HEX1 from the
 * house tolerance stop, the Continuum from the start -- and computing the
 * mask index. The criterion is evaluated at the highest contrast at which
 * both kinds stagnated (measured: the last one, chi = 1000); if none
 * stagnates, that is a finding, not a silent pass.
 *
 * \return 0 if every check passed, 1 otherwise.
 */
static int run_checkerboard() {
  int failures = 0;
  const double ln = static_cast<double>(kNCheck);
  const alouette::SpectralGrid grid(kNCheck, kNCheck, ln, ln);
  const double radius = ln * std::sqrt(kCheckerPhi / kPi);
  const double centre = 0.5 * ln;
  const double lam1 = m5ref::kWillotPhases[0].lambda;
  const double mu1 = m5ref::kWillotPhases[0].mu;
  const double base_contrast = kCheckerContrasts.front();
  const double inclusion = base_contrast * lam1;

  // The geometry field: the mask and the band depend only on the phase
  // pattern, so they are built once here and reused for every scan point.
  alouette::Field<double> lambda("lambda_checker", kNCheck, kNCheck);
  alouette::Field<double> mu("mu_checker", kNCheck, kNCheck);
  const m5ref::VoxelFractions frac = m5ref::fill_disk(
      lambda, mu, lam1, mu1, base_contrast * lam1, base_contrast * mu1, centre,
      centre, radius);

  std::vector<char> mask;
  std::vector<char> band;
  const long long mask_count = build_mask(lambda, kNCheck, kNCheck, inclusion,
                                          kCheckerMaskMargin, mask);
  const long long band_count = build_band(lambda, kNCheck, kNCheck, band);
  long long mask_band_overlap = 0;
  for (std::size_t k = 0; k < mask.size(); ++k) {
    if (mask[k] != 0 && band[k] != 0) {
      ++mask_band_overlap;
    }
  }

  std::printf("\n-- checkerboard (v2): disk radius %.9g centred at (%.1f, "
              "%.1f), f2=%.17g; matrix (%g, %g), inclusion (%g, %g) x "
              "contrast\n",
              radius, centre, centre, frac.f2, lam1, mu1, lam1, mu1);
  std::printf("   interior mask (Chebyshev-%d ball fully inside the phase): "
              "%lld of %d voxels; interface band: %lld; mask-band overlap: "
              "%lld\n",
              kCheckerMaskMargin, mask_count, kNCheck * kNCheck, band_count,
              mask_band_overlap);
  gold::record("checker.mask_size", static_cast<double>(mask_count));
  gold::record("checker.band_size", static_cast<double>(band_count));
  failures += check(mask_count > 0,
                    "checkerboard: the interior mask must be non-empty, or "
                    "the v2 index has no support");
  failures += check(band_count > 0,
                    "checkerboard: the interface band must be non-empty");
  failures += check(mask_band_overlap == 0,
                    "checkerboard: the Chebyshev-2 interior mask must be "
                    "disjoint from the interface band (the v2 construction)");

  std::printf(
      "\n   the stagnation contract: the PRE-REGISTERED bound 1e-15 sits "
      "inside the roundoff floor\n   of a max over 6 x %d values (measured "
      "settled deltas 2.0e-15..3.810e-13 over the scan);\n   the bound is "
      "PINNED at %.1e (the v1 pin) and every verdict prints its own delta\n",
      kNCheck * kNCheck, kStagnationBound);

  struct Row {
    double contrast = 0.0;
    double x_hex[3] = {0.0, 0.0, 0.0};
    double x_cont[3] = {0.0, 0.0, 0.0};
    double ratio[3] = {0.0, 0.0, 0.0};
    MaskIndex hex_idx;
    MaskIndex cont_idx;
    double hex_stagnation = 0.0;
    double cont_stagnation = 0.0;
    double cont_eta = 0.0;
    bool both_quiet = false;
  };

  std::printf("\n   the contrast scan: same disk, same pure shear load "
              "(eps_12 = 1), same noisy starts; both kinds settled to the\n"
              "   stagnation contract\n");
  constexpr int kRows = static_cast<int>(kCheckerContrasts.size());
  std::array<Row, kRows> rows;
  int pinned = -1;
  double worst_hex_stag = 0.0;
  double worst_cont_stag = 0.0;
  for (int ci = 0; ci < kRows; ++ci) {
    const double contrast = kCheckerContrasts[static_cast<std::size_t>(ci)];
    m5ref::fill_disk(lambda, mu, lam1, mu1, contrast * lam1, contrast * mu1,
                     centre, centre, radius);

    alouette::homogenization::mechanics::MechanicsCell hex(
        grid, alouette::Runtime::mpi_comm(), lambda, mu,
        alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1);
    alouette::homogenization::mechanics::MechanicsCell cont(
        grid, alouette::Runtime::mpi_comm(), lambda, mu,
        alouette::homogenization::mechanics::GreenOperatorKind::Continuum);

    std::array<double, alouette::homogenization::mechanics::kStrainComponents> E{};
    E[static_cast<std::size_t>(m5ref::kCompXY)] = 1.0;

    hex.set_applied_strain(E);
    m5ref::perturb_iterate(hex);
    const std::vector<double> hex_start = snapshot(hex);
    cont.set_applied_strain(E);
    m5ref::perturb_iterate(cont);
    const double start_delta = max_abs_difference(hex_start, snapshot(cont));

    // HEX1: the house tolerance stop (its convergence evidence), then the
    // SAME stagnation contract as the Continuum -- the stop bounds the
    // RESIDUAL, not the iterate's movement (see the file header).
    const bool hex_converged = hex.solve(kMaxIter, kEtaTol);
    const int hex_iterations = hex.iterations();
    const double hex_eta = hex.residual();
    const SettleResult hex_settle =
        settle(hex, kHex1SettleCap, kStagnationBound);
    const SettleResult cont_settle =
        settle(cont, kContinuumCap, kStagnationBound);

    // The Continuum's stopping criterion is STAGNATION, never the discrete
    // eta: under the kind-independent monitor its settled eta is a FLOOR, and
    // it is recorded as the gate's own output (the discrete-equilibrium
    // violation).
    const double cont_eta = cont.residual();

    Row& row = rows[static_cast<std::size_t>(ci)];
    row.contrast = contrast;
    row.hex_idx = compute_mask_index(hex, mask, mask_count);
    row.cont_idx = compute_mask_index(cont, mask, mask_count);
    for (int ic = 0; ic < static_cast<int>(kCriterionComponents.size());
         ++ic) {
      const std::size_t c = static_cast<std::size_t>(
          kCriterionComponents[static_cast<std::size_t>(ic)]);
      row.x_hex[ic] = row.hex_idx.l2_dev[c];
      row.x_cont[ic] = row.cont_idx.l2_dev[c];
      row.ratio[ic] =
          row.x_hex[ic] > 0.0 ? row.x_cont[ic] / row.x_hex[ic] : 0.0;
    }
    row.hex_stagnation = hex_settle.delta;
    row.cont_stagnation = cont_settle.delta;
    row.cont_eta = cont_eta;
    row.both_quiet = hex_settle.quiet && cont_settle.quiet;
    if (row.both_quiet) {
      pinned = ci;
    }
    worst_hex_stag = std::max(worst_hex_stag, hex_settle.delta);
    worst_cont_stag = std::max(worst_cont_stag, cont_settle.delta);

    std::printf(
        "   chi=%-5g HEX1 it=%-4d eta=%.3e conv=%s settle+%d delta=%.3e | "
        "CONT it=%-4d delta=%.3e eta=%.6e\n"
        "       X_hex1=(%.6e, %.6e, %.6e) X_cont=(%.6e, %.6e, %.6e) "
        "ratio=(%.4f, %.4f, %.4f)\n",
        contrast, hex_iterations, hex_eta, hex_converged ? "yes" : "no",
        hex_settle.iterations, hex_settle.delta, cont_settle.iterations,
        cont_settle.delta, cont_eta, row.x_hex[0], row.x_hex[1], row.x_hex[2],
        row.x_cont[0], row.x_cont[1], row.x_cont[2], row.ratio[0], row.ratio[1],
        row.ratio[2]);

    char named[64];
    std::snprintf(named, sizeof(named), "checker.chi%g.eta_floor", contrast);
    gold::record(named, cont_eta);
    for (int ic = 0; ic < 3; ++ic) {
      std::snprintf(
          named, sizeof(named), "checker.chi%g.ratio_%s", contrast,
          kComponentNames[static_cast<std::size_t>(
              kCriterionComponents[static_cast<std::size_t>(ic)])]);
      gold::record(named, row.ratio[ic]);
    }
    const std::string chi_tag =
        std::string("chi=") + std::to_string(static_cast<long long>(contrast));
    failures += check(hex_converged,
                      (std::string("checkerboard: the HEX1 ") + chi_tag +
                       " solve must converge from the noisy start within the "
                       "budget").c_str());
    failures += check(start_delta == 0.0,
                      (std::string("checkerboard: the two ") + chi_tag +
                       " solves must start from the SAME noisy iterate "
                       "(bitwise)").c_str());
  }

  std::printf("   worst settled deltas over the scan (the stagnation "
              "verdicts): HEX1 %.3e, Continuum %.3e (bound %.1e)\n",
              worst_hex_stag, worst_cont_stag, kStagnationBound);
  gold::record("checker.worst_hex_stagnation", worst_hex_stag);
  gold::record("checker.worst_cont_stagnation", worst_cont_stag);

  if (pinned < 0) {
    failures += check(false,
                      "checkerboard: no scan contrast stagnated for BOTH "
                      "kinds within the caps, so the criterion has no home "
                      "(see the scan lines and the caps in the constants)");
  } else {
    if (pinned < kRows - 1) {
      std::printf("   NOTE: chi=%g did not stagnate for both kinds within the "
                  "caps; the criterion is pinned at the highest stagnating "
                  "contrast, chi=%g\n",
                  kCheckerContrasts[static_cast<std::size_t>(kRows - 1)],
                  kCheckerContrasts[static_cast<std::size_t>(pinned)]);
    }
    const Row& pr = rows[static_cast<std::size_t>(pinned)];
    std::printf("\n   THE PINNED CRITERION (chi=%g, the highest stagnating "
                "contrast): ratio X_continuum/X_hex1 >= %.1f per criterion "
                "component,\n   and HEX1's own index <= %.2g; the unloaded "
                "channels excluded by an executable floor\n",
                pr.contrast, kPreRegisteredRatio, kHex1InteriorBound);

    double worst_hex_index = 0.0;
    for (int ic = 0; ic < 3; ++ic) {
      const int c = kCriterionComponents[static_cast<std::size_t>(ic)];
      const char* name = kComponentNames[static_cast<std::size_t>(c)];
      std::printf("   INDEX checker.%s  x_hex1=%.6e x_continuum=%.6e "
                  "ratio=%.6f R=%.1f %s\n",
                  name, pr.x_hex[ic], pr.x_cont[ic], pr.ratio[ic],
                  kPreRegisteredRatio,
                  pr.ratio[ic] >= kPreRegisteredRatio ? "[met]" : "[NOT MET]");
      char named[64];
      std::snprintf(named, sizeof(named), "checker.x_hex1_%s", name);
      failures += gold::check_le(named, pr.x_hex[ic], kHex1InteriorBound);
      std::snprintf(named, sizeof(named), "checker.x_continuum_%s", name);
      gold::record(named, pr.x_cont[ic]);
      char what[192];
      std::snprintf(what, sizeof(what),
                    "checkerboard: X_continuum/X_hex1 >= R on the %s "
                    "component at the pinned contrast chi=%g (measured %.6f, "
                    "pre-registered R=%.1f)",
                    name, pr.contrast, pr.ratio[ic], kPreRegisteredRatio);
      failures += check(pr.ratio[ic] >= kPreRegisteredRatio, what);
      worst_hex_index = std::max(worst_hex_index, pr.x_hex[ic]);
    }

    // The unloaded channels: exact interior zero under the shear load; the
    // exclusion is PROVED, never assumed (the v1 zz 0/0 precedent,
    // generalised).
    std::printf("   INDEX excluded channels (exact interior zero under the "
                "shear load): HEX1 (zz, xz, yz) = (%.3e, %.3e, %.3e); "
                "CONT = (%.3e, %.3e, %.3e) [floor %.1e]\n",
                pr.hex_idx.l2_dev[2], pr.hex_idx.l2_dev[4], pr.hex_idx.l2_dev[5],
                pr.cont_idx.l2_dev[2], pr.cont_idx.l2_dev[4],
                pr.cont_idx.l2_dev[5], kExcludedChannelFloor);
    failures += check(pr.hex_idx.l2_dev[2] == 0.0,
                      "checkerboard: HEX1's eps_zz must stay exactly zero "
                      "(the plane-strain constraint)");
    for (const int c : kExcludedChannels) {
      const char* name = kComponentNames[static_cast<std::size_t>(c)];
      char what[192];
      std::snprintf(what, sizeof(what),
                    "checkerboard: HEX1's %s channel must stay at roundoff on "
                    "the mask (its exact interior is zero under the shear "
                    "load)",
                    name);
      failures += check(
          pr.hex_idx.l2_dev[static_cast<std::size_t>(c)] <=
              kExcludedChannelFloor,
          what);
      std::snprintf(what, sizeof(what),
                    "checkerboard: the Continuum's %s channel must stay at "
                    "roundoff on the mask (its exact interior is zero under "
                    "the shear load)",
                    name);
      failures += check(
          pr.cont_idx.l2_dev[static_cast<std::size_t>(c)] <=
              kExcludedChannelFloor,
          what);
    }

    std::printf("   SUMMARY checkerboard: pinned chi=%g; worst HEX1 index "
                "%.6e (bound %.2g); ratios (%.4f, %.4f, %.4f) vs R=%.1f %s; "
                "worst settled deltas HEX1 %.3e / CONT %.3e (bound %.1e)\n",
                pr.contrast, worst_hex_index, kHex1InteriorBound, pr.ratio[0],
                pr.ratio[1], pr.ratio[2], kPreRegisteredRatio,
                pr.ratio[0] >= kPreRegisteredRatio &&
                        pr.ratio[1] >= kPreRegisteredRatio &&
                        pr.ratio[2] >= kPreRegisteredRatio
                    ? "[met]"
                    : "[NOT MET]",
                worst_hex_stag, worst_cont_stag, kStagnationBound);
  }

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m5.checkerboard: %d check(s) failed\n",
                 failures);
    return 1;
  }
  std::printf("PASS: m5.checkerboard (the v2 interior-uniformity index: the "
              "continuum's is >= R x HEX1's on every criterion component at "
              "the pinned contrast)\n");
  return 0;
}

/**
 * \brief Test entry point: dispatch on `argv[1]`.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init; `argv[1]` selects the
 *             mode: `dilute` or `checkerboard`.
 * \return 0 on success, 1 on a failed check, 2 on an unknown mode.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const std::string mode = argc > 1 ? argv[1] : "";
  int rc = 2;
  if (mode == "dilute") {
    rc = run_dilute();
  } else if (mode == "checkerboard") {
    rc = run_checkerboard();
  } else {
    std::fprintf(stderr, "usage: %s [dilute|checkerboard]\n", argv[0]);
  }
  alouette::Runtime::finalize();
  return rc;
}
