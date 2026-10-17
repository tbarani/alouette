// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m4_hs_bounds_2d.cxx
 * \brief M4 gate `m4.hs_bounds_2d`: the 2D disk inclusion at contrasts
 *        10 / 100 / 10^4 stays inside the 2D Hashin--Shtrikman bounds, for
 *        both applied loads, and the bound evaluator itself carries the
 *        `d = 1` / `d -> infinity` unit asserts.
 * \author Tommaso Barani
 *
 * Fixture (Willot's disk; design note section 6): 2D, Nx = Ny = 64, Nz = 1,
 * Lx = Ly = 64 (h = 1); a disk inclusion of nominal 25 % AREA fraction,
 * centred at the voxel (32, 32), lam2 inside and lam1 = 1.0 outside. The
 * nominal area fraction fixes the radius,
 *
 * \verbatim
 * pi r^2 / L^2 = 0.25   ->   r = 64 sqrt(0.25 / pi) ~ 18.0541
 * \endverbatim
 *
 * and the rasterisation criterion is `(i - 32)^2 + (j - 32)^2 <= r^2`.
 *
 * THE BOUNDS USE THE MEASURED FRACTION, NOT THE NOMINAL 0.25. The discrete
 * solution is bounded by the bounds of the RASTERISED microstructure, whose
 * voxel fraction is what the voxel network actually realises -- here 1033 of
 * 4096 voxels, f2 = 0.252197265625 -- so the test counts the inclusion voxels
 * and evaluates the bounds at that count. The nominal 0.25 would test the
 * solve against a microstructure the grid does not have.
 *
 * THE DIMENSION TRAP (design note section 3(e)). The bounds widen with the
 * dimension d, so a 2D fixture MUST be compared against the `d = 2` formulae:
 * the `d = 3` forms would admit values the 2D problem cannot produce. The test
 * takes `d` from the solver itself (`cell.d()`), asserts it is 2, and the
 * evaluator carries two families of unit asserts that pin its d-dependence:
 * at `d = 1` both bounds collapse to the harmonic mean (true 1D has only the
 * series topology); as `d` grows they widen monotonically towards the
 * arithmetic mean, which they reach in the limit. Every one of them is
 * printed with its value.
 *
 * The widening makes the second family's `d` choice load-bearing: the
 * finite-d formula sits a distance
 *
 * \verbatim
 * O( f1 f2 (lam2 - lam1)^2 / (d lam1 A) )       (A = the arithmetic mean)
 * \endverbatim
 *
 * from the arithmetic mean, which at `d = 1000` is still of order 1e-3
 * relative for the mixture below (measured: 4.6e-3 on the lower bound). A
 * 1e-12 equality check at `d = 1000` could therefore never pass -- the house
 * rule that a tolerance below the floor is a gate that can never pass
 * (design note section 8, risks). So `d = 1000` carries the printed WIDENING
 * check (both bounds strictly inside the harmonic-to-arithmetic interval),
 * and the 1e-12 limit equality is asserted at `kAsymptoticDim = 1e18`, where
 * the residual is at the 1e-15 relative level even for the sharpest fixture
 * contrast. Both are unit asserts on the evaluator, not on the solution:
 * the family exists because an evaluator is only tested once something
 * compares it against a known limit (AGENTS.md: a callable that mirrors a
 * kernel is not a test of the kernel until something compares them).
 *
 * Every solve starts from the same NOISY iterate as `test_m4_laminate_2d`
 * (`A sin(2 pi i / Nx) cos(2 pi j / Ny)`, periodic, zero mean), so the
 * iteration must FIND the fixed point of the face network rather than start
 * on it. The solve controls are this gate's pre-registered ones:
 * `eta_tol = 1e-8`, `max_iter = 20000`; the bounds check is the design note's
 * `lam_HS- (1 - 1e-9) <= lambda* <= lam_HS+ (1 + 1e-9)`, printed at full
 * precision with the margin to each bound -- a bounds check is the one place
 * where "inside by 3e-3" and "inside by 1e-14" are both a pass and only the
 * printout tells them apart.
 *
 * Registered serial (np = 1), like the laminate gate: the fixture is filled
 * and counted over local indices, which at np > 1 would be one rank's slab
 * and not the grid.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <string>

#include "gold.h"

namespace {

/// Cells along x.
constexpr int kNx = 64;
/// Cells along y.
constexpr int kNy = 64;
/// Domain length along x (h = 1 with kNx = 64).
constexpr double kLx = 64.0;
/// Domain length along y (h = 1 with kNy = 64).
constexpr double kLy = 64.0;

static_assert(kNx == kNy && kLx == kLy,
              "the disk's area fraction assumes a square cell, so the radius "
              "is defined by one length and one plane of cells");

/// Pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kPi = 3.14159265358979323846;
/// 2 pi, for the deterministic noisy initial iterate.
constexpr double kTwoPi = 6.283185307179586;

/// The disk's NOMINAL area fraction (Willot's fixture).
constexpr double kNominalFraction = 0.25;
/// The first-axis voxel index of the disk centre.
constexpr int kCenterX = 32;
/// The second-axis voxel index of the disk centre.
constexpr int kCenterY = 32;
/// The disk's squared radius, from the nominal AREA fraction:
/// `pi r^2 / L^2 = kNominalFraction` with `L = Lx = Ly`. Squared, so the
/// rasterisation test needs no sqrt and this stays `constexpr` (`std::sqrt`
/// is not `constexpr` in C++20).
constexpr double kRadiusSquared = kLx * kLx * kNominalFraction / kPi;
/// The disk radius `r = L sqrt(0.25 / pi)`, for printing only (the
/// rasteriser uses kRadiusSquared directly).
const double kRadius = std::sqrt(kRadiusSquared);

/// Conductivity of the matrix (the design note's `lambda1`).
constexpr double kLam1 = 1.0;
/// The tested inclusion conductivities (contrasts 10, 100 and 10^4).
constexpr int kContrastCount = 3;
constexpr double kLam2[kContrastCount] = {10.0, 100.0, 10000.0};

/// Convergence tolerance on the monitor eta (pre-registered for this gate).
constexpr double kEtaTol = 1e-8;
/// Outer-iteration budget per solve (pre-registered for this gate).
constexpr int kMaxIter = 20000;
/// Relative slack on each bound in the gate's check:
/// `lam_HS- (1 - slack) <= lambda* <= lam_HS+ (1 + slack)`.
constexpr double kBoundsSlack = 1e-9;

/// The `d = 1` self-check dimension.
constexpr double kHarmonicDim = 1.0;
/// The dimension of the printed WIDENING self-check (`d = 1000`).
constexpr double kTrendDim = 1000.0;
/// The dimension of the 1e-12 limit self-check. Chosen so the finite-d
/// residual of the bound formulae is below 1e-12 relative for every fixture
/// contrast: it needs `d >= 7.5e15` at contrast 10^4 (measured arithmetic),
/// so `1e18` leaves a two-orders-of-magnitude margin there and is
/// over-converged for the mixture the self-checks actually use.
constexpr double kAsymptoticDim = 1e18;
/// The relative tolerance of the evaluator's equality self-checks
/// (`d = 1` vs the harmonic mean, `d -> infinity` vs the arithmetic mean).
constexpr double kUnitTol = 1e-12;

/// Amplitude of the deterministic noisy initial condition (identical to the
/// laminate gate's, so both gates exercise the same non-vacuous start).
constexpr double kNoiseAmplitude = 0.3;

/**
 * \brief The Hashin--Shtrikman interval of a two-phase mixture (design note
 *        section 3(e)).
 *
 * Both bounds are unit-asserted inside evaluator_self_checks(): at `d = 1`
 * they collapse to the harmonic mean and as `d` grows they widen towards the
 * arithmetic mean. The type exists so the two travel together and a caller
 * cannot silently swap them.
 */
struct HsBounds {
  double minus;  ///< The lower bound `lambda_HS-`.
  double plus;   ///< The upper bound `lambda_HS+`.
};

/**
 * \brief The Hashin--Shtrikman bounds of a two-phase mixture in `d`
 *        dimensions.
 *
 * \verbatim
 * lam_minus = lam1 + f2 / ( 1/(lam2-lam1) + f1/(d*lam1) )
 * lam_plus  = lam2 + f1 / ( 1/(lam1-lam2) + f2/(d*lam2) )
 * \endverbatim
 *
 * The formulae are the design note's section 3(e), verbatim. They require
 * `lam1 < lam2` (the lower bound coats the matrix with the WORSE conductor).
 * Their d-dependence is the dimension trap, and it is what the two unit-assert
 * families in evaluator_self_checks() pin.
 *
 * \param lam1 The matrix conductivity (the smaller of the two).
 * \param lam2 The inclusion conductivity (the larger of the two).
 * \param f1   The matrix volume fraction.
 * \param f2   The inclusion volume fraction (`f1 + f2 = 1`).
 * \param d    The DIMENSION the fixture lives in: 2 for this gate. The bounds
 *             widen with `d`, so passing 3 for a 2D grid would be the trap.
 * \return The `(minus, plus)` interval, with `minus <= plus`.
 */
static HsBounds hs_bounds(double lam1, double lam2, double f1, double f2,
                          double d) {
  HsBounds bounds;
  bounds.minus = lam1 + f2 / (1.0 / (lam2 - lam1) + f1 / (d * lam1));
  bounds.plus = lam2 + f1 / (1.0 / (lam1 - lam2) + f2 / (d * lam2));
  return bounds;
}

/**
 * \brief A single boolean gate: print on failure, count it in the caller.
 *
 * The same helper shape as `test_m4_laminate_2d.cxx`: it carries only the
 * conditions with no reference value (e.g. "the solve converged"); every
 * numeric check goes through a printing helper instead.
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
 * \brief The gate's two-sided bound check, in the `gold::check_le` style.
 *
 * Prints the computed value, BOTH bounds and the margin to each at full
 * precision, and fails when the value leaves the slack-widened interval
 *
 * \verbatim
 * lo (1 - slack) <= value <= hi (1 + slack)
 * \endverbatim
 *
 * Used twice per contrast for the fixture (`lambda*_xx` and `lambda*_yy`),
 * and by the evaluator self-checks, whose equality asserts are the same
 * shape with `lo == hi` and a `1e-12` slack.
 *
 * \param name  Label printed in the BOUND line.
 * \param value The computed quantity.
 * \param lo    The lower bound as stated (before the relative slack).
 * \param hi    The upper bound as stated (before the relative slack).
 * \param slack Relative widening of both bounds (pass 0.0 for the exact
 *              closed interval).
 * \return 0 if the check passed, 1 otherwise.
 */
static int check_bounds(const char* name, double value, double lo, double hi,
                        double slack) {
  const bool ok =
      (value >= lo * (1.0 - slack)) && (value <= hi * (1.0 + slack));
  std::printf("  BOUND %-30s computed=%-19.17g lower=%-19.17g upper=%-19.17g "
              "margins=[%+.8e, %+.8e] %s\n",
              name, value, lo, hi, value - lo, hi - value,
              ok ? "ok" : "MISMATCH");
  return ok ? 0 : 1;
}

/**
 * \brief Fill the disk fixture and count the inclusion voxels.
 *
 * `lam2` where `(i - kCenterX)^2 + (j - kCenterY)^2 <= kRadiusSquared`,
 * `kLam1` elsewhere. The count is returned because the MEASURED fraction,
 * not the nominal one, is what the gate's bounds must use.
 *
 * \param f    The voxel conductivity field (2D, kNx x kNy).
 * \param lam2 The inclusion conductivity (the matrix is always kLam1).
 * \return The number of inclusion voxels (over this rank's slab; serial).
 */
static int fill_disk(alouette::Field<double>& f, double lam2) {
  int count = 0;
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      const int di = i - kCenterX;
      const int dj = j - kCenterY;
      const bool inside =
          static_cast<double>(di * di + dj * dj) <= kRadiusSquared;
      f.host(i, j) = inside ? lam2 : kLam1;
      count += inside ? 1 : 0;
    }
  }
  return count;
}

/**
 * \brief The measured volume fraction of `count` inclusion voxels.
 * \param count The inclusion voxel count over the whole cell.
 * \return `count / (kNx * kNy)`.
 */
static double measured_fraction(int count) {
  return static_cast<double>(count) /
         (static_cast<double>(kNx) * static_cast<double>(kNy));
}

/**
 * \brief Add the deterministic noise to every axis' iterate.
 *
 * `gradient(a).host(i,j) += A sin(2 pi i / Nx) cos(2 pi j / Ny)` with
 * A = kNoiseAmplitude; periodic and zero-mean, so it moves the iterate OFF
 * the answer without confounding the k = 0 bookkeeping. Call AFTER
 * set_applied_gradient, which resets the iterate to eps = E.
 *
 * \param cell The solver; its non-const `gradient(axis)` views are perturbed.
 */
static void perturb_iterate(alouette::homogenization::thermal::ThermalCell& cell) {
  for (int a = 0; a < cell.d(); ++a) {
    alouette::Field<double>& eps = cell.gradient(a);
    for (int j = 0; j < eps.extent(1); ++j) {
      for (int i = 0; i < eps.extent(0); ++i) {
        eps.host(i, j) +=
            kNoiseAmplitude *
            std::sin(kTwoPi * static_cast<double>(i) /
                     static_cast<double>(kNx)) *
            std::cos(kTwoPi * static_cast<double>(j) /
                     static_cast<double>(kNy));
      }
    }
  }
}

/**
 * \brief Apply a unit load, perturb the iterate, and solve to tolerance.
 *
 * Order matters: `set_applied_gradient` resets eps to E and clears the
 * Anderson history, so the noise must follow it (the laminate gate's rule).
 *
 * \param cell  The solver (constructed; the load's column is written here).
 * \param E     The applied unit load.
 * \param label Case label for the printed line and failure messages.
 * \return Number of failed checks (0 on a converged solve that iterated).
 */
static int load_solve_noisy(alouette::homogenization::thermal::ThermalCell& cell,
                            const std::array<double, 3>& E, const char* label) {
  cell.set_applied_gradient(E);
  perturb_iterate(cell);
  const bool converged = cell.solve(kMaxIter, kEtaTol);
  std::printf("   %-22s iterations=%-5d eta=%.3e converged=%s\n", label,
              cell.iterations(), cell.residual(), converged ? "yes" : "no");
  int fails = 0;
  fails += check(converged, (std::string(label) +
                             ": solve() must converge from the noisy iterate")
                                .c_str());
  fails += check(cell.iterations() >= 1,
                 (std::string(label) +
                  ": the noisy start must force at least one iteration")
                     .c_str());
  return fails;
}

/**
 * \brief Unit asserts on the bound evaluator itself (design note section 3(e)).
 *
 * Pins the evaluator's dimension dependence, which is the trap the gate
 * exists to avoid. The mixture is the first fixture contrast (`lam2 = 10`)
 * with the MEASURED fractions, for three reasons: the identities hold for
 * any mixture, contrast 10 keeps the `d = 1` plus-bound's cancellation (it
 * computes `lam2` plus a quotient of opposite sign, cancelling about four
 * significant digits) far from the 1e-12 tolerance -- at contrast 10^4 the
 * same expression's roundoff reaches ~7e-13 relative and would sit at the
 * edge of it -- and it is a mixture the gate actually uses.
 *
 * \param f1 The measured matrix fraction.
 * \param f2 The measured inclusion fraction.
 * \return Number of failed checks (0 when the evaluator is correct).
 */
static int evaluator_self_checks(double f1, double f2) {
  int fails = 0;
  const double lam2 = kLam2[0];
  const double harmonic = 1.0 / (f1 / kLam1 + f2 / lam2);
  const double arithmetic = f1 * kLam1 + f2 * lam2;
  std::printf("   unit-assert mixture: lam1=%g lam2=%g, harmonic mean=%.17g, "
              "arithmetic mean=%.17g\n",
              kLam1, lam2, harmonic, arithmetic);

  // (1) At d = 1 both bounds collapse to the harmonic mean. lo == hi, so the
  // 1e-12 slack makes this the required relative equality.
  const HsBounds at_one = hs_bounds(kLam1, lam2, f1, f2, kHarmonicDim);
  fails += check_bounds("hs.unit_d1_minus_harmonic", at_one.minus, harmonic,
                        harmonic, kUnitTol);
  fails += check_bounds("hs.unit_d1_plus_harmonic", at_one.plus, harmonic,
                        harmonic, kUnitTol);

  // (2) At d = 1000 both bounds have widened off the harmonic mean and sit
  // strictly inside the harmonic-to-arithmetic interval (the exact interval,
  // slack 0). This is the TRAP being pinned: a d-insensitive evaluator passes
  // (1) and fails here.
  const HsBounds at_thousand = hs_bounds(kLam1, lam2, f1, f2, kTrendDim);
  fails += check_bounds("hs.unit_d1000_minus_widened", at_thousand.minus,
                        harmonic, arithmetic, 0.0);
  fails += check_bounds("hs.unit_d1000_plus_widened", at_thousand.plus,
                        harmonic, arithmetic, 0.0);

  // (3) As d -> infinity both bounds reach the arithmetic mean; evaluated at
  // kAsymptoticDim, where the finite-d residual is below the 1e-12 tolerance
  // (see the constant's comment for why d = 1000 cannot serve here).
  const HsBounds at_asymptotic =
      hs_bounds(kLam1, lam2, f1, f2, kAsymptoticDim);
  fails += check_bounds("hs.unit_dinf_minus_arithmetic", at_asymptotic.minus,
                        arithmetic, arithmetic, kUnitTol);
  fails += check_bounds("hs.unit_dinf_plus_arithmetic", at_asymptotic.plus,
                        arithmetic, arithmetic, kUnitTol);
  return fails;
}

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  int failures = 0;
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);

  std::printf("\n-- disk fixture: %dx%d, Lx=%g Ly=%g (h = 1), centre (%d, %d)\n",
              kNx, kNy, kLx, kLy, kCenterX, kCenterY);
  std::printf("   nominal area fraction=%g -> radius r=%.17g (r^2=%.17g)\n",
              kNominalFraction, kRadius, kRadiusSquared);

  // Count once for the printout and the evaluator self-checks; the per-contrast
  // loop recounts and asserts the count is the same (same geometry, and the
  // bounds must not move between contrasts).
  alouette::Field<double> lambda("lambda_disk", kNx, kNy);
  const int inclusion_count = fill_disk(lambda, kLam2[0]);
  const double f2_measured = measured_fraction(inclusion_count);
  const double f1_measured = 1.0 - f2_measured;
  std::printf("   MEASURED inclusion fraction f2=%.17g (%d of %d voxels), "
              "f1=%.17g\n",
              f2_measured, inclusion_count, kNx * kNy, f1_measured);
  std::printf("   the bounds below use the measured fraction: the rasterised "
              "microstructure is what the discrete solution is bounded by\n");

  std::printf("\n-- bound-evaluator self-checks (unit asserts, design note "
              "section 3(e))\n");
  failures += evaluator_self_checks(f1_measured, f2_measured);

  // ---------------- the three contrasts, both loads ----------------------
  for (int c = 0; c < kContrastCount; ++c) {
    const double lam2 = kLam2[c];
    alouette::Field<double> disk("lambda_disk", kNx, kNy);
    const int count = fill_disk(disk, lam2);
    failures += check(count == inclusion_count,
                      "the three contrasts must see the same rasterised disk");
    const double f2 = measured_fraction(count);
    const double f1 = 1.0 - f2;

    alouette::homogenization::thermal::ThermalCell cell(grid, alouette::Runtime::mpi_comm(),
                                        disk);
    // The dimension trap: the fixture is 2D, so the bounds MUST be evaluated
    // at d = 2. Take it from the solver rather than assuming it.
    failures += check(cell.d() == 2,
                      "the disk fixture is 2D: the bounds must be evaluated "
                      "at d = 2, not d = 3 (the bounds widen with d)");
    const double dim = static_cast<double>(cell.d());
    const HsBounds bounds = hs_bounds(kLam1, lam2, f1, f2, dim);
    const double contrast = lam2 / kLam1;

    char tag[32];
    std::snprintf(tag, sizeof(tag), "hs.lam2x%g", lam2);

    std::printf("\n-- disk lam2=%g (contrast %g), f2=%.17g (%d voxels), "
                "f1=%.17g\n",
                lam2, contrast, f2, count, f1);
    std::printf("   HS bounds (d=%g): lower=%.17g upper=%.17g\n", dim,
                bounds.minus, bounds.plus);

    // Load E = e_x: the bounds must hold lambda*_xx.
    failures += load_solve_noisy(cell, {1.0, 0.0, 0.0},
                                 (std::string(tag) + " Ex").c_str());
    const double lam_xx = cell.effective(0, 0);
    failures += check_bounds((std::string(tag) + ".lamxx").c_str(), lam_xx,
                             bounds.minus, bounds.plus, kBoundsSlack);

    // Load E = e_y: the bounds must hold lambda*_yy (same interval: the
    // bounds depend on the fractions, not on the load).
    failures += load_solve_noisy(cell, {0.0, 1.0, 0.0},
                                 (std::string(tag) + " Ey").c_str());
    const double lam_yy = cell.effective(1, 1);
    failures += check_bounds((std::string(tag) + ".lamyy").c_str(), lam_yy,
                             bounds.minus, bounds.plus, kBoundsSlack);

    // The rasterised disk is symmetric under i <-> j, so the discrete
    // network's response is too and the x/y spread is a solve-tolerance
    // readout. Recorded, not gated (m4.symmetry is the gate for that).
    gold::record((std::string(tag) + ".xx_yy_spread").c_str(),
                 std::fabs(lam_xx - lam_yy));
  }

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m4.hs_bounds_2d: %d check(s) failed\n",
                 failures);
    return 1;
  }
  std::printf("\nPASS: m4.hs_bounds_2d (disk inclusion inside the 2D "
              "Hashin--Shtrikman bounds at contrasts 10/100/1e4, both loads)\n");
  return 0;
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run();
  alouette::Runtime::finalize();
  return rc;
}
