// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m4_contrast_1e4.cxx
 * \brief M4 gate `m4.contrast_1e4`: Willot's contrast-to-infinity claim for
 *        the discrete Green operator, pinned as a RATIO between two solves
 *        of the same disk fixture -- contrast 100 versus contrast 10^4 --
 *        both to the same stopping tolerance.
 * \author Tommaso Barani
 *
 * Fixture: Willot's 2D disk inclusion, as pre-registered by
 * docs/DESIGN_M4_HOMOGENIZATION.md section 6 (the `m4.contrast_1e4` row).
 * The literature backing is section 1, items 3-4: on this exact fixture at
 * contrast 2*10^3 the *discrete* operator needs 46 iterations where the
 * *classical* one needs 15 621 (both with their optimal reference), and the
 * abstract's central claim is that with the discrete operator the iteration
 * count stays FINITE as the contrast goes to infinity. That claim is this
 * gate. 2D, Nx = Ny = 64, Nz = 1, Lx = Ly = 64 (h = 1). Voxel (i, j)
 * occupies [i, i+1] x [j, j+1], so its centre sits at (i + 1/2, j + 1/2);
 * the disk is centred at the domain centre (32, 32) with radius
 * R = 64 sqrt(0.25 / pi) ~= 18.0541, making the continuum area fraction
 * exactly 25 %. The voxelisation realizes 1020 of the 4096 voxels
 * (24.9023 %); the realized fraction is printed and recorded but NOT gated
 * (the fixture is the voxel disk, not the continuum one).
 *
 * Two solves, each on a FRESH cell, in the order the gate defines:
 *   1. lam2 = 100     (contrast 100)    -> n100
 *   2. lam2 = 10000   (contrast 10^4)   -> n1e4
 * Both use the DEFAULT solver -- GreenOperatorKind::WillotFD, the harmonic
 * face rule, the midpoint reference lambda0, AA(5) -- and the series load
 * E = e_x, from the same deterministic noisy initial iterate
 * (`perturb_iterate`, the m4.laminate_2d perturbation). The noise keeps the
 * fixture in the family's shape: the solve must FIND the fixed point rather
 * than start on it, and the two counts measure the iteration, not the luck
 * of the initial guess.
 *
 * The criterion is a RATIO, not an absolute count:
 *
 * \verbatim
 *   n1e4 <= 3 * n100
 * \endverbatim
 *
 * pre-registered by that row. A ratio compares two runs that share the
 * fixture, the scheme, the stopping tolerance and the machine, so it
 * isolates exactly the claim's variable -- the contrast. (Both counts are
 * recorded as GOLD too, so an absolute drift is visible even when the ratio
 * looks healthy.)
 *
 * Pinning status (the house pre-register-then-pin discipline; design note
 * section 8 says the margin is pinned after the first measured run and the
 * pinning recorded in this header). The <= 3x margin was pre-registered
 * before this test existed and is KEPT as the gate. Measured 2026-10-15 on
 * this box, np = 1, g++ 13.3.0 -O3:
 *
 * \verbatim
 *   n100 = 128    n1e4 = 297    ratio = 2.3203125
 * \endverbatim
 *
 * The ratio clears the margin, but with only modest headroom: it uses
 * ~77 % of the pre-registered budget, so this is NOT a comfortable pass,
 * and a change that grows the contrast-10^4 count by ~30 % would trip the
 * gate. That is the pre-registered claim doing its job; the correct
 * response to a trip is to diagnose, never to loosen the 3. The margin was
 * deliberately NOT tightened to the first measurement either: a single run
 * folds in the IC and the machine, and the gate's job is the
 * pre-registered claim.
 *
 * The two recorded effective entries at that measurement:
 * effective(0, 0) = 1.650720187908 at contrast 100 and 1.668548797126 at
 * contrast 10^4 (recorded, not gated; see above).
 *
 * The disk's effective conductivity has no closed form, so the two
 * `effective(0, 0)` values are RECORDED, not gated (gold::record). The
 * Hashin-Shtrikman gate (`m4.hs_bounds_2d`) owns the bounds comparison;
 * duplicating it here would blur which gate establishes what.
 *
 * Registered serial, like m4.laminate_2d: the deterministic perturbation is
 * defined on the global grid and written through the local slab (the cell
 * does not expose global offsets), so the fixture is pinned at np = 1. The
 * checks themselves are global reductions and do not depend on the rank
 * count.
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

/// Cells along x (h = 1 with kLx = 64).
constexpr int kNx = 64;
/// Cells along y (h = 1 with kLy = 64).
constexpr int kNy = 64;
/// Domain length along x.
constexpr double kLx = 64.0;
/// Domain length along y.
constexpr double kLy = 64.0;

/// The disk centre: the geometric centre of the domain, in both axes.
constexpr double kDiskCenter = 32.0;
/// The continuum area fraction the radius is built from (Willot's 25 % disk).
constexpr double kContinuumFraction = 0.25;
/// pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kPi = 3.14159265358979323846;

/// Matrix (low) conductivity.
constexpr double kLam1 = 1.0;
/// The tested inclusion (high) conductivities: contrasts 100 and 10^4, in
/// the gate's order.
constexpr int kCaseCount = 2;
constexpr double kCaseLam2[kCaseCount] = {100.0, 10000.0};
/// Case labels for the printed lines and failure messages.
constexpr const char* kCaseLabel[kCaseCount] = {"c100", "c1e4"};

/// Convergence tolerance on the monitor eta (pre-registered).
constexpr double kEtaTol = 1e-8;
/// Outer-iteration budget per solve (pre-registered).
constexpr int kMaxIter = 20000;
/// The pre-registered ratio margin: n(1e4) <= 3 * n(100) (design note
/// section 6; kept as the pin after the first measured run, see the file
/// header).
constexpr double kRatioMargin = 3.0;

/// Amplitude of the deterministic noisy initial condition (the
/// m4.laminate_2d perturbation).
constexpr double kNoiseAmplitude = 0.3;
/// 2 pi; a local constant for the same reason as kPi.
constexpr double kTwoPi = 6.283185307179586;

}  // namespace

/**
 * \brief A single boolean gate: print on failure, count it in the caller.
 *
 * Every numeric check in this test goes through gold::check / check_le
 * (computed AND reference printed); this helper carries only the conditions
 * that have no reference value, e.g. "the solve converged" and "the default
 * operator is the discrete one".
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
 * \brief Fill the voxelised 25 % disk: kLam2 inside, lam1 outside.
 *
 * Voxel (i, j) covers [i, i+1] x [j, j+1] and is tested through its centre
 * (i + 1/2, j + 1/2). The radius is recomputed here from the area-fraction
 * definition `pi R^2 = f * Lx^2`, so the fixture cannot drift from its
 * own description.
 *
 * \param f    The voxel conductivity field (2D, kNx x kNy).
 * \param lam1 The matrix conductivity.
 * \param lam2 The inclusion conductivity.
 * \return The number of voxels assigned lam2.
 */
static int fill_disk(alouette::Field<double>& f, double lam1, double lam2) {
  const double radius =
      static_cast<double>(kNx) * std::sqrt(kContinuumFraction / kPi);
  const double r2 = radius * radius;
  int inside = 0;
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      const double dx = static_cast<double>(i) + 0.5 - kDiskCenter;
      const double dy = static_cast<double>(j) + 0.5 - kDiskCenter;
      const bool in = (dx * dx + dy * dy) <= r2;
      f.host(i, j) = in ? lam2 : lam1;
      if (in) {
        ++inside;
      }
    }
  }
  return inside;
}

/**
 * \brief Add the design note's deterministic noise to every axis' iterate.
 *
 * `gradient(a).host(i,j) += A sin(2 pi i / Nx) cos(2 pi j / Ny)` with
 * A = kNoiseAmplitude: zero mean and periodic, so it moves the iterate OFF
 * the initial guess without confounding the k = 0 bookkeeping. Call AFTER
 * set_applied_gradient, which resets the iterate to eps = E.
 *
 * \param cell The solver; its non-const gradient(axis) views are perturbed.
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
 * \brief One leg of the gate: fill a fresh disk, apply the series load,
 *        perturb, solve, and print the count and the effective entry.
 *
 * Each leg owns its own voxel field and its own ThermalCell, so the
 * contrast-10^4 solve never inherits the contrast-100 solve's iterate or
 * Anderson history: the two counts are independent measurements of the same
 * fixture family.
 *
 * The constructor call passes NO optional arguments: the gate is defined
 * against the DEFAULTS (GreenOperatorKind::WillotFD, FaceRule::HarmonicMean,
 * lambda_ref = midpoint of the extremes, use_anderson = true, i.e. AA(5)
 * with the design note's m = 5).
 *
 * \param grid       The spectral grid (shared, read-only).
 * \param lam2       The inclusion conductivity for this leg.
 * \param label      Case label for the printed line and failure messages.
 * \param iterations OUT: iterations() after this leg's solve.
 * \param lamxx      OUT: effective(0, 0) after this leg's solve.
 * \return Number of failed checks (0 on a converged solve with the discrete
 *         operator).
 */
static int run_case(const alouette::SpectralGrid& grid, double lam2,
                    const char* label, int& iterations, double& lamxx) {
  alouette::Field<double> lambda("lambda_disk", kNx, kNy);
  const int inside = fill_disk(lambda, kLam1, lam2);
  const double fraction =
      static_cast<double>(inside) / static_cast<double>(kNx * kNy);
  std::printf("\n-- disk lam2=%g (contrast %g): %d of %d voxels inside "
              "(fraction %.17g; continuum target %g)\n",
              lam2, lam2 / kLam1, inside, kNx * kNy, fraction,
              kContinuumFraction);

  alouette::homogenization::thermal::ThermalCell cell(grid, alouette::Runtime::mpi_comm(),
                                      lambda);
  const bool is_fd =
      cell.kind() == alouette::homogenization::thermal::GreenOperatorKind::WillotFD;
  std::printf("   defaults: operator=%s lambda0=%.17g (harmonic faces, "
              "AA(5))\n",
              is_fd ? "WillotFD" : "Classical", cell.lambda0());

  cell.set_applied_gradient({1.0, 0.0, 0.0});
  perturb_iterate(cell);
  const bool converged = cell.solve(kMaxIter, kEtaTol);
  iterations = cell.iterations();
  lamxx = cell.effective(0, 0);
  std::printf("   %-4s iterations=%-6d eta=%.3e effective(0,0)=%.17g "
              "converged=%s\n",
              label, iterations, cell.residual(), lamxx,
              converged ? "yes" : "no");

  int fails = 0;
  fails += check(is_fd, (std::string(label) +
                         ": the default operator must be WillotFD")
                            .c_str());
  fails += check(converged, (std::string(label) +
                             ": solve() must converge within the " +
                             std::to_string(kMaxIter) +
                             "-iteration budget at eta_tol = " +
                             std::to_string(kEtaTol))
                                .c_str());
  return fails;
}

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  int failures = 0;
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  const double radius =
      static_cast<double>(kNx) * std::sqrt(kContinuumFraction / kPi);
  std::printf("m4.contrast_1e4: 2D disk, Nx = Ny = %d, Lx = Ly = %g (h = 1), "
              "centre (%g, %g), radius = %g (area fraction %g)\n"
              "   series load E = e_x, noisy IC (A = %g), eta_tol = %g, "
              "max_iter = %d\n",
              kNx, kLx, kDiskCenter, kDiskCenter, radius, kContinuumFraction,
              kNoiseAmplitude, kEtaTol, kMaxIter);

  int n[kCaseCount] = {0, 0};
  double lamxx[kCaseCount] = {0.0, 0.0};
  for (int c = 0; c < kCaseCount; ++c) {
    failures += run_case(grid, kCaseLam2[c], kCaseLabel[c], n[c], lamxx[c]);
  }

  // The gate's criterion: the contrast-10^4 count against 3x the
  // contrast-100 count (pre-registered). n[0] cannot be 0: solve() only
  // returns after at least one iteration and the budget is 20000.
  const double ratio =
      static_cast<double>(n[1]) / static_cast<double>(n[0]);
  gold::record("contrast_1e4.n100", static_cast<double>(n[0]));
  gold::record("contrast_1e4.n1e4", static_cast<double>(n[1]));
  gold::record("disk_c100.lamxx", lamxx[0]);
  gold::record("disk_c1e4.lamxx", lamxx[1]);
  failures += gold::check_le("contrast_1e4.iter_ratio", ratio, kRatioMargin);

  std::printf("   n100=%d n1e4=%d ratio=%.6f (must be <= %g)\n", n[0], n[1],
              ratio, kRatioMargin);

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m4.contrast_1e4: %d check(s) failed\n",
                 failures);
    return 1;
  }
  std::printf("\nPASS: m4.contrast_1e4 (disk iteration count finite at "
              "contrast 1e4: n1e4/n100 = %.6f <= %g)\n",
              ratio, kRatioMargin);
  return 0;
}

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
