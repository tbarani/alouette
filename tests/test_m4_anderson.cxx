// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m4_anderson.cxx
 * \brief M4 gate `m4.anderson`: AA(m = 5) on Willot's 2D disk fixture
 *        (contrast 100) reaches the same effective conductivity as the plain
 *        direct scheme in at least 3x fewer iterations.
 * \author Tommaso Barani
 *
 * Fixture (serial, np = 1): 2D, Nx = Ny = 64, Nz = 1, Lx = Ly = 64 (h = 1), a
 * disk of radius `64 sqrt(0.25 / pi) ~ 18.0541` cells centred on grid index
 * (32, 32) -- the 25% area-fraction inclusion of Willot (2014) and the design
 * note's disk fixture. `lambda1 = 1` (matrix), `lambda2 = 100` (inclusion):
 * contrast 100. Series load `E = e_x`, a NOISY initial iterate,
 * `eta_tol = 1e-8` (Willot's own trade-off value), `max_iter = 20000`.
 *
 * Why TWO independent cells rather than one cell swept twice: `use_anderson`
 * is a CONSTRUCTION-time parameter, and `set_applied_gradient()` resets the
 * iterate AND clears the Anderson history, so a second solve on the same cell
 * can never be the plain scheme. The comparison is therefore two cells built
 * on the SAME lambda field with the SAME operator kind, face rule and
 * reference conductivity; the accelerator is the only difference. Both prints
 * lambda0 (the D4 midpoint 50.5), which is what makes the "same problem"
 * claim checkable instead of asserted.
 *
 * Why the disk at contrast 100 is a meaningful accelerator test: the plain
 * iteration's per-phase contraction factor is `|1 - lambda / lambda0|`, which
 * at the midpoint reference is `(lam_max - lam_min)/(lam_max + lam_min)`
 * = 0.9802 at contrast 100 (design note section 2). The plain scheme is
 * stable and converges -- the point of the gate is not stability but SPEED,
 * which is exactly what Anderson buys ("stability is free; speed is what
 * Anderson buys", section 2).
 *
 * The gate is the design note's section 6 `m4.anderson` row: the plan's own
 * pre-registered factor `iterations(AA) * 3 <= iterations(plain)`, both
 * solves agreeing on `lambda*(0, 0)`, and both counts printed as RECORDED
 * gold lines. The counts are recorded rather than gated against a stored
 * number: no independent reference for them exists (the literature's numbers
 * are other discretisations), and the pre-registered inequality IS the pin.
 * The `lambda*` agreement is gated at 1e-6: both runs stopped on the same
 * eta = 1e-8 monitor and the design row asks for agreement "to the solve
 * tolerance"; the measured agreement is printed at full precision, printed as
 * a GOLD line, and recorded for the close-out pinning.
 *
 * The noisy IC is the exemplar's (test_m4_laminate_2d.cxx): a zero-mean
 * periodic perturbation written AFTER `set_applied_gradient()`. For this
 * fixture it is not strictly load-bearing -- `eps = E` is NOT the disk's
 * solution, so a clean start would still iterate -- but it keeps the two
 * runs' starting point deterministic and OFF the answer, so the comparison
 * cannot depend on an accident of the fixture.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

#include "gold.h"

namespace {

/// Cells along x; the disk lives on this grid.
constexpr int kNx = 64;
/// Cells along y; the disk lives on this grid.
constexpr int kNy = 64;
/// Domain length along x (h = 1 with kNx = 64).
constexpr double kLx = 64.0;
/// Domain length along y (h = 1 with kNy = 64).
constexpr double kLy = 64.0;

/// Conductivity of the matrix (outside the disk).
constexpr double kLam1 = 1.0;
/// Conductivity of the inclusion (inside the disk); contrast = kLam2 / kLam1.
constexpr double kLam2 = 100.0;
/// The fixture's target area fraction of the inclusion: `pi r^2 = 0.25 Nx Ny`.
constexpr double kAreaFraction = 0.25;
/// pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kPi = 3.14159265358979323846;
/// The disk centre, in grid-index coordinates (the fixture's "(32, 32)").
constexpr double kDiskCenter = 32.0;

/// Convergence tolerance on the monitor eta (pre-registered by the design
/// note's `m4.anderson` row: Willot's own trade-off value).
constexpr double kEtaTol = 1e-8;
/// Outer-iteration budget per solve (pre-registered by the same row).
constexpr int kMaxIter = 20000;
/// The plan's pre-registered minimum speedup: `3 * iterations(AA)
/// <= iterations(plain)`.
constexpr double kSpeedupFactor = 3.0;
/// Relative agreement margin for lambda*(0, 0) between the two runs
/// (pre-registered; pinned at close-out from the first measured value).
constexpr double kRelTol = 1e-6;

/// Amplitude of the deterministic noisy initial condition (the exemplar's
/// value): large enough that the flat start is unmistakably off the answer.
constexpr double kNoiseAmplitude = 0.3;
/// 2 pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kTwoPi = 6.283185307179586;

/// The disk radius in cells: `Nx sqrt(0.25 / pi)`. Kept as a function rather
/// than a constexpr so the fixture's formula stays the one the design note
/// quotes; `std::sqrt` is not constexpr under our -std=c++20.
double disk_radius() {
  return static_cast<double>(kNx) * std::sqrt(kAreaFraction / kPi);
}

}  // namespace

/**
 * \brief A single boolean gate: print on failure, count it in the caller.
 *
 * Every numeric check in this test goes through gold::check / gold::check_le /
 * gold::record (computed AND reference printed); this helper carries only the
 * conditions that have no reference value, e.g. "the solve converged".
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
 * \brief Fill the Willot 2D disk fixture: matrix kLam1, inclusion kLam2.
 *
 * A cell is inclusion when its index-space distance from (32, 32) is at most
 * the radius. The radius is not voxel-aligned, so the outermost shell is
 * rounded by the `<=` test and the discretised area fraction is slightly off
 * 0.25; the test prints and records both the radius and the realised
 * fraction, so the fixture is described by what it IS on the grid.
 *
 * \param f The voxel conductivity field (2D, kNx x kNy).
 */
static void fill_disk(alouette::Field<double>& f) {
  const double radius = disk_radius();
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      const double dx = static_cast<double>(i) - kDiskCenter;
      const double dy = static_cast<double>(j) - kDiskCenter;
      f.host(i, j) = (std::sqrt(dx * dx + dy * dy) <= radius) ? kLam2 : kLam1;
    }
  }
}

/**
 * \brief Count the inclusion voxels; the realised area fraction is
 *        `count / (Nx Ny)`, printed as evidence for the fixture.
 * \param f The voxel conductivity field.
 * \return The number of cells holding kLam2.
 */
static int count_inclusion(const alouette::Field<double>& f) {
  int n = 0;
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      if (f.host(i, j) == kLam2) {
        ++n;
      }
    }
  }
  return n;
}

/**
 * \brief Add the exemplar's deterministic noise to every axis' iterate.
 *
 * `gradient(a).host(i,j) += A sin(2 pi i / Nx) cos(2 pi j / Ny)` with
 * A = kNoiseAmplitude. Zero mean and periodic, so it moves the iterate OFF
 * the flat start without disturbing the k = 0 bookkeeping. Call AFTER
 * `set_applied_gradient`, which resets the iterate to eps = E and clears the
 * Anderson history.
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
            std::sin(kTwoPi * static_cast<double>(i) / static_cast<double>(kNx)) *
            std::cos(kTwoPi * static_cast<double>(j) / static_cast<double>(kNy));
      }
    }
  }
}

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  int failures = 0;
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);

  // ---------------- the fixture -------------------------------------------
  alouette::Field<double> lambda("lambda_disk", kNx, kNy);
  fill_disk(lambda);

  const double radius = disk_radius();
  const int n_incl = count_inclusion(lambda);
  const double realised_fraction =
      static_cast<double>(n_incl) / (static_cast<double>(kNx) * kNy);

  std::printf("\n-- Willot 2D disk fixture: Nx=Ny=%d, Lx=Ly=%g, disk at "
              "(%.1f, %.1f), r=%.6f\n",
              kNx, kLx, kDiskCenter, kDiskCenter, radius);
  std::printf("   lambda1=%.1f (matrix), lambda2=%.1f (inclusion), contrast %g; "
              "load E=e_x, eta_tol=%g, max_iter=%d\n",
              kLam1, kLam2, kLam2 / kLam1, kEtaTol, kMaxIter);
  std::printf("   discretised inclusion: %d voxels, area fraction=%.6f "
              "(target %g; the radius is not voxel-aligned)\n",
              n_incl, realised_fraction, kAreaFraction);
  gold::record("m4.anderson.inclusion_area_fraction", realised_fraction);

  // ---------------- the two solvers ---------------------------------------
  // Two INDEPENDENT cells on the SAME lambda field. `use_anderson` is a
  // construction-time parameter, so one cell cannot serve both schemes; and
  // set_applied_gradient() clears the Anderson history anyway, which is why
  // sweeping a single cell twice could not yield a plain count.
  //
  // cell_aa: the shipped default -- use_anderson = true, i.e. AA(m = 5).
  alouette::homogenization::thermal::ThermalCell cell_aa(grid, alouette::Runtime::mpi_comm(),
                                         lambda);
  // cell_plain: the plain direct scheme. use_anderson is the LAST parameter,
  // so the preceding defaults are spelled out. lambda_ref stays NaN, i.e. the
  // SAME D4 midpoint of the field's extremes that the defaulted cell above
  // resolves; both cells print it below.
  alouette::homogenization::thermal::ThermalCell cell_plain(
      grid, alouette::Runtime::mpi_comm(), lambda,
      alouette::homogenization::thermal::GreenOperatorKind::WillotFD,
      alouette::homogenization::thermal::FaceRule::HarmonicMean,
      std::numeric_limits<double>::quiet_NaN(), /*use_anderson=*/false);

  // The "same problem" claim, made checkable: both cells must resolve the
  // midpoint reference `0.5 (lam_min + lam_max) = 50.5` exactly (D4).
  std::printf("   lambda0 (D4 midpoint of the extremes): AA=%.6f plain=%.6f\n",
              cell_aa.lambda0(), cell_plain.lambda0());
  failures += check(cell_aa.lambda0() == cell_plain.lambda0(),
                    "m4.anderson: both cells must share one lambda0 (the "
                    "accelerator is the only difference)");
  failures += gold::check_abs("m4.anderson.lambda0_midpoint",
                              cell_aa.lambda0(), 0.5 * (kLam1 + kLam2), 0.0);

  // ---------------- solve both, from the same noisy start ----------------
  // Order matters: set_applied_gradient() resets eps to E and clears the
  // Anderson history, so the noise must follow it. solve() then re-transforms
  // the perturbed iterate before the first monitor reading, so both runs'
  // first residual describes one and the same state.
  cell_aa.set_applied_gradient({1.0, 0.0, 0.0});
  perturb_iterate(cell_aa);
  const bool converged_aa = cell_aa.solve(kMaxIter, kEtaTol);

  cell_plain.set_applied_gradient({1.0, 0.0, 0.0});
  perturb_iterate(cell_plain);
  const bool converged_plain = cell_plain.solve(kMaxIter, kEtaTol);

  std::printf("   AA    (use_anderson=true, AA(5)): iterations=%-6d final_eta=%.6e "
              "converged=%s\n",
              cell_aa.iterations(), cell_aa.residual(),
              converged_aa ? "yes" : "no");
  std::printf("   plain (use_anderson=false)      : iterations=%-6d final_eta=%.6e "
              "converged=%s\n",
              cell_plain.iterations(), cell_plain.residual(),
              converged_plain ? "yes" : "no");

  failures += check(converged_aa,
                    "m4.anderson: the Anderson solve must converge within the "
                    "budget (eta <= 1e-8)");
  failures += check(converged_plain,
                    "m4.anderson: the plain solve must converge within the "
                    "budget (eta <= 1e-8)");
  failures += check(cell_aa.iterations() >= 1 && cell_plain.iterations() >= 1,
                    "m4.anderson: the noisy start must force at least one "
                    "iteration in each solve");

  // ---------------- the counts: recorded + the pre-registered factor -----
  const int it_aa = cell_aa.iterations();
  const int it_plain = cell_plain.iterations();
  const double speedup =
      static_cast<double>(it_plain) / static_cast<double>(it_aa);
  std::printf("   speedup: plain / AA = %d / %d = %.4f (gate: >= %g)\n",
              it_plain, it_aa, speedup, kSpeedupFactor);
  gold::record("m4.anderson.iterations_AA", static_cast<double>(it_aa));
  gold::record("m4.anderson.iterations_plain", static_cast<double>(it_plain));
  gold::record("m4.anderson.speedup_ratio", speedup);
  gold::record("m4.anderson.eta_AA", cell_aa.residual());
  gold::record("m4.anderson.eta_plain", cell_plain.residual());

  // The gate itself (design note section 6, the `m4.anderson` row). Printed
  // with BOTH full counts, so a future count drift is visible in the log even
  // though only the factor gates.
  failures += gold::check_le("m4.anderson.speedup_ge_3x",
                             kSpeedupFactor * static_cast<double>(it_aa),
                             static_cast<double>(it_plain));

  // ---------------- lambda* agreement between the two schemes -------------
  const double lam_aa = cell_aa.effective(0, 0);
  const double lam_plain = cell_plain.effective(0, 0);
  const double measured_rel =
      std::abs(lam_aa - lam_plain) / std::abs(lam_plain);
  std::printf("   lambda*(0,0): AA=%.17g plain=%.17g measured_rel=%.3e "
              "(gate <= %.0e)\n",
              lam_aa, lam_plain, measured_rel, kRelTol);
  gold::record("m4.anderson.lambda_star_measured_rel", measured_rel);
  failures += gold::check("m4.anderson.lambda_star_agreement", lam_aa,
                          lam_plain, kRelTol);

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m4.anderson: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf("\nPASS: m4.anderson (AA >= 3x faster than the direct scheme on "
              "the contrast-100 disk, same lambda*)\n");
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
