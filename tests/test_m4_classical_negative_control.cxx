// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m4_classical_negative_control.cxx
 * \brief M4 gate `m4.classical_negative_control`: the PLAIN classical
 *        (Moulinec--Suquet) Green operator must NOT reach the convergence
 *        tolerance at contrast 10^4 within 3x the discrete Willot budget.
 * \author Tommaso Barani
 *
 * Fixture (serial, np = 1): Willot's 2D disk, Nx = Ny = 64, Nz = 1,
 * Lx = Ly = 64 (h = 1), disk centred at (32, 32) with radius
 * `64 sqrt(0.25 / pi)` (a 25 % area fraction, Willot's fixture), matrix
 * lam1 = 1, series load E = {1, 0, 0}, and the same deterministic noisy
 * initial iterate the laminate gate uses (the solve must FIND the fixed
 * point, not start on it).
 *
 * The controls are pre-registered by docs/DESIGN_M4_HOMOGENIZATION.md
 * section 6 (the `m4.classical_negative_control` row): eta_tol = 1e-8; the
 * budget is measured, not invented -- first the DEFAULT solver (WillotFD +
 * AA(5)) solves at contrast 10^4 with max_iter = 20000, and its iteration
 * count `n_fd` becomes the yardstick; the negative control then gets
 * `max_iter = 3 * n_fd` and must FAIL to reach eta_tol inside it.
 *
 * Why this gate exists: docs/DESIGN_M4_HOMOGENIZATION.md section 1, item 3
 * records Willot's measurement -- on this fixture family, at contrast
 * 2e3, the direct scheme needs 15 621 iterations with the CONTINUOUS
 * operator and 46 with the DISCRETE one (both with their optimal
 * reference). The classical operator is the whole point of the M4 design
 * note being read as "Willot HEX1, not Moulinec--Suquet"; a negative
 * control with teeth is how that preference stops being an opinion.
 *
 * What the criterion is, precisely: "fails to reach the tolerance within
 * the budget". STALL (the monitor floors above eta_tol) and DIVERGENCE
 * (the iterate runs away to inf / nan) both count as a pass -- the design
 * note's own risk item says so. The iterate going non-finite is EXPECTED
 * here and must not crash; solve() has no non-finite throw, it simply
 * cannot report `eta <= eta_tol`, so `solve(...) == false`.
 *
 * RECORDED, not gated (the design note's "classical operator's iteration
 * counts at every contrast" clause):
 *   (a) the plain classical scheme at contrast 100, max_iter = 20000;
 *   (b) classical + AA(5) at contrast 10^4, same `3 * n_fd` budget.
 * If accelerated classical DID converge there, that is a finding to
 * report beside the gate, not a gate failure: the pre-registered claim is
 * about the PLAIN scheme (`use_anderson = false`). Nothing in this test
 * gates any of the recorded numbers.
 *
 * The disk is filled by CELL-CENTRE distance: a voxel is inside when
 * `(i + 0.5 - 32)^2 + (j + 0.5 - 32)^2 <= r^2` (cell centres at i + 0.5,
 * centre at (32.0, 32.0)), which is mirror-symmetric about x = 32 and
 * y = 32. The measured area fraction is printed beside the nominal 25 %
 * so the discretised fixture is on the record.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/thermal/GreenOperator.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

namespace {

/// Cells along x.
constexpr int kNx = 64;
/// Cells along y.
constexpr int kNy = 64;
/// Domain length along x (h = 1 with kNx = 64).
constexpr double kLx = 64.0;
/// Domain length along y (h = 1 with kNy = 64).
constexpr double kLy = 64.0;
static_assert(kLx == static_cast<double>(kNx) && kLy == static_cast<double>(kNy),
              "the disk fixture is defined at h = 1");

/// The nominal disk area fraction (Willot's fixture).
constexpr double kNominalAreaFraction = 0.25;
/// sqrt(pi) as a literal: strict -std=c++20 has no constexpr std::sqrt.
constexpr double kSqrtPi = 1.77245385090551602729;
/// The disk radius: `64 sqrt(0.25 / pi)` = `64 * 0.5 / sqrt(pi)` ~ 18.05395,
/// i.e. a 25 % area fraction on the 64 x 64 cell.
constexpr double kDiskRadius = static_cast<double>(kNx) * 0.5 / kSqrtPi;
static_assert(kDiskRadius > 18.05 && kDiskRadius < 18.06,
              "radius must be 64 sqrt(0.25/pi) ~ 18.05395");
/// The disk centre, in physical coordinates (cell centres sit at i + 0.5).
constexpr double kDiskCx = 32.0;
/// The disk centre, along y.
constexpr double kDiskCy = 32.0;

/// Convergence tolerance on the monitor eta (pre-registered, section 6).
constexpr double kEtaTol = 1e-8;
/// The FD budget for the yardstick run (pre-registered).
constexpr int kMaxIterFd = 20000;
/// The negative control's budget multiplier (pre-registered: 3x).
constexpr int kClassicalBudgetFactor = 3;
/// The recorded classical run's budget at contrast 100.
constexpr int kMaxIterClassicalLow = 20000;

/// Matrix conductivity.
constexpr double kLam1 = 1.0;
/// The gated contrast 10^4 (inclusion / matrix).
constexpr double kLam2High = 10000.0;
/// The recorded contrast 10^2.
constexpr double kLam2Low = 100.0;

/// Amplitude of the deterministic noisy initial condition (as in the
/// laminate gate): large enough that a clean start cannot be mistaken for
/// a converged solve.
constexpr double kNoiseAmplitude = 0.3;
/// 2 pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kTwoPi = 6.283185307179586;

}  // namespace

/**
 * \brief A single boolean gate: print on failure, count it in the caller.
 *
 * The recorded observations never go through this helper -- only the two
 * pre-registered criteria (the FD solve converges; the classical plain
 * solve does not).
 *
 * \param ok   The condition under test.
 * \param what Human-readable description of the condition.
 * \return 0 if the check passed, 1 otherwise, so callers can sum failures.
 */
static int check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    return 1;
  }
  return 0;
}

/**
 * \brief Fill the disk fixture: cells whose centre lies within the radius
 *        get `inclusion_lambda`, the rest get `matrix_lambda`.
 *
 * \param f                The voxel conductivity field (2D, kNx x kNy).
 * \param matrix_lambda    Conductivity outside the disk.
 * \param inclusion_lambda Conductivity inside the disk.
 * \return The measured area fraction (the disk voxel count over Nx * Ny),
 *         printed by the caller so the discretised fixture is on record.
 */
static double fill_disk(alouette::Field<double>& f, double matrix_lambda,
                        double inclusion_lambda) {
  const double r2 = kDiskRadius * kDiskRadius;
  long inside = 0;
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      const double dx = (static_cast<double>(i) + 0.5) - kDiskCx;
      const double dy = (static_cast<double>(j) + 0.5) - kDiskCy;
      const bool is_inclusion = (dx * dx + dy * dy) <= r2;
      f.host(i, j) = is_inclusion ? inclusion_lambda : matrix_lambda;
      if (is_inclusion) {
        ++inside;
      }
    }
  }
  return static_cast<double>(inside) /
         (static_cast<double>(f.extent(0)) * static_cast<double>(f.extent(1)));
}

/**
 * \brief Add the deterministic noise to every axis' iterate.
 *
 * `gradient(a).host(i,j) += A sin(2 pi i / Nx) cos(2 pi j / Ny)` with
 * A = kNoiseAmplitude. Zero mean and periodic, so it moves the iterate OFF
 * the fixed point without confounding the k = 0 bookkeeping. Call AFTER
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
 * \brief Print one run's iterations, final eta and converged flag.
 *
 * Full precision (`%.17g`), because these numbers are the gate's evidence:
 * a recorded observation that cannot be compared with the next measurement
 * digit for digit is not a record. The final eta's finiteness is printed
 * too -- the design note expects the classical iterate to stall or run
 * away, and the two look the same in a converged flag.
 *
 * \param cell      The solver, after its solve() returned.
 * \param label     Case label for the printed line.
 * \param budget    The max_iter handed to solve() (printed beside the
 *                  count so the reader can see how much budget was left).
 * \param converged The return value of solve(), as run by the caller.
 */
static void print_run(const alouette::homogenization::thermal::ThermalCell& cell,
                      const std::string& label, int budget, bool converged) {
  std::printf("   %-26s iterations=%-6d budget=%-6d eta=%.17g "
              "converged=%s (final eta is %s)\n",
              label.c_str(), cell.iterations(), budget, cell.residual(),
              converged ? "YES" : "no",
              std::isfinite(cell.residual()) ? "finite" : "NOT finite");
}

/// Label of the yardstick run, used in messages and the summary block.
constexpr const char* kFdLabel = "WillotFD+AA(5) 1e4";
/// Label of the gated negative-control run (the summary block's key).
constexpr const char* kClassicalPlainLabel = "Classical plain 1e4";
/// Label of the recorded (not gated) classical+AA run at contrast 1e4.
constexpr const char* kClassicalAaLabel = "Classical+AA(5) 1e4";
/// Label of the recorded (not gated) contrast-100 classical run.
constexpr const char* kClassicalLowLabel = "Classical plain 1e2";

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any pre-registered check failed.
 */
static int run() {
  int failures = 0;
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  void* const comm = alouette::Runtime::mpi_comm();

  alouette::Field<double> lambda_high("lambda_disk_1e4", kNx, kNy);
  const double area_high = fill_disk(lambda_high, kLam1, kLam2High);
  alouette::Field<double> lambda_low("lambda_disk_1e2", kNx, kNy);
  const double area_low = fill_disk(lambda_low, kLam1, kLam2Low);

  std::printf("m4.classical_negative_control -- Willot's 2D disk, "
              "Nx=Ny=%d, h=1, np=1\n", kNx);
  std::printf("   fixture: centre=(%.17g, %.17g) radius=%.17g "
              "(nominal area %.17g), series load E={1,0,0}, eta_tol=%.17g\n",
              kDiskCx, kDiskCy, kDiskRadius, kNominalAreaFraction, kEtaTol);
  std::printf("   measured area fractions: 1e4 -> %.17g, 1e2 -> %.17g\n",
              area_high, area_low);
  std::printf("   literature mirror (design note section 1, item 3): on this "
              "fixture family at contrast 2e3 the direct scheme measured "
              "15621 iterations (continuous operator) vs 46 (discrete)\n");

  const std::array<double, 3> kSeriesLoad = {1.0, 0.0, 0.0};

  // ---- 1. the yardstick budget: the DEFAULT solver (WillotFD + AA(5)) ----
  std::printf("\n[1] the budget: DEFAULT solver (WillotFD + AA(5)), "
              "contrast %g, max_iter=%d\n", kLam2High, kMaxIterFd);
  alouette::homogenization::thermal::ThermalCell fd(grid, comm, lambda_high);
  std::printf("   lambda_ref (midpoint of the field's extremes) = %.17g\n",
              fd.lambda0());
  fd.set_applied_gradient(kSeriesLoad);
  perturb_iterate(fd);
  const bool fd_ok = fd.solve(kMaxIterFd, kEtaTol);
  const int n_fd = fd.iterations();
  std::printf("   n_fd = iterations() = %d\n", n_fd);
  print_run(fd, kFdLabel, kMaxIterFd, fd_ok);
  failures += check(
      fd_ok,
      "the DEFAULT solver (WillotFD + AA(5)) must converge at contrast 1e4 "
      "within kMaxIterFd -- its count defines the negative control's budget");

  const int classical_budget = kClassicalBudgetFactor * n_fd;

  // ---- 2. THE NEGATIVE CONTROL: the PLAIN classical scheme --------------
  // The pre-registered wording is the PLAIN direct scheme: Classical with
  // use_anderson = false. Conceding 3x the discrete budget isolates the
  // operator, not the accelerator.
  std::printf("\n[2] NEGATIVE CONTROL: GreenOperatorKind::Classical, "
              "use_anderson=false, contrast %g, max_iter=3*n_fd=%d\n",
              kLam2High, classical_budget);
  alouette::homogenization::thermal::ThermalCell classical_plain(
      grid, comm, lambda_high,
      alouette::homogenization::thermal::GreenOperatorKind::Classical,
      alouette::homogenization::thermal::FaceRule::HarmonicMean,
      std::numeric_limits<double>::quiet_NaN(), false);
  classical_plain.set_applied_gradient(kSeriesLoad);
  perturb_iterate(classical_plain);
  const bool classical_plain_ok =
      classical_plain.solve(classical_budget, kEtaTol);
  print_run(classical_plain, kClassicalPlainLabel, classical_budget,
            classical_plain_ok);
  failures += check(
      !classical_plain_ok,
      "the PLAIN classical scheme must NOT reach eta_tol within 3*n_fd "
      "(stall or divergence both count as a pass)");

  // ---- 3a. RECORDED: Classical + AA(5) at contrast 1e4, same budget -----
  std::printf("\n[3a] RECORDED (not gated): Classical + AA(5), contrast %g, "
              "max_iter=3*n_fd=%d\n", kLam2High, classical_budget);
  alouette::homogenization::thermal::ThermalCell classical_aa(
      grid, comm, lambda_high,
      alouette::homogenization::thermal::GreenOperatorKind::Classical,
      alouette::homogenization::thermal::FaceRule::HarmonicMean,
      std::numeric_limits<double>::quiet_NaN(), true);
  classical_aa.set_applied_gradient(kSeriesLoad);
  perturb_iterate(classical_aa);
  const bool classical_aa_ok = classical_aa.solve(classical_budget, kEtaTol);
  print_run(classical_aa, kClassicalAaLabel, classical_budget, classical_aa_ok);
  if (classical_aa_ok) {
    std::printf("   FINDING (recorded, not a gate failure): accelerated "
                "classical CONVERGED here; the gate's claim is about the "
                "plain scheme only\n");
  }

  // ---- 3b. RECORDED: the plain classical scheme at contrast 1e2 ---------
  std::printf("\n[3b] RECORDED (not gated): Classical plain, contrast %g, "
              "max_iter=%d\n", kLam2Low, kMaxIterClassicalLow);
  alouette::homogenization::thermal::ThermalCell classical_low(
      grid, comm, lambda_low,
      alouette::homogenization::thermal::GreenOperatorKind::Classical,
      alouette::homogenization::thermal::FaceRule::HarmonicMean,
      std::numeric_limits<double>::quiet_NaN(), false);
  classical_low.set_applied_gradient(kSeriesLoad);
  perturb_iterate(classical_low);
  const bool classical_low_ok =
      classical_low.solve(kMaxIterClassicalLow, kEtaTol);
  print_run(classical_low, kClassicalLowLabel, kMaxIterClassicalLow,
            classical_low_ok);

  // ---- summary: every recorded number, at full precision ----------------
  std::printf("\n-- recorded observations (full precision) --\n");
  std::printf("   n_fd (WillotFD+AA 1e4)          = %d\n", n_fd);
  std::printf("   classical budget (3 * n_fd)      = %d\n", classical_budget);
  std::printf("   Classical plain 1e4: iterations=%d eta=%.17g "
              "converged=%s\n",
              classical_plain.iterations(), classical_plain.residual(),
              classical_plain_ok ? "yes" : "no");
  std::printf("   Classical+AA(5) 1e4: iterations=%d eta=%.17g "
              "converged=%s\n",
              classical_aa.iterations(), classical_aa.residual(),
              classical_aa_ok ? "yes" : "no");
  std::printf("   Classical plain 1e2: iterations=%d eta=%.17g "
              "converged=%s\n",
              classical_low.iterations(), classical_low.residual(),
              classical_low_ok ? "yes" : "no");
  std::printf("   WillotFD+AA(5) 1e4:  iterations=%d eta=%.17g "
              "converged=%s\n",
              fd.iterations(), fd.residual(), fd_ok ? "yes" : "no");

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m4.classical_negative_control: %d check(s) "
                         "failed\n", failures);
    return 1;
  }
  std::printf("\nPASS: m4.classical_negative_control (the plain classical "
              "scheme stalls or diverges where WillotFD converges)\n");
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
