// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m4_anisotropic_monitor.cxx
 * \brief M4 gate `m4.anisotropic_monitor`: the convergence monitor must be the
 *        PHYSICAL divergence, so a solve on an anisotropic-pitch grid still
 *        reaches eta_tol -- while the old pixel-unit symbols stall AT the
 *        fixed point and burn the budget.
 * \author Tommaso Barani
 *
 * THE BUG THIS GATE COVERS. The monitor (Willot 2014's eta_1, L2 form) built
 * its per-axis residual symbols as `h_a * kb_a` -- each axis's
 * backward-difference symbol scaled by its OWN pitch. That combination is a
 * divergence only when every h is equal. The repro that motivated the fix
 * stalled at eta = 2.968e-2 AT the exact fixed point (the physical divergence
 * is 3.361e-16 there), so the solve burned its whole iteration budget and
 * reported `converged = no` while lambda* was correct. The fix is in
 * `src/thermal/GreenOperator.cxx`: the residual symbols are now the PHYSICAL
 * backward symbols `willot_kstar`, the same 1/h as the operator's own
 * symbols. At h = 1 the two forms are bit-identical (`x / 1.0 == x`), which is
 * exactly why the bug was latent: every other `m4.*` gate runs h = 1
 * isotropic. This gate is the missing cover.
 *
 * FIXTURE A -- the analytic anchors (the `m4.laminate_2d` fixture values):
 * 64 x 64, Nz = 1, with ANISOTROPIC pitches dx = 0.5, dy = 0.25 (Lx = 32,
 * Ly = 16), a two-layer voxel-aligned laminate split 50/50 at i = 32,
 * lam1 = 1, lam2 in {10, 1000}. The anchors are PITCH-INDEPENDENT because the
 * layers hold EQUAL VOXEL COUNTS. The series limit of the discrete network is
 * `N / Sum(1 / g_bond)` at a uniform bond pitch h, and the 32/32 counts make
 * the layer weights equal -- the physical thickness `32 h` cancels between
 * the two layers -- so the harmonic mean follows for any h; the parallel
 * limit weights the layers by their area, equally, so the arithmetic mean
 * follows for any h. Both references are recomputed IN THIS TEST from the
 * lambda array (same bookkeeping as the thing measured).
 *
 * FIXTURE B -- the regression teeth: the Willot disk of the m4 example
 * (`examples/12_thermal_cell`: radius `64 sqrt(0.25/pi)` at (32, 32),
 * lam1 = 1, lam2 = 100). A LAMINATE CANNOT CUT THIS REGRESSION, and that is
 * an analytic fact, not an observation. Under the series load the fixed point
 * has J_y = 0, so the monitor residual is one axis's symbol times one
 * spectral quantity and the old and new forms differ by the constant factor
 * h_x: both converge. Under the parallel load the fixed point is eps_y = 1,
 * so J_x = 0 and J_y carries no y dependence, i.e. its spectrum lives on
 * n_y = 0, where BOTH symbol forms vanish by construction. MEASURED (this
 * fixture, the fixed code): all four laminate solves converge well inside the
 * budget -- the slowest, the contrast-1000 series, needs a few hundred
 * iterations, and the records below print the exact counts -- and with the
 * old symbols they still converge. The disk's fixed point carries currents
 * in BOTH directions, where the old symbols have no reason to vanish:
 * MEASURED with the old form the disk solves stall at
 * eta = 9.40e-2 (E = e_x) and 4.75e-2 (E = e_y) after the full 2000-iteration
 * budget, while the physical form converges in ~350 and ~150 iterations. That
 * is the regression cover this gate exists for; a gate without it would pass
 * on the buggy code.
 *
 * The disk has no closed-form anchor, so it is gated on properties that are
 * defensible: convergence within the budget (the teeth), the Wiener bracket
 * `[voxel harmonic mean, voxel arithmetic mean]` recomputed from the same
 * array, and `<eps> = E` (the k = 0 bookkeeping under anisotropic pitches).
 * Its lambda* entries are printed by the bracket checks; nothing about them
 * is claimed beyond the bracket.
 *
 * Controls are pre-registered: eta_tol = 1e-10, max_iter = 2000 PER SOLVE
 * (deliberately half the repro's 20000, so the old form fails the BUDGET and
 * not merely the tolerance), relative GOLD margin 1e-8 on the laminate
 * anchors. Every solve uses the DEFAULT scheme (WillotFD, harmonic faces,
 * Anderson AA(5)) and starts from a NOISY iterate written AFTER
 * set_applied_gradient (the `m4.laminate_2d` discipline: the parallel
 * laminate's exact solution is eps = E, so a clean start passes vacuously).
 *
 * Serial (np = 1): the mean-gradient checks are local sums, which ARE the
 * global means only at one rank -- the same convention as
 * `m4.laminate_2d`, which is why that gate is registered serial too.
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

/// Cells along x; the laminate layers are voxel-aligned along this axis.
constexpr int kNx = 64;
/// Cells along y; the laminate invariant direction.
constexpr int kNy = 64;
/// x pitch of the anisotropic grid (a 2:1 pair, the repro's pitches).
constexpr double kDx = 0.5;
/// y pitch of the anisotropic grid.
constexpr double kDy = 0.25;
/// Domain length along x: `Lx = kNx * kDx = 32`.
constexpr double kLx = static_cast<double>(kNx) * kDx;
/// Domain length along y: `Ly = kNy * kDy = 16`.
constexpr double kLy = static_cast<double>(kNy) * kDy;

/// Convergence tolerance on the monitor eta (pre-registered).
constexpr double kEtaTol = 1e-10;
/// Outer-iteration budget per solve (pre-registered, deliberately half the
/// repro's 20000: the old pixel-unit monitor stalls, so it must fail the
/// BUDGET and not merely the tolerance).
constexpr int kMaxIter = 2000;
/// Relative GOLD margin for the laminate anchors (pre-registered; the
/// discrete answer is exact, so only the solve tolerance and the
/// mean-current summation remain).
constexpr double kRelTol = 1e-8;
/// Bound on |mean(eps_i) - E_i|: the k = 0 pin is exact by construction, so
/// this only has to absorb the summation roundoff.
constexpr double kMeanGradientTol = 1e-12;
/// Bound on |grid.dx - kDx| and |grid.dy - kDy|: Lx / Nx and Ly / Ny are
/// exact in binary for this fixture, so this only asserts the fixture.
constexpr double kPitchTol = 1e-15;

/// Amplitude of the deterministic noisy initial condition (the
/// `m4.laminate_2d` value): large enough that a clean start cannot be
/// mistaken for a converged solve.
constexpr double kNoiseAmplitude = 0.3;
/// pi and 2 pi; local constants because strict -std=c++20 has no M_PI.
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;

/// Two-layer laminate: voxels with i < kTwoLayerSplit get kLam1, the rest
/// get the tested lam2 (a 50/50 split, i.e. EQUAL VOXEL COUNTS).
constexpr int kTwoLayerSplit = kNx / 2;
/// Conductivity of the first (low) layer in the laminate fixture.
constexpr double kLam1 = 1.0;
/// The tested second-layer conductivities (contrasts 10 and 10^3).
constexpr int kTwoLayerCount = 2;
constexpr double kTwoLayerLam2[kTwoLayerCount] = {10.0, 1000.0};

/// The disk fixture of `examples/12_thermal_cell`: Willot's 25%-area disk,
/// radius `kNx sqrt(kDiskAreaFraction / pi)` centred at (32, 32), lam1 = 1,
/// lam2 = 100. At anisotropic pitches this index-space disk is an ellipse in
/// physical space -- stated, and irrelevant to its role here, which is the
/// two-dimensional structure of the fixed point, not the shape.
constexpr double kDiskAreaFraction = 0.25;
constexpr double kDiskCenter = 32.0;
constexpr double kDiskLam1 = 1.0;
constexpr double kDiskLam2 = 100.0;

}  // namespace

/**
 * \brief The disk radius in cells: `kNx sqrt(0.25 / pi)` (Willot's fixture).
 *
 * A function rather than a constexpr because `std::sqrt` is not constexpr
 * under -std=c++20.
 *
 * \return The radius, in cells.
 */
static double disk_radius() {
  return static_cast<double>(kNx) * std::sqrt(kDiskAreaFraction / kPi);
}

/**
 * \brief A single boolean gate: print on failure, count it in the caller.
 *
 * Every numeric check in this test goes through gold::check / check_abs /
 * check_le / record (computed AND reference printed); this helper carries
 * only the conditions that have no reference value, e.g. "the solve
 * converged".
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
 * \brief Fill a two-layer laminate: i < kTwoLayerSplit gets lam1, else lam2.
 * \param f    The voxel conductivity field (2D, kNx x kNy).
 * \param lam1 Conductivity of the first layer.
 * \param lam2 Conductivity of the second layer.
 */
static void fill_two_layer(alouette::Field<double>& f, double lam1,
                           double lam2) {
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      f.host(i, j) = (i < kTwoLayerSplit) ? lam1 : lam2;
    }
  }
}

/**
 * \brief Fill the Willot disk: cells whose centre lies within the radius of
 *        (kDiskCenter, kDiskCenter) get kDiskLam2, the rest kDiskLam1.
 *
 * The distance is measured in CELL indices (the example's convention), so at
 * anisotropic pitches the physical inclusion is an ellipse; the fixture is
 * used for the fixed point's structure, not for a shape reference.
 *
 * \param f The voxel conductivity field (2D, kNx x kNy).
 */
static void fill_disk(alouette::Field<double>& f) {
  const double r = disk_radius();
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      const double cx = static_cast<double>(i) - kDiskCenter;
      const double cy = static_cast<double>(j) - kDiskCenter;
      f.host(i, j) = (std::sqrt(cx * cx + cy * cy) <= r) ? kDiskLam2
                                                         : kDiskLam1;
    }
  }
}

/**
 * \brief Voxel-weighted harmonic mean `N / Sum(1 / lambda_voxel)`, recomputed
 *        independently from the fixture array.
 *
 * With a uniform pitch every voxel has the same volume, so this is the
 * equal-weight (series-composition) mean: the exact discrete answer for the
 * laminate's series load, and the lower Wiener bound for the disk.
 *
 * \param lambda The voxel conductivity field.
 * \return `N / Sum(1 / lambda_voxel)` over all cells of the field.
 */
static double harmonic_mean(const alouette::Field<double>& lambda) {
  double inv_sum = 0.0;
  for (int j = 0; j < lambda.extent(1); ++j) {
    for (int i = 0; i < lambda.extent(0); ++i) {
      inv_sum += 1.0 / lambda.host(i, j);
    }
  }
  const double n = static_cast<double>(lambda.extent(0)) *
                   static_cast<double>(lambda.extent(1));
  return n / inv_sum;
}

/**
 * \brief Voxel-weighted arithmetic mean `Sum(lambda_voxel) / N`, recomputed
 *        independently from the fixture array.
 *
 * The exact discrete answer for the laminate's parallel load, and the upper
 * Wiener bound for the disk.
 *
 * \param lambda The voxel conductivity field.
 * \return `Sum(lambda_voxel) / N` over all cells of the field.
 */
static double arithmetic_mean(const alouette::Field<double>& lambda) {
  double sum = 0.0;
  for (int j = 0; j < lambda.extent(1); ++j) {
    for (int i = 0; i < lambda.extent(0); ++i) {
      sum += lambda.host(i, j);
    }
  }
  const double n = static_cast<double>(lambda.extent(0)) *
                   static_cast<double>(lambda.extent(1));
  return sum / n;
}

/**
 * \brief The local mean of a field; at np = 1 this is the global mean.
 * \param f The field (a local slab).
 * \return The arithmetic mean of the local entries.
 */
static double mean_of(const alouette::Field<double>& f) {
  double sum = 0.0;
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      sum += f.host(i, j);
    }
  }
  const double n = static_cast<double>(f.extent(0)) *
                   static_cast<double>(f.extent(1));
  return sum / n;
}

/**
 * \brief Add the deterministic noise to every axis' iterate.
 *
 * `gradient(a).host(i,j) += A sin(2 pi i / Nx) cos(2 pi j / Ny)` with
 * A = kNoiseAmplitude. Zero mean and periodic, so it moves the iterate OFF
 * the answer without confounding the k = 0 bookkeeping measured separately.
 * Call AFTER set_applied_gradient, which resets the iterate to eps = E.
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
 * \brief Apply a unit load, perturb the iterate, solve to tolerance, and
 *        record the outcome.
 *
 * Order matters: set_applied_gradient resets eps to E and clears the Anderson
 * history, so the noise must follow it. The noisy-start discipline is the
 * point here too: a solve that never iterated would not exercise the monitor,
 * and the budget check below is what cuts the pixel-unit regression on the
 * disk. The eta and iteration count of the final state are RECORDED (not
 * gated) so a run logs what it actually did -- the old-form comparison reads
 * these lines.
 *
 * \param cell  The solver (constructed; the load column is written in place).
 * \param E     The applied unit load.
 * \param label Case label for the printed line, the GOLD record names and the
 *              failure messages.
 * \return Number of failed checks (0 on a converged solve that iterated).
 */
static int load_solve_noisy(alouette::homogenization::thermal::ThermalCell& cell,
                            const std::array<double, 3>& E,
                            const std::string& label) {
  cell.set_applied_gradient(E);
  perturb_iterate(cell);
  const bool converged = cell.solve(kMaxIter, kEtaTol);
  std::printf("   %-28s iterations=%-5d eta=%.3e converged=%s\n",
              label.c_str(), cell.iterations(), cell.residual(),
              converged ? "yes" : "no");
  gold::record((label + ".eta").c_str(), cell.residual());
  gold::record((label + ".iterations").c_str(),
               static_cast<double>(cell.iterations()));
  int fails = 0;
  fails += check(converged,
                 (label + ": solve() must reach eta_tol within the "
                          "2000-iteration budget (the pixel-unit monitor "
                          "stalls here)")
                     .c_str());
  fails += check(cell.iterations() >= 1,
                 (label + ": the noisy start must force at least one "
                          "iteration")
                     .c_str());
  return fails;
}

/**
 * \brief The k = 0 bookkeeping check for one applied unit load: the mean of
 *        the iterate along each axis must equal that load's component.
 *
 * The E-mode pin sets `eps_hat(0,0) = Ntot * E` after every operator
 * application, so `<eps_i> = E_i` holds to roundoff REGARDLESS of the pitch
 * (the DC value of a real field is `eps_hat(0,0) / Ntot`). At np = 1 the
 * local direct sum IS the global mean, which is why this gate is serial.
 *
 * \param label      Case label for the GOLD names and the printed line.
 * \param cell       The solver, after its solve().
 * \param expected_x The applied load's x component.
 * \param expected_y The applied load's y component.
 * \return Number of failed checks.
 */
static int check_mean_gradient(const std::string& label,
                               const alouette::homogenization::thermal::ThermalCell& cell,
                               double expected_x, double expected_y) {
  const double mean_x = mean_of(cell.gradient(0));
  const double mean_y = mean_of(cell.gradient(1));
  std::printf("   %-28s mean-gradient: <eps_0>=%.17g <eps_1>=%.17g\n",
              label.c_str(), mean_x, mean_y);
  int fails = 0;
  fails += gold::check_abs((label + ".mean_eps_x").c_str(), mean_x,
                           expected_x, kMeanGradientTol);
  fails += gold::check_abs((label + ".mean_eps_y").c_str(), mean_y,
                           expected_y, kMeanGradientTol);
  return fails;
}

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  int failures = 0;

  // The grid takes LENGTHS; the pitches follow from them (dx = Lx / Nx).
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  std::printf("m4.anisotropic_monitor: %dx%d, Nz = 1, dx = %.17g, dy = "
              "%.17g (a 2:1 pair), np = 1\n",
              kNx, kNy, grid.dx, grid.dy);
  failures += gold::check_abs("aniso.grid_dx", grid.dx, kDx, kPitchTol);
  failures += gold::check_abs("aniso.grid_dy", grid.dy, kDy, kPitchTol);

  // ------------- fixture A: two-layer laminate (2 contrasts) --------------
  for (int c = 0; c < kTwoLayerCount; ++c) {
    const double lam2 = kTwoLayerLam2[c];
    alouette::Field<double> lambda("lambda_2layer", kNx, kNy);
    fill_two_layer(lambda, kLam1, lam2);
    const double ref_harmonic = harmonic_mean(lambda);
    const double ref_arithmetic = arithmetic_mean(lambda);

    char fixture[64];
    std::snprintf(fixture, sizeof(fixture), "two-layer lam2=%g", lam2);
    char sample[64];
    std::snprintf(sample, sizeof(sample), "lam2x%g", lam2);
    const std::string tag(sample);

    std::printf("\n-- %s, 50/50 split at i = %d (dx = %.17g, dy = %.17g, "
                "np = 1)\n",
                fixture, kTwoLayerSplit, grid.dx, grid.dy);
    std::printf("   references from the voxel array (equal voxel counts -> "
                "pitch-independent): harmonic=%.17g arithmetic=%.17g\n",
                ref_harmonic, ref_arithmetic);

    alouette::homogenization::thermal::ThermalCell cell(grid, alouette::Runtime::mpi_comm(),
                                        lambda);

    // SERIES: layers normal to x, load along x -> the harmonic mean.
    failures += load_solve_noisy(cell, {1.0, 0.0, 0.0}, tag + ".series");
    failures += gold::check((tag + ".series_lamxx").c_str(),
                            cell.effective(0, 0), ref_harmonic, kRelTol);

    // k = 0 bookkeeping under anisotropic pitches (the m4.mean_gradient gate
    // in miniature), after the first solve: the mean of eps_i is E_i to
    // roundoff. E = e_x here.
    if (c == 0) {
      failures += check_mean_gradient(tag, cell, 1.0, 0.0);
    }

    // PARALLEL: layers tangent to the load, load along y -> arithmetic mean.
    failures += load_solve_noisy(cell, {0.0, 1.0, 0.0}, tag + ".parallel");
    failures += gold::check((tag + ".parallel_lamyy").c_str(),
                            cell.effective(1, 1), ref_arithmetic, kRelTol);
  }

  // ------------- fixture B: the Willot disk (the regression teeth) --------
  {
    alouette::Field<double> lambda("lambda_disk", kNx, kNy);
    fill_disk(lambda);
    int n_incl = 0;
    for (int j = 0; j < kNy; ++j) {
      for (int i = 0; i < kNx; ++i) {
        if (lambda.host(i, j) == kDiskLam2) {
          ++n_incl;
        }
      }
    }
    const double ref_harmonic = harmonic_mean(lambda);
    const double ref_arithmetic = arithmetic_mean(lambda);

    std::printf("\n-- Willot disk, r = %.6f cells at (%.0f, %.0f), lam1 = %g, "
                "lam2 = %g (contrast %g)\n",
                disk_radius(), kDiskCenter, kDiskCenter, kDiskLam1, kDiskLam2,
                kDiskLam2 / kDiskLam1);
    std::printf("   inclusions %d / %d (fraction %.17g); Wiener bracket from "
                "the voxel array: harmonic=%.17g arithmetic=%.17g\n",
                n_incl, kNx * kNy,
                static_cast<double>(n_incl) /
                    (static_cast<double>(kNx) * static_cast<double>(kNy)),
                ref_harmonic, ref_arithmetic);
    std::printf("   the teeth: with the OLD pixel-unit symbols these two "
                "solves stall (~9.4e-2 / ~4.7e-2) and fail the budget\n");

    alouette::homogenization::thermal::ThermalCell cell(grid, alouette::Runtime::mpi_comm(),
                                        lambda);

    // Load along x. The disk's fixed point carries currents in BOTH
    // directions, which is what makes the old symbols stall here.
    //
    // The reference is the WIENER bracket of the voxel array, not the 2D
    // Hashin-Shtrikman one of the isotropic example: at dx != dy the
    // index-space disk is an ELLIPSE, an anisotropic arrangement whose
    // diagonal entries the isotropic HS bounds do not bracket (measured:
    // lambda*_yy sits just under the isotropic HS-). The Wiener bracket holds
    // for any geometry, and both references are recomputed from the same
    // array the solve consumed.
    failures += load_solve_noisy(cell, {1.0, 0.0, 0.0}, "disk.ex");
    failures += check_mean_gradient("disk.ex", cell, 1.0, 0.0);
    failures += gold::check_le("disk.lamxx_le_wiener_hi", cell.effective(0, 0),
                               ref_arithmetic);
    failures += gold::check_le("disk.wiener_lo_le_lamxx", ref_harmonic,
                               cell.effective(0, 0));

    // Load along y.
    failures += load_solve_noisy(cell, {0.0, 1.0, 0.0}, "disk.ey");
    failures += check_mean_gradient("disk.ey", cell, 0.0, 1.0);
    failures += gold::check_le("disk.lamyy_le_wiener_hi", cell.effective(1, 1),
                               ref_arithmetic);
    failures += gold::check_le("disk.wiener_lo_le_lamyy", ref_harmonic,
                               cell.effective(1, 1));
  }

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m4.anisotropic_monitor: %d check(s) failed\n",
                 failures);
    return 1;
  }
  std::printf("\nPASS: m4.anisotropic_monitor (the monitor is the physical "
              "divergence: anisotropic solves converge, and the disk cuts the "
              "pixel-unit regression)\n");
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
