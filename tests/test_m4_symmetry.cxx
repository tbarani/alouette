// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m4_symmetry.cxx
 * \brief M4 gate `m4.symmetry`: the computed effective-conductivity matrix
 *        is symmetric to the solve's own residual bound -- the asymmetry
 *        between the cross terms is a RESIDUAL effect, not a roundoff one.
 * \author Tommaso Barani
 *
 * Fixture (serial, np = 1): Willot's 2D disk inclusion at 25 % area
 * fraction. Nx = Ny = 64, Lx = Ly = 64 (h = 1), disk centred (32, 32) with
 * radius `64 sqrt(0.25/pi)`, matrix lambda1 = 1.0 and inclusion
 * lambda2 = 100.0 (contrast 100). Cells are centred at (i + 0.5, j + 0.5),
 * so the domain [0, 64] x [0, 64] has its geometric centre exactly at the
 * prescribed (32, 32). The solve controls are pre-registered by
 * docs/DESIGN_M4_HOMOGENIZATION.md section 6 (the `m4.symmetry` row):
 * eta_tol = 1e-8, max_iter = 20000, symmetry constant C = 10.
 *
 * Why symmetry, and why its tolerance is tied to eta: ThermalCell's face
 * network is a symmetric conductance matrix, so the EXACT discrete response
 * lambda* is symmetric (design note section 3(d), self-adjointness). The
 * fixed-point iteration converges TO that exact discrete fixed point, so the
 * asymmetry left in the computed lambda* is set by how far the last iterate
 * still is from the fixed point -- the residual monitor eta -- not by
 * floating-point roundoff. The gate is
 *
 * \verbatim
 *   |lam_yx - lam_xy| <= C * eta_final * lambda2 ,
 * \endverbatim
 *
 * with C = 10 pre-registered (the named constant kSymmetryC) and pinned
 * AFTER MEASUREMENT, as design note sections 6 and 8 require ("the symmetry
 * constant C is mine; the first measured run pins each, and the pinning is
 * recorded where the gate is defined"). This test prints the measured ratio
 * `|lam_yx - lam_xy| / (eta_final * lambda2)` at full precision beside the
 * gate limit, so that pinning can be recorded in this header after the first
 * run. Every reported quantity -- the four lambda* entries, the asymmetry,
 * eta_final, the ratio -- is printed with `%.17g`.
 *
 * The sweep is the documented protocol: solve() writes ONE column of the
 * lambda* matrix (the applied load's axis), so the 2x2 matrix is assembled
 * from two loads, E = e_x then E = e_y, each starting from a NOISY iterate
 * (the exemplar's helper, tests/test_m4_laminate_2d.cxx; the design note's
 * rule for every M4 gate is that the iteration must FIND the equilibrium
 * rather than start on it). eta_final is the LAST solve's residual(), which
 * is the one the gate consumes.
 *
 * RECORDED, not gated: the fixture's x/y anisotropy
 * `|lam_xx - lam_yy| / lam_xx`. The rasterised disk is not the continuum
 * disk, so its discrete effective tensor need not be isotropic; that number
 * is a property of the fixture's raster rule, not of the solver, and a
 * different raster rule is a different fixture -- hence record, never
 * compare. For THIS raster the radius test is symmetric when i and j are
 * swapped and the centre sits on the diagonal, so the exact discrete
 * response is transpose-symmetric and the printed number is a second,
 * independent read-out of the same convergence the gate above measures.
 *
 * Registered serial (np = 1), like the laminate gate: the fixture field is
 * the whole 64 x 64 voxel grid, which is this rank's slab only at np = 1; at
 * np > 1 the constructor refuses the shape loudly instead of misindexing
 * silently. Cross-rank behaviour is the `m4.rank_invariance_*` gates' job.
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

/// Cells along x (the fast axis) of the square cell.
constexpr int kNx = 64;
/// Cells along y of the square cell.
constexpr int kNy = 64;
/// Domain length along x; with 64 cells this gives h = 1.
constexpr double kLx = 64.0;
/// Domain length along y; with 64 cells this gives h = 1.
constexpr double kLy = 64.0;

/// Convergence tolerance on the monitor eta (pre-registered; design note
/// section 6, the `m4.symmetry` row).
constexpr double kEtaTol = 1e-8;
/// Outer-iteration budget per solve (pre-registered).
constexpr int kMaxIter = 20000;
/// The symmetry constant C: pre-registered at 10 and PINNED AFTER the first
/// measured run (design note sections 6 and 8). Always used by name.
constexpr double kSymmetryC = 10.0;

/// Amplitude of the deterministic noisy initial condition (design note
/// section 6): large enough that a clean start cannot be mistaken for a
/// converged solve.
constexpr double kNoiseAmplitude = 0.3;
/// 2 pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kTwoPi = 6.283185307179586;

/// Matrix conductivity (outside the disk).
constexpr double kLam1 = 1.0;
/// Inclusion conductivity; kLam2 / kLam1 is the contrast-100 fixture.
constexpr double kLam2 = 100.0;

/// The disk centre. Cells are centred at (i + 0.5, j + 0.5), so the domain
/// [0, kLx] x [0, kLy] has its geometric centre exactly here.
constexpr double kDiskCenter = 32.0;
/// The disk's nominal area fraction (Willot's 25 % fixture).
constexpr double kDiskAreaFraction = 0.25;
/// pi; std::sqrt is not usable in a constant expression here, so the radius
/// is computed at run time from these named constants.
constexpr double kPi = 3.141592653589793;

}  // namespace

/**
 * \brief A single boolean gate: print on failure, count it in the caller.
 *
 * Every numeric check in this test goes through the gold::* helpers
 * (computed AND limit/reference printed); this helper carries only the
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
 * \brief Fill the voxel conductivity with the 25 % disk inclusion.
 *
 * The raster rule: a voxel is inclusion iff its centre (i + 0.5, j + 0.5)
 * lies within `radius` of (kDiskCenter, kDiskCenter), with
 * `radius = kLx * sqrt(kDiskAreaFraction / pi)`. With h = 1 the domain is
 * [0, 64] x [0, 64] and the prescribed centre (32, 32) IS the geometric
 * centre of the cell-centre lattice. The rule is symmetric under swapping i
 * and j and under either axis flip, so the discrete fixture is exactly
 * transpose-symmetric and exactly 4-fold symmetric -- the property the
 * anisotropy record at the end of run() reads.
 *
 * \param f The voxel conductivity field (2D, kNx x kNy).
 * \return The number of voxels marked as the inclusion (fixture evidence).
 */
static int fill_disk(alouette::Field<double>& f) {
  const double radius = kLx * std::sqrt(kDiskAreaFraction / kPi);
  const double r2 = radius * radius;
  int included = 0;
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      const double dx = (static_cast<double>(i) + 0.5) - kDiskCenter;
      const double dy = (static_cast<double>(j) + 0.5) - kDiskCenter;
      if (dx * dx + dy * dy <= r2) {
        f.host(i, j) = kLam2;
        ++included;
      } else {
        f.host(i, j) = kLam1;
      }
    }
  }
  return included;
}

/**
 * \brief Add the design note's deterministic noise to every axis' iterate.
 *
 * `gradient(a).host(i,j) += A sin(2 pi i / Nx) cos(2 pi j / Ny)` with
 * A = kNoiseAmplitude. Zero mean and periodic, so it moves the iterate OFF
 * the equilibrium without confounding the k = 0 bookkeeping measured
 * elsewhere. Call AFTER set_applied_gradient, which resets the iterate to
 * eps = E.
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
 * \brief Apply a unit load, perturb the iterate, and solve to tolerance.
 *
 * Order matters: set_applied_gradient resets eps to E and clears the
 * Anderson history, so the noise must follow it. The noisy start is what
 * forces the iteration to FIND the solution rather than start on it (design
 * note section 6's rule for every M4 gate).
 *
 * \param cell  The solver (constructed; the load's matrix column is written
 *              in place by solve()).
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
 * \brief Test body: fill the disk fixture, sweep the two unit loads, gate the
 *        cross-term asymmetry, record the fixture's anisotropy.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  int failures = 0;
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);

  alouette::Field<double> lambda("lambda_disk", kNx, kNy);
  const int n_included = fill_disk(lambda);
  const double disk_radius = kLx * std::sqrt(kDiskAreaFraction / kPi);
  const double area_fraction =
      static_cast<double>(n_included) /
      (static_cast<double>(kNx) * static_cast<double>(kNy));

  std::printf("\n-- 2D disk inclusion, 25 %% nominal (np = 1, h = 1)\n");
  std::printf("   radius=%.17g centre=(%.17g, %.17g) lam1=%g (matrix) "
              "lam2=%g (inclusion) contrast=%g\n",
              disk_radius, kDiskCenter, kDiskCenter, kLam1, kLam2,
              kLam2 / kLam1);
  std::printf("   rasterised: %d/%d voxels inside = %.17g area fraction\n",
              n_included, kNx * kNy, area_fraction);

  alouette::homogenization::thermal::ThermalCell cell(grid, alouette::Runtime::mpi_comm(),
                                      lambda);

  // ---- load 1: E = e_x; solve() writes column 0 of the lambda* matrix ----
  failures += load_solve_noisy(cell, {1.0, 0.0, 0.0}, "disk E=e_x");
  const double lam_xx = cell.effective(0, 0);
  const double lam_yx = cell.effective(1, 0);

  // ---- load 2: E = e_y; solve() writes column 1 --------------------------
  failures += load_solve_noisy(cell, {0.0, 1.0, 0.0}, "disk E=e_y");
  const double lam_xy = cell.effective(0, 1);
  const double lam_yy = cell.effective(1, 1);
  const double eta_final = cell.residual();  // the LAST solve's monitor

  const double asymmetry = std::abs(lam_yx - lam_xy);
  const double gate_limit = kSymmetryC * eta_final * kLam2;
  const double ratio = asymmetry / (eta_final * kLam2);
  const double anisotropy = std::abs(lam_xx - lam_yy) / lam_xx;

  // Full-precision readout: these are the first-run numbers the design note's
  // section 8 pinning of C consumes.
  std::printf("\n   lambda* entries (row i = <J_i>, column j = load e_j):\n");
  std::printf("     lam_xx = %.17g   lam_yx = %.17g\n", lam_xx, lam_yx);
  std::printf("     lam_xy = %.17g   lam_yy = %.17g\n", lam_xy, lam_yy);
  std::printf("   |lam_yx - lam_xy| = %.17g\n", asymmetry);
  std::printf("   eta_final (last solve, E = e_y) = %.17g\n", eta_final);
  std::printf("   lambda2 (the gate's scale) = %.17g\n", kLam2);
  std::printf("   C (pre-registered) = %.17g   gate limit C*eta*lambda2 = "
              "%.17g\n",
              kSymmetryC, gate_limit);
  std::printf("   MEASURED RATIO |dlam| / (eta_final * lambda2) = %.17g   "
              "(recorded for pinning C)\n",
              ratio);
  std::printf("   anisotropy |lam_xx - lam_yy| / lam_xx = %.17g   (recorded, "
              "not gated)\n",
              anisotropy);

  // THE GATE. Self-adjointness leaves the asymmetry residual-bounded
  // (design note section 3(d)), so the bound is C * eta_final * lambda2;
  // check_le is the property shape (computed <= limit, one-sided). The other
  // reported quantities are gold::record lines -- visible, not gated.
  failures +=
      gold::check_le("m4.symmetry.asym_le_C_eta_lam2", asymmetry, gate_limit);

  gold::record("m4.symmetry.lam_xx", lam_xx);
  gold::record("m4.symmetry.lam_yx", lam_yx);
  gold::record("m4.symmetry.lam_xy", lam_xy);
  gold::record("m4.symmetry.lam_yy", lam_yy);
  gold::record("m4.symmetry.eta_final", eta_final);
  gold::record("m4.symmetry.asymmetry", asymmetry);
  gold::record("m4.symmetry.ratio_measured", ratio);
  gold::record("m4.symmetry.anisotropy_rel", anisotropy);

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m4.symmetry: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf("\nPASS: m4.symmetry (asymmetry %.3e <= C * eta_final * lambda2 "
              "= %.3e; measured ratio %.3e)\n",
              asymmetry, gate_limit, ratio);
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
