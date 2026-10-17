// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m4_mean_gradient.cxx
 * \brief M4 gate `m4.mean_gradient`: the mean of the iterate `eps` equals the
 *        applied load `E` to roundoff -- the k = 0 bookkeeping of the fixed
 *        point (docs/DESIGN_M4_HOMOGENIZATION.md section 2).
 * \author Tommaso Barani
 *
 * The claim, from the design note's section 2: the Green operator vanishes at
 * k = 0 (its symbols divide by |k|^2 and the operator zeroes the mode
 * explicitly), and the driver pins the DC mode of `eps` to the applied load
 * (the unique rank owning mode (0, 0, 0) sets it to `Ntot * E` under the
 * unnormalised forward transform). So `<eps> = E` EXACTLY at every iteration,
 * not merely at convergence, and section 6 registers the corresponding gate
 * as free: `|<eps> - E| = 0` to roundoff, the only remainder being the
 * summation order of the mean.
 *
 * This test is the serial (np = 1) measurement: a direct serial sum over the
 * slab IS the global mean. The exemplar, tests/test_m4_laminate_2d.cxx,
 * already checks a two-layer miniature of this after its first solve; here
 * the check runs on three fixture/load combinations:
 *
 *   1. Willot's 2D disk inclusion, 25% area fraction (radius
 *      `64 sqrt(f / pi)`, centre (32, 32); lam1 = 1 matrix, lam2 = 100
 *      inclusion), load E = e_x;
 *   2. the same disk, load E = e_y -- the pin must hold on the other axis,
 *      through a set_applied_gradient that overwrites the first solve's state;
 *   3. the exemplar's five-layer sharp-contrast laminate (widths
 *      8/16/8/16/16, lambdas 1/10/1/1000/1), load E = e_x -- a contrast-1000
 *      medium, so the bookkeeping cannot be an accident of a smooth field.
 *
 * Every solve starts from a NOISY iterate (the exemplar's deterministic
 * perturbation, written AFTER set_applied_gradient, which resets the iterate
 * to eps = E and clears the Anderson history): a clean start can sit ON the
 * answer, and the noise forces the iteration to FIND the state whose mean is
 * being checked.
 *
 * Why the per-update re-pin does not make the check vacuous: in the Anderson
 * branch (the default here) the iterate present at convergence is the LAST
 * MIXED iterate -- core/Anderson wrote it after the last operator update and
 * nothing re-pins k = 0 afterwards. Its mean is E only if the mixing weights
 * sum to 1. A violation of that affine constraint is a classic AA defect the
 * residual monitor cannot see (its backward-divergence symbols vanish at
 * k = 0), so this gate is where such a defect surfaces.
 *
 * No intermediate-state check is attempted: solve() runs to tolerance and
 * exposes no single-iteration entry point, so a check right after the noisy
 * perturbation would verify the perturbation helper's own zero mean and not
 * the solver. Fixture 3 is the load-bearing substitute -- the mean must not
 * depend on the medium.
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

/// Cells along x (2D, so Nz = 1).
constexpr int kNx = 64;
/// Cells along y.
constexpr int kNy = 64;
/// Domain length along x (h = 1 with kNx = 64).
constexpr double kLx = 64.0;
/// Domain length along y (h = 1 with kNy = 64).
constexpr double kLy = 64.0;

/// Convergence tolerance on the monitor eta (pre-registered by the design
/// note's section 6 controls for this gate).
constexpr double kEtaTol = 1e-8;
/// Outer-iteration budget per solve (same pre-registration).
constexpr int kMaxIter = 20000;
/// Bound on |mean(eps_i) - E_i|. The k = 0 bookkeeping is exact by
/// construction, so only the summation roundoff of the mean remains (the
/// exemplar measured 1.5e-15 for the same quantity), never the solve
/// tolerance.
constexpr double kMeanGradientTol = 1e-12;

/// pi; a local literal because strict -std=c++20 has no M_PI (the same
/// reason the exemplar defines its own two-pi).
constexpr double kPi = 3.14159265358979323846;
/// 2 pi; the noise's angular frequency.
constexpr double kTwoPi = 6.283185307179586;

/// Amplitude of the deterministic noisy initial condition: large enough that
/// a clean start cannot be mistaken for a converged solve.
constexpr double kNoiseAmplitude = 0.3;

/// The disk's area fraction (Willot's 25% fixture).
constexpr double kDiskAreaFraction = 0.25;
/// The disk's SQUARED radius, `r^2 = 64^2 f / pi` for `r = 64 sqrt(f / pi)`.
/// Comparing squared distances keeps the boundary test free of a sqrt and of
/// the rounding it would add.
constexpr double kDiskRadiusSquared =
    kLx * kLy * kDiskAreaFraction / kPi;
/// The disk centre in INDEX space (h = 1, so the index is the coordinate).
constexpr double kDiskCentre = 32.0;

/// Conductivity of the first phase: the disk's matrix, and the low layers of
/// the laminate fixture.
constexpr double kLam1 = 1.0;
/// Conductivity of the disk INCLUSION (contrast 100 against the matrix).
constexpr double kLam2 = 100.0;

/// Five-layer laminate, voxel-aligned widths (sum: 64 = kNx) and lambdas.
constexpr int kFiveLayerCount = 5;
constexpr int kFiveLayerWidths[kFiveLayerCount] = {8, 16, 8, 16, 16};
constexpr double kFiveLayerLambdas[kFiveLayerCount] = {1.0, 10.0, 1.0, 1000.0,
                                                       1.0};
static_assert(kFiveLayerWidths[0] + kFiveLayerWidths[1] +
                      kFiveLayerWidths[2] + kFiveLayerWidths[3] +
                      kFiveLayerWidths[4] ==
                  kNx,
              "the five-layer widths must tile the whole x extent exactly");

}  // namespace

/**
 * \brief A single boolean gate: print on failure, count it in the caller.
 *
 * Every numeric check in this test goes through gold::check_abs (computed AND
 * reference printed); this helper carries only the conditions that have no
 * reference value, e.g. "the solve converged".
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
 * \brief The mean of a local field; at np = 1 this IS the global mean.
 *
 * The loops run over all three extents with `host(i, j, k)`: the field is 2D
 * (extent(2) == 1 here), so the result is identical to the exemplar's 2D
 * loops, and the form carries over unchanged to a 3D rerun.
 *
 * \param f The field (this rank's local slab).
 * \return The arithmetic mean of the slab's entries.
 */
static double mean_of(const alouette::Field<double>& f) {
  double sum = 0.0;
  const int nz = f.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = 0; i < f.extent(0); ++i) {
        sum += f.host(i, j, k);
      }
    }
  }
  const double n = static_cast<double>(f.extent(0)) *
                   static_cast<double>(f.extent(1)) *
                   static_cast<double>(nz);
  return sum / n;
}

/**
 * \brief Fill the voxel conductivity with Willot's disk inclusion.
 *
 * The disk is voxel-wise: a cell belongs to the inclusion when its centre
 * falls within the radius (squared-distance test), so the realised area
 * fraction is the 25% fixture up to the boundary cells.
 *
 * \param f           The voxel conductivity field (kNx x kNy).
 * \param lam_inside  Conductivity of the inclusion (the disk).
 * \param lam_outside Conductivity of the matrix.
 */
static void fill_disk(alouette::Field<double>& f, double lam_inside,
                      double lam_outside) {
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      const double di = static_cast<double>(i) - kDiskCentre;
      const double dj = static_cast<double>(j) - kDiskCentre;
      f.host(i, j) = (di * di + dj * dj <= kDiskRadiusSquared) ? lam_inside
                                                               : lam_outside;
    }
  }
}

/**
 * \brief Fill the five-layer sharp-contrast laminate from the tables.
 *
 * Copied from the exemplar (tests/test_m4_laminate_2d.cxx) so fixture 3 is
 * the same medium the laminate gate already validates.
 *
 * \param f The voxel conductivity field (kNx x kNy).
 */
static void fill_five_layer(alouette::Field<double>& f) {
  int x0 = 0;
  for (int layer = 0; layer < kFiveLayerCount; ++layer) {
    const int x1 = x0 + kFiveLayerWidths[layer];
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = x0; i < x1; ++i) {
        f.host(i, j) = kFiveLayerLambdas[layer];
      }
    }
    // ADVANCE THE LAYER ORIGIN. The exemplar's helper has this line; without
    // it every layer restarts at column 0, the later layers OVERWRITE the
    // earlier ones from the left, and columns 16..63 are never written --
    // an uninitialized conductivity on 3/4 of the domain, which diverges
    // (eta = 8.56 after 20000 iterations). Caught by the orchestrator's
    // isolation probe during the gate review; the fix is the exemplar's
    // line, restored verbatim.
    x0 = x1;
  }
}

/**
 * \brief Add the design note's deterministic noise to every axis' iterate.
 *
 * `gradient(a).host(i,j) += A sin(2 pi i / Nx) cos(2 pi j / Ny)` with
 * A = kNoiseAmplitude. Zero mean and periodic, so it moves the iterate OFF
 * the answer without perturbing the k = 0 bookkeeping measured here. Call
 * AFTER set_applied_gradient, which resets the iterate to eps = E.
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
 * Order matters: set_applied_gradient resets eps to E and clears the Anderson
 * history, so the noise must follow it.
 *
 * \param cell  The solver (constructed; the load column is written in place).
 * \param E     The applied unit load.
 * \param label Case label for the printed line and failure messages.
 * \return Number of failed checks (0 on a converged solve that iterated).
 */
static int load_solve_noisy(alouette::homogenization::thermal::ThermalCell& cell,
                            const std::array<double, 3>& E, const char* label) {
  cell.set_applied_gradient(E);
  perturb_iterate(cell);
  const bool converged = cell.solve(kMaxIter, kEtaTol);
  std::printf("   %-14s iterations=%-6d eta=%.3e converged=%s\n", label,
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
 * \brief Check one axis' mean against its reference, printing at 17 digits.
 *
 * \param name      The GOLD sample name.
 * \param cell      The solver; gradient(axis) is the converged iterate.
 * \param axis      Which axis' mean to measure (0 or 1).
 * \param reference The applied load component E_axis (1.0 or 0.0).
 * \return 0 if the check passed, 1 otherwise.
 */
static int check_mean(const char* name,
                      const alouette::homogenization::thermal::ThermalCell& cell, int axis,
                      double reference) {
  const double m = mean_of(cell.gradient(axis));
  std::printf("   mean <eps_%d> = %.17g  (E_%d = %.17g)\n", axis, m, axis,
              reference);
  return gold::check_abs(name, m, reference, kMeanGradientTol);
}

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  int failures = 0;
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);

  std::printf("-- m4.mean_gradient: np = 1, so a direct local sum IS the "
              "global mean\n");
  std::printf("   disk fixture: centre (%.17g, %.17g), r = %.17g, r^2 = "
              "%.17g, area fraction = %.17g\n",
              kDiskCentre, kDiskCentre, std::sqrt(kDiskRadiusSquared),
              kDiskRadiusSquared, kDiskAreaFraction);

  // ------------- fixtures 1 and 2: Willot's disk inclusion ----------------
  {
    alouette::Field<double> lambda("lambda_disk", kNx, kNy);
    fill_disk(lambda, kLam2, kLam1);

    alouette::homogenization::thermal::ThermalCell cell(grid, alouette::Runtime::mpi_comm(),
                                        lambda);

    // Load E = e_x: <eps_0> = 1, <eps_1> = 0.
    failures += load_solve_noisy(cell, {1.0, 0.0, 0.0}, "disk E=e_x");
    failures += check_mean("disk_ex.mean_eps_x", cell, 0, 1.0);
    failures += check_mean("disk_ex.mean_eps_y", cell, 1, 0.0);

    // Load E = e_y: <eps_0> = 0, <eps_1> = 1. Same cell, so the reset inside
    // set_applied_gradient is exercised between the two loads.
    failures += load_solve_noisy(cell, {0.0, 1.0, 0.0}, "disk E=e_y");
    failures += check_mean("disk_ey.mean_eps_x", cell, 0, 0.0);
    failures += check_mean("disk_ey.mean_eps_y", cell, 1, 1.0);
  }

  // ------------- fixture 3: the five-layer sharp-contrast laminate --------
  {
    alouette::Field<double> lambda("lambda_5layer", kNx, kNy);
    fill_five_layer(lambda);

    alouette::homogenization::thermal::ThermalCell cell(grid, alouette::Runtime::mpi_comm(),
                                        lambda);

    // Load E = e_x (layer-normal): the converged eps is NOT E pointwise here,
    // so this case proves the mean check measures the solver's k = 0
    // bookkeeping and not a trivially uniform field.
    failures += load_solve_noisy(cell, {1.0, 0.0, 0.0}, "lam5 E=e_x");
    failures += check_mean("lam5_ex.mean_eps_x", cell, 0, 1.0);
    failures += check_mean("lam5_ex.mean_eps_y", cell, 1, 0.0);
  }

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m4.mean_gradient: %d check(s) failed\n",
                 failures);
    return 1;
  }
  std::printf("\nPASS: m4.mean_gradient (<eps> = E to roundoff on the disk "
              "(both loads) and the five-layer laminate)\n");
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
