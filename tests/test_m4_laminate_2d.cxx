// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m4_laminate_2d.cxx
 * \brief M4 gate `m4.laminate_2d`: the voxel-aligned two- and five-layer
 *        laminates hit the exact discrete answer -- the constructed face
 *        network -- as GOLD samples, starting from a NOISY initial iterate.
 * \author Tommaso Barani
 *
 * Fixture (serial, np = 1): 2D, Nx = Ny = 64, Nz = 1, Lx = Ly = 64 (h = 1),
 * layers voxel-aligned along x. The solve controls are pre-registered by
 * docs/DESIGN_M4_HOMOGENIZATION.md section 6 (the `m4.laminate_2d` row):
 * eta_tol = 1e-10, max_iter = 2000, relative GOLD margin 1e-8.
 *
 * Why this gate can be GOLD at roundoff rather than a tolerance: the
 * face-conductance rule decides the series limit. In the 1D periodic bond
 * network the exact effective conductivity is `N / Sum_bonds (1 / g_bond)`.
 * Matching that to the continuum series composition
 * `N / Sum_layers (n_alpha / lambda_alpha)` forces
 * `1/g(la, lb) = (1/la + 1/lb) / 2` -- the HARMONIC mean of the two adjacent
 * voxels. With harmonic faces the voxel-aligned laminate is therefore exact,
 * not second order (design note section 3(b)). The parallel load is the
 * arithmetic mean for the same reason: the current paths parallel to the
 * layers are independent conductances. Both references are recomputed IN THIS
 * TEST from the lambda array, independently of the solver, so the comparison
 * shares the problem's own bookkeeping and a compensating pair of errors
 * cannot cancel.
 *
 * Every solve starts from a NOISY iterate: the parallel laminate's exact
 * solution is eps = E, so a clean start sits ON the answer and that half of
 * the gate would pass vacuously (design note section 6). The noise is
 * written AFTER set_applied_gradient, which resets the iterate to eps = E
 * and the Anderson history.
 *
 * The k = 0 bookkeeping (the `m4.mean_gradient` gate in miniature) is checked
 * after the first solve: the mean of eps_i must equal the applied E_i to
 * roundoff, because the Green operator leaves the k = 0 mode alone and the
 * driver pins it to E. At np = 1 the local direct sum IS the global mean,
 * which is why this test is registered serial; at np > 1 the mean over one
 * slab is not E and the check fails loudly instead of drifting silently.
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
/// Domain length along x (h = 1 with kNx = 64).
constexpr double kLx = 64.0;
/// Domain length along y (h = 1 with kNy = 64).
constexpr double kLy = 64.0;

/// Convergence tolerance on the monitor eta (pre-registered).
constexpr double kEtaTol = 1e-10;
/// Outer-iteration budget per solve (pre-registered).
constexpr int kMaxIter = 2000;
/// Relative GOLD margin for lambda* (pre-registered; the discrete answer is
/// exact, so only the solve tolerance and the mean-current summation remain).
constexpr double kRelTol = 1e-8;
/// Bound on |mean(eps_i) - E_i|: the k = 0 bookkeeping is exact by
/// construction, so this only has to absorb the summation roundoff.
constexpr double kMeanGradientTol = 1e-12;

/// Amplitude of the deterministic noisy initial condition (design note
/// section 6): large enough that a clean start cannot be mistaken for a
/// converged solve.
constexpr double kNoiseAmplitude = 0.3;
/// 2 pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kTwoPi = 6.283185307179586;

/// Two-layer laminate: voxels with i < kTwoLayerSplit get kLam1, the rest
/// get the tested lam2 (a 50/50 split).
constexpr int kTwoLayerSplit = kNx / 2;
/// Conductivity of the first (low) layer in both fixtures.
constexpr double kLam1 = 1.0;
/// The tested second-layer conductivities (contrasts 10 and 10^3).
constexpr int kTwoLayerCount = 2;
constexpr double kTwoLayerLam2[kTwoLayerCount] = {10.0, 1000.0};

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
 * Every numeric check in this test goes through gold::check / gold::check_abs
 * (computed AND reference printed); this helper carries only the conditions
 * that have no reference value, e.g. "the solve converged".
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
 * \brief Fill the five-layer laminate from the width/lambda tables.
 * \param f The voxel conductivity field (2D, kNx x kNy).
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
    x0 = x1;
  }
}

/**
 * \brief Voxel-weighted harmonic mean `N / Sum(1 / lambda_voxel)`, recomputed
 *        independently from the fixture array.
 *
 * This is the exact discrete answer for a series (layer-normal) load once
 * the face conductances are harmonic means (design note section 3(b)); for
 * the 50/50 two-layer case it equals 2 lam1 lam2 / (lam1 + lam2).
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
 * This is the exact discrete answer for a parallel (layer-tangential) load:
 * the current paths along the layers are independent conductances.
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
 * \brief Add the design note's deterministic noise to every axis' iterate.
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
 * history, so the noise must follow it. The noisy start is what forces the
 * iteration to FIND the solution -- a clean start on the parallel load would
 * sit on eps = E and pass vacuously (design note section 6).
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
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  int failures = 0;
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);

  // ---------------- fixture 1: two-layer laminate (2 contrasts) -----------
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

    std::printf("\n-- %s, 50/50 split at i = %d (h = 1, np = 1)\n", fixture,
                kTwoLayerSplit);
    std::printf("   references from the voxel array: harmonic=%.17g "
                "arithmetic=%.17g\n",
                ref_harmonic, ref_arithmetic);

    alouette::homogenization::thermal::ThermalCell cell(grid, alouette::Runtime::mpi_comm(),
                                        lambda);

    // SERIES: layers normal to x, load along x -> the harmonic mean.
    failures += load_solve_noisy(cell, {1.0, 0.0, 0.0},
                                 (tag + " series").c_str());
    failures += gold::check((tag + ".series_lamxx").c_str(),
                            cell.effective(0, 0), ref_harmonic, kRelTol);

    // k = 0 bookkeeping (the m4.mean_gradient gate in miniature), after the
    // first solve: the mean of eps_i equals E_i to roundoff. At np = 1 the
    // direct local sum IS the global mean. E = e_x here, so the two
    // references are 1 and 0.
    if (c == 0) {
      const double mean_x = mean_of(cell.gradient(0));
      const double mean_y = mean_of(cell.gradient(1));
      std::printf("   mean-gradient bookkeeping: <eps_0>=%.17g <eps_1>=%.17g "
                  "(E = e_x)\n",
                  mean_x, mean_y);
      failures += gold::check_abs((tag + ".mean_eps_x").c_str(), mean_x, 1.0,
                                  kMeanGradientTol);
      failures += gold::check_abs((tag + ".mean_eps_y").c_str(), mean_y, 0.0,
                                  kMeanGradientTol);
    }

    // PARALLEL: layers tangent to the load, load along y -> arithmetic mean.
    failures += load_solve_noisy(cell, {0.0, 1.0, 0.0},
                                 (tag + " parallel").c_str());
    failures += gold::check((tag + ".parallel_lamyy").c_str(),
                            cell.effective(1, 1), ref_arithmetic, kRelTol);
  }

  // ---------------- fixture 2: five-layer laminate ------------------------
  {
    alouette::Field<double> lambda("lambda_5layer", kNx, kNy);
    fill_five_layer(lambda);
    const double ref_harmonic = harmonic_mean(lambda);
    const double ref_arithmetic = arithmetic_mean(lambda);

    std::printf("\n-- five-layer laminate, widths (8, 16, 8, 16, 16), lambdas "
                "(1, 10, 1, 1000, 1)\n");
    std::printf("   references from the voxel array: harmonic=%.17g "
                "arithmetic=%.17g\n",
                ref_harmonic, ref_arithmetic);

    alouette::homogenization::thermal::ThermalCell cell(grid, alouette::Runtime::mpi_comm(),
                                        lambda);

    failures += load_solve_noisy(cell, {1.0, 0.0, 0.0}, "lam5 series");
    failures += gold::check("lam5.series_lamxx", cell.effective(0, 0),
                            ref_harmonic, kRelTol);

    failures += load_solve_noisy(cell, {0.0, 1.0, 0.0}, "lam5 parallel");
    failures += gold::check("lam5.parallel_lamyy", cell.effective(1, 1),
                            ref_arithmetic, kRelTol);
  }

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m4.laminate_2d: %d check(s) failed\n",
                 failures);
    return 1;
  }
  std::printf("\nPASS: m4.laminate_2d (laminate series/parallel limits from a "
              "noisy start)\n");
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
