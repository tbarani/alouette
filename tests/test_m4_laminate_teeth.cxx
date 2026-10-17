// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m4_laminate_teeth.cxx
 * \brief M4 gate `m4.laminate_teeth`: the NEGATIVE CONTROL for the
 *        face-conductance rule D2 -- the same voxel-aligned laminate solved
 *        TWICE, once with `FaceRule::HarmonicMean` (the shipped rule, which
 *        must hit the voxel harmonic mean) and once with
 *        `FaceRule::ArithmeticMean` (which must MISS it by a measurable
 *        margin and land on the 1D bond-network prediction instead).
 * \author Tommaso Barani
 *
 * Fixture (serial, np = 1): the exemplar's contrast-1000 two-layer laminate
 * (`tests/test_m4_laminate_2d.cxx`): 2D, Nx = Ny = 64, Nz = 1, Lx = Ly = 64
 * (h = 1), layers voxel-aligned along x, 50/50 split at i = 32, lam1 = 1,
 * lam2 = 1000, series load E = e_x, noisy initial eps. The solve controls
 * are pre-registered by docs/DESIGN_M4_HOMOGENIZATION.md section 6 (the
 * `m4.laminate_teeth` row): eta_tol = 1e-10, max_iter = 2000, relative GOLD
 * margin 1e-8. The two builds differ in exactly ONE constructor argument
 * (`FaceRule`), so any difference in the answer is attributable to the rule.
 *
 * The gate is a three-way statement, and all three legs are gated:
 *
 * 1. POSITIVE control -- harmonic faces. The 1D periodic bond network's
 *    exact effective conductivity is `N / Sum_bonds(1 / g_bond)`; forcing
 *    the voxel-aligned laminate to reproduce the continuum series
 *    composition `N / Sum_layers(n_alpha / lambda_alpha)` is exactly the
 *    requirement `1/g = (1/la + 1/lb)/2` (design note section 3(b)). With
 *    harmonic faces the computed `lambda*_xx` must therefore coincide with
 *    the voxel harmonic mean, recomputed in-test from the lambda array.
 * 2. THE TEETH -- arithmetic faces. The same network computation with
 *    `g = (la + lb)/2` gives a DIFFERENT closed form. With the two layers
 *    spanning n1 and n2 voxels, `(n1 - 1) + (n2 - 1)` bonds lie strictly
 *    inside a layer and 2 bonds straddle (one per cyclic boundary: the
 *    i = 31|32 interface and the periodic wrap at i = 63|0), each carrying
 *    the arithmetic conductance `g_arith = (lam1 + lam2)/2`, so
 *
 *    \verbatim
 *      lambda*_arith = N / ( (n1 - 1)/lam1 + (n2 - 1)/lam2 + 2/g_arith ) .
 *    \endverbatim
 *
 *    For this fixture the two rules are `1.998001998001998` (harmonic) and
 *    `2.062188117947864` (arithmetic) -- a `3.2125e-2` relative separation.
 *    The arithmetic build must (a) reproduce its own prediction to the GOLD
 *    margin and (b) miss the harmonic reference by more than
 *    `kRuleSeparationFloor`. That miss is precisely the amount by which the
 *    arithmetic rule would FAIL the `m4.laminate_2d` criterion: this gate
 *    pins the deviation's size, so a future regression that swaps the
 *    production rule is caught here with the margin already quantified.
 * 3. The separation of the two REFERENCES themselves exceeds
 *    `kRuleSeparationFloor` (1e-3): the fixture distinguishes the two
 *    rules, so leg 2's verdict is not a tolerance accident. Measured
 *    separation is 3.2e-2, a >30x margin over the floor.
 *
 * The solve runs from a NOISY initial iterate (exactly as the exemplar,
 * after `set_applied_gradient` resets eps to E): the noise forces the
 * iteration to FIND the fixed point of whichever rule is compiled in,
 * rather than starting on a clean candidate. Both references are
 * recomputed IN THIS TEST from the fixture, independently of the solver,
 * so a compensating pair of errors cannot cancel (the house rule that the
 * reference and the measurement must share their bookkeeping).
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
/// Relative GOLD margin for lambda* (pre-registered): both discrete answers
/// are exact, so only the solve tolerance and the mean-current summation
/// remain.
constexpr double kRelTol = 1e-8;
/// Relative separation the two face rules must exhibit on this fixture:
/// the check that the rule is DETECTABLE, not marginal (design note
/// section 6, the `m4.laminate_teeth` row). The fixture's actual
/// separation is 3.2e-2, so this floor leaves a >30x margin.
constexpr double kRuleSeparationFloor = 1e-3;

/// Amplitude of the deterministic noisy initial condition (design note
/// section 6): large enough that a clean start cannot be mistaken for a
/// converged solve.
constexpr double kNoiseAmplitude = 0.3;
/// 2 pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kTwoPi = 6.283185307179586;

/// Two-layer laminate: voxels with i < kTwoLayerSplit get kLam1, the rest
/// get kLam2 (a 50/50 split).
constexpr int kTwoLayerSplit = kNx / 2;
/// Conductivity of the low layer.
constexpr double kLam1 = 1.0;
/// Conductivity of the high layer (the exemplar's contrast-1000 case).
constexpr double kLam2 = 1000.0;
/// Voxels in the first layer.
constexpr int kN1 = kTwoLayerSplit;
/// Voxels in the second layer.
constexpr int kN2 = kNx - kTwoLayerSplit;

static_assert(kN1 > 1 && kN2 > 1,
              "both layers must span at least two voxels: the network "
              "derivation assumes (n - 1) strictly-inside bonds per layer");
static_assert(kN1 + kN2 == kNx, "the layers must tile the x extent exactly");

}  // namespace

/**
 * \brief A single boolean gate: print on failure, count it in the caller.
 *
 * Every numeric check in this test goes through gold::check / check_le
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
 * \brief Fill the two-layer laminate: i < kTwoLayerSplit gets lam1, else
 *        lam2.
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
 * \brief Voxel-weighted harmonic mean `N / Sum(1 / lambda_voxel)`,
 *        recomputed independently from the fixture array.
 *
 * This is the exact discrete answer for a series (layer-normal) load once
 * the face conductances are harmonic means (design note section 3(b)); for
 * the 50/50 two-layer case it equals `2 lam1 lam2 / (lam1 + lam2)`.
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
 * \brief The 1D bond-network prediction for the series effective
 *        conductivity of this fixture under the ARITHMETIC face rule.
 *
 * The bond chain along the layer-normal axis has `n1 + n2` bonds:
 * `n1 - 1` strictly inside layer 1, `n2 - 1` strictly inside layer 2, and
 * 2 straddling bonds (one per cyclic boundary), each carrying the
 * arithmetic-mean conductance `g_arith = (lam1 + lam2)/2`. The exact
 * discrete effective conductivity of a series chain is
 * `N / Sum_bonds(1 / g_bond)` (design note section 3(b)), hence
 *
 * \verbatim
 *   lambda* = N / ( (n1 - 1)/lam1 + (n2 - 1)/lam2 + 2/g_arith ) .
 * \endverbatim
 *
 * For the design note's contrast-1000 fixture (n1 = n2 = 32, lam1 = 1,
 * lam2 = 1000) this is 2.062188117947864 -- 3.2125e-2 relative away from
 * the harmonic-face answer 1.998001998001998, which is the measurable miss
 * the `m4.laminate_teeth` gate exists to detect.
 *
 * \param lam1 Conductivity of the first layer.
 * \param lam2 Conductivity of the second layer.
 * \param n1   Voxels spanned by the first layer.
 * \param n2   Voxels spanned by the second layer.
 * \return The predicted series effective conductivity.
 */
static double arithmetic_face_series_prediction(double lam1, double lam2,
                                                int n1, int n2) {
  const double g_arith = 0.5 * (lam1 + lam2);
  const double n_bonds = static_cast<double>(n1 + n2);
  const double bond_resistance_sum = static_cast<double>(n1 - 1) / lam1 +
                                     static_cast<double>(n2 - 1) / lam2 +
                                     2.0 / g_arith;
  return n_bonds / bond_resistance_sum;
}

/**
 * \brief Add the design note's deterministic noise to every axis' iterate.
 *
 * `gradient(a).host(i,j) += A sin(2 pi i / Nx) cos(2 pi j / Ny)` with
 * A = kNoiseAmplitude. Zero mean and periodic, so it moves the iterate OFF
 * the answer without confounding the k = 0 bookkeeping. Call AFTER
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
 * forces the iteration to FIND the fixed point instead of sitting on it.
 *
 * \param cell  The solver (constructed; the load column is written in
 *              place).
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

  alouette::Field<double> lambda("lambda_teeth", kNx, kNy);
  fill_two_layer(lambda, kLam1, kLam2);

  // Both references are recomputed from the fixture, independently of the
  // solver: the harmonic mean from the voxel array (the shipped rule's
  // exact answer), the arithmetic-rule value from the 1D bond-network
  // closed form (the negative control's exact answer).
  const double ref_harmonic = harmonic_mean(lambda);
  const double ref_arith =
      arithmetic_face_series_prediction(kLam1, kLam2, kN1, kN2);
  const double ref_gap = std::abs(ref_arith - ref_harmonic) / ref_harmonic;

  std::printf("\n-- two-layer laminate, lam1=%g lam2=%g (contrast %g), "
              "50/50 split at i = %d (h = 1, np = 1)\n",
              kLam1, kLam2, kLam2 / kLam1, kTwoLayerSplit);
  std::printf("   references from the fixture: harmonic(voxels)=%.17g "
              "arithmetic(network)=%.17g  gap=%.6e\n",
              ref_harmonic, ref_arith, ref_gap);

  // Leg 3: the fixture must separate the two rules by more than the
  // pre-registered floor, or the negative control could not be told apart
  // from solve noise. check_le(name, computed, limit) asserts
  // computed <= limit, so this reads: the floor must not exceed the gap.
  failures +=
      gold::check_le("teeth.floor_le_ref_gap", kRuleSeparationFloor, ref_gap);

  // ---------------- build 1: POSITIVE control (harmonic faces) ------------
  // The two builds differ in exactly one constructor argument (FaceRule).
  alouette::homogenization::thermal::ThermalCell cell_harm(
      grid, alouette::Runtime::mpi_comm(), lambda,
      alouette::homogenization::thermal::GreenOperatorKind::WillotFD,
      alouette::homogenization::thermal::FaceRule::HarmonicMean);
  failures += load_solve_noisy(cell_harm, {1.0, 0.0, 0.0}, "harmonic faces");
  failures += gold::check("teeth.harmonic_lamxx", cell_harm.effective(0, 0),
                          ref_harmonic, kRelTol);

  // ---------------- build 2: THE TEETH (arithmetic faces) -----------------
  alouette::homogenization::thermal::ThermalCell cell_arith(
      grid, alouette::Runtime::mpi_comm(), lambda,
      alouette::homogenization::thermal::GreenOperatorKind::WillotFD,
      alouette::homogenization::thermal::FaceRule::ArithmeticMean);
  failures += load_solve_noisy(cell_arith, {1.0, 0.0, 0.0}, "arithmetic faces");
  const double computed_arith = cell_arith.effective(0, 0);
  failures +=
      gold::check("teeth.arithmetic_lamxx", computed_arith, ref_arith, kRelTol);

  // Leg 2: the teeth themselves. The arithmetic build's answer must MISS
  // the harmonic reference by more than the floor -- the exact amount by
  // which an arithmetic production rule would fail m4.laminate_2d.
  const double computed_miss =
      std::abs(computed_arith - ref_harmonic) / ref_harmonic;
  std::printf("   arithmetic build vs the harmonic reference: miss=%.6e "
              "(floor=%.1e)\n",
              computed_miss, kRuleSeparationFloor);
  failures += gold::check_le("teeth.floor_le_computed_miss",
                             kRuleSeparationFloor, computed_miss);

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m4.laminate_teeth: %d check(s) failed\n",
                 failures);
    return 1;
  }
  std::printf("\nPASS: m4.laminate_teeth (harmonic faces hit the voxel "
              "harmonic mean; arithmetic faces miss it by %.3e)\n",
              computed_miss);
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
