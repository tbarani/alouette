// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m5_mean_stress_consistent.cxx
 * \brief A02 (the 2026-11-09 audit): `m5.mean_stress_consistent`: on the
 *        BUDGET-EXHAUSTED return (and with `max_iter == 0`) the reported
 *        mean stress must belong to the strain the solver returns, not to
 *        the previous iterate.
 * \author Tommaso Barani
 *
 * WHY THIS CHECK EXISTS. Within one iteration the law evaluates `sigma` from
 * the current `eps_`; the monitor reads that pair; if the monitor fails, the
 * Green operator overwrites `eps_` and the loop advances. On the
 * budget-exhausted exit the driver used to average the NEW `eps_` with the
 * OLD `sigma_`: and with `max_iter == 0` with the constructor's
 * (uninitialised) `sigma_`. Measured pre-fix on this fixture,
 * `solve(1, 1e-10)`: `mean_stress(0) = 7.5` (the iteration-0 Voigt value)
 * while the volume average of `C(x):strain()` was 4.8; `mean_strain(0) = 1`
 * and `residual() = 0.38`, so nothing told the caller the two halves
 * described different states.
 *
 * THE CHECK. Every leg recomputes the volume average of `sigma_xx =
 * lambda tr(eps) + 2 mu eps_xx` from the cell's OWN returned strain fields,
 * with the same expression and the same k,j,i accumulation order the
 * production `core::cell::global_mean` uses, and asserts it equals
 * `mean_stress(0)` to 1e-14. The value is also pinned: 4.8 = 24/5 on the
 * one-step legs (the two-layer laminate closed form; derivation in
 * `test_m5_iterate_guards.cxx`'s header), and the Voigt value 7.5 on the
 * `max_iter == 0` legs (the state there IS the uniform `E`).
 *
 * THE NEWTON LEG uses `m5ref::FrozenTangentLaw` (a constant tangent `C0`,
 * the v1 homogeneous scope): `IsotropicLaw`'s heterogeneous tangent is
 * refused by the Newton driver by design.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"

#include <mpi.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <optional>
#include <string>

#include "gold.h"
#include "m5_frozen_tangent_law.h"

namespace {

using alouette::Field;
using alouette::homogenization::mechanics::GreenOperatorKind;
using alouette::homogenization::mechanics::kAutoMidpoint;
using alouette::homogenization::mechanics::kStrainComponents;
using alouette::homogenization::mechanics::MechanicsCell;

/// Cells along x (h = 1, L = N: the m5 fixture convention).
constexpr int kN = 16;
/// Domain length along x.
constexpr double kL = static_cast<double>(kN);
/// Domain length along y.
constexpr double kLy = static_cast<double>(kN);

/// The two-layer split: voxels with `i < kN/2` are phase 1.
constexpr int kSplit = kN / 2;
/// Phase 1 first Lame coefficient (and shear modulus).
constexpr double kLam1 = 1.0;
/// Phase 2 first Lame coefficient (and shear modulus).
constexpr double kLam2 = 4.0;

/// A tolerance no verdict uses, so the one-step legs cannot stop early: the
/// point is the non-converged (budget-exhausted) return.
constexpr double kEtaTol = 1e-12;
/// The one-step budget (A02's measured fixture).
constexpr int kOneStep = 1;
/// The zero-step budget (the constructor-content case).
constexpr int kZeroSteps = 0;
/// The reference stiffness `C0` (the D4 midpoint of the extremes).
constexpr double kLambda0 = 0.5 * (kLam1 + kLam2);
/// The reference shear modulus (see above).
constexpr double kMu0 = 0.5 * (kLam1 + kLam2);

/// The consistency tolerance: the test recomputes the SAME arithmetic in the
/// SAME order, so the two averages agree bit for bit; 1e-14 absorbs any
/// platform last-bit difference.
constexpr double kConsistencyTol = 1e-14;
/// Relative GOLD margin on the refreshed value (the discrete laminate answer
/// is exact; only the solve's own arithmetic remains).
constexpr double kValueTol = 1e-8;

/// The one-step laminate `C*_xxxx`: `24/5` (derivation in
/// `test_m5_iterate_guards.cxx`'s header).
constexpr double kOneStepAnchor = 24.0 / 5.0;
/// The Voigt value at the uniform `eps = E` state: `<(lambda + 2 mu)>`
/// `= ((1 + 2) + (4 + 8))/2`.
constexpr double kVoigtAnchor = 0.5 * ((kLam1 + 2.0 * kLam1) +
                                       (kLam2 + 2.0 * kLam2));

/// The number of global cells, as a double.
constexpr double kCellCount = static_cast<double>(kN) * static_cast<double>(kN);

/**
 * \brief One boolean check: print on failure, count it in the caller.
 * \param ok   The condition.
 * \param what Human-readable description.
 * \return 0 when `ok`, 1 otherwise.
 */
int check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    return 1;
  }
  return 0;
}

/**
 * \brief Fill the two-layer laminate fixture.
 * \param lambda OUT: the first Lame coefficient per voxel.
 * \param mu     OUT: the shear modulus per voxel.
 */
void fill_laminate(Field<double>& lambda, Field<double>& mu) {
  for (int k = 0; k < lambda.extent(2); ++k) {
    for (int j = 0; j < lambda.extent(1); ++j) {
      for (int i = 0; i < lambda.extent(0); ++i) {
        const bool phase2 = (i >= kSplit);
        lambda.host(i, j, k) = phase2 ? kLam2 : kLam1;
        mu.host(i, j, k) = phase2 ? kLam2 : kLam1;
      }
    }
  }
}

/**
 * \brief The volume average of `sigma_xx = lambda tr(eps) + 2 mu eps_xx`
 *        from the cell's OWN returned strain fields.
 *
 * The expression and the k,j,i accumulation order are the production
 * `IsotropicLaw` / `core::cell::global_mean` ones, so the result is the
 * same arithmetic the solver's `mean_stress(0)` performs: an INDEPENDENT
 * recomputation with no access to the solver's `sigma_` buffers.
 *
 * \param cell   The solved cell (its `strain(a)` accessors are read).
 * \param lambda The fixture's lambda voxel field.
 * \param mu     The fixture's mu voxel field.
 * \return `<sigma_xx>`, reduced over MPI_COMM_WORLD.
 */
double average_sigma_xx(MechanicsCell& cell, const Field<double>& lambda,
                        const Field<double>& mu) {
  const Field<double>& e0 = cell.strain(0);
  const Field<double>& e1 = cell.strain(1);
  const Field<double>& e2 = cell.strain(2);
  double local = 0.0;
  for (int k = 0; k < e0.extent(2); ++k) {
    for (int j = 0; j < e0.extent(1); ++j) {
      for (int i = 0; i < e0.extent(0); ++i) {
        const double tr = e0.host(i, j, k) + e1.host(i, j, k) +
                          e2.host(i, j, k);
        local += lambda.host(i, j, k) * tr +
                 2.0 * mu.host(i, j, k) * e0.host(i, j, k);
      }
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return total / kCellCount;
}

/**
 * \brief Assert the A02 consistency and the pinned value on one leg.
 * \param leg      The leg's label, for the printed lines and the GOLD names.
 * \param cell     The cell after its solve call.
 * \param lambda   The fixture's lambda field.
 * \param mu       The fixture's mu field.
 * \param expected The leg's pinned mean-stress value.
 * \return The number of failed checks.
 */
int check_consistent(const std::string& leg, MechanicsCell& cell,
                     const Field<double>& lambda, const Field<double>& mu,
                     double expected) {
  int failures = 0;
  const double average = average_sigma_xx(cell, lambda, mu);
  const double reported = cell.mean_stress(0);
  const std::string consistency_name = leg + ".consistency";
  const std::string value_name = leg + ".mean_stress_xx";
  failures += gold::check_abs(consistency_name.c_str(), reported, average,
                              kConsistencyTol);
  failures += gold::check(value_name.c_str(), reported, expected, kValueTol);
  failures += gold::check_abs((leg + ".mean_strain_xx").c_str(),
                              cell.mean_strain(0), 1.0, 1e-12);
  std::printf("  %s: mean_stress(0)=%.17g independent average=%.17g "
              "mean_strain(0)=%.17g\n",
              leg.c_str(), reported, average, cell.mean_strain(0));
  return failures;
}

/**
 * \brief Reset the iterate to the uniform unit `xx` load.
 *
 * The one-step legs legitimately start at `eps = E` (A01's wrong-mean seed
 * is the other check's subject); the reset also clears any state a previous
 * leg left behind.
 *
 * \param cell The cell.
 */
void reset_to_uniform_load(MechanicsCell& cell) {
  cell.set_applied_strain(
      std::array<double, kStrainComponents>{1.0, 0.0, 0.0, 0.0, 0.0, 0.0});
}

/**
 * \brief The `solve` one-step leg.
 * \param lambda The fixture's lambda field.
 * \param mu     The fixture's mu field.
 * \return The number of failed checks.
 */
int run_solve_one_step(const Field<double>& lambda, const Field<double>& mu) {
  const alouette::SpectralGrid grid(kN, kN, kL, kLy);
  std::optional<MechanicsCell> cell;
  cell.emplace(grid, alouette::Runtime::mpi_comm(), lambda, mu,
               GreenOperatorKind::WillotHEX1, kAutoMidpoint, kAutoMidpoint,
               false);
  reset_to_uniform_load(*cell);
  const bool converged = cell->solve(kOneStep, kEtaTol);
  int failures = check(!converged,
                       "solve(1): the one-step budget must be exhausted (the "
                       "non-converged exit is the subject)");
  failures += check_consistent("solve_one_step", *cell, lambda, mu,
                               kOneStepAnchor);
  return failures;
}

/**
 * \brief The `solve_newton` one-step leg (the constant-tangent fixture law).
 * \param lambda The fixture's lambda field.
 * \param mu     The fixture's mu field.
 * \return The number of failed checks.
 */
int run_newton_one_step(const Field<double>& lambda, const Field<double>& mu) {
  const alouette::SpectralGrid grid(kN, kN, kL, kLy);
  m5ref::FrozenTangentLaw law(lambda, mu, kLambda0, kMu0);
  std::optional<MechanicsCell> cell;
  cell.emplace(grid, alouette::Runtime::mpi_comm(), law,
               GreenOperatorKind::WillotHEX1, kLambda0, kMu0, false);
  reset_to_uniform_load(*cell);
  const bool converged = cell->solve_newton(kOneStep, kEtaTol);
  int failures = check(!converged,
                       "solve_newton(1): the one-step budget must be "
                       "exhausted (the non-converged exit is the subject)");
  failures += check_consistent("newton_one_step", *cell, lambda, mu,
                               kOneStepAnchor);
  return failures;
}

/**
 * \brief The `max_iter == 0` legs: the constructor-contents case.
 * \param lambda The fixture's lambda field.
 * \param mu     The fixture's mu field.
 * \return The number of failed checks.
 */
int run_zero_steps(const Field<double>& lambda, const Field<double>& mu) {
  const alouette::SpectralGrid grid(kN, kN, kL, kLy);
  int failures = 0;
  {
    std::optional<MechanicsCell> cell;
    cell.emplace(grid, alouette::Runtime::mpi_comm(), lambda, mu,
                 GreenOperatorKind::WillotHEX1, kAutoMidpoint, kAutoMidpoint,
                 false);
    reset_to_uniform_load(*cell);
    const bool converged = cell->solve(kZeroSteps, kEtaTol);
    failures += check(!converged,
                      "solve(0): no iteration must report converged");
    failures += check_consistent("solve_zero_steps", *cell, lambda, mu,
                                 kVoigtAnchor);
  }
  {
    m5ref::FrozenTangentLaw law(lambda, mu, kLambda0, kMu0);
    std::optional<MechanicsCell> cell;
    cell.emplace(grid, alouette::Runtime::mpi_comm(), law,
                 GreenOperatorKind::WillotHEX1, kLambda0, kMu0, false);
    reset_to_uniform_load(*cell);
    const bool converged = cell->solve_newton(kZeroSteps, kEtaTol);
    failures += check(!converged,
                      "solve_newton(0): no iteration must report converged");
    failures += check_consistent("newton_zero_steps", *cell, lambda, mu,
                                 kVoigtAnchor);
  }
  return failures;
}

}  // namespace

/**
 * \brief Test entry point: the four A02 legs.
 * \param argc Forwarded to `Runtime::init`.
 * \param argv The argument vector.
 * \return 0 when every check passes, 1 otherwise.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int failures = 0;
  {
    // Every Field and cell lives in this block: the Kokkos views must be
    // destroyed BEFORE finalize(), or their deallocation aborts after it.
    Field<double> lambda("lambda", kN, kN);
    Field<double> mu("mu", kN, kN);
    fill_laminate(lambda, mu);
    failures += run_solve_one_step(lambda, mu);
    failures += run_newton_one_step(lambda, mu);
    failures += run_zero_steps(lambda, mu);
  }

  if (failures != 0) {
    std::fprintf(stderr,
                 "FAIL: m5.mean_stress_consistent: %d check(s) failed\n",
                 failures);
  } else {
    std::printf("PASS: m5.mean_stress_consistent (the reported mean stress "
                "belongs to the returned strain)\n");
  }
  alouette::Runtime::finalize();
  return failures == 0 ? 0 : 1;
}
