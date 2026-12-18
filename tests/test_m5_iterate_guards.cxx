// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m5_iterate_guards.cxx
 * \brief A01 (the 2026-11-09 audit): `m5.iterate_mean_guard`: the
 *        pre-projection monitor must not terminate `MechanicsCell::solve`
 *        OR `MechanicsCell::solve_newton` on a divergence-free seed with the
 *        WRONG MEAN.
 * \author Tommaso Barani
 *
 * WHY THIS CHECK EXISTS. Both drivers document the iterate as writable and
 * evaluate the monitor BEFORE the projection that imposes the k = 0 mean
 * pin. The seed `strain(0) = 0` under a unit `xx` load has `sigma == 0`,
 * hence `div sigma == 0`: pre-fix `eta = 0`, `solve()`/`solve_newton()`
 * returned `true` at `it == 0`, and `mean_strain(0) = 0`, `mean_stress(0) =
 * 0` were reported as converged. The fix (audit option (a): only a
 * PROJECTED iterate may declare convergence) forces one projection; the
 * converged answer is unchanged, and `iterations() >= 2` is the direct pin.
 *
 * THE FIXTURE. A 50/50 two-layer laminate along x with `lambda = mu = 1` in
 * phase 1 and `4` in phase 2, loaded by `E = e_xx`, on the h = 1, 16 x 16
 * plane-strain grid. The exact laminate answer follows in closed form:
 * `eps_xx = 1` is uniform; equilibrium forces `sigma_xx` constant across the
 * layers; `eps_yy` relaxes per phase and `eps_zz = 0` is the 2D constraint.
 * With `e_i = (sigma0 - (lambda_i + 2 mu_i)) / lambda_i` and
 * `<eps_yy> = 0`: `(sigma0 - 3) + (sigma0 - 12)/4 = 0`, so
 * `sigma0 = 24/5 = 4.8`: the laminate anchor this check pins.
 *
 * THE NEWTON LEG. The v1 Newton driver is the HOMOGENEOUS-tangent scope (a
 * spatially varying K is refused, note D13), so it cannot take the built-in
 * `IsotropicLaw` on this heterogeneous fixture. The test-local
 * `FrozenTangentLaw` returns the SAME heterogeneous laminate stress and the
 * CONSTANT reference stiffness `C0` as the tangent. Then `J = I - symbol(K -
 * C0) = I`, so the Newton update is exactly the plain Lippmann-Schwinger
 * fixed point with reference `C0`: the Newton driver's own code path (the
 * monitor, the projection, the fall-through), with a well-defined answer
 * this check pins to the same 4.8.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/mechanics/IsotropicLaw.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"

#include <mpi.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <vector>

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
/// Phase 1 first Lame coefficient (and shear modulus: the `lambda == mu`
/// convention keeps the closed form one number).
constexpr double kLam1 = 1.0;
/// Phase 2 first Lame coefficient.
constexpr double kLam2 = 4.0;

/// Convergence tolerance on the monitor eta (pre-registered, the m5 value).
constexpr double kEtaTol = 1e-10;
/// Outer-iteration budget (the guarded solve needs 2; the Newton leg runs
/// the fixed-point contraction to the same tolerance).
constexpr int kMaxIter = 2000;
/// Absolute tolerance on the mean strain (the k = 0 bookkeeping is exact;
/// only the summation roundoff remains).
constexpr double kMeanStrainTol = 1e-12;
/// Relative GOLD margin on the laminate anchor (the discrete answer is
/// exact; only the solve tolerance at a stress scale of 4.8 remains, so the
/// m5.laminate_exact 1e-8 convention applies).
constexpr double kAnchorTol = 1e-8;

/// The exact laminate `C*_xxxx` of the fixture (derivation in the file
/// header): `24/5`.
constexpr double kLaminateAnchor = 24.0 / 5.0;

/// The reference stiffness `C0` of the fixture: the D4 midpoint of the
/// extremes, `(1 + 4)/2` for both Lame coefficients.
constexpr double kLambda0 = 0.5 * (kLam1 + kLam2);
/// The reference shear modulus (see above).
constexpr double kMu0 = 0.5 * (kLam1 + kLam2);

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
 * \brief Fill the laminate fixture into the lambda and mu voxel fields.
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
 * \brief Assert the two guarded-solve expectations on one converged cell.
 * \param label The leg's label, for the printed lines.
 * \param cell  The solved cell.
 * \return The number of failed checks.
 */
int check_guarded_answer(const std::string& label, const MechanicsCell& cell) {
  int failures = 0;
  failures += check(cell.iterations() >= 2,
                    label + ": the convergence exit must not happen at the "
                            "unprojected seed (iterations() >= 2)");
  const std::string mean_strain_name = label + ".mean_strain_xx";
  const std::string mean_stress_name = label + ".mean_stress_xx";
  failures += gold::check_abs(mean_strain_name.c_str(), cell.mean_strain(0),
                              1.0, kMeanStrainTol);
  failures += gold::check(mean_stress_name.c_str(), cell.mean_stress(0),
                          kLaminateAnchor, kAnchorTol);
  std::printf("  %s: iterations=%d residual=%.3e mean_strain(0)=%.17g "
              "mean_stress(0)=%.17g\n",
              label.c_str(), cell.iterations(), cell.residual(),
              cell.mean_strain(0), cell.mean_stress(0));
  return failures;
}

/**
 * \brief The `solve()` leg of `m5.iterate_mean_guard`.
 * \return The number of failed checks.
 */
int run_solve_leg() {
  const alouette::SpectralGrid grid(kN, kN, kL, kLy);
  Field<double> lambda("lambda", kN, kN);
  Field<double> mu("mu", kN, kN);
  fill_laminate(lambda, mu);
  std::optional<MechanicsCell> cell;
  cell.emplace(grid, alouette::Runtime::mpi_comm(), lambda, mu,
               GreenOperatorKind::WillotHEX1, kAutoMidpoint, kAutoMidpoint,
               false);
  cell->set_applied_strain(
      std::array<double, kStrainComponents>{1.0, 0.0, 0.0, 0.0, 0.0, 0.0});
  for (int a = 0; a < kStrainComponents; ++a) {
    Field<double>& e = cell->strain(a);
    for (int k = 0; k < e.extent(2); ++k) {
      for (int j = 0; j < e.extent(1); ++j) {
        for (int i = 0; i < e.extent(0); ++i) {
          e.host(i, j, k) = 0.0;  // the wrong-mean seed: strain == 0
        }
      }
    }
  }
  const bool converged = cell->solve(kMaxIter, kEtaTol);
  int failures = check(converged, "solve: the wrong-mean seed must converge");
  failures += check_guarded_answer("solve", *cell);
  return failures;
}

/**
 * \brief The `solve_newton()` leg of `m5.iterate_mean_guard`.
 * \return The number of failed checks.
 */
int run_newton_leg() {
  const alouette::SpectralGrid grid(kN, kN, kL, kLy);
  Field<double> lambda("lambda", kN, kN);
  Field<double> mu("mu", kN, kN);
  fill_laminate(lambda, mu);
  m5ref::FrozenTangentLaw law(lambda, mu, kLambda0, kMu0);
  std::optional<MechanicsCell> cell;
  cell.emplace(grid, alouette::Runtime::mpi_comm(), law,
               GreenOperatorKind::WillotHEX1, kLambda0, kMu0, false);
  cell->set_applied_strain(
      std::array<double, kStrainComponents>{1.0, 0.0, 0.0, 0.0, 0.0, 0.0});
  for (int a = 0; a < kStrainComponents; ++a) {
    Field<double>& e = cell->strain(a);
    for (int k = 0; k < e.extent(2); ++k) {
      for (int j = 0; j < e.extent(1); ++j) {
        for (int i = 0; i < e.extent(0); ++i) {
          e.host(i, j, k) = 0.0;  // the wrong-mean seed: strain == 0
        }
      }
    }
  }
  const bool converged = cell->solve_newton(kMaxIter, kEtaTol);
  int failures =
      check(converged, "solve_newton: the wrong-mean seed must converge");
  failures += check_guarded_answer("solve_newton", *cell);
  return failures;
}

/**
 * \brief Verify IsotropicLaw owns copies of its Lame fields after temporaries die.
 * \return The number of failed checks.
 */
int run_isotropic_owned_copy_leg() {
  using alouette::homogenization::mechanics::IsotropicLaw;
  std::unique_ptr<IsotropicLaw> law;
  {
    Field<double> lambda("tmp_lambda", kN, kN);
    Field<double> mu("tmp_mu", kN, kN);
    fill_laminate(lambda, mu);
    law = std::make_unique<IsotropicLaw>(lambda, mu);
    for (int j = 0; j < kN; ++j) {
      for (int i = 0; i < kN; ++i) {
        lambda.host(i, j, 0) = 1.0e9;
        mu.host(i, j, 0) = 1.0e9;
      }
    }
  }
  std::vector<Field<double>> strain;
  std::vector<Field<double>> sigma;
  strain.reserve(kStrainComponents);
  sigma.reserve(kStrainComponents);
  for (int a = 0; a < kStrainComponents; ++a) {
    strain.emplace_back("tmp_eps_" + std::to_string(a), kN, kN);
    sigma.emplace_back("tmp_sig_" + std::to_string(a), kN, kN);
  }
  constexpr std::array<double, kStrainComponents> kEps = {
      0.01, -0.004, 0.002, 0.003, -0.001, 0.005};
  for (int a = 0; a < kStrainComponents; ++a) {
    for (int j = 0; j < kN; ++j) {
      for (int i = 0; i < kN; ++i) {
        strain[static_cast<std::size_t>(a)].host(i, j, 0) =
            kEps[static_cast<std::size_t>(a)];
      }
    }
  }
  law->stress(strain, sigma);
  const double tr = kEps[0] + kEps[1] + kEps[2];
  double max_err = 0.0;
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      const double lam = (i >= kSplit) ? kLam2 : kLam1;
      const double mu = lam;
      for (int a = 0; a < 3; ++a) {
        const double expected = lam * tr + 2.0 * mu * kEps[static_cast<std::size_t>(a)];
        max_err = std::max(max_err,
            std::abs(sigma[static_cast<std::size_t>(a)].host(i, j, 0) - expected));
      }
      for (int a = 3; a < kStrainComponents; ++a) {
        const double expected = 2.0 * mu * kEps[static_cast<std::size_t>(a)];
        max_err = std::max(max_err,
            std::abs(sigma[static_cast<std::size_t>(a)].host(i, j, 0) - expected));
      }
    }
  }
  return gold::check_le("isotropic.owned_copy_err", max_err, 1e-13);
}

}  // namespace

/**
 * \brief Test entry point: both driver legs, `solve()` then `solve_newton()`.
 *
 * `argv[1]` optionally selects a single leg (`solve` or `newton`) for
 * debugging; the registered ctest entry runs both.
 *
 * \param argc Forwarded to `Runtime::init`.
 * \param argv The argument vector.
 * \return 0 when every check passes, 1 otherwise, 2 on a usage error.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const std::string mode =
      (argc > 1) ? std::string(argv[1]) : std::string("both");
  int failures = 0;
  if (mode == "both" || mode == "solve") {
    failures += run_solve_leg();
  }
  if (mode == "both" || mode == "newton") {
    failures += run_newton_leg();
  }
  if (mode == "both") {
    failures += run_isotropic_owned_copy_leg();
  }
  if (mode != "both" && mode != "solve" && mode != "newton") {
    std::fprintf(stderr, "usage: %s [both|solve|newton]\n",
                 argc > 0 ? argv[0] : "test_m5_iterate_guards");
    alouette::Runtime::finalize();
    return 2;
  }
  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m5.iterate_mean_guard: %d check(s) failed\n",
                 failures);
  } else {
    std::printf("PASS: m5.iterate_mean_guard (solve and solve_newton refuse "
                "the unprojected seed)\n");
  }
  alouette::Runtime::finalize();
  return failures == 0 ? 0 : 1;
}
