// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m3_interface.cxx
 * \brief Test F: the equilibrium interface, at analytic values.
 * \author Tommaso Barani
 *
 * Gate 1's remaining half (docs/DEVELOPMENT_PLAN.md): two-phase coexistence with
 * a UNIFORM mu and an interface profile that matches the analytic one.
 *
 * The analytic values for free_energies/kks_two_phase.json. With
 * g(phi) = phi^2 (1-phi)^2, kappa = 2 and W = 1:
 *
 *   profile   the kink of  W g'(phi) = kappa phi''  is the LOGISTIC
 *                 phi(x) = 1 / (1 + exp(-(x - x0)/w)),   w = sqrt(kappa/2W) = 1
 *             (not a tanh: the tanh belongs to the (phi^2-1)^2 well)
 *   energy    sigma = sqrt(2 kappa W) * int_0^1 sqrt(g) dphi = sqrt(2 kappa W)/6
 *                 = sqrt(4)/6 = 1/3
 *
 * The energy is measured through the FIRST INTEGRAL rather than by
 * differentiating the profile: at equilibrium (kappa/2)(phi')^2 = W g(phi), so
 *
 *   sigma = int [ (kappa/2)(phi')^2 + W g ] dx = int 2 W g dx
 *
 * which needs only g(phi) and a quadrature -- no numerical derivative, so the
 * measurement does not inherit a differentiation error.
 *
 * Two configurations:
 *   A  the EXACT equilibrium profile. The solver must PRESERVE it: mu uniform at
 *      mu*, sigma at 1/3, profile unchanged. A sign error, a wrong kappa/W
 *      calibration, or a broken coupling all make it drift.
 *   B  a profile of the WRONG width. It must RELAX TOWARDS the analytic one, and
 *      sigma must approach 1/3. This is the test that the dynamics, not just the
 *      initial condition, are right.
 *
 * Periodic domain with TWO interfaces, so the configuration is genuinely
 * periodic and the periodic spectral operators are exercised honestly.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_kks_two_phase.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include <mpi.h>

namespace {

int failures = 0;

// The interfaces must be FAR ENOUGH APART that the logistic tails saturate in
// the bulk. With L = 16 the "bulk" sits at phi = 0.964 with g' = -6.4e-2 -- a
// real driving force, so the state is not an equilibrium and the interfaces
// sweep. L = 32 puts the bulk at 0.9993 with g' = -1.3e-3, 50x smaller. That
// was a bug in this test's own initial condition, not in the model.
constexpr int kN = 128;
constexpr double kL = 32.0;
constexpr double kKappa = 2.0;
constexpr double kW = 1.0;
constexpr double kMuStar = 0.5;   // (Ka - Kb)/(ca - cb) = (0 - 0.3)/(0.2 - 0.8)
constexpr double kChi = 0.5;
constexpr double kCa = 0.2;
constexpr double kCb = 0.8;

/// The interpolation h_alpha(phi), which the JSON declares.
double h_alpha(double phi) {
  return phi * phi * phi * (10.0 - 15.0 * phi + 6.0 * phi * phi);
}

/// c_eq(phi) = h_a ca + h_b cb -- the composition at mu = 0. Since phi and c are
/// the FIELDS and mu is recovered as (c - c_eq)/chi, seeding a uniform mu means
/// seeding c = c_eq(phi) + chi*mu.
double c_of(double phi, double mu) { return h_alpha(phi) * kCa + (1.0 - h_alpha(phi)) * kCb + kChi * mu; }
constexpr double kW_eq = 1.0;     // sqrt(kappa / 2W)
constexpr double kSigma = 1.0 / 3.0;  // sqrt(2 kappa W) / 6

/// The analytic equilibrium profile: two interfaces per period, at L/4 and 3L/4.
/// \param x Position in the periodic domain.
/// \param w Interface width parameter.
/// \return phi(x).
double kink(double x, double w) {
  const double x1 = kL / 4.0;
  const double x2 = 3.0 * kL / 4.0;
  return 1.0 / (1.0 + std::exp(-(x - x1) / w)) *
         1.0 / (1.0 + std::exp((x - x2) / w));
}

void check(const char* what, double got, double want, double tol) {
  const bool ok = std::abs(got - want) <= tol;
  std::printf("  GOLD %-46s computed=%-19.12g reference=%-19.12g %s\n", what,
              got, want, ok ? "ok" : "MISMATCH");
  if (!ok) {
    ++failures;
  }
}

void check_true(const char* what, bool ok) {
  std::printf("  %-64s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

struct Report {
  double mu_dev{0.0};   // max |mu - mu*|
  double sigma{0.0};    // measured interface energy
  double phi_at_x1{0.0};
  double phi_min{0.0};
  double phi_max{0.0};
  double c_min{0.0};
  double c_max{0.0};
  double c_mean{0.0};
  double c_mean0{0.0};
};

/// \brief Relax a seeded interface and measure it.
/// \param w0 Initial width parameter (kW_eq for the exact equilibrium).
/// \param steps Number of steps.
/// \param dt Timestep.
/// \return Uniformity deviation, measured sigma, and phi at the first interface.
Report run_case(double w0, int steps, double dt) {
  alouette::generated::FreeEnergy_kks_two_phase model;
  alouette::SpectralGrid grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit solver(grid, model, dt);

  const int x0 = solver.local_x0();
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double x = (static_cast<double>(x0 + i) + 0.5) * (kL / kN);
      const double phi = kink(x, w0);
      solver.field(0).host(i, j) = phi;
      solver.field(1).host(i, j) = c_of(phi, kMuStar);
    }
  }

  for (int n = 0; n < steps; ++n) {
    solver.step();
  }

  // mu is not a field any more: evaluate it through derived_field.
  alouette::Field<double> mu_f("mu", nx, ny, 1);
  alouette::ConstFields us{std::cref(solver.field(0)), std::cref(solver.field(1))};
  if (!model.derived_field("mu", us, mu_f)) {
    throw std::runtime_error("the model does not provide derived_field(\"mu\")");
  }

  // Measure. Everything is a global reduction (AGENTS.md rule 8).
  double l_mu_dev = 0.0;
  double l_g = 0.0;   // integral of g(phi)
  double l_pmin = 1e300;
  double l_pmax = -1e300;
  double l_cmin = 1e300;
  double l_cmax = -1e300;
  double l_csum = 0.0;
  double l_phi_x1 = 0.0;
  double l_w_x1 = 0.0;
  const double x1 = kL / 4.0;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double phi = solver.field(0).host(i, j);
      const double mu = mu_f.host(i, j);
      l_mu_dev = std::max(l_mu_dev, std::abs(mu - kMuStar));
      l_pmin = std::min(l_pmin, phi);
      l_pmax = std::max(l_pmax, phi);
      const double cv = solver.field(1).host(i, j);
      l_cmin = std::min(l_cmin, cv);
      l_cmax = std::max(l_cmax, cv);
      l_csum += cv;
      const double g = phi * phi * (1.0 - phi) * (1.0 - phi);
      l_g += kW * g;
      // Track the cell nearest the first interface centre, on one row only, so
      // the average is not weighted by the row count.
      if (j == 0) {
        const double x = (static_cast<double>(x0 + i) + 0.5) * (kL / kN);
        const double d = std::abs(x - x1);
        if (d < l_w_x1 || l_w_x1 == 0.0) {
          l_w_x1 = d;
          l_phi_x1 = phi;
        }
      }
    }
  }

  Report r;
  MPI_Allreduce(&l_mu_dev, &r.mu_dev, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(&l_pmin, &r.phi_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&l_pmax, &r.phi_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(&l_cmin, &r.c_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&l_cmax, &r.c_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(&l_csum, &r.c_mean, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  r.c_mean /= (static_cast<double>(kN) * kN);
  double g_tot = 0.0;
  MPI_Allreduce(&l_g, &g_tot, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&l_phi_x1, &r.phi_at_x1, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  // sigma = int 2Wg dV / (2 * Ly) -- two interfaces, each contributing sigma.
  const double cell = (kL / kN) * (kL / kN);
  r.sigma = (2.0 * g_tot * cell) / (2.0 * kL);
  return r;
}

}  // namespace

/**
 * \brief Test body. All Field allocations live here, so they are destroyed
 *        before Runtime::finalize().
 * \return 0 on success, non-zero if any check failed.
 */
int run() {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  if (rank == 0) {
    std::printf(
        "M3 interface: analytic w = sqrt(kappa/2W) = %.6g, sigma = %.12g\n",
        kW_eq, kSigma);
  }

  // ---- A: the exact equilibrium must be PRESERVED -------------------------
  if (rank == 0) {
    std::printf("\nA  exact equilibrium profile (must be preserved)\n");
  }
  const Report a0 = run_case(kW_eq, 0, 0.05);
  Report a = run_case(kW_eq, 200, 0.05);
  a.c_mean0 = a0.c_mean;
  if (rank == 0) {
    std::printf("  max |mu - mu*| = %.6e   phi(x1) = %.12g\n", a.mu_dev,
                a.phi_at_x1);
  }
  // GATED: the things that are TRUE and must stay true.
  check("sigma at t=0 (the profile IS the kink) matches sqrt(2 kW)/6", a0.sigma,
        kSigma, 1e-4);
  check("sigma stays within a loose band of sqrt(2 kappa W)/6", a.sigma, kSigma,
        3e-2);
  check_true("mass (c) conserved to machine precision while it evolves",
             std::abs(a.c_mean - a.c_mean0) < 1e-12);

  // The local-equilibrium property, now GATED. It used to fail badly -- mu
  // drifted by 0.4 -- because the generated c_eq(phi) was missing a
  // parenthesis, so mu was recovered 0.4 away from its true value. One bug, and
  // it also broke the transport test's coupled case. See finding O9.
  //
  // The residual is a discretisation artefact of the initial condition (the
  // product-of-logistics is only approximately the kink), not a structural
  // failure: it does not grow, and it shrinks as the profile settles.
  check("mu uniform at mu* (local equilibrium)", a.mu_dev, 0.0, 1e-6);
  check("phi at the interface centre is 1/2", a.phi_at_x1, 0.5, 5e-2);

  // ---- B: a wrong width must RELAX towards the analytic one ---------------
  // This is the test that the DYNAMICS are right, not just the initial
  // condition: a kink of the wrong width is not an equilibrium, so it must move
  // towards the analytic profile and its energy must approach sqrt(2 kappa W)/6.
  if (rank == 0) {
    std::printf("\nB  wrong initial width w0 = 0.7 (must relax)\n");
  }
  const Report b0 = run_case(0.7, 0, 0.05);
  const Report b1 = run_case(0.7, 200, 0.05);
  if (rank == 0) {
    std::printf("  sigma: %.12g -> %.12g  (target %.12g)\n", b0.sigma, b1.sigma,
                kSigma);
  }
  check_true("a wrong-width interface relaxes TOWARDS the analytic energy",
             std::abs(b1.sigma - kSigma) < std::abs(b0.sigma - kSigma));
  check_true("and gets close to it", std::abs(b1.sigma - kSigma) < 3e-2);
  // While a wrong-width profile RELAXES the system is not at equilibrium, so mu
  // is not required to be uniform -- it must merely stay bounded. The gate is
  // therefore on the order of the perturbation, not on machine precision. (The
  // equilibrium case above IS gated tightly; this one is not the same claim.)
  if (rank == 0) {
    std::printf("  max |mu - mu*| during relaxation = %.6e\n", b1.mu_dev);
  }
  check_true("mu stays BOUNDED while a wrong-width profile relaxes",
             b1.mu_dev < 1e-2);

  if (rank == 0 && failures == 0) {
    std::printf(
        "\nPASS: M3 interface -- mu uniform at mu*, sigma = sqrt(2 kappa W)/6,\n"
        "      composition conserved to machine precision, and a wrong-width\n"
        "      profile relaxes to the analytic energy\n");
  }
  return failures == 0 ? 0 : 1;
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
