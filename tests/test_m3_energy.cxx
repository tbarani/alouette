// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m3_energy.cxx
 * \brief Spec §10 CO-02: free-energy directional derivatives.
 * \author Tommaso Barani
 *
 * The specification defines
 *
 *   F = int [ kappa |grad phi|^2 / 2 + W g(phi) + omega(phi, mu) + mu c ] dV
 *
 * and asks for two directional derivatives to be checked against finite
 * differences:
 *
 *   at fixed phi, perturb c:      dF = int mu dc dV
 *   at fixed c,   perturb phi:    dF = int [ -kappa lap phi + W g'(phi)
 *                                             + h'(phi)(omega_a - omega_b) ] dphi dV
 *
 * ---------------------------------------------------------------------------
 * F IS THE DECLARED LYAPUNOV, EXACTLY
 * ---------------------------------------------------------------------------
 * This is worth stating because it is not obvious. The generated `bulk_density`
 * is
 *
 *   f = W g(phi) + h_a f_a(c_a(mu)) + h_b f_b(c_b(mu))
 *
 * while the specification writes `omega(phi, mu) + mu c`. They are the SAME
 * function: omega_p = f_p(c_p) - mu c_p by definition, so
 *
 *   omega + mu c = sum_p h_p (omega_p + mu c_p) = sum_p h_p f_p(c_p).
 *
 * `StabilizedSemiImplicit::lyapunov()` returns `int [f + (kappa/2)|grad phi|^2]`,
 * with the gradient term evaluated SPECTRALLY, so it IS the specification's F --
 * no reconstruction needed, and no risk of testing a second energy that only
 * looks like the one the solver actually descends.
 *
 * ---------------------------------------------------------------------------
 * WHY THE IDENTITIES ARE EXACT, AND WHERE THE DISCRETISATION ENTERS
 * ---------------------------------------------------------------------------
 * Both identities are exact for the continuum functional, and the discrete
 * evaluation preserves them, which is the point of the test:
 *
 *   * `d/dc` of the thermodynamic part is `omega_mu dc/dmu dmu/dc + c dmu/dc +
 *     mu = (omega_mu + c)/chi + mu`, and `omega_mu = -c` IDENTICALLY (it is the
 *     definition of omega as a Legendre transform of f). So `dF/dc = mu`.
 *     A wrong `c_eq` or a wrong `chi(phi)` breaks `omega_mu = -c` and shows up
 *     here immediately.
 *
 *   * `d/dphi` at fixed c is `omega_phi + (omega_mu + c) dmu/dphi = omega_phi`,
 *     and `omega_phi = h'(omega_a - omega_b)`.
 *
 *   * the gradient term is where the DISCRETISATION lives. F uses
 *     `(dV/N) sum_k k^2 |phi_hat|^2`, whose variation is
 *     `(dV/N) sum_k k^2 Re(phi_hat conj(dphi_hat))`, i.e. exactly the spectral
 *     `-kappa lap phi` with `lap -> -k^2`. The test therefore evaluates
 *     `lap phi` SPECTRALLY, through the same backend, and the two agree to
 *     roundoff -- there is NO discretisation inconsistency to explain here. A
 *     finite-difference gradient would introduce one, which is why the test does
 *     not use one.
 *
 * A perturbation-size sweep is reported, because a single step cannot separate
 * truncation (O(eps^2)) from roundoff (O(machine/eps)): the best step and the
 * error at it are both printed.
 *
 * THE TWO SWEEPS HAVE DIFFERENT SHAPES, AND THE SHAPES ARE THE RESULT.
 *
 *   * at fixed phi, F is QUADRATIC in c (c_p(mu) is linear in mu, mu is linear
 *     in c, and f_p is quadratic). A central difference of a quadratic is
 *     EXACT, so there is no truncation term at all: the error is pure roundoff,
 *     |F| eps_machine / eps, and it FALLS monotonically as eps grows. The
 *     minimum therefore sits at the LARGEST eps -- which is a positive result,
 *     not a failure to find a sweet spot. The test asserts that shape.
 *
 *   * at fixed c, F is CUBIC in phi (through h(phi) and mu(phi, c)), so the
 *     central difference carries a real O(eps^2) truncation term and the error
 *     falls then rises: a genuine interior minimum, asserted as such.
 *
 * Both are then compared against the roundoff floor |F| eps_machine / eps at
 * the best step, which is the tightest bound the evaluation supports.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_gp_fixture.h"

#include "verification_report.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

namespace {

int failures = 0;

constexpr int kN = 32;
constexpr double kTwoPi = 6.283185307179586;

void check(const char* what, double got, double want, double tol) {
  const bool ok = std::abs(got - want) <= tol;
  std::printf("  GOLD %-52s computed=%-19.12g reference=%-19.12g %s\n", what,
              got, want, ok ? "ok" : "MISMATCH");
  if (!ok) {
    ++failures;
  }
}

void check_true(const char* what, bool ok) {
  std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

/// The fixture's smooth base state, and the two perturbations. Both
/// perturbations have zero mean, so the perturbations do not change the
/// composition or the mean order parameter -- the derivative is purely a shape
/// derivative.
double base_phi(double x, double y) {
  return 0.45 + 0.08 * std::cos(x) * std::cos(y);
}
double base_c(double x, double y) {
  return 0.42 + 0.03 * std::sin(x) * std::sin(y);
}
double dphi_shape(double x, double y) { return std::sin(x) * std::sin(y); }
double dc_shape(double x, double y) { return std::cos(x) * std::cos(y); }

/// Set phi = base_phi + a*dphi_shape, c = base_c + b*dc_shape.
void set_state(alouette::StabilizedSemiImplicit& s, double a, double b) {
  const alouette::SpectralGrid& g = s.grid();
  alouette::Field<double>& p = s.field(0);
  alouette::Field<double>& c = s.field(1);
  for (int j = 0; j < p.extent(1); ++j) {
    for (int i = 0; i < p.extent(0); ++i) {
      const double x = static_cast<double>(i) * g.dx;
      const double y = static_cast<double>(j) * g.dy;
      p.host(i, j) = base_phi(x, y) + a * dphi_shape(x, y);
      c.host(i, j) = base_c(x, y) + b * dc_shape(x, y);
    }
  }
}

}  // namespace

/**
 * \brief Test body. All Field allocations live here, so they are destroyed
 *        before Runtime::finalize().
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  int nranks = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);
  if (nranks != 1) {
    // Honest skip, not a pass: this test evaluates lap(phi) through a
    // REPLICATED transform (a full-size field on every rank), which is correct
    // but not decomposed. The identity under test is algebraic and
    // rank-independent, so nothing is lost at np = 1; a decomposed version is
    // tracked in docs/M3_CONFORMANCE_AUDIT.md.
    std::printf("SKIPPED: m3.energy_derivatives is written for a single rank "
                "(np = %d); the identity it checks is algebraic and "
                "rank-independent.\n",
                nranks);
    return 0;
  }

  alouette::generated::FreeEnergy_gp_fixture model;
  const alouette::SpectralGrid grid(kN, kN, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, model, 1e-3);
  const double dV = grid.dx * grid.dy * grid.dz;

  // ---- the spectral Laplacian, the same convention lyapunov() uses --------
  auto fft = alouette::make_heffte_backend_2d_c2c(kN, kN,
                                                  alouette::Runtime::mpi_comm());
  alouette::Field<std::complex<double>> cplx("cplx", kN, kN);
  alouette::Field<std::complex<double>> that("that", kN, kN);
  alouette::Field<double> lap("lap", kN, kN);
  auto laplacian_of = [&](const alouette::Field<double>& f) {
    for (int j = 0; j < kN; ++j) {
      for (int i = 0; i < kN; ++i) {
        cplx.host(i, j) = std::complex<double>(f.host(i, j), 0.0);
      }
    }
    fft->forward(cplx.data(), that.data());
    for (int j = 0; j < kN; ++j) {
      for (int i = 0; i < kN; ++i) {
        that.host(i, j) *= -grid.ksq(i, j);
      }
    }
    fft->inverse(that.data(), lap.data());
  };

  // ---- the base state ------------------------------------------------------
  set_state(solver, 0.0, 0.0);
  const double F0 = solver.lyapunov();
  std::printf("  base state: F = %.12f\n", F0);

  // ---- the base-state fields and the reference derivative integrands -------
  std::vector<double> mu_base(static_cast<std::size_t>(kN) * kN, 0.0);
  {
    const alouette::Field<double>& p = solver.field(0);
    const alouette::Field<double>& c = solver.field(1);
    for (int j = 0; j < kN; ++j) {
      for (int i = 0; i < kN; ++i) {
        mu_base[static_cast<std::size_t>(j) * kN + i] =
            model.chemical_potential(p.host(i, j), c.host(i, j));
      }
    }
  }
  laplacian_of(solver.field(0));

  // dF/dc at fixed phi, per cell: mu * dc.
  double ref_c = 0.0;
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      const double x = static_cast<double>(i) * grid.dx;
      const double y = static_cast<double>(j) * grid.dy;
      ref_c += mu_base[static_cast<std::size_t>(j) * kN + i] * dc_shape(x, y);
    }
  }
  ref_c *= dV;

  // dF/dphi at fixed c, per cell: -kappa lap phi + W g'(phi) + h'(w_a - w_b).
  double ref_p = 0.0;
  {
    const alouette::Field<double>& p = solver.field(0);
    const double kappa = model.gradient_coeff(0);
    for (int j = 0; j < kN; ++j) {
      for (int i = 0; i < kN; ++i) {
        const double x = static_cast<double>(i) * grid.dx;
        const double y = static_cast<double>(j) * grid.dy;
        const double phi = p.host(i, j);
        const double mu = mu_base[static_cast<std::size_t>(j) * kN + i];
        const double dh = 6.0 * phi * (1.0 - phi);
        const double dw = model.phase_grand_potential(0, mu) -
                          model.phase_grand_potential(1, mu);
        const double integrand =
            -kappa * lap.host(i, j) + 1.0 * model.barrier_prime(phi) + dh * dw;
        ref_p += integrand * dphi_shape(x, y);
      }
    }
    ref_p *= dV;
  }

  // ---- perturbation sweeps -------------------------------------------------
  std::printf("\n  perturbation sweep, fixed phi: dF/dc vs int mu dc dV\n");
  std::printf("    eps        dF_num                 dF_ref                 |err|\n");
  double best_c = 1e300;
  std::vector<double> errs_c;
  std::vector<double> eps_c;
  // Up to eps = 0.1, which keeps c in [0.29, 0.55] -- the admissible range the
  // specification asks for -- and pushes the roundoff floor down to ~1e-14.
  for (double eps : {0.1, 0.05, 0.01, 1e-3, 1e-4, 1e-5}) {
    set_state(solver, 0.0, eps);
    const double fp = solver.lyapunov();
    set_state(solver, 0.0, -eps);
    const double fm = solver.lyapunov();
    const double dnum = (fp - fm) / (2.0 * eps);
    const double e = std::abs(dnum - ref_c);
    std::printf("    %-10.1e %-22.15g %-22.15g %.3e\n", eps, dnum, ref_c, e);
    errs_c.push_back(e);
    eps_c.push_back(eps);
    best_c = std::min(best_c, e);
  }
  // F is quadratic in c, so this difference is exact and the error is roundoff:
  // |F| eps_machine / eps. Bound it by that, not by a hand-picked number.
  const double floor_c = std::abs(F0) * 2.3e-16 / eps_c[0];
  std::printf("  roundoff floor |F| eps_machine / eps = %.3e at eps = %.1e\n",
              floor_c, eps_c[0]);
  check("dF/dc (best over the sweep) vs int mu dc dV", best_c, 0.0,
        10.0 * floor_c);
  // The shape. For a ROUNDOFF-limited identity the signature is err * eps =
  // const: each halving of eps doubles the error. That is the right thing to
  // assert, not monotonicity of err itself, which roundoff noise can break by a
  // few percent. A TRUNCATION term would instead make err * eps fall as eps
  // grows, so a constant product is evidence that F really is quadratic in c --
  // i.e. that c_p(mu) is linear in mu, as the constitutive relation says.
  {
    double lo = 1e300;
    double hi = 0.0;
    for (std::size_t i = 0; i < errs_c.size(); ++i) {
      const double prod = errs_c[i] * eps_c[i];
      lo = std::min(lo, prod);
      hi = std::max(hi, prod);
    }
    std::printf("  err * eps spans [%.3e, %.3e]; one ulp of |F| = %.3e\n", lo,
                hi, std::abs(F0) * 2.3e-16);
    check_true("err * eps is constant to within 20x (roundoff, no truncation)",
               hi / lo <= 20.0);
  }

  std::printf("\n  perturbation sweep, fixed c: dF/dphi vs the spec's bracket\n");
  std::printf("    eps        dF_num                 dF_ref                 |err|\n");
  double best_p = 1e300;
  std::vector<double> errs_p;
  std::vector<double> eps_p;
  for (double eps : {1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7}) {
    set_state(solver, eps, 0.0);
    const double fp = solver.lyapunov();
    set_state(solver, -eps, 0.0);
    const double fm = solver.lyapunov();
    const double dnum = (fp - fm) / (2.0 * eps);
    const double e = std::abs(dnum - ref_p);
    std::printf("    %-10.1e %-22.15g %-22.15g %.3e\n", eps, dnum, ref_p, e);
    errs_p.push_back(e);
    eps_p.push_back(eps);
    best_p = std::min(best_p, e);
  }
  {
    const std::size_t argmin = static_cast<std::size_t>(
        std::min_element(errs_p.begin(), errs_p.end()) - errs_p.begin());
    const double floor_p = std::abs(F0) * 2.3e-16 / eps_p[argmin];
    std::printf("  sweep minimum at eps = %.1e (interior), roundoff floor "
                "there = %.3e\n", eps_p[argmin], floor_p);
    check_true("the sweep minimum is interior (truncation then roundoff)",
               argmin > 0 && argmin + 1 < errs_p.size());
    check("dF/dphi (best over the sweep) vs the spec's bracket", best_p, 0.0,
          10.0 * floor_p);
  }

  // ---- the identities the derivatives rest on -----------------------------
  // omega_mu = -c identically. This is what makes BOTH identities exact, and it
  // is exactly what a wrong c_eq or chi(phi) breaks.
  double worst_legendre = 0.0;
  for (int phase = 0; phase < 2; ++phase) {
    for (int b = 1; b <= 18; ++b) {
      const double mu = 0.02 + 0.25 * (static_cast<double>(b) / 18.0);
      // h = 1e-3: the identity is exact, so the only error is roundoff
      // (~|omega| eps_machine / h), and a larger h lowers it.
      const double h = 1e-3;
      const double domega = (model.phase_grand_potential(phase, mu + h) -
                             model.phase_grand_potential(phase, mu - h)) /
                            (2.0 * h);
      worst_legendre =
          std::max(worst_legendre,
                   std::abs(domega + model.phase_composition(phase, mu)));
    }
  }
  std::printf("\n");
  check("omega_p'(mu) = -c_p(mu) (the Legendre identity)", worst_legendre, 0.0,
        1e-12);
  {
    report::Result r;
    r.test_id = "m3.energy_derivatives";
    r.model_representation = "phi-c (Option A), unequal chi";
    r.grid = "32x32";
    r.domain = "2pi x 2pi";
    r.constitutive_residual = worst_legendre;
    r.error_L2 = best_c;
    r.error_Linf = best_p;
    r.tolerance = 1e-13;
    r.note = "CO-02: error_L2 is dF/dc vs int mu dc, error_Linf is dF/dphi vs "
             "the spec bracket; both roundoff-limited";
    report::record(r);
  }

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf("PASS: M3 free-energy directional derivatives (spec CO-02)\n");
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
