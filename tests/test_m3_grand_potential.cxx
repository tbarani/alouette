// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m3_grand_potential.cxx
 * \brief M3: the grand-potential model's local equilibrium, at exact values.
 * \author Tommaso Barani
 *
 * The first gate of M3 (docs/DEVELOPMENT_PLAN.md) is that two-phase coexistence
 * recovers the common-tangent compositions with a uniform mu. This test checks
 * the pieces that can be checked EXACTLY, before any time integration is
 * trusted, because a wrong Legendre transform or a wrong offset would otherwise
 * only show up as a subtly wrong growth rate much later.
 *
 * The declaration is free_energies/kks_two_phase.json: two parabolas with the
 * SAME curvature (chi = 0.5) and DIFFERENT offsets (Ka = 0, Kb = 0.3), so the
 * common-tangent equilibrium sits at
 *
 *     mu* = (Ka - Kb) / (ca - cb) = (0 - 0.3) / (0.2 - 0.8) = 1/2
 *
 * which is a non-trivial constant. mu* = 0 is the degenerate equal-offset case
 * and would never exercise the offset handling -- that is exactly why the
 * declaration does not use it.
 *
 * Every expected number below was derived independently with sympy, not read
 * off a run of this code:
 *
 *   mu*                = 1/2
 *   omega_a(mu*)       = omega_b(mu*) = -13/80
 *   h_a'(1/2)          = 15/8
 *   g'(1/2)            = 0
 *   c(1/2, mu*)        = 3/4
 *   bulk f(1/2, mu*)   = 11/40
 *
 * so at (phi, mu) = (1/2, 1/2) BOTH components of the explicit right-hand side
 * must vanish: the barrier slope is zero, the phase driving forces cancel, and
 * there is nothing to diffuse.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"

#include "free_energy_kks_two_phase.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check_close(const char* what, double got, double want, double tol) {
  const bool ok = std::abs(got - want) <= tol;
  std::printf("  GOLD %-42s computed=%-19.12g reference=%-19.12g %s\n", what,
              got, want, ok ? "ok" : "MISMATCH");
  if (!ok) {
    ++failures;
  }
}

void check_true(const char* what, bool ok) {
  std::printf("  %-58s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

constexpr int kN = 8;

/**
 * \brief Test body.
 *
 * Everything that allocates a `Field` lives HERE, not in main: a Field holds a
 * Kokkos view, so a Field destroyed after `Runtime::finalize()` aborts inside
 * Kokkos ("allocation is being deallocated after Kokkos::finalize was called").
 * That is the reason every test in this suite has this shape, and an earlier
 * revision of this file did not -- it passed every check and still exited 134.
 *
 * \return 0 on success, non-zero if any check failed.
 */
int run() {
  alouette::generated::FreeEnergy_kks_two_phase model;

  std::printf("M3 grand-potential (kks_two_phase)\n");

  // ---- field layout ------------------------------------------------------
  // Option A: phi is the non-conserved order parameter, c the CONSERVED
  // composition, and mu is recovered from them rather than evolved.
  check_true("one non-conserved field (phi) and one conserved (c)",
             model.n_nonconserved() == 1 && model.n_conserved() == 1);
  check_true("only the composition conserves mass",
             !model.conserves_mass(0) && model.conserves_mass(1));

  // ---- uniform state at the common-tangent equilibrium -------------------
  alouette::Field<double> phi("phi", kN, kN);
  alouette::Field<double> c("c", kN, kN);
  // phi = 1/2 and c = c_eq(1/2) + chi*mu*, i.e. mu = mu* = 1/2 uniformly.
  // c_eq(1/2) = h_a(1/2)*0.2 + h_b(1/2)*0.8 = 0.5.
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      phi.host(i, j) = 0.5;
      c.host(i, j) = 0.5 + 0.5 * 0.5;
    }
  }
  alouette::ConstFields u{std::cref(phi), std::cref(c)};

  alouette::Field<double> n_phi("n_phi", kN, kN);
  alouette::Field<double> n_mu("n_mu", kN, kN);
  alouette::Fields rhs{std::ref(n_phi), std::ref(n_mu)};
  model.explicit_rhs(u, rhs);

  check_close("explicit_rhs[phi] at (1/2, mu*)", n_phi.host(0, 0), 0.0, 1e-14);
  // The composition's source is the REFERENCE-SPLIT form, not c_eq:
  //     n_c = M*mu - Dref*c
  // which combined with L_c = -Dref k^2 and P_c = -k^2 gives exactly
  // div(M grad mu) for ANY Dref. Here M = 1, Dref = M/min(chi) = 2, mu = 1/2,
  // c = 3/4, so n_c = 0.5 - 1.5 = -1.
  check_close("explicit_rhs[c] at (1/2, mu*) = M*mu - Dref*c", n_mu.host(0, 0),
              -1.0, 1e-14);

  // ---- the derived composition ------------------------------------------
  // This is the quantity every validation layer needs and the reason
  // Model::derived_field exists: c is not a field.
  alouette::Field<double> mu("mu", kN, kN);
  alouette::Field<double> untouched("untouched", kN, kN);
  untouched.host(0, 0) = -123.0;
  check_true("derived_field(\"mu\") is provided", model.derived_field("mu", u, mu));
  check_close("recovered mu at (1/2, mu*)", mu.host(0, 0), 0.5, 1e-14);
  // c IS a field now, so it must NOT be offered as a derived one: a model that
  // answered here would be handing back a field under a diagnostic name.
  check_true("derived_field(\"c\") is NOT provided (c is a field)",
             !model.derived_field("c", u, untouched));

  // An unknown key must be REFUSED, not silently filled: the default returns
  // false and leaves `out` untouched, and a caller that ignored the return
  // value would otherwise plot zeros.
  check_true("derived_field(\"not_a_field\") returns false",
             !model.derived_field("not_a_field", u, untouched));
  check_close("...and leaves the output untouched", untouched.host(0, 0), -123.0,
              0.0);

  // ---- the Helmholtz bulk density ---------------------------------------
  alouette::Field<double> bulk("bulk", kN, kN);
  model.bulk_density(u, bulk);
  check_close("bulk f at (1/2, mu*)", bulk.host(0, 0), 11.0 / 40.0, 1e-14);
  (void)mu;

  // ---- the mu operator must be CONSTANT-COEFFICIENT ----------------------
  // This is the whole point of the matched-susceptibility restriction: the
  // diffusion symbol is -(M/chi) k^2 with no spatial dependence, so it is
  // exactly diagonal in Fourier space. chi = 0.5, M = 1 gives -2 k^2.
  alouette::SpectralGrid grid(kN, kN, 1.0, 1.0);
  alouette::Field<std::complex<double>> L("L", kN, kN);
  model.linear_symbol(1, grid, L);
  const double k2 = grid.ksq(1, 0);
  check_close("linear_symbol[c] = -(M/chi) k^2", L.host(1, 0).real(),
              -2.0 * k2, 1e-13);

  // The order parameter's symbol carries the gradient term, -L kappa k^2.
  model.linear_symbol(0, grid, L);
  check_close("linear_symbol[phi] = -L kappa k^2", L.host(1, 0).real(),
              -10.0 * k2, 1e-13);

  // The composition's SECOND operator: -(M/chi) lap c_eq(phi), which is what
  // makes dc/dt = (M/chi) lap (c - c_eq) spectrally exact.
  model.nonlinear_symbol(1, grid, L);
  check_close("nonlinear_symbol[c] = -k^2 (lap of the pointwise source)",
              L.host(1, 0).real(), -k2, 1e-13);

  // ---- off equilibrium the driving force must NOT vanish -----------------
  // A test that only checks zeros would pass for a model that always returns
  // zero. Perturb mu away from mu* and require a non-zero, signed response.
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      c.host(i, j) = 0.5 + 0.5 * 0.6;
    }
  }
  model.explicit_rhs(u, rhs);
  // dphi/dt = -L [ g'(1/2) + h_a'(1/2) (omega_a - omega_b) ], and
  // omega_a - omega_b = (Ka - Kb) + (cb - ca) mu = -0.3 + 0.6 mu, so at
  // mu = 0.6 the bracket is (15/8)(3/50) = 9/80 and dphi/dt = -5 (9/80) = -9/16.
  check_close("explicit_rhs[phi] off equilibrium (mu = 0.6)",
              n_phi.host(0, 0), -9.0 / 16.0, 1e-13);
  // Off equilibrium the reference-split source moves with mu: M*mu - Dref*c
  // = 1*0.6 - 2*0.8 = -1.0.
  check_close("explicit_rhs[c] off equilibrium (mu = 0.6)",
              n_mu.host(0, 0), 1.0 * 0.6 - 2.0 * 0.8, 1e-13);

  if (failures == 0) {
    std::printf(
        "PASS: M3 grand-potential local equilibrium and derived composition\n");
  }
  return failures == 0 ? 0 : 1;
}

}  // namespace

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
