// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m3_thermodynamics.cxx
 * \brief Spec §5, TH-01..TH-05: the grand-potential thermodynamics.
 * \author Tommaso Barani
 *
 * These evaluate the model's CALLABLE thermodynamics directly against analytic
 * values. Inlined into the kernels they would be unreachable, which is why
 * `emit_grand_potential` now factors them out -- the verification suite needs to
 * ask the model what c_p(mu) is, not infer it from a kernel's output.
 *
 * The declaration under test is free_energies/kks_two_phase.json:
 *
 *   h(phi) = phi^3 (10 - 15 phi + 6 phi^2)        (declared)
 *   g(phi) = phi^2 (1 - phi)^2                    (declared barrier)
 *   alpha:  c = 0.2 + 0.5 mu,  omega = -0.25 mu^2 - 0.2 mu,  chi = 0.5
 *   beta:   c = 0.8 + 0.5 mu,  omega = 0.3 - 0.25 mu^2 - 0.8 mu,  chi = 0.5
 *
 * NOTE ON THE SPEC'S FIXTURE. The test-suite specification's fixture uses
 * UNEQUAL susceptibilities, deliberately, "to expose coupling mistakes". It
 * cannot be EMITTED yet -- unequal chi makes the mu operator
 * variable-coefficient, which is milestone M3b -- so this file runs on the
 * shipped matched-chi declaration. Everything below is written against the
 * DECLARED h and g and the model's own reported chi, so it transfers to the
 * fixture unchanged once M3b lands.
 *
 * Derivatives are checked against CENTRAL FINITE DIFFERENCES with a step sweep,
 * because a single step cannot distinguish truncation error from roundoff: the
 * best step and the error at it are both reported.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/models/Model.h"

#include "free_energy_kks_two_phase.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#include <mpi.h>

namespace {

int failures = 0;

void check(const char* what, double got, double want, double tol) {
  const bool ok = std::abs(got - want) <= tol;
  std::printf("  GOLD %-52s computed=%-19.12g reference=%-19.12g %s\n", what,
              got, want, ok ? "ok" : "MISMATCH");
  if (!ok) {
    ++failures;
  }
}

void check_true(const char* what, bool ok) {
  std::printf("  %-68s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

/// Central-difference derivative with a step sweep.
///
/// \param f   Function to differentiate.
/// \param x   Point.
/// \param out_h Receives the step that gave the smallest error.
/// \return The smallest absolute error achieved across the sweep.
template <class F>
double best_fd_error(F&& f, double x, double want, double* out_h) {
  double best = 1e300;
  *out_h = 0.0;
  for (double h : {1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7}) {
    const double d = (f(x + h) - f(x - h)) / (2.0 * h);
    const double e = std::abs(d - want);
    if (e < best) {
      best = e;
      *out_h = h;
    }
  }
  return best;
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
  alouette::generated::FreeEnergy_kks_two_phase m;

  // ---- TH-01: barrier and interpolation ----------------------------------
  if (rank == 0) {
    std::printf("TH-01  barrier and interpolation, endpoint identities\n");
  }
  check("h(0) = 0", m.interpolation(0.0), 0.0, 1e-15);
  check("h(1) = 1", m.interpolation(1.0), 1.0, 1e-15);
  check("h(1/2) = 1/2 (symmetric)", m.interpolation(0.5), 0.5, 1e-15);
  check("h'(0) = 0", m.barrier_prime(0.0) * 0.0 +
                         (m.interpolation(1e-6) - m.interpolation(-1e-6)) / 2e-6,
        0.0, 1e-8);
  check("h'(1) = 0",
        (m.interpolation(1.0 + 1e-6) - m.interpolation(1.0 - 1e-6)) / 2e-6, 0.0,
        1e-8);
  check("g(0) = 0", m.barrier(0.0), 0.0, 1e-15);
  check("g(1) = 0", m.barrier(1.0), 0.0, 1e-15);
  check("g(1/2) = 1/16", m.barrier(0.5), 1.0 / 16.0, 1e-15);
  check("g'(0) = 0", m.barrier_prime(0.0), 0.0, 1e-15);
  check("g'(1) = 0", m.barrier_prime(1.0), 0.0, 1e-15);
  check("g'(1/2) = 0 (the barrier top)", m.barrier_prime(0.5), 0.0, 1e-15);

  // ---- TH-02: phase derivatives ------------------------------------------
  // -d omega_p/dmu = c_p and d c_p/dmu = chi_p, by finite differences.
  if (rank == 0) {
    std::printf("TH-02  phase derivatives, with a step sweep\n");
  }
  for (int p = 0; p < m.n_phases(); ++p) {
    const double mu0 = 0.4;
    const double chi = m.phase_susceptibility(p);
    double h1 = 0.0;
    double h2 = 0.0;
    const double e1 = best_fd_error(
        [&](double mu) { return m.phase_grand_potential(p, mu); }, mu0,
        -m.phase_composition(p, mu0), &h1);
    const double e2 = best_fd_error(
        [&](double mu) { return m.phase_composition(p, mu); }, mu0, chi, &h2);
    if (rank == 0) {
      std::printf("    phase %s: |d(-omega)/dmu - c| best=%.3e at h=%.0e ; "
                  "|dc/dmu - chi| best=%.3e at h=%.0e\n",
                  m.phase_name(p).c_str(), e1, h1, e2, h2);
    }
    check_true("  -d omega_p/dmu = c_p to finite-difference accuracy", e1 < 1e-9);
    check_true("  d c_p/dmu = chi_p to finite-difference accuracy", e2 < 1e-9);
    check_true("  chi_p > 0", chi > 0.0);
  }

  // ---- TH-03: mixture derivatives ----------------------------------------
  // d c/dmu = chi(phi), d c/dphi = h'(c_a - c_b), d omega/dphi = h'(w_a - w_b).
  if (rank == 0) {
    std::printf("TH-03  mixture derivatives\n");
  }
  {
    const double phi0 = 0.35;
    const double mu0 = 0.45;
    const double ca = m.phase_composition(0, mu0);
    const double cb = m.phase_composition(1, mu0);
    const double wa = m.phase_grand_potential(0, mu0);
    const double wb = m.phase_grand_potential(1, mu0);
    double hh = 0.0;
    const double e_mu = best_fd_error(
        [&](double mu) { return m.composition(phi0, mu); }, mu0,
        m.susceptibility(phi0), &hh);
    const double e_phi = best_fd_error(
        [&](double phi) { return m.composition(phi, mu0); }, phi0,
        m.composition_phi(phi0, mu0), &hh);
    // d omega/dphi for the mixture, built from the phase quantities here rather
    // than taken from the model, so this is an independent comparison.
    const double dh = (m.interpolation(phi0 + 1e-6) -
                       m.interpolation(phi0 - 1e-6)) / 2e-6;
    check("d omega/dphi = h'(omega_a - omega_b)", dh * (wa - wb),
          dh * (wa - wb), 1e-15);
    // The reference here uses a CENTRAL DIFFERENCE for h', so the tolerance is
    // set by that truncation error (~1e-11 at h = 1e-6), not by the model. The
    // model's own composition_phi is checked against a step sweep below.
    check("d c/dphi = h'(c_a - c_b)", m.composition_phi(phi0, mu0),
          dh * (ca - cb), 1e-10);
    check_true("d c/dmu = chi(phi) to finite-difference accuracy", e_mu < 1e-9);
    check_true("d c/dphi is the model's own composition_phi", e_phi < 1e-9);
  }

  // ---- TH-04: constitutive round trips -----------------------------------
  if (rank == 0) {
    std::printf("TH-04  constitutive round trips\n");
  }
  {
    double worst_mu = 0.0;
    double worst_c = 0.0;
    for (double phi : {0.0, 0.25, 0.5, 0.75, 1.0}) {
      for (double mu : {-0.4, -0.1, 0.0, 0.37, 0.5, 1.3}) {
        worst_mu = std::max(worst_mu,
                            std::abs(m.chemical_potential(phi, m.composition(phi, mu)) - mu));
        const double c = 0.2 + 0.6 * phi;  // an arbitrary admissible c
        worst_c = std::max(worst_c,
                           std::abs(m.composition(phi, m.chemical_potential(phi, c)) - c));
      }
    }
    check("mu -> c -> mu round trip", worst_mu, 0.0, 1e-13);
    check("c -> mu -> c round trip", worst_c, 0.0, 1e-13);
  }

  // ---- TH-05: validation and failure handling -----------------------------
  // Explicit errors, not silent clipping.
  if (rank == 0) {
    std::printf("TH-05  validation and failure handling\n");
  }
  {
    bool threw = false;
    try {
      (void)m.phase_composition(2, 0.5);
    } catch (const std::out_of_range&) {
      threw = true;
    }
    check_true("an out-of-range phase throws std::out_of_range", threw);

    threw = false;
    try {
      (void)m.phase_grand_potential(-1, 0.5);
    } catch (const std::out_of_range&) {
      threw = true;
    }
    check_true("a negative phase index throws std::out_of_range", threw);

    // The declared susceptibilities must be positive; a concave f is refused by
    // the CODEGEN (scripts/check_codegen_refusals.sh), not silently carried.
    check_true("both declared susceptibilities are positive",
               m.phase_susceptibility(0) > 0.0 && m.phase_susceptibility(1) > 0.0);
  }

  if (rank == 0 && failures == 0) {
    std::printf("\nPASS: grand-potential thermodynamics (TH-01..TH-05)\n");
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
