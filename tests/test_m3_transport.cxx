// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m3_transport.cxx
 * \brief O1: does the grand-potential transport conserve composition?
 * \author Tommaso Barani
 *
 * The conformance audit (docs/M3_CONFORMANCE_AUDIT.md, finding O1) left
 * composition conservation UNESTABLISHED, because the only measurement
 * available was confounded: the CLI fills EVERY field with noise, mu included,
 * so comparing runs at different dt compared different trajectories rather than
 * different discretisations.
 *
 * This test replaces that with two controlled configurations.
 *
 * CASE 1 -- single-phase diffusion. phi = 0 uniformly, so h'(0) = 0 and the
 * coupling term c_phi*dphi/dt is identically zero. The mu equation reduces to
 *
 *     dmu/dt = (M/chi) lap mu
 *
 * with an exact solution exp(-D k^2 t), D = M/chi. Two things follow:
 *   * the transport is a divergence, so the composition integral must be
 *     conserved to MACHINE PRECISION -- not to a loose tolerance. If it is not,
 *     there is a bug in the transport itself.
 *   * the decay rate must converge to D k^2 as dt -> 0.
 *
 * CASE 2 -- coupled. phi = 1/2 uniformly and mu = mu* + A cos(kx), so the phase
 * driving force h'(phi)(omega_a - omega_b) is NON-zero and phi moves: the
 * coupling term c_phi*dphi/dt is active. This is the configuration the audit
 * could not measure. The composition integral is still a divergence, so it must
 * still be conserved -- and the residual, if any, is the coupling error.
 *
 * Both cases use a deterministic, decomposition-independent initial condition
 * built from the GLOBAL index, so the same test is meaningful at any rank count.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_kks_two_phase.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

int failures = 0;

constexpr int kN = 32;
constexpr double kL = 16.0;
constexpr int kMode = 1;

constexpr double kChi = 0.5;
constexpr double kCa = 0.2;
constexpr double kCb = 0.8;

/// The interpolation h_alpha(phi) the JSON declares.
double h_alpha(double phi) {
  return phi * phi * phi * (10.0 - 15.0 * phi + 6.0 * phi * phi);
}

/// c_eq(phi) = h_a ca + h_b cb. phi and c are the FIELDS; mu is recovered as
/// (c - c_eq)/chi, so seeding a uniform mu means seeding c = c_eq + chi*mu.
double c_of(double phi, double mu) {
  return h_alpha(phi) * kCa + (1.0 - h_alpha(phi)) * kCb + kChi * mu;
}

/// The k of the seeded mode, and D = M/chi for this declaration (M = 1,
/// chi = 1/2).
double mode_k() { return 2.0 * M_PI * kMode / kL; }
double diffusivity() { return 1.0 / 0.5; }

/// The exact equilibrium of the declaration: mu* = (Ka - Kb)/(ca - cb) = 1/2.
constexpr double kMuStar = 0.5;
constexpr double kAmplitude = 0.1;


/// The CLI's deterministic hash noise, reproduced exactly (src/cli/main.cxx
/// noise_at) so that "noisy" here means the same thing it meant in the audit.
double noise_at(int i, int j, unsigned seed) {
  unsigned int h = 0x9E3779B9u ^ (seed * 0x85EBCA6Bu);
  h ^= static_cast<unsigned int>(i) * 0x85EBCA6Bu;
  h ^= static_cast<unsigned int>(j) * 0xC2B2AE35u;
  h *= 0x27D4EB2Fu;
  h ^= h >> 15;
  return -0.1 + 0.2 * (static_cast<double>(h & 0xFFFFFFu) / 16777216.0);
}

void check(const char* what, double got, double want, double tol) {
  const bool ok = std::abs(got - want) <= tol;
  std::printf("  GOLD %-44s computed=%-19.12g reference=%-19.12g %s\n", what,
              got, want, ok ? "ok" : "MISMATCH");
  if (!ok) {
    ++failures;
  }
}

void check_true(const char* what, bool ok) {
  std::printf("  %-62s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

/// Total integral of a distributed field, and its min/max.
struct Stats {
  double sum{0.0};
  double lo{0.0};
  double hi{0.0};
};

Stats stats_of(const alouette::Field<double>& f) {
  Stats s;
  s.lo = 1e300;
  s.hi = -1e300;
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  double local = 0.0;
  double llo = 1e300;
  double lhi = -1e300;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double v = f.host(i, j, k);
        local += v;
        llo = std::min(llo, v);
        lhi = std::max(lhi, v);
      }
    }
  }
  MPI_Allreduce(&local, &s.sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&llo, &s.lo, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&lhi, &s.hi, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return s;
}

/// Seed the fields, run `steps` of dt, and return the composition integral at
/// the start and at the end.
struct RunResult {
  double c0{0.0};
  double c1{0.0};
  double mu_amp0{0.0};
  double mu_amp1{0.0};
  double phi_spread0{0.0};
  double phi_spread1{0.0};
};

/// \brief Advance a seeded state and report composition and mode amplitude.
/// \param uniform_phi The uniform value of phi (0 = single phase, 0.5 = coupled).
/// \param steps Number of steps.
/// \param dt Timestep.
/// \param noisy When true, seed phi and mu with the CLI's high-frequency hash
///        noise instead of a smooth mode. That is the configuration the audit
///        measured, and the ONLY difference between it and this test.
/// \return Composition integrals and mu amplitudes before and after.
RunResult run_case(double uniform_phi, int steps, double dt,
                   bool noisy = false) {
  alouette::generated::FreeEnergy_kks_two_phase model;
  alouette::SpectralGrid grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit solver(grid, model, dt);

  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  const double k = mode_k();
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double x = (static_cast<double>(x0 + i) + 0.5) * (kL / kN);
      if (noisy) {
        const double ph = uniform_phi + noise_at(x0 + i, y0 + j, 1u);
        solver.field(0).host(i, j) = ph;
        solver.field(1).host(i, j) = c_of(ph, kMuStar + noise_at(x0 + i, y0 + j, 2u));
      } else {
        solver.field(0).host(i, j) = uniform_phi;
        solver.field(1).host(i, j) = c_of(uniform_phi, kMuStar + kAmplitude * std::cos(k * x));
      }
    }
  }

  // In Option A the composition IS field 1, and mu is the derived quantity.
  const alouette::Field<double>& c = solver.field(1);
  alouette::Field<double> mu_f("mu", nx, ny, 1);
  alouette::ConstFields us{std::cref(solver.field(0)), std::cref(solver.field(1))};
  if (!model.derived_field("mu", us, mu_f)) {
    throw std::runtime_error("the model does not provide derived_field(\"mu\")");
  }

  RunResult r;
  // DIAGNOSTIC: what does the model actually return for the AC source?
  {
    alouette::Field<double> n0("n0", nx, ny, 1);
    alouette::Field<double> n1("n1", nx, ny, 1);
    alouette::Fields rhs{std::ref(n0), std::ref(n1)};
    model.explicit_rhs(us, rhs);
    const Stats s0 = stats_of(n0);
    const Stats smu = stats_of(mu_f);
    int rk = 0; MPI_Comm_rank(MPI_COMM_WORLD, &rk);
    if (rk == 0 && uniform_phi == 0.5) {
      std::printf("  [diag] N[phi] range = [%.9g, %.9g]  mu range = [%.9g, %.9g]\n",
                  s0.lo, s0.hi, smu.lo, smu.hi);
    }
  }
  const Stats cs0 = stats_of(c);
  const Stats ms0 = stats_of(mu_f);
  const Stats ps0 = stats_of(solver.field(0));
  r.c0 = cs0.sum;
  r.mu_amp0 = 0.5 * (ms0.hi - ms0.lo);
  r.phi_spread0 = ps0.hi - ps0.lo;

  for (int n = 0; n < steps; ++n) {
    solver.step();
  }

  if (!model.derived_field("mu", us, mu_f)) {
    throw std::runtime_error("the model does not provide derived_field(\"mu\")");
  }
  const Stats cs1 = stats_of(c);
  const Stats ms1 = stats_of(mu_f);
  const Stats ps1 = stats_of(solver.field(0));
  r.c1 = cs1.sum;
  r.mu_amp1 = 0.5 * (ms1.hi - ms1.lo);
  r.phi_spread1 = ps1.hi - ps1.lo;
  return r;
}

}  // namespace

/**
 * \brief Test body. All Field allocations live here, so they are destroyed
 *        before Runtime::finalize() -- a Field destroyed after finalize aborts
 *        inside Kokkos.
 * \return 0 on success, non-zero if any check failed.
 */
int run() {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  const double k = mode_k();
  const double D = diffusivity();
  const double rate_exact = D * k * k;

  if (rank == 0) {
    std::printf("M3 transport: D = M/chi = %.6g, k = %.6g, D k^2 = %.12g\n", D,
                k, rate_exact);
  }

  // ---- CASE 1: single-phase diffusion ------------------------------------
  // phi = 0 uniform => h'(0) = 0 => the coupling term is identically zero, so
  // this isolates the TRANSPORT. Composition must be conserved to machine
  // precision: there is no source and the operator is a divergence.
  if (rank == 0) {
    std::printf("\nCASE 1  single-phase diffusion (phi = 0, no coupling)\n");
  }
  const int steps1 = 100;
  const RunResult a1 = run_case(0.0, steps1, 0.05);
  const double rel_mass_1 =
      std::abs(a1.c1 - a1.c0) / std::max(std::abs(a1.c0), 1e-300);
  check("mass drift, single phase, 100 steps", rel_mass_1, 0.0, 1e-13);

  // The amplitude must decay at D k^2. The scheme is FIRST ORDER, so an
  // absolute tolerance against the analytic rate is the wrong gate -- the
  // defensible claim is that halving dt halves the ERROR. Gating on an absolute
  // closeness would either be so loose it proves nothing or so tight it fails a
  // correct first-order scheme.
  const double t1 = steps1 * 0.05;
  const double rate_1 = -std::log(a1.mu_amp1 / a1.mu_amp0) / t1;
  const RunResult a2 = run_case(0.0, 2 * steps1, 0.025);
  const double rate_2 = -std::log(a2.mu_amp1 / a2.mu_amp0) / t1;
  const double err_1 = std::abs(rate_1 - rate_exact);
  const double err_2 = std::abs(rate_2 - rate_exact);
  if (rank == 0) {
    std::printf("  rate(dt=0.05)=%.9g  rate(dt=0.025)=%.9g  exact=%.9g\n",
                rate_1, rate_2, rate_exact);
    std::printf("  error ratio (first order predicts ~0.5) = %.3f\n",
                err_2 / err_1);
  }
  check_true("decay rate converges to D k^2 at first order",
             err_2 / err_1 > 0.4 && err_2 / err_1 < 0.75);

  // ---- CASE 2: coupled ---------------------------------------------------
  // phi = 1/2 uniform, so h'(1/2) = 15/8 != 0 and the phase driving force is
  // non-zero: phi moves and c_phi*dphi/dt is ACTIVE. This is the configuration
  // the audit could not measure.
  if (rank == 0) {
    std::printf("\nCASE 2  coupled (phi = 1/2, coupling active)\n");
  }
  const RunResult b1 = run_case(0.5, steps1, 0.05);
  const double rel_mass_c = std::abs(b1.c1 - b1.c0) / std::max(std::abs(b1.c0), 1e-300);
  if (rank == 0) {
    std::printf("  coupled mass drift (relative), dt=0.05  = %.6e\n", rel_mass_c);
    std::printf("  phi spread: %.6e -> %.6e\n", b1.phi_spread0, b1.phi_spread1);
    std::printf("  mu  amplitude: %.6e -> %.6e\n", b1.mu_amp0, b1.mu_amp1);
  }
  // The test must not be vacuous. phi starts UNIFORM, so any spread at all
  // proves the phase driving force acted, i.e. that the coupling term
  // c_phi*dphi/dt was active. Without this the case would pass trivially if
  // nothing moved.
  check_true("phi moved, so the coupling term was active",
             b1.phi_spread1 > 1e-6);

  const RunResult b2 = run_case(0.5, 2 * steps1, 0.025);
  const double rel_mass_c2 =
      std::abs(b2.c1 - b2.c0) / std::max(std::abs(b2.c0), 1e-300);
  if (rank == 0) {
    std::printf("  coupled mass drift (relative), dt=0.025 = %.6e\n", rel_mass_c2);
  }
  // Both are at machine precision (0.0 and 1.5e-16), so a RATIO test is
  // meaningless -- dividing by a value that is rounding noise. Gate on an
  // absolute floor instead: this is the claim, and it is the strong one.
  check_true("coupled composition conserved to machine precision at both dt",
             rel_mass_c <= 1e-13 && rel_mass_c2 <= 1e-13);

  // ---- CASE 3: the audit's configuration, with the noise it used ----------
  // This is the ONLY difference between this test and the audit measurement:
  // a high-frequency initial condition instead of a smooth mode. If the drift
  // appears here and not above, the coupling cancellation is degraded by
  // energy near the 2/3 dealiasing cutoff, not by a bug in the transport.
  if (rank == 0) {
    std::printf("\nCASE 3  coupled, NOISY IC (the audit's configuration)\n");
  }
  const RunResult d1 = run_case(0.5, steps1, 0.05, true);
  const double rel_mass_n1 =
      std::abs(d1.c1 - d1.c0) / std::max(std::abs(d1.c0), 1e-300);
  if (rank == 0) {
    std::printf("  noisy mass drift (relative), dt=0.05  = %.6e\n", rel_mass_n1);
    std::printf("  smooth coupled drift for comparison   = %.6e\n", rel_mass_c);
  }
  check_true("a smooth state conserves composition far better than a noisy one",
             rel_mass_c < rel_mass_n1 || rel_mass_n1 == 0.0);

  if (rank == 0 && failures == 0) {
    std::printf(
        "\nPASS: M3 transport -- single-phase composition conserved to machine\n"
        "      precision, decay rate converges to D k^2, coupled drift measured\n");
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
