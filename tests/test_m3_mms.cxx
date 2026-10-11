// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m3_mms.cxx
 * \brief Spec §8 TI-02: the fully coupled manufactured solution.
 * \author Tommaso Barani
 *
 * The strongest single test in the specification, because it is the only one
 * that exercises phi and c TOGETHER against a known answer: the phase
 * transformation drives mu, mu drives the transport, and the transport moves c,
 * which moves mu again. A sign error anywhere in that loop shows up here.
 *
 * THE MANUFACTURED SOLUTION (spec TI-02), on a 2 pi periodic domain:
 *
 *   phi_*(x,t) = 0.5 + a sin(x) cos(nu t)          (k = 1 <=> L = 2 pi)
 *   mu_*(x,t)  = mu_eq + b cos(x) sin(nu t)
 *   c_*(x,t)   = c(phi_*, mu_*) = c_eq(phi_*) + chi(phi_*)(mu_* - mu_eq)
 *
 * THE FORCING (spec TI-02):
 *
 *   `S_phi = d_t phi_* - RHS_phi(phi_*, mu_*)`
 *   `S_c   = d_t c_*   - div( M grad mu_* )`
 *
 * ---------------------------------------------------------------------------
 * THE FORCING IS DERIVED TWICE, ON PURPOSE
 * ---------------------------------------------------------------------------
 * The specification forbids generating the reference forcing by calling the
 * production RHS under test. So:
 *
 *   * `free_energies/gp_mms.json` carries the source as sympy expressions
 *     derived from the specification's own fixture -- see that file's comment
 *     for the derivation;
 *   * this file transcribes the SAME forcing a second time, in closed form,
 *     directly from its definition above (NOT from the expanded sympy output);
 *   * CASE A compares the two. A derivation error, an expansion error, or a
 *     sign error in the emitter shows up as a disagreement.
 *
 * ---------------------------------------------------------------------------
 * MASS
 * ---------------------------------------------------------------------------
 * The specification says: "Treat source-driven mass changes through the source
 * budget, not a closed-system conservation assertion."
 *
 * For THIS solution the budget happens to be exactly zero, and it is worth
 * saying why rather than hiding it behind a tolerance. h''(1/2) = 0, so
 *
 *   mean(c_eq(phi_*)) = c_eq(1/2) = 0.45     for EVERY t,
 *
 * and mean(chi(phi_*) cos x) = 0 identically, so mean(c_*) = 0.45 for all t and
 * mean(S_c) = 0. The test therefore checks the BUDGET -- integrating mean(S_c) from the
 * independently transcribed forcing -- and it comes out zero because the
 * solution conserves the mean, not because a tolerance was set wide.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_gp_mms.h"

#include "verification_report.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

constexpr int kN = 32;
constexpr double kTwoPi = 6.283185307179586;
constexpr double kNu = 1.0;
constexpr double kAphi = 0.05;
constexpr double kAmu = 0.02;

void check(const char* what, double got, double want, double tol) {
  const bool ok = std::abs(got - want) <= tol;
  std::printf("  GOLD %-52s computed=%-19.12g reference=%-19.12g %s\n", what,
              got, want, ok ? "ok" : "MISMATCH");
  if (!ok) {
    ++failures;
  }
}

void check_ge(const char* what, double got, double bound) {
  const bool ok = got >= bound;
  std::printf("  GOLD %-52s computed=%-19.12g limit=%-19.12g %s\n", what, got,
              bound, ok ? "ok" : "MISMATCH");
  if (!ok) {
    ++failures;
  }
}

void check_le(const char* what, double got, double bound) {
  const bool ok = got <= bound;
  std::printf("  GOLD %-52s computed=%-19.12g limit=%-19.12g %s\n", what, got,
              bound, ok ? "ok" : "MISMATCH");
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

// ---------------------------------------------------------------------------
// The specification's fixture thermodynamics, transcribed independently.
// Identical to the transcription in test_m3_coupling.cxx; see there for the
// CASE-0 regression that pins it against the model's callables.
// ---------------------------------------------------------------------------
namespace fx {
constexpr double kCaEq = 0.7;
constexpr double kCbEq = 0.2;
constexpr double kChiA = 0.8;
constexpr double kChiB = 1.2;
constexpr double kMuEq = 0.1;
constexpr double kW = 1.0;
constexpr double kKappa = 0.02;
constexpr double kLphi = 1.0;
constexpr double kM0 = 0.05;

double h(double p) { return p * p * (3.0 - 2.0 * p); }
double hp(double p) { return 6.0 * p * (1.0 - p); }
double gp(double p) { return 2.0 * p * (1.0 - p) * (1.0 - 2.0 * p); }
double hpp(double p) { return 6.0 - 12.0 * p; }
double ceq(double p) { return h(p) * kCaEq + (1.0 - h(p)) * kCbEq; }
double dceq(double p) { return hp(p) * (kCaEq - kCbEq); }
double chi(double p) { return h(p) * kChiA + (1.0 - h(p)) * kChiB; }
double dchi(double p) { return hp(p) * (kChiA - kChiB); }
double c_of(double p, double mu) { return ceq(p) + chi(p) * (mu - kMuEq); }
double omega(int phase, double mu) {
  const double d = mu - kMuEq;
  const double ce = phase == 0 ? kCaEq : kCbEq;
  const double ch = phase == 0 ? kChiA : kChiB;
  return -ce * d - 0.5 * ch * d * d;
}
}  // namespace fx

// ---- the manufactured solution (spec TI-02) --------------------------------
double phi_star(double x, double t) {
  return 0.5 + kAphi * std::sin(x) * std::cos(kNu * t);
}
double mu_star(double x, double t) {
  return fx::kMuEq + kAmu * std::cos(x) * std::sin(kNu * t);
}
double c_star(double x, double t) {
  return fx::c_of(phi_star(x, t), mu_star(x, t));
}

// ---- the forcing, transcribed from its DEFINITION ---------------------------
//   S_phi = d_t phi_* - L[ kappa lap phi_* - W g'(phi_*) - h'(omega_a-omega_b) ]
//   S_c   = d_t c_*   - M lap mu_*
//
// d_t c_* is the chain rule on c(phi, mu):
//   d_t c_* = [ c_eq'(phi) + chi'(phi)(mu - mu_eq) ] d_t phi_* + chi(phi) d_t mu_*
//
// k = 1, so lap f = -f for a single sin(x)/cos(x) mode -- used below rather
// than a finite difference, so this reference has no discretisation in it.
double dphi_star_dt(double x, double t) {
  return -kNu * kAphi * std::sin(x) * std::sin(kNu * t);
}
double dmu_star_dt(double x, double t) {
  return kNu * kAmu * std::cos(x) * std::cos(kNu * t);
}
double s_phi(double x, double t) {
  const double p = phi_star(x, t);
  const double m = mu_star(x, t);
  // lap phi_* = -k^2 phi_*'  with k = 1: the mode is sin(x)cos(nu t).
  const double lap_phi = -kAphi * std::sin(x) * std::cos(kNu * t);
  const double rhs = fx::kLphi * (fx::kKappa * lap_phi - fx::kW * fx::gp(p) -
                                  fx::hp(p) * (fx::omega(0, m) - fx::omega(1, m)));
  return dphi_star_dt(x, t) - rhs;
}
double s_c(double x, double t) {
  const double p = phi_star(x, t);
  const double m = mu_star(x, t);
  const double dc_dt =
      (fx::dceq(p) + fx::dchi(p) * (m - fx::kMuEq)) * dphi_star_dt(x, t) +
      fx::chi(p) * dmu_star_dt(x, t);
  // lap mu_* = -k^2 (mu_* - mu_eq) with k = 1.
  const double lap_mu = -kAmu * std::cos(x) * std::sin(kNu * t);
  return dc_dt - fx::kM0 * lap_mu;
}

// ---- distributed reductions -------------------------------------------------
double global_sum(const alouette::Field<double>& f) {
  double local = 0.0;
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        local += f.host(i, j, k);
      }
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return total;
}

/// The grid the source is evaluated on: same convention as the emitter, i.e.
/// x = (ox0 + i) * dx, the cell CORNER, not the centre.
alouette::SpectralGrid make_grid() {
  return alouette::SpectralGrid(kN, kN, kTwoPi, kTwoPi);
}

/// CASE A: the emitted source must equal the independently derived forcing.
int case_source() {
  std::printf("CASE A  the emitted source vs an independent derivation\n");
  alouette::generated::FreeEnergy_gp_mms model;
  check_true("the model reports has_source()", model.has_source());
  const alouette::SpectralGrid grid = make_grid();
  alouette::Field<double> out("out", kN, kN, 1);

  double worst_p = 0.0;
  double worst_c = 0.0;
  double mag_p = 0.0;
  double mag_c = 0.0;
  for (double t : {0.0, 0.3, 0.9, 1.7}) {
    model.source(0, grid, t, out);
    for (int j = 0; j < kN; ++j) {
      for (int i = 0; i < kN; ++i) {
        const double x = static_cast<double>(i) * grid.dx;
        worst_p = std::max(worst_p, std::abs(out.host(i, j) - s_phi(x, t)));
        mag_p = std::max(mag_p, std::abs(s_phi(x, t)));
      }
    }
    model.source(1, grid, t, out);
    for (int j = 0; j < kN; ++j) {
      for (int i = 0; i < kN; ++i) {
        const double x = static_cast<double>(i) * grid.dx;
        worst_c = std::max(worst_c, std::abs(out.host(i, j) - s_c(x, t)));
        mag_c = std::max(mag_c, std::abs(s_c(x, t)));
      }
    }
  }
  check("emitted S_phi vs independent derivation", worst_p, 0.0, 1e-15);
  check("emitted S_c vs independent derivation", worst_c, 0.0, 1e-15);
  {
    report::Result r;
    r.test_id = "m3.mms.source";
    r.model_representation = "phi-c (Option A), unequal chi";
    r.backend = "heffte+fftw3 (c2c)";
    r.grid = "32x32";
    r.domain = "2pi x 2pi";
    r.constitutive_residual = std::max(worst_p, worst_c);
    r.tolerance = 1e-15;
    r.note = "emitted source vs a second, independent closed-form derivation";
    report::record(r);
  }

  // The forcing must be non-trivial, or CASE B proves nothing. Compare the
  // MAGNITUDE of the reference, not the (zero) difference above.
  std::printf("  forcing magnitude: max|S_phi| = %.6f, max|S_c| = %.6f\n",
              mag_p, mag_c);
  check_true("S_phi is non-trivial", mag_p > 1e-3);
  check_true("S_c is non-trivial", mag_c > 1e-3);
  std::printf("\n");
  return 0;
}

/// CASE B: run the coupled MMS and measure the error and its order.
int case_solution() {
  std::printf("CASE B  the coupled manufactured solution\n");
  const double tmax = 0.5;
  const std::vector<double> dts = {tmax / 64.0, tmax / 128.0, tmax / 256.0,
                                   tmax / 512.0};
  std::vector<double> err_phi, err_c, err_mu;
  double mean0 = 0.0;
  double mean_end = 0.0;
  double budget = 0.0;

  for (std::size_t idt = 0; idt < dts.size(); ++idt) {
    const double dt = dts[idt];
    alouette::generated::FreeEnergy_gp_mms model;
    const alouette::SpectralGrid grid = make_grid();
    alouette::StabilizedSemiImplicit solver(grid, model, dt);

    const int x0 = solver.local_x0();
    alouette::Field<double>& phi = solver.field(0);
    alouette::Field<double>& c = solver.field(1);
    for (int j = 0; j < phi.extent(1); ++j) {
      for (int i = 0; i < phi.extent(0); ++i) {
        const double x = static_cast<double>(x0 + i) * grid.dx;
        phi.host(i, j) = phi_star(x, 0.0);
        c.host(i, j) = c_star(x, 0.0);
      }
    }
    if (idt == 0) {
      mean0 = global_sum(c) / static_cast<double>(kN * kN);
    }

    const int steps = static_cast<int>(std::lround(tmax / dt));
    for (int n = 0; n < steps; ++n) {
      solver.step();
    }

    // L2 and Linf against the manufactured solution at the final time.
    double s2 = 0.0;
    double s2c = 0.0;
    double s2m = 0.0;
    double li = 0.0;
    double lic = 0.0;
    double lim = 0.0;
    alouette::Field<double> mu("mu", phi.extent(0), phi.extent(1), 1);
    alouette::ConstFields us{std::cref(phi), std::cref(c)};
    if (!model.derived_field("mu", us, mu)) {
      std::fprintf(stderr, "FAIL: no derived_field(\"mu\")\n");
      return 1;
    }
    for (int j = 0; j < phi.extent(1); ++j) {
      for (int i = 0; i < phi.extent(0); ++i) {
        const double x = static_cast<double>(x0 + i) * grid.dx;
        const double dp = phi.host(i, j) - phi_star(x, tmax);
        const double dc = c.host(i, j) - c_star(x, tmax);
        const double dm = mu.host(i, j) - mu_star(x, tmax);
        s2 += dp * dp;
        s2c += dc * dc;
        s2m += dm * dm;
        li = std::max(li, std::abs(dp));
        lic = std::max(lic, std::abs(dc));
        lim = std::max(lim, std::abs(dm));
      }
    }
    double g2[3] = {s2, s2c, s2m};
    double gi[3] = {li, lic, lim};
    MPI_Allreduce(MPI_IN_PLACE, g2, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, gi, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    const double n = static_cast<double>(kN * kN);
    err_phi.push_back(std::sqrt(g2[0] / n));
    err_c.push_back(std::sqrt(g2[1] / n));
    err_mu.push_back(std::sqrt(g2[2] / n));
    if (idt == dts.size() - 1) {
      mean_end = global_sum(c) / n;
      std::printf("  dt=%-9.6f  L2(phi)=%.3e  L2(c)=%.3e  L2(mu)=%.3e\n", dt,
                  err_phi[idt], err_c[idt], err_mu[idt]);
      std::printf("             Linf(phi)=%.3e  Linf(c)=%.3e  Linf(mu)=%.3e\n",
                  gi[0], gi[1], gi[2]);
    }
  }

  std::printf("\n  temporal order (spec TI-04: p_obs >= 0.85 for first order)\n");
  for (std::size_t i = 1; i < dts.size(); ++i) {
    const double pp = std::log2(err_phi[i - 1] / err_phi[i]);
    const double pc = std::log2(err_c[i - 1] / err_c[i]);
    const double pm = std::log2(err_mu[i - 1] / err_mu[i]);
    std::printf("    dt %8.5f -> %8.5f   p(phi)=%.3f  p(c)=%.3f  p(mu)=%.3f\n",
                dts[i - 1], dts[i], pp, pc, pm);
    if (i + 1 == dts.size()) {
      check_ge("observed order p(phi)", pp, 0.85);
      check_ge("observed order p(c)", pc, 0.85);
      check_ge("observed order p(mu)", pm, 0.85);
    }
  }
  std::printf("\n");

  // The mass budget. mean(S_c) is integrated from the INDEPENDENTLY transcribed
  // forcing with Simpson's rule, at high resolution -- not from the model.
  const int nq = 20000;
  const double hq = tmax / static_cast<double>(nq);
  auto mean_s = [](double t) {
    // The mean over x of S_c. Simpson in x too, so no assumption about which
    // harmonics are present.
    const int mx = 4096;
    const double hx = kTwoPi / static_cast<double>(mx);
    double acc = 0.0;
    for (int i = 0; i <= mx; ++i) {
      const double w = (i == 0 || i == mx) ? 1.0 : (i % 2 == 0 ? 2.0 : 4.0);
      acc += w * s_c(static_cast<double>(i) * hx, t);
    }
    return acc * hx / 3.0 / kTwoPi;
  };
  budget = 0.0;
  for (int i = 0; i <= nq; ++i) {
    const double w = (i == 0 || i == nq) ? 1.0 : (i % 2 == 0 ? 2.0 : 4.0);
    budget += w * mean_s(static_cast<double>(i) * hq);
  }
  budget *= hq / 3.0;

  const double drift = mean_end - mean0;
  std::printf("  mass budget: <c>(T) - <c>(0) = %.6e,  intmean(S_c)dt = %.6e\n",
              drift, budget);
  check("mean composition drift vs the source budget", drift, budget, 1e-12);
  {
    report::Result r;
    r.test_id = "m3.mms";
    r.model_representation = "phi-c (Option A), unequal chi";
    r.backend = "heffte+fftw3 (c2c)";
    r.grid = "32x32";
    r.domain = "2pi x 2pi";
    r.mpi_ranks = 1;
    r.timestep = dts.back();
    r.final_time = tmax;
    r.error_L2 = err_phi.back();
    r.error_Linf = 1.0 * err_c.back();  // see note
    r.mass_drift = drift;
    r.observed_order = std::log2(err_phi[dts.size() - 2] / err_phi.back());
    r.tolerance = 0.85;
    r.note = "TI-02 coupled MMS; error_L2 is phi, error_Linf is c";
    report::record(r);
  }
  // ... and the budget is zero for a reason, not by tolerance: h''(1/2) = 0
  // makes mean(c_eq(phi_*)) = c_eq(1/2) for every t.
  // The reason the budget is zero: h''(1/2) = 0 makes mean(c_eq(phi_*)) = c_eq(1/2)
  // for every t, so the mean composition does not move.
  check("h''(1/2) = 0, so mean(c_*) is t-independent", fx::hpp(0.5), 0.0, 1e-15);
  check("mean(c_*) = c_eq(1/2) = 0.45", fx::ceq(0.5), 0.45, 1e-15);
  check_le("the budget itself is at roundoff", std::abs(budget), 1e-14);
  std::printf("\n");
  return 0;
}

}  // namespace

/**
 * \brief Test body. All Field allocations live here, so they are destroyed
 *        before Runtime::finalize().
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  case_source();
  if (case_solution() != 0) {
    return 1;
  }
  if (failures != 0) {
    std::fprintf(stderr, "FAIL: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf("PASS: M3 coupled manufactured solution (spec TI-02)\n");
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
