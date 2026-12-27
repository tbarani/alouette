// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_m3_varmob.cxx
 * \brief Spec SP-03: VARIABLE mobility M(phi) in the grand-potential model.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_gp_fixture.h"
#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/equations/Recipes.h"
#include "free_energy_gp_varmob.h"

#include "verification_report.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

constexpr int kN = 32;
constexpr double kTwoPi = 6.283185307179586;
constexpr double kDt = 1e-3;
/// max_phi M(phi) / min(chi) = 0.05 / 0.8, the fixture's default reference.
constexpr double kDref = 0.0625;

void check(const char* what, double got, double want, double tol) {
  const bool ok = std::abs(got - want) <= tol;
  std::printf("  GOLD %-52s computed=%-19.12g reference=%-19.12g %s\n", what,
              got, want, ok ? "ok" : "MISMATCH");
  if (!ok) {
    ++failures;
  }
}

void checkTrue(const char* what, bool ok) {
  std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

// ---------------------------------------------------------------------------
// The fixture, transcribed INDEPENDENTLY (nothing here reads the model).
//
// gp_varmob.json is gp_fixture.json with
//     M(phi) = M (1 - 0.5 h(phi)),   h(phi) = phi^2 (3 - 2 phi)
// and the same UNEQUAL susceptibilities. The closed forms below are written
// from those definitions, so a derivation or emitter error cannot hide: the
// two sides were derived separately and must agree.
// ---------------------------------------------------------------------------
namespace fx {
constexpr double kCaEq = 0.7;
constexpr double kCbEq = 0.2;
constexpr double kChiA = 0.8;
constexpr double kChiB = 1.2;
constexpr double kMuEq = 0.1;
constexpr double kM0 = 0.05;

/// h(phi) = phi^2 (3 - 2 phi).
double h(double p) { return p * p * (3.0 - 2.0 * p); }
/// h'(phi).
double hp(double p) { return 6.0 * p * (1.0 - p); }
/// h''(phi).
double hpp(double p) { return 6.0 - 12.0 * p; }
/// g'(phi) = 2 phi (1 - phi) (1 - 2 phi), the barrier's derivative.
double gp(double p) { return 2.0 * p * (1.0 - p) * (1.0 - 2.0 * p); }

/// chi(phi) = h chi_a + (1 - h) chi_b, and its first two derivatives.
double chi(double p) { return h(p) * kChiA + (1.0 - h(p)) * kChiB; }
double chip(double p) { return hp(p) * (kChiA - kChiB); }
double chipp(double p) { return hpp(p) * (kChiA - kChiB); }

/// c_eq(phi) = h c_a(mu=0) + (1 - h) c_b(mu=0); c_p(mu=0) = c_p_eq - chi_p muEq.
double ca0() { return kCaEq - kChiA * kMuEq; }
double cb0() { return kCbEq - kChiB * kMuEq; }
double ceq(double p) { return h(p) * ca0() + (1.0 - h(p)) * cb0(); }
double ceqp(double p) { return hp(p) * (ca0() - cb0()); }
double ceqpp(double p) { return hpp(p) * (ca0() - cb0()); }

/// mu(phi, c) = (c - c_eq(phi)) / chi(phi), and its chain-rule partials.
double muOf(double p, double c) { return (c - ceq(p)) / chi(p); }
double muC(double p) { return 1.0 / chi(p); }
double muPhi(double p, double c) {
  const double ch = chi(p);
  return (-ceqp(p) * ch - (c - ceq(p)) * chip(p)) / (ch * ch);
}
double muCphi(double p) {
  const double ch = chi(p);
  return -chip(p) / (ch * ch);
}
double muPhiphi(double p, double c) {
  const double ch = chi(p);
  const double num = -ceqpp(p) * ch * ch - (c - ceq(p)) * chipp(p) * ch +
                     2.0 * ceqp(p) * chip(p) * ch +
                     2.0 * (c - ceq(p)) * chip(p) * chip(p);
  return num / (ch * ch * ch);
}

/// M(phi) = M (1 - 0.5 h(phi)) and M'(phi).
double mob(double p) { return kM0 * (1.0 - 0.5 * h(p)); }
double mobp(double p) { return kM0 * (-0.5 * hp(p)); }

/// The phase free energy at its own composition, f_p(c_p(mu)).
double fOf(int phase, double c) {
  const double ce = phase == 0 ? kCaEq : kCbEq;
  const double ch = phase == 0 ? kChiA : kChiB;
  return (c - ce) * (c - ce) / (2.0 * ch) + kMuEq * c;
}
/// omega_p(mu) = f_p(c_p(mu)) - mu c_p(mu), with c_p(mu) = c_p0 + chi_p mu.
double omega(int phase, double mu) {
  const double c0 = phase == 0 ? ca0() : cb0();
  const double ch = phase == 0 ? kChiA : kChiB;
  const double c = c0 + ch * mu;
  return fOf(phase, c) - mu * c;
}
}  // namespace fx

// ---- the manufactured state, transcribed from its definition ---------------
// phi = 0.5 + 0.2 cos x + 0.1 sin y + 0.05 cos 8x          modes 1 and 8
// c   = 0.45 + 0.15 cos 2x sin y + 0.05 cos y + 0.05 sin 8x
//
// A phi ramp crossed with a c ramp, so grad and lap of BOTH fields are nonzero
// and the flux cannot degenerate: `muC grad c` and `muPhi grad phi` both
// carry content, and the reference density `-Dref lap c` is non-trivial.
//
// The mode-8 content is deliberate and stays below the 2/3-rule cut (|m| <= 10
// for N = 32), so the framework's band-limited copy is the state itself and its
// spectral derivatives are EXACTLY the analytic ones below: the kernel pins are
// comparisons, not approximations. (Under the PRE-conversion expanded density
// this same content made the k = 0 aliasing residual measurable, ~-4.2e-6;
// under the flux form the k = 0 transport is identically zero and that residual
// is HISTORY -- recorded, not checked, in CASE 4.)
double phiOf(double x, double y) {
  return 0.5 + 0.2 * std::cos(x) + 0.1 * std::sin(y) +
         0.05 * std::cos(8.0 * x);
}
double cOf(double x, double y) {
  return 0.45 + 0.15 * std::cos(2.0 * x) * std::sin(y) + 0.05 * std::cos(y) +
         0.05 * std::sin(8.0 * x);
}
double dphidxOf(double x) {
  return -0.2 * std::sin(x) - 0.4 * std::sin(8.0 * x);
}
double dphidyOf(double y) { return 0.1 * std::cos(y); }
double lapphiOf(double x, double y) {
  return -0.2 * std::cos(x) - 0.1 * std::sin(y) - 3.2 * std::cos(8.0 * x);
}
double dcdxOf(double x, double y) {
  return -0.3 * std::sin(2.0 * x) * std::sin(y) + 0.4 * std::cos(8.0 * x);
}
double dcdyOf(double x, double y) {
  return 0.15 * std::cos(2.0 * x) * std::cos(y) - 0.05 * std::sin(y);
}
double lapcOf(double x, double y) {
  // d2/dx2 of 0.15 cos2x siny is -0.6 cos2x siny, d2/dy2 is another
  // -0.15 cos2x siny: the total is -0.75. Writing -0.6 was a transcription
  // error, and the pointwise kernel comparison could NOT see it (both sides
  // consumed the same derivative input). The pre-conversion one-step k = 0
  // identity did, because that density was a pointwise PRODUCT with the varying
  // M(phi): a zero-mean error did not cancel in the mean. The flux form is
  // linear in lap c, so that incidental tie is gone (recorded in the F02
  // stage-2 report) and this transcription stands by inspection, cross-checked
  // only where the framework's own derivative production is checked
  // (`m3.varcoeff`).
  return -0.75 * std::cos(2.0 * x) * std::sin(y) - 0.05 * std::cos(y) -
         3.2 * std::sin(8.0 * x);
}

/// The independent closed form of the FLUX components,
/// `J_{c,axis} = M(phi) (muC d_c/dx_axis + muPhi d_phi/dx_axis)`.
/// The magnitude of the term a constant-chi recovery would drop
/// (`M muPhi d_phi/dx_axis`) is measured directly in CASE 2, so the coupling
/// cannot hide behind a small flux.
double fluxXOf(double x, double y) {
  const double p = phiOf(x, y);
  const double c = cOf(x, y);
  return fx::mob(p) * (fx::muC(p) * dcdxOf(x, y) +
                       fx::muPhi(p, c) * dphidxOf(x));
}
double fluxYOf(double x, double y) {
  const double p = phiOf(x, y);
  const double c = cOf(x, y);
  return fx::mob(p) * (fx::muC(p) * dcdyOf(x, y) +
                       fx::muPhi(p, c) * dphidyOf(y));
}

/// The independent closed form of the PHYSICAL pointwise rate
/// `div(M(phi) grad mu) - Dref lap c = M lap mu + grad M . grad mu - Dref lap c`.
/// The kernel no longer assembles this: the density carries only `-Dref lap c`
/// and the transport rides the flux. This form is the reference for the
/// NON-VACUITY check -- the part the density shed (`M lap mu + grad M . grad
/// mu`) is what the flux must supply, and the state has to make it non-trivial.
double densityOf(double x, double y) {
  const double p = phiOf(x, y);
  const double c = cOf(x, y);
  const double mc = fx::muC(p);
  const double mp = fx::muPhi(p, c);
  const double mcp = fx::muCphi(p);
  const double mpp = fx::muPhiphi(p, c);

  const double gcx = dcdxOf(x, y);
  const double gcy = dcdyOf(x, y);
  const double gpx = dphidxOf(x);
  const double gpy = dphidyOf(y);
  const double gc2 = gcx * gcx + gcy * gcy;
  const double gphi2 = gpx * gpx + gpy * gpy;
  const double gcgphi = gcx * gpx + gcy * gpy;

  const double lap_c = lapcOf(x, y);
  const double lap_phi = lapphiOf(x, y);
  // mu_cc = 0 for a parabolic phase free energy (mu is linear in c), but the
  // term is kept so the transcription matches the general chain rule.
  const double mu_cc = 0.0;
  const double lap_mu = mc * lap_c + mp * lap_phi + mu_cc * gc2 +
                        2.0 * mcp * gcgphi + mpp * gphi2;
  const double grad_m_dot_grad_mu = fx::mobp(p) * (mc * gcgphi + mp * gphi2);
  return fx::mob(p) * lap_mu + grad_m_dot_grad_mu - kDref * lap_c;
}

/// The independent closed form of the order-parameter rate.
double phiRateOf(double x, double y) {
  const double p = phiOf(x, y);
  const double mu = fx::muOf(p, cOf(x, y));
  const double kW = 1.0;     // W, the barrier height
  const double kLphi = 1.0;  // L, the Allen-Cahn mobility
  return -kLphi * (kW * fx::gp(p) +
                   fx::hp(p) * (fx::omega(0, mu) - fx::omega(1, mu)));
}

/// Global mean over the communicator: the global sum divided by the GLOBAL cell
/// count (rule 8: never a per-rank sum). Passing the local count here would
/// report np times the mean -- which is what the first np=2 run did.
double globalMean(const alouette::Field<double>& f, int cells) {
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
  return total / static_cast<double>(cells);
}

/// Worst absolute difference, reduced over ranks.
struct Worst {
  double value = 0.0;
  void note(double e) { value = std::max(value, e); }
  double all() const {
    double out = 0.0;
    MPI_Allreduce(&value, &out, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return out;
  }
};

/// The derivatives the framework would hand a model for this state. They are
/// written ANALYTICALLY here because the state is a finite Fourier sum: for a
/// band-limited state the spectral derivatives are exactly these, so the
/// kernel is exercised on the same numbers the integrator would supply.
/// (The framework's own derivative production is pinned by `m3.varcoeff`.)
///
/// NOTE: the kernel CONSUMES these fields, so the pins below compare the
/// emitter against this transcription and cannot validate the transcription
/// itself. The pre-conversion k = 0 identity incidentally did (the old density
/// was nonlinear in the derivatives); under the flux form the mean is linear in
/// lap c and that tie is gone -- recorded in the F02 stage-2 report rather than
/// silently dropped.
struct AnalyticDerivs {
  alouette::Field<double> dphidx, dphidy, dcdx, dcdy, lapphi, lapc;
  alouette::FieldDerivatives d;

  AnalyticDerivs(int nx, int ny, int x0, int y0, double dx, double dy)
      : dphidx("dphidx", nx, ny, 1),
        dphidy("dphidy", nx, ny, 1),
        dcdx("dcdx", nx, ny, 1),
        dcdy("dcdy", nx, ny, 1),
        lapphi("lapphi", nx, ny, 1),
        lapc("lapc", nx, ny, 1) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = static_cast<double>(x0 + i) * dx;
        const double y = static_cast<double>(y0 + j) * dy;
        dphidx.host(i, j) = dphidxOf(x);
        dphidy.host(i, j) = dphidyOf(y);
        dcdx.host(i, j) = dcdxOf(x, y);
        dcdy.host(i, j) = dcdyOf(x, y);
        lapphi.host(i, j) = lapphiOf(x, y);
        lapc.host(i, j) = lapcOf(x, y);
      }
    }
    d.n_fields = 2;
    d.dim = 2;  // 2D: Nz == 1
    d.grad = {std::cref(dphidx), std::cref(dphidy), std::cref(dcdx),
              std::cref(dcdy)};
    d.lap = {std::cref(lapphi), std::cref(lapc)};
  }
};

/// Fill a solver's fields with the manufactured state.
void fillState(alouette::StabilizedSemiImplicit& solver,
                const alouette::SpectralGrid2D& grid) {
  const int x0 = solver.localX0();
  const int y0 = solver.localY0();
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double x = static_cast<double>(x0 + i) * grid.dx;
      const double y = static_cast<double>(y0 + j) * grid.dy;
      solver.field(0).host(i, j) = phiOf(x, y);
      solver.field(1).host(i, j) = cOf(x, y);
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
  alouette::SpectralGrid grid(kN, kN, kTwoPi, kTwoPi);
  alouette::generated::FreeEnergy_gp_varmob varmob;
  alouette::generated::FreeEnergy_gp_fixture constmob;

  // ---- 1. the declared structure of the two paths --------------------------
  std::printf("CASE 1  the two paths are declared, not guessed\n");
  checkTrue("variable path declares needsGradients()",
             varmob.needsGradients());
  checkTrue("constant path does NOT",
             !constmob.needsGradients());
  // The transport hook (audit F02): only the CONSERVED composition opts in, and
  // only on the variable path. The constant path emits no flux override at all.
  checkTrue("variable path: hasFlux(1) is true (c rides the flux hook)",
             varmob.hasFlux(1));
  checkTrue("variable path: hasFlux(0) is false",
             !varmob.hasFlux(0));
  checkTrue("constant path: hasFlux(0) and hasFlux(1) are false",
             !constmob.hasFlux(0) && !constmob.hasFlux(1));

  {
    alouette::StabilizedSemiImplicit solver(grid, varmob, kDt);
    fillState(solver, grid);
    const int nx = solver.field(0).extent(0);
    const int ny = solver.field(0).extent(1);
    const alouette::ConstFields u{std::cref(solver.field(0)),
                                  std::cref(solver.field(1))};

    // The variable path REFUSES the derivative-free overload: it cannot be
    // answered without the gradients, and answering it with zeros would be a
    // silently wrong model rather than a refusal.
    bool threw = false;
    try {
      alouette::Field<double> n0("n0", nx, ny, 1), n1("n1", nx, ny, 1);
      alouette::Fields N{std::ref(n0), std::ref(n1)};
      varmob.explicitRhs(u, N);
    } catch (const std::exception&) {
      threw = true;
    }
    checkTrue("variable path: 2-arg explicitRhs THROWS", threw);

    // The symbols. Both are POINTWISE (P = 1 on BOTH fields): the composition's
    // density is only the reference split's subtraction half, and the transport
    // rides the flux, which the integrator adds WITHOUT P_c.
    alouette::Field<std::complex<double>> Lc("L", nx, ny, 1);
    alouette::Field<std::complex<double>> Pc("P", nx, ny, 1);
    varmob.linearSymbol(1, grid, Lc);
    varmob.nonlinearSymbol(1, grid, Pc);
    Worst lp, pp;
    for (int k = 0; k < Lc.extent(2); ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double k2 = grid.ksq(i, j, k);
          lp.note(std::abs(Lc.host(i, j, k).real() - (-kDref) * k2));
          lp.note(std::abs(Lc.host(i, j, k).imag()));
          pp.note(std::abs(Pc.host(i, j, k) - std::complex<double>(1.0, 0.0)));
        }
      }
    }
    check("variable path: L_c = -Dref k^2", lp.all(), 0.0, 1e-15);
    check("variable path: P_c = 1", pp.all(), 0.0, 0.0);
  }

  {
    // The constant path still answers BOTH forms, and they agree exactly (the
    // base class forwards the derivative-taking overload to the 2-argument
    // one). This is the pin that the additive change did not disturb it.
    alouette::StabilizedSemiImplicit solver(grid, constmob, kDt);
    fillState(solver, grid);
    const int nx = solver.field(0).extent(0);
    const int ny = solver.field(0).extent(1);
    const alouette::ConstFields u{std::cref(solver.field(0)),
                                  std::cref(solver.field(1))};
    alouette::Field<double> a0("a0", nx, ny, 1), a1("a1", nx, ny, 1);
    alouette::Field<double> b0("b0", nx, ny, 1), b1("b1", nx, ny, 1);
    alouette::Fields Na{std::ref(a0), std::ref(a1)};
    alouette::Fields Nb{std::ref(b0), std::ref(b1)};
    const AnalyticDerivs ad(nx, ny, solver.localX0(), solver.localY0(),
                            grid.dx, grid.dy);
    constmob.explicitRhs(u, Na);
    // The base class's derivative-taking overload is what forwards to the
    // 2-argument one. Call it through `Model&`: the generated subclass declares
    // only the 2-arg overload, so the name is hidden on the concrete type.
    static_cast<const alouette::Model&>(constmob).explicitRhs(u, ad.d, Nb);
    Worst diff;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        diff.note(std::abs(a1.host(i, j) - b1.host(i, j)));
      }
    }
    check("constant path: 2-arg and 3-arg agree", diff.all(), 0.0, 0.0);

    // The constant path provides no flux at all: the base default refuses
    // LOUDLY rather than answering zeros (D8), and the generated subclass emits
    // no override -- pinned so a future emitter change cannot quietly add one.
    bool flux_threw = false;
    try {
      std::vector<alouette::Field<double>> jf(
          4, alouette::Field<double>("J", nx, ny, 1));
      alouette::Fields J;
      for (alouette::Field<double>& f : jf) {
        J.push_back(std::ref(f));
      }
      constmob.fluxDensity(u, ad.d, J);
    } catch (const std::exception&) {
      flux_threw = true;
    }
    checkTrue("constant path: fluxDensity THROWS (no flux provided)",
               flux_threw);
  }

  // ---- 2. the variable-mobility kernel vs the independently transcribed forms
  std::printf("\nCASE 2  the variable-mobility kernel vs the closed forms\n");
  double density_scale = 0.0;
  double density_err = 0.0;
  double flux_scale = 0.0;
  double flux_err = 0.0;
  double k0_residual = 0.0;
  double step_predicted = 0.0;
  double step_measured = 0.0;
  {
    alouette::StabilizedSemiImplicit solver(grid, varmob, kDt);
    fillState(solver, grid);
    const int nx = solver.field(0).extent(0);
    const int ny = solver.field(0).extent(1);
    const int x0 = solver.localX0();
    const int y0 = solver.localY0();
    const alouette::ConstFields u{std::cref(solver.field(0)),
                                  std::cref(solver.field(1))};
    alouette::Field<double> n0("n0", nx, ny, 1), n1("n1", nx, ny, 1);
    alouette::Fields N{std::ref(n0), std::ref(n1)};
    const AnalyticDerivs ad(nx, ny, x0, y0, grid.dx, grid.dy);

    varmob.explicitRhs(u, ad.d, N);

    // ---- (a) the density half: n_c == -Dref lap c, pointwise ---------------
    Worst rho, rphi;
    double local_dscale = 0.0;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = static_cast<double>(x0 + i) * grid.dx;
        const double y = static_cast<double>(y0 + j) * grid.dy;
        const double want = -kDref * lapcOf(x, y);
        rho.note(std::abs(n1.host(i, j) - want));
        local_dscale = std::max(local_dscale, std::abs(want));

        // the order-parameter rate, unchanged by the mobility path
        rphi.note(std::abs(n0.host(i, j) - phiRateOf(x, y)));
      }
    }
    density_err = rho.all();
    MPI_Allreduce(&local_dscale, &density_scale, 1, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
    std::printf("  |n_c| max = %.6g, worst density error = %.3e\n",
                density_scale, density_err);
    // Exact, not "close": both sides multiply the SAME transcribed lap c by the
    // same constant, so the tolerance is 0. A fallback to a transport-carrying
    // density (the pre-conversion expansion, or the constant path's) would miss
    // by 1e-2..1e-1 -- the CASE 3 contrast makes that size explicit.
    check("density: n_c == -Dref lap c (reference split's subtraction half)",
          density_err, 0.0, 0.0);
    check("d_t phi vs the transcribed order-parameter rate", rphi.all(), 0.0,
          1e-12);

    // ---- (b) the flux: J_{1,c} == M(phi)(muC dc/dx_c + muPhi dphi/dx_c) --
    std::vector<alouette::Field<double>> Jf(
        4, alouette::Field<double>("J", nx, ny, 1));
    alouette::Fields J;
    for (alouette::Field<double>& f : Jf) {
      J.push_back(std::ref(f));
    }
    // Zero everything first: the full n_fields * dim layout has slabs the
    // composition does not own, and reading an unwritten one would be UB. The
    // generated model leaves them untouched -- pinned below.
    for (alouette::Field<double>& f : Jf) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          f.host(i, j) = 0.0;
        }
      }
    }
    varmob.fluxDensity(u, ad.d, J);
    Worst rchi, rshed, rslabs;
    double worst_j[2] = {0.0, 0.0};
    double scale_j[2] = {0.0, 0.0};
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = static_cast<double>(x0 + i) * grid.dx;
        const double y = static_cast<double>(y0 + j) * grid.dy;
        const double want[2] = {fluxXOf(x, y), fluxYOf(x, y)};
        for (int c = 0; c < 2; ++c) {
          const double got = Jf[static_cast<std::size_t>(2 + c)].host(i, j);
          worst_j[c] = std::max(worst_j[c], std::abs(got - want[c]));
          scale_j[c] = std::max(scale_j[c], std::abs(want[c]));
        }
        // The chi-coupling content of the flux: exactly what a constant-chi
        // recovery would drop (J_full - J_no_coupling = M muPhi grad phi).
        const double p = phiOf(x, y);
        const double cc = cOf(x, y);
        const double coupling = fx::mob(p) * fx::muPhi(p, cc);
        rchi.note(std::max(std::abs(coupling * dphidxOf(x)),
                           std::abs(coupling * dphidyOf(y))));
        // The transport the density no longer carries: the physical rate minus
        // the density half IS div J = M lap mu + grad M . grad mu.
        rshed.note(std::abs(densityOf(x, y) + kDref * lapcOf(x, y)));
        // The slabs the composition does not own (the order parameter's).
        rslabs.note(std::max(std::abs(Jf[0].host(i, j)),
                             std::abs(Jf[1].host(i, j))));
      }
    }
    double gwj[2] = {0.0, 0.0};
    double gsj[2] = {0.0, 0.0};
    MPI_Allreduce(worst_j, gwj, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(scale_j, gsj, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    std::printf("  |J| max = (%.6g, %.6g)\n", gsj[0], gsj[1]);
    check("J_x == M(phi)(muC dc/dx + muPhi dphi/dx) (field 1, comp 0)",
          gwj[0], 0.0, 1e-12 * gsj[0] + 1e-14);
    check("J_y == M(phi)(muC dc/dy + muPhi dphi/dy) (field 1, comp 1)",
          gwj[1], 0.0, 1e-12 * gsj[1] + 1e-14);
    check("fluxDensity leaves the non-opting slabs at zero", rslabs.all(), 0.0,
          0.0);
    flux_err = std::max(gwj[0], gwj[1]);
    flux_scale = std::max(gsj[0], gsj[1]);
    // Exercise the recipe's actual flux kernel against the same analytic field.
    // Poison both active slabs so an omitted write cannot reuse the reference.
    alouette::GrandPotentialParams params{};
    params.alpha = {fx::kChiA, fx::kCaEq, 0.0};
    params.beta = {fx::kChiB, fx::kCbEq, 0.0};
    params.mu_eq = fx::kMuEq;
    params.mobility = fx::kM0;
    params.alpha_mobility = 0.5 * fx::kM0;
    params.barrier_W = 1.0;
    params.kappa = 0.02;
    auto recipe = alouette::assembleSpectral(alouette::grandPotential(params));
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        Jf[2].host(i, j) = 1.0;
        Jf[3].host(i, j) = -1.0;
      }
    }
    recipe->fluxDensity(u, ad.d, J);
    Worst recipe_error;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = (x0 + i) * grid.dx;
        const double y = (y0 + j) * grid.dy;
        recipe_error.note(std::abs(Jf[2].host(i, j) - fluxXOf(x, y)));
        recipe_error.note(std::abs(Jf[3].host(i, j) - fluxYOf(x, y)));
      }
    }
    check("assembled GP flux vs analytic chain rule", recipe_error.all(), 0.0,
          1e-12 * flux_scale + 1e-14);
    std::printf("  the chi-coupling in the flux is worth up to %.6g\n",
                rchi.all());
    std::printf("  the transport the density shed is worth up to %.6g\n",
                rshed.all());
    checkTrue("the flux is non-trivial (a zero flux could not hide)",
               flux_scale > 1e-3);
    checkTrue("dropping the chi-coupling would change the flux measurably",
               rchi.all() > 1e-3);
    checkTrue(
        "the transport shed by the density (M lap mu + grad M . grad mu) is "
        "non-trivial",
        rshed.all() > 1e-3);

    // ---- 3. the constant path is a DIFFERENT kernel on this state ----------
    // The conversion touched only the variable path: the constant path still
    // emits its M3b density `kM mu - kDref c` behind the diagonal P_c = -k^2
    // (the generated diff is the proof, pinned by codegen.baseline_identical).
    // This makes the distance explicit: a fallback to the constant-coefficient
    // kernel for a variable mobility would have failed the density pin above by
    // about this margin.
    alouette::Field<double> m0("m0", nx, ny, 1), m1("m1", nx, ny, 1);
    alouette::Fields Nc{std::ref(m0), std::ref(m1)};
    constmob.explicitRhs(u, Nc);
    Worst rdiff;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        rdiff.note(std::abs(n1.host(i, j) - m1.host(i, j)));
      }
    }
    std::printf("  the constant-M kernel differs by up to %.6g\n",
                rdiff.all());
    checkTrue("the constant-M answer is measurably different",
               rdiff.all() > 1e-3);

    // ---- 4. conservation: the k = 0 mode, structural and measured ----------
    //
    // CONVERSION RECORD (audit F02). Pre-conversion, this case checked the
    // one-step identity
    //
    //     mean(c)^1 - mean(c)^0 == dt * mean(n_c) ,
    //
    // which held with BOTH sides ~-4.2e-9: P_c(0) = 1 consumed the density's
    // k = 0 mean, and that mean was the ALIASING of the expanded chain-rule
    // assembly (~-4.2e-6), not zero by construction. Under the flux form the
    // identity still holds and both sides are ROUNDOFF zeros: the density's
    // k = 0 is the mean of a spectral Laplacian (roundoff), and the flux
    // contributes EXACTLY zero there because the assembled symbol i k_c
    // vanishes at k = 0. The identity is therefore printed as the
    // demonstration 0 = 0, and the conservation check is its structural form:
    // one step must not move the mean beyond the FFT round-trip floor. The
    // pre-conversion residual sits five orders above that check, so a silent
    // fallback to the old density fails it.
    k0_residual = globalMean(n1, kN * kN);
    step_predicted = kDt * k0_residual;
    const double m_before = globalMean(solver.field(1), kN * kN);
    solver.step();
    const double m_after = globalMean(solver.field(1), kN * kN);
    step_measured = m_after - m_before;
    std::printf(
        "  one-step mean(c) change = %.3e, dt * mean(n_c) = %.3e\n",
        step_measured, step_predicted);
    std::printf("  (both roundoff: the k = 0 flux symbol is exactly 0 -- "
                "0 = 0)\n");
    check("variable path: one step moves the mean by exactly 0 (structural)",
          m_after, m_before, 1e-14);
    std::printf(
        "  mean(n_c) = %.3e (the spectral Laplacian's k = 0, roundoff)\n",
        k0_residual);
  }

  // ---- 5. the constant path cannot move mass at all ------------------------
  {
    alouette::StabilizedSemiImplicit solver(grid, constmob, kDt);
    fillState(solver, grid);
    const double m_before = globalMean(solver.field(1), kN * kN);
    solver.step();
    const double m_after = globalMean(solver.field(1), kN * kN);
    // P_c(0) = -k^2 = 0, so the exact change is 0. The tolerance is the FFT
    // round trip's roundoff (the transform and its inverse are not exact in
    // floating point), far below any physical signal and far above nothing.
    check("constant path: one step moves the mean by exactly 0", m_after,
          m_before, 1e-14);
  }

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf(
      "PASS: spec SP-03 variable mobility M(phi) -- density -Dref lap c and\n"
      "      flux J_c = M(phi) grad mu pinned against independently\n"
      "      transcribed closed forms on a non-uniform state with unequal chi;\n"
      "      conservation structural (one step moves mean(c) by 0 <= 1e-14).\n");

  {
    report::Result r;
    r.test_id = "m3.sp03_variable_mobility";
    r.model_representation = "phi-c (Option A), variable M(phi), unequal chi";
    r.grid = "32x32";
    r.domain = "2pi x 2pi";
    r.timestep = kDt;
    r.error_Linf = flux_err;
    r.mass_drift = std::abs(step_measured);
    r.tolerance = 1e-12 * flux_scale + 1e-14;
    r.note =
        "flux form (audit F02): density n_c = -Dref lap c pinned EXACT; flux "
        "J_c = M(phi)(muC grad c + muPhi grad phi) per component vs an "
        "independently transcribed closed form to roundoff; P_c = 1 and the "
        "chi-coupling partials pinned; conservation STRUCTURAL -- the flux "
        "divergence's k = 0 is exactly zero, and one step moves mean(c) by 0 "
        "to 1e-14 (the pre-conversion expanded density moved it by ~4.2e-9)";
    report::record(r);
  }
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
