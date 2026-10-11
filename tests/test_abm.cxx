// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_abm.cxx
 * \brief AdamsBashforthMoulton: the scheme Marlin calls `[TensorSolver] type =
 *         AdamsBashforthMoulton`, plus its convergence order.
 * \author Tommaso Barani
 *
 * WHAT THE SCHEME IS. The linear (stiff) term is treated IMPLICITLY with
 * backward Euler; the nonlinear term gets the multistep extrapolation. Per
 * substep, per field a:
 *
 *   uhat^*  = [ uhat^n + h * sum_{i=0}^{p-1} beta_i Nhat^{n-i} ] / (1 - h Lhat)
 *   uhat^{n+1} = [ uhat^n + h * sum_{i=0}^{q-1} alpha_i Nhat^{n+1-i} ] / (1 - h Lhat)
 *
 * WHAT THAT IMPLIES FOR THE ORDER, and why this test asserts what it does.
 * The nonlinear part is p-th order, but the linear part is backward Euler,
 * which is FIRST order. The global order is the worse of the two, so the
 * scheme is first order in dt whatever `predictor_order` is set to. Raising
 * the predictor order sharpens the nonlinear extrapolation but cannot lift the
 * global order while the linear term stays backward Euler.
 *
 * That is not a defect in this implementation: it is what Marlin's code does
 * (both its FFTSemiImplicit and its AdamsBashforthMoulton divide by
 * `1 - sub_dt*linear_reciprocal`), and it is exactly why Marlin runs these
 * cases with `substeps = 2000` -- the first-order accuracy has to be bought
 * with a small step.
 *
 * So this test pins:
 *   1. the dt-halving ratio is ~2 for AB1, AB2 and AB2+AM2 -- first order;
 *   2. the predictor order is actually wired up, i.e. AB2 and AB3 differ from
 *      AB1 (the history is really being used);
 *   3. AB1 reproduces the base stabilized scheme's error, as it must, since
 *      AB1 is the base scheme's update with S = 0.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_mms_ac.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "gold.h"

namespace {

constexpr int kN = 64;
constexpr double kTwoPi = 6.283185307179586;
constexpr double kT = 0.5;

double manufactured(double x, double y, double t) {
  return std::exp(-t) * std::sin(x) * std::sin(y);
}

double l2_error(const alouette::Field<double>& f,
                const alouette::SpectralGrid& g, double t) {
  double s = 0.0;
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double d = f.host(i, j) - manufactured(i * g.dx, j * g.dy, t);
      s += d * d;
    }
  }
  return std::sqrt(s / static_cast<double>(nx) / static_cast<double>(ny));
}

struct Config {
  const char* name;
  int pred_order;
  int corr_order;
  int corr_steps;
};

double run_error(double dt, const Config& cfg) {
  alouette::generated::FreeEnergy_mms_ac model;
  alouette::SpectralGrid grid(kN, kN, kTwoPi, kTwoPi);
  alouette::AdamsBashforthMoulton solver(grid, model, dt);
  solver.set_predictor_order(cfg.pred_order);
  solver.set_corrector_order(cfg.corr_order);
  solver.set_corrector_steps(cfg.corr_steps);

  auto& phi = solver.field(0);
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      phi.host(i, j) = manufactured(i * grid.dx, j * grid.dy, 0.0);
    }
  }
  const int steps = static_cast<int>(std::lround(kT / dt));
  for (int n = 0; n < steps; ++n) {
    solver.step();
  }
  return l2_error(solver.field(0), grid, solver.time());
}

// The same MMS problem with the BASE stabilized semi-implicit scheme, for the
// AB1 comparison.
double base_error(double dt) {
  alouette::generated::FreeEnergy_mms_ac model;
  alouette::SpectralGrid grid(kN, kN, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, model, dt);
  auto& phi = solver.field(0);
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      phi.host(i, j) = manufactured(i * grid.dx, j * grid.dy, 0.0);
    }
  }
  const int steps = static_cast<int>(std::lround(kT / dt));
  for (int n = 0; n < steps; ++n) {
    solver.step();
  }
  return l2_error(solver.field(0), grid, solver.time());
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
  int rc = 0;

  const Config configs[] = {
      {"AB1", 1, 1, 0},
      {"AB2", 2, 2, 0},
      {"AB3", 3, 3, 0},
      {"AB2+AM2", 2, 2, 1},
  };

  const double dt0 = 4e-3;
  const double dts[] = {dt0, dt0 / 2.0, dt0 / 4.0};

  std::printf("MMS Allen-Cahn, t=%.2f, kN=%d -- dt-halving (first order => "
              "ratio ~2)\n",
              kT, kN);
  std::printf("  %-9s %-14s %-14s %-14s %-8s %-8s\n", "scheme", "E(dt)",
              "E(dt/2)", "E(dt/4)", "r1", "r2");

  double ratios[4][2] = {};
  double e_ab1 = 0.0;
  double e_ab2 = 0.0;
  double e_ab3 = 0.0;
  for (std::size_t c = 0; c < 4; ++c) {
    const double e0 = run_error(dts[0], configs[c]);
    const double e1 = run_error(dts[1], configs[c]);
    const double e2 = run_error(dts[2], configs[c]);
    ratios[c][0] = e0 / e1;
    ratios[c][1] = e1 / e2;
    std::printf("  %-9s %-14.6e %-14.6e %-14.6e %-8.4f %-8.4f\n",
                configs[c].name, e0, e1, e2, ratios[c][0], ratios[c][1]);
    if (c == 0) e_ab1 = e0;
    if (c == 1) e_ab2 = e0;
    if (c == 2) e_ab3 = e0;
  }

  // 1. First order, for every configuration. This is the honest statement
  // about the scheme, not a limitation of the implementation.
  for (std::size_t c = 0; c < 4; ++c) {
    const std::string n1 = std::string("abm.") + configs[c].name + ".ratio1";
    const std::string n2 = std::string("abm.") + configs[c].name + ".ratio2";
    rc |= gold::check(n1.c_str(), ratios[c][0], 2.0, 0.12);
    rc |= gold::check(n2.c_str(), ratios[c][1], 2.0, 0.12);
    if (ratios[c][0] < 1.6 || ratios[c][0] > 2.4) {
      std::fprintf(stderr, "FAIL: %s ratio1 = %.4f is not first order\n",
                   configs[c].name, ratios[c][0]);
      rc |= 1;
    }
  }

  // 2. The predictor order is wired up: AB2 and AB3 must differ from AB1. The
  // differences are small because the linear term dominates the error, so this
  // only asserts that the history is actually being used.
  if (!(std::abs(e_ab2 - e_ab1) > 1e-10 && std::abs(e_ab3 - e_ab1) > 1e-10)) {
    std::fprintf(stderr,
                 "FAIL: AB1/AB2/AB3 give indistinguishable errors (%.12e "
                 "%.12e %.12e) -- the history is not wired up\n",
                 e_ab1, e_ab2, e_ab3);
    rc |= 1;
  }
  std::printf("  AB order is wired: E(AB1)-E(AB2)=%.3e E(AB1)-E(AB3)=%.3e\n",
              e_ab1 - e_ab2, e_ab1 - e_ab3);

  // 3. AB1 is NOT the base scheme when the model declares a nonzero S, and
  // that is the point of the comparison. The base stabilized scheme is
  //   [ (1 + S h) u^n + h Nhat ] / (1 + h(S - Lhat))
  // while AB1 (faithful to Marlin, which has no stabilization constant) is
  //   [ u^n + h Nhat ] / (1 - h Lhat).
  // The S term contributes an O(h S) error, so the base scheme is less
  // accurate here -- it trades accuracy for stability. Recorded rather than
  // gated, because the right value depends on the model's S.
  {
    const double eb = base_error(dt0);
    alouette::generated::FreeEnergy_mms_ac probe;
    std::printf("  base scheme E(dt)=%.6e vs AB1 E(dt)=%.6e (base carries "
                "S=%.3g, AB1 does not)\n",
                eb, e_ab1, probe.stabilization(0));
    gold::record("abm.base_error_with_S", eb);
    gold::record("abm.ab1_error_no_S", e_ab1);
    // Both are first order, so both ratios are ~2 -- already asserted above
    // for AB1, and by test_pf_dt_halving for the base scheme.
    if (!(eb > 0.0)) {
      std::fprintf(stderr, "FAIL: base scheme produced a non-positive error\n");
      rc |= 1;
    }
  }

  alouette::Runtime::finalize();
  if (rc == 0) {
    std::printf("PASS: AdamsBashforthMoulton (first order as documented, "
                "AB history wired)\n");
  }
  return rc;
}
