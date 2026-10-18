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
 *
 * ---------------------------------------------------------------------------
 * THE AUDIT REGRESSIONS (docs/CODE_AUDIT_2026-10-18.md, F03/F04/F05/F06).
 * ---------------------------------------------------------------------------
 * The four defects below were invisible to the convergence and "history is
 * wired" checks above, because those tolerate an order-level error in the
 * coefficients. Each new check below is gated and each one FAILS on the
 * unfixed code; the numbers in THIS comment are the pre-fix measurements.
 *
 *  * F03 -- the predictor selected `row = min(dt_changed ? 0 : hist_len_,
 *    pred_order_)`: a request for ABk ran AB(k+1). Pinned by the independent
 *    recurrence (orders 1..5) and by the constant-forcing ladder. PRE-FIX
 *    recurrence deviations (worst |u_prod - u_ref| over 20 steps at h = 0.1):
 *    6.3113e-02 (req. 1), 1.8188e-02 (2), 9.5625e-04 (3), 2.5641e-01 (4),
 *    2.5641e-01 (5).
 *  * F04 -- the AB5 row's first weight was transcribed as 190/720 instead of
 *    1901/720, so the row summed to -991/720 and a constant forcing was
 *    integrated as -1.3764 h instead of +h. Pinned by the constant-forcing
 *    check at requested orders 4 and 5 (PRE-FIX per-step error 2.376389e-01 at
 *    h = 0.1 on both, i.e. the exact -991/720 row response); orders 1..3
 *    passed pre-fix, which is exactly why the ladder covers all five.
 *  * F05 -- a change of h fell back to AB1 for ONE update but KEPT the old
 *    history, so later steps mixed spacings under equal-spacing weights.
 *    Pinned by the step-change legs (dt change, substeps change, corrector
 *    active). PRE-FIX deviations: 2.6296e-01 (dt change), 4.7056e+00
 *    (substeps change), 3.1289e-04 (dt change with corrector).
 *  * F06 -- the corrector re-evaluated the source at `time_ + h` (the OUTER
 *    step start) instead of the stage end `t + h`, so every substage after the
 *    first used the wrong time, and a direct `advance(h, t != time_)` was
 *    inconsistent. PRE-FIX deviations: 1.8240e-01 (AM1 over 4 substages),
 *    9.1200e-02 (AM2), 3.61625 (the direct advance; got 0.080525 instead of
 *    3.696775).
 *
 * THE INSTRUMENT. A model whose explicit density is zero, L = 0, S = 0, P = 1
 * and whose manufactured source is f(t) (spatially uniform) makes ONE update
 * exactly u^{n+1} = u^n + h * (weights applied to samples of f): the only
 * thing under test is the integrator's coefficient bookkeeping. The reference
 * trajectory is reimplemented IN THE TEST from the scheme's specification, with
 * the AB/AM weights derived at runtime by Lagrange interpolation over the
 * equispaced samples (never copied from the production tables) and the history
 * policy applied explicitly.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_mms_ac.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <stdexcept>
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

// ===========================================================================
// F03/F04/F05/F06 regressions: a time-integration-only model.
//
// See the file header for what each defect was and which check pins it. The
// model has L = 0, an explicit density of zero, P = 1 and a spatially-uniform
// manufactured source f(t), so the spectral explicit term is exactly
// Nhat = FFT(f(t)) and one update reduces to
//
//   u^{n+1} = u^n + h * (the scheme's weights applied to samples of f).
//
// Nothing else enters, which is what isolates coefficient bookkeeping from
// physics.
// ===========================================================================

constexpr int kForceN = 8;
constexpr double kForceL = 1.0;
constexpr double kForceDt = 0.1;
constexpr int kForceSteps = 20;
constexpr int kMaxAbm = alouette::AdamsBashforthMoulton::kMaxOrder;
constexpr int kHistoryCap = kMaxAbm - 1;

/// Manufactured forcing f(t). The cubic is non-degenerate in the sense that
/// AB1..AB5 all differ on it, so an order-selection error is visible as a
/// trajectory mismatch. `constant` selects f == 1, the constant-forcing
/// integrity check (F04): EVERY AB row must integrate a constant exactly.
double forcing(double t, bool constant) {
  if (constant) {
    return 1.0;
  }
  return 1.0 - 2.0 * t + 0.5 * t * t + 0.25 * t * t * t;
}

/**
 * \brief A model whose ONLY content is a manufactured source f(t).
 *
 * Explicit density zero, L = 0, S = 0, P = 1: one update is exactly the
 * multistep weight sum applied to samples of f, which is what the regression
 * checks need to see.
 */
class UniformForcingModel : public alouette::Model {
 public:
  /**
   * \brief Construct the model.
   * \param constant True to force with f == 1, false for the cubic.
   */
  explicit UniformForcingModel(bool constant) : constant_(constant) {}

  int n_nonconserved() const override { return 1; }
  int n_conserved() const override { return 0; }

  void linear_symbol(int, const alouette::SpectralGrid2D&,
                     alouette::Field<std::complex<double>>& L) const override {
    const int nx = L.extent(0);
    const int ny = L.extent(1);
    const int nz = L.extent(2);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          L.host(i, j, k) = std::complex<double>(0.0, 0.0);
        }
      }
    }
  }

  void nonlinear_symbol(int, const alouette::SpectralGrid2D&,
                        alouette::Field<std::complex<double>>& P) const override {
    const int nx = P.extent(0);
    const int ny = P.extent(1);
    const int nz = P.extent(2);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          P.host(i, j, k) = std::complex<double>(1.0, 0.0);
        }
      }
    }
  }

  double stabilization(int) const override { return 0.0; }

  void bulk_density(const alouette::ConstFields&,
                    alouette::Field<double>& out) const override {
    const int nx = out.extent(0);
    const int ny = out.extent(1);
    const int nz = out.extent(2);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          out.host(i, j, k) = 0.0;
        }
      }
    }
  }

  double gradient_coeff(int) const override { return 0.0; }

  bool conserves_mass(int) const override { return false; }

  void explicit_rhs(const alouette::ConstFields&,
                    const alouette::Fields& N) const override {
    const int nx = N[0].get().extent(0);
    const int ny = N[0].get().extent(1);
    const int nz = N[0].get().extent(2);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          N[0].get().host(i, j, k) = 0.0;
        }
      }
    }
  }

  bool has_source() const override { return true; }

  void source(int, const alouette::SpectralGrid2D&, double t,
              alouette::Field<double>& out) const override {
    const int nx = out.extent(0);
    const int ny = out.extent(1);
    const int nz = out.extent(2);
    const double v = forcing(t, constant_);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          out.host(i, j, k) = v;
        }
      }
    }
  }

  std::string name() const override { return "uniform_forcing_test"; }

 private:
  /// Whether the forcing is the constant 1 (true) or the cubic (false).
  bool constant_;
};

// ---- the INDEPENDENT reference recurrence ---------------------------------
//
// The weights are DERIVED here, not copied from the production tables: for a
// row with `terms` samples at the equispaced nodes t_n, t_n - h, ..., the
// weight of sample i is the integral over [0, 1] (the step, scaled by h) of the
// Lagrange basis polynomial of that node -- composite Simpson with kSimpson-
// Panels panels, exact to roundoff for the degree <= 4 basis used here. AB
// nodes are {0, -1, ...}; AM nodes are {1, 0, -1, ...} (entry 0 multiplies
// Nhat^{n+1}, the stage END of the current interval).
double lagrange_integral(int terms, int i, bool corrector_nodes) {
  const auto node = [&](int j) -> double {
    return corrector_nodes ? static_cast<double>(1 - j) : -static_cast<double>(j);
  };
  const auto basis = [&](double x) -> double {
    double p = 1.0;
    for (int j = 0; j < terms; ++j) {
      if (j == i) {
        continue;
      }
      p *= (x - node(j)) / (node(i) - node(j));
    }
    return p;
  };
  constexpr int kSimpsonPanels = 10000;  // even; error ~1e-17 for degree <= 4
  const double m = static_cast<double>(kSimpsonPanels);
  double sum = basis(0.0) + basis(1.0);
  for (int n = 1; n < kSimpsonPanels; ++n) {
    const double x = static_cast<double>(n) / m;
    sum += ((n % 2 == 1) ? 4.0 : 2.0) * basis(x);
  }
  return sum / (3.0 * m);
}

/// The independently derived AB/AM weights: [s - 1][i] is the weight of sample
/// i in a row using s samples. Computed once.
struct WeightTables {
  double ab[kMaxAbm][kMaxAbm] = {};
  double am[kMaxAbm][kMaxAbm] = {};
};

const WeightTables& weight_tables() {
  static const WeightTables w = [] {
    WeightTables t;
    for (int s = 1; s <= kMaxAbm; ++s) {
      for (int i = 0; i < s; ++i) {
        t.ab[s - 1][i] = lagrange_integral(s, i, false);
        t.am[s - 1][i] = lagrange_integral(s, i, true);
      }
    }
    return t;
  }();
  return w;
}

/// The intended scheme reimplemented from its specification: per update the
/// predictor uses `terms = min(#same-spacing samples including the current
/// one, requested order)` samples (AB_terms); the history is DISCARDED whenever
/// the spacing changes (F05), so the changed step runs AB1 and ramps back up on
/// new-spacing samples; the corrector uses `min(#samples, corrector order)`
/// (AM_terms) and evaluates its leading sample at the stage END t + h (F06).
struct RefAbm {
  double u{0.0};
  double t{0.0};
  bool constant{false};
  int pred_order{2};
  int corr_order{2};
  int corr_steps{0};
  double last_h{-1.0};
  /// Past samples, most recent first, capped at kHistoryCap.
  std::vector<double> hist;

  /// One update of size h at stage start time t_stage.
  void advance(double h, double t_stage) {
    if (h != last_h) {  // a change of spacing invalidates the history
      hist.clear();
      last_h = h;
    }
    const double un = u;
    const int terms = std::min(static_cast<int>(hist.size()) + 1, pred_order);
    double pred = 0.0;
    for (int i = 0; i < terms; ++i) {
      const double s = (i == 0)
                           ? forcing(t_stage, constant)
                           : hist[static_cast<std::size_t>(i - 1)];
      pred += weight_tables().ab[terms - 1][i] * s;
    }
    u = un + h * pred;

    // The current sample enters the history BEFORE the corrector runs (the
    // production order), so a changed step's corrector is AM2 at most: the
    // endpoints of the CURRENT interval.
    hist.insert(hist.begin(), forcing(t_stage, constant));
    if (static_cast<int>(hist.size()) > kHistoryCap) {
      hist.pop_back();
    }

    if (corr_steps > 0) {
      const int cterms = std::min(static_cast<int>(hist.size()) + 1, corr_order);
      double corr = 0.0;
      for (int i = 0; i < cterms; ++i) {
        const double s = (i == 0)
                             ? forcing(t_stage + h, constant)
                             : hist[static_cast<std::size_t>(i - 1)];
        corr += weight_tables().am[cterms - 1][i] * s;
      }
      // Every corrector iteration re-applies the update from u^n; with a
      // state-independent source the iterations coincide, so one formula is
      // exact for any corr_steps.
      u = un + h * corr;
    }
  }

  /// One outer step, mirroring Solver::step() with `nsub` substeps.
  void outer_step(double dt, int nsub) {
    const double h = dt / static_cast<double>(nsub);
    for (int s = 0; s < nsub; ++s) {
      advance(h, t);
      t += h;
    }
  }
};

/// The uniform value of field 0 (every cell holds it).
double uniform_value(const alouette::AdamsBashforthMoulton& s) {
  return s.field(0).host(0, 0, 0);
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

  // =========================================================================
  // F04: constant-forcing integrity, EVERY requested order.
  //
  // With f == 1 the exact answer is u^{n+1} = u^n + h for every step, whatever
  // the order: the weights of every correct AB row sum to 1. The broken AB5
  // row (190 instead of 1901) sums to -991/720, so requested orders 4 and 5 --
  // which pre-fix selected that row via the F03 off-by-one -- integrate the
  // constant as -1.3764 h instead of +h.
  // =========================================================================
  std::printf("\nF04 constant-forcing integrity (every increment must be "
              "exactly h = %.3g)\n", kForceDt);
  for (int k = 1; k <= kMaxAbm; ++k) {
    UniformForcingModel model(true);
    const alouette::SpectralGrid grid(kForceN, kForceN, kForceL, kForceL);
    alouette::AdamsBashforthMoulton solver(grid, model, kForceDt);
    solver.set_predictor_order(k);
    solver.set_corrector_steps(0);
    double prev = uniform_value(solver);
    double worst = 0.0;
    for (int n = 0; n < kForceSteps; ++n) {
      solver.step();
      const double value = uniform_value(solver);
      worst = std::max(worst, std::abs((value - prev) - kForceDt * 1.0));
      prev = value;
    }
    const std::string name = "abm.const_forcing_ab" + std::to_string(k);
    rc |= gold::check_abs(name.c_str(), worst, 0.0, 1e-13);
    if (worst > 1e-13) {
      std::fprintf(stderr,
                   "FAIL: requested order %d integrates a constant forcing "
                   "with a per-step error of %.6e (expected h = %.1f)\n",
                   k, worst, kForceDt);
      rc |= 1;
    }
  }

  // =========================================================================
  // F03/F04: the trajectory against an INDEPENDENT recurrence, every order.
  //
  // f is the cubic: AB1..AB5 all differ on it, so an off-by-one in the row
  // selection shows up as a trajectory mismatch, not just a different final
  // value. The reference derives its weights by Lagrange integration (never
  // from the production tables), applies the warm-up policy explicitly
  // (terms ramp 1, 2, 3, 4, 5 as history accumulates) and has no idea what
  // the production code implements.
  // =========================================================================
  std::printf("\nF03 independent recurrence (worst |u_prod - u_ref| over %d "
              "steps)\n", kForceSteps);
  {
    for (int k = 1; k <= kMaxAbm; ++k) {
      UniformForcingModel model(false);
      const alouette::SpectralGrid grid(kForceN, kForceN, kForceL, kForceL);
      alouette::AdamsBashforthMoulton solver(grid, model, kForceDt);
      solver.set_predictor_order(k);
      solver.set_corrector_steps(0);
      RefAbm ref;
      ref.constant = false;
      ref.pred_order = k;
      ref.corr_steps = 0;
      double worst = 0.0;
      for (int n = 0; n < kForceSteps; ++n) {
        solver.step();
        ref.outer_step(kForceDt, 1);
        worst = std::max(worst, std::abs(uniform_value(solver) - ref.u));
      }
      const std::string name = "abm.recurrence_ab" + std::to_string(k);
      rc |= gold::check_abs(name.c_str(), worst, 0.0, 1e-12);
      if (worst > 1e-12) {
        std::fprintf(stderr,
                     "FAIL: requested predictor order %d deviates from the "
                     "independent recurrence by %.6e\n", k, worst);
        rc |= 1;
      }
    }
  }

  // =========================================================================
  // F06: the corrector's stage time.
  //
  // substeps = 4, one corrector iteration, predictor AB1 (so the predictor is
  // out of the way): the AM1 update is u^{n+1} = u^n + h f(t_stage + h) with a
  // DISTINCT t_stage per substage. Pre-fix the source is evaluated at
  // time_ + h for every substage, so substage 1 matches and 2..4 do not.
  // =========================================================================
  std::printf("\nF06 corrector stage time (substeps = 4, one iteration)\n");
  {
    const double dt4 = 4.0 * kForceDt;
    for (int corr_order : {1, 2}) {
      UniformForcingModel model(false);
      const alouette::SpectralGrid grid(kForceN, kForceN, kForceL, kForceL);
      alouette::AdamsBashforthMoulton solver(grid, model, dt4);
      solver.set_predictor_order(1);
      solver.set_corrector_order(corr_order);
      solver.set_corrector_steps(1);
      solver.set_substeps(4);
      RefAbm ref;
      ref.constant = false;
      ref.pred_order = 1;
      ref.corr_order = corr_order;
      ref.corr_steps = 1;
      double worst = 0.0;
      for (int n = 0; n < 3; ++n) {
        solver.step();
        ref.outer_step(dt4, 4);
        worst = std::max(worst, std::abs(uniform_value(solver) - ref.u));
      }
      const std::string name = "abm.corrector_stage_am" +
                               std::to_string(corr_order);
      rc |= gold::check_abs(name.c_str(), worst, 0.0, 1e-12);
      if (worst > 1e-12) {
        std::fprintf(stderr,
                     "FAIL: AM%d across 4 substages deviates by %.6e -- the "
                     "corrector's stage time is wrong\n", corr_order, worst);
        rc |= 1;
      }
    }

    // A direct advance(h, t != time_): the stage time handed in must be the
    // one used. AB1 (predictor only) is the consistency leg; AM1 is the F06
    // tooth -- pre-fix it evaluates f(time_ + h) = f(h), not f(t + h).
    {
      UniformForcingModel model(false);
      const alouette::SpectralGrid grid(kForceN, kForceN, kForceL, kForceL);
      const double t_out = 5.0;
      alouette::AdamsBashforthMoulton s1(grid, model, kForceDt);
      s1.set_predictor_order(1);
      s1.set_corrector_steps(0);
      s1.advance(kForceDt, t_out);
      const double want1 = kForceDt * forcing(t_out, false);
      rc |= gold::check_abs("abm.advance_direct_ab1",
                            std::abs(uniform_value(s1) - want1), 0.0, 1e-13);
      alouette::AdamsBashforthMoulton s2(grid, model, kForceDt);
      s2.set_predictor_order(1);
      s2.set_corrector_order(1);
      s2.set_corrector_steps(1);
      s2.advance(kForceDt, t_out);
      const double want2 = kForceDt * forcing(t_out + kForceDt, false);
      rc |= gold::check_abs("abm.advance_direct_am1",
                            std::abs(uniform_value(s2) - want2), 0.0, 1e-13);
      if (std::abs(uniform_value(s2) - want2) > 1e-13) {
        std::fprintf(stderr,
                     "FAIL: advance(h, t) with t != time_ evaluates the "
                     "corrector source at the wrong time (got %.9f, want "
                     "%.9f)\n", uniform_value(s2), want2);
        rc |= 1;
      }
    }
  }

  // =========================================================================
  // F05: step-size changes discard the history.
  //
  // A change of spacing invalidates every stored sample, so the changed step
  // must run AB1 with a corrector capped at AM2 (the endpoints of the CURRENT
  // interval) and the scheme must ramp back up on new-spacing samples. The
  // reference implements exactly that policy; pre-fix the old history is kept
  // and later steps mix spacings under equal-spacing weights.
  // =========================================================================
  std::printf("\nF05 step-change history discard\n");
  {
    const auto run_change = [&](int pred, int corr, int corr_steps,
                                int nsub_a, int nsub_b, double dt_a,
                                double dt_b, int n_a, int n_b,
                                const char* label) {
      UniformForcingModel model(false);
      const alouette::SpectralGrid grid(kForceN, kForceN, kForceL, kForceL);
      alouette::AdamsBashforthMoulton solver(grid, model, dt_a);
      solver.set_predictor_order(pred);
      solver.set_corrector_order(corr);
      solver.set_corrector_steps(corr_steps);
      solver.set_substeps(nsub_a);
      RefAbm ref;
      ref.constant = false;
      ref.pred_order = pred;
      ref.corr_order = corr;
      ref.corr_steps = corr_steps;
      double worst = 0.0;
      for (int n = 0; n < n_a; ++n) {
        solver.step();
        ref.outer_step(dt_a, nsub_a);
        worst = std::max(worst, std::abs(uniform_value(solver) - ref.u));
      }
      solver.set_dt(dt_b);
      solver.set_substeps(nsub_b);
      for (int n = 0; n < n_b; ++n) {
        solver.step();
        ref.outer_step(dt_b, nsub_b);
        worst = std::max(worst, std::abs(uniform_value(solver) - ref.u));
      }
      rc |= gold::check_abs(label, worst, 0.0, 1e-12);
      if (worst > 1e-12) {
        std::fprintf(stderr,
                     "FAIL: %s deviates from the history-discard reference by "
                     "%.6e\n", label, worst);
        rc |= 1;
      }
    };
    run_change(5, 2, 0, 1, 1, kForceDt, 0.15, 6, 8, "abm.dt_change_ab5");
    run_change(5, 2, 0, 1, 2, 0.2, 0.2, 6, 8, "abm.substeps_change_ab5");
    run_change(5, 3, 1, 1, 1, kForceDt, 0.15, 6, 4,
               "abm.dt_change_with_am");
  }

  // =========================================================================
  // Non-finite refusals (audit "Additional concerns" 1): the constructor's
  // `dt <= 0` check accepted NaN, `set_dt`'s `!(dt > 0)` accepted +inf, and
  // SpectralGrid's positivity check accepted +inf -- which silently
  // degenerates dx and the wavenumbers to 0 while the message said "positive
  // and finite".
  // =========================================================================
  {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    UniformForcingModel model(true);
    const alouette::SpectralGrid grid(kForceN, kForceN, kForceL, kForceL);
    const auto refuses = [](auto&& call) -> bool {
      try {
        call();
        return false;
      } catch (const std::invalid_argument&) {
        return true;
      }
    };
    const bool ctor_nan =
        refuses([&] { alouette::AdamsBashforthMoulton s(grid, model, nan); });
    const bool ctor_inf =
        refuses([&] { alouette::AdamsBashforthMoulton s(grid, model, inf); });
    const bool set_dt_nan = refuses([&] {
      alouette::AdamsBashforthMoulton s(grid, model, kForceDt);
      s.set_dt(nan);
    });
    const bool set_dt_inf = refuses([&] {
      alouette::AdamsBashforthMoulton s(grid, model, kForceDt);
      s.set_dt(inf);
    });
    const bool grid_inf =
        refuses([&] { alouette::SpectralGrid g(kForceN, kForceN, inf, kForceL); });
    rc |= gold::check_abs("abm.dt_nan_ctor_refused", ctor_nan ? 1.0 : 0.0,
                          1.0, 0.0);
    rc |= gold::check_abs("abm.dt_inf_ctor_refused", ctor_inf ? 1.0 : 0.0,
                          1.0, 0.0);
    rc |= gold::check_abs("abm.dt_nan_set_dt_refused", set_dt_nan ? 1.0 : 0.0,
                          1.0, 0.0);
    rc |= gold::check_abs("abm.dt_inf_set_dt_refused", set_dt_inf ? 1.0 : 0.0,
                          1.0, 0.0);
    rc |= gold::check_abs("abm.grid_inf_length_refused",
                          grid_inf ? 1.0 : 0.0, 1.0, 0.0);
    if (!ctor_nan || !ctor_inf || !set_dt_nan || !set_dt_inf || !grid_inf) {
      std::fprintf(stderr,
                   "FAIL: a non-finite dt or domain length was accepted "
                   "(ctor_nan=%d ctor_inf=%d set_dt_nan=%d set_dt_inf=%d "
                   "grid_inf=%d)\n",
                   static_cast<int>(ctor_nan), static_cast<int>(ctor_inf),
                   static_cast<int>(set_dt_nan), static_cast<int>(set_dt_inf),
                   static_cast<int>(grid_inf));
      rc |= 1;
    }
  }

  alouette::Runtime::finalize();
  if (rc == 0) {
    std::printf("PASS: AdamsBashforthMoulton (first order as documented, AB "
                "history wired, AB/AM rows, stage time and step changes "
                "gated)\n");
  }
  return rc;
}
