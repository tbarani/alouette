// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m3_varcoeff.cxx
 * \brief Spec SP-03: a VARIABLE-COEFFICIENT operator, with an analytic gate.
 * \author Tommaso Barani
 *
 * THE PROBLEM. The framework's split is `du_a/dt = L_a(k) uhat_a +
 * P_a(k) FT(n_a(u))` -- diagonal symbols only. A variable-coefficient operator
 * is therefore NOT expressible:
 *
 *   div( a(u) grad v )  =  a lap v + grad a . grad v
 *
 * is a product of two DERIVATIVES, and in Fourier space a product of
 * derivatives is a convolution, which no diagonal symbol can be. No
 * rearrangement escapes this. It is the reason spec SP-03 (variable mobility)
 * was the one remaining gap in the grand-potential suite, and it is the reason a
 * phase-dependent thermal conductivity -- the realistic case, and the one
 * Moelans' interpolation function exists to provide -- could not be modelled at
 * all.
 *
 * THE FIX. The right-hand side IS pointwise in the fields AND their
 * derivatives. So the framework now computes `grad u_a` and `lap u_a` once per
 * stage, spectrally and exactly, for a model that declares
 * `needs_gradients()`. The model then writes the operator as a pointwise
 * density with `P_a = 1`.
 *
 * This is the scheme the literature uses. Zhu, Chen, Shen & Tikare (PRE 60,
 * 3564, 1999) split the variable coefficient into a constant reference `A` and
 * a correction `a - A`, treat `A` implicitly and the correction explicitly,
 * with `A = (max a + min a)/2` -- the same reference split this project derived
 * independently for M3b, and which `m3.reference_split` already pins.
 *
 * WHAT THIS TEST DOES. It runs ONE explicit step of
 *
 *   d_t T = div( alpha(phi) grad T ),   alpha(phi) = h(phi) a_a + (1-h) a_b
 *
 * with phi frozen and the model's `L` and `S` zero, so the update is exactly
 * `T^1 = T^0 + dt * n_T` and `(T^1 - T^0)/dt` IS the operator. That value is
 * compared against an INDEPENDENTLY transcribed closed form of
 * `alpha lap T + grad alpha . grad T`, and the framework's own derivatives are
 * compared against the analytic ones separately -- so a bug in `compute_derivs`
 * cannot hide behind a correct model.
 *
 * The manufactured fields are chosen so that EVERY mode of the product is below
 * the 2/3-rule cut (the highest is 6, the cut is at 10 for N = 32). The
 * dealiasing is therefore a no-op and the comparison is exact to roundoff, not
 * "close". That matters: a test that tolerates dealiasing error cannot tell a
 * wrong operator from a filtered one.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

constexpr int kN = 32;
constexpr double kTwoPi = 6.283185307179586;
constexpr double kAa = 3.0;  // conductivity of phase alpha
constexpr double kAb = 1.0;  // conductivity of phase beta -- a 3x contrast
constexpr double kDt = 1e-3;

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

// ---- the manufactured state, and its analytic derivatives -------------------
// phi = 0.5 + 0.2 cos x + 0.1 sin y            modes (1,0), (0,1)
// T   = 0.3 + 0.1 cos 2x sin y + 0.05 cos y    modes (2,1), (0,1)
double phi_of(double x, double y) {
  return 0.5 + 0.2 * std::cos(x) + 0.1 * std::sin(y);
}
double t_of(double x, double y) {
  return 0.3 + 0.1 * std::cos(2.0 * x) * std::sin(y) + 0.05 * std::cos(y);
}
double h_of(double p) { return p * p * (3.0 - 2.0 * p); }
double hp_of(double p) { return 6.0 * p * (1.0 - p); }
double alpha_of(double p) { return kAa * h_of(p) + kAb * (1.0 - h_of(p)); }

// d phi / dx, d phi / dy
double dphidx(double x) { return -0.2 * std::sin(x); }
double dphidy(double y) { return 0.1 * std::cos(y); }
// d T / dx, d T / dy, lap T
double dTdx(double x, double y) {
  return -0.2 * std::sin(2.0 * x) * std::sin(y);
}
double dTdy(double x, double y) {
  return 0.1 * std::cos(2.0 * x) * std::cos(y) - 0.05 * std::sin(y);
}
double lapT_of(double x, double y) {
  // d2/dx2 of 0.1 cos2x siny is -0.4 cos2x siny, d2/dy2 is -0.1 cos2x siny:
  // the total is -0.5, and writing -0.4 was my transcription error -- the
  // framework was right and the reference was wrong.
  return -0.5 * std::cos(2.0 * x) * std::sin(y) - 0.05 * std::cos(y);
}

/// The independent closed form of div( alpha(phi) grad T ).
double div_alpha_grad_T(double x, double y) {
  const double p = phi_of(x, y);
  const double a = alpha_of(p);
  const double dap = hp_of(p) * (kAa - kAb);  // d alpha / d phi
  return a * lapT_of(x, y) + (dap * dphidx(x)) * dTdx(x, y) +
         (dap * dphidy(y)) * dTdy(x, y);
}

// ---------------------------------------------------------------------------
// A hand-written model: phi frozen, T evolved by div(alpha(phi) grad T).
//
// This is the smallest thing that exercises the extension. It is NOT a free
// energy model -- there is no Lyapunov functional -- and it is deliberately not
// generated: the extension is a framework capability, so its gate should not
// depend on the code generator.
// ---------------------------------------------------------------------------
class VarCoeffModel : public alouette::Model {
 public:
  /// Record the derivatives the framework handed over, for the test to inspect.
  /// Mutable because `explicit_rhs` is const, and this is test scaffolding.
  mutable std::vector<std::vector<double>> seen_grad;
  mutable std::vector<std::vector<double>> seen_lap;

  int n_nonconserved() const override { return 1; }  ///< phi
  int n_conserved() const override { return 1; }     ///< T
  bool needs_gradients() const override { return true; }

  void linear_symbol(int field, const alouette::SpectralGrid2D&,
                     alouette::Field<std::complex<double>>& L) const override {
    // L = 0 for BOTH fields: the whole operator is explicit here, so that one
    // step reproduces it exactly and there is nothing to disentangle.
    (void)field;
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

  void nonlinear_symbol(int field, const alouette::SpectralGrid2D&,
                        alouette::Field<std::complex<double>>& P) const override {
    // P = 1 for both: the pointwise density IS the right-hand side. This is the
    // whole point -- the variable-coefficient operator has become pointwise.
    (void)field;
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

  double stabilization(int field) const override {
    (void)field;
    return 0.0;  // so one step is exactly u + dt*n
  }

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

  double gradient_coeff(int field) const override {
    (void)field;
    return 0.0;
  }

  bool conserves_mass(int field) const override { return field == 1; }

  void explicit_rhs(const alouette::ConstFields& u,
                    const alouette::Fields& N) const override {
    (void)u;
    (void)N;
    throw std::logic_error(
        "VarCoeffModel: the framework called the derivative-free "
        "explicit_rhs, but needs_gradients() is true");
  }

  void explicit_rhs(const alouette::ConstFields& u,
                    const alouette::FieldDerivatives& d,
                    const alouette::Fields& N) const override {
    const int nx = N[0].get().extent(0);
    const int ny = N[0].get().extent(1);
    const int nz = N[0].get().extent(2);

    seen_grad.assign(4, std::vector<double>());
    seen_lap.assign(2, std::vector<double>());
    for (int c = 0; c < 2; ++c) {
      seen_grad[static_cast<std::size_t>(c)] = std::vector<double>();
    }

    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double p = u[0].get().host(i, j, k);
          const double a = alpha_of(p);
          const double dap = hp_of(p) * (kAa - kAb);

          const double gpx = d.d(0, 0).host(i, j, k);
          const double gpy = d.d(0, 1).host(i, j, k);
          const double gtx = d.d(1, 0).host(i, j, k);
          const double gty = d.d(1, 1).host(i, j, k);
          const double lt = d.laplacian(1).host(i, j, k);

          seen_grad[0].push_back(gpx);
          seen_grad[1].push_back(gpy);
          seen_grad[2].push_back(gtx);
          seen_grad[3].push_back(gty);
          seen_lap[1].push_back(lt);

          N[0].get().host(i, j, k) = 0.0;  // phi frozen
          // THE OPERATOR, now pointwise.
          N[1].get().host(i, j, k) =
              a * lt + (dap * gpx) * gtx + (dap * gpy) * gty;
        }
      }
    }
  }

  std::string name() const override { return "varcoeff_test"; }
};

/// Local slab -> global-indexed value at (i, j), plus a global reduction helper.
struct Reducer {
  double worst = 0.0;
  void note(double e) { worst = std::max(worst, e); }
  double all() const {
    double out = 0.0;
    MPI_Allreduce(&worst, &out, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return out;
  }
};

}  // namespace

/**
 * \brief Test body. All Field allocations live here, so they are destroyed
 *        before Runtime::finalize().
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  VarCoeffModel model;
  const alouette::SpectralGrid grid(kN, kN, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);

  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);

  std::vector<double> T0;
  T0.reserve(static_cast<std::size_t>(nx) * ny);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double x = static_cast<double>(x0 + i) * grid.dx;
      const double y = static_cast<double>(y0 + j) * grid.dy;
      solver.field(0).host(i, j) = phi_of(x, y);
      solver.field(1).host(i, j) = t_of(x, y);
      T0.push_back(t_of(x, y));
    }
  }

  // ---- ONE step. With L = S = 0 the update is exactly u + dt*n. ------------
  solver.step();

  // The derivatives the framework computed, against the analytic ones. This
  // isolates compute_derivs from the model, which is the point: a wrong
  // gradient would otherwise show up only as a slightly wrong operator.
  Reducer rg, rl;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double x = static_cast<double>(x0 + i) * grid.dx;
      const double y = static_cast<double>(y0 + j) * grid.dy;
      const std::size_t n = static_cast<std::size_t>(j) * nx + i;
      rg.note(std::abs(model.seen_grad[0][n] - dphidx(x)));
      rg.note(std::abs(model.seen_grad[1][n] - dphidy(y)));
      rg.note(std::abs(model.seen_grad[2][n] - dTdx(x, y)));
      rg.note(std::abs(model.seen_grad[3][n] - dTdy(x, y)));
      rl.note(std::abs(model.seen_lap[1][n] - lapT_of(x, y)));
    }
  }
  check("framework grad(phi), grad(T) vs analytic", rg.all(), 0.0, 1e-12);
  check("framework lap(T) vs analytic", rl.all(), 0.0, 1e-12);

  // ---- the operator itself: (T^1 - T^0)/dt == div(alpha grad T) ------------
  Reducer rop;
  double local_scale = 0.0;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double x = static_cast<double>(x0 + i) * grid.dx;
      const double y = static_cast<double>(y0 + j) * grid.dy;
      const std::size_t n = static_cast<std::size_t>(j) * nx + i;
      const double rate = (solver.field(1).host(i, j) - T0[n]) / kDt;
      rop.note(std::abs(rate - div_alpha_grad_T(x, y)));
      local_scale = std::max(local_scale, std::abs(div_alpha_grad_T(x, y)));
    }
  }
  double scale = 0.0;
  MPI_Allreduce(&local_scale, &scale, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  const double worst = rop.all();
  std::printf("  |div(alpha grad T)| max = %.6g, worst error = %.3e\n", scale,
              worst);
  check("d_t T vs analytic div(alpha grad T)", worst, 0.0, 1e-12 * scale + 1e-14);

  // The test must not be vacuous: a CONSTANT alpha would make the grad(alpha)
  // term vanish and the whole exercise trivial.
  {
    Reducer rv;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = static_cast<double>(x0 + i) * grid.dx;
        const double y = static_cast<double>(y0 + j) * grid.dy;
        const double p = phi_of(x, y);
        const double dap = hp_of(p) * (kAa - kAb);
        rv.note(std::abs((dap * dphidx(x)) * dTdx(x, y) +
                         (dap * dphidy(y)) * dTdy(x, y)));
      }
    }
    const double cross = rv.all();
    std::printf("  the grad(alpha).grad(T) term is worth up to %.6g\n", cross);
    check_true("the variable-coefficient term is non-trivial", cross > 1e-3);
  }

  // ---- the operator must NOT be expressible without the correction --------
  // If alpha were pulled out of the divergence as a constant reference -- i.e.
  // the scheme the framework had before this extension -- the answer would be
  // `A lap T` for some A, which is what a naive constant-coefficient model
  // would give. Show that it is measurably different, so the test would have
  // failed before the extension existed.
  {
    const double amean = 0.5 * (kAa + kAb);
    Reducer rn;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = static_cast<double>(x0 + i) * grid.dx;
        const double y = static_cast<double>(y0 + j) * grid.dy;
        rn.note(std::abs(amean * lapT_of(x, y) - div_alpha_grad_T(x, y)));
      }
    }
    const double naive = rn.all();
    std::printf("  a constant-alpha model would be wrong by up to %.6g\n",
                naive);
    check_true("the constant-coefficient answer is measurably different",
               naive > 1e-3);
  }

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf(
      "PASS: variable-coefficient operator (spec SP-03 machinery): "
      "div(alpha grad T) to roundoff\n");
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
