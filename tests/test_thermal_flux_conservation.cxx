// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_thermal_flux_conservation.cxx
 * \brief The F02 check: the thermal transport is discretely conservative because
 *        it is carried as a flux divergence.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "reference/gold.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

constexpr double kTwoPi = 6.283185307179586;
constexpr double kAlphaA = 2.0;
constexpr double kAlphaB = 1.0;
constexpr double kDt = 1e-2;

// The audit's fixture, in closed form.
constexpr double kMod = 0.2;  // phi = 1/2 + kMod cos 6x
constexpr double kM = 6.0;    // the single state mode
double phiFixture(double x) { return 0.5 + kMod * std::cos(kM * x); }
double H_fixture(double x) { return std::cos(kM * x); }
double gphiFixture(double x) { return -kMod * kM * std::sin(kM * x); }
double gHFixture(double x) { return -kM * std::sin(kM * x); }
double lapPhiFixture(double x) { return -kMod * kM * kM * std::cos(kM * x); }
double lapHFixture(double x) { return -kM * kM * std::cos(kM * x); }

/// The analytic mode expansion of `J = alpha(phi) grad T` on this fixture,
/// `J = sum_m B_m sin(m x)` (re-derived with NumPy during the F02 land; the
/// mode-24 term is the one that folds at Nx = 24).
constexpr double kB6 = -9.0;
constexpr double kB12 = -0.876;
constexpr double kB24 = 0.012;

/// `div(alpha grad T) = sum_m m B_m cos(m x)`: -54 cos6 - 10.512 cos12 +
/// 0.288 cos24.
double analyticDivFlux(double x) {
  return kM * kB6 * std::cos(kM * x) + 12.0 * kB12 * std::cos(12.0 * x) +
         24.0 * kB24 * std::cos(24.0 * x);
}

/// The pre-F02 EXPANDED assembly, in-test and independent: the model's own
/// public callables (`conductivity`, `interpolationPrime`) plus the fixture's
/// analytic derivatives. `S_L = 0` and `c_p = 1`, so `lap T = lap H` and
/// `grad T = grad H`. `dalpha = alpha_a - alpha_b` is passed in so the same
/// helper serves the matched-alpha control (D-DEMO-3), where it must vanish.
double expandedAssembly(const alouette::ThermalPhaseField& model, double dalpha,
                         double x) {
  const double phi = phiFixture(x);
  const double alpha = model.conductivity(phi);
  const double dap =
      dalpha * alouette::ThermalPhaseField::interpolationPrime(phi);
  return alpha * lapHFixture(x) + dap * gphiFixture(x) * gHFixture(x);
}

// The retained-mode sets for the one-step prediction, per grid: the dealiasing
// cut is |m| <= N/3, and a mode at Nyquist samples to zero anyway.
//   Nx = 24: cut 8 -> {6}. Modes 12 and 24 sample to 0 (sin(12x_i) = sin(pi i),
//            sin(24x_i) = sin(2 pi i)).
//   Nx = 48: cut 16 -> {6, 12}; mode 24 is at Nyquist, samples to 0.
//   Nx = 96: cut 32 -> {6, 12, 24}: the full analytic content.
constexpr int kNs[3] = {24, 48, 96};
constexpr int kModesCount[3] = {1, 2, 3};
constexpr double kModes[3][3][2] = {
    {{6.0, kB6}, {0.0, 0.0}, {0.0, 0.0}},
    {{6.0, kB6}, {12.0, kB12}, {0.0, 0.0}},
    {{6.0, kB6}, {12.0, kB12}, {24.0, kB24}},
};

/// The scheme's analytic one-step trajectory at `x`: for `H = cos(m x)` and
/// `J = B sin(m x)` the update is
///   Hhat <- [Hhat + dt (A k^2 Hhat + i k Jhat)] / (1 + dt A k^2),
/// so `delta(x) = dt sum_m m B_m cos(m x)/(1 + dt A m^2)`. Derived from the
/// scheme's own update -- which is exact for these modes -- not fitted.
double predAt(double x, int grid_index, double A) {
  double s = 0.0;
  for (int q = 0; q < kModesCount[grid_index]; ++q) {
    const double m = kModes[grid_index][q][0];
    const double b = kModes[grid_index][q][1];
    s += m * b * std::cos(m * x) / (1.0 + kDt * A * m * m);
  }
  return kDt * s;
}

/// The 2/3-rule cut, in-test. Serial by construction, so the local index IS the
/// global mode; the zero tests are index-based so the `signedMode` rule is
/// written once.
void dealiasSerial(alouette::Field<std::complex<double>>& f, int N) {
  for (int i = 0; i < N; ++i) {
    const int m = (i < (N + 1) / 2) ? i : i - N;
    if (3 * std::abs(m) > N) {
      f.host(i, 0) = std::complex<double>(0.0, 0.0);
    }
  }
}

/// The spectral assembly the integrator runs for a `has_flux` field,
/// `sum_c i k_c dealias(FT(J_{1,c}))`, built here from the model's OWN
/// `fluxDensity` (public) with one in-test FftBackend. The per-component
/// dealias runs BEFORE the `i k_c` multiply, exactly as D3 specifies.
struct FluxSpectrum {
  /// `sum_c i k_c FT(J_c)`, in this rank's slab order.
  std::vector<std::complex<double>> fhat;
  /// Its inverse transform (the real-space divergence).
  std::vector<double> f;
};

FluxSpectrum fluxOf(const alouette::ThermalPhaseField& model, int N,
                     const alouette::SpectralGrid& grid) {
  alouette::Field<double> phi("phi", N, 1, 1);
  alouette::Field<double> H("H", N, 1, 1);
  // The FULL n_fields * dim derivative layout (a * dim + c): phi owns 0/1,
  // the enthalpy 2/3. The model reads both fields' first derivatives.
  std::vector<alouette::Field<double>> grad;
  grad.emplace_back("gphi_x", N, 1, 1);
  grad.emplace_back("gphi_y", N, 1, 1);
  grad.emplace_back("gH_x", N, 1, 1);
  grad.emplace_back("gH_y", N, 1, 1);
  std::vector<alouette::Field<double>> lap;
  lap.emplace_back("lphi", N, 1, 1);
  lap.emplace_back("lH", N, 1, 1);
  for (int i = 0; i < N; ++i) {
    const double x = static_cast<double>(i) * grid.dx;
    phi.host(i, 0) = phiFixture(x);
    H.host(i, 0) = H_fixture(x);
    grad[0].host(i, 0) = gphiFixture(x);
    grad[1].host(i, 0) = 0.0;  // the fixture has no y dependence (Ny = 1)
    grad[2].host(i, 0) = gHFixture(x);
    grad[3].host(i, 0) = 0.0;
    lap[0].host(i, 0) = lapPhiFixture(x);
    lap[1].host(i, 0) = lapHFixture(x);
  }
  alouette::FieldDerivatives d;
  d.n_fields = 2;
  d.dim = 2;
  for (alouette::Field<double>& g : grad) {
    d.grad.push_back(std::cref(g));
  }
  for (alouette::Field<double>& l : lap) {
    d.lap.push_back(std::cref(l));
  }
  alouette::ConstFields us{std::cref(phi), std::cref(H)};
  // The full n_fields * dim layout (a * dim + c): field 1 (the enthalpy) owns
  // indices 2 and 3.
  std::vector<alouette::Field<double>> Jf;
  Jf.emplace_back("J_phi_x", N, 1, 1);
  Jf.emplace_back("J_phi_y", N, 1, 1);
  Jf.emplace_back("J_H_x", N, 1, 1);
  Jf.emplace_back("J_H_y", N, 1, 1);
  alouette::Fields Js;
  for (alouette::Field<double>& f : Jf) {
    Js.push_back(std::ref(f));
  }
  model.fluxDensity(us, d, Js);

  std::unique_ptr<alouette::FftBackend> backend =
      alouette::makeHeffteBackend2dC2c(N, 1, alouette::Runtime::mpiComm());
  alouette::Field<std::complex<double>> jhat("jhat", N, 1, 1);
  alouette::Field<std::complex<double>> acc("acc", N, 1, 1);
  for (int i = 0; i < N; ++i) {
    acc.host(i, 0) = std::complex<double>(0.0, 0.0);
  }
  for (int c = 0; c < 2; ++c) {
    const alouette::Field<double>& jcd = Jf[static_cast<std::size_t>(2 + c)];
    backend->forward(jcd.data(), jhat.data());
    dealiasSerial(jhat, N);
    if (c == 0) {
      grid.applyDx(jhat);
    } else {
      grid.applyDy(jhat);  // no-op on an Ny = 1 grid, as in the solver
    }
    for (int i = 0; i < N; ++i) {
      acc.host(i, 0) += jhat.host(i, 0);
    }
  }
  FluxSpectrum out;
  out.fhat.resize(static_cast<std::size_t>(N));
  for (int i = 0; i < N; ++i) {
    out.fhat[static_cast<std::size_t>(i)] = acc.host(i, 0);
  }
  out.f.resize(static_cast<std::size_t>(N));
  backend->inverse(acc.data(), out.f.data());
  return out;
}

/// The fixture state written into a solver, `H_0` captured, one step taken.
/// Returns `H_1 - H_0` at every node and the numbered-step helper below drives
/// the multi-step drift.
void setFixtureState(alouette::StabilizedSemiImplicit& solver,
                       const alouette::SpectralGrid& grid) {
  const int N = solver.field(0).extent(0);
  for (int i = 0; i < N; ++i) {
    const double x = static_cast<double>(i) * grid.dx;
    solver.field(0).host(i, 0) = phiFixture(x);
    solver.field(1).host(i, 0) = H_fixture(x);
  }
}

double meanH(const alouette::StabilizedSemiImplicit& solver) {
  const int N = solver.field(1).extent(0);
  double s = 0.0;
  for (int i = 0; i < N; ++i) {
    s += solver.field(1).host(i, 0);
  }
  return s / static_cast<double>(N);
}

/// A boolean refusal check, in the gold-line shape (the test's other checks are
/// numeric, so `checkTrue` is not in gold.h).
int checkTrue(const char* name, bool ok) {
  std::printf("  GOLD %-32s %s\n", name, ok ? "ok" : "MISMATCH");
  return ok ? 0 : 1;
}

/**
 * \brief A minimal model for the D2/D8 refusal legs only: nothing here is
 *        physics, because what is under test is the FRAMEWORK's refusal.
 *
 * One conserved field, the simplest valid symbols (L = -k^2, P = -k^2), a zero
 * density. `hasFlux(0)` is TRUE unconditionally: the subclasses differ only in
 * how they answer `needsGradients()` and whether they provide
 * `fluxDensity()`.
 */
class FluxStubBase : public alouette::Model {
 public:
  using alouette::Model::explicitRhs;

  int nNonconserved() const override { return 0; }
  int nConserved() const override { return 1; }
  void linearSymbol(int, const alouette::SpectralGrid2D& grid,
                     alouette::Field<std::complex<double>>& L) const override {
    alouette::Runtime::forEach3d(L.extent(0), L.extent(1), L.extent(2),
                                   [&](alouette::Index3D ijk) {
                                     L.host(ijk.i, ijk.j, ijk.k) =
                                         std::complex<double>(
                                             -grid.ksq(ijk.i, ijk.j, ijk.k),
                                             0.0);
                                   });
  }
  void explicitRhs(const alouette::ConstFields&,
                    const alouette::Fields& N) const override {
    alouette::Runtime::forEach3d(
        N[0].get().extent(0), N[0].get().extent(1), N[0].get().extent(2),
        [&](alouette::Index3D ijk) { N[0].get().host(ijk.i, ijk.j, ijk.k) = 0.0; });
  }
  void nonlinearSymbol(int, const alouette::SpectralGrid2D& grid,
                        alouette::Field<std::complex<double>>& P) const override {
    alouette::Runtime::forEach3d(P.extent(0), P.extent(1), P.extent(2),
                                   [&](alouette::Index3D ijk) {
                                     P.host(ijk.i, ijk.j, ijk.k) =
                                         std::complex<double>(
                                             -grid.ksq(ijk.i, ijk.j, ijk.k),
                                             0.0);
                                   });
  }
  double stabilization(int) const override { return 0.0; }
  void bulkDensity(const alouette::ConstFields&,
                    alouette::Field<double>& out) const override {
    alouette::Runtime::forEach3d(
        out.extent(0), out.extent(1), out.extent(2),
        [&](alouette::Index3D ijk) { out.host(ijk.i, ijk.j, ijk.k) = 0.0; });
  }
  double gradientCoeff(int) const override { return 0.0; }
  bool conservesMass(int) const override { return true; }
  bool hasFlux(int) const override { return true; }
  std::string name() const override { return "flux_stub"; }
  // needsGradients() and fluxDensity() are deliberately left to the
  // subclasses: they are the two axes of the refusal contract.
};

/// D2's case: opts a field into the flux WITHOUT declaring needsGradients().
class FluxNoGrad : public FluxStubBase {
 public:
  bool needsGradients() const override { return false; }
};

/// D8's case: declares needsGradients() and hasFlux(), provides no
/// fluxDensity() -- the throwing default must fire.
class FluxGradNoFlux : public FluxStubBase {
 public:
  bool needsGradients() const override { return true; }
};

}  // namespace

/**
 * \brief Test body. All Field allocations live here, so they are destroyed
 *        before Runtime::finalize().
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 1) {
    if (rank == 0) {
      std::printf(
          "thermal.flux_conservation: SERIAL check (Ny = 1 -> the 2D rank\n"
          "        ceiling is min(Nx, Ny) = 1). Run it with np = 1.\n");
    }
    return 2;
  }

  alouette::ThermalPhaseFieldParams p;
  p.alpha_alpha = kAlphaA;
  p.alpha_beta = kAlphaB;
  p.latent = 0.0;
  p.cp = 1.0;
  p.L_phi = 0.0;  // frozen phi: the drift must not be convolved with d_t phi
  alouette::ThermalPhaseField model(p);
  const double A = model.referenceDiffusivity();

  std::printf("F02: the thermal transport in flux form (audit 2026-10-18)\n");
  std::printf("  fixture: phi = 1/2 + 0.2 cos 6x (L_phi = 0), H = cos 6x,\n");
  std::printf("           alpha_a = 2, alpha_b = 1, c_p = 1, S_L = 0, dt = %g\n",
              kDt);
  std::printf("  A = (alphaA + alphaB)/(2 c_p) = %g\n\n", A);

  // ===== D-DEMO-1 (a)/(b): the assemblies' discrete means ==================
  std::printf(
      "D-DEMO-1  the counterexample: the EXPANDED form's discrete mean\n");
  {
    double mean_exp[3] = {0.0, 0.0, 0.0};
    double mean_an[3] = {0.0, 0.0, 0.0};
    for (int q = 0; q < 3; ++q) {
      const int N = kNs[q];
      const alouette::SpectralGrid grid(N, 1, kTwoPi, 1.0);
      double se = 0.0;
      double sa = 0.0;
      for (int i = 0; i < N; ++i) {
        const double x = static_cast<double>(i) * grid.dx;
        se += expandedAssembly(model, kAlphaA - kAlphaB, x);
        sa += analyticDivFlux(x);
      }
      mean_exp[q] = se / static_cast<double>(N);
      mean_an[q] = sa / static_cast<double>(N);
    }
    char name[96];
    std::snprintf(name, sizeof name, "in-test expanded mean at Nx=24");
    failures += gold::checkAbs(name, mean_exp[0], 0.288, 1e-12);
    std::snprintf(name, sizeof name, "analytic expansion mean at Nx=24");
    failures += gold::checkAbs(name, mean_an[0], 0.288, 1e-12);
    std::printf(
        "    (at Nx = 24 mode 24 IS the DC mode -- cos(24*2pi*i/24) = 1 on\n"
        "     every node -- so the mean is the mode-24 coefficient 0.288; the\n"
        "     audit's NumPy value is 0.28799999999999787, this assembly's is\n"
        "     above, and the structural reference 0.288 is what is pinned)\n");
    for (int q = 1; q < 3; ++q) {
      // Measured at the F02 land: 5.6e-15 / 5.3e-15 (in-test) and
      // 6.5e-15 / 5.4e-15 (analytic) at Nx = 48/96 -- pure serial arithmetic
      // with a fixed summation order, so the pin at 1e-13 keeps ~15x on a
      // deterministic roundoff and stays 13 orders below the pre-fix value.
      std::snprintf(name, sizeof name, "in-test expanded mean at Nx=%d",
                    kNs[q]);
      failures += gold::checkLe(name, std::abs(mean_exp[q]), 1e-13);
      std::snprintf(name, sizeof name, "analytic expansion mean at Nx=%d",
                    kNs[q]);
      failures += gold::checkLe(name, std::abs(mean_an[q]), 1e-13);
    }
    std::printf(
        "    (at Nx >= 48 the folding is a marginal-grid phenomenon: both\n"
        "     assemblies' means collapse to roundoff, which is WHY the\n"
        "     audit calls the structure, not the magnitude, the finding)\n\n");
  }

  // ===== D-DEMO-1b: the operator leg =======================================
  std::printf("D-DEMO-1b  the operator leg (the mean alone is not enough)\n");
  {
    // (i) The in-test flux assembly (the model's own flux + a spectral
    // divergence) against the analytic div(alpha grad T), pointwise, at Nx = 96
    // where the whole analytic content (modes 6/12/24) is below the cut.
    const int N = 96;
    const alouette::SpectralGrid grid(N, 1, kTwoPi, 1.0);
    const FluxSpectrum fs = fluxOf(model, N, grid);
    double worst = 0.0;
    double scale = 0.0;
    for (int i = 0; i < N; ++i) {
      const double x = static_cast<double>(i) * grid.dx;
      worst = std::max(worst, std::abs(fs.f[static_cast<std::size_t>(i)] -
                                       analyticDivFlux(x)));
      scale = std::max(scale, std::abs(analyticDivFlux(x)));
    }
    std::printf("    |div(alpha grad T)| max = %.6g at Nx = 96\n", scale);
    // The residual is the composition's roundoff: the two transforms of an
    // O(N * 54/2) spectrum leave ~5e-13 absolute (measured 5.4e-13, i.e. ~40
    // eps of the 2592-scale spectrum), so 1e-12 * scale keeps ~120x.
    failures += gold::checkLe("flux assembly vs analytic div (Nx=96)", worst,
                               1e-12 * scale);

    // (ii) The FULL field after one fixed step against the scheme's analytic
    // trajectory: each retained mode with its own implicit denominator. A wrong
    // alpha, a sign error or a mis-scaled flux moves this field, not just its
    // mean.
    for (int q = 0; q < 3; ++q) {
      const alouette::SpectralGrid gq(kNs[q], 1, kTwoPi, 1.0);
      alouette::StabilizedSemiImplicit solver(gq, model, kDt);
      setFixtureState(solver, gq);
      std::vector<double> h0(static_cast<std::size_t>(kNs[q]));
      for (int i = 0; i < kNs[q]; ++i) {
        h0[static_cast<std::size_t>(i)] = solver.field(1).host(i, 0);
      }
      solver.step();
      double worst_q = 0.0;
      double scale_q = 0.0;
      for (int i = 0; i < kNs[q]; ++i) {
        const double x = static_cast<double>(i) * gq.dx;
        const double delta =
            solver.field(1).host(i, 0) - h0[static_cast<std::size_t>(i)];
        const double pred = predAt(x, q, A);
        worst_q = std::max(worst_q, std::abs(delta - pred));
        scale_q = std::max(scale_q, std::abs(pred));
      }
      char name[96];
      std::snprintf(name, sizeof name, "one-step field vs analytic (Nx=%d)",
                    kNs[q]);
      std::printf("    Nx=%3d: |pred| max = %.6g, worst |delta - pred| = %.3e\n",
                  kNs[q], scale_q, worst_q);
      // Tolerance provenance: the prediction is the scheme's OWN trajectory,
      // exact for the retained modes, so what is left is the FFT round trip's
      // roundoff -- measured 7.8e-16 / 1.2e-15 / 1.9e-15 at Nx = 24/48/96,
      // i.e. a few tens of eps of an O(1) field (scale here is |pred| ~ 0.35).
      // 1e-12 * scale leaves ~2000x on the measured values; the leg's teeth are
      // O(1) -- a wrong alpha, a dropped mode or a sign error moves this field
      // by 1e-3 and up, never by 1e-15 (see the section's fixture note above).
      failures += gold::checkLe(name, worst_q, 1e-12 * scale_q);
    }
    std::printf(
        "    (the retained sets: {6} / {6,12} / {6,12,24} -- at Nx = 24 the\n"
        "     modes 12 and 24 sample to zero AND fall above the 2/3 cut; at\n"
        "     Nx = 48 mode 24 is at Nyquist; at Nx = 96 everything is resolved)\n\n");
  }

  // ===== D-DEMO-1 (c): the solver's flux-form mean drift ===================
  std::printf("D-DEMO-1c  the solver's mean(H) drift at roundoff\n");
  {
    char name[96];
    for (int q = 0; q < 3; ++q) {
      const alouette::SpectralGrid grid(kNs[q], 1, kTwoPi, 1.0);
      alouette::StabilizedSemiImplicit solver(grid, model, kDt);
      setFixtureState(solver, grid);
      const double m0 = meanH(solver);
      solver.step();
      const double d1 = meanH(solver) - m0;
      for (int n = 1; n < 10; ++n) {
        solver.step();
      }
      const double d10 = meanH(solver) - m0;
      // Tolerance provenance: the flux's k = 0 symbol is zero EXACTLY, so the
      // only motion left is the roundoff of the density path's forward
      // transform (~0.1 eps of |H|, measured 1.2e-18 .. 3.4e-17 across the
      // three grids and both windows). 1e-14 is the house pin for this
      // structure -- the varmob constant-path leg pins its one-step mean
      // invariance at the same 1e-14 -- and leaves ~300x on the worst
      // measured value. The PRE-fix one-step drift was dt * 0.288 = 2.88e-3,
      // eleven orders above this.
      std::snprintf(name, sizeof name, "one-step mean drift (Nx=%d)", kNs[q]);
      failures += gold::checkLe(name, std::abs(d1), 1e-14);
      std::snprintf(name, sizeof name, "10-step mean drift (Nx=%d)", kNs[q]);
      failures += gold::checkLe(name, std::abs(d10), 1e-14);
    }
    std::printf(
        "    (the flux's k = 0 symbol is zero exactly, so this drift is only\n"
        "     the forward-transform roundoff of the -A lap H density at\n"
        "     k = 0: order N * eps * max|lap H|, not a transport defect. The\n"
        "     PRE-fix first-step drift was exactly dt * 0.288 = %.3e, eleven\n"
        "     orders above this pin -- that is the teeth of this section.)\n\n",
        kDt * 0.288);
  }

  // ===== D-DEMO-3: matched conductivity ====================================
  std::printf(
      "D-DEMO-3  matched conductivity: the two forms agree at roundoff\n");
  {
    alouette::ThermalPhaseFieldParams pm;
    pm.alpha_alpha = 0.5 * (kAlphaA + kAlphaB);
    pm.alpha_beta = pm.alpha_alpha;  // matched: grad(alpha) = 0 identically
    pm.latent = 0.0;
    pm.cp = 1.0;
    pm.L_phi = 0.0;
    alouette::ThermalPhaseField matched(pm);
    const double Am = matched.referenceDiffusivity();

    const int N = 96;
    const alouette::SpectralGrid grid(N, 1, kTwoPi, 1.0);
    // (a) The two assemblies, spectrally: FT(dealias(n_exp)) vs the in-test
    // flux divergence. With alpha constant and the state band-limited the two
    // must agree to roundoff (design note section 1.4), which is why the
    // refactor cannot silently move the matched cases.
    std::unique_ptr<alouette::FftBackend> backend =
        alouette::makeHeffteBackend2dC2c(N, 1,
                                             alouette::Runtime::mpiComm());
    std::printf(
        "    (a) matched alpha: the expanded assembly and the flux divergence\n");
    double worst_k = 0.0;
    double scale_k = 0.0;
    {
      alouette::Field<double> e("e", N, 1, 1);
      alouette::Field<std::complex<double>> ehat("ehat", N, 1, 1);
      for (int i = 0; i < N; ++i) {
        const double x = static_cast<double>(i) * grid.dx;
        e.host(i, 0) = expandedAssembly(matched, 0.0, x);
      }
      backend->forward(e.data(), ehat.data());
      dealiasSerial(ehat, N);
      const FluxSpectrum fs = fluxOf(matched, N, grid);
      for (int i = 0; i < N; ++i) {
        const std::complex<double> d =
            ehat.host(i, 0) - fs.fhat[static_cast<std::size_t>(i)];
        worst_k = std::max(worst_k, std::abs(d));
        scale_k = std::max(scale_k, std::abs(fs.fhat[static_cast<std::size_t>(i)]));
      }
    }
    std::printf("        |spectrum| max = %.6g\n", scale_k);
    // Measured 5.5e-12 against a 2592-scale spectrum (~10 eps per transform
    // pair), i.e. ~470x of margin at 1e-12 * scale.
    failures +=
        gold::checkLe("matched: FT(n_exp) vs flux spectrum", worst_k,
                       1e-12 * scale_k);

    // (b) The solver leg too: the matched case's full one-step field against
    // the analytic trajectory. The matched flux is a SINGLE mode --
    // J = 1.5 * gH = -9 sin 6x, the constant half of the unmatched J -- so the
    // retained set is {6} with the same amplitude kB6, i.e. set index 0.
    std::printf("    (b) matched alpha: the solver's one-step field\n");
    alouette::StabilizedSemiImplicit solver(grid, matched, kDt);
    setFixtureState(solver, grid);
    std::vector<double> h0(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
      h0[static_cast<std::size_t>(i)] = solver.field(1).host(i, 0);
    }
    solver.step();
    double worst_m = 0.0;
    double scale_m = 0.0;
    for (int i = 0; i < N; ++i) {
      const double x = static_cast<double>(i) * grid.dx;
      const double delta =
          solver.field(1).host(i, 0) - h0[static_cast<std::size_t>(i)];
      const double pred = predAt(x, 0, Am);
      worst_m = std::max(worst_m, std::abs(delta - pred));
      scale_m = std::max(scale_m, std::abs(pred));
    }
    std::printf("        |pred| max = %.6g, worst |delta - pred| = %.3e\n",
                scale_m, worst_m);
    // Same tolerance provenance as the unmatched one-step legs: the matched
    // flux is a single mode, so the prediction is the scheme's own trajectory
    // and the residual is FFT roundoff (measured 1.7e-15 against |pred| ~
    // 0.35). A latent-on matched-alpha leg would agree only at the aliasing
    // level, so it is recorded in the design note, not pinned here.
    failures += gold::checkLe("matched: one-step field vs analytic", worst_m,
                               1e-12 * scale_m);
    std::printf("\n");
  }

  // ===== D-DEMO-4: the interface refusals (D2, D8) =========================
  std::printf("D-DEMO-4  the interface refusals (D2, D8)\n");
  {
    const alouette::SpectralGrid grid(4, 4, kTwoPi, kTwoPi);
    // D2: hasFlux(a) on a model that did not declare needsGradients() would
    // assemble the flux from absent derivatives, so the construction REFUSES.
    // (The refusal is checked before the FFT backend is built, so there is no
    // plan to leak and the leg needs no valid grid.)
    {
      FluxNoGrad m;
      bool threw = false;
      try {
        alouette::StabilizedSemiImplicit s(grid, m, kDt);
        (void)s;
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      failures += checkTrue(
          "D2: hasFlux without needsGradients is refused", threw);
    }
    // D8: the model declares the hook and the derivatives but provides no
    // fluxDensity(). Construction proceeds; the THROWING DEFAULT fires the
    // moment the integrator asks for the flux, instead of silently evolving a
    // zero transport.
    {
      FluxGradNoFlux m;
      bool threw = false;
      try {
        alouette::StabilizedSemiImplicit s(grid, m, kDt);
        s.step();
      } catch (const std::logic_error&) {
        threw = true;
      }
      failures += checkTrue(
          "D8: no fluxDensity -> throw at the first step", threw);
    }
    std::printf("\n");
  }

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf(
      "PASS: the thermal transport is discretely conservative in flux form\n");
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
