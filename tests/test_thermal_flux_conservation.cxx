// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_thermal_flux_conservation.cxx
 * \brief The F02 gate: the thermal transport is discretely conservative because
 *        it is carried as a flux divergence.
 * \author Tommaso Barani
 *
 * WHAT THE FINDING WAS. Audit F02 (docs/CODE_AUDIT_2026-10-18.md) found that
 * `ThermalPhaseField` assembled its enthalpy transport as the EXPANDED pointwise
 * form
 *
 *   div( alpha(phi) grad T ) = alpha lap T + grad alpha . grad T
 *
 * with the 2/3-rule dealiasing applied AFTER the real-space product. Discretely
 * that is not a divergence: a pointwise product of sampled fields folds
 * harmonics beyond Nyquist back onto the resolved band, and a post-hoc spectral
 * truncation cannot remove content that has already folded. The implicit
 * reference Laplacian has `L(0) = 0`, so it cannot cancel a spurious explicit
 * DC either -- the total enthalpy drifts by the folded mean. The flux form,
 * `J = alpha(phi) grad T` with the divergence realized spectrally as
 * `sum_c i k_c FT(J_c)`, has a `k = 0` symbol of EXACTLY zero on every grid, so
 * the transport cannot move the total whatever the aliasing in `J` (the mode-0
 * rank contributes `0 * finite = 0` exactly in FP).
 *
 * WHAT THIS GATE PINS, PERMANENTLY. The expanded form was deleted from the model
 * (docs/DESIGN_THERMAL_FLUX_TRANSPORT.md, stage 1), so "run the old code" is no
 * longer available: the gate carries the comparison itself -- the m4
 * negative-control pattern. The fixture is the audit's: `L = 2 pi`,
 * `phi = 1/2 + 0.2 cos 6x` with `L_phi = 0` (frozen, so the drift is not
 * convolved with an evolving `phi`), `H = cos 6x`, `c_p = 1`, `S_L = 0`,
 * `alpha_a = 2`, `alpha_b = 1`, `Nx in {24, 48, 96}` with `Ny = Nz = 1`
 * (serial: the 2D rank ceiling is 1 by design, like the Stefan case).
 *
 *   D-DEMO-1   the counterexample and the invariant.
 *     (a) the in-test expanded assembly's discrete mean at Nx = 24, pinned
 *         against the audit's 0.288. THE TIE IS EXACT, not coincidental: at
 *         Nx = 24 mode 24 is indistinguishable from DC
 *         (`cos(24 * 2 pi i/24) = 1` on every node), so the analytic
 *         expansion's discrete mean IS its mode-24 coefficient, 0.288.
 *     (b) the same assembly at Nx >= 48 at roundoff -- the folding is a
 *         marginal-grid phenomenon and the gate says so.
 *     (c) the solver's flux-form mean drift at roundoff over the same window.
 *   D-DEMO-1b  the operator leg. The mean alone would pass for a wrong alpha, a
 *     missing latent term or a sign error, so the in-test flux assembly is
 *     compared against the analytic `div(alpha grad T)` pointwise, and the FULL
 *     field after one fixed step is compared against the scheme's analytic
 *     trajectory `delta_i = dt sum_m m B_m cos(m x_i)/(1 + dt A m^2)` on the
 *     mode set the dealiasing retains.
 *   D-DEMO-3   the matched-conductivity invariance: the two assemblies agree at
 *     roundoff where the continuum forces them to, so the refactor cannot
 *     silently move the matched cases.
 *   D-DEMO-4   the interface refusals (D2, D8): `has_flux(a)` on a model that
 *     did not declare `needs_gradients()` is refused at construction, and a
 *     model that declares the hook without providing `flux_density` hits the
 *     throwing default on its first step -- the contract's two loud edges,
 *     pinned as behaviour rather than asserted in prose.
 *
 * PROVENANCE OF THE 0.288, three independent evaluations: the audit's NumPy
 * `0.28799999999999787`; a C++ in-test assembly measured during the F02 land at
 * `0.28800000000000492`; a fresh NumPy re-run on 2026-10-18 at
 * `0.2879999999999991`. The last digits are evaluation-path and version
 * dependent; the STRUCTURAL value is 0.288 exactly, by the mode-24-is-DC
 * argument above, and that is what the pin uses (absolute tolerance 1e-12, a
 * ~200x margin on the worst measured deviation).
 *
 * The latent heat is OFF in every pinned leg BY DESIGN: with `S_L = 0` the two
 * forms' agreement (matched alpha) or disagreement (unmatched) is the clean
 * statement of section 1.4 of the design note. With latent heat on, `gT` is a
 * pointwise product whose spectrum folds too, and the two forms then agree only
 * at the aliasing level -- recorded there, not roundoff-pinned. The latent
 * CONTENT of the flux is pinned where it belongs, in `thermal.phase_field`
 * CASE 2 (J_x/J_y against the latent-on analytic transcription, with a
 * non-vacuity check on `S_L h' grad phi`), so this gate pins the COMPOSITION
 * (the spectral divergence) and CASE 2 pins the flux algebra.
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
double phi_fixture(double x) { return 0.5 + kMod * std::cos(kM * x); }
double H_fixture(double x) { return std::cos(kM * x); }
double gphi_fixture(double x) { return -kMod * kM * std::sin(kM * x); }
double gH_fixture(double x) { return -kM * std::sin(kM * x); }
double lapPhi_fixture(double x) { return -kMod * kM * kM * std::cos(kM * x); }
double lapH_fixture(double x) { return -kM * kM * std::cos(kM * x); }

/// The analytic mode expansion of `J = alpha(phi) grad T` on this fixture,
/// `J = sum_m B_m sin(m x)` (re-derived with NumPy during the F02 land; the
/// mode-24 term is the one that folds at Nx = 24).
constexpr double kB6 = -9.0;
constexpr double kB12 = -0.876;
constexpr double kB24 = 0.012;

/// `div(alpha grad T) = sum_m m B_m cos(m x)`: -54 cos6 - 10.512 cos12 +
/// 0.288 cos24.
double analytic_div_flux(double x) {
  return kM * kB6 * std::cos(kM * x) + 12.0 * kB12 * std::cos(12.0 * x) +
         24.0 * kB24 * std::cos(24.0 * x);
}

/// The pre-F02 EXPANDED assembly, in-test and independent: the model's own
/// public callables (`conductivity`, `interpolation_prime`) plus the fixture's
/// analytic derivatives. `S_L = 0` and `c_p = 1`, so `lap T = lap H` and
/// `grad T = grad H`. `dalpha = alpha_a - alpha_b` is passed in so the same
/// helper serves the matched-alpha control (D-DEMO-3), where it must vanish.
double expanded_assembly(const alouette::ThermalPhaseField& model, double dalpha,
                         double x) {
  const double phi = phi_fixture(x);
  const double alpha = model.conductivity(phi);
  const double dap =
      dalpha * alouette::ThermalPhaseField::interpolation_prime(phi);
  return alpha * lapH_fixture(x) + dap * gphi_fixture(x) * gH_fixture(x);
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
double pred_at(double x, int grid_index, double A) {
  double s = 0.0;
  for (int q = 0; q < kModesCount[grid_index]; ++q) {
    const double m = kModes[grid_index][q][0];
    const double b = kModes[grid_index][q][1];
    s += m * b * std::cos(m * x) / (1.0 + kDt * A * m * m);
  }
  return kDt * s;
}

/// The 2/3-rule cut, in-test. Serial by construction, so the local index IS the
/// global mode; the zero tests are index-based so the `signed_mode` rule is
/// written once.
void dealias_serial(alouette::Field<std::complex<double>>& f, int N) {
  for (int i = 0; i < N; ++i) {
    const int m = (i < (N + 1) / 2) ? i : i - N;
    if (3 * std::abs(m) > N) {
      f.host(i, 0) = std::complex<double>(0.0, 0.0);
    }
  }
}

/// The spectral assembly the integrator runs for a `has_flux` field,
/// `sum_c i k_c dealias(FT(J_{1,c}))`, built here from the model's OWN
/// `flux_density` (public) with one in-test FftBackend. The per-component
/// dealias runs BEFORE the `i k_c` multiply, exactly as D3 specifies.
struct FluxSpectrum {
  /// `sum_c i k_c FT(J_c)`, in this rank's slab order.
  std::vector<std::complex<double>> fhat;
  /// Its inverse transform (the real-space divergence).
  std::vector<double> f;
};

FluxSpectrum flux_of(const alouette::ThermalPhaseField& model, int N,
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
    phi.host(i, 0) = phi_fixture(x);
    H.host(i, 0) = H_fixture(x);
    grad[0].host(i, 0) = gphi_fixture(x);
    grad[1].host(i, 0) = 0.0;  // the fixture has no y dependence (Ny = 1)
    grad[2].host(i, 0) = gH_fixture(x);
    grad[3].host(i, 0) = 0.0;
    lap[0].host(i, 0) = lapPhi_fixture(x);
    lap[1].host(i, 0) = lapH_fixture(x);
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
  model.flux_density(us, d, Js);

  std::unique_ptr<alouette::FftBackend> backend =
      alouette::make_heffte_backend_2d_c2c(N, 1, alouette::Runtime::mpi_comm());
  alouette::Field<std::complex<double>> jc("jc", N, 1, 1);
  alouette::Field<std::complex<double>> jhat("jhat", N, 1, 1);
  alouette::Field<std::complex<double>> acc("acc", N, 1, 1);
  for (int i = 0; i < N; ++i) {
    acc.host(i, 0) = std::complex<double>(0.0, 0.0);
  }
  for (int c = 0; c < 2; ++c) {
    const alouette::Field<double>& jcd = Jf[static_cast<std::size_t>(2 + c)];
    for (int i = 0; i < N; ++i) {
      jc.host(i, 0) = std::complex<double>(jcd.host(i, 0), 0.0);
    }
    backend->forward(jc.data(), jhat.data());
    dealias_serial(jhat, N);
    if (c == 0) {
      grid.apply_dx(jhat);
    } else {
      grid.apply_dy(jhat);  // no-op on an Ny = 1 grid, as in the solver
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
void set_fixture_state(alouette::StabilizedSemiImplicit& solver,
                       const alouette::SpectralGrid& grid) {
  const int N = solver.field(0).extent(0);
  for (int i = 0; i < N; ++i) {
    const double x = static_cast<double>(i) * grid.dx;
    solver.field(0).host(i, 0) = phi_fixture(x);
    solver.field(1).host(i, 0) = H_fixture(x);
  }
}

double mean_H(const alouette::StabilizedSemiImplicit& solver) {
  const int N = solver.field(1).extent(0);
  double s = 0.0;
  for (int i = 0; i < N; ++i) {
    s += solver.field(1).host(i, 0);
  }
  return s / static_cast<double>(N);
}

/// A boolean refusal check, in the gold-line shape (the gate's other checks are
/// numeric, so `check_true` is not in gold.h).
int check_true(const char* name, bool ok) {
  std::printf("  GOLD %-32s %s\n", name, ok ? "ok" : "MISMATCH");
  return ok ? 0 : 1;
}

/**
 * \brief A minimal model for the D2/D8 refusal legs only: nothing here is
 *        physics, because what is under test is the FRAMEWORK's refusal.
 *
 * One conserved field, the simplest valid symbols (L = -k^2, P = -k^2), a zero
 * density. `has_flux(0)` is TRUE unconditionally: the subclasses differ only in
 * how they answer `needs_gradients()` and whether they provide
 * `flux_density()`.
 */
class FluxStubBase : public alouette::Model {
 public:
  int n_nonconserved() const override { return 0; }
  int n_conserved() const override { return 1; }
  void linear_symbol(int, const alouette::SpectralGrid2D& grid,
                     alouette::Field<std::complex<double>>& L) const override {
    alouette::Runtime::for_each_3d(L.extent(0), L.extent(1), L.extent(2),
                                   [&](alouette::Index3D ijk) {
                                     L.host(ijk.i, ijk.j, ijk.k) =
                                         std::complex<double>(
                                             -grid.ksq(ijk.i, ijk.j, ijk.k),
                                             0.0);
                                   });
  }
  void explicit_rhs(const alouette::ConstFields&,
                    const alouette::Fields& N) const override {
    alouette::Runtime::for_each_3d(
        N[0].get().extent(0), N[0].get().extent(1), N[0].get().extent(2),
        [&](alouette::Index3D ijk) { N[0].get().host(ijk.i, ijk.j, ijk.k) = 0.0; });
  }
  void nonlinear_symbol(int, const alouette::SpectralGrid2D& grid,
                        alouette::Field<std::complex<double>>& P) const override {
    alouette::Runtime::for_each_3d(P.extent(0), P.extent(1), P.extent(2),
                                   [&](alouette::Index3D ijk) {
                                     P.host(ijk.i, ijk.j, ijk.k) =
                                         std::complex<double>(
                                             -grid.ksq(ijk.i, ijk.j, ijk.k),
                                             0.0);
                                   });
  }
  double stabilization(int) const override { return 0.0; }
  void bulk_density(const alouette::ConstFields&,
                    alouette::Field<double>& out) const override {
    alouette::Runtime::for_each_3d(
        out.extent(0), out.extent(1), out.extent(2),
        [&](alouette::Index3D ijk) { out.host(ijk.i, ijk.j, ijk.k) = 0.0; });
  }
  double gradient_coeff(int) const override { return 0.0; }
  bool conserves_mass(int) const override { return true; }
  bool has_flux(int) const override { return true; }
  std::string name() const override { return "flux_stub"; }
  // needs_gradients() and flux_density() are deliberately left to the
  // subclasses: they are the two axes of the refusal contract.
};

/// D2's case: opts a field into the flux WITHOUT declaring needs_gradients().
class FluxNoGrad : public FluxStubBase {
 public:
  bool needs_gradients() const override { return false; }
};

/// D8's case: declares needs_gradients() and has_flux(), provides no
/// flux_density() -- the throwing default must fire.
class FluxGradNoFlux : public FluxStubBase {
 public:
  bool needs_gradients() const override { return true; }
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
          "thermal.flux_conservation: SERIAL gate (Ny = 1 -> the 2D rank\n"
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
  const double A = model.reference_diffusivity();

  std::printf("F02: the thermal transport in flux form (audit 2026-10-18)\n");
  std::printf("  fixture: phi = 1/2 + 0.2 cos 6x (L_phi = 0), H = cos 6x,\n");
  std::printf("           alpha_a = 2, alpha_b = 1, c_p = 1, S_L = 0, dt = %g\n",
              kDt);
  std::printf("  A = (alpha_a + alpha_b)/(2 c_p) = %g\n\n", A);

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
        se += expanded_assembly(model, kAlphaA - kAlphaB, x);
        sa += analytic_div_flux(x);
      }
      mean_exp[q] = se / static_cast<double>(N);
      mean_an[q] = sa / static_cast<double>(N);
    }
    char name[96];
    std::snprintf(name, sizeof name, "in-test expanded mean at Nx=24");
    failures += gold::check_abs(name, mean_exp[0], 0.288, 1e-12);
    std::snprintf(name, sizeof name, "analytic expansion mean at Nx=24");
    failures += gold::check_abs(name, mean_an[0], 0.288, 1e-12);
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
      failures += gold::check_le(name, std::abs(mean_exp[q]), 1e-13);
      std::snprintf(name, sizeof name, "analytic expansion mean at Nx=%d",
                    kNs[q]);
      failures += gold::check_le(name, std::abs(mean_an[q]), 1e-13);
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
    const FluxSpectrum fs = flux_of(model, N, grid);
    double worst = 0.0;
    double scale = 0.0;
    for (int i = 0; i < N; ++i) {
      const double x = static_cast<double>(i) * grid.dx;
      worst = std::max(worst, std::abs(fs.f[static_cast<std::size_t>(i)] -
                                       analytic_div_flux(x)));
      scale = std::max(scale, std::abs(analytic_div_flux(x)));
    }
    std::printf("    |div(alpha grad T)| max = %.6g at Nx = 96\n", scale);
    // The residual is the composition's roundoff: the two transforms of an
    // O(N * 54/2) spectrum leave ~5e-13 absolute (measured 5.4e-13, i.e. ~40
    // eps of the 2592-scale spectrum), so 1e-12 * scale keeps ~120x.
    failures += gold::check_le("flux assembly vs analytic div (Nx=96)", worst,
                               1e-12 * scale);

    // (ii) The FULL field after one fixed step against the scheme's analytic
    // trajectory: each retained mode with its own implicit denominator. A wrong
    // alpha, a sign error or a mis-scaled flux moves this field, not just its
    // mean.
    for (int q = 0; q < 3; ++q) {
      const alouette::SpectralGrid gq(kNs[q], 1, kTwoPi, 1.0);
      alouette::StabilizedSemiImplicit solver(gq, model, kDt);
      set_fixture_state(solver, gq);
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
        const double pred = pred_at(x, q, A);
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
      failures += gold::check_le(name, worst_q, 1e-12 * scale_q);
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
      set_fixture_state(solver, grid);
      const double m0 = mean_H(solver);
      solver.step();
      const double d1 = mean_H(solver) - m0;
      for (int n = 1; n < 10; ++n) {
        solver.step();
      }
      const double d10 = mean_H(solver) - m0;
      // Tolerance provenance: the flux's k = 0 symbol is zero EXACTLY, so the
      // only motion left is the roundoff of the density path's forward
      // transform (~0.1 eps of |H|, measured 1.2e-18 .. 3.4e-17 across the
      // three grids and both windows). 1e-14 is the house pin for this
      // structure -- the varmob constant-path leg pins its one-step mean
      // invariance at the same 1e-14 -- and leaves ~300x on the worst
      // measured value. The PRE-fix one-step drift was dt * 0.288 = 2.88e-3,
      // eleven orders above this.
      std::snprintf(name, sizeof name, "one-step mean drift (Nx=%d)", kNs[q]);
      failures += gold::check_le(name, std::abs(d1), 1e-14);
      std::snprintf(name, sizeof name, "10-step mean drift (Nx=%d)", kNs[q]);
      failures += gold::check_le(name, std::abs(d10), 1e-14);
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
    const double Am = matched.reference_diffusivity();

    const int N = 96;
    const alouette::SpectralGrid grid(N, 1, kTwoPi, 1.0);
    // (a) The two assemblies, spectrally: FT(dealias(n_exp)) vs the in-test
    // flux divergence. With alpha constant and the state band-limited the two
    // must agree to roundoff (design note section 1.4), which is why the
    // refactor cannot silently move the matched cases.
    std::unique_ptr<alouette::FftBackend> backend =
        alouette::make_heffte_backend_2d_c2c(N, 1,
                                             alouette::Runtime::mpi_comm());
    std::printf(
        "    (a) matched alpha: the expanded assembly and the flux divergence\n");
    double worst_k = 0.0;
    double scale_k = 0.0;
    {
      alouette::Field<std::complex<double>> ec("ec", N, 1, 1);
      alouette::Field<std::complex<double>> ehat("ehat", N, 1, 1);
      for (int i = 0; i < N; ++i) {
        const double x = static_cast<double>(i) * grid.dx;
        ec.host(i, 0) =
            std::complex<double>(expanded_assembly(matched, 0.0, x), 0.0);
      }
      backend->forward(ec.data(), ehat.data());
      dealias_serial(ehat, N);
      const FluxSpectrum fs = flux_of(matched, N, grid);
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
        gold::check_le("matched: FT(n_exp) vs flux spectrum", worst_k,
                       1e-12 * scale_k);

    // (b) The solver leg too: the matched case's full one-step field against
    // the analytic trajectory. The matched flux is a SINGLE mode --
    // J = 1.5 * gH = -9 sin 6x, the constant half of the unmatched J -- so the
    // retained set is {6} with the same amplitude kB6, i.e. set index 0.
    std::printf("    (b) matched alpha: the solver's one-step field\n");
    alouette::StabilizedSemiImplicit solver(grid, matched, kDt);
    set_fixture_state(solver, grid);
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
      const double pred = pred_at(x, 0, Am);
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
    failures += gold::check_le("matched: one-step field vs analytic", worst_m,
                               1e-12 * scale_m);
    std::printf("\n");
  }

  // ===== D-DEMO-4: the interface refusals (D2, D8) =========================
  std::printf("D-DEMO-4  the interface refusals (D2, D8)\n");
  {
    const alouette::SpectralGrid grid(4, 4, kTwoPi, kTwoPi);
    // D2: has_flux(a) on a model that did not declare needs_gradients() would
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
      failures += check_true(
          "D2: has_flux without needs_gradients is refused", threw);
    }
    // D8: the model declares the hook and the derivatives but provides no
    // flux_density(). Construction proceeds; the THROWING DEFAULT fires the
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
      failures += check_true(
          "D8: no flux_density -> throw at the first step", threw);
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
