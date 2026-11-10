// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_pore_migration_transform.cxx
 * \brief `pore_migration.transform`: the concentration source and the flux hook
 *        compose to the reference's POTENTIAL equation, pointwise.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/models/PoreMigration.h"

#include "gold.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

// ---------------------------------------------------------------------------
// WHAT THIS GATE PINS, AND WHY IT IS NOT THE IDENTITY IT LOOKS LIKE.
//
// The model evolves `rho`; the reference (SLOTH/PoroMigration) evolves the
// potential `psi = mu/T` through
//
//   C d_t psi + b d_t phi = div(M_psi grad psi),   C = T chi(phi,T),
//   b = p'(phi) xi rho_s_tilde.                                    (PE)
//
// The framework evolves the conserved `rho`, whose constitutive law at the
// frozen M-a temperature is `rho = rho_eq(phi,T) + C (psi - psi_eq(T))` with
// `C = T chi(phi,T)`, i.e. `d_t rho = C d_t psi + rho_phi d_t phi` with the
// FULL constitutive derivative
//
//   rho_phi = d rho/d phi |_psi = rho_eq_phi + C_phi (psi - psi_eq).
//
// The `C_phi (psi - psi_eq)` term is NOT optional: `C` depends on `phi`, so a
// source built from `rho_eq_phi` alone is the wrong equation off equilibrium
// (it is what this gate originally missed -- both the reconstruction and the
// kernel used `rho_eq_phi`, so the omission cancelled and the residual stayed
// at roundoff; ora-6 on d3de8b4). Substituting (PE) gives the equation the
// model must implement:
//
//   d_t rho = div(M_psi grad psi) + (rho_phi - b) d_t phi.          (RE)
//
// The scheme splits (RE) across THREE places, and this gate is the check that
// the three agree:
//
//   1. `explicit_rhs` writes `N_2 = -D_ref lap(rho) + (rho_phi - b) d_t phi`,
//      where the source's `d_t phi` is the FULL continuum rate
//      `N_0 + M_phi lambda lap(phi)` (N_0 deliberately omits the linear
//      Allen-Cahn half, which lives in the implicit symbol);
//   2. `linear_symbol` supplies `L_2 = -D_ref k^2`, which in real space is
//      `+D_ref lap(rho)` and therefore CANCELS term 1's `-D_ref lap(rho)`
//      (the reference split: the split's two halves are the same operator with
//      opposite signs, not two approximations of it);
//   3. `flux_density` supplies `J = M_psi grad psi`, which the integrator turns
//      into `div J` by a spectral divergence.
//
// So the semi-discrete rate the scheme assembles, in its OWN bookkeeping, is
//
//   d_t rho = N_2 + L_2(rho) + div J ,                              (TOTAL)
//
// and the two checks below close (RE) around it:
//
//   T1  the hook IS the chain rule: `J_c = M_psi (psi_rho d_c rho +
//       psi_phi d_c phi + psi_T d_c T)`, every partial a model CALLABLE;
//   T2  the potential equation: reconstruct `d_t psi` from (TOTAL) by the
//       CALLABLE chain rule `d_t psi = psi_rho d_t rho + psi_phi d_t phi`
//       (T frozen), then require `C d_t psi + b d_t phi == div J` pointwise to
//       roundoff. The reconstruction must go through `dpsi_drho`/`dpsi_dphi`,
//       NOT through the inverted law `(d_t rho - rho_phi d_t phi)/C`: with a
//       coefficient that agreed with the kernel's (wrong) one the inverted
//       form cancels whatever both omit, so it cannot see the omission. The
//       chain rule and the kernel reach `d_t psi` by different routes, and
//       only then is the residual a check of the kernel's composition.
//
// A NOTE ON A PLAUSIBLE-BUT-EMPTY FORM, stated because it is easy to write and
// it would always pass: `div J == N_2 + D_ref lap(rho) - (rho_phi - b) d_t phi`
// is IDENTICALLY ZERO on the right, because `N_2` is exactly
// `-D_ref lap(rho) + (rho_phi - b) d_t phi` and contains no `div J` at all (the
// integrator adds that from the hook). Asserting it would assert `div J == 0`,
// which is false on any non-uniform state. The reconstruction above is the
// correct one, and it is the scheme's: `div J` enters through (TOTAL), not
// through the density.
//
// `-D_ref lap(rho)` is computed by the kernel from the derivative slab, and
// `L_2(rho)` by the symbol from the same spectrum. Those are two independently
// written forms of the same operator, and their cancellation is the piece of
// the gate with real content: dropping or sign-flipping the kernel's term moves
// the residual by `2 D_ref |lap(rho)|`, which the recorded share below measures.
//
// The state is deliberately non-uniform in BOTH axes: a tanh interface band
// crossed with a smooth modulation that carries phi outside [0, 1] (so the
// clamped constitutional law is on the tested path), a frozen temperature with
// a gradient and a transverse ripple, and `rho` laid down as
// `rho_of(phi, psi_eq(T) + dpsi, T)` so the departure `psi - psi_eq` is
// uniform-order across the interface instead of being crushed by the solid
// branch's 1e4 susceptibility ratio. This is a MODEL gate on a frozen state, so
// the 2/3 filter is not applied: the identity is exact for any state, and the
// filter is a projection of the state, not part of the composition.
// ---------------------------------------------------------------------------
namespace {

int failures = 0;

/// Cells along x (serial gate; the loops use the local slab either way).
constexpr int kNx = 64;
/// Cells along y.
constexpr int kNy = 64;
constexpr double kTwoPi = 6.283185307179586;
/// Fields of the model, in its fixed layout.
constexpr int kFields = 3;
/// Derivative axes of the 2D gate.
constexpr int kDim = 2;
/**
 * Interface width of the frozen state, in box units.
 *
 * At 64^2 on a 2 pi box the tanh length is `eps/2 = 0.5`, i.e. ten cells: a
 * resolved band whose spectral content is well inside the 2/3 cut, so the
 * omitted filter is not the reason the residual is small.
 */
constexpr double kThickness = 1.0;
/// Imposed temperature gradient along x [T per length].
constexpr double kGradient = 5.0e-2;
/// Imposed departure `psi - psi_eq` of the frozen state [J/(mol K)].
constexpr double kPsiDeparture = 5.0e-2;
/// Amplitude of the smooth transverse modulation (keeps the state genuinely 2D).
constexpr double kModulation = 2.5e-1;
/// Relative roundoff tolerance of the composition identity (T2).
constexpr double kRoundoff = 1.0e-11;
/**
 * Relative tolerance of the flux hook against the chain rule of the callables
 * (T1).
 *
 * The kernel evaluates the same expressions with the same arguments, so the
 * two agree bit for bit; 1e-14 only leaves room for a compiler that contracts
 * the multiply-add differently in the two translation units.
 */
constexpr double kFluxTol = 1.0e-14;
/**
 * Floor for the non-vacuity shares.
 *
 * A term smaller than this fraction of the state's own scale could be dropped
 * without moving the residual, so the gate would not be testing it. 1e-2 is
 * far below every measured share (the smallest is the flux divergence's, still
 * O(1e-2) of the density's scale on this state).
 */
constexpr double kLiveShare = 1.0e-2;

/// A boolean check in the same PASS/FAIL shape as the numeric ones.
void check_true(const char* what, bool ok) {
  std::printf("  %-68s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

/// Global maximum of a per-rank value (house rule 8: never a per-rank sum).
double global_max(double local) {
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return global;
}

/**
 * \brief The frozen state: an interface band, a temperature gradient and a
 *        concentration off equilibrium.
 *
 * Every formula uses the GLOBAL index (the M2 lesson), so the state is the same
 * problem under any decomposition.
 *
 * \param model The model (for `rho_of`, `psi_eq`).
 * \param phi Output: the order parameter slab.
 * \param temp Output: the frozen temperature slab.
 * \param rho Output: the molar concentration slab.
 * \param grid The authoritative grid (global origin and spacings).
 */
void fill_state(const alouette::PoreMigration& model, alouette::Field<double>& phi,
                alouette::Field<double>& temp, alouette::Field<double>& rho,
                const alouette::SpectralGrid& grid) {
  const double cx = 0.5 * grid.Lx;
  const double cy = 0.5 * grid.Ly;
  for (int j = 0; j < phi.extent(1); ++j) {
    const double y = static_cast<double>(grid.oy0 + j) * grid.dy;
    const double ripple = std::cos(2.0 * y);
    for (int i = 0; i < phi.extent(0); ++i) {
      const double x = static_cast<double>(grid.ox0 + i) * grid.dx;
      const double profile =
          0.5 * (1.0 + std::tanh(2.0 * (x - cx) / kThickness));
      // The modulation vanishes at neither end, so phi crosses BOTH sides of
      // [0, 1] and the clamped constitutional law (rho_eq_phi == 0 outside) is
      // on the tested path. The amplitude keeps W' and the AC rate O(1).
      const double p = profile + kModulation * (2.0 * profile - 1.0) * ripple;
      phi.host(i, j) = p;
      const double t = model.params().temp_ref + kGradient * (x - cx) +
                       0.01 * std::sin(2.0 * (y - cy));
      temp.host(i, j) = t;
      // rho on a prescribed departure from equilibrium: psi - psi_eq uniform
      // in order across the interface, which is what makes the source and the
      // transport both live at every interface cell.
      const double dpsi = kPsiDeparture * (1.0 + 0.5 * std::sin(2.0 * x));
      rho.host(i, j) = model.rho_of(p, model.psi_eq(t) + dpsi, t);
    }
  }
}

/**
 * \brief The spectral first derivatives and Laplacians of a field set.
 *
 * Derived from the SAME spectrum the model is shown, exactly as the integrator
 * does it (`StabilizedSemiImplicit::compute_derivs`): `lap = IFFT(-k^2 uhat)`,
 * `grad_c = IFFT(i k_c uhat)`, wavenumbers read at the GLOBAL index.
 *
 * \param grid The authoritative grid.
 * \param fft The backend (c2c; the symbols are the same as r2c's).
 * \param u The fields, in this rank's local slab.
 * \param grad Output: `n_fields * dim` slabs, `a * dim + c`.
 * \param lap Output: one slab per field.
 */
void spectral_derivatives(const alouette::SpectralGrid& grid,
                          alouette::FftBackend& fft,
                          const std::vector<alouette::Field<double>>& u,
                          std::vector<alouette::Field<double>>& grad,
                          std::vector<alouette::Field<double>>& lap) {
  const int nx = u[0].extent(0);
  const int ny = u[0].extent(1);
  const int nz = u[0].extent(2);
  alouette::Field<std::complex<double>> uhat("uhat", nx, ny, nz);
  alouette::Field<std::complex<double>> work("work", nx, ny, nz);
  for (int a = 0; a < kFields; ++a) {
    fft.forward(u[static_cast<std::size_t>(a)].data(), uhat.data());
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double k2 = grid.ksq(i, j, k);
          work.host(i, j, k) =
              std::complex<double>(-k2, 0.0) * uhat.host(i, j, k);
        }
      }
    }
    fft.inverse(work.data(), lap[static_cast<std::size_t>(a)].data());
    for (int c = 0; c < kDim; ++c) {
      for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
          const double kc = (c == 0) ? grid.kx_at(j * 0 + 0) : 0.0;
          (void)kc;
          for (int i = 0; i < nx; ++i) {
            const double wavenumber =
                (c == 0) ? grid.kx_at(i) : grid.ky_at(j);
            work.host(i, j, k) =
                std::complex<double>(0.0, wavenumber) * uhat.host(i, j, k);
          }
        }
      }
      fft.inverse(work.data(),
                  grad[static_cast<std::size_t>(a * kDim + c)].data());
    }
  }
}

/**
 * \brief The spectral divergence of the concentration flux.
 *
 * `sum_c IFFT(i k_c FT(J_c))`, the composition the integrator runs for a
 * `has_flux` field (`StabilizedSemiImplicit::compute_nhat`), from the model's
 * OWN `flux_density` slabs.
 *
 * \param grid The authoritative grid.
 * \param fft The backend.
 * \param flux The full `n_fields * dim` flux slabs.
 * \param out Output: the real-space divergence, this rank's slab.
 */
void flux_divergence(const alouette::SpectralGrid& grid,
                     alouette::FftBackend& fft,
                     const std::vector<alouette::Field<double>>& flux,
                     alouette::Field<double>& out) {
  const int nx = out.extent(0);
  const int ny = out.extent(1);
  const int nz = out.extent(2);
  alouette::Field<std::complex<double>> jhat("jhat", nx, ny, nz);
  alouette::Field<std::complex<double>> acc("acc", nx, ny, nz);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        acc.host(i, j, k) = std::complex<double>(0.0, 0.0);
      }
    }
  }
  for (int c = 0; c < kDim; ++c) {
    const alouette::Field<double>& jc =
        flux[static_cast<std::size_t>(2 * kDim + c)];
    fft.forward(jc.data(), jhat.data());
    if (c == 0) {
      grid.apply_dx(jhat);
    } else {
      grid.apply_dy(jhat);
    }
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          acc.host(i, j, k) += jhat.host(i, j, k);
        }
      }
    }
  }
  fft.inverse(acc.data(), out.data());
}

}  // namespace

/**
 * \brief The transform-gate entry point.
 * \param argc Forwarded to `alouette::Runtime::init`.
 * \param argv Forwarded to `alouette::Runtime::init`.
 * \return 0 when every check passed, 1 otherwise.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 1;
  try {
    std::printf("CASE pore_migration.transform\n");
    alouette::PoreMigrationParams params =
        alouette::PoreMigration::nondim_parameters();
    params.thickness = kThickness;
    const alouette::PoreMigration model(params);
    const alouette::SpectralGrid grid(kNx, kNy, kTwoPi, kTwoPi);
    std::unique_ptr<alouette::FftBackend> fft =
        alouette::make_heffte_backend_2d_c2c(kNx, kNy,
                                            alouette::Runtime::mpi_comm());

    const int nx = kNx / 1;  // replaced below by the local slab extents
    (void)nx;
    alouette::Field<double> phi("phi", grid.Nx, grid.Ny, 1);
    alouette::Field<double> temp("T", grid.Nx, grid.Ny, 1);
    alouette::Field<double> rho("rho", grid.Nx, grid.Ny, 1);
    // The slab extents are the backend's business under np > 1; on this
    // registration (serial) the local slab IS the global box, and the fields
    // above are built with the global extents so the two agree. The fill uses
    // global indices either way.
    fill_state(model, phi, temp, rho, grid);
    const std::vector<alouette::Field<double>> u = {phi, temp, rho};

    const int lnx = u[0].extent(0);
    const int lny = u[0].extent(1);
    const int lnz = u[0].extent(2);
    std::vector<alouette::Field<double>> grad;
    std::vector<alouette::Field<double>> lap;
    for (int a = 0; a < kFields; ++a) {
      for (int c = 0; c < kDim; ++c) {
        grad.emplace_back("grad", lnx, lny, lnz);
      }
      lap.emplace_back("lap", lnx, lny, lnz);
    }
    spectral_derivatives(grid, *fft, u, grad, lap);

    alouette::FieldDerivatives derivs;
    derivs.n_fields = kFields;
    derivs.dim = kDim;
    for (alouette::Field<double>& g : grad) {
      derivs.grad.push_back(std::cref(g));
    }
    for (alouette::Field<double>& l : lap) {
      derivs.lap.push_back(std::cref(l));
    }

    alouette::Field<double> n0("N_phi", lnx, lny, lnz);
    alouette::Field<double> n1("N_T", lnx, lny, lnz);
    alouette::Field<double> n2("N_rho", lnx, lny, lnz);
    alouette::Fields ns{std::ref(n0), std::ref(n1), std::ref(n2)};
    alouette::ConstFields us{std::cref(phi), std::cref(temp), std::cref(rho)};
    model.explicit_rhs(us, derivs, ns);

    // ---- T1: the flux hook IS M_psi grad psi from the callables -------------
    std::vector<alouette::Field<double>> flux;
    flux.reserve(static_cast<std::size_t>(kFields * kDim));
    for (int a = 0; a < kFields; ++a) {
      for (int c = 0; c < kDim; ++c) {
        flux.emplace_back("J", lnx, lny, lnz);
      }
    }
    alouette::Fields js;
    for (alouette::Field<double>& f : flux) {
      js.push_back(std::ref(f));
    }
    model.flux_density(us, derivs, js);

    double worst_flux = 0.0;
    double scale_flux = 0.0;
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        const double p = phi.host(i, j);
        const double t = temp.host(i, j);
        const double r = rho.host(i, j);
        const double mobility = model.potential_mobility(p, t);
        const double d_rho = model.dpsi_drho(p, t);
        const double d_phi = model.dpsi_dphi(p, r, t);
        const double d_t = model.dpsi_dT(p, r, t);
        for (int c = 0; c < kDim; ++c) {
          const double want =
              mobility *
              (d_rho * derivs.d(2, c).host(i, j) +
               d_phi * derivs.d(0, c).host(i, j) +
               d_t * derivs.d(1, c).host(i, j));
          const double got =
              flux[static_cast<std::size_t>(2 * kDim + c)].host(i, j);
          worst_flux = std::max(worst_flux, std::abs(got - want));
          scale_flux = std::max(scale_flux, std::abs(want));
        }
      }
    }
    worst_flux = global_max(worst_flux);
    scale_flux = global_max(scale_flux);
    gold::record("pore_migration.transform.flux_scale", scale_flux);
    // ABSOLUTE tolerance scaled by the state's own flux magnitude, never a
    // RELATIVE check against a zero reference: `check(..., 0.0, tol)` divides
    // by the 1e-300 floor and reports rel=inf whatever the mismatch is, so it
    // could never pass (ora-6 on d3de8b4 found it failing).
    failures +=
        gold::check_abs("pore_migration.transform.flux_matches_callables",
                        worst_flux, 0.0,
                        kFluxTol * std::max(scale_flux, 1e-300));
    check_true("the flux hook is non-trivial on this state (|J| > 0)",
               scale_flux > 0.0);

    // ---- T2: the composition is the potential equation ----------------------
    alouette::Field<double> div_j("divJ", lnx, lny, lnz);
    flux_divergence(grid, *fft, flux, div_j);

    // The implicit half `L_2(rho)`, from the model's own symbol applied to the
    // same spectrum the derivatives came from. In real space this is
    // `+D_ref lap(rho)`, the term the density's `-D_ref lap(rho)` cancels.
    alouette::Field<std::complex<double>> lhat("lhat", lnx, lny, lnz);
    model.linear_symbol(2, grid, lhat);
    alouette::Field<std::complex<double>> rhat("rhat", lnx, lny, lnz);
    alouette::Field<std::complex<double>> work("work", lnx, lny, lnz);
    fft->forward(rho.data(), rhat.data());
    for (int k = 0; k < lnz; ++k) {
      for (int j = 0; j < lny; ++j) {
        for (int i = 0; i < lnx; ++i) {
          work.host(i, j, k) = lhat.host(i, j, k) * rhat.host(i, j, k);
        }
      }
    }
    alouette::Field<double> l_rho("Lrho", lnx, lny, lnz);
    fft->inverse(work.data(), l_rho.data());

    const double mobility = params.mobility;
    const double latent_scale = params.xi * params.rhos_tilde;
    double worst_res = 0.0;
    double scale_res = 0.0;
    double live_rate = 0.0;   // max |d_t phi| (the full continuum rate)
    double live_flux = 0.0;   // max |div J|
    double live_ref = 0.0;    // max |D_ref lap rho| (the split's explicit half)
    double live_src = 0.0;    // max |(rho_phi - b) d_t phi|
    double live_rate_implicit = 0.0;  // max |M lambda lap phi| (N_0's half)
    double live_phi_lap = 0.0;
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        const double p = phi.host(i, j);
        const double t = temp.host(i, j);
        const double r = rho.host(i, j);
        const double lap_phi = derivs.laplacian(0).host(i, j);
        const double rate_phi_full =
            n0.host(i, j) + mobility * model.lambda() * lap_phi;
        const double c_potential = t * model.susceptibility(p, t);
        // The FULL coefficient (`rho_eq_phi + C_phi (psi - psi_eq)`), the same
        // one the kernel must use. It enters the diagnostic scales below only;
        // the reconstruction itself goes through the callable chain rule.
        const double rho_phi = model.rho_phi(p, r, t);
        const double b =
            alouette::PoreMigration::interpolation_prime(p) * latent_scale;
        // (TOTAL): the rate the scheme assembles for the conserved field.
        const double dt_rho =
            n2.host(i, j) + l_rho.host(i, j) + div_j.host(i, j);
        // The constitutive chain rule with the CALLABLES, at frozen T:
        //   d_t psi = psi_rho d_t rho + psi_phi d_t phi.
        // NOT the inverted law `(d_t rho - rho_phi d_t phi)/C`: that form
        // cancels whatever coefficient shares the kernel's omission, so it
        // cannot see a missing `C_phi (psi - psi_eq)` term.
        const double dt_psi = model.dpsi_drho(p, t) * dt_rho +
                              model.dpsi_dphi(p, r, t) * rate_phi_full;
        // (PE), with the flux hook's divergence as its right-hand side.
        const double residual =
            c_potential * dt_psi + b * rate_phi_full - div_j.host(i, j);
        worst_res = std::max(worst_res, std::abs(residual));
        scale_res = std::max(
            scale_res,
            std::abs(n2.host(i, j)) + std::abs(l_rho.host(i, j)) +
                std::abs(div_j.host(i, j)) +
                std::abs((rho_phi - b) * rate_phi_full));
        live_rate = std::max(live_rate, std::abs(rate_phi_full));
        live_flux = std::max(live_flux, std::abs(div_j.host(i, j)));
        live_ref = std::max(live_ref, std::abs(l_rho.host(i, j)));
        live_phi_lap = std::max(live_phi_lap, std::abs(lap_phi));
        live_src = std::max(live_src,
                            std::abs((rho_phi - b) * rate_phi_full));
        live_rate_implicit =
            std::max(live_rate_implicit,
                     std::abs(mobility * model.lambda() * lap_phi));
      }
    }
    worst_res = global_max(worst_res);
    scale_res = global_max(scale_res);
    live_rate = global_max(live_rate);
    live_flux = global_max(live_flux);
    live_ref = global_max(live_ref);
    live_src = global_max(live_src);
    live_rate_implicit = global_max(live_rate_implicit);
    live_phi_lap = global_max(live_phi_lap);

    gold::record("pore_migration.transform.residual_scale", scale_res);
    gold::record("pore_migration.transform.worst_residual", worst_res);
    gold::record("pore_migration.transform.rate_phi_full", live_rate);
    gold::record("pore_migration.transform.divJ", live_flux);
    gold::record("pore_migration.transform.Dref_lap_rho", live_ref);
    gold::record("pore_migration.transform.source", live_src);
    gold::record("pore_migration.transform.M_lambda_lap_phi",
                 live_rate_implicit);
    gold::record("pore_migration.transform.lap_phi", live_phi_lap);
    // ONE-SIDED, not relative-against-zero: the residual is a roundoff floor,
    // so the reference is `<= kRoundoff` times the state's own scale. A
    // relative check against 0 divides by zero and reports rel=inf whatever the
    // measured residual is.
    failures += gold::check_le("pore_migration.transform.residual",
                               worst_res / std::max(scale_res, 1e-300),
                               kRoundoff);

    // The non-vacuity shares: each piece of the composition must be big enough
    // that dropping or mis-signing it would move the residual above kRoundoff.
    const double res_scale = std::max(scale_res, 1e-300);
    struct Share {
      const char* name;   ///< The GOLD label.
      double value;       ///< The measured magnitude.
      double floor;       ///< The smallest acceptable share.
    };
    const Share shares[] = {
        {"pore_migration.transform.share_source", live_src,
         kLiveShare * res_scale},
        {"pore_migration.transform.share_reference", live_ref,
         kLiveShare * res_scale},
        {"pore_migration.transform.share_flux", live_flux,
         kLiveShare * res_scale},
        {"pore_migration.transform.share_rate_implicit", live_rate_implicit,
         kLiveShare * std::max(live_rate, 1e-300)}};
    for (const Share& s : shares) {
      failures += gold::check_le(s.name, -s.value, -s.floor);
    }
    check_true("the state is non-uniform (max |lap phi| > 0)",
               live_phi_lap > 0.0);
    // The corrected source is what the gate exists for: if the source were
    // assembled without the FULL rate (the pre-correction `N[0]`-only form),
    // the residual would move by the implicit half's share of it.
    check_true("the source's rate carries the implicit Allen-Cahn half",
               live_rate_implicit > kLiveShare * live_rate);

    std::printf("\n");
    rc = (failures == 0) ? 0 : 1;
    if (rc == 0) {
      std::printf("PASS: pore_migration.transform (N_2 and the flux hook "
                  "compose to the potential equation)\n");
    } else {
      std::fprintf(stderr, "FAIL: %d check(s) failed\n", failures);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_pore_migration_transform: %s\n", e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
