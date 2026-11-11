// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_pore_migration_thermal.cxx
 * \brief The M-d thermal gate suite: the thermal kernels against independent
 *        transcriptions, the scheme's amplification and convergence, the
 *        quasi-steady slab (G5), the heat bookkeeping and the checkpoint.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "gold.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------
// WHAT THIS FILE CHECKS, AND THE RULE IT KEEPS.
//
// The M-d thermal path is `c(phi) d_t T = div(k(phi)(grad T + E)) + S_lat`,
// split as the implicit reference symbol `L_1 = -A_T k^2`, the flux divergence
// `div(k(phi)(grad T + E)/c(phi))` and the pointwise density
// `-A_T lap T + (F.grad c)/c^2 + S_lat/c`, plus the concentration equation's
// `(rho_T - theta_ref) d_t T` source. Five legs pin it:
//
//   kernel       the model's `explicit_rhs` and `flux_density` against HAND
//                transcriptions of the reference thermodynamics (AGENTS.md's
//                kernel-vs-callable rule: a callable that mirrors a kernel is
//                not a test of the kernel until something compares them), with
//                drop-one-term teeth so a silently omitted term cannot hide.
//   scheme       the scheme's OWN amplification factor against `R(k)`, then the
//                first-order convergence in `dt` against the continuum.
//   conduction   G5 proper: the quasi-steady slope ratio of a two-phase slab
//                (`k_s/k_g`, the local physics) plus a pore diagnostic and a
//                high-contrast transient.
//   bookkeeping  the weighted heat drift, the latent-only identity with its D-2
//                lag, and the potential-equation mean residual.
//   checkpoint   a bit-identical continuation with the thermal source active.
//
// The thermodynamic transcriptions below are INDEPENDENT of the model's
// callables: they are typed from the reference (SLOTH/PoroMigration) and from
// docs/DESIGN_PORE_MIGRATION.md, exactly as `pore_migration.constitutive` does,
// so a kernel and a callable that drift together cannot hide here.
// ---------------------------------------------------------------------------
namespace {

int failures = 0;

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kTiny = 1e-300;

/// Fields of the model, in its fixed layout (phi, T, rho).
constexpr int kFields = 3;

void check_true(const char* what, bool ok) {
  std::printf("  %-68s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

/**
 * \brief Give an affine-mode model the caller-owned layout of a SERIAL rank.
 *
 * Every gate in this file is serial (the rank-invariance trio is its own
 * binary), so `local_y0 = 0` and the local extent is the global one; `dy` is
 * the grid's own spacing, so the model's coordinates are exactly the solver's.
 * Required by the held-gradient fixtures: with `imposed_gradient != 0` the
 * thermodynamics is evaluated at `Theta = T_periodic - G (y - Ly/2)`, which
 * the model cannot form without the layout.
 *
 * \param model The (non-const) model to hand the layout to.
 * \param ny The grid points along y.
 * \param ly The period length along y.
 */
void set_serial_geometry(alouette::PoreMigration& model, int ny, double ly) {
  alouette::PoreGeometryLayout layout;
  layout.origin_y = 0.0;
  layout.dy = ly / static_cast<double>(ny);
  layout.ly = ly;
  layout.local_y0 = 0;
  layout.ny = ny;
  model.set_geometry(layout);
}

// ---------------------------------------------------------------------------
// The independent transcriptions of the reference's thermodynamics.
// ---------------------------------------------------------------------------

/// The reference constants the transcriptions need (the non-dimensional set).
struct Thermo {
  double R;           ///< Molar gas constant.
  double NA;          ///< Avogadro constant.
  double H;           ///< Planck constant.
  double M;           ///< Molar mass.
  double p0;          ///< Saturation-pressure prefactor.
  double dH;          ///< Evaporation enthalpy.
  double k;           ///< Curvature ratio.
  double rhos;        ///< Physical solid concentration (AC driving force).
  double rhos_tilde;  ///< Scaled solid concentration (the law and the latent).
};

Thermo nondim_thermo() {
  return Thermo{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0e4, 1.0, 1.0e-3};
}

double p_of(double phi) {
  return phi * phi * phi * (6.0 * phi * phi - 15.0 * phi + 10.0);
}
double pp_of(double phi) {
  return 30.0 * phi * phi * (1.0 - phi) * (1.0 - phi);
}
double ppp_of(double phi) {
  return 60.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi);
}
double p_clamped_of(double phi) {
  return std::min(1.0, std::max(0.0, p_of(phi)));
}
double pp_clamped_of(double phi) {
  return (phi > 0.0 && phi < 1.0) ? pp_of(phi) : 0.0;
}
double ppp_clamped_of(double phi) {
  return (phi > 0.0 && phi < 1.0) ? ppp_of(phi) : 0.0;
}
double rv_of(const Thermo& c, double T) {
  const double RT = c.R * T;
  return c.p0 / RT * std::exp(-c.dH / RT);
}
double drv_of(const Thermo& c, double T) {
  return rv_of(c, T) * (-1.0 / T + c.dH / (c.R * T * T));
}
double rv_second_of(const Thermo& c, double T) {
  const double g = -1.0 / T + c.dH / (c.R * T * T);
  const double gp = 1.0 / (T * T) - 2.0 * c.dH / (c.R * T * T * T);
  return rv_of(c, T) * (g * g + gp);
}
double av_of(const Thermo& c, double T) { return c.R * T / rv_of(c, T); }
double as_of(const Thermo& c, double T) { return c.k * av_of(c, T); }
double psi_eq_of(const Thermo& c, double T) {
  const double molecular_mass = c.M / c.NA;
  const double boltzmann = c.R / c.NA;
  return c.R * (std::log(c.NA * rv_of(c, T)) +
                1.5 * std::log(c.H * c.H /
                               (kTwoPi * molecular_mass * boltzmann * T)));
}
double chi_of(const Thermo& c, double phi, double T) {
  const double p = p_clamped_of(phi);
  return p / as_of(c, T) + (1.0 - p) / av_of(c, T);
}
double rho_eq_of(const Thermo& c, double phi, double T) {
  const double p = p_clamped_of(phi);
  return p * c.rhos_tilde + (1.0 - p) * rv_of(c, T);
}
double drho_eq_dphi_of(const Thermo& c, double phi, double T) {
  return pp_clamped_of(phi) * (c.rhos_tilde - rv_of(c, T));
}
double drho_eq_dT_of(const Thermo& c, double phi, double T) {
  return (1.0 - p_clamped_of(phi)) * drv_of(c, T);
}
double d_inv_av_of(const Thermo& c, double T) {
  return rv_of(c, T) / c.R * (c.dH / (c.R * T * T * T) - 2.0 / (T * T));
}
double dchi_dphi_of(const Thermo& c, double phi, double T) {
  return pp_clamped_of(phi) * (1.0 / as_of(c, T) - 1.0 / av_of(c, T));
}
double dchi_dT_of(const Thermo& c, double phi, double T) {
  const double d_inv = d_inv_av_of(c, T);
  return p_clamped_of(phi) * d_inv / c.k +
         (1.0 - p_clamped_of(phi)) * d_inv;
}
double rho_of_test(const Thermo& c, double phi, double psi, double T) {
  return rho_eq_of(c, phi, T) + T * (psi - psi_eq_of(c, T)) * chi_of(c, phi, T);
}
double psi_of_test(const Thermo& c, double phi, double rho, double T) {
  return psi_eq_of(c, T) +
         (rho - rho_eq_of(c, phi, T)) / (T * chi_of(c, phi, T));
}
double dpsi_dT_test(const Thermo& c, double phi, double rho, double T) {
  const double psi = psi_of_test(c, phi, rho, T);
  const double chi = chi_of(c, phi, T);
  const double dpsi_eq = c.dH / (T * T) - 2.5 * c.R / T;
  return dpsi_eq -
         (drho_eq_dT_of(c, phi, T) +
          (psi - psi_eq_of(c, T)) * (chi + T * dchi_dT_of(c, phi, T))) /
             (T * chi);
}
/// `rho_T = -T chi dpsi_dT`, the exact fixed-`(phi, psi)` thermal derivative.
double rho_T_test(const Thermo& c, double phi, double rho, double T) {
  return -T * chi_of(c, phi, T) * dpsi_dT_test(c, phi, rho, T);
}
/// ThetaPsi.hpp's mu-independent branch, VERBATIM (the direct form).
double theta_ref_direct(const Thermo& c, double phi, double psi, double T) {
  const double p = p_clamped_of(phi);
  return (1.0 - p) * rv_of(c, T) / T * (1.5 - psi / c.R) +
         psi * chi_of(c, phi, T);
}
/// The algebraically equivalent cancellation-avoiding form.
double theta_ref_cancelling(const Thermo& c, double phi, double psi,
                            double T) {
  const double p = p_clamped_of(phi);
  return 1.5 * (1.0 - p) * rv_of(c, T) / T + psi * p / as_of(c, T);
}

// ---------------------------------------------------------------------------
// Accumulators and reductions.
// ---------------------------------------------------------------------------

/**
 * \brief Neumaier-compensated accumulator.
 *
 * The refinement and bookkeeping pins are at 1e-10 and below, and a naive
 * sequential sum of 65 536 slab values carries a worst-case relative error of
 * `n eps / 2 ~ 7e-12`. The accumulator is compensated so the numbers the checks
 * measure are the solver's, not the test's arithmetic.
 */
struct KahanSum {
  double sum{0.0};         ///< Running sum.
  double correction{0.0};  ///< Accumulated lost low-order bits.
  /**
   * \brief Add one value.
   * \param value The value to add.
   */
  void add(double value) {
    const double t = sum + value;
    if (std::abs(sum) >= std::abs(value)) {
      correction += (sum - t) + value;
    } else {
      correction += (value - t) + sum;
    }
    sum = t;
  }
  /**
   * \brief The compensated total.
   * \return `sum + correction`.
   */
  double value() const { return sum + correction; }
};

double global_sum(double local) {
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return global;
}

double global_max(double local) {
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return global;
}

double cell_count(const alouette::SpectralGrid& grid) {
  return static_cast<double>(grid.Nx) * static_cast<double>(grid.Ny) *
         static_cast<double>(grid.Nz);
}

/**
 * \brief The mean of `weight * f` over the global grid.
 * \param f The field.
 * \param weight The pointwise weight.
 * \param grid The solver's grid.
 * \return `sum(weight*f)/Ncells`.
 */
double weighted_mean(const alouette::Field<double>& f,
                     const alouette::Field<double>& weight,
                     const alouette::SpectralGrid& grid) {
  KahanSum local;
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      local.add(weight.host(i, j) * f.host(i, j));
    }
  }
  return global_sum(local.value()) / cell_count(grid);
}

/**
 * \brief Spectral gradients and Laplacians of a set of real fields.
 *
 * The model's derivative view is what the solver builds internally: the exact
 * spectral derivatives of the band-limited state. The symbols are the grid's
 * own `ksq`/`kx_at`/`ky_at` reads at the GLOBAL index (the M2 lesson: a
 * local-index-only symbol collapses everything to k = 0 at np = Ny).
 *
 * \param grid The authoritative grid (global offsets and symbols).
 * \param fft A backend of the same box (any kind: the symbols are the same).
 * \param u The fields, in the model's layout.
 * \param grad OUT: `n_fields * dim` gradient slabs, `a * dim + c` layout.
 * \param lap OUT: one Laplacian slab per field.
 */
void spectral_derivatives(const alouette::SpectralGrid& grid,
                          alouette::FftBackend& fft,
                          const std::vector<alouette::Field<double>>& u,
                          std::vector<alouette::Field<double>>& grad,
                          std::vector<alouette::Field<double>>& lap) {
  constexpr int kDim = 2;
  const int nx = u[0].extent(0);
  const int ny = u[0].extent(1);
  const int nz = u[0].extent(2);
  alouette::Field<std::complex<double>> uhat("uhat", nx, ny, nz);
  alouette::Field<std::complex<double>> work("work", nx, ny, nz);
  for (std::size_t a = 0; a < u.size(); ++a) {
    fft.forward(u[a].data(), uhat.data());
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double k2 = grid.ksq(i, j, k);
          work.host(i, j, k) =
              std::complex<double>(-k2, 0.0) * uhat.host(i, j, k);
        }
      }
    }
    fft.inverse(work.data(), lap[a].data());
    for (int c = 0; c < kDim; ++c) {
      for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
          for (int i = 0; i < nx; ++i) {
            const double kc = (c == 0) ? grid.kx_at(i) : grid.ky_at(j);
            work.host(i, j, k) =
                std::complex<double>(0.0, kc) * uhat.host(i, j, k);
          }
        }
      }
      fft.inverse(work.data(),
                  grad[a * static_cast<std::size_t>(kDim) +
                       static_cast<std::size_t>(c)].data());
    }
  }
}

/**
 * \brief The signed amplitude of the `cos(k x)` mode of a field.
 *
 * `2 <f cos(x)>`: for `f = mean + A cos(x)` this is exactly `A`, and it is
 * SIGNED, so an amplification that changes sign (a large `dt`) is visible.
 *
 * \param f The field.
 * \param grid The solver's grid (the coordinates are global).
 * \return The signed amplitude.
 */
double cosine_amplitude(const alouette::Field<double>& f,
                        const alouette::SpectralGrid& grid) {
  KahanSum local;
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      const double x = static_cast<double>(grid.ox0 + i) * grid.dx;
      local.add(f.host(i, j) * std::cos(x));
    }
  }
  return 2.0 * global_sum(local.value()) / cell_count(grid);
}

/// A `c(phi)` weight field, from the model's public callable.
void fill_weight(const alouette::PoreMigration& model,
                 const alouette::Field<double>& phi,
                 alouette::Field<double>& weight) {
  for (int j = 0; j < phi.extent(1); ++j) {
    for (int i = 0; i < phi.extent(0); ++i) {
      weight.host(i, j) = model.heat_capacity(phi.host(i, j));
    }
  }
}

/// Forward declaration: the laminate profile is defined with the G5 leg below
/// and used by the refusal fixture's conduction state.
double laminate_phi(double y, double ly, double eps);

// ===========================================================================
// LEG 1: the thermal kernels against hand transcriptions
// ===========================================================================

/// One cell of the leg-1 fixture, with every derivative the kernels read.
struct KernelCell {
  double phi;      ///< Order parameter.
  double T;        ///< Periodic temperature.
  double rho;      ///< Concentration.
  double dphi_dx;  ///< d phi / d x.
  double dphi_dy;  ///< d phi / d y.
  double gT_x;     ///< d T / d x.
  double gT_y;     ///< d T / d y.
  double grho_x;   ///< d rho / d x.
  double grho_y;   ///< d rho / d y.
  double lap_phi;  ///< lap phi.
  double lap_T;    ///< lap T.
  double lap_rho;  ///< lap rho.
};

/**
 * \brief The leg-1 state: crossed `phi`/`T`/`rho` ramps with a live departure.
 *
 * `phi` crosses `-0.05` and `1.05` (the clamp teeth), `T` carries two modes so
 * the pointwise rate is genuinely 2D, and `rho` is `rho_eq + perturbation` so
 * the departure `psi - psi_eq` is O(1) at the interface (where `T chi` is not
 * tiny) while the bulk phases stay on their own branches (their `p' = 0` is
 * what keeps `rho_phi` finite there).
 *
 * \param x The x coordinate (0..2 pi).
 * \param y The y coordinate (0..2 pi), the held-gradient axis.
 * \return The cell's values and derivatives.
 */
KernelCell kernel_state(double x, double y) {
  const Thermo c = nondim_thermo();
  KernelCell s{};
  const double cx = std::cos(x);
  const double sx = std::sin(x);
  const double c2x = std::cos(2.0 * x);
  const double s2x = std::sin(2.0 * x);
  const double cy = std::cos(y);
  const double sy = std::sin(y);
  s.phi = 0.5 + 0.55 * cx + 0.05 * sy;
  s.T = 1.2 + 0.35 * cy + 0.15 * c2x;
  const double pert = 0.10 * c2x * sy;
  s.rho = rho_eq_of(c, s.phi, s.T) + pert;
  s.dphi_dx = -0.55 * sx;
  s.dphi_dy = 0.05 * cy;
  s.gT_x = -0.30 * s2x;
  s.gT_y = -0.35 * sy;
  const double dreq_dphi = drho_eq_dphi_of(c, s.phi, s.T);
  const double dreq_dT = drho_eq_dT_of(c, s.phi, s.T);
  s.grho_x = dreq_dphi * s.dphi_dx + dreq_dT * s.gT_x - 0.20 * s2x * sy;
  s.grho_y = dreq_dphi * s.dphi_dy + dreq_dT * s.gT_y + 0.10 * c2x * cy;
  s.lap_phi = -0.55 * cx - 0.05 * sy;
  s.lap_T = -0.35 * cy - 0.60 * c2x;
  // lap[rho_eq(phi,T)] by the full chain rule, then the perturbation's own.
  const double dreq_phiphi =
      ppp_clamped_of(s.phi) * (c.rhos_tilde - rv_of(c, s.T));
  const double dreq_phiT = -pp_clamped_of(s.phi) * drv_of(c, s.T);
  const double dreq_TT =
      (1.0 - p_clamped_of(s.phi)) * rv_second_of(c, s.T);
  const double grad_phi_sq = s.dphi_dx * s.dphi_dx + s.dphi_dy * s.dphi_dy;
  const double grad_T_sq = s.gT_x * s.gT_x + s.gT_y * s.gT_y;
  const double dot = s.dphi_dx * s.gT_x + s.dphi_dy * s.gT_y;
  const double lap_rho_eq = dreq_dphi * s.lap_phi +
                            dreq_phiphi * grad_phi_sq +
                            2.0 * dreq_phiT * dot + dreq_dT * s.lap_T +
                            dreq_TT * grad_T_sq;
  s.lap_rho = lap_rho_eq - 0.50 * c2x * sy;
  return s;
}

/**
 * \brief Run one kernel fixture and compare against the transcriptions.
 *
 * Fixture A is the live-kinetics configuration (`mobility > 0`,
 * `diffusivity_vapor > 0`, `E = 0`); fixture B is the conduction-only one
 * (`mobility = diffusivity_vapor = 0`, the held gradient). Both use `xi = 2`
 * and unequal capacities, and the state crosses `phi = -0.05` and `1.05`.
 *
 * \param label The GOLD label prefix.
 * \param params The fixture's model parameters.
 * \param gradient The held gradient (0 disables the `E` term).
 */
void run_kernel_fixture(const char* label,
                        const alouette::PoreMigrationParams& params,
                        double gradient) {
  constexpr int N = 32;
  constexpr double kSentinel = 12345.0;
  const alouette::SpectralGrid grid(N, N, kTwoPi, kTwoPi);
  alouette::PoreMigration model(params);
  if (params.imposed_gradient != 0.0) {
    set_serial_geometry(model, N, kTwoPi);
  }
  const Thermo c = nondim_thermo();

  alouette::Field<double> phi_f("phi", N, N, 1);
  alouette::Field<double> T_f("T", N, N, 1);
  alouette::Field<double> rho_f("rho", N, N, 1);
  std::vector<alouette::Field<double>> grad;
  for (int a = 0; a < kFields; ++a) {
    for (int axis = 0; axis < 2; ++axis) {
      grad.emplace_back("grad", N, N, 1);
    }
  }
  std::vector<alouette::Field<double>> lap;
  for (int a = 0; a < kFields; ++a) {
    lap.emplace_back("lap", N, N, 1);
  }

  std::vector<double> n1_ref(static_cast<std::size_t>(N) * N);
  std::vector<double> n2_ref(static_cast<std::size_t>(N) * N);
  std::vector<double> jx_ref(static_cast<std::size_t>(N) * N);
  std::vector<double> jy_ref(static_cast<std::size_t>(N) * N);
  std::vector<double> jy_no_e(static_cast<std::size_t>(N) * N);

  double max_n1 = 0.0;
  double max_n2 = 0.0;
  double max_j = 0.0;
  double max_corr = 0.0;
  double max_latent = 0.0;
  double max_thermal = 0.0;
  double max_rho_t = 0.0;
  double max_rho_t_minus_theta = 0.0;
  double max_e_shift = 0.0;

  const double kappa_s = params.kappa_s;
  const double kappa_g = params.kappa_g;
  const double cp_s = params.cp_s;
  const double cp_g = params.cp_g;
  const double xi = params.xi;
  const double mobility = params.mobility;
  const double rhos = params.rhos;
  const double latent_scale = xi * params.rhos_tilde;
  const double d_ref = params.reference_diffusivity_rho < 0.0
                           ? 0.5 * xi * params.diffusivity_vapor
                           : params.reference_diffusivity_rho;
  const double a_t = params.reference_diffusivity_T < 0.0
                         ? 0.5 * (kappa_s * xi / cp_s + kappa_g * xi / cp_g)
                         : params.reference_diffusivity_T;
  const double omega = 12.0 * params.sigma / params.thickness;
  const double lambda = 1.5 * params.sigma * params.thickness;

  for (int j = 0; j < N; ++j) {
    const double y = static_cast<double>(j) * grid.dy;
    for (int i = 0; i < N; ++i) {
      const double x = static_cast<double>(i) * grid.dx;
      const KernelCell s = kernel_state(x, y);
      phi_f.host(i, j) = s.phi;
      T_f.host(i, j) = s.T;
      rho_f.host(i, j) = s.rho;
      grad[0 * 2 + 0].host(i, j) = s.dphi_dx;
      grad[0 * 2 + 1].host(i, j) = s.dphi_dy;
      grad[1 * 2 + 0].host(i, j) = s.gT_x;
      grad[1 * 2 + 1].host(i, j) = s.gT_y;
      grad[2 * 2 + 0].host(i, j) = s.grho_x;
      grad[2 * 2 + 1].host(i, j) = s.grho_y;
      lap[0].host(i, j) = s.lap_phi;
      lap[1].host(i, j) = s.lap_T;
      lap[2].host(i, j) = s.lap_rho;

      const double p_cl = p_clamped_of(s.phi);
      const double pp_cl = pp_clamped_of(s.phi);
      const double kcond = (p_cl * kappa_s + (1.0 - p_cl) * kappa_g) * xi;
      const double cp = p_cl * cp_s + (1.0 - p_cl) * cp_g;
      const double e_y = -gradient;
      const double F_x = kcond * s.gT_x;
      const double F_y = kcond * (s.gT_y + e_y);
      const double dcdphi = pp_cl * (cp_s - cp_g);
      const double corr =
          (F_x * dcdphi * s.dphi_dx + F_y * dcdphi * s.dphi_dy) / (cp * cp);
      // The model's thermodynamic temperature: Theta in the held-gradient
      // configuration (field 1 is T_periodic there), the field itself in the
      // free one. The gate must feed the thermodynamics the SAME temperature
      // the kernel forms, or it would measure a different functional.
      const double theta = s.T - gradient * (y - 0.5 * kTwoPi);
      const double psi = psi_of_test(c, s.phi, s.rho, theta);
      const double n0 = -mobility * (2.0 * omega * s.phi * (1.0 - s.phi) *
                                     (1.0 - 2.0 * s.phi)) +
                        mobility * pp_of(s.phi) * rhos * theta *
                            (psi - psi_eq_of(c, theta));
      const double rate_phi_full = n0 + mobility * lambda * s.lap_phi;
      const double latent = params.evap_enthalpy * latent_scale *
                            pp_of(s.phi) * rate_phi_full;
      const double n1 = -a_t * s.lap_T + corr + latent / cp;
      const double dkdphi = pp_cl * (kappa_s - kappa_g) * xi;
      const double div_F_point = kcond * s.lap_T +
                                 dkdphi * s.dphi_dx * s.gT_x +
                                 dkdphi * s.dphi_dy * (s.gT_y + e_y);
      const double rate_T_full = (div_F_point + latent) / cp;
      const double jx = F_x / cp;
      const double jy = F_y / cp;

      const double rho_phi_full =
          drho_eq_dphi_of(c, s.phi, theta) +
          theta * (psi - psi_eq_of(c, theta)) * dchi_dphi_of(c, s.phi, theta);
      const double b = pp_of(s.phi) * latent_scale;
      const double rho_t = rho_T_test(c, s.phi, s.rho, theta);
      const double theta_ref_value = theta_ref_direct(c, s.phi, psi, theta);
      const double thermal = (rho_t - theta_ref_value) * rate_T_full;
      const double n2 = -d_ref * s.lap_rho +
                        (rho_phi_full - b) * rate_phi_full + thermal;

      const std::size_t index = static_cast<std::size_t>(j) * N + i;
      n1_ref[index] = n1;
      n2_ref[index] = n2;
      jx_ref[index] = jx;
      jy_ref[index] = jy;
      jy_no_e[index] = kcond * s.gT_y / cp;

      max_n1 = std::max(max_n1, std::abs(n1));
      max_n2 = std::max(max_n2, std::abs(n2));
      max_j = std::max(max_j, std::max(std::abs(jx), std::abs(jy)));
      max_corr = std::max(max_corr, std::abs(corr));
      max_latent = std::max(max_latent, std::abs(latent / cp));
      max_thermal = std::max(max_thermal, std::abs(thermal));
      max_rho_t = std::max(max_rho_t, std::abs(rho_t));
      max_rho_t_minus_theta =
          std::max(max_rho_t_minus_theta,
                   std::abs(rho_t - theta_ref_value));
      max_e_shift = std::max(max_e_shift, std::abs(jy - jy_no_e[index]));
    }
  }

  alouette::FieldDerivatives derivs;
  derivs.n_fields = kFields;
  derivs.dim = 2;
  for (alouette::Field<double>& f : grad) {
    derivs.grad.push_back(std::cref(f));
  }
  for (alouette::Field<double>& f : lap) {
    derivs.lap.push_back(std::cref(f));
  }
  alouette::ConstFields us{std::cref(phi_f), std::cref(T_f), std::cref(rho_f)};

  alouette::Field<double> n0("N_phi", N, N, 1);
  alouette::Field<double> n1("N_T", N, N, 1);
  alouette::Field<double> n2("N_rho", N, N, 1);
  alouette::Fields ns{std::ref(n0), std::ref(n1), std::ref(n2)};

  std::vector<alouette::Field<double>> flux;
  for (int a = 0; a < kFields; ++a) {
    for (int axis = 0; axis < 2; ++axis) {
      flux.emplace_back("J", N, N, 1);
      for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
          flux.back().host(i, j) = kSentinel;
        }
      }
    }
  }
  alouette::Fields js;
  for (alouette::Field<double>& f : flux) {
    js.push_back(std::ref(f));
  }

  model.explicit_rhs(us, derivs, ns);
  model.flux_density(us, derivs, js);

  double err_n1 = 0.0;
  double err_n2 = 0.0;
  double err_j = 0.0;
  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < N; ++i) {
      const std::size_t index = static_cast<std::size_t>(j) * N + i;
      err_n1 = std::max(err_n1, std::abs(n1.host(i, j) - n1_ref[index]));
      err_n2 = std::max(err_n2, std::abs(n2.host(i, j) - n2_ref[index]));
      err_j = std::max(err_j, std::abs(flux[1 * 2 + 0].host(i, j) -
                                       jx_ref[index]));
      err_j = std::max(err_j, std::abs(flux[1 * 2 + 1].host(i, j) -
                                       jy_ref[index]));
    }
  }

  char name[192];
  std::snprintf(name, sizeof name, "pore_migration.thermal.kernel.%s.N_T",
                label);
  failures += gold::check_le(name, err_n1 / std::max(max_n1, kTiny), 1e-13);
  std::snprintf(name, sizeof name, "pore_migration.thermal.kernel.%s.N_rho",
                label);
  failures += gold::check_le(name, err_n2 / std::max(max_n2, kTiny), 1e-13);
  std::snprintf(name, sizeof name, "pore_migration.thermal.kernel.%s.J", label);
  failures += gold::check_le(name, err_j / std::max(max_j, kTiny), 1e-13);
  std::snprintf(name, sizeof name, "pore_migration.thermal.kernel.%s.scale_N_T",
                label);
  gold::record(name, max_n1);
  std::snprintf(name, sizeof name,
                "pore_migration.thermal.kernel.%s.scale_N_rho", label);
  gold::record(name, max_n2);
  std::snprintf(name, sizeof name, "pore_migration.thermal.kernel.%s.scale_J",
                label);
  gold::record(name, max_j);

  // Teeth: each term must move its target by at least one percent. The shares
  // are RECORDED so a fixture that made a term negligible cannot pass silently.
  std::snprintf(name, sizeof name,
                "pore_migration.thermal.kernel.%s.share_capacity_gradient",
                label);
  gold::record(name, max_corr / std::max(max_n1, kTiny));
  std::snprintf(name, sizeof name,
                "pore_migration.thermal.kernel.%s.share_latent", label);
  gold::record(name, max_latent / std::max(max_n1, kTiny));
  std::snprintf(name, sizeof name,
                "pore_migration.thermal.kernel.%s.share_thermal_source",
                label);
  gold::record(name, max_thermal / std::max(max_n2, kTiny));
  std::snprintf(name, sizeof name,
                "pore_migration.thermal.kernel.%s.rho_T_vs_theta_ref", label);
  gold::record(name, max_rho_t_minus_theta / std::max(max_rho_t, kTiny));
  if (gradient != 0.0) {
    std::snprintf(name, sizeof name,
                  "pore_migration.thermal.kernel.%s.share_E_in_flux", label);
    gold::record(name, max_e_shift / std::max(max_j, kTiny));
  }

  check_true("teeth: the (F.grad c)/c^2 correction moves N_T by >= 1%",
             max_corr >= 1e-2 * max_n1);
  // Fixture B freezes the kinetics (mobility = 0), so its latent source is
  // identically zero by construction; the tooth belongs to fixture A.
  if (mobility > 0.0) {
    check_true("teeth: the latent source moves N_T by >= 1%",
               max_latent >= 1e-2 * max_n1);
  }
  check_true("teeth: (rho_T - theta_ref) d_t T moves N_rho by >= 1%",
             max_thermal >= 1e-2 * max_n2);
  check_true("teeth: rho_T and theta_ref differ by more than 10%",
             max_rho_t_minus_theta >= 0.10 * max_rho_t);
  if (gradient != 0.0) {
    check_true("teeth: the E term moves the flux by >= 1%",
               max_e_shift >= 1e-2 * max_j);
  }

  // The order parameter owns no flux slab (fields 1 and 2 both do now: the
  // thermal flux and the concentration flux). Its slabs must be left
  // untouched (Model::flux_density's contract).
  bool untouched = true;
  for (int a : {0}) {
    for (int axis = 0; axis < 2; ++axis) {
      const alouette::Field<double>& f = flux[a * 2 + axis];
      for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
          if (f.host(i, j) != kSentinel) {
            untouched = false;
          }
        }
      }
    }
  }
  check_true("the non-opting flux slabs are left untouched", untouched);
}

void gate_kernel() {
  std::printf("CASE pore_migration.thermal_kernel\n");

  // Fixture A: live kinetics, E = 0. `mobility` is small enough that the phi
  // source does not swamp the thermal one in N_2, and large enough that the
  // latent source is a percent of N_T; both shares are recorded, so the choice
  // is visible.
  alouette::PoreMigrationParams live =
      alouette::PoreMigration::nondim_parameters();
  live.evolve_temperature = true;
  live.mobility = 1.3e-1;
  live.diffusivity_vapor = 1.0;
  live.xi = 2.0;
  live.cp_s = 3.0;
  live.cp_g = 0.5;
  live.imposed_gradient = 0.0;
  run_kernel_fixture("live", live, 0.0);

  // Fixture B: the conduction-only configuration (the refusals' allowed set),
  // with the held gradient. The capacity-gradient correction is nonzero because
  // cp_s != cp_g.
  alouette::PoreMigrationParams cond =
      alouette::PoreMigration::nondim_parameters();
  cond.evolve_temperature = true;
  cond.mobility = 0.0;
  cond.diffusivity_vapor = 0.0;
  cond.xi = 2.0;
  cond.cp_s = 3.0;
  cond.cp_g = 0.5;
  cond.imposed_gradient = 0.05;
  run_kernel_fixture("conduction", cond, 0.05);

  // ---- theta_ref against BOTH transcriptions, and its two forms ------------
  {
    const alouette::PoreMigrationParams p =
        alouette::PoreMigration::nondim_parameters();
    const alouette::PoreMigration model(p);
    const Thermo c = nondim_thermo();
    double worst_model = 0.0;
    double worst_forms = 0.0;
    for (double phi : {-0.05, 0.2, 0.5, 0.9, 1.05}) {
      for (double T : {0.8, 1.2}) {
        for (double departure : {0.0, 0.5, 2.0}) {
          const double psi = psi_eq_of(c, T) + departure;
          const double direct = theta_ref_direct(c, phi, psi, T);
          const double cancelling = theta_ref_cancelling(c, phi, psi, T);
          const double model_value = model.theta_ref(phi, psi, T);
          worst_model = std::max(
              worst_model, std::abs(model_value - direct) /
                               std::max(std::abs(direct), 1e-12));
          worst_forms = std::max(
              worst_forms, std::abs(direct - cancelling) /
                               std::max(std::abs(direct), 1e-12));
        }
      }
    }
    failures += gold::check_le(
        "pore_migration.thermal.kernel.theta_ref_vs_source", worst_model,
        1e-13);
    failures += gold::check_le(
        "pore_migration.thermal.kernel.theta_ref_two_forms", worst_forms,
        1e-12);
  }

  // ---- rho_T against a central difference at fixed (phi, psi) -------------
  {
    const alouette::PoreMigrationParams p =
        alouette::PoreMigration::nondim_parameters();
    const alouette::PoreMigration model(p);
    const Thermo c = nondim_thermo();
    constexpr double kH = 1.0e-5;
    double worst = 0.0;
    for (double phi : {0.05, 0.2, 0.5, 0.8, 0.95}) {
      for (double departure : {-1.0, 0.0, 0.5, 2.0}) {
        const double T0 = 1.0;
        const double psi0 = psi_eq_of(c, T0) + departure;
        const double rho0 = rho_of_test(c, phi, psi0, T0);
        const double fd = (rho_of_test(c, phi, psi0, T0 + kH) -
                           rho_of_test(c, phi, psi0, T0 - kH)) /
                          (2.0 * kH);
        const double analytic = model.rho_T(phi, rho0, T0);
        worst = std::max(worst, std::abs(fd - analytic) /
                                    std::max(std::abs(analytic), 1e-12));
      }
    }
    failures += gold::check_le(
        "pore_migration.thermal.kernel.rho_T_finite_difference", worst, 1e-6);
  }

  // ---- the property interpolations' clamp teeth ---------------------------
  // On the FIXTURE's set (xi = 2, unequal capacities), where the clamp has
  // teeth: at phi = -0.05 the clamped fraction is 0, at 1.05 it is 1.
  {
    alouette::PoreMigrationParams p =
        alouette::PoreMigration::nondim_parameters();
    p.xi = 2.0;
    p.cp_s = 3.0;
    p.cp_g = 0.5;
    const alouette::PoreMigration model(p);
    const double xi = p.xi;
    failures += gold::check("pore_migration.thermal.kernel.k_clamped_gas",
                            model.conductivity(-0.05), p.kappa_g * xi, 1e-15);
    failures += gold::check("pore_migration.thermal.kernel.k_clamped_solid",
                            model.conductivity(1.05), p.kappa_s * xi, 1e-15);
    failures += gold::check("pore_migration.thermal.kernel.c_clamped_gas",
                            model.heat_capacity(-0.05), p.cp_g, 1e-15);
    failures += gold::check("pore_migration.thermal.kernel.c_clamped_solid",
                            model.heat_capacity(1.05), p.cp_s, 1e-15);
    failures += gold::check(
        "pore_migration.thermal.kernel.k_interface", model.conductivity(0.5),
        0.5 * (p.kappa_s + p.kappa_g) * xi, 1e-14);
    failures += gold::check(
        "pore_migration.thermal.kernel.c_interface", model.heat_capacity(0.5),
        0.5 * (p.cp_s + p.cp_g), 1e-14);
  }

  // ---- the evolving path's finiteness refusals ---------------------------
  // Finite PARAMETERS can still produce a non-finite COMPUTED quantity. Two
  // paths, each refused where it is detected:
  //  (a) the reference diffusivity A_T overflows (a subnormal capacity divides
  //      to infinity) -> refused in linear_symbol, before any mode is written;
  //  (b) A_T is finite (an explicit override) but the density's k/c overflows
  //      -> refused by the cell loop through the collective guard;
  //  (c) same, on the FLUX (the conduction-only configuration with a held
  //      gradient: the latent source is identically zero, so the flux is the
  //      first overflow).
  {
    alouette::PoreMigrationParams q =
        alouette::PoreMigration::nondim_parameters();
    q.evolve_temperature = true;
    q.mobility = 0.0;
    q.diffusivity_vapor = 0.0;
    q.cp_s = 1.0;
    q.cp_g = 1.0e-320;  // k_g*xi/cp_g overflows: A_T = inf
    const alouette::PoreMigration model(q);
    bool threw = false;
    try {
      const alouette::SpectralGrid grid(8, 8, kTwoPi, kTwoPi);
      alouette::StabilizedSemiImplicit solver(grid, model, 1.0e-3);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check_true("refusal: a non-finite A_T is refused at the symbol", threw);
  }
  {
    alouette::PoreMigrationParams q =
        alouette::PoreMigration::nondim_parameters();
    q.evolve_temperature = true;
    q.mobility = 1.0;  // live kinetics: the latent source is nonzero
    q.diffusivity_vapor = 1.0;
    q.cp_s = 1.0;
    q.cp_g = 1.0e-320;
    q.reference_diffusivity_T = 1.0;  // finite override: the symbol is fine
    const alouette::PoreMigration model(q);
    const alouette::SpectralGrid grid(8, 8, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit solver(grid, model, 1.0e-3);
    for (int j = 0; j < solver.field(0).extent(1); ++j) {
      for (int i = 0; i < solver.field(0).extent(0); ++i) {
        const double x = static_cast<double>(solver.local_x0() + i) * grid.dx;
        const double phi_value = -0.1 + 0.2 * std::cos(x);  // p = 0 region
        solver.field(0).host(i, j) = phi_value;
        solver.field(1).host(i, j) = 1.0;
        solver.field(2).host(i, j) = model.rho_eq(phi_value, 1.0);
      }
    }
    bool threw = false;
    try {
      solver.step();
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check_true("refusal: a non-finite computed density refuses the cell",
               threw);
  }
  {
    // ISOLATED flux guard: `flux_density` is called DIRECTLY on a finite
    // hand-built state, so the density path never runs and the exception can
    // only come from the temperature-flux guard. (A full solver step would not
    // prove that: with a subnormal capacity the capacity correction can divide
    // 0/0 in the density first, and the flux loop would never be reached.)
    alouette::PoreMigrationParams q =
        alouette::PoreMigration::nondim_parameters();
    q.evolve_temperature = true;
    q.mobility = 0.0;
    q.diffusivity_vapor = 0.0;
    q.imposed_gradient = 0.05;  // conduction-only, with a held gradient
    q.cp_s = 1.0;
    q.cp_g = 1.0e-320;  // subnormal: k_g/cp_g is infinite
    q.reference_diffusivity_T = 1.0;
    constexpr int N = 8;
    alouette::PoreMigration model(q);
    // The held-gradient fixture now needs the caller-owned layout; a SMALL
    // gradient (0.05, not 1.0) keeps Theta positive across the box so the
    // flux overflow, not the positivity guard, is the first refusal.
    set_serial_geometry(model, N, kTwoPi);
    alouette::Field<double> phi_f("phi", N, N, 1);
    alouette::Field<double> T_f("T", N, N, 1);
    alouette::Field<double> rho_f("rho", N, N, 1);
    std::vector<alouette::Field<double>> grad;
    for (int a = 0; a < kFields; ++a) {
      for (int c = 0; c < 2; ++c) grad.emplace_back("grad", N, N, 1);
    }
    std::vector<alouette::Field<double>> lap;
    for (int a = 0; a < kFields; ++a) lap.emplace_back("lap", N, N, 1);
    for (int j = 0; j < N; ++j) {
      for (int i = 0; i < N; ++i) {
        // p = 0 everywhere (phi <= 0), so c(phi) = cp_g: subnormal.
        phi_f.host(i, j) = -0.1;
        T_f.host(i, j) = 1.0;
        rho_f.host(i, j) = 0.3;
        // A nonzero dT/dy: J_y = (k_g/cp_g) * dT/dy overflows.
        grad[1 * 2 + 1].host(i, j) = 0.1;
      }
    }
    alouette::FieldDerivatives derivs;
    derivs.n_fields = kFields;
    derivs.dim = 2;
    for (alouette::Field<double>& f : grad) {
      derivs.grad.push_back(std::cref(f));
    }
    for (alouette::Field<double>& f : lap) {
      derivs.lap.push_back(std::cref(f));
    }
    alouette::ConstFields us{std::cref(phi_f), std::cref(T_f),
                             std::cref(rho_f)};
    std::vector<alouette::Field<double>> flux;
    for (int a = 0; a < kFields; ++a) {
      for (int c = 0; c < 2; ++c) flux.emplace_back("J", N, N, 1);
    }
    alouette::Fields js;
    for (alouette::Field<double>& f : flux) js.push_back(std::ref(f));
    bool threw = false;
    try {
      model.flux_density(us, derivs, js);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check_true("refusal: a non-finite computed thermal flux refuses the cell",
               threw);
  }
  std::printf("\n");
}

// ===========================================================================
// LEG 2: the scheme's amplification and its first-order convergence
// ===========================================================================

void gate_scheme() {
  std::printf("CASE pore_migration.thermal_scheme\n");
  constexpr int N = 64;
  constexpr double kAmplitude = 0.05;
  constexpr double kTMean = 1.0;
  const alouette::SpectralGrid grid(N, N, kTwoPi, kTwoPi);

  alouette::PoreMigrationParams params =
      alouette::PoreMigration::nondim_parameters();
  params.evolve_temperature = true;
  params.mobility = 0.0;
  params.diffusivity_vapor = 0.0;
  params.cp_s = 2.0;
  params.cp_g = 1.0;
  params.xi = 2.0;
  const alouette::PoreMigration model(params);

  const double k_s = params.kappa_s * params.xi;
  const double k_g = params.kappa_g * params.xi;
  const double a_solid = k_s / params.cp_s;
  const double a_gas = k_g / params.cp_g;
  const double a_t = 0.5 * (k_s / params.cp_s + k_g / params.cp_g);
  gold::record("pore_migration.thermal.scheme.a_solid", a_solid);
  gold::record("pore_migration.thermal.scheme.a_gas", a_gas);
  gold::record("pore_migration.thermal.scheme.A", a_t);

  const auto make_solver = [&](double phi_value, double dt) {
    auto solver =
        std::make_unique<alouette::StabilizedSemiImplicit>(grid, model, dt);
    for (int j = 0; j < solver->field(0).extent(1); ++j) {
      for (int i = 0; i < solver->field(0).extent(0); ++i) {
        const double x =
            static_cast<double>(solver->local_x0() + i) * grid.dx;
        const double T = kTMean + kAmplitude * std::cos(x);
        solver->field(0).host(i, j) = phi_value;
        solver->field(1).host(i, j) = T;
        solver->field(2).host(i, j) = model.rho_eq(phi_value, T);
      }
    }
    return solver;
  };

  // ---- the signed one-step amplification, both phases, several dt ---------
  for (double phi_value : {0.0, 1.0}) {
    const double a = (phi_value == 0.0) ? a_gas : a_solid;
    const char* phase = (phi_value == 0.0) ? "gas" : "solid";
    for (double dt : {1.0e-3, 1.0e-1, 1.0, 1.0e2, 1.0e3}) {
      auto solver = make_solver(phi_value, dt);
      solver->step();
      const double measured = cosine_amplitude(solver->field(1), grid);
      const double r = (1.0 - dt * (a - a_t)) / (1.0 + dt * a_t);
      char name[192];
      std::snprintf(name, sizeof name,
                    "pore_migration.thermal.scheme.R_%s_dt%.0e", phase, dt);
      failures += gold::check(name, measured / kAmplitude, r, 1e-12);
      std::snprintf(name, sizeof name,
                    "pore_migration.thermal.scheme.absR_%s_dt%.0e", phase, dt);
      failures += gold::check_le(name, std::abs(r), 1.0);
    }
  }

  // ---- first-order convergence at a common final time ---------------------
  // The reference is the CONTINUUM amplitude exp(-a k^2 t_f) (the scheme is
  // consistent, so the dt sequence must approach it at first order). The
  // numerical-vs-continuum RATIO is RECORDED, never bounded above: backward
  // Euler decays slower than the exact exponential, so that ratio legitimately
  // exceeds 1.
  constexpr double kFinalTime = 0.05;
  constexpr double kBaseDt = 1.0e-3;
  constexpr double kOrderBandLo = 0.8;
  constexpr double kOrderBandHi = 1.2;
  for (double phi_value : {0.0, 1.0}) {
    const double a = (phi_value == 0.0) ? a_gas : a_solid;
    const char* phase = (phi_value == 0.0) ? "gas" : "solid";
    const double exact = kAmplitude * std::exp(-a * kFinalTime);
    double errors[3] = {0.0, 0.0, 0.0};
    double amps[3] = {0.0, 0.0, 0.0};
    for (int level = 0; level < 3; ++level) {
      const double dt = kBaseDt / std::pow(2.0, level);
      const int steps = static_cast<int>(std::lround(kFinalTime / dt));
      auto solver = make_solver(phi_value, dt);
      for (int n = 0; n < steps; ++n) {
        solver->step();
      }
      amps[level] = cosine_amplitude(solver->field(1), grid);
      errors[level] = std::abs(amps[level] - exact);
    }
    char name[192];
    std::snprintf(name, sizeof name,
                  "pore_migration.thermal.scheme.ratio_%s_dt", phase);
    gold::record(name, amps[0] / exact);
    std::snprintf(name, sizeof name,
                  "pore_migration.thermal.scheme.error_%s_dt", phase);
    gold::record(name, errors[0]);
    std::snprintf(name, sizeof name,
                  "pore_migration.thermal.scheme.error_%s_dt_half", phase);
    gold::record(name, errors[1]);
    std::snprintf(name, sizeof name,
                  "pore_migration.thermal.scheme.error_%s_dt_quarter", phase);
    gold::record(name, errors[2]);
    const double order1 = std::log2(errors[0] / errors[1]);
    const double order2 = std::log2(errors[1] / errors[2]);
    std::snprintf(name, sizeof name,
                  "pore_migration.thermal.scheme.order_%s_1", phase);
    gold::record(name, order1);
    std::snprintf(name, sizeof name,
                  "pore_migration.thermal.scheme.order_%s_2", phase);
    gold::record(name, order2);
    check_true("first order: e(dt)/e(dt/2) ratio in [0.8, 1.2]",
               order1 >= kOrderBandLo && order1 <= kOrderBandHi);
    check_true("first order: e(dt/2)/e(dt/4) ratio in [0.8, 1.2]",
               order2 >= kOrderBandLo && order2 <= kOrderBandHi);
  }
  std::printf("\n");
}

// ===========================================================================
// LEG 3: G5 proper, the quasi-steady conduction
// ===========================================================================

/// The solid-gas-solid laminate: phi = 1 outside, 0 in the central gas half.
double laminate_phi(double y, double ly, double eps) {
  const double y1 = 0.25 * ly;
  const double y2 = 0.75 * ly;
  const double s1 = 0.5 * (1.0 + std::tanh(2.0 * (y - y1) / eps));
  const double s2 = 0.5 * (1.0 + std::tanh(2.0 * (y - y2) / eps));
  return 1.0 - s1 + s2;
}

/// The physical temperature Theta = T_periodic - G (y - Ly/2).
double theta_of(double T, double y, double ly, double gradient) {
  return T - gradient * (y - 0.5 * ly);
}

/**
 * \brief Least-squares slope of Theta over a y window and an x window.
 *
 * The x window is explicit because the two uses need different statistics: the
 * SLAB is uniform in x (so the full box averages the discretisation noise
 * down), while the PORE's diagnostic is the AXIAL slope through the pore's
 * centre -- averaging every x column would measure an x-averaged strip, not
 * the line through the inclusion.
 *
 * \param T The temperature field.
 * \param grid The solver's grid.
 * \param gradient The held gradient (`E = (0, -gradient, 0)`).
 * \param lo The window's lower y.
 * \param hi The window's upper y.
 * \param x_lo The window's lower x.
 * \param x_hi The window's upper x.
 * \return The fitted d Theta/d y.
 */
double fit_theta_slope(const alouette::Field<double>& T,
                       const alouette::SpectralGrid& grid, double gradient,
                       double lo, double hi, double x_lo, double x_hi) {
  double s_x = 0.0;
  double s_xx = 0.0;
  double s_f = 0.0;
  double s_xf = 0.0;
  long n = 0;
  for (int j = 0; j < T.extent(1); ++j) {
    const double y = static_cast<double>(grid.oy0 + j) * grid.dy;
    if (y < lo || y > hi) {
      continue;
    }
    for (int i = 0; i < T.extent(0); ++i) {
      const double x = static_cast<double>(grid.ox0 + i) * grid.dx;
      if (x < x_lo || x > x_hi) {
        continue;
      }
      const double theta = theta_of(T.host(i, j), y, grid.Ly, gradient);
      s_x += y;
      s_xx += y * y;
      s_f += theta;
      s_xf += y * theta;
      ++n;
    }
  }
  double sums[4] = {s_x, s_xx, s_f, s_xf};
  MPI_Allreduce(MPI_IN_PLACE, sums, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  long count = 0;
  MPI_Allreduce(&n, &count, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  const double count_d = static_cast<double>(count);
  const double denominator = count_d * sums[1] - sums[0] * sums[0];
  return (count_d * sums[3] - sums[0] * sums[2]) / denominator;
}

/**
 * \brief The physical flux `k(phi) d Theta/d y` on one grid row.
 * \param model The model (for the clamped conductivity).
 * \param T The temperature field.
 * \param phi The order parameter field.
 * \param grid The solver's grid.
 * \param gradient The held gradient.
 * \param j The local row index.
 * \param i The local COLUMN index (the axial line being measured).
 * \return The flux, from a second-order central difference in y.
 */
double row_flux(const alouette::PoreMigration& model,
                const alouette::Field<double>& T,
                const alouette::Field<double>& phi,
                const alouette::SpectralGrid& grid, double gradient, int j,
                int i) {
  const int jm = (j - 1 + T.extent(1)) % T.extent(1);
  const int jp = (j + 1) % T.extent(1);
  const double y = static_cast<double>(grid.oy0 + j) * grid.dy;
  const double dtheta_dy =
      (theta_of(T.host(i, jp), y + grid.dy, grid.Ly, gradient) -
       theta_of(T.host(i, jm), y - grid.dy, grid.Ly, gradient)) /
      (2.0 * grid.dy);
  return model.conductivity(phi.host(i, j)) * dtheta_dy;
}

/**
 * \brief Settle a slab-conduction fixture and measure its slopes.
 * \param label The GOLD label prefix.
 * \param n The grid points per axis.
 * \param p The model parameters (conduction-only).
 * \param dt The time step.
 * \param steps_settled OUT: the settling step count.
 * \param slope_solid OUT: the solid-window slope.
 * \param slope_gas OUT: the gas-window slope.
 * \param flux_variation OUT: the normalized flux variation near the interfaces.
 * \return The number of failed checks (the settling cap included).
 */
int run_slab_conduction(const char* label, int n,
                        const alouette::PoreMigrationParams& p, double dt,
                        long& steps_settled, double& slope_solid,
                        double& slope_gas, double& flux_variation) {
  int local_failures = 0;
  const alouette::SpectralGrid grid(n, n, kTwoPi, kTwoPi);
  alouette::PoreMigration model(p);
  // The slab fixture is the held-gradient (conduction-only) configuration, so
  // the model forms Theta from this SERIAL layout.
  set_serial_geometry(model, n, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, model, dt);

  const double eps = p.thickness;
  const double ly = grid.Ly;
  const double gradient = p.imposed_gradient;
  for (int j = 0; j < solver.field(0).extent(1); ++j) {
    const double y = static_cast<double>(solver.local_y0() + j) * grid.dy;
    const double phi = laminate_phi(y, ly, eps);
    for (int i = 0; i < solver.field(0).extent(0); ++i) {
      solver.field(0).host(i, j) = phi;
      solver.field(1).host(i, j) = p.temp_ref;  // uniform T_periodic
      solver.field(2).host(i, j) = model.rho_eq(phi, p.temp_ref);
    }
  }

  constexpr long kStepCap = 4000;
  // The settling tolerance. The spec's criterion is max|dT| < 1e-9 per step;
  // MEASURED at that value the doubled-time leg still moves the gas slope by
  // 2.50e-8, a quarter over the 2e-8 budget (the residual is a slow mode that
  // keeps decaying after the per-step test passes). One decade tighter keeps
  // the same criterion's shape and buys the doubled-time pin an 8x margin; the
  // cost is ~75 extra steps out of ~390.
  constexpr double kSettleTol = 1.0e-10;
  const int nx = solver.field(1).extent(0);
  const int ny = solver.field(1).extent(1);
  alouette::Field<double> previous("previous", nx, ny);
  steps_settled = 0;
  bool settled = false;
  double last_change = 0.0;
  for (long step = 1; step <= kStepCap; ++step) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        previous.host(i, j) = solver.field(1).host(i, j);
      }
    }
    solver.step();
    double local_change = 0.0;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        local_change = std::max(
            local_change,
            std::abs(solver.field(1).host(i, j) - previous.host(i, j)));
      }
    }
    last_change = global_max(local_change);
    if (last_change < kSettleTol) {
      steps_settled = step;
      settled = true;
      break;
    }
  }
  char name[192];
  std::snprintf(name, sizeof name,
                "pore_migration.conduction.%s.settle_steps", label);
  gold::record(name, static_cast<double>(steps_settled));
  // The cap is a FAILURE, loudly: a silently widened fixture would report a
  // slope fit on a transient.
  if (!settled) {
    std::fprintf(stderr,
                 "FAIL: %s did not settle within %ld steps (max|dT| = %.3e, "
                 "tol %.1e)\n",
                 label, kStepCap, last_change, kSettleTol);
    return local_failures + 1;
  }

  // The windows, each >= 3 eps from the nearest interface. The gas band is
  // half the box, so its middle third sits >= 3.5 eps from either interface.
  // The solid phase is TWO quarters that CONNECT ACROSS THE PERIODIC SEAM (no
  // interface at y = 0 / y = Ly), i.e. one solid band of width Ly/2, so the
  // distance from an interface reaches Ly/4 = 5.24 eps and a >= 3 eps window
  // exists: [0, Ly/4 - 3 eps] and [3Ly/4 + 3 eps, Ly]. At 3 eps the quintic
  // interpolation's conductivity deficit is ~2e-15 of k_s (at 1.75 eps it is
  // 5.44e-9, which is why the earlier middle-third windows were already
  // harmless -- but the >= 3 eps rule is what the fixture specifies).
  const double gas_lo = ly / 4.0 + (ly / 2.0) / 3.0;
  const double gas_hi = 3.0 * ly / 4.0 - (ly / 2.0) / 3.0;
  const double solid_lo_a = 0.0;
  const double solid_hi_a = ly / 4.0 - 3.0 * eps;
  const double solid_lo_b = 3.0 * ly / 4.0 + 3.0 * eps;
  const double solid_hi_b = ly;
  const auto solid_slope = [&]() {
    // Both solid windows carry the same slope by symmetry; the mean of the two
    // independent fits is the statistic, and their difference is recorded (it
    // checks the seam continuity to the fit's own noise).
    const double a = fit_theta_slope(solver.field(1), grid, gradient,
                                     solid_lo_a, solid_hi_a, 0.0, grid.Lx);
    const double b = fit_theta_slope(solver.field(1), grid, gradient,
                                     solid_lo_b, solid_hi_b, 0.0, grid.Lx);
    return std::pair<double, double>{0.5 * (a + b), std::abs(a - b)};
  };

  std::pair<double, double> solid = solid_slope();
  slope_gas = fit_theta_slope(solver.field(1), grid, gradient, gas_lo, gas_hi,
                              0.0, grid.Lx);
  slope_solid = solid.first;
  std::snprintf(name, sizeof name,
                "pore_migration.conduction.%s.solid_symmetry", label);
  gold::record(name, solid.second);

  // ---- the doubled-time leg: the slopes must not move ---------------------
  const long first_window = steps_settled;
  for (long step = 0; step < first_window; ++step) {
    solver.step();
  }
  const std::pair<double, double> solid2 = solid_slope();
  const double gas2 = fit_theta_slope(solver.field(1), grid, gradient, gas_lo,
                                      gas_hi, 0.0, grid.Lx);
  constexpr double kSlopeScale = 2.0e-2;  // the slopes are O(0.02)
  constexpr double kSlopeStability = 1.0e-6;
  std::snprintf(name, sizeof name,
                "pore_migration.conduction.%s.doubled_time_solid", label);
  local_failures += gold::check_le(
      name, std::abs(solid2.first - slope_solid),
      kSlopeStability * kSlopeScale);
  std::snprintf(name, sizeof name,
                "pore_migration.conduction.%s.doubled_time_gas", label);
  local_failures += gold::check_le(name, std::abs(gas2 - slope_gas),
                                   kSlopeStability * kSlopeScale);

  // ---- the physical flux on both sides of each interface -----------------
  // `k_s (dTheta/dy)_s == k_g (dTheta/dy)_g` (flux continuity) is the LOCAL
  // physics; the normalized variation measures it. The rows sit 1.5 eps off the
  // nominal interface positions, outside the diffuse band.
  const double offset = 1.5 * eps;
  const int rows[4] = {
      static_cast<int>(std::lround((ly / 4.0 - offset) / grid.dy)),
      static_cast<int>(std::lround((ly / 4.0 + offset) / grid.dy)),
      static_cast<int>(std::lround((3.0 * ly / 4.0 - offset) / grid.dy)),
      static_cast<int>(std::lround((3.0 * ly / 4.0 + offset) / grid.dy)),
  };
  const int centre_i = nx / 2;
  double worst_variation = 0.0;
  for (int pair = 0; pair < 2; ++pair) {
    const double q_lo = row_flux(model, solver.field(1), solver.field(0),
                                 grid, gradient, rows[2 * pair], centre_i);
    const double q_hi = row_flux(model, solver.field(1), solver.field(0),
                                 grid, gradient, rows[2 * pair + 1],
                                 centre_i);
    const double scale = 0.5 * (std::abs(q_lo) + std::abs(q_hi));
    worst_variation = std::max(
        worst_variation, std::abs(q_lo - q_hi) / std::max(scale, kTiny));
    std::snprintf(name, sizeof name,
                  "pore_migration.conduction.%s.interface%d_flux_low", label,
                  pair);
    gold::record(name, q_lo);
    std::snprintf(name, sizeof name,
                  "pore_migration.conduction.%s.interface%d_flux_high", label,
                  pair);
    gold::record(name, q_hi);
  }
  flux_variation = worst_variation;
  std::snprintf(name, sizeof name,
                "pore_migration.conduction.%s.flux_variation", label);
  local_failures += gold::check_le(name, flux_variation, 1.0e-2);

  // The steady fluctuation's amplitude is analytic too: |dT/dy| = G - |q|/k is
  // 0.028125 in both phases, over the quarter-band Ly/4, i.e. 0.04418. It is
  // recorded (the ratio is the pin); T's positivity is asserted because the
  // model's thermodynamics needs it.
  {
    double local_dev = 0.0;
    double local_min = std::numeric_limits<double>::infinity();
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double T = solver.field(1).host(i, j);
        local_dev = std::max(local_dev, std::abs(T - p.temp_ref));
        local_min = std::min(local_min, T);
      }
    }
    std::snprintf(name, sizeof name,
                  "pore_migration.conduction.%s.T_fluctuation", label);
    gold::record(name, global_max(local_dev));
    const double t_min = -global_max(-local_min);
    check_true("the settled T_periodic is positive", t_min > 0.0);
  }
  std::snprintf(name, sizeof name,
                "pore_migration.conduction.%s.slope_solid", label);
  gold::record(name, slope_solid);
  std::snprintf(name, sizeof name, "pore_migration.conduction.%s.slope_gas",
                label);
  gold::record(name, slope_gas);
  std::snprintf(name, sizeof name, "pore_migration.conduction.%s.ratio", label);
  gold::record(name, slope_gas / slope_solid);
  return local_failures;
}

void gate_conduction() {
  std::printf("CASE pore_migration.conduction\n");
  alouette::PoreMigrationParams p =
      alouette::PoreMigration::nondim_parameters();
  p.evolve_temperature = true;
  p.mobility = 0.0;
  p.diffusivity_vapor = 0.0;
  p.cp_s = 2.0;
  p.cp_g = 1.0;
  p.thickness = 0.3;
  p.imposed_gradient = 0.05;

  const double k_s = p.kappa_s * p.xi;
  const double k_g = p.kappa_g * p.xi;
  const double expected_ratio = k_s / k_g;
  // The analytic slopes of the LAMINATE's periodic steady state (half/half, so
  // the periodicity condition q (0.5/k_s + 0.5/k_g) + G = 0 holds exactly):
  //   dTheta/dy = q/k,  q = -2 G k_s k_g/(k_s + k_g).
  const double q = -2.0 * p.imposed_gradient * k_s * k_g / (k_s + k_g);
  gold::record("pore_migration.conduction.analytic_flux", q);
  gold::record("pore_migration.conduction.analytic_slope_solid", q / k_s);
  gold::record("pore_migration.conduction.analytic_slope_gas", q / k_g);
  gold::record("pore_migration.conduction.expected_ratio", expected_ratio);

  constexpr double kDt = 0.05;
  long steps_256 = 0;
  long steps_128 = 0;
  double slope_solid_256 = 0.0;
  double slope_gas_256 = 0.0;
  double flux_256 = 0.0;
  double slope_solid_128 = 0.0;
  double slope_gas_128 = 0.0;
  double flux_128 = 0.0;
  failures += run_slab_conduction("n256", 256, p, kDt, steps_256,
                                  slope_solid_256, slope_gas_256, flux_256);
  failures += run_slab_conduction("n128", 128, p, kDt, steps_128,
                                  slope_solid_128, slope_gas_128, flux_128);

  const double ratio_256 = slope_gas_256 / slope_solid_256;
  const double ratio_128 = slope_gas_128 / slope_solid_128;
  failures += gold::check("pore_migration.conduction.ratio_256", ratio_256,
                          expected_ratio, 2.0e-2);
  // The 128^2 ratio is RECORDED (the pin lives on 256^2); the refinement trend
  // is asserted only above a noise floor, so two converged grids count as
  // equal instead of ordering numerical noise. MEASURED: 3.24e-6 (256^2) vs
  // 3.12e-5 (128^2), so the floor sits two decades below the coarser error and
  // three above the slope fit's own roundoff.
  constexpr double kRatioErrorFloor = 1.0e-7;
  const double err_256 = std::abs(ratio_256 - expected_ratio);
  const double err_128 = std::abs(ratio_128 - expected_ratio);
  gold::record("pore_migration.conduction.ratio_128", ratio_128);
  gold::record("pore_migration.conduction.ratio_error_256", err_256);
  gold::record("pore_migration.conduction.ratio_error_128", err_128);
  if (std::max(err_256, err_128) <= kRatioErrorFloor) {
    std::printf(
        "  refinement trend: both grids inside the %.1e floor (equal)\n",
        kRatioErrorFloor);
  } else {
    check_true("refinement trend: the 256^2 ratio error does not exceed the "
               "128^2 one", err_256 <= err_128);
  }

  // ---- (b) the pore diagnostic -------------------------------------------
  // The same fixture family with the standard circular pore. The separated
  // windows INCLUDE geometry effects (the isolated-inclusion centre/far-field
  // ratio is 2 k_s/(k_s+k_g) = 1.5625 and periodic images alter it), so every
  // number here is RECORDED and labelled a geometry-inclusive diagnostic: this
  // is not an interface-continuity check.
  {
    constexpr int N = 256;
    constexpr double kRadius = 1.0;
    constexpr double kDtPore = 0.05;
    const alouette::SpectralGrid grid(N, N, kTwoPi, kTwoPi);
    alouette::PoreMigration model(p);
    set_serial_geometry(model, N, kTwoPi);
    alouette::StabilizedSemiImplicit solver(grid, model, kDtPore);
    const double cx = 0.5 * grid.Lx;
    const double cy = 0.5 * grid.Ly;
    for (int j = 0; j < solver.field(0).extent(1); ++j) {
      const double y = static_cast<double>(solver.local_y0() + j) * grid.dy;
      for (int i = 0; i < solver.field(0).extent(0); ++i) {
        const double x = static_cast<double>(solver.local_x0() + i) * grid.dx;
        const double r = std::hypot(x - cx, y - cy);
        const double phi_value =
            0.5 * (1.0 + std::tanh(2.0 * (r - kRadius) / p.thickness));
        solver.field(0).host(i, j) = phi_value;
        solver.field(1).host(i, j) = p.temp_ref;
        solver.field(2).host(i, j) = model.rho_eq(phi_value, p.temp_ref);
      }
    }
    constexpr long kStepCap = 4000;
    // The pore's diagnostics are RECORDED, not banded, so the spec's 1e-9
    // criterion stays: no doubled-time pin depends on it.
    constexpr double kSettleTol = 1.0e-9;
    const int nx = solver.field(1).extent(0);
    const int ny = solver.field(1).extent(1);
    alouette::Field<double> previous("previous", nx, ny);
    long settled_at = 0;
    for (long step = 1; step <= kStepCap; ++step) {
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
          previous.host(i, j) = solver.field(1).host(i, j);
      solver.step();
      double local_change = 0.0;
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
          local_change = std::max(
              local_change,
              std::abs(solver.field(1).host(i, j) - previous.host(i, j)));
      if (global_max(local_change) < kSettleTol) {
        settled_at = step;
        break;
      }
    }
    gold::record("pore_migration.conduction.pore_settle_steps",
                 static_cast<double>(settled_at));
    check_true("the pore fixture settled inside the 4000-step cap",
               settled_at > 0);
    if (settled_at > 0) {
      // Every pore diagnostic is taken on the AXIAL LINE through the pore's
      // centre, x = Lx/2: a fit averaged over all x columns would measure an
      // x-averaged strip, whose slope is not the line through the inclusion
      // (and the pole flux at the domain's left edge would not see the pore at
      // all). The x window is one column wide around x = Lx/2.
      const double x_window_lo = cx - 0.5 * grid.dx;
      const double x_window_hi = cx + 0.5 * grid.dx;
      const int centre_i = static_cast<int>(std::lround(cx / grid.dx)) - grid.ox0;
      // Gas-centre window: |y - cy| <= R/2, inside the pore. Solid window:
      // |y - cy| >= R + 3 eps, clear of the pore and of its periodic image.
      const double gas_slope = fit_theta_slope(
          solver.field(1), grid, p.imposed_gradient, cy - 0.5 * kRadius,
          cy + 0.5 * kRadius, x_window_lo, x_window_hi);
      const double clearance = kRadius + 3.0 * p.thickness;
      const double solid_a = fit_theta_slope(
          solver.field(1), grid, p.imposed_gradient, cy + clearance, grid.Ly,
          x_window_lo, x_window_hi);
      const double solid_b = fit_theta_slope(
          solver.field(1), grid, p.imposed_gradient, 0.0, cy - clearance,
          x_window_lo, x_window_hi);
      const double solid_slope = 0.5 * (solid_a + solid_b);
      gold::record("pore_migration.conduction.pore_slope_gas_centre",
                   gas_slope);
      gold::record("pore_migration.conduction.pore_slope_solid_far",
                   solid_slope);
      gold::record("pore_migration.conduction.pore_ratio_geometry_inclusive",
                   gas_slope / solid_slope);
      // The pole flux mismatch: through the TOP pole (x = Lx/2), just outside
      // the pore (r = R + 1.5 eps) versus the far-field solid flux on the same
      // axial line. Geometry-inclusive, recorded only.
      const int j_pole = static_cast<int>(
          std::lround((cy + kRadius + 1.5 * p.thickness) / grid.dy));
      const int j_far = static_cast<int>(
          std::lround((cy + kRadius + 6.0 * p.thickness) / grid.dy));
      const double q_pole = row_flux(model, solver.field(1), solver.field(0),
                                     grid, p.imposed_gradient, j_pole,
                                     centre_i);
      const double q_far = row_flux(model, solver.field(1), solver.field(0),
                                    grid, p.imposed_gradient, j_far, centre_i);
      gold::record("pore_migration.conduction.pore_pole_flux", q_pole);
      gold::record("pore_migration.conduction.pore_far_flux", q_far);
      gold::record(
          "pore_migration.conduction.pore_pole_flux_mismatch",
          std::abs(q_pole - q_far) /
              std::max(0.5 * (std::abs(q_pole) + std::abs(q_far)), kTiny));
      std::printf(
          "  NOTE the pore diagnostics are GEOMETRY-INCLUSIVE (the separated "
          "windows include the inclusion's dipolar field), not "
          "interface-continuity defects\n");
    }
  }

  // ---- (c) the high-contrast transient -----------------------------------
  // 64^2, the SI capacity ratio (2.7e4), the same laminate, a specified smooth
  // perturbation. NO temporal order here: dt A = 3.15 is not asymptotic. The
  // assertions are boundedness and admissibility; the end-state norms are
  // recorded.
  {
    constexpr int N = 64;
    constexpr double kDtHc = 0.01;
    constexpr int kStepsHc = 40;
    alouette::PoreMigrationParams hc = p;
    hc.cp_s = 27.0;
    hc.cp_g = 1.0e-3;
    const alouette::SpectralGrid grid(N, N, kTwoPi, kTwoPi);
    alouette::PoreMigration model(hc);
    set_serial_geometry(model, N, kTwoPi);
    alouette::StabilizedSemiImplicit solver(grid, model, kDtHc);
    for (int j = 0; j < solver.field(0).extent(1); ++j) {
      const double y = static_cast<double>(solver.local_y0() + j) * grid.dy;
      const double phi_value = laminate_phi(y, grid.Ly, hc.thickness);
      for (int i = 0; i < solver.field(0).extent(0); ++i) {
        solver.field(0).host(i, j) = phi_value;
        solver.field(1).host(i, j) = 1.0 + 0.01 * std::sin(y);
        solver.field(2).host(i, j) = model.rho_eq(phi_value, 1.0);
      }
    }
    bool threw = false;
    try {
      for (int n = 0; n < kStepsHc; ++n) {
        solver.step();
      }
    } catch (const std::exception& e) {
      threw = true;
      std::printf("  high-contrast transient refused: %s\n", e.what());
    }
    check_true("high contrast: no refusal in 40 steps", !threw);
    if (!threw) {
      double phi_min = std::numeric_limits<double>::infinity();
      double phi_max = -std::numeric_limits<double>::infinity();
      double t_min = std::numeric_limits<double>::infinity();
      double t_dev = 0.0;
      bool finite = true;
      for (int a = 0; a < kFields; ++a) {
        const alouette::Field<double>& f = solver.field(a);
        for (int j = 0; j < f.extent(1); ++j) {
          for (int i = 0; i < f.extent(0); ++i) {
            const double v = f.host(i, j);
            finite = finite && std::isfinite(v);
            if (a == 0) {
              phi_min = std::min(phi_min, v);
              phi_max = std::max(phi_max, v);
            }
            if (a == 1) {
              t_min = std::min(t_min, v);
              t_dev = std::max(t_dev, std::abs(v - 1.0));
            }
          }
        }
      }
      const double global_phi_min = -global_max(-phi_min);
      const double global_phi_max = global_max(phi_max);
      const double global_t_min = global_max(t_min);
      const double global_t_dev = global_max(t_dev);
      const double global_finite = global_max(finite ? 1.0 : 0.0);
      check_true("high contrast: every field finite", global_finite > 0.5);
      check_true("high contrast: phi in [-0.05, 1.05]",
                 global_phi_min >= -0.05 && global_phi_max <= 1.05);
      check_true("high contrast: T_periodic stays positive", global_t_min > 0.0);
      gold::record("pore_migration.conduction.high_contrast.T_min",
                   global_t_min);
      gold::record("pore_migration.conduction.high_contrast.T_max_dev",
                   global_t_dev);
      gold::record("pore_migration.conduction.high_contrast.phi_min",
                   global_phi_min);
      gold::record("pore_migration.conduction.high_contrast.phi_max",
                   global_phi_max);
    }
  }
  std::printf("\n");
}

// ===========================================================================
// LEG 4: the heat bookkeeping
// ===========================================================================

/// The three mean residuals of the potential-equation bookkeeping.
struct ResidualReport {
  double point{0.0};     ///< All rates from the pointwise transcription.
  double thermal{0.0};   ///< phi pointwise, d_t T from the solver.
  double full{0.0};      ///< Both increments from the solver.
};

/**
 * \brief Measure the mean potential-equation residual on one smooth state.
 *
 * The state is the G3 discipline: every mode far inside the 2/3 band, so the
 * dealiased copy IS the state and the model's pointwise rates are comparable
 * with the solver's spectral ones.
 *
 * \param n The grid points per axis.
 * \param dt The time step.
 * \return The three mean residuals (see ResidualReport).
 */
ResidualReport measure_residual(int n, double dt) {
  const alouette::SpectralGrid grid(n, n, kTwoPi, kTwoPi);
  alouette::PoreMigrationParams params =
      alouette::PoreMigration::nondim_parameters();
  params.evolve_temperature = true;
  params.mobility = 1.0;
  params.diffusivity_vapor = 1.0;
  const alouette::PoreMigration model(params);
  alouette::StabilizedSemiImplicit solver(grid, model, dt);
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  for (int j = 0; j < ny; ++j) {
    const double y = static_cast<double>(solver.local_y0() + j) * grid.dy;
    for (int i = 0; i < nx; ++i) {
      const double x = static_cast<double>(solver.local_x0() + i) * grid.dx;
      const double phi_value = 0.2 + 0.05 * std::cos(x) * std::cos(y);
      const double temperature = 1.0 + 0.05 * std::cos(y);
      solver.field(0).host(i, j) = phi_value;
      solver.field(1).host(i, j) = temperature;
      solver.field(2).host(i, j) =
          model.rho_eq(phi_value, temperature) +
          0.02 * std::cos(2.0 * x) * std::sin(3.0 * y);
    }
  }
  std::vector<alouette::Field<double>> u;
  for (int a = 0; a < kFields; ++a) {
    u.emplace_back("u", nx, ny);
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) u[a].host(i, j) = solver.field(a).host(i, j);
  }
  std::vector<alouette::Field<double>> grad;
  std::vector<alouette::Field<double>> lap;
  for (int a = 0; a < kFields; ++a) {
    for (int cd = 0; cd < 2; ++cd) grad.emplace_back("grad", nx, ny);
    lap.emplace_back("lap", nx, ny);
  }
  std::unique_ptr<alouette::FftBackend> fft =
      alouette::make_heffte_backend_2d_c2c(grid.Nx, grid.Ny,
                                           alouette::Runtime::mpi_comm());
  spectral_derivatives(grid, *fft, u, grad, lap);
  solver.step();
  std::vector<std::vector<double>> delta(kFields);
  for (int a = 0; a < kFields; ++a) {
    delta[a].resize(static_cast<std::size_t>(nx) * ny);
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i)
        delta[a][static_cast<std::size_t>(j) * nx + i] =
            (solver.field(a).host(i, j) - u[a].host(i, j)) / dt;
  }

  const Thermo c = nondim_thermo();
  const double omega = 12.0 * params.sigma / params.thickness;
  const double lambda = 1.5 * params.sigma * params.thickness;
  const double latent_scale = params.xi * params.rhos_tilde;
  KahanSum r_point;
  KahanSum r_thermal;
  KahanSum r_full;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double phi = u[0].host(i, j);
      const double T = u[1].host(i, j);
      const double rho = u[2].host(i, j);
      const double psi = psi_of_test(c, phi, rho, T);
      const double pc = p_clamped_of(phi);
      const double ppc = pp_clamped_of(phi);
      const double kcond =
          (pc * params.kappa_s + (1.0 - pc) * params.kappa_g) * params.xi;
      const double cp = pc * params.cp_s + (1.0 - pc) * params.cp_g;
      const double gphi_x = grad[0 * 2 + 0].host(i, j);
      const double gphi_y = grad[0 * 2 + 1].host(i, j);
      const double gT_x = grad[1 * 2 + 0].host(i, j);
      const double gT_y = grad[1 * 2 + 1].host(i, j);
      const double lap_phi = lap[0].host(i, j);
      const double lap_T = lap[1].host(i, j);
      const double n0 = -params.mobility * (2.0 * omega * phi * (1.0 - phi) *
                                           (1.0 - 2.0 * phi)) +
                        params.mobility * pp_of(phi) * params.rhos * T *
                            (psi - psi_eq_of(c, T));
      const double rate_phi_full = n0 + params.mobility * lambda * lap_phi;
      const double latent = params.evap_enthalpy * latent_scale * pp_of(phi) *
                            rate_phi_full;
      const double dkdphi = ppc * (params.kappa_s - params.kappa_g) * params.xi;
      const double div_F = kcond * lap_T + dkdphi * gphi_x * gT_x +
                           dkdphi * gphi_y * gT_y;
      const double rate_T_point = (div_F + latent) / cp;
      const double rho_phi_full =
          drho_eq_dphi_of(c, phi, T) +
          T * (psi - psi_eq_of(c, T)) * dchi_dphi_of(c, phi, T);
      const double b = pp_of(phi) * latent_scale;
      const double rho_t = rho_T_test(c, phi, rho, T);
      const double theta = theta_ref_direct(c, phi, psi, T);
      const std::size_t index = static_cast<std::size_t>(j) * nx + i;
      const double dphi_dt = delta[0][index];
      const double dT_dt = delta[1][index];
      const double drho_dt = delta[2][index];
      const double src_phi_point = (rho_phi_full - b) * rate_phi_full;
      const double src_phi_solver = (rho_phi_full - b) * dphi_dt;
      const double src_T_point = (rho_t - theta) * rate_T_point;
      const double src_T_solver = (rho_t - theta) * dT_dt;
      r_point.add(drho_dt - src_phi_point - src_T_point);
      r_thermal.add(drho_dt - src_phi_point - src_T_solver);
      r_full.add(drho_dt - src_phi_solver - src_T_solver);
    }
  }
  const double cells = static_cast<double>(grid.Nx) * static_cast<double>(grid.Ny);
  ResidualReport report;
  report.point = global_sum(r_point.value()) / cells;
  report.thermal = global_sum(r_thermal.value()) / cells;
  report.full = global_sum(r_full.value()) / cells;
  return report;
}

/// Signed mode index of a global grid index (the solver's own rule).
int signed_mode_of(int n, int nn) {
  return (n < (nn + 1) / 2) ? n : n - nn;
}

/**
 * \brief The solver's 2/3 dealiasing rule, applied to a spectral field.
 *
 * The framework zeroes a mode when `3 |m| > N` on ANY axis (the "two thirds" of
 * the spectrum). Reproducing it here is what makes the instantaneous
 * comparison below the FRAMEWORK's spectral rate and not a smooth operator's.
 *
 * \param f The spectral field (in place).
 * \param grid The authoritative grid (global extents and offsets).
 */
void apply_dealias(alouette::Field<std::complex<double>>& f,
                   const alouette::SpectralGrid& grid) {
  constexpr int kDealiasFactor = 3;
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const int mx = signed_mode_of(grid.ox0 + i, grid.Nx);
        const int my = signed_mode_of(grid.oy0 + j, grid.Ny);
        const int mz = signed_mode_of(grid.oz0 + k, grid.Nz);
        if (kDealiasFactor * std::abs(mx) > grid.Nx ||
            kDealiasFactor * std::abs(my) > grid.Ny ||
            kDealiasFactor * std::abs(mz) > grid.Nz) {
          f.host(i, j, k) = std::complex<double>(0.0, 0.0);
        }
      }
    }
  }
}

/// The pointwise residual of the framework's dt -> 0 thermal rate.
struct SpatialRateResidual {
  double max_abs{0.0};     ///< max |rate_scheme - rate_pointwise|.
  double l2{0.0};          ///< RMS of the same residual.
  double rate_scale{0.0};  ///< max |rate_pointwise| (the normalisation).
};

/**
 * \brief Apply the solver's 2/3 mask to a real field, in place.
 *
 * This is the integrator's `ubl_` step: before the model sees the state, every
 * field is transformed, masked and transformed back
 * (`docs/DESIGN_PORE_MIGRATION`'s D3 note on the filtered discrete operator).
 * The instantaneous comparison below must start from THAT state, or it would
 * compare the framework's rate with a pointwise evaluation of a state the
 * framework never sees.
 *
 * \param f The real field (in place).
 * \param fft A backend of the same box.
 * \param grid The authoritative grid.
 */
void filter_state(alouette::Field<double>& f, alouette::FftBackend& fft,
                  const alouette::SpectralGrid& grid) {
  alouette::Field<std::complex<double>> hat("hat", f.extent(0), f.extent(1),
                                            f.extent(2));
  fft.forward(f.data(), hat.data());
  apply_dealias(hat, grid);
  fft.inverse(hat.data(), f.data());
}

/**
 * \brief Compare the pointwise continuum rate with the framework's FILTERED
 *        SPECTRAL rate, pointwise, on one state.
 *
 * The framework's `dt -> 0` thermal rate is
 * `filter(N_1) + div(filter(J_T)) + A_T lap T` (the last term is the implicit
 * reference symbol's contribution, which cancels `-A_T lap T` in `N_1` below
 * the cut). Both sides are evaluated from the SAME filtered state -- the
 * integrator shows the model the band-limited copy, so the pointwise side is
 * built from that copy too (`filter_state`).
 *
 * The comparison is POINTWISE (max and L2), so cancelling signed errors cannot
 * hide, and it carries NO time step: it is the spatial half alone.
 *
 * \param n The grid points per axis.
 * \param above_cut_products The framework-rate control: a phi and a T mode at
 *        k = 11, both RETAINED at every grid used here (3*11 <= 64), whose
 *        PRODUCTS (`k(phi) dT/dx`, the `1/c` coefficients) land at k = 22 and
 *        above. At 64^2 the cut is 21, so the framework's per-component dealias
 *        truncates those products while the pointwise rate keeps them: the
 *        discrepancy is the REAL one, and it must vanish as refinement moves
 *        the cut above the products.
 * \return The residual metrics.
 */
SpatialRateResidual measure_spatial_rate_residual(int n,
                                                  bool above_cut_products) {
  const alouette::SpectralGrid grid(n, n, kTwoPi, kTwoPi);
  alouette::PoreMigrationParams params =
      alouette::PoreMigration::nondim_parameters();
  params.evolve_temperature = true;
  params.mobility = 1.0;
  params.diffusivity_vapor = 1.0;
  params.cp_s = 2.0;  // unequal capacities: the (F.grad c)/c^2 term is live
  params.cp_g = 1.0;
  const alouette::PoreMigration model(params);
  const int nx = n;
  const int ny = n;
  std::unique_ptr<alouette::FftBackend> fft =
      alouette::make_heffte_backend_2d_c2c(grid.Nx, grid.Ny,
                                           alouette::Runtime::mpi_comm());
  std::vector<alouette::Field<double>> u;
  for (int a = 0; a < kFields; ++a) u.emplace_back("u", nx, ny);
  for (int j = 0; j < ny; ++j) {
    const double y = static_cast<double>(grid.oy0 + j) * grid.dy;
    for (int i = 0; i < nx; ++i) {
      const double x = static_cast<double>(grid.ox0 + i) * grid.dx;
      double phi = 0.2 + 0.05 * std::cos(x) * std::cos(y);
      double T = 1.0 + 0.05 * std::cos(y);
      if (above_cut_products) {
        // RETAINED input modes (k = 11: 3*11 <= 64, so the mask keeps them at
        // every grid); their PRODUCTS sit at k = 22 and above, which is where
        // the coarse-grid cut bites.
        phi += 0.02 * std::cos(11.0 * x);
        T += 0.05 * std::cos(11.0 * x);
      }
      u[0].host(i, j) = phi;
      u[1].host(i, j) = T;
      u[2].host(i, j) = model.rho_eq(phi, T) +
                        0.02 * std::cos(2.0 * x) * std::sin(3.0 * y);
    }
  }
  // The state the INTEGRATOR shows the model: the 2/3-masked copy of every
  // field. Both sides below are evaluated from this state.
  for (int a = 0; a < kFields; ++a) filter_state(u[a], *fft, grid);
  std::vector<alouette::Field<double>> grad;
  std::vector<alouette::Field<double>> lap;
  for (int a = 0; a < kFields; ++a) {
    for (int c = 0; c < 2; ++c) grad.emplace_back("grad", nx, ny);
    lap.emplace_back("lap", nx, ny);
  }
  spectral_derivatives(grid, *fft, u, grad, lap);

  const Thermo c = nondim_thermo();
  const double omega = 12.0 * params.sigma / params.thickness;
  const double lambda = 1.5 * params.sigma * params.thickness;
  const double latent_scale = params.xi * params.rhos_tilde;
  const double a_t = 0.5 * (params.kappa_s * params.xi / params.cp_s +
                            params.kappa_g * params.xi / params.cp_g);
  alouette::Field<double> rate_point("rate_point", nx, ny);
  alouette::Field<double> density("N_1", nx, ny);
  alouette::Field<double> jx("Jx", nx, ny);
  alouette::Field<double> jy("Jy", nx, ny);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double phi = u[0].host(i, j);
      const double T = u[1].host(i, j);
      const double rho = u[2].host(i, j);
      const double psi = psi_of_test(c, phi, rho, T);
      const double pc = p_clamped_of(phi);
      const double ppc = pp_clamped_of(phi);
      const double kcond =
          (pc * params.kappa_s + (1.0 - pc) * params.kappa_g) * params.xi;
      const double cp = pc * params.cp_s + (1.0 - pc) * params.cp_g;
      const double gphi_x = grad[0 * 2 + 0].host(i, j);
      const double gphi_y = grad[0 * 2 + 1].host(i, j);
      const double gT_x = grad[1 * 2 + 0].host(i, j);
      const double gT_y = grad[1 * 2 + 1].host(i, j);
      const double lap_T = lap[1].host(i, j);
      const double n0 = -params.mobility * (2.0 * omega * phi * (1.0 - phi) *
                                           (1.0 - 2.0 * phi)) +
                        params.mobility * pp_of(phi) * params.rhos * T *
                            (psi - psi_eq_of(c, T));
      const double rate_phi_full =
          n0 + params.mobility * lambda * lap[0].host(i, j);
      const double latent = params.evap_enthalpy * latent_scale * pp_of(phi) *
                            rate_phi_full;
      const double dkdphi = ppc * (params.kappa_s - params.kappa_g) * params.xi;
      const double div_F_point = kcond * lap_T + dkdphi * gphi_x * gT_x +
                                 dkdphi * gphi_y * gT_y;
      rate_point.host(i, j) = (div_F_point + latent) / cp;
      const double dcdphi = ppc * (params.cp_s - params.cp_g);
      const double corr =
          kcond * (gT_x * dcdphi * gphi_x + gT_y * dcdphi * gphi_y) / (cp * cp);
      density.host(i, j) = -a_t * lap_T + corr + latent / cp;
      jx.host(i, j) = kcond * gT_x / cp;
      jy.host(i, j) = kcond * gT_y / cp;
    }
  }
  // The framework's filtered spectral rate, dt -> 0:
  //   filter(N_1) + sum_c i k_c filter(J_c) + A_T lap T.
  alouette::Field<std::complex<double>> hat("hat", nx, ny, 1);
  alouette::Field<std::complex<double>> work("work", nx, ny, 1);
  alouette::Field<double> rate_scheme("rate_scheme", nx, ny);
  fft->forward(density.data(), hat.data());
  apply_dealias(hat, grid);
  fft->inverse(hat.data(), rate_scheme.data());
  for (int cdir = 0; cdir < 2; ++cdir) {
    alouette::Field<double>& jc = (cdir == 0) ? jx : jy;
    fft->forward(jc.data(), hat.data());
    apply_dealias(hat, grid);
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double kc = (cdir == 0) ? grid.kx_at(i) : grid.ky_at(j);
        work.host(i, j, 0) =
            std::complex<double>(0.0, kc) * hat.host(i, j, 0);
      }
    }
    fft->inverse(work.data(), jc.data());  // reuse jc as the divergence part
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) rate_scheme.host(i, j) += jc.host(i, j);
  }
  SpatialRateResidual out;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double scheme_value =
          rate_scheme.host(i, j) + a_t * lap[1].host(i, j);
      const double residual = scheme_value - rate_point.host(i, j);
      out.max_abs = std::max(out.max_abs, std::abs(residual));
      out.l2 += residual * residual;
      out.rate_scale = std::max(out.rate_scale, std::abs(rate_point.host(i, j)));
    }
  }
  out.l2 = std::sqrt(out.l2 / (static_cast<double>(nx) * ny));
  return out;
}

void gate_bookkeeping() {
  std::printf("CASE pore_migration.thermal_bookkeeping\n");

  // ---- (i) the weighted-heat drift ---------------------------------------
  // `mean(c(phi) T)` is exactly conserved in the continuum (E = 0: the flux
  // divergence's mean is zero). The SCHEME evolves T, not cT, so the weighted
  // mean drifts by the split's `h A <c, Delta Delta T>` term and by the
  // first-order temporal error. The drift is MEASURED, not claimed, and the
  // refinements must reduce it above a floor.
  // FIXED FINAL TIME, not fixed step count: comparing the drift after 100 steps
  // at three different dt is the "per-step rate against a total" trap (the
  // drifts would shrink simply because the window shrank). AGENTS.md is
  // explicit that the reference and the measurement must be the same
  // functional; t_f is that functional here.
  constexpr double kDriftFinalTime = 0.1;
  constexpr double kDriftFloor = 1.0e-9;
  const int grids[2] = {64, 128};
  const double base_dt = 1.0e-3;
  const double dt_levels[3] = {base_dt, base_dt / 2.0, base_dt / 4.0};
  double drift_values[2][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
  for (int g = 0; g < 2; ++g) {
    const int n = grids[g];
    const alouette::SpectralGrid grid(n, n, kTwoPi, kTwoPi);
    alouette::PoreMigrationParams params =
        alouette::PoreMigration::nondim_parameters();
    params.evolve_temperature = true;
    params.mobility = 0.0;
    params.diffusivity_vapor = 0.0;
    params.cp_s = 2.0;
    params.cp_g = 1.0;
    const alouette::PoreMigration model(params);
    for (int level = 0; level < 3; ++level) {
      alouette::StabilizedSemiImplicit solver(grid, model, dt_levels[level]);
      for (int j = 0; j < solver.field(0).extent(1); ++j) {
        const double y = static_cast<double>(solver.local_y0() + j) * grid.dy;
        for (int i = 0; i < solver.field(0).extent(0); ++i) {
          const double x =
              static_cast<double>(solver.local_x0() + i) * grid.dx;
          const double phi_value = 0.5 + 0.35 * std::cos(x) * std::cos(y);
          const double temperature =
              1.0 + 0.10 * std::cos(x) + 0.05 * std::cos(2.0 * y);
          solver.field(0).host(i, j) = phi_value;
          solver.field(1).host(i, j) = temperature;
          solver.field(2).host(i, j) = model.rho_eq(phi_value, temperature);
        }
      }
      alouette::Field<double> weight("c", solver.field(0).extent(0),
                                     solver.field(0).extent(1));
      fill_weight(model, solver.field(0), weight);
      const double w0 = weighted_mean(solver.field(1), weight, grid);
      const int steps =
          static_cast<int>(std::lround(kDriftFinalTime / dt_levels[level]));
      for (int s = 0; s < steps; ++s) {
        solver.step();
      }
      fill_weight(model, solver.field(0), weight);
      const double w1 = weighted_mean(solver.field(1), weight, grid);
      drift_values[g][level] = w1 - w0;
      if (g == 1 && level == 2) {
        gold::record(
            "pore_migration.thermal.bookkeeping.heat_drift_relative_finest",
            std::abs(w1 - w0) / std::max(std::abs(w0), kTiny));
      }
      char name[192];
      std::snprintf(name, sizeof name,
                    "pore_migration.thermal.bookkeeping.heat_drift_n%d_dt%d",
                    n, level);
      gold::record(name, drift_values[g][level]);
    }
  }
  // Temporal refinement at the fixed 64^2 grid: each halving must reduce the
  // drift while it is above the floor.
  constexpr double kDriftOrderTolTemporal = 1.0e-6;
  for (int level = 0; level < 2; ++level) {
    if (std::abs(drift_values[0][level]) > kDriftFloor) {
      check_true(
          "heat drift: the dt halving reduces the drift (64^2)",
          std::abs(drift_values[0][level + 1]) <=
              std::abs(drift_values[0][level]) *
                  (1.0 - kDriftOrderTolTemporal));
    }
  }
  // Spatial refinement at every dt level, above the floor. MEASURED: the drift
  // is grid-INDEPENDENT to 1e-8 relative (it is the split's temporal residue,
  // not a spatial discretisation error), so the pair is compared with an
  // ordering tolerance: a difference below it counts as EQUAL, and only a
  // materially larger 128^2 drift fails (AGENTS.md: do not assert strict
  // ordering into numerical noise).
  constexpr double kDriftOrderTol = 1.0e-6;
  for (int level = 0; level < 3; ++level) {
    if (std::abs(drift_values[0][level]) > kDriftFloor) {
      const bool materially_larger =
          std::abs(drift_values[1][level]) >
          std::abs(drift_values[0][level]) * (1.0 + kDriftOrderTol);
      check_true("heat drift: the 128^2 drift does not rise above the 64^2 one",
                 !materially_larger);
    }
  }
  {
    const double spread = std::abs(drift_values[1][0] - drift_values[0][0]) /
                          std::max(std::abs(drift_values[0][0]), kTiny);
    std::printf("  heat drift: the 64/128 spatial spread is %.1e relative "
                "(below the ordering tolerance: the residue is temporal)\n",
                spread);
  }
  // The finest realisation's bound (one decade above the measured residue).
  gold::record("pore_migration.thermal.bookkeeping.heat_drift_finest",
               std::abs(drift_values[1][2]));
  // Bound: the measured finest drift is 2.3e-8 on a weighted heat of O(1), so
  // 1e-6 leaves a decade and a half of margin over the split's own residue.
  failures += gold::check_le(
      "pore_migration.thermal.bookkeeping.heat_drift_bound",
      std::abs(drift_values[1][2]), 1.0e-6);

  // ---- (ii) the latent-isolation identity --------------------------------
  // kappa_s = kappa_g = 0 switches the conduction EXACTLY off (a = 0, A = 0,
  // the flux and the capacity-gradient correction vanish), so `d_t T = S_lat/c`
  // pointwise. Then d_t(cT) = S_lat + T c'(phi) d_t phi, and the check
  // integrates the model's OWN lagged rate against the scheme's increment over
  // three temporal levels: the residual is the D-2 lag and must shrink with dt.
  constexpr double kLatentFinalTime = 1.0e-2;
  constexpr int kLatentLevels = 3;
  double latent_residual[kLatentLevels] = {0.0, 0.0, 0.0};
  double latent_accumulated[kLatentLevels] = {0.0, 0.0, 0.0};
  {
    alouette::PoreMigrationParams params =
        alouette::PoreMigration::nondim_parameters();
    params.evolve_temperature = true;
    params.mobility = 1.0;
    params.diffusivity_vapor = 1.0;
    params.kappa_s = 0.0;
    params.kappa_g = 0.0;
    params.cp_s = 2.0;
    params.cp_g = 1.0;
    params.thickness = 0.3;  // a smooth, resolved AC state (omega = 40)
    const alouette::PoreMigration model(params);
    constexpr int N = 64;
    const alouette::SpectralGrid grid(N, N, kTwoPi, kTwoPi);
    const Thermo c = nondim_thermo();
    const double omega = 12.0 * params.sigma / params.thickness;
    const double lambda = 1.5 * params.sigma * params.thickness;
    const int nx = N;
    const int ny = N;
    for (int level = 0; level < kLatentLevels; ++level) {
      const double dt = 1.0e-3 / std::pow(2.0, level);
      const int steps = static_cast<int>(std::lround(kLatentFinalTime / dt));
      alouette::StabilizedSemiImplicit solver(grid, model, dt);
      for (int j = 0; j < ny; ++j) {
        const double y = static_cast<double>(solver.local_y0() + j) * grid.dy;
        for (int i = 0; i < nx; ++i) {
          const double x =
              static_cast<double>(solver.local_x0() + i) * grid.dx;
          const double phi_value = 0.3 + 0.10 * std::cos(x) * std::cos(y);
          solver.field(0).host(i, j) = phi_value;
          solver.field(1).host(i, j) = 1.0;
          solver.field(2).host(i, j) = model.rho_eq(phi_value, 1.0);
        }
      }
      alouette::Field<double> weight("c", nx, ny);
      fill_weight(model, solver.field(0), weight);
      const double w0 = weighted_mean(solver.field(1), weight, grid);
      // The phi rate needs the model's full continuum rate
      // `N_0 + M lambda lap phi`; the spectral Laplacian of the live state is
      // the same operator the solver applies.
      std::vector<alouette::Field<double>> u;
      std::vector<alouette::Field<double>> grad;
      std::vector<alouette::Field<double>> lap;
      for (int a = 0; a < kFields; ++a) {
        u.emplace_back("u", nx, ny);
        for (int cd = 0; cd < 2; ++cd) grad.emplace_back("grad", nx, ny);
        lap.emplace_back("lap", nx, ny);
      }
      std::unique_ptr<alouette::FftBackend> fft =
          alouette::make_heffte_backend_2d_c2c(grid.Nx, grid.Ny,
                                               alouette::Runtime::mpi_comm());
      double acc = 0.0;
      for (int s = 0; s < steps; ++s) {
        for (int a = 0; a < kFields; ++a)
          for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i)
              u[a].host(i, j) = solver.field(a).host(i, j);
        spectral_derivatives(grid, *fft, u, grad, lap);
        KahanSum local;
        for (int j = 0; j < ny; ++j) {
          for (int i = 0; i < nx; ++i) {
            const double phi_value = u[0].host(i, j);
            const double T = u[1].host(i, j);
            const double rho = u[2].host(i, j);
            const double psi = psi_of_test(c, phi_value, rho, T);
            const double rate_phi0 =
                -params.mobility * (2.0 * omega * phi_value *
                                    (1.0 - phi_value) *
                                    (1.0 - 2.0 * phi_value)) +
                params.mobility * pp_of(phi_value) * params.rhos * T *
                    (psi - psi_eq_of(c, T));
            const double rate_phi_full =
                rate_phi0 + params.mobility * lambda * lap[0].host(i, j);
            const double latent = params.evap_enthalpy * params.xi *
                                  params.rhos_tilde * pp_of(phi_value) *
                                  rate_phi_full;
            const double dcdphi =
                pp_of(phi_value) * (params.cp_s - params.cp_g);
            local.add(latent + T * dcdphi * rate_phi_full);
          }
        }
        acc += dt * global_sum(local.value()) / cell_count(grid);
        solver.step();
      }
      fill_weight(model, solver.field(0), weight);
      const double w1 = weighted_mean(solver.field(1), weight, grid);
      latent_residual[level] = (w1 - w0) - acc;
      latent_accumulated[level] = acc;
      char name[192];
      std::snprintf(name, sizeof name,
                    "pore_migration.thermal.bookkeeping.latent_residual_dt%d",
                    level);
      gold::record(name, latent_residual[level]);
      std::snprintf(name, sizeof name,
                    "pore_migration.thermal.bookkeeping.latent_accumulated_dt%d",
                    level);
      gold::record(name, acc);
    }
  }
  // The identity holds up to the D-2 lag: the residual is O(dt) and halves.
  check_true("latent identity: the residual shrinks under dt halving",
             std::abs(latent_residual[1]) < std::abs(latent_residual[0]) &&
                 std::abs(latent_residual[2]) < std::abs(latent_residual[1]));
  gold::record("pore_migration.thermal.bookkeeping.latent_residual_ratio",
               latent_residual[0] / latent_residual[1]);
  // The bound: the finest residual is a small fraction of the identity's own
  // increment (the filtered S_lat/c carries the remainder).
  const double latent_relative =
      std::abs(latent_residual[kLatentLevels - 1]) /
      std::max(std::abs(latent_accumulated[kLatentLevels - 1]), kTiny);
  gold::record("pore_migration.thermal.bookkeeping.latent_relative",
               latent_relative);
  failures += gold::check_le(
      "pore_migration.thermal.bookkeeping.latent_relative_bound",
      latent_relative, 2.0e-2);

  // ---- (iii) the transformation residual ---------------------------------
  // One step on a SMOOTH, band-limited fixture (the G3 discipline: every mode
  // far inside the 2/3 band). The mean potential-equation residual
  //   mean[d_t rho - (rho_phi - b) d_t phi - (rho_T - theta_ref) d_t T]
  // must vanish, because `mean(div(M_psi grad psi)) = 0` structurally: what
  // survives is the source bookkeeping. Evaluating the thermal source's rate
  // BOTH ways separates the framework's actual increment from the model's
  // pointwise assembly; that difference is the share whose SPATIAL convergence
  // is required below.
  constexpr int kResidualGrids[3] = {64, 128, 256};
  ResidualReport reports[3];
  for (int g = 0; g < 3; ++g) {
    reports[g] = measure_residual(kResidualGrids[g], 1.0e-3);
    const double thermal_share = reports[g].thermal - reports[g].point;
    char name[192];
    std::snprintf(name, sizeof name,
                  "pore_migration.thermal.bookkeeping.residual_model_n%d",
                  kResidualGrids[g]);
    gold::record(name, reports[g].point);
    std::snprintf(name, sizeof name,
                  "pore_migration.thermal.bookkeeping.thermal_share_n%d",
                  kResidualGrids[g]);
    gold::record(name, thermal_share);
    std::snprintf(name, sizeof name,
                  "pore_migration.thermal.bookkeeping.phi_share_n%d",
                  kResidualGrids[g]);
    gold::record(name, reports[g].full - reports[g].thermal);
  }
  // The source bookkeeping vanishes: the flux's mean is structurally zero and
  // the reference split cancels below the band. The pin is an absolute mean
  // rate; the rho densities here are O(1) and the source scale is O(1), so
  // 1e-9 is three decades below it.
  constexpr double kSourceResidualTol = 1.0e-9;
  for (int g = 0; g < 3; ++g) {
    char name[192];
    std::snprintf(name, sizeof name,
                  "pore_migration.thermal.bookkeeping.source_residual_n%d",
                  kResidualGrids[g]);
    failures += gold::check_le(name, std::abs(reports[g].point),
                               kSourceResidualTol);
  }
  // What the share IS, measured. On the prescribed smooth fixture the
  // pointwise and the spectral assemblies of the SAME continuum rate agree to
  // roundoff (both are spectrally exact below the band), so the share carries
  // no spatial part: it is the TEMPORAL lag of the scheme's update. The two
  // halves of the D1 requirement are therefore checked in the form the fixture
  // can support:
  //   (a) GRID INDEPENDENCE: the share must not move across 64/128/256 (a
  //       spatial discretisation error would move it);
  //   (b) the temporal share must HALVE with dt at a fixed grid.
  // The successive-difference form is kept as well, with a noise floor: if the
  // spread ever rises above it, the refinement ordering is asserted.
  constexpr double kShareFloor = 1.0e-15;
  const double share64 = reports[0].thermal - reports[0].point;
  const double share128 = reports[1].thermal - reports[1].point;
  const double share256 = reports[2].thermal - reports[2].point;
  const double share_scale =
      std::max({std::abs(share64), std::abs(share128), std::abs(share256)});
  const double spread = std::max({std::abs(share128 - share64),
                                  std::abs(share256 - share128)});
  gold::record("pore_migration.thermal.bookkeeping.thermal_share_spread",
               spread / std::max(share_scale, kTiny));
  if (share_scale > kShareFloor) {
    check_true("transformation residual: the thermal share is GRID-"
               "INDEPENDENT at 1e-6 relative (no spatial part)",
               spread <= 1e-6 * share_scale);
  }
  // ---- (iv) the INSTANTANEOUS spatial residual ---------------------------
  // SEPARATE from the temporal-lag assertions above (they run a finite step;
  // this one has no dt at all). It compares the POINTWISE rate_T_full with the
  // framework's FILTERED SPECTRAL rate, pointwise (max and L2), with unequal
  // capacities so the (F.grad c)/c^2 correction is live. A signed mean could
  // hide cancelling pointwise errors; a max/L2 norm cannot.
  //
  // The fixture is band-limited, so the smooth state's residual is expected at
  // roundoff. The POSITIVE CONTROL is the FRAMEWORK-RATE one: a phi and a T
  // mode at k = 11, both RETAINED by the 2/3 mask at every grid used here
  // (3*11 <= 64), whose PRODUCTS (`k(phi) dT/dx`, the 1/c coefficients) land at
  // k = 22 and above. The integrator masks each flux COMPONENT, so at 64^2 it
  // truncates those products while the pointwise rate keeps them -- the real
  // discrepancy -- and refinement moves the cut above them, so it must vanish.
  // Both sides are evaluated from the same MASKED state (`filter_state`), i.e.
  // exactly the band-limited copy the integrator shows the model; an input
  // mode above the cut would prove nothing, because the framework never sees it.
  //
  // Bounds, relative to the state's own rate scale. The SMOOTH state's
  // residual is the operator-order roundoff/discretisation residue (measured
  // 5.8e-14 at 64^2 growing to 1.3e-11 at 256^2, i.e. it is not monotone --
  // it is noise, so the bound is a resolved-grid bound, not a trend).
  constexpr double kSpatialResolvedBound = 1.0e-9;
  // The control's refinement is asserted as RATIOS (the residual is a
  // truncated-product amplitude that shrinks as the cut moves out) plus an
  // absolute bound at the finest grid. MEASURED with the amplitude below:
  // 2.93e-2 -> 2.85e-5 -> 9.90e-12, i.e. 1.03e3x and 2.88e6x per refinement.
  constexpr double kControlSignal = 1.0e-3;
  constexpr double kControlShrink = 100.0;
  constexpr double kControlResolved256 = 1.0e-9;
  constexpr int kSpatialGrids[3] = {64, 128, 256};
  double smoothed_control_previous = 0.0;
  for (int g = 0; g < 3; ++g) {
    const SpatialRateResidual smooth =
        measure_spatial_rate_residual(kSpatialGrids[g], false);
    const SpatialRateResidual control =
        measure_spatial_rate_residual(kSpatialGrids[g], true);
    const double smooth_max = smooth.max_abs / smooth.rate_scale;
    const double smooth_l2 = smooth.l2 / smooth.rate_scale;
    const double control_max = control.max_abs / control.rate_scale;
    const double control_l2 = control.l2 / control.rate_scale;
    char name[192];
    std::snprintf(name, sizeof name,
                  "pore_migration.thermal.bookkeeping.spatial_max_n%d",
                  kSpatialGrids[g]);
    gold::record(name, smooth_max);
    std::snprintf(name, sizeof name,
                  "pore_migration.thermal.bookkeeping.spatial_l2_n%d",
                  kSpatialGrids[g]);
    gold::record(name, smooth_l2);
    std::snprintf(name, sizeof name,
                  "pore_migration.thermal.bookkeeping.spatial_framework_control_max_n%d",
                  kSpatialGrids[g]);
    gold::record(name, control_max);
    std::snprintf(name, sizeof name,
                  "pore_migration.thermal.bookkeeping.spatial_framework_control_l2_n%d",
                  kSpatialGrids[g]);
    gold::record(name, control_l2);
    std::snprintf(name, sizeof name,
                  "pore_migration.thermal.bookkeeping.spatial_rate_scale_n%d",
                  kSpatialGrids[g]);
    gold::record(name, smooth.rate_scale);
    std::snprintf(name, sizeof name,
                  "pore_migration.thermal.bookkeeping.spatial_resolved_bound_n%d",
                  kSpatialGrids[g]);
    failures += gold::check_le(name, smooth_max, kSpatialResolvedBound);
    std::snprintf(name, sizeof name,
                  "pore_migration.thermal.bookkeeping.spatial_l2_bound_n%d",
                  kSpatialGrids[g]);
    failures += gold::check_le(name, smooth_l2, kSpatialResolvedBound);
    if (kSpatialGrids[g] == 64) {
      // The framework-rate control: the masked products must be plainly
      // visible at 64^2 (where the cut is 21 and the products sit at 22+).
      failures += gold::check_le(
          "pore_migration.thermal.bookkeeping.spatial_framework_control_signal",
          kControlSignal, control_max);
    } else if (kSpatialGrids[g] == 128) {
      // ... and as the cut moves above the products, the same diagnostic must
      // lose them: at least two decades per refinement.
      const double previous = smoothed_control_previous;
      std::snprintf(name, sizeof name,
                    "pore_migration.thermal.bookkeeping."
                    "spatial_framework_control_shrink_128");
      gold::record(name, previous / control_max);
      failures += gold::check_le(
          "pore_migration.thermal.bookkeeping."
          "spatial_framework_control_shrinks_128",
          control_max, previous / kControlShrink);
    } else {
      const double previous = smoothed_control_previous;
      std::snprintf(name, sizeof name,
                    "pore_migration.thermal.bookkeeping."
                    "spatial_framework_control_shrink_256");
      gold::record(name, previous / control_max);
      failures += gold::check_le(
          "pore_migration.thermal.bookkeeping."
          "spatial_framework_control_shrinks_256",
          control_max, previous / kControlShrink);
      failures += gold::check_le(
          "pore_migration.thermal.bookkeeping."
          "spatial_framework_control_resolved_256",
          control_max, kControlResolved256);
    }
    smoothed_control_previous = control_max;
  }
  {
    const ResidualReport half = measure_residual(128, 5.0e-4);
    const double share_half = half.thermal - half.point;
    const double phi_half = half.full - half.thermal;
    const double phi_full = reports[1].full - reports[1].thermal;
    gold::record("pore_migration.thermal.bookkeeping.temporal_share_dt_half",
                 share_half);
    gold::record("pore_migration.thermal.bookkeeping.phi_share_dt_half",
                 phi_half);
    gold::record("pore_migration.thermal.bookkeeping.temporal_residual_dt_half",
                 half.point);
    const double share_ratio = share128 / share_half;
    const double phi_ratio = phi_full / phi_half;
    gold::record("pore_migration.thermal.bookkeeping.thermal_share_ratio",
                 share_ratio);
    gold::record("pore_migration.thermal.bookkeeping.phi_share_ratio",
                 phi_ratio);
    // The lag is first order: halving dt halves both shares.
    check_true("transformation residual: the thermal share halves with dt",
               share_ratio >= 1.8 && share_ratio <= 2.2);
    check_true("transformation residual: the phi share halves with dt",
               phi_ratio >= 1.8 && phi_ratio <= 2.2);
  }
  if (spread > kShareFloor * std::max(share_scale, 1.0)) {
    check_true("transformation residual: the share's successive differences "
               "shrink (above the floor)",
               std::abs(share256 - share128) <= std::abs(share128 - share64));
  } else {
    std::printf(
        "  thermal share: grid-independent to %.1e relative (no spatial part; "
        "the share is the temporal lag)\n",
        spread / std::max(share_scale, kTiny));
  }
  std::printf("\n");
}

// ===========================================================================
// LEG 5: the checkpoint continuation
// ===========================================================================

void gate_checkpoint() {
  std::printf("CASE pore_migration.thermal_checkpoint\n");
  constexpr int N = 64;
  constexpr double kDt = 1.0e-3;
  constexpr int kHalf = 10;
  constexpr int kTotal = 20;
  /// The temperature must MOVE over the window: a frozen-T fixture would pass
  /// the memcmp on the M-a..M-c path and prove nothing about the M-d equation.
  constexpr double kTemperatureMoveFloor = 1.0e-4;
  const char* path = "pore_migration_thermal_checkpoint.h5";
  const alouette::SpectralGrid grid(N, N, kTwoPi, kTwoPi);
  // The M-d switch ON: the fixture is the non-dimensional set with the
  // conduction live (mobility and the vapor diffusivity stay at their factory
  // values, so the thermal source is active too).
  alouette::PoreMigrationParams params =
      alouette::PoreMigration::nondim_parameters();
  params.evolve_temperature = true;
  const alouette::PoreMigration model(params);

  const auto init = [&](alouette::StabilizedSemiImplicit& solver) {
    for (int j = 0; j < solver.field(0).extent(1); ++j) {
      const double y = static_cast<double>(solver.local_y0() + j) * grid.dy;
      for (int i = 0; i < solver.field(0).extent(0); ++i) {
        const double x = static_cast<double>(solver.local_x0() + i) * grid.dx;
        const double phi = 0.2 + 0.05 * std::cos(x) * std::cos(y);
        const double T = 1.0 + 0.05 * std::cos(y);
        solver.field(0).host(i, j) = phi;
        solver.field(1).host(i, j) = T;
        solver.field(2).host(i, j) =
            model.rho_eq(phi, T) + 0.02 * std::cos(2.0 * x) * std::sin(3.0 * y);
      }
    }
  };

  alouette::StabilizedSemiImplicit uninterrupted(grid, model, kDt);
  init(uninterrupted);
  // Snapshot the initial temperature so the evolution is measured against the
  // IC, not against a constant.
  alouette::Field<double> temperature_initial("T_initial", N, N);
  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < N; ++i) {
      temperature_initial.host(i, j) = uninterrupted.field(1).host(i, j);
    }
  }
  for (int s = 0; s < kTotal; ++s) {
    uninterrupted.step();
  }
  double temperature_move = 0.0;
  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < N; ++i) {
      temperature_move = std::max(
          temperature_move,
          std::abs(uninterrupted.field(1).host(i, j) -
                   temperature_initial.host(i, j)));
    }
  }
  gold::record("pore_migration.thermal.checkpoint.T_move", temperature_move);
  check_true("checkpoint: the temperature actually evolved (T != its IC)",
             temperature_move > kTemperatureMoveFloor);
  bool identical = true;
  double time_error = 0.0;
  {
    alouette::StabilizedSemiImplicit first(grid, model, kDt);
    init(first);
    for (int s = 0; s < kHalf; ++s) {
      first.step();
    }
    first.save_checkpoint(path);
  }
  {
    alouette::StabilizedSemiImplicit restarted(grid, model, kDt);
    restarted.load_checkpoint(path);
    for (int s = 0; s < kTotal - kHalf; ++s) {
      restarted.step();
    }
    for (int a = 0; a < kFields; ++a) {
      const alouette::Field<double>& fa = uninterrupted.field(a);
      const alouette::Field<double>& fb = restarted.field(a);
      const std::size_t bytes = static_cast<std::size_t>(fa.extent(0)) *
                                static_cast<std::size_t>(fa.extent(1)) *
                                static_cast<std::size_t>(fa.extent(2)) *
                                sizeof(double);
      identical = identical &&
                  std::memcmp(fa.host_data(), fb.host_data(), bytes) == 0;
    }
    time_error = std::abs(restarted.time() - uninterrupted.time());
  }
  gold::record("pore_migration.thermal.checkpoint.time_error", time_error);
  check_true("checkpoint: the restarted clock matches", time_error <= 1e-15);
  check_true("checkpoint: the continuation is BIT-IDENTICAL (memcmp)",
             identical);
  const int removed = std::remove(path);
  check_true("checkpoint: the file was removed", removed == 0);
  std::printf("\n");
}

}  // namespace

/**
 * \brief Run the selected leg(s).
 * \param leg The leg name, or an empty string / null for all five.
 * \return 0 on success, non-zero if a leg failed or the name is unknown.
 */
static int run(const char* leg) {
  const std::string selected = (leg == nullptr) ? std::string() : leg;
  int ran = 0;
  if (selected.empty() || selected == "kernel") {
    gate_kernel();
    ++ran;
  }
  if (selected.empty() || selected == "scheme") {
    gate_scheme();
    ++ran;
  }
  if (selected.empty() || selected == "conduction") {
    gate_conduction();
    ++ran;
  }
  if (selected.empty() || selected == "bookkeeping") {
    gate_bookkeeping();
    ++ran;
  }
  if (selected.empty() || selected == "checkpoint") {
    gate_checkpoint();
    ++ran;
  }
  if (ran == 0) {
    std::fprintf(stderr, "unknown leg '%s'\n", leg);
    return 1;
  }
  if (failures != 0) {
    std::fprintf(stderr, "FAIL: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf("PASS: pore migration (M-d thermal)\n");
  return 0;
}

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init; also the leg selector.
 * \param argv `argv[1]` selects the leg (default: all five).
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run(argc > 1 ? argv[1] : nullptr);
  alouette::Runtime::finalize();
  return rc;
}
