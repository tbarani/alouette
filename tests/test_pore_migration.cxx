// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_pore_migration.cxx
 * \brief The pore-migration model (milestone M-a plus the M-d thermal smoke):
 *        the constitutive callables, the kernels against independently
 *        transcribed closed forms, the concentration diffusion in the
 *        frozen-phi limit, and a short evolving-temperature run.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "gold.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

constexpr double kTwoPi = 6.283185307179586;
constexpr double kEps = 2.2204460492503131e-16;

void check_true(const char* what, bool ok) {
  std::printf("  %-68s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

/// The SI constants of the SLOTH/PoroMigration reference run, transcribed from
/// PhysicalPropertiesOptions.hpp and the run's TestParameters (independently of
/// the model's own copies).
struct Thermo {
  /// Molar gas constant [J/(mol K)].
  double R;
  /// Avogadro constant [1/mol].
  double NA;
  /// Planck constant [J s].
  double H;
  /// Molar mass of UO2 [kg/mol].
  double M;
  /// Saturation pressure prefactor [Pa].
  double p0;
  /// Evaporation enthalpy [J/mol].
  double dH;
  /// Curvature ratio.
  double k;
  /// Solid molar concentration of the AC driving force [mol/m^3].
  double rhos;
  /// Scaled solid concentration of the constitutive law and the latent
  /// source (SLOTH's ConcUpdate receives rhos_tilde under the shared
  /// "solid_phase_concentration" key) [mol/m^3].
  double rhos_tilde;
};

Thermo si_thermo() {
  return Thermo{8.314462618, 6.02214076e23, 6.62607015e-34, 0.27003,
                std::exp(32.5081), 6.17e5, 1.0e4, 3.91e4, 5.0e-6};
}

Thermo nondim_thermo() {
  return Thermo{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0e4, 1.0, 1.0e-3};
}

double p_of(double phi) { return phi * phi * phi * (6.0 * phi * phi - 15.0 * phi + 10.0); }
double pp_of(double phi) { return 30.0 * phi * phi * (1.0 - phi) * (1.0 - phi); }
double ppp_of(double phi) { return 60.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi); }
/// The CONSTITUTIVE solid fraction: p clamped to [0, 1] (SLOTH's
/// Susceptibility.hpp clamp; see PoreMigration::interpolation_clamped).
double p_clamped_of(double phi) {
  return std::min(1.0, std::max(0.0, p_of(phi)));
}
/// d p_clamped/d phi: the unclamped derivative inside (0, 1), zero outside
/// (the clamped law is flat there).
double pp_clamped_of(double phi) {
  return (phi > 0.0 && phi < 1.0) ? pp_of(phi) : 0.0;
}

double rv_of(const Thermo& c, double T) {
  const double RT = c.R * T;
  return c.p0 / RT * std::exp(-c.dH / RT);
}
double drv_of(const Thermo& c, double T) {
  return rv_of(c, T) * (-1.0 / T + c.dH / (c.R * T * T));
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
  return p_clamped_of(phi) / as_of(c, T) +
         (1.0 - p_clamped_of(phi)) / av_of(c, T);
}
double rho_eq_of(const Thermo& c, double phi, double T) {
  return p_clamped_of(phi) * c.rhos_tilde +
         (1.0 - p_clamped_of(phi)) * rv_of(c, T);
}
double drho_eq_dphi_of(const Thermo& c, double phi, double T) {
  return pp_clamped_of(phi) * (c.rhos_tilde - rv_of(c, T));
}
double drho_eq_dT_of(const Thermo& c, double phi, double T) {
  return (1.0 - p_clamped_of(phi)) * drv_of(c, T);
}
double d_inv_av_of(const Thermo& c, double T) {
  return rv_of(c, T) / c.R *
         (c.dH / (c.R * T * T * T) - 2.0 / (T * T));
}
double dchi_dphi_of(const Thermo& c, double phi, double T) {
  return pp_clamped_of(phi) * (1.0 / as_of(c, T) - 1.0 / av_of(c, T));
}
double dchi_dT_of(const Thermo& c, double phi, double T) {
  const double d_inv = d_inv_av_of(c, T);
  return p_clamped_of(phi) * d_inv / c.k +
         (1.0 - p_clamped_of(phi)) * d_inv;
}
double psi_of_test(const Thermo& c, double phi, double rho, double T) {
  return psi_eq_of(c, T) +
         (rho - rho_eq_of(c, phi, T)) / (T * chi_of(c, phi, T));
}
double dpsi_drho_test(const Thermo& c, double phi, double T) {
  return 1.0 / (T * chi_of(c, phi, T));
}
double dpsi_dphi_test(const Thermo& c, double phi, double rho, double T) {
  const double psi = psi_of_test(c, phi, rho, T);
  return -(drho_eq_dphi_of(c, phi, T) +
           T * (psi - psi_eq_of(c, T)) * dchi_dphi_of(c, phi, T)) /
         (T * chi_of(c, phi, T));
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
double mobility_of_test(const Thermo& c, double phi, double T, double xi,
                        double diffu, int q_order) {
  double q = 0.0;
  if (q_order == 1) {
    q = phi;
  } else if (q_order == 3) {
    q = phi * phi * (3.0 - 2.0 * phi);
  } else {
    q = p_of(phi);
  }
  // SLOTH's PotentialMobility.hpp:113 clamps q to [0, 1]; the model's
  // potential_mobility does the same, so an unclamped q > 1 (phi > 1) cannot
  // make M_psi negative.
  q = std::min(1.0, std::max(0.0, q));
  return (1.0 - q) * xi * diffu * rv_of(c, T) / c.R;
}
double well_of(double phi, double omega) {
  return omega * phi * phi * (1.0 - phi) * (1.0 - phi);
}
double well_prime_of(double phi, double omega) {
  return 2.0 * omega * phi * (1.0 - phi) * (1.0 - 2.0 * phi);
}

/// Expect `fn` to throw std::invalid_argument; count one check either way.
template <typename Fn>
void expect_invalid(const char* what, Fn&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check_true(what, threw);
}

// ---------------------------------------------------------------------------
// Gate 1: the constitutive callables
// ---------------------------------------------------------------------------
void gate_constitutive() {
  std::printf("CASE pore_migration.constitutive\n");
  const alouette::PoreMigration si(alouette::PoreMigration::sloth_parameters());
  const Thermo c = si_thermo();
  const double T = 2000.0;
  const double omega = 12.0 * 0.57 / 1.0e-6;
  const double lambda = 1.5 * 0.57 * 1.0e-6;

  failures += gold::check("pore_migration.constitutive.rho_vap_eq_2000",
                          si.rho_vap_eq(T), rv_of(c, T), 1e-13);
  failures += gold::check("pore_migration.constitutive.a_vap_2000",
                          si.a_vap(T), av_of(c, T), 1e-13);
  failures += gold::check("pore_migration.constitutive.psi_eq_2000",
                          si.psi_eq(T), psi_eq_of(c, T), 1e-13);
  const double dpsi_eq_dT = c.dH / (T * T) - 2.5 * c.R / T;
  failures += gold::check("pore_migration.constitutive.dpsi_eq_dT_2000",
                          si.dpsi_eq_dT(T), dpsi_eq_dT, 1e-13);
  failures += gold::check("pore_migration.constitutive.omega", si.omega(),
                          omega, 1e-13);
  failures += gold::check("pore_migration.constitutive.lambda", si.lambda(),
                          lambda, 1e-13);
  failures += gold::check("pore_migration.constitutive.double_well_0p3",
                          si.double_well(0.3), well_of(0.3, omega), 1e-13);
  failures += gold::check(
      "pore_migration.constitutive.double_well_prime_0p3",
      si.double_well_prime(0.3), well_prime_of(0.3, omega), 1e-13);
  failures += gold::check("pore_migration.constitutive.rho_eq_0p3_2000",
                          si.rho_eq(0.3, T), rho_eq_of(c, 0.3, T), 1e-13);
  failures += gold::check("pore_migration.constitutive.chi_0p3_2000",
                          si.susceptibility(0.3, T), chi_of(c, 0.3, T),
                          1e-13);

  // ---- the constitutive clamp (the SI regularization) ---------------------
  //
  // The law's solid fraction is clamped to [0, 1] (SLOTH's Susceptibility.hpp
  // clamp; PoreMigration::interpolation_clamped). Two things are pinned here.
  // (a) Inside [0, 1] the clamp is a NO-OP, so the physical-range tests above
  // and the round trip below are untouched. (b) Outside it, the law pins to
  // the phase value: rho_eq, chi, the inversion and dpsi_dphi. The
  // NEGATIVE CONTROL records what the unclamped law does at phi = 1.44 with a
  // solid concentration: chi = p/a_s + (1-p)/a_v crosses ZERO (p - 1 > 1/k),
  // and the inversion returns the gas-susceptibility image of the solid
  // concentration, a spurious +60 in psi units that the SolidGas source
  // multiplies by rho_s = 3.91e4. That is the SI runaway this clamp removes.
  {
    double worst_clamp = 0.0;
    double worst_inside = 0.0;
    for (int a = -400; a <= 500; ++a) {
      const double phi = 0.005 * static_cast<double>(a);
      const double expected = std::min(1.0, std::max(0.0, p_of(phi)));
      worst_clamp = std::max(
          worst_clamp,
          std::abs(alouette::PoreMigration::interpolation_clamped(phi) -
                   expected));
      if (phi >= 0.0 && phi <= 1.0) {
        worst_inside = std::max(
            worst_inside,
            std::abs(alouette::PoreMigration::interpolation_clamped(phi) -
                     p_of(phi)));
      }
    }
    failures += gold::check_abs("pore_migration.constitutive.clamp_identity",
                                worst_clamp, 0.0, 0.0);
    failures += gold::check_abs("pore_migration.constitutive.clamp_noop_inside",
                                worst_inside, 0.0, 0.0);

    double worst_law = 0.0;
    double worst_dphi = 0.0;
    for (double phi : {1.0056, 1.44, -0.0044}) {
      const bool solid = phi > 1.0;
      const double rho_phase =
          solid ? si.params().rhos_tilde : si.rho_vap_eq(T);
      const double chi_phase =
          solid ? 1.0 / si.a_sol(T) : 1.0 / si.a_vap(T);
      worst_law = std::max(worst_law, std::abs(si.rho_eq(phi, T) - rho_phase));
      worst_law =
          std::max(worst_law, std::abs(si.susceptibility(phi, T) - chi_phase));
      worst_law = std::max(
          worst_law,
          std::abs(si.psi_of(phi, rho_phase, T) - si.psi_eq(T)));
      worst_dphi =
          std::max(worst_dphi, std::abs(si.dpsi_dphi(phi, rho_phase, T)));
    }
    failures += gold::check_abs(
        "pore_migration.constitutive.clamp_pins_phase_outside", worst_law, 0.0,
        0.0);
    failures += gold::check_abs(
        "pore_migration.constitutive.clamp_dpsi_dphi_flat_outside",
        worst_dphi, 0.0, 0.0);

    // The TRANSPORT mobility clamps its own q (SLOTH's PotentialMobility.hpp
    // line 113): for phi > 1 the unclamped q exceeds 1 and would make M_psi
    // NEGATIVE (measured -1.29e-16 at phi = 1.0056 in the SI set), a backward
    // diffusion. The clamp pins M_psi to exactly 0 there and to the full gas
    // mobility for phi < 0.
    failures += gold::check_abs(
        "pore_migration.constitutive.mobility_q_clamped_above_one",
        si.potential_mobility(1.0056, T), 0.0, 0.0);
    failures += gold::check(
        "pore_migration.constitutive.mobility_q_clamped_below_zero",
        si.potential_mobility(-0.0044, T),
        si.params().xi * si.params().diffusivity_vapor *
            si.rho_vap_eq(T) / si.params().gas_constant,
        1e-13);

    // The negative control: the UNCLAMPED law at phi = 1.44 and rho =
    // rhos_tilde. Its chi is negative, and the inversion returns the
    // asymptotic +R(rho_s_tilde - rho_v)/rho_v (the solid concentration read
    // through the gas susceptibility).
    const double phi_bad = 1.44;
    const double chi_unclamped = p_of(phi_bad) / as_of(c, T) +
                                 (1.0 - p_of(phi_bad)) / av_of(c, T);
    const double rho_eq_unclamped =
        p_of(phi_bad) * c.rhos_tilde + (1.0 - p_of(phi_bad)) * rv_of(c, T);
    const double spurious =
        (c.rhos_tilde - rho_eq_unclamped) / (T * chi_unclamped);
    gold::record("pore_migration.constitutive.unclamped_chi_at_1p44",
                 chi_unclamped);
    check_true(
        "the unclamped chi is NEGATIVE at phi=1.44 (the branch this clamp "
        "removes)",
        chi_unclamped < 0.0);
    failures += gold::check(
        "pore_migration.constitutive.unclamped_psi_dev_at_1p44", spurious,
        c.R * (c.rhos_tilde - rv_of(c, T)) / rv_of(c, T), 1e-3);
  }

  // ---- rho -> psi round trip ---------------------------------------------
  // TWO readings, because the identity's conditioning varies across the phase
  // range: d rho/d psi = T chi, and chi = p/a_s + (1-p)/a_v collapses to
  // ~1/a_s (three decades below the vapour value) as phi -> 1. A 1e-13
  // RELATIVE bound is therefore a property of the well-conditioned range
  // phi <= 0.9; the stiff corner phi -> 1 is checked against its own
  // conditioning bound (one ulp of rho divided by d rho/d psi at the same
  // state -- the same bookkeeping, not a loosened tolerance).
  {
    const alouette::PoreMigration nd(
        alouette::PoreMigration::nondim_parameters());
    const Thermo nc = nondim_thermo();
    double worst_rel = 0.0;
    double worst_ratio = 0.0;
    for (double temp : {0.8, 1.0, 1.2}) {
      const double psi_zero = psi_eq_of(nc, temp);
      for (int a = 0; a < 21; ++a) {
        const double phi = static_cast<double>(a) / 20.0;
        for (int b = 0; b < 21; ++b) {
          const double psi =
              psi_zero + static_cast<double>(b - 10) * 0.01;  // [-0.1, 0.1]
          const double rho = nd.rho_of(phi, psi, temp);
          const double back = nd.psi_of(phi, rho, temp);
          const double err = std::abs(back - psi);
          if (a <= 18) {
            worst_rel = std::max(
                worst_rel, err / std::max(std::abs(psi), 1e-300));
          }
          const double bound = 64.0 * kEps * std::max(std::abs(rho), 1.0) /
                               (temp * chi_of(nc, phi, temp));
          worst_ratio = std::max(worst_ratio, err / bound);
        }
      }
    }
    failures += gold::check_abs("pore_migration.constitutive.roundtrip_nondim",
                                worst_rel, 0.0, 1e-13);
    failures += gold::check_le(
        "pore_migration.constitutive.roundtrip_nondim_vs_conditioning",
        worst_ratio, 1.0);
  }
  // The SI round trip cannot beat its own conditioning: the identity is exact,
  // the arithmetic is not. Bound the error by the ulp of rho divided by
  // d rho/d psi at the same state -- the same-bookkeeping reference.
  {
    double worst_ratio = 0.0;
    double worst_err = 0.0;
    for (double temp : {1900.0, 2000.0, 2100.0}) {
      const double psi_zero = psi_eq_of(c, temp);
      for (int a = 0; a < 21; ++a) {
        const double phi = static_cast<double>(a) / 20.0;
        for (int b = 0; b < 21; ++b) {
          const double psi = psi_zero + static_cast<double>(b - 10) * 0.01;
          const double rho = si.rho_of(phi, psi, temp);
          const double back = si.psi_of(phi, rho, temp);
          const double err = std::abs(back - psi);
          const double bound =
              64.0 * kEps * std::max(std::abs(rho), 1.0) /
              (temp * chi_of(c, phi, temp));
          worst_ratio = std::max(worst_ratio, err / bound);
          worst_err = std::max(worst_err, err);
        }
      }
    }
    gold::record("pore_migration.constitutive.roundtrip_si_maxerr", worst_err);
    failures += gold::check_le(
        "pore_migration.constitutive.roundtrip_si_vs_conditioning",
        worst_ratio, 1.0);
  }

  // ---- finite-difference partials of psi_of -------------------------------
  {
    const alouette::PoreMigration nd(
        alouette::PoreMigration::nondim_parameters());
    const Thermo nc = nondim_thermo();
    struct State {
      double phi;
      double rho;
      double T;
    };
    const State points[3] = {
        {0.2, rho_eq_of(nc, 0.2, 0.8) + 0.02, 0.8},
        {0.5, rho_eq_of(nc, 0.5, 1.2) + 0.02, 1.2},
        {0.6, rho_eq_of(nc, 0.6, 0.9) - 0.02, 0.9},
    };
    const double steps[4] = {1e-4, 1e-5, 1e-6, 1e-7};
    const char* labels[4] = {"1e-4", "1e-5", "1e-6", "1e-7"};
    for (int s = 0; s < 4; ++s) {
      const double h = steps[s];
      double worst[3] = {0.0, 0.0, 0.0};
      for (const State& state : points) {
        const double phi = state.phi;
        const double rho = state.rho;
        const double T = state.T;
        const double fd_phi =
            (psi_of_test(nc, phi + h, rho, T) -
             psi_of_test(nc, phi - h, rho, T)) /
            (2.0 * h);
        const double fd_rho =
            (psi_of_test(nc, phi, rho + h, T) -
             psi_of_test(nc, phi, rho - h, T)) /
            (2.0 * h);
        const double fd_T = (psi_of_test(nc, phi, rho, T + h) -
                             psi_of_test(nc, phi, rho, T - h)) /
                            (2.0 * h);
        worst[0] = std::max(
            worst[0], std::abs(fd_phi - nd.dpsi_dphi(phi, rho, T)));
        worst[1] = std::max(
            worst[1], std::abs(fd_rho - nd.dpsi_drho(phi, T)));
        worst[2] =
            std::max(worst[2], std::abs(fd_T - nd.dpsi_dT(phi, rho, T)));
      }
      // h = 1e-4 is truncation-limited (h^2 psi'''/6, ~2e-6 at this state);
      // the smaller steps are roundoff-limited (eps |psi|/h, ~5e-9). Both
      // floors are measured, and 1e-5/1e-7 still pin the analytic partials to
      // five or more digits.
      const double tol = (s == 0) ? 1e-5 : 1e-7;
      char name[96];
      std::snprintf(name, sizeof(name),
                    "pore_migration.constitutive.fd_dpsi_dphi_%s", labels[s]);
      failures += gold::check_abs(name, worst[0], 0.0, tol);
      std::snprintf(name, sizeof(name),
                    "pore_migration.constitutive.fd_dpsi_drho_%s", labels[s]);
      failures += gold::check_abs(name, worst[1], 0.0, tol);
      std::snprintf(name, sizeof(name),
                    "pore_migration.constitutive.fd_dpsi_dT_%s", labels[s]);
      failures += gold::check_abs(name, worst[2], 0.0, tol);
    }
  }

  // ---- refusals -----------------------------------------------------------
  expect_invalid("refusal: thickness = 0", [] {
    auto q = alouette::PoreMigration::sloth_parameters();
    q.thickness = 0.0;
    (void)alouette::PoreMigration(q);
  });
  expect_invalid("refusal: sigma < 0", [] {
    auto q = alouette::PoreMigration::sloth_parameters();
    q.sigma = -1.0;
    (void)alouette::PoreMigration(q);
  });
  expect_invalid("refusal: mobility < 0", [] {
    auto q = alouette::PoreMigration::sloth_parameters();
    q.mobility = -1.0;
    (void)alouette::PoreMigration(q);
  });
  expect_invalid("refusal: diffusivity_vapor < 0", [] {
    auto q = alouette::PoreMigration::sloth_parameters();
    q.diffusivity_vapor = -1.0;
    (void)alouette::PoreMigration(q);
  });
  expect_invalid("refusal: xi < 0", [] {
    auto q = alouette::PoreMigration::sloth_parameters();
    q.xi = -1.0;
    (void)alouette::PoreMigration(q);
  });
  expect_invalid("refusal: curvature_ratio = 0", [] {
    auto q = alouette::PoreMigration::sloth_parameters();
    q.curvature_ratio = 0.0;
    (void)alouette::PoreMigration(q);
  });
  expect_invalid("refusal: rhos = 0", [] {
    auto q = alouette::PoreMigration::sloth_parameters();
    q.rhos = 0.0;
    (void)alouette::PoreMigration(q);
  });
  expect_invalid("refusal: rhos_tilde = 0", [] {
    auto q = alouette::PoreMigration::sloth_parameters();
    q.rhos_tilde = 0.0;
    (void)alouette::PoreMigration(q);
  });
  expect_invalid("refusal: temp_ref = 0", [] {
    auto q = alouette::PoreMigration::sloth_parameters();
    q.temp_ref = 0.0;
    (void)alouette::PoreMigration(q);
  });
  expect_invalid("refusal: kappa_s < 0", [] {
    auto q = alouette::PoreMigration::sloth_parameters();
    q.kappa_s = -1.0;
    (void)alouette::PoreMigration(q);
  });
  expect_invalid("refusal: kappa_g < 0", [] {
    auto q = alouette::PoreMigration::sloth_parameters();
    q.kappa_g = -1.0;
    (void)alouette::PoreMigration(q);
  });
  expect_invalid("refusal: cp_s = 0", [] {
    auto q = alouette::PoreMigration::sloth_parameters();
    q.cp_s = 0.0;
    (void)alouette::PoreMigration(q);
  });
  expect_invalid("refusal: cp_g = 0", [] {
    auto q = alouette::PoreMigration::sloth_parameters();
    q.cp_g = 0.0;
    (void)alouette::PoreMigration(q);
  });
  expect_invalid("refusal: a non-finite parameter", [] {
    auto q = alouette::PoreMigration::sloth_parameters();
    q.sigma = std::nan("");
    (void)alouette::PoreMigration(q);
  });
  expect_invalid("refusal: q_order = 2", [] {
    auto q = alouette::PoreMigration::sloth_parameters();
    q.q_order = 2;
    (void)alouette::PoreMigration(q);
  });
  // ---- the temperature switch (M-d) ---------------------------------------
  // evolve_temperature no longer refuses: it constructs, opts field 1 into the
  // flux path, keeps its stabilization at zero, and remains non-conserved.
  {
    auto q = alouette::PoreMigration::nondim_parameters();
    q.evolve_temperature = true;
    const alouette::PoreMigration thermal(q);
    check_true("evolve_temperature = true constructs", true);
    check_true("evolve_temperature: has_flux(1)", thermal.has_flux(1));
    check_true("evolve_temperature: has_flux(2) unchanged", thermal.has_flux(2));
    check_true("evolve_temperature: has_flux(0) false",
               !thermal.has_flux(0));
    check_true("evolve_temperature: stabilization(1) == 0",
               thermal.stabilization(1) == 0.0);
    check_true("evolve_temperature: conserves_mass(1) == false",
               !thermal.conserves_mass(1));
  }
  // The held-gradient E form with LIVE thermodynamics is legal now that the
  // geometry hook exists: the model forms Theta from the caller-owned layout
  // and evaluates every temperature-dependent quantity on it. The geometry is
  // required at KERNEL EVALUATION (not construction), so the no-geometry
  // configuration constructs and refuses its first step collectively; with a
  // layout set it steps.
  expect_invalid("refusal: non-finite imposed_gradient", [] {
    auto q = alouette::PoreMigration::sloth_parameters();
    q.evolve_temperature = true;
    q.mobility = 0.0;
    q.diffusivity_vapor = 0.0;
    q.imposed_gradient = std::nan("");
    (void)alouette::PoreMigration(q);
  });
  expect_invalid("refusal: non-finite reference_diffusivity_T", [] {
    auto q = alouette::PoreMigration::sloth_parameters();
    q.reference_diffusivity_T = std::nan("");
    (void)alouette::PoreMigration(q);
  });
  expect_invalid("refusal: imposed_gradient with a frozen T", [] {
    auto q = alouette::PoreMigration::sloth_parameters();
    q.imposed_gradient = 1.0;
    (void)alouette::PoreMigration(q);
  });

  // ---- the affine mode's geometry requirement (at kernel evaluation) -------
  //
  // The model can no longer forbid imposed_gradient with live dynamics: the
  // geometry hook makes the coupled held-gradient mode correct. What it does
  // require is the caller-owned layout, and THAT check lives in the kernels
  // (the constructor cannot know when the caller will set it). Both branches
  // run the SAME nondim state; the only difference is set_geometry.
  {
    auto q = alouette::PoreMigration::nondim_parameters();
    q.evolve_temperature = true;
    q.mobility = 250.0;
    q.diffusivity_vapor = 1.0e-3;
    q.imposed_gradient = 0.05;
    const alouette::SpectralGrid grid(16, 16, kTwoPi, kTwoPi);

    alouette::PoreMigration without_geometry(q);
    check_true("imposed_gradient with live mobility and D_v constructs", true);
    check_true("has_geometry() is false before set_geometry",
               !without_geometry.has_geometry());
    alouette::StabilizedSemiImplicit solver(grid, without_geometry, 1.0e-3);
    for (int j = 0; j < solver.field(0).extent(1); ++j) {
      for (int i = 0; i < solver.field(0).extent(0); ++i) {
        solver.field(0).host(i, j) = 0.5;
        solver.field(1).host(i, j) = q.temp_ref;
        solver.field(2).host(i, j) =
            without_geometry.rho_eq(0.5, q.temp_ref);
      }
    }
    bool threw = false;
    try {
      solver.step();
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check_true("refusal: affine mode without set_geometry at the first step",
               threw);

    alouette::PoreMigration with_geometry(q);
    alouette::PoreGeometryLayout layout;
    layout.origin_y = 0.0;
    layout.dy = grid.dy;
    layout.ly = grid.Ly;
    layout.local_y0 = 0;
    layout.ny = 16;
    with_geometry.set_geometry(layout);
    check_true("has_geometry() is true after set_geometry",
               with_geometry.has_geometry());
    alouette::StabilizedSemiImplicit affine_solver(grid, with_geometry, 1.0e-3);
    for (int j = 0; j < affine_solver.field(0).extent(1); ++j) {
      for (int i = 0; i < affine_solver.field(0).extent(0); ++i) {
        affine_solver.field(0).host(i, j) = 0.5;
        affine_solver.field(1).host(i, j) = q.temp_ref;
        affine_solver.field(2).host(i, j) =
            with_geometry.rho_eq(0.5, q.temp_ref);
      }
    }
    bool stepped = true;
    try {
      affine_solver.step();
    } catch (const std::exception&) {
      stepped = false;
    }
    check_true("affine mode with a geometry set steps", stepped);
  }

  {
    alouette::Field<double> f0("phi", 4, 4, 1);
    alouette::Field<double> f1("T", 4, 4, 1);
    alouette::Field<double> f2("rho", 4, 4, 1);
    alouette::ConstFields us{std::cref(f0), std::cref(f1), std::cref(f2)};
    alouette::Fields ns{std::ref(f0), std::ref(f1), std::ref(f2)};
    bool threw = false;
    try {
      si.explicit_rhs(us, ns);
    } catch (const std::logic_error&) {
      threw = true;
    }
    check_true("refusal: the derivative-free explicit_rhs", threw);
  }
  std::printf("\n");
}

// ---------------------------------------------------------------------------
// Gate 2: the kernels against independently transcribed closed forms
// ---------------------------------------------------------------------------
void gate_kernel_vs_callable() {
  std::printf("CASE pore_migration.kernel_vs_callable\n");
  constexpr int N = 32;
  const alouette::SpectralGrid grid(N, N, kTwoPi, kTwoPi);
  const alouette::PoreMigrationParams params =
      alouette::PoreMigration::nondim_parameters();
  const alouette::PoreMigration model(params);
  const Thermo c = nondim_thermo();
  const double omega = 12.0 * params.sigma / params.thickness;
  const double lambda = 1.5 * params.sigma * params.thickness;
  const double mobility = params.mobility;
  const double rhos = params.rhos;
  const double latent_scale = params.xi * params.rhos_tilde;
  const double dref = 0.5 * params.xi * params.diffusivity_vapor;
  const int q_order = params.q_order;

  alouette::Field<double> phi_f("phi", N, N, 1);
  alouette::Field<double> T_f("T", N, N, 1);
  alouette::Field<double> rho_f("rho", N, N, 1);
  std::vector<alouette::Field<double>> grad;
  grad.emplace_back("gphi_x", N, N, 1);
  grad.emplace_back("gphi_y", N, N, 1);
  grad.emplace_back("gT_x", N, N, 1);
  grad.emplace_back("gT_y", N, N, 1);
  grad.emplace_back("grho_x", N, N, 1);
  grad.emplace_back("grho_y", N, N, 1);
  std::vector<alouette::Field<double>> lap;
  lap.emplace_back("lap_phi", N, N, 1);
  lap.emplace_back("lap_T", N, N, 1);
  lap.emplace_back("lap_rho", N, N, 1);

  // The reference densities and fluxes, computed cell by cell from the
  // transcribed thermodynamics while the state is filled.
  std::vector<double> n0_ref(static_cast<std::size_t>(N) * N);
  std::vector<double> n2_ref(static_cast<std::size_t>(N) * N);
  std::vector<double> jx_ref(static_cast<std::size_t>(N) * N);
  std::vector<double> jy_ref(static_cast<std::size_t>(N) * N);
  std::vector<double> jx_no_phi(static_cast<std::size_t>(N) * N);
  std::vector<double> jy_no_phi(static_cast<std::size_t>(N) * N);
  std::vector<double> jx_no_T(static_cast<std::size_t>(N) * N);
  std::vector<double> jy_no_T(static_cast<std::size_t>(N) * N);

  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < N; ++i) {
      const double x = static_cast<double>(i) * grid.dx;
      const double y = static_cast<double>(j) * grid.dy;
      // The temperature varies by +-0.1 around 0.8 rather than the plan's
      // 1 + 0.05 cos(y): with the non-dimensional dH/R = 1, T = 1 is the
      // stationary point of rho_vap_eq(T) AND chi + T chi_T ~ 0 there, so the
      // dpsi_dT chain term would be ~1e-6 of the flux and the teeth below
      // could not prove it is present. At 0.8 +- 0.1 it carries >1% of J.
      const double phi = 0.5 + 0.2 * std::cos(x) + 0.1 * std::sin(y);
      const double T = 0.8 + 0.1 * std::cos(y);
      const double rv = rv_of(c, T);
      const double pert = 0.01 * std::cos(2.0 * x) * std::sin(y);
      const double rho = rho_eq_of(c, phi, T) + pert;

      const double dphi_dx = -0.2 * std::sin(x);
      const double dphi_dy = 0.1 * std::cos(y);
      const double gT_y = -0.1 * std::sin(y);
      const double dreq_dphi = drho_eq_dphi_of(c, phi, T);
      const double dreq_dT = drho_eq_dT_of(c, phi, T);
      const double grho_x = dreq_dphi * dphi_dx - 0.02 * std::sin(2.0 * x) * std::sin(y);
      const double grho_y = dreq_dphi * dphi_dy + dreq_dT * gT_y +
                            0.01 * std::cos(2.0 * x) * std::cos(y);
      const double lap_phi = -0.2 * std::cos(x) - 0.1 * std::sin(y);
      const double lap_T = -0.1 * std::cos(y);
      const double gg = -1.0 / T + c.dH / (c.R * T * T);
      const double gg_prime = 1.0 / (T * T) - 2.0 * c.dH / (c.R * T * T * T);
      const double rvpp = rv * (gg * gg + gg_prime);
      const double lap_rho =
          ppp_of(phi) * (c.rhos_tilde - rv) *
              (dphi_dx * dphi_dx + dphi_dy * dphi_dy) +
          dreq_dphi * lap_phi - 2.0 * pp_of(phi) * drv_of(c, T) * dphi_dy * gT_y +
          (1.0 - p_of(phi)) * rvpp * gT_y * gT_y + dreq_dT * lap_T -
          0.05 * std::cos(2.0 * x) * std::sin(y);

      phi_f.host(i, j) = phi;
      T_f.host(i, j) = T;
      rho_f.host(i, j) = rho;
      grad[0].host(i, j) = dphi_dx;
      grad[1].host(i, j) = dphi_dy;
      grad[2].host(i, j) = 0.0;
      grad[3].host(i, j) = gT_y;
      grad[4].host(i, j) = grho_x;
      grad[5].host(i, j) = grho_y;
      lap[0].host(i, j) = lap_phi;
      lap[1].host(i, j) = lap_T;
      lap[2].host(i, j) = lap_rho;

      const double psi = psi_of_test(c, phi, rho, T);
      const double n0 = -mobility * well_prime_of(phi, omega) +
                        mobility * pp_of(phi) * rhos * T *
                            (psi - psi_eq_of(c, T));
      // The corrected source (fix-9): d_t rho = div(M_psi grad psi) +
      // (rho_phi - b) d_t phi with b = p' xi rhos_tilde and the FULL phase
      // rate d_t phi = N_0 + M lambda lap(phi) (the Laplacian half lives in
      // the implicit symbol, so N_0 alone is not the continuum rate).
      const double n0_full = n0 + mobility * lambda * lap_phi;
      // The FULL constitutive derivative at fixed psi: the C_phi (psi - psi_eq)
      // chain term is load-bearing off equilibrium. The old transcription used
      // rho_eq_phi alone, which is what let the kernel's omission survive this
      // gate (ora-6 on d3de8b4).
      const double rho_phi_full =
          drho_eq_dphi_of(c, phi, T) +
          T * (psi - psi_eq_of(c, T)) * dchi_dphi_of(c, phi, T);
      const double src_coeff = rho_phi_full - pp_of(phi) * latent_scale;
      const double n2 = -dref * lap_rho + src_coeff * n0_full;
      const double mp = mobility_of_test(c, phi, T, params.xi,
                                         params.diffusivity_vapor, q_order);
      const double dpr = dpsi_drho_test(c, phi, T);
      const double dpp = dpsi_dphi_test(c, phi, rho, T);
      const double dpT = dpsi_dT_test(c, phi, rho, T);
      const std::size_t index = static_cast<std::size_t>(j) * N + i;
      n0_ref[index] = n0;
      n2_ref[index] = n2;
      jx_ref[index] = mp * (dpr * grho_x + dpp * dphi_dx);
      jy_ref[index] = mp * (dpr * grho_y + dpp * dphi_dy + dpT * gT_y);
      jx_no_phi[index] = mp * (dpr * grho_x);
      jy_no_phi[index] = mp * (dpr * grho_y + dpT * gT_y);
      jx_no_T[index] = jx_ref[index];
      jy_no_T[index] = mp * (dpr * grho_y + dpp * dphi_dy);
    }
  }

  alouette::FieldDerivatives derivs;
  derivs.n_fields = 3;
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

  // The full n_fields * dim flux layout (a * dim + c): field 2 owns indices
  // 4 and 5. The other slabs are prefilled with a sentinel and must stay
  // untouched, per Model::flux_density's contract.
  constexpr double kSentinel = 12345.0;
  std::vector<alouette::Field<double>> flux;
  for (int a = 0; a < 3; ++a) {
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

  double err_n0 = 0.0;
  double err_n1 = 0.0;
  double err_n2 = 0.0;
  double err_j = 0.0;
  double max_j = 0.0;
  double phi_drop = 0.0;
  double T_drop = 0.0;
  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < N; ++i) {
      const std::size_t index = static_cast<std::size_t>(j) * N + i;
      err_n0 = std::max(err_n0, std::abs(n0.host(i, j) - n0_ref[index]));
      err_n1 = std::max(err_n1, std::abs(n1.host(i, j)));
      err_n2 = std::max(err_n2, std::abs(n2.host(i, j) - n2_ref[index]));
      const double jx = flux[4].host(i, j);
      const double jy = flux[5].host(i, j);
      err_j = std::max(err_j, std::abs(jx - jx_ref[index]));
      err_j = std::max(err_j, std::abs(jy - jy_ref[index]));
      max_j = std::max(max_j, std::max(std::abs(jx_ref[index]),
                                       std::abs(jy_ref[index])));
      phi_drop = std::max(phi_drop,
                          std::max(std::abs(jx_ref[index] - jx_no_phi[index]),
                                   std::abs(jy_ref[index] - jy_no_phi[index])));
      T_drop = std::max(T_drop,
                        std::max(std::abs(jx_ref[index] - jx_no_T[index]),
                                 std::abs(jy_ref[index] - jy_no_T[index])));
    }
  }
  failures += gold::check_abs("pore_migration.kernel.N_phi_maxerr", err_n0, 0.0,
                              1e-12);
  failures += gold::check_abs("pore_migration.kernel.N_T_maxerr", err_n1, 0.0,
                              0.0);
  failures += gold::check_abs("pore_migration.kernel.N_rho_maxerr", err_n2,
                              0.0, 1e-12);
  failures += gold::check_abs("pore_migration.kernel.J_maxerr", err_j, 0.0,
                              1e-12);

  // Non-vacuity teeth: each chain-rule term must move the flux by at least one
  // percent of its own scale, so a term silently dropped by a kernel cannot
  // hide behind a small absolute error.
  gold::record("pore_migration.kernel.J_scale", max_j);
  gold::record("pore_migration.kernel.drop_dpsi_dphi_relative",
               phi_drop / max_j);
  gold::record("pore_migration.kernel.drop_dpsi_dT_relative", T_drop / max_j);
  check_true("teeth: dropping the dpsi_dphi term moves J by >= 1e-2",
             phi_drop >= 1e-2 * max_j);
  check_true("teeth: dropping the dpsi_dT term moves J by >= 1e-2",
             T_drop >= 1e-2 * max_j);

  bool untouched = true;
  for (int a = 0; a < 2; ++a) {
    for (int axis = 0; axis < 2; ++axis) {
      const alouette::Field<double>& f =
          flux[static_cast<std::size_t>(a * 2 + axis)];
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
  std::printf("\n");
}

// ---------------------------------------------------------------------------
// Gate 3: concentration diffusion at frozen phi
// ---------------------------------------------------------------------------
double concentration_amplitude(const alouette::StabilizedSemiImplicit& solver) {
  const alouette::Field<double>& rho = solver.field(2);
  const int nx = rho.extent(0);
  const int ny = rho.extent(1);
  double local = 0.0;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double x =
          static_cast<double>(solver.local_x0() + i) * solver.grid().dx;
      local += rho.host(i, j) * std::cos(x);
    }
  }
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  const int nxp = solver.grid().Nx;
  const int nyp = solver.grid().Ny;
  return 2.0 * global / static_cast<double>(nxp * nyp);
}

// ---------------------------------------------------------------------------
// Gate: a non-finite COMPUTED right-hand side is refused before the write.
// ---------------------------------------------------------------------------
// 2026-11-19 hostile-overshoot finding: the frozen branch used to check only
// the incoming state, so a diverging run committed a NaN density (hence a
// NaN state) for one full step; the next call's state check then fired.
// The gate below builds the same diverging fixture the GPU probe used
// (phi overshooting both wells, dt too large for the unclamped quartic) and
// pins that step 1 already refuses with the computed-result message.
void gate_nonfinite_result_refusal() {
  std::printf("CASE pore_migration.nonfinite_result_refusal\n");
  constexpr int N = 16;
  const alouette::PoreMigrationParams params =
      alouette::PoreMigration::nondim_parameters();
  const alouette::PoreMigration model(params);
  const alouette::SpectralGrid grid(N, 12, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, model, 0.017);
  solver.set_dealiasing(false);
  for (int j = 0; j < solver.field(0).extent(1); ++j) {
    for (int i = 0; i < solver.field(0).extent(0); ++i) {
      const double x = kTwoPi * i / N;
      const double y = kTwoPi * j / 12;
      const double phi = 0.5 + 0.62 * std::cos(x) + 0.38 * std::sin(y);
      const double T = 0.8 + 0.12 * std::cos(y) + 0.05 * std::sin(x);
      solver.field(0).host(i, j) = phi;
      solver.field(1).host(i, j) = T;
      solver.field(2).host(i, j) = model.rho_eq(phi, T);
    }
  }
  // Step until the refusal (the Host probe measured the runaway at step 4:
  // the computed density overflows while the incoming state is still finite,
  // so the old state-only check could not fire yet).
  std::vector<std::vector<double>> last_good;
  for (int a = 0; a < solver.n_fields(); ++a)
    last_good.push_back(
        std::vector<double>(solver.field(a).data(),
                            solver.field(a).data() + solver.field(a).size()));
  bool threw = false;
  int refused_step = -1;
  std::string message;
  for (int step = 1; step <= 6; ++step) {
    try {
      solver.step();
    } catch (const std::runtime_error& error) {
      threw = true;
      refused_step = step;
      message = error.what();
      break;
    }
    for (int a = 0; a < solver.n_fields(); ++a)
      last_good[static_cast<std::size_t>(a)].assign(
          solver.field(a).data(),
          solver.field(a).data() + solver.field(a).size());
  }
  check_true("a diverging run is refused within six steps", threw);
  check_true("the refusal happens before overflow (step <= 5)",
             refused_step > 0 && refused_step <= 5);
  // guarded_cells deliberately replaces the inner message, so the visible
  // contract is the hook that refused -- the explicit right-hand side, whose
  // frozen branch now also checks its computed result -- not the wording.
  check_true("the refusal comes from the explicit right-hand side",
             message.find("the explicit right-hand side") != std::string::npos);
  // The refused step must not have mutated the state: it equals the last
  // successfully completed step byte-for-byte (the density refusal fires
  // inside compute_nhat, before apply_update).
  bool untouched = true;
  for (int a = 0; a < solver.n_fields(); ++a) {
    const auto& f = solver.field(a);
    for (std::size_t q = 0; q < f.size(); ++q)
      untouched = untouched && f.data()[q] == last_good[static_cast<std::size_t>(a)][q];
  }
  check_true("the refused step left the state untouched", untouched);
  std::printf("\n");
}

void gate_psi_diffusion() {
  std::printf("CASE pore_migration.psi_diffusion\n");
  constexpr int N = 32;
  constexpr double kA0 = 0.05;
  const double dt = 0.01;

  alouette::PoreMigrationParams params =
      alouette::PoreMigration::nondim_parameters();
  params.mobility = 0.0;  // phi frozen
  // The DEFAULT reference diffusivity (0.5 xi D_v) is the midpoint of the
  // physical mobility's range, and at this fixture D_eff lands within 2e-5 of
  // 2 D_ref: the first-order error term (D_eff - 2 D_ref) D_eff/2 nearly
  // cancels and the observed convergence is second order. The first-order
  // regime the continuum leg pins is exposed by moving D_ref AWAY from the
  // midpoint; the scheme-factor leg uses the same value, so both legs test
  // one scheme.
  params.reference_diffusivity_rho = 0.1;
  const alouette::PoreMigration model(params);
  const alouette::SpectralGrid grid(N, N, kTwoPi, kTwoPi);

  const Thermo c = nondim_thermo();
  const double phi = 0.3;
  const double T = 1.0;
  const double p = p_of(phi);
  const double d_eff = params.xi * params.diffusivity_vapor * (1.0 - p) /
                       (1.0 - p + p / params.curvature_ratio);
  const double d_ref = params.reference_diffusivity_rho;
  const double rho_zero = rho_eq_of(c, phi, T);

  const auto make_solver = [&](double step) {
    auto solver = std::make_unique<alouette::StabilizedSemiImplicit>(
        grid, model, step);
    const int nx = solver->field(2).extent(0);
    const int ny = solver->field(2).extent(1);
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x =
            static_cast<double>(solver->local_x0() + i) * grid.dx;
        solver->field(0).host(i, j) = phi;
        solver->field(1).host(i, j) = T;
        solver->field(2).host(i, j) = rho_zero + kA0 * std::cos(x);
      }
    }
    return solver;
  };

  // ---- the scheme's own factor -------------------------------------------
  double a_full = 0.0;
  {
    auto solver = make_solver(dt);
    for (int n = 0; n < 50; ++n) {
      solver->step();
    }
    a_full = concentration_amplitude(*solver);
  }
  const double factor = (1.0 - dt * (d_eff - d_ref)) / (1.0 + dt * d_ref);
  const double predicted = kA0 * std::pow(factor, 50.0);
  failures += gold::check("pore_migration.psi_diffusion.scheme_factor",
                          a_full, predicted, 1e-12);
  const double a_exact = kA0 * std::exp(-d_eff * 0.5);
  gold::record("pore_migration.psi_diffusion.D_eff", d_eff);
  gold::record("pore_migration.psi_diffusion.A_exact", a_exact);

  // ---- first-order convergence at the same final time --------------------
  double a_half = 0.0;
  {
    auto solver_half = make_solver(dt / 2.0);
    for (int n = 0; n < 100; ++n) {
      solver_half->step();
    }
    a_half = concentration_amplitude(*solver_half);
  }
  const double e_full = std::abs(a_full - a_exact);
  const double e_half = std::abs(a_half - a_exact);
  const double ratio = e_full / e_half;
  gold::record("pore_migration.psi_diffusion.error_dt", e_full);
  gold::record("pore_migration.psi_diffusion.error_dt_half", e_half);
  gold::record("pore_migration.psi_diffusion.order_ratio", ratio);
  check_true("first order: e(dt)/e(dt/2) in [1.9, 2.1]",
             ratio >= 1.9 && ratio <= 2.1);
  failures += gold::check("pore_migration.psi_diffusion.continuum_dt_half",
                          a_half, a_exact, 1e-2);
  std::printf("\n");
}

// ---------------------------------------------------------------------------
// Gate 4 (M-d phase 1): the evolving-temperature smoke
// ---------------------------------------------------------------------------
void gate_thermal_smoke() {
  std::printf("CASE pore_migration.thermal_smoke\n");
  constexpr int N = 64;
  constexpr double kDt = 1.0e-3;
  constexpr int kSteps = 20;
  // A smooth wave inside the GAS well (the well the linearisation gate uses:
  // phi = 0.1 keeps p' = 0.243, so the latent coupling is live while the
  // explicit double well stays in its restoring range). No interface: this is
  // a finiteness/positivity smoke, not a conduction gate (that is M-d's G5).
  constexpr double kPhiMean = 0.1;
  constexpr double kPhiWave = 0.02;
  constexpr double kTemperatureMean = 1.0;
  constexpr double kTemperatureWave = 0.05;

  alouette::PoreMigrationParams params =
      alouette::PoreMigration::nondim_parameters();
  params.evolve_temperature = true;  // E = 0: the free periodic problem
  params.mobility = 1.0;
  const alouette::PoreMigration model(params);
  const alouette::SpectralGrid grid(N, N, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);

  // The initial temperature is kept: the non-vacuity check below compares
  // against it, not against the mean, because a FROZEN 0.05 cosine is already
  // "away from its mean by 0.05" and would pass a mean-based check.
  alouette::Field<double> temperature_initial(
      "T_initial", solver.field(1).extent(0), solver.field(1).extent(1));
  for (int j = 0; j < solver.field(0).extent(1); ++j) {
    const double y = grid.dy * static_cast<double>(solver.local_y0() + j);
    for (int i = 0; i < solver.field(0).extent(0); ++i) {
      const double x = grid.dx * static_cast<double>(solver.local_x0() + i);
      const double phi = kPhiMean + kPhiWave * std::cos(x);
      const double T = kTemperatureMean + kTemperatureWave * std::cos(y);
      solver.field(0).host(i, j) = phi;
      solver.field(1).host(i, j) = T;
      temperature_initial.host(i, j) = T;
      // rho = rho_eq puts psi = psi_eq pointwise, so the phase-change drive
      // starts at zero and the smoke exercises the conduction and the thermal
      // source, not an initial constitutive transient.
      solver.field(2).host(i, j) = model.rho_eq(phi, T);
    }
  }

  for (int n = 0; n < kSteps; ++n) {
    solver.step();
  }

  // Every field finite, and the temperature POSITIVE: the thermodynamics
  // requires it, and a cooled-through state would be a silent NaN two steps
  // later. Collected locally, then reduced (house rule 8: global reductions).
  bool local_finite = true;
  double local_t_min = std::numeric_limits<double>::infinity();
  double local_t_moved = 0.0;
  for (int a = 0; a < solver.n_fields(); ++a) {
    const alouette::Field<double>& f = solver.field(a);
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = 0; i < f.extent(0); ++i) {
        const double value = f.host(i, j);
        local_finite = local_finite && std::isfinite(value);
        if (a == 1) {
          local_t_min = std::min(local_t_min, value);
          local_t_moved = std::max(
              local_t_moved,
              std::abs(value - temperature_initial.host(i, j)));
        }
      }
    }
  }
  int finite = 0;
  double t_min = 0.0;
  double t_moved = 0.0;
  const int finite_flag = local_finite ? 1 : 0;
  MPI_Allreduce(&finite_flag, &finite, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
  MPI_Allreduce(&local_t_min, &t_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&local_t_moved, &t_moved, 1, MPI_DOUBLE, MPI_MAX,
                MPI_COMM_WORLD);

  check_true("every field is finite after 20 evolving-T steps", finite != 0);
  check_true("the temperature stays positive", t_min > 0.0);
  // Non-vacuity against the INITIAL PROFILE (not against the mean): a frozen
  // temperature would leave the 0.05 cosine exactly in place, and comparing
  // with the initial field is the only form that cannot pass for a dead
  // equation.
  check_true("T moved away from its initial profile", t_moved > 1e-6);

  double local_phi = 0.0;
  {
    const alouette::Field<double>& f = solver.field(0);
    for (int j = 0; j < f.extent(1); ++j)
      for (int i = 0; i < f.extent(0); ++i) local_phi += f.host(i, j);
  }
  double total_phi = 0.0;
  MPI_Allreduce(&local_phi, &total_phi, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  const double mean_phi = total_phi / (static_cast<double>(grid.Nx) *
                                       static_cast<double>(grid.Ny));

  gold::record("pore_migration.thermal_smoke.T_min", t_min);
  gold::record("pore_migration.thermal_smoke.T_max_move_from_ic", t_moved);
  gold::record("pore_migration.thermal_smoke.mean_phi", mean_phi);
  std::printf("\n");
}

}  // namespace

/**
 * \brief Run the selected gate(s).
 * \param gate The gate name, or an empty string / null for all four.
 * \return 0 on success, non-zero if a gate failed or the name is unknown.
 */
static int run(const char* gate) {
  const std::string selected = (gate == nullptr) ? std::string() : gate;
  int ran = 0;
  if (selected.empty() || selected == "constitutive") {
    gate_constitutive();
    ++ran;
  }
  if (selected.empty() || selected == "kernel_vs_callable") {
    gate_kernel_vs_callable();
    ++ran;
  }
  if (selected.empty() || selected == "nonfinite_result_refusal") {
    gate_nonfinite_result_refusal();
    ++ran;
  }
  if (selected.empty() || selected == "psi_diffusion") {
    gate_psi_diffusion();
    ++ran;
  }
  if (selected.empty() || selected == "thermal_smoke") {
    gate_thermal_smoke();
    ++ran;
  }
  if (ran == 0) {
    std::fprintf(stderr, "unknown gate '%s'\n", gate);
    return 1;
  }
  if (failures != 0) {
    std::fprintf(stderr, "FAIL: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf("PASS: pore migration (M-a + the M-d thermal smoke)\n");
  return 0;
}

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init; also the gate selector.
 * \param argv `argv[1]` selects the gate (default: all four).
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run(argc > 1 ? argv[1] : nullptr);
  alouette::Runtime::finalize();
  return rc;
}
