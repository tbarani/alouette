// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PoreConstitutive.h
 * \brief Unified Host and CUDA pointwise constitutive algebra for
 *        PoreMigration.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/models/PoreMigrationParams.h"

#include <type_traits>

#ifdef ALOUETTE_HAVE_GPU
#include <Kokkos_Core.hpp>
#include <Kokkos_MathematicalFunctions.hpp>
/// Annotation for the shared Host and CUDA constitutive kernels.
#define ALOUETTE_PORE_INLINE KOKKOS_INLINE_FUNCTION
/// Exponential helper matching the target execution space.
#define ALOUETTE_PORE_EXP Kokkos::exp
/// Logarithm helper matching the target execution space.
#define ALOUETTE_PORE_LOG Kokkos::log
#else
#include <cmath>
/// Annotation for the shared Host-only constitutive kernels.
#define ALOUETTE_PORE_INLINE inline
/// Exponential helper matching the target execution space.
#define ALOUETTE_PORE_EXP std::exp
/// Logarithm helper matching the target execution space.
#define ALOUETTE_PORE_LOG std::log
#endif

namespace alouette::detail {

/// The 2 pi of the thermal wavelength, named as in the Host source.
inline constexpr double kPoreTwoPi = 6.283185307179586;
/// The 3/2 coefficient of the log in `psi_eq`, as in the Host source.
inline constexpr double kPoreLogOnePointFive = 1.5;
/// The bare 1.5 of the reference's ThetaPsi coefficient.
inline constexpr double kPoreOnePointFive = 1.5;

/**
 * \brief Precomputed temperature-only constitutive quantities at one cell.
 *
 * Captures the single `exp()` and two `log()` evaluations needed per cell so
 * `evaluate_cell_thermo` and `evaluate_cell_thermo_potential` run without
 * further transcendental calls while preserving 0-ULP agreement with
 * `PoreMigration::psi_eq`.
 */
struct ThermalPoint {
  double T{0.0};                  ///< Temperature [K].
  double rho_vap_eq{0.0};         ///< Saturation vapor concentration [mol/m^3].
  double a_vap{0.0};              ///< Vapor susceptibility [J m^3/mol^2].
  double a_sol{0.0};              ///< Solid susceptibility [J m^3/mol^2].
  double psi_eq{0.0};             ///< Equilibrium potential [J/(mol K)].
  double drho_vap_eq_dT{0.0};     ///< d rho_vap_eq / dT.
  double dpsi_eq_dT{0.0};         ///< d psi_eq / dT.
  double d_inverse_avap_dT{0.0};  ///< d(1 / a_vap) / dT.
};

/**
 * \brief All pointwise constitutive values and partials at one cell.
 */
struct CellThermo {
  double p{0.0};                   ///< Clamped constitutive solid fraction.
  double pp{0.0};                  ///< Clamped constitutive derivative p'(phi).
  double chi{0.0};                 ///< Susceptibility chi(phi, T).
  double rho_eq{0.0};              ///< Equilibrium concentration rho_eq(phi, T).
  double psi{0.0};                 ///< Potential mu / T [J/(mol K)].
  double rho_phi{0.0};             ///< Full fixed-psi derivative d rho / d phi.
  double dpsi_drho{0.0};           ///< Fixed-phi, fixed-T derivative d psi / d rho.
  double dpsi_dphi{0.0};           ///< Fixed-rho, fixed-T derivative d psi / d phi.
  double dpsi_dT{0.0};             ///< Fixed-rho, fixed-phi derivative d psi / dT.
  double rho_T{0.0};               ///< Exact fixed-(phi, psi) derivative d rho / dT.
  double theta_ref{0.0};           ///< Reference approximate d rho / dT coefficient.
  double potential_mobility{0.0};  ///< Potential transport mobility M_psi(phi, T).
};

/**
 * \brief Unified Host and device pointwise constitutive law of `PoreMigration`.
 *
 * The struct holds `PoreMigrationParams` by value and is trivially copyable,
 * so a host-constructed instance can be captured by a CUDA lambda by value.
 */
struct PoreConstitutive {
  /// Parameters copied by value; no method mutates them.
  PoreMigrationParams params{};
  /// The 2 pi of the thermal wavelength, named as in the Host source.
  static constexpr double kTwoPi = kPoreTwoPi;
  /// The 3/2 coefficient of the log in `psi_eq`, as in the Host source.
  static constexpr double kLogOnePointFive = kPoreLogOnePointFive;
  /// `1.5`, the ThetaPsi log prefactor, as a named constant.
  static constexpr double kOnePointFive = kPoreOnePointFive;

  /**
   * \brief The explicit unit-interval clamp used by the constitutive law.
   *
   * Same branch structure as `std::clamp(value, 0.0, 1.0)`: a NaN value
   * fails both comparisons and is returned unchanged.
   *
   * \param value Value to clamp.
   * \return The value clamped to `[0, 1]`, or NaN when `value` is NaN.
   */
  ALOUETTE_PORE_INLINE double clamp_unit(double value) const noexcept {
    return value < 0.0 ? 0.0 : (1.0 < value ? 1.0 : value);
  }

  /**
   * \brief The interpolation polynomial `p(phi)`, UNCLAMPED.
   * \param phi Order parameter.
   * \return `phi^3 (6 phi^2 - 15 phi + 10)`.
   */
  ALOUETTE_PORE_INLINE double interpolation(double phi) const noexcept {
    return phi * phi * phi * (6.0 * phi * phi - 15.0 * phi + 10.0);
  }

  /**
   * \brief The CONSTITUTIVE solid fraction, clamped to `[0, 1]`.
   * \param phi Order parameter.
   * \return `p(phi)` clamped to `[0, 1]`, NaN-preserving.
   */
  ALOUETTE_PORE_INLINE double interpolation_clamped(double phi) const noexcept {
    return clamp_unit(interpolation(phi));
  }

  /**
   * \brief The UNCLAMPED derivative `p'(phi)`.
   * \param phi Order parameter.
   * \return `30 phi^2 (1 - phi)^2`.
   */
  ALOUETTE_PORE_INLINE double interpolation_prime(double phi) const noexcept {
    const double one_minus = 1.0 - phi;
    return 30.0 * phi * phi * one_minus * one_minus;
  }

  /**
   * \brief The UNCLAMPED second derivative `p''(phi)`.
   * \param phi Order parameter.
   * \return `60 phi (1 - phi) (1 - 2 phi)`.
   */
  ALOUETTE_PORE_INLINE double interpolation_double_prime(double phi) const noexcept {
    return 60.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi);
  }

  /**
   * \brief The double-well scale `omega`.
   * \return `12 sigma / epsilon`.
   */
  ALOUETTE_PORE_INLINE double omega() const noexcept {
    return 12.0 * params.sigma / params.thickness;
  }

  /**
   * \brief The gradient coefficient `lambda`.
   * \return `3 sigma epsilon / 2`.
   */
  ALOUETTE_PORE_INLINE double lambda() const noexcept {
    return 1.5 * params.sigma * params.thickness;
  }

  /**
   * \brief The double-well potential `W(phi)`.
   * \param phi Order parameter.
   * \return `omega phi^2 (1 - phi)^2`.
   */
  ALOUETTE_PORE_INLINE double double_well(double phi) const noexcept {
    const double one_minus = 1.0 - phi;
    return omega() * phi * phi * one_minus * one_minus;
  }

  /**
   * \brief The UNCLAMPED derivative `W'(phi)`.
   * \param phi Order parameter.
   * \return `2 omega phi (1 - phi) (1 - 2 phi)`.
   */
  ALOUETTE_PORE_INLINE double double_well_prime(double phi) const noexcept {
    return 2.0 * omega() * phi * (1.0 - phi) * (1.0 - 2.0 * phi);
  }

  /**
   * \brief The equilibrium vapor concentration `rho_vap_eq(T)`.
   * \param T Temperature [K].
   * \return `p0 / (R T) exp(-DeltaH / (R T))`.
   */
  ALOUETTE_PORE_INLINE double rho_vap_eq(double T) const noexcept {
    const double RT = params.gas_constant * T;
    return params.p0 / RT * ALOUETTE_PORE_EXP(-params.evap_enthalpy / RT);
  }

  /**
   * \brief The temperature derivative `d rho_vap_eq / dT`.
   * \param T Temperature [K].
   * \return `rho_vap_eq (-1/T + DeltaH/(R T^2))`.
   */
  ALOUETTE_PORE_INLINE double drho_vap_eq_dT(double T) const noexcept {
    return rho_vap_eq(T) *
           (-1.0 / T + params.evap_enthalpy / (params.gas_constant * T * T));
  }

  /**
   * \brief The vapor susceptibility `a_v(T)`.
   * \param T Temperature [K].
   * \return `R T / rho_vap_eq(T)`.
   */
  ALOUETTE_PORE_INLINE double a_vap(double T) const noexcept {
    return params.gas_constant * T / rho_vap_eq(T);
  }

  /**
   * \brief The solid susceptibility `a_s(T)`.
   * \param T Temperature [K].
   * \return `curvature_ratio * a_vap(T)`.
   */
  ALOUETTE_PORE_INLINE double a_sol(double T) const noexcept {
    return params.curvature_ratio * a_vap(T);
  }

  /**
   * \brief The equilibrium potential `psi_eq(T)`.
   * \param T Temperature [K].
   * \return `R (ln(N_A rho_vap_eq) + 3/2 ln(h^2 / (2 pi m k_B T)))`.
   */
  ALOUETTE_PORE_INLINE double psi_eq(double T) const noexcept {
    const double molecular_mass = params.molar_mass_uo2 / params.avogadro;
    const double boltzmann = params.gas_constant / params.avogadro;
    const double thermal = params.planck * params.planck /
                           (kTwoPi * molecular_mass * boltzmann * T);
    return params.gas_constant *
           (ALOUETTE_PORE_LOG(params.avogadro * rho_vap_eq(T)) +
            kLogOnePointFive * ALOUETTE_PORE_LOG(thermal));
  }

  /**
   * \brief The temperature derivative `d psi_eq / dT`.
   * \param T Temperature [K].
   * \return `DeltaH/T^2 - 2.5 R/T`.
   */
  ALOUETTE_PORE_INLINE double dpsi_eq_dT(double T) const noexcept {
    return params.evap_enthalpy / (T * T) - 2.5 * params.gas_constant / T;
  }

  /**
   * \brief The susceptibility `chi(phi, T)` of the CLAMPED law.
   * \param phi Order parameter.
   * \param T Temperature [K].
   * \return `p / a_s(T) + (1 - p) / a_v(T)` with `p = interpolation_clamped`.
   */
  ALOUETTE_PORE_INLINE double susceptibility(double phi, double T) const noexcept {
    const double p = interpolation_clamped(phi);
    return p / a_sol(T) + (1.0 - p) / a_vap(T);
  }

  /**
   * \brief The equilibrium concentration `rho_eq(phi, T)` of the CLAMPED law.
   * \param phi Order parameter.
   * \param T Temperature [K].
   * \return `p rhos_tilde + (1 - p) rho_vap_eq`.
   */
  ALOUETTE_PORE_INLINE double rho_eq(double phi, double T) const noexcept {
    const double p = interpolation_clamped(phi);
    return p * params.rhos_tilde + (1.0 - p) * rho_vap_eq(T);
  }

  /**
   * \brief The fixed-temperature derivative `d rho_eq / d phi`.
   * \param phi Order parameter.
   * \param T Temperature [K].
   * \return The derivative of the clamped `rho_eq` with respect to `phi`.
   */
  ALOUETTE_PORE_INLINE double rho_eq_phi(double phi, double T) const noexcept {
    const double pp = (phi > 0.0 && phi < 1.0) ? interpolation_prime(phi) : 0.0;
    return pp * (params.rhos_tilde - rho_vap_eq(T));
  }

  /**
   * \brief The two-parabola concentration law `rho(phi, psi, T)`.
   * \param phi Order parameter.
   * \param psi Potential.
   * \param T Temperature [K].
   * \return The CLAMPED-law concentration at the given state.
   */
  ALOUETTE_PORE_INLINE double rho_of(double phi, double psi, double T) const noexcept {
    const double p = interpolation_clamped(phi);
    const double delta = T * (psi - psi_eq(T));
    const double solid = params.rhos_tilde + delta / a_sol(T);
    const double vapor = rho_vap_eq(T) + delta / a_vap(T);
    return p * solid + (1.0 - p) * vapor;
  }

  /**
   * \brief The algebraic inverse `psi(phi, rho, T)` of `rho_of`.
   * \param phi Order parameter.
   * \param rho Conserved concentration.
   * \param T Temperature [K].
   * \return `psi_eq + (rho - rho_eq) / (T chi)` with the CLAMPED law.
   */
  ALOUETTE_PORE_INLINE double psi_of(double phi, double rho, double T) const noexcept {
    const double eq = rho_eq(phi, T);
    const double delta_rho = (rho == eq) ? 0.0 : (rho - eq);
    return psi_eq(T) + delta_rho / (T * susceptibility(phi, T));
  }

  /**
   * \brief The fixed-`phi`, fixed-`T` derivative `d psi / d rho`.
   * \param phi Order parameter.
   * \param T Temperature [K].
   * \return `1 / (T chi(phi, T))`.
   */
  ALOUETTE_PORE_INLINE double dpsi_drho(double phi, double T) const noexcept {
    return 1.0 / (T * susceptibility(phi, T));
  }

  /**
   * \brief The FULL fixed-`psi` derivative `d rho / d phi`.
   * \param phi Order parameter.
   * \param rho Conserved concentration.
   * \param T Temperature [K].
   * \return The fixed-`psi` derivative of the CLAMPED law.
   */
  ALOUETTE_PORE_INLINE double rho_phi(double phi, double rho, double T) const noexcept {
    const double pp = (phi > 0.0 && phi < 1.0) ? interpolation_prime(phi) : 0.0;
    const double psi = psi_of(phi, rho, T);
    const double dchi_dphi = pp * (1.0 / a_sol(T) - 1.0 / a_vap(T));
    return rho_eq_phi(phi, T) + T * (psi - psi_eq(T)) * dchi_dphi;
  }

  /**
   * \brief The fixed-`rho` derivative `d psi / d phi`.
   * \param phi Order parameter.
   * \param rho Conserved concentration.
   * \param T Temperature [K].
   * \return `-rho_phi / (T chi)`.
   */
  ALOUETTE_PORE_INLINE double dpsi_dphi(double phi, double rho, double T) const noexcept {
    return -rho_phi(phi, rho, T) / (T * susceptibility(phi, T));
  }

  /**
   * \brief The temperature derivative of `1 / a_vap`.
   * \param T Temperature [K].
   * \return `d(1/a_vap)/dT`.
   */
  ALOUETTE_PORE_INLINE double d_inverse_avap_dT(double T) const noexcept {
    return rho_vap_eq(T) / params.gas_constant *
           (params.evap_enthalpy / (params.gas_constant * T * T * T) -
            2.0 / (T * T));
  }

  /**
   * \brief The fixed-`rho`, fixed-`phi` derivative `d psi / dT`.
   * \param phi Order parameter.
   * \param rho Conserved concentration.
   * \param T Temperature [K].
   * \return The fixed-`rho` temperature derivative of the potential.
   */
  ALOUETTE_PORE_INLINE double dpsi_dT(double phi, double rho,
                                      double T) const noexcept {
    const double p = interpolation_clamped(phi);
    const double psi = psi_of(phi, rho, T);
    const double chi = susceptibility(phi, T);
    const double d_inv_av = d_inverse_avap_dT(T);
    const double dchi_dT =
        p * d_inv_av / params.curvature_ratio + (1.0 - p) * d_inv_av;
    const double drho_eq_dT = (1.0 - p) * drho_vap_eq_dT(T);
    const double dTchi_dT = chi + T * dchi_dT;
    return dpsi_eq_dT(T) -
           (drho_eq_dT + (psi - psi_eq(T)) * dTchi_dT) / (T * chi);
  }

  /**
   * \brief The clamped-p conductivity `k(phi) = (p kappa_s + (1-p) kappa_g) xi`
   *        from a precomputed clamped fraction `p`.
   * \param p Clamped solid fraction in `[0, 1]`.
   * \return Conductivity in the model's units.
   */
  ALOUETTE_PORE_INLINE double conductivity_from_p(double p) const noexcept {
    return (p * params.kappa_s + (1.0 - p) * params.kappa_g) * params.xi;
  }

  /**
   * \brief The clamped-p conductivity `k(phi) = (p kappa_s + (1-p) kappa_g) xi`.
   * \param phi Order parameter.
   * \return Conductivity in the model's units.
   */
  ALOUETTE_PORE_INLINE double conductivity(double phi) const noexcept {
    return conductivity_from_p(interpolation_clamped(phi));
  }

  /**
   * \brief The clamped-p heat capacity `c(phi) = p cp_s + (1-p) cp_g`
   *        from a precomputed clamped fraction `p`.
   * \param p Clamped solid fraction in `[0, 1]`.
   * \return Heat capacity in the model's units.
   */
  ALOUETTE_PORE_INLINE double heat_capacity_from_p(double p) const noexcept {
    return p * params.cp_s + (1.0 - p) * params.cp_g;
  }

  /**
   * \brief The clamped-p heat capacity `c(phi) = p cp_s + (1-p) cp_g`.
   * \param phi Order parameter.
   * \return Heat capacity in the model's units.
   */
  ALOUETTE_PORE_INLINE double heat_capacity(double phi) const noexcept {
    return heat_capacity_from_p(interpolation_clamped(phi));
  }

  /**
   * \brief The reference's approximate temperature coefficient `theta_ref`.
   * \param phi Order parameter.
   * \param psi Chemical potential divided by T.
   * \param T Temperature [K].
   * \return The approximate `d rho/dT` coefficient.
   */
  ALOUETTE_PORE_INLINE double theta_ref(double phi, double psi,
                                        double T) const noexcept {
    const double p = interpolation_clamped(phi);
    return (1.0 - p) * rho_vap_eq(T) / T *
               (kOnePointFive - psi / params.gas_constant) +
           psi * susceptibility(phi, T);
  }

  /**
   * \brief The derivative `d theta_ref / d psi` at fixed `(phi, T)`.
   * \param phi Order parameter.
   * \param T Temperature [K].
   * \return `p / a_s(T)`.
   */
  ALOUETTE_PORE_INLINE double dtheta_dpsi(double phi, double T) const noexcept {
    const double p = interpolation_clamped(phi);
    return p / a_sol(T);
  }

  /**
   * \brief The exact fixed-`(phi, rho)` derivative `d rho / dT = -T chi dpsi_dT`.
   * \param phi Order parameter.
   * \param rho Conserved concentration.
   * \param T Temperature [K].
   * \return `d rho/dT` at fixed `(phi, rho)`.
   */
  ALOUETTE_PORE_INLINE double rho_T(double phi, double rho,
                                    double T) const noexcept {
    return -T * susceptibility(phi, T) * dpsi_dT(phi, rho, T);
  }

  /**
   * \brief The diffusion interpolation `q(phi)` selected by `q_order`.
   * \param phi Order parameter.
   * \return `phi`, `phi^2 (3 - 2 phi)`, or `p(phi)` for order 1, 3, 5.
   */
  ALOUETTE_PORE_INLINE double q_interpolation(double phi) const noexcept {
    switch (params.q_order) {
      case 1:
        return phi;
      case 3:
        return phi * phi * (3.0 - 2.0 * phi);
      default:
        return interpolation(phi);
    }
  }

  /**
   * \brief The potential mobility `M_psi(phi, T)`.
   * \param phi Order parameter.
   * \param T Temperature [K].
   * \return `(1 - clamp(q, 0, 1)) xi D_v rho_vap_eq / R`.
   */
  ALOUETTE_PORE_INLINE double potential_mobility(double phi, double T) const noexcept {
    const double q = clamp_unit(q_interpolation(phi));
    return (1.0 - q) * params.xi * params.diffusivity_vapor * rho_vap_eq(T) /
           params.gas_constant;
  }

  /**
   * \brief Resolved reference diffusivity of the concentration equation.
   * \return `reference_diffusivity_rho` if non-negative, else `0.5 xi D_v`.
   */
  ALOUETTE_PORE_INLINE double reference_diffusivity_rho() const noexcept {
    return params.reference_diffusivity_rho < 0.0
               ? 0.5 * params.xi * params.diffusivity_vapor
               : params.reference_diffusivity_rho;
  }

  /**
   * \brief Resolved reference diffusivity of the temperature equation.
   * \return `reference_diffusivity_T` if non-negative, else endpoint midpoint.
   */
  ALOUETTE_PORE_INLINE double reference_diffusivity_T() const noexcept {
    return params.reference_diffusivity_T < 0.0
               ? 0.5 * (params.kappa_s * params.xi / params.cp_s +
                        params.kappa_g * params.xi / params.cp_g)
               : params.reference_diffusivity_T;
  }
};

/**
 * \brief Evaluate all temperature-only constitutive quantities once per cell.
 *
 * Performs 1 `exp()` and 2 `log()` calls while preserving the exact
 * parenthesization of `PoreConstitutive::psi_eq` for 0-ULP agreement.
 *
 * \param params Model parameters.
 * \param T Cell temperature [K] (must be positive).
 * \return Precomputed `ThermalPoint`.
 */
ALOUETTE_PORE_INLINE ThermalPoint
evaluate_thermal_point(const PoreMigrationParams& params, double T) noexcept {
  ThermalPoint tp;
  tp.T = T;
  const double RT = params.gas_constant * T;
  tp.rho_vap_eq =
      params.p0 / RT * ALOUETTE_PORE_EXP(-params.evap_enthalpy / RT);
  tp.a_vap = RT / tp.rho_vap_eq;
  tp.a_sol = params.curvature_ratio * tp.a_vap;
  const double molecular_mass = params.molar_mass_uo2 / params.avogadro;
  const double boltzmann = params.gas_constant / params.avogadro;
  const double thermal = params.planck * params.planck /
                         (kPoreTwoPi * molecular_mass * boltzmann * T);
  tp.psi_eq = params.gas_constant *
              (ALOUETTE_PORE_LOG(params.avogadro * tp.rho_vap_eq) +
               kPoreLogOnePointFive * ALOUETTE_PORE_LOG(thermal));
  tp.drho_vap_eq_dT = tp.rho_vap_eq *
      (-1.0 / T + params.evap_enthalpy / (params.gas_constant * T * T));
  tp.dpsi_eq_dT =
      params.evap_enthalpy / (T * T) - 2.5 * params.gas_constant / T;
  tp.d_inverse_avap_dT = tp.rho_vap_eq / params.gas_constant *
      (params.evap_enthalpy / (params.gas_constant * T * T * T) -
       2.0 / (T * T));
  return tp;
}

/**
 * \brief Shared helper completing `CellThermo` from `(p, pp, chi, rho_eq, psi)`.
 *
 * Computes all derivative and transport quantities in one pass from
 * `ThermalPoint` without additional `exp()` or `log()` calls.
 *
 * \param params Model parameters.
 * \param tp Precomputed temperature-only quantities.
 * \param phi Order parameter.
 * \param p Clamped constitutive solid fraction.
 * \param pp Clamped constitutive derivative dp/dphi.
 * \param chi Mixture susceptibility `chi(phi, T)`.
 * \param rho_eq Equilibrium concentration `rho_eq(phi, T)`.
 * \param psi Potential `mu / T`.
 * \return Completed `CellThermo` struct.
 */
ALOUETTE_PORE_INLINE CellThermo finish_cell_thermo(
    const PoreMigrationParams& params, const ThermalPoint& tp, double phi,
    double p, double pp, double chi, double rho_eq, double psi) noexcept {
  CellThermo out;
  out.p = p;
  out.pp = pp;
  out.chi = chi;
  out.rho_eq = rho_eq;
  out.psi = psi;
  const double rho_eq_phi = pp * (params.rhos_tilde - tp.rho_vap_eq);
  const double dchi_dphi = pp * (1.0 / tp.a_sol - 1.0 / tp.a_vap);
  out.rho_phi = rho_eq_phi + tp.T * (psi - tp.psi_eq) * dchi_dphi;
  const double Tchi = tp.T * chi;
  out.dpsi_drho = 1.0 / Tchi;
  out.dpsi_dphi = -out.rho_phi / Tchi;
  const double dchi_dT =
      p * tp.d_inverse_avap_dT / params.curvature_ratio +
      (1.0 - p) * tp.d_inverse_avap_dT;
  const double drho_eq_dT = (1.0 - p) * tp.drho_vap_eq_dT;
  const double dTchi_dT = chi + tp.T * dchi_dT;
  out.dpsi_dT =
      tp.dpsi_eq_dT - (drho_eq_dT + (psi - tp.psi_eq) * dTchi_dT) / Tchi;
  out.rho_T = -Tchi * out.dpsi_dT;
  out.theta_ref =
      (1.0 - p) * tp.rho_vap_eq / tp.T *
          (kPoreOnePointFive - psi / params.gas_constant) +
      psi * chi;
  const PoreConstitutive law{params};
  const double q = law.clamp_unit(law.q_interpolation(phi));
  out.potential_mobility =
      (1.0 - q) * params.xi * params.diffusivity_vapor * tp.rho_vap_eq /
      params.gas_constant;
  return out;
}

/**
 * \brief Evaluate all cell constitutive quantities in rho-primary mode.
 *
 * Uses `ThermalPoint` without extra `exp()` or `log()` calls.
 *
 * \param params Model parameters.
 * \param tp Precomputed temperature-only quantities.
 * \param phi Order parameter.
 * \param rho Conserved molar concentration.
 * \return Populated `CellThermo` struct.
 */
ALOUETTE_PORE_INLINE CellThermo evaluate_cell_thermo(
    const PoreMigrationParams& params, const ThermalPoint& tp, double phi,
    double rho) noexcept {
  const PoreConstitutive law{params};
  const double p = law.interpolation_clamped(phi);
  const double pp = (phi > 0.0 && phi < 1.0) ? law.interpolation_prime(phi) : 0.0;
  const double chi = p / tp.a_sol + (1.0 - p) / tp.a_vap;
  const double rho_eq = p * params.rhos_tilde + (1.0 - p) * tp.rho_vap_eq;
  const double delta_rho = (rho == rho_eq) ? 0.0 : (rho - rho_eq);
  const double psi = tp.psi_eq + delta_rho / (tp.T * chi);
  return finish_cell_thermo(params, tp, phi, p, pp, chi, rho_eq, psi);
}

/**
 * \brief Evaluate all cell constitutive quantities in potential-primary mode.
 *
 * Uses `ThermalPoint` without extra `exp()` or `log()` calls and avoids a
 * `psi -> rho -> psi` round-trip.
 *
 * \param params Model parameters.
 * \param tp Precomputed temperature-only quantities.
 * \param phi Order parameter.
 * \param psi Potential `mu / T`.
 * \return Populated `CellThermo` struct.
 */
ALOUETTE_PORE_INLINE CellThermo evaluate_cell_thermo_potential(
    const PoreMigrationParams& params, const ThermalPoint& tp, double phi,
    double psi) noexcept {
  const PoreConstitutive law{params};
  const double p = law.interpolation_clamped(phi);
  const double pp = (phi > 0.0 && phi < 1.0) ? law.interpolation_prime(phi) : 0.0;
  const double chi = p / tp.a_sol + (1.0 - p) / tp.a_vap;
  const double rho_eq = p * params.rhos_tilde + (1.0 - p) * tp.rho_vap_eq;
  return finish_cell_thermo(params, tp, phi, p, pp, chi, rho_eq, psi);
}

static_assert(std::is_trivially_copyable_v<PoreMigrationParams>,
              "PoreConstitutive stores PoreMigrationParams by value; the "
              "parameter type must remain trivially copyable for device capture.");
static_assert(std::is_standard_layout_v<PoreMigrationParams>,
              "PoreMigrationParams must remain standard layout.");
static_assert(std::is_trivially_copyable_v<PoreConstitutive>,
              "The constitutive functor must be trivially copyable.");
static_assert(std::is_standard_layout_v<PoreConstitutive>,
              "The constitutive functor must remain standard layout.");

}  // namespace alouette::detail

#undef ALOUETTE_PORE_INLINE
#undef ALOUETTE_PORE_EXP
#undef ALOUETTE_PORE_LOG
