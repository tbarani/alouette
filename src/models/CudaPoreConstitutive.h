// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CudaPoreConstitutive.h
 * \brief Device-callable pointwise constitutive algebra for the frozen
 *        periodic PoreMigration CUDA companion.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/models/PoreMigration.h"

#include <type_traits>

#include <Kokkos_Core.hpp>
#include <Kokkos_MathematicalFunctions.hpp>

namespace alouette::detail {

/**
 * \brief Source-matched pointwise constitutive law of `PoreMigration`.
 *
 * This header is a bounded mirror of the Host definitions in
 * `src/models/PoreMigration.cxx` that the frozen-temperature companion
 * evaluates: the pointwise block from `interpolation` through
 * `potential_mobility`, plus the temperature derivatives (`drho_vap_eq_dT`,
 * `dpsi_eq_dT`, `d_inverse_avap_dT`, `dpsi_dT`) the flux's chain rule needs.
 * The algebra and the evaluation order are copied exactly from that source;
 * only `std::exp`/`std::log` become `Kokkos::exp`/`Kokkos::log` and both
 * `std::clamp` calls become the explicit, NaN-preserving `clamp_unit`, so the
 * methods can be called from a device kernel. A varying spatial temperature
 * does NOT make the model thermal: `T` is frozen in time but pointwise, so
 * every `T`-dependent partial is live.
 *
 * The functor holds `PoreMigrationParams` by value and is trivially
 * copyable, so a host-constructed instance can be passed to a kernel by
 * value. Construct it on the host: `PoreMigrationParams`'s default member
 * initializers (notably the `std::exp` in `p0`) are host-only. The methods
 * are `KOKKOS_INLINE_FUNCTION`, so a host-side check can call them directly
 * and compare them against the Host model.
 *
 * This header backs the frozen periodic companion in
 * `CudaPoreMigration.cxx`; it does not by itself enable any mode the companion
 * refuses (evolving temperature, potential-primary, held gradient).
 *
 * The methods perform no validation: like the Host pointwise kernels, they
 * assume finite inputs and a positive temperature. The companion's hook
 * maintains the Host model's `guarded_cells` refusals (non-finite values,
 * non-positive `T`) at the kernel boundary; no exception crosses this helper.
 */
struct CudaPoreConstitutive {
  /// Parameters copied by value; no method mutates them.
  PoreMigrationParams params{};
  /// The 2 pi of the thermal wavelength, named as in the Host source.
  static constexpr double kTwoPi = 6.283185307179586;
  /// The 3/2 coefficient of the log in `psi_eq`, as in the Host source.
  static constexpr double kLogOnePointFive = 1.5;
  /// `1.5`, the ThetaPsi log prefactor, as a named constant.
  static constexpr double kOnePointFive = 1.5;

  /**
   * \brief The explicit unit-interval clamp used by the constitutive law.
   *
   * Same branch structure as `std::clamp(value, 0.0, 1.0)`: a NaN value
   * fails both comparisons and is returned unchanged, matching the Host
   * model's `std::clamp` calls.
   *
   * \param value Value to clamp.
   * \return The value clamped to `[0, 1]`, or NaN when `value` is NaN.
   */
  KOKKOS_INLINE_FUNCTION double clamp_unit(double value) const noexcept {
    return value < 0.0 ? 0.0 : (1.0 < value ? 1.0 : value);
  }

  /**
   * \brief The interpolation polynomial `p(phi)`, UNCLAMPED.
   *
   * \param phi Order parameter.
   * \return `phi^3 (6 phi^2 - 15 phi + 10)`.
   */
  KOKKOS_INLINE_FUNCTION double interpolation(double phi) const noexcept {
    return phi * phi * phi * (6.0 * phi * phi - 15.0 * phi + 10.0);
  }

  /**
   * \brief The CONSTITUTIVE solid fraction, clamped to `[0, 1]`.
   *
   * \param phi Order parameter.
   * \return `p(phi)` clamped to `[0, 1]`, NaN-preserving.
   */
  KOKKOS_INLINE_FUNCTION double interpolation_clamped(double phi) const noexcept {
    return clamp_unit(interpolation(phi));
  }

  /**
   * \brief The UNCLAMPED derivative `p'(phi)`.
   *
   * \param phi Order parameter.
   * \return `30 phi^2 (1 - phi)^2`.
   */
  KOKKOS_INLINE_FUNCTION double interpolation_prime(double phi) const noexcept {
    const double one_minus = 1.0 - phi;
    return 30.0 * phi * phi * one_minus * one_minus;
  }

  /**
   * \brief The UNCLAMPED second derivative `p''(phi)`.
   *
   * \param phi Order parameter.
   * \return `60 phi (1 - phi) (1 - 2 phi)`.
   */
  KOKKOS_INLINE_FUNCTION double interpolation_double_prime(double phi) const noexcept {
    return 60.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi);
  }

  /**
   * \brief The double-well scale `omega`.
   *
   * \return `12 sigma / epsilon`.
   */
  KOKKOS_INLINE_FUNCTION double omega() const noexcept {
    return 12.0 * params.sigma / params.thickness;
  }

  /**
   * \brief The gradient coefficient `lambda`.
   *
   * \return `3 sigma epsilon / 2`.
   */
  KOKKOS_INLINE_FUNCTION double lambda() const noexcept {
    return 1.5 * params.sigma * params.thickness;
  }

  /**
   * \brief The double-well potential `W(phi)`.
   *
   * \param phi Order parameter.
   * \return `omega phi^2 (1 - phi)^2`.
   */
  KOKKOS_INLINE_FUNCTION double double_well(double phi) const noexcept {
    const double one_minus = 1.0 - phi;
    return omega() * phi * phi * one_minus * one_minus;
  }

  /**
   * \brief The UNCLAMPED derivative `W'(phi)`.
   *
   * \param phi Order parameter.
   * \return `2 omega phi (1 - phi) (1 - 2 phi)`.
   */
  KOKKOS_INLINE_FUNCTION double double_well_prime(double phi) const noexcept {
    return 2.0 * omega() * phi * (1.0 - phi) * (1.0 - 2.0 * phi);
  }

  /**
   * \brief The equilibrium vapor concentration `rho_vap_eq(T)`.
   *
   * \param T Temperature [K].
   * \return `p0 / (R T) exp(-DeltaH / (R T))`.
   */
  KOKKOS_INLINE_FUNCTION double rho_vap_eq(double T) const noexcept {
    const double RT = params.gas_constant * T;
    return params.p0 / RT * Kokkos::exp(-params.evap_enthalpy / RT);
  }

  /**
   * \brief The temperature derivative `d rho_vap_eq / dT`.
   *
   * Host source `PoreMigration::drho_vap_eq_dT`, transcribed verbatim:
   * `rho_vap_eq (-1/T + H/(R T^2))`.
   *
   * \param T Temperature [K].
   * \return The derivative of the equilibrium vapor concentration.
   */
  KOKKOS_INLINE_FUNCTION double drho_vap_eq_dT(double T) const noexcept {
    return rho_vap_eq(T) *
           (-1.0 / T + params.evap_enthalpy / (params.gas_constant * T * T));
  }

  /**
   * \brief The vapor susceptibility `a_v(T)`.
   *
   * \param T Temperature [K].
   * \return `R T / rho_vap_eq(T)`.
   */
  KOKKOS_INLINE_FUNCTION double a_vap(double T) const noexcept {
    return params.gas_constant * T / rho_vap_eq(T);
  }

  /**
   * \brief The solid susceptibility `a_s(T)`.
   *
   * \param T Temperature [K].
   * \return `curvature_ratio * a_vap(T)`.
   */
  KOKKOS_INLINE_FUNCTION double a_sol(double T) const noexcept {
    return params.curvature_ratio * a_vap(T);
  }

  /**
   * \brief The equilibrium potential `psi_eq(T)`.
   *
   * \param T Temperature [K].
   * \return `R (ln(N_A rho_vap_eq) + 3/2 ln(h^2 / (2 pi m k_B T)))`.
   */
  KOKKOS_INLINE_FUNCTION double psi_eq(double T) const noexcept {
    const double molecular_mass = params.molar_mass_uo2 / params.avogadro;
    const double boltzmann = params.gas_constant / params.avogadro;
    const double thermal = params.planck * params.planck /
                           (kTwoPi * molecular_mass * boltzmann * T);
    return params.gas_constant *
           (Kokkos::log(params.avogadro * rho_vap_eq(T)) +
            kLogOnePointFive * Kokkos::log(thermal));
  }

  /**
   * \brief The temperature derivative `d psi_eq / dT`.
   *
   * Host source `PoreMigration::dpsi_eq_dT`, transcribed verbatim:
   * `H/T^2 - 2.5 R/T`.
   *
   * \param T Temperature [K].
   * \return The derivative of the equilibrium potential.
   */
  KOKKOS_INLINE_FUNCTION double dpsi_eq_dT(double T) const noexcept {
    return params.evap_enthalpy / (T * T) - 2.5 * params.gas_constant / T;
  }

  /**
   * \brief The susceptibility `chi(phi, T)` of the CLAMPED law.
   *
   * \param phi Order parameter.
   * \param T Temperature [K].
   * \return `p / a_s(T) + (1 - p) / a_v(T)` with `p = interpolation_clamped`.
   */
  KOKKOS_INLINE_FUNCTION double susceptibility(double phi, double T) const noexcept {
    const double p = interpolation_clamped(phi);
    return p / a_sol(T) + (1.0 - p) / a_vap(T);
  }

  /**
   * \brief The equilibrium concentration `rho_eq(phi, T)` of the CLAMPED law.
   *
   * \param phi Order parameter.
   * \param T Temperature [K].
   * \return `p rhos_tilde + (1 - p) rho_vap_eq`.
   */
  KOKKOS_INLINE_FUNCTION double rho_eq(double phi, double T) const noexcept {
    const double p = interpolation_clamped(phi);
    return p * params.rhos_tilde + (1.0 - p) * rho_vap_eq(T);
  }

  /**
   * \brief The fixed-temperature derivative `d rho_eq / d phi`.
   *
   * Outside `[0, 1]` the clamped law is flat and this returns zero; inside,
   * it is `p'(phi) (rhos_tilde - rho_vap_eq(T))`.
   *
   * \param phi Order parameter.
   * \param T Temperature [K].
   * \return The derivative of the clamped `rho_eq` with respect to `phi`.
   */
  KOKKOS_INLINE_FUNCTION double rho_eq_phi(double phi, double T) const noexcept {
    const double pp = (phi > 0.0 && phi < 1.0) ? interpolation_prime(phi) : 0.0;
    return pp * (params.rhos_tilde - rho_vap_eq(T));
  }

  /**
   * \brief The two-parabola concentration law `rho(phi, psi, T)`.
   *
   * \param phi Order parameter.
   * \param psi Potential.
   * \param T Temperature [K].
   * \return The CLAMPED-law concentration at the given state.
   */
  KOKKOS_INLINE_FUNCTION double rho_of(double phi, double psi, double T) const noexcept {
    const double p = interpolation_clamped(phi);
    const double delta = T * (psi - psi_eq(T));
    const double solid = params.rhos_tilde + delta / a_sol(T);
    const double vapor = rho_vap_eq(T) + delta / a_vap(T);
    return p * solid + (1.0 - p) * vapor;
  }

  /**
   * \brief The algebraic inverse `psi(phi, rho, T)` of `rho_of`.
   *
   * \param phi Order parameter.
   * \param rho Conserved concentration.
   * \param T Temperature [K].
   * \return `psi_eq + (rho - rho_eq) / (T chi)` with the CLAMPED law.
   */
  KOKKOS_INLINE_FUNCTION double psi_of(double phi, double rho, double T) const noexcept {
    return psi_eq(T) + (rho - rho_eq(phi, T)) / (T * susceptibility(phi, T));
  }

  /**
   * \brief The fixed-`phi`, fixed-`T` derivative `d psi / d rho`.
   *
   * \param phi Order parameter.
   * \param T Temperature [K].
   * \return `1 / (T chi(phi, T))`.
   */
  KOKKOS_INLINE_FUNCTION double dpsi_drho(double phi, double T) const noexcept {
    return 1.0 / (T * susceptibility(phi, T));
  }

  /**
   * \brief The FULL fixed-`psi` derivative `d rho / d phi`.
   *
   * This is `rho_eq_phi + T (psi - psi_eq) chi_phi`, not just
   * `rho_eq_phi`; the susceptibility-derivative term is load-bearing in the
   * transformed concentration equation.
   *
   * \param phi Order parameter.
   * \param rho Conserved concentration.
   * \param T Temperature [K].
   * \return The fixed-`psi` derivative of the CLAMPED law.
   */
  KOKKOS_INLINE_FUNCTION double rho_phi(double phi, double rho, double T) const noexcept {
    const double pp = (phi > 0.0 && phi < 1.0) ? interpolation_prime(phi) : 0.0;
    const double psi = psi_of(phi, rho, T);
    const double dchi_dphi = pp * (1.0 / a_sol(T) - 1.0 / a_vap(T));
    return rho_eq_phi(phi, T) + T * (psi - psi_eq(T)) * dchi_dphi;
  }

  /**
   * \brief The fixed-`rho` derivative `d psi / d phi`.
   *
   * \param phi Order parameter.
   * \param rho Conserved concentration.
   * \param T Temperature [K].
   * \return `-rho_phi / (T chi)`, the implicit-function-theorem companion.
   */
  KOKKOS_INLINE_FUNCTION double dpsi_dphi(double phi, double rho, double T) const noexcept {
    return -rho_phi(phi, rho, T) / (T * susceptibility(phi, T));
  }

  /**
   * \brief The temperature derivative of `1 / a_vap`.
   *
   * Host source `PoreMigration::d_inverse_avap_dT`, transcribed verbatim:
   * `(rho_vap_eq/R) (H/(R T^3) - 2/T^2)`.
   *
   * \param T Temperature [K].
   * \return `d(1/a_vap)/dT`.
   */
  KOKKOS_INLINE_FUNCTION double d_inverse_avap_dT(double T) const noexcept {
    return rho_vap_eq(T) / params.gas_constant *
           (params.evap_enthalpy / (params.gas_constant * T * T * T) -
            2.0 / (T * T));
  }

  /**
   * \brief The fixed-`rho`, fixed-`phi` derivative `d psi / dT`.
   *
   * Host source `PoreMigration::dpsi_dT`, transcribed verbatim. The chain
   * carries TWO temperature dependencies: `psi_eq(T)` itself, and the
   * `(T chi)` prefactor:
   * `d psi/dT = d psi_eq/dT - [d rho_eq/dT + (psi - psi_eq) d(T chi)/dT] /
   * (T chi)`. The `d psi_eq/dT` term is not optional; the Host
   * finite-difference gate caught its absence. `p` is the CLAMPED
   * constitutional fraction, so outside `[0, 1]` both partials carry only the
   * phase's own branch.
   *
   * \param phi Order parameter.
   * \param rho Conserved concentration.
   * \param T Temperature [K].
   * \return The fixed-`rho` temperature derivative of the potential.
   */
  KOKKOS_INLINE_FUNCTION double dpsi_dT(double phi, double rho,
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
   * \brief The clamped-p conductivity `k(phi) = (p kappa_s + (1-p) kappa_g) xi`.
   *
   * Host source `PoreMigration::conductivity`, transcribed verbatim (D-1's
   * clamp scope: the property interpolation uses the clamped `p`).
   *
   * \param phi Order parameter.
   * \return Conductivity in the model's units.
   */
  KOKKOS_INLINE_FUNCTION double conductivity(double phi) const noexcept {
    const double p = interpolation_clamped(phi);
    return (p * params.kappa_s + (1.0 - p) * params.kappa_g) * params.xi;
  }

  /**
   * \brief The clamped-p heat capacity `c(phi) = p cp_s + (1-p) cp_g`.
   *
   * Host source `PoreMigration::heat_capacity`, transcribed verbatim.
   *
   * \param phi Order parameter.
   * \return Heat capacity in the model's units.
   */
  KOKKOS_INLINE_FUNCTION double heat_capacity(double phi) const noexcept {
    const double p = interpolation_clamped(phi);
    return p * params.cp_s + (1.0 - p) * params.cp_g;
  }

  /**
   * \brief The reference's approximate temperature coefficient `theta_ref`.
   *
   * Host source `PoreMigration::theta_ref` (SLOTH's ThetaPsi.hpp
   * mu-independent branch), transcribed verbatim:
   * `(1-p) rho_v_eq/T (1.5 - psi/R) + psi chi`. This is NOT the exact
   * `d rho/dT` (`rho_T` is that one); the difference is load-bearing in the
   * density's thermal source.
   *
   * \param phi Order parameter.
   * \param psi Chemical potential divided by T.
   * \param T Temperature [K].
   * \return The approximate `d rho/dT` coefficient.
   */
  KOKKOS_INLINE_FUNCTION double theta_ref(double phi, double psi,
                                          double T) const noexcept {
    const double p = interpolation_clamped(phi);
    return (1.0 - p) * rho_vap_eq(T) / T *
               (kOnePointFive - psi / params.gas_constant) +
           psi * susceptibility(phi, T);
  }

  /**
   * \brief The exact fixed-`(phi, rho)` derivative `d rho / dT = -T chi dpsi_dT`.
   *
   * Host source `PoreMigration::rho_T`, transcribed verbatim; single source
   * of truth with `dpsi_dT`.
   *
   * \param phi Order parameter.
   * \param rho Conserved concentration.
   * \param T Temperature [K].
   * \return `d rho/dT` at fixed `(phi, rho)`.
   */
  KOKKOS_INLINE_FUNCTION double rho_T(double phi, double rho,
                                      double T) const noexcept {
    return -T * susceptibility(phi, T) * dpsi_dT(phi, rho, T);
  }

  /**
   * \brief The diffusion interpolation `q(phi)` selected by `q_order`.
   *
   * \param phi Order parameter.
   * \return `phi`, `phi^2 (3 - 2 phi)`, or `p(phi)` for order 1, 3, 5.
   */
  KOKKOS_INLINE_FUNCTION double q_interpolation(double phi) const noexcept {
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
   *
   * `q` is clamped to `[0, 1]` before the `1 - q` factor, exactly as the
   * Host model does, so the mobility cannot go negative for `phi > 1`.
   *
   * \param phi Order parameter.
   * \param T Temperature [K].
   * \return `(1 - clamp(q, 0, 1)) xi D_v rho_vap_eq / R`.
   */
  KOKKOS_INLINE_FUNCTION double potential_mobility(double phi, double T) const noexcept {
    const double q = clamp_unit(q_interpolation(phi));
    return (1.0 - q) * params.xi * params.diffusivity_vapor * rho_vap_eq(T) /
           params.gas_constant;
  }
};

static_assert(std::is_trivially_copyable_v<PoreMigrationParams>,
              "CudaPoreConstitutive stores PoreMigrationParams by value; the "
              "parameter type must remain trivially copyable for device capture.");
static_assert(std::is_standard_layout_v<PoreMigrationParams>,
              "PoreMigrationParams must remain standard layout.");
static_assert(std::is_trivially_copyable_v<CudaPoreConstitutive>,
              "The device constitutive functor must be trivially copyable.");
static_assert(std::is_standard_layout_v<CudaPoreConstitutive>,
              "The device constitutive functor must remain standard layout.");

}  // namespace alouette::detail
