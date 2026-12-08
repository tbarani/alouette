// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PoreMigrationConstitutive.cxx
 * \brief Pore migration in UO2: public constitutive callable wrappers
 *        delegating to the unified `PoreConstitutive` algebra.
 * \author Tommaso Barani
 */
#include "alouette/models/PoreMigration.h"
#include "PoreConstitutive.h"

namespace alouette {

double PoreMigration::interpolation(double phi) {
  return detail::PoreConstitutive{}.interpolation(phi);
}

double PoreMigration::interpolation_clamped(double phi) {
  return detail::PoreConstitutive{}.interpolation_clamped(phi);
}

double PoreMigration::interpolation_prime(double phi) {
  return detail::PoreConstitutive{}.interpolation_prime(phi);
}

double PoreMigration::interpolation_double_prime(double phi) {
  return detail::PoreConstitutive{}.interpolation_double_prime(phi);
}

double PoreMigration::omega() const {
  return detail::PoreConstitutive{p_}.omega();
}

double PoreMigration::lambda() const {
  return detail::PoreConstitutive{p_}.lambda();
}

double PoreMigration::double_well(double phi) const {
  return detail::PoreConstitutive{p_}.double_well(phi);
}

double PoreMigration::double_well_prime(double phi) const {
  return detail::PoreConstitutive{p_}.double_well_prime(phi);
}

double PoreMigration::rho_vap_eq(double T) const {
  return detail::PoreConstitutive{p_}.rho_vap_eq(T);
}

double PoreMigration::drho_vap_eq_dT(double T) const {
  return detail::PoreConstitutive{p_}.drho_vap_eq_dT(T);
}

double PoreMigration::a_vap(double T) const {
  return detail::PoreConstitutive{p_}.a_vap(T);
}

double PoreMigration::a_sol(double T) const {
  return detail::PoreConstitutive{p_}.a_sol(T);
}

double PoreMigration::psi_eq(double T) const {
  return detail::PoreConstitutive{p_}.psi_eq(T);
}

double PoreMigration::dpsi_eq_dT(double T) const {
  return detail::PoreConstitutive{p_}.dpsi_eq_dT(T);
}

double PoreMigration::susceptibility(double phi, double T) const {
  return detail::PoreConstitutive{p_}.susceptibility(phi, T);
}

double PoreMigration::rho_eq(double phi, double T) const {
  return detail::PoreConstitutive{p_}.rho_eq(phi, T);
}

double PoreMigration::rho_eq_phi(double phi, double T) const {
  return detail::PoreConstitutive{p_}.rho_eq_phi(phi, T);
}

double PoreMigration::rho_of(double phi, double psi, double T) const {
  return detail::PoreConstitutive{p_}.rho_of(phi, psi, T);
}

double PoreMigration::psi_of(double phi, double rho, double T) const {
  return detail::PoreConstitutive{p_}.psi_of(phi, rho, T);
}

double PoreMigration::dpsi_drho(double phi, double T) const {
  return detail::PoreConstitutive{p_}.dpsi_drho(phi, T);
}

double PoreMigration::rho_phi(double phi, double rho, double T) const {
  return detail::PoreConstitutive{p_}.rho_phi(phi, rho, T);
}

double PoreMigration::dpsi_dphi(double phi, double rho, double T) const {
  return detail::PoreConstitutive{p_}.dpsi_dphi(phi, rho, T);
}

double PoreMigration::d_inverse_avap_dT(double T) const {
  return detail::PoreConstitutive{p_}.d_inverse_avap_dT(T);
}

double PoreMigration::dpsi_dT(double phi, double rho, double T) const {
  return detail::PoreConstitutive{p_}.dpsi_dT(phi, rho, T);
}

double PoreMigration::q_interpolation(double phi) const {
  return detail::PoreConstitutive{p_}.q_interpolation(phi);
}

double PoreMigration::potential_mobility(double phi, double T) const {
  return detail::PoreConstitutive{p_}.potential_mobility(phi, T);
}

double PoreMigration::reference_diffusivity_rho() const {
  return detail::PoreConstitutive{p_}.reference_diffusivity_rho();
}

double PoreMigration::reference_diffusivity_T() const {
  return detail::PoreConstitutive{p_}.reference_diffusivity_T();
}

double PoreMigration::conductivity(double phi) const {
  return detail::PoreConstitutive{p_}.conductivity(phi);
}

double PoreMigration::heat_capacity(double phi) const {
  return detail::PoreConstitutive{p_}.heat_capacity(phi);
}

double PoreMigration::theta_ref(double phi, double psi, double T) const {
  return detail::PoreConstitutive{p_}.theta_ref(phi, psi, T);
}

double PoreMigration::dtheta_dpsi(double phi, double T) const {
  return detail::PoreConstitutive{p_}.dtheta_dpsi(phi, T);
}

double PoreMigration::rho_T(double phi, double rho, double T) const {
  return detail::PoreConstitutive{p_}.rho_T(phi, rho, T);
}

}  // namespace alouette
