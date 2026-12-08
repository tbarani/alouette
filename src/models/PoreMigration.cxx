// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PoreMigration.cxx
 * \brief Pore migration in UO2: parameter factories, constructor, metadata,
 *        and physics identity.
 * \author Tommaso Barani
 */
#include "alouette/models/PoreMigration.h"
#include "alouette/models/PhysicsIdentity.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace alouette {
namespace {

constexpr double kTwoPi = 6.283185307179586;
constexpr double kPi = 3.141592653589793238462643383279502884;

}  // namespace

PoreMigrationParams PoreMigration::sloth_parameters() {
  return PoreMigrationParams{};
}

PoreMigrationParams PoreMigration::nondim_parameters() {
  PoreMigrationParams p;
  p.gas_constant = 1.0;
  p.avogadro = 1.0;
  p.planck = 1.0;
  p.molar_mass_uo2 = 1.0;
  p.p0 = 1.0;
  p.evap_enthalpy = 1.0;
  p.temp_ref = 1.0;
  p.grad_temp = 1.0;
  p.rhos = 1.0;
  p.rhos_tilde = 1.0e-3;
  p.diffusivity_vapor = 1.0;
  p.xi = 1.0;
  p.curvature_ratio = 1.0e4;
  p.kappa_s = 2.25;
  p.kappa_g = 0.63;
  p.cp_s = 1.0;
  p.cp_g = 1.0;
  p.thickness = 0.05;
  p.sigma = 1.0;
  p.mobility = 1.0;
  p.stabilization = 0.0;
  return p;
}

double PoreMigration::initial_temperature(double y, double ly, double radius,
                                          const PoreMigrationParams& params,
                                          TemperatureProfile profile) {
  if (!(ly > 0.0) || !std::isfinite(ly)) {
    throw std::invalid_argument(
        "PoreMigration::initial_temperature: ly must be positive and finite");
  }
  if (!std::isfinite(y)) {
    throw std::invalid_argument(
        "PoreMigration::initial_temperature: y must be finite");
  }
  if (profile == TemperatureProfile::Sine) {
    // The M-c drivers' profile, term for term: dT = grad_temp Ly/pi makes the
    // CENTRE slope exactly -grad_temp, and the single sine has no seam
    // artifact (it is one Fourier mode).
    const double drop = params.grad_temp * ly / kPi;
    return params.temp_ref -
           0.5 * drop * std::sin(kTwoPi * (y - 0.5 * ly) / ly);
  }
  // The ramp: linear across the pore, quintic-smoothstep return in the outer
  // collar. `collar > 0` is what makes the blend defined; the drivers' collar
  // rule (2 R <= min(Lx, Ly)/2) keeps it at least R wide.
  const double half = 0.5 * ly;
  const double collar = half - radius;
  if (!(radius > 0.0) || !std::isfinite(radius) || !(collar > 0.0)) {
    throw std::invalid_argument(
        "PoreMigration::initial_temperature: the ramp profile needs a "
        "positive finite radius with radius < ly/2 (the outer collar width "
        "is ly/2 - radius, and the blend has no domain when it is empty)");
  }
  const double delta = y - half;
  if (std::abs(delta) <= radius) {
    return params.temp_ref - params.grad_temp * delta;
  }
  // s = 0 at the pore face (the blend starts from the pure ramp), s = 1 at the
  // seam (W = 1, so the value is T_ref with a vanishing slope). The clamp only
  // absorbs the rounding of a caller sitting exactly on the boundary.
  const double s = std::clamp((std::abs(delta) - radius) / collar, 0.0, 1.0);
  const double w = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s);
  return params.temp_ref - params.grad_temp * delta * (1.0 - w);
}

PoreMigration::PoreMigration(PoreMigrationParams params) : p_(params) {
  const auto require_positive = [](double value, const char* name) {
    if (!(value > 0.0) || !std::isfinite(value)) {
      throw std::invalid_argument(std::string("PoreMigration: ") + name +
                                  " must be positive and finite");
    }
  };
  const auto require_nonnegative = [](double value, const char* name) {
    if (!(value >= 0.0) || !std::isfinite(value)) {
      throw std::invalid_argument(std::string("PoreMigration: ") + name +
                                  " must be non-negative and finite");
    }
  };
  const auto require_finite = [](double value, const char* name) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument(std::string("PoreMigration: ") + name +
                                  " must be finite");
    }
  };

  require_positive(p_.gas_constant, "gas_constant");
  require_positive(p_.avogadro, "avogadro");
  require_positive(p_.planck, "planck");
  require_positive(p_.molar_mass_uo2, "molar_mass_uo2");
  require_positive(p_.thickness, "thickness");
  require_nonnegative(p_.sigma, "sigma");
  require_nonnegative(p_.mobility, "mobility");
  require_finite(p_.stabilization, "stabilization");
  require_nonnegative(p_.diffusivity_vapor, "diffusivity_vapor");
  require_nonnegative(p_.xi, "xi");
  require_positive(p_.curvature_ratio, "curvature_ratio");
  require_positive(p_.rhos, "rhos");
  require_positive(p_.rhos_tilde, "rhos_tilde");
  // p0 multiplies the vapor concentration, and psi_eq takes its logarithm: a
  // non-positive prefactor has no admissible state.
  require_positive(p_.p0, "p0");
  require_finite(p_.evap_enthalpy, "evap_enthalpy");
  require_positive(p_.temp_ref, "temp_ref");
  require_finite(p_.grad_temp, "grad_temp");
  require_nonnegative(p_.kappa_s, "kappa_s");
  require_nonnegative(p_.kappa_g, "kappa_g");
  require_positive(p_.cp_s, "cp_s");
  require_positive(p_.cp_g, "cp_g");
  require_finite(p_.reference_diffusivity_rho, "reference_diffusivity_rho");
  require_finite(p_.imposed_gradient, "imposed_gradient");
  require_finite(p_.reference_diffusivity_T, "reference_diffusivity_T");

  if (p_.q_order != 1 && p_.q_order != 3 && p_.q_order != 5) {
    throw std::invalid_argument(
        "PoreMigration: q_order must be 1, 3 or 5 (the interpolation orders "
        "the reference formulation implements)");
  }

  // The potential-primary split is checked against the q = p (order 5)
  // mobility only: the (M / C) coefficient's midpoint range, and with it the
  // reference split's stability reading, is what that order establishes. The
  // other orders are legal for the density model and are refused here rather
  // than inherited untested.
  if (p_.evolve_potential &&
      (p_.evolve_temperature || p_.imposed_gradient != 0.0 ||
       p_.q_order != 5)) {
    throw std::invalid_argument(
        "PoreMigration: evolve_potential implements the 2D frozen-periodic-"
        "temperature, q_order=5 case only: it requires evolve_temperature = "
        "false, imposed_gradient = 0 and q_order = 5");
  }

  // The held-gradient `E` form needs an evolving temperature: a frozen
  // profile holds no mean gradient, and the constructor says so.
  if (p_.imposed_gradient != 0.0 && !p_.evolve_temperature) {
    throw std::invalid_argument(
        "PoreMigration: imposed_gradient has no meaning with "
        "evolve_temperature = false: the temperature is frozen at its "
        "initial profile, so no mean gradient is held");
  }
}

int PoreMigration::n_nonconserved() const {
  // Potential-primary mode: phi and the frozen T are the two non-conserved
  // fields, and psi takes the third slot (the framework then applies its
  // diagonal symbol to psi itself, which is the point of the formulation).
  return p_.evolve_potential ? 3 : 2;
}

int PoreMigration::n_conserved() const {
  return p_.evolve_potential ? 0 : 1;
}

bool PoreMigration::needs_gradients() const { return true; }

double PoreMigration::stabilization(int field) const {
  return field == 0 ? p_.stabilization : 0.0;
}

double PoreMigration::gradient_coeff(int field) const {
  return field == 0 ? lambda() : 0.0;
}

bool PoreMigration::conserves_mass(int field) const {
  return !p_.evolve_potential && field == 2;
}

bool PoreMigration::has_flux(int field) const {
  // The concentration always; the temperature only when it evolves (a frozen
  // temperature's flux slabs do not exist, and the integrator allocates no
  // buffer for a non-opting field).
  return field == 2 || (field == 1 && p_.evolve_temperature);
}

void PoreMigration::require_fields(const ConstFields& u,
                                   const char* where) const {
  if (u.size() != static_cast<std::size_t>(n_fields())) {
    throw std::invalid_argument(
        std::string("PoreMigration::") + where + ": expected " +
        std::to_string(n_fields()) + " field(s), got " +
        std::to_string(u.size()));
  }
}

std::string PoreMigration::name() const {
  return p_.evolve_potential ? "pore_migration_potential" : "pore_migration";
}

std::string PoreMigration::physics_definition() const {
  const bool affine = p_.imposed_gradient != 0.0;
  if (affine && !geometry_set_) {
    throw std::logic_error(
        "PoreMigration physics identity: affine geometry is required");
  }
  const double d_rho = reference_diffusivity_rho();
  const double d_T = reference_diffusivity_T();
  if (!std::isfinite(d_rho) || !std::isfinite(d_T)) {
    throw std::invalid_argument(
        "PoreMigration physics identity: non-finite resolved split");
  }
  nlohmann::json spec = {
      {"name", name()},
      {"formulation", p_.evolve_potential
           ? "pore_psi_potential_primary_v1"
           : "pore_rho_full_chain_rule_continuum_rates_v1"},
      {"fields", {"phi", affine ? "T_periodic" : "T",
                  p_.evolve_potential ? "psi" : "rho"}},
      {"temperature_mode", affine ? "affine_y_2d_v1" :
          (p_.evolve_temperature ? "periodic_conduction_v1" : "frozen_field_v1")},
      {"clamp_policy", "constitutive_and_transport_clamped_dynamics_unclamped_v1"},
      {"parameters", {
          {"gas_constant", p_.gas_constant}, {"avogadro", p_.avogadro},
          {"planck", p_.planck}, {"molar_mass_uo2", p_.molar_mass_uo2},
          {"thickness", p_.thickness}, {"sigma", p_.sigma},
          {"mobility", p_.mobility}, {"stabilization", p_.stabilization},
          {"diffusivity_vapor", p_.diffusivity_vapor}, {"xi", p_.xi},
          {"curvature_ratio", p_.curvature_ratio}, {"rhos", p_.rhos},
          {"rhos_tilde", p_.rhos_tilde}, {"p0", p_.p0},
          {"evap_enthalpy", p_.evap_enthalpy}, {"q_order", p_.q_order},
          {"imposed_gradient", p_.imposed_gradient}, {"kappa_s", p_.kappa_s},
          {"kappa_g", p_.kappa_g}, {"cp_s", p_.cp_s}, {"cp_g", p_.cp_g},
          {"evolve_temperature", p_.evolve_temperature},
          {"evolve_potential", p_.evolve_potential},
          {"reference_diffusivity_rho", d_rho},
          {"reference_diffusivity_T", d_T}}}};
  if (affine) {
    // Rank-local offsets/extents describe the partition, not the physical map.
    spec["affine_geometry"] = {{"origin_y", geometry_.origin_y},
        {"dy", geometry_.dy}, {"ly", geometry_.ly}};
  }
  // temp_ref/grad_temp only build initial profiles; checkpoint fields replace them.
  return canonical_physics_definition(spec.dump());
}

}  // namespace alouette
