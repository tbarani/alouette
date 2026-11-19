// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PoreMigration.cxx
 * \brief Pore migration in UO2: the frozen-temperature thermodynamics and the
 *        M-d conduction equation.
 * \author Tommaso Barani
 */
#include "alouette/models/PoreMigration.h"
#include "alouette/models/PhysicsIdentity.h"

#include <nlohmann/json.hpp>

#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>

namespace alouette {
namespace {

constexpr double kTwoPi = 6.283185307179586;
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kLogOnePointFive = 1.5;
/// The bare 1.5 of the reference's ThetaPsi coefficient (distinct from
/// kLogOnePointFive, which is the coefficient of the log in psi_eq).
constexpr double kOnePointFive = 1.5;

/**
 * \brief Run a cell loop whose body may refuse, and turn a refusal into a
 *        UNIFORM, collective one.
 *
 * Same shape as the fission-gas helper: the pointwise kernel can refuse a cell
 * (a non-finite state, a non-positive temperature), and a refusal on ONE rank
 * only would unwind that rank while its peers walk into the next FFT
 * collective -- the measured F07 hang. The refusal is caught INSIDE the cell
 * loop (an exception must not leave a Kokkos parallel region), counted
 * atomically, and reduced through core::collective_failure BEFORE the next
 * collective, so every rank throws the same message.
 *
 * \param nx The local extent along the first axis.
 * \param ny The local extent along the second axis.
 * \param nz The local extent along the third axis.
 * \param what What the loop was doing, for the refusal message.
 * \param mpi_comm The communicator the refusal is reduced over: the model's
 *        set communicator or, when unset, Runtime::mpi_comm(). Resolved by
 *        the caller AT CALL TIME.
 * \param body The cell body, called with the cell index.
 * \throws std::runtime_error If any rank's loop refused a cell.
 */
template <typename Body>
void guarded_cells(int nx, int ny, int nz, const char* what, void* mpi_comm,
                   Body&& body) {
  std::atomic<int> failures{0};
  Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
    try {
      body(ijk);
    } catch (const std::exception&) {
      failures.fetch_add(1, std::memory_order_relaxed);
    }
  });
  const std::string refusal = core::collective_failure(
      failures.load(std::memory_order_relaxed) == 0,
      std::string("pore-migration: a cell was refused by the pointwise "
                  "kernel (") +
          what + ")",
      mpi_comm);
  if (!refusal.empty()) {
    throw std::runtime_error(refusal);
  }
}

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
  // profile holds no mean gradient, and the constructor says so. It no longer
  // constrains the mobility or the vapor diffusivity -- with the geometry
  // hook (`set_geometry`) the thermodynamics is evaluated at the physical
  // Theta, so the coupled held-gradient mode is legal. The geometry
  // requirement is enforced at kernel evaluation (a missing layout refuses
  // the first kernel call collectively), because the constructor cannot know
  // when the caller will set it.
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

double PoreMigration::interpolation(double phi) {
  return phi * phi * phi * (6.0 * phi * phi - 15.0 * phi + 10.0);
}

double PoreMigration::interpolation_clamped(double phi) {
  // The CONSTITUTIVE solid fraction (SLOTH's Susceptibility.hpp clamps for
  // this reason). `p` is already inside [0, 1] and monotone on [0, 1], so this
  // changes nothing in the physical range; outside it, it keeps the
  // two-parabola inversion on the phase's own branch instead of letting
  // `chi = p/a_s + (1-p)/a_v` cross zero (hence `T chi < 0`) once
  // `p - 1 > a_v/a_s = 1/k`. The dynamics keep the unclamped polynomial: see
  // interpolation().
  return std::clamp(interpolation(phi), 0.0, 1.0);
}

double PoreMigration::interpolation_prime(double phi) {
  // p = 6 phi^5 - 15 phi^4 + 10 phi^3, so p' = 30 phi^4 - 60 phi^3 + 30 phi^2
  // = 30 phi^2 (1 - phi)^2.
  const double one_minus = 1.0 - phi;
  return 30.0 * phi * phi * one_minus * one_minus;
}

double PoreMigration::interpolation_double_prime(double phi) {
  return 60.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi);
}

double PoreMigration::omega() const { return 12.0 * p_.sigma / p_.thickness; }

double PoreMigration::lambda() const {
  // 3 sigma epsilon/2, the pair with omega = 12 sigma/epsilon that makes a
  // planar interface carry exactly sigma: sigma = sqrt(2 W kappa)/6 with
  // W = omega and kappa = lambda.
  return 1.5 * p_.sigma * p_.thickness;
}

double PoreMigration::double_well(double phi) const {
  const double one_minus = 1.0 - phi;
  return omega() * phi * phi * one_minus * one_minus;
}

double PoreMigration::double_well_prime(double phi) const {
  return 2.0 * omega() * phi * (1.0 - phi) * (1.0 - 2.0 * phi);
}

double PoreMigration::rho_vap_eq(double T) const {
  const double RT = p_.gas_constant * T;
  return p_.p0 / RT * std::exp(-p_.evap_enthalpy / RT);
}

double PoreMigration::drho_vap_eq_dT(double T) const {
  // d/dT [p0/(R T) exp(-H/(R T))]
  //   = rho_vap_eq (-1/T + H/(R T^2)).
  return rho_vap_eq(T) *
         (-1.0 / T + p_.evap_enthalpy / (p_.gas_constant * T * T));
}

double PoreMigration::a_vap(double T) const {
  return p_.gas_constant * T / rho_vap_eq(T);
}

double PoreMigration::a_sol(double T) const {
  return p_.curvature_ratio * a_vap(T);
}

double PoreMigration::psi_eq(double T) const {
  // SLOTH's equilibrium_potential: mu_eq/T with mu_eq = R T (ln(NA rho) + logT)
  // and logT = 1.5 ln(h^2/(2 pi m k_B T)), m = M_UO2/NA, k_B = R/NA.
  const double molecular_mass = p_.molar_mass_uo2 / p_.avogadro;
  const double boltzmann = p_.gas_constant / p_.avogadro;
  const double thermal = p_.planck * p_.planck /
                         (kTwoPi * molecular_mass * boltzmann * T);
  return p_.gas_constant *
         (std::log(p_.avogadro * rho_vap_eq(T)) +
          kLogOnePointFive * std::log(thermal));
}

double PoreMigration::dpsi_eq_dT(double T) const {
  // psi_eq = R ln(NA rho) + 1.5 R ln(h^2/(2 pi m k_B T)) with
  // d ln(rho)/dT = -1/T + H/(R T^2), so
  //   d psi_eq/dT = H/T^2 - 2.5 R/T.
  return p_.evap_enthalpy / (T * T) - 2.5 * p_.gas_constant / T;
}

double PoreMigration::susceptibility(double phi, double T) const {
  const double p = interpolation_clamped(phi);
  return p / a_sol(T) + (1.0 - p) / a_vap(T);
}

double PoreMigration::rho_eq(double phi, double T) const {
  // The solid branch carries the SCALED rhos_tilde, not the physical rhos:
  // SLOTH's ConcUpdate receives its "solid_phase_concentration" parameter from
  // the rhos_tilde entry (both Parameter objects use that key; the concentration
  // update gets the rhos_tilde one), and the rho IC in main.cpp uses
  // vapor_in_solid = rhos_tilde as well. The physical rhos = 3.91e4 enters ONLY
  // the Allen-Cahn SolidGas driving force.
  //
  // p is the CLAMPED constitutional solid fraction (see interpolation_clamped),
  // so phi outside [0, 1] pins to the phase's own concentration.
  const double p = interpolation_clamped(phi);
  return p * p_.rhos_tilde + (1.0 - p) * rho_vap_eq(T);
}

double PoreMigration::rho_eq_phi(double phi, double T) const {
  // d rho_eq/d phi, mirroring rho_eq EXACTLY: rho_eq carries the CLAMPED
  // constitutional fraction p, so outside phi in [0, 1] the law is flat and
  // the derivative is zero, while inside the clamp is inactive and the
  // polynomial's derivative applies. At the endpoints the polynomial
  // derivative already vanishes (p'(0) = p'(1) = 0), so which branch is taken
  // there changes nothing.
  const double pp = (phi > 0.0 && phi < 1.0) ? interpolation_prime(phi) : 0.0;
  return pp * (p_.rhos_tilde - rho_vap_eq(T));
}

double PoreMigration::rho_of(double phi, double psi, double T) const {
  // SLOTH's ConcUpdate: each phase is a parabola in psi around psi_eq, and the
  // total is the p-weighted sum. The solid parabola is centered at rhos_tilde
  // (see rho_eq). p is CLAMPED so this stays the exact inverse of psi_of and
  // its equilibrium/chi counterparts on both sides of [0, 1].
  const double p = interpolation_clamped(phi);
  const double delta = T * (psi - psi_eq(T));
  const double solid = p_.rhos_tilde + delta / a_sol(T);
  const double vapor = rho_vap_eq(T) + delta / a_vap(T);
  return p * solid + (1.0 - p) * vapor;
}

double PoreMigration::psi_of(double phi, double rho, double T) const {
  // The exact algebraic inverse of rho_of: rho = rho_eq + T chi (psi - psi_eq),
  // with rho_eq and chi from the CLAMPED law. Outside phi in [0, 1] both pin to
  // the phase values, so a solid cell that overshoots past phi = 1 keeps its
  // physical psi - psi_eq instead of reading the solid concentration through
  // the (negative) unclamped chi.
  return psi_eq(T) + (rho - rho_eq(phi, T)) / (T * susceptibility(phi, T));
}

double PoreMigration::dpsi_drho(double phi, double T) const {
  return 1.0 / (T * susceptibility(phi, T));
}

double PoreMigration::rho_phi(double phi, double rho, double T) const {
  // The FULL constitutive derivative d rho/d phi at FIXED psi (and frozen T):
  //   rho = rho_eq(phi,T) + T chi(phi,T) (psi - psi_eq(T))
  //   => d rho/d phi|_psi = rho_eq_phi + T (psi - psi_eq) chi_phi.
  // The second term is load-bearing in the transformed rho equation: the
  // source coefficient is (rho_phi - b), not (rho_eq_phi - b). The partials
  // follow the CLAMPED law: outside phi in [0, 1] p is constant (0 or 1), so
  // rho_eq_phi = chi_phi = 0 and the law is flat there.
  const double pp = (phi > 0.0 && phi < 1.0) ? interpolation_prime(phi) : 0.0;
  const double psi = psi_of(phi, rho, T);
  const double dchi_dphi = pp * (1.0 / a_sol(T) - 1.0 / a_vap(T));
  return rho_eq_phi(phi, T) + T * (psi - psi_eq(T)) * dchi_dphi;
}

double PoreMigration::dpsi_dphi(double phi, double rho, double T) const {
  // Differentiate rho(phi, psi, T) = rho_eq + T (psi - psi_eq) chi at fixed
  // rho and T and solve for dpsi/dphi: 0 = rho_phi d phi + T chi d psi, so
  // dpsi/dphi = -rho_phi/(T chi). Single source of truth with rho_phi (the
  // implicit differentiation and the transformed source cannot drift apart).
  return -rho_phi(phi, rho, T) / (T * susceptibility(phi, T));
}

double PoreMigration::d_inverse_avap_dT(double T) const {
  // 1/a_v = rho_vap_eq/(R T); with rho' = rho (-1/T + H/(R T^2)),
  //   d(1/a_v)/dT = (rho/R)(H/(R T^3) - 2/T^2).
  return rho_vap_eq(T) / p_.gas_constant *
         (p_.evap_enthalpy / (p_.gas_constant * T * T * T) - 2.0 / (T * T));
}

double PoreMigration::dpsi_dT(double phi, double rho, double T) const {
  // Same implicit-function-theorem step as dpsi_dphi, now in T. The chain
  // carries TWO T-dependencies: psi_eq(T) itself, and the (T chi) prefactor:
  //   psi = psi_eq(T) + (rho - rho_eq(phi,T)) / (T chi(phi,T))
  // Differentiating at fixed rho gives
  //   d psi/dT = d psi_eq/dT
  //              - [d rho_eq/dT + (psi - psi_eq) d(T chi)/dT] / (T chi).
  // The d psi_eq/dT term is NOT optional: its magnitude (~1.5 at the nondim
  // set) dwarfs the rest, and the finite-difference gate caught its absence.
  // p is the CLAMPED constitutional fraction: outside phi in [0, 1] it is
  // constant, so d rho_eq/dT and d chi/dT carry only the phase's own branch.
  const double p = interpolation_clamped(phi);
  const double psi = psi_of(phi, rho, T);
  const double chi = susceptibility(phi, T);
  const double d_inv_av = d_inverse_avap_dT(T);
  const double dchi_dT =
      p * d_inv_av / p_.curvature_ratio + (1.0 - p) * d_inv_av;
  const double drho_eq_dT = (1.0 - p) * drho_vap_eq_dT(T);
  const double dTchi_dT = chi + T * dchi_dT;
  return dpsi_eq_dT(T) -
         (drho_eq_dT + (psi - psi_eq(T)) * dTchi_dT) / (T * chi);
}

double PoreMigration::q_interpolation(double phi) const {
  // q_order is validated to be 1, 3 or 5 in the constructor; 5 is q = p.
  switch (p_.q_order) {
    case 1:
      return phi;
    case 3:
      return phi * phi * (3.0 - 2.0 * phi);
    default:
      return interpolation(phi);
  }
}

double PoreMigration::potential_mobility(double phi, double T) const {
  // SLOTH's PotentialMobility.hpp clamps the interpolation q to [0, 1]
  // (src/Coefficients/PotentialMobility.hpp:113). The clamp is load-bearing:
  // the unclamped q(phi) exceeds 1 for phi > 1, which makes 1 - q and hence
  // M_psi NEGATIVE there (measured -1.29e-16 at phi = 1.0056 in the SI set).
  const double q = std::clamp(q_interpolation(phi), 0.0, 1.0);
  return (1.0 - q) * p_.xi * p_.diffusivity_vapor * rho_vap_eq(T) /
         p_.gas_constant;
}

double PoreMigration::reference_diffusivity_rho() const {
  return p_.reference_diffusivity_rho < 0.0
             ? 0.5 * p_.xi * p_.diffusivity_vapor
             : p_.reference_diffusivity_rho;
}

double PoreMigration::reference_diffusivity_T() const {
  // The midpoint of the physical diffusivity a(phi) = k(phi)/c(phi)'s two
  // ENDPOINT values: the same Zhu/Chen/Shen/Tikare reference split the
  // concentration equation uses. An override is the caller's to defend; below
  // a_max/2 the homogeneous diffusion loses its unconditional stability.
  return p_.reference_diffusivity_T < 0.0
             ? 0.5 * (p_.kappa_s * p_.xi / p_.cp_s +
                      p_.kappa_g * p_.xi / p_.cp_g)
             : p_.reference_diffusivity_T;
}

double PoreMigration::conductivity(double phi) const {
  // The property interpolation follows the CLAMP scope of D-1 (SLOTH's
  // TwoPhaseConductivity.hpp clamps p for exactly this reason), and the xi
  // factor is the same scale the vapor diffusivity carries.
  const double p = interpolation_clamped(phi);
  return (p * p_.kappa_s + (1.0 - p) * p_.kappa_g) * p_.xi;
}

double PoreMigration::heat_capacity(double phi) const {
  // Same clamp scope as conductivity (SLOTH's TwoPhaseHeatCapacity.hpp).
  const double p = interpolation_clamped(phi);
  return p * p_.cp_s + (1.0 - p) * p_.cp_g;
}

double PoreMigration::theta_ref(double phi, double psi, double T) const {
  // SLOTH's ThetaPsi.hpp (the mu-independent branch, which is the one the
  // reference run's unit prefactor selects), transcribed verbatim:
  //   theta = (1-p) rho_v_eq/T (1.5 - psi/R) + psi chi.
  // This is the reference's APPROXIMATE d rho/dT (its solid branch sets
  // drhodT_solid = 0), NOT the exact derivative -- rho_T is that one, and the
  // difference is why the two do not cancel in the density's thermal source.
  // `p` and `chi` are the clamped constitutional quantities, as in
  // ThetaPsi.hpp:88. The algebraically equivalent cancellation-avoiding form
  // 1.5 (1-p) rho_v_eq/T + psi p/a_s is the same number.
  const double p = interpolation_clamped(phi);
  return (1.0 - p) * rho_vap_eq(T) / T *
                 (kOnePointFive - psi / p_.gas_constant) +
         psi * susceptibility(phi, T);
}

double PoreMigration::dtheta_dpsi(double phi, double T) const {
  // d/dpsi of the theta_ref above: the (1-p) rho_v/(R T) part of chi cancels
  // the explicit -(1-p) rho_v/(R T) term, leaving exactly p/a_s. The clamp is
  // the same constitutive clamp theta_ref uses, so the derivative is the
  // derivative of the implemented function (pinned by the linearity check).
  const double p = interpolation_clamped(phi);
  return p / a_sol(T);
}

double PoreMigration::rho_T(double phi, double rho, double T) const {
  // d rho/dT at fixed (phi, psi), by the implicit function theorem on this
  // model's own psi_of: differentiating
  //   psi = psi_eq(T) + (rho - rho_eq(phi,T))/(T chi(phi,T))
  // at fixed rho gives rho_T = -T chi dpsi_dT, and dpsi_dT already carries the
  // rho_eq_T and C_T (psi - psi_eq) shares. Single source of truth with
  // dpsi_dT, so the source and the recovered potential cannot drift apart.
  return -T * susceptibility(phi, T) * dpsi_dT(phi, rho, T);
}

void* PoreMigration::guard_comm() const {
  // At CALL TIME, on purpose: an un-set model resolves exactly what the
  // pre-plumb path read, so the default behaviour is unchanged.
  return (mpi_comm_ != nullptr) ? mpi_comm_ : Runtime::mpi_comm();
}

void PoreMigration::set_mpi_comm(void* mpi_comm) { mpi_comm_ = mpi_comm; }

bool PoreMigration::affine_mode() const {
  return p_.evolve_temperature && p_.imposed_gradient != 0.0;
}

double PoreMigration::affine_temperature(double T_periodic, int local_j) const {
  // y = origin_y + (local_y0 + j) dy, and Theta = T - G (y - Ly/2). The
  // GLOBAL index is what makes every rank evaluate the same physical
  // coordinate (the M2 lesson); the affine offset is time-independent, so
  // d_t Theta == d_t T_periodic and the thermal rate needs no correction.
  const double y = geometry_.origin_y +
                   static_cast<double>(geometry_.local_y0 + local_j) *
                       geometry_.dy;
  return T_periodic - p_.imposed_gradient * (y - 0.5 * geometry_.ly);
}

void PoreMigration::require_affine_kernel(int ny, int nz, int dim,
                                          const char* what) const {
  if (!affine_mode()) {
    return;
  }
  // A uniform per-rank verdict, reduced before the cell loops: the failure is
  // normally identical on every rank, and even when it is not (a caller that
  // set the layout on one rank only) the reduction is what turns it into a
  // uniform refusal instead of the F07 hang. `guarded_cells` would also
  // coordinate it, at one caught exception PER CELL; these checks are
  // uniform, so one reduction per kernel call is the cheaper shape.
  bool ok = true;
  std::string message;
  if (dim != 2) {
    // The LOCAL extent cannot see this: the solver keeps the GLOBAL
    // dimensionality in `FieldDerivatives::dim`, and a 3D grid split into
    // one-plane slabs has `nz == 1` on every rank (the audit-F01 lesson).
    ok = false;
    message =
        "the affine held-gradient mode is 2D only (a 3D GLOBAL grid was "
        "found: the derivatives' dim != 2, even though this rank's slab may "
        "be a single plane)";
  } else if (nz > 1) {
    ok = false;
    message =
        "the affine held-gradient mode is 2D only (a local nz > 1 was "
        "found)";
  } else if (!geometry_set_) {
    ok = false;
    message =
        "the affine held-gradient mode requires PoreMigration::set_geometry: "
        "the physical Theta cannot be formed from the periodic field alone";
  } else if (geometry_.ny != ny) {
    ok = false;
    message =
        "the caller's layout.ny (" + std::to_string(geometry_.ny) +
        ") disagrees with this rank's local y extent (" + std::to_string(ny) +
        "): the layout is caller-owned and a mismatch evaluates Theta at the "
        "wrong physical coordinate";
  }
  const std::string refusal = core::collective_failure(
      ok, std::string("pore-migration: ") + what + ": " + message,
      guard_comm());
  if (!refusal.empty()) {
    throw std::runtime_error(refusal);
  }
}

void PoreMigration::set_geometry(const PoreGeometryLayout& layout) {
  if (!std::isfinite(layout.origin_y)) {
    throw std::invalid_argument(
        "PoreMigration::set_geometry: origin_y must be finite");
  }
  if (!(layout.ly > 0.0) || !std::isfinite(layout.ly)) {
    throw std::invalid_argument(
        "PoreMigration::set_geometry: ly must be positive and finite");
  }
  if (!(layout.dy > 0.0) || !std::isfinite(layout.dy)) {
    throw std::invalid_argument(
        "PoreMigration::set_geometry: dy must be positive and finite");
  }
  if (layout.ny <= 0) {
    throw std::invalid_argument(
        "PoreMigration::set_geometry: ny must be positive");
  }
  if (layout.local_y0 < 0) {
    throw std::invalid_argument(
        "PoreMigration::set_geometry: local_y0 must be non-negative");
  }
  const bool same =
      geometry_set_ &&
      layout.origin_y == geometry_.origin_y && layout.dy == geometry_.dy &&
      layout.ly == geometry_.ly && layout.local_y0 == geometry_.local_y0 &&
      layout.ny == geometry_.ny;
  if (geometry_set_ && !same) {
    throw std::invalid_argument(
        "PoreMigration::set_geometry: a DIFFERENT layout was already set ON "
        "THIS MODEL (the geometry is caller-owned and fixed for the run; a "
        "re-set with a different y origin would silently change the physical "
        "temperature this model evaluates. This is a per-model check: the "
        "setter cannot see any other rank's layout)");
  }
  geometry_ = layout;
  geometry_set_ = true;
}

bool PoreMigration::has_geometry() const { return geometry_set_; }

void PoreMigration::require_fields(const ConstFields& u,
                                   const char* where) const {
  if (u.size() != static_cast<std::size_t>(n_fields())) {
    throw std::invalid_argument(
        std::string("PoreMigration::") + where + ": expected " +
        std::to_string(n_fields()) + " field(s), got " +
        std::to_string(u.size()));
  }
}

void PoreMigration::linear_symbol(int field, const SpectralGrid2D& grid,
                                  Field<std::complex<double>>& L) const {
  const double l_phi = -p_.mobility * lambda();
  const double d_ref = reference_diffusivity_rho();
  const double a_t =
      p_.evolve_temperature ? reference_diffusivity_T() : 0.0;
  // Finite PARAMETERS can still produce a non-finite A_T (a subnormal capacity
  // divides to infinity). The symbol is built from A_T, so the refusal is here,
  // before any mode is written: every rank computes the same parameter-level
  // value, so every rank refuses identically.
  if (p_.evolve_temperature && !std::isfinite(a_t)) {
    throw std::invalid_argument(
        "PoreMigration::linear_symbol: the temperature equation's reference "
        "diffusivity is not finite (check reference_diffusivity_T and the "
        "heat capacities)");
  }
  Runtime::for_each_3d(L.extent(0), L.extent(1), L.extent(2),
                       [&](Index3D ijk) {
                         const double k2 = grid.ksq(ijk.i, ijk.j, ijk.k);
                         double s = 0.0;
                         switch (field) {
                           case 0:
                             // M lambda lap phi, the implicit half of the
                             // Allen-Cahn transport.
                             s = l_phi * k2;
                             break;
                           case 1:
                             // The reference half of the conduction's
                             // div(k(phi)(grad T + E)); the correction and the
                             // flux divergence are explicit. A frozen
                             // temperature has no dynamics at all.
                             s = p_.evolve_temperature ? -a_t * k2 : 0.0;
                             break;
                           case 2:
                             // The reference half of div(M_psi grad psi); the
                             // correction is in the pointwise density and in
                             // the flux.
                             s = -d_ref * k2;
                             break;
                           default:
                             s = 0.0;
                             break;
                         }
                         L.host(ijk.i, ijk.j, ijk.k) =
                             std::complex<double>(s, 0.0);
                       });
}

void PoreMigration::nonlinear_symbol(int field, const SpectralGrid2D&,
                                     Field<std::complex<double>>& P) const {
  // Every field carries its whole explicit term as a pointwise density: the
  // variable-coefficient transport has become local (the flux hook) and the
  // rest was local already.
  (void)field;
  Runtime::for_each_3d(P.extent(0), P.extent(1), P.extent(2),
                       [&](Index3D ijk) {
                         P.host(ijk.i, ijk.j, ijk.k) =
                             std::complex<double>(1.0, 0.0);
                       });
}

double PoreMigration::stabilization(int field) const {
  return field == 0 ? p_.stabilization : 0.0;
}

void PoreMigration::bulk_density(const ConstFields& u,
                                 Field<double>& out) const {
  require_fields(u, "bulk_density");
  Runtime::for_each_3d(out.extent(0), out.extent(1), out.extent(2),
                       [&](Index3D ijk) {
                         const double phi =
                             u[0].get().host(ijk.i, ijk.j, ijk.k);
                         out.host(ijk.i, ijk.j, ijk.k) = double_well(phi);
                       });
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

void PoreMigration::explicit_rhs(const ConstFields& u,
                                 const Fields& N) const {
  (void)u;
  (void)N;
  throw std::logic_error(
      "PoreMigration: the framework called the derivative-free explicit_rhs, "
      "but needs_gradients() is true");
}

void PoreMigration::explicit_rhs(const ConstFields& u, const FieldDerivatives& d,
                                 const Fields& N) const {
  require_fields(u, "explicit_rhs");
  if (p_.evolve_potential) {
    potential_rhs(u, d, N);
    return;
  }
  const int nx = N[0].get().extent(0);
  const int ny = N[0].get().extent(1);
  const int nz = N[0].get().extent(2);
  const double mobility = p_.mobility;
  const double rhos = p_.rhos;
  const double latent_scale = p_.xi * p_.rhos_tilde;
  const double d_ref = reference_diffusivity_rho();
  const bool thermal = p_.evolve_temperature;
  const bool affine = affine_mode();
  const double a_t = thermal ? reference_diffusivity_T() : 0.0;
  const int dim = d.dim;

  // The affine preconditions, coordinated before the loop (see the header):
  // a 3D GLOBAL grid is refused even when this rank holds a single plane,
  // a local nz > 1 the same way, a missing layout and a layout whose extent
  // disagrees with this rank's field likewise.
  require_affine_kernel(ny, nz, dim, "the explicit right-hand side");

  guarded_cells(nx, ny, nz, "the explicit right-hand side", guard_comm(),
                [&](Index3D ijk) {
    const int i = ijk.i;
    const int j = ijk.j;
    const int k = ijk.k;
    const double phi = u[0].get().host(i, j, k);
    const double T_periodic = u[1].get().host(i, j, k);
    const double rho = u[2].get().host(i, j, k);
    if (!std::isfinite(phi) || !std::isfinite(T_periodic) ||
        !std::isfinite(rho)) {
      throw std::runtime_error("a state value is not finite");
    }
    // The thermodynamics' temperature: the periodic field itself in the free
    // mode, the physical Theta = T_periodic - G (y - Ly/2) in the affine one.
    // Both must be positive: T_periodic is what the thermal equation evolves,
    // Theta is what every thermodynamic callable reads.
    const double T_cell =
        affine ? affine_temperature(T_periodic, j) : T_periodic;
    if (!std::isfinite(T_cell) || !(T_periodic > 0.0) || !(T_cell > 0.0)) {
      throw std::runtime_error(
          affine ? "the temperature must be positive (both T_periodic and "
                   "Theta)"
                 : "the temperature must be positive");
    }
    const double psi = psi_of(phi, rho, T_cell);

    // The order parameter. Sign derivation: the Allen-Cahn residual is
    //   M d_t phi + [-M lambda lap phi + M W'] + M p' phase_change = 0
    // with phase_change = -Delta rho (psi - psi_eq) T and Delta rho = rho_s
    // (real_delta_rho = false). Moving the bracket to the right-hand side
    // gives the density below.
    const double rate_phi =
        -mobility * double_well_prime(phi) +
        mobility * interpolation_prime(phi) * rhos * T_cell *
            (psi - psi_eq(T_cell));
    N[0].get().host(i, j, k) = rate_phi;

    // The concentration. The framework evolves rho while the reference
    // evolves the potential psi, and the constitutive law is
    //   rho = rho_eq(phi, T) + C (psi - psi_eq(T)),   C = T chi,
    // so at frozen T
    //   d_t rho = C d_t psi + rho_phi d_t phi,
    //   rho_phi = d rho/d phi at FIXED psi
    //           = rho_eq_phi + C_phi (psi - psi_eq)   (full chain rule).
    // The reference's potential equation is
    //   C d_t psi + b d_t phi = div(M_psi grad psi),
    //   b = p'(phi) xi rhos_tilde,
    // hence the faithful transformed equation
    //   d_t rho = div(M_psi grad psi) + (rho_phi - b) d_t phi,
    // plus (rho_T - theta_ref) d_t T once the temperature evolves.
    // The flux hook carries the conservative divergence; the source below is
    // its (rho_phi - b) d_t phi part, on top of the explicit correction
    // -d_ref lap rho that pairs with the implicit reference split.
    //
    // NOTE the coefficient b is the reference's APPROXIMATE latent
    // coefficient LatentConcentration(1, rhos_tilde, xi, ...) =
    // p' xi rhos_tilde, not the exact rho_phi. Keeping it faithful means
    // the source does NOT conserve total rho exactly when b != rho_phi.
    //
    // NOTE the full rate: N[0] deliberately omits M lambda lap phi (the
    // Laplacian is the implicit linear symbol), so rate_phi_full adds it back
    // and the source carries the CONTINUUM d_t phi, not a lagged N[0].
    //
    // NOTE the rate is the explicit one: SLOTH's latent terms use the
    // backward-Euler increment (phi - phi_old)/dt, which the Model interface
    // cannot see, so the model uses the rate it just assembled from the
    // current state. With mobility = 0 the whole source vanishes, so the
    // psi-diffusion gate is unaffected by the approximation.
    //
    // NOTE the two concentration scales, both inherited from SLOTH: the
    // phase-change term above uses the PHYSICAL rho_s (SolidGas's
    // solid_phase_concentration), while b AND the constitutive law's solid
    // branch (rho_eq/rho_of, i.e. ConcUpdate, and hence rho_phi) use the
    // SCALED rhos_tilde -- in SLOTH both Parameter objects share the key
    // "solid_phase_concentration" and the concentration update receives the
    // rhos_tilde one. That is a property of the reference formulation, not an
    // inconsistency introduced here.
    const double rate_phi_full =
        rate_phi + mobility * lambda() * d.laplacian(0).host(i, j, k);
    const double latent_coeff_b = interpolation_prime(phi) * latent_scale;
    const double rho_phi_full = rho_phi(phi, rho, T_cell);
    const double source_coeff = rho_phi_full - latent_coeff_b;

    // The temperature. FROZEN by default: the density is identically zero (the
    // caller supplies its initial profile). With evolve_temperature, this is
    //   c(phi) d_t T = div( k(phi) (grad T + E) ) + S_lat
    // split as the flux hook's div(F/c), the reference split's explicit half
    // -A_T lap T, and the two pointwise remainders of the identity
    //   div(F)/c = div(F/c) + (F.grad c)/c^2:
    //   N_1 = -A_T lap T + (F.grad c)/c^2 + S_lat/c,
    //   F_c = k(phi)(d_c T + E_c).
    // The implicit +A_T lap T lives in linear_symbol; the two cancel term by
    // term below the dealiasing cut.
    if (!thermal) {
      N[1].get().host(i, j, k) = 0.0;
      // The frozen concentration density: exactly the M-a..M-c expression,
      // with no new term evaluated (the flag's guards keep this branch
      // arithmetic-identical to the committed model).
      N[2].get().host(i, j, k) =
          -d_ref * d.laplacian(2).host(i, j, k) +
          source_coeff * rate_phi_full;
      // 2026-11-19 hostile-fixture finding: the frozen branch checked only
      // the incoming state, so a diverging run could commit a non-finite
      // DENSITY (hence a NaN state) for one full step before the next call's
      // state check fired -- the Host probe wrote max|rho| = NaN at step 4
      // and refused at step 5, while the CUDA companion (which checks its
      // computed result) refused during step 4. Refuse here, before the
      // write, exactly as the thermal branch below already does.
      if (!std::isfinite(rate_phi) || !std::isfinite(rho_phi_full) ||
          !std::isfinite(N[2].get().host(i, j, k))) {
        throw std::runtime_error(
            "a computed frozen right-hand side is not finite (rate, rho_phi "
            "or density)");
      }
    } else {
      const double cp = heat_capacity(phi);
      const double kcond = conductivity(phi);
      // The PROPERTY interpolations clamp (D-1's scope: grad k and grad c are
      // property derivations), the latent source keeps the unclamped p'.
      const double pp_clamped =
          (phi > 0.0 && phi < 1.0) ? interpolation_prime(phi) : 0.0;
      const double lap_T = d.laplacian(1).host(i, j, k);
      // The latent source: evaporation (d_t phi < 0, phi = 1 = solid) cools,
      // condensation warms -- the physical sign of design section 2.3. The
      // p' weight is the port's addition (the reference's T-term coefficient
      // lacks it; a recorded magnitude simplification, section 2.3).
      const double latent =
          p_.evap_enthalpy * latent_scale *
          interpolation_prime(phi) * rate_phi_full;
      double f_dot_grad_c = 0.0;
      double gradk_dot_dT = 0.0;
      for (int c = 0; c < dim; ++c) {
        // E = (0, -imposed_gradient, 0): the held mean gradient along y.
        const double e_c = (c == 1) ? -p_.imposed_gradient : 0.0;
        const double a_c = d.d(1, c).host(i, j, k) + e_c;
        const double f_c = kcond * a_c;
        const double gphi = d.d(0, c).host(i, j, k);
        f_dot_grad_c += f_c * pp_clamped * (p_.cp_s - p_.cp_g) * gphi;
        gradk_dot_dT +=
            pp_clamped * (p_.kappa_s - p_.kappa_g) * p_.xi * a_c * gphi;
      }
      const double density_T =
          -a_t * lap_T + f_dot_grad_c / (cp * cp) + latent / cp;
      // The full continuum d_t T for the concentration's thermal source: the
      // volume term assembled POINTWISE from the derivative view,
      //   rate_T_full = [k lap T + grad k.(grad T + E) + S_lat]/c.
      // It is an INDEPENDENT assembly of what the framework computes
      // spectrally (div of the flux, minus the reference split), so the two
      // differ by a spatial discretisation error on top of the structural
      // temporal lag every Model-interface rate carries (the D-2 class).
      const double rate_T_full =
          (kcond * lap_T + gradk_dot_dT + latent) / cp;

      // The transformed concentration equation now carries the thermal term
      // too: differentiating rho = rho_eq + T chi (psi - psi_eq) at fixed phi
      // adds rho_T d_t T, and the reference's potential equation carries
      // theta_ref d_t T (ThetaPsi.hpp), so the source is
      // (rho_T - theta_ref) d_t T. The two do not cancel: theta_ref is the
      // reference's APPROXIMATE coefficient and rho_T the exact derivative.
      const double thermal_source =
          (rho_T(phi, rho, T_cell) - theta_ref(phi, psi, T_cell)) *
          rate_T_full;
      const double density_rho = -d_ref * d.laplacian(2).host(i, j, k) +
                                 source_coeff * rate_phi_full +
                                 thermal_source;
      // Finite parameters can still overflow or divide badly (a subnormal
      // capacity makes k/c and S_lat/c infinite). A non-finite COMPUTED
      // thermal quantity must refuse the cell, and the refusal goes through
      // the collective guard like every other pointwise refusal -- a NaN that
      // reaches the FFT would poison the whole state silently.
      if (!std::isfinite(cp) || !std::isfinite(kcond) ||
          !std::isfinite(latent) || !std::isfinite(rate_T_full) ||
          !std::isfinite(density_T) || !std::isfinite(thermal_source) ||
          !std::isfinite(density_rho)) {
        throw std::runtime_error(
            "a computed thermal quantity is not finite (capacity, "
            "conductivity, latent source, rate or density)");
      }
      N[1].get().host(i, j, k) = density_T;
      N[2].get().host(i, j, k) = density_rho;
    }
  });
}

void PoreMigration::flux_density(const ConstFields& u,
                                 const FieldDerivatives& d, Fields& J) const {
  require_fields(u, "flux_density");
  if (p_.evolve_potential) {
    potential_flux(u, d, J);
    return;
  }
  const int dim = d.dim;
  if (dim < 1 || dim > 3) {
    throw std::invalid_argument(
        "PoreMigration::flux_density: the derivative view must carry 1 to 3 "
        "axes");
  }
  if (J.size() !=
      static_cast<std::size_t>(n_fields()) * static_cast<std::size_t>(dim)) {
    throw std::invalid_argument(
        "PoreMigration::flux_density: expected " +
        std::to_string(n_fields() * dim) + " flux slabs, got " +
        std::to_string(J.size()));
  }

  // The concentration's slabs only, at index 2 * dim + c: the layout is the
  // FULL n_fields * dim set (Model::flux_density), so the index arithmetic
  // uses the global field index, not a counter over the opting fields.
  const int nx = J[static_cast<std::size_t>(2 * dim)].get().extent(0);
  const int ny = J[static_cast<std::size_t>(2 * dim)].get().extent(1);
  const int nz = J[static_cast<std::size_t>(2 * dim)].get().extent(2);

  const Field<double>* grad_phi[3] = {nullptr, nullptr, nullptr};
  const Field<double>* grad_T[3] = {nullptr, nullptr, nullptr};
  const Field<double>* grad_rho[3] = {nullptr, nullptr, nullptr};
  for (int c = 0; c < dim; ++c) {
    grad_phi[c] = &d.d(0, c);
    grad_T[c] = &d.d(1, c);
    grad_rho[c] = &d.d(2, c);
  }

  // J_c = M_psi grad psi, with the chain rule
  //   grad psi = dpsi_drho grad rho + dpsi_dphi grad phi + dpsi_dT grad Theta,
  // where grad Theta is grad T in the free mode and grad T + E in the affine
  // mode (E = (0, -imposed_gradient, 0)). All three partials matter; the
  // kernel-vs-callable gate drops each term in turn and requires the flux to
  // move by at least one percent.
  const bool affine = affine_mode();
  // The affine preconditions once, collectively, before the cell loops (the
  // global-dimension rule included: this is one of the two hooks that see it,
  // through FieldDerivatives::dim).
  require_affine_kernel(ny, nz, dim, "the flux density");
  guarded_cells(nx, ny, nz, "the concentration flux", guard_comm(),
                [&](Index3D ijk) {
    const int i = ijk.i;
    const int j = ijk.j;
    const int k = ijk.k;
    const double phi = u[0].get().host(i, j, k);
    const double T_periodic = u[1].get().host(i, j, k);
    const double rho = u[2].get().host(i, j, k);
    if (!std::isfinite(phi) || !std::isfinite(T_periodic) ||
        !std::isfinite(rho)) {
      throw std::runtime_error("a state value is not finite");
    }
    const double T_cell =
        affine ? affine_temperature(T_periodic, j) : T_periodic;
    if (!std::isfinite(T_cell) || !(T_periodic > 0.0) || !(T_cell > 0.0)) {
      throw std::runtime_error(
          affine ? "the temperature must be positive (both T_periodic and "
                   "Theta)"
                 : "the temperature must be positive");
    }
    const double mobility = potential_mobility(phi, T_cell);
    const double d_rho = dpsi_drho(phi, T_cell);
    const double d_phi = dpsi_dphi(phi, rho, T_cell);
    const double d_T = dpsi_dT(phi, rho, T_cell);
    for (int c = 0; c < dim; ++c) {
      // grad Theta = grad T + E. The affine branch is kept OUT of the free
      // path so the E = 0 flux stays byte-identical (a `+ 0.0` would flip a
      // -0.0 gradient's sign).
      double grad_theta = grad_T[c]->host(i, j, k);
      if (affine && c == 1) {
        grad_theta -= p_.imposed_gradient;
      }
      J[static_cast<std::size_t>(2 * dim + c)].get().host(i, j, k) =
          mobility * (d_rho * grad_rho[c]->host(i, j, k) +
                      d_phi * grad_phi[c]->host(i, j, k) +
                      d_T * grad_theta);
    }
  });

  // The temperature's flux, only when it evolves (a frozen temperature has no
  // flux slab to write):
  //   J_{1,c} = a(phi) (d_c T + E_c),   a(phi) = k(phi)/c(phi),
  // with E = (0, -imposed_gradient, 0) the held mean gradient. The divergence
  // of this flux is the div(F/c) half of the conduction; the (F.grad c)/c^2
  // half and the latent source stay in the density (F_c = k(d_c T + E_c)
  // there, so F/c IS this flux).
  if (p_.evolve_temperature) {
    guarded_cells(nx, ny, nz, "the temperature flux", guard_comm(),
                  [&](Index3D ijk) {
      const int i = ijk.i;
      const int j = ijk.j;
      const int k = ijk.k;
      // The affine preconditions were validated collectively before the loop
      // above (require_affine_kernel); this loop reads only k(phi) and
      // c(phi), which do not depend on T, so no geometry is needed here.
      const double phi = u[0].get().host(i, j, k);
      const double T = u[1].get().host(i, j, k);
      const double rho = u[2].get().host(i, j, k);
      if (!std::isfinite(phi) || !std::isfinite(T) || !std::isfinite(rho)) {
        throw std::runtime_error("a state value is not finite");
      }
      if (!(T > 0.0)) {
        throw std::runtime_error("the temperature must be positive");
      }
      const double kcond = conductivity(phi);
      const double cp = heat_capacity(phi);
      for (int c = 0; c < dim; ++c) {
        const double e_c = (c == 1) ? -p_.imposed_gradient : 0.0;
        const double j_t = kcond * (grad_T[c]->host(i, j, k) + e_c) / cp;
        // A finite parameter set can still overflow here (a subnormal capacity
        // makes k/c infinite); a non-finite flux would poison the FFT, so the
        // cell refuses through the collective guard.
        if (!std::isfinite(j_t) || !std::isfinite(cp) ||
            !std::isfinite(kcond)) {
          throw std::runtime_error(
              "a computed thermal flux is not finite (k/c or the gradient)");
        }
        J[static_cast<std::size_t>(1 * dim + c)].get().host(i, j, k) = j_t;
      }
    });
  }
}

void PoreMigration::potential_rhs(const ConstFields& u,
                                  const FieldDerivatives& d,
                                  const Fields& N) const {
  // The local z extent is a per-rank quantity: a z-split of a 3D grid into
  // one-plane slabs does NOT reveal itself locally, so this precondition goes
  // through the collective guard (the same rule as require_affine_kernel).
  const std::string refusal = core::collective_failure(
      d.dim == 2 && u[0].get().extent(2) == 1 &&
          N.size() == static_cast<std::size_t>(n_fields()),
      "potential-primary pore migration requires 2D and one density slab per "
      "field",
      guard_comm());
  if (!refusal.empty()) {
    throw std::runtime_error(refusal);
  }
  guarded_cells(N[0].get().extent(0), N[0].get().extent(1), 1,
                "the potential-primary density", guard_comm(),
                [&](Index3D ijk) {
    const int i = ijk.i;
    const int j = ijk.j;
    const int k = ijk.k;
    const double phi = u[0].get().host(i, j, k);
    // The constructor refuses evolve_temperature and the affine mode in this
    // formulation, so field 1 IS the physical temperature here.
    const double T = u[1].get().host(i, j, k);
    const double psi = u[2].get().host(i, j, k);
    if (!std::isfinite(phi) || !std::isfinite(T) || !std::isfinite(psi) ||
        !(T > 0.0)) {
      throw std::runtime_error(
          "a potential-primary state value is not finite, or the temperature "
          "is not positive");
    }
    // C = T chi = (rho_vap_eq / R) [1 - p (1 - 1/k)], p the CLAMPED
    // constitutional fraction, so both partials below are exact and carry the
    // clamp exactly as rho_eq_phi does.
    const double capacity = T * susceptibility(phi, T);
    if (!(capacity > 0.0) || !std::isfinite(capacity)) {
      throw std::runtime_error(
          "the potential-primary capacity C = T chi is not positive");
    }
    const double mobility = potential_mobility(phi, T);
    // The Allen-Cahn rate, term for term the density port's: the SAME lagged
    // continuum rate, M lambda lap phi included. The two formulations differ
    // in which equation they solve, not in the phase kinetics they feed.
    const double rate_phi =
        -p_.mobility * double_well_prime(phi) +
        p_.mobility * interpolation_prime(phi) * p_.rhos * T *
            (psi - psi_eq(T));
    const double phi_rate =
        rate_phi + p_.mobility * lambda() * d.laplacian(0).host(i, j, k);
    const double latent =
        interpolation_prime(phi) * p_.xi * p_.rhos_tilde;
    const double p_prime =
        (phi > 0.0 && phi < 1.0) ? interpolation_prime(phi) : 0.0;
    const double d_capacity_dphi =
        rho_vap_eq(T) / p_.gas_constant *
        (1.0 / p_.curvature_ratio - 1.0) * p_prime;
    const double d_capacity_dT =
        capacity * drho_vap_eq_dT(T) / rho_vap_eq(T);
    // div(M grad psi) / C = div((M/C) grad psi) + M (grad C . grad psi) / C^2,
    // the same identity the thermal density correction uses: the flux hook
    // carries the divergence half, this density the pointwise half.
    double correction = 0.0;
    for (int axis = 0; axis < d.dim; ++axis) {
      const double grad_capacity =
          d_capacity_dphi * d.d(0, axis).host(i, j, k) +
          d_capacity_dT * d.d(1, axis).host(i, j, k);
      correction += mobility / (capacity * capacity) * grad_capacity *
          d.d(2, axis).host(i, j, k);
    }
    // -D_ref lap psi cancels the implicit reference half exactly, as in the
    // density path: the split is a numerical device, not a physical term.
    const double density_psi =
        -reference_diffusivity_rho() * d.laplacian(2).host(i, j, k) +
        correction - latent / capacity * phi_rate;
    if (!std::isfinite(rate_phi) || !std::isfinite(phi_rate) ||
        !std::isfinite(density_psi)) {
      throw std::runtime_error(
          "a computed potential-primary quantity is not finite (phase rate or "
          "potential density)");
    }
    N[0].get().host(i, j, k) = rate_phi;
    N[1].get().host(i, j, k) = 0.0;
    N[2].get().host(i, j, k) = density_psi;
  });
}

void PoreMigration::potential_flux(const ConstFields& u,
                                   const FieldDerivatives& d,
                                   Fields& J) const {
  const std::string refusal = core::collective_failure(
      d.dim == 2 && u[0].get().extent(2) == 1 &&
          J.size() == static_cast<std::size_t>(n_fields()) * d.dim,
      "potential-primary pore migration requires 2D and one flux slab per "
      "field and axis",
      guard_comm());
  if (!refusal.empty()) {
    throw std::runtime_error(refusal);
  }
  guarded_cells(u[0].get().extent(0), u[0].get().extent(1), 1,
                "the potential-primary flux", guard_comm(),
                [&](Index3D ijk) {
    const int i = ijk.i;
    const int j = ijk.j;
    const int k = ijk.k;
    const double phi = u[0].get().host(i, j, k);
    const double T = u[1].get().host(i, j, k);
    const double psi = u[2].get().host(i, j, k);
    if (!std::isfinite(phi) || !std::isfinite(T) || !std::isfinite(psi) ||
        !(T > 0.0)) {
      throw std::runtime_error(
          "a potential-primary state value is not finite, or the temperature "
          "is not positive");
    }
    const double capacity = T * susceptibility(phi, T);
    // The flux coefficient of the split form: J = (M / C) grad psi.
    const double diffusivity = potential_mobility(phi, T) / capacity;
    if (!(capacity > 0.0) || !std::isfinite(capacity) ||
        !std::isfinite(diffusivity)) {
      throw std::runtime_error(
          "the potential-primary transport coefficient M / C is not finite "
          "with a positive capacity");
    }
    // The psi slabs live at 2 * dim + axis: the layout is the FULL
    // n_fields * dim set (Model::flux_density), and field 2 keeps the slot the
    // conserved field has, even though this formulation does not conserve it.
    for (int axis = 0; axis < d.dim; ++axis) {
      const double flux = diffusivity * d.d(2, axis).host(i, j, k);
      if (!std::isfinite(flux)) {
        throw std::runtime_error("the potential-primary flux is not finite");
      }
      J[static_cast<std::size_t>(2 * d.dim + axis)].get().host(i, j, k) = flux;
    }
  });
}

bool PoreMigration::derived_field(const std::string& name, const ConstFields& u,
                                  Field<double>& out) const {
  const bool affine = affine_mode();
  const bool want_psi = name == "psi";
  const bool want_mu = name == "mu";
  const bool want_T = name == "T";
  // "Theta" is the AFFINE mode's physical temperature; in the free mode the
  // field itself IS the physical temperature, so the name is not answered
  // (asking for a second spelling of T would be a trap, not a convenience).
  const bool want_theta = name == "Theta" && affine;
  const bool want_rho_eq = name == "rho_eq";
  const bool want_chi = name == "chi";
  const bool want_mobility = name == "M_psi";
  const bool want_rho = name == "rho";
  if (!want_psi && !want_mu && !want_T && !want_theta && !want_rho_eq &&
      !want_chi && !want_mobility && !want_rho) {
    return false;
  }
  require_fields(u, "derived_field");
  // Every temperature-dependent array below is evaluated on the SAME
  // temperature the kernels use: Theta in the affine mode. The physical
  // temperature cannot be formed without the caller's layout, and a frame of
  // plausible-looking arrays at the wrong temperature is exactly what this
  // hook exists to prevent.
  const bool thermodynamic = want_psi || want_mu || want_theta || want_rho_eq ||
                             want_chi || want_mobility;
  const int nx = out.extent(0);
  const int ny = out.extent(1);
  const int nz = out.extent(2);
  if (affine) {
    // The same collective preconditions the kernels enforce (missing layout,
    // a layout whose ny disagrees with this rank's extent, a local 3D slab).
    // derived_field has no FieldDerivatives, so the GLOBAL dimension is not
    // visible at this hook: `dim = 2` is passed and the kernels, which do see
    // it, carry that rule.
    require_affine_kernel(ny, nz, 2, "derived_field");
  }
  auto compute = [&](Index3D ijk) {
    const int i = ijk.i;
    const int j = ijk.j;
    const int k = ijk.k;
    const double phi = u[0].get().host(i, j, k);
    const double T_periodic = u[1].get().host(i, j, k);
    const double T_cell =
        affine ? affine_temperature(T_periodic, j) : T_periodic;
    // Potential-primary mode reads field 2 as psi with no inversion behind it,
    // so a non-finite state must refuse here instead of landing in a frame.
    if (p_.evolve_potential) {
      const double psi = u[2].get().host(i, j, k);
      if (!std::isfinite(phi) || !std::isfinite(T_cell) ||
          !(T_cell > 0.0) || !std::isfinite(psi)) {
        throw std::runtime_error(
            "a potential-primary state value is not finite, or the temperature "
            "is not positive");
      }
    }
    // The affine arrays are evaluated at a PHYSICAL temperature; a
    // non-positive one (or a non-finite value) would return a plausible but
    // meaningless number, so it refuses through the same collective guard as
    // the kernels' cell refusals. The free path is unchanged: it does not
    // validate here, exactly as before.
    if (affine && thermodynamic &&
        (!std::isfinite(T_periodic) || !(T_periodic > 0.0) ||
         !std::isfinite(T_cell) || !(T_cell > 0.0))) {
      throw std::runtime_error(
          "the temperature must be positive (both T_periodic and Theta)");
    }
    double value = 0.0;
    // Field 2 is psi in potential-primary mode and rho in the density mode;
    // both spellings are answered in both modes, so a ParaView series carries
    // the same eight arrays whichever field the run evolved.
    const double field_2 = u[2].get().host(i, j, k);
    if (want_rho) {
      value = p_.evolve_potential ? rho_of(phi, field_2, T_cell) : field_2;
    } else if (want_T) {
      value = T_periodic;
    } else if (want_theta) {
      value = T_cell;
    } else if (want_rho_eq) {
      value = rho_eq(phi, T_cell);
    } else if (want_chi) {
      value = susceptibility(phi, T_cell);
    } else if (want_mobility) {
      value = potential_mobility(phi, T_cell);
    } else {
      const double psi = p_.evolve_potential
                             ? field_2
                             : psi_of(phi, field_2, T_cell);
      value = want_psi ? psi : T_cell * psi;
    }
    if (p_.evolve_potential && !std::isfinite(value)) {
      throw std::runtime_error(
          "a derived potential-primary field is not finite");
    }
    out.host(i, j, k) = value;
  };
  if (affine || p_.evolve_potential) {
    // COLLECTIVE in the affine and potential-primary modes: the per-cell
    // refusals must be reduced, or one rank unwinds while its peers enter the
    // next collective. The free density path keeps the plain loop (no
    // collective, the pre-affine behaviour byte for byte).
    guarded_cells(nx, ny, nz, "the derived field", guard_comm(), compute);
  } else {
    Runtime::for_each_3d(nx, ny, nz, compute);
  }
  return true;
}

std::string PoreMigration::name() const {
  return p_.evolve_potential ? "pore_migration_potential" : "pore_migration";
}

std::string PoreMigration::physics_definition() const {
  const bool affine = p_.imposed_gradient != 0.0;
  if (affine && !geometry_set_) {
    throw std::logic_error("PoreMigration physics identity: affine geometry is required");
  }
  const double d_rho = reference_diffusivity_rho();
  const double d_T = reference_diffusivity_T();
  if (!std::isfinite(d_rho) || !std::isfinite(d_T)) {
    throw std::invalid_argument("PoreMigration physics identity: non-finite resolved split");
  }
  nlohmann::json spec = {
      {"name", name()}, {"formulation", "pore_rho_full_chain_rule_continuum_rates_v1"},
      {"fields", {"phi", affine ? "T_periodic" : "T", "rho"}},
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
          {"reference_diffusivity_rho", d_rho}, {"reference_diffusivity_T", d_T}}}};
  if (affine) {
    // Rank-local offsets/extents describe the partition, not the physical map.
    spec["affine_geometry"] = {{"origin_y", geometry_.origin_y},
        {"dy", geometry_.dy}, {"ly", geometry_.ly}};
  }
  // temp_ref/grad_temp only build initial profiles; checkpoint fields replace them.
  return canonical_physics_definition(spec.dump());
}

}  // namespace alouette
