// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PoreMigrationDynamics.cxx
 * \brief Pore migration in UO2: spectral symbols, explicit RHS, fluxes and
 *        derived fields.
 * \author Tommaso Barani
 */
#include "alouette/models/PoreMigration.h"
#include "PoreConstitutive.h"
#include "PoreMigrationInternal.h"

#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"

#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>

namespace alouette {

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
  const detail::PoreConstitutive law{p_};

  // The affine preconditions, coordinated before the loop:
  // a 3D GLOBAL grid is refused even when this rank holds a single plane,
  // a local nz > 1 the same way, a missing layout and a layout whose extent
  // disagrees with this rank's field likewise.
  require_affine_kernel(ny, nz, dim, "the explicit right-hand side");

  detail::guarded_cells(nx, ny, nz, "the explicit right-hand side",
                        guard_comm(), [&](Index3D ijk) {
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
    const detail::ThermalPoint tp =
        detail::evaluate_thermal_point(p_, T_cell);
    const detail::CellThermo thermo =
        detail::evaluate_cell_thermo(p_, tp, phi, rho);

    const double rate_phi =
        -mobility * law.double_well_prime(phi) +
        mobility * law.interpolation_prime(phi) * rhos * T_cell *
            (thermo.psi - tp.psi_eq);
    N[0].get().host(i, j, k) = rate_phi;

    const double rate_phi_full =
        rate_phi + mobility * law.lambda() * d.laplacian(0).host(i, j, k);
    const double latent_coeff_b =
        law.interpolation_prime(phi) * latent_scale;
    const double rho_phi_full = thermo.rho_phi;
    const double source_coeff = rho_phi_full - latent_coeff_b;

    if (!thermal) {
      N[1].get().host(i, j, k) = 0.0;
      const double density_rho =
          -d_ref * d.laplacian(2).host(i, j, k) +
          source_coeff * rate_phi_full;
      if (!std::isfinite(rate_phi) || !std::isfinite(rho_phi_full) ||
          !std::isfinite(density_rho)) {
        throw std::runtime_error(
            "a computed frozen right-hand side is not finite (rate, rho_phi "
            "or density)");
      }
      N[2].get().host(i, j, k) = density_rho;
    } else {
      const double cp = law.heat_capacity_from_p(thermo.p);
      const double kcond = law.conductivity_from_p(thermo.p);
      const double pp_clamped = thermo.pp;
      const double lap_T = d.laplacian(1).host(i, j, k);
      const double latent =
          p_.evap_enthalpy * latent_scale *
          law.interpolation_prime(phi) * rate_phi_full;
      double f_dot_grad_c = 0.0;
      double gradk_dot_dT = 0.0;
      for (int c = 0; c < dim; ++c) {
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
      const double rate_T_full =
          (kcond * lap_T + gradk_dot_dT + latent) / cp;
      const double thermal_source =
          (thermo.rho_T - thermo.theta_ref) * rate_T_full;
      const double density_rho = -d_ref * d.laplacian(2).host(i, j, k) +
                                 source_coeff * rate_phi_full +
                                 thermal_source;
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

  const bool affine = affine_mode();
  require_affine_kernel(ny, nz, dim, "the flux density");
  detail::guarded_cells(nx, ny, nz, "the concentration flux", guard_comm(),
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
    const detail::ThermalPoint tp =
        detail::evaluate_thermal_point(p_, T_cell);
    const detail::CellThermo thermo =
        detail::evaluate_cell_thermo(p_, tp, phi, rho);
    const double mobility = thermo.potential_mobility;
    const double d_rho = thermo.dpsi_drho;
    const double d_phi = thermo.dpsi_dphi;
    const double d_T = thermo.dpsi_dT;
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

  if (p_.evolve_temperature) {
    const detail::PoreConstitutive law{p_};
    detail::guarded_cells(nx, ny, nz, "the temperature flux", guard_comm(),
                          [&](Index3D ijk) {
      const int i = ijk.i;
      const int j = ijk.j;
      const int k = ijk.k;
      const double phi = u[0].get().host(i, j, k);
      const double T = u[1].get().host(i, j, k);
      const double rho = u[2].get().host(i, j, k);
      if (!std::isfinite(phi) || !std::isfinite(T) || !std::isfinite(rho)) {
        throw std::runtime_error("a state value is not finite");
      }
      if (!(T > 0.0)) {
        throw std::runtime_error("the temperature must be positive");
      }
      const double p_clamped = law.interpolation_clamped(phi);
      const double kcond = law.conductivity_from_p(p_clamped);
      const double cp = law.heat_capacity_from_p(p_clamped);
      for (int c = 0; c < dim; ++c) {
        const double e_c = (c == 1) ? -p_.imposed_gradient : 0.0;
        const double j_t = kcond * (grad_T[c]->host(i, j, k) + e_c) / cp;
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
  const std::string refusal = core::collective_failure(
      d.dim == 2 && u[0].get().extent(2) == 1 &&
          N.size() == static_cast<std::size_t>(n_fields()),
      "potential-primary pore migration requires 2D and one density slab per "
      "field",
      guard_comm());
  if (!refusal.empty()) {
    throw std::runtime_error(refusal);
  }
  const detail::PoreConstitutive law{p_};
  const double d_ref = law.reference_diffusivity_rho();
  detail::guarded_cells(N[0].get().extent(0), N[0].get().extent(1), 1,
                        "the potential-primary density", guard_comm(),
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
    const detail::ThermalPoint tp = detail::evaluate_thermal_point(p_, T);
    const detail::CellThermo thermo =
        detail::evaluate_cell_thermo_potential(p_, tp, phi, psi);
    const double capacity = T * thermo.chi;
    if (!(capacity > 0.0) || !std::isfinite(capacity)) {
      throw std::runtime_error(
          "the potential-primary capacity C = T chi is not positive");
    }
    const double mobility = thermo.potential_mobility;
    const double rate_phi =
        -p_.mobility * law.double_well_prime(phi) +
        p_.mobility * law.interpolation_prime(phi) * p_.rhos * T *
            (psi - tp.psi_eq);
    const double phi_rate =
        rate_phi + p_.mobility * law.lambda() * d.laplacian(0).host(i, j, k);
    const double latent =
        law.interpolation_prime(phi) * p_.xi * p_.rhos_tilde;
    const double d_capacity_dphi =
        tp.rho_vap_eq / p_.gas_constant *
        (1.0 / p_.curvature_ratio - 1.0) * thermo.pp;
    const double d_capacity_dT =
        capacity * tp.drho_vap_eq_dT / tp.rho_vap_eq;
    double correction = 0.0;
    for (int axis = 0; axis < d.dim; ++axis) {
      const double grad_capacity =
          d_capacity_dphi * d.d(0, axis).host(i, j, k) +
          d_capacity_dT * d.d(1, axis).host(i, j, k);
      correction += mobility / (capacity * capacity) * grad_capacity *
                    d.d(2, axis).host(i, j, k);
    }
    const double density_psi =
        -d_ref * d.laplacian(2).host(i, j, k) +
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
  detail::guarded_cells(u[0].get().extent(0), u[0].get().extent(1), 1,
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
    const detail::ThermalPoint tp = detail::evaluate_thermal_point(p_, T);
    const detail::CellThermo thermo =
        detail::evaluate_cell_thermo_potential(p_, tp, phi, psi);
    const double capacity = T * thermo.chi;
    const double diffusivity = thermo.potential_mobility / capacity;
    if (!(capacity > 0.0) || !std::isfinite(capacity) ||
        !std::isfinite(diffusivity)) {
      throw std::runtime_error(
          "the potential-primary transport coefficient M / C is not finite "
          "with a positive capacity");
    }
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
  const bool thermodynamic = want_psi || want_mu || want_theta || want_rho_eq ||
                             want_chi || want_mobility;
  const int nx = out.extent(0);
  const int ny = out.extent(1);
  const int nz = out.extent(2);
  if (affine) {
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
    if (p_.evolve_potential) {
      const double psi = u[2].get().host(i, j, k);
      if (!std::isfinite(phi) || !std::isfinite(T_cell) ||
          !(T_cell > 0.0) || !std::isfinite(psi)) {
        throw std::runtime_error(
            "a potential-primary state value is not finite, or the temperature "
            "is not positive");
      }
    }
    if (affine && thermodynamic &&
        (!std::isfinite(T_periodic) || !(T_periodic > 0.0) ||
         !std::isfinite(T_cell) || !(T_cell > 0.0))) {
      throw std::runtime_error(
          "the temperature must be positive (both T_periodic and Theta)");
    }
    double value = 0.0;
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
    detail::guarded_cells(nx, ny, nz, "the derived field", guard_comm(),
                          compute);
  } else {
    Runtime::for_each_3d(nx, ny, nz, compute);
  }
  return true;
}

}  // namespace alouette
