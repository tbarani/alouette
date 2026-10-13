// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file ThermalPhaseField.cxx
 * \brief Coupled thermal / phase-field model with a phase-dependent
 *        conductivity.
 * \author Tommaso Barani
 *
 * See the header for the equations, why the enthalpy is the evolved variable,
 * why the derivatives are needed, and what the model does not claim. This file
 * is the implementation.
 *
 * The one thing worth repeating here, because it is the mistake that produces a
 * model which runs, conserves and has the WRONG interface kinetics: the order
 * parameter relaxes at fixed TEMPERATURE, so the driving force is df/dphi at
 * fixed T. Differentiating the free energy as a function of the EVOLVED fields
 * (phi, H) gives df/dphi at fixed enthalpy instead, and the difference is
 * exactly -S_L df/dT. With S_L = L/c_p that is O(L^2/c_p) and not small. See
 * `dfdphi` and `explicit_rhs`.
 */
#include "alouette/models/ThermalPhaseField.h"

#include "alouette/core/Runtime.h"

#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>

namespace alouette {

ThermalPhaseField::ThermalPhaseField(ThermalPhaseFieldParams params)
    : p_(params) {
  if (p_.alpha_alpha < 0.0 || p_.alpha_beta < 0.0) {
    throw std::invalid_argument(
        "ThermalPhaseField: thermal diffusivities must not be negative");
  }
  if (p_.kappa < 0.0) {
    throw std::invalid_argument("ThermalPhaseField: kappa must not be negative");
  }
  if (p_.L_phi < 0.0) {
    throw std::invalid_argument(
        "ThermalPhaseField: L_phi must not be negative");
  }
  if (p_.cp <= 0.0) {
    throw std::invalid_argument("ThermalPhaseField: c_p must be positive");
  }
  if (p_.melting <= 0.0) {
    throw std::invalid_argument("ThermalPhaseField: T_m must be positive");
  }
}

int ThermalPhaseField::n_nonconserved() const { return 1; }
int ThermalPhaseField::n_conserved() const { return 1; }
bool ThermalPhaseField::needs_gradients() const { return true; }

double ThermalPhaseField::interpolation(double phi) {
  return phi * phi * (3.0 - 2.0 * phi);
}

double ThermalPhaseField::interpolation_prime(double phi) {
  return 6.0 * phi * (1.0 - phi);
}

double ThermalPhaseField::conductivity(double phi) const {
  const double h = interpolation(phi);
  return h * p_.alpha_alpha + (1.0 - h) * p_.alpha_beta;
}

double ThermalPhaseField::interpolation_double_prime(double phi) {
  return 6.0 - 12.0 * phi;
}

double ThermalPhaseField::temperature(double H, double phi) const {
  return (H + p_.latent * interpolation(phi)) / p_.cp;
}

double ThermalPhaseField::enthalpy(double phi, double T) const {
  return p_.cp * T - p_.latent * interpolation(phi);
}

double ThermalPhaseField::free_energy(double phi, double T) const {
  const double d = T - p_.melting;
  const double g = phi * phi * (1.0 - phi) * (1.0 - phi);
  return p_.W * g + p_.latent / p_.melting * d * interpolation(phi) -
         p_.cp / (2.0 * p_.melting) * d * d;
}

double ThermalPhaseField::internal_energy(double phi, double T) const {
  // e = f - T df/dT, which for this f is exactly:
  const double g = phi * phi * (1.0 - phi) * (1.0 - phi);
  return p_.W * g - p_.latent * interpolation(phi) +
         p_.cp / (2.0 * p_.melting) *
             (T * T - p_.melting * p_.melting);
}

double ThermalPhaseField::dfdphi(double phi, double T) const {
  // f = W g(phi) + S_L (T - T_m)/T_m h(phi)
  // g'(phi) = 2 phi (1 - phi) (1 - 2 phi)
  const double gp = 2.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi);
  const double hp = interpolation_prime(phi);
  return p_.W * gp + p_.latent * (T - p_.melting) / p_.melting * hp;
}

double ThermalPhaseField::reference_diffusivity() const {
  // Zhu/Chen/Shen/Tikare's choice, A = (max + min)/2, scaled by 1/c_p because
  // the operator acts on H while the physics is in T = H/c_p (plus the latent
  // part). The diffusion amplification for a mode is
  //     rho = (1 - dt k^2 (alpha/c_p - A)) / (1 + dt k^2 A)
  // and |rho| <= 1 for every dt exactly when A >= alpha_max/(2 c_p); the
  // midpoint satisfies that with the largest margin, since it minimises the
  // largest |alpha/c_p - A|. So the reference split is UNCONDITIONALLY STABLE
  // for the diffusion part, and is not the dt bottleneck.
  return 0.5 * (p_.alpha_alpha + p_.alpha_beta) / p_.cp;
}

void ThermalPhaseField::linear_symbol(int field, const SpectralGrid2D& grid,
                                      Field<std::complex<double>>& L) const {
  const double A = reference_diffusivity();
  const double l_phi = -p_.L_phi * p_.kappa;
  Runtime::for_each_3d(L.extent(0), L.extent(1), L.extent(2),
                       [&](Index3D ijk) {
                         const double k2 = grid.ksq(ijk.i, ijk.j, ijk.k);
                         double s = 0.0;
                         switch (field) {
                           case 0: s = l_phi * k2; break;  // L_phi kappa lap phi
                           case 1: s = -A * k2; break;     // reference diffusion
                           default: s = 0.0; break;
                         }
                         L.host(ijk.i, ijk.j, ijk.k) =
                             std::complex<double>(s, 0.0);
                       });
}

void ThermalPhaseField::nonlinear_symbol(int field, const SpectralGrid2D&,
                                         Field<std::complex<double>>& P) const {
  // Both fields carry their whole explicit term as a pointwise density. That is
  // the point of the extension: the variable-coefficient operator has become
  // local, so no symbol is applied to it.
  (void)field;
  Runtime::for_each_3d(P.extent(0), P.extent(1), P.extent(2),
                       [&](Index3D ijk) {
                         P.host(ijk.i, ijk.j, ijk.k) =
                             std::complex<double>(1.0, 0.0);
                       });
}

double ThermalPhaseField::stabilization(int field) const {
  // The enthalpy needs none: its stiff part is already implicit in
  // linear_symbol. The order parameter gets whatever the caller asked for.
  return field == 0 ? p_.stabilization : 0.0;
}

void ThermalPhaseField::bulk_density(const ConstFields& u,
                                     Field<double>& out) const {
  const int nx = out.extent(0);
  const int ny = out.extent(1);
  const int nz = out.extent(2);
  Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
    const double phi = u[0].get().host(ijk.i, ijk.j, ijk.k);
    out.host(ijk.i, ijk.j, ijk.k) = p_.W * phi * phi * (1.0 - phi) * (1.0 - phi);
  });
}

double ThermalPhaseField::gradient_coeff(int field) const {
  return field == 0 ? p_.kappa : 0.0;
}

bool ThermalPhaseField::conserves_mass(int field) const { return field == 1; }

void ThermalPhaseField::explicit_rhs(const ConstFields& u,
                                     const Fields& N) const {
  (void)u;
  (void)N;
  throw std::logic_error(
      "ThermalPhaseField: the framework called the derivative-free "
      "explicit_rhs, but needs_gradients() is true");
}

void ThermalPhaseField::explicit_rhs(const ConstFields& u,
                                     const FieldDerivatives& d,
                                     const Fields& N) const {
  const int nx = N[0].get().extent(0);
  const int ny = N[0].get().extent(1);
  const int nz = N[0].get().extent(2);
  const double A = reference_diffusivity();
  const double SL = p_.latent;
  const double cp = p_.cp;
  const double dalpha = p_.alpha_alpha - p_.alpha_beta;

  Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
    const int i = ijk.i;
    const int j = ijk.j;
    const int k = ijk.k;
    const double phi = u[0].get().host(i, j, k);
    const double H = u[1].get().host(i, j, k);
    const double T = temperature(H, phi);

    // ---- the order parameter: df/dphi at FIXED T -------------------------
    N[0].get().host(i, j, k) = -p_.L_phi * dfdphi(phi, T);

    // ---- the enthalpy: div( alpha(phi) grad T ) --------------------------
    // The implicit part supplied by linear_symbol is A * lap H -- a diagonal
    // symbol can only act on the field's OWN transform, and the field is H, not
    // T. So this density is the ENTIRE remainder:
    //
    //     n_H = div( alpha grad T ) - A lap H
    //
    // Subtracting A lap T instead would look right and be wrong whenever
    // S_L != 0, because lap T is not a multiple of lap H: T = (H + S_L h)/c_p
    // carries h''|grad phi|^2 + h' lap phi. With S_L = 0 the two coincide,
    // which is exactly why a latent-heat-free test would not catch it.
    const double alpha = conductivity(phi);
    const double dap = dalpha * interpolation_prime(phi);

    // T = (H + S_L h(phi)) / c_p, so BOTH derivatives follow by the chain rule
    // from the fields' own. Note the h''|grad phi|^2 term: with the latent part
    // proportional to h(phi) rather than phi, lap T is no longer a constant
    // multiple of lap H plus a multiple of lap phi. It is still pointwise,
    // which is all the extension requires.
    const double hp = interpolation_prime(phi);
    const double hpp = interpolation_double_prime(phi);
    const double lapH = d.laplacian(1).host(i, j, k);
    const double lapPhi = d.laplacian(0).host(i, j, k);
    double gphi_sq = 0.0;
    for (int c = 0; c < d.dim; ++c) {
      const double gphi = d.d(0, c).host(i, j, k);
      gphi_sq += gphi * gphi;
    }
    const double lapT =
        (lapH + SL * (hpp * gphi_sq + hp * lapPhi)) / cp;

    // grad alpha . grad T, with grad alpha = alpha'(phi) grad phi and
    // grad T = (grad H + S_L h'(phi) grad phi) / c_p.
    double dot = 0.0;
    for (int c = 0; c < d.dim; ++c) {
      const double gphi = d.d(0, c).host(i, j, k);
      const double gT = (d.d(1, c).host(i, j, k) + SL * hp * gphi) / cp;
      dot += (dap * gphi) * gT;
    }

    N[1].get().host(i, j, k) = alpha * lapT + dot - A * lapH;
  });
}

bool ThermalPhaseField::derived_field(const std::string& name,
                                      const ConstFields& u,
                                      Field<double>& out) const {
  const int nx = out.extent(0);
  const int ny = out.extent(1);
  const int nz = out.extent(2);
  const bool want_T = (name == "T");
  const bool want_alpha = (name == "alpha");
  if (!want_T && !want_alpha) {
    return false;
  }
  Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
    const double phi = u[0].get().host(ijk.i, ijk.j, ijk.k);
    out.host(ijk.i, ijk.j, ijk.k) =
        want_T ? temperature(u[1].get().host(ijk.i, ijk.j, ijk.k), phi)
               : conductivity(phi);
  });
  return true;
}

std::string ThermalPhaseField::name() const { return "thermal_phase_field"; }

}  // namespace alouette
