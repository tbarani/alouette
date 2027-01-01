// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file ThermalPhaseField.cxx
 * \brief Coupled thermal / phase-field model with a phase-dependent
 *        conductivity.
 * \author Tommaso Barani
 */
#include "alouette/models/ThermalPhaseField.h"
#include "models/DeviceThermodynamics.h"
#include "models/ModelKernelUtils.h"
#include "core/ExecSpace.h"
#include "core/FieldAccess.h"
#include "alouette/core/Runtime.h"
#include "alouette/models/PhysicsIdentity.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <vector>

namespace alouette {
namespace {

struct ThermalDeviceParams {
  ThermalPhaseFieldParams physics;
  double reference;
  std::array<double, 2> kappa;
  std::array<double, 2> stabilization;
};
static_assert(std::is_trivially_copyable_v<ThermalDeviceParams>);

KOKKOS_INLINE_FUNCTION double thermalH(double phi, ThermalInterpolation kind) {
  if (kind == ThermalInterpolation::Quintic) {
    return phi * phi * phi * (10.0 - 15.0 * phi + 6.0 * phi * phi);
  }
  return phi * phi * (3.0 - 2.0 * phi);
}

KOKKOS_INLINE_FUNCTION double thermalHp(double phi, ThermalInterpolation kind) {
  if (kind == ThermalInterpolation::Quintic) {
    const double om = 1.0 - phi;
    return 30.0 * phi * phi * om * om;
  }
  return 6.0 * phi * (1.0 - phi);
}

KOKKOS_INLINE_FUNCTION double thermalHpp(double phi, ThermalInterpolation kind) {
  if (kind == ThermalInterpolation::Quintic) {
    return 60.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi);
  }
  return 6.0 - 12.0 * phi;
}

KOKKOS_INLINE_FUNCTION double thermalT(const ThermalPhaseFieldParams& p, double H, double phi) {
  return (H + p.latent * thermalH(phi, p.interpolation)) / p.cp;
}

KOKKOS_INLINE_FUNCTION double thermalAlpha(const ThermalPhaseFieldParams& p, double phi) {
  const double h = thermalH(phi, p.interpolation);
  return h * p.alpha_alpha + (1.0 - h) * p.alpha_beta;
}

KOKKOS_INLINE_FUNCTION double thermalDfdphi(const ThermalPhaseFieldParams& p, double phi,
                                             double T) {
  // f = W g(phi) + S_L (T - T_m)/T_m h(phi)
  // g'(phi) = 2 phi (1 - phi) (1 - 2 phi)
  const double gp = 2.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi);
  return p.W * gp +
         p.latent * (T - p.melting) / p.melting * thermalHp(phi, p.interpolation);
}

template <class Exec>
void thermalSymbolsImpl(const ThermalDeviceParams& p, int a, const Field<double>& k2,
                          detail::DeviceThermodynamics::ComplexField& l,
                          detail::DeviceThermodynamics::ComplexField& n) {
  if (a < 0 || a > 1) throw std::out_of_range("Device thermal: symbol field index");
  if (&l == &n || l.shape3() != k2.shape3() || n.shape3() != k2.shape3()) {
    throw std::invalid_argument("Device thermal: incompatible symbol fields");
  }
  detail::FieldAccess::check<Exec>(k2);
  detail::FieldAccess::check<Exec>(l);
  detail::FieldAccess::check<Exec>(n);
  const std::size_t count = k2.size();
  if (count == 0) return;
  const detail::ConstRealView<Exec> squared = detail::FieldAccess::view<Exec>(k2, true);
  const detail::ComplexSpan<Exec> linear = detail::FieldAccess::complexSpan<Exec>(l, false);
  const detail::ComplexSpan<Exec> nonlinear = detail::FieldAccess::complexSpan<Exec>(n, false);
  const double rate = a == 0 ? p.physics.L_phi * p.physics.kappa : p.reference;
  const Exec exec;
  Kokkos::parallel_for("alouette_thermal_symbols", detail::RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
                         const double k = squared(i);
                         linear.store(i, Kokkos::complex<double>(-rate * k, 0.0));
                         nonlinear.store(i, Kokkos::complex<double>(1.0, 0.0));
                       });
  detail::FieldAccess::markWritten<Exec>(l);
  detail::FieldAccess::markWritten<Exec>(n);
}

template <class Exec>
void thermalBulkImpl(double W, const ConstFields& u, Field<double>& out) {
  const std::array outputs{std::ref(out)};
  detail::validateModelStateAndOutputs<Exec>(u, 2, outputs, out.shape3(), "Device thermal");
  const std::size_t count = out.size();
  if (count == 0) return;
  const detail::ConstRealView<Exec> phi = detail::FieldAccess::view<Exec>(u[0].get(), true);
  const detail::RealView<Exec> bulk = detail::FieldAccess::view<Exec>(out, false);
  const Exec exec;
  Kokkos::parallel_for("alouette_thermal_bulk", detail::RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
                         const double v = phi(i);
                         bulk(i) = W * v * v * (1.0 - v) * (1.0 - v);
                       });
  detail::FieldAccess::markWritten<Exec>(out);
}

template <class Exec>
bool thermalDerivedImpl(ThermalPhaseFieldParams p, const std::string& name,
                          const ConstFields& u, Field<double>& out) {
  const bool want_T = (name == "T");
  const bool want_alpha = (name == "alpha");
  if (!want_T && !want_alpha) return false;
  // The kernel below indexes u[0] and u[1]; a shorter vector is
  // out-of-bounds (the 2026-11-09 audit, A04). The caller validates this
  // too; the model refuses it at entry as defence in depth.
  if constexpr (!detail::is_device_exec_v<Exec>) {
    if (u.size() != 2) {
      throw std::invalid_argument(
          "ThermalPhaseField::derivedField: expected 2 field(s), got " +
          std::to_string(u.size()));
    }
  }
  const std::array outputs{std::ref(out)};
  detail::validateModelStateAndOutputs<Exec>(u, 2, outputs, out.shape3(), "Device thermal");
  const std::size_t count = out.size();
  if (count == 0) return true;
  const detail::ConstRealView<Exec> phi = detail::FieldAccess::view<Exec>(u[0].get(), true);
  const detail::ConstRealView<Exec> H = detail::FieldAccess::view<Exec>(u[1].get(), true);
  const detail::RealView<Exec> values = detail::FieldAccess::view<Exec>(out, false);
  const Exec exec;
  Kokkos::parallel_for("alouette_thermal_derived", detail::RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
                         values(i) =
                             want_T ? thermalT(p, H(i), phi(i)) : thermalAlpha(p, phi(i));
                       });
  detail::FieldAccess::markWritten<Exec>(out);
  return true;
}

template <class Exec>
void thermalDensity3Impl(const ThermalDeviceParams& params, const ConstFields& u,
                           const ConstFields& grad, const ConstFields& lap,
                           const Fields& out) {
  if (out.size() != 2) throw std::invalid_argument("Device thermal: density count");
  if (lap.size() != 2 || (grad.size() != 4 && grad.size() != 6)) {
    throw std::invalid_argument("Device thermal: derivative layout");
  }
  const auto shape = out.front().get().shape3();
  detail::validateModelStateAndOutputs<Exec>(u, 2, out, shape, "Device thermal");
  detail::validateModelInputs<Exec>(grad, out, shape, "Device thermal");
  detail::validateModelInputs<Exec>(lap, out, shape, "Device thermal");
  const std::size_t count = out.front().get().size();
  if (count == 0) return;
  const ThermalPhaseFieldParams p = params.physics;
  const double reference = params.reference;
  const detail::ConstRealView<Exec> phi = detail::FieldAccess::view<Exec>(u[0].get(), true);
  const detail::ConstRealView<Exec> H = detail::FieldAccess::view<Exec>(u[1].get(), true);
  const detail::ConstRealView<Exec> lap_H = detail::FieldAccess::view<Exec>(lap[1].get(), true);
  const detail::RealView<Exec> n0 = detail::FieldAccess::view<Exec>(out[0].get(), false);
  const detail::RealView<Exec> n1 = detail::FieldAccess::view<Exec>(out[1].get(), false);
  const Exec exec;
  Kokkos::parallel_for("alouette_thermal_density3", detail::RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
                         const double phi_i = phi(i);
                         const double T = thermalT(p, H(i), phi_i);

                         // ---- the order parameter: df/dphi at FIXED T -------------------------
                         n0(i) = -p.L_phi * thermalDfdphi(p, phi_i, T);

                         // ---- the enthalpy: the reference split's EXPLICIT half only ----------
                         // The transport div(alpha(phi) grad T) is NO LONGER assembled here: it is
                         // carried as a flux divergence (fluxDensity), whose k = 0 symbol is
                         // exactly zero, so it cannot move the total (audit F02,
                         // docs/DESIGN_THERMAL_FLUX_TRANSPORT.md). The expanded pointwise form
                         // `alpha lap T + grad alpha . grad T` folded unresolved harmonics onto the
                         // DC mode and drifted the total enthalpy.
                         //
                         // What remains as the density is the subtraction half of the reference
                         // split,
                         //
                         //     n_H = - A lap H ,
                         //
                         // because the implicit part supplied by linearSymbol is A * lap H -- a
                         // diagonal symbol can only act on the field's OWN transform, and the field
                         // is H, not T. The two cancel term by term below the dealiasing cut. (The
                         // split was stated as `A lap T` before the latent-sign fix; with S_L != 0
                         // the two differ, and the FIELD is H, so H is the only correct choice.)
                         n1(i) = -reference * lap_H(i);
                       });
  detail::markModelOutputsWritten<Exec>(out);
}

template <class Exec>
void thermalFluxImpl(ThermalPhaseFieldParams p, const ConstFields& u,
                       const ConstFields& grad, Fields& J) {
  if (u.size() != 2) throw std::invalid_argument("Device thermal: input count");
  const auto shape = u[0].get().shape3();
  const int dim =
      detail::validateModelFluxSlabs<Exec>(u, 2, grad, J, shape, 1, "Device thermal");
  const std::size_t count = u[0].get().size();
  if (count == 0) return;

  // Only the enthalpy's slabs are written, at index 1 * dim + c -- the layout is
  // the FULL n_fields * dim set (Model::fluxDensity), so the index arithmetic
  // uses the global field index (1), not a counter over the opting fields.
  //
  //   J_{1,c} = alpha(phi) gT_c,
  //   gT_c    = (grad H_c + S_L h'(phi) grad phi_c) / c_p
  //
  // The same first derivatives explicit_rhs already consumed: the flux needs no
  // Laplacian, and the chain-rule content of lap T (the h''|grad phi|^2 term)
  // lives entirely in gT_c now. The spectral divergence of this flux is
  // assembled by the integrator as sum_c i k_c FT(J_c), which is
  // div(alpha grad T) for the band-limited state with a k = 0 coefficient of
  // exactly zero -- the structural conservation (F02).
  const detail::ConstRealView<Exec> phi = detail::FieldAccess::view<Exec>(u[0].get(), true);
  Kokkos::Array<detail::ConstRealView<Exec>, 6> gradients;
  for (std::size_t b = 0; b < grad.size(); ++b) {
    gradients[b] = detail::FieldAccess::view<Exec>(grad[b].get(), true);
  }
  Kokkos::Array<detail::RealView<Exec>, 6> fluxes;
  Kokkos::Array<bool, 6> write_flux{};
  for (std::size_t b = 0; b < J.size(); ++b) {
    write_flux[b] = J[b].get().size() > 0;
    if (write_flux[b]) fluxes[b] = detail::FieldAccess::view<Exec>(J[b].get(), false);
  }
  const Exec exec;
  Kokkos::parallel_for("alouette_thermal_flux", detail::RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
                         const double v = phi(i);
                         const double hp = thermalHp(v, p.interpolation);
                         const double alpha = thermalAlpha(p, v);
                         for (int c = 0; c < dim; ++c) {
                           const double gT =
                               (gradients[dim + c](i) + p.latent * hp * gradients[c](i)) / p.cp;
                           if (write_flux[c]) fluxes[c](i) = 0.0;
                           fluxes[dim + c](i) = alpha * gT;
                         }
                       });
  detail::markActiveFluxWritten<Exec>(J);
}

}  // namespace

ThermalPhaseField::ThermalPhaseField(ThermalPhaseFieldParams params)
    : p_(params) {
  if (!std::isfinite(p_.alpha_alpha) || !(p_.alpha_alpha >= 0.0) ||
      !std::isfinite(p_.alpha_beta) || !(p_.alpha_beta >= 0.0)) {
    throw std::invalid_argument(
        "ThermalPhaseField: thermal diffusivities must be finite and not negative");
  }
  if (!std::isfinite(p_.kappa) || !(p_.kappa >= 0.0)) {
    throw std::invalid_argument(
        "ThermalPhaseField: kappa must be finite and not negative");
  }
  if (!std::isfinite(p_.L_phi) || !(p_.L_phi >= 0.0)) {
    throw std::invalid_argument(
        "ThermalPhaseField: L_phi must be finite and not negative");
  }
  if (!std::isfinite(p_.cp) || !(p_.cp > 0.0)) {
    throw std::invalid_argument(
        "ThermalPhaseField: c_p must be finite and positive");
  }
  if (!std::isfinite(p_.melting) || !(p_.melting > 0.0)) {
    throw std::invalid_argument(
        "ThermalPhaseField: T_m must be finite and positive");
  }
  if (!std::isfinite(p_.latent) || !std::isfinite(p_.W) ||
      !std::isfinite(p_.stabilization)) {
    throw std::invalid_argument(
        "ThermalPhaseField: latent, W, and stabilization must be finite");
  }
  if (p_.interpolation != ThermalInterpolation::Cubic &&
      p_.interpolation != ThermalInterpolation::Quintic) {
    throw std::invalid_argument(
        "ThermalPhaseField: unknown interpolation polynomial");
  }
}

int ThermalPhaseField::nNonconserved() const { return 1; }
int ThermalPhaseField::nConserved() const { return 1; }
bool ThermalPhaseField::needsGradients() const { return true; }

double ThermalPhaseField::interpolation(double phi) {
  return thermalH(phi, ThermalInterpolation::Cubic);
}

double ThermalPhaseField::interpolation(double phi, ThermalInterpolation kind) {
  if (kind != ThermalInterpolation::Cubic &&
      kind != ThermalInterpolation::Quintic) {
    throw std::invalid_argument(
        "ThermalPhaseField::interpolation: unknown interpolation polynomial");
  }
  return thermalH(phi, kind);
}

double ThermalPhaseField::interpolationPrime(double phi) {
  return thermalHp(phi, ThermalInterpolation::Cubic);
}

double ThermalPhaseField::interpolationPrime(double phi,
                                             ThermalInterpolation kind) {
  if (kind != ThermalInterpolation::Cubic &&
      kind != ThermalInterpolation::Quintic) {
    throw std::invalid_argument(
        "ThermalPhaseField::interpolationPrime: unknown interpolation polynomial");
  }
  return thermalHp(phi, kind);
}

double ThermalPhaseField::evalInterpolation(double phi) const {
  return thermalH(phi, p_.interpolation);
}

double ThermalPhaseField::evalInterpolationPrime(double phi) const {
  return thermalHp(phi, p_.interpolation);
}

double ThermalPhaseField::evalInterpolationDoublePrime(double phi) const {
  return thermalHpp(phi, p_.interpolation);
}

double ThermalPhaseField::interfaceWidth() const {
  if (!std::isfinite(p_.W) || !(p_.W > 0.0) ||
      !std::isfinite(p_.kappa) || !(p_.kappa > 0.0)) {
    throw std::invalid_argument(
        "ThermalPhaseField::interfaceWidth: W and kappa must be finite and positive");
  }
  return std::sqrt(2.0 * p_.kappa / p_.W);
}

double ThermalPhaseField::thinInterfaceConstant(double alpha_ratio,
                                                ThermalInterpolation kind) {
  if (!std::isfinite(alpha_ratio) || !(alpha_ratio > 0.0)) {
    throw std::invalid_argument(
        "ThermalPhaseField::thinInterfaceConstant: alpha_ratio must be finite and positive");
  }
  if (kind != ThermalInterpolation::Cubic &&
      kind != ThermalInterpolation::Quintic) {
    throw std::invalid_argument(
        "ThermalPhaseField::thinInterfaceConstant: unknown interpolation polynomial");
  }
  if (alpha_ratio == 1.0) {
    return kind == ThermalInterpolation::Quintic ? (209.0 / 840.0) : (19.0 / 60.0);
  }
  // Matched-asymptotic composite quadrature over u in [-16, 16].
  constexpr int kSteps = 4000;
  constexpr int kMid = kSteps / 2;
  constexpr double kUMax = 16.0;
  constexpr double kDu = (2.0 * kUMax) / static_cast<double>(kSteps);

  std::vector<double> w(kSteps + 1, 0.0);
  std::vector<double> integrand(kSteps + 1, 0.0);
  for (int i = 0; i <= kSteps; ++i) {
    const double u = -kUMax + static_cast<double>(i) * kDu;
    const double phi = 0.5 * (1.0 - std::tanh(u));
    const double ch = std::cosh(u);
    const double dphi = -0.5 / (ch * ch);
    const double h = thermalH(phi, kind);
    const double hp = thermalHp(phi, kind);
    const double alpha = alpha_ratio * h + (1.0 - h);
    w[static_cast<std::size_t>(i)] = -hp * dphi;
    integrand[static_cast<std::size_t>(i)] = (h - 1.0) / alpha;
  }
  std::vector<double> t_rel(kSteps + 1, 0.0);
  for (int i = kMid + 1; i <= kSteps; ++i) {
    const auto iu = static_cast<std::size_t>(i);
    t_rel[iu] = t_rel[iu - 1] + 0.5 * (integrand[iu - 1] + integrand[iu]) * kDu;
  }
  for (int i = kMid - 1; i >= 0; --i) {
    const auto iu = static_cast<std::size_t>(i);
    t_rel[iu] = t_rel[iu + 1] - 0.5 * (integrand[iu] + integrand[iu + 1]) * kDu;
  }
  double i_plus = 0.0;
  for (int i = kMid; i < kSteps; ++i) {
    const auto iu = static_cast<std::size_t>(i);
    i_plus += 0.5 * ((integrand[iu] + 1.0) + (integrand[iu + 1] + 1.0)) * kDu;
  }
  double c_ti = 0.0;
  for (int i = 0; i < kSteps; ++i) {
    const auto iu = static_cast<std::size_t>(i);
    const double f0 = (t_rel[iu] - i_plus) * w[iu];
    const double f1 = (t_rel[iu + 1] - i_plus) * w[iu + 1];
    c_ti += 0.5 * (f0 + f1) * kDu;
  }
  return -c_ti;
}

double ThermalPhaseField::thinInterfaceMobility(
    const ThermalPhaseFieldParams& params) {
  if (!std::isfinite(params.W) || !(params.W > 0.0) ||
      !std::isfinite(params.kappa) || !(params.kappa > 0.0) ||
      !std::isfinite(params.melting) || !(params.melting > 0.0) ||
      !std::isfinite(params.alpha_alpha) || !(params.alpha_alpha > 0.0) ||
      !std::isfinite(params.alpha_beta) || !(params.alpha_beta > 0.0) ||
      !std::isfinite(params.latent) || params.latent == 0.0) {
    throw std::invalid_argument(
        "ThermalPhaseField::thinInterfaceMobility: require positive W, kappa, "
        "melting, alpha_alpha, alpha_beta and finite nonzero latent");
  }
  const double eps = std::sqrt(2.0 * params.kappa / params.W);
  const double c_ti = thinInterfaceConstant(
      params.alpha_alpha / params.alpha_beta, params.interpolation);
  return (params.melting * params.alpha_beta) /
         (3.0 * eps * eps * params.latent * params.latent * c_ti);
}

double ThermalPhaseField::effectiveKineticCoeff() const {
  if (!std::isfinite(p_.L_phi) || !(p_.L_phi > 0.0) ||
      !std::isfinite(p_.latent) || p_.latent == 0.0 ||
      !std::isfinite(p_.alpha_alpha) || !(p_.alpha_alpha > 0.0) ||
      !std::isfinite(p_.alpha_beta) || !(p_.alpha_beta > 0.0)) {
    throw std::invalid_argument(
        "ThermalPhaseField::effectiveKineticCoeff: require positive L_phi, "
        "alpha_alpha, alpha_beta and finite nonzero latent");
  }
  const double eps = interfaceWidth();
  const double c_ti =
      thinInterfaceConstant(p_.alpha_alpha / p_.alpha_beta, p_.interpolation);
  return p_.melting / (3.0 * eps * p_.L_phi * p_.latent) -
         (eps * p_.latent / p_.alpha_beta) * c_ti;
}

double ThermalPhaseField::conductivity(double phi) const {
  return thermalAlpha(p_, phi);
}

double ThermalPhaseField::interpolationDoublePrime(double phi) {
  return thermalHpp(phi, ThermalInterpolation::Cubic);
}

double ThermalPhaseField::interpolationDoublePrime(double phi,
                                                   ThermalInterpolation kind) {
  if (kind != ThermalInterpolation::Cubic &&
      kind != ThermalInterpolation::Quintic) {
    throw std::invalid_argument(
        "ThermalPhaseField::interpolationDoublePrime: unknown interpolation polynomial");
  }
  return thermalHpp(phi, kind);
}

double ThermalPhaseField::temperature(double H, double phi) const {
  return thermalT(p_, H, phi);
}

double ThermalPhaseField::enthalpy(double phi, double T) const {
  return p_.cp * T - p_.latent * evalInterpolation(phi);
}

double ThermalPhaseField::freeEnergy(double phi, double T) const {
  const double d = T - p_.melting;
  const double g = phi * phi * (1.0 - phi) * (1.0 - phi);
  return p_.W * g + p_.latent / p_.melting * d * evalInterpolation(phi) -
         p_.cp / (2.0 * p_.melting) * d * d;
}

double ThermalPhaseField::internalEnergy(double phi, double T) const {
  // e = f - T df/dT, which for this f is exactly:
  const double g = phi * phi * (1.0 - phi) * (1.0 - phi);
  return p_.W * g - p_.latent * evalInterpolation(phi) +
         p_.cp / (2.0 * p_.melting) *
             (T * T - p_.melting * p_.melting);
}

double ThermalPhaseField::dfdphi(double phi, double T) const {
  return thermalDfdphi(p_, phi, T);
}

double ThermalPhaseField::referenceDiffusivity() const {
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

void ThermalPhaseField::linearSymbol(int field, const SpectralGrid2D& grid,
                                      Field<std::complex<double>>& L) const {
  const double A = referenceDiffusivity();
  const double l_phi = -p_.L_phi * p_.kappa;
  Runtime::forEach3d(L.extent(0), L.extent(1), L.extent(2),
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

void ThermalPhaseField::nonlinearSymbol(int field, const SpectralGrid2D&,
                                         Field<std::complex<double>>& P) const {
  // Both fields carry their whole explicit term as a pointwise density. That is
  // the point of the extension: the variable-coefficient operator has become
  // local, so no symbol is applied to it.
  (void)field;
  Runtime::forEach3d(P.extent(0), P.extent(1), P.extent(2),
                       [&](Index3D ijk) {
                         P.host(ijk.i, ijk.j, ijk.k) =
                             std::complex<double>(1.0, 0.0);
                       });
}

double ThermalPhaseField::stabilization(int field) const {
  // The enthalpy needs none: its stiff part is already implicit in
  // linearSymbol. The order parameter gets whatever the caller asked for.
  return field == 0 ? p_.stabilization : 0.0;
}

void ThermalPhaseField::bulkDensity(const ConstFields& u,
                                     Field<double>& out) const {
  thermalBulkImpl<detail::HostExec>(p_.W, u, out);
}

double ThermalPhaseField::gradientCoeff(int field) const {
  return field == 0 ? p_.kappa : 0.0;
}

bool ThermalPhaseField::conservesMass(int field) const { return field == 1; }

bool ThermalPhaseField::hasFlux(int field) const { return field == 1; }

void ThermalPhaseField::fluxDensity(const ConstFields& u,
                                     const FieldDerivatives& d,
                                     Fields& J) const {
  if (d.n_fields != nFields() || d.dim < 1 || d.dim > 3 ||
      d.grad.size() != static_cast<std::size_t>(nFields()) * d.dim) {
    throw std::out_of_range(
        "FieldDerivatives::d: out of range (did the model declare "
        "needsGradients()?)");
  }
  thermalFluxImpl<detail::HostExec>(p_, u, d.grad, J);
}

void ThermalPhaseField::explicitRhs(const ConstFields& u,
                                     const Fields& N) const {
  (void)u;
  (void)N;
  throw std::logic_error(
      "ThermalPhaseField: the framework called the derivative-free "
      "explicitRhs, but needsGradients() is true");
}

void ThermalPhaseField::explicitRhs(const ConstFields& u,
                                     const FieldDerivatives& d,
                                     const Fields& N) const {
  if (d.n_fields != nFields() ||
      d.lap.size() != static_cast<std::size_t>(nFields())) {
    throw std::out_of_range(
        "FieldDerivatives::laplacian: out of range (did the model declare "
        "needsGradients()?)");
  }
  const ThermalDeviceParams params{
      p_, referenceDiffusivity(), {p_.kappa, 0.0}, {p_.stabilization, 0.0}};
  thermalDensity3Impl<detail::HostExec>(params, u, d.grad, d.lap, N);
}

bool ThermalPhaseField::derivedField(const std::string& name,
                                      const ConstFields& u,
                                      Field<double>& out) const {
  return thermalDerivedImpl<detail::HostExec>(p_, name, u, out);
}

std::string ThermalPhaseField::name() const { return "thermal_phase_field"; }

std::string ThermalPhaseField::physicsDefinition() const {
  nlohmann::json coefficients = {
      {"alphaAlpha", p_.alpha_alpha}, {"alphaBeta", p_.alpha_beta},
      {"latent", p_.latent}, {"melting", p_.melting}, {"cp", p_.cp},
      {"W", p_.W}, {"kappa", p_.kappa}, {"L_phi", p_.L_phi},
      {"stabilization", p_.stabilization}};
  // JSON serialization would silently turn NaN/Inf into null.
  for (const auto& value : coefficients) {
    if (!std::isfinite(value.get<double>())) {
      throw std::invalid_argument("ThermalPhaseField physics identity: non-finite coefficient");
    }
  }
  if (p_.interpolation == ThermalInterpolation::Quintic) {
    coefficients["interpolation"] = "quintic";
    return canonicalPhysicsDefinition(nlohmann::json{
        {"name", name()},
        {"formulation", "thermal_enthalpy_fixed_T_flux_quintic_v1"},
        {"fields", {"phi", "H"}},
        {"parameters", coefficients}}.dump());
  }
  return canonicalPhysicsDefinition(nlohmann::json{
      {"name", name()}, {"formulation", "thermal_enthalpy_fixed_T_flux_v1"},
      {"fields", {"phi", "H"}}, {"parameters", coefficients}}.dump());
}

#ifdef ALOUETTE_HAVE_GPU
namespace detail {

std::optional<DeviceThermodynamics> deviceThermalPhaseField(const Model& model) {
  if (typeid(model) != typeid(ThermalPhaseField)) return std::nullopt;
  const auto& thermal = static_cast<const ThermalPhaseField&>(model);
  const auto& q = thermal.params();
  const auto parameters = std::make_shared<const ThermalDeviceParams>(ThermalDeviceParams{
      q, thermal.referenceDiffusivity(), {q.kappa, 0.0}, {q.stabilization, 0.0}});
  return DeviceThermodynamics{
      1, parameters->kappa, parameters->stabilization, parameters,
      [](const void* context, int a, const Field<double>& k2,
         DeviceThermodynamics::ComplexField& l, DeviceThermodynamics::ComplexField& n) {
        thermalSymbolsImpl<DeviceExec>(
            *static_cast<const ThermalDeviceParams*>(context), a, k2, l, n);
      },
      nullptr,
      [](const void* context, const ConstFields& u, Field<double>& out) {
        thermalBulkImpl<DeviceExec>(
            static_cast<const ThermalDeviceParams*>(context)->physics.W, u, out);
      },
      nullptr,
      [](const void* context, const std::string& name, const ConstFields& u, Field<double>& out) {
        return thermalDerivedImpl<DeviceExec>(
            static_cast<const ThermalDeviceParams*>(context)->physics, name, u, out);
      },
      [](const void* context, const ConstFields& u, const ConstFields& grad,
         const ConstFields& lap, const Fields& out) {
        thermalDensity3Impl<DeviceExec>(
            *static_cast<const ThermalDeviceParams*>(context), u, grad, lap, out);
      },
      [](const void* context, const ConstFields& u, const ConstFields& grad, Fields& J) {
        thermalFluxImpl<DeviceExec>(
            static_cast<const ThermalDeviceParams*>(context)->physics, u, grad, J);
      },
      false,
  };
}

std::optional<DeviceThermodynamics> deviceHandwritten(const Model& model) {
  if (auto hooks = deviceThermalPhaseField(model)) return hooks;
  if (auto hooks = deviceFissionGas(model)) return hooks;
  return std::nullopt;
}

}  // namespace detail
#endif

}  // namespace alouette
