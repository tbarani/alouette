// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file ThermalPhaseField.cxx
 * \brief Coupled thermal / phase-field model with a phase-dependent
 *        conductivity.
 * \author Tommaso Barani
 */
#include "alouette/models/ThermalPhaseField.h"
#include "DeviceThermodynamics.h"
#include "ModelKernelUtils.h"
#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"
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

namespace alouette {
namespace {

struct ThermalDeviceParams {
  ThermalPhaseFieldParams physics;
  double reference;
  std::array<double, 2> kappa;
  std::array<double, 2> stabilization;
};
static_assert(std::is_trivially_copyable_v<ThermalDeviceParams>);

KOKKOS_INLINE_FUNCTION double thermal_h(double phi) {
  return phi * phi * (3.0 - 2.0 * phi);
}

KOKKOS_INLINE_FUNCTION double thermal_hp(double phi) {
  return 6.0 * phi * (1.0 - phi);
}

KOKKOS_INLINE_FUNCTION double thermal_T(const ThermalPhaseFieldParams& p, double H, double phi) {
  return (H + p.latent * thermal_h(phi)) / p.cp;
}

KOKKOS_INLINE_FUNCTION double thermal_alpha(const ThermalPhaseFieldParams& p, double phi) {
  const double h = thermal_h(phi);
  return h * p.alpha_alpha + (1.0 - h) * p.alpha_beta;
}

KOKKOS_INLINE_FUNCTION double thermal_dfdphi(const ThermalPhaseFieldParams& p, double phi,
                                             double T) {
  // f = W g(phi) + S_L (T - T_m)/T_m h(phi)
  // g'(phi) = 2 phi (1 - phi) (1 - 2 phi)
  const double gp = 2.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi);
  return p.W * gp + p.latent * (T - p.melting) / p.melting * thermal_hp(phi);
}

template <class Exec>
void thermal_symbols_impl(const ThermalDeviceParams& p, int a, const Field<double>& k2,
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
  const detail::ComplexSpan<Exec> linear = detail::FieldAccess::complex_span<Exec>(l, false);
  const detail::ComplexSpan<Exec> nonlinear = detail::FieldAccess::complex_span<Exec>(n, false);
  const double rate = a == 0 ? p.physics.L_phi * p.physics.kappa : p.reference;
  const Exec exec;
  Kokkos::parallel_for("alouette_thermal_symbols", detail::RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
                         const double k = squared(i);
                         linear.store(i, Kokkos::complex<double>(-rate * k, 0.0));
                         nonlinear.store(i, Kokkos::complex<double>(1.0, 0.0));
                       });
  detail::FieldAccess::mark_written<Exec>(l);
  detail::FieldAccess::mark_written<Exec>(n);
}

template <class Exec>
void thermal_bulk_impl(double W, const ConstFields& u, Field<double>& out) {
  const std::array outputs{std::ref(out)};
  detail::validate_model_state_and_outputs<Exec>(u, 2, outputs, out.shape3(), "Device thermal");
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
  detail::FieldAccess::mark_written<Exec>(out);
}

template <class Exec>
bool thermal_derived_impl(ThermalPhaseFieldParams p, const std::string& name,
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
          "ThermalPhaseField::derived_field: expected 2 field(s), got " +
          std::to_string(u.size()));
    }
  }
  const std::array outputs{std::ref(out)};
  detail::validate_model_state_and_outputs<Exec>(u, 2, outputs, out.shape3(), "Device thermal");
  const std::size_t count = out.size();
  if (count == 0) return true;
  const detail::ConstRealView<Exec> phi = detail::FieldAccess::view<Exec>(u[0].get(), true);
  const detail::ConstRealView<Exec> H = detail::FieldAccess::view<Exec>(u[1].get(), true);
  const detail::RealView<Exec> values = detail::FieldAccess::view<Exec>(out, false);
  const Exec exec;
  Kokkos::parallel_for("alouette_thermal_derived", detail::RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
                         values(i) =
                             want_T ? thermal_T(p, H(i), phi(i)) : thermal_alpha(p, phi(i));
                       });
  detail::FieldAccess::mark_written<Exec>(out);
  return true;
}

template <class Exec>
void thermal_density3_impl(const ThermalDeviceParams& params, const ConstFields& u,
                           const ConstFields& grad, const ConstFields& lap,
                           const Fields& out) {
  if (out.size() != 2) throw std::invalid_argument("Device thermal: density count");
  if (lap.size() != 2 || (grad.size() != 4 && grad.size() != 6)) {
    throw std::invalid_argument("Device thermal: derivative layout");
  }
  const auto shape = out.front().get().shape3();
  detail::validate_model_state_and_outputs<Exec>(u, 2, out, shape, "Device thermal");
  detail::validate_model_inputs<Exec>(grad, out, shape, "Device thermal");
  detail::validate_model_inputs<Exec>(lap, out, shape, "Device thermal");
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
                         const double T = thermal_T(p, H(i), phi_i);

                         // ---- the order parameter: df/dphi at FIXED T -------------------------
                         n0(i) = -p.L_phi * thermal_dfdphi(p, phi_i, T);

                         // ---- the enthalpy: the reference split's EXPLICIT half only ----------
                         // The transport div(alpha(phi) grad T) is NO LONGER assembled here: it is
                         // carried as a flux divergence (flux_density), whose k = 0 symbol is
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
                         // because the implicit part supplied by linear_symbol is A * lap H -- a
                         // diagonal symbol can only act on the field's OWN transform, and the field
                         // is H, not T. The two cancel term by term below the dealiasing cut. (The
                         // split was stated as `A lap T` before the latent-sign fix; with S_L != 0
                         // the two differ, and the FIELD is H, so H is the only correct choice.)
                         n1(i) = -reference * lap_H(i);
                       });
  detail::mark_model_outputs_written<Exec>(out);
}

template <class Exec>
void thermal_flux_impl(ThermalPhaseFieldParams p, const ConstFields& u,
                       const ConstFields& grad, Fields& J) {
  if (u.size() != 2) throw std::invalid_argument("Device thermal: input count");
  const auto shape = u[0].get().shape3();
  const int dim =
      detail::validate_model_flux_slabs<Exec>(u, 2, grad, J, shape, 1, "Device thermal");
  const std::size_t count = u[0].get().size();
  if (count == 0) return;

  // Only the enthalpy's slabs are written, at index 1 * dim + c -- the layout is
  // the FULL n_fields * dim set (Model::flux_density), so the index arithmetic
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
                         const double hp = thermal_hp(v);
                         const double alpha = thermal_alpha(p, v);
                         for (int c = 0; c < dim; ++c) {
                           const double gT =
                               (gradients[dim + c](i) + p.latent * hp * gradients[c](i)) / p.cp;
                           if (write_flux[c]) fluxes[c](i) = 0.0;
                           fluxes[dim + c](i) = alpha * gT;
                         }
                       });
  detail::mark_active_flux_written<Exec>(J);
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
}

int ThermalPhaseField::n_nonconserved() const { return 1; }
int ThermalPhaseField::n_conserved() const { return 1; }
bool ThermalPhaseField::needs_gradients() const { return true; }

double ThermalPhaseField::interpolation(double phi) {
  return thermal_h(phi);
}

double ThermalPhaseField::interpolation_prime(double phi) {
  return thermal_hp(phi);
}

double ThermalPhaseField::conductivity(double phi) const {
  return thermal_alpha(p_, phi);
}

double ThermalPhaseField::interpolation_double_prime(double phi) {
  return 6.0 - 12.0 * phi;
}

double ThermalPhaseField::temperature(double H, double phi) const {
  return thermal_T(p_, H, phi);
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
  return thermal_dfdphi(p_, phi, T);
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
  thermal_bulk_impl<detail::HostExec>(p_.W, u, out);
}

double ThermalPhaseField::gradient_coeff(int field) const {
  return field == 0 ? p_.kappa : 0.0;
}

bool ThermalPhaseField::conserves_mass(int field) const { return field == 1; }

bool ThermalPhaseField::has_flux(int field) const { return field == 1; }

void ThermalPhaseField::flux_density(const ConstFields& u,
                                     const FieldDerivatives& d,
                                     Fields& J) const {
  if (d.n_fields != n_fields() || d.dim < 1 || d.dim > 3 ||
      d.grad.size() != static_cast<std::size_t>(n_fields()) * d.dim) {
    throw std::out_of_range(
        "FieldDerivatives::d: out of range (did the model declare "
        "needs_gradients()?)");
  }
  thermal_flux_impl<detail::HostExec>(p_, u, d.grad, J);
}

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
  if (d.n_fields != n_fields() ||
      d.lap.size() != static_cast<std::size_t>(n_fields())) {
    throw std::out_of_range(
        "FieldDerivatives::laplacian: out of range (did the model declare "
        "needs_gradients()?)");
  }
  const ThermalDeviceParams params{
      p_, reference_diffusivity(), {p_.kappa, 0.0}, {p_.stabilization, 0.0}};
  thermal_density3_impl<detail::HostExec>(params, u, d.grad, d.lap, N);
}

bool ThermalPhaseField::derived_field(const std::string& name,
                                      const ConstFields& u,
                                      Field<double>& out) const {
  return thermal_derived_impl<detail::HostExec>(p_, name, u, out);
}

std::string ThermalPhaseField::name() const { return "thermal_phase_field"; }

std::string ThermalPhaseField::physics_definition() const {
  const nlohmann::json coefficients = {
      {"alpha_alpha", p_.alpha_alpha}, {"alpha_beta", p_.alpha_beta},
      {"latent", p_.latent}, {"melting", p_.melting}, {"cp", p_.cp},
      {"W", p_.W}, {"kappa", p_.kappa}, {"L_phi", p_.L_phi},
      {"stabilization", p_.stabilization}};
  // JSON serialization would silently turn NaN/Inf into null.
  for (const auto& value : coefficients) {
    if (!std::isfinite(value.get<double>())) {
      throw std::invalid_argument("ThermalPhaseField physics identity: non-finite coefficient");
    }
  }
  return canonical_physics_definition(nlohmann::json{
      {"name", name()}, {"formulation", "thermal_enthalpy_fixed_T_flux_v1"},
      {"fields", {"phi", "H"}}, {"parameters", coefficients}}.dump());
}

#ifdef ALOUETTE_HAVE_GPU
namespace detail {

std::optional<DeviceThermodynamics> device_thermal_phase_field(const Model& model) {
  if (typeid(model) != typeid(ThermalPhaseField)) return std::nullopt;
  const auto& thermal = static_cast<const ThermalPhaseField&>(model);
  const auto& q = thermal.params();
  const auto parameters = std::make_shared<const ThermalDeviceParams>(ThermalDeviceParams{
      q, thermal.reference_diffusivity(), {q.kappa, 0.0}, {q.stabilization, 0.0}});
  return DeviceThermodynamics{
      1, parameters->kappa, parameters->stabilization, parameters,
      [](const void* context, int a, const Field<double>& k2,
         DeviceThermodynamics::ComplexField& l, DeviceThermodynamics::ComplexField& n) {
        thermal_symbols_impl<DeviceExec>(
            *static_cast<const ThermalDeviceParams*>(context), a, k2, l, n);
      },
      nullptr,
      [](const void* context, const ConstFields& u, Field<double>& out) {
        thermal_bulk_impl<DeviceExec>(
            static_cast<const ThermalDeviceParams*>(context)->physics.W, u, out);
      },
      nullptr,
      [](const void* context, const std::string& name, const ConstFields& u, Field<double>& out) {
        return thermal_derived_impl<DeviceExec>(
            static_cast<const ThermalDeviceParams*>(context)->physics, name, u, out);
      },
      [](const void* context, const ConstFields& u, const ConstFields& grad,
         const ConstFields& lap, const Fields& out) {
        thermal_density3_impl<DeviceExec>(
            *static_cast<const ThermalDeviceParams*>(context), u, grad, lap, out);
      },
      [](const void* context, const ConstFields& u, const ConstFields& grad, Fields& J) {
        thermal_flux_impl<DeviceExec>(
            static_cast<const ThermalDeviceParams*>(context)->physics, u, grad, J);
      },
      false,
  };
}

std::optional<DeviceThermodynamics> device_handwritten(const Model& model) {
  if (auto hooks = device_thermal_phase_field(model)) return hooks;
  if (auto hooks = device_fission_gas(model)) return hooks;
  return device_pore_migration(model);
}

}  // namespace detail
#endif

}  // namespace alouette
