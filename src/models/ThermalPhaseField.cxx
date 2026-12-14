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
#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"
#include "alouette/models/PhysicsIdentity.h"

#include <nlohmann/json.hpp>

#include "alouette/core/Runtime.h"

#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>

namespace alouette {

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

bool ThermalPhaseField::has_flux(int field) const { return field == 1; }

void ThermalPhaseField::flux_density(const ConstFields& u,
                                     const FieldDerivatives& d,
                                     Fields& J) const {
  const int dim = d.dim;
  const double SL = p_.latent;
  const double cp = p_.cp;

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
  for (int c = 0; c < dim; ++c) {
    const Field<double>& gphi = d.d(0, c);
    const Field<double>& gH = d.d(1, c);
    Field<double>& jc = J[static_cast<std::size_t>(1 * dim + c)].get();
    const int nx = jc.extent(0);
    const int ny = jc.extent(1);
    const int nz = jc.extent(2);
    Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
      const int i = ijk.i;
      const int j = ijk.j;
      const int k = ijk.k;
      const double phi = u[0].get().host(i, j, k);
      const double hp = interpolation_prime(phi);
      const double gT = (gH.host(i, j, k) + SL * hp * gphi.host(i, j, k)) / cp;
      jc.host(i, j, k) = conductivity(phi) * gT;
    });
  }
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
  const int nx = N[0].get().extent(0);
  const int ny = N[0].get().extent(1);
  const int nz = N[0].get().extent(2);
  const double A = reference_diffusivity();

  Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
    const int i = ijk.i;
    const int j = ijk.j;
    const int k = ijk.k;
    const double phi = u[0].get().host(i, j, k);
    const double H = u[1].get().host(i, j, k);
    const double T = temperature(H, phi);

    // ---- the order parameter: df/dphi at FIXED T -------------------------
    N[0].get().host(i, j, k) = -p_.L_phi * dfdphi(phi, T);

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
    N[1].get().host(i, j, k) = -A * d.laplacian(1).host(i, j, k);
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
  // The kernel below indexes u[0] and u[1]; a shorter vector is
  // out-of-bounds (the 2026-11-09 audit, A04). The caller validates this
  // too; the model refuses it at entry as defence in depth.
  if (u.size() != static_cast<std::size_t>(n_fields())) {
    throw std::invalid_argument(
        "ThermalPhaseField::derived_field: expected " +
        std::to_string(n_fields()) + " field(s), got " +
        std::to_string(u.size()));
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
  const double gp = 2.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi);
  return p.W * gp + p.latent / p.melting * (T - p.melting) * thermal_hp(phi);
}

void thermal_validate_inputs(const ConstFields& u,
                             std::span<const std::reference_wrapper<Field<double>>> out,
                             const std::array<int, 3>& shape) {
  for (const auto& input : u) {
    FieldAccess::check<DeviceExec>(input.get());
    if (input.get().shape3() != shape) throw std::invalid_argument("Device thermal: input shape");
    for (const auto& output : out)
      if (&input.get() == &output.get()) throw std::invalid_argument("Device thermal: input alias");
  }
}

void thermal_validate(const ConstFields& u,
                      std::span<const std::reference_wrapper<Field<double>>> out,
                      const std::array<int, 3>& shape) {
  if (u.size() != 2) throw std::invalid_argument("Device thermal: input count");
  thermal_validate_inputs(u, out, shape);
  for (std::size_t a = 0; a < out.size(); ++a) {
    auto& field = out[a].get();
    FieldAccess::check<DeviceExec>(field);
    if (field.shape3() != shape) throw std::invalid_argument("Device thermal: output shape");
    for (std::size_t b = 0; b < a; ++b)
      if (&field == &out[b].get()) throw std::invalid_argument("Device thermal: output alias");
  }
}

}  // namespace

std::optional<DeviceThermodynamics> device_thermal_phase_field(const Model& model) {
  if (typeid(model) != typeid(ThermalPhaseField)) return std::nullopt;
  const auto& thermal = static_cast<const ThermalPhaseField&>(model);
  const auto& q = thermal.params();
  const auto parameters = std::make_shared<const ThermalDeviceParams>(ThermalDeviceParams{
      q, thermal.reference_diffusivity(), {q.kappa, 0.0}, {q.stabilization, 0.0}});
  using Range = RangePolicy<DeviceExec>;
  return DeviceThermodynamics{
      1, parameters->kappa, parameters->stabilization, parameters,
      [](const void* context, int a, const Field<double>& k2,
         DeviceThermodynamics::ComplexField& l, DeviceThermodynamics::ComplexField& n) {
        if (a < 0 || a > 1) throw std::out_of_range("Device thermal: symbol field index");
        if (&l == &n || l.shape3() != k2.shape3() || n.shape3() != k2.shape3())
          throw std::invalid_argument("Device thermal: incompatible symbol fields");
        FieldAccess::check<DeviceExec>(k2);
        FieldAccess::check<DeviceExec>(l);
        FieldAccess::check<DeviceExec>(n);
        const ConstRealView<DeviceExec> squared = FieldAccess::view<DeviceExec>(k2, true);
        const auto linear = FieldAccess::view<DeviceExec>(l, false);
        const auto nonlinear = FieldAccess::view<DeviceExec>(n, false);
        const auto& p = *static_cast<const ThermalDeviceParams*>(context);
        const double rate = a == 0 ? p.physics.L_phi * p.physics.kappa : p.reference;
        const DeviceExec exec;
        Kokkos::parallel_for("alouette_device_thermal_symbols", Range(exec, 0, k2.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          const double k = squared(i);
          linear(i) = Kokkos::complex<double>(-rate * k, 0.0);
          nonlinear(i) = Kokkos::complex<double>(1.0, 0.0);
        });
        FieldAccess::mark_written<DeviceExec>(l);
        FieldAccess::mark_written<DeviceExec>(n);
      },
      nullptr,
      [](const void* context, const ConstFields& u, Field<double>& out) {
        const std::array outputs{std::ref(out)};
        thermal_validate(u, outputs, out.shape3());
        const double W = static_cast<const ThermalDeviceParams*>(context)->physics.W;
        const ConstRealView<DeviceExec> phi = FieldAccess::view<DeviceExec>(u[0].get(), true);
        const auto bulk = FieldAccess::view<DeviceExec>(out, false);
        const DeviceExec exec;
        Kokkos::parallel_for("alouette_device_thermal_bulk", Range(exec, 0, out.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          const double v = phi(i);
          bulk(i) = W * v * v * (1.0 - v) * (1.0 - v);
        });
        FieldAccess::mark_written<DeviceExec>(out);
      },
      nullptr,
      [](const void* context, const std::string& name, const ConstFields& u, Field<double>& out) {
        if (name != "T" && name != "alpha") return false;
        const std::array outputs{std::ref(out)};
        thermal_validate(u, outputs, out.shape3());
        const auto p = static_cast<const ThermalDeviceParams*>(context)->physics;
        const bool want_T = name == "T";
        const ConstRealView<DeviceExec> phi = FieldAccess::view<DeviceExec>(u[0].get(), true);
        const ConstRealView<DeviceExec> H = FieldAccess::view<DeviceExec>(u[1].get(), true);
        const auto values = FieldAccess::view<DeviceExec>(out, false);
        const DeviceExec exec;
        Kokkos::parallel_for("alouette_device_thermal_derived", Range(exec, 0, out.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          values(i) = want_T ? thermal_T(p, H(i), phi(i)) : thermal_alpha(p, phi(i));
        });
        FieldAccess::mark_written<DeviceExec>(out);
        return true;
      },
      [](const void* context, const ConstFields& u, const ConstFields& grad,
         const ConstFields& lap, const Fields& out) {
        if (out.size() != 2) throw std::invalid_argument("Device thermal: density count");
        if (lap.size() != 2 || (grad.size() != 4 && grad.size() != 6))
          throw std::invalid_argument("Device thermal: derivative layout");
        const auto& first = out.front().get();
        thermal_validate(u, out, first.shape3());
        thermal_validate_inputs(grad, out, first.shape3());
        thermal_validate_inputs(lap, out, first.shape3());
        const auto& params = *static_cast<const ThermalDeviceParams*>(context);
        const auto p = params.physics;
        const double reference = params.reference;
        const ConstRealView<DeviceExec> phi = FieldAccess::view<DeviceExec>(u[0].get(), true);
        const ConstRealView<DeviceExec> H = FieldAccess::view<DeviceExec>(u[1].get(), true);
        const ConstRealView<DeviceExec> lap_H = FieldAccess::view<DeviceExec>(lap[1].get(), true);
        const auto n0 = FieldAccess::view<DeviceExec>(out[0].get(), false);
        const auto n1 = FieldAccess::view<DeviceExec>(out[1].get(), false);
        const DeviceExec exec;
        Kokkos::parallel_for("alouette_device_thermal_density3", Range(exec, 0, first.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          const double T = thermal_T(p, H(i), phi(i));
          n0(i) = -p.L_phi * thermal_dfdphi(p, phi(i), T);
          n1(i) = -reference * lap_H(i);
        });
        for (const auto& field : out) FieldAccess::mark_written<DeviceExec>(field.get());
      },
      [](const void* context, const ConstFields& u, const ConstFields& grad, Fields& J) {
        if (u.size() != 2) throw std::invalid_argument("Device thermal: input count");
        if ((grad.size() != 4 && grad.size() != 6) || J.size() != grad.size())
          throw std::invalid_argument("Device thermal: flux layout");
        const int dim = static_cast<int>(grad.size()) / 2;
        const auto& first = u[0].get();
        const auto shape = first.shape3();
        thermal_validate_inputs(u, J, shape);
        thermal_validate_inputs(grad, J, shape);
        constexpr std::array<int, 3> empty_shape{0, 0, 0};
        for (std::size_t a = 0; a < J.size(); ++a) {
          auto& field = J[a].get();
          FieldAccess::check<DeviceExec>(field);
          const bool active = a >= static_cast<std::size_t>(dim);
          if (active ? (field.shape3() != shape)
                     : (field.shape3() != shape && field.shape3() != empty_shape))
            throw std::invalid_argument("Device thermal: output shape");
          for (std::size_t b = 0; b < a; ++b)
            if (&field == &J[b].get()) throw std::invalid_argument("Device thermal: output alias");
        }
        const auto p = static_cast<const ThermalDeviceParams*>(context)->physics;
        const ConstRealView<DeviceExec> phi = FieldAccess::view<DeviceExec>(u[0].get(), true);
        Kokkos::Array<ConstRealView<DeviceExec>, 6> gradients;
        for (std::size_t b = 0; b < grad.size(); ++b)
          gradients[b] = FieldAccess::view<DeviceExec>(grad[b].get(), true);
        Kokkos::Array<RealView<DeviceExec>, 6> fluxes;
        Kokkos::Array<bool, 6> write_flux{};
        for (std::size_t b = 0; b < J.size(); ++b) {
          write_flux[b] = J[b].get().size() > 0;
          if (write_flux[b]) fluxes[b] = FieldAccess::view<DeviceExec>(J[b].get(), false);
        }
        const DeviceExec exec;
        Kokkos::parallel_for("alouette_device_thermal_flux", Range(exec, 0, first.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          const double v = phi(i);
          const double hp = thermal_hp(v);
          const double alpha = thermal_alpha(p, v);
          for (int c = 0; c < dim; ++c) {
            const double gT = (gradients[dim + c](i) + p.latent * hp * gradients[c](i)) / p.cp;
            if (write_flux[c]) fluxes[c](i) = 0.0;
            fluxes[dim + c](i) = alpha * gT;
          }
        });
        for (std::size_t b = 0; b < J.size(); ++b) {
          if (write_flux[b]) FieldAccess::mark_written<DeviceExec>(J[b].get());
        }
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
