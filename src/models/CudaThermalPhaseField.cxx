// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CudaThermalPhaseField.cxx
 * \brief Device companion for the hand-written coupled thermal / phase-field model.
 * \author Tommaso Barani
 */
#include "CudaThermodynamics.h"

#include "alouette/models/ThermalPhaseField.h"
#include "../core/FieldOps.h"

#include <stdexcept>
#include <type_traits>
#include <typeinfo>

#include <Kokkos_Core.hpp>

namespace alouette::detail {
namespace {

using Range = Kokkos::RangePolicy<Kokkos::Cuda, Kokkos::IndexType<std::size_t>>;

struct Parameters {
  ThermalPhaseFieldParams physics;
  double reference;
  std::array<double, 2> kappa;
  std::array<double, 2> stabilization;
};
static_assert(std::is_trivially_copyable_v<Parameters>);

KOKKOS_INLINE_FUNCTION double interpolation(double phi) {
  return phi * phi * (3.0 - 2.0 * phi);
}

KOKKOS_INLINE_FUNCTION double interpolation_prime(double phi) {
  return 6.0 * phi * (1.0 - phi);
}

KOKKOS_INLINE_FUNCTION double temperature(const ThermalPhaseFieldParams& p, double H, double phi) {
  return (H + p.latent * interpolation(phi)) / p.cp;
}

KOKKOS_INLINE_FUNCTION double conductivity(const ThermalPhaseFieldParams& p, double phi) {
  const double h = interpolation(phi);
  return h * p.alpha_alpha + (1.0 - h) * p.alpha_beta;
}

/// df/dphi at FIXED temperature, from the model's own derivation.
KOKKOS_INLINE_FUNCTION double dfdphi(const ThermalPhaseFieldParams& p, double phi, double T) {
  const double gp = 2.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi);
  return p.W * gp + p.latent / p.melting * (T - p.melting) * interpolation_prime(phi);
}

}  // namespace

/// Thermal CUDA launchers with private access to resident Field storage.
struct ThermalHooks {
  /**
   * \brief Check residency, shape and absence of output aliases for a set of inputs.
   * \param u State or derivative inputs.
   * \param out Outputs to check against the inputs.
   * \param shape Expected local shape.
   */
  static void validate_inputs(const ConstFields& u,
                              std::span<const std::reference_wrapper<Field<double>>> out,
                              const std::array<int, 3>& shape);
  /**
   * \brief Check the two state fields and all outputs before acquiring views.
   * \param u State inputs, in phi/H order.
   * \param out Outputs to validate.
   * \param shape Expected local shape.
   */
  static void validate(const ConstFields& u,
                       std::span<const std::reference_wrapper<Field<double>>> out,
                       const std::array<int, 3>& shape);
  /**
   * \brief Construct one companion with its own immutable parameter storage.
   * \param model CPU model to match.
   * \return Hooks for the exact ThermalPhaseField type, or no match.
   */
  static std::optional<CudaThermodynamics> build(const Model& model);
};

void ThermalHooks::validate_inputs(const ConstFields& u,
                                   std::span<const std::reference_wrapper<Field<double>>> out,
                                   const std::array<int, 3>& shape) {
  for (const auto& input : u) {
    FieldOps::check(input.get());
    if (input.get().shape3() != shape) throw std::invalid_argument("CUDA thermal: input shape");
    for (const auto& output : out)
      if (&input.get() == &output.get()) throw std::invalid_argument("CUDA thermal: input alias");
  }
}

void ThermalHooks::validate(const ConstFields& u,
                            std::span<const std::reference_wrapper<Field<double>>> out,
                            const std::array<int, 3>& shape) {
  if (u.size() != 2) throw std::invalid_argument("CUDA thermal: input count");
  validate_inputs(u, out, shape);
  for (std::size_t a = 0; a < out.size(); ++a) {
    auto& field = out[a].get();
    FieldOps::check(field);
    if (field.shape3() != shape) throw std::invalid_argument("CUDA thermal: output shape");
    for (std::size_t b = 0; b < a; ++b)
      if (&field == &out[b].get()) throw std::invalid_argument("CUDA thermal: output alias");
  }
}

std::optional<CudaThermodynamics> ThermalHooks::build(const Model& model) {
  if (typeid(model) != typeid(ThermalPhaseField)) return std::nullopt;
  const auto& thermal = static_cast<const ThermalPhaseField&>(model);
  const auto& q = thermal.params();
  const auto parameters = std::make_shared<const Parameters>(Parameters{
      q, thermal.reference_diffusivity(),
      {q.kappa, 0.0}, {q.stabilization, 0.0}});
  return CudaThermodynamics{
      1, parameters->kappa, parameters->stabilization, parameters,
      [](const void* context, int a, const Field<double>& k2,
           CudaThermodynamics::ComplexField& l, CudaThermodynamics::ComplexField& n) {
        if (a < 0 || a > 1) throw std::out_of_range("CUDA thermal: symbol field index");
        if (&l == &n || l.shape3() != k2.shape3() || n.shape3() != k2.shape3())
          throw std::invalid_argument("CUDA thermal: incompatible symbol fields");
        FieldOps::check(k2);
        FieldOps::check(l);
        FieldOps::check(n);
        const FieldOps::View::const_type squared = FieldOps::view(k2, true);
        const auto linear = FieldOps::view(l, false);
        const auto nonlinear = FieldOps::view(n, false);
        const auto& p = *static_cast<const Parameters*>(context);
        const double rate = a == 0 ? p.physics.L_phi * p.physics.kappa : p.reference;
        const Kokkos::Cuda exec;
        Kokkos::parallel_for("alouette_cuda_thermal_symbols", Range(exec, 0, k2.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          const double k = squared(i);
          // phi: L_phi kappa lap phi ; H: the reference diffusion -A lap H.
          // Both explicit terms are pointwise, so P = 1 for both.
          linear(i) = {-rate * k, 0.0};
          nonlinear(i) = {1.0, 0.0};
        });
        exec.fence();
        FieldOps::device_written(l);
        FieldOps::device_written(n);
      },
      nullptr,
      [](const void* context, const ConstFields& u, Field<double>& out) {
        const std::array outputs{std::ref(out)};
        validate(u, outputs, out.shape3());
        const double W = static_cast<const Parameters*>(context)->physics.W;
        const FieldOps::View::const_type phi = FieldOps::view(u[0].get(), true);
        const auto bulk = FieldOps::view(out, false);
        const Kokkos::Cuda exec;
        Kokkos::parallel_for("alouette_cuda_thermal_bulk", Range(exec, 0, out.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          const double v = phi(i);
          bulk(i) = W * v * v * (1.0 - v) * (1.0 - v);
        });
        exec.fence();
        FieldOps::device_written(out);
      },
      nullptr,
      [](const void* context, const std::string& name, const ConstFields& u, Field<double>& out) {
        if (name != "T" && name != "alpha") return false;
        const std::array outputs{std::ref(out)};
        validate(u, outputs, out.shape3());
        const auto p = static_cast<const Parameters*>(context)->physics;
        const bool want_T = name == "T";
        const FieldOps::View::const_type phi = FieldOps::view(u[0].get(), true);
        const FieldOps::View::const_type H = FieldOps::view(u[1].get(), true);
        const auto values = FieldOps::view(out, false);
        const Kokkos::Cuda exec;
        Kokkos::parallel_for("alouette_cuda_thermal_derived", Range(exec, 0, out.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          values(i) = want_T ? temperature(p, H(i), phi(i)) : conductivity(p, phi(i));
        });
        exec.fence();
        FieldOps::device_written(out);
        return true;
      },
      [](const void* context, const ConstFields& u, const ConstFields& grad,
         const ConstFields& lap, const Fields& out) {
        if (out.size() != 2) throw std::invalid_argument("CUDA thermal: density count");
        if (lap.size() != 2 || (grad.size() != 4 && grad.size() != 6))
          throw std::invalid_argument("CUDA thermal: derivative layout");
        const auto& first = out.front().get();
        validate(u, out, first.shape3());
        validate_inputs(grad, out, first.shape3());
        validate_inputs(lap, out, first.shape3());
        const auto& params = *static_cast<const Parameters*>(context);
        const auto p = params.physics;
        const double reference = params.reference;
        const FieldOps::View::const_type phi = FieldOps::view(u[0].get(), true);
        const FieldOps::View::const_type H = FieldOps::view(u[1].get(), true);
        const FieldOps::View::const_type lap_H = FieldOps::view(lap[1].get(), true);
        const auto n0 = FieldOps::view(out[0].get(), false);
        const auto n1 = FieldOps::view(out[1].get(), false);
        const Kokkos::Cuda exec;
        Kokkos::parallel_for("alouette_cuda_thermal_density3", Range(exec, 0, first.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          const double T = temperature(p, H(i), phi(i));
          n0(i) = -p.L_phi * dfdphi(p, phi(i), T);
          // The reference split's subtraction half: the implicit symbol acts on
          // H (not T), so H is the only correct field here.
          n1(i) = -reference * lap_H(i);
        });
        exec.fence();
        for (const auto& field : out) FieldOps::device_written(field.get());
      },
      [](const void* context, const ConstFields& u, const ConstFields& grad, Fields& J) {
        if ((grad.size() != 4 && grad.size() != 6) || J.size() != grad.size())
          throw std::invalid_argument("CUDA thermal: flux layout");
        const int dim = static_cast<int>(grad.size()) / 2;
        const auto& first = J.front().get();
        validate(u, J, first.shape3());
        validate_inputs(grad, J, first.shape3());
        const auto p = static_cast<const Parameters*>(context)->physics;
        const FieldOps::View::const_type phi = FieldOps::view(u[0].get(), true);
        Kokkos::Array<FieldOps::View::const_type, 6> gradients;
        for (std::size_t b = 0; b < grad.size(); ++b)
          gradients[b] = FieldOps::view(grad[b].get(), true);
        Kokkos::Array<FieldOps::View, 6> fluxes;
        for (std::size_t b = 0; b < J.size(); ++b) fluxes[b] = FieldOps::view(J[b].get(), false);
        const Kokkos::Cuda exec;
        Kokkos::parallel_for("alouette_cuda_thermal_flux", Range(exec, 0, first.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          const double v = phi(i);
          const double hp = interpolation_prime(v);
          const double alpha = conductivity(p, v);
          for (int c = 0; c < dim; ++c) {
            // J_H = alpha(phi) grad T, with grad T carried by the chain rule.
            const double gT = (gradients[dim + c](i) + p.latent * hp * gradients[c](i)) / p.cp;
            fluxes[c](i) = 0.0;
            fluxes[dim + c](i) = alpha * gT;
          }
        });
        exec.fence();
        for (const auto& field : J) FieldOps::device_written(field.get());
      },
  };
}

std::optional<CudaThermodynamics> cuda_handwritten(const Model& model) {
  if (auto hooks = ThermalHooks::build(model)) return hooks;
  // The fission-gas companion provides every hook its model declares: the
  // symbols, the bulk Helmholtz density, the pointwise density, the derived
  // fields and the inventory flux (has_flux() is true for the two inventory
  // fields, so the flux hook is required by the solver's preflight).
  if (auto hooks = cuda_fission_gas(model)) return hooks;
  // The pore-migration companion is complete for the frozen periodic problem
  // only: symbols, bulk, derivative-aware density, flux and the seven
  // non-affine derived names ("Theta" is not among them). Its factory refuses
  // the evolving-temperature, potential-primary and held-gradient modes, so
  // those variants stop at preflight instead of running a partial model.
  return cuda_pore_migration(model);
}

}  // namespace alouette::detail
