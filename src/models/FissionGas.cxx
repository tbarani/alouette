// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file FissionGas.cxx
 * \brief The fission-gas model: the assembly of the generated kernels into
 *        the framework's operator.
 * \author Tommaso Barani
 */
#include "alouette/models/FissionGas.h"
#include "models/DeviceThermodynamics.h"
#include "models/ModelKernelUtils.h"
#include "core/ExecSpace.h"
#include "core/FieldAccess.h"
#include "alouette/models/PhysicsIdentity.h"

#include <nlohmann/json.hpp>

#include "alouette/core/Collective.h"
#include "fission_gas_interpolation.h"
#include "fission_gas_thermodynamics.h"

#include <Kokkos_Core.hpp>
#include <Kokkos_MathematicalFunctions.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <utility>

namespace alouette {
namespace {

/// Kim et al.'s (2022) barrier coefficient m = (6 sigma_GB)/l, with
/// sigma_GB = 1.5 J/m^2 and l = 480 nm.
constexpr double kKimBarrierCoefficient = 1.875e7;   // J/m^3
/// Kim et al.'s gradient coefficient kappa = (3/4) sigma_GB l.
constexpr double kKimGradientCoefficient = 5.4e-7;   // J/m
/// Kim et al.'s grain-grain interaction coefficient.
constexpr double kKimGrainInteraction = 1.5;
/// Kim et al.'s bubble-grain interaction coefficient.
constexpr double kKimBubbleInteraction = 0.922;

/// Fixed capacity of one launcher's field-pointer tables.
inline constexpr std::size_t kMaxFields = FissionGas::max_phases + 2;

/// Largest derivative dimension a launcher may be handed (2D or 3D).
inline constexpr std::size_t kMaxComponents = 3;

static_assert(FissionGas::max_phases == fission_gas::device::kDeviceMaxPhases,
              "the device scratch and the model's phase capacity must agree");

/**
 * \brief Immutable scalar parameters a Kokkos launcher may copy by value.
 *
 * The Host-only surface (the manufactured-source callback) is deliberately
 * absent: a model that carries one is refused before the device companion is built.
 */
struct Parameters {
  int phases;
  double kappa;
  double mobility;
  double reference_gas;
  double reference_vacancy;
  FissionGasSpecies gas;
  FissionGasSpecies vacancy;
  double atomic_volume;
  double barrier_coeff;
  double diffusivity_gas;
  double diffusivity_vacancy;
  double production_gas;
  double production_vacancy;
};
static_assert(std::is_trivially_copyable_v<Parameters>);

/**
 * \brief Pack runtime scalar coefficients into a trivially copyable struct.
 * \param p Runtime FissionGas parameter struct.
 * \return Copyable scalar parameter pack.
 */
Parameters makeParameters(const FissionGasParams& p) {
  return Parameters{static_cast<int>(p.phases),
                    p.kappa,
                    p.mobility,
                    p.reference_diffusivity_gas,
                    p.reference_diffusivity_vacancy,
                    p.gas,
                    p.vacancy,
                    p.atomic_volume,
                    p.barrier_coeff,
                    p.diffusivity_gas,
                    p.diffusivity_vacancy,
                    p.production_gas,
                    p.production_vacancy};
}

/**
 * \brief Companion's owned per-instance state for device hooks.
 *
 * `kappa` and `stabilization` back the hook table's spans, so they must
 * outlive the hooks. `gamma` is the interaction table uploaded ONCE at
 * construction; every kernel that evaluates the pointwise composite reads it
 * through its device data pointer.
 */
struct Context {
  Parameters physics;
  std::array<double, kMaxFields> kappa{};
  std::array<double, kMaxFields> stabilization{};
#ifdef ALOUETTE_HAVE_GPU
  detail::RealView<detail::DeviceExec> gamma;
#endif
};

/**
 * \brief Acquire resident read-only views and populate POD state pointers.
 * \tparam Exec  Kokkos execution space (`HostExec` or `DeviceExec`).
 * \param state  Input state fields.
 * \param views  Host-side view array keeping allocations alive during the launch.
 * \return POD pointer table for the state fields.
 */
template <class Exec>
detail::CellPointers<kMaxFields> inputPointers(
    const ConstFields& state,
    std::array<detail::ConstRealView<Exec>, kMaxFields>& views) {
  detail::CellPointers<kMaxFields> pointers{};
  for (std::size_t a = 0; a < state.size(); ++a) {
    views[a] = detail::FieldAccess::view<Exec>(state[a].get(), true);
    pointers.state[a] = views[a].data();
  }
  return pointers;
}

/**
 * \brief Acquire resident writable views and populate POD output pointers.
 * \tparam Exec  Kokkos execution space (`HostExec` or `DeviceExec`).
 * \param out    Output fields.
 * \param views  Host-side view array keeping allocations alive during the launch.
 * \return POD pointer table for the output fields.
 */
template <class Exec>
detail::WritePointers<kMaxFields> outputPointers(
    const Fields& out,
    std::array<detail::RealView<Exec>, kMaxFields>& views) {
  detail::WritePointers<kMaxFields> pointers{};
  for (std::size_t a = 0; a < out.size(); ++a) {
    views[a] = detail::FieldAccess::view<Exec>(out[a].get(), false);
    pointers.values[a] = views[a].data();
  }
  return pointers;
}

/**
 * \brief Acquire resident views behind one flux launch's gradient and flux pointers.
 * \tparam Exec           Kokkos execution space (`HostExec` or `DeviceExec`).
 * \param grad            Input gradient fields (`n_fields * dim`).
 * \param flux            Output flux fields (`n_fields * dim`).
 * \param gradient_views  Host-side view array keeping gradient views alive.
 * \param flux_views      Host-side view array keeping active flux views alive.
 * \return POD pointer table for gradient inputs and active flux outputs.
 */
template <class Exec>
detail::FluxPointers<kMaxFields * kMaxComponents> fluxPointers(
    const ConstFields& grad, const Fields& flux,
    std::array<detail::ConstRealView<Exec>, kMaxFields * kMaxComponents>& gradient_views,
    std::array<detail::RealView<Exec>, kMaxFields * kMaxComponents>& flux_views) {
  detail::FluxPointers<kMaxFields * kMaxComponents> pointers{};
  // The flat index IS the `a * dim + c` index of the Field sets, so the kernel
  // reuses the index it computes for the fields themselves.
  for (std::size_t b = 0; b < grad.size(); ++b) {
    gradient_views[b] = detail::FieldAccess::view<Exec>(grad[b].get(), true);
    pointers.gradient[b] = gradient_views[b].data();
  }
  for (std::size_t b = 0; b < flux.size(); ++b) {
    if (flux[b].get().size() == 0) continue;
    flux_views[b] = detail::FieldAccess::view<Exec>(flux[b].get(), false);
    pointers.flux[b] = flux_views[b].data();
  }
  return pointers;
}

/**
 * \brief Evaluate the pointwise composite state and force at one cell.
 * \param physics    Immutable scalar parameters, copied by value.
 * \param gamma      Interaction table, `count x count`, in execution memory.
 * \param cells      Resident state pointers.
 * \param index      Flat cell index into the local slab.
 * \param composite  Output: composite state, untouched on refusal.
 * \param force      Output: order-parameter force, `count` entries.
 * \return False for any per-cell refusal; no exception crosses the kernel.
 */
KOKKOS_INLINE_FUNCTION bool evaluateCell(
    const Parameters& physics, const double* gamma,
    const detail::CellPointers<kMaxFields>& cells, std::size_t index,
    fission_gas::CompositeState& composite, double* force) {
  double eta[FissionGas::max_phases];
  double h_eta[FissionGas::max_phases];
  double dbarrier[FissionGas::max_phases];
  const int count = physics.phases;
  for (int p = 0; p < count; ++p) eta[p] = cells.state[p][index];
  const fission_gas::SpeciesParameters gas{
      physics.gas.curvature_matrix, physics.gas.curvature_bubble,
      physics.gas.equilibrium_matrix, physics.gas.equilibrium_bubble};
  const fission_gas::SpeciesParameters vacancy{
      physics.vacancy.curvature_matrix, physics.vacancy.curvature_bubble,
      physics.vacancy.equilibrium_matrix, physics.vacancy.equilibrium_bubble};
  return fission_gas::device::evaluateCompositeUnchecked(
      eta, static_cast<std::size_t>(count), gamma, physics.barrier_coeff, gas,
      vacancy, cells.state[count][index], cells.state[count + 1][index],
      physics.atomic_volume, composite, h_eta, dbarrier, force);
}

/**
 * \brief Translate a reduced cell-loop refusal status into an exception.
 *
 * When \p Collective is true (Host model entry points), the pointwise kernel
 * may refuse on ONE rank only, which would unwind that rank while its peers
 * walk into the next FFT collective (the measured F07 hang). The reduction
 * through core::collectiveFailure runs even when the local slab has zero
 * cells so every rank throws the exact same message before the next collective.
 * When \p Collective is false (rank-local device hooks), `failure > 0` throws
 * rank-locally after outputs are marked written.
 *
 * \tparam Collective     True for Host collective reduction; false for local device throw.
 * \param failure         Reduced failure flag (`> 0` iff at least one cell refused).
 * \param collective_what Operation description for the collective refusal message.
 * \param guard_comm      Communicator for collective reduction (ignored when `!Collective`).
 * \param device_message  Rank-local error message when `!Collective`.
 */
template <bool Collective>
void checkKernelFailure(int failure, const char* collective_what,
                          void* guard_comm, const char* device_message) {
  if constexpr (Collective) {
    const std::string refusal = core::collectiveFailure(
        failure <= 0,
        std::string("fission-gas: a cell was refused by the pointwise kernel (") +
            collective_what + ")",
        guard_comm);
    if (!refusal.empty()) {
      throw std::runtime_error(refusal);
    }
  } else {
    (void)collective_what;
    (void)guard_comm;
    if (failure > 0) {
      throw std::runtime_error(device_message);
    }
  }
}

/**
 * \brief Single-source Helmholtz bulk free-energy density kernel launcher.
 * \tparam Exec       Kokkos execution space (`HostExec` or `DeviceExec`).
 * \tparam Collective True for Host collective refusal; false for rank-local throw.
 * \param physics     Immutable scalar parameters.
 * \param gamma_ptr   Interaction table pointer in \p Exec memory.
 * \param state       Input state fields.
 * \param out         Output Helmholtz density field.
 * \param guard_comm  Communicator for collective failure reduction (Host).
 * \param prefix      Error prefix for input/output validation.
 */
template <class Exec, bool Collective>
void fissionGasBulk(const Parameters& physics, const double* gamma_ptr,
                      const ConstFields& state, Field<double>& out,
                      void* guard_comm, const char* prefix) {
  const std::array outputs{std::ref(out)};
  detail::validateModelStateAndOutputs<Exec>(
      state, static_cast<std::size_t>(physics.phases) + 2, outputs,
      out.shape3(), prefix);
  const std::size_t count = out.size();
  int failure = 0;
  if (count > 0) {
    std::array<detail::ConstRealView<Exec>, kMaxFields> state_views;
    const auto inputs = inputPointers<Exec>(state, state_views);
    detail::RealView<Exec> destination =
        detail::FieldAccess::view<Exec>(out, false);
    const Exec exec;
    Kokkos::parallel_reduce(
        "alouette_fission_gas_bulk",
        detail::RangePolicy<Exec>(exec, 0, count),
        KOKKOS_LAMBDA(std::size_t i, int& bad) {
          fission_gas::CompositeState composite{};
          double force[FissionGas::max_phases]{};
          if (!evaluateCell(physics, gamma_ptr, inputs, i, composite, force)) {
            bad = 1;
            return;
          }
          if (!Kokkos::isfinite(composite.helmholtz_density)) {
            bad = 1;
            return;
          }
          destination(i) = composite.helmholtz_density;
        },
        Kokkos::Max<int>(failure));
    exec.fence();
    detail::markModelOutputsWritten<Exec>(outputs);
  }
  // The HELMHOLTZ density, not the grand potential: the grand potential
  // is not monotone under this scheme, and the framework's lyapunov()
  // assembles the functional from this density and the gradient
  // coefficients.
  checkKernelFailure<Collective>(
      failure, "the Helmholtz density", guard_comm,
      "CUDA FissionGas: the Helmholtz density refused a cell (Q = 0 or a "
      "non-finite value)");
}

/**
 * \brief Single-source derived-field kernel launcher.
 * \tparam Exec       Kokkos execution space (`HostExec` or `DeviceExec`).
 * \tparam Collective True for Host collective refusal; false for rank-local throw.
 * \param physics     Immutable scalar parameters.
 * \param gamma_ptr   Interaction table pointer in \p Exec memory.
 * \param name        Requested derived field name.
 * \param state       Input state fields.
 * \param out         Output derived field.
 * \param guard_comm  Communicator for collective failure reduction (Host).
 * \param prefix      Error prefix for input/output validation.
 * \return True if \p name is provided by FissionGas; false otherwise.
 */
template <class Exec, bool Collective>
bool fissionGasDerived(const Parameters& physics, const double* gamma_ptr,
                         const std::string& name, const ConstFields& state,
                         Field<double>& out, void* guard_comm,
                         const char* prefix) {
  int kind = 0;
  if (name == "h") {
    kind = 1;
  } else if (name == "mu_g") {
    kind = 2;
  } else if (name == "chi_g") {
    kind = 3;
  } else if (name == "rho_g") {
    kind = 4;
  } else if (name == "mu_v") {
    kind = 5;
  } else if (name == "chi_v") {
    kind = 6;
  } else if (name == "rho_v") {
    kind = 7;
  } else {
    return false;
  }
  const int n_eta = physics.phases;
  const std::array outputs{std::ref(out)};
  detail::validateModelStateAndOutputs<Exec>(
      state, static_cast<std::size_t>(n_eta) + 2, outputs, out.shape3(),
      prefix);
  const std::size_t count = out.size();
  int failure = 0;
  if (count > 0) {
    std::array<detail::ConstRealView<Exec>, kMaxFields> state_views;
    const auto inputs = inputPointers<Exec>(state, state_views);
    detail::RealView<Exec> destination =
        detail::FieldAccess::view<Exec>(out, false);
    const Exec exec;
    Kokkos::parallel_reduce(
        "alouette_fission_gas_derived",
        detail::RangePolicy<Exec>(exec, 0, count),
        KOKKOS_LAMBDA(std::size_t i, int& bad) {
          fission_gas::CompositeState composite{};
          double force[FissionGas::max_phases]{};
          if (!evaluateCell(physics, gamma_ptr, inputs, i, composite, force)) {
            bad = 1;
            return;
          }
          double value = 0.0;
          switch (kind) {
            case 1: value = composite.h; break;
            case 2: value = composite.gas.mu; break;
            case 3: value = composite.gas.chi; break;
            case 4:
              value = inputs.state[n_eta][i] / physics.atomic_volume;
              break;
            case 5: value = composite.vacancy.mu; break;
            case 6: value = composite.vacancy.chi; break;
            default:
              value = inputs.state[n_eta + 1][i] / physics.atomic_volume;
              break;
          }
          if (!Kokkos::isfinite(value)) {
            bad = 1;
            return;
          }
          destination(i) = value;
        },
        Kokkos::Max<int>(failure));
    exec.fence();
    detail::markModelOutputsWritten<Exec>(outputs);
  }
  checkKernelFailure<Collective>(
      failure, "a derived field", guard_comm,
      "CUDA FissionGas: the derived field refused a cell (Q = 0 or a "
      "non-finite value)");
  return true;
}

/**
 * \brief Single-source explicit RHS density kernel launcher.
 * \tparam Exec       Kokkos execution space (`HostExec` or `DeviceExec`).
 * \tparam Collective True for Host collective refusal; false for rank-local throw.
 * \param physics     Immutable scalar parameters.
 * \param gamma_ptr   Interaction table pointer in \p Exec memory.
 * \param state       Input state fields.
 * \param grad        Gradient fields (not read, validated for shape/aliasing when non-empty).
 * \param lap         Laplacian fields (not read, validated for shape/aliasing when non-empty).
 * \param rates       Output explicit RHS density fields.
 * \param guard_comm  Communicator for collective failure reduction (Host).
 * \param prefix      Error prefix for input/output validation.
 */
template <class Exec, bool Collective>
void fissionGasExplicitRhs(const Parameters& physics, const double* gamma_ptr,
                              const ConstFields& state, const ConstFields& grad,
                              const ConstFields& lap, const Fields& rates,
                              void* guard_comm, const char* prefix) {
  const int n_eta = physics.phases;
  const std::size_t expected_u = static_cast<std::size_t>(n_eta) + 2;
  if (rates.size() != expected_u) {
    throw std::invalid_argument(std::string(prefix) + ": output count");
  }
  const auto shape = rates[0].get().shape3();
  detail::validateModelStateAndOutputs<Exec>(state, expected_u, rates, shape,
                                                 prefix);
  // The derivative fields are not READ by this family (every explicit term is
  // pointwise and transport belongs to the flux hook), but when supplied their
  // shapes, residency, and aliasing are still validated.
  detail::validateModelInputs<Exec>(grad, rates, shape, prefix);
  detail::validateModelInputs<Exec>(lap, rates, shape, prefix);
  const std::size_t count = rates[0].get().size();
  int failure = 0;
  if (count > 0) {
    std::array<detail::ConstRealView<Exec>, kMaxFields> state_views;
    std::array<detail::RealView<Exec>, kMaxFields> rate_views;
    const auto inputs = inputPointers<Exec>(state, state_views);
    const auto outputs = outputPointers<Exec>(rates, rate_views);
    const Exec exec;
    Kokkos::parallel_reduce(
        "alouette_fission_gas_density",
        detail::RangePolicy<Exec>(exec, 0, count),
        KOKKOS_LAMBDA(std::size_t i, int& bad) {
          fission_gas::CompositeState composite{};
          double force[FissionGas::max_phases]{};
          if (!evaluateCell(physics, gamma_ptr, inputs, i, composite, force)) {
            bad = 1;
            return;
          }
          // The order parameter: the barrier's partial plus the switching
          // derivative times the grand-potential gap, at FIXED chemical potential.
          for (int p = 0; p < n_eta; ++p) {
            const double value = -physics.mobility * force[p];
            if (!Kokkos::isfinite(value)) {
              bad = 1;
              return;
            }
            outputs.values[p][i] = value;
          }
          // The inventory fields: the PRODUCTION only, switched by the matrix
          // weight. The transport is in the flux.
          const double production = physics.atomic_volume * (1.0 - composite.h);
          const double gas = physics.production_gas * production;
          const double vacancy = physics.production_vacancy * production;
          if (!Kokkos::isfinite(gas) || !Kokkos::isfinite(vacancy)) {
            bad = 1;
            return;
          }
          outputs.values[n_eta][i] = gas;
          outputs.values[n_eta + 1][i] = vacancy;
        },
        Kokkos::Max<int>(failure));
    exec.fence();
    detail::markModelOutputsWritten<Exec>(rates);
  }
  checkKernelFailure<Collective>(
      failure, "the order-parameter force", guard_comm,
      "CUDA FissionGas: the density refused a cell (Q = 0 or a "
      "non-finite value)");
}

/**
 * \brief Single-source inventory flux-density kernel launcher.
 * \tparam Exec       Kokkos execution space (`HostExec` or `DeviceExec`).
 * \tparam Collective True for Host collective refusal; false for rank-local throw.
 * \tparam Recovered  False: raw-gradient flux -- `grad mu` rebuilt by the chain
 *                    rule on the given gradients. True: recovered-potential flux
 *                    -- `state` is the FULL stage state and `grad` carries the
 *                    recovered potentials' filtered spectral gradients in the
 *                    inventory fields' slots; the grad_h loop is skipped.
 * \param physics     Immutable scalar parameters.
 * \param gamma_ptr   Interaction table pointer in \p Exec memory (RESIDENT when
 *                    Exec is DeviceExec -- never a host pointer).
 * \param state       Input state fields.
 * \param grad        Input gradient fields (`n_fields * dim`).
 * \param J           Output flux fields (`n_fields * dim`).
 * \param guard_comm  Communicator for collective failure reduction (Host).
 * \param prefix      Error prefix for input/output validation.
 */
template <class Exec, bool Collective, bool Recovered = false>
void fissionGasFlux(const Parameters& physics, const double* gamma_ptr,
                      const ConstFields& state, const ConstFields& grad,
                      Fields& J, void* guard_comm, const char* prefix) {
  const int n_eta = physics.phases;
  const std::size_t expected_u = static_cast<std::size_t>(n_eta) + 2;
  if (state.size() != expected_u) {
    throw std::invalid_argument(std::string(prefix) + ": input count");
  }
  const auto shape = state[0].get().shape3();
  // The FULL `n_fields * dim` set arrives (Model::fluxDensity), indexed
  // `a * dim + c`; the count and shapes fix the dimension.
  const int dim = detail::validateModelFluxSlabs<Exec>(
      state, expected_u, grad, J, shape, static_cast<std::size_t>(n_eta),
      prefix);
  const std::size_t count = state[0].get().size();
  int failure = 0;
  if (count > 0) {
    std::array<detail::ConstRealView<Exec>, kMaxFields> state_views;
    std::array<detail::ConstRealView<Exec>, kMaxFields * kMaxComponents>
        gradient_views;
    std::array<detail::RealView<Exec>, kMaxFields * kMaxComponents> flux_views;
    const auto inputs = inputPointers<Exec>(state, state_views);
    const auto pointers =
        fluxPointers<Exec>(grad, J, gradient_views, flux_views);
    const Exec exec;
    // The cell loop is OUTER and the axis loop is INNER, the opposite of the
    // thermal model: the switching weight, its partials and the two species
    // states do not depend on the axis, so they are computed once per cell.
    Kokkos::parallel_reduce(
        "alouette_fission_gas_flux",
        detail::RangePolicy<Exec>(exec, 0, count),
        KOKKOS_LAMBDA(std::size_t i, int& bad) {
          double eta[FissionGas::max_phases];
          double h_eta[FissionGas::max_phases];
          double dbarrier[FissionGas::max_phases];
          for (int p = 0; p < n_eta; ++p) eta[p] = inputs.state[p][i];
          fission_gas::InterpolationState interpolation{};
          if (!fission_gas::device::evaluateInterpolationUnchecked(
                  eta, static_cast<std::size_t>(n_eta), gamma_ptr,
                  physics.barrier_coeff, interpolation, h_eta, dbarrier)) {
            bad = 1;
            return;
          }
          const double c_gas = inputs.state[n_eta][i];
          const double c_vacancy = inputs.state[n_eta + 1][i];
          fission_gas::SpeciesState gas_state{};
          fission_gas::SpeciesState vacancy_state{};
          if (!fission_gas::device::evaluateSpecies(
                  interpolation.h, c_gas, physics.atomic_volume,
                  physics.gas.curvature_matrix, physics.gas.curvature_bubble,
                  physics.gas.equilibrium_matrix,
                  physics.gas.equilibrium_bubble, gas_state) ||
              !fission_gas::device::evaluateSpecies(
                  interpolation.h, c_vacancy, physics.atomic_volume,
                  physics.vacancy.curvature_matrix,
                  physics.vacancy.curvature_bubble,
                  physics.vacancy.equilibrium_matrix,
                  physics.vacancy.equilibrium_bubble, vacancy_state)) {
            bad = 1;
            return;
          }
          // grad h = sum_p h_eta_p grad eta_p, per axis, computed once: it does
          // not depend on the species. Skipped on the recovered path, where the
          // potential gradient arrives ready-made in the inventory slots.
          double grad_h[kMaxComponents] = {0.0, 0.0, 0.0};
          // NVCC forbids first capture of dim and pointers inside if constexpr.
          if (!Recovered) {
            for (int axis = 0; axis < dim; ++axis) {
              double sum = 0.0;
              for (int p = 0; p < n_eta; ++p) {
                sum += h_eta[p] *
                       pointers.gradient[static_cast<std::size_t>(p * dim + axis)]
                                        [i];
              }
              grad_h[axis] = sum;
            }
          }
          for (int which = 0; which < 2; ++which) {
            const int field = n_eta + which;
            const fission_gas::SpeciesState& species =
                which == 0 ? gas_state : vacancy_state;
            const double diffusivity = which == 0 ? physics.diffusivity_gas
                                                  : physics.diffusivity_vacancy;
            for (int axis = 0; axis < dim; ++axis) {
              const std::size_t b =
                  static_cast<std::size_t>(field * dim + axis);
              // The inventory slot carries the recovered potential's filtered
              // spectral gradient on the recovered path, and the field's own raw
              // gradient otherwise.
              double grad_mu = pointers.gradient[b][i];
              if (!Recovered) {
                // The chain rule at fixed c: grad mu = muC grad c + mu_h grad h.
                grad_mu = species.muC * grad_mu + species.mu_h * grad_h[axis];
              }
              // The reference diffusivity is NOT part of the physical flux:
              // its implicit -D_ref k^2 symbol is compensated exactly on ALL
              // modes through the ExactLinearCompensation capability, outside
              // the dealiasing filter. Riding the filtered flux instead would
              // leave the rejected modes decaying spuriously.
              const double value = physics.atomic_volume * diffusivity *
                                   species.chi * grad_mu;
              if (!Kokkos::isfinite(value)) {
                bad = 1;
                return;
              }
              pointers.flux[b][i] = value;
            }
          }
        },
        Kokkos::Max<int>(failure));
    exec.fence();
    // Only the two inventory fields declare hasFlux(); non-opting slabs keep
    // their zero placeholders and are left untouched.
    detail::markActiveFluxWritten<Exec>(J);
  }
  checkKernelFailure<Collective>(
      failure, "the inventory flux", guard_comm,
      "CUDA FissionGas: the inventory flux refused a cell (Q = 0 or a "
      "non-finite value)");
}

#ifdef ALOUETTE_HAVE_GPU
/**
 * \brief Populate diagonal linear and nonlinear spectral symbols on Device.
 * \param physics Immutable scalar parameters.
 * \param a       Field index in `0..phases+1`.
 * \param k2      Resident squared-wavenumber field.
 * \param l       Output linear symbol field.
 * \param n       Output nonlinear symbol field.
 */
void fissionGasDeviceSymbols(
    const Parameters& physics, int a, const Field<double>& k2,
    detail::DeviceThermodynamics::ComplexField& l,
    detail::DeviceThermodynamics::ComplexField& n) {
  const int n_eta = physics.phases;
  if (a < 0 || a > n_eta + 1) {
    throw std::out_of_range("CUDA FissionGas: symbol field index");
  }
  if (&l == &n || l.shape3() != k2.shape3() || n.shape3() != k2.shape3()) {
    throw std::invalid_argument("CUDA FissionGas: incompatible symbol fields");
  }
  detail::FieldAccess::check<detail::DeviceExec>(k2);
  detail::FieldAccess::check<detail::DeviceExec>(l);
  detail::FieldAccess::check<detail::DeviceExec>(n);
  const std::size_t count = k2.size();
  if (count > 0) {
    const detail::ConstRealView<detail::DeviceExec> squared =
        detail::FieldAccess::view<detail::DeviceExec>(k2, true);
    const auto linear = detail::FieldAccess::view<detail::DeviceExec>(l, false);
    const auto nonlinear =
        detail::FieldAccess::view<detail::DeviceExec>(n, false);
    // The rate is precomputed on the Host: the kernel captures this scalar
    // only, never a reference to the Context.
    const double rate =
        a < n_eta ? physics.mobility * physics.kappa
                  : (a == n_eta ? physics.reference_gas
                                : physics.reference_vacancy);
    const detail::DeviceExec exec;
    Kokkos::parallel_for(
        "alouette_cuda_fission_gas_symbols",
        detail::RangePolicy<detail::DeviceExec>(exec, 0, count),
        KOKKOS_LAMBDA(std::size_t i) {
          const double k = squared(i);
          // Every field's explicit term is a pointwise density, so P = 1.
          linear(i) = Kokkos::complex<double>(-rate * k, 0.0);
          nonlinear(i) = Kokkos::complex<double>(1.0, 0.0);
        });
    exec.fence();
    detail::FieldAccess::markWritten<detail::DeviceExec>(l);
    detail::FieldAccess::markWritten<detail::DeviceExec>(n);
  }
}
#endif

}  // namespace

void* FissionGas::guardComm() const {
  // At CALL TIME, on purpose: an un-set model must resolve exactly what the
  // pre-plumb code read, at the same point, so the default path is unchanged.
  return (mpi_comm_ != nullptr) ? mpi_comm_ : Runtime::mpiComm();
}

void FissionGas::setMpiComm(void* mpi_comm) { mpi_comm_ = mpi_comm; }

FissionGasParams FissionGas::kimParameters(std::size_t grains) {
  if (grains == 0) {
    throw std::invalid_argument(
        "FissionGas::kimParameters: at least one grain is required");
  }
  const std::size_t phases = grains + 1;  // the grains and the bubble
  FissionGasParams params;
  params.phases = phases;
  params.barrier_coeff = kKimBarrierCoefficient;
  params.kappa = kKimGradientCoefficient;
  // Kim's Table 1: the bubble equilibrates at c_g = 0.454 and c_v = 0.546
  // (the Vac-Xe edge), and the matrix values are exp(-3 eV/kT), represented
  // here by the small-concentration stand-in 0 (the stage-1 fixtures' choice,
  // recorded in the plan). The FACTORY sets them explicitly: the struct
  // defaults cannot express "different for the two species", and a vacancy
  // bubble value of 0.454 silently changes the Gibbs-Thomson closure by 10%.
  params.gas = {2.57e9, 9.0e10, 0.0, 0.454};
  params.vacancy = {2.57e9, 9.0e10, 0.0, 0.546};
  params.interaction.assign(phases * phases, 0.0);
  for (std::size_t i = 0; i < phases; ++i) {
    for (std::size_t j = i + 1; j < phases; ++j) {
      const double value = (i == 0 || j == 0) ? kKimBubbleInteraction
                                               : kKimGrainInteraction;
      params.interaction[i * phases + j] = value;
      params.interaction[j * phases + i] = value;
    }
  }
  return params;
}

FissionGas::FissionGas(FissionGasParams params) : p_(std::move(params)) {
  phases_ = p_.phases;
  if (phases_ < 2) {
    throw std::invalid_argument(
        "FissionGas: at least two order parameters are required (the bubble "
        "and one grain)");
  }
  if (phases_ > max_phases) {
    throw std::invalid_argument(
        "FissionGas: the number of order parameters exceeds the model's "
        "compile-time cap");
  }
  if (p_.interaction.size() != phases_ * phases_) {
    throw std::invalid_argument(
        "FissionGas: the interaction table must be count x count");
  }
  if (p_.atomic_volume <= 0.0 || !std::isfinite(p_.atomic_volume)) {
    throw std::invalid_argument(
        "FissionGas: the atomic volume must be positive and finite");
  }
  if (p_.mobility < 0.0 || !std::isfinite(p_.mobility)) {
    throw std::invalid_argument(
        "FissionGas: the mobility must be non-negative and finite");
  }
  if (p_.diffusivity_gas < 0.0 || p_.diffusivity_vacancy < 0.0 ||
      p_.reference_diffusivity_gas < 0.0 ||
      p_.reference_diffusivity_vacancy < 0.0) {
    throw std::invalid_argument(
        "FissionGas: the diffusivities must be non-negative");
  }
  if (!std::isfinite(p_.stabilization) || !std::isfinite(p_.production_gas) ||
      !std::isfinite(p_.production_vacancy) ||
      !std::isfinite(p_.diffusivity_gas) ||
      !std::isfinite(p_.diffusivity_vacancy) ||
      !std::isfinite(p_.reference_diffusivity_gas) ||
      !std::isfinite(p_.reference_diffusivity_vacancy)) {
    throw std::invalid_argument("FissionGas: a parameter is not finite");
  }
  if (!std::isfinite(p_.barrier_coeff) || p_.barrier_coeff < 0.0) {
    throw std::invalid_argument(
        "FissionGas: the barrier coefficient must be non-negative and "
        "finite");
  }
  if (!std::isfinite(p_.kappa) || p_.kappa < 0.0) {
    throw std::invalid_argument(
        "FissionGas: the gradient coefficient must be non-negative and "
        "finite");
  }
  for (const double value : p_.interaction) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument(
          "FissionGas: the interaction table must be finite");
    }
  }
  // The table's SYMMETRY and its ZERO DIAGONAL are validated here, not at
  // the first step: a transposed or mis-indexed pair is a CONFIGURATION
  // error, and reporting it as a per-cell refusal would misdescribe it.
  for (std::size_t i = 0; i < phases_; ++i) {
    if (p_.interaction[i * phases_ + i] != 0.0) {
      throw std::invalid_argument(
          "FissionGas: the interaction table must have a zero diagonal");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (p_.interaction[i * phases_ + j] != p_.interaction[j * phases_ + i]) {
        throw std::invalid_argument(
            "FissionGas: the interaction table must be symmetric");
      }
    }
  }
  if (p_.gas.curvature_matrix <= 0.0 || p_.gas.curvature_bubble <= 0.0 ||
      p_.vacancy.curvature_matrix <= 0.0 ||
      p_.vacancy.curvature_bubble <= 0.0) {
    throw std::invalid_argument(
        "FissionGas: the species curvatures must be positive");
  }
}

int FissionGas::nNonconserved() const {
  return static_cast<int>(phases_);
}

int FissionGas::nConserved() const { return 2; }

bool FissionGas::needsGradients() const { return true; }

void FissionGas::linearSymbol(int field, const SpectralGrid2D& grid,
                                Field<std::complex<double>>& L) const {
  const int n_eta = nNonconserved();
  Runtime::forEach3d(L.extent(0), L.extent(1), L.extent(2),
                       [&](Index3D ijk) {
                         const double k2 = grid.ksq(ijk.i, ijk.j, ijk.k);
                         double s = 0.0;
                         if (field < n_eta) {
                           // The order parameter: L kappa lap eta_i.
                           s = -p_.mobility * p_.kappa * k2;
                         } else if (field == n_eta) {
                           // The gas inventory: the reference diffusion.
                           s = -p_.reference_diffusivity_gas * k2;
                         } else if (field == n_eta + 1) {
                           s = -p_.reference_diffusivity_vacancy * k2;
                         }
                         L.host(ijk.i, ijk.j, ijk.k) =
                             std::complex<double>(s, 0.0);
                       });
}

void FissionGas::nonlinearSymbol(int field, const SpectralGrid2D&,
                                  Field<std::complex<double>>& P) const {
  // Every field carries its whole explicit term as a pointwise density, so
  // no symbol is applied to it: the order parameters' force is local, and
  // the inventory fields' transport is in the flux.
  (void)field;
  Runtime::forEach3d(P.extent(0), P.extent(1), P.extent(2),
                       [&](Index3D ijk) {
                         P.host(ijk.i, ijk.j, ijk.k) =
                             std::complex<double>(1.0, 0.0);
                       });
}

double FissionGas::stabilization(int field) const {
  // The inventory fields need none: their stiff part is the reference
  // diffusion, which is already implicit in the linear symbol.
  return field < nNonconserved() ? p_.stabilization : 0.0;
}

double FissionGas::gradientCoeff(int field) const {
  // The inventory fields carry no gradient energy: their transport is a
  // diffusion of the species, and the interface energy belongs to the
  // order parameters.
  return field < nNonconserved() ? p_.kappa : 0.0;
}

bool FissionGas::conservesMass(int field) const {
  return field >= nNonconserved();
}

bool FissionGas::hasFlux(int field) const {
  // The two inventory fields carry their transport as a flux divergence; the
  // order parameters' transport is local.
  return field >= nNonconserved();
}

double FissionGas::exactLinearCoefficient(int field) const {
  // The inventory fields' implicit symbol carries -D_ref k^2 (linearSymbol);
  // the integrator adds the matching +D_ref k^2 uhat on ALL modes, outside
  // the dealiasing filter, so the reference split cancels exactly on every
  // mode -- the rejected 2/3-rule and Nyquist modes included. The order
  // parameters carry no reference term.
  const int n_eta = nNonconserved();
  if (field == n_eta) {
    return p_.reference_diffusivity_gas;
  }
  if (field == n_eta + 1) {
    return p_.reference_diffusivity_vacancy;
  }
  return 0.0;
}

std::string FissionGas::fluxPotentialName(int field) const {
  const int n_eta = nNonconserved();
  if (field == n_eta) {
    return "mu_g";
  }
  if (field == n_eta + 1) {
    return "mu_v";
  }
  return "";
}

void FissionGas::recoveredFluxDensity(const ConstFields& full_state,
                                      const ConstFields& potential_grad,
                                      Fields& J) const {
  // Host only: on Device the integrator routes the flux through the model's
  // device flux hook, which shares this kernel with Recovered = true and the
  // RESIDENT interaction table (deviceFissionGas) -- a host pointer captured
  // here would be an illegal device access.
  fissionGasFlux<detail::HostExec, true, true>(
      makeParameters(p_), p_.interaction.data(), full_state, potential_grad, J,
      guardComm(), "FissionGas::recoveredFluxDensity");
}

void FissionGas::explicitRhs(const ConstFields& u, const Fields& N) const {
  (void)u;
  (void)N;
  throw std::logic_error(
      "FissionGas: the framework called the derivative-free explicitRhs, "
      "but needsGradients() is true");
}

void FissionGas::explicitRhs(const ConstFields& u, const FieldDerivatives& d,
                              const Fields& N) const {
  fissionGasExplicitRhs<detail::HostExec, true>(
      makeParameters(p_), p_.interaction.data(), u, d.grad, d.lap, N,
      guardComm(), "FissionGas::explicitRhs");
}

void FissionGas::fluxDensity(const ConstFields& u, const FieldDerivatives& d,
                               Fields& J) const {
  fissionGasFlux<detail::HostExec, true>(
      makeParameters(p_), p_.interaction.data(), u, d.grad, J, guardComm(),
      "FissionGas::fluxDensity");
}

void FissionGas::bulkDensity(const ConstFields& u, Field<double>& out) const {
  fissionGasBulk<detail::HostExec, true>(
      makeParameters(p_), p_.interaction.data(), u, out, guardComm(),
      "FissionGas::bulkDensity");
}

bool FissionGas::derivedField(const std::string& name, const ConstFields& u,
                                Field<double>& out) const {
  if (name != "h" && name != "mu_g" && name != "chi_g" && name != "rho_g" &&
      name != "mu_v" && name != "chi_v" && name != "rho_v") {
    return false;
  }
  // The kernel below indexes u[p] for every phase and u[n_eta] /
  // u[n_eta + 1] for the species; a shorter vector is out-of-bounds (the
  // 2026-11-09 audit, A04). The caller validates this too; the model
  // refuses it at entry as defence in depth. The check is identical on every
  // rank (the solver's field count is global), so it cannot strand a peer.
  if (u.size() != static_cast<std::size_t>(nFields())) {
    throw std::invalid_argument(
        "FissionGas::derivedField: expected " +
        std::to_string(nFields()) + " field(s), got " +
        std::to_string(u.size()));
  }
  return fissionGasDerived<detail::HostExec, true>(
      makeParameters(p_), p_.interaction.data(), name, u, out, guardComm(),
      "FissionGas::derivedField");
}

std::string FissionGas::name() const { return "fission_gas"; }

std::string FissionGas::physicsDefinition() const {
  if (p_.manufactured_source) {
    throw std::logic_error("FissionGas physics identity: manufactured_source callback "
                           "cannot be verified for checkpoint restart");
  }
  const auto species = [](const FissionGasSpecies& s) {
    return nlohmann::json{{"curvatureMatrix", s.curvature_matrix},
        {"curvatureBubble", s.curvature_bubble},
        {"equilibriumMatrix", s.equilibrium_matrix},
        {"equilibriumBubble", s.equilibrium_bubble}};
  };
  return canonicalPhysicsDefinition(nlohmann::json{
      // v2: the reference-diffusivity compensation moved out of the
      // dealiased flux into the exact all-modes linear term (the
      // ExactLinearCompensation capability). The in-band scheme is unchanged,
      // but the rejected modes no longer decay, so a v1 checkpoint must be
      // REFUSED rather than silently resumed with different semantics.
      // v3: the inventory flux uses the filtered spectral gradient of the
      // species potential RECOVERED FROM THE FULL STAGE STATE
      // (RecoveredPotentialFlux) instead of the chain rule on band-limited
      // inputs, so a raw uniform-mu equilibrium is preserved exactly; the
      // in-band discretisation changes, so a v2 checkpoint must be REFUSED too.
      {"name", name()}, {"formulation", "fission_gas_inventory_flux_scalar_barrier_v3"},
      {"field_layout", "bubble_then_grains_then_gas_vacancy_site_fractions"},
      {"parameters", {
          {"phases", p_.phases}, {"barrierCoeff", p_.barrier_coeff},
          {"kappa", p_.kappa}, {"interaction", p_.interaction},
          {"mobility", p_.mobility}, {"stabilization", p_.stabilization},
          {"atomicVolume", p_.atomic_volume}, {"gas", species(p_.gas)},
          {"vacancy", species(p_.vacancy)}, {"diffusivity_gas", p_.diffusivity_gas},
          {"diffusivity_vacancy", p_.diffusivity_vacancy},
          {"reference_diffusivity_gas", p_.reference_diffusivity_gas},
          {"reference_diffusivity_vacancy", p_.reference_diffusivity_vacancy},
          {"production_gas", p_.production_gas},
          {"production_vacancy", p_.production_vacancy}}}}.dump());
}

bool FissionGas::hasSource() const {
  return static_cast<bool>(p_.manufactured_source);
}

void FissionGas::source(int field, const SpectralGrid2D& grid, double t,
                         Field<double>& out) const {
  if (!p_.manufactured_source) {
    return;
  }
  Runtime::forEach3d(out.extent(0), out.extent(1), out.extent(2),
                       [&](Index3D ijk) {
                         const double x = grid.dx * (grid.ox0 + ijk.i);
                         const double y = grid.dy * (grid.oy0 + ijk.j);
                         const double z = grid.dz * (grid.oz0 + ijk.k);
                         double value = 0.0;
                         if (!p_.manufactured_source(field, x, y, z, t, value)) {
                           value = 0.0;  // the callback does not provide it
                         }
                         out.host(ijk.i, ijk.j, ijk.k) = value;
                       });
}

#ifdef ALOUETTE_HAVE_GPU
namespace detail {

std::optional<DeviceThermodynamics> deviceFissionGas(const Model& model) {
  if (typeid(model) != typeid(FissionGas)) return std::nullopt;
  const auto& fission = static_cast<const FissionGas&>(model);
  const auto& q = fission.params();
  if (q.manufactured_source) {
    throw std::invalid_argument(
        "CUDA FissionGas: a manufactured (MMS) source callback is Host-only and "
        "has no device companion");
  }
  if (q.interaction.size() != q.phases * q.phases) {
    throw std::invalid_argument("CUDA FissionGas: interaction table size");
  }
  if (q.phases < 2 ||
      q.phases > static_cast<std::size_t>(FissionGas::max_phases)) {
    throw std::invalid_argument(
        "CUDA FissionGas: the phase count must lie in [2, max_phases]");
  }

  const auto n_eta = static_cast<int>(q.phases);
  auto owned = std::make_shared<Context>();
  owned->physics = makeParameters(q);
  // Only the model's own fields carry a coefficient: the two inventory
  // fields keep the zero metadata the framework assigns them, and the hook
  // table's spans stop at the last real field.
  for (std::size_t a = 0; a < q.phases; ++a) {
    owned->kappa[a] = q.kappa;
    owned->stabilization[a] = q.stabilization;
  }
  owned->gamma = RealView<DeviceExec>(
      "alouette_device_fission_gas_gamma", q.phases * q.phases);
  auto mirror = Kokkos::create_mirror_view(owned->gamma);
  for (std::size_t i = 0; i < q.phases * q.phases; ++i) {
    mirror(i) = q.interaction[i];
  }
  Kokkos::deep_copy(owned->gamma, mirror);

  const std::shared_ptr<const void> parameters = owned;
  const std::span<const double> kappa{owned->kappa.data(),
                                      static_cast<std::size_t>(n_eta) + 2};
  const std::span<const double> stabilization{
      owned->stabilization.data(), static_cast<std::size_t>(n_eta) + 2};
  return DeviceThermodynamics{
      n_eta,
      kappa,
      stabilization,
      parameters,
      [](const void* context, int a, const Field<double>& k2,
         DeviceThermodynamics::ComplexField& l,
         DeviceThermodynamics::ComplexField& n) {
        const auto& c = *static_cast<const Context*>(context);
        fissionGasDeviceSymbols(c.physics, a, k2, l, n);
      },
      nullptr,  // derivative-free density: the model needs gradients
      [](const void* context, const ConstFields& state, Field<double>& out) {
        const auto& c = *static_cast<const Context*>(context);
        fissionGasBulk<DeviceExec, false>(
            c.physics, c.gamma.data(), state, out, nullptr,
            "CUDA FissionGas: the Helmholtz density");
      },
      nullptr,  // manufactured source: Host-only, refused at build
      [](const void* context, const std::string& name, const ConstFields& state,
         Field<double>& out) {
        const auto& c = *static_cast<const Context*>(context);
        return fissionGasDerived<DeviceExec, false>(
            c.physics, c.gamma.data(), name, state, out, nullptr,
            "CUDA FissionGas: a derived field");
      },
      [](const void* context, const ConstFields& state, const ConstFields& grad,
         const ConstFields& lap, const Fields& rates) {
        const auto& c = *static_cast<const Context*>(context);
        fissionGasExplicitRhs<DeviceExec, false>(
            c.physics, c.gamma.data(), state, grad, lap, rates, nullptr,
            "CUDA FissionGas: the density");
      },
      [](const void* context, const ConstFields& state, const ConstFields& grad,
         Fields& J) {
        const auto& c = *static_cast<const Context*>(context);
        // Recovered-potential semantics: state is the FULL stage state and grad
        // carries the recovered potentials' filtered spectral gradients in the
        // inventory slots; the interaction table is the RESIDENT copy.
        fissionGasFlux<DeviceExec, false, true>(
            c.physics, c.gamma.data(), state, grad, J, nullptr,
            "CUDA FissionGas: the recovered-potential inventory flux");
      },
      true,
  };
}

}  // namespace detail
#endif

}  // namespace alouette
