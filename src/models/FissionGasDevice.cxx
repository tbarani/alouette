// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file FissionGasDevice.cxx
 * \brief Portable Kokkos device hooks for FissionGas.
 * \author Tommaso Barani
 */
#include "DeviceThermodynamics.h"

#include "alouette/models/FissionGas.h"
#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"

#include "fission_gas_interpolation.h"

#include <array>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>

#include <Kokkos_Core.hpp>

namespace alouette::detail {
namespace {

using Range = RangePolicy<DeviceExec>;

/**
 * \brief The immutable scalar parameters a device launcher may copy by value.
 *
 * The Host-only surface (the manufactured-source callback) is deliberately
 * absent: a model that carries one is refused before this is built.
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

/// The resident Kokkos views the launchers hold alive across a launch.
using DeviceView = RealView<DeviceExec>;

/// The fixed capacity of one launcher's field-pointer tables.
inline constexpr std::size_t kMaxFields = FissionGas::max_phases + 2;

static_assert(FissionGas::max_phases == fission_gas::device::kDeviceMaxPhases,
              "the device scratch and the model's phase capacity must agree");

/**
 * \brief The raw resident state pointers one launcher reads, by value.
 *
 * The views that keep these allocations alive are held on the Host for the
 * whole launch; the kernel sees only plain addresses, so no view bookkeeping
 * runs per cell.
 */
struct CellPointers {
  const double* state[kMaxFields]{};
};
static_assert(std::is_trivially_copyable_v<CellPointers>);

/// The raw resident output pointers one launcher writes, by value.
struct WritePointers {
  double* values[kMaxFields]{};
};
static_assert(std::is_trivially_copyable_v<WritePointers>);

/// The largest derivative dimension a launcher may be handed (2D or 3D).
inline constexpr std::size_t kMaxComponents = 3;

/**
 * \brief The raw resident pointers one flux launcher reads and writes, by value.
 *
 * A flux hook receives the FULL `n_fields * dim` derivative and flux sets in
 * the `a * dim + c` layout, so the tables have to carry `kMaxFields *
 * kMaxComponents` entries rather than one per field. Entries are stored at
 * their own packed index `a * dim + c`, which is exactly the `ConstFields`
 * index the kernel already computes, so no re-stride is needed per cell.
 */
struct FluxPointers {
  const double* gradient[kMaxFields * kMaxComponents]{};
  double* flux[kMaxFields * kMaxComponents]{};
};
static_assert(std::is_trivially_copyable_v<FluxPointers>);

/**
 * \brief Evaluate the pointwise composite state and force at one cell.
 * \param physics The immutable scalar parameters, copied by value.
 * \param gamma The interaction table, count x count, in device memory.
 * \param cells The resident state pointers.
 * \param index The flat cell index into the local slab.
 * \param composite Output: the composite state, untouched on refusal.
 * \param force Output: the order-parameter force, count entries.
 * \return False for any per-cell refusal; no exception crosses the kernel.
 */
KOKKOS_INLINE_FUNCTION bool evaluate_cell(
    const Parameters& physics, const double* gamma, const CellPointers& cells,
    std::size_t index, fission_gas::CompositeState& composite,
    double* force) {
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
  return fission_gas::device::evaluate_composite_unchecked(
      eta, static_cast<std::size_t>(count), gamma, physics.barrier_coeff, gas,
      vacancy, cells.state[count][index], cells.state[count + 1][index],
      physics.atomic_volume, composite, h_eta, dbarrier, force);
}

/**
 * \brief The companion's owned per-instance state.
 *
 * `kappa` and `stabilization` back the hook table's spans, so they must
 * outlive the hooks. `gamma` is the interaction table uploaded ONCE at
 * construction; every kernel that evaluates the pointwise composite reads it
 * through a captured view handle.
 */
struct Context {
  Parameters physics;
  std::array<double, FissionGas::max_phases + 2> kappa{};
  std::array<double, FissionGas::max_phases + 2> stabilization{};
  RealView<DeviceExec> gamma;
};

}  // namespace

/// Fission-gas CUDA launchers with private access to resident Field storage.
struct FissionHooks {
  /**
   * \brief Construct one companion with its own immutable parameter storage.
   * \param model CPU model to match.
   * \return Hooks for the exact FissionGas type, or no match.
   * \throws std::invalid_argument For a model carrying a manufactured (MMS)
   *         source callback, which has no device representation, or for a
   *         phase count outside the device capacity.
   */
  static std::optional<CudaThermodynamics> build(const Model& model);

 private:
  /// Validate the state vector, its residency and its shape.
  static void require_state(const ConstFields& state, int phases,
                            const char* what);
  /// Validate one writable output against the read state.
  static void require_output(Field<double>& out, const ConstFields& state,
                             const char* what);
  /// Validate derivative-aware outputs, the derivatives and aliasing.
  static void require_outputs(const Fields& out, const ConstFields& state,
                              const ConstFields& grad, const ConstFields& lap,
                              const char* what);
  /// Validate the flux set, its gradients and aliasing; return the dimension.
  static int require_flux(const ConstFields& state, const ConstFields& grad,
                          const Fields& flux, int phases, const char* what);
  /// Acquire the resident views that keep the state alive during the launch.
  static CellPointers input_pointers(
      const ConstFields& state, std::array<DeviceView, kMaxFields>& views);
  /// Acquire the resident views that carry the outputs during the launch.
  static WritePointers output_pointers(
      const Fields& out, std::array<DeviceView, kMaxFields>& views);
  /// Acquire the resident views behind one flux launch's pointers.
  static FluxPointers flux_pointers(
      const ConstFields& grad, const Fields& flux,
      std::array<DeviceView, kMaxFields * kMaxComponents>& gradient_views,
      std::array<DeviceView, kMaxFields * kMaxComponents>& flux_views);
};

void FissionHooks::require_state(const ConstFields& state, int phases,
                                 const char* what) {
  if (state.size() != static_cast<std::size_t>(phases) + 2)
    throw std::invalid_argument(
        std::string("CUDA FissionGas: ") + what +
        " expects the order parameters followed by the two inventory fields");
  const auto shape = state[0].get().shape3();
  for (const auto& field : state) {
    FieldAccess::check<DeviceExec>(field.get());
    if (field.get().shape3() != shape)
      throw std::invalid_argument(std::string("CUDA FissionGas: ") + what +
                                  " received mismatched field shapes");
  }
}

void FissionHooks::require_output(Field<double>& out, const ConstFields& state,
                                  const char* what) {
  FieldAccess::check<DeviceExec>(out);
  if (out.shape3() != state[0].get().shape3())
    throw std::invalid_argument(std::string("CUDA FissionGas: ") + what +
                                " output shape");
  for (const auto& field : state)
    if (&field.get() == &out)
      throw std::invalid_argument(std::string("CUDA FissionGas: ") + what +
                                  " output aliases an input");
}

void FissionHooks::require_outputs(const Fields& out, const ConstFields& state,
                                   const ConstFields& grad,
                                   const ConstFields& lap, const char* what) {
  if (out.size() != state.size())
    throw std::invalid_argument(std::string("CUDA FissionGas: ") + what +
                                " expects one output per field");
  const auto shape = state[0].get().shape3();
  // The derivative fields are not READ by this family (every explicit term is
  // pointwise), but a shape disagreement would still mean the caller built the
  // derivative set for another slab.
  for (const auto& field : grad)
    if (field.get().shape3() != shape)
      throw std::invalid_argument(std::string("CUDA FissionGas: ") + what +
                                  " received a gradient field of another shape");
  for (const auto& field : lap)
    if (field.get().shape3() != shape)
      throw std::invalid_argument(std::string("CUDA FissionGas: ") + what +
                                  " received a Laplacian of another shape");
  for (std::size_t a = 0; a < out.size(); ++a) {
    Field<double>& field = out[a].get();
    FieldAccess::check<DeviceExec>(field);
    if (field.shape3() != shape)
      throw std::invalid_argument(std::string("CUDA FissionGas: ") + what +
                                  " output shape");
    for (const auto& input : state)
      if (&input.get() == &field)
        throw std::invalid_argument(std::string("CUDA FissionGas: ") + what +
                                    " output aliases the state");
    for (const auto& input : grad)
      if (&input.get() == &field)
        throw std::invalid_argument(std::string("CUDA FissionGas: ") + what +
                                    " output aliases a gradient");
    for (const auto& input : lap)
      if (&input.get() == &field)
        throw std::invalid_argument(std::string("CUDA FissionGas: ") + what +
                                    " output aliases a Laplacian");
    for (std::size_t b = 0; b < a; ++b)
      if (&out[b].get() == &field)
        throw std::invalid_argument(std::string("CUDA FissionGas: ") + what +
                                    " outputs alias one another");
  }
}

int FissionHooks::require_flux(const ConstFields& state, const ConstFields& grad,
                               const Fields& flux, int phases, const char* what) {
  require_state(state, phases, what);
  const std::size_t nf = static_cast<std::size_t>(phases) + 2;
  // The flux contract is the FULL `n_fields * dim` set, indexed `a * dim + c`
  // (Model::flux_density), so the count fixes the dimension: a set matching
  // neither 2D nor 3D was built for another slab and is refused rather than
  // misinterpreted.
  if (grad.size() != flux.size() || grad.size() % nf != 0)
    throw std::invalid_argument(std::string("CUDA FissionGas: ") + what +
                                " expects one flux and one gradient per field "
                                "and axis");
  const int dim = static_cast<int>(grad.size() / nf);
  if (dim != 2 && dim != 3)
    throw std::invalid_argument(std::string("CUDA FissionGas: ") + what +
                                " expects 2D or 3D derivatives");
  const auto shape = state[0].get().shape3();
  for (const auto& field : grad) {
    FieldAccess::check<DeviceExec>(field.get());
    if (field.get().shape3() != shape)
      throw std::invalid_argument(std::string("CUDA FissionGas: ") + what +
                                  " received a gradient field of another shape");
  }
  const std::size_t active_start =
      static_cast<std::size_t>(phases) * static_cast<std::size_t>(dim);
  constexpr std::array<int, 3> empty_shape{0, 0, 0};
  for (std::size_t a = 0; a < flux.size(); ++a) {
    Field<double>& field = flux[a].get();
    FieldAccess::check<DeviceExec>(field);
    const bool active = a >= active_start;
    if (active ? (field.shape3() != shape)
               : (field.shape3() != shape && field.shape3() != empty_shape))
      throw std::invalid_argument(std::string("CUDA FissionGas: ") + what +
                                  " output shape");
    for (const auto& input : state)
      if (&input.get() == &field)
        throw std::invalid_argument(std::string("CUDA FissionGas: ") + what +
                                    " output aliases the state");
    for (const auto& input : grad)
      if (&input.get() == &field)
        throw std::invalid_argument(std::string("CUDA FissionGas: ") + what +
                                    " output aliases a gradient");
    for (std::size_t b = 0; b < a; ++b)
      if (&flux[b].get() == &field)
        throw std::invalid_argument(std::string("CUDA FissionGas: ") + what +
                                    " outputs alias one another");
  }
  return dim;
}

CellPointers FissionHooks::input_pointers(
    const ConstFields& state, std::array<DeviceView, kMaxFields>& views) {
  CellPointers pointers{};
  for (std::size_t a = 0; a < state.size(); ++a) {
    views[a] = FieldAccess::view<DeviceExec>(state[a].get(), true);
    pointers.state[a] = views[a].data();
  }
  return pointers;
}

WritePointers FissionHooks::output_pointers(
    const Fields& out, std::array<DeviceView, kMaxFields>& views) {
  WritePointers pointers{};
  for (std::size_t a = 0; a < out.size(); ++a) {
    views[a] = FieldAccess::view<DeviceExec>(out[a].get(), false);
    pointers.values[a] = views[a].data();
  }
  return pointers;
}

FluxPointers FissionHooks::flux_pointers(
    const ConstFields& grad, const Fields& flux,
    std::array<DeviceView, kMaxFields * kMaxComponents>& gradient_views,
    std::array<DeviceView, kMaxFields * kMaxComponents>& flux_views) {
  FluxPointers pointers{};
  // The flat index IS the `a * dim + c` index of the Field sets, so the kernel
  // reuses the index it computes for the fields themselves.
  for (std::size_t b = 0; b < grad.size(); ++b) {
    gradient_views[b] = FieldAccess::view<DeviceExec>(grad[b].get(), true);
    pointers.gradient[b] = gradient_views[b].data();
  }
  for (std::size_t b = 0; b < flux.size(); ++b) {
    if (flux[b].get().size() == 0) continue;
    flux_views[b] = FieldAccess::view<DeviceExec>(flux[b].get(), false);
    pointers.flux[b] = flux_views[b].data();
  }
  return pointers;
}

std::optional<CudaThermodynamics> FissionHooks::build(const Model& model) {
  if (typeid(model) != typeid(FissionGas)) return std::nullopt;
  const auto& fission = static_cast<const FissionGas&>(model);
  const auto& q = fission.params();
  if (q.manufactured_source)
    throw std::invalid_argument(
        "CUDA FissionGas: a manufactured (MMS) source callback is Host-only and "
        "has no device companion");
  if (q.interaction.size() != q.phases * q.phases)
    throw std::invalid_argument("CUDA FissionGas: interaction table size");

  if (q.phases < 2 ||
      q.phases > static_cast<std::size_t>(FissionGas::max_phases))
    throw std::invalid_argument(
        "CUDA FissionGas: the phase count must lie in [2, max_phases]");

  const auto n_eta = static_cast<int>(q.phases);
  auto owned = std::make_shared<Context>();
  owned->physics = Parameters{n_eta,
                              q.kappa,
                              q.mobility,
                              q.reference_diffusivity_gas,
                              q.reference_diffusivity_vacancy,
                              q.gas,
                              q.vacancy,
                              q.atomic_volume,
                              q.barrier_coeff,
                              q.diffusivity_gas,
                              q.diffusivity_vacancy,
                              q.production_gas,
                              q.production_vacancy};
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
  for (std::size_t i = 0; i < q.phases * q.phases; ++i) mirror(i) = q.interaction[i];
  Kokkos::deep_copy(owned->gamma, mirror);

  const std::shared_ptr<const void> parameters = owned;
  // The spans must stop at the last real field: the two inventory slots keep
  // their zero metadata.
  const std::span<const double> kappa{owned->kappa.data(),
                                      static_cast<std::size_t>(n_eta) + 2};
  const std::span<const double> stabilization{
      owned->stabilization.data(), static_cast<std::size_t>(n_eta) + 2};
  return CudaThermodynamics{
      n_eta, kappa, stabilization, parameters,
      [](const void* context, int a, const Field<double>& k2,
         CudaThermodynamics::ComplexField& l, CudaThermodynamics::ComplexField& n) {
        const auto& c = *static_cast<const Context*>(context);
        const int n_eta = c.physics.phases;
        if (a < 0 || a > n_eta + 1)
          throw std::out_of_range("CUDA FissionGas: symbol field index");
        if (&l == &n || l.shape3() != k2.shape3() || n.shape3() != k2.shape3())
          throw std::invalid_argument("CUDA FissionGas: incompatible symbol fields");
        FieldAccess::check<DeviceExec>(k2);
        FieldAccess::check<DeviceExec>(l);
        FieldAccess::check<DeviceExec>(n);
        const ConstRealView<DeviceExec> squared = FieldAccess::view<DeviceExec>(k2, true);
        const auto linear = FieldAccess::view<DeviceExec>(l, false);
        const auto nonlinear = FieldAccess::view<DeviceExec>(n, false);
        // The rate is precomputed on the Host: the kernel captures this scalar
        // only, never a reference to the Context.
        const double rate =
            a < n_eta ? c.physics.mobility * c.physics.kappa
                      : (a == n_eta ? c.physics.reference_gas : c.physics.reference_vacancy);
        const DeviceExec exec;
        Kokkos::parallel_for("alouette_cuda_fission_gas_symbols", Range(exec, 0, k2.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          const double k = squared(i);
          // Every field's explicit term is a pointwise density, so P = 1.
          linear(i) = Kokkos::complex<double>(-rate * k, 0.0);
          nonlinear(i) = Kokkos::complex<double>(1.0, 0.0);
        });
        exec.fence();
        FieldAccess::mark_written<DeviceExec>(l);
        FieldAccess::mark_written<DeviceExec>(n);
      },
      nullptr,  // derivative-free density: the model needs gradients
      [](const void* context, const ConstFields& state, Field<double>& out) {
        const auto& c = *static_cast<const Context*>(context);
        const Parameters physics = c.physics;
        const auto gamma = c.gamma;
        require_state(state, physics.phases, "the Helmholtz density");
        require_output(out, state, "the Helmholtz density");
        std::array<DeviceView, kMaxFields> state_views;
        const CellPointers inputs = input_pointers(state, state_views);
        DeviceView destination = FieldAccess::view<DeviceExec>(out, false);
        const std::size_t count = out.size();
        const DeviceExec exec;
        int failure = 0;
        Kokkos::parallel_reduce(
            "alouette_cuda_fission_gas_bulk", Range(exec, 0, count),
            KOKKOS_LAMBDA(std::size_t i, int& bad) {
          fission_gas::CompositeState composite{};
          double force[FissionGas::max_phases]{};
          if (!evaluate_cell(physics, gamma.data(), inputs, i, composite,
                             force)) {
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
        FieldAccess::mark_written<DeviceExec>(out);
        if (failure > 0)
          throw std::runtime_error(
              "CUDA FissionGas: the Helmholtz density refused a cell (Q = 0 "
              "or a non-finite value)");
      },
      nullptr,  // manufactured source: Host-only, refused at build
      [](const void* context, const std::string& name, const ConstFields& state,
         Field<double>& out) {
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
        const auto& c = *static_cast<const Context*>(context);
        const Parameters physics = c.physics;
        const auto gamma = c.gamma;
        const int n_eta = physics.phases;
        require_state(state, n_eta, "a derived field");
        require_output(out, state, "a derived field");
        std::array<DeviceView, kMaxFields> state_views;
        const CellPointers inputs = input_pointers(state, state_views);
        DeviceView destination = FieldAccess::view<DeviceExec>(out, false);
        const std::size_t count = out.size();
        const DeviceExec exec;
        int failure = 0;
        Kokkos::parallel_reduce(
            "alouette_cuda_fission_gas_derived", Range(exec, 0, count),
            KOKKOS_LAMBDA(std::size_t i, int& bad) {
          fission_gas::CompositeState composite{};
          double force[FissionGas::max_phases]{};
          if (!evaluate_cell(physics, gamma.data(), inputs, i, composite,
                             force)) {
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
        FieldAccess::mark_written<DeviceExec>(out);
        if (failure > 0)
          throw std::runtime_error(
              "CUDA FissionGas: the derived field refused a cell (Q = 0 or a "
              "non-finite value)");
        return true;
      },
      [](const void* context, const ConstFields& state, const ConstFields& grad,
         const ConstFields& lap, const Fields& rates) {
        const auto& c = *static_cast<const Context*>(context);
        const Parameters physics = c.physics;
        const auto gamma = c.gamma;
        const int n_eta = physics.phases;
        require_state(state, n_eta, "the density");
        require_outputs(rates, state, grad, lap, "the density");
        // The derivative fields are deliberately not read: every explicit term
        // is pointwise (the transport belongs to the flux hook), exactly as on
        // the Host. Their shapes and any aliasing were still refused above.
        std::array<DeviceView, kMaxFields> state_views;
        std::array<DeviceView, kMaxFields> rate_views;
        const CellPointers inputs = input_pointers(state, state_views);
        const WritePointers outputs = output_pointers(rates, rate_views);
        const std::size_t count = state[0].get().size();
        const DeviceExec exec;
        int failure = 0;
        Kokkos::parallel_reduce(
            "alouette_cuda_fission_gas_density", Range(exec, 0, count),
            KOKKOS_LAMBDA(std::size_t i, int& bad) {
          fission_gas::CompositeState composite{};
          double force[FissionGas::max_phases]{};
          if (!evaluate_cell(physics, gamma.data(), inputs, i, composite,
                             force)) {
            bad = 1;
            return;
          }
          for (int p = 0; p < n_eta; ++p) {
            const double value = -physics.mobility * force[p];
            if (!Kokkos::isfinite(value)) {
              bad = 1;
              return;
            }
            outputs.values[p][i] = value;
          }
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
        for (std::size_t a = 0; a < rates.size(); ++a)
          FieldAccess::mark_written<DeviceExec>(rates[a].get());
        if (failure > 0)
          throw std::runtime_error(
              "CUDA FissionGas: the density refused a cell (Q = 0 or a "
              "non-finite value)");
      },
      [](const void* context, const ConstFields& state, const ConstFields& grad,
         Fields& J) {
        const auto& c = *static_cast<const Context*>(context);
        const Parameters physics = c.physics;
        const auto gamma = c.gamma;
        const int n_eta = physics.phases;
        // The FULL `n_fields * dim` set arrives (Model::flux_density), indexed
        // `a * dim + c`; the count and the shapes fix the dimension.
        const int dim = require_flux(state, grad, J, n_eta, "the inventory flux");
        std::array<DeviceView, kMaxFields> state_views;
        std::array<DeviceView, kMaxFields * kMaxComponents> gradient_views;
        std::array<DeviceView, kMaxFields * kMaxComponents> flux_views;
        const CellPointers inputs = input_pointers(state, state_views);
        const FluxPointers pointers =
            flux_pointers(grad, J, gradient_views, flux_views);
        const std::size_t count = state[0].get().size();
        const DeviceExec exec;
        int failure = 0;
        Kokkos::parallel_reduce(
            "alouette_cuda_fission_gas_flux", Range(exec, 0, count),
            KOKKOS_LAMBDA(std::size_t i, int& bad) {
          // The same pointwise algebra as FissionGas::flux_density: the
          // switching weight, its partials and the two species states are
          // axis-independent, so they are evaluated ONCE per cell and the
          // chain rule is applied per axis afterwards.
          double eta[FissionGas::max_phases];
          double h_eta[FissionGas::max_phases];
          double dbarrier[FissionGas::max_phases];
          for (int p = 0; p < n_eta; ++p) eta[p] = inputs.state[p][i];
          fission_gas::InterpolationState interpolation{};
          if (!fission_gas::device::evaluate_interpolation_unchecked(
                  eta, static_cast<std::size_t>(n_eta), gamma.data(),
                  physics.barrier_coeff, interpolation, h_eta, dbarrier)) {
            bad = 1;
            return;
          }
          const double c_gas = inputs.state[n_eta][i];
          const double c_vacancy = inputs.state[n_eta + 1][i];
          fission_gas::SpeciesState gas_state{};
          fission_gas::SpeciesState vacancy_state{};
          if (!fission_gas::device::evaluate_species(
                  interpolation.h, c_gas, physics.atomic_volume,
                  physics.gas.curvature_matrix, physics.gas.curvature_bubble,
                  physics.gas.equilibrium_matrix,
                  physics.gas.equilibrium_bubble, gas_state) ||
              !fission_gas::device::evaluate_species(
                  interpolation.h, c_vacancy, physics.atomic_volume,
                  physics.vacancy.curvature_matrix,
                  physics.vacancy.curvature_bubble,
                  physics.vacancy.equilibrium_matrix,
                  physics.vacancy.equilibrium_bubble, vacancy_state)) {
            bad = 1;
            return;
          }
          // grad h = sum_p h_eta_p grad eta_p, per axis, computed once: it does
          // not depend on the species.
          double grad_h[kMaxComponents] = {0.0, 0.0, 0.0};
          for (int axis = 0; axis < dim; ++axis) {
            double sum = 0.0;
            for (int p = 0; p < n_eta; ++p) {
              sum += h_eta[p] *
                     pointers.gradient[static_cast<std::size_t>(p * dim + axis)][i];
            }
            grad_h[axis] = sum;
          }
          for (int which = 0; which < 2; ++which) {
            const int field = n_eta + which;
            const fission_gas::SpeciesState& species =
                which == 0 ? gas_state : vacancy_state;
            const double diffusivity = which == 0 ? physics.diffusivity_gas
                                                  : physics.diffusivity_vacancy;
            const double reference = which == 0 ? physics.reference_gas
                                                : physics.reference_vacancy;
            for (int axis = 0; axis < dim; ++axis) {
              const std::size_t b =
                  static_cast<std::size_t>(field * dim + axis);
              const double grad_c = pointers.gradient[b][i];
              // The chain rule at fixed c: grad mu = mu_c grad c + mu_h grad h.
              const double grad_mu =
                  species.mu_c * grad_c + species.mu_h * grad_h[axis];
              const double value = physics.atomic_volume * diffusivity *
                                       species.chi * grad_mu -
                                   reference * grad_c;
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
        // Only the two inventory fields declare has_flux(); the order
        // parameters' slabs keep the zeros the integrator gave them and are
        // never read, exactly as on the Host, so they are left untouched.
        for (int which = 0; which < 2; ++which) {
          for (int axis = 0; axis < dim; ++axis) {
            FieldAccess::mark_written<DeviceExec>(
                J[static_cast<std::size_t>((n_eta + which) * dim + axis)].get());
          }
        }
        if (failure > 0)
          throw std::runtime_error(
              "CUDA FissionGas: the inventory flux refused a cell (Q = 0 or a "
              "non-finite value)");
      }};
}

std::optional<DeviceThermodynamics> device_fission_gas(const Model& model) {
  return FissionHooks::build(model);
}

}  // namespace alouette::detail
