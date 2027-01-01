// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file SpectralAssembly.cxx
 * \brief Implementation of P2 equation recipes, `SpectralModel`, and portable
 *        Host/Device kernels for assembled spectral systems.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"

#include "core/ExecSpace.h"
#include "core/FieldAccess.h"
#include "equations/KernelDescriptors.h"
#include "assembly/SpectralDeviceHooks.h"
#include "alouette/equations/Recipes.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"
#include "alouette/models/ThermalPhaseField.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace {

constexpr double kZero = 0.0;
constexpr double kOne = 1.0;

/**
 * \brief Extend an input pack with each requested derived slab exactly once.
 * \tparam Exec Selected execution space.
 * \param exprs Topologically ordered descriptors.
 * \param mask Dependency closure to evaluate.
 * \param shape Real input slab defining shape and residency.
 * \param pack Input pointers, extended in place.
 * \param scratch Reusable slabs, including empty placeholders for unused slots.
 */
template <class Exec>
void materializeDerived(const std::vector<detail::BoundScalarExprPod>& exprs,
                        unsigned mask, const Field<double>& shape,
                        detail::ConstFieldPack& pack, std::vector<Field<double>>& scratch,
                        const std::vector<detail::BulkLawPod>& bulk_laws) {
  if (mask == 0) {
    return;
  }
  if (scratch.empty()) {
    scratch.reserve(exprs.size());
    for (std::size_t i = 0; i < exprs.size(); ++i) {
      const bool live = (mask & (1u << i)) != 0;
      scratch.emplace_back("equation_derived_" + std::to_string(i),
                           live ? shape.extent(0) : 0, live ? shape.extent(1) : 0,
                           live ? shape.extent(2) : 0, shape.residency());
    }
  }
  for (std::size_t i = 0; i < exprs.size(); ++i) {
    if ((mask & (1u << i)) == 0) {
      continue;
    }
    const auto expr = exprs[i];
    auto view = detail::FieldAccess::view<Exec>(scratch[i], false);
    if (expr.eval_kind ==
        detail::LocalTermEvalKind::GrandPotentialChemicalPotential) {
      const auto law = bulk_laws.at(static_cast<std::size_t>(expr.bulk_law_idx));
      const int sum_slot = expr.n_vars > 0 ? expr.field_idx[0] : -1;
      Kokkos::parallel_for(
          "alouette::assembly::evalGpMu",
          detail::RangePolicy<Exec>(0, shape.size()),
          KOKKOS_LAMBDA(const std::size_t cell) {
            view(cell) = sum_slot >= 0
                             ? law.evalGpMu(pack, cell, pack.ptrs[sum_slot][cell])
                             : law.evalGpMu(pack, cell);
          });
    } else if (expr.eval_kind ==
               detail::LocalTermEvalKind::GrandPotentialSwitchDenominator) {
      const auto law = bulk_laws.at(static_cast<std::size_t>(expr.bulk_law_idx));
      Kokkos::parallel_for(
          "alouette::assembly::evalGpDenominator",
          detail::RangePolicy<Exec>(0, shape.size()),
          KOKKOS_LAMBDA(const std::size_t cell) {
            view(cell) = law.evalGpDenominator(pack, cell);
          });
    } else if (expr.eval_kind ==
               detail::LocalTermEvalKind::GrandPotentialWeightedOmega) {
      const auto law = bulk_laws.at(static_cast<std::size_t>(expr.bulk_law_idx));
      const int mu_slot = expr.field_idx[0];
      const int sum_slot = expr.field_idx[1];
      Kokkos::parallel_for(
          "alouette::assembly::evalGpWeightedOmega",
          detail::RangePolicy<Exec>(0, shape.size()),
          KOKKOS_LAMBDA(const std::size_t cell) {
            view(cell) = law.evalGpWeightedOmega(
                pack, cell, pack.ptrs[mu_slot][cell], pack.ptrs[sum_slot][cell]);
          });
    } else {
      Kokkos::parallel_for(
          "alouette::assembly::evalDerived", detail::RangePolicy<Exec>(0, shape.size()),
          KOKKOS_LAMBDA(const std::size_t cell) { view(cell) = expr.eval(pack, cell); });
    }
    Exec().fence();
    detail::FieldAccess::markWritten<Exec>(scratch[i]);
    pack.ptrs[kMaxEquationFields + i] = view.data();
  }
}

/**
 * \brief Select the constant multiplier when no density group is allocated.
 * \param data Resolved equation plan.
 * \param field Canonical slot, possibly a frozen input.
 * \return Identity for variable GP composition, zero otherwise.
 */
double ungroupedMultiplier(const detail::ResolvedSystemData& data, int field) {
  const int index = data.slot_to_eq_index[field];
  if (index >= 0) {
    for (const auto& term : data.equations[index].rhs) {
      if (term.kind == ContributionKind::GrandPotentialVariableComposition) {
        return kOne;
      }
    }
  }
  return kZero;
}

/**
 * \brief Portable symbol filler writing `L` and `P` from resident `k^2`.
 * \tparam Exec Execution space (`HostExec` or `DeviceExec`).
 * \param data  Resolved linear symbols and multiplier groups.
 * \param field Canonical slot index.
 * \param k2    Squared wavenumber slab in `Exec`'s memory space.
 * \param L     Output linear symbol spectrum.
 * \param P     Optional single-group multiplier; null for grouped solver setup.
 */
template <class Exec>
void fillAssembledSymbols(const detail::ResolvedSystemData& data, int field,
                          const Field<double>& k2,
                          Field<std::complex<double>>& L,
                          Field<std::complex<double>>* P) {
  const auto& pack = data.linear_pack;
  if (field < 0 || field >= pack.n_fields) {
    throw std::out_of_range(
        "fillAssembledSymbols: field index out of range");
  }
  const std::size_t n = k2.size();
  if (L.shape3() != k2.shape3() || (P && P->shape3() != k2.shape3())) {
    throw std::invalid_argument(
        "fillAssembledSymbols: L, P, and k2 extents must match");
  }
  if (P && &L == P) {
    throw std::invalid_argument(
        "fillAssembledSymbols: L and P must not alias");
  }
  const bool write_multiplier = P != nullptr;
  const int count = data.slot_group_count[field];
  if (write_multiplier && count > 1) {
    throw std::logic_error("multiple density multiplier groups require grouped execution");
  }
  double offset = write_multiplier && count == 0 ? ungroupedMultiplier(data, field) : kZero;
  double slope = 0.0;
  if (write_multiplier && count == 1) {
    const auto& group = data.reaction_groups[data.slot_group_offset[field]];
    offset = group.const_factor;
    slope = group.k2_factor;
  }
  const auto k2_v = detail::FieldAccess::view<Exec>(k2, true);
  auto l_s = detail::FieldAccess::complexSpan<Exec>(L, false);
  auto p_s = P ? detail::FieldAccess::complexSpan<Exec>(*P, false) : l_s;
  const auto spec = pack.fields[field];

  Kokkos::parallel_for(
      "alouette::assembly::fillAssembledSymbols",
      detail::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(const std::size_t idx) {
        const double q = k2_v(idx);
        const double l_val = spec.frozen ? 0.0 : spec.coeff_k2 * q + spec.coeff_k4 * q * q;
        l_s.store(idx, Kokkos::complex<double>(l_val, 0.0));
        if (write_multiplier) {
          p_s.store(idx, Kokkos::complex<double>(offset + slope * q, 0.0));
        }
      });
  Exec().fence();
  detail::FieldAccess::markWritten<Exec>(L);
  if (P) {
    detail::FieldAccess::markWritten<Exec>(*P);
  }
}

/// \param error Reduced validation code.
/// \return Host-readable text for a reduced GP validation error.
const char* gpValidationReason(detail::GpValidationError error) noexcept {
  switch (error) {
    case detail::GpValidationError::None:
      return "no error";
    case detail::GpValidationError::NonfiniteState:
      return "non-finite GP field state";
    case detail::GpValidationError::SwitchDenominator:
      return "multi-OP GP switch denominator must be finite and > 1e-30";
    case detail::GpValidationError::EffectiveChi:
      return "GP effective chi must be positive and finite";
    case detail::GpValidationError::ChemicalPotential:
      return "GP effective chemical potential must be finite";
    case detail::GpValidationError::EffectiveMobility:
      return "GP effective mobility must be non-negative and finite";
    case detail::GpValidationError::WeightedOmega:
      return "GP weighted phase omega must be finite";
  }
  return "unknown GP validation error";
}

/**
 * \brief Reduce GP validation over all cells, then throw on the host.
 * \tparam Exec     Selected execution space.
 * \param bulk_laws Lowered bulk-law table.
 * \param u        Field pointer pack accessible from `Exec`.
 */
template <class Exec>
void validateAssembledGpStates(const std::vector<detail::BulkLawPod>& bulk_laws,
                               const detail::ConstFieldPack& u) {
  for (std::size_t law_idx = 0; law_idx < bulk_laws.size(); ++law_idx) {
    const auto law = bulk_laws[law_idx];
    if (law.kind != BulkEnergyKind::GrandPotentialParabolic) {
      continue;
    }
    int error = 0;
    Kokkos::parallel_reduce(
        "alouette::assembly::validateGpStates",
        detail::RangePolicy<Exec>(0, u.n_cells),
        KOKKOS_LAMBDA(const std::size_t cell, int& local_error) {
          const int current =
              static_cast<int>(law.evalGpValidationError(u, cell));
          if (current > local_error) {
            local_error = current;
          }
        },
        Kokkos::Max<int>(error));
    Exec().fence();
    if (error != static_cast<int>(detail::GpValidationError::None)) {
      throw std::invalid_argument(
          "GP bulk law " + std::to_string(law_idx) + ": " +
          gpValidationReason(static_cast<detail::GpValidationError>(error)));
    }
  }
}

/**
 * \brief Portable density evaluator zeroing evolved outputs and summing groups.
 * \tparam Exec Execution space (`HostExec` or `DeviceExec`).
 * \param data Immutable lowered system payload.
 * \param u    Read-only real field snapshot in canonical slot order.
 * \param N    Writable real-space densities in canonical slot order.
 */
template <class Exec>
void evalAssembledDensities(const detail::ResolvedSystemData& data,
                            const ConstFields& u, const Fields& N) {
  const std::size_t nf = data.fields.size();
  if (u.size() != nf || N.size() != nf) {
    throw std::invalid_argument(
        "evalAssembledDensities: field count mismatch");
  }
  if (nf == 0) {
    return;
  }
  const auto shape = u[0].get().shape3();
  const std::size_t n_cells = u[0].get().size();
  detail::ConstFieldPack u_pack{};
  u_pack.n_fields = static_cast<int>(nf);
  u_pack.n_cells = n_cells;

  for (std::size_t a = 0; a < nf; ++a) {
    if (u[a].get().shape3() != shape || N[a].get().shape3() != shape) {
      throw std::invalid_argument(
          "evalAssembledDensities: all field extents must match");
    }
    if (!data.fields[a].isFrozen()) {
      for (std::size_t b = 0; b < nf; ++b) {
        if (&N[a].get() == &u[b].get()) {
          throw std::invalid_argument(
              "evalAssembledDensities: output aliases input");
        }
      }
      for (std::size_t b = 0; b < a; ++b) {
        if (!data.fields[b].isFrozen() && &N[a].get() == &N[b].get()) {
          throw std::invalid_argument(
              "evalAssembledDensities: duplicate output alias");
        }
      }
    }
  }
  for (std::size_t a = 0; a < nf; ++a) {
    const auto uv = detail::FieldAccess::view<Exec>(u[a].get(), true);
    u_pack.ptrs[a] = uv.data();
  }

  std::vector<Field<double>> scratch;
  materializeDerived<Exec>(data.derived_exprs, data.stage_derived_mask, u[0].get(),
                           u_pack, scratch, data.bulk_laws);
  validateAssembledGpStates<Exec>(data.bulk_laws, u_pack);

  std::vector<Field<double>> barrier_scratch;
  std::vector<const double*> barrier_sum_ptrs(data.bulk_laws.size(), nullptr);
  if (n_cells > 0) {
    for (std::size_t b = 0; b < data.bulk_laws.size(); ++b) {
      const auto& law = data.bulk_laws[b];
      if (law.kind == BulkEnergyKind::MultiPhaseBarrier && law.n_fields >= 3) {
        barrier_scratch.emplace_back(
            "barrier_sum_" + std::to_string(b), u[0].get().extent(0),
            u[0].get().extent(1), u[0].get().extent(2), u[0].get().residency());
        auto bv = detail::FieldAccess::view<Exec>(barrier_scratch.back(), false);
        detail::evalBarrierSumSquaresPack<Exec>(law, u_pack, bv.data(), n_cells);
        barrier_sum_ptrs[b] = bv.data();
      }
    }
  }

  for (std::size_t a = 0; a < nf; ++a) {
    if (data.fields[a].isFrozen()) {
      continue;
    }
    auto nv = detail::FieldAccess::view<Exec>(N[a].get(), false);
    if (n_cells > 0) {
      Kokkos::parallel_for(
          "alouette::assembly::zeroDensity",
          detail::RangePolicy<Exec>(0, n_cells),
          KOKKOS_LAMBDA(const std::size_t idx) { nv(idx) = 0.0; });
    }
    detail::FieldAccess::markWritten<Exec>(N[a].get());
  }

  for (const auto& group : data.reaction_groups) {
    const std::size_t slot = static_cast<std::size_t>(group.target_slot);
    if (data.fields[slot].isFrozen()) {
      continue;
    }
    auto nv = detail::FieldAccess::view<Exec>(N[slot].get(), true);
    detail::evalDensityGroupPack<Exec>(group, data.bulk_laws, u_pack, nv.data(),
                                       n_cells, false, barrier_sum_ptrs.data(),
                                       false);
    detail::FieldAccess::markWritten<Exec>(N[slot].get());
  }
  Exec().fence();
}

/**
 * \brief Portable bulk free-energy evaluator summing every declared law ONCE.
 * \tparam Exec Execution space (`HostExec` or `DeviceExec`).
 * \param data Immutable lowered system payload.
 * \param u    Read-only real field snapshot in canonical slot order.
 * \param out  Writable bulk energy density slab.
 */
template <class Exec>
void evalAssembledBulkEnergy(const detail::ResolvedSystemData& data,
                             const ConstFields& u, Field<double>& out) {
  if (data.bulk_laws.empty()) {
    throw std::logic_error("SpectralModel::bulkDensity: model '" + data.name +
                           "' has no attached bulk free-energy law");
  }
  const std::size_t nf = data.fields.size();
  if (u.size() != nf) {
    throw std::invalid_argument(
        "evalAssembledBulkEnergy: field count mismatch");
  }
  const auto out_shape = out.shape3();
  const std::size_t n_cells = out.size();
  detail::ConstFieldPack u_pack{};
  u_pack.n_fields = static_cast<int>(nf);
  u_pack.n_cells = n_cells;
  for (std::size_t a = 0; a < nf; ++a) {
    if (u[a].get().shape3() != out_shape) {
      throw std::invalid_argument(
          "evalAssembledBulkEnergy: all field extents must match");
    }
    if (&out == &u[a].get()) {
      throw std::invalid_argument(
          "evalAssembledBulkEnergy: output aliases input");
    }
  }
  for (std::size_t a = 0; a < nf; ++a) {
    const auto uv = detail::FieldAccess::view<Exec>(u[a].get(), true);
    u_pack.ptrs[a] = uv.data();
  }
  unsigned gp_mask = 0;
  for (std::size_t i = 0; i < data.derived_exprs.size(); ++i) {
    const auto kind = data.derived_exprs[i].eval_kind;
    if (kind == detail::LocalTermEvalKind::GrandPotentialChemicalPotential ||
        kind == detail::LocalTermEvalKind::GrandPotentialSwitchDenominator ||
        kind == detail::LocalTermEvalKind::GrandPotentialWeightedOmega) {
      gp_mask |= data.derived_masks[i];
    }
  }
  std::vector<Field<double>> scratch;
  materializeDerived<Exec>(data.derived_exprs, gp_mask, u[0].get(), u_pack,
                           scratch, data.bulk_laws);
  validateAssembledGpStates<Exec>(data.bulk_laws, u_pack);
  auto out_v = detail::FieldAccess::view<Exec>(out, false);
  detail::evalBulkEnergyPack<Exec>(data.bulk_laws, u_pack, out_v.data(),
                                   n_cells);
  detail::FieldAccess::markWritten<Exec>(out);
}

#ifdef ALOUETTE_HAVE_GPU
struct AssembledDeviceParams {
  explicit AssembledDeviceParams(ResolvedSystem sys)
      : resolved(std::move(sys)) {}
  ResolvedSystem resolved;
  std::vector<double> kappa;
  std::vector<double> stabilization;
};

void deviceSymbolsCallback(const void* ptr, int field, const Field<double>& k2,
                           Field<std::complex<double>>& L,
                           Field<std::complex<double>>& P) {
  const auto* params = static_cast<const AssembledDeviceParams*>(ptr);
  const auto& data = detail::resolvedData(params->resolved);
  fillAssembledSymbols<detail::DeviceExec>(data, field, k2, L, &P);
}

void deviceDensityCallback(const void* ptr, const ConstFields& u,
                           const Fields& N) {
  const auto* params = static_cast<const AssembledDeviceParams*>(ptr);
  const auto& data = detail::resolvedData(params->resolved);
  for (int a = 0; a < data.linear_pack.n_fields; ++a) {
    if (data.slot_group_count[a] > 1) {
      throw std::logic_error("multiple density multiplier groups require grouped execution");
    }
  }
  evalAssembledDensities<detail::DeviceExec>(data, u, N);
}

/**
 * \brief Evaluate a named derived field directly on Device without host fallback.
 * \param ptr  Type-erased `AssembledDeviceParams` pointer.
 * \param name Derived-field name to evaluate.
 * \param u    Device-resident input fields in canonical slot order.
 * \param out  Device-resident output field receiving the derived values.
 * \return True when `name` is declared by the assembled system.
 */
bool deviceDerivedCallback(const void* ptr, const std::string& name,
                           const ConstFields& u, Field<double>& out) {
  const auto* params = static_cast<const AssembledDeviceParams*>(ptr);
  const auto& data = detail::resolvedData(params->resolved);
  const auto it = std::find(data.derived_names.begin(), data.derived_names.end(), name);
  if (it == data.derived_names.end()) {
    return false;
  }
  if (u.size() != data.fields.size()) {
    throw std::invalid_argument("deviceDerivedCallback: field count mismatch");
  }
  detail::FieldAccess::check<detail::DeviceExec>(out);
  if (u.empty()) {
    throw std::invalid_argument("deviceDerivedCallback: input fields must not be empty");
  }
  const auto out_shape = out.shape3();
  for (const auto& input : u) {
    detail::FieldAccess::check<detail::DeviceExec>(input.get());
    if (input.get().shape3() != out_shape) {
      throw std::invalid_argument("deviceDerivedCallback: field shapes must match");
    }
    if (&out == &input.get()) {
      throw std::invalid_argument("deviceDerivedCallback: output aliases input");
    }
  }
  const auto index = static_cast<std::size_t>(it - data.derived_names.begin());
  std::vector<Field<double>> scratch;
  detail::prepareDerivedStage(data.derived_exprs, data.derived_masks[index], u,
                              scratch, ExecutionKind::Device, data.bulk_laws);
  out.copyFrom(scratch[index]);
  return true;
}

void deviceBulkCallback(const void* ptr, const ConstFields& u,
                        Field<double>& out) {
  const auto* params = static_cast<const AssembledDeviceParams*>(ptr);
  if (!params->resolved.hasEnergy()) {
    throw std::logic_error("SpectralModel::bulkDensity: model '" +
                           params->resolved.name() +
                           "' declares no energy functional (EnergyPolicy::None)");
  }
  const auto& data = detail::resolvedData(params->resolved);
  evalAssembledBulkEnergy<detail::DeviceExec>(data, u, out);
}
#endif

struct BindingAddressRange {
  std::uintptr_t begin{0};
  std::uintptr_t end{0};
  const FieldBinding* binding{nullptr};
};

std::uintptr_t bindingAddress(const void* pointer) {
  static_assert(sizeof(std::uintptr_t) == sizeof(pointer));
  return std::bit_cast<std::uintptr_t>(pointer);
}

void validateLocalSpectralBindings(
    const ResolvedSystem& resolved, const std::array<int, 3>& local_shape,
    const std::array<int, 3>& global_offsets,
    const std::vector<FieldBinding>& bindings) {
  const std::size_t expected_count =
      static_cast<std::size_t>(resolved.nFields());
  if (bindings.size() != expected_count) {
    throw std::invalid_argument(
        "spectral bindings: missing or extra fields (expected " +
        std::to_string(expected_count) + ", got " +
        std::to_string(bindings.size()) + ")");
  }

  std::map<std::string, const FieldBinding*> by_name;
  std::vector<BindingAddressRange> ranges;
  ranges.reserve(bindings.size());
  for (const auto& binding : bindings) {
    if (binding.name.empty()) {
      throw std::invalid_argument(
          "spectral bindings: field name must not be empty");
    }
    if (!by_name.emplace(binding.name, &binding).second) {
      throw std::invalid_argument("spectral bindings: duplicate field '" +
                                  binding.name + "'");
    }
    const ResolvedField* field = nullptr;
    try {
      field = &resolved.field(binding.name);
    } catch (const std::invalid_argument&) {
      throw std::invalid_argument("spectral bindings: unknown field '" +
                                  binding.name + "'");
    }
    if (binding.access != FieldAccessMode::ReadOnly &&
        binding.access != FieldAccessMode::ReadWrite) {
      throw std::invalid_argument(
          "spectral bindings: invalid access enum for field '" + binding.name +
          "'");
    }
    const FieldAccessMode expected_access =
        field->isFrozen() ? FieldAccessMode::ReadOnly
                          : FieldAccessMode::ReadWrite;
    if (binding.access != expected_access) {
      throw std::invalid_argument(
          "spectral bindings: wrong-role access for field '" + binding.name +
          "' (frozen inputs are ReadOnly; evolved fields are ReadWrite)");
    }
    if (binding.scalar_type != FieldScalarType::Float64) {
      throw std::invalid_argument(
          "spectral bindings: field '" + binding.name +
          "' must have Float64 scalar type");
    }
    if (binding.residency != FieldResidency::Host) {
      throw std::invalid_argument(
          "spectral bindings: direct field '" + binding.name +
          "' requires Host residency");
    }
    if (binding.synchronization != FieldSynchronization::None) {
      throw std::invalid_argument(
          "spectral bindings: explicit staging for field '" + binding.name +
          "' has no attached staging path");
    }
    if (binding.extents != local_shape || binding.offsets != global_offsets) {
      throw std::invalid_argument(
          "spectral bindings: incompatible extents or offsets for field '" +
          binding.name + "'");
    }
    if (!compatibleFieldStrides(local_shape, binding.strides)) {
      throw std::invalid_argument(
          "spectral bindings: incompatible strides for field '" +
          binding.name + "' (contiguous x-fastest layout required)");
    }

    // Use the execution-path constructor as the final compatibility check.
    Field<double> probe(binding);
    const std::size_t count = fieldElementCount(binding.extents);
    if (count == 0) continue;
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(double)) {
      throw std::invalid_argument(
          "spectral bindings: byte count overflows size_t");
    }
    const std::size_t bytes = count * sizeof(double);
    const std::uintptr_t begin = bindingAddress(binding.data);
    if (begin > std::numeric_limits<std::uintptr_t>::max() - bytes) {
      throw std::invalid_argument(
          "spectral bindings: address range overflows uintptr_t");
    }
    ranges.push_back({begin, begin + bytes, &binding});
  }

  for (const auto& field : resolved.fields()) {
    if (by_name.find(field.name) == by_name.end()) {
      throw std::invalid_argument("spectral bindings: missing field '" +
                                  field.name + "'");
    }
  }
  for (std::size_t i = 0; i < ranges.size(); ++i) {
    for (std::size_t j = i + 1; j < ranges.size(); ++j) {
      if (ranges[i].begin < ranges[j].end &&
          ranges[j].begin < ranges[i].end) {
        throw std::invalid_argument(
            "spectral bindings: alias between fields '" +
            ranges[i].binding->name + "' and '" +
            ranges[j].binding->name + "'");
      }
    }
  }
}

}  // namespace

// ---- Recipes ---------------------------------------------------------------

Equation heat(std::string target, ScalarRef capacity, ScalarRef conductivity) {
  Equation eq(std::move(target), std::move(capacity));
  eq.add(selfDiffusion(std::move(conductivity)).withOrigin("recipe:heat"));
  return eq;
}

Equation heat(std::string target, ScalarRef conductivity) {
  return heat(std::move(target), ScalarRef(kOne), std::move(conductivity));
}

Equation reactionDiffusion(std::string target, ScalarRef time_coefficient,
                           ScalarRef diffusivity, std::string reaction_expr,
                           std::vector<std::string> deps) {
  Equation eq(std::move(target), std::move(time_coefficient));
  eq.add(selfDiffusion(std::move(diffusivity))
             .withOrigin("recipe:reaction_diffusion"));
  eq.add(reaction(std::move(reaction_expr), std::move(deps))
             .withOrigin("recipe:reaction_diffusion"));
  return eq;
}

Equation reactionDiffusion(std::string target, ScalarRef diffusivity,
                           std::string reaction_expr,
                           std::vector<std::string> deps) {
  return reactionDiffusion(std::move(target), ScalarRef(kOne),
                           std::move(diffusivity), std::move(reaction_expr),
                           std::move(deps));
}

Equation allenCahn(std::string target, ScalarRef time_coefficient,
                   ScalarRef mobility, ScalarRef kappa,
                   std::string bulk_law_id) {
  const std::string field = target;
  Equation eq(std::move(target), std::move(time_coefficient));
  eq.add(selfDiffusion(mobility, std::move(kappa))
             .withOrigin("recipe:allen_cahn"));
  eq.add((-bulkDerivative(std::move(mobility), std::move(bulk_law_id), field))
             .withOrigin("recipe:allen_cahn"));
  return eq;
}

Equation allenCahn(std::string target, ScalarRef mobility, ScalarRef kappa,
                   std::string bulk_law_id) {
  return allenCahn(std::move(target), ScalarRef(kOne), std::move(mobility),
                   std::move(kappa), std::move(bulk_law_id));
}

Equation cahnHilliard(std::string target, ScalarRef time_coefficient,
                      ScalarRef mobility, ScalarRef kappa,
                      std::string bulk_law_id) {
  const std::string field = target;
  Equation eq(std::move(target), std::move(time_coefficient));
  eq.add(biharmonic(mobility, std::move(kappa))
             .withOrigin("recipe:cahn_hilliard"));
  eq.add(scaledLaplacianBulkDerivative(std::move(mobility),
                                       std::move(bulk_law_id), field)
             .withOrigin("recipe:cahn_hilliard"));
  return eq;
}

Equation cahnHilliard(std::string target, ScalarRef mobility, ScalarRef kappa,
                      std::string bulk_law_id) {
  return cahnHilliard(std::move(target), ScalarRef(kOne), std::move(mobility),
                      std::move(kappa), std::move(bulk_law_id));
}

EquationSystem grandPotential(const GrandPotentialParams& params) {
  const auto validate_phase = [](const GrandPotentialPhase& phase,
                                 const std::string& name) {
    if (!std::isfinite(phase.chi) || phase.chi <= kZero) {
      throw std::invalid_argument("grandPotential: " + name +
                                  " chi must be finite and strictly positive");
    }
    if (!std::isfinite(phase.c_eq) || !std::isfinite(phase.offset)) {
      throw std::invalid_argument("grandPotential: " + name +
                                  " c_eq and offset must be finite");
    }
  };
  const auto validate_nonnegative = [](double value, const std::string& name) {
    if (!std::isfinite(value) || value < kZero) {
      throw std::invalid_argument("grandPotential: " + name +
                                  " must be finite and non-negative");
    }
  };
  validate_phase(params.alpha, "alpha");
  validate_phase(params.beta, "beta");
  if (!std::isfinite(params.mu_eq)) {
    throw std::invalid_argument("grandPotential: mu_eq must be finite");
  }
  validate_nonnegative(params.mobility, "mobility");
  if (params.alpha_mobility.has_value()) {
    validate_nonnegative(*params.alpha_mobility, "alpha_mobility");
  }
  validate_nonnegative(params.phi_mobility, "phi_mobility");
  validate_nonnegative(params.barrier_W, "barrier_W");
  validate_nonnegative(params.kappa, "kappa");
  validate_nonnegative(params.stabilization, "stabilization");
  if (params.interpolation != GrandPotentialInterpolation::Cubic &&
      params.interpolation != GrandPotentialInterpolation::Quintic) {
    throw std::invalid_argument("grandPotential: unsupported interpolation");
  }
  double reference = params.reference_diffusivity;
  if (!std::isfinite(reference) ||
      (reference < kZero && reference != -1.0)) {
    throw std::invalid_argument(
        "grandPotential: reference_diffusivity must be -1 or finite and non-negative");
  }
  if (reference == -1.0) {
    const double mobility = params.alpha_mobility.has_value()
                                ? std::max(*params.alpha_mobility, params.mobility)
                                : params.mobility;
    reference = mobility / std::min(params.alpha.chi, params.beta.chi);
  }

  EquationSystem sys("grand_potential_recipe");
  sys.addField("phi", FieldLayout::Nonconserved, params.stabilization,
               params.kappa);
  sys.addField("c", FieldLayout::Conserved);
  sys.addBulkEnergy(grandPotentialParabolic(
      "gp", "phi", "c", {params.alpha, params.beta}, params.interpolation,
      params.mu_eq, ScalarRef(params.barrier_W)));
  sys.addDerivedLaw("mu", "gp", DerivedLawKind::GrandPotentialChemicalPotential);

  sys.addEquation(Equation("phi")
                      .add(selfDiffusion(params.phi_mobility, params.kappa)
                               .withOrigin("recipe:grand_potential"))
                      .add((-grandPotentialPhase(params.phi_mobility, "gp", "mu"))
                               .withOrigin("recipe:grand_potential")));
  Equation composition("c");
  if (params.alpha_mobility.has_value()) {
    composition.add(grandPotentialVariableComposition(
                        *params.alpha_mobility, params.mobility, reference,
                        "gp", "mu")
                        .withOrigin("recipe:grand_potential"));
  } else {
    composition.add(selfDiffusion(reference)
                        .withOrigin("recipe:grand_potential"))
        .add(grandPotentialComposition(params.mobility, reference, "gp", "mu")
                 .withOrigin("recipe:grand_potential"));
  }
  sys.addEquation(std::move(composition));
  return sys;
}

EquationSystem grandPotential(const MultiOpGrandPotentialParams& params) {
  const std::size_t n_op = params.phi_fields.size();
  if (n_op < 2 ||
      n_op > static_cast<std::size_t>(kMaxGrandPotentialPhases)) {
    throw std::invalid_argument(
        "grandPotential: multi-OP requires 2.." +
        std::to_string(kMaxGrandPotentialPhases) + " order parameters");
  }
  if (params.phases.size() != n_op) {
    throw std::invalid_argument(
        "grandPotential: multi-OP field count must match phase count");
  }
  if (params.comp_field.empty()) {
    throw std::invalid_argument(
        "grandPotential: composition field name must not be empty");
  }
  if (params.interpolation != GrandPotentialInterpolation::MultiPhaseSwitch) {
    throw std::invalid_argument(
        "grandPotential: multi-OP requires multi_phase_switch interpolation");
  }
  std::set<std::string> seen;
  for (const auto& name : params.phi_fields) {
    if (name.empty()) {
      throw std::invalid_argument(
          "grandPotential: order-parameter field name must not be empty");
    }
    if (name == params.comp_field) {
      throw std::invalid_argument(
          "grandPotential: composition field must be distinct from order parameters");
    }
    if (!seen.insert(name).second) {
      throw std::invalid_argument(
          "grandPotential: duplicate order-parameter field");
    }
  }
  const auto validate_nonnegative = [](double value, const std::string& name) {
    if (!std::isfinite(value) || value < kZero) {
      throw std::invalid_argument("grandPotential: " + name +
                                  " must be finite and non-negative");
    }
  };
  double min_chi = params.phases[0].chi;
  for (std::size_t a = 0; a < params.phases.size(); ++a) {
    const auto& phase = params.phases[a];
    if (!std::isfinite(phase.chi) || phase.chi <= kZero) {
      throw std::invalid_argument(
          "grandPotential: phase chi must be finite and strictly positive");
    }
    if (!std::isfinite(phase.c_eq) || !std::isfinite(phase.offset)) {
      throw std::invalid_argument(
          "grandPotential: phase c_eq and offset must be finite");
    }
    min_chi = std::min(min_chi, phase.chi);
  }
  if (!std::isfinite(params.mu_eq)) {
    throw std::invalid_argument("grandPotential: mu_eq must be finite");
  }
  validate_nonnegative(params.mobility, "mobility");
  validate_nonnegative(params.phi_mobility, "phi_mobility");
  validate_nonnegative(params.barrier_W, "barrier_W");
  validate_nonnegative(params.kappa, "kappa");
  validate_nonnegative(params.stabilization, "stabilization");
  double reference = params.reference_diffusivity;
  if (!std::isfinite(reference) ||
      (reference < kZero && reference != -1.0)) {
    throw std::invalid_argument(
        "grandPotential: reference_diffusivity must be -1 or finite and non-negative");
  }
  if (reference == -1.0) {
    reference = params.mobility / min_chi;
  }

  EquationSystem sys("grand_potential_multi_op_recipe");
  for (const auto& name : params.phi_fields) {
    sys.addField(name, FieldLayout::Nonconserved, params.stabilization,
                 params.kappa);
  }
  sys.addField(params.comp_field, FieldLayout::Conserved);
  sys.addBulkEnergy(grandPotentialParabolic(
      "gp", params.phi_fields, params.comp_field, params.phases,
      params.interpolation, params.mu_eq, ScalarRef(params.barrier_W)));
  sys.addDerivedLaw("gp_sum_eta2", "gp",
                    DerivedLawKind::GrandPotentialSwitchDenominator);
  sys.addDerivedLaw("mu", "gp", DerivedLawKind::GrandPotentialChemicalPotential,
                    {"gp_sum_eta2"});
  sys.addDerivedLaw("gp_omega", "gp", DerivedLawKind::GrandPotentialWeightedOmega,
                    {"mu", "gp_sum_eta2"});
  for (const auto& name : params.phi_fields) {
    sys.addEquation(Equation(name)
                        .add(selfDiffusion(params.phi_mobility, params.kappa)
                                 .withOrigin("recipe:grand_potential"))
                        .add((-grandPotentialPhase(params.phi_mobility, "gp", "mu"))
                                 .withOrigin("recipe:grand_potential")));
  }
  sys.addEquation(Equation(params.comp_field)
                      .add(selfDiffusion(reference)
                               .withOrigin("recipe:grand_potential"))
                      .add(grandPotentialComposition(params.mobility, reference,
                                                     "gp", "mu")
                               .withOrigin("recipe:grand_potential")));
  return sys;
}

EquationSystem thermalPhaseField(const ThermalPhaseFieldParams& params, double Q) {
  // Apply legacy validation before the equation resolver's own checks.
  const ThermalPhaseField law{params};
  if (!std::isfinite(Q)) {
    throw std::invalid_argument("thermalPhaseField: Q must be finite");
  }
  // A = (alpha_alpha + alpha_beta)/(2*cp): the implicit split acts on H, so
  // the 1/cp scaling of T = H/cp is folded into the reference diffusivity.
  const double reference = law.referenceDiffusivity();

  EquationSystem sys("thermal_phase_field_recipe");
  sys.addField("phi", FieldLayout::Nonconserved, params.stabilization,
               params.kappa);
  sys.addField("H", FieldLayout::Conserved);
  sys.setParameter("alpha_alpha", params.alpha_alpha);
  sys.setParameter("alpha_beta", params.alpha_beta);
  sys.setParameter("latent", params.latent);
  sys.setParameter("melting", params.melting);
  sys.setParameter("cp", params.cp);
  sys.setParameter("L_phi", params.L_phi);
  // Slots are evaluated on the filtered stage for the kernels and
  // on the full state for derivedField reporting.
  sys.addDerived("h_phi", "h3(phi)");
  sys.addDerived("hp_phi", "6*phi*(1-phi)");
  sys.addDerived("alpha", "mix(h_phi, alpha_beta, alpha_alpha)");
  sys.addDerived("T", "(H + latent*h_phi)/cp");
  // Diagnostic barrier energy W*g(phi), matching ThermalPhaseField::bulkDensity.
  sys.addBulkEnergy(doubleWellZeroOne("barrier", "phi", ScalarRef(params.W)));

  // Order parameter: dphi/dt = L_phi*kappa*lap(phi) - L_phi*df/dphi at FIXED T
  // (the verified fixed-T derivative, not the fixed-enthalpy one).
  sys.addEquation(Equation("phi")
                      .add(selfDiffusion(params.L_phi, params.kappa)
                               .withOrigin("recipe:thermal_phase_field"))
                      .add((-bulkDerivative(params.L_phi, "barrier", "phi"))
                               .withOrigin("recipe:thermal_phase_field"))
                      .add((-reaction("L_phi*latent*(T - melting)/melting*hp_phi"))
                               .withOrigin("recipe:thermal_phase_field")));

  // Enthalpy: dH/dt = div(alpha(phi)*grad T) + Q. The chain-rule flux
  // grad T = (grad H + S_L*h'(phi)*grad phi)/cp is carried as two conservative
  // transports over the H and phi gradients (never as a sampled-T gradient),
  // and the implicit A*lap(H) reference is compensated once explicitly.
  Equation enthalpy("H");
  enthalpy.add(transport("H", "alpha/cp", reference).withOrigin("recipe:thermal_phase_field"))
      .add(transport("phi", "alpha*latent*hp_phi/cp").withOrigin("recipe:thermal_phase_field"));
  if (Q != 0.0) {
    sys.setParameter("Q", Q);
    enthalpy.add(reaction("Q").withOrigin("recipe:thermal_phase_field"));
  }
  sys.addEquation(std::move(enthalpy));
  return sys;
}

// ---- SpectralModel ---------------------------------------------------------

SpectralModel::SpectralModel(ResolvedSystem resolved)
    : resolved_(std::move(resolved)) {}

int SpectralModel::fieldSlot(const std::string& name) const {
  return resolved_.fieldSlot(name);
}

EnergyPolicy SpectralModel::energyPolicy() const noexcept {
  return resolved_.energyPolicy();
}

bool SpectralModel::hasEnergy() const noexcept { return resolved_.hasEnergy(); }

bool SpectralModel::hasMultiGroupDensity() const noexcept {
  const auto& data = detail::resolvedData(resolved_);
  for (int a = 0; a < nFields(); ++a) {
    if (data.slot_group_count[a] >= 2) {
      return true;
    }
  }
  return false;
}

std::size_t SpectralModel::densityGroupCount() const noexcept {
  return detail::resolvedData(resolved_).reaction_groups.size();
}

std::string SpectralModel::planSummary() const {
  return resolved_.planSummary();
}

int SpectralModel::nNonconserved() const { return resolved_.nNonconserved(); }

int SpectralModel::nConserved() const { return resolved_.nConserved(); }

std::string SpectralModel::fieldName(int field) const {
  return resolved_.fieldName(field);
}

FieldCapabilities SpectralModel::fieldCapabilities(int field) const {
  const auto& f = resolved_.field(field);
  return FieldCapabilities{f.needs_gradient, f.needs_laplacian, f.has_flux,
                           f.isFrozen()};
}

bool SpectralModel::needsGradients() const {
  for (const auto& f : resolved_.fields()) {
    if (f.needs_gradient || f.needs_laplacian || f.has_flux) {
      return true;
    }
  }
  return false;
}

void SpectralModel::linearSymbol(int field, const SpectralGrid2D& grid,
                                 Field<std::complex<double>>& L) const {
  const auto& data = detail::resolvedData(resolved_);
  if (field < 0 || field >= data.linear_pack.n_fields) {
    throw std::out_of_range("SpectralModel::linearSymbol: field out of range");
  }
  const auto spec = data.linear_pack.fields[field];
  const int nx = L.extent(0);
  const int ny = L.extent(1);
  const int nz = L.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        if (spec.frozen) {
          L.host(i, j, k) = std::complex<double>(kZero, kZero);
          continue;
        }
        const double q = grid.ksq(i, j, k);
        const double val = spec.coeff_k2 * q + spec.coeff_k4 * q * q;
        L.host(i, j, k) = std::complex<double>(val, kZero);
      }
    }
  }
}

void SpectralModel::nonlinearSymbol(int field, const SpectralGrid2D& grid,
                                    Field<std::complex<double>>& P) const {
  const auto& data = detail::resolvedData(resolved_);
  const auto& rf = resolved_.field(field);
  const int nx = P.extent(0);
  const int ny = P.extent(1);
  const int nz = P.extent(2);
  if (rf.isFrozen()) {
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          P.host(i, j, k) = std::complex<double>(kZero, kZero);
        }
      }
    }
    return;
  }
  const int g_count = data.slot_group_count[field];
  if (g_count >= 2) {
    throw std::logic_error(
        "SpectralModel::nonlinearSymbol: field '" + rf.name +
        "' has multiple density multiplier groups; use "
        "StabilizedSemiImplicit / AdamsBashforthMoulton grouped execution");
  }
  if (g_count == 0) {
    const double value = ungroupedMultiplier(data, field);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          P.host(i, j, k) = std::complex<double>(value, kZero);
        }
      }
    }
    return;
  }
  const auto& group = data.reaction_groups[static_cast<std::size_t>(
      data.slot_group_offset[field])];
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double val =
            group.const_factor + group.k2_factor * grid.ksq(i, j, k);
        P.host(i, j, k) = std::complex<double>(val, kZero);
      }
    }
  }
}

void SpectralModel::explicitRhs(const ConstFields& u, const Fields& N) const {
  if (hasMultiGroupDensity()) {
    throw std::logic_error(
        "SpectralModel::explicitRhs: model '" + name() +
        "' has multiple density multiplier groups; direct legacy density "
        "query is unsupported");
  }
  const auto& data = detail::resolvedData(resolved_);
  evalAssembledDensities<detail::HostExec>(data, u, N);
}

void SpectralModel::explicitRhs(const ConstFields& u,
                                const FieldDerivatives& /*d*/,
                                const Fields& N) const {
  explicitRhs(u, N);
}

bool SpectralModel::derivedField(const std::string& name, const ConstFields& u,
                                 Field<double>& out) const {
  const auto& data = detail::resolvedData(resolved_);
  const auto it = std::find(data.derived_names.begin(), data.derived_names.end(), name);
  if (it == data.derived_names.end()) {
    return false;
  }
  if (u.size() != data.fields.size()) {
    throw std::invalid_argument("SpectralModel::derivedField: field count mismatch");
  }
  if (u.empty()) {
    throw std::invalid_argument("SpectralModel::derivedField: input fields must not be empty");
  }
  const auto out_shape = out.shape3();
  if (out_shape != u.front().get().shape3()) {
    throw std::invalid_argument("SpectralModel::derivedField: output shape mismatch");
  }
  for (const auto& input : u) {
    if (&out == &input.get()) {
      throw std::invalid_argument("SpectralModel::derivedField: output aliases input");
    }
  }
  const auto index = static_cast<std::size_t>(it - data.derived_names.begin());
  const auto exec = u.front().get().residency() == FieldResidency::Host
                        ? ExecutionKind::Host : ExecutionKind::Device;
  std::vector<Field<double>> scratch;
  detail::prepareDerivedStage(data.derived_exprs, data.derived_masks[index], u, scratch, exec,
                              data.bulk_laws);
  out.copyFrom(scratch[index]);
  return true;
}

bool SpectralModel::hasFlux(int field) const {
  return resolved_.field(field).has_flux;
}

void SpectralModel::fluxDensity(const ConstFields& u, const FieldDerivatives& d,
                                Fields& J) const {
  const auto& data = detail::resolvedData(resolved_);
  if (data.transport_terms.empty()) {
    Model::fluxDensity(u, d, J);
    return;
  }
  if (u.size() != data.fields.size()) {
    throw std::invalid_argument("SpectralModel::fluxDensity: field count mismatch");
  }
  std::vector<Field<double>> scratch;
  const auto pack = detail::prepareDerivedStage(data.derived_exprs, data.stage_derived_mask,
                                                 u, scratch, ExecutionKind::Host,
                                                 data.bulk_laws);
  detail::evalAssembledFlux(data.transport_terms, data.bulk_laws, pack, d, J,
                            ExecutionKind::Host);
}

double SpectralModel::stabilization(int field) const {
  return resolved_.field(field).stabilization;
}

double SpectralModel::gradientCoeff(int field) const {
  return resolved_.field(field).gradient_coeff;
}

bool SpectralModel::conservesMass(int field) const {
  const auto& rf = resolved_.field(field);
  if (rf.isFrozen()) {
    return false;
  }
  return resolved_.equationForSlot(field).balance == BalanceClass::Closed;
}

void SpectralModel::bulkDensity(const ConstFields& u,
                                Field<double>& out) const {
  if (!hasEnergy()) {
    throw std::logic_error(
        "SpectralModel::bulkDensity: model '" + resolved_.name() +
        "' declares no energy functional (EnergyPolicy::None)");
  }
  const auto& data = detail::resolvedData(resolved_);
  evalAssembledBulkEnergy<detail::HostExec>(data, u, out);
}

std::string SpectralModel::name() const { return resolved_.name(); }

std::string SpectralModel::physicsDefinition() const {
  return resolved_.physicsDefinition();
}

FieldBindingReport validateSpectralBindings(
    const ResolvedSystem& resolved, const std::array<int, 3>& local_shape,
    const std::array<int, 3>& global_offsets,
    const std::vector<FieldBinding>& bindings, void* mpi_comm) {
  void* comm = mpi_comm != nullptr ? mpi_comm : Runtime::mpiComm();
  if (comm == nullptr) {
    throw std::invalid_argument(
        "validateSpectralBindings: mpi_comm must not be null");
  }
  FieldBindingReport report;
  core::collectiveGuard(comm, "spectral field binding validation", [&] {
    validateLocalSpectralBindings(resolved, local_shape, global_offsets, bindings);
    report.direct_fields = bindings.size();
  });
  return report;
}

std::vector<Field<double>> borrowSpectralFields(
    const ResolvedSystem& resolved, const std::array<int, 3>& local_shape,
    const std::array<int, 3>& global_offsets,
    const std::vector<FieldBinding>& bindings, void* mpi_comm) {
  void* comm = mpi_comm != nullptr ? mpi_comm : Runtime::mpiComm();
  if (comm == nullptr) {
    throw std::invalid_argument(
        "borrowSpectralFields: mpi_comm must not be null");
  }
  std::vector<Field<double>> result;
  core::collectiveGuard(comm, "spectral field borrowing", [&] {
    validateLocalSpectralBindings(resolved, local_shape, global_offsets, bindings);
    result.reserve(static_cast<std::size_t>(resolved.nFields()));
    for (const auto& field : resolved.fields()) {
      const auto it = std::find_if(
          bindings.begin(), bindings.end(), [&](const FieldBinding& binding) {
            return binding.name == field.name;
          });
      result.emplace_back(*it);
    }
  });
  return result;
}

std::unique_ptr<SpectralModel> assembleSpectral(
    const ResolvedSystem& resolved) {
  return std::make_unique<SpectralModel>(resolved);
}

std::unique_ptr<SpectralModel> assembleSpectral(const EquationSystem& system) {
  return assembleSpectral(resolve(system));
}

// ---- Device hook factory ---------------------------------------------------

namespace detail {

#ifdef ALOUETTE_HAVE_GPU
void fillDeviceLinearSymbol(const ResolvedSystem& system, int field, const Field<double>& k2,
                            Field<std::complex<double>>& linear) {
  fillAssembledSymbols<DeviceExec>(resolvedData(system), field, k2, linear, nullptr);
}
#endif

std::optional<DeviceThermodynamics> deviceAssembledSpectral(
    const Model& model) {
  const auto* assembled = dynamic_cast<const SpectralModel*>(&model);
  if (assembled == nullptr) {
    return std::nullopt;
  }
#ifdef ALOUETTE_HAVE_GPU
  const auto& caps = assembled->resolvedSystem().executionCapabilities();
  if (!caps.canRunOn(ExecutionKind::Device)) {
    throw std::invalid_argument("deviceAssembledSpectral: " +
                                caps.refusalReason(ExecutionKind::Device));
  }
  auto params =
      std::make_shared<AssembledDeviceParams>(assembled->resolvedSystem());
  params->kappa.reserve(static_cast<std::size_t>(assembled->nFields()));
  params->stabilization.reserve(static_cast<std::size_t>(assembled->nFields()));
  for (const auto& f : params->resolved.fields()) {
    params->kappa.push_back(f.gradient_coeff);
    params->stabilization.push_back(f.stabilization);
  }
  DeviceThermodynamics hooks{};
  hooks.nonconserved = params->resolved.nNonconserved();
  hooks.kappa = std::span<const double>(params->kappa);
  hooks.stabilization = std::span<const double>(params->stabilization);
  hooks.parameters = params;
  hooks.symbols = &deviceSymbolsCallback;
  hooks.density = &deviceDensityCallback;
  hooks.bulk = &deviceBulkCallback;
  const auto& bulk_laws = resolvedData(params->resolved).bulk_laws;
  const bool has_gp = std::any_of(
      bulk_laws.begin(), bulk_laws.end(), [](const BulkLawPod& law) {
        return law.kind == BulkEnergyKind::GrandPotentialParabolic;
      });
  hooks.source = nullptr;
  hooks.derived = &deviceDerivedCallback;
  hooks.density3 = nullptr;
  hooks.flux = nullptr;
  hooks.can_fail_locally = has_gp;
  return hooks;
#else
  return std::nullopt;
#endif
}

ConstFieldPack prepareDerivedStage(const std::vector<BoundScalarExprPod>& exprs,
                                   unsigned mask, const ConstFields& u,
                                   std::vector<Field<double>>& scratch, ExecutionKind exec,
                                   const std::vector<BulkLawPod>& bulk_laws) {
  ConstFieldPack pack{};
  pack.n_fields = static_cast<int>(u.size());
  const auto& shape = u.front().get();
  pack.n_cells = shape.size();
  dispatchExec(exec, [&](auto tag) {
    using Exec = typename decltype(tag)::type;
    for (std::size_t a = 0; a < u.size(); ++a) {
      const auto& input = u[a].get();
      if (input.extent(0) != shape.extent(0) || input.extent(1) != shape.extent(1) ||
          input.extent(2) != shape.extent(2)) {
        throw std::invalid_argument("prepareDerivedStage: input field extents must match");
      }
      pack.ptrs[a] = FieldAccess::view<Exec>(input, true).data();
    }
    materializeDerived<Exec>(exprs, mask, shape, pack, scratch, bulk_laws);
    validateAssembledGpStates<Exec>(bulk_laws, pack);
  });
  return pack;
}

/// \cond INTERNAL
// NVCC cannot nest an extended device lambda inside the generic execution dispatcher.
struct TransportFluxKernel {
  TransportPod descriptor;
  ConstFieldPack u;
  int dim;
  const double* grad[3]{};
  double* flux[3]{};
  BulkLawPod law{};

  KOKKOS_INLINE_FUNCTION void operator()(std::size_t cell) const {
    double a = 0.0;
    if (descriptor.eval_kind == TransportEvalKind::ScalarCoefficient) {
      a = descriptor.scale * descriptor.coefficient.eval(u, cell);
    } else {
      const double mu = u.ptrs[descriptor.mu_slot][cell];
      a = descriptor.scale * law.evalGpFluxCoefficient(
                              u, cell, mu, descriptor.alpha_mobility,
                              descriptor.beta_mobility,
                              descriptor.eval_kind ==
                                  TransportEvalKind::GrandPotentialPhaseGradient);
    }
    for (int c = 0; c < dim; ++c) {
      const double value = a * grad[c][cell];
      if (descriptor.assign) {
        flux[c][cell] = value;
      } else {
        flux[c][cell] += value;
      }
    }
  }
};
/// \endcond

void evalAssembledFlux(const std::vector<TransportPod>& terms,
                       const std::vector<BulkLawPod>& bulk_laws,
                       const ConstFieldPack& u, const FieldDerivatives& d,
                       const Fields& J, ExecutionKind exec) {
  const int dim = d.dim;
  if ((dim != 2 && dim != 3) || d.n_fields != u.n_fields ||
      J.size() != static_cast<std::size_t>(d.n_fields) * dim) {
    throw std::invalid_argument("evalAssembledFlux: invalid gradient or flux layout");
  }
  dispatchExec(exec, [&](auto tag) {
    using Exec = typename decltype(tag)::type;
    for (const auto& term : terms) {
      TransportFluxKernel kernel{term, u, dim};
      if (term.eval_kind != TransportEvalKind::ScalarCoefficient) {
        if (term.bulk_law_idx < 0 ||
            static_cast<std::size_t>(term.bulk_law_idx) >= bulk_laws.size()) {
          throw std::invalid_argument("evalAssembledFlux: missing GP bulk law");
        }
        kernel.law = bulk_laws[static_cast<std::size_t>(term.bulk_law_idx)];
      }
      const auto begin = static_cast<std::size_t>(term.target_slot) * dim;
      for (int c = 0; c < dim; ++c) {
        const auto& g = d.d(term.input_slot, c);
        auto& j = J[begin + c].get();
        if (g.size() != u.n_cells || j.size() != u.n_cells) {
          throw std::invalid_argument("evalAssembledFlux: active gradient or flux slab size mismatch");
        }
        for (int c2 = 0; c2 < dim; ++c2) {
          if (&j == &d.d(term.input_slot, c2)) {
            throw std::invalid_argument("evalAssembledFlux: output aliases gradient input");
          }
        }
        for (int c2 = 0; c2 < c; ++c2) {
          if (&j == &J[begin + c2].get()) {
            throw std::invalid_argument("evalAssembledFlux: duplicate output component alias");
          }
        }
      }
      for (int c = 0; c < dim; ++c) {
        const auto& g = d.d(term.input_slot, c);
        auto& j = J[begin + c].get();
        kernel.grad[c] = FieldAccess::view<Exec>(g, true).data();
        kernel.flux[c] = FieldAccess::view<Exec>(j, !term.assign).data();
        for (int a = 0; a < u.n_fields; ++a) {
          if (kernel.flux[c] == u.ptrs[a]) {
            throw std::invalid_argument("evalAssembledFlux: output aliases input");
          }
        }
        for (int i = 0; i < kMaxEquationDerived; ++i) {
          if (u.ptrs[kMaxEquationFields + i] != nullptr &&
              kernel.flux[c] == u.ptrs[kMaxEquationFields + i]) {
            throw std::invalid_argument("evalAssembledFlux: output aliases derived input");
          }
        }
      }
      for (int c = 0; c < dim; ++c) {
        for (int c2 = 0; c2 < dim; ++c2) {
          if (kernel.flux[c] == kernel.grad[c2]) {
            throw std::invalid_argument("evalAssembledFlux: output aliases gradient input");
          }
        }
        for (int c2 = 0; c2 < c; ++c2) {
          if (kernel.flux[c] == kernel.flux[c2]) {
            throw std::invalid_argument("evalAssembledFlux: duplicate output component alias");
          }
        }
      }
      Kokkos::parallel_for("alouette::assembly::transportFlux", RangePolicy<Exec>(0, u.n_cells),
                           kernel);
      Exec().fence();
      for (int c = 0; c < dim; ++c) {
        FieldAccess::markWritten<Exec>(J[begin + c].get());
      }
    }
  });
}

void evalAssembledDensityGroup(const ReactionGroupPackPod& group,
                               const std::vector<BulkLawPod>& bulk_laws,
                               const ConstFieldPack& u, Field<double>& out,
                               ExecutionKind exec) {
  dispatchExec(exec, [&](auto tag) {
    using Exec = typename decltype(tag)::type;
    auto out_v = FieldAccess::view<Exec>(out, false);
    evalDensityGroupPack<Exec>(group, bulk_laws, u, out_v.data(), out.size(), true);
    FieldAccess::markWritten<Exec>(out);
  });
}

void evalAssembledDensityGroup(const ReactionGroupPackPod& group,
                               const std::vector<BulkLawPod>& bulk_laws,
                               const ConstFields& u, Field<double>& out,
                               ExecutionKind exec) {
  if (u.size() > static_cast<std::size_t>(kMaxEquationFields)) {
    throw std::invalid_argument("evalAssembledDensityGroup: input field capacity exceeded");
  }
  const auto require_slot = [&](int slot) {
    if (slot < 0 || static_cast<std::size_t>(slot) >= u.size()) {
      throw std::invalid_argument("evalAssembledDensityGroup: missing input field slot " +
                                  std::to_string(slot));
    }
  };
  if (group.n_terms < 0 || group.n_terms > kMaxEquationReactionsPerTarget) {
    throw std::invalid_argument("evalAssembledDensityGroup: invalid term count");
  }
  // Check all terms before any of the per-term kernels can write to out.
  for (int t = 0; t < group.n_terms; ++t) {
    const auto& term = group.terms[t];
    if (term.eval_kind == LocalTermEvalKind::GrandPotentialPhase ||
        term.eval_kind == LocalTermEvalKind::GrandPotentialComposition) {
      throw std::invalid_argument(
          "evalAssembledDensityGroup: GP terms require a prepared derived stage");
    }
    if (term.eval_kind == LocalTermEvalKind::BulkDerivative) {
      if (term.bulk_law_idx < 0 ||
          static_cast<std::size_t>(term.bulk_law_idx) >= bulk_laws.size()) {
        throw std::invalid_argument("evalAssembledDensityGroup: missing bulk law");
      }
      const auto& law = bulk_laws[static_cast<std::size_t>(term.bulk_law_idx)];
      if (law.n_fields < 1 || law.n_fields > kMaxBulkLawFields ||
          term.bulk_arg_idx < 0 || term.bulk_arg_idx >= law.n_fields) {
        throw std::invalid_argument("evalAssembledDensityGroup: invalid bulk arguments");
      }
      for (int a = 0; a < law.n_fields; ++a) {
        require_slot(law.field_slots[a]);
      }
    } else {
      if (term.expr.n_vars < 0 || term.expr.n_vars > kMaxEquationExprVars) {
        throw std::invalid_argument("evalAssembledDensityGroup: invalid expression variable count");
      }
      for (int v = 0; v < term.expr.n_vars; ++v) {
        if (term.expr.field_idx[v] >= 0) {
          require_slot(term.expr.field_idx[v]);
        }
      }
    }
  }
  dispatchExec(exec, [&](auto tag) {
    using Exec = typename decltype(tag)::type;
    const auto out_shape = out.shape3();
    const std::size_t n_cells = out.size();
    ConstFieldPack u_pack{};
    u_pack.n_fields = static_cast<int>(u.size());
    for (std::size_t a = 0; a < u.size(); ++a) {
      if (u[a].get().shape3() != out_shape) {
        throw std::invalid_argument(
            "evalAssembledDensityGroup: field extents must match");
      }
      if (&out == &u[a].get()) {
        throw std::invalid_argument(
            "evalAssembledDensityGroup: output aliases input");
      }
    }
    for (std::size_t a = 0; a < u.size(); ++a) {
      const auto uv = FieldAccess::view<Exec>(u[a].get(), true);
      u_pack.ptrs[a] = uv.data();
    }
    auto out_v = FieldAccess::view<Exec>(out, false);
    if (n_cells > 0) {
      evalDensityGroupPack<Exec>(group, bulk_laws, u_pack, out_v.data(),
                                 n_cells, true);
    }
    FieldAccess::markWritten<Exec>(out);
  });
}

}  // namespace detail

}  // namespace alouette
