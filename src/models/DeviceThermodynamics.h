// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceThermodynamics.h
 * \brief Internal portable Kokkos device dispatch for generated and hand-written models.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/models/Model.h"

#include <array>
#include <memory>
#include <optional>
#include <span>

namespace alouette::detail {

/**
 * \brief Rank-local device hooks for one model over Kokkos::DefaultExecutionSpace.
 *
 * Field arguments must be Device resident, with matching shapes and no active
 * host leases. Writable fields cannot alias inputs or one another.
 */
struct DeviceThermodynamics {
  /// Spectral field type; storage uses Kokkos::complex<double> internally.
  using ComplexField = Field<std::complex<double>>;
  int nonconserved;                        ///< Number of AC fields, stored first.
  std::span<const double> kappa;           ///< Gradient coefficients in field order.
  std::span<const double> stabilization;   ///< Stabilization coefficients in field order.
  /// Type-erased host ownership of the immutable runtime parameters.
  /// Launchers must copy their typed parameters into the kernel by value.
  std::shared_ptr<const void> parameters;
  /// Write L and P for the given field index from the local resident k-squared field.
  void (*symbols)(const void*, int, const Field<double>&, ComplexField&, ComplexField&);
  /// Write all explicit real-space densities from the input state.
  void (*density)(const void*, const ConstFields&, const Fields&);
  /// Write the local bulk free-energy density from the input state.
  void (*bulk)(const void*, const ConstFields&, Field<double>&);
  /// Write the manufactured source for a field at a given time; null when absent.
  void (*source)(const void*, int, const SpectralGrid&, double, Field<double>&);
  /// Optional recovered derived field; null when the family provides none.
  bool (*derived)(const void*, const std::string&, const ConstFields&, Field<double>&) = nullptr;
  /// Optional derivative-aware density; null when the family is derivative-free.
  void (*density3)(const void*, const ConstFields&, const ConstFields& grad,
                   const ConstFields& lap, const Fields&) = nullptr;
  /// Optional pointwise flux; null when the family has no flux hook.
  void (*flux)(const void*, const ConstFields&, const ConstFields& grad, Fields&) = nullptr;
  /// True when device hooks may throw rank-locally on invalid field values.
  bool can_fail_locally = true;

  /**
   * \brief Query a derived field.
   * \param name  Requested derived-field name.
   * \param state Input fields.
   * \param out   Output field, written only when the name is provided.
   * \return True when the companion provides `name`.
   */
  bool derived_field(const std::string& name, const ConstFields& state,
                     Field<double>& out) const {
    if (derived == nullptr) return false;
    return derived(parameters.get(), name, state, out);
  }

  /**
   * \brief Instantiate device launchers for the generated pointwise functions.
   * \tparam Pointwise Generated expressions and coefficient tables.
   * \return Static hook table for the declaration.
   */
  template <class Pointwise>
  static const DeviceThermodynamics& bind();

 private:
  template <int Count>
  static void validate(const ConstFields&, std::span<const std::reference_wrapper<Field<double>>>,
                       const std::array<int, 3>&);
};

/// Compatibility alias for DeviceThermodynamics.
using CudaThermodynamics = DeviceThermodynamics;

/**
 * \brief Callback type for registering extra device model dispatchers.
 * \param model CPU model to match.
 * \return Device hooks when matched, or `std::nullopt`.
 */
using DeviceThermodynamicsFallback = std::optional<DeviceThermodynamics> (*)(const Model&);

/// Compatibility alias for DeviceThermodynamicsFallback.
using CudaThermodynamicsFallback = DeviceThermodynamicsFallback;

/**
 * \brief Register an optional fallback dispatcher for external/test model registries.
 * \param hook Dispatch callback returning hooks or `std::nullopt` when unmatched.
 */
void register_device_thermodynamics_fallback(DeviceThermodynamicsFallback hook);

/// \brief Compatibility alias for register_device_thermodynamics_fallback().
/// \param hook Dispatch callback returning hooks or `std::nullopt` when unmatched.
inline void register_cuda_thermodynamics_fallback(CudaThermodynamicsFallback hook) {
  register_device_thermodynamics_fallback(hook);
}

/**
 * \brief Find device hooks by concrete generated CPU type, not by model name.
 * \param model CPU model to match.
 * \return Its device hooks.
 * \throws std::invalid_argument For an unsupported model.
 */
DeviceThermodynamics device_thermodynamics(const Model& model);

/// \brief Compatibility alias for device_thermodynamics().
/// \param model CPU model to match.
/// \return Its device hooks.
inline CudaThermodynamics cuda_thermodynamics(const Model& model) {
  return device_thermodynamics(model);
}

/**
 * \brief Hand-written device hooks for models outside the generated registry.
 * \param model CPU model to match.
 * \return Its device hooks, or an empty optional when unported.
 */
std::optional<DeviceThermodynamics> device_handwritten(const Model& model);

/// \brief Compatibility alias for device_handwritten().
/// \param model CPU model to match.
/// \return Its device hooks, or an empty optional when unported.
inline std::optional<CudaThermodynamics> cuda_handwritten(const Model& model) {
  return device_handwritten(model);
}

/**
 * \brief Build the device hooks for ThermalPhaseField.
 * \param model CPU model to match.
 * \return Device hooks for ThermalPhaseField, or no match.
 */
std::optional<DeviceThermodynamics> device_thermal_phase_field(const Model& model);

/**
 * \brief Build the device hooks for FissionGas.
 * \param model CPU model to match.
 * \return Device hooks for the exact FissionGas type, or no match.
 */
std::optional<DeviceThermodynamics> device_fission_gas(const Model& model);

/**
 * \brief Build the device hooks for PoreMigration.
 * \param model CPU model to match.
 * \return Device hooks for the exact PoreMigration type, or no match.
 */
std::optional<DeviceThermodynamics> device_pore_migration(const Model& model);

}  // namespace alouette::detail
