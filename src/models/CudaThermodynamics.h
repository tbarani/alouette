// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CudaThermodynamics.h
 * \brief Internal dispatch for generated CUDA thermodynamics.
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
 * \brief Rank-local, synchronous device hooks for one model.
 *
 * Field arguments must be CUDA resident, with matching shapes and no active
 * host leases. Writable fields cannot alias inputs or one another.
 */
struct CudaThermodynamics {
  /// Spectral field type; storage uses the backend's native representation.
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
   * \param name Requested derived-field name.
   * \param state Input fields.
   * \param out Output field, written only when the name is provided.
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
  static const CudaThermodynamics& bind();

 private:
  template <int Count>
  static void validate(const ConstFields&, std::span<const std::reference_wrapper<Field<double>>>,
                       const std::array<int, 3>&);
};

/**
 * \brief Callback type for registering extra CUDA model dispatchers.
 * \param model CPU model to match.
 * \return Device hooks when matched, or `std::nullopt`.
 */
using CudaThermodynamicsFallback = std::optional<CudaThermodynamics> (*)(const Model&);

/**
 * \brief Register an optional fallback dispatcher for external/test model registries.
 * \param hook Dispatch callback returning hooks or `std::nullopt` when unmatched.
 */
void register_cuda_thermodynamics_fallback(CudaThermodynamicsFallback hook);

/**
 * \brief Find a companion by concrete generated CPU type, not by model name.
 * \param model CPU model to match.
 * \return Its CUDA hooks.
 * \throws std::invalid_argument For an unsupported model.
 */
CudaThermodynamics cuda_thermodynamics(const Model& model);

/**
 * \brief Hand-written companions for models outside the generated registry.
 * \param model CPU model to match.
 * \return Its device hooks, or an empty optional when unported.
 */
std::optional<CudaThermodynamics> cuda_handwritten(const Model& model);

/**
 * \brief Build the fission-gas companion, complete enough for dispatch.
 *
 * Every hook the model requires exists: the symbols, the bulk Helmholtz
 * density, the pointwise density (the model declares needs_gradients(), so the
 * solver uses the derivative-aware one), the derived fields and the two
 * inventory fluxes. `cuda_handwritten` selects it after the thermal companion,
 * so a FissionGas CUDA run is no longer refused at preflight.
 *
 * \param model CPU model to match.
 * \return Device hooks for the exact FissionGas type, or no match.
 * \throws std::invalid_argument For a FissionGas carrying a manufactured
 *         (MMS) source callback, which has no device representation.
 */
std::optional<CudaThermodynamics> cuda_fission_gas(const Model& model);

/**
 * \brief Build the frozen periodic PoreMigration companion.
 *
 * The rho-primary, frozen-temperature, periodic problem is complete: the
 * linear symbols, the bulk free-energy density, the derivative-aware pointwise
 * density, the density flux and the seven non-affine derived names (`psi`,
 * `mu`, `T`, `rho_eq`, `chi`, `M_psi`, `rho`; `Theta` belongs to the affine
 * mode and is not answered). `cuda_handwritten` selects it after the thermal
 * and fission-gas companions, so such a run is no longer refused at preflight.
 * The evolving-temperature, potential-primary and held-gradient modes are
 * refused by the factory.
 *
 * \param model CPU model to match.
 * \return Device hooks for the exact PoreMigration type, or no match.
 * \throws std::invalid_argument For `evolve_temperature`, `evolve_potential`,
 *         a non-zero `imposed_gradient`, or an unexpected field layout.
 */
std::optional<CudaThermodynamics> cuda_pore_migration(const Model& model);

}  // namespace alouette::detail
