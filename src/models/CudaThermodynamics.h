// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CudaThermodynamics.h
 * \brief Internal dispatch for generated CUDA thermodynamics.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/models/Model.h"

#include <span>

namespace alouette::detail {

/**
 * \brief Rank-local, synchronous device hooks for one generated model.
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
  /// Write L and P for the given field index from the local resident k-squared field.
  void (*symbols)(int, const Field<double>&, ComplexField&, ComplexField&);
  /// Write all explicit real-space densities from the input state.
  void (*density)(const ConstFields&, const Fields&);
  /// Write the local bulk free-energy density from the input state.
  void (*bulk)(const ConstFields&, Field<double>&);
  /// Write the manufactured source for a field at a given time; null when absent.
  void (*source)(int, const SpectralGrid&, double, Field<double>&);
  /// Optional recovered derived field ("mu"); null when the family provides none.
  bool (*derived)(const std::string&, const ConstFields&, Field<double>&) = nullptr;
  /// Optional derivative-aware density; null when the family is derivative-free.
  void (*density3)(const ConstFields&, const ConstFields& grad, const ConstFields& lap,
                   const Fields&) = nullptr;
  /// Optional pointwise flux; null when the family has no flux hook.
  void (*flux)(const ConstFields&, const ConstFields& grad, Fields&) = nullptr;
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
    return derived(name, state, out);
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
 * \brief Find a companion by concrete generated CPU type, not by model name.
 * \param model CPU model to match.
 * \return Its CUDA hooks.
 * \throws std::invalid_argument For an unsupported model.
 */
const CudaThermodynamics& cuda_thermodynamics(const Model& model);

}  // namespace alouette::detail
