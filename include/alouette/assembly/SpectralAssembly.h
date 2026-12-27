// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file SpectralAssembly.h
 * \brief Spectral `Model` adapter and owning factories for `ResolvedSystem`.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/equations/EquationSystem.h"
#include "alouette/models/Model.h"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace alouette {

/**
 * \brief Immutable `Model` adapter assembled from a `ResolvedSystem`.
 *
 * Owns a value-semantic `ResolvedSystem` snapshot with no mutable solver
 * scratch, MPI handles, or Kokkos objects. Compatible with
 * `StabilizedSemiImplicit` on both Host and opt-in Device execution paths.
 *
 * Layout and balance are kept distinct: `nNonconserved()`/`nConserved()` follow
 * the canonical slot partition, while `conservesMass(slot)` returns `true`
 * only for evolved fields whose resolved balance is `BalanceClass::Closed`.
 */
class SpectralModel final : public Model {
 public:
  /**
   * \brief Construct an assembled spectral model from an immutable resolved snapshot.
   * \param resolved Immutable resolved system produced by `resolve()`.
   */
  explicit SpectralModel(ResolvedSystem resolved);

  /// \return The immutable `ResolvedSystem` backing this adapter.
  const ResolvedSystem& resolvedSystem() const noexcept { return resolved_; }

  /**
   * \brief Return the canonical slot index for a semantic field name.
   * \param name Field or input name.
   * \return Slot index in `[0, nFields())`.
   * \throws std::invalid_argument If `name` is unknown.
   */
  int fieldSlot(const std::string& name) const;

  /// \return Declared energy policy of the resolved system.
  EnergyPolicy energyPolicy() const noexcept;
  /// \return True when the resolved system declares an energy functional.
  bool hasEnergy() const noexcept;
  /// \return True if any evolved field carries two or more density multiplier groups.
  bool hasMultiGroupDensity() const noexcept;
  /// \return Total active density multiplier groups across all evolved fields.
  std::size_t densityGroupCount() const noexcept;
  /// \return Deterministic human-readable summary of the assembled plan.
  std::string planSummary() const;

  /// \return Leading nonconserved field count.
  int nNonconserved() const override;
  /// \return Trailing conserved field count.
  int nConserved() const override;
  /**
   * \brief Semantic name of canonical slot `field`.
   * \param field Canonical slot index.
   * \return Field or input name.
   */
  std::string fieldName(int field) const override;
  /**
   * \brief Per-field derivative, flux, and frozen capabilities.
   * \param field Canonical slot index.
   * \return Capability flags for `field`.
   */
  FieldCapabilities fieldCapabilities(int field) const override;
  /// \return True if any field requires spectral gradients or Laplacians.
  bool needsGradients() const override;
  /**
   * \brief Query whether the field is the target of conservative transport.
   * \param field Canonical slot index.
   * \return Whether the target receives a flux.
   */
  bool hasFlux(int field) const override;
  /**
   * \brief Evaluate untransformed summed transport fluxes, without the numerical reference split.
   * \param u Real input snapshot.
   * \param d Derivatives of the same snapshot.
   * \param J Writable flux components for active targets.
   */
  void fluxDensity(const ConstFields& u, const FieldDerivatives& d, Fields& J) const override;

  /**
   * \brief Diagonal linear spectral symbol \verbatim L_a(k) \endverbatim.
   * \param field Canonical slot index.
   * \param grid  Authoritative grid with global offsets.
   * \param L     Output complex symbol slab.
   */
  void linearSymbol(int field, const SpectralGrid2D& grid,
                    Field<std::complex<double>>& L) const override;
  /**
   * \brief Diagonal nonlinear spectral symbol \verbatim P_a(k) \endverbatim.
   * \param field Canonical slot index.
   * \param grid  Authoritative grid with global offsets.
   * \param P     Sole group's multiplier, or zero for frozen and group-less slots.
   * \throws std::logic_error If the slot needs multiple density multipliers.
   */
  void nonlinearSymbol(int field, const SpectralGrid2D& grid,
                       Field<std::complex<double>>& P) const override;
  /**
   * \brief Evaluate explicit real-space densities from one simultaneous snapshot.
   * \param u Read-only real fields in canonical slot order.
   * \param N Writable real-space densities in canonical slot order.
   * \throws std::logic_error If any slot needs multiple density multipliers.
   */
  void explicitRhs(const ConstFields& u, const Fields& N) const override;
  /**
   * \brief Evaluate explicit real-space densities from one simultaneous snapshot.
   * \param u Read-only real fields in canonical slot order.
   * \param d Field derivatives (unused by single-group density evaluation).
   * \param N Writable real-space densities in canonical slot order.
   * \throws std::logic_error If any slot needs multiple density multipliers.
   */
  void explicitRhs(const ConstFields& u, const FieldDerivatives& d,
                   const Fields& N) const override;
  /**
   * \brief Evaluate a named pointwise derived output from the supplied full state.
   * \param name Derived output identifier.
   * \param u Unfiltered real state in canonical field order.
   * \param out Destination slab, untouched for unknown names.
   * \return Whether the named output exists.
   */
  bool derivedField(const std::string& name, const ConstFields& u,
                    Field<double>& out) const override;
  /**
   * \brief Stabilization constant \verbatim S_a \endverbatim for canonical slot `field`.
   * \param field Canonical slot index.
   * \return Stabilization value (0 for inputs).
   */
  double stabilization(int field) const override;
  /**
   * \brief Gradient energy coefficient \verbatim kappa_a \endverbatim for slot `field`.
   * \param field Canonical slot index.
   * \return Gradient coefficient (0 for inputs).
   */
  double gradientCoeff(int field) const override;
  /**
   * \brief Whether slot `field` has a proven closed evolved balance.
   * \param field Canonical slot index.
   * \return True only for evolved fields with `BalanceClass::Closed`.
   */
  bool conservesMass(int field) const override;
  /**
   * \brief Bulk energy density query (evaluates each declared bulk law once).
   * \param u   Read-only real fields.
   * \param out Output energy density slab.
   * \throws std::logic_error When `EnergyPolicy::None` or no bulk law is attached.
   */
  void bulkDensity(const ConstFields& u, Field<double>& out) const override;
  /// \return System name.
  std::string name() const override;
  /// \return Canonical `equation_system_v1` JSON physics definition.
  std::string physicsDefinition() const override;

 private:
  ResolvedSystem resolved_;
};

/**
 * \brief Collectively validate external buffers against an assembled system.
 *
 * Bindings are matched by semantic name and role, never by declaration order.
 * Every evolved field must be ReadWrite and every frozen input ReadOnly. The
 * current direct path accepts contiguous Host buffers with matching local
 * extents/offsets and `FieldSynchronization::None`; unsupported layouts and
 * explicit staging requests are refused before execution. Overlapping local
 * buffer ranges are rejected as aliases. All ranks must call this function.
 *
 * \param resolved Immutable assembled physics and canonical field roles.
 * \param local_shape Expected local `(Nx, Ny, Nz)` slab extents.
 * \param global_offsets Expected global `(ox0, oy0, oz0)` slab origin.
 * \param bindings External buffers in any order.
 * \param mpi_comm Opaque communicator; nullptr uses the Runtime communicator.
 * \return Direct/staging copy accounting for the validated binding set.
 * \throws std::runtime_error Uniformly when any rank has an invalid binding.
 */
FieldBindingReport validateSpectralBindings(
    const ResolvedSystem& resolved, const std::array<int, 3>& local_shape,
    const std::array<int, 3>& global_offsets,
    const std::vector<FieldBinding>& bindings, void* mpi_comm = nullptr);

/**
 * \brief Validate and borrow external buffers in canonical spectral slot order.
 *
 * The returned Fields alias the supplied buffers and retain any lifetime
 * tokens. No full-field import or export copy is made. The caller must keep
 * caller-owned buffers alive and synchronize them around execution.
 *
 * \param resolved Immutable assembled physics and canonical field roles.
 * \param local_shape Expected local `(Nx, Ny, Nz)` slab extents.
 * \param global_offsets Expected global `(ox0, oy0, oz0)` slab origin.
 * \param bindings External buffers in any order.
 * \param mpi_comm Opaque communicator; nullptr uses the Runtime communicator.
 * \return One borrowed Field per canonical slot.
 * \throws std::runtime_error Uniformly when any rank has an invalid binding.
 */
std::vector<Field<double>> borrowSpectralFields(
    const ResolvedSystem& resolved, const std::array<int, 3>& local_shape,
    const std::array<int, 3>& global_offsets,
    const std::vector<FieldBinding>& bindings, void* mpi_comm = nullptr);

/**
 * \brief Assemble an owning `SpectralModel` from an immutable `ResolvedSystem`.
 * \param resolved Resolved system snapshot.
 * \return Owning handle compatible with `Model` and spectral integrators.
 */
std::unique_ptr<SpectralModel> assembleSpectral(const ResolvedSystem& resolved);

/**
 * \brief Resolve and assemble an owning `SpectralModel` from an `EquationSystem`.
 * \param system Equation system builder to validate and snapshot.
 * \return Owning handle compatible with `Model` and spectral integrators.
 * \throws std::invalid_argument Propagated from `resolve()` on invalid input.
 */
std::unique_ptr<SpectralModel> assembleSpectral(const EquationSystem& system);

}  // namespace alouette
