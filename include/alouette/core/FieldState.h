// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file FieldState.h
 * \brief Named two-state (current / previous) field storage manager.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Coefficient.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/SpectralGrid.h"

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace alouette {

/**
 * \brief Manager of named `Field<double>` slabs with optional two-state
 *        history (`current` = s1, `previous` = s0), following MGIS's
 *        `MaterialStateManager` idiom.
 *
 * Insertion order is preserved by `fieldNames()`. Owning fields are allocated
 * at the configured execution residency (`Host` or device); `bindField()` can
 * instead install a compatible borrowed current buffer. Calling `update()`
 * copies `current -> previous` for all fields carrying history using
 * `Field::copyFrom` (zero-copy D2D on device); `revert()` copies
 * `previous -> current`.
 */
class FieldState {
 public:
  /**
   * \brief Construct state storage on a periodic `SpectralGrid`.
   *
   * When any local extent or offset is negative (`-1`), the corresponding
   * global extent or `grid.{ox0,oy0,oz0}` is used.
   *
   * \param grid      Periodic grid describing global extents and lengths.
   * \param execution Execution space determining field residency.
   * \param local_nx  Local extent along axis 0, or `-1` for `grid.Nx`.
   * \param local_ny  Local extent along axis 1, or `-1` for `grid.Ny`.
   * \param local_nz  Local extent along axis 2, or `-1` for `grid.Nz`.
   * \param ox0       Global offset along axis 0, or `-1` for `grid.ox0`.
   * \param oy0       Global offset along axis 1, or `-1` for `grid.oy0`.
   * \param oz0       Global offset along axis 2, or `-1` for `grid.oz0`.
   * \throws std::invalid_argument If the resulting local slab is invalid.
   */
  explicit FieldState(const SpectralGrid& grid,
                      ExecutionKind execution = ExecutionKind::Host,
                      int local_nx = -1, int local_ny = -1, int local_nz = -1,
                      int ox0 = -1, int oy0 = -1, int oz0 = -1);

  /**
   * \brief Construct state storage on a cell-centred 2D `BoundaryGrid`.
   * \param grid      Distributed boundary grid (uses row/physical layout).
   * \param execution Execution space determining field residency.
   */
  explicit FieldState(const core::BoundaryGrid& grid,
                      ExecutionKind execution = ExecutionKind::Host);

  /**
   * \brief Execution space selected for this state manager.
   * \return Configured `ExecutionKind`.
   */
  ExecutionKind execution() const noexcept { return execution_; }

  /**
   * \brief Memory residency of all managed fields.
   * \return `FieldResidency::Host` for Host execution, or device residency otherwise.
   */
  FieldResidency residency() const noexcept { return residency_; }

  /**
   * \brief Geometry metadata shared by all managed fields.
   * \return Reference to the internal `CoefficientGrid`.
   */
  const CoefficientGrid& geometry() const noexcept { return geometry_; }

  /**
   * \brief Local slab extents `(local_nx, local_ny, local_nz)`.
   * \return Array of local extents matching every field's `shape3()`.
   */
  std::array<int, 3> localShape() const noexcept {
    return {geometry_.local_nx, geometry_.local_ny, geometry_.local_nz};
  }

  /**
   * \brief Register and allocate a new named field.
   * \param name         Non-empty unique field name.
   * \param with_history True to also allocate a `previous` (`s0`) buffer.
   * \throws std::invalid_argument If `name` is empty or already exists.
   */
  void addField(const std::string& name, bool with_history = true);

  /**
   * \brief Bind a named external buffer, adding or rebinding its current state.
   *
   * The binding must match the local shape, global offsets, scalar type, and
   * residency of this state manager. Borrowed entries have no implicit history
   * buffer; rebinding an entry that already has history is refused.
   *
   * \param binding External buffer description.
   * \throws std::invalid_argument On an incompatible layout.
   * \throws std::logic_error On rebinding an entry with history.
   */
  void bindField(const FieldBinding& binding);

  /**
   * \brief Rebind an already registered named external buffer.
   * \param binding New external buffer description.
   * \throws std::out_of_range If the name is not registered.
   * \throws std::invalid_argument On an incompatible layout.
   */
  void rebindField(const FieldBinding& binding);

  /**
   * \brief Check whether a registered field aliases external storage.
   * \param name Field name to query.
   * \return True only for a registered borrowed field.
   */
  bool isBorrowed(const std::string& name) const noexcept;

  /**
   * \brief Return the external descriptor for a borrowed field.
   *
   * The descriptor is returned by value: the copy is a stable snapshot that
   * keeps describing the buffer it was taken from across later
   * `rebindField()` calls, and it retains the binding lifetime token, so
   * the referenced allocation stays alive as long as the copy does, even
   * after this state manager is rebound or destroyed.
   *
   * \param name Registered borrowed field name.
   * \return A copy of the descriptor used for the current binding.
   * \throws std::out_of_range If the name is not registered.
   * \throws std::logic_error If the field is owning rather than borrowed.
   */
  FieldBinding binding(const std::string& name) const;

  /**
   * \brief Check whether a field name is registered.
   * \param name Field name to query.
   * \return True if the field exists.
   */
  bool hasField(const std::string& name) const noexcept;

  /**
   * \brief Check whether a registered field carries a `previous` history buffer.
   * \param name Field name to query.
   * \return True if the field exists and was added with `with_history = true`.
   */
  bool hasHistory(const std::string& name) const noexcept;

  /**
   * \brief List all registered field names in insertion order.
   * \return Vector of field names.
   */
  std::vector<std::string> fieldNames() const;

  /**
   * \brief Mutable access to a field's current (`s1`) state.
   * \param name Registered field name.
   * \return Reference to the current `Field<double>`.
   * \throws std::out_of_range If `name` is not registered.
   */
  Field<double>& current(const std::string& name);

  /**
   * \brief Read-only access to a field's current (`s1`) state.
   * \param name Registered field name.
   * \return Const reference to the current `Field<double>`.
   * \throws std::out_of_range If `name` is not registered.
   */
  const Field<double>& current(const std::string& name) const;

  /**
   * \brief Mutable access to a field's previous (`s0`) state.
   * \param name Registered field name.
   * \return Reference to the previous `Field<double>`.
   * \throws std::out_of_range If `name` is not registered.
   * \throws std::logic_error If the field was registered without history.
   */
  Field<double>& previous(const std::string& name);

  /**
   * \brief Read-only access to a field's previous (`s0`) state.
   * \param name Registered field name.
   * \return Const reference to the previous `Field<double>`.
   * \throws std::out_of_range If `name` is not registered.
   * \throws std::logic_error If the field was registered without history.
   */
  const Field<double>& previous(const std::string& name) const;

  /**
   * \brief Evaluate a coefficient into a field's `current` (`s1`) buffer.
   * \param name  Registered field name.
   * \param coeff Coefficient functor to evaluate.
   * \param t     Evaluation time.
   * \throws std::out_of_range If `name` is not registered.
   */
  void project(const std::string& name, const Coefficient& coeff,
               double t = 0.0);

  /**
   * \brief Evaluate a coefficient into `current` and mirror into `previous` if present.
   * \param name  Registered field name.
   * \param coeff Coefficient functor to evaluate.
   * \param t     Evaluation time.
   * \throws std::out_of_range If `name` is not registered.
   */
  void initializeField(const std::string& name, const Coefficient& coeff,
                        double t = 0.0);

  /**
   * \brief Promote `current -> previous` for every field carrying history.
   */
  void update();

  /**
   * \brief Restore `previous -> current` for every field carrying history.
   */
  void revert();

  /**
   * \brief Collectively verify all `current` fields contain only finite values.
   *
   * Collective over `mpi_comm`: coordinates rank-local checks via
   * `core::collectiveFailure` so every rank throws uniformly if any rank has
   * a non-finite entry.
   *
   * \param mpi_comm Opaque MPI communicator (`void*`, must not be null).
   * \throws std::invalid_argument If `mpi_comm` is null.
   * \throws std::runtime_error Uniformly on all ranks if any entry is non-finite.
   */
  void checkFinite(void* mpi_comm) const;

  /**
   * \brief Gather ordered read-only views of named `current` fields.
   * \param names Ordered list of registered field names.
   * \return Vector of const field references matching `names`.
   * \throws std::out_of_range If any name is not registered.
   */
  std::vector<std::reference_wrapper<const Field<double>>> constViews(
      const std::vector<std::string>& names) const;

  /**
   * \brief Gather ordered mutable views of named `current` fields.
   * \param names Ordered list of registered field names.
   * \return Vector of mutable field references matching `names`.
   * \throws std::out_of_range If any name is not registered.
   */
  std::vector<std::reference_wrapper<Field<double>>> mutableViews(
      const std::vector<std::string>& names);

 private:
  struct Entry {
    std::string name;
    std::unique_ptr<Field<double>> current;
    std::unique_ptr<Field<double>> previous;
    FieldBinding binding{};
    bool borrowed{false};
  };

  const Entry& findEntry(const std::string& name) const;
  Entry& findEntry(const std::string& name);

  ExecutionKind execution_;
  FieldResidency residency_;
  CoefficientGrid geometry_;
  std::vector<Entry> entries_;
  std::unordered_map<std::string, std::size_t> index_;
};

}  // namespace alouette
