// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceFlexibleGmres.h
 * \brief Resident right-preconditioned flexible GMRES across Host and Device.
 * \author Tommaso Barani
 */
#pragma once

#include "core/ExecSpace.h"
#include "alouette/core/Field.h"
#include "alouette/core/FlexibleGmres.h"

#include <array>
#include <functional>
#include <memory>

namespace alouette::detail {

/// Abstract base for execution-space-resident flexible GMRES solvers.
class FieldFlexibleGmresBase {
 public:
  /// Collective field action; overwrites its second argument.
  using Action = std::function<void(const Field<double>&, Field<double>&)>;

  virtual ~FieldFlexibleGmresBase() = default;

  /// \brief Solve from zero, with a verified true residual.
  /// \param apply Collective linear action.
  /// \param precondition Collective (possibly variable) right inverse.
  /// \param rhs Input field in the solver's memory space.
  /// \param x Distinct output field in the same memory space, unchanged on failure.
  /// \param controls Uniform FGMRES controls.
  /// \param stats Optional local counters.
  /// \return Total Arnoldi iterations taken.
  virtual int solve(const Action& apply, const Action& precondition,
                    const Field<double>& rhs, Field<double>& x,
                    core::FlexibleGmresParams controls,
                    core::FlexibleGmresStats* stats = nullptr) = 0;
};

/**
 * \brief Resident Arnoldi workspace with a small, host-side Hessenberg solve.
 * \tparam Exec Kokkos execution space (`HostExec` or `DeviceExec`).
 */
template <class Exec>
class FieldFlexibleGmres final : public FieldFlexibleGmresBase {
 public:
  /// Collective field action; overwrites its second argument.
  using Action = FieldFlexibleGmresBase::Action;

  /// \brief Allocate fixed reusable Arnoldi vectors.
  /// \param shape Shape of this rank's vector slab.
  /// \param capacity Maximum supported restart length.
  /// \param mpi_comm Work communicator (opaque borrowed handle).
  FieldFlexibleGmres(const std::array<int, 3>& shape, int capacity, void* mpi_comm);
  ~FieldFlexibleGmres() override;

  /// \brief Solve from zero, with a verified true residual.
  /// \param apply Collective linear action.
  /// \param precondition Collective (possibly variable) right inverse.
  /// \param rhs Input field in Exec's memory space.
  /// \param x Distinct output field in Exec's memory space, unchanged on failure.
  /// \param controls Uniform FGMRES controls.
  /// \param stats Optional local counters.
  /// \return Total Arnoldi iterations taken.
  int solve(const Action& apply, const Action& precondition, const Field<double>& rhs,
            Field<double>& x, core::FlexibleGmresParams controls,
            core::FlexibleGmresStats* stats = nullptr) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

extern template class FieldFlexibleGmres<HostExec>;
#ifdef ALOUETTE_HAVE_GPU
extern template class FieldFlexibleGmres<DeviceExec>;
/// Compatibility alias for the device-resident flexible GMRES solver.
using DeviceFlexibleGmres = FieldFlexibleGmres<DeviceExec>;
#endif

}  // namespace alouette::detail
