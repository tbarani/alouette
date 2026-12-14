// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceFlexibleGmres.h
 * \brief Resident right-preconditioned flexible GMRES.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Field.h"
#include "alouette/core/FlexibleGmres.h"

#include <array>
#include <memory>

namespace alouette::detail {

/// Resident Arnoldi workspace with a small, host-side Hessenberg solve.
class DeviceFlexibleGmres {
 public:
  /// Collective CUDA action; overwrites its second argument.
  using Action = std::function<void(const Field<double>&, Field<double>&)>;

  /// \brief Allocate fixed reusable Arnoldi vectors.
  /// \param shape Shape of this rank's vector slab.
  /// \param capacity Maximum supported restart length.
  /// \param mpi_comm Work communicator (opaque borrowed handle).
  DeviceFlexibleGmres(const std::array<int, 3>& shape, int capacity, void* mpi_comm);
  ~DeviceFlexibleGmres();

  /// \brief Solve from zero, with a verified true residual.
  /// \param apply Collective linear action.
  /// \param precondition Collective (possibly variable) right inverse.
  /// \param rhs Input device field.
  /// \param x Distinct device output field, unchanged on failure.
  /// \param controls Uniform FGMRES controls.
  /// \param stats Optional local counters.
  /// \return Total Arnoldi iterations taken.
  int solve(const Action& apply, const Action& precondition, const Field<double>& rhs,
            Field<double>& x, core::FlexibleGmresParams controls,
            core::FlexibleGmresStats* stats = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace alouette::detail
