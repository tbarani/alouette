// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceBoundaryPore.h
 * \brief Resident workspace and transaction for the joint boundary-pore driver.
 * \author Tommaso Barani
 */
#pragma once

#include "DeviceJointPoreOperator.h"
#include "../core/DeviceFlexibleGmres.h"
#include "../fft/FieldRealTransform.h"
#include "../thermal/DeviceBoundaryConduction.h"

namespace alouette::detail {

/// CUDA execution implementation of JointTest6.
class DeviceBoundaryPore {
 public:
  /// \brief Construct persistent workspace from the solver's immutable configuration.
  /// \param solver Driver whose accepted arrays are CUDA-resident.
  explicit DeviceBoundaryPore(time::BoundaryPoreSolver& solver);
  /// \brief Run an accepted-state transaction.
  /// \param solver Driver owning the accepted fields and diagnostics.
  void step(time::BoundaryPoreSolver& solver);
  /// \brief Promote a validated host snapshot, reconstructing rho on this backend.
  /// \param solver Driver owning accepted storage.
  /// \param state Validated host arrays and time.
  void import_state(time::BoundaryPoreSolver& solver, const time::BoundaryPoreState& state);
  /// \brief Solve zero-source heat and update the initial potential and concentration.
  /// \param solver Driver owning the time-zero state.
  /// \param seed New analytic host fields, or null to use the accepted state.
  /// \param observe Optional host observer, called before committing a new seed.
  /// \return Accepted heat diagnostics.
  time::BoundaryPoreInitialHeat prepare(time::BoundaryPoreSolver& solver,
      const time::BoundaryPoreState* seed = nullptr,
      const time::BoundaryPoreInitialObserver& observe = {});
  /// \brief Reduce the four contour moments on device before the MPI reduction.
  /// \param solver Driver owning the accepted phase.
  /// \return Global contour moments.
  static std::array<double, 4> moments(const time::BoundaryPoreSolver& solver);

 private:
  static void check_accepted(const time::BoundaryPoreSolver& solver);
  DeviceJointPoreOperator op_;
  DeviceFlexibleGmres gmres_;
  FieldRealTransform transform_;
  Field<double> increment_, residual_, rhs_, correction_, trial_, trial_residual_;
  Field<double> phi_, psi_, temperature_, rho_, k_, latent_;
  DeviceBoundaryConduction heat_;
};
}  // namespace alouette::detail
