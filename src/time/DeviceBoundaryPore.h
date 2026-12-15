// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceBoundaryPore.h
 * \brief Resident workspace and transaction for the joint boundary-pore driver.
 * \author Tommaso Barani
 */
#pragma once

#include "../core/ExecSpace.h"
#include "DeviceJointPoreOperator.h"
#include "../core/DeviceFlexibleGmres.h"
#include "../fft/FieldRealTransform.h"
#include "../thermal/DeviceBoundaryConduction.h"

#include <array>
#include <memory>

namespace alouette::detail {

/// Abstract execution driver for the JointTest6 boundary-pore path.
class BoundaryPoreDriverBase {
 public:
  virtual ~BoundaryPoreDriverBase() = default;
  /// \brief Run an accepted-state transaction.
  /// \param solver Driver owning the accepted fields and diagnostics.
  virtual void step(time::BoundaryPoreSolver& solver) = 0;
  /// \brief Promote a validated host snapshot, reconstructing rho on this backend.
  /// \param solver Driver owning accepted storage.
  /// \param state Validated host arrays and time.
  virtual void import_state(time::BoundaryPoreSolver& solver,
                            const time::BoundaryPoreState& state) = 0;
  /// \brief Solve zero-source heat and update the initial potential and concentration.
  /// \param solver Driver owning the time-zero state.
  /// \param seed New analytic host fields, or null to use the accepted state.
  /// \param observe Optional host observer, called before committing a new seed.
  /// \return Accepted heat diagnostics.
  virtual time::BoundaryPoreInitialHeat prepare(
      time::BoundaryPoreSolver& solver,
      const time::BoundaryPoreState* seed = nullptr,
      const time::BoundaryPoreInitialObserver& observe = {}) = 0;
  /// \brief Reduce the four contour moments before the MPI reduction.
  /// \param solver Driver owning the accepted phase.
  /// \return Global contour moments.
  virtual std::array<double, 4> moments(const time::BoundaryPoreSolver& solver) const = 0;
};

/**
 * \brief Resident workspace and transaction for the joint boundary-pore driver.
 * \tparam Exec Kokkos execution space (`HostExec` or `DeviceExec`).
 */
template <class Exec>
class BoundaryPoreDriver final : public BoundaryPoreDriverBase {
 public:
  /// \brief Construct persistent workspace from the solver's immutable configuration.
  /// \param solver Driver whose accepted arrays match `Exec` residency.
  explicit BoundaryPoreDriver(time::BoundaryPoreSolver& solver);
  /// \brief Run an accepted-state transaction.
  /// \param solver Driver owning the accepted fields and diagnostics.
  void step(time::BoundaryPoreSolver& solver) override;
  /// \brief Promote a validated host snapshot, reconstructing rho on this backend.
  /// \param solver Driver owning accepted storage.
  /// \param state Validated host arrays and time.
  void import_state(time::BoundaryPoreSolver& solver,
                    const time::BoundaryPoreState& state) override;
  /// \brief Solve zero-source heat and update the initial potential and concentration.
  /// \param solver Driver owning the time-zero state.
  /// \param seed New analytic host fields, or null to use the accepted state.
  /// \param observe Optional host observer, called before committing a new seed.
  /// \return Accepted heat diagnostics.
  time::BoundaryPoreInitialHeat prepare(
      time::BoundaryPoreSolver& solver,
      const time::BoundaryPoreState* seed = nullptr,
      const time::BoundaryPoreInitialObserver& observe = {}) override;
  /// \brief Reduce the four contour moments before the MPI reduction.
  /// \param solver Driver owning the accepted phase.
  /// \return Global contour moments.
  std::array<double, 4> moments(const time::BoundaryPoreSolver& solver) const override;

 private:
  static void check_accepted(const time::BoundaryPoreSolver& solver);
  JointPoreOperatorDriver<Exec> op_;
  FieldFlexibleGmres<Exec> gmres_;
  FieldRealTransform transform_;
  Field<double> increment_, residual_, rhs_, correction_, trial_, trial_residual_;
  Field<double> phi_, psi_, temperature_, rho_, k_, latent_;
  BoundaryConductionDriver<Exec> heat_;
};

/**
 * \brief Construct a JointTest6 driver for the requested execution kind.
 * \param exec   Target execution space (`Host` or `Device`).
 * \param solver Owning boundary-pore solver.
 * \return Owning `BoundaryPoreDriverBase` instance.
 */
std::unique_ptr<BoundaryPoreDriverBase> make_boundary_pore_driver(
    ExecutionKind exec, time::BoundaryPoreSolver& solver);

extern template class BoundaryPoreDriver<HostExec>;
#ifdef ALOUETTE_HAVE_GPU
extern template class BoundaryPoreDriver<DeviceExec>;
/// Compatibility alias for the device boundary-pore driver.
using DeviceBoundaryPore = BoundaryPoreDriver<DeviceExec>;
#endif
}  // namespace alouette::detail
