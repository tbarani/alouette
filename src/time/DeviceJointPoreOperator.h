// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceJointPoreOperator.h
 * \brief Resident test6 residual, generated Jacobian and Schur actions.
 * \author Tommaso Barani
 */
#pragma once

#include "../core/ExecSpace.h"
#include "alouette/core/Execution.h"
#include "alouette/time/JointPoreOperator.h"
#include <memory>

namespace alouette::detail {

/**
 * \brief Portable test6 operator, with persistent scratch and cell-major field slabs.
 * \tparam Exec Kokkos execution space (HostExec or DeviceExec).
 */
template <class Exec>
class JointPoreOperatorDriver {
 public:
  /// \brief Allocate for a fixed grid and solver policy.
  /// \param grid Physical grid.
  /// \param model Constitutive model.
  /// \param p Joint controls; only dt may change between entries.
  /// \param transport MPI buffer location (`Staged` default, `Aware` opt-in).
  JointPoreOperatorDriver(const core::BoundaryGrid& grid, const PoreMigration& model,
                          const time::BoundaryPoreStepParams& p,
                          DeviceTransport transport = DeviceTransport::Staged);
  ~JointPoreOperatorDriver();

  /// \brief Freeze the accepted state for one step; fields remain borrowed.
  /// \param phi Accepted phase.
  /// \param psi Accepted potential.
  /// \param T Accepted temperature.
  /// \param Th Temperature history.
  /// \param dt Current step size.
  void begin(const Field<double>& phi, const Field<double>& psi, const Field<double>& T,
             const Field<double>& Th, double dt);
  /// \brief Apply the nonlinear residual to an increment.
  /// \param u Resident field with two stacked slabs `(nx,local_ny,2)`.
  /// \param out Residual in the same layout.
  /// \param scaled Apply the frozen row normalization.
  void residual(const Field<double>& u, Field<double>& out, bool scaled = true);
  /// \brief Cache coefficients and halos for one Newton correction.
  /// \param u Current joint increment.
  void linearize(const Field<double>& u);
  /// \brief Apply the nonsymmetric, four-block Jacobian.
  /// \param v Direction in stacked layout.
  /// \param out Image in stacked layout.
  /// \param scaled Apply the frozen row normalization.
  void jacobian(const Field<double>& v, Field<double>& out, bool scaled = true);
  /// \brief Apply the nonsymmetric, four-block Jacobian without collective finiteness checks.
  /// \param v Pre-validated direction in stacked layout.
  /// \param out Distinct pre-validated image in stacked layout.
  /// \param scaled Apply the frozen row normalization.
  void jacobian_unchecked(const Field<double>& v, Field<double>& out, bool scaled = true);
  /// \brief Apply the bounded inexact Schur right preconditioner.
  /// \param rhs Scaled right-hand side.
  /// \param out Preconditioned direction.
  void precondition(const Field<double>& rhs, Field<double>& out);
  /// \brief Compute the two global RMS norms.
  /// \param r Scaled residual.
  /// \return Phase and potential norms.
  std::pair<double, double> norms(const Field<double>& r) const;
  /// \return Counters for the current step attempt.
  const time::JointPoreStats& stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

extern template class JointPoreOperatorDriver<HostExec>;
#ifdef ALOUETTE_HAVE_GPU
extern template class JointPoreOperatorDriver<DeviceExec>;
/// Compatibility alias for the device joint pore operator.
using DeviceJointPoreOperator = JointPoreOperatorDriver<DeviceExec>;
#endif
}  // namespace alouette::detail
