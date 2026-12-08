// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file JointPoreOperator.h
 * \brief Distributed test6 increment residual, four-block action and preconditioner.
 * \author Tommaso Barani
 */
#pragma once
#include "alouette/core/FlexibleGmres.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/time/BoundaryPoreTypes.h"
#include <memory>

namespace alouette::time {
/**
 * \brief Local, diagnostic-only counters for one joint operator.
 *
 * The counters are accumulated by the rank that calls the operator and never
 * enter a stopping decision or a collective. They exist so the nested Newton /
 * FGMRES / Schur cost can be attributed without changing the numerical path.
 */
struct JointPoreStats {
  std::size_t residual_evaluations = 0;      ///< Nonlinear residual evaluations.
  std::size_t jacobian_actions = 0;          ///< Full four-block Jacobian actions.
  std::size_t preconditioner_applications = 0; ///< Right-preconditioner applications.
  std::size_t schur_iterations = 0;          ///< Inner approximate-Schur PCG iterations.
  std::size_t schur_cap_hits = 0;            ///< Inner PCG applications that hit the cap.
  std::size_t halo_exchanges = 0;            ///< MPI_Sendrecv calls in `pad`.
};
/**
 * \brief One step's fixed histories and nonlinear block operator.
 *
 * Vectors are [local phase increment, local potential increment].
 * Public actions are collective; the object owns copies of entry histories.
 */
class JointPoreOperator {
 public:
  /**
   * \brief Construct persistent operator workspace for a fixed grid, model, and policy.
   * \param grid   Distributed rectangle.
   * \param model  Borrowed thermodynamics.
   * \param params Uniform step controls (`dt` may be updated by `begin`).
   */
  JointPoreOperator(const core::BoundaryGrid& grid, const PoreMigration& model,
                    const BoundaryPoreStepParams& params);

  /**
   * \brief Freeze accepted fields and row scaling for one joint solve.
   * \param grid Distributed rectangle.
   * \param model Borrowed thermodynamics.
   * \param params Uniform step controls.
   * \param state Accepted fields and explicit temperature history.
   */
  JointPoreOperator(const core::BoundaryGrid& grid, const PoreMigration& model,
                    const BoundaryPoreStepParams& params, const BoundaryPoreState& state);
  /// Release owned work buffers.
  ~JointPoreOperator();

  /**
   * \brief Bind a new step's accepted fields and time step without reallocating persistent plans/faces.
   * \param phi       Accepted phase field slab.
   * \param psi       Accepted potential slab.
   * \param T         Accepted temperature slab (positive).
   * \param T_history Previous temperature history slab (positive).
   * \param dt        Current step size [s].
   */
  void begin(const Field<double>& phi, const Field<double>& psi,
             const Field<double>& T, const Field<double>& T_history, double dt);
  /**
   * \brief Evaluate the nonlinear increment residual.
   * \param increment Local phase/potential increments.
   * \param out Residual, resized and filled.
   * \param scaled Apply fixed per-cell equation scaling.
   */
  void residual(const core::KrylovVector& increment, core::KrylovVector& out,
                bool scaled=true) const;
  /**
   * \brief Cache all four blocks at an iterate.
   * \param increment Local phase/potential increments.
   */
  void linearize(const core::KrylovVector& increment);
  /**
   * \brief Apply the cached full Jacobian, including differentiated face RHS.
   * \param direction Local increment direction.
   * \param out Result, resized and filled.
   * \param scaled Apply equation scaling.
   */
  void jacobian(const core::KrylovVector& direction, core::KrylovVector& out,
                bool scaled=true) const;
  /**
   * \brief Apply the inexact block-elimination right preconditioner.
   * \param rhs Scaled residual-space vector.
   * \param out Unscaled increment-space vector.
   */
  void precondition(const core::KrylovVector& rhs, core::KrylovVector& out) const;
  /**
   * \brief Normalized RMS for each equation, globally reduced.
   * \param scaled_residual Residual with row scaling applied.
   * \return Phase and potential RMS separately.
   */
  std::pair<double,double> norms(const core::KrylovVector& scaled_residual) const;
  /**
   * \brief Local diagnostic counters accumulated since construction.
   * \return The counters; they never affect a numerical decision.
   */
  const JointPoreStats& stats() const;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace alouette::time
