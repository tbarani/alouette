// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file Problem.h
 * \brief Abstract multiphysics evolution problem interface and solve report.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/problems/PostProcessing.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {

/**
 * \brief Explicit, caller-owned MPI execution context for embedded problems.
 *
 * The context is a borrowed opaque `MPI_Comm` handle. It never falls back to
 * `MPI_COMM_WORLD`, duplicates the communicator, or finalizes MPI. The caller
 * must keep the communicator alive until every problem, model, plan,
 * diagnostic, and cell using it has been destroyed. All collectives made by
 * an object constructed with this context are scoped to exactly this
 * communicator.
 */
class ExecutionContext {
 public:
  /**
   * \brief Borrow an explicit communicator.
   * \param mpi_comm Non-null opaque `MPI_Comm` handle owned by the caller.
   * \throws std::invalid_argument If `mpi_comm` is null.
   */
  explicit ExecutionContext(void* mpi_comm) : mpi_comm_(mpi_comm) {
    if (mpi_comm_ == nullptr) {
      throw std::invalid_argument(
          "ExecutionContext: an explicit non-null communicator is required");
    }
  }

  /// \return The borrowed opaque communicator handle.
  void* mpiComm() const noexcept { return mpi_comm_; }

  /// \return False; communicator ownership remains with the caller.
  bool ownsMpiComm() const noexcept { return false; }

  /// \return Number of ranks in the live borrowed communicator (noncollective).
  int size() const;

 private:
  void* mpi_comm_;
};

/**
 * \brief Outcome of a single `Problem::solve()` or `Coupling::execute()` call.
 */
struct SolveReport {
  bool converged{true};  ///< True if the solve converged within tolerances.
  int iterations{0};  ///< Number of nonlinear or coupling iterations performed.
  double residual{0.0};  ///< Final reported residual norm.
  double tolerance{0.0};  ///< Convergence threshold associated with `residual`.
  std::string failing_problem;  ///< Name of the failing problem (empty when converged).
  Parameters metrics;  ///< Problem- or coupling-specific diagnostic metrics.
};

/**
 * \brief Abstract multiphysics problem operating on a shared `FieldState`.
 *
 * Modeled on `mfem_mgis::AbstractNonLinearEvolutionProblem`: each problem
 * declares the field names it reads and writes, solves one time step in place
 * on `state`, participates in transactional `update()` / `revert()` hooks, and
 * owns attached `PostProcessing` observers.
 */
class Problem {
 public:
  /**
   * \brief Virtual default destructor.
   */
  virtual ~Problem() = default;

  /**
   * \brief Human-readable problem identifier.
   * \return Problem name.
   */
  virtual std::string name() const = 0;

  /**
   * \brief Field names read from `FieldState` during `solve()`.
   * \return Ordered list of read field names.
   */
  virtual std::vector<std::string> reads() const = 0;

  /**
   * \brief Field names written to `FieldState` during `solve()`.
   * \return Ordered list of written field names.
   */
  virtual std::vector<std::string> writes() const = 0;

  /**
   * \brief Optional problem initialization hook executed before time stepping.
   * \param state Shared field state to inspect or initialize.
   */
  virtual void initialize(FieldState& state);

  /**
   * \brief Merge solver parameter overrides into `solver_params_`.
   * \param params Solver configuration overrides.
   */
  virtual void setSolverParameters(const Parameters& params);

  /**
   * \brief Advance or evaluate this problem on `state` over `[t, t + dt]`.
   * \param state Shared field state holding current (`s1`) and previous (`s0`) buffers.
   * \param t     Start time of the step.
   * \param dt    Time-step size.
   * \return Convergence status, iterations, residual, and diagnostics.
   */
  virtual SolveReport solve(FieldState& state, double t, double dt) = 0;

  /**
   * \brief Snapshot accepted state before entering a transactional trial step.
   *
   * Default implementation snapshots `last_report_` so `revert()` restores the
   * last accepted report after a failed or non-converged coupling attempt.
   *
   * \param state Shared field state before the first sweep of the trial.
   * \param dt    Proposed time-step size.
   */
  virtual void beginTrial(const FieldState& state, double dt);

  /**
   * \brief Commit hook called after a successful `state.update()`.
   * \param state Shared field state after promotion.
   */
  virtual void update(FieldState& state);

  /**
   * \brief Rollback hook called after a failed step invokes `state.revert()`.
   * \param state Shared field state after restoration.
   */
  virtual void revert(FieldState& state);

  /**
   * \brief Attach an owning post-processing observer to this problem.
   * \param pp Non-null post-processing instance.
   * \throws std::invalid_argument If `pp` is null.
   */
  void addPostProcessing(std::unique_ptr<PostProcessing> pp);

  /**
   * \brief Execute all attached post-processing observers using `last_report_.metrics`.
   * \param state Current field state.
   * \param t     Current simulation time.
   * \param dt    Current time-step size.
   */
  void executePostProcessings(const FieldState& state, double t, double dt);

  /**
   * \brief Retrieve the report produced by the most recent solve.
   * \return Const reference to `last_report_`.
   */
  const SolveReport& lastReport() const noexcept;

  /**
   * \brief Return a canonical JSON string identifying this problem configuration.
   * \return Sorted-key JSON encoding `name`, `reads`, `writes`, and `solver_params_`.
   */
  virtual std::string identity() const;

 protected:
  Parameters solver_params_;  ///< Merged solver parameter overrides.
  SolveReport last_report_;  ///< Most recent solve report.
  SolveReport accepted_report_;  ///< Snapshot of `last_report_` captured at `beginTrial`.
  bool has_accepted_report_{false};  ///< True while a default report trial is active.
  std::vector<std::unique_ptr<PostProcessing>> post_processings_;  ///< Attached observers.
};

}  // namespace alouette
