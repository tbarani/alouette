// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file Coupling.h
 * \brief Transactional staggered and Picard coupling drivers over `Problem`.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/FieldState.h"
#include "alouette/problems/Problem.h"
#include "alouette/time/AdaptiveTimeController.h"

#include <functional>
#include <limits>
#include <vector>

namespace alouette {

/**
 * \brief Base class managing an ordered list of borrowed `Problem` instances.
 */
class CouplingBase {
 public:
  /**
   * \brief Virtual default destructor.
   */
  virtual ~CouplingBase() = default;

  /**
   * \brief Register a problem to be executed in insertion order.
   *
   * The problem is borrowed and must outlive this coupling driver.
   *
   * \param problem Problem instance to append.
   */
  void addProblem(Problem& problem);

  /**
   * \brief Access the registered problems in execution order.
   * \return Const reference to the list of borrowed problem pointers.
   */
  const std::vector<Problem*>& problems() const noexcept;

  /**
   * \brief Invoke `initialize(state)` on every registered problem in order.
   * \param state Shared field state to initialize.
   */
  void initialize(FieldState& state);

  /**
   * \brief Invoke `executePostProcessings(state, t, dt)` on every problem.
   * Call exactly once after a successful `execute`, and never after refusal.
   * \param state Shared field state.
   * \param t     Current simulation time.
   * \param dt    Current time-step size.
   */
  void executePostProcessings(const FieldState& state, double t, double dt);

  /**
   * \brief Retrieve the report produced by the most recent `execute()` call.
   *
   * Updated on both accepted steps and rejected/thrown attempts so callers can
   * inspect `converged`, `iterations`, `residual`, `tolerance`, and
   * `failing_problem` after rollback.
   *
   * \return Const reference to `last_report_`.
   */
  const SolveReport& lastReport() const noexcept;

 protected:
  std::vector<Problem*> problems_;  ///< Borrowed problems in execution order.
  void* mpi_comm_{nullptr};  ///< Opaque MPI communicator used by the driver.
  SolveReport last_report_;  ///< Report from the most recent `execute()` attempt.
};

/**
 * \brief Single-sweep transactional staggered coupling across MPI ranks.
 *
 * Executes each registered problem once inside `core::collectiveGuard`. Only
 * when every problem succeeds and converges and every declared write is finite
 * on every rank does it commit via `state.update()` followed by
 * `problem.update(state)`. Any exception or non-finite trial on any rank rolls
 * back the declared writes (or uses legacy `state.revert()` in runs without
 * assembled equations) and calls `problem.revert(state)`.
 */
class StaggeredCoupling final : public CouplingBase {
 public:
  /**
   * \brief Construct a staggered coupling driver.
   * \param mpi_comm Opaque MPI communicator (`void*`), or `nullptr` for `MPI_COMM_WORLD`.
   */
  explicit StaggeredCoupling(void* mpi_comm = nullptr);

  /**
   * \brief Execute one transactional staggered time step.
   *
   * COLLECTIVE: every rank of `mpi_comm` must call this method.
   *
   * \param state Shared field state updated in place.
   * \param t     Start time of the step.
   * \param dt    Time-step size.
   * \return Aggregated `SolveReport` across all registered problems.
   * \throws std::runtime_error Uniformly on all ranks if any problem throws.
   */
  SolveReport execute(FieldState& state, double t, double dt);

};

/**
 * \brief Fixed-point Picard coupling with collective L2 convergence and rollback.
 *
 * Repeats staggered sweeps until the maximum relative L2 change across all
 * written fields between consecutive sweeps satisfies:
 * \verbatim
 *   max_f (||u_f^{m+1} - u_f^m||_2 / ||u_f^{m+1}||_2) < rtol
 * \endverbatim
 * (falling back to the absolute norm when `||u_f^{m+1}||_2 == 0`). Commits
 * `state.update()` and `problem.update(state)` only on collective convergence;
 * otherwise rolls back the declared writes (or uses legacy `state.revert()`
 * in runs without assembled equations) and calls `problem.revert(state)`.
 */
class PicardCoupling final : public CouplingBase {
 public:
  /**
   * \brief Construct a Picard coupling driver.
   * \param mpi_comm  Opaque MPI communicator (`void*`), or `nullptr` for `MPI_COMM_WORLD`.
   * \param max_iters Maximum number of Picard sweeps (`>= 1`).
   * \param rtol      Relative L2 convergence tolerance (`>= 0`, finite).
   * \throws std::invalid_argument If `max_iters < 1` or `rtol` is negative/non-finite.
   */
  explicit PicardCoupling(void* mpi_comm = nullptr, int max_iters = 10,
                          double rtol = 1e-6);

  /**
   * \brief Return the configured maximum sweep count.
   * \return Maximum Picard iterations.
   */
  int maxIters() const noexcept { return max_iters_; }

  /**
   * \brief Return the configured relative L2 tolerance.
   * \return Convergence tolerance `rtol`.
   */
  double rtol() const noexcept { return rtol_; }

  /**
   * \brief Execute one transactional Picard-coupled time step.
   *
   * COLLECTIVE: every rank of `mpi_comm` must call this method.
   *
   * \param state Shared field state updated in place.
   * \param t     Start time of the step.
   * \param dt    Time-step size.
   * \return Aggregated `SolveReport` carrying Picard sweep count and residual.
   * \throws std::runtime_error Uniformly on all ranks on any problem exception
   *         or failure to converge within `max_iters`.
   */
  SolveReport execute(FieldState& state, double t, double dt);

 private:
  int max_iters_{10};
  double rtol_{1e-6};
};

/**
 * \brief Adaptive timestep driver wrapping `StaggeredCoupling` or `PicardCoupling`.
 *
 * Temporarily arms embedded temporal error gating on registered
 * `SpectralEvolutionProblem` instances using `ImexBdf2`. On rejection or
 * failure, the underlying transactional coupling driver has already rolled back
 * all fields and solver history, and the controller shrinks `dt` and retries.
 */
class AdaptiveCoupling final {
 public:
  /**
   * \brief Construct an adaptive coupling driver.
   * \param options PI controller tolerances, bounds, and retry limits.
   * \throws std::invalid_argument If `options` fails validation.
   */
  explicit AdaptiveCoupling(const AdaptiveTimeOptions& options = {});

  /// \return Const reference to the underlying adaptive time controller.
  const AdaptiveTimeController& controller() const noexcept { return controller_; }

  /// \return Mutable reference to the underlying adaptive time controller.
  AdaptiveTimeController& controller() noexcept { return controller_; }

  /// \return Most recent accepted or rejected coupling `SolveReport`.
  const SolveReport& lastReport() const noexcept { return last_report_; }

  /**
   * \brief Execute one error-controlled coupled step advancing `t`.
   *
   * COLLECTIVE: every rank must call this method.
   *
   * \param coupling `StaggeredCoupling` or `PicardCoupling` instance.
   * \param state    Shared field state updated transactionally.
   * \param t        Current simulation time; updated to `t_new` on acceptance.
   * \param t_limit  Optional upper time limit (`+inf` for unconstrained).
   * \return Accepted step summary.
   */
  AdaptiveStepResult stepAdaptive(
      CouplingBase& coupling, FieldState& state, double& t,
      double t_limit = std::numeric_limits<double>::infinity());

  /**
   * \brief Advance a coupled system adaptively from `t` to `t_end`.
   *
   * COLLECTIVE: every rank must call this method.
   *
   * \param coupling `StaggeredCoupling` or `PicardCoupling` instance.
   * \param state    Shared field state updated transactionally.
   * \param t        Current simulation time; updated to `t_end` on completion.
   * \param t_end    Target final time (must be finite and `>= t`).
   * \param dt_init  Initial positive finite trial timestep.
   * \param on_step  Optional callback invoked after each accepted step.
   * \return Interval summary statistics.
   */
  AdaptiveRunReport advanceTo(
      CouplingBase& coupling, FieldState& state, double& t, double t_end,
      double dt_init,
      const std::function<void(const AdaptiveStepResult&, const SolveReport&)>&
          on_step = {});

 private:
  AdaptiveTimeController controller_;
  SolveReport last_report_;
};

}  // namespace alouette
