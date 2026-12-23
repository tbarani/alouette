// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Coupling.h
 * \brief Transactional staggered and Picard coupling drivers over `Problem`.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/FieldState.h"
#include "alouette/problems/Problem.h"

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
  void add_problem(Problem& problem);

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
   * \brief Invoke `execute_post_processings(state, t, dt)` on every problem.
   * \param state Shared field state.
   * \param t     Current simulation time.
   * \param dt    Current time-step size.
   */
  void execute_post_processings(const FieldState& state, double t, double dt);

 protected:
  std::vector<Problem*> problems_;  ///< Borrowed problems in execution order.
};

/**
 * \brief Single-sweep transactional staggered coupling across MPI ranks.
 *
 * Executes each registered problem once inside `core::collective_guard`. Only
 * when every problem succeeds and converges on every rank does it commit via
 * `state.update()` followed by `problem.update(state)`. Any exception on any
 * rank rolls back `state.revert()` and `problem.revert(state)` on every rank
 * before rethrowing `std::runtime_error` uniformly.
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

 private:
  void* mpi_comm_{nullptr};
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
 * otherwise rolls back `state.revert()` and `problem.revert(state)` on every
 * rank and throws `std::runtime_error` uniformly.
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
  int max_iters() const noexcept { return max_iters_; }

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
  void* mpi_comm_{nullptr};
  int max_iters_{10};
  double rtol_{1e-6};
};

}  // namespace alouette
