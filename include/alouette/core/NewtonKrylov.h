// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file NewtonKrylov.h
 * \brief Backend-neutral damped Armijo Newton-Krylov solver parameterized over callbacks.
 * \author Tommaso Barani
 */
#pragma once

#include <chrono>
#include <cmath>
#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace alouette::core {

/**
 * \brief Stopping and damping controls for `newton_krylov_solve`.
 */
struct NewtonKrylovParams {
  /// Maximum Newton iterations (>= 1).
  int max_iter = 20;
  /// Per-component relative normalized RMS stopping tolerance (>= 0).
  double rtol = 1e-9;
  /// Per-component absolute normalized RMS stopping tolerance (> 0).
  double atol = 1e-12;
  /// Maximum Armijo step-halving backtracks (>= 0).
  int line_search_max_backtracks = 12;
  /// Armijo sufficient-decrease constant.
  double armijo_c1 = 1e-4;
  /// Diagnostic prefix for error messages.
  const char* label = "NewtonKrylov";
};

/**
 * \brief Local timing and iteration diagnostics returned by `newton_krylov_solve`.
 */
struct NewtonKrylovStats {
  /// Accepted Newton iterations.
  int newton_iterations = 0;
  /// Sum of linear Krylov iterations across Newton steps.
  int krylov_iterations = 0;
  /// Number of Armijo trial residual evaluations.
  std::size_t line_search_evaluations = 0;
  /// Elapsed wall seconds in initial residual evaluation.
  double initial_residual_time = 0.0;
  /// Elapsed wall seconds in Jacobian linearization.
  double linearize_time = 0.0;
  /// Elapsed wall seconds in linear Krylov solves.
  double krylov_time = 0.0;
  /// Elapsed wall seconds in Armijo line searches.
  double line_search_time = 0.0;
  /// Final two-component normalized RMS norms.
  std::pair<double, double> final_norms{0.0, 0.0};
};

/**
 * \brief Caller-owned persistent vectors used during `newton_krylov_solve`.
 * \tparam Vector Vector or Field type representing the local state.
 */
template <class Vector>
struct NewtonKrylovWorkspace {
  Vector* residual = nullptr;        ///< Nonlinear residual buffer.
  Vector* rhs = nullptr;             ///< Negated residual buffer for linear solver.
  Vector* correction = nullptr;      ///< Linear solver output direction.
  Vector* trial = nullptr;           ///< Line-search trial iterate.
  Vector* trial_residual = nullptr;  ///< Line-search candidate residual.
};

/**
 * \brief Callback bundle parameterizing `newton_krylov_solve` over Host or CUDA backends.
 * \tparam ResidualFn     Callable `(const Vector&, Vector&)`.
 * \tparam LinearizeFn    Callable `(const Vector&)`.
 * \tparam JacobianFn     Callable `(const Vector&, Vector&)`.
 * \tparam PreconditionFn Callable `(const Vector&, Vector&)`.
 * \tparam NormsFn        Callable `(const Vector&) -> std::pair<double, double>`.
 * \tparam SolveLinearFn  Callable `(const JacobianFn&, const PreconditionFn&, const Vector&, Vector&) -> int`.
 * \tparam AxpyFn         Callable `(Vector&, double, const Vector&)`.
 * \tparam CopyFn         Callable `(const Vector&, Vector&)`.
 */
template <class ResidualFn, class LinearizeFn, class JacobianFn,
          class PreconditionFn, class NormsFn, class SolveLinearFn,
          class AxpyFn, class CopyFn>
struct NewtonKrylovCallbacks {
  ResidualFn residual;          ///< Evaluate nonlinear residual.
  LinearizeFn linearize;        ///< Linearize Jacobian/preconditioner at iterate.
  JacobianFn jacobian;          ///< Apply linearized Jacobian.
  PreconditionFn precondition;  ///< Apply right preconditioner.
  NormsFn norms;                ///< Compute two-component global RMS norms.
  SolveLinearFn solve_linear;   ///< Solve linear system with FGMRES, returning Krylov iters.
  AxpyFn axpy;                  ///< Compute `y += alpha * x`.
  CopyFn copy;                  ///< Copy `src` into `dst`.
};

/**
 * \brief Solve a two-component nonlinear system using damped Armijo Newton-Krylov.
 *
 * \tparam Vector    Local vector or device field representation.
 * \tparam Callbacks `NewtonKrylovCallbacks<...>` bundle.
 * \param params     Newton and Armijo tolerances/caps.
 * \param increment  Initial increment on entry (typically zero); accepted solution on return.
 * \param ws         Non-null workspace vector pointers.
 * \param cb         Backend callbacks.
 * \return Iteration counts, line-search evaluation counts, wall times, and final norms.
 */
template <class Vector, class Callbacks>
NewtonKrylovStats newton_krylov_solve(const NewtonKrylovParams& params,
                                      Vector& increment,
                                      NewtonKrylovWorkspace<Vector>& ws,
                                      const Callbacks& cb) {
  if (params.max_iter < 1) {
    throw std::invalid_argument("NewtonKrylov: max_iter must be >= 1");
  }
  if (!std::isfinite(params.rtol) || params.rtol < 0.0) {
    throw std::invalid_argument("NewtonKrylov: rtol must be finite and >= 0");
  }
  if (!std::isfinite(params.atol) || params.atol <= 0.0) {
    throw std::invalid_argument("NewtonKrylov: atol must be finite and > 0");
  }
  if (params.line_search_max_backtracks < 0) {
    throw std::invalid_argument("NewtonKrylov: line_search_max_backtracks must be >= 0");
  }
  if (!std::isfinite(params.armijo_c1) || params.armijo_c1 <= 0.0 || params.armijo_c1 >= 1.0) {
    throw std::invalid_argument("NewtonKrylov: armijo_c1 must be in (0, 1)");
  }
  if (!ws.residual || !ws.rhs || !ws.correction || !ws.trial || !ws.trial_residual) {
    throw std::invalid_argument("NewtonKrylov: null workspace pointer");
  }
  const auto elapsed = [](std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };

  NewtonKrylovStats stats;
  auto t0 = std::chrono::steady_clock::now();
  cb.residual(increment, *ws.residual);
  auto norm = cb.norms(*ws.residual);
  stats.initial_residual_time = elapsed(t0);

  const double fstop = params.atol + params.rtol * norm.first;
  const double qstop = params.atol + params.rtol * norm.second;
  const auto merit = [&](const std::pair<double, double>& n) {
    return std::hypot(n.first / fstop, n.second / qstop);
  };
  const auto converged = [&](const std::pair<double, double>& n) {
    return n.first <= fstop && n.second <= qstop;
  };

  int newton = 0;
  for (; newton < params.max_iter && !converged(norm); ++newton) {
    t0 = std::chrono::steady_clock::now();
    cb.linearize(increment);
    stats.linearize_time += elapsed(t0);

    // Form rhs = -residual in IEEE-754 arithmetic without an extra zero callback.
    cb.copy(*ws.residual, *ws.rhs);
    cb.axpy(*ws.rhs, -2.0, *ws.residual);

    t0 = std::chrono::steady_clock::now();
    stats.krylov_iterations +=
        cb.solve_linear(cb.jacobian, cb.precondition, *ws.rhs, *ws.correction);
    stats.krylov_time += elapsed(t0);

    double alpha = 1.0;
    bool accepted = false;
    t0 = std::chrono::steady_clock::now();
    for (int bt = 0; bt <= params.line_search_max_backtracks; ++bt) {
      cb.copy(increment, *ws.trial);
      cb.axpy(*ws.trial, alpha, *ws.correction);
      cb.residual(*ws.trial, *ws.trial_residual);
      ++stats.line_search_evaluations;
      const auto next = cb.norms(*ws.trial_residual);
      if (merit(next) <= (1.0 - params.armijo_c1 * alpha) * merit(norm)) {
        using std::swap;
        swap(increment, *ws.trial);
        swap(*ws.residual, *ws.trial_residual);
        norm = next;
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    stats.line_search_time += elapsed(t0);
    if (!accepted) {
      std::ostringstream message;
      message << (params.label ? params.label : "NewtonKrylov")
              << ": Armijo line search exhausted at Newton " << newton
              << " with normalized residuals " << norm.first << ',' << norm.second
              << " against " << fstop << ',' << qstop;
      throw std::runtime_error(message.str());
    }
  }

  if (!converged(norm)) {
    throw std::runtime_error(std::string(params.label ? params.label : "NewtonKrylov") +
                             ": Newton iteration cap exhausted");
  }
  stats.newton_iterations = newton;
  stats.final_norms = norm;
  return stats;
}

}  // namespace alouette::core
