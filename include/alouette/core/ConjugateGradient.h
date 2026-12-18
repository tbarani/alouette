// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file ConjugateGradient.h
 * \brief Distributed weighted preconditioned conjugate gradient with workspace reuse.
 * \author Tommaso Barani
 */
#pragma once

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

namespace alouette::core {

/// Collective linear operator or preconditioner action on local spans.
using PcgAction = std::function<void(std::span<const double>, std::span<double>)>;

/**
 * \brief Stopping and policy controls for `preconditioned_cg`.
 */
struct PcgParams {
  /// Maximum number of PCG iterations (> 0).
  int max_iter = 1000;
  /// Relative residual tolerance against `atol + rtol * ||rhs||_w` (>= 0).
  double rtol = 1e-12;
  /// Absolute residual floor (>= 0).
  double atol = 1e-12;
  /// Positive volume/quadrature weight applied to all inner products (> 0).
  double weight = 1.0;
  /// If true, zero `x` and set initial `r = rhs` without calling `apply`.
  bool zero_initial_guess = false;
  /// If true, test `||r_0||_w <= stop` before the first preconditioner call.
  bool check_initial_residual = true;
  /// If true, verify the unpreconditioned true residual `rhs - A x` before accepting.
  bool verify_true_residual = true;
  /// If true, throw `std::runtime_error` when `max_iter` is exhausted.
  bool throw_on_cap = true;
  /// If true, throw `std::runtime_error` on non-SPD or non-finite breakdown.
  bool throw_on_breakdown = true;
  /// Subproblem label included in diagnostic exception messages.
  const char* label = "PCG";
};

/**
 * \brief Summary statistics returned by `preconditioned_cg`.
 */
struct PcgStats {
  /// Number of PCG iterations executed.
  int iterations = 0;
  /// Final weighted residual norm `||r||_w`.
  double residual = 0.0;
  /// Weighted right-hand side norm `||rhs||_w`.
  double rhs_norm = 0.0;
  /// True if the stopping criterion was satisfied.
  bool converged = false;
  /// True if a non-zero right-hand side reached `max_iter` without converging.
  bool hit_cap = false;
};

/**
 * \brief Reusable rank-local vector storage for `preconditioned_cg`.
 */
struct PcgWorkspace {
  std::vector<double> r;   ///< Residual vector.
  std::vector<double> z;   ///< Preconditioned residual vector.
  std::vector<double> p;   ///< Search direction vector.
  std::vector<double> ap;  ///< Operator image vector.

  /**
   * \brief Ensure all four workspace vectors have length `n`.
   * \param n Local vector size.
   */
  void resize(std::size_t n);
};

/**
 * \brief Solve `A x = rhs` for SPD `A` with SPD preconditioner `P^{-1}`.
 *
 * Uses packed `MPI_Allreduce` (`dot2`) for `(r.r, r.z)` in each continuing
 * iteration, optional true-residual verification and drift restart, and optional
 * reusable workspace storage.
 *
 * \param apply        Collective linear operator `out = A * in`.
 * \param precondition Collective preconditioner `out = P^{-1} * in`.
 * \param rhs          Local right-hand side span.
 * \param x            Local initial guess on entry (ignored if `zero_initial_guess`)
 *                     and solution on return.
 * \param mpi_comm     Opaque `MPI_Comm` handle for global reductions.
 * \param params       Solver parameters and stopping policy.
 * \param workspace    Optional reusable workspace; allocates a local one if null.
 * \return Convergence flag, iteration count, and final/rhs weighted norms.
 */
PcgStats preconditioned_cg(const PcgAction& apply,
                           const PcgAction& precondition,
                           std::span<const double> rhs,
                           std::span<double> x,
                           void* mpi_comm,
                           const PcgParams& params,
                           PcgWorkspace* workspace = nullptr);

}  // namespace alouette::core
