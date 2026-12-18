// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file FlexibleGmres.h
 * \brief Distributed right-preconditioned flexible restarted GMRES.
 * \author Tommaso Barani
 */
#pragma once
#include <cstddef>
#include <functional>
#include <vector>

namespace alouette::core {
/// Local portion of a distributed Krylov vector.
using KrylovVector = std::vector<double>;
/// Collective operator/preconditioner; writes its output in full.
using KrylovAction = std::function<void(const KrylovVector&, KrylovVector&)>;
/// Flexible GMRES controls; all ranks must supply identical values.
struct FlexibleGmresParams {
  int restart = 30;       ///< Arnoldi restart dimension.
  int max_iter = 300;     ///< Maximum total operator applications.
  double rtol = 1e-8;     ///< Relative true residual tolerance.
  /**
   * \brief Opt-in P8 two-pass classical Gram-Schmidt (CGS2).
   *
   * Default false keeps the audited two-pass modified Gram-Schmidt. CGS2 packs
   * all projections of one classical pass into a single global reduction; its
   * intermediate updates are not the MGS recurrence, so it is a separate
   * orthogonalization policy, not a fusion of the default path.
   */
  bool cgs2 = false;
};
/**
 * \brief Optional local counters for one FGMRES solve (no collectives).
 *
 * These are diagnostic only. They are written by the rank that calls the
 * solver and never participate in a stopping decision.
 */
struct FlexibleGmresStats {
  int iterations = 0;              ///< Operator applications (Krylov steps).
  int restarts = 0;                ///< Completed restart cycles.
  int preconditioner_calls = 0;    ///< Right-preconditioner applications.
  int operator_calls = 0;          ///< Operator applications, including true-residual checks.
  int true_residual_checks = 0;    ///< Explicit `rhs - A x` verifications.
  std::size_t arnoldi_reductions = 0; ///< Projection and normalization reductions.
};
/**
 * \brief Reusable storage for one or more FGMRES solves.
 *
 * The vectors are resized on first use (or when the local vector size or the
 * restart dimension grows) and then reused. Passing the same workspace to
 * successive Newton corrections removes the per-restart basis allocation while
 * preserving the arithmetic: every entry that is read is written first.
 *
 * The workspace is rank-local and must not be shared between concurrent
 * solves.
 */
struct FlexibleGmresWorkspace {
  std::vector<KrylovVector> v;  ///< Arnoldi basis, `restart + 1` vectors.
  std::vector<KrylovVector> z;  ///< Preconditioned basis, `restart` vectors.
  std::vector<double> h;        ///< Hessenberg matrix, `(restart + 1) * restart`.
  std::vector<double> cs;       ///< Givens cosines.
  std::vector<double> sn;       ///< Givens sines.
  std::vector<double> g;        ///< Transformed residual.
  std::vector<double> y;        ///< Small least-squares solution.
  std::vector<double> dots;     ///< Packed projections for the opt-in CGS2 path.
  KrylovVector r;               ///< Working residual.
  KrylovVector ax;              ///< Operator image for the true residual.
  KrylovVector w;               ///< Arnoldi working vector.
};
/**
 * \brief Solve A*x=b from zero; throws on breakdown/non-convergence.
 * \param apply Collective linear operator.
 * \param precondition Collective, possibly variable right preconditioner.
 * \param rhs Local RHS portion.
 * \param x Local output, overwritten (may initially be empty).
 * \param mpi_comm Borrowed communicator, represented without mpi.h.
 * \param params Uniform solver controls.
 * \param stats Optional local counters; may be null.
 * \param workspace Optional reusable basis storage; may be null, in which
 *        case the solve owns a local workspace.
 * \return Number of Krylov iterations, verified by a true residual.
 */
int flexible_gmres(const KrylovAction& apply, const KrylovAction& precondition,
                   const KrylovVector& rhs, KrylovVector& x, void* mpi_comm,
                   FlexibleGmresParams params = {},
                   FlexibleGmresStats* stats = nullptr,
                   FlexibleGmresWorkspace* workspace = nullptr);
}  // namespace alouette::core
