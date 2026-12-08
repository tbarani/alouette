// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryPoreTypes.h
 * \brief Shared step controls, restart state, and profile types for mixed-boundary pore solvers.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Field.h"

#include <cstddef>

namespace alouette::time {

/// Mixed-boundary evolution schedule; the legacy arithmetic stays the default.
enum class BoundaryPoreScheme { LaggedV1, JointTest6 };

/// Default inner Schur PCG cap for `JointTest6` (P9 experimental controls).
inline constexpr int kDefaultSchurMaxIter = 100;
/// Default inner Schur PCG relative residual for `JointTest6`.
inline constexpr double kDefaultSchurRtol = 1e-2;

/**
 * \brief Opt-in P9 preconditioner for the positive approximate Schur block.
 *
 * `Jacobi` is the audited default. `Spectral` replaces the Jacobi diagonal by a
 * constant-coefficient `(mass + scale * A_unit)^{-1}` reference inverse through
 * the distributed sine/cosine transform; it changes only the inexact inner
 * preconditioner, never the outer FGMRES true-residual acceptance.
 */
enum class SchurPreconditioner { Jacobi, Spectral };

/**
 * \brief Evaluation state of the potential equation's thermal-history
 *        coefficient `theta = d rho/dT` (the reference's `ThetaPsi`).
 */
enum class PotentialTheta {
  /// Evaluate `theta` at the ACCEPTED `psi^n` (the v1 path, byte-identical).
  Lagged,
  /// Evaluate `theta` at the TRIAL `psi^{n+1}`, adding the diagonal
  /// `beta (T^{n+1}-T^n)/dt` to the potential matrix while keeping it linear.
  Trial
};

/**
 * \brief Parameters of one mixed-boundary pore step.
 */
struct BoundaryPoreStepParams {
  /// Bottom (y = y_origin) Dirichlet temperature [K].
  double t_bottom = 2015.0;
  /// Top (y = y_origin + Ly) Dirichlet temperature [K].
  double t_top = 1985.0;
  /// Time step [s]; positive and finite.
  double dt = 1e-9;
  /// PCG cap for each SPD subsolve.
  int max_iter = 2000;
  /// Relative PCG residual tolerance.
  double rtol = 1e-12;
  /// Absolute PCG residual floor.
  double atol = 1e-12;
  /**
   * \brief Opt-in diagonal stabilization `S` of the lagged phase source [1/s].
   */
  double stabilization = 0.0;
  /**
   * \brief Evaluation state of the potential thermal-history coefficient.
   */
  PotentialTheta potential_theta = PotentialTheta::Lagged;
  BoundaryPoreScheme scheme = BoundaryPoreScheme::LaggedV1;  ///< Opt-in joint test6.
  int newton_max_iter = 20;         ///< Joint Newton cap.
  double newton_rtol = 1e-9;        ///< Per-equation relative normalized RMS stop.
  double newton_atol = 1e-12;       ///< Per-equation absolute normalized RMS stop.
  int krylov_max_iter = 300;        ///< FGMRES cap per Newton correction.
  int krylov_restart = 30;          ///< FGMRES restart dimension.
  double krylov_rtol = 1e-8;        ///< Relative scaled linear true-residual stop.
  /// Opt-in P8 CGS2 FGMRES orthogonalization; default keeps two-pass MGS.
  bool fgmres_cgs2 = false;
  int line_search_max_backtracks = 12;  ///< Armijo halvings.
  /// Opt-in P9 experimental control: cap of the inexact inner Schur PCG.
  int schur_max_iter = kDefaultSchurMaxIter;
  /// Opt-in P9 experimental control: inner Schur PCG relative residual.
  double schur_rtol = kDefaultSchurRtol;
  /// Opt-in P9 inner Schur preconditioner; default keeps the audited Jacobi path.
  SchurPreconditioner schur_pc = SchurPreconditioner::Jacobi;
};

/**
 * \brief A full restart state of the mixed-boundary driver.
 *
 * The accepted fields AND every history that the next step reads are state:
 * dropping one of the old fields would make a restart silently start from the
 * accepted state instead of continuing the audited schedule.
 */
struct BoundaryPoreState {
  /**
   * \brief Allocate the seven local slabs on a grid.
   * \param grid The grid whose rank layout the state uses.
   */
  explicit BoundaryPoreState(const core::BoundaryGrid& grid)
      : phi("bc_state_phi", grid.nx(), grid.local_ny()),
        temperature("bc_state_T", grid.nx(), grid.local_ny()),
        psi("bc_state_psi", grid.nx(), grid.local_ny()),
        rho("bc_state_rho", grid.nx(), grid.local_ny()),
        phi_history("bc_state_phi_old", grid.nx(), grid.local_ny()),
        temperature_history("bc_state_T_old", grid.nx(), grid.local_ny()),
        psi_history("bc_state_psi_old", grid.nx(), grid.local_ny()) {}

  /// Accepted order parameter (local slab).
  Field<double> phi;
  /// Accepted temperature (local slab).
  Field<double> temperature;
  /// Accepted potential `psi = mu/T` (local slab).
  Field<double> psi;
  /// Accepted concentration (local slab; reconstructed on restore).
  Field<double> rho;
  /// `phi^n` history.
  Field<double> phi_history;
  /// `T^n` history.
  Field<double> temperature_history;
  /// `psi^n` history.
  Field<double> psi_history;
  /// Physical time [s].
  double time = 0.0;
};

/**
 * \brief Cumulative, diagnostic-only counters for the joint pore path.
 *
 * The values are local to each rank and are never reduced or used in a
 * numerical decision. Times are seconds from `MPI_Wtime` and are cumulative
 * over the accepted steps since construction; `steps` is the number of
 * accepted steps.
 */
struct BoundaryPoreProfile {
  std::size_t steps = 0;                        ///< Accepted steps.
  double step_total = 0.0;                      ///< Whole `step_joint_test6` wall time.
  double entry = 0.0;                           ///< Entry snapshot/state preparation.
  double initial_residual = 0.0;                ///< Zero-increment residual and stops.
  double linearize = 0.0;                       ///< Coefficient evaluation and linearization.
  double krylov = 0.0;                          ///< FGMRES, including preconditioner.
  double line_search = 0.0;                     ///< Armijo candidate residuals.
  double heat = 0.0;                            ///< Steady heat solve.
  double reconstruction = 0.0;                  ///< Raw-mixture rho reconstruction.
  double budgets = 0.0;                         ///< Reservoir budget reductions.
  double commit = 0.0;                          ///< Accepted-state commit.
  std::size_t newton_iterations = 0;            ///< Accepted Newton iterations.
  std::size_t krylov_iterations = 0;            ///< Total FGMRES operator applications.
  std::size_t residual_evaluations = 0;         ///< Joint residual evaluations.
  std::size_t jacobian_actions = 0;             ///< Full block-Jacobian actions.
  std::size_t preconditioner_applications = 0;  ///< Right-preconditioner calls.
  std::size_t schur_iterations = 0;             ///< Inner Schur PCG iterations.
  std::size_t schur_cap_hits = 0;               ///< Inner PCG cap hits.
  std::size_t heat_iterations = 0;              ///< Sum of accepted heat PCG iterations.
  std::size_t heat_setup_count = 0;             ///< Persistent heat solvers constructed.
  std::size_t line_search_evaluations = 0;      ///< Candidate residual evaluations.
  std::size_t halo_exchanges = 0;               ///< Joint `MPI_Sendrecv` calls.
  std::size_t fgmres_restarts = 0;              ///< FGMRES restart cycles.
  std::size_t fgmres_true_residual_checks = 0;  ///< Explicit true-residual verifications.
};

}  // namespace alouette::time
