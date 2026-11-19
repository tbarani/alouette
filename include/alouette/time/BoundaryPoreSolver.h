// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryPoreSolver.h
 * \brief Transactional mixed-boundary pore driver with audited staggered histories.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Execution.h"
#include "alouette/time/BoundaryPoreInitialization.h"

#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Field.h"
#include "alouette/core/FlexibleGmres.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/thermal/BoundaryConduction.h"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace alouette {
namespace detail { class CudaBoundaryPore; }
namespace time {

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
 *
 * 2026-11-17 P9 pilot: `Spectral` was REJECTED (more outer iterations, inner cap
 * hits, and a 50-step production FGMRES cap exhaustion). It remains an explicit
 * study switch only; do not promote it.
 */
enum class SchurPreconditioner { Jacobi, Spectral };

/**
 * \brief Evaluation state of the potential equation's thermal-history
 *        coefficient `theta = d rho/dT` (the reference's `ThetaPsi`).
 */
enum class PotentialTheta {
  /// Evaluate `theta` at the ACCEPTED `psi^n` (the v1 path, byte-identical).
  Lagged,
  /// Evaluate `theta` at the TRIAL `psi^{n+1}`, as the reference's
  /// `Scheme::Implicit` `StaggeredThetaPsi` does. `theta` is affine in `psi`
  /// (`theta = alpha + beta psi`, `beta = p/a_s`), so this adds the diagonal
  /// `beta (T^{n+1}-T^n)/dt` to the potential matrix and keeps it LINEAR.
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
   *
   * Default 0 keeps the audited v1 scheme byte-identical. A positive value adds
   * `S (phi_new - phi_old)` to the phase equation, i.e. the mass becomes
   * `1/dt + S` and the RHS gains `S phi_old`: the standard stabilized
   * semi-implicit diagonal, NOT the reference's optional
   * `PhaseChangeStabilizationNLFormIntegrator`. It is a labelled numerical
   * knob for large-dt studies; it does not claim discrete equivalence to
   * SLOTH's default non-stabilized test5.
   */
  double stabilization = 0.0;
  /**
   * \brief Evaluation state of the potential thermal-history coefficient.
   *
   * Default `Lagged` keeps the audited v1 arithmetic byte-identical. `Trial`
   * is the reference-faithful state: SLOTH declares its `ThetaPsi` coefficient
   * `Implicit` in `psi` and assembles the corresponding Jacobian entry. Because
   * `theta` is affine in `psi`, `Trial` is still one linear solve; it is not a
   * nonlinear iteration. The matrix diagonal becomes
   * `(C + beta (T_new - T_old))/dt`, and a non-positive value is refused as
   * non-SPD rather than solved.
   */
  PotentialTheta potential_theta = PotentialTheta::Lagged;
  BoundaryPoreScheme scheme = BoundaryPoreScheme::LaggedV1; ///< Opt-in joint test6.
  int newton_max_iter = 20;        ///< Joint Newton cap.
  double newton_rtol = 1e-9;       ///< Per-equation relative normalized RMS stop.
  double newton_atol = 1e-12;      ///< Per-equation absolute normalized RMS stop.
  int krylov_max_iter = 300;      ///< FGMRES cap per Newton correction.
  int krylov_restart = 30;        ///< FGMRES restart dimension.
  double krylov_rtol = 1e-8;      ///< Relative scaled linear true-residual stop.
  /// Opt-in P8 CGS2 FGMRES orthogonalization; default keeps two-pass MGS.
  bool fgmres_cgs2 = false;
  int line_search_max_backtracks = 12; ///< Armijo halvings.
  /**
   * \brief Opt-in P9 experimental control: cap of the inexact inner Schur PCG.
   *
   * The default is the audited value. The outer FGMRES still checks the full
   * nonsymmetric true linear residual, so changing this cap changes the
   * preconditioner trajectory, not the accepted linear accuracy criterion.
   */
  int schur_max_iter = kDefaultSchurMaxIter;
  /**
   * \brief Opt-in P9 experimental control: inner Schur PCG relative residual.
   *
   * Must be finite and in `(0,1)`. The default is the audited value; the outer
   * true-residual stop is unchanged.
   */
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
 * accepted steps. The regions are inclusive as marked by the implementation:
 * `krylov` includes the preconditioner, and `step_total` includes every region.
 *
 * `heat_setup_count` is the number of persistent heat solvers constructed for
 * this driver. It is expected to be 1 for a `JointTest6` solver and 0 for the
 * legacy path; it is the structural check that FFTW plans are not rebuilt per
 * timestep.
 */
struct BoundaryPoreProfile {
  std::size_t steps = 0;                 ///< Accepted steps.
  double step_total = 0.0;               ///< Whole `step_joint_test6` wall time.
  double entry = 0.0;                    ///< Entry snapshot/state preparation.
  double initial_residual = 0.0;         ///< Zero-increment residual and stops.
  double linearize = 0.0;                ///< Coefficient evaluation and linearization.
  double krylov = 0.0;                   ///< FGMRES, including preconditioner.
  double line_search = 0.0;              ///< Armijo candidate residuals.
  double heat = 0.0;                     ///< Steady heat solve.
  double reconstruction = 0.0;           ///< Raw-mixture rho reconstruction.
  double budgets = 0.0;                  ///< Reservoir budget reductions.
  double commit = 0.0;                   ///< Accepted-state commit.
  std::size_t newton_iterations = 0;     ///< Accepted Newton iterations.
  std::size_t krylov_iterations = 0;     ///< Total FGMRES operator applications.
  std::size_t residual_evaluations = 0;  ///< Joint residual evaluations.
  std::size_t jacobian_actions = 0;      ///< Full block-Jacobian actions.
  std::size_t preconditioner_applications = 0; ///< Right-preconditioner calls.
  std::size_t schur_iterations = 0;      ///< Inner Schur PCG iterations.
  std::size_t schur_cap_hits = 0;        ///< Inner PCG cap hits.
  std::size_t heat_iterations = 0;       ///< Sum of accepted heat PCG iterations.
  std::size_t heat_setup_count = 0;      ///< Persistent heat solvers constructed.
  std::size_t line_search_evaluations = 0; ///< Candidate residual evaluations.
  std::size_t halo_exchanges = 0;        ///< Joint `MPI_Sendrecv` calls.
  std::size_t fgmres_restarts = 0;       ///< FGMRES restart cycles.
  std::size_t fgmres_true_residual_checks = 0; ///< Explicit true-residual verifications.
};

/**
 * \brief The non-periodic pore driver: accepted `(phi, T, psi)` plus histories.
 *
 * This is the step-5 layer of docs/HANDOFF_NONPERIODIC_BC.md. It does NOT reuse
 * the periodic `StabilizedSemiImplicit`: the operators here are cell-centred
 * finite volumes on `core::BoundaryGrid`, and the schedule is the audited
 * PoroMigration `026b99b` + SLOTH `46e7b11` one-pass staggered order
 * (docs/DESIGN_BC_PORE_SCHEDULE_2026-11-16.md):
 *
 * \verbatim
 *   1. phi^{n+1}  with aux T^n, psi^n;        then phi_old <- phi^n
 *   2. T^{n+1}    steady, latent (phi^{n+1}-phi^n)/dt; then T_old <- T^n
 *   3. psi^{n+1}  with aux phi^{n+1}, T^{n+1}; sources b dphi + theta dT
 *   4. rho^{n+1} = rho_of(phi^{n+1}, psi^{n+1}, T^{n+1})
 * \endverbatim
 *
 * The phase solve is the first-order semi-implicit variant: the linear
 * `M lambda lap phi` is implicit through the SPD mass-plus-operator matrix,
 * the barrier and phase-change sources are lagged at the accepted state. That
 * is NOT a claim of Newton-equivalence to SLOTH; it is the labelled v1 whose
 * job is to make the histories, boundary fluxes and budgets testable before a
 * nonlinear Jacobian is added.
 *
 * Every step is transactional: all three subsolves run into staged fields and
 * the accepted state is promoted only after every rank's validation and solve
 * succeeded. A refusal is coordinated through `core::collective_failure`
 * before the next collective.
 */
class BoundaryPoreSolver {
 public:
  /**
   * \brief Construct the driver collectively, with identical controls on all ranks.
   * \param grid  The cell-centred 2D rectangle and communicator.
   * \param model The PoreMigration model (borrowed; must outlive the solver).
   * \param step  Boundary temperatures, dt and solver controls.
   * \param execution Host by default; CUDA supports opt-in JointTest6 only.
   * \throws std::invalid_argument On bad or rank-disagreeing step controls,
   *         uniformly on every rank.
   */
  BoundaryPoreSolver(core::BoundaryGrid grid, const PoreMigration& model,
                     BoundaryPoreStepParams step, ExecutionKind execution = ExecutionKind::Host);
  ~BoundaryPoreSolver();
  /// \brief Move the accepted state and its workspace.
  /// \param other Source driver.
  BoundaryPoreSolver(BoundaryPoreSolver&& other) noexcept;

  /// \return Resolved execution backend.
  ExecutionKind execution() const noexcept { return execution_; }

  /**
   * \brief Set the accepted initial state and promote histories to it.
   * \param phi Initial order parameter, local Host slab `(nx, local_ny)`.
   * \param T   Initial temperature, same shape, positive and finite.
   * \param psi Initial potential `psi = mu/T`, same shape.
   * \throws std::invalid_argument On shape mismatch, non-finite values, or a
   *         non-positive temperature, uniformly on every rank.
   */
  void set_initial_state(const Field<double>& phi, const Field<double>& T,
                         const Field<double>& psi);

  /**
   * \brief Change the time step for subsequent steps.
   *
   * Every increment of a later step uses the CURRENT dt, so changing dt does
   * not rewrite history. Substepping inside one accepted step is deliberately
   * not offered: it is a different schedule and needs its own design.
   *
   * \param dt The new positive, finite time step [s], identical on every rank.
   * \throws std::invalid_argument If `dt` is not positive and finite, or if
   *         the ranks disagree on it (coordinated before the next collective).
   */
  void set_dt(double dt);

  /**
   * \brief Copy the accepted state and every history into a restart state.
   * \return The state, with local Host slabs on this rank.
   */
  BoundaryPoreState snapshot() const;

  /**
   * \brief Restore a full state, replacing accepted fields and histories.
   *
   * `rho` is reconstructed from the constitutive law rather than trusted, so a
   * hand-built state cannot carry an inconsistent concentration. The call is
   * collective and transactional: a bad shape, a non-finite value, a
   * non-positive temperature (accepted or history), a negative time, or a
   * rank disagreement leaves the solver byte-identical.
   *
   * \param state The state to load, with local Host slabs.
   * \throws std::invalid_argument On any invalid state, uniformly on every
   *         rank.
   */
  void restore_state(const BoundaryPoreState& state);

  /**
   * \brief Advance one audited staggered step.
   * \throws std::runtime_error If any subsolve fails; the accepted state and
   *         all histories are then byte-identical to before the call.
   */
  void step();

  /**
   * \brief At time zero, solve fixed-phase zero-source heat and reset the potential.
   *
   * The previous temperature is retained as thermal history. No time is advanced.
   * \return Accepted initial heat diagnostics.
   */
  BoundaryPoreInitialHeat prepare_initial_heat();

  /// \return Global pore weight, weighted x and y sums, and area below phi=0.5.
  std::array<double, 4> pore_moments() const;

  /// Accepted phase field (local slab).
  /// \return `phi_`.
  const Field<double>& phi() const { return phi_; }
  /// Accepted temperature (local slab).
  /// \return `T_`.
  const Field<double>& temperature() const { return T_; }
  /// Accepted potential `psi = mu/T` (local slab).
  /// \return `psi_`.
  const Field<double>& psi() const { return psi_; }
  /// Accepted concentration reconstructed from the constitutive law.
  /// \return `rho_`.
  const Field<double>& rho() const { return rho_; }
  /// Current physical time [s].
  /// \return `time_`.
  double time() const { return time_; }
  /// The grid.
  /// \return `grid_`.
  const core::BoundaryGrid& grid() const { return grid_; }
  /// The borrowed model.
  /// \return `model_`.
  const PoreMigration& model() const { return model_; }
  /// Last accepted phase residual (legacy relative L2; joint normalized RMS).
  /// \return `phi_residual_`.
  double phi_residual() const { return phi_residual_; }
  /// Last accepted potential residual (legacy relative L2; joint normalized RMS).
  /// \return `psi_residual_`.
  double psi_residual() const { return psi_residual_; }
  /// Last accepted steady-heat residual from `BoundaryConduction`.
  /// \return `T_residual_`.
  double temperature_residual() const { return T_residual_; }
  /// Last latent heat source integral over the box [W/m].
  /// \return `latent_integral_`.
  double latent_heat_integral() const { return latent_integral_; }
  /// Outward heat through the bottom Dirichlet face, last accepted step [W/m].
  /// \return `heat_out_bottom_`.
  double heat_out_bottom() const { return heat_out_bottom_; }
  /// Outward heat through the top Dirichlet face, last accepted step [W/m].
  /// \return `heat_out_top_`.
  double heat_out_top() const { return heat_out_top_; }
  /**
   * \brief Discrete thermal balance error `source - (q_bottom + q_top)` [W/m].
   *
   * The x faces are insulated in this v1 path, so the two y reservoirs carry the
   * whole balance. This is a discrete identity of the FV network, not a
   * continuum residual.
   * \return `thermal_balance_error_`.
   */
  double thermal_balance_error() const { return thermal_balance_error_; }
  /// Last accepted potential boundary flux OUT of both y reservoirs [mol/s/m].
  /// \return `potential_flux_out_`.
  double potential_boundary_flux_out() const { return potential_flux_out_; }
  /// Last integrated `C (psi^{n+1}-psi^n)/dt` term [mol/(m s)].
  /// \return `potential_capacity_term_`.
  double potential_capacity_term() const { return potential_capacity_term_; }
  /// Last integrated `b (phi^{n+1}-phi^n)/dt` term [mol/(m s)].
  /// \return `potential_phase_source_`.
  double potential_phase_source() const { return potential_phase_source_; }
  /// Last integrated theta thermal-history term (previous heat in JointTest6).
  /// \return `potential_thermal_source_`.
  double potential_thermal_source() const { return potential_thermal_source_; }
  /**
   * \brief The potential reservoir budget
   *        `capacity + phase + thermal + flux_out` [mol/(m s)].
   *
   * With the sign convention of `potential_boundary_flux_out` this is the
   * volume integral of the solved potential residual, so it is zero to the PCG
   * tolerance whenever the step succeeded.
   * \return `potential_reservoir_budget_`.
   */
  double potential_reservoir_budget() const { return potential_reservoir_budget_; }
  /// The step controls in force.
  /// \return `step_`.
  const BoundaryPoreStepParams& step_params() const { return step_; }
  /// Last accepted joint Newton iteration count (zero in legacy mode).
  /// \return Accepted iteration count.
  int newton_iterations() const { return newton_iterations_; }
  /// Last accepted total joint FGMRES iteration count.
  /// \return Accepted iteration count.
  int krylov_iterations() const { return krylov_iterations_; }
  /**
   * \brief Cumulative local diagnostics for the joint path.
   *
   * Diagnostic only: the counters are not reduced across ranks and do not
   * affect any numerical decision. They remain zero for the legacy path.
   * \return The cumulative profile.
   */
  const BoundaryPoreProfile& profile() const { return profile_; }
  /**
   * \brief Reconstruct concentration using the selected scheme's law.
   * \param phi Order parameter.
   * \param psi Potential.
   * \param T Positive temperature.
   * \return Concentration (raw mixture in JointTest6, legacy clamp otherwise).
   */
  double reconstruct_rho(double phi, double psi, double T) const;

 private:
  friend class detail::CudaBoundaryPore;
  friend std::optional<BoundaryPoreInitialHeat> initialize_boundary_pore(
      BoundaryPoreSolver&, const BoundaryPoreInitialConditions&, const BoundaryPoreInitialObserver&);
  /// Run the separate joint/heat/rho transaction.
  void step_joint_test6();
  /// Solve `(mass + A_k) x = rhs` by PCG preconditioned by the real transform.
  /// \param what Subproblem label ("phase"/"potential") carried in the
  ///             cap-exhausted refusal, so a failed run names the subsolve.
  /// \return PCG iterations; throws on non-convergence.
  int pcg_solve(const Field<double>& k, const Field<double>& mass, double mass_ref,
                const thermal::BoundaryData& faces, const Field<double>& rhs,
                Field<double>& x, const char* what);

  /// Apply `mass*I + A_k` to `u` (nonnegative `k`, non-wrapping y halos).
  void apply_fv(const Field<double>& k, const Field<double>& mass,
                const thermal::BoundaryData& faces, const Field<double>& u,
                Field<double>& out) const;

  /// Pad one slab with two y-halo rows and exchange them (PROC_NULL ends).
  void pad_y_slab(const double* slab, std::vector<double>& padded) const;

  /// Boundary right-hand side `b_bc` for a y-Dirichlet solve.
  void boundary_rhs(const Field<double>& k, const thermal::BoundaryData& faces,
                    Field<double>& b) const;

  /// Validate a staged field shape/finiteness collectively; returns refusal.
  std::string validate_field(const Field<double>& f, bool require_positive,
                             const char* name) const;

  core::BoundaryGrid grid_;
  const PoreMigration& model_;
  BoundaryPoreStepParams step_;
  ExecutionKind execution_;
#ifdef ALOUETTE_HAVE_GPU
  std::unique_ptr<detail::CudaBoundaryPore> cuda_;
#endif
  /// Persistent steady-heat solver for the joint path (one set of FFTW plans).
  /// Constructed once when `scheme == JointTest6`; null for the legacy path.
  std::unique_ptr<thermal::BoundaryConduction> joint_heat_;
  /// Reusable FGMRES basis storage across Newton corrections and timesteps.
  core::FlexibleGmresWorkspace gmres_workspace_;
  BoundaryPoreProfile profile_;
  Field<double> phi_, T_, psi_, rho_;
  Field<double> phi_old_, T_old_, psi_old_;
  double time_ = 0.0;
  double phi_residual_ = 0.0;
  double psi_residual_ = 0.0;
  double T_residual_ = 0.0;
  double latent_integral_ = 0.0;
  double heat_out_bottom_ = 0.0;
  double heat_out_top_ = 0.0;
  double thermal_balance_error_ = 0.0;
  double potential_flux_out_ = 0.0;
  double potential_capacity_term_ = 0.0;
  double potential_phase_source_ = 0.0;
  double potential_thermal_source_ = 0.0;
  double potential_reservoir_budget_ = 0.0;
  int newton_iterations_ = 0;
  int krylov_iterations_ = 0;
};

}  // namespace time
}  // namespace alouette
