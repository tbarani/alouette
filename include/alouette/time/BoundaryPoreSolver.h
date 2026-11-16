// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryPoreSolver.h
 * \brief Transactional mixed-boundary pore driver with audited staggered histories.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Field.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/thermal/BoundaryConduction.h"

#include <string>
#include <vector>

namespace alouette {
namespace time {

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
   * \brief Construct the driver.
   * \param grid  The cell-centred 2D rectangle and communicator.
   * \param model The PoreMigration model (borrowed; must outlive the solver).
   * \param step  Boundary temperatures, dt and solver controls.
   * \throws std::invalid_argument On bad step controls or non-finite boundary
   *         temperatures.
   */
  BoundaryPoreSolver(core::BoundaryGrid grid, const PoreMigration& model,
                     BoundaryPoreStepParams step);

  /**
   * \brief Set the accepted initial state and promote histories to it.
   * \param phi Initial order parameter, local slab `(nx, local_ny)`.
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
   * \return The state, with local slabs on this rank.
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
   * \param state The state to load.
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
  /// Last accepted phase-solve true residual (volume-weighted L2).
  /// \return `phi_residual_`.
  double phi_residual() const { return phi_residual_; }
  /// Last accepted potential-solve true residual.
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
  /// Last integrated `theta_ref (T^{n+1}-T^n)/dt` term [mol/(m s)].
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

 private:
  /// Solve `(mass + A_k) x = rhs` by PCG preconditioned by the real transform.
  /// \return PCG iterations; throws on non-convergence.
  int pcg_solve(const Field<double>& k, const Field<double>& mass, double mass_ref,
                const thermal::BoundaryData& faces, const Field<double>& rhs,
                Field<double>& x);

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
};

}  // namespace time
}  // namespace alouette
