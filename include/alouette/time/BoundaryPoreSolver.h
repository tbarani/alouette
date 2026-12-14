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
#include "alouette/time/BoundaryPoreTypes.h"

#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Field.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/thermal/BoundaryConduction.h"

#include <array>
#include <cstddef>
#include <memory>
#include <string>

namespace alouette {
namespace detail { class DeviceBoundaryPore; }
namespace time {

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
   * \param transport Device MPI buffer location (`Staged` default, `Aware` opt-in;
   *                  requires Device execution when `Aware`).
   * \throws std::invalid_argument On bad or rank-disagreeing step controls,
   *         uniformly on every rank.
   */
  BoundaryPoreSolver(core::BoundaryGrid grid, const PoreMigration& model,
                     BoundaryPoreStepParams step, ExecutionKind execution = ExecutionKind::Host,
                     DeviceTransport transport = DeviceTransport::Staged);
  ~BoundaryPoreSolver();
  /// \brief Move the accepted state and its workspace.
  /// \param other Source driver.
  BoundaryPoreSolver(BoundaryPoreSolver&& other) noexcept;

  /// \return Resolved execution backend.
  ExecutionKind execution() const noexcept { return execution_; }
  /// \return Resolved device MPI buffer policy.
  DeviceTransport device_transport() const noexcept { return transport_; }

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
  struct HostWorkspace;
  struct LaggedWorkspace;
  struct HostJointWorkspace;

  friend class detail::DeviceBoundaryPore;
  friend std::optional<BoundaryPoreInitialHeat> initialize_boundary_pore(
      BoundaryPoreSolver&, const BoundaryPoreInitialConditions&, const BoundaryPoreInitialObserver&);

  static void destroy_lagged(LaggedWorkspace* p);
  static void destroy_joint(HostJointWorkspace* p);

  /// Run the legacy lagged staggered transaction.
  void step_lagged_v1();
  /// Run the separate joint/heat/rho transaction.
  void step_joint_test6();
  /// Return the persistent joint-path steady heat solver on Host.
  thermal::BoundaryConduction& joint_heat();
  LaggedWorkspace* lagged_workspace() const noexcept;
  void set_lagged_workspace(
      std::unique_ptr<LaggedWorkspace, void (*)(LaggedWorkspace*)> ws);
  HostJointWorkspace* joint_workspace() const noexcept;
  void set_joint_workspace(
      std::unique_ptr<HostJointWorkspace, void (*)(HostJointWorkspace*)> ws);

  /// Validate a staged field shape/finiteness collectively; returns refusal.
  std::string validate_field(const Field<double>& f, bool require_positive,
                             const char* name) const;

  core::BoundaryGrid grid_;
  const PoreMigration& model_;
  BoundaryPoreStepParams step_;
  ExecutionKind execution_;
  DeviceTransport transport_;
#ifdef ALOUETTE_HAVE_GPU
  std::unique_ptr<detail::DeviceBoundaryPore> cuda_;
#endif
  /// Opaque Host-side persistent workspace (transforms, operators, scratch).
  std::unique_ptr<HostWorkspace> host_;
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
