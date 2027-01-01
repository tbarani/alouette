// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file SpectralEvolutionProblem.h
 * \brief Generic periodic spectral evolution problem wrapping time integrators.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Execution.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/problems/Problem.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace alouette {

class SpectralModel;

/**
 * \brief Periodic Fourier-spectral evolution `Problem` wrapping
 *        `StabilizedSemiImplicit` or `AdamsBashforthMoulton`.
 *
 * Advances a `Model` on a shared `FieldState` by copying the model's named
 * fields into the solver via `Field::copyFrom` (supporting Host and Device
 * residencies), calling `step()`, copying updated fields back, and recording
 * the spectral `lyapunov()` functional in `SolveReport::metrics`.
 */
class SpectralEvolutionProblem final : public Problem {
 public:
  /**
   * \brief Construct a periodic spectral evolution problem.
   * \param name      Human-readable problem identifier.
   * \param grid      Global periodic spectral grid.
   * \param execution Execution space (`Host` or `Device`).
   * \param mpi_comm  Optional opaque `MPI_Comm` pointer (`nullptr` uses
   *                  `Runtime::mpiComm()`).
   * \throws std::invalid_argument If `name` is empty.
   */
  SpectralEvolutionProblem(std::string name, const SpectralGrid& grid,
                           ExecutionKind execution = ExecutionKind::Host,
                           void* mpi_comm = nullptr);

  /**
   * \brief Bind the phase-field `Model` and its `FieldState` field mapping.
   *
   * When `field_names` is empty, names are queried from `model->fieldName(a)`
   * for `0 <= a < model->nFields()`. Rebuilds the underlying solver lazily on
   * the next `initialize()` or `solve()`.
   *
   * \param model       Non-null shared ownership of the model to integrate.
   * \param field_names Optional ordered list of `FieldState` names matching
   *                    `model->nFields()`.
   * \throws std::invalid_argument If `model` is null, field count mismatches,
   *         or any field name is empty or duplicated.
   */
  void setModel(std::shared_ptr<Model> model,
                 const std::vector<std::string>& field_names = {});

  /**
   * \brief Configure the spectral time-integration scheme and options.
   *
   * Supported schemes are `"StabilizedSemiImplicit"` (default),
   * `"AdamsBashforthMoulton"`, and `"ImexBdf2"`. Supported parameter keys
   * include `"fft"` (`"r2c"` or `"c2c"`), `"order"`, `"predictor_order"`,
   * `"corrector_order"`, `"correctors"`, `"corrector_steps"`,
   * `"maxStepRatio"`, `"substeps"`, `"dealiasing"`, `"dealiasingPolicy"`
   * (`"none"`, `"two_thirds"`, `"half_band"`, or `"padded"`), `"transport"`
   * (`"staged"` or `"aware"`), and `"dt"`.
   *
   * \param scheme Scheme identifier string.
   * \param params Optional integrator configuration parameters.
   * \throws std::invalid_argument If `scheme` is unrecognized or a parameter
   *         value is invalid.
   */
  void setTimeIntegrator(const std::string& scheme,
                           const Parameters& params = {});

  /**
   * \brief Arm embedded temporal error gating for adaptive coupling trials.
   * \param rtol Positive finite relative tolerance.
   * \param atol Positive finite absolute tolerance.
   * \throws std::invalid_argument If `rtol` or `atol` is non-positive or non-finite.
   */
  void setTrialErrorTolerance(double rtol, double atol);

  /// \brief Disable embedded temporal error gating on subsequent trials.
  void clearTrialErrorTolerance() noexcept;

  /// \return True when embedded temporal error gating is currently armed.
  bool hasTrialErrorTolerance() const noexcept { return error_gating_; }

  /// \return Configured time-integration scheme name.
  const std::string& timeIntegratorScheme() const noexcept { return scheme_; }

  /// \copydoc Problem::setSolverParameters
  void setSolverParameters(const Parameters& params) override;

  /// \copydoc Problem::name
  std::string name() const override;

  /// \copydoc Problem::reads
  std::vector<std::string> reads() const override;

  /// \copydoc Problem::writes
  std::vector<std::string> writes() const override;

  /**
   * \brief Validate fields in `state`, build the solver lazily, and stage initial state.
   * \param state Shared field state providing the model fields.
   * \throws std::logic_error If no model has been set.
   * \throws std::out_of_range If any declared field is absent from `state`.
   * \throws std::invalid_argument If local field shapes disagree with the solver.
   */
  void initialize(FieldState& state) override;

  /**
   * \brief Advance the model over `[t, t + dt]` using the configured spectral solver.
   * \param state Shared field state updated in place.
   * \param t     Start time of the step (must be finite).
   * \param dt    Time-step size (must be positive and finite).
   * \return Solve report with `"time"`, `"dt"` and `"lyapunov"` when defined.
   * \throws std::logic_error If no model has been set.
   * \throws std::invalid_argument If `t` or `dt` is invalid or field shapes mismatch.
   * \throws std::out_of_range If any declared field is absent from `state`.
   */
  SolveReport solve(FieldState& state, double t, double dt) override;

  /// \return Whether the model uses the immutable assembled-equation path.
  bool usesEquationSystem() const noexcept;

  /// \return The assembled model, or null for a legacy model.
  const SpectralModel* spectralModel() const noexcept;

  /**
   * \brief Check that the solver and coupling use congruent communicators.
   * FieldState has no MPI provenance; its geometry and slab are checked separately.
   * \param coupling_comm Opaque communicator on which the coupling executes.
   */
  void validateCouplingCommunicator(void* coupling_comm) const;

  /**
   * \brief Capture the accepted state before any coupled solve in the interval.
   * \param state Shared state before the first sweep.
   * \param dt Proposed timestep.
   */
  void beginTrial(const FieldState& state, double dt) override;

  /**
   * \brief Set the substep count for the active trial without rebuilding plans.
   * \param nsub Number of internal updates per outer step (`>= 1`).
   */
  void setTrialSubsteps(int nsub);

  /// \copydoc Problem::update
  void update(FieldState& state) override;
  /// \copydoc Problem::revert
  void revert(FieldState& state) override;
  /// \copydoc Problem::identity
  std::string identity() const override;

  /**
   * \brief Collectively save an accepted assembled SSI or ABM problem and evolved fields.
   * Read-only inputs are externally owned and must be supplied by the caller
   * when resuming. Assembled ABM checkpoints serialize exact multistep history
   * under `alouette_field_state` format version 2. Legacy (non-assembled) models
   * must use the direct `Solver::saveCheckpoint` / `loadCheckpoint` API.
   * \param path Destination HDF5 file.
   * \param state Accepted shared field state.
   */
  void saveStateCheckpoint(const std::string& path, const FieldState& state) const;

  /**
   * \brief Collectively restore an assembled SSI or ABM problem after validating identity.
   * Restores exact ABM multistep history transactionally when present in format
   * version 2 checkpoints. Refuses mismatched identities, stripped history,
   * non-finite payloads, active trials, and legacy (non-assembled) models
   * before mutating state, solver fields, clock, or live ABM history.
   * \param path Source HDF5 file.
   * \param state Shared state to restore.
   */
  void loadStateCheckpoint(const std::string& path, FieldState& state);

  /**
   * \brief Evaluate the collective Lyapunov functional on the solver state.
   * \return Globally reduced Lyapunov energy.
   * \throws std::logic_error If the solver has not been constructed yet.
   */
  double lyapunov() const;

  /**
   * \brief Return the execution space configured for this problem.
   * \return `ExecutionKind::Host` or `ExecutionKind::Device`.
   */
  ExecutionKind execution() const noexcept;

  /**
   * \brief Return the communicator resolved for this problem and its solver.
   * \return Opaque `MPI_Comm`; never null after solver construction.
   */
  void* mpiComm() const noexcept;

  /**
   * \brief Count solver/plan-owning constructions, including replaced solvers.
   * \return Cumulative count; retries of an existing solver do not increment it.
   */
  std::size_t solverConstructionCount() const noexcept;

  /**
   * \brief Return the effective device MPI buffer transport policy.
   * \return Resolved `DeviceTransport` (`Staged` or `Aware`).
   */
  DeviceTransport transport() const;

  /**
   * \brief Access the underlying spectral time integrator.
   * \return Const reference to the constructed `StabilizedSemiImplicit` instance.
   * \throws std::logic_error If the solver has not been constructed yet.
   */
  const StabilizedSemiImplicit& solver() const;

  /**
   * \brief Return the accepted micro clock, excluding any active trial.
   * \return Accepted solver time.
   */
  double acceptedTime() const;

  /**
   * \brief Return the live micro clock, including an active trial.
   * \return Current solver time.
   */
  double trialTime() const;

 private:
  void ensureSolver(double initial_dt);
  void validateStateFields(const FieldState& state) const;
  Parameters effectiveIntegratorParams() const;
  void* problemCommunicator() const;
  void restoreSolverTrial();
  void validateStateCheckpoint() const;
  std::string checkpointIdentity() const;

  struct Trial {
    std::vector<Field<double>> solver_fields;
    std::vector<Field<double>> accepted_fields;
    double time;
    double dt;
    int substeps;
    int pending_substeps;
    SolveReport pending_report;
  };

  std::string name_;
  SpectralGrid grid_;
  ExecutionKind execution_;
  void* mpi_comm_;
  std::shared_ptr<Model> model_;
  std::vector<std::string> field_names_;
  std::string scheme_{"StabilizedSemiImplicit"};
  Parameters integrator_params_;
  std::unique_ptr<StabilizedSemiImplicit> solver_;
  std::size_t solver_construction_count_{0};
  std::unique_ptr<Trial> trial_;
  bool error_gating_{false};
  double error_rtol_{1e-4};
  double error_atol_{1e-7};
};

}  // namespace alouette
