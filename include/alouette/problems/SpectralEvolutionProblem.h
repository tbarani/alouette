// SPDX-License-Identifier: GPL-3.0-or-later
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

#include <memory>
#include <string>
#include <vector>

namespace alouette {

/**
 * \brief Periodic Fourier-spectral evolution `Problem` wrapping
 *        `StabilizedSemiImplicit` or `AdamsBashforthMoulton`.
 *
 * Advances a `Model` on a shared `FieldState` by copying the model's named
 * fields into the solver via `Field::copy_from` (supporting Host and Device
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
   *                  `Runtime::mpi_comm()`).
   * \throws std::invalid_argument If `name` is empty.
   */
  SpectralEvolutionProblem(std::string name, const SpectralGrid& grid,
                           ExecutionKind execution = ExecutionKind::Host,
                           void* mpi_comm = nullptr);

  /**
   * \brief Bind the phase-field `Model` and its `FieldState` field mapping.
   *
   * When `field_names` is empty, names are queried from `model->field_name(a)`
   * for `0 <= a < model->n_fields()`. Rebuilds the underlying solver lazily on
   * the next `initialize()` or `solve()`.
   *
   * \param model       Non-null shared ownership of the model to integrate.
   * \param field_names Optional ordered list of `FieldState` names matching
   *                    `model->n_fields()`.
   * \throws std::invalid_argument If `model` is null, field count mismatches,
   *         or any field name is empty or duplicated.
   */
  void set_model(std::shared_ptr<Model> model,
                 const std::vector<std::string>& field_names = {});

  /**
   * \brief Configure the spectral time-integration scheme and options.
   *
   * Supported schemes are `"StabilizedSemiImplicit"` (default) and
   * `"AdamsBashforthMoulton"`. Supported parameter keys include `"fft"`
   * (`"r2c"` or `"c2c"`), `"order"`, `"predictor_order"`, `"corrector_order"`,
   * `"correctors"`, `"corrector_steps"`, `"substeps"`, `"dealiasing"`,
   * `"transport"` (`"staged"` or `"aware"`), and `"dt"`.
   *
   * \param scheme Scheme identifier string.
   * \param params Optional integrator configuration parameters.
   * \throws std::invalid_argument If `scheme` is unrecognized or a parameter
   *         value is invalid.
   */
  void set_time_integrator(const std::string& scheme,
                           const Parameters& params = {});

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
   * \return Solve report carrying `"lyapunov"`, `"time"`, and `"dt"` metrics.
   * \throws std::logic_error If no model has been set.
   * \throws std::invalid_argument If `t` or `dt` is invalid or field shapes mismatch.
   * \throws std::out_of_range If any declared field is absent from `state`.
   */
  SolveReport solve(FieldState& state, double t, double dt) override;

  /**
   * \brief Evaluate the collective Lyapunov functional on the solver state.
   * \return Globally reduced Lyapunov energy.
   * \throws std::logic_error If the solver has not been constructed yet.
   */
  double lyapunov() const;

  /**
   * \brief Access the underlying spectral time integrator.
   * \return Const reference to the constructed `StabilizedSemiImplicit` instance.
   * \throws std::logic_error If the solver has not been constructed yet.
   */
  const StabilizedSemiImplicit& solver() const;

 private:
  void ensure_solver(double initial_dt);
  void validate_state_fields(const FieldState& state) const;
  Parameters effective_integrator_params() const;

  std::string name_;
  SpectralGrid grid_;
  ExecutionKind execution_;
  void* mpi_comm_;
  std::shared_ptr<Model> model_;
  std::vector<std::string> field_names_;
  std::string scheme_{"StabilizedSemiImplicit"};
  Parameters integrator_params_;
  std::unique_ptr<StabilizedSemiImplicit> solver_;
};

}  // namespace alouette
