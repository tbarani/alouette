// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file AdaptiveTimeController.h
 * \brief Collective PI adaptive timestep controller for spectral integrators.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Field.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <functional>
#include <limits>
#include <vector>

namespace alouette {

/// Configuration options for the PI adaptive timestep controller.
struct AdaptiveTimeOptions {
  double rtol{1e-4};             ///< Relative temporal error tolerance (> 0).
  double atol{1e-7};             ///< Absolute temporal error tolerance (> 0).
  double dt_min{1e-12};          ///< Minimum permissible timestep (> 0).
  double dt_max{1e6};            ///< Maximum permissible timestep (>= dt_min).
  double safety{0.9};            ///< Safety factor inside (0, 1).
  double min_shrink{0.2};        ///< Minimum step multiplier on acceptance inside (0, 1).
  double max_growth{1.5};        ///< Maximum step multiplier on acceptance (> 1).
  double reject_shrink{0.5};     ///< Fallback multiplier on hard failure/rejection inside (0, 1).
  double deadband_low{0.8};      ///< Lower deadband bound (<= 1); inside deadband factor snaps to 1.
  double deadband_high{1.15};    ///< Upper deadband bound (>= 1); inside deadband factor snaps to 1.
  int max_rejections{16};        ///< Maximum consecutive rejections allowed per step (>= 1).
  int max_steps{1000000};        ///< Maximum accepted steps allowed in `advanceTo` (>= 1).
  bool use_pi{true};             ///< Use PI controller when prior accepted error exists.

  /**
   * \brief Validate all tolerances, bounds, and iteration limits.
   * \throws std::invalid_argument If any field is non-finite or out of range.
   */
  void validate() const;
};

/// Outcome of a single adaptive step attempt (after any internal retries).
struct AdaptiveStepResult {
  bool accepted{false};     ///< True if the step was accepted.
  double t_old{0.0};        ///< Simulation time before the step.
  double t_new{0.0};        ///< Simulation time after the step.
  double dt_used{0.0};      ///< Timestep actually accepted.
  double dt_next{0.0};      ///< Proposed timestep for the next step.
  double error_norm{0.0};   ///< Normalized mixed-tolerance error (<= 1 on acceptance).
  int rejections{0};        ///< Number of rejected trials before acceptance.
};

/// Summary returned by `advanceTo` over an integration interval.
struct AdaptiveRunReport {
  double t_start{0.0};         ///< Initial simulation time.
  double t_end{0.0};           ///< Final simulation time reached.
  long accepted_steps{0};      ///< Total accepted steps taken.
  long rejected_steps{0};      ///< Total rejected trials across the run.
  double dt_min_used{0.0};     ///< Smallest accepted timestep.
  double dt_max_used{0.0};     ///< Largest accepted timestep.
  double dt_next{0.0};         ///< Next proposed timestep at `t_end`.
  double max_error_norm{0.0};  ///< Maximum normalized error among accepted steps.
};

/**
 * \brief Collective PI adaptive timestep controller with rejection and rollback.
 *
 * Uses `ImexBdf2`'s zero-extra-FFT embedded first-order SSI comparison when
 * driving an `ImexBdf2` solver, and falls back to step-doubling Richardson
 * error estimation for other `StabilizedSemiImplicit` integrators (SSI, ABM).
 * Backup and trial buffers are kept in the solver's native residency (Host or
 * Device) and reused across steps.
 */
class AdaptiveTimeController {
 public:
  /**
   * \brief Construct a controller with validated options.
   * \param options Controller tolerances, bounds, and PI gains.
   * \throws std::invalid_argument If `options` fails validation.
   */
  explicit AdaptiveTimeController(const AdaptiveTimeOptions& options = {});

  /// \return Const reference to the active controller options.
  const AdaptiveTimeOptions& options() const noexcept { return opts_; }

  /**
   * \brief Reset controller history and optionally seed the next trial timestep.
   * \param initial_dt Positive timestep to seed, or negative to keep solver's `dt()`.
   */
  void reset(double initial_dt = -1.0);

  /// \return Currently scheduled trial timestep, or `-1.0` if unset.
  double currentDt() const noexcept { return current_dt_; }

  /**
   * \brief Compute the next timestep after an accepted step and update PI state.
   * \param dt_used              Accepted step size.
   * \param error_norm           Normalized mixed-tolerance error of the accepted step.
   * \param rejections_this_step Number of rejections preceding this acceptance.
   * \param estimator_order      Order `p` of the embedded lower-order estimate (`q = p + 1`).
   * \return Clamped next timestep.
   */
  double proposeAcceptedDt(double dt_used, double error_norm,
                           int rejections_this_step, int estimator_order = 1);

  /**
   * \brief Compute a shrunk trial timestep after a rejected attempt.
   * \param dt_tried        Rejected step size.
   * \param error_norm      Normalized error, or NaN for non-finite/hard failures.
   * \param estimator_order Order `p` of the embedded lower-order estimate (`q = p + 1`).
   * \return Shrunk timestep before `dt_min` exhaustion check.
   */
  double proposeRejectedDt(double dt_tried, double error_norm,
                           int estimator_order = 1) const;

  /**
   * \brief Advance `solver` by one error-controlled adaptive step.
   *
   * COLLECTIVE: every rank must call this method.
   *
   * \param solver  Spectral solver to advance.
   * \param t_limit Optional upper time limit (`+inf` for unconstrained).
   * \return Accepted step report.
   * \throws std::runtime_error If rejections or `dt_min` are exhausted (state restored).
   */
  AdaptiveStepResult stepAdaptive(
      StabilizedSemiImplicit& solver,
      double t_limit = std::numeric_limits<double>::infinity());

  /**
   * \brief Advance `solver` adaptively until `solver.time() == t_end`.
   *
   * COLLECTIVE: every rank must call this method.
   *
   * \param solver  Spectral solver to advance.
   * \param t_end   Target end time (must be finite and `>= solver.time()`).
   * \param on_step Optional callback invoked after each accepted step.
   * \return Summary statistics for the interval.
   * \throws std::invalid_argument If `t_end` is invalid.
   * \throws std::runtime_error If `max_steps`, `max_rejections`, or `dt_min` is exceeded.
   */
  AdaptiveRunReport advanceTo(
      StabilizedSemiImplicit& solver, double t_end,
      const std::function<void(const AdaptiveStepResult&)>& on_step = {});

 private:
  void ensureScratch(const StabilizedSemiImplicit& solver, bool need_full);
  double stepDoublingError(StabilizedSemiImplicit& solver, double dt_trial,
                           bool& all_finite, std::string& failure_msg);

  AdaptiveTimeOptions opts_;
  double current_dt_{-1.0};
  double prev_err_{1.0};
  bool has_prev_err_{false};
  bool prev_rejected_{false};

  std::vector<Field<double>> backup_fields_;
  std::vector<Field<double>> full_fields_;
  std::vector<Field<double>> diff_fields_;
};

}  // namespace alouette
