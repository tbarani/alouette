// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file SimRunConfig.h
 * \brief Internal CLI option parsing, JSON validation, and FieldState setup for `alouette run`.
 * \author Tommaso Barani
 */
#pragma once

#include "cli/Arguments.h"
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Coefficient.h"
#include "alouette/core/Execution.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/problems/BoundaryCondition.h"
#include "alouette/time/AdaptiveTimeController.h"

#include <nlohmann/json.hpp>

#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace alouette::cli::detail {

/// Parsed command-line options for `alouette run`.
struct SimRunCliOptions {
  std::string config_path;                ///< Path to the simulation JSON config.
  std::vector<std::string> set_overrides; ///< Raw `--set key=value` override strings.
  std::optional<long> cli_steps;          ///< Optional `--steps` override.
  std::optional<double> cli_dt;           ///< Optional `--dt` override.
  std::optional<std::string> cli_out;     ///< Optional `--out` directory override.
  std::optional<std::string> cli_restart; ///< Optional `--restart` checkpoint path.
  bool allow_jit{false};                  ///< Permit JIT plugin compilation when true.
  bool dry_run{false};                    ///< Validate and summarize without running steps.
  ExecutionOptions exec_opts;             ///< Parsed execution and transport flags.
};

/// Parsed output schedule for VTI, checkpoint, and CSV writers.
struct OutputPlan {
  bool has_vti{false};                 ///< True when VTI output is enabled.
  int vti_every{1};                    ///< VTI write cadence in steps.
  bool vti_initial{false};             ///< True to write an initial frame before stepping.
  std::vector<std::string> vti_fields; ///< Field names written to VTI frames.
  bool has_checkpoint{false};          ///< True when HDF5 checkpointing is enabled.
  std::string ckpt_path;               ///< Destination checkpoint file path.
  int ckpt_every{1};                   ///< Checkpoint cadence in steps.
  bool has_csv{false};                 ///< True when CSV time-series output is enabled.
  std::string csv_path;                ///< Destination CSV file path.
  int csv_every{1};                    ///< CSV append cadence in steps.
  std::vector<std::string> csv_fields; ///< Field names summarized in CSV output.
};

/// Validated top-level configuration for an `alouette run` invocation.
struct SimRunConfig {
  std::string run_name{"simulation"};  ///< Simulation label for logs and manifests.
  alouette::Parameters run_params;     ///< Run-level scalar parameters.
  std::string domain_kind;             ///< Domain kind (`periodic` or `boundary_2d`).
  std::optional<alouette::SpectralGrid> spectral_grid;  ///< Periodic spectral grid when applicable.
  std::optional<alouette::core::BoundaryGrid> boundary_grid;  ///< 2D FV grid when applicable.
  alouette::FftKind periodic_fft{alouette::FftKind::R2C};  ///< Periodic FFT representation.
  std::string coupling_scheme{"staggered"};  ///< Problem coupling scheme name.
  double dt{0.0};                      ///< Outer time step size (or initial dt when adaptive).
  long steps{0};                       ///< Total number of outer steps (fixed-step mode).
  bool adaptive{false};                ///< True when `coupling.adaptive` is configured.
  double t_end{0.0};                   ///< Target end time in adaptive mode.
  alouette::AdaptiveTimeOptions adaptive_opts;  ///< Validated PI controller options.
  int picard_max_iters{10};            ///< Maximum Picard coupling iterations per step.
  double picard_rtol{1e-6};            ///< Relative Picard convergence tolerance.
  std::string out_dir{"out"};          ///< Output root directory.
  std::string out_label;               ///< Output file series label.
  OutputPlan output_plan;              ///< Validated writer schedules.
};

/**
 * \brief Verify that a JSON node is an object.
 * \param value JSON node to check.
 * \param where Diagnostic context path.
 * \throws std::invalid_argument If `value` is not an object.
 */
void requireObject(const nlohmann::json& value, const std::string& where);

/**
 * \brief Verify that a JSON object contains only keys from `allowed`.
 * \param obj     JSON object to inspect.
 * \param allowed Permitted key names.
 * \param where   Diagnostic context path.
 * \throws std::invalid_argument If `obj` is not an object or has unknown keys.
 */
void requireKnownKeys(const nlohmann::json& obj,
                      std::initializer_list<const char*> allowed,
                      const std::string& where);

/**
 * \brief Parse a finite JSON number.
 * \param value JSON node to parse.
 * \param where Diagnostic context path.
 * \return Finite double value.
 */
double requireFiniteJsonNumber(const nlohmann::json& value,
                               const std::string& where);

/**
 * \brief Parse a strictly positive finite JSON number.
 * \param value JSON node to parse.
 * \param where Diagnostic context path.
 * \return Positive finite double value.
 */
double requirePositiveJsonNumber(const nlohmann::json& value,
                                 const std::string& where);

/**
 * \brief Parse a non-negative finite JSON number.
 * \param value JSON node to parse.
 * \param where Diagnostic context path.
 * \return Non-negative finite double value.
 */
double requireNonnegativeJsonNumber(const nlohmann::json& value,
                                    const std::string& where);

/**
 * \brief Parse a strictly positive 32-bit JSON integer.
 * \param value JSON node to parse.
 * \param where Diagnostic context path.
 * \return Positive `int` value.
 */
int requirePositiveJsonInt(const nlohmann::json& value,
                           const std::string& where);

/**
 * \brief Parse a non-empty JSON string.
 * \param value JSON node to parse.
 * \param where Diagnostic context path.
 * \return Non-empty string value.
 */
std::string requireNonemptyString(const nlohmann::json& value,
                                  const std::string& where);

/**
 * \brief Parse a JSON array of non-empty strings.
 * \param value       JSON node to parse.
 * \param where       Diagnostic context path.
 * \param allow_empty Whether an empty array is accepted.
 * \return Vector of validated strings.
 */
std::vector<std::string> requireStringArray(const nlohmann::json& value,
                                            const std::string& where,
                                            bool allow_empty);

/**
 * \brief Convert a JSON object into `alouette::Parameters`.
 * \param obj   JSON object node.
 * \param where Diagnostic context path.
 * \return Parsed parameters object.
 */
alouette::Parameters jsonToParameters(const nlohmann::json& obj,
                                      const std::string& where);

/**
 * \brief Parse a scalar coefficient from a number or `{"expr"|"formula"|"value": ...}`.
 * \param node       JSON node describing the coefficient.
 * \param run_params Run-level parameters available to expression formulas.
 * \param where      Diagnostic context path.
 * \return Shared pointer to the constructed coefficient.
 */
std::shared_ptr<const alouette::Coefficient> parseScalarCoefficient(
    const nlohmann::json& node, const alouette::Parameters& run_params,
    const std::string& where);

/**
 * \brief Parse thermal phase-field parameters from JSON.
 * \param obj   JSON object node.
 * \param where Diagnostic context path.
 * \return Populated `ThermalPhaseFieldParams`.
 */
alouette::ThermalPhaseFieldParams parseThermalPfParams(
    const nlohmann::json& obj, const std::string& where);

/**
 * \brief Parse boundary condition declarations for a 2D boundary problem.
 * \param bcs_json   JSON object mapping boundary sides to BC specs.
 * \param run_params Run-level parameters available to expression formulas.
 * \param where      Diagnostic context path.
 * \param out        Output vector appended with parsed boundary conditions.
 */
void parseBoundaryConditions(const nlohmann::json& bcs_json,
                             const alouette::Parameters& run_params,
                             const std::string& where,
                             std::vector<alouette::BoundaryCondition>& out);

/**
 * \brief Parse a composite thermal scalar-map rule name.
 * \param text  Rule name string.
 * \param where Diagnostic context path.
 * \return Corresponding `ScalarMap` enum value.
 */
alouette::homogenization::composite::ScalarMap parseScalarMapKind(
    const std::string& text, const std::string& where);

/**
 * \brief Compile a single-field scalar mapping expression into a callable.
 * \param field_name Primary field variable name.
 * \param formula    Scalar expression formula string.
 * \param run_params Run-level parameters bound into the expression.
 * \param where      Diagnostic context path.
 * \return Callable mapping a field value to a scalar result.
 */
std::function<double(double)> makeFieldExprMap(
    const std::string& field_name, const std::string& formula,
    const alouette::Parameters& run_params, const std::string& where);

/**
 * \brief Parse command-line arguments for `alouette run`.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return Parsed CLI options struct.
 */
SimRunCliOptions parseSimRunCliArgs(int argc, char** argv);

/**
 * \brief Apply `--set` overrides and validate top-level configuration collectively.
 * \param spec Loaded JSON configuration (mutated in place by `--set` overrides).
 * \param opts Parsed CLI options.
 * \param comm Opaque MPI communicator pointer.
 * \return Validated `SimRunConfig`.
 */
SimRunConfig parseSimRunConfig(nlohmann::json& spec,
                               const SimRunCliOptions& opts, void* comm);

/**
 * \brief Allocate a `FieldState` matching the validated domain layout.
 * \param cfg       Validated run configuration.
 * \param execution Requested execution backend.
 * \param comm      Opaque MPI communicator pointer.
 * \return Newly constructed `FieldState`.
 */
std::unique_ptr<alouette::FieldState> createFieldState(
    const SimRunConfig& cfg, ExecutionKind execution, void* comm);

/**
 * \brief Register fields, apply initial conditions, and validate output field names.
 * \param spec        Loaded JSON configuration.
 * \param cfg         Validated run configuration (updates default VTI field list).
 * \param state       Target `FieldState` to populate.
 * \param field_order Output vector receiving declared field names in order.
 * \param comm        Opaque MPI communicator pointer.
 */
void populateFieldState(const nlohmann::json& spec, SimRunConfig& cfg,
                        alouette::FieldState& state,
                        std::vector<std::string>& field_order, void* comm);

}  // namespace alouette::cli::detail
