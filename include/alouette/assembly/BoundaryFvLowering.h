// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryFvLowering.h
 * \brief Pure lowering of the scalar mixed-boundary subset of `EquationSystem`
 *        to un-normalized 2D finite-volume plan metadata (P9).
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Coefficient.h"
#include "alouette/core/Execution.h"
#include "alouette/equations/EquationSystem.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace alouette {

/**
 * \brief Diffusivity evaluation mode lowered for the 2D mixed-boundary FV path.
 */
enum class BoundaryFvDiffusivityKind {
  Constant,           ///< Spatially and temporally uniform diffusivity \verbatim D >= 0 \endverbatim.
  LaggedTargetState,  ///< Pointwise scalar diffusivity \verbatim D(u^n) \endverbatim lagged per step.
};

/**
 * \brief Execution-backend capabilities and transfer-boundary report for 2D FV.
 */
struct BoundaryFvExecutionCapabilities {
  bool host_supported{true};    ///< True when Host FV execution is supported.
  bool device_supported{false};  ///< False: no qualified resident Device FV evolution solver exists.
  std::string transfer_boundary{
      "Host-only: FVOperator2D and PCG operate directly on Host slabs; "
      "Device execution and Device-resident FieldState are refused without "
      "silent staging"};  ///< Explicit transfer-boundary contract.
  std::string device_refusal_reason{
      "2D mixed-boundary FV assembly is Host-only; no qualified resident "
      "device FV evolution solver exists (staged Host fallback is refused)"};  ///< Refusal message for Device.

  /**
   * \brief Query whether this FV lowering can execute on `exec`.
   * \param exec Requested execution target.
   * \return True when `exec` is supported by this lowered plan.
   */
  bool canRunOn(ExecutionKind exec) const noexcept {
    if (exec == ExecutionKind::Host) {
      return host_supported;
    }
    return device_supported;
  }

  /**
   * \brief Return a refusal explanation for `exec`, or empty string if supported.
   * \param exec Requested execution target.
   * \return Human-readable refusal reason or empty string.
   */
  std::string refusalReason(ExecutionKind exec) const {
    if (canRunOn(exec)) {
      return {};
    }
    if (exec == ExecutionKind::Host) {
      return "Host execution is not supported for this 2D FV plan";
    }
    return device_refusal_reason;
  }
};

/**
 * \brief Self-contained un-normalized plan for the 2D mixed-boundary FV subset.
 *
 * Represents \verbatim C * dt(u) = div(D grad u) + Q \endverbatim with original
 * (not spectrally normalized) `C`, `D`, and `Q` values so `BoundaryEvolutionProblem`
 * preserves harmonic interior faces, the SPD contract, and PCG tolerances.
 */
struct BoundaryFvPlan {
  std::string system_name;  ///< Originating equation-system name.
  std::string target_field;  ///< Sole evolved scalar target field name.
  double mass_scale{1.0};  ///< Original un-normalized time coefficient \verbatim C > 0 \endverbatim.
  BoundaryFvDiffusivityKind diffusivity_kind{
      BoundaryFvDiffusivityKind::Constant};  ///< Lowered diffusivity mode.
  double constant_diffusivity{0.0};  ///< Original constant \verbatim D >= 0 \endverbatim (or constant addend when lagged).
  bool has_reaction{false};  ///< True when one or more constant reaction/source terms were lowered.
  double constant_reaction{0.0};  ///< Original un-normalized constant source \verbatim Q \endverbatim.
  std::function<double(double)> diffusivity_fn{};  ///< Self-contained scalar \verbatim D(u) \endverbatim evaluator when lagged.
  std::shared_ptr<const Coefficient> reaction_coefficient{};  ///< `ConstantCoefficient(Q)` when `has_reaction`, else null.
  BoundaryFvExecutionCapabilities execution{};  ///< Host-only execution and transfer-boundary report.
  std::string physics_definition;  ///< Canonical `equation_system_v1` JSON definition.
  std::string fingerprint;  ///< Diagnostic FNV-1a-64 fingerprint of `physics_definition`.

  /**
   * \brief Return a deterministic human-readable summary of this FV plan.
   * \return Multi-field single-string summary.
   */
  std::string planSummary() const;

  /**
   * \brief Return the execution plan report as compact sorted-key JSON.
   *
   * Uses formulation `"boundary_fv_plan_v1"`.
   * \return Compact JSON string.
   */
  std::string planJson() const;
};

/**
 * \brief One row of the published 2D mixed-boundary FV capability table.
 */
struct BoundaryFvCapabilityEntry {
  std::string feature;   ///< Language/solver feature name.
  std::string status;    ///< Support status (`supported`, `refused`, etc.).
  std::string lowering;  ///< Mapping or refusal rationale.
};

/**
 * \brief Return the published capability table for the P9 2D FV lowering.
 * \return Ordered capability rows suitable for docs and CLI discovery.
 */
std::vector<BoundaryFvCapabilityEntry> boundaryFvCapabilityTable();

/**
 * \brief Serialize `boundaryFvCapabilityTable()` as compact JSON.
 * \return Compact JSON array string with sorted object keys.
 */
std::string boundaryFvCapabilityTableJson();

/**
 * \brief Validate and lower an immutable `ResolvedSystem` to the 2D FV subset.
 *
 * Purely local: performs no MPI collectives, allocates no grid or solver, and
 * keeps original un-normalized `C`, `D`, and `Q` values.
 *
 * \param resolved Immutable resolved system snapshot.
 * \return Self-contained `BoundaryFvPlan` independent of `resolved` lifetime.
 * \throws std::invalid_argument If `resolved` lies outside the supported
 *         scalar 2D mixed-boundary FV subset.
 */
BoundaryFvPlan lowerBoundaryFv(const ResolvedSystem& resolved);

/**
 * \brief Resolve and lower an `EquationSystem` builder to the 2D FV subset.
 *
 * \param system Equation system builder to resolve and validate.
 * \return Self-contained `BoundaryFvPlan` independent of `system` lifetime.
 * \throws std::invalid_argument Propagated from `resolve()` or `lowerBoundaryFv()`.
 */
BoundaryFvPlan lowerBoundaryFv(const EquationSystem& system);

}  // namespace alouette
