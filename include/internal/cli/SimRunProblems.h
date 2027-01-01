// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file SimRunProblems.h
 * \brief Internal problem construction and checkpoint compatibility checks for `alouette run`.
 * \author Tommaso Barani
 */
#pragma once

#include "cli/SimRunConfig.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/problems/Problem.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

#include <nlohmann/json.hpp>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace alouette::cli::detail {

/// Collection of constructed problems and metadata returned by `buildRunProblems`.
struct BuiltProblems {
  std::vector<std::unique_ptr<alouette::Problem>> owned_problems;  ///< Owned problem instances.
  std::vector<std::string> problem_summaries;  ///< Human-readable per-problem summaries.
  nlohmann::json problem_manifest = nlohmann::json::array();  ///< Manifest JSON entries.
  bool has_deferred_jit{false};  ///< True when a dry run deferred JIT compilation.
  std::vector<std::pair<alouette::SpectralEvolutionProblem*, std::string>>
      spectral_problems;  ///< Non-owning pointers and labels for spectral problems.
  std::vector<alouette::Problem*> assembled_boundary_problems;  ///< Assembled FV boundary problems.
  std::vector<alouette::ResolvedSystem> assembled_resolved;  ///< Resolved equation systems.
};

/**
 * \brief Construct all problems declared in `config.problems` and check rank agreement.
 *
 * Calls `alouette::verifyCollectiveAgreement` for assembled systems outside the
 * parsing `core::collectiveGuard` so collective calls are never nested inside it.
 *
 * \param spec  Loaded JSON configuration.
 * \param cfg   Validated run configuration.
 * \param opts  Parsed CLI options.
 * \param state Populated `FieldState` used to validate field bindings.
 * \param comm  Opaque MPI communicator pointer.
 * \return Populated `BuiltProblems` bundle.
 */
BuiltProblems buildRunProblems(const nlohmann::json& spec,
                               const SimRunConfig& cfg,
                               const SimRunCliOptions& opts,
                               const alouette::FieldState& state, void* comm);

/**
 * \brief Validate P5 equation-system checkpoint/--restart compatibility.
 * \param built       Constructed problems bundle.
 * \param opts        Parsed CLI options.
 * \param output_plan Validated output schedule.
 * \param comm        Opaque MPI communicator pointer.
 * \return Pointer to the unique assembled `SpectralEvolutionProblem`, or `nullptr`
 *         when standard whole-state checkpoints apply.
 */
alouette::SpectralEvolutionProblem* validateEquationCheckpointCompatibility(
    const BuiltProblems& built, const SimRunCliOptions& opts,
    const OutputPlan& output_plan, void* comm);

}  // namespace alouette::cli::detail
