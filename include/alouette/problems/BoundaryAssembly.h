// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryAssembly.h
 * \brief Owning factory lowering `EquationSystem`/`ResolvedSystem` onto
 *        `BoundaryEvolutionProblem` (P9).
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/assembly/BoundaryFvLowering.h"
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Coefficient.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Parameters.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/problems/BoundaryCondition.h"
#include "alouette/problems/BoundaryEvolutionProblem.h"

#include <memory>
#include <string>
#include <vector>

namespace alouette {

/**
 * \brief Assembly options for `assembleBoundaryFv`.
 */
struct BoundaryFvAssemblyOptions {
  std::string problem_name{};  ///< Optional override; defaults to `plan.system_name`.
  std::string target_field_override{};  ///< Optional `FieldState` rename; defaults to `plan.target_field`.
  ExecutionKind execution{ExecutionKind::Host};  ///< Requested execution space (`Device` is refused).
  Parameters solver_params{};  ///< PCG parameters only (`max_iter`, `rtol`, `atol`).
  std::shared_ptr<const Coefficient> prescribed_source{};  ///< Optional spatio-temporal source added to any constant reaction.
};

/**
 * \brief Lower and assemble a `BoundaryEvolutionProblem` from a `ResolvedSystem`.
 *
 * Uses original un-normalized `C`, `D`, and `Q` values, enforces explicit
 * coverage of all four faces with matching per-axis kinds, rejects periodic
 * spectral solver keys and `ExecutionKind::Device`, and enables strict Host
 * residency so Device-resident `FieldState` slabs are refused without staging.
 *
 * \param resolved Immutable resolved system snapshot.
 * \param grid     Distributed 2D cell-centred boundary grid.
 * \param bcs      Insulated or constant Dirichlet conditions covering each face exactly once.
 * \param options  Optional name, field rename, PCG parameters, and prescribed source.
 * \return Owning `BoundaryEvolutionProblem` configured with strict Host residency.
 * \throws std::invalid_argument On unsupported operators, Device execution,
 *         incomplete/mismatched boundary conditions, or invalid solver keys.
 */
std::unique_ptr<BoundaryEvolutionProblem> assembleBoundaryFv(
    const ResolvedSystem& resolved, core::BoundaryGrid grid,
    const std::vector<BoundaryCondition>& bcs,
    const BoundaryFvAssemblyOptions& options = {});

/**
 * \brief Resolve, lower, and assemble a `BoundaryEvolutionProblem` from an `EquationSystem`.
 *
 * \param system  Equation system builder to resolve and lower.
 * \param grid    Distributed 2D cell-centred boundary grid.
 * \param bcs     Insulated or constant Dirichlet conditions covering each face exactly once.
 * \param options Optional name, field rename, PCG parameters, and prescribed source.
 * \return Owning `BoundaryEvolutionProblem` configured with strict Host residency.
 * \throws std::invalid_argument Propagated from `resolve()` or `assembleBoundaryFv()`.
 */
std::unique_ptr<BoundaryEvolutionProblem> assembleBoundaryFv(
    const EquationSystem& system, core::BoundaryGrid grid,
    const std::vector<BoundaryCondition>& bcs,
    const BoundaryFvAssemblyOptions& options = {});

}  // namespace alouette
