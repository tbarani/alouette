// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryAssembly.cxx
 * \brief Implementation of the owning P9 factory onto `BoundaryEvolutionProblem`.
 * \author Tommaso Barani
 */
#include "alouette/problems/BoundaryAssembly.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace {

struct FaceCoverage {
  bool set{false};
  BoundaryKind kind{BoundaryKind::Insulated};
};

void recordFace(FaceCoverage& face, const BoundaryCondition& bc,
                const char* face_name) {
  if (face.set) {
    throw std::invalid_argument(
        std::string("boundary_fv: overlapping boundary conditions on the ") +
        face_name + " face; declare each face exactly once");
  }
  if (bc.kind != BoundaryKind::Insulated &&
      bc.kind != BoundaryKind::Dirichlet) {
    throw std::invalid_argument("boundary_fv: unknown BoundaryKind");
  }
  if (bc.kind == BoundaryKind::Dirichlet) {
    if (bc.coefficient &&
        dynamic_cast<const ConstantCoefficient*>(bc.coefficient.get()) ==
            nullptr) {
      throw std::invalid_argument(
          std::string(
              "boundary_fv: nonconstant Dirichlet coefficient on the ") +
          face_name + " face is unsupported; use a literal constant value");
    }
    if (!bc.coefficient && !std::isfinite(bc.value)) {
      throw std::invalid_argument(
          "boundary_fv: Dirichlet boundary value must be finite");
    }
  }
  face.set = true;
  face.kind = bc.kind;
}

void validateBoundaryConditions(const std::vector<BoundaryCondition>& bcs) {
  if (bcs.empty()) {
    throw std::invalid_argument(
        "boundary_fv: explicit boundary conditions covering all four faces are "
        "required");
  }

  FaceCoverage left;
  FaceCoverage right;
  FaceCoverage bottom;
  FaceCoverage top;

  for (const auto& bc : bcs) {
    switch (bc.side) {
      case BoundarySide::XMin:
        recordFace(left, bc, "xmin");
        break;
      case BoundarySide::XMax:
        recordFace(right, bc, "xmax");
        break;
      case BoundarySide::YMin:
        recordFace(bottom, bc, "ymin");
        break;
      case BoundarySide::YMax:
        recordFace(top, bc, "ymax");
        break;
      case BoundarySide::XBoth:
        recordFace(left, bc, "xmin");
        recordFace(right, bc, "xmax");
        break;
      case BoundarySide::YBoth:
        recordFace(bottom, bc, "ymin");
        recordFace(top, bc, "ymax");
        break;
      case BoundarySide::All:
        recordFace(left, bc, "xmin");
        recordFace(right, bc, "xmax");
        recordFace(bottom, bc, "ymin");
        recordFace(top, bc, "ymax");
        break;
    }
  }

  if (!left.set || !right.set || !bottom.set || !top.set) {
    throw std::invalid_argument(
        "boundary_fv: incomplete boundary conditions; all four faces (left, "
        "right, bottom, top) must be specified explicitly");
  }
  if (left.kind != right.kind) {
    throw std::invalid_argument(
        "boundary_fv: mismatched boundary condition kinds on x faces");
  }
  if (bottom.kind != top.kind) {
    throw std::invalid_argument(
        "boundary_fv: mismatched boundary condition kinds on y faces");
  }
}

void validateSolverParams(const Parameters& params) {
  for (const auto& key : params.keys()) {
    if (key == "max_iter") {
      const int max_iter = params.get<int>(key);
      if (max_iter <= 0) {
        throw std::invalid_argument(
            "boundary_fv: solver_params.max_iter must be > 0");
      }
    } else if (key == "rtol") {
      const double rtol = params.getDouble(key);
      if (!std::isfinite(rtol) || rtol < 0.0) {
        throw std::invalid_argument(
            "boundary_fv: solver_params.rtol must be finite and >= 0");
      }
    } else if (key == "atol") {
      const double atol = params.getDouble(key);
      if (!std::isfinite(atol) || !(atol > 0.0)) {
        throw std::invalid_argument(
            "boundary_fv: solver_params.atol must be finite and > 0");
      }
    } else {
      throw std::invalid_argument(
          "boundary_fv: unsupported solver_params key '" + key +
          "' (only PCG keys 'max_iter', 'rtol', and 'atol' are allowed)");
    }
  }
}

}  // namespace

std::unique_ptr<BoundaryEvolutionProblem> assembleBoundaryFv(
    const ResolvedSystem& resolved, core::BoundaryGrid grid,
    const std::vector<BoundaryCondition>& bcs,
    const BoundaryFvAssemblyOptions& options) {
  const BoundaryFvPlan plan = lowerBoundaryFv(resolved);
  if (!plan.execution.canRunOn(options.execution)) {
    throw std::invalid_argument(
        "boundary_fv: " + plan.execution.refusalReason(options.execution));
  }
  validateBoundaryConditions(bcs);
  validateSolverParams(options.solver_params);

  const std::string problem_name =
      options.problem_name.empty() ? plan.system_name : options.problem_name;
  const std::string target_field = options.target_field_override.empty()
                                       ? plan.target_field
                                       : options.target_field_override;
  if (problem_name.empty()) {
    throw std::invalid_argument("boundary_fv: problem_name must not be empty");
  }
  if (target_field.empty()) {
    throw std::invalid_argument("boundary_fv: target_field must not be empty");
  }

  auto prob = std::make_unique<BoundaryEvolutionProblem>(
      problem_name, std::move(grid), target_field, options.execution);
  prob->setRequireHostResidency(options.execution == ExecutionKind::Host);
  prob->setMassScale(plan.mass_scale);

  if (plan.diffusivity_kind == BoundaryFvDiffusivityKind::Constant) {
    prob->setDiffusivity(plan.constant_diffusivity);
  } else {
    prob->setDiffusivityFn(plan.diffusivity_fn);
  }

  if (plan.reaction_coefficient && options.prescribed_source) {
    prob->setReaction(std::make_shared<SumCoefficient>(
        std::vector<std::shared_ptr<const Coefficient>>{
            plan.reaction_coefficient, options.prescribed_source}));
  } else if (plan.reaction_coefficient) {
    prob->setReaction(plan.reaction_coefficient);
  } else if (options.prescribed_source) {
    prob->setReaction(options.prescribed_source);
  }

  for (const auto& bc : bcs) {
    prob->addBoundaryCondition(bc);
  }
  if (!options.solver_params.empty()) {
    prob->setSolverParameters(options.solver_params);
  }
  return prob;
}

std::unique_ptr<BoundaryEvolutionProblem> assembleBoundaryFv(
    const EquationSystem& system, core::BoundaryGrid grid,
    const std::vector<BoundaryCondition>& bcs,
    const BoundaryFvAssemblyOptions& options) {
  return assembleBoundaryFv(resolve(system), std::move(grid), bcs, options);
}

}  // namespace alouette
