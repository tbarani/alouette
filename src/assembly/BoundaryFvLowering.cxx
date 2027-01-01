// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryFvLowering.cxx
 * \brief Implementation of the pure P9 lowering to the 2D mixed-boundary FV
 *        scalar evolution subset.
 * \author Tommaso Barani
 */
#include "alouette/assembly/BoundaryFvLowering.h"

#include "../equations/KernelDescriptors.h"
#include "alouette/core/BuildInfo.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace {

const char* contributionLabel(ContributionKind kind) noexcept {
  switch (kind) {
    case ContributionKind::SelfDiffusion:
      return "self_diffusion";
    case ContributionKind::LocalReaction:
      return "local_reaction";
    case ContributionKind::DissipativeBiharmonic:
      return "dissipative_biharmonic";
    case ContributionKind::ScaledLaplacian:
      return "scaled_laplacian";
    case ContributionKind::BulkDerivative:
      return "bulk_derivative";
    case ContributionKind::ScaledLaplacianBulkDerivative:
      return "scaled_laplacian_bulk_derivative";
    case ContributionKind::ConservativeTransport:
      return "conservative_transport";
    case ContributionKind::GrandPotentialPhase:
      return "grand_potential_phase";
    case ContributionKind::GrandPotentialComposition:
      return "grand_potential_composition";
    case ContributionKind::GrandPotentialVariableComposition:
      return "grand_potential_variable_composition";
  }
  return "unknown";
}

const char* diffusivityKindName(BoundaryFvDiffusivityKind kind) noexcept {
  switch (kind) {
    case BoundaryFvDiffusivityKind::Constant:
      return "constant";
    case BoundaryFvDiffusivityKind::LaggedTargetState:
      return "lagged_target_state";
  }
  return "unknown";
}

bool exprDependsOnTarget(const detail::BoundScalarExprPod& expr,
                         const std::vector<bool>& derived_reads_target) {
  for (int v = 0; v < expr.n_vars; ++v) {
    const int slot = expr.field_idx[v];
    if (slot == 0) {
      return true;
    }
    if (slot >= kMaxEquationFields) {
      const std::size_t d_idx =
          static_cast<std::size_t>(slot - kMaxEquationFields);
      if (d_idx < derived_reads_target.size() && derived_reads_target[d_idx]) {
        return true;
      }
    }
  }
  return false;
}

unsigned exprDerivedMask(const detail::BoundScalarExprPod& expr,
                         const std::vector<unsigned>& derived_masks) {
  unsigned mask = 0u;
  for (int v = 0; v < expr.n_vars; ++v) {
    const int slot = expr.field_idx[v];
    if (slot >= kMaxEquationFields) {
      const std::size_t d_idx =
          static_cast<std::size_t>(slot - kMaxEquationFields);
      if (d_idx < derived_masks.size()) {
        mask |= derived_masks[d_idx];
      }
    }
  }
  return mask;
}

double evalWithDerivedConstants(
    const detail::BoundScalarExprPod& expr,
    const std::array<double, kMaxEquationDerived>& const_derived_vals,
    std::size_t n_derived) {
  const double dummy_u = 0.0;
  detail::ConstFieldPack pack{};
  pack.n_fields = 1;
  pack.n_cells = 1;
  pack.ptrs[0] = &dummy_u;
  for (std::size_t d = 0; d < n_derived; ++d) {
    pack.ptrs[kMaxEquationFields + d] = &const_derived_vals[d];
  }
  return expr.eval(pack, 0);
}

struct LaggedDiffusivityEval {
  double constant_addend{0.0};
  std::array<double, kMaxEquationDerived> init_derived{};
  std::vector<std::pair<int, detail::BoundScalarExprPod>> derived_steps{};
  std::vector<detail::BoundScalarExprPod> diff_exprs{};

  double operator()(double u) const {
    std::array<double, kMaxEquationDerived> derived_storage = init_derived;
    detail::ConstFieldPack pack{};
    pack.n_fields = 1;
    pack.n_cells = 1;
    pack.ptrs[0] = &u;
    for (int d = 0; d < kMaxEquationDerived; ++d) {
      pack.ptrs[kMaxEquationFields + d] = &derived_storage[d];
    }
    for (const auto& step : derived_steps) {
      derived_storage[static_cast<std::size_t>(step.first)] =
          step.second.eval(pack, 0);
    }
    double total = constant_addend;
    for (const auto& expr : diff_exprs) {
      total += expr.eval(pack, 0);
    }
    return total;
  }
};

}  // namespace

std::string BoundaryFvPlan::planSummary() const {
  std::ostringstream oss;
  oss << "boundary_fv(name=" << system_name << ", target=" << target_field
      << ", massScale=" << mass_scale
      << ", diffusivity=" << diffusivityKindName(diffusivity_kind);
  if (diffusivity_kind == BoundaryFvDiffusivityKind::Constant) {
    oss << "(" << constant_diffusivity << ")";
  } else if (constant_diffusivity != 0.0) {
    oss << "(const=" << constant_diffusivity << "+state)";
  }
  if (has_reaction) {
    oss << ", reaction=" << constant_reaction;
  }
  oss << ", execution=host, fingerprint=" << fingerprint << ")";
  return oss.str();
}

std::string BoundaryFvPlan::planJson() const {
  nlohmann::json exec = {
      {"hostSupported", execution.host_supported},
      {"deviceSupported", execution.device_supported},
      {"transferBoundary", execution.transfer_boundary},
      {"deviceRefusalReason", execution.device_refusal_reason},
  };
  nlohmann::json doc = {
      {"formulation", "boundary_fv_plan_v1"},
      {"systemName", system_name},
      {"targetField", target_field},
      {"massScale", mass_scale},
      {"diffusivityKind", diffusivityKindName(diffusivity_kind)},
      {"constantDiffusivity", constant_diffusivity},
      {"hasReaction", has_reaction},
      {"constantReaction", constant_reaction},
      {"execution", std::move(exec)},
      {"fingerprint", fingerprint},
  };
  return doc.dump();
}

std::vector<BoundaryFvCapabilityEntry> boundaryFvCapabilityTable() {
  return {
      {"Scalar target count", "supported",
       "Exactly one evolved scalar field (no frozen inputs)"},
      {"Time coefficient C > 0", "supported",
       "Mapped un-normalized to BoundaryEvolutionProblem::setMassScale(C)"},
      {"Self diffusion +D * lap(u)", "supported",
       "Mapped un-normalized to setDiffusivity(D) with D >= 0 and harmonic "
       "faces"},
      {"Conservative transport +div(D(u) grad u)", "supported",
       "Constant D >= 0 summed into setDiffusivity(D); target-only lagged "
       "D(u^n) >= 0 (including expression derived values of u) mapped to "
       "setDiffusivityFn; reference split must be zero"},
      {"Constant reaction/source +Q", "supported",
       "Constant expressions (and constant derived values) mapped "
       "un-normalized to setReaction(ConstantCoefficient(Q))"},
      {"Prescribed source Coefficient", "supported",
       "Opt-in C++ assembly option added to any constant reaction"},
      {"Explicit boundary conditions", "supported",
       "Declare each face exactly once, with matching kinds per axis: "
       "Insulated or constant Dirichlet. SteadyConductionProblem stays distinct"},
      {"Execution & residency", "host-only",
       "Host-only C++ diffusivity callbacks (setDiffusivityFn) and lowered "
       "lagged target-state expressions run on Host slabs; constant-diffusivity "
       "FV evolution supports resident Device execution when built with "
       "ALOUETTE_WITH_GPU=ON"},
      {"State-dependent reaction r(u)", "refused",
       "Not representable by BoundaryEvolutionProblem::setReaction(Coefficient)"},
      {"Frozen inputs / multi-field coupling", "refused",
       "setDiffusivityFn takes only the scalar target value; extra read names "
       "do not supply a general coupled evaluator"},
      {"Biharmonic / Cahn-Hilliard / Allen-Cahn / GP", "refused",
       "Fourth-order, scaled-Laplacian, bulk-derivative, and grand-potential "
       "operators are outside the 2D FV subset"},
      {"Periodic spectral flags & energy laws", "refused",
       "Nonzero stabilization, gradient_coeff, transport reference, bulkLaws, "
       "non-None energyPolicy, and periodic solver_params keys are refused"},
      {"3D / periodic domain", "refused",
       "BoundaryGrid is strictly 2D non-periodic Cartesian"},
      {"Finite-element / SLOTH FE routing", "out-of-scope",
       "Alouette is not an FE solver; SLOTH must not route FE problems "
       "through this 2D FV backend"},
  };
}

std::string boundaryFvCapabilityTableJson() {
  nlohmann::json arr = nlohmann::json::array();
  for (const auto& entry : boundaryFvCapabilityTable()) {
    arr.push_back({
        {"feature", entry.feature},
        {"status", entry.status},
        {"lowering", entry.lowering},
    });
  }
  return arr.dump();
}

BoundaryFvPlan lowerBoundaryFv(const ResolvedSystem& resolved) {
  if (resolved.nEvolved() != 1 || resolved.equations().size() != 1) {
    throw std::invalid_argument(
        "boundary_fv: requires exactly one evolved scalar target equation "
        "(found " +
        std::to_string(resolved.nEvolved()) + " evolved field(s))");
  }
  if (resolved.nInputs() != 0) {
    throw std::invalid_argument(
        "boundary_fv: frozen input fields are unsupported ("
        "BoundaryEvolutionProblem::setDiffusivityFn takes only the scalar "
        "target value; extra read names do not supply a coupled evaluator)");
  }

  const auto& rf = resolved.field(0);
  if (rf.stabilization != 0.0) {
    throw std::invalid_argument(
        "boundary_fv: target '" + rf.name +
        "' carries non-zero periodic spectral stabilization flag");
  }
  if (rf.gradient_coeff != 0.0) {
    throw std::invalid_argument(
        "boundary_fv: target '" + rf.name +
        "' carries non-zero phase-field gradient coefficient kappa");
  }
  if (!resolved.bulkEnergies().empty() ||
      resolved.energyPolicy() != EnergyPolicy::None) {
    throw std::invalid_argument(
        "boundary_fv: bulk energy laws and non-None energyPolicy are "
        "unsupported in the 2D FV subset");
  }

  const auto& data = detail::resolvedData(resolved);
  if (!data.derived_law_identity.empty()) {
    throw std::invalid_argument(
        "boundary_fv: law-backed derived slots (e.g. grand-potential mu) are "
        "unsupported in the 2D FV subset");
  }
  if (data.derived_exprs.size() > static_cast<std::size_t>(kMaxEquationDerived)) {
    throw std::invalid_argument(
        "boundary_fv: derived slot count exceeds capacity");
  }

  const std::size_t n_derived = data.derived_exprs.size();
  std::vector<bool> derived_reads_target(n_derived, false);
  std::array<double, kMaxEquationDerived> const_derived_vals{};
  for (std::size_t d = 0; d < n_derived; ++d) {
    const auto& expr = data.derived_exprs[d];
    const bool reads_target = exprDependsOnTarget(expr, derived_reads_target);
    derived_reads_target[d] = reads_target;
    if (!reads_target) {
      const double val =
          evalWithDerivedConstants(expr, const_derived_vals, n_derived);
      if (!std::isfinite(val)) {
        throw std::invalid_argument(
            "boundary_fv: constant derived value '" + data.derived_names[d] +
            "' evaluated to a non-finite number");
      }
      const_derived_vals[d] = val;
    }
  }

  const auto& eq = resolved.equations().front();
  const double mass_scale = eq.time_coefficient;
  if (!std::isfinite(mass_scale) || !(mass_scale > 0.0)) {
    throw std::invalid_argument(
        "boundary_fv: target '" + eq.target +
        "' requires a finite strictly positive timeCoefficient C");
  }

  double d_const = 0.0;
  double q_const = 0.0;
  bool has_reaction = false;
  bool has_state_diff = false;
  unsigned needed_derived_mask = 0u;
  std::vector<detail::BoundScalarExprPod> state_diff_exprs;
  std::size_t transport_idx = 0;

  for (std::size_t rhs_j = 0; rhs_j < eq.rhs.size(); ++rhs_j) {
    const auto& rc = eq.rhs[rhs_j];
    const std::string ctx = "boundary_fv: target '" + eq.target +
                            "' contribution[" + std::to_string(rhs_j) + "] (" +
                            contributionLabel(rc.kind) + ")";
    switch (rc.kind) {
      case ContributionKind::SelfDiffusion: {
        if (rc.sign != 1.0) {
          throw std::invalid_argument(
              ctx + ": negative self-diffusion violates the SPD contract");
        }
        if (!std::isfinite(rc.coefficient) || rc.coefficient < 0.0) {
          throw std::invalid_argument(
              ctx + ": diffusivity must be finite and non-negative");
        }
        d_const += rc.coefficient;
        break;
      }
      case ContributionKind::ConservativeTransport: {
        if (rc.transport_input != eq.target) {
          throw std::invalid_argument(
              ctx + ": transport input '" + rc.transport_input +
              "' does not match target '" + eq.target + "'");
        }
        if (rc.sign != 1.0) {
          throw std::invalid_argument(
              ctx + ": negative transport sign violates the SPD contract");
        }
        if (rc.reference != 0.0) {
          throw std::invalid_argument(
              ctx + ": periodic spectral reference split must be zero");
        }
        if (transport_idx >= data.transport_terms.size()) {
          throw std::invalid_argument(
              ctx + ": internal error: missing lowered transport term");
        }
        const auto& tpod = data.transport_terms[transport_idx++];
        if (tpod.target_slot != 0 ||
            tpod.eval_kind != detail::TransportEvalKind::ScalarCoefficient) {
          throw std::invalid_argument(
              ctx + ": unsupported transport evaluation kind for 2D FV");
        }
        if (!exprDependsOnTarget(tpod.coefficient, derived_reads_target)) {
          const double d_val = evalWithDerivedConstants(
              tpod.coefficient, const_derived_vals, n_derived);
          if (!std::isfinite(d_val) || d_val < 0.0) {
            throw std::invalid_argument(
                ctx + ": constant transport diffusivity must be finite and "
                      "non-negative");
          }
          d_const += d_val;
        } else {
          has_state_diff = true;
          needed_derived_mask |=
              exprDerivedMask(tpod.coefficient, data.derived_masks);
          state_diff_exprs.push_back(tpod.coefficient);
        }
        break;
      }
      case ContributionKind::LocalReaction: {
        const int group_offset = data.slot_group_offset[0];
        const detail::LocalReactionPod* matched = nullptr;
        for (std::size_t g = 0; g < eq.density_groups.size(); ++g) {
          const auto& ginfo = eq.density_groups[g];
          for (std::size_t k = 0; k < ginfo.rhs_indices.size(); ++k) {
            if (ginfo.rhs_indices[k] == static_cast<int>(rhs_j)) {
              const auto& group_pod = data.reaction_groups[static_cast<std::size_t>(
                  group_offset + static_cast<int>(g))];
              matched = &group_pod.terms[k];
              break;
            }
          }
          if (matched != nullptr) {
            break;
          }
        }
        if (matched == nullptr ||
            matched->eval_kind != detail::LocalTermEvalKind::ScalarExpr) {
          throw std::invalid_argument(
              ctx + ": unsupported local reaction evaluation kind for 2D FV");
        }
        if (exprDependsOnTarget(matched->expr, derived_reads_target)) {
          throw std::invalid_argument(
              ctx + ": state-dependent local reaction is unsupported "
                    "(BoundaryEvolutionProblem::setReaction accepts a "
                    "Coefficient only)");
        }
        // Use the original un-normalized value (rc.sign * expr), NOT
        // matched->scale which was divided by time_coefficient C.
        const double q_raw = evalWithDerivedConstants(
            matched->expr, const_derived_vals, n_derived);
        const double q_orig = rc.sign * q_raw;
        if (!std::isfinite(q_orig)) {
          throw std::invalid_argument(
              ctx + ": reaction/source evaluated to a non-finite number");
        }
        q_const += q_orig;
        has_reaction = true;
        break;
      }
      case ContributionKind::DissipativeBiharmonic:
      case ContributionKind::ScaledLaplacian:
      case ContributionKind::BulkDerivative:
      case ContributionKind::ScaledLaplacianBulkDerivative:
      case ContributionKind::GrandPotentialPhase:
      case ContributionKind::GrandPotentialComposition:
      case ContributionKind::GrandPotentialVariableComposition:
        throw std::invalid_argument(
            ctx + ": operator is unsupported by the 2D mixed-boundary FV "
                  "backend");
    }
  }

  if (!std::isfinite(d_const) || d_const < 0.0) {
    throw std::invalid_argument(
        "boundary_fv: target '" + eq.target +
        "' combined constant diffusivity must be finite and non-negative");
  }
  if (!std::isfinite(q_const)) {
    throw std::invalid_argument(
        "boundary_fv: target '" + eq.target +
        "' combined constant reaction must be finite");
  }

  BoundaryFvPlan plan;
  plan.system_name = resolved.name();
  plan.target_field = eq.target;
  plan.mass_scale = mass_scale;
  plan.constant_diffusivity = (d_const == 0.0) ? 0.0 : d_const;
  plan.has_reaction = has_reaction;
  plan.constant_reaction = has_reaction ? ((q_const == 0.0) ? 0.0 : q_const) : 0.0;
  plan.physics_definition = resolved.physicsDefinition();
  plan.fingerprint = resolved.fingerprint();

  if (has_state_diff) {
    plan.diffusivity_kind = BoundaryFvDiffusivityKind::LaggedTargetState;
    plan.execution.device_supported = false;
    plan.execution.transfer_boundary =
        "Host-only: lagged target-state diffusivity lowering runs on Host "
        "slabs (use direct setDiffusivityExpr for resident Device evaluation)";
    plan.execution.device_refusal_reason =
        "2D mixed-boundary FV lagged target-state diffusivity lowering is "
        "Host-only (use direct setDiffusivityExpr for resident Device "
        "evaluation)";
    LaggedDiffusivityEval evaluator;
    evaluator.constant_addend = plan.constant_diffusivity;
    evaluator.init_derived = const_derived_vals;
    for (std::size_t d = 0; d < n_derived; ++d) {
      if (derived_reads_target[d] &&
          ((needed_derived_mask & (1u << d)) != 0u)) {
        evaluator.derived_steps.emplace_back(static_cast<int>(d),
                                             data.derived_exprs[d]);
      }
    }
    evaluator.diff_exprs = std::move(state_diff_exprs);
    plan.diffusivity_fn = std::move(evaluator);
  } else {
    plan.diffusivity_kind = BoundaryFvDiffusivityKind::Constant;
    if (deviceExecutionCompiled()) {
      plan.execution.device_supported = true;
      plan.execution.transfer_boundary =
          "Resident Host or Device 2D FV evolution (no silent cross-space "
          "staging)";
      plan.execution.device_refusal_reason.clear();
    } else {
      plan.execution.device_supported = false;
      plan.execution.transfer_boundary =
          "Host-only build (ALOUETTE_WITH_GPU=OFF): Device execution is "
          "refused without silent staging";
      plan.execution.device_refusal_reason =
          "2D mixed-boundary FV Device execution requires ALOUETTE_WITH_GPU=ON";
    }
  }

  if (has_reaction) {
    plan.reaction_coefficient =
        std::make_shared<ConstantCoefficient>(plan.constant_reaction);
  }

  return plan;
}

BoundaryFvPlan lowerBoundaryFv(const EquationSystem& system) {
  return lowerBoundaryFv(resolve(system));
}

}  // namespace alouette
