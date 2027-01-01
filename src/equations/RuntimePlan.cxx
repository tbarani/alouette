// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file RuntimePlan.cxx
 * \brief Execution-plan JSON serializer for resolved equation systems.
 * \author Tommaso Barani
 */

#include "alouette/equations/Runtime.h"

#include "equations/EquationNaming.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <string>
#include <utility>

namespace alouette {
namespace {

using nlohmann::json;

const char* multiplierName(MultiplierKind kind) noexcept {
  return kind == MultiplierKind::ScaledLaplacian ? "scaled_laplacian"
                                                 : "identity";
}

}  // namespace

std::string equationPlanJson(const ResolvedSystem& resolved) {
  json doc;
  doc["formulation"] = "equation_plan_v1";
  doc["name"] = resolved.name();
  doc["fingerprint"] = resolved.fingerprint();
  doc["energyPolicy"] = detail::energyPolicyName(resolved.energyPolicy());
  doc["partitions"] = {{"fields", resolved.nFields()},
                       {"nonconserved", resolved.nNonconserved()},
                       {"conserved", resolved.nConserved()},
                       {"evolved", resolved.nEvolved()},
                       {"inputs", resolved.nInputs()}};

  json fields = json::array();
  for (const auto& field : resolved.fields()) {
    fields.push_back({{"slot", field.slot},
                      {"name", field.name},
                      {"layout", detail::layoutName(field.layout)},
                      {"role", detail::roleName(field.role)},
                      {"stabilization", detail::cleanZero(field.stabilization)},
                      {"gradientCoeff", detail::cleanZero(field.gradient_coeff)},
                      {"needsGradient", field.needs_gradient},
                      {"needsLaplacian", field.needs_laplacian},
                      {"hasFlux", field.has_flux}});
  }
  doc["fields"] = std::move(fields);
  doc["parameters"] = resolved.parameters();
  doc["readFields"] = resolved.readFields();
  doc["writeFields"] = resolved.writeFields();

  json laws = json::array();
  for (const auto& law : resolved.bulkEnergies()) {
    json entry = {{"id", law.id},
                  {"kind", detail::bulkEnergyKindName(law.kind)},
                  {"version", law.version},
                  {"fields", law.fields},
                  {"fieldSlots", law.field_slots},
                  {"scale", detail::cleanZero(law.scale)},
                  {"interaction", detail::cleanZero(law.interaction)}};
    if (law.kind == BulkEnergyKind::GrandPotentialParabolic) {
      entry["muEq"] = detail::cleanZero(law.gp_mu_eq);
      entry["interpolation"] =
          detail::grandPotentialInterpolationName(law.gp_interpolation);
      json phases = json::array();
      for (const auto& phase : law.gp_phases) {
        phases.push_back({{"chi", detail::cleanZero(phase.chi)},
                          {"cEq", detail::cleanZero(phase.c_eq)},
                          {"offset", detail::cleanZero(phase.offset)}});
      }
      entry["phases"] = std::move(phases);
    }
    laws.push_back(std::move(entry));
  }
  doc["bulkEnergies"] = std::move(laws);

  json equations = json::array();
  for (const auto& equation : resolved.equations()) {
    json entry = {
        {"target", equation.target},
        {"targetSlot", equation.target_slot},
        {"timeCoefficient", detail::cleanZero(equation.time_coefficient)},
        {"balance", detail::balanceName(equation.balance)},
        {"linearCoeffK2", detail::cleanZero(equation.linear_coeff_k2)},
        {"linearCoeffK4", detail::cleanZero(equation.linear_coeff_k4)}};
    json groups = json::array();
    for (const auto& group : equation.density_groups) {
      groups.push_back({{"targetSlot", group.target_slot},
                        {"multiplier", multiplierName(group.multiplier_kind)},
                        {"constFactor", detail::cleanZero(group.const_factor)},
                        {"k2Factor", detail::cleanZero(group.k2_factor)},
                        {"rhsIndices", group.rhs_indices}});
    }
    entry["densityGroups"] = std::move(groups);
    json rhs = json::array();
    for (std::size_t i = 0; i < equation.rhs.size(); ++i) {
      const ResolvedContribution& term = equation.rhs[i];
      json contribution = {
          {"index", static_cast<int>(i)},
          {"kind", detail::contributionKindName(term.kind)},
          {"sign", detail::cleanZero(term.sign)},
          {"coefficient", detail::cleanZero(term.coefficient)},
          {"normalizedCoefficient",
           detail::cleanZero(term.normalized_coefficient)}};
      if (!term.expr.empty()) {
        contribution["expr"] = term.expr;
      }
      if (!term.bulk_law_id.empty()) {
        contribution["bulkLawId"] = term.bulk_law_id;
        contribution["bulkLawVersion"] = term.bulk_law_version;
      }
      if (!term.var_field.empty()) {
        contribution["varField"] = term.var_field;
      }
      if (!term.transport_input.empty()) {
        contribution["transportInput"] = term.transport_input;
      }
      if (term.kind == ContributionKind::ConservativeTransport ||
          term.kind == ContributionKind::GrandPotentialComposition ||
          term.kind == ContributionKind::GrandPotentialVariableComposition) {
        contribution["reference"] = detail::cleanZero(term.reference);
        contribution["normalizedReference"] =
            detail::cleanZero(term.normalized_reference);
      }
      if (term.kind == ContributionKind::GrandPotentialVariableComposition) {
        contribution["alphaMobility"] = detail::cleanZero(term.alpha_mobility);
      }
      if (!term.field_deps.empty()) {
        contribution["fieldDeps"] = term.field_deps;
      }
      if (!term.derived_deps.empty()) {
        contribution["derivedDeps"] = term.derived_deps;
      }
      if (!term.param_deps.empty()) {
        contribution["paramValues"] = term.param_deps;
      }
      rhs.push_back(std::move(contribution));
    }
    entry["rhs"] = std::move(rhs);
    equations.push_back(std::move(entry));
  }
  doc["equations"] = std::move(equations);

  const ExecutionCapabilityReport& caps = resolved.executionCapabilities();
  doc["execution"] = {{"hostSupported", caps.host_supported},
                      {"devicePortable", caps.device_portable},
                      {"deviceCompiled", caps.device_compiled},
                      {"deviceRefusalReason", caps.device_refusal_reason}};
  return doc.dump();
}

}  // namespace alouette
