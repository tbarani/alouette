// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file EquationSystem.cxx
 * \brief Implementation of equation descriptors, resolver, canonical identity,
 *        collective agreement, and portable reaction-group dispatch.
 * \author Tommaso Barani
 */

#include "alouette/equations/EquationSystem.h"

#include "KernelDescriptors.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"
#include "alouette/models/PhysicsIdentity.h"

#include <mpi.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace {

constexpr double kZero = 0.0;
constexpr double kOne = 1.0;

/**
 * \brief Convert a field layout enum to its canonical string label.
 * \param layout Field layout value.
 * \return `"nonconserved"` or `"conserved"`.
 */
const char* layoutName(FieldLayout layout) noexcept {
  return layout == FieldLayout::Conserved ? "conserved" : "nonconserved";
}

/**
 * \brief Convert a field role enum to its canonical string label.
 * \param role Field role value.
 * \return `"evolved"` or `"input"`.
 */
const char* roleName(FieldRole role) noexcept {
  return role == FieldRole::Input ? "input" : "evolved";
}

/**
 * \brief Convert a balance class enum to its canonical string label.
 * \param balance Balance class value.
 * \return Lower-case canonical label.
 */
const char* balanceName(BalanceClass balance) noexcept {
  switch (balance) {
    case BalanceClass::Auto:
      return "auto";
    case BalanceClass::Closed:
      return "closed";
    case BalanceClass::Driven:
      return "driven";
    case BalanceClass::Unspecified:
      return "unspecified";
  }
  return "unspecified";
}

/**
 * \brief Convert an energy policy enum to its canonical string label.
 * \param policy Energy policy value.
 * \return Lower-case canonical label.
 */
const char* energyPolicyName(EnergyPolicy policy) noexcept {
  switch (policy) {
    case EnergyPolicy::None:
      return "none";
    case EnergyPolicy::Diagnostic:
      return "diagnostic";
    case EnergyPolicy::Dissipation:
      return "dissipation";
  }
  return "none";
}

/**
 * \brief Convert a bulk-energy kind enum to its canonical string label.
 * \param kind Bulk energy law family.
 * \return Lower-case canonical label.
 */
const char* bulkEnergyKindName(BulkEnergyKind kind) noexcept {
  switch (kind) {
    case BulkEnergyKind::DoubleWellZeroOne:
      return "double_well_zero_one";
    case BulkEnergyKind::DoubleWellSymmetric:
      return "double_well_symmetric";
    case BulkEnergyKind::MultiPhaseBarrier:
      return "multi_phase_barrier";
    case BulkEnergyKind::GrandPotentialParabolic:
      return "grand_potential_parabolic";
  }
  return "unknown";
}

/**
 * \brief Convert a bulk-energy kind enum to its versioned identity string.
 * \param kind Bulk energy law family.
 * \return Versioned law identifier string.
 */
const char* bulkEnergyVersionName(BulkEnergyKind kind) noexcept {
  switch (kind) {
    case BulkEnergyKind::DoubleWellZeroOne:
      return "double_well_zero_one_v1";
    case BulkEnergyKind::DoubleWellSymmetric:
      return "double_well_symmetric_v1";
    case BulkEnergyKind::MultiPhaseBarrier:
      return "multi_phase_barrier_v1";
    case BulkEnergyKind::GrandPotentialParabolic:
      return "grand_potential_parabolic_v1";
  }
  return "unknown_v1";
}

/**
 * \brief Convert a contribution kind enum to its canonical string label.
 * \param kind Contribution kind value.
 * \return Lower-case canonical label.
 */
const char* contributionKindName(ContributionKind kind) noexcept {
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

const char* grandPotentialInterpolationName(
    GrandPotentialInterpolation interpolation) noexcept {
  switch (interpolation) {
    case GrandPotentialInterpolation::Cubic:
      return "cubic";
    case GrandPotentialInterpolation::Quintic:
      return "quintic";
    case GrandPotentialInterpolation::MultiPhaseSwitch:
      return "multi_phase_switch";
  }
  return "unknown";
}

const char* derivedLawKindName(DerivedLawKind kind) noexcept {
  switch (kind) {
    case DerivedLawKind::GrandPotentialChemicalPotential:
      return "grand_potential_chemical_potential";
    case DerivedLawKind::GrandPotentialSwitchDenominator:
      return "grand_potential_switch_denominator";
    case DerivedLawKind::GrandPotentialWeightedOmega:
      return "grand_potential_weighted_omega";
  }
  return "unknown";
}

/**
 * \brief Canonicalize signed zero to positive zero.
 * \param v Input floating-point value.
 * \return `+0.0` when `v == 0.0`, otherwise `v`.
 */
double cleanZero(double v) noexcept { return (v == kZero) ? kZero : v; }

/**
 * \brief Check whether `name` is a built-in `ScalarExpr` function identifier.
 * \param ident Candidate identifier.
 * \return True when reserved by `ScalarExpr`.
 */
bool isBuiltinFunction(const std::string& ident) {
  static const std::set<std::string> kBuiltins = {
      "sin", "cos",   "tanh", "exp", "log", "sqrt", "abs", "min",
      "max", "hypot", "clamp", "h3", "h5",  "g",    "mix"};
  return kBuiltins.find(ident) != kBuiltins.end();
}

/**
 * \brief Validate that `name` is a well-formed, non-reserved identifier.
 * \param name Identifier to check.
 * \param path Structured error path reported in the exception message.
 * \throws std::invalid_argument If empty, malformed, or reserved.
 */
void requireValidIdentifier(const std::string& name, const std::string& path) {
  if (name.empty()) {
    throw std::invalid_argument(path + ": identifier must not be empty");
  }
  const unsigned char first = static_cast<unsigned char>(name[0]);
  if (!(std::isalpha(first) || name[0] == '_')) {
    throw std::invalid_argument(path + ": invalid identifier '" + name + "'");
  }
  for (std::size_t i = 1; i < name.size(); ++i) {
    const unsigned char ch = static_cast<unsigned char>(name[i]);
    if (!(std::isalnum(ch) || name[i] == '_')) {
      throw std::invalid_argument(path + ": invalid identifier '" + name + "'");
    }
  }
  if (isBuiltinFunction(name)) {
    throw std::invalid_argument(path + ": identifier '" + name +
                                "' collides with a ScalarExpr built-in");
  }
}

/**
 * \brief Resolve a `ScalarRef` against the validated system parameter map.
 * \param ref    Literal or named parameter reference.
 * \param params Validated parameter map.
 * \param fields Declared field/input names (to give a clear refusal for field-dependent coefficients).
 * \param path   Structured error path for diagnostics.
 * \return Resolved finite double value.
 * \throws std::invalid_argument If parameter is missing, names a field, or value is non-finite.
 */
double resolveScalarRef(const ScalarRef& ref,
                        const std::map<std::string, double>& params,
                        const std::set<std::string>& fields,
                        const std::string& path) {
  if (!ref.isParameter()) {
    const double v = ref.literalValue();
    if (!std::isfinite(v)) {
      throw std::invalid_argument(path + ": value must be finite");
    }
    return cleanZero(v);
  }
  if (fields.find(ref.parameterName()) != fields.end()) {
    throw std::invalid_argument(
        path + ": field-dependent/variable coefficient '" +
        ref.parameterName() +
        "' is unsupported on constant-coefficient operator");
  }
  const auto it = params.find(ref.parameterName());
  if (it == params.end()) {
    throw std::invalid_argument(path + ": unknown parameter '" +
                                ref.parameterName() + "'");
  }
  if (!std::isfinite(it->second)) {
    throw std::invalid_argument(path + ": parameter '" + ref.parameterName() +
                                "' is not finite");
  }
  return cleanZero(it->second);
}

/**
 * \brief Extract distinct non-builtin identifiers from a scalar formula in order.
 * \param expr Formula text.
 * \return Ordered vector of unique identifier names.
 */
std::vector<std::string> extractIdentifiers(const std::string& expr) {
  std::vector<std::string> ids;
  std::set<std::string> seen;
  const std::size_t n = expr.size();
  std::size_t i = 0;
  while (i < n) {
    const unsigned char ch = static_cast<unsigned char>(expr[i]);
    if (std::isdigit(ch) ||
        (expr[i] == '.' && i + 1 < n &&
         std::isdigit(static_cast<unsigned char>(expr[i + 1])))) {
      while (i < n &&
             (std::isdigit(static_cast<unsigned char>(expr[i])) ||
              expr[i] == '.')) {
        ++i;
      }
      if (i < n && (expr[i] == 'e' || expr[i] == 'E')) {
        ++i;
        if (i < n && (expr[i] == '+' || expr[i] == '-')) {
          ++i;
        }
        while (i < n && std::isdigit(static_cast<unsigned char>(expr[i]))) {
          ++i;
        }
      }
      continue;
    }
    if (std::isalpha(ch) || expr[i] == '_') {
      const std::size_t start = i;
      ++i;
      while (i < n && (std::isalnum(static_cast<unsigned char>(expr[i])) ||
                       expr[i] == '_')) {
        ++i;
      }
      const std::string ident = expr.substr(start, i - start);
      if (!isBuiltinFunction(ident) && seen.insert(ident).second) {
        ids.push_back(ident);
      }
      continue;
    }
    ++i;
  }
  return ids;
}

/**
 * \brief Serialize a resolved system into canonical `equation_system_v1` JSON.
 * \param data Lowered resolved system data (origin and internal slot indices excluded).
 * \return Sorted compact canonical JSON string.
 */
std::string buildPhysicsDefinition(const detail::ResolvedSystemData& data) {
  nlohmann::json fields_json = nlohmann::json::array();
  for (const auto& f : data.fields) {
    fields_json.push_back({
        {"name", f.name},
        {"layout", layoutName(f.layout)},
        {"role", roleName(f.role)},
        {"stabilization", cleanZero(f.stabilization)},
        {"gradientCoeff", cleanZero(f.gradient_coeff)},
    });
  }

  nlohmann::json equations_json = nlohmann::json::array();
  for (const auto& eq : data.equations) {
    nlohmann::json rhs_json = nlohmann::json::array();
    for (const auto& term : eq.rhs) {
      nlohmann::json t{
          {"kind", contributionKindName(term.kind)},
          {"sign", cleanZero(term.sign)},
          {"normalizedCoefficient", cleanZero(term.normalized_coefficient)},
      };
      if (term.kind == ContributionKind::SelfDiffusion ||
          term.kind == ContributionKind::DissipativeBiharmonic) {
        t["coefficient"] = cleanZero(term.coefficient);
      } else if (term.kind == ContributionKind::BulkDerivative ||
                 term.kind ==
                     ContributionKind::ScaledLaplacianBulkDerivative) {
        t["coefficient"] = cleanZero(term.coefficient);
        t["bulkLawId"] = term.bulk_law_id;
        t["bulkLawVersion"] = term.bulk_law_version;
        t["varField"] = term.var_field;
        t["fieldDeps"] = term.field_deps;
      } else if (term.kind == ContributionKind::GrandPotentialPhase ||
                 term.kind == ContributionKind::GrandPotentialComposition ||
                 term.kind == ContributionKind::GrandPotentialVariableComposition) {
        t["coefficient"] = cleanZero(term.coefficient);
        t["bulkLawId"] = term.bulk_law_id;
        t["bulkLawVersion"] = term.bulk_law_version;
        t["fieldDeps"] = term.field_deps;
        t["derivedDeps"] = term.derived_deps;
        if (term.kind == ContributionKind::GrandPotentialComposition ||
            term.kind == ContributionKind::GrandPotentialVariableComposition) {
          t["reference"] = cleanZero(term.reference);
          t["normalizedReference"] = cleanZero(term.normalized_reference);
        }
        if (term.kind == ContributionKind::GrandPotentialVariableComposition) {
          t["alphaMobility"] = cleanZero(term.alpha_mobility);
          t["betaMobility"] = cleanZero(term.coefficient);
        }
        nlohmann::json pvals = nlohmann::json::object();
        for (const auto& [pname, pval] : term.param_deps) {
          pvals[pname] = cleanZero(pval);
        }
        t["paramValues"] = std::move(pvals);
      } else {
        if (term.kind == ContributionKind::ScaledLaplacian) {
          t["coefficient"] = cleanZero(term.coefficient);
        }
        if (term.kind == ContributionKind::ConservativeTransport) {
          t["input"] = term.transport_input;
          t["reference"] = term.coefficient;
          t["normalizedReference"] = term.normalized_reference;
        }
        t["expr"] = term.expr;
        t["fieldDeps"] = term.field_deps;
        if (!term.derived_deps.empty()) {
          t["derivedDeps"] = term.derived_deps;
        }
        nlohmann::json pvals = nlohmann::json::object();
        for (const auto& [pname, pval] : term.param_deps) {
          pvals[pname] = cleanZero(pval);
        }
        t["paramValues"] = std::move(pvals);
      }
      rhs_json.push_back(std::move(t));
    }
    equations_json.push_back({
        {"target", eq.target},
        {"timeCoefficient", cleanZero(eq.time_coefficient)},
        {"balance", balanceName(eq.balance)},
        {"linearCoeffK2", cleanZero(eq.linear_coeff_k2)},
        {"linearCoeffK4", cleanZero(eq.linear_coeff_k4)},
        {"rhs", std::move(rhs_json)},
    });
  }

  nlohmann::json doc{
      {"formulation", "equation_system_v1"},
      {"version", 1},
      {"name", data.name},
      {"energyPolicy", energyPolicyName(data.energy_policy)},
      {"fields", std::move(fields_json)},
      {"equations", std::move(equations_json)},
  };
  if (!data.resolved_bulk_energies.empty()) {
    nlohmann::json bulk_json = nlohmann::json::array();
    for (const auto& law : data.resolved_bulk_energies) {
      nlohmann::json law_json{
          {"id", law.id},
          {"kind", bulkEnergyKindName(law.kind)},
          {"version", law.version},
          {"fields", law.fields},
          {"scale", cleanZero(law.scale)},
          {"interaction", cleanZero(law.interaction)},
      };
      if (law.kind == BulkEnergyKind::GrandPotentialParabolic) {
        law_json["muEq"] = cleanZero(law.gp_mu_eq);
        law_json["interpolation"] =
            grandPotentialInterpolationName(law.gp_interpolation);
        auto phases = nlohmann::json::array();
        for (const auto& phase : law.gp_phases) {
          phases.push_back({{"chi", cleanZero(phase.chi)},
                            {"cEq", cleanZero(phase.c_eq)},
                            {"offset", cleanZero(phase.offset)}});
        }
        law_json["phases"] = std::move(phases);
      }
      bulk_json.push_back(std::move(law_json));
    }
    doc["bulkEnergies"] = std::move(bulk_json);
  }
  if (!data.derived_identity.empty()) {
    auto defs = nlohmann::json::object();
    for (const auto& [name, definition] : data.derived_identity) {
      defs[name] = {{"expr", definition.first}, {"paramValues", definition.second}};
    }
    doc["derived"] = std::move(defs);
    doc["derivedEvaluation"] = "filtered_stage_inputs_full_state_output_v1";
  }
  if (!data.derived_law_identity.empty()) {
    auto defs = nlohmann::json::object();
    for (const auto& [name, definition] : data.derived_law_identity) {
      defs[name] = {{"kind", definition.kind},
                    {"bulkLawId", definition.bulk_law_id},
                    {"bulkLawVersion", definition.bulk_law_version}};
      if (!definition.dependencies.empty()) {
        defs[name]["dependencies"] = definition.dependencies;
      }
    }
    doc["derivedLaws"] = std::move(defs);
    doc["derivedEvaluation"] = "filtered_stage_inputs_full_state_output_v1";
  }
  if (!data.transport_terms.empty()) {
    doc["transportEvaluation"] = "filtered_gradient_filtered_flux_filtered_reference_v1";
  }
  return canonicalPhysicsDefinition(doc.dump());
}

/**
 * \brief Check that a resolved snapshot handle is non-null.
 * \param data Shared pointer owned by `ResolvedSystem`.
 * \return Reference to the underlying immutable data.
 * \throws std::logic_error If `data` is null.
 */
const detail::ResolvedSystemData& requireData(
    const std::shared_ptr<const detail::ResolvedSystemData>& data) {
  if (!data) {
    throw std::logic_error("ResolvedSystem: uninitialized handle");
  }
  return *data;
}

}  // namespace

// ---- ScalarRef -------------------------------------------------------------

ScalarRef::ScalarRef(double value) : is_parameter_(false), value_(value) {}

ScalarRef ScalarRef::parameter(std::string param_name) {
  ScalarRef ref;
  ref.is_parameter_ = true;
  ref.param_name_ = std::move(param_name);
  return ref;
}

// ---- BulkEnergyLaw ---------------------------------------------------------

const char* BulkEnergyLaw::version() const noexcept {
  return bulkEnergyVersionName(kind_);
}

BulkEnergyLaw doubleWellZeroOne(std::string id, std::string field,
                                ScalarRef barrier_height) {
  BulkEnergyLaw law;
  law.id_ = std::move(id);
  law.kind_ = BulkEnergyKind::DoubleWellZeroOne;
  law.fields_.push_back(std::move(field));
  law.scale_ = std::move(barrier_height);
  law.interaction_ = ScalarRef(kZero);
  return law;
}

BulkEnergyLaw doubleWellSymmetric(std::string id, std::string field,
                                  ScalarRef scale) {
  BulkEnergyLaw law;
  law.id_ = std::move(id);
  law.kind_ = BulkEnergyKind::DoubleWellSymmetric;
  law.fields_.push_back(std::move(field));
  law.scale_ = std::move(scale);
  law.interaction_ = ScalarRef(kZero);
  return law;
}

BulkEnergyLaw multiPhaseBarrier(std::string id, std::vector<std::string> fields,
                                ScalarRef scale, ScalarRef gamma) {
  BulkEnergyLaw law;
  law.id_ = std::move(id);
  law.kind_ = BulkEnergyKind::MultiPhaseBarrier;
  law.fields_ = std::move(fields);
  law.scale_ = std::move(scale);
  law.interaction_ = std::move(gamma);
  return law;
}

BulkEnergyLaw grandPotentialParabolic(
    std::string id, std::string phi_field, std::string comp_field,
    std::vector<GrandPotentialPhase> phases,
    GrandPotentialInterpolation interpolation, double mu_eq,
    ScalarRef barrier_height) {
  BulkEnergyLaw law;
  law.id_ = std::move(id);
  law.kind_ = BulkEnergyKind::GrandPotentialParabolic;
  law.fields_ = {std::move(phi_field), std::move(comp_field)};
  law.gp_phases_ = std::move(phases);
  law.gp_interpolation_ = interpolation;
  law.gp_mu_eq_ = mu_eq;
  law.scale_ = std::move(barrier_height);
  law.interaction_ = ScalarRef(kZero);
  return law;
}

BulkEnergyLaw grandPotentialParabolic(
    std::string id, std::vector<std::string> phi_fields, std::string comp_field,
    std::vector<GrandPotentialPhase> phases,
    GrandPotentialInterpolation interpolation, double mu_eq,
    ScalarRef barrier_height) {
  BulkEnergyLaw law;
  law.id_ = std::move(id);
  law.kind_ = BulkEnergyKind::GrandPotentialParabolic;
  law.fields_ = std::move(phi_fields);
  law.fields_.push_back(std::move(comp_field));
  law.gp_phases_ = std::move(phases);
  law.gp_interpolation_ = interpolation;
  law.gp_mu_eq_ = mu_eq;
  law.scale_ = std::move(barrier_height);
  law.interaction_ = ScalarRef(kZero);
  return law;
}

// ---- Contribution ----------------------------------------------------------

Contribution Contribution::withOrigin(std::string origin) const {
  Contribution copy = *this;
  copy.origin_ = std::move(origin);
  return copy;
}

Contribution selfDiffusion(ScalarRef diffusivity) {
  Contribution c;
  c.kind_ = ContributionKind::SelfDiffusion;
  c.sign_ = kOne;
  c.diffusivity_ = std::move(diffusivity);
  return c;
}

Contribution selfDiffusion(ScalarRef mobility, ScalarRef kappa) {
  Contribution c;
  c.kind_ = ContributionKind::SelfDiffusion;
  c.sign_ = kOne;
  c.diffusivity_ = std::move(mobility);
  c.factor_ = std::move(kappa);
  c.has_factor_ = true;
  return c;
}

Contribution reaction(std::string expr, std::vector<std::string> deps) {
  Contribution c;
  c.kind_ = ContributionKind::LocalReaction;
  c.sign_ = kOne;
  c.expr_ = std::move(expr);
  c.deps_ = std::move(deps);
  return c;
}

Contribution transport(std::string input, std::string coefficient_expr, double reference) {
  Contribution c;
  c.kind_ = ContributionKind::ConservativeTransport;
  c.var_field_ = std::move(input);
  c.expr_ = std::move(coefficient_expr);
  c.diffusivity_ = ScalarRef(reference);
  return c;
}

Contribution biharmonic(ScalarRef coeff) {
  Contribution c;
  c.kind_ = ContributionKind::DissipativeBiharmonic;
  c.sign_ = kOne;
  c.diffusivity_ = std::move(coeff);
  return c;
}

Contribution biharmonic(ScalarRef mobility, ScalarRef kappa) {
  Contribution c;
  c.kind_ = ContributionKind::DissipativeBiharmonic;
  c.sign_ = kOne;
  c.diffusivity_ = std::move(mobility);
  c.factor_ = std::move(kappa);
  c.has_factor_ = true;
  return c;
}

Contribution scaledLaplacian(ScalarRef scale, std::string expr,
                             std::vector<std::string> deps) {
  Contribution c;
  c.kind_ = ContributionKind::ScaledLaplacian;
  c.sign_ = kOne;
  c.diffusivity_ = std::move(scale);
  c.expr_ = std::move(expr);
  c.deps_ = std::move(deps);
  return c;
}

Contribution bulkDerivative(ScalarRef scale, std::string bulk_law_id,
                            std::string var_field) {
  Contribution c;
  c.kind_ = ContributionKind::BulkDerivative;
  c.sign_ = kOne;
  c.diffusivity_ = std::move(scale);
  c.bulk_law_id_ = std::move(bulk_law_id);
  c.var_field_ = std::move(var_field);
  return c;
}

Contribution scaledLaplacianBulkDerivative(ScalarRef scale,
                                           std::string bulk_law_id,
                                           std::string var_field) {
  Contribution c;
  c.kind_ = ContributionKind::ScaledLaplacianBulkDerivative;
  c.sign_ = kOne;
  c.diffusivity_ = std::move(scale);
  c.bulk_law_id_ = std::move(bulk_law_id);
  c.var_field_ = std::move(var_field);
  return c;
}

Contribution grandPotentialPhase(ScalarRef scale, std::string bulk_law_id,
                                 std::string mu_derived) {
  Contribution c;
  c.kind_ = ContributionKind::GrandPotentialPhase;
  c.sign_ = kOne;
  c.diffusivity_ = std::move(scale);
  c.bulk_law_id_ = std::move(bulk_law_id);
  c.derived_name_ = std::move(mu_derived);
  return c;
}

Contribution grandPotentialComposition(ScalarRef mobility, ScalarRef reference,
                                       std::string bulk_law_id,
                                       std::string mu_derived) {
  Contribution c;
  c.kind_ = ContributionKind::GrandPotentialComposition;
  c.sign_ = kOne;
  c.diffusivity_ = std::move(mobility);
  c.factor_ = std::move(reference);
  c.has_factor_ = true;
  c.bulk_law_id_ = std::move(bulk_law_id);
  c.derived_name_ = std::move(mu_derived);
  return c;
}

Contribution grandPotentialVariableComposition(
    ScalarRef alpha_mobility, ScalarRef beta_mobility, ScalarRef reference,
    std::string bulk_law_id, std::string mu_derived) {
  Contribution c;
  c.kind_ = ContributionKind::GrandPotentialVariableComposition;
  c.sign_ = kOne;
  c.alpha_mobility_ = std::move(alpha_mobility);
  c.diffusivity_ = std::move(beta_mobility);
  c.factor_ = std::move(reference);
  c.has_factor_ = true;
  c.bulk_law_id_ = std::move(bulk_law_id);
  c.derived_name_ = std::move(mu_derived);
  return c;
}

Contribution operator-(Contribution c) {
  c.sign_ = -c.sign_;
  return c;
}

// ---- Equation --------------------------------------------------------------

Equation::Equation(std::string target, ScalarRef time_coefficient)
    : target_(std::move(target)),
      time_coefficient_(std::move(time_coefficient)) {}

Equation& Equation::setTimeCoefficient(ScalarRef time_coefficient) {
  time_coefficient_ = std::move(time_coefficient);
  return *this;
}

Equation& Equation::setBalance(BalanceClass balance) {
  balance_ = balance;
  return *this;
}

Equation& Equation::add(Contribution contribution) {
  rhs_.push_back(std::move(contribution));
  return *this;
}

Equation& Equation::add(const std::vector<Contribution>& contributions) {
  rhs_.insert(rhs_.end(), contributions.begin(), contributions.end());
  return *this;
}

// ---- EquationSystem --------------------------------------------------------

EquationSystem::EquationSystem(std::string name) : name_(std::move(name)) {}

EquationSystem& EquationSystem::addField(std::string name, FieldLayout layout,
                                         double stabilization,
                                         double gradient_coeff) {
  fields_.push_back(FieldDecl{std::move(name), layout, FieldRole::Evolved,
                              stabilization, gradient_coeff});
  return *this;
}

EquationSystem& EquationSystem::addInput(std::string name, FieldLayout layout) {
  fields_.push_back(
      FieldDecl{std::move(name), layout, FieldRole::Input, kZero, kZero});
  return *this;
}

EquationSystem& EquationSystem::setParameter(std::string name, double value) {
  parameters_[std::move(name)] = value;
  return *this;
}

EquationSystem& EquationSystem::addDerived(std::string name, std::string expr) {
  if (derived_.contains(name) ||
      std::any_of(derived_laws_.begin(), derived_laws_.end(),
                  [&](const DerivedLawDecl& decl) { return decl.name == name; })) {
    throw std::invalid_argument("derived['" + name + "']: duplicate derived name");
  }
  derived_.emplace(std::move(name), std::move(expr));
  return *this;
}

EquationSystem& EquationSystem::addDerivedLaw(
    std::string name, std::string bulk_law_id, DerivedLawKind kind,
    std::vector<std::string> dependencies) {
  if (derived_.contains(name) ||
      std::any_of(derived_laws_.begin(), derived_laws_.end(),
                  [&](const DerivedLawDecl& decl) { return decl.name == name; })) {
    throw std::invalid_argument("derived['" + name + "']: duplicate derived name");
  }
  derived_laws_.push_back(DerivedLawDecl{std::move(name),
                                         std::move(bulk_law_id), kind,
                                         std::move(dependencies)});
  return *this;
}

EquationSystem& EquationSystem::addEquation(Equation equation) {
  equations_.push_back(std::move(equation));
  return *this;
}

EquationSystem& EquationSystem::addBulkEnergy(BulkEnergyLaw law) {
  bulk_energies_.push_back(std::move(law));
  return *this;
}

EquationSystem& EquationSystem::setGradientEnergy(std::string field,
                                                  ScalarRef kappa) {
  gradient_energies_.push_back(
      GradientEnergyDecl{std::move(field), std::move(kappa)});
  return *this;
}

EquationSystem& EquationSystem::setEnergyPolicy(EnergyPolicy policy) {
  energy_policy_ = policy;
  energy_policy_explicit_ = true;
  return *this;
}

// ---- detail::resolvedData / evalReactionGroup ------------------------------

namespace detail {

const ResolvedSystemData& resolvedData(const ResolvedSystem& sys) {
  return requireData(sys.data_);
}

void evalReactionGroup(const ReactionGroupPackPod& group,
                       const ConstFieldPack& u, double* out,
                       std::size_t n_cells, ExecutionKind exec) {
  dispatchExec(exec, [&](auto tag) {
    using Exec = typename decltype(tag)::type;
    evalReactionGroupPack<Exec>(group, u, out, n_cells);
  });
}

}  // namespace detail

// ---- ResolvedSystem --------------------------------------------------------

ResolvedSystem::ResolvedSystem(
    std::shared_ptr<const detail::ResolvedSystemData> data)
    : data_(std::move(data)) {}

const std::string& ResolvedSystem::name() const noexcept { return data_->name; }
int ResolvedSystem::nFields() const noexcept {
  return static_cast<int>(data_->fields.size());
}
int ResolvedSystem::nNonconserved() const noexcept {
  return data_->n_nonconserved;
}
int ResolvedSystem::nConserved() const noexcept { return data_->n_conserved; }
int ResolvedSystem::nEvolved() const noexcept { return data_->n_evolved; }
int ResolvedSystem::nInputs() const noexcept { return data_->n_inputs; }

const std::vector<ResolvedField>& ResolvedSystem::fields() const noexcept {
  return data_->fields;
}

const ResolvedField& ResolvedSystem::field(int slot) const {
  if (slot < 0 || slot >= nFields()) {
    throw std::out_of_range("ResolvedSystem::field: slot out of range");
  }
  return data_->fields[static_cast<std::size_t>(slot)];
}

const ResolvedField& ResolvedSystem::field(const std::string& name) const {
  return field(fieldSlot(name));
}

int ResolvedSystem::fieldSlot(const std::string& name) const {
  const auto it = data_->name_to_slot.find(name);
  if (it == data_->name_to_slot.end()) {
    throw std::invalid_argument("ResolvedSystem::fieldSlot: unknown field '" +
                                name + "'");
  }
  return it->second;
}

const std::string& ResolvedSystem::fieldName(int slot) const {
  return field(slot).name;
}

const std::map<std::string, int>& ResolvedSystem::nameToSlot() const noexcept {
  return data_->name_to_slot;
}

const std::vector<std::string>& ResolvedSystem::slotToName() const noexcept {
  return data_->slot_to_name;
}

const std::map<std::string, double>& ResolvedSystem::parameters()
    const noexcept {
  return data_->parameters;
}

const std::vector<ResolvedEquation>& ResolvedSystem::equations()
    const noexcept {
  return data_->equations;
}

const ResolvedEquation& ResolvedSystem::equationForSlot(int slot) const {
  if (slot < 0 || slot >= nFields()) {
    throw std::out_of_range(
        "ResolvedSystem::equationForSlot: slot out of range");
  }
  const int eq_idx = data_->slot_to_eq_index[static_cast<std::size_t>(slot)];
  if (eq_idx < 0) {
    throw std::invalid_argument("ResolvedSystem::equationForSlot: field '" +
                                fieldName(slot) + "' is a frozen input");
  }
  return data_->equations[static_cast<std::size_t>(eq_idx)];
}

const std::vector<std::string>& ResolvedSystem::readFields() const noexcept {
  return data_->read_fields;
}

const std::vector<std::string>& ResolvedSystem::writeFields() const noexcept {
  return data_->write_fields;
}

const std::vector<ResolvedBulkEnergy>& ResolvedSystem::bulkEnergies()
    const noexcept {
  return data_->resolved_bulk_energies;
}

EnergyPolicy ResolvedSystem::energyPolicy() const noexcept {
  return data_->energy_policy;
}

bool ResolvedSystem::hasEnergy() const noexcept {
  return data_->energy_policy != EnergyPolicy::None;
}

const ExecutionCapabilityReport& ResolvedSystem::executionCapabilities()
    const noexcept {
  return data_->exec_caps;
}

const std::string& ResolvedSystem::physicsDefinition() const noexcept {
  return data_->physics_definition;
}

const std::string& ResolvedSystem::fingerprint() const noexcept {
  return data_->fingerprint;
}

std::string ResolvedSystem::planSummary() const {
  std::ostringstream out;
  out << "system: " << data_->name << "\n";
  out << "formulation: equation_system_v1\n";
  out << "fingerprint: " << data_->fingerprint << "\n";
  out << "energyPolicy: " << energyPolicyName(data_->energy_policy) << "\n";
  if (!data_->resolved_bulk_energies.empty()) {
    out << "bulkEnergies (" << data_->resolved_bulk_energies.size() << "):\n";
    for (const auto& law : data_->resolved_bulk_energies) {
      out << "  " << law.id << " [" << law.version << "] scale="
          << cleanZero(law.scale);
      if (law.kind == BulkEnergyKind::MultiPhaseBarrier) {
        out << " gamma=" << cleanZero(law.interaction);
      }
      out << " fields=";
      for (std::size_t i = 0; i < law.fields.size(); ++i) {
        if (i > 0) out << ",";
        out << law.fields[i];
      }
      out << "\n";
    }
  }
  out << "fields (" << nFields() << ": " << data_->n_nonconserved
      << " nonconserved, " << data_->n_conserved << " conserved; "
      << data_->n_evolved << " evolved, " << data_->n_inputs << " input):\n";
  for (const auto& f : data_->fields) {
    out << "  slot " << f.slot << ": " << f.name << " [" << layoutName(f.layout)
        << ", " << roleName(f.role) << "]";
    if (!f.isFrozen()) {
      out << " S=" << cleanZero(f.stabilization)
          << " kappa=" << cleanZero(f.gradient_coeff);
    }
    out << "\n";
  }
  if (!data_->derived_names.empty()) {
    out << "derived (topological order):\n";
    for (std::size_t i = 0; i < data_->derived_names.size(); ++i) {
      out << "  " << data_->derived_names[i]
          << ((data_->stage_derived_mask & (1u << i)) != 0 ? " [stage + output]" : " [output]")
          << "\n";
    }
  }
  out << "equations (" << data_->equations.size() << "):\n";
  for (const auto& eq : data_->equations) {
    out << "  " << eq.target << " (slot " << eq.target_slot
        << "): C=" << cleanZero(eq.time_coefficient)
        << " balance=" << balanceName(eq.balance)
        << " L_k2=" << cleanZero(eq.linear_coeff_k2)
        << " L_k4=" << cleanZero(eq.linear_coeff_k4)
        << " groups=" << eq.density_groups.size() << "\n";
    for (const auto& rhs : eq.rhs) {
      if (rhs.kind == ContributionKind::ConservativeTransport) {
        out << "    transport: grad(" << rhs.transport_input << ") coefficient=" << rhs.expr
            << " reference/C=" << rhs.normalized_reference << "\n";
      }
    }
  }
  out << "readFields:";
  for (const auto& r : data_->read_fields) {
    out << " " << r;
  }
  out << "\nwriteFields:";
  for (const auto& w : data_->write_fields) {
    out << " " << w;
  }
  out << "\nexecution: host=" << (data_->exec_caps.host_supported ? "yes" : "no")
      << " device_portable=" << (data_->exec_caps.device_portable ? "yes" : "no")
      << " device_compiled="
      << (data_->exec_caps.device_compiled ? "yes" : "no") << "\n";
  return out.str();
}

bool ResolvedSystem::equivalentPhysics(
    const ResolvedSystem& other) const noexcept {
  return data_->physics_definition == other.data_->physics_definition;
}

// ---- resolve ---------------------------------------------------------------

ResolvedSystem resolve(const EquationSystem& system) {
  auto data = std::make_shared<detail::ResolvedSystemData>();
  if (system.name().empty()) {
    throw std::invalid_argument("system.name: must not be empty");
  }
  data->name = system.name();
  data->energy_policy = system.energyPolicy();

  // Validate fields/inputs and capacity.
  const auto& raw_fields = system.fields();
  if (raw_fields.size() > static_cast<std::size_t>(kMaxEquationFields)) {
    throw std::invalid_argument("fields: exceeds maximum field capacity (" +
                                std::to_string(kMaxEquationFields) + ")");
  }

  std::set<std::string> seen_fields;
  int n_evolved = 0;
  int n_inputs = 0;
  for (std::size_t i = 0; i < raw_fields.size(); ++i) {
    const auto& fd = raw_fields[i];
    const std::string base = "fields[" + std::to_string(i) + "]";
    requireValidIdentifier(fd.name, base + ".name");
    if (!seen_fields.insert(fd.name).second) {
      throw std::invalid_argument(base + ".name: duplicate field name '" +
                                  fd.name + "'");
    }
    if (fd.role == FieldRole::Evolved) {
      if (!std::isfinite(fd.stabilization) || fd.stabilization < kZero) {
        throw std::invalid_argument(
            base + ".stabilization: must be finite and non-negative");
      }
      if (!std::isfinite(fd.gradient_coeff) || fd.gradient_coeff < kZero) {
        throw std::invalid_argument(
            base + ".gradientCoeff: must be finite and non-negative");
      }
      ++n_evolved;
    } else {
      if (!std::isfinite(fd.stabilization) || fd.stabilization != kZero) {
        throw std::invalid_argument(
            base + ".stabilization: input field must have zero stabilization");
      }
      if (!std::isfinite(fd.gradient_coeff) || fd.gradient_coeff != kZero) {
        throw std::invalid_argument(
            base + ".gradientCoeff: input field must have zero gradientCoeff");
      }
      ++n_inputs;
    }
  }
  if (n_evolved == 0) {
    throw std::invalid_argument(
        "fields: system must declare at least one evolved field");
  }

  // Validate parameters and refuse shadowing field/input names.
  for (const auto& [pname, pval] : system.parameters()) {
    const std::string ppath = "parameters['" + pname + "']";
    requireValidIdentifier(pname, ppath);
    if (seen_fields.find(pname) != seen_fields.end()) {
      throw std::invalid_argument(ppath + ": parameter shadows field/input '" +
                                  pname + "'");
    }
    if (!std::isfinite(pval)) {
      throw std::invalid_argument(ppath + ": parameter value must be finite");
    }
    data->parameters[pname] = cleanZero(pval);
  }

  // Canonical field layout: Nonconserved first, Conserved second (stable).
  data->fields.reserve(raw_fields.size());
  data->slot_to_name.reserve(raw_fields.size());
  for (const FieldLayout pass :
       {FieldLayout::Nonconserved, FieldLayout::Conserved}) {
    for (const auto& fd : raw_fields) {
      if (fd.layout != pass) {
        continue;
      }
      const int slot = static_cast<int>(data->fields.size());
      ResolvedField rf{};
      rf.name = fd.name;
      rf.slot = slot;
      rf.layout = fd.layout;
      rf.role = fd.role;
      rf.stabilization = cleanZero(fd.stabilization);
      rf.gradient_coeff = cleanZero(fd.gradient_coeff);
      data->fields.push_back(rf);
      data->name_to_slot[rf.name] = slot;
      data->slot_to_name.push_back(rf.name);
      if (pass == FieldLayout::Nonconserved) {
        ++data->n_nonconserved;
      } else {
        ++data->n_conserved;
      }
    }
  }
  data->n_evolved = n_evolved;
  data->n_inputs = n_inputs;

  const auto& definitions = system.derivedDefinitions();
  const auto& law_definitions = system.derivedLaws();
  if (definitions.size() + law_definitions.size() > kMaxEquationDerived) {
    throw std::invalid_argument("derived: exceeds maximum derived slot capacity");
  }
  std::set<std::string> declared_derived_names;
  for (const auto& [name, expr] : definitions) {
    const auto path = "derived['" + name + "']";
    requireValidIdentifier(name, path);
    if (seen_fields.contains(name) || data->parameters.contains(name)) {
      throw std::invalid_argument(path + ": name shadows a field/input or parameter");
    }
    if (expr.empty()) {
      throw std::invalid_argument(path + ".expr: expression must not be empty");
    }
    declared_derived_names.insert(name);
  }
  for (const auto& decl : law_definitions) {
    const auto path = "derived['" + decl.name + "']";
    requireValidIdentifier(decl.name, path);
    if (seen_fields.contains(decl.name) || data->parameters.contains(decl.name) ||
        !declared_derived_names.insert(decl.name).second) {
      throw std::invalid_argument(path + ": duplicate or shadowed derived name");
    }
    if (decl.kind != DerivedLawKind::GrandPotentialChemicalPotential &&
        decl.kind != DerivedLawKind::GrandPotentialSwitchDenominator &&
        decl.kind != DerivedLawKind::GrandPotentialWeightedOmega) {
      throw std::invalid_argument(path + ": unsupported law-backed derived kind");
    }
  }
  std::map<std::string, int> derived_slots;
  std::vector<std::set<std::string>> derived_fields;
  std::vector<std::string> visiting;
  auto visit = [&](auto&& self, const std::string& name) -> int {
    if (const auto it = derived_slots.find(name); it != derived_slots.end()) {
      return it->second;
    }
    const auto path = "derived['" + name + "']";
    if (const auto it = std::find(visiting.begin(), visiting.end(), name); it != visiting.end()) {
      std::string cycle;
      for (auto node = it; node != visiting.end(); ++node) {
        cycle += *node + " -> ";
      }
      throw std::invalid_argument(path + ": dependency cycle: " + cycle + name);
    }
    visiting.push_back(name);
    const auto& expr = definitions.at(name);
    const auto deps = extractIdentifiers(expr);
    if (deps.size() > kMaxEquationExprVars) {
      throw std::invalid_argument(path + ".deps: exceeds maximum expression variables");
    }
    detail::BoundScalarExprPod bound{};
    bound.n_vars = static_cast<int>(deps.size());
    unsigned mask = 0;
    std::set<std::string> fields;
    std::map<std::string, double> params;
    for (std::size_t k = 0; k < deps.size(); ++k) {
      const auto& dep = deps[k];
      if (const auto it = data->name_to_slot.find(dep); it != data->name_to_slot.end()) {
        bound.field_idx[k] = it->second;
        fields.insert(dep);
      } else if (const auto param = data->parameters.find(dep); param != data->parameters.end()) {
        bound.field_idx[k] = -1;
        bound.const_val[k] = param->second;
        params[dep] = param->second;
      } else if (const auto derived = derived_slots.find(dep);
                 derived != derived_slots.end()) {
        const int index = derived->second;
        bound.field_idx[k] = kMaxEquationFields + index;
        mask |= data->derived_masks[static_cast<std::size_t>(index)];
        fields.insert(derived_fields[static_cast<std::size_t>(index)].begin(),
                      derived_fields[static_cast<std::size_t>(index)].end());
      } else if (definitions.contains(dep)) {
        const int index = self(self, dep);
        bound.field_idx[k] = kMaxEquationFields + index;
        mask |= data->derived_masks[index];
        fields.insert(derived_fields[index].begin(), derived_fields[index].end());
      } else {
        throw std::invalid_argument(path + ".deps: unknown dependency '" + dep + "'");
      }
    }
    try {
      bound.program = ScalarExpr::compile(expr, deps).program();
    } catch (const std::invalid_argument& err) {
      throw std::invalid_argument(path + ".expr: " + err.what());
    }
    const int index = static_cast<int>(data->derived_names.size());
    derived_slots.emplace(name, index);
    data->derived_names.push_back(name);
    data->derived_exprs.push_back(bound);
    data->derived_masks.push_back(mask | (1u << index));
    derived_fields.push_back(std::move(fields));
    data->derived_identity[name] = {expr, std::move(params)};
    visiting.pop_back();
    return index;
  };
  // Expression visitation is deferred until after law-backed leaf registration.

  // Validate and apply explicit gradient-energy declarations without conflict.
  const auto& raw_grad = system.gradientEnergies();
  std::map<int, double> declared_grad_kappa;
  for (std::size_t i = 0; i < raw_grad.size(); ++i) {
    const std::string gpath = "gradientEnergies[" + std::to_string(i) + "]";
    const auto fit = data->name_to_slot.find(raw_grad[i].field);
    if (fit == data->name_to_slot.end()) {
      throw std::invalid_argument(gpath + ".field: unknown field '" +
                                  raw_grad[i].field + "'");
    }
    const int slot = fit->second;
    auto& rf = data->fields[static_cast<std::size_t>(slot)];
    if (rf.isFrozen()) {
      throw std::invalid_argument(
          gpath + ".field: cannot declare gradient energy on frozen input '" +
          raw_grad[i].field + "'");
    }
    const double kappa = resolveScalarRef(raw_grad[i].kappa, data->parameters,
                                          seen_fields, gpath + ".kappa");
    if (!std::isfinite(kappa) || kappa < kZero) {
      throw std::invalid_argument(
          gpath + ".kappa: must be finite and non-negative");
    }
    const auto prev = declared_grad_kappa.find(slot);
    if (prev != declared_grad_kappa.end() && prev->second != kappa) {
      throw std::invalid_argument(
          gpath + ".kappa: conflicting gradient-energy declaration for '" +
          raw_grad[i].field + "'");
    }
    if (rf.gradient_coeff != kZero && rf.gradient_coeff != kappa) {
      throw std::invalid_argument(
          gpath + ".kappa: conflicts with addField gradientCoeff for '" +
          raw_grad[i].field + "'");
    }
    declared_grad_kappa[slot] = kappa;
    rf.gradient_coeff = kappa;
  }

  // Validate and lower declared bulk free-energy laws once per system.
  const auto& raw_bulk = system.bulkEnergies();
  if (raw_bulk.size() > static_cast<std::size_t>(kMaxEquationBulkLaws)) {
    throw std::invalid_argument("bulkEnergies: exceeds maximum law capacity (" +
                                std::to_string(kMaxEquationBulkLaws) + ")");
  }
  std::map<std::string, int> bulk_id_to_idx;
  for (std::size_t bi = 0; bi < raw_bulk.size(); ++bi) {
    const auto& law = raw_bulk[bi];
    const std::string bpath = "bulkEnergies[" + std::to_string(bi) + "]";
    requireValidIdentifier(law.id(), bpath + ".id");
    if (bulk_id_to_idx.find(law.id()) != bulk_id_to_idx.end()) {
      throw std::invalid_argument(bpath + ".id: duplicate bulk energy law '" +
                                  law.id() + "'");
    }
    const auto& lfields = law.fields();
    if (law.kind() == BulkEnergyKind::DoubleWellZeroOne ||
        law.kind() == BulkEnergyKind::DoubleWellSymmetric) {
      if (lfields.size() != 1) {
        throw std::invalid_argument(bpath +
                                    ".fields: double-well law requires exactly 1 field");
      }
    } else if (law.kind() == BulkEnergyKind::MultiPhaseBarrier) {
      if (lfields.empty() ||
          lfields.size() > static_cast<std::size_t>(kMaxBulkLawFields)) {
        throw std::invalid_argument(
            bpath + ".fields: barrier law requires 1.." +
            std::to_string(kMaxBulkLawFields) + " fields");
      }
    } else if (law.kind() == BulkEnergyKind::GrandPotentialParabolic) {
      const std::size_t n_phases = law.grandPotentialPhases().size();
      if (lfields.size() < 2 ||
          lfields.size() > static_cast<std::size_t>(kMaxEquationFields) ||
          n_phases < 2 ||
          n_phases > static_cast<std::size_t>(kMaxGrandPotentialPhases)) {
        throw std::invalid_argument(
            bpath + ": GP requires 2.." +
            std::to_string(kMaxGrandPotentialPhases) +
            " phases and matching OP fields plus one composition field");
      }
      const std::size_t n_op = lfields.size() - 1;
      const GrandPotentialInterpolation interpolation =
          law.grandPotentialInterpolation();
      if (n_op == 1) {
        if (n_phases != 2) {
          throw std::invalid_argument(
              bpath + ": single-OP GP requires exactly two phases");
        }
        if (interpolation != GrandPotentialInterpolation::Cubic &&
            interpolation != GrandPotentialInterpolation::Quintic) {
          throw std::invalid_argument(
              bpath + ": single-OP GP requires cubic or quintic interpolation");
        }
      } else {
        if (n_phases != n_op) {
          throw std::invalid_argument(
              bpath + ": multi-OP GP field count must match phase count");
        }
        if (interpolation != GrandPotentialInterpolation::MultiPhaseSwitch) {
          throw std::invalid_argument(
              bpath + ": multi-OP GP requires multi_phase_switch interpolation");
        }
      }
      if (!std::isfinite(law.grandPotentialMuEq())) {
        throw std::invalid_argument(bpath + ".muEq: must be finite");
      }
    } else {
      throw std::invalid_argument(bpath + ": unsupported bulk energy kind");
    }

    ResolvedBulkEnergy rlaw{};
    rlaw.id = law.id();
    rlaw.kind = law.kind();
    rlaw.version = law.version();
    detail::BulkLawPod pod{};
    pod.kind = law.kind();
    pod.n_fields = static_cast<int>(lfields.size());
    if (law.kind() == BulkEnergyKind::GrandPotentialParabolic) {
      rlaw.gp_phases = law.grandPotentialPhases();
      rlaw.gp_interpolation = law.grandPotentialInterpolation();
      rlaw.gp_mu_eq = law.grandPotentialMuEq();
      pod.gp_interpolation = law.grandPotentialInterpolation();
    }
    std::set<std::string> law_seen;
    for (std::size_t fi = 0; fi < lfields.size(); ++fi) {
      const auto fit = data->name_to_slot.find(lfields[fi]);
      if (fit == data->name_to_slot.end()) {
        throw std::invalid_argument(bpath + ".fields[" + std::to_string(fi) +
                                    "]: unknown field '" + lfields[fi] + "'");
      }
      if (!law_seen.insert(lfields[fi]).second) {
        throw std::invalid_argument(bpath + ".fields[" + std::to_string(fi) +
                                    "]: duplicate field '" + lfields[fi] + "'");
      }
      if (law.kind() == BulkEnergyKind::GrandPotentialParabolic) {
        const bool composition = fi + 1 == lfields.size();
        const FieldLayout layout =
            data->fields[static_cast<std::size_t>(fit->second)].layout;
        if ((composition && layout != FieldLayout::Conserved) ||
            (!composition && layout != FieldLayout::Nonconserved)) {
          throw std::invalid_argument(
              bpath + ".fields[" + std::to_string(fi) + "]: GP " +
              (composition ? "composition field must be conserved"
                           : "order parameter must be non-conserved"));
        }
      }
      rlaw.fields.push_back(lfields[fi]);
      rlaw.field_slots.push_back(fit->second);
      pod.field_slots[fi] = fit->second;
    }

    const double scale = resolveScalarRef(law.scale(), data->parameters,
                                          seen_fields, bpath + ".scale");
    if (!std::isfinite(scale) || scale < kZero) {
      throw std::invalid_argument(
          bpath + ".scale: must be finite and non-negative");
    }
    const double gamma = resolveScalarRef(law.interaction(), data->parameters,
                                          seen_fields, bpath + ".interaction");
    if (!std::isfinite(gamma)) {
      throw std::invalid_argument(bpath + ".interaction: must be finite");
    }
    rlaw.scale = scale;
    rlaw.interaction =
        (law.kind() == BulkEnergyKind::MultiPhaseBarrier) ? gamma : kZero;

    if (law.kind() == BulkEnergyKind::DoubleWellZeroOne) {
      pod.double_well = DoubleWell(scale);
    } else if (law.kind() == BulkEnergyKind::DoubleWellSymmetric) {
      // UniformMultiPhaseBarrier(scale, 1, 0.0) evaluates scale * (u^4/4 - u^2/2 + 1/4)
      // == scale * (u^2 - 1)^2 / 4, and derivFromPack() evaluates scale * (u^3 - u).
      pod.barrier = UniformMultiPhaseBarrier(scale, 1, kZero);
    } else if (law.kind() == BulkEnergyKind::GrandPotentialParabolic) {
      pod.double_well = DoubleWell(scale);
      for (std::size_t phase_idx = 0;
           phase_idx < law.grandPotentialPhases().size(); ++phase_idx) {
        const auto& phase = law.grandPotentialPhases()[phase_idx];
        const std::string ppath = bpath + ".phases[" +
                                  std::to_string(phase_idx) + "]";
        if (!std::isfinite(phase.chi) || phase.chi <= kZero) {
          throw std::invalid_argument(ppath +
                                      ".chi: must be finite and strictly positive");
        }
        if (!std::isfinite(phase.c_eq) || !std::isfinite(phase.offset)) {
          throw std::invalid_argument(ppath +
                                      ": c_eq and offset must be finite");
        }
        const double shifted_c_eq =
            phase.c_eq - phase.chi * law.grandPotentialMuEq();
        const double shifted_offset =
            phase.offset + law.grandPotentialMuEq() *
                               (phase.c_eq - 0.5 * phase.chi *
                                                  law.grandPotentialMuEq());
        if (!std::isfinite(shifted_c_eq) || !std::isfinite(shifted_offset)) {
          throw std::invalid_argument(ppath +
                                      ": Legendre-shifted parameters must be finite");
        }
        pod.gp_phases[phase_idx] =
            ParabolicPhase(shifted_c_eq, phase.chi, shifted_offset);
      }
    } else {
      pod.barrier =
          UniformMultiPhaseBarrier(scale, static_cast<int>(lfields.size()), gamma);
    }

    bulk_id_to_idx[rlaw.id] = static_cast<int>(data->bulk_laws.size());
    data->resolved_bulk_energies.push_back(std::move(rlaw));
    data->bulk_laws.push_back(pod);
  }

  // Register law-backed leaves before visiting the expression DAG. Dependencies
  // refer only to earlier law-backed slots and share their transitive stage mask.
  for (const auto& decl : law_definitions) {
    const auto path = "derived['" + decl.name + "']";
    const auto law_it = bulk_id_to_idx.find(decl.bulk_law_id);
    if (law_it == bulk_id_to_idx.end()) {
      throw std::invalid_argument(path + ".bulkLawId: unknown bulk energy law '" +
                                  decl.bulk_law_id + "'");
    }
    const int law_idx = law_it->second;
    const auto& rlaw =
        data->resolved_bulk_energies[static_cast<std::size_t>(law_idx)];
    if (rlaw.kind != BulkEnergyKind::GrandPotentialParabolic) {
      throw std::invalid_argument(path + ": law-backed derived values require a GP law");
    }
    const bool multi_op = rlaw.fields.size() > 2;
    if ((decl.kind == DerivedLawKind::GrandPotentialSwitchDenominator &&
         (!multi_op || !decl.dependencies.empty())) ||
        (decl.kind == DerivedLawKind::GrandPotentialChemicalPotential &&
         ((!multi_op && !decl.dependencies.empty()) ||
          (multi_op && decl.dependencies.size() != 1))) ||
        (decl.kind == DerivedLawKind::GrandPotentialWeightedOmega &&
         (!multi_op || decl.dependencies.size() != 2))) {
      throw std::invalid_argument(path + ": invalid GP derived dependency count");
    }

    detail::LocalTermEvalKind eval_kind{detail::LocalTermEvalKind::ScalarExpr};
    switch (decl.kind) {
      case DerivedLawKind::GrandPotentialChemicalPotential:
        eval_kind = detail::LocalTermEvalKind::GrandPotentialChemicalPotential;
        break;
      case DerivedLawKind::GrandPotentialSwitchDenominator:
        eval_kind = detail::LocalTermEvalKind::GrandPotentialSwitchDenominator;
        break;
      case DerivedLawKind::GrandPotentialWeightedOmega:
        eval_kind = detail::LocalTermEvalKind::GrandPotentialWeightedOmega;
        break;
    }
    const int index = static_cast<int>(data->derived_names.size());
    detail::BoundScalarExprPod bound{};
    bound.eval_kind = eval_kind;
    bound.bulk_law_idx = law_idx;
    bound.n_vars = static_cast<int>(decl.dependencies.size());
    unsigned mask = 1u << index;
    std::set<std::string> fields(rlaw.fields.begin(), rlaw.fields.end());
    for (std::size_t k = 0; k < decl.dependencies.size(); ++k) {
      const auto dep = derived_slots.find(decl.dependencies[k]);
      if (dep == derived_slots.end()) {
        throw std::invalid_argument(path + ": dependency must be an earlier law-backed slot");
      }
      const auto& dep_expr = data->derived_exprs[static_cast<std::size_t>(dep->second)];
      if (dep_expr.bulk_law_idx != law_idx) {
        throw std::invalid_argument(path + ": dependency belongs to a different GP law");
      }
      if ((decl.kind == DerivedLawKind::GrandPotentialChemicalPotential &&
           dep_expr.eval_kind !=
               detail::LocalTermEvalKind::GrandPotentialSwitchDenominator) ||
          (decl.kind == DerivedLawKind::GrandPotentialWeightedOmega &&
           ((k == 0 && dep_expr.eval_kind !=
                           detail::LocalTermEvalKind::GrandPotentialChemicalPotential) ||
            (k == 1 && dep_expr.eval_kind !=
                           detail::LocalTermEvalKind::GrandPotentialSwitchDenominator)))) {
        throw std::invalid_argument(path + ": invalid GP derived dependency kind");
      }
      bound.field_idx[k] = kMaxEquationFields + dep->second;
      mask |= data->derived_masks[static_cast<std::size_t>(dep->second)];
      const auto& dep_fields = derived_fields[static_cast<std::size_t>(dep->second)];
      fields.insert(dep_fields.begin(), dep_fields.end());
    }

    derived_slots.emplace(decl.name, index);
    data->derived_names.push_back(decl.name);
    data->derived_exprs.push_back(bound);
    data->derived_masks.push_back(mask);
    derived_fields.push_back(std::move(fields));
    auto& law_pod = data->bulk_laws[static_cast<std::size_t>(law_idx)];
    const int absolute_slot = kMaxEquationFields + index;
    if (decl.kind == DerivedLawKind::GrandPotentialChemicalPotential) {
      law_pod.gp_mu_slot = absolute_slot;
    } else if (decl.kind == DerivedLawKind::GrandPotentialSwitchDenominator) {
      law_pod.gp_sum_slot = absolute_slot;
    } else {
      law_pod.gp_omega_slot = absolute_slot;
    }
    data->derived_law_identity[decl.name] =
        detail::DerivedLawIdentity{derivedLawKindName(decl.kind), rlaw.id,
                                   rlaw.version, decl.dependencies};
  }

  for (const auto& definition : definitions) {
    visit(visit, definition.first);
  }

  // Map equations to canonical slots and enforce one writer per evolved field.
  const auto& raw_eqs = system.equations();
  std::vector<int> slot_to_raw_eq(data->fields.size(), -1);
  for (std::size_t eq_i = 0; eq_i < raw_eqs.size(); ++eq_i) {
    const std::string base = "equations[" + std::to_string(eq_i) + "]";
    const auto& eq = raw_eqs[eq_i];
    const auto fit = data->name_to_slot.find(eq.target());
    if (fit == data->name_to_slot.end()) {
      throw std::invalid_argument(base + ".target: unknown field '" +
                                  eq.target() + "'");
    }
    const int slot = fit->second;
    if (data->fields[static_cast<std::size_t>(slot)].isFrozen()) {
      throw std::invalid_argument(
          base + ".target: cannot attach equation to frozen input '" +
          eq.target() + "'");
    }
    if (slot_to_raw_eq[static_cast<std::size_t>(slot)] >= 0) {
      throw std::invalid_argument(base + ".target: duplicate equation for '" +
                                  eq.target() + "'");
    }
    slot_to_raw_eq[static_cast<std::size_t>(slot)] = static_cast<int>(eq_i);
  }

  for (std::size_t i = 0; i < raw_fields.size(); ++i) {
    if (raw_fields[i].role != FieldRole::Evolved) {
      continue;
    }
    const int slot = data->name_to_slot.at(raw_fields[i].name);
    if (slot_to_raw_eq[static_cast<std::size_t>(slot)] < 0) {
      throw std::invalid_argument("fields[" + std::to_string(i) +
                                  "].name: missing equation for evolved field '" +
                                  raw_fields[i].name + "'");
    }
  }

  // Resolve equations in canonical target-slot order while preserving raw indices in errors.
  data->slot_to_eq_index.assign(data->fields.size(), -1);
  data->linear_pack.n_fields = static_cast<int>(data->fields.size());
  std::set<std::string> read_field_set;
  const auto require_stage_derived = [&](const detail::BoundScalarExprPod& expr) {
    for (int v = 0; v < expr.n_vars; ++v) {
      if (expr.field_idx[v] >= kMaxEquationFields) {
        data->stage_derived_mask |= data->derived_masks[expr.field_idx[v] - kMaxEquationFields];
      }
    }
  };

  for (int slot = 0; slot < static_cast<int>(data->fields.size()); ++slot) {
    const auto& rf = data->fields[static_cast<std::size_t>(slot)];
    auto& lp = data->linear_pack.fields[slot];
    lp.target_slot = slot;
    lp.frozen = rf.isFrozen();
    lp.stabilization = rf.stabilization;
    if (rf.isFrozen()) {
      continue;
    }

    const int raw_idx = slot_to_raw_eq[static_cast<std::size_t>(slot)];
    const std::string eq_base = "equations[" + std::to_string(raw_idx) + "]";
    const auto& raw_eq = raw_eqs[static_cast<std::size_t>(raw_idx)];

    const double time_coeff =
        resolveScalarRef(raw_eq.timeCoefficient(), data->parameters,
                         seen_fields, eq_base + ".timeCoefficient");
    if (!(time_coeff > kZero)) {
      throw std::invalid_argument(eq_base +
                                  ".timeCoefficient: must be strictly positive");
    }

    ResolvedEquation req{};
    req.target = rf.name;
    req.target_slot = slot;
    req.time_coefficient = time_coeff;

    std::vector<detail::ReactionGroupPackPod> target_groups;
    std::vector<DensityGroupInfo> target_group_infos;
    bool has_reaction = false;
    bool has_bulk_deriv = false;
    bool has_gp_composition = false;
    bool gp_variable_composition = false;
    double gp_composition_reference = 0.0;
    int self_diffusion_count = 0;
    double self_diffusion_k2 = 0.0;

    auto append_to_group = [&](MultiplierKind mkind, double cfac, double k2fac,
                               const detail::LocalReactionPod& pod,
                               int rhs_index, const std::string& rhs_base) {
      std::size_t g_idx = target_groups.size();
      for (std::size_t gi = 0; gi < target_groups.size(); ++gi) {
        const auto& existing = target_groups[gi];
        if (existing.multiplier_kind == mkind &&
            existing.const_factor == cfac && existing.k2_factor == k2fac) {
          g_idx = gi;
          break;
        }
      }
      if (g_idx == target_groups.size()) {
        if (target_groups.size() >=
            static_cast<std::size_t>(kMaxEquationGroupsPerTarget)) {
          throw std::invalid_argument(
              rhs_base + ": exceeds maximum density groups per target (" +
              std::to_string(kMaxEquationGroupsPerTarget) + ")");
        }
        detail::ReactionGroupPackPod gp{};
        gp.target_slot = slot;
        gp.multiplier_kind = mkind;
        gp.const_factor = cleanZero(cfac);
        gp.k2_factor = cleanZero(k2fac);
        target_groups.push_back(gp);

        DensityGroupInfo info{};
        info.target_slot = slot;
        info.multiplier_kind = mkind;
        info.const_factor = cleanZero(cfac);
        info.k2_factor = cleanZero(k2fac);
        target_group_infos.push_back(std::move(info));
      }
      auto& gp = target_groups[g_idx];
      if (gp.n_terms >= kMaxEquationReactionsPerTarget) {
        throw std::invalid_argument(
            rhs_base + ": exceeds maximum local reactions per group (" +
            std::to_string(kMaxEquationReactionsPerTarget) + ")");
      }
      gp.terms[gp.n_terms++] = pod;
      target_group_infos[g_idx].rhs_indices.push_back(rhs_index);
    };

    auto bind_scalar_expr = [&](const Contribution& c,
                                const std::string& rhs_base,
                                ResolvedContribution& rc) {
      if (c.expr().empty()) {
        throw std::invalid_argument(rhs_base +
                                    ".expr: expression must not be empty");
      }
      std::vector<std::string> var_names = c.deps();
      if (var_names.empty()) {
        var_names = extractIdentifiers(c.expr());
      } else {
        std::set<std::string> seen_dep;
        for (std::size_t k = 0; k < var_names.size(); ++k) {
          if (!seen_dep.insert(var_names[k]).second) {
            throw std::invalid_argument(
                rhs_base + ".deps[" + std::to_string(k) +
                "]: duplicate dependency '" + var_names[k] + "'");
          }
        }
      }
      if (var_names.size() > static_cast<std::size_t>(kMaxEquationExprVars)) {
        throw std::invalid_argument(
            rhs_base + ".deps: exceeds maximum expression variables (" +
            std::to_string(kMaxEquationExprVars) + ")");
      }
      detail::BoundScalarExprPod bound{};
      bound.n_vars = static_cast<int>(var_names.size());
      for (std::size_t k = 0; k < var_names.size(); ++k) {
        const std::string& dep = var_names[k];
        const auto fit = data->name_to_slot.find(dep);
        if (fit != data->name_to_slot.end()) {
          bound.field_idx[k] = fit->second;
          bound.const_val[k] = kZero;
          rc.field_deps.push_back(dep);
          rc.field_dep_slots.push_back(fit->second);
          read_field_set.insert(dep);
          continue;
        }
        const auto pit = data->parameters.find(dep);
        if (pit != data->parameters.end()) {
          bound.field_idx[k] = -1;
          bound.const_val[k] = pit->second;
          rc.param_deps[dep] = pit->second;
          continue;
        }
        if (const auto dit = derived_slots.find(dep); dit != derived_slots.end()) {
          bound.field_idx[k] = kMaxEquationFields + dit->second;
          rc.derived_deps.push_back(dep);
          const auto& fields = derived_fields[dit->second];
          read_field_set.insert(fields.begin(), fields.end());
          continue;
        }
        throw std::invalid_argument(rhs_base + ".deps: unknown dependency '" +
                                    dep + "'");
      }
      ScalarExpr compiled;
      try {
        compiled = ScalarExpr::compile(c.expr(), var_names);
      } catch (const std::invalid_argument& err) {
        throw std::invalid_argument(rhs_base + ".expr: " + err.what());
      }
      bound.program = compiled.program();
      rc.expr = c.expr();
      return bound;
    };

    const auto& rhs = raw_eq.rhs();
    for (std::size_t rhs_j = 0; rhs_j < rhs.size(); ++rhs_j) {
      const auto& c = rhs[rhs_j];
      const std::string rhs_base = eq_base + ".rhs[" + std::to_string(rhs_j) + "]";
      if (c.sign() != kOne && c.sign() != -kOne) {
        throw std::invalid_argument(rhs_base +
                                    ".sign: must be +1.0 or -1.0");
      }

      ResolvedContribution rc{};
      rc.kind = c.kind();
      rc.sign = c.sign();
      rc.origin = c.origin();

      auto lookup_bulk_arg = [&](const std::string& rhs_base)
          -> std::pair<int, int> {
        const auto bit = bulk_id_to_idx.find(c.bulkLawId());
        if (bit == bulk_id_to_idx.end()) {
          throw std::invalid_argument(
              rhs_base + ".bulkLawId: unknown bulk energy law '" +
              c.bulkLawId() + "'");
        }
        const int law_idx = bit->second;
        const auto& rlaw =
            data->resolved_bulk_energies[static_cast<std::size_t>(law_idx)];
        if (rlaw.kind == BulkEnergyKind::GrandPotentialParabolic) {
          throw std::invalid_argument(
              rhs_base +
              ": GP laws require grandPotentialPhase/grandPotentialComposition terms");
        }
        int arg_idx = -1;
        for (std::size_t fi = 0; fi < rlaw.fields.size(); ++fi) {
          if (rlaw.fields[fi] == c.varField()) {
            arg_idx = static_cast<int>(fi);
            break;
          }
        }
        if (arg_idx < 0) {
          throw std::invalid_argument(
              rhs_base + ".varField: field '" + c.varField() +
              "' does not belong to bulk energy law '" + c.bulkLawId() + "'");
        }
        return {law_idx, arg_idx};
      };

      auto bind_gp = [&](const std::string& rhs_base) -> std::pair<int, int> {
        const auto bit = bulk_id_to_idx.find(c.bulkLawId());
        if (bit == bulk_id_to_idx.end()) {
          throw std::invalid_argument(
              rhs_base + ".bulkLawId: unknown bulk energy law '" +
              c.bulkLawId() + "'");
        }
        const int law_idx = bit->second;
        const auto& rlaw =
            data->resolved_bulk_energies[static_cast<std::size_t>(law_idx)];
        if (rlaw.kind != BulkEnergyKind::GrandPotentialParabolic) {
          throw std::invalid_argument(rhs_base +
                                      ".bulkLawId: expected a GP parabolic law");
        }
        const auto derived_it = derived_slots.find(c.derivedName());
        if (c.derivedName().empty() || derived_it == derived_slots.end()) {
          throw std::invalid_argument(rhs_base +
                                      ".derivedName: unknown chemical-potential slot '" +
                                      c.derivedName() + "'");
        }
        const auto& derived =
            data->derived_exprs[static_cast<std::size_t>(derived_it->second)];
        if (derived.eval_kind !=
                detail::LocalTermEvalKind::GrandPotentialChemicalPotential ||
            derived.bulk_law_idx != law_idx) {
          throw std::invalid_argument(
              rhs_base + ".derivedName: slot does not belong to the same GP law");
        }
        rc.bulk_law_id = rlaw.id;
        rc.bulk_law_version = rlaw.version;
        rc.field_deps = rlaw.fields;
        rc.field_dep_slots = rlaw.field_slots;
        rc.derived_deps.push_back(c.derivedName());
        for (const auto& dep_name : rlaw.fields) {
          read_field_set.insert(dep_name);
        }
        const auto& fields = derived_fields[static_cast<std::size_t>(derived_it->second)];
        read_field_set.insert(fields.begin(), fields.end());
        return {law_idx, kMaxEquationFields + derived_it->second};
      };

      if (c.kind() == ContributionKind::ConservativeTransport) {
        const auto& input = c.transportInput();
        const auto it = data->name_to_slot.find(input);
        if (it == data->name_to_slot.end()) {
          throw std::invalid_argument(rhs_base + ".input: " +
              (derived_slots.contains(input) ? "gradient of derived slot '" : "unknown field '") +
              input + (derived_slots.contains(input) ? "' is unsupported" : "'"));
        }
        const double reference = c.coefficient().literalValue();
        if (!std::isfinite(reference) || reference < kZero) {
          throw std::invalid_argument(rhs_base + ".reference: must be finite and non-negative");
        }
        if (reference > kZero && (it->second != slot || c.sign() < kZero)) {
          throw std::invalid_argument(rhs_base + ".reference: requires positive self transport");
        }
        const double scale = c.sign() / time_coeff;
        const double normalized = cleanZero(reference / time_coeff);
        const double reference_sum = data->transport_reference[slot] + normalized;
        const double linear = req.linear_coeff_k2 - normalized;
        if (!std::isfinite(scale) || !std::isfinite(reference_sum) || !std::isfinite(linear)) {
          throw std::invalid_argument(rhs_base + ": normalized transport coefficients must be finite");
        }
        const auto expr = bind_scalar_expr(c, rhs_base, rc);
        require_stage_derived(expr);
        data->fields[it->second].needs_gradient = true;
        data->transport_terms.push_back({slot, it->second, !rf.has_flux, scale, expr});
        data->fields[slot].has_flux = true;
        data->transport_reference[slot] = reference_sum;
        req.linear_coeff_k2 = linear;
        rc.transport_input = input;
        rc.coefficient = cleanZero(reference);
        rc.reference = rc.coefficient;
        rc.normalized_coefficient = scale;
        rc.normalized_reference = normalized;
        if (std::find(rc.field_dep_slots.begin(), rc.field_dep_slots.end(), it->second) ==
            rc.field_dep_slots.end()) {
          rc.field_deps.push_back(input);
          rc.field_dep_slots.push_back(it->second);
        }
        read_field_set.insert(input);
        req.rhs.push_back(std::move(rc));
      } else if (c.kind() == ContributionKind::SelfDiffusion) {
        double raw_d = resolveScalarRef(c.diffusivity(), data->parameters,
                                        seen_fields, rhs_base + ".coefficient");
        if (!std::isfinite(raw_d) || raw_d < kZero) {
          throw std::invalid_argument(
              rhs_base +
              ".coefficient: diffusivity/mobility must be finite and non-negative");
        }
        if (c.hasFactor()) {
          const double f2 = resolveScalarRef(c.factor(), data->parameters,
                                             seen_fields, rhs_base + ".kappa");
          if (!std::isfinite(f2) || f2 < kZero) {
            throw std::invalid_argument(
                rhs_base + ".kappa: must be finite and non-negative");
          }
          if (f2 != rf.gradient_coeff &&
              (!data->bulk_laws.empty() || rf.gradient_coeff != kZero ||
               declared_grad_kappa.count(slot) != 0)) {
            throw std::invalid_argument(
                rhs_base + ".kappa: conflicts with resolved gradient energy for '" +
                rf.name + "'");
          }
          raw_d = cleanZero(raw_d * f2);
        }
        const double eff_d = cleanZero(c.sign() * raw_d);
        if (!std::isfinite(eff_d) || eff_d < kZero) {
          throw std::invalid_argument(
              rhs_base +
              ".coefficient: effective diffusivity must be finite and non-negative");
        }
        const double norm_d = cleanZero(eff_d / time_coeff);
        if (!std::isfinite(norm_d)) {
          throw std::invalid_argument(
              rhs_base + ".coefficient: normalized diffusivity is not finite");
        }
        rc.coefficient = eff_d;
        rc.normalized_coefficient = norm_d;
        ++self_diffusion_count;
        self_diffusion_k2 = cleanZero(self_diffusion_k2 + norm_d);
        req.linear_coeff_k2 = cleanZero(req.linear_coeff_k2 - norm_d);
        read_field_set.insert(rf.name);
        req.rhs.push_back(std::move(rc));
      } else if (c.kind() == ContributionKind::DissipativeBiharmonic) {
        double raw_b = resolveScalarRef(c.coefficient(), data->parameters,
                                        seen_fields, rhs_base + ".coefficient");
        if (!std::isfinite(raw_b) || raw_b < kZero) {
          throw std::invalid_argument(
              rhs_base +
              ".coefficient: biharmonic/mobility coefficient must be finite and non-negative");
        }
        if (c.hasFactor()) {
          const double f2 = resolveScalarRef(c.factor(), data->parameters,
                                             seen_fields, rhs_base + ".kappa");
          if (!std::isfinite(f2) || f2 < kZero) {
            throw std::invalid_argument(
                rhs_base + ".kappa: must be finite and non-negative");
          }
          if (f2 != rf.gradient_coeff &&
              (!data->bulk_laws.empty() || rf.gradient_coeff != kZero ||
               declared_grad_kappa.count(slot) != 0)) {
            throw std::invalid_argument(
                rhs_base + ".kappa: conflicts with resolved gradient energy for '" +
                rf.name + "'");
          }
          raw_b = cleanZero(raw_b * f2);
        }
        const double eff_b = cleanZero(c.sign() * raw_b);
        if (!std::isfinite(eff_b) || eff_b < kZero) {
          throw std::invalid_argument(
              rhs_base +
              ".coefficient: effective biharmonic coefficient must be finite and non-negative");
        }
        const double norm_b = cleanZero(eff_b / time_coeff);
        if (!std::isfinite(norm_b)) {
          throw std::invalid_argument(
              rhs_base + ".coefficient: normalized biharmonic coefficient is not finite");
        }
        rc.coefficient = eff_b;
        rc.normalized_coefficient = norm_b;
        req.linear_coeff_k4 = cleanZero(req.linear_coeff_k4 - norm_b);
        read_field_set.insert(rf.name);
        req.rhs.push_back(std::move(rc));
      } else if (c.kind() == ContributionKind::ScaledLaplacian) {
        const double raw_a =
            resolveScalarRef(c.coefficient(), data->parameters, seen_fields,
                             rhs_base + ".coefficient");
        const double eff_a = cleanZero(c.sign() * raw_a);
        if (!std::isfinite(eff_a)) {
          throw std::invalid_argument(
              rhs_base + ".coefficient: scale must be finite");
        }
        const double k2_factor = cleanZero(-eff_a / time_coeff);
        if (!std::isfinite(k2_factor)) {
          throw std::invalid_argument(
              rhs_base + ".coefficient: normalized k2 factor is not finite");
        }
        detail::BoundScalarExprPod bound = bind_scalar_expr(c, rhs_base, rc);
        rc.coefficient = eff_a;
        rc.normalized_coefficient = k2_factor;
        if (eff_a != kZero) {
          detail::LocalReactionPod pod{};
          pod.target_slot = slot;
          pod.eval_kind = detail::LocalTermEvalKind::ScalarExpr;
          pod.scale = kOne;
          pod.expr = bound;
          append_to_group(MultiplierKind::ScaledLaplacian, kZero, k2_factor,
                          pod, static_cast<int>(rhs_j), rhs_base);
        }
        req.rhs.push_back(std::move(rc));
      } else if (c.kind() == ContributionKind::BulkDerivative) {
        if (raw_eq.balance() == BalanceClass::Closed) {
          throw std::invalid_argument(
              rhs_base +
              ": bulk derivative term is incompatible with explicit closed balance");
        }
        const auto [law_idx, arg_idx] = lookup_bulk_arg(rhs_base);
        const auto& rlaw =
            data->resolved_bulk_energies[static_cast<std::size_t>(law_idx)];
        const double raw_s =
            resolveScalarRef(c.coefficient(), data->parameters, seen_fields,
                             rhs_base + ".coefficient");
        const double eff_s = cleanZero(c.sign() * raw_s);
        if (!std::isfinite(eff_s)) {
          throw std::invalid_argument(
              rhs_base + ".coefficient: scale must be finite");
        }
        const double norm_s = cleanZero(eff_s / time_coeff);
        if (!std::isfinite(norm_s)) {
          throw std::invalid_argument(
              rhs_base + ".coefficient: normalized scale is not finite");
        }
        rc.coefficient = eff_s;
        rc.normalized_coefficient = norm_s;
        rc.bulk_law_id = rlaw.id;
        rc.bulk_law_version = rlaw.version;
        rc.var_field = c.varField();
        rc.field_deps = rlaw.fields;
        rc.field_dep_slots = rlaw.field_slots;
        for (const auto& dep_name : rlaw.fields) {
          read_field_set.insert(dep_name);
        }
        if (eff_s != kZero) {
          detail::LocalReactionPod pod{};
          pod.target_slot = slot;
          pod.eval_kind = detail::LocalTermEvalKind::BulkDerivative;
          pod.bulk_law_idx = law_idx;
          pod.bulk_arg_idx = arg_idx;
          pod.scale = norm_s;
          append_to_group(MultiplierKind::Identity, kOne, kZero, pod,
                          static_cast<int>(rhs_j), rhs_base);
        }
        has_bulk_deriv = true;
        req.rhs.push_back(std::move(rc));
      } else if (c.kind() == ContributionKind::ScaledLaplacianBulkDerivative) {
        const auto [law_idx, arg_idx] = lookup_bulk_arg(rhs_base);
        const auto& rlaw =
            data->resolved_bulk_energies[static_cast<std::size_t>(law_idx)];
        const double raw_a =
            resolveScalarRef(c.coefficient(), data->parameters, seen_fields,
                             rhs_base + ".coefficient");
        const double eff_a = cleanZero(c.sign() * raw_a);
        if (!std::isfinite(eff_a)) {
          throw std::invalid_argument(
              rhs_base + ".coefficient: scale must be finite");
        }
        const double k2_factor = cleanZero(-eff_a / time_coeff);
        if (!std::isfinite(k2_factor)) {
          throw std::invalid_argument(
              rhs_base + ".coefficient: normalized k2 factor is not finite");
        }
        rc.coefficient = eff_a;
        rc.normalized_coefficient = k2_factor;
        rc.bulk_law_id = rlaw.id;
        rc.bulk_law_version = rlaw.version;
        rc.var_field = c.varField();
        rc.field_deps = rlaw.fields;
        rc.field_dep_slots = rlaw.field_slots;
        for (const auto& dep_name : rlaw.fields) {
          read_field_set.insert(dep_name);
        }
        if (eff_a != kZero) {
          detail::LocalReactionPod pod{};
          pod.target_slot = slot;
          pod.eval_kind = detail::LocalTermEvalKind::BulkDerivative;
          pod.bulk_law_idx = law_idx;
          pod.bulk_arg_idx = arg_idx;
          pod.scale = kOne;
          append_to_group(MultiplierKind::ScaledLaplacian, kZero, k2_factor,
                          pod, static_cast<int>(rhs_j), rhs_base);
        }
        req.rhs.push_back(std::move(rc));
      } else if (c.kind() == ContributionKind::GrandPotentialPhase) {
        if (raw_eq.balance() == BalanceClass::Closed) {
          throw std::invalid_argument(
              rhs_base +
              ": GP phase driving term is incompatible with explicit closed balance");
        }
        const auto [law_idx, mu_slot] = bind_gp(rhs_base);
        const auto& rlaw =
            data->resolved_bulk_energies[static_cast<std::size_t>(law_idx)];
        int op_arg = -1;
        for (std::size_t fi = 0; fi + 1 < rlaw.field_slots.size(); ++fi) {
          if (slot == rlaw.field_slots[fi]) {
            op_arg = static_cast<int>(fi);
            break;
          }
        }
        if (op_arg < 0) {
          throw std::invalid_argument(
              rhs_base + ": GP phase term must target a law order parameter");
        }
        const double raw_s =
            resolveScalarRef(c.coefficient(), data->parameters, seen_fields,
                             rhs_base + ".coefficient");
        if (!std::isfinite(raw_s) || raw_s < kZero) {
          throw std::invalid_argument(
              rhs_base + ".coefficient: mobility must be finite and non-negative");
        }
        const double eff_s = cleanZero(c.sign() * raw_s);
        const double norm_s = cleanZero(eff_s / time_coeff);
        if (!std::isfinite(norm_s)) {
          throw std::invalid_argument(
              rhs_base + ".coefficient: normalized scale is not finite");
        }
        rc.coefficient = eff_s;
        rc.normalized_coefficient = norm_s;
        if (eff_s != kZero) {
          detail::LocalReactionPod pod{};
          pod.target_slot = slot;
          pod.eval_kind = detail::LocalTermEvalKind::GrandPotentialPhase;
          pod.bulk_law_idx = law_idx;
          pod.bulk_arg_idx = op_arg;
          pod.mu_slot = mu_slot;
          const auto& law_pod =
              data->bulk_laws[static_cast<std::size_t>(law_idx)];
          pod.sum_slot = law_pod.gp_sum_slot;
          pod.omega_slot = law_pod.gp_omega_slot;
          if (rlaw.field_slots.size() > 2 &&
              (pod.sum_slot < 0 || pod.omega_slot < 0)) {
            throw std::invalid_argument(
                rhs_base +
                ": multi-OP GP requires shared denominator and weighted-omega derived laws");
          }
          pod.scale = norm_s;
          pod.expr.n_vars = pod.sum_slot >= 0 ? 3 : 1;
          pod.expr.field_idx[0] = mu_slot;
          if (pod.sum_slot >= 0) {
            pod.expr.field_idx[1] = pod.sum_slot;
            pod.expr.field_idx[2] = pod.omega_slot;
          }
          append_to_group(MultiplierKind::Identity, kOne, kZero, pod,
                          static_cast<int>(rhs_j), rhs_base);
        }
        has_bulk_deriv = true;
        req.rhs.push_back(std::move(rc));
      } else if (c.kind() == ContributionKind::GrandPotentialComposition) {
        if (has_gp_composition) {
          throw std::invalid_argument(
              rhs_base + ": duplicate GP composition term for target '" +
                  rf.name + "'");
        }
        if (c.sign() != kOne) {
          throw std::invalid_argument(
              rhs_base + ": GP composition requires a positive conservative term");
        }
        const auto [law_idx, mu_slot] = bind_gp(rhs_base);
        const auto& rlaw =
            data->resolved_bulk_energies[static_cast<std::size_t>(law_idx)];
        if (slot != rlaw.field_slots.back()) {
          throw std::invalid_argument(
              rhs_base + ": GP composition term must target the law composition field");
        }
        const double raw_m =
            resolveScalarRef(c.coefficient(), data->parameters, seen_fields,
                             rhs_base + ".coefficient");
        const double raw_reference =
            resolveScalarRef(c.factor(), data->parameters, seen_fields,
                             rhs_base + ".reference");
        if (!std::isfinite(raw_m) || raw_m < kZero ||
            !std::isfinite(raw_reference) || raw_reference < kZero) {
          throw std::invalid_argument(
              rhs_base + ": mobility and reference must be finite and non-negative");
        }
        const double k2_factor = cleanZero(-kOne / time_coeff);
        const double normalized_reference = cleanZero(raw_reference / time_coeff);
        if (!std::isfinite(k2_factor) || !std::isfinite(normalized_reference)) {
          throw std::invalid_argument(
              rhs_base + ": normalized GP composition coefficients are not finite");
        }
        auto& law_pod = data->bulk_laws[static_cast<std::size_t>(law_idx)];
        law_pod.gp_variable_mobility = false;
        law_pod.gp_alpha_mobility = raw_m;
        law_pod.gp_beta_mobility = raw_m;
        gp_variable_composition = false;
        rc.coefficient = cleanZero(raw_m);
        rc.normalized_coefficient = k2_factor;
        rc.reference = cleanZero(raw_reference);
        rc.normalized_reference = normalized_reference;
        if (raw_m != kZero || raw_reference != kZero) {
          detail::LocalReactionPod pod{};
          pod.target_slot = slot;
          pod.eval_kind = detail::LocalTermEvalKind::GrandPotentialComposition;
          pod.bulk_law_idx = law_idx;
          pod.mu_slot = mu_slot;
          pod.mobility = raw_m;
          pod.reference = raw_reference;
          pod.scale = kOne;
          pod.expr.n_vars = 1;
          pod.expr.field_idx[0] = mu_slot;
          append_to_group(MultiplierKind::ScaledLaplacian, kZero, k2_factor,
                          pod, static_cast<int>(rhs_j), rhs_base);
        }
        has_gp_composition = true;
        gp_composition_reference = raw_reference;
        req.rhs.push_back(std::move(rc));
      } else if (c.kind() == ContributionKind::GrandPotentialVariableComposition) {
        if (has_gp_composition) {
          throw std::invalid_argument(
              rhs_base + ": duplicate GP composition term for target '" +
              rf.name + "'");
        }
        if (c.sign() != kOne) {
          throw std::invalid_argument(
              rhs_base + ": variable GP composition requires a positive conservative term");
        }
        const auto [law_idx, mu_slot] = bind_gp(rhs_base);
        const auto& rlaw =
            data->resolved_bulk_energies[static_cast<std::size_t>(law_idx)];
        if (rlaw.field_slots.size() != 2 || rlaw.gp_phases.size() != 2) {
          throw std::invalid_argument(
              rhs_base +
              ": variable GP mobility requires two phases and one order parameter");
        }
        const int comp_slot = rlaw.field_slots.back();
        const int phi_slot = rlaw.field_slots[0];
        if (slot != comp_slot) {
          throw std::invalid_argument(
              rhs_base +
              ": variable GP composition term must target the law composition field");
        }
        const double raw_alpha =
            resolveScalarRef(c.alphaMobility(), data->parameters, seen_fields,
                             rhs_base + ".alphaMobility");
        const double raw_beta =
            resolveScalarRef(c.coefficient(), data->parameters, seen_fields,
                             rhs_base + ".coefficient");
        const double raw_reference =
            resolveScalarRef(c.factor(), data->parameters, seen_fields,
                             rhs_base + ".reference");
        if (!std::isfinite(raw_alpha) || raw_alpha < kZero ||
            !std::isfinite(raw_beta) || raw_beta < kZero ||
            !std::isfinite(raw_reference) || raw_reference < kZero) {
          throw std::invalid_argument(
              rhs_base +
              ": endpoint mobilities and reference must be finite and non-negative");
        }
        const double scale = cleanZero(c.sign() / time_coeff);
        const double normalized_reference =
            cleanZero(raw_reference / time_coeff);
        if (!std::isfinite(scale) || !std::isfinite(normalized_reference)) {
          throw std::invalid_argument(
              rhs_base + ": normalized variable GP coefficients are not finite");
        }
        rc.coefficient = cleanZero(raw_beta);
        rc.alpha_mobility = cleanZero(raw_alpha);
        rc.normalized_coefficient = scale;
        rc.reference = cleanZero(raw_reference);
        rc.normalized_reference = normalized_reference;
        rc.transport_input = rlaw.fields.back();

        detail::BoundScalarExprPod mu_dependency{};
        mu_dependency.n_vars = 1;
        mu_dependency.field_idx[0] = mu_slot;
        require_stage_derived(mu_dependency);
        auto& law_pod = data->bulk_laws[static_cast<std::size_t>(law_idx)];
        law_pod.gp_variable_mobility = true;
        law_pod.gp_alpha_mobility = raw_alpha;
        law_pod.gp_beta_mobility = raw_beta;
        gp_variable_composition = true;

        const auto append_flux = [&](int input_slot,
                                     detail::TransportEvalKind eval_kind,
                                     bool assign) {
          detail::TransportPod pod{};
          pod.target_slot = slot;
          pod.input_slot = input_slot;
          pod.assign = assign;
          pod.scale = scale;
          pod.eval_kind = eval_kind;
          pod.bulk_law_idx = law_idx;
          pod.mu_slot = mu_slot;
          pod.alpha_mobility = raw_alpha;
          pod.beta_mobility = raw_beta;
          data->transport_terms.push_back(pod);
          data->fields[static_cast<std::size_t>(input_slot)].needs_gradient = true;
        };
        append_flux(comp_slot,
                    detail::TransportEvalKind::GrandPotentialCompositionGradient,
                    !data->fields[static_cast<std::size_t>(slot)].has_flux);
        data->fields[static_cast<std::size_t>(slot)].has_flux = true;
        append_flux(phi_slot, detail::TransportEvalKind::GrandPotentialPhaseGradient,
                    false);
        data->transport_reference[slot] =
            cleanZero(data->transport_reference[slot] + normalized_reference);
        req.linear_coeff_k2 =
            cleanZero(req.linear_coeff_k2 - normalized_reference);
        has_gp_composition = true;
        gp_composition_reference = raw_reference;
        req.rhs.push_back(std::move(rc));
      } else if (c.kind() == ContributionKind::LocalReaction) {
        if (raw_eq.balance() == BalanceClass::Closed) {
          throw std::invalid_argument(
              rhs_base +
              ": local reaction is incompatible with explicit closed balance");
        }
        detail::BoundScalarExprPod bound = bind_scalar_expr(c, rhs_base, rc);
        const double scale = cleanZero(c.sign() / time_coeff);
        if (!std::isfinite(scale)) {
          throw std::invalid_argument(
              rhs_base + ".coefficient: normalized scale is not finite");
        }
        rc.normalized_coefficient = scale;

        detail::LocalReactionPod rx_pod{};
        rx_pod.target_slot = slot;
        rx_pod.eval_kind = detail::LocalTermEvalKind::ScalarExpr;
        rx_pod.scale = scale;
        rx_pod.expr = bound;
        append_to_group(MultiplierKind::Identity, kOne, kZero, rx_pod,
                        static_cast<int>(rhs_j), rhs_base);
        has_reaction = true;
        req.rhs.push_back(std::move(rc));
      } else {
        throw std::invalid_argument(rhs_base + ": unsupported contribution kind");
      }
    }

    if (has_gp_composition) {
      const double expected_reference =
          cleanZero(gp_composition_reference / time_coeff);
      const double expected_linear = -expected_reference;
      if (req.linear_coeff_k2 != expected_linear) {
        throw std::invalid_argument(
            eq_base + ": GP composition reference must match its resolved linear split");
      }
      if (!gp_variable_composition &&
          (self_diffusion_count != 1 ||
           self_diffusion_k2 != expected_reference ||
           data->transport_reference[slot] != kZero)) {
        throw std::invalid_argument(
            eq_base +
            ": constant GP composition requires one dedicated selfDiffusion and no transport reference");
      }
      if (gp_variable_composition &&
          data->transport_reference[slot] != expected_reference) {
        throw std::invalid_argument(
            eq_base + ": variable GP composition has an inconsistent transport reference");
      }
    }

    if (raw_eq.balance() == BalanceClass::Auto) {
      if (has_reaction) {
        req.balance = BalanceClass::Driven;
      } else if (has_bulk_deriv) {
        req.balance = BalanceClass::Unspecified;
      } else {
        req.balance = BalanceClass::Closed;
      }
    } else {
      req.balance = raw_eq.balance();
    }

    lp.coeff_k2 = cleanZero(req.linear_coeff_k2);
    lp.coeff_k4 = cleanZero(req.linear_coeff_k4);

    data->slot_group_offset[slot] = static_cast<int>(data->reaction_groups.size());
    data->slot_group_count[slot] = static_cast<int>(target_groups.size());
    for (std::size_t g = 0; g < target_groups.size(); ++g) {
      auto& gp = target_groups[g];
      const auto& indices = target_group_infos[g].rhs_indices;
      const auto& first = rhs[indices.front()];
      // The target, time coefficient and parameter environment are shared.
      // Require identical bindings, not just the same spectral multiplier.
      gp.repeated_reaction = indices.size() > 1 && first.kind() == ContributionKind::LocalReaction &&
          std::all_of(indices.begin() + 1, indices.end(), [&](int i) {
            const auto& term = rhs[i];
            return term.kind() == first.kind() && term.sign() == first.sign() &&
                   term.expr() == first.expr() && term.deps() == first.deps();
          });
      data->reaction_groups.push_back(gp);
      for (int t = 0; t < gp.n_terms; ++t) {
        require_stage_derived(gp.terms[t].expr);
      }
    }
    req.density_groups = std::move(target_group_infos);

    data->slot_to_eq_index[static_cast<std::size_t>(slot)] =
        static_cast<int>(data->equations.size());
    data->equations.push_back(std::move(req));
    data->write_fields.push_back(rf.name);
  }

  // Prove only the exact constant-mobility AC/CH structure for the full energy.
  // Each evolved target must differentiate its unique bulk law with respect to
  // itself and have the matching gradient term. Frozen arguments do not evolve.
  // This is a continuous energy statement, not a time-step monotonicity bound.
  const bool has_bulk_energy = !data->resolved_bulk_energies.empty();
  std::map<int, std::string> target_laws;
  bool proves_dissipation = has_bulk_energy;
  for (const auto& law : data->resolved_bulk_energies) {
    for (const int slot : law.field_slots) {
      if (!data->fields[static_cast<std::size_t>(slot)].isFrozen() &&
          !target_laws.emplace(slot, law.id).second) {
        proves_dissipation = false;
      }
    }
  }
  for (const auto& eq : data->equations) {
    const auto law = target_laws.find(eq.target_slot);
    if (eq.rhs.size() != 2 || law == target_laws.end() ||
        eq.balance == BalanceClass::Driven) {
      proves_dissipation = false;
      break;
    }
    const auto& field = data->fields[static_cast<std::size_t>(eq.target_slot)];
    const bool ac = field.layout == FieldLayout::Nonconserved;
    const auto gradient_kind =
        ac ? ContributionKind::SelfDiffusion : ContributionKind::DissipativeBiharmonic;
    const auto derivative_kind =
        ac ? ContributionKind::BulkDerivative : ContributionKind::ScaledLaplacianBulkDerivative;
    const auto& gradient = eq.rhs[eq.rhs[0].kind == gradient_kind ? 0 : 1];
    const auto& derivative = eq.rhs[eq.rhs[0].kind == gradient_kind ? 1 : 0];
    const double mobility = ac ? -derivative.coefficient : derivative.coefficient;
    const double gradient_rate = mobility * field.gradient_coeff;
    if (gradient.kind != gradient_kind || derivative.kind != derivative_kind ||
        derivative.var_field != eq.target || derivative.bulk_law_id != law->second ||
        mobility < kZero || gradient.coefficient != gradient_rate ||
        (mobility > kZero && derivative.normalized_coefficient == kZero) ||
        (mobility > kZero && field.gradient_coeff > kZero &&
         gradient.normalized_coefficient == kZero)) {
      proves_dissipation = false;
      break;
    }
  }

  if (!system.hasExplicitEnergyPolicy()) {
    data->energy_policy = EnergyPolicy::None;
    if (has_bulk_energy) {
      data->energy_policy = proves_dissipation ? EnergyPolicy::Dissipation
                                              : EnergyPolicy::Diagnostic;
    }
  } else if (data->energy_policy != EnergyPolicy::None && !has_bulk_energy) {
    throw std::invalid_argument(
        "energyPolicy: a non-None policy requires a bulk energy law");
  } else if (data->energy_policy == EnergyPolicy::Dissipation && !proves_dissipation) {
    throw std::invalid_argument(
        "energyPolicy: Dissipation policy is incompatible with the resolved "
        "equations; expected matching constant-mobility AC/CH energy terms");
  }

  for (const auto& rf : data->fields) {
    if (read_field_set.find(rf.name) != read_field_set.end()) {
      data->read_fields.push_back(rf.name);
    }
  }

  data->exec_caps.host_supported = true;
  data->exec_caps.device_portable = true;
  data->exec_caps.device_compiled = deviceExecutionCompiled();
  data->exec_caps.device_refusal_reason =
      data->exec_caps.device_compiled
          ? ""
          : "ExecutionKind::Device requires ALOUETTE_WITH_GPU=ON";

  data->physics_definition = buildPhysicsDefinition(*data);
  data->fingerprint = physicsFingerprint(data->physics_definition);
  return ResolvedSystem(std::move(data));
}

// ---- verifyCollectiveAgreement ---------------------------------------------

void verifyCollectiveAgreement(const ResolvedSystem& resolved, void* mpi_comm) {
  void* opaque_comm = (mpi_comm != nullptr) ? mpi_comm : Runtime::mpiComm();
  if (opaque_comm == nullptr) {
    throw std::invalid_argument(
        "verifyCollectiveAgreement: MPI communicator is null");
  }
  MPI_Comm comm =
      reinterpret_cast<MPI_Comm>(opaque_comm);  // MPI_Comm handle as void*

  const std::string& local_def = resolved.physicsDefinition();
  const bool fits = local_def.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max());
  const auto count_error = core::collectiveFailure(
      fits, fits ? "" : "physics definition exceeds MPI count limit", opaque_comm);
  if (!count_error.empty()) {
    throw std::invalid_argument("verifyCollectiveAgreement: " + count_error);
  }

  int root_len = static_cast<int>(local_def.size());
  MPI_Bcast(&root_len, 1, MPI_INT, 0, comm);

  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  std::string root_def;
  core::collectiveGuard(opaque_comm, "verifyCollectiveAgreement buffer", [&] {
    if (rank == 0) {
      root_def = local_def;
    } else {
      root_def.resize(static_cast<std::size_t>(root_len));
    }
  });
  if (root_len > 0) {
    MPI_Bcast(root_def.data(), root_len, MPI_CHAR, 0, comm);
  }

  const bool local_ok = (local_def == root_def);
  const std::string failure = core::collectiveFailure(
      local_ok,
      local_ok ? ""
               : "resolved physics definition differs from rank 0 "
                 "(local " +
                     resolved.fingerprint() + ")",
      opaque_comm);
  if (!failure.empty()) {
    throw std::invalid_argument("verifyCollectiveAgreement: " + failure);
  }
}

}  // namespace alouette
