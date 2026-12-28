// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file Runtime.cxx
 * \brief Strict versioned runtime equation JSON converter, normalizer, and
 *        execution-plan reporter (composable equations, P8a).
 * \author Tommaso Barani
 */

#include "alouette/equations/Runtime.h"

#include "alouette/equations/Recipes.h"
#include "core/StrictJson.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace {

using nlohmann::json;

constexpr double kZero = 0.0;
constexpr double kOne = 1.0;

/// Throw a std::invalid_argument with a resolve()-style structured path.
[[noreturn]] void fail(const std::string& path, const std::string& message) {
  throw std::invalid_argument(path + ": " + message);
}

double cleanZero(double value) noexcept {
  return (value == kZero) ? kZero : value;
}

// ---- identifiers (mirrors the resolver's rules) -----------------------------

bool isBuiltinFunction(const std::string& ident) {
  static const std::set<std::string> kBuiltins = {
      "sin", "cos",   "tanh", "exp", "log", "sqrt", "abs", "min",
      "max", "hypot", "clamp", "h3", "h5",  "g",    "mix"};
  return kBuiltins.find(ident) != kBuiltins.end();
}

void requireIdentifier(const std::string& name, const std::string& path) {
  if (name.empty()) {
    fail(path, "identifier must not be empty");
  }
  const unsigned char first = static_cast<unsigned char>(name[0]);
  if (!(std::isalpha(first) || name[0] == '_')) {
    fail(path, "invalid identifier '" + name + "'");
  }
  for (std::size_t i = 1; i < name.size(); ++i) {
    const unsigned char ch = static_cast<unsigned char>(name[i]);
    if (!(std::isalnum(ch) || name[i] == '_')) {
      fail(path, "invalid identifier '" + name + "'");
    }
  }
  if (isBuiltinFunction(name)) {
    fail(path, "identifier '" + name + "' collides with a ScalarExpr built-in");
  }
}

// ---- JSON helpers -----------------------------------------------------------

const json* findMember(const json& obj, const char* key) {
  const auto it = obj.find(key);
  return it == obj.end() ? nullptr : &it.value();
}

const json& requireMember(const json& obj, const char* key, const std::string& path) {
  const auto it = obj.find(key);
  if (it == obj.end()) {
    fail(path, "required key '" + std::string(key) + "' is missing");
  }
  return it.value();
}

void rejectUnknownKeys(const json& obj, std::initializer_list<const char*> allowed,
                       const std::string& path) {
  for (const auto& item : obj.items()) {
    bool known = false;
    for (const char* candidate : allowed) {
      if (item.key() == candidate) {
        known = true;
        break;
      }
    }
    if (!known) {
      fail(path, "unknown key '" + item.key() + "'");
    }
  }
}

std::string requireStringMember(const json& obj, const char* key, const std::string& path) {
  const json& value = requireMember(obj, key, path);
  if (!value.is_string()) {
    fail(path + "." + key, "must be a string");
  }
  return value.get<std::string>();
}

std::string requireNonEmptyStringMember(const json& obj, const char* key,
                                        const std::string& path) {
  const std::string value = requireStringMember(obj, key, path);
  if (value.empty()) {
    fail(path + "." + key, "must not be empty");
  }
  return value;
}

double requireFiniteNumber(const json& value, const std::string& path) {
  if (!value.is_number()) {
    fail(path, "must be a number");
  }
  const double number = value.get<double>();
  if (!std::isfinite(number)) {
    fail(path, "must be finite");
  }
  return cleanZero(number);
}

// ---- name tables ------------------------------------------------------------

const char* layoutName(FieldLayout layout) noexcept {
  return layout == FieldLayout::Conserved ? "conserved" : "nonconserved";
}

const char* roleName(FieldRole role) noexcept {
  return role == FieldRole::Input ? "input" : "evolved";
}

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

const char* multiplierName(MultiplierKind kind) noexcept {
  return kind == MultiplierKind::ScaledLaplacian ? "scaled_laplacian" : "identity";
}

const char* interpolationName(GrandPotentialInterpolation interpolation) noexcept {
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

/// Runtime-syntax contribution kind names (differ from canonical identity names).
const char* runtimeContributionKindName(ContributionKind kind) noexcept {
  switch (kind) {
    case ContributionKind::SelfDiffusion:
      return "self_diffusion";
    case ContributionKind::LocalReaction:
      return "reaction";
    case ContributionKind::DissipativeBiharmonic:
      return "biharmonic";
    case ContributionKind::ScaledLaplacian:
      return "scaled_laplacian";
    case ContributionKind::BulkDerivative:
      return "bulk_derivative";
    case ContributionKind::ScaledLaplacianBulkDerivative:
      return "scaled_laplacian_bulk_derivative";
    case ContributionKind::ConservativeTransport:
      return "transport";
    case ContributionKind::GrandPotentialPhase:
      return "grand_potential_phase";
    case ContributionKind::GrandPotentialComposition:
      return "grand_potential_composition";
    case ContributionKind::GrandPotentialVariableComposition:
      return "grand_potential_variable_composition";
  }
  return "unknown";
}

/// Canonical equation_system_v1 contribution kind names (plan report).
const char* canonicalContributionKindName(ContributionKind kind) noexcept {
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

const char* runtimeBulkLawKindName(BulkEnergyKind kind) noexcept {
  switch (kind) {
    case BulkEnergyKind::DoubleWellZeroOne:
      return "double_well_zero_one";
    case BulkEnergyKind::DoubleWellSymmetric:
      return "symmetric_double_well";
    case BulkEnergyKind::MultiPhaseBarrier:
      return "multi_phase_barrier";
    case BulkEnergyKind::GrandPotentialParabolic:
      return "grand_potential_parabolic";
  }
  return "unknown";
}

const char* canonicalBulkLawKindName(BulkEnergyKind kind) noexcept {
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

// ---- enum parsers -----------------------------------------------------------

FieldLayout parseLayout(const std::string& text, const std::string& path) {
  if (text == "nonconserved") {
    return FieldLayout::Nonconserved;
  }
  if (text == "conserved") {
    return FieldLayout::Conserved;
  }
  fail(path, "unknown layout '" + text + "' (expected \"nonconserved\" or \"conserved\")");
}

FieldRole parseRole(const std::string& text, const std::string& path) {
  if (text == "evolved") {
    return FieldRole::Evolved;
  }
  if (text == "input") {
    return FieldRole::Input;
  }
  fail(path, "unknown role '" + text + "' (expected \"evolved\" or \"input\")");
}

BalanceClass parseBalance(const std::string& text, const std::string& path) {
  if (text == "auto") {
    return BalanceClass::Auto;
  }
  if (text == "closed") {
    return BalanceClass::Closed;
  }
  if (text == "driven") {
    return BalanceClass::Driven;
  }
  fail(path, "unknown balance '" + text + "' (expected \"auto\", \"closed\" or \"driven\")");
}

EnergyPolicy parseEnergyPolicy(const std::string& text, const std::string& path) {
  if (text == "none") {
    return EnergyPolicy::None;
  }
  if (text == "diagnostic") {
    return EnergyPolicy::Diagnostic;
  }
  if (text == "dissipation") {
    return EnergyPolicy::Dissipation;
  }
  fail(path, "unknown energy policy '" + text +
                 "' (expected \"none\", \"diagnostic\" or \"dissipation\")");
}

// ---- scalar references ------------------------------------------------------

/// Declared names a scalar reference or dependency may bind against.
struct NameEnv {
  std::map<std::string, double> parameters;
  std::set<std::string> fields;
  std::set<std::string> derived;
};

ScalarRef parseScalarRef(const json& value, const std::string& path, const NameEnv& env) {
  if (value.is_number()) {
    return ScalarRef(requireFiniteNumber(value, path));
  }
  if (value.is_string()) {
    const std::string name = value.get<std::string>();
    if (env.fields.find(name) != env.fields.end()) {
      fail(path, "field-dependent/variable coefficient '" + name +
                     "' is unsupported on constant-coefficient operator");
    }
    if (env.parameters.find(name) == env.parameters.end()) {
      fail(path, "unknown parameter '" + name + "'");
    }
    return ScalarRef::parameter(name);
  }
  fail(path, "must be a number or a parameter name string");
}

json scalarRefJson(const ScalarRef& ref) {
  if (ref.isParameter()) {
    return json(ref.parameterName());
  }
  return json(cleanZero(ref.literalValue()));
}

// ---- bulk laws --------------------------------------------------------------

/// Raw parsed law components; the registry assigns the final id before building.
struct LawSpec {
  BulkEnergyKind kind{BulkEnergyKind::DoubleWellZeroOne};
  std::vector<std::string> fields;
  ScalarRef scale{kOne};
  ScalarRef gamma{1.5};
  std::string id;
  bool id_explicit{false};
  std::string content_key;
};

struct ParsedLaw {
  BulkEnergyLaw law;
  std::string id;
  bool id_explicit{false};
  bool is_inline{false};
};

BulkEnergyLaw buildLaw(const LawSpec& spec, const std::string& id) {
  switch (spec.kind) {
    case BulkEnergyKind::DoubleWellZeroOne:
      return doubleWellZeroOne(id, spec.fields[0], spec.scale);
    case BulkEnergyKind::DoubleWellSymmetric:
      return doubleWellSymmetric(id, spec.fields[0], spec.scale);
    case BulkEnergyKind::MultiPhaseBarrier:
      return multiPhaseBarrier(id, spec.fields, spec.scale, spec.gamma);
    case BulkEnergyKind::GrandPotentialParabolic:
      throw std::logic_error("runtime equation converter: gated law kind reached build");
  }
  throw std::logic_error("runtime equation converter: unreachable law kind");
}

LawSpec parseLawSpec(const json& obj, const std::string& path, const NameEnv& env,
                     bool top_level, const std::string& default_field) {
  if (!obj.is_object()) {
    fail(path, "must be an object");
  }
  const std::string kind = requireStringMember(obj, "kind", path);
  LawSpec spec;
  bool multi_field = false;
  if (kind == "double_well_zero_one") {
    spec.kind = BulkEnergyKind::DoubleWellZeroOne;
  } else if (kind == "symmetric_double_well") {
    spec.kind = BulkEnergyKind::DoubleWellSymmetric;
  } else if (kind == "multi_phase_barrier") {
    spec.kind = BulkEnergyKind::MultiPhaseBarrier;
    multi_field = true;
  } else if (kind == "grand_potential_parabolic") {
    fail(path + ".kind",
         "law kind 'grand_potential_parabolic' is not exposed by runtime equation "
         "syntax v1; assemble GP systems with the C++ grandPotential recipe");
  } else if (kind == "double_well_symmetric") {
    fail(path + ".kind",
         "unknown law kind 'double_well_symmetric'; the runtime name is "
         "'symmetric_double_well'");
  } else {
    fail(path + ".kind", "unknown law kind '" + kind + "'");
  }

  if (multi_field) {
    rejectUnknownKeys(obj, {"kind", "id", "fields", "scale", "gamma"}, path);
  } else {
    rejectUnknownKeys(obj, {"kind", "id", "field", "scale"}, path);
  }

  if (const json* id = findMember(obj, "id")) {
    if (!id->is_string()) {
      fail(path + ".id", "must be a string");
    }
    spec.id = id->get<std::string>();
    requireIdentifier(spec.id, path + ".id");
    spec.id_explicit = true;
  } else if (top_level) {
    fail(path, "required key 'id' is missing");
  }

  if (multi_field) {
    const json& fields_json = requireMember(obj, "fields", path);
    if (!fields_json.is_array()) {
      fail(path + ".fields", "must be an array");
    }
    if (fields_json.empty() ||
        fields_json.size() > static_cast<std::size_t>(kMaxBulkLawFields)) {
      fail(path + ".fields",
           "must list 1.." + std::to_string(kMaxBulkLawFields) + " distinct fields");
    }
    for (std::size_t i = 0; i < fields_json.size(); ++i) {
      const std::string item_path = path + ".fields[" + std::to_string(i) + "]";
      if (!fields_json[i].is_string()) {
        fail(item_path, "must be a string");
      }
      const std::string name = fields_json[i].get<std::string>();
      requireIdentifier(name, item_path);
      if (env.fields.find(name) == env.fields.end()) {
        fail(item_path, "unknown field '" + name + "'");
      }
      if (std::find(spec.fields.begin(), spec.fields.end(), name) != spec.fields.end()) {
        fail(item_path, "duplicate field '" + name + "'");
      }
      spec.fields.push_back(name);
    }
    if (const json* gamma = findMember(obj, "gamma")) {
      spec.gamma = parseScalarRef(*gamma, path + ".gamma", env);
    }
  } else {
    std::string field;
    if (const json* declared = findMember(obj, "field")) {
      if (!declared->is_string()) {
        fail(path + ".field", "must be a string");
      }
      field = declared->get<std::string>();
      requireIdentifier(field, path + ".field");
    } else if (top_level || default_field.empty()) {
      fail(path, "required key 'field' is missing");
    } else {
      field = default_field;
    }
    if (env.fields.find(field) == env.fields.end()) {
      fail(path + ".field", "unknown field '" + field + "'");
    }
    spec.fields.push_back(field);
  }

  if (const json* scale = findMember(obj, "scale")) {
    spec.scale = parseScalarRef(*scale, path + ".scale", env);
  }

  // Equal current values do not make two independently overridable parameters
  // interchangeable. Preserve their bindings through normalization.
  spec.content_key = json{{"kind", runtimeBulkLawKindName(spec.kind)},
                          {"fields", spec.fields},
                          {"scale", scalarRefJson(spec.scale)},
                          {"gamma", scalarRefJson(spec.gamma)}}
                         .dump();
  return spec;
}

/// Owns law registration order, id uniqueness, and inline dedupe.
class LawRegistry {
 public:
  int registerTopLevel(const LawSpec& spec, const std::string& path) {
    if (id_to_index_.find(spec.id) != id_to_index_.end()) {
      fail(path + ".id", "duplicate bulk law id '" + spec.id + "'");
    }
    return append(spec, spec.id, true, false, path);
  }

  int registerInline(const LawSpec& spec, const std::string& path) {
    if (spec.id_explicit) {
      if (id_to_index_.find(spec.id) != id_to_index_.end()) {
        fail(path + ".id", "duplicate bulk law id '" + spec.id + "'");
      }
      return append(spec, spec.id, true, true, path);
    }
    const auto existing = inline_content_to_index_.find(spec.content_key);
    if (existing != inline_content_to_index_.end()) {
      return existing->second;
    }
    std::string generated = "f_";
    for (std::size_t i = 0; i < spec.fields.size(); ++i) {
      if (i > 0) {
        generated += "_";
      }
      generated += spec.fields[i];
    }
    if (id_to_index_.find(generated) != id_to_index_.end()) {
      fail(path, "generated inline bulk law id '" + generated +
                     "' collides with another law; declare shared laws in top-level "
                     "\"bulkLaws\" with explicit ids or set an explicit \"id\"");
    }
    const int index = append(spec, generated, false, true, path);
    inline_content_to_index_[spec.content_key] = index;
    return index;
  }

  int findRef(const std::string& id, const std::string& path) const {
    const auto it = id_to_index_.find(id);
    if (it == id_to_index_.end()) {
      fail(path, "unknown bulk law '" + id +
                     "' (declare it in top-level \"bulkLaws\" or inline it in an "
                     "earlier term)");
    }
    return it->second;
  }

  const std::vector<ParsedLaw>& laws() const noexcept { return laws_; }

 private:
  int append(const LawSpec& spec, const std::string& id, bool id_explicit, bool is_inline,
             const std::string& path) {
    if (laws_.size() >= static_cast<std::size_t>(kMaxEquationBulkLaws)) {
      fail(path, "exceeds maximum bulk law capacity (" +
                     std::to_string(kMaxEquationBulkLaws) + ")");
    }
    const int index = static_cast<int>(laws_.size());
    laws_.push_back(ParsedLaw{buildLaw(spec, id), id, id_explicit, is_inline});
    id_to_index_[id] = index;
    return index;
  }

  std::vector<ParsedLaw> laws_;
  std::map<std::string, int> id_to_index_;
  std::map<std::string, int> inline_content_to_index_;
};

// ---- terms and equations ----------------------------------------------------

struct ParsedTerm {
  enum class Form { Elementary, CahnHilliard, AllenCahn };
  Form form{Form::Elementary};
  ContributionKind kind{ContributionKind::SelfDiffusion};
  double sign{kOne};
  ScalarRef coefficient{};
  bool has_kappa{false};
  ScalarRef kappa{};
  std::string expr;
  std::vector<std::string> deps;
  std::string input;
  double reference{kZero};
  int law_index{-1};
  std::string bulk_law_id;
  std::string var_field;
  bool bulk_law_is_ref{false};
  std::string bulk_law_ref;
};

struct ParsedEquation {
  std::string target;
  ScalarRef time_coefficient{kOne};
  BalanceClass balance{BalanceClass::Auto};
  std::vector<ParsedTerm> terms;
};

struct ParsedSystem {
  json normalized;
  std::string name;
  std::map<std::string, double> parameters;
  bool energy_policy_explicit{false};
  EnergyPolicy energy_policy{EnergyPolicy::None};
  std::vector<FieldDecl> fields;
  std::map<std::string, std::string> derived;
  std::vector<ParsedLaw> laws;
  std::vector<std::pair<std::string, ScalarRef>> gradient_decls;
  std::vector<ParsedEquation> equations;
};

std::vector<std::string> parseDeps(const json& obj, const std::string& path,
                                   const NameEnv& env) {
  std::vector<std::string> deps;
  const json* declared = findMember(obj, "deps");
  if (declared == nullptr) {
    return deps;
  }
  if (!declared->is_array()) {
    fail(path + ".deps", "must be an array");
  }
  std::set<std::string> seen;
  for (std::size_t i = 0; i < declared->size(); ++i) {
    const std::string item_path = path + ".deps[" + std::to_string(i) + "]";
    if (!(*declared)[i].is_string()) {
      fail(item_path, "must be a string");
    }
    const std::string name = (*declared)[i].get<std::string>();
    requireIdentifier(name, item_path);
    if (!seen.insert(name).second) {
      fail(item_path, "duplicate dependency '" + name + "'");
    }
    if (env.fields.find(name) == env.fields.end() &&
        env.parameters.find(name) == env.parameters.end() &&
        env.derived.find(name) == env.derived.end()) {
      fail(item_path, "unknown dependency '" + name + "'");
    }
    deps.push_back(name);
  }
  if (deps.size() > static_cast<std::size_t>(kMaxEquationExprVars)) {
    fail(path + ".deps", "exceeds maximum expression variables (" +
                             std::to_string(kMaxEquationExprVars) + ")");
  }
  return deps;
}

void parseBulkLawMember(const json& obj, const std::string& path, const NameEnv& env,
                        LawRegistry& registry, const std::string& default_field,
                        ParsedTerm& term) {
  const json& value = requireMember(obj, "bulkLaw", path);
  const std::string law_path = path + ".bulkLaw";
  if (value.is_string()) {
    term.bulk_law_is_ref = true;
    term.bulk_law_ref = value.get<std::string>();
    term.law_index = registry.findRef(term.bulk_law_ref, law_path);
  } else if (value.is_object()) {
    const LawSpec spec = parseLawSpec(value, law_path, env, false, default_field);
    term.law_index = registry.registerInline(spec, law_path);
  } else {
    fail(law_path, "must be a law id string or an inline law object");
  }
  term.bulk_law_id = registry.laws()[static_cast<std::size_t>(term.law_index)].id;
}

ParsedTerm parseTerm(const json& obj, const std::string& path, const NameEnv& env,
                     LawRegistry& registry, const std::string& target,
                     std::vector<std::pair<std::string, ScalarRef>>& gradient_decls) {
  if (!obj.is_object()) {
    fail(path, "must be an object");
  }
  const std::string kind = requireStringMember(obj, "kind", path);
  const std::string kind_path = path + ".kind";

  if (kind == "grand_potential_phase" || kind == "grand_potential_composition" ||
      kind == "grand_potential_variable_composition" || kind == "grand_potential" ||
      kind == "thermal_phase_field") {
    fail(kind_path, "kind '" + kind +
                        "' is not exposed by runtime equation syntax v1; assemble it "
                        "with the C++ equation recipes");
  }
  if (kind == "heat") {
    fail(kind_path, "kind 'heat' does not exist in v1; express heat as timeCoefficient "
                    "(capacity) plus a self_diffusion term (conductivity)");
  }
  if (kind == "reaction_diffusion") {
    fail(kind_path, "kind 'reaction_diffusion' does not exist in v1; combine "
                    "self_diffusion and reaction terms");
  }
  if (kind == "local_reaction") {
    fail(kind_path, "unknown kind 'local_reaction'; the runtime name is 'reaction'");
  }
  if (kind == "conservative_transport") {
    fail(kind_path,
         "unknown kind 'conservative_transport'; the runtime name is 'transport'");
  }
  if (kind == "dissipative_biharmonic") {
    fail(kind_path,
         "unknown kind 'dissipative_biharmonic'; the runtime name is 'biharmonic'");
  }

  ParsedTerm term;
  if (kind == "cahn_hilliard" || kind == "allen_cahn") {
    rejectUnknownKeys(obj, {"kind", "mobility", "kappa", "bulkLaw"}, path);
    term.form = kind == "cahn_hilliard" ? ParsedTerm::Form::CahnHilliard
                                        : ParsedTerm::Form::AllenCahn;
    term.coefficient =
        parseScalarRef(requireMember(obj, "mobility", path), path + ".mobility", env);
    term.kappa = parseScalarRef(requireMember(obj, "kappa", path), path + ".kappa", env);
    term.has_kappa = true;
    parseBulkLawMember(obj, path, env, registry, target, term);
    const auto& law_fields =
        registry.laws()[static_cast<std::size_t>(term.law_index)].law.fields();
    if (std::find(law_fields.begin(), law_fields.end(), target) ==
        law_fields.end()) {
      fail(path + ".bulkLaw", "target field '" + target +
                                  "' does not belong to bulk law '" +
                                  term.bulk_law_id + "'");
    }
    gradient_decls.emplace_back(target, term.kappa);
    return term;
  }

  if (const json* sign = findMember(obj, "sign")) {
    if (!sign->is_number()) {
      fail(path + ".sign", "must be 1 or -1");
    }
    const double value = sign->get<double>();
    if (value != kOne && value != -kOne) {
      fail(path + ".sign", "must be 1 or -1");
    }
    term.sign = value;
  }

  if (kind == "self_diffusion" || kind == "biharmonic") {
    rejectUnknownKeys(obj, {"kind", "sign", "coefficient", "kappa"}, path);
    term.kind = kind == "self_diffusion" ? ContributionKind::SelfDiffusion
                                         : ContributionKind::DissipativeBiharmonic;
    term.coefficient =
        parseScalarRef(requireMember(obj, "coefficient", path), path + ".coefficient", env);
    if (const json* kappa = findMember(obj, "kappa")) {
      term.kappa = parseScalarRef(*kappa, path + ".kappa", env);
      term.has_kappa = true;
    }
  } else if (kind == "reaction") {
    rejectUnknownKeys(obj, {"kind", "sign", "expr", "deps"}, path);
    term.kind = ContributionKind::LocalReaction;
    term.expr = requireNonEmptyStringMember(obj, "expr", path);
    term.deps = parseDeps(obj, path, env);
  } else if (kind == "transport") {
    rejectUnknownKeys(obj, {"kind", "sign", "input", "expr", "reference"}, path);
    term.kind = ContributionKind::ConservativeTransport;
    term.input = requireStringMember(obj, "input", path);
    requireIdentifier(term.input, path + ".input");
    if (env.fields.find(term.input) == env.fields.end()) {
      if (env.derived.find(term.input) != env.derived.end()) {
        fail(path + ".input",
             "gradient of derived slot '" + term.input + "' is unsupported");
      }
      fail(path + ".input", "unknown field '" + term.input + "'");
    }
    term.expr = requireNonEmptyStringMember(obj, "expr", path);
    if (const json* reference = findMember(obj, "reference")) {
      term.reference = requireFiniteNumber(*reference, path + ".reference");
      if (term.reference < kZero) {
        fail(path + ".reference", "must be non-negative");
      }
    }
  } else if (kind == "scaled_laplacian") {
    rejectUnknownKeys(obj, {"kind", "sign", "coefficient", "expr", "deps"}, path);
    term.kind = ContributionKind::ScaledLaplacian;
    term.coefficient =
        parseScalarRef(requireMember(obj, "coefficient", path), path + ".coefficient", env);
    term.expr = requireNonEmptyStringMember(obj, "expr", path);
    term.deps = parseDeps(obj, path, env);
  } else if (kind == "bulk_derivative" || kind == "scaled_laplacian_bulk_derivative") {
    rejectUnknownKeys(obj, {"kind", "sign", "coefficient", "bulkLaw", "varField"}, path);
    term.kind = kind == "bulk_derivative"
                    ? ContributionKind::BulkDerivative
                    : ContributionKind::ScaledLaplacianBulkDerivative;
    term.coefficient =
        parseScalarRef(requireMember(obj, "coefficient", path), path + ".coefficient", env);
    term.var_field = requireStringMember(obj, "varField", path);
    requireIdentifier(term.var_field, path + ".varField");
    if (env.fields.find(term.var_field) == env.fields.end()) {
      fail(path + ".varField", "unknown field '" + term.var_field + "'");
    }
    parseBulkLawMember(obj, path, env, registry, term.var_field, term);
    const auto& law_fields =
        registry.laws()[static_cast<std::size_t>(term.law_index)].law.fields();
    if (std::find(law_fields.begin(), law_fields.end(), term.var_field) ==
        law_fields.end()) {
      fail(path + ".varField", "field '" + term.var_field +
                                    "' does not belong to bulk law '" + term.bulk_law_id +
                                    "'");
    }
  } else {
    fail(kind_path, "unknown kind '" + kind + "'");
  }
  return term;
}

ParsedEquation parseEquation(const json& obj, const std::string& path, const NameEnv& env,
                             LawRegistry& registry,
                             const std::set<std::string>& evolved_fields,
                             std::set<std::string>& seen_targets,
                             std::vector<std::pair<std::string, ScalarRef>>& gradient_decls) {
  if (!obj.is_object()) {
    fail(path, "must be an object");
  }
  rejectUnknownKeys(obj, {"target", "timeCoefficient", "balance", "rhs"}, path);
  ParsedEquation equation;
  equation.target = requireStringMember(obj, "target", path);
  requireIdentifier(equation.target, path + ".target");
  if (env.fields.find(equation.target) == env.fields.end()) {
    fail(path + ".target", "unknown field '" + equation.target + "'");
  }
  if (evolved_fields.find(equation.target) == evolved_fields.end()) {
    fail(path + ".target",
         "cannot attach an equation to input field '" + equation.target + "'");
  }
  if (!seen_targets.insert(equation.target).second) {
    fail(path + ".target", "duplicate equation for '" + equation.target + "'");
  }
  if (const json* coefficient = findMember(obj, "timeCoefficient")) {
    equation.time_coefficient =
        parseScalarRef(*coefficient, path + ".timeCoefficient", env);
  }
  if (const json* balance = findMember(obj, "balance")) {
    if (!balance->is_string()) {
      fail(path + ".balance", "must be a string");
    }
    equation.balance = parseBalance(balance->get<std::string>(), path + ".balance");
  }
  const json& rhs = requireMember(obj, "rhs", path);
  if (!rhs.is_array()) {
    fail(path + ".rhs", "must be an array");
  }
  if (rhs.empty()) {
    fail(path + ".rhs", "must not be empty");
  }
  for (std::size_t j = 0; j < rhs.size(); ++j) {
    equation.terms.push_back(parseTerm(rhs[j], path + ".rhs[" + std::to_string(j) + "]",
                                      env, registry, equation.target, gradient_decls));
  }
  return equation;
}

// ---- normalized emission ----------------------------------------------------

json emitLaw(const ParsedLaw& parsed) {
  const BulkEnergyLaw& law = parsed.law;
  json out;
  out["kind"] = runtimeBulkLawKindName(law.kind());
  if (!parsed.is_inline || parsed.id_explicit) {
    out["id"] = parsed.id;
  }
  if (law.kind() == BulkEnergyKind::MultiPhaseBarrier) {
    out["fields"] = law.fields();
  } else {
    out["field"] = law.fields()[0];
  }
  out["scale"] = scalarRefJson(law.scale());
  if (law.kind() == BulkEnergyKind::MultiPhaseBarrier) {
    out["gamma"] = scalarRefJson(law.interaction());
  }
  return out;
}

json emitBulkLawRef(const ParsedTerm& term, const LawRegistry& registry) {
  if (term.bulk_law_is_ref) {
    return json(term.bulk_law_ref);
  }
  return emitLaw(registry.laws()[static_cast<std::size_t>(term.law_index)]);
}

json emitTerm(const ParsedTerm& term, const LawRegistry& registry) {
  json out;
  if (term.form != ParsedTerm::Form::Elementary) {
    out["kind"] = term.form == ParsedTerm::Form::CahnHilliard ? "cahn_hilliard"
                                                              : "allen_cahn";
    out["mobility"] = scalarRefJson(term.coefficient);
    out["kappa"] = scalarRefJson(term.kappa);
    out["bulkLaw"] = emitBulkLawRef(term, registry);
    return out;
  }
  out["kind"] = runtimeContributionKindName(term.kind);
  out["sign"] = term.sign;
  switch (term.kind) {
    case ContributionKind::SelfDiffusion:
    case ContributionKind::DissipativeBiharmonic:
      out["coefficient"] = scalarRefJson(term.coefficient);
      if (term.has_kappa) {
        out["kappa"] = scalarRefJson(term.kappa);
      }
      break;
    case ContributionKind::LocalReaction:
      out["expr"] = term.expr;
      if (!term.deps.empty()) {
        out["deps"] = term.deps;
      }
      break;
    case ContributionKind::ConservativeTransport:
      out["input"] = term.input;
      out["expr"] = term.expr;
      out["reference"] = term.reference;
      break;
    case ContributionKind::ScaledLaplacian:
      out["coefficient"] = scalarRefJson(term.coefficient);
      out["expr"] = term.expr;
      if (!term.deps.empty()) {
        out["deps"] = term.deps;
      }
      break;
    case ContributionKind::BulkDerivative:
    case ContributionKind::ScaledLaplacianBulkDerivative:
      out["coefficient"] = scalarRefJson(term.coefficient);
      out["varField"] = term.var_field;
      out["bulkLaw"] = emitBulkLawRef(term, registry);
      break;
    default:
      throw std::logic_error("runtime equation converter: gated kind reached emission");
  }
  return out;
}

json emitEquation(const ParsedEquation& equation, const LawRegistry& registry) {
  json out;
  out["target"] = equation.target;
  out["timeCoefficient"] = scalarRefJson(equation.time_coefficient);
  out["balance"] = balanceName(equation.balance);
  json rhs = json::array();
  for (const auto& term : equation.terms) {
    rhs.push_back(emitTerm(term, registry));
  }
  out["rhs"] = std::move(rhs);
  return out;
}

// ---- index expansions (pre-validation macro pass) ---------------------------

// Every macro bound is capped at kMaxMacroIndex (see Runtime.h), which leaves
// enough headroom that range counts (end - start + 1) and expansion-loop
// increments cannot overflow; guard that invariant mechanically.
static_assert(kMaxMacroIndex <= std::numeric_limits<std::int64_t>::max() / 4,
              "kMaxMacroIndex must leave headroom for range-count arithmetic");

bool isIdentChar(unsigned char ch) noexcept {
  return std::isalnum(ch) || ch == '_';
}

/// Parse a non-negative decimal index bound from macro text, enforcing the
/// unified kMaxMacroIndex limit shared by every expansion form. The
/// accumulator is checked against the cap before each digit, so it can never
/// overflow.
std::int64_t parseIndexBound(const std::string& text, const std::string& path,
                             const std::string& what) {
  if (text.empty()) {
    fail(path, what + " must be non-negative integers");
  }
  std::int64_t acc = 0;
  for (unsigned char ch : text) {
    if (!std::isdigit(ch)) {
      fail(path, what + " must be non-negative integers");
    }
    const std::int64_t digit = ch - '0';
    if (acc > (kMaxMacroIndex - digit) / 10) {
      fail(path, what + " exceed the maximum index value " +
                     std::to_string(kMaxMacroIndex));
    }
    acc = acc * 10 + digit;
  }
  return acc;
}

/// Extract a macro index bound from a JSON number, enforcing the same unified
/// kMaxMacroIndex limit as the text forms. Unsigned values beyond INT64_MAX
/// are rejected explicitly here instead of wrapping through
/// get<std::int64_t>().
std::int64_t jsonIndexBound(const json& node, const std::string& path) {
  if (node.is_number_unsigned()) {
    const std::uint64_t raw = node.get<std::uint64_t>();
    if (raw > static_cast<std::uint64_t>(kMaxMacroIndex)) {
      fail(path, "index bound exceeds the maximum index value " +
                     std::to_string(kMaxMacroIndex));
    }
    return static_cast<std::int64_t>(raw);
  }
  if (node.is_number_integer()) {
    const std::int64_t raw = node.get<std::int64_t>();
    if (raw < 0) {
      fail(path, "bounds must be non-negative");
    }
    if (raw > kMaxMacroIndex) {
      fail(path, "index bound exceeds the maximum index value " +
                     std::to_string(kMaxMacroIndex));
    }
    return raw;
  }
  fail(path, "bounds must be a 2-element integer array [start, end]");
}

std::string replaceAll(std::string text, const std::string& from, const std::string& to) {
  if (from.empty()) {
    return text;
  }
  std::size_t pos = 0;
  while ((pos = text.find(from, pos)) != std::string::npos) {
    text.replace(pos, from.size(), to);
    pos += to.size();
  }
  return text;
}

void substitutePlaceholder(json& node, const std::string& placeholder,
                           const std::string& replacement) {
  if (node.is_string()) {
    node = replaceAll(node.get<std::string>(), placeholder, replacement);
  } else if (node.is_array()) {
    for (auto& item : node) {
      substitutePlaceholder(item, placeholder, replacement);
    }
  } else if (node.is_object()) {
    for (auto& item : node.items()) {
      substitutePlaceholder(item.value(), placeholder, replacement);
    }
  }
}

void expandStringRangeList(json& list, std::size_t max_items, const std::string& path) {
  if (!list.is_array()) {
    return;
  }
  json expanded = json::array();
  for (std::size_t i = 0; i < list.size(); ++i) {
    const std::string item_path = path + "[" + std::to_string(i) + "]";
    if (!list[i].is_string()) {
      expanded.push_back(list[i]);
      continue;
    }
    const std::string token = list[i].get<std::string>();
    const std::size_t lb = token.find('{');
    const std::size_t rb = token.find('}');
    if (lb == std::string::npos && rb == std::string::npos) {
      expanded.push_back(token);
      continue;
    }
    if (lb == std::string::npos || rb == std::string::npos || rb <= lb ||
        token.find('{', lb + 1) != std::string::npos ||
        token.find('}', rb + 1) != std::string::npos) {
      fail(item_path, "malformed range shorthand '" + token + "' (expected prefix{start..end}suffix)");
    }
    const std::string inside = token.substr(lb + 1, rb - lb - 1);
    const std::size_t dots = inside.find("..");
    if (dots == std::string::npos || inside.find("..", dots + 2) != std::string::npos) {
      fail(item_path, "malformed range shorthand '" + token + "' (expected start..end)");
    }
    const std::string what = "range bounds in '" + token + "'";
    const std::int64_t start =
        parseIndexBound(inside.substr(0, dots), item_path, what);
    const std::int64_t end =
        parseIndexBound(inside.substr(dots + 2), item_path, what);
    if (start > end) {
      fail(item_path, "range start exceeds end in '" + token + "'");
    }
    const std::int64_t count = end - start + 1;
    if (count > static_cast<std::int64_t>(max_items) ||
        expanded.size() + static_cast<std::size_t>(count) > max_items) {
      fail(item_path, "expanded range exceeds capacity (" + std::to_string(max_items) + ")");
    }
    const std::string prefix = token.substr(0, lb);
    const std::string suffix = token.substr(rb + 1);
    for (std::int64_t k = start; k <= end; ++k) {
      expanded.push_back(prefix + std::to_string(k) + suffix);
    }
  }
  list = std::move(expanded);
}

std::string trimAscii(const std::string& s) {
  std::size_t a = 0;
  std::size_t b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) {
    ++a;
  }
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
    --b;
  }
  return s.substr(a, b - a);
}

std::string expandSumMacros(std::string expr, const std::string& path) {
  constexpr int kMaxExpansions = 16;
  int expansions = 0;
  std::size_t search = 0;
  while (search < expr.size()) {
    const std::size_t pos = expr.find("sum(", search);
    if (pos == std::string::npos) {
      break;
    }
    if (pos > 0 && isIdentChar(static_cast<unsigned char>(expr[pos - 1]))) {
      search = pos + 4;
      continue;
    }
    if (++expansions > kMaxExpansions) {
      fail(path, "expression exceeds maximum sum(...) expansion count");
    }
    const std::size_t start_args = pos + 4;
    int depth = 1;
    std::size_t close = start_args;
    for (; close < expr.size(); ++close) {
      if (expr[close] == '(') {
        ++depth;
      } else if (expr[close] == ')') {
        --depth;
        if (depth == 0) {
          break;
        }
      }
    }
    if (depth != 0 || close >= expr.size()) {
      fail(path, "unbalanced parentheses in sum(...) macro");
    }
    const std::string inner = expr.substr(start_args, close - start_args);
    // The expansion pass is single-level: an inner sum(...) would be copied
    // verbatim into the output expression, so reject nesting explicitly.
    std::size_t scan = 0;
    while ((scan = inner.find("sum(", scan)) != std::string::npos) {
      if (scan == 0 || !isIdentChar(static_cast<unsigned char>(inner[scan - 1]))) {
        fail(path, "nested sum(...) macros are not supported");
      }
      scan += 4;
    }
    const std::size_t colon = inner.find(':');
    if (colon == std::string::npos) {
      fail(path, "sum(...) macro requires ':' separating range header and body");
    }
    const std::string header = trimAscii(inner.substr(0, colon));
    const std::string body = trimAscii(inner.substr(colon + 1));
    if (body.empty()) {
      fail(path, "sum(...) macro body must not be empty");
    }
    const std::size_t eq = header.find('=');
    if (eq == std::string::npos) {
      fail(path, "sum(...) header must have form 'var=start..end'");
    }
    const std::string var = trimAscii(header.substr(0, eq));
    requireIdentifier(var, path + ".sum");
    const std::string range = trimAscii(header.substr(eq + 1));
    const std::size_t dots = range.find("..");
    if (dots == std::string::npos || range.find("..", dots + 2) != std::string::npos) {
      fail(path, "sum(...) range must have form 'start..end'");
    }
    const std::int64_t lo =
        parseIndexBound(trimAscii(range.substr(0, dots)), path, "sum(...) range bounds");
    const std::int64_t hi =
        parseIndexBound(trimAscii(range.substr(dots + 2)), path, "sum(...) range bounds");
    if (lo > hi) {
      fail(path, "sum(...) range start exceeds end");
    }
    if (hi - lo + 1 > static_cast<std::int64_t>(kMaxEquationFields)) {
      fail(path, "sum(...) range exceeds maximum capacity (" +
                     std::to_string(kMaxEquationFields) + ")");
    }
    const std::string placeholder = "{" + var + "}";
    std::string replacement = "(";
    for (std::int64_t k = lo; k <= hi; ++k) {
      if (k > lo) {
        replacement += " + ";
      }
      replacement += "(" + replaceAll(body, placeholder, std::to_string(k)) + ")";
    }
    replacement += ")";
    expr.replace(pos, close - pos + 1, replacement);
    search = pos + replacement.size();
  }
  return expr;
}

void expandForArray(json& arr, const char* arr_name, std::size_t max_items) {
  if (!arr.is_array()) {
    return;
  }
  json expanded = json::array();
  for (std::size_t i = 0; i < arr.size(); ++i) {
    const std::string path = std::string(arr_name) + "[" + std::to_string(i) + "]";
    const json& entry = arr[i];
    if (!entry.is_object()) {
      expanded.push_back(entry);
      continue;
    }
    const auto fit = entry.find("for");
    if (fit == entry.end()) {
      expanded.push_back(entry);
      continue;
    }
    const std::string for_path = path + ".for";
    if (!fit->is_object() || fit->size() != 1) {
      fail(for_path, "must be an object with exactly one index variable");
    }
    const auto spec_it = fit->begin();
    const std::string var = spec_it.key();
    requireIdentifier(var, for_path);
    const json& bounds = spec_it.value();
    if (!bounds.is_array() || bounds.size() != 2) {
      fail(for_path, "bounds must be a 2-element integer array [start, end]");
    }
    const std::int64_t start = jsonIndexBound(bounds[0], for_path);
    const std::int64_t end = jsonIndexBound(bounds[1], for_path);
    if (start > end) {
      fail(for_path, "range start exceeds end");
    }
    const std::int64_t count = end - start + 1;
    if (count > static_cast<std::int64_t>(max_items) ||
        expanded.size() + static_cast<std::size_t>(count) > max_items) {
      fail(arr_name, "exceeds maximum field capacity (" + std::to_string(max_items) + ")");
    }
    json tmpl = entry;
    tmpl.erase("for");
    const std::string placeholder = "{" + var + "}";
    for (std::int64_t k = start; k <= end; ++k) {
      json copy = tmpl;
      substitutePlaceholder(copy, placeholder, std::to_string(k));
      expanded.push_back(std::move(copy));
    }
  }
  arr = std::move(expanded);
}

void expandDocumentMacros(json& doc) {
  if (auto it = doc.find("fields"); it != doc.end()) {
    expandForArray(*it, "fields", static_cast<std::size_t>(kMaxEquationFields));
  }
  if (auto it = doc.find("equations"); it != doc.end()) {
    expandForArray(*it, "equations", static_cast<std::size_t>(kMaxEquationFields));
  }
  if (auto it = doc.find("bulkLaws"); it != doc.end() && it->is_array()) {
    for (std::size_t i = 0; i < it->size(); ++i) {
      auto& law = (*it)[i];
      if (law.is_object()) {
        if (auto fit = law.find("fields"); fit != law.end()) {
          expandStringRangeList(*fit, static_cast<std::size_t>(kMaxBulkLawFields),
                                "bulkLaws[" + std::to_string(i) + "].fields");
        }
      }
    }
  }
  if (auto it = doc.find("derived"); it != doc.end() && it->is_object()) {
    for (auto& item : it->items()) {
      if (item.value().is_object()) {
        if (auto eit = item.value().find("expr"); eit != item.value().end() && eit->is_string()) {
          *eit = expandSumMacros(eit->get<std::string>(), "derived['" + item.key() + "'].expr");
        }
      }
    }
  }
  if (auto it = doc.find("equations"); it != doc.end() && it->is_array()) {
    for (std::size_t i = 0; i < it->size(); ++i) {
      auto& eq = (*it)[i];
      if (!eq.is_object()) {
        continue;
      }
      auto rit = eq.find("rhs");
      if (rit == eq.end() || !rit->is_array()) {
        continue;
      }
      for (std::size_t j = 0; j < rit->size(); ++j) {
        auto& term = (*rit)[j];
        if (!term.is_object()) {
          continue;
        }
        const std::string tpath =
            "equations[" + std::to_string(i) + "].rhs[" + std::to_string(j) + "]";
        if (auto eit = term.find("expr"); eit != term.end() && eit->is_string()) {
          *eit = expandSumMacros(eit->get<std::string>(), tpath + ".expr");
        }
        if (auto dit = term.find("deps"); dit != term.end()) {
          expandStringRangeList(*dit, static_cast<std::size_t>(kMaxEquationExprVars),
                                tpath + ".deps");
        }
        if (auto bit = term.find("bulkLaw"); bit != term.end() && bit->is_object()) {
          if (auto fit = bit->find("fields"); fit != bit->end()) {
            expandStringRangeList(*fit, static_cast<std::size_t>(kMaxBulkLawFields),
                                  tpath + ".bulkLaw.fields");
          }
        }
      }
    }
  }
}

// ---- whole-document parse ---------------------------------------------------

ParsedSystem parseSystem(const std::string& text) {
  json doc;
  try {
    doc = detail::parseStrictJson(text);
  } catch (const json::exception& error) {
    throw std::invalid_argument(std::string("invalid JSON: ") + error.what());
  }
  if (!doc.is_object()) {
    throw std::invalid_argument("expected a JSON object");
  }

  ParsedSystem out;
  rejectUnknownKeys(doc,
                    {"version", "name", "parameters", "energyPolicy", "fields", "derived",
                     "bulkLaws", "equations"},
                    "equationSystem");

  const json& version = requireMember(doc, "version", "equationSystem");
  if (!version.is_number_integer()) {
    fail("version", "must be the integer 1");
  }
  if (version.get<double>() != kOne) {
    fail("version", "unsupported version " + version.dump() +
                        "; this converter implements version 1");
  }
  out.normalized["version"] = kRuntimeEquationJsonVersion;

  out.name = requireStringMember(doc, "name", "equationSystem");
  requireIdentifier(out.name, "name");
  out.normalized["name"] = out.name;

  expandDocumentMacros(doc);

  NameEnv env;
  std::set<std::string> evolved_fields;

  // Fields.
  const json& fields_json = requireMember(doc, "fields", "equationSystem");
  if (!fields_json.is_array()) {
    fail("fields", "must be an array");
  }
  if (fields_json.empty()) {
    fail("fields", "must not be empty");
  }
  if (fields_json.size() > static_cast<std::size_t>(kMaxEquationFields)) {
    fail("fields", "exceeds maximum field capacity (" +
                       std::to_string(kMaxEquationFields) + ")");
  }
  json fields_norm = json::array();
  for (std::size_t i = 0; i < fields_json.size(); ++i) {
    const std::string path = "fields[" + std::to_string(i) + "]";
    const json& field_json = fields_json[i];
    if (!field_json.is_object()) {
      fail(path, "must be an object");
    }
    rejectUnknownKeys(field_json,
                      {"name", "role", "layout", "stabilization", "gradientCoeff"}, path);
    FieldDecl decl;
    decl.name = requireStringMember(field_json, "name", path);
    requireIdentifier(decl.name, path + ".name");
    if (env.fields.find(decl.name) != env.fields.end()) {
      fail(path + ".name", "duplicate field name '" + decl.name + "'");
    }
    env.fields.insert(decl.name);
    decl.role = FieldRole::Evolved;
    if (const json* role = findMember(field_json, "role")) {
      if (!role->is_string()) {
        fail(path + ".role", "must be a string");
      }
      decl.role = parseRole(role->get<std::string>(), path + ".role");
    }
    decl.layout = FieldLayout::Nonconserved;
    if (const json* layout = findMember(field_json, "layout")) {
      if (!layout->is_string()) {
        fail(path + ".layout", "must be a string");
      }
      decl.layout = parseLayout(layout->get<std::string>(), path + ".layout");
    }
    decl.stabilization = kZero;
    if (const json* stabilization = findMember(field_json, "stabilization")) {
      decl.stabilization = requireFiniteNumber(*stabilization, path + ".stabilization");
      if (decl.stabilization < kZero) {
        fail(path + ".stabilization", "must be non-negative");
      }
    }
    decl.gradient_coeff = kZero;
    if (const json* gradient = findMember(field_json, "gradientCoeff")) {
      decl.gradient_coeff = requireFiniteNumber(*gradient, path + ".gradientCoeff");
      if (decl.gradient_coeff < kZero) {
        fail(path + ".gradientCoeff", "must be non-negative");
      }
    }
    if (decl.role == FieldRole::Input) {
      if (decl.stabilization != kZero) {
        fail(path + ".stabilization", "input field must have zero stabilization");
      }
      if (decl.gradient_coeff != kZero) {
        fail(path + ".gradientCoeff", "input field must have zero gradientCoeff");
      }
    } else {
      evolved_fields.insert(decl.name);
    }
    out.fields.push_back(decl);
    fields_norm.push_back({{"name", decl.name},
                           {"role", roleName(decl.role)},
                           {"layout", layoutName(decl.layout)},
                           {"stabilization", decl.stabilization},
                           {"gradientCoeff", decl.gradient_coeff}});
  }
  if (evolved_fields.empty()) {
    fail("fields", "system must declare at least one evolved field");
  }
  out.normalized["fields"] = std::move(fields_norm);

  // Parameters (single documented scope).
  if (const json* parameters = findMember(doc, "parameters")) {
    if (!parameters->is_object()) {
      fail("parameters", "must be an object");
    }
    json parameters_norm = json::object();
    for (const auto& item : parameters->items()) {
      const std::string path = "parameters['" + item.key() + "']";
      requireIdentifier(item.key(), path);
      if (env.fields.find(item.key()) != env.fields.end()) {
        fail(path, "parameter shadows field/input '" + item.key() + "'");
      }
      const double value = requireFiniteNumber(item.value(), path);
      out.parameters[item.key()] = value;
      env.parameters[item.key()] = value;
      parameters_norm[item.key()] = value;
    }
    if (!out.parameters.empty()) {
      out.normalized["parameters"] = std::move(parameters_norm);
    }
  }

  // Derived expression values.
  if (const json* derived = findMember(doc, "derived")) {
    if (!derived->is_object()) {
      fail("derived", "must be an object");
    }
    if (derived->size() > static_cast<std::size_t>(kMaxEquationDerived)) {
      fail("derived", "exceeds maximum derived slot capacity");
    }
    json derived_norm = json::object();
    for (const auto& item : derived->items()) {
      const std::string path = "derived['" + item.key() + "']";
      requireIdentifier(item.key(), path);
      if (env.fields.find(item.key()) != env.fields.end() ||
          env.parameters.find(item.key()) != env.parameters.end()) {
        fail(path, "name shadows a field/input or parameter");
      }
      const json& value = item.value();
      if (!value.is_object()) {
        fail(path, "must be an object with an \"expr\" key");
      }
      rejectUnknownKeys(value, {"expr"}, path);
      const std::string expr = requireNonEmptyStringMember(value, "expr", path);
      out.derived.emplace(item.key(), expr);
      env.derived.insert(item.key());
      derived_norm[item.key()] = {{"expr", expr}};
    }
    if (!out.derived.empty()) {
      out.normalized["derived"] = std::move(derived_norm);
    }
  }

  // Energy policy: absence (auto-derivation) is distinct from explicit "none".
  if (const json* policy = findMember(doc, "energyPolicy")) {
    if (!policy->is_string()) {
      fail("energyPolicy", "must be a string");
    }
    out.energy_policy =
        parseEnergyPolicy(policy->get<std::string>(), "energyPolicy");
    out.energy_policy_explicit = true;
    out.normalized["energyPolicy"] = energyPolicyName(out.energy_policy);
  }

  LawRegistry registry;

  // Top-level bulk laws.
  if (const json* laws = findMember(doc, "bulkLaws")) {
    if (!laws->is_array()) {
      fail("bulkLaws", "must be an array");
    }
    json laws_norm = json::array();
    for (std::size_t i = 0; i < laws->size(); ++i) {
      const std::string path = "bulkLaws[" + std::to_string(i) + "]";
      const LawSpec spec = parseLawSpec((*laws)[i], path, env, true, "");
      const int index = registry.registerTopLevel(spec, path);
      laws_norm.push_back(emitLaw(registry.laws()[static_cast<std::size_t>(index)]));
    }
    if (!laws_norm.empty()) {
      out.normalized["bulkLaws"] = std::move(laws_norm);
    }
  }

  // Equations.
  const json& equations_json = requireMember(doc, "equations", "equationSystem");
  if (!equations_json.is_array()) {
    fail("equations", "must be an array");
  }
  if (equations_json.empty()) {
    fail("equations", "must not be empty");
  }
  std::set<std::string> seen_targets;
  for (std::size_t i = 0; i < equations_json.size(); ++i) {
    out.equations.push_back(parseEquation(equations_json[i],
                                          "equations[" + std::to_string(i) + "]", env,
                                          registry, evolved_fields, seen_targets,
                                          out.gradient_decls));
  }
  for (const auto& decl : out.fields) {
    if (decl.role == FieldRole::Evolved &&
        seen_targets.find(decl.name) == seen_targets.end()) {
      fail("equations", "missing equation for evolved field '" + decl.name + "'");
    }
  }
  json equations_norm = json::array();
  for (const auto& equation : out.equations) {
    equations_norm.push_back(emitEquation(equation, registry));
  }
  out.normalized["equations"] = std::move(equations_norm);

  out.laws = registry.laws();
  return out;
}

Contribution makeContribution(const ParsedTerm& term) {
  switch (term.kind) {
    case ContributionKind::SelfDiffusion:
      return term.has_kappa ? selfDiffusion(term.coefficient, term.kappa)
                            : selfDiffusion(term.coefficient);
    case ContributionKind::DissipativeBiharmonic:
      return term.has_kappa ? biharmonic(term.coefficient, term.kappa)
                            : biharmonic(term.coefficient);
    case ContributionKind::LocalReaction:
      return reaction(term.expr, term.deps);
    case ContributionKind::ConservativeTransport:
      return transport(term.input, term.expr, term.reference);
    case ContributionKind::ScaledLaplacian:
      return scaledLaplacian(term.coefficient, term.expr, term.deps);
    case ContributionKind::BulkDerivative:
      return bulkDerivative(term.coefficient, term.bulk_law_id, term.var_field);
    case ContributionKind::ScaledLaplacianBulkDerivative:
      return scaledLaplacianBulkDerivative(term.coefficient, term.bulk_law_id,
                                           term.var_field);
    default:
      break;
  }
  throw std::logic_error("runtime equation converter: gated kind reached build");
}

}  // namespace

EquationSystem equationSystemFromJson(const std::string& text) {
  const ParsedSystem spec = parseSystem(text);
  EquationSystem system(spec.name);
  for (const auto& entry : spec.parameters) {
    system.setParameter(entry.first, entry.second);
  }
  if (spec.energy_policy_explicit) {
    system.setEnergyPolicy(spec.energy_policy);
  }
  for (const auto& decl : spec.fields) {
    if (decl.role == FieldRole::Evolved) {
      system.addField(decl.name, decl.layout, decl.stabilization, decl.gradient_coeff);
    } else {
      system.addInput(decl.name, decl.layout);
    }
  }
  for (const auto& entry : spec.derived) {
    system.addDerived(entry.first, entry.second);
  }
  for (const auto& parsed : spec.laws) {
    system.addBulkEnergy(parsed.law);
  }
  for (const auto& decl : spec.gradient_decls) {
    system.setGradientEnergy(decl.first, decl.second);
  }
  for (const auto& equation_spec : spec.equations) {
    Equation equation(equation_spec.target, equation_spec.time_coefficient);
    if (equation_spec.balance != BalanceClass::Auto) {
      equation.setBalance(equation_spec.balance);
    }
    for (const auto& term : equation_spec.terms) {
      if (term.form == ParsedTerm::Form::Elementary) {
        Contribution contribution = makeContribution(term);
        if (term.sign < kZero) {
          contribution = -contribution;
        }
        equation.add(std::move(contribution));
      } else {
        const Equation recipe =
            term.form == ParsedTerm::Form::CahnHilliard
                ? cahnHilliard(equation_spec.target, term.coefficient, term.kappa,
                               term.bulk_law_id)
                : allenCahn(equation_spec.target, term.coefficient, term.kappa,
                            term.bulk_law_id);
        for (const auto& contribution : recipe.rhs()) {
          equation.add(contribution);
        }
      }
    }
    system.addEquation(std::move(equation));
  }
  return system;
}

std::string normalizeEquationJson(const std::string& text) {
  return parseSystem(text).normalized.dump();
}

std::string equationPlanJson(const ResolvedSystem& resolved) {
  json doc;
  doc["formulation"] = "equation_plan_v1";
  doc["name"] = resolved.name();
  doc["fingerprint"] = resolved.fingerprint();
  doc["energyPolicy"] = energyPolicyName(resolved.energyPolicy());
  doc["partitions"] = {{"fields", resolved.nFields()},
                       {"nonconserved", resolved.nNonconserved()},
                       {"conserved", resolved.nConserved()},
                       {"evolved", resolved.nEvolved()},
                       {"inputs", resolved.nInputs()}};

  json fields = json::array();
  for (const auto& field : resolved.fields()) {
    fields.push_back({{"slot", field.slot},
                      {"name", field.name},
                      {"layout", layoutName(field.layout)},
                      {"role", roleName(field.role)},
                      {"stabilization", cleanZero(field.stabilization)},
                      {"gradientCoeff", cleanZero(field.gradient_coeff)},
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
                  {"kind", canonicalBulkLawKindName(law.kind)},
                  {"version", law.version},
                  {"fields", law.fields},
                  {"fieldSlots", law.field_slots},
                  {"scale", cleanZero(law.scale)},
                  {"interaction", cleanZero(law.interaction)}};
    if (law.kind == BulkEnergyKind::GrandPotentialParabolic) {
      entry["muEq"] = cleanZero(law.gp_mu_eq);
      entry["interpolation"] = interpolationName(law.gp_interpolation);
      json phases = json::array();
      for (const auto& phase : law.gp_phases) {
        phases.push_back({{"chi", cleanZero(phase.chi)},
                          {"cEq", cleanZero(phase.c_eq)},
                          {"offset", cleanZero(phase.offset)}});
      }
      entry["phases"] = std::move(phases);
    }
    laws.push_back(std::move(entry));
  }
  doc["bulkEnergies"] = std::move(laws);

  json equations = json::array();
  for (const auto& equation : resolved.equations()) {
    json entry = {{"target", equation.target},
                  {"targetSlot", equation.target_slot},
                  {"timeCoefficient", cleanZero(equation.time_coefficient)},
                  {"balance", balanceName(equation.balance)},
                  {"linearCoeffK2", cleanZero(equation.linear_coeff_k2)},
                  {"linearCoeffK4", cleanZero(equation.linear_coeff_k4)}};
    json groups = json::array();
    for (const auto& group : equation.density_groups) {
      groups.push_back({{"targetSlot", group.target_slot},
                        {"multiplier", multiplierName(group.multiplier_kind)},
                        {"constFactor", cleanZero(group.const_factor)},
                        {"k2Factor", cleanZero(group.k2_factor)},
                        {"rhsIndices", group.rhs_indices}});
    }
    entry["densityGroups"] = std::move(groups);
    json rhs = json::array();
    for (std::size_t i = 0; i < equation.rhs.size(); ++i) {
      const ResolvedContribution& term = equation.rhs[i];
      json contribution = {{"index", static_cast<int>(i)},
                           {"kind", canonicalContributionKindName(term.kind)},
                           {"sign", cleanZero(term.sign)},
                           {"coefficient", cleanZero(term.coefficient)},
                           {"normalizedCoefficient", cleanZero(term.normalized_coefficient)}};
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
        contribution["reference"] = cleanZero(term.reference);
        contribution["normalizedReference"] = cleanZero(term.normalized_reference);
      }
      if (term.kind == ContributionKind::GrandPotentialVariableComposition) {
        contribution["alphaMobility"] = cleanZero(term.alpha_mobility);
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
