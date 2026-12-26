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
 * \param path   Structured error path for diagnostics.
 * \return Resolved finite double value.
 * \throws std::invalid_argument If parameter is missing or value is non-finite.
 */
double resolveScalarRef(const ScalarRef& ref,
                        const std::map<std::string, double>& params,
                        const std::string& path) {
  if (!ref.isParameter()) {
    const double v = ref.literalValue();
    if (!std::isfinite(v)) {
      throw std::invalid_argument(path + ": value must be finite");
    }
    return cleanZero(v);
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
      } else {
        if (term.kind == ContributionKind::ScaledLaplacian) {
          t["coefficient"] = cleanZero(term.coefficient);
        }
        t["expr"] = term.expr;
        t["fieldDeps"] = term.field_deps;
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

Contribution reaction(std::string expr, std::vector<std::string> deps) {
  Contribution c;
  c.kind_ = ContributionKind::LocalReaction;
  c.sign_ = kOne;
  c.expr_ = std::move(expr);
  c.deps_ = std::move(deps);
  return c;
}

Contribution biharmonic(ScalarRef coeff) {
  Contribution c;
  c.kind_ = ContributionKind::DissipativeBiharmonic;
  c.sign_ = kOne;
  c.diffusivity_ = std::move(coeff);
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

EquationSystem& EquationSystem::addEquation(Equation equation) {
  equations_.push_back(std::move(equation));
  return *this;
}

EquationSystem& EquationSystem::setEnergyPolicy(EnergyPolicy policy) {
  energy_policy_ = policy;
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
  out << "equations (" << data_->equations.size() << "):\n";
  for (const auto& eq : data_->equations) {
    out << "  " << eq.target << " (slot " << eq.target_slot
        << "): C=" << cleanZero(eq.time_coefficient)
        << " balance=" << balanceName(eq.balance)
        << " L_k2=" << cleanZero(eq.linear_coeff_k2)
        << " L_k4=" << cleanZero(eq.linear_coeff_k4)
        << " groups=" << eq.density_groups.size() << "\n";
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

    const double time_coeff = resolveScalarRef(
        raw_eq.timeCoefficient(), data->parameters, eq_base + ".timeCoefficient");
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

      if (c.kind() == ContributionKind::SelfDiffusion) {
        const double raw_d = resolveScalarRef(
            c.diffusivity(), data->parameters, rhs_base + ".coefficient");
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
        req.linear_coeff_k2 = cleanZero(req.linear_coeff_k2 - norm_d);
        read_field_set.insert(rf.name);
        req.rhs.push_back(std::move(rc));
      } else if (c.kind() == ContributionKind::DissipativeBiharmonic) {
        const double raw_b = resolveScalarRef(
            c.coefficient(), data->parameters, rhs_base + ".coefficient");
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
        const double raw_a = resolveScalarRef(
            c.coefficient(), data->parameters, rhs_base + ".coefficient");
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
          pod.scale = kOne;
          pod.expr = bound;
          append_to_group(MultiplierKind::ScaledLaplacian, kZero, k2_factor,
                          pod, static_cast<int>(rhs_j), rhs_base);
        }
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

    if (raw_eq.balance() == BalanceClass::Auto) {
      req.balance = has_reaction ? BalanceClass::Driven : BalanceClass::Closed;
    } else {
      req.balance = raw_eq.balance();
    }

    lp.coeff_k2 = cleanZero(req.linear_coeff_k2);
    lp.coeff_k4 = cleanZero(req.linear_coeff_k4);

    data->slot_group_offset[slot] = static_cast<int>(data->reaction_groups.size());
    data->slot_group_count[slot] = static_cast<int>(target_groups.size());
    for (auto& gp : target_groups) {
      data->reaction_groups.push_back(gp);
    }
    req.density_groups = std::move(target_group_infos);

    data->slot_to_eq_index[static_cast<std::size_t>(slot)] =
        static_cast<int>(data->equations.size());
    data->equations.push_back(std::move(req));
    data->write_fields.push_back(rf.name);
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
  if (local_def.size() >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    const std::string failure = core::collectiveFailure(
        false, "physics definition exceeds MPI count limit", opaque_comm);
    throw std::invalid_argument("verifyCollectiveAgreement: " + failure);
  }

  int root_len = static_cast<int>(local_def.size());
  MPI_Bcast(&root_len, 1, MPI_INT, 0, comm);

  std::string root_def = local_def;
  root_def.resize(static_cast<std::size_t>(root_len));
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
