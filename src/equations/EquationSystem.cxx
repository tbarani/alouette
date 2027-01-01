// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file EquationSystem.cxx
 * \brief Implementation of equation descriptors, resolver, canonical identity,
 *        collective agreement, and portable reaction-group dispatch.
 * \author Tommaso Barani
 */

#include "alouette/equations/EquationSystem.h"

#include "equations/EquationNaming.h"
#include "equations/KernelDescriptors.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"

#include <mpi.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace {

constexpr double kZero = 0.0;
constexpr double kOne = 1.0;

using detail::balanceName;
using detail::bulkEnergyVersionName;
using detail::cleanZero;
using detail::energyPolicyName;
using detail::layoutName;
using detail::roleName;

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
