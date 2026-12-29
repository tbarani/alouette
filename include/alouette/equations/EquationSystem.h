// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file EquationSystem.h
 * \brief Pure C++ equation-system builder, immutable resolved snapshot, and
 *        canonical physics identity contract.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Execution.h"
#include "alouette/equations/Equation.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace alouette {

/// Maximum number of GP phases (one OP per phase in the multi-OP switch).
inline constexpr int kMaxGrandPotentialPhases = 16;
/// Maximum total fields (evolved + input) in one assembled equation system.
inline constexpr int kMaxEquationFields = 64;
/// Maximum number of named pointwise derived values (not solver fields).
inline constexpr int kMaxEquationDerived = 16;
/// Maximum number of distinct variables referenced by one scalar reaction expression.
inline constexpr int kMaxEquationExprVars = 16;
/// Maximum number of local reaction terms attached to a single target equation.
inline constexpr int kMaxEquationReactionsPerTarget = 16;
/// Maximum number of distinct density multiplier groups per target equation.
inline constexpr int kMaxEquationGroupsPerTarget = 8;
/// Maximum number of declared bulk free-energy laws per system.
inline constexpr int kMaxEquationBulkLaws = 16;
/// Maximum number of field arguments in a single multi-phase bulk energy law.
inline constexpr int kMaxBulkLawFields = 64;

/**
 * \brief Explicit gradient-energy coefficient declaration for one evolved field.
 */
struct GradientEnergyDecl {
  std::string field;  ///< Target evolved field name.
  ScalarRef kappa{};  ///< Non-negative finite gradient coefficient \verbatim kappa \endverbatim.
};

/**
 * \brief Resolved, immutable metadata for one verified bulk free-energy law.
 */
struct ResolvedBulkEnergy {
  std::string id;  ///< Unique law identifier within the system.
  BulkEnergyKind kind{BulkEnergyKind::DoubleWellZeroOne};  ///< Law family.
  std::string version;  ///< Explicit version tag for identity serialization.
  std::vector<std::string> fields;  ///< Participating semantic field names.
  std::vector<int> field_slots;  ///< Canonical slot indices matching `fields`.
  double scale{0.0};  ///< Resolved non-negative scale / barrier height.
  double interaction{0.0};  ///< Resolved off-diagonal interaction parameter.
  std::vector<GrandPotentialPhase> gp_phases{};  ///< Ordered GP phase specifications.
  GrandPotentialInterpolation gp_interpolation{GrandPotentialInterpolation::Cubic};  ///< GP interpolation rule.
  double gp_mu_eq{0.0};  ///< Common GP chemical-potential shift.
};

/**
 * \brief Spectral multiplier kind applied to a grouped real-space density.
 */
enum class MultiplierKind {
  Identity,         ///< Multiplier \verbatim 1 \endverbatim (local reactions/sources).
  ScaledLaplacian,  ///< Multiplier \verbatim k2_factor * |k|^2 \endverbatim.
};

/**
 * \brief Metadata describing one compatible density multiplier group on a target.
 */
struct DensityGroupInfo {
  int target_slot{0};  ///< Canonical slot receiving the transformed contribution.
  MultiplierKind multiplier_kind{MultiplierKind::Identity};  ///< Multiplier family.
  double const_factor{0.0};  ///< Constant multiplier term (`1.0` for `Identity`).
  double k2_factor{0.0};  ///< Coefficient multiplying \verbatim |k|^2 \endverbatim.
  std::vector<int> rhs_indices;  ///< Ordered indices into `ResolvedEquation::rhs`.
};

/**
 * \brief Raw field or input declaration stored on `EquationSystem`.
 */
struct FieldDecl {
  std::string name;  ///< Unique semantic identifier.
  FieldLayout layout{FieldLayout::Nonconserved};  ///< Storage partition.
  FieldRole role{FieldRole::Evolved};  ///< Evolved target or frozen input.
  double stabilization{0.0};  ///< Stabilization constant \verbatim S_a \endverbatim.
  double gradient_coeff{0.0};  ///< Gradient coefficient \verbatim kappa_a \endverbatim.
};

/**
 * \brief Supported law-backed pointwise derived values.
 */
enum class DerivedLawKind {
  GrandPotentialChemicalPotential,   ///< Recover mu from a parabolic GP law.
  GrandPotentialSwitchDenominator,   ///< Evaluate sum(eta^2) once for a multi-OP GP law.
  GrandPotentialWeightedOmega        ///< Evaluate the switch-weighted phase grand potential once.
};

/**
 * \brief Declaration of a pointwise value evaluated by a registered law.
 */
struct DerivedLawDecl {
  std::string name;  ///< Unique derived identifier.
  std::string bulk_law_id;  ///< Registered law supplying the evaluator.
  DerivedLawKind kind{DerivedLawKind::GrandPotentialChemicalPotential};  ///< Evaluator family.
  std::vector<std::string> dependencies{};  ///< Earlier law-backed slots read by this evaluator.
};

/**
 * \brief Mutable builder describing a simultaneous system of equations.
 */
class EquationSystem {
 public:
  /**
   * \brief Construct an equation system with a descriptive name.
   * \param name Non-empty system identifier.
   */
  explicit EquationSystem(std::string name);

  /**
   * \brief Declare an evolved field.
   * \param name           Unique field identifier.
   * \param layout         Partition (`Nonconserved` or `Conserved`).
   * \param stabilization  Optional stabilization constant \verbatim S_a >= 0 \endverbatim.
   * \param gradient_coeff Optional gradient coefficient \verbatim kappa_a >= 0 \endverbatim.
   * \return Reference to `*this` for fluent chaining.
   */
  EquationSystem& addField(std::string name,
                           FieldLayout layout = FieldLayout::Nonconserved,
                           double stabilization = 0.0,
                           double gradient_coeff = 0.0);

  /**
   * \brief Declare a read-only external input field held constant during a stage.
   * \param name   Unique input identifier.
   * \param layout Partition (`Nonconserved` or `Conserved`).
   * \return Reference to `*this` for fluent chaining.
   */
  EquationSystem& addInput(std::string name,
                           FieldLayout layout = FieldLayout::Nonconserved);

  /**
   * \brief Declare a pointwise scalar; fields, parameters and other derived names may be read.
   * \param name Unique derived identifier.
   * \param expr Scalar expression without spatial operators.
   * \return Reference to `*this` for fluent chaining.
   */
  EquationSystem& addDerived(std::string name, std::string expr);

  /**
   * \brief Declare a pointwise value evaluated by a registered constitutive law.
   *
   * Law-backed leaves are registered before the expression DAG, so expression
   * derived slots may read them. Dependencies name earlier law-backed slots.
   * \param name         Unique derived identifier.
   * \param bulk_law_id  Registered law supplying the evaluator.
   * \param kind         Law-backed output kind.
   * \param dependencies Earlier law-backed slots read by this evaluator.
   * \return Reference to `*this` for fluent chaining.
   */
  EquationSystem& addDerivedLaw(std::string name, std::string bulk_law_id,
                                DerivedLawKind kind,
                                std::vector<std::string> dependencies = {});

  /// \return Named pointwise scalar definitions, sorted by name.
  const std::map<std::string, std::string>& derivedDefinitions() const noexcept {
    return derived_;
  }
  /// \return Law-backed pointwise declarations in insertion order.
  const std::vector<DerivedLawDecl>& derivedLaws() const noexcept {
    return derived_laws_;
  }

  /**
   * \brief Bind or overwrite a named finite constant parameter.
   * \param name  Unique parameter identifier (must not shadow any field/input).
   * \param value Finite numeric parameter value.
   * \return Reference to `*this` for fluent chaining.
   */
  EquationSystem& setParameter(std::string name, double value);

  /**
   * \brief Register an equation governing one evolved field.
   * \param equation Equation value to append.
   * \return Reference to `*this` for fluent chaining.
   */
  EquationSystem& addEquation(Equation equation);

  /**
   * \brief Declare a verified bulk free-energy law once for the system.
   * \param law Bulk energy descriptor to register.
   * \return Reference to `*this` for fluent chaining.
   */
  EquationSystem& addBulkEnergy(BulkEnergyLaw law);

  /**
   * \brief Declare or verify the gradient-energy coefficient \verbatim kappa \endverbatim for `field`.
   *
   * Conflicting declarations between `addField(..., kappa)` and
   * `setGradientEnergy(field, kappa)` are rejected during `resolve()`.
   *
   * \param field Target evolved field name.
   * \param kappa Non-negative finite gradient coefficient literal or parameter ref.
   * \return Reference to `*this` for fluent chaining.
   */
  EquationSystem& setGradientEnergy(std::string field, ScalarRef kappa);

  /**
   * \brief Declare the system-wide energy/Lyapunov policy.
   * \param policy Energy policy (`None` by default).
   * \return Reference to `*this` for fluent chaining.
   */
  EquationSystem& setEnergyPolicy(EnergyPolicy policy);

  /// \return System identifier.
  const std::string& name() const noexcept { return name_; }
  /// \return Declared fields and inputs in declaration order.
  const std::vector<FieldDecl>& fields() const noexcept { return fields_; }
  /// \return Bound scalar parameters sorted by name.
  const std::map<std::string, double>& parameters() const noexcept {
    return parameters_;
  }
  /// \return Registered equations in insertion order.
  const std::vector<Equation>& equations() const noexcept { return equations_; }
  /// \return Declared bulk free-energy laws in insertion order.
  const std::vector<BulkEnergyLaw>& bulkEnergies() const noexcept {
    return bulk_energies_;
  }
  /// \return Explicit gradient-energy declarations in insertion order.
  const std::vector<GradientEnergyDecl>& gradientEnergies() const noexcept {
    return gradient_energies_;
  }
  /// \return Declared energy policy.
  EnergyPolicy energyPolicy() const noexcept { return energy_policy_; }
  /// \return True if `setEnergyPolicy()` was called explicitly on this builder.
  bool hasExplicitEnergyPolicy() const noexcept {
    return energy_policy_explicit_;
  }

 private:
  std::string name_{};
  std::vector<FieldDecl> fields_{};
  std::map<std::string, double> parameters_{};
  std::map<std::string, std::string> derived_{};
  std::vector<DerivedLawDecl> derived_laws_{};
  std::vector<Equation> equations_{};
  std::vector<BulkEnergyLaw> bulk_energies_{};
  std::vector<GradientEnergyDecl> gradient_energies_{};
  EnergyPolicy energy_policy_{EnergyPolicy::None};
  bool energy_policy_explicit_{false};
};

/**
 * \brief Resolved, immutable metadata for one field or input slot.
 */
struct ResolvedField {
  std::string name;  ///< Unique semantic field name.
  int slot{0};  ///< Canonical slot index (`Nonconserved` first, `Conserved` second).
  FieldLayout layout{FieldLayout::Nonconserved};  ///< Storage partition.
  FieldRole role{FieldRole::Evolved};  ///< Evolved target or frozen input.
  double stabilization{0.0};  ///< Resolved stabilization constant.
  double gradient_coeff{0.0};  ///< Resolved gradient coefficient.
  bool needs_gradient{false};  ///< True if any operator requires `grad(u)`.
  bool needs_laplacian{false};  ///< True if any operator requires `lap(u)`.
  bool has_flux{false};  ///< True if any operator writes a flux for this slot.

  /// \return True when this field is a read-only input.
  bool isFrozen() const noexcept { return role == FieldRole::Input; }
};

/**
 * \brief Resolved, immutable metadata for one ordered RHS contribution.
 */
struct ResolvedContribution {
  ContributionKind kind{ContributionKind::SelfDiffusion};  ///< Operator kind.
  double sign{1.0};  ///< Sign multiplier (`+1.0` or `-1.0`).
  double coefficient{0.0};  ///< Unnormalized coefficient (`SelfDiffusion` only).
  double normalized_coefficient{0.0};  ///< Coefficient or scale after dividing by `C`.
  std::string expr;  ///< Expression text (`LocalReaction` / `ScaledLaplacian`).
  std::string bulk_law_id;  ///< Referenced bulk-energy law ID (empty if unused).
  std::string bulk_law_version;  ///< Referenced bulk-energy law version tag.
  std::string var_field;  ///< Differentiation field name for bulk-derivative terms.
  std::string transport_input;  ///< Physical gradient operand for transport.
  double normalized_reference{0.0};  ///< Reference divided by the time coefficient.
  double reference{0.0};  ///< Unnormalized numerical reference (transport or GP composition).
  double alpha_mobility{0.0};  ///< Alpha-endpoint mobility (variable GP composition).
  std::vector<std::string> field_deps;  ///< Referenced semantic field names.
  std::vector<int> field_dep_slots;  ///< Canonical slots matching `field_deps`.
  std::vector<std::string> derived_deps;  ///< Direct named pointwise dependencies.
  std::map<std::string, double> param_deps;  ///< Bound parameter values used.
  std::string origin;  ///< Optional diagnostic provenance (excluded from identity).
};

/**
 * \brief Resolved, immutable representation of one target equation.
 */
struct ResolvedEquation {
  std::string target;  ///< Evolved target field name.
  int target_slot{0};  ///< Canonical slot index of `target`.
  double time_coefficient{1.0};  ///< Positive finite time coefficient \verbatim C \endverbatim.
  BalanceClass balance{BalanceClass::Closed};  ///< Resolved balance classification.
  double linear_coeff_k2{0.0};  ///< Normalized coefficient multiplying \verbatim k^2 \endverbatim in `L`.
  double linear_coeff_k4{0.0};  ///< Normalized coefficient multiplying \verbatim k^4 \endverbatim in `L`.
  std::vector<ResolvedContribution> rhs;  ///< Ordered resolved RHS contributions.
  std::vector<DensityGroupInfo> density_groups;  ///< Exact-key grouped densities.
};

/**
 * \brief Execution-backend capability summary for a resolved system.
 */
struct ExecutionCapabilityReport {
  bool host_supported{true};  ///< True when Host execution is supported.
  bool device_portable{true};  ///< True when all kernels are device-portable.
  bool device_compiled{false};  ///< True when GPU device code is compiled in.
  std::string device_refusal_reason;  ///< Explanation when Device cannot execute.

  /**
   * \brief Query whether this system can execute on `exec` in this build.
   * \param exec Requested execution target.
   * \return True when executable, false otherwise.
   */
  bool canRunOn(ExecutionKind exec) const noexcept {
    if (exec == ExecutionKind::Host) {
      return host_supported;
    }
    return device_portable && device_compiled;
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
      return "Host execution is not supported for this system";
    }
    if (!device_refusal_reason.empty()) {
      return device_refusal_reason;
    }
    return "Device execution is not supported for this system";
  }
};

class ResolvedSystem;

namespace detail {
struct ResolvedSystemData;
/**
 * \brief Internal accessor for lowered immutable data stored inside `ResolvedSystem`.
 * \param sys Resolved system handle.
 * \return Const reference to the private resolved payload.
 */
const ResolvedSystemData& resolvedData(const ResolvedSystem& sys);
}  // namespace detail

/**
 * \brief Immutable, value-semantic snapshot produced by `resolve()`.
 *
 * Copying a `ResolvedSystem` shares the immutable internal payload safely.
 * Mutating or destroying the originating `EquationSystem` builder never
 * affects an already-resolved snapshot.
 */
class ResolvedSystem {
 public:
  /// \return System identifier.
  const std::string& name() const noexcept;
  /// \return Total number of fields and inputs.
  int nFields() const noexcept;
  /// \return Number of fields in the leading nonconserved partition.
  int nNonconserved() const noexcept;
  /// \return Number of fields in the trailing conserved partition.
  int nConserved() const noexcept;
  /// \return Number of evolved fields.
  int nEvolved() const noexcept;
  /// \return Number of frozen input fields.
  int nInputs() const noexcept;

  /// \return Canonical ordered field metadata vector.
  const std::vector<ResolvedField>& fields() const noexcept;
  /**
   * \brief Look up field metadata by canonical slot.
   * \param slot Canonical slot index in `[0, nFields())`.
   * \return Const reference to the field metadata.
   * \throws std::out_of_range If `slot` is out of bounds.
   */
  const ResolvedField& field(int slot) const;
  /**
   * \brief Look up field metadata by semantic name.
   * \param name Field or input name.
   * \return Const reference to the field metadata.
   * \throws std::invalid_argument If `name` is unknown.
   */
  const ResolvedField& field(const std::string& name) const;
  /**
   * \brief Return canonical slot index for a semantic field name.
   * \param name Field or input name.
   * \return Slot index in `[0, nFields())`.
   * \throws std::invalid_argument If `name` is unknown.
   */
  int fieldSlot(const std::string& name) const;
  /**
   * \brief Return semantic field name for a canonical slot index.
   * \param slot Canonical slot index in `[0, nFields())`.
   * \return Semantic field name.
   * \throws std::out_of_range If `slot` is out of bounds.
   */
  const std::string& fieldName(int slot) const;

  /// \return Map from semantic field name to canonical slot index.
  const std::map<std::string, int>& nameToSlot() const noexcept;
  /// \return Vector mapping canonical slot index to semantic field name.
  const std::vector<std::string>& slotToName() const noexcept;
  /// \return Resolved parameter map sorted by name.
  const std::map<std::string, double>& parameters() const noexcept;
  /// \return Resolved equations ordered by canonical target slot.
  const std::vector<ResolvedEquation>& equations() const noexcept;
  /**
   * \brief Return the resolved equation governing canonical slot `slot`.
   * \param slot Canonical slot index of an evolved field.
   * \return Const reference to the governing equation.
   * \throws std::out_of_range If `slot` is out of bounds.
   * \throws std::invalid_argument If `slot` is a frozen input field.
   */
  const ResolvedEquation& equationForSlot(int slot) const;

  /// \return Distinct semantic field names read by any RHS contribution.
  const std::vector<std::string>& readFields() const noexcept;
  /// \return Evolved field names written by the system, in canonical order.
  const std::vector<std::string>& writeFields() const noexcept;
  /// \return Resolved bulk free-energy laws declared once for this system.
  const std::vector<ResolvedBulkEnergy>& bulkEnergies() const noexcept;
  /// \return System energy policy.
  EnergyPolicy energyPolicy() const noexcept;
  /// \return True when an energy functional is declared (`policy != None`).
  bool hasEnergy() const noexcept;
  /// \return Execution capability report for this resolved system.
  const ExecutionCapabilityReport& executionCapabilities() const noexcept;

  /// \return Canonical `equation_system_v1` JSON physics definition.
  const std::string& physicsDefinition() const noexcept;
  /// \return Diagnostic FNV-1a-64 fingerprint of `physicsDefinition()`.
  const std::string& fingerprint() const noexcept;
  /// \return Deterministic human-readable summary of the resolved plan.
  std::string planSummary() const;

  /**
   * \brief Compare full canonical physics definitions (never hashes alone).
   * \param other Another resolved system to compare against.
   * \return True when canonical physics definitions are byte-identical.
   */
  bool equivalentPhysics(const ResolvedSystem& other) const noexcept;

  /**
   * \brief Equality operator comparing full canonical physics definitions.
   * \param other Another resolved system to compare against.
   * \return True when `equivalentPhysics(other)` holds.
   */
  bool operator==(const ResolvedSystem& other) const noexcept {
    return equivalentPhysics(other);
  }

  /**
   * \brief Inequality operator comparing full canonical physics definitions.
   * \param other Another resolved system to compare against.
   * \return True when `equivalentPhysics(other)` is false.
   */
  bool operator!=(const ResolvedSystem& other) const noexcept {
    return !equivalentPhysics(other);
  }

 private:
  friend ResolvedSystem resolve(const EquationSystem& system);
  friend const detail::ResolvedSystemData& detail::resolvedData(
      const ResolvedSystem& sys);

  explicit ResolvedSystem(std::shared_ptr<const detail::ResolvedSystemData> data);

  std::shared_ptr<const detail::ResolvedSystemData> data_;
};

/**
 * \brief Validate, normalize, and lower an `EquationSystem` into an immutable snapshot.
 *
 * Purely local: performs no MPI collectives, no FFT planning, and no disk I/O.
 *
 * \param system Mutable builder to validate and snapshot.
 * \return Immutable `ResolvedSystem` independent of subsequent edits to `system`.
 * \throws std::invalid_argument With a structured path (e.g.
 *         `equations[1].rhs[2].coefficient`) on any validation or capacity error.
 */
ResolvedSystem resolve(const EquationSystem& system);

/**
 * \brief Collectively verify that all ranks hold identical resolved physics definitions.
 *
 * Broadcasts rank 0's canonical `physicsDefinition()` over `mpi_comm` and
 * coordinates any mismatch via `core::collectiveFailure` so all participating
 * ranks throw an identical `std::invalid_argument` before subsequent collectives.
 *
 * \param resolved Local immutable resolved system snapshot.
 * \param mpi_comm Opaque `MPI_Comm` pointer (`nullptr` resolves to `Runtime::mpiComm()`).
 * \throws std::invalid_argument If ranks disagree on the canonical physics definition.
 */
void verifyCollectiveAgreement(const ResolvedSystem& resolved,
                               void* mpi_comm = nullptr);

}  // namespace alouette
