// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file Equation.h
 * \brief Pure C++ value types for composable equation contributions and targets.
 * \author Tommaso Barani
 */
#pragma once

#include <string>
#include <vector>

namespace alouette {

/**
 * \brief Canonical spectral/storage partition for a declared field.
 *
 * Nonconserved fields are placed before conserved fields inside the resolved
 * system layout, preserving declaration order within each group. Layout does
 * not imply mass conservation; see `BalanceClass`.
 */
enum class FieldLayout {
  Nonconserved,  ///< Leading partition (legacy Allen-Cahn slot ordering).
  Conserved,     ///< Trailing partition (legacy Cahn-Hilliard slot ordering).
};

/**
 * \brief Role of a declared field within an equation system stage.
 */
enum class FieldRole {
  Evolved,  ///< Updated by exactly one equation in the system.
  Input,    ///< Supplied externally and held constant during the stage.
};

/**
 * \brief Balance classification for an evolved equation.
 */
enum class BalanceClass {
  Auto,         ///< Derive `Driven` if any local reaction is present, else `Closed`.
  Closed,       ///< Explicitly closed balance (refuses local reaction/source terms).
  Driven,       ///< Explicitly driven balance (permits local reaction/source terms).
  Unspecified,  ///< Balance classification intentionally left unspecified.
};

/**
 * \brief Energy/Lyapunov functional declaration policy for a system.
 */
enum class EnergyPolicy {
  None,         ///< No energy functional declared; energy queries must refuse.
  Diagnostic,   ///< Diagnostic functional available without monotonicity guarantee.
  Dissipation,  ///< Dissipation test applicable under stated conditions.
};

/**
 * \brief Supported verified bulk free-energy law families.
 */
enum class BulkEnergyKind {
  DoubleWellZeroOne,    ///< \verbatim W * phi^2 * (1 - phi)^2 \endverbatim (`MaterialLaw::DoubleWell`).
  DoubleWellSymmetric,  ///< \verbatim scale * (u^2 - 1)^2 / 4 \endverbatim (`spinodal_ch` convention).
  MultiPhaseBarrier,    ///< \verbatim m * [sum (eta_i^4/4 - eta_i^2/2) + sum gamma eta_i^2 eta_j^2 + 1/4] \endverbatim.
  GrandPotentialParabolic,  ///< Parabolic phases with one OP or a multi-OP switch.
};

/**
 * \brief Interpolation choices for parabolic grand-potential laws.
 */
enum class GrandPotentialInterpolation {
  Cubic,            ///< \verbatim h(phi) = phi^2 * (3 - 2 * phi) \endverbatim.
  Quintic,          ///< \verbatim h(phi) = phi^3 * (10 - 15 * phi + 6 * phi^2) \endverbatim.
  MultiPhaseSwitch  ///< \verbatim h_a = eta_a^2 / sum_b eta_b^2 \endverbatim.
};

/**
 * \brief One parabolic phase in the generated grand-potential convention.
 *
 * The high-level recipe defines
 * \verbatim
 *   f_a(c) = (c - c_eq_a)^2 / (2 * chi_a) + mu_eq * c + offset_a
 * \endverbatim
 * so the phase composition is \verbatim c_eq_a + chi_a * (mu - mu_eq) \endverbatim.
 */
struct GrandPotentialPhase {
  double chi{1.0};     ///< Strictly positive susceptibility (inverse curvature).
  double c_eq{0.0};    ///< Composition at \verbatim mu = mu_eq \endverbatim.
  double offset{0.0};  ///< Grand-potential offset at \verbatim mu = mu_eq \endverbatim.
};

/**
 * \brief Elementary RHS contribution kinds supported by composable equations.
 */
enum class ContributionKind {
  SelfDiffusion,                    ///< Diagonal diffusion \verbatim +D * lap(u) \endverbatim.
  LocalReaction,                    ///< Pointwise reaction/source \verbatim +r(u, params) \endverbatim.
  DissipativeBiharmonic,            ///< Fourth-order dissipation \verbatim -b * lap^2(u) \endverbatim.
  ScaledLaplacian,                  ///< Scaled Laplacian \verbatim +a * lap(g(u, params)) \endverbatim.
  BulkDerivative,                   ///< Pointwise bulk derivative \verbatim +s * df/du \endverbatim.
  ScaledLaplacianBulkDerivative,    ///< Scaled Laplacian of bulk derivative \verbatim +a * lap(df/du) \endverbatim.
  ConservativeTransport,           ///< Divergence of a scalar-weighted field gradient.
  GrandPotentialPhase,             ///< Two-phase grand-potential order-parameter driving density.
  GrandPotentialComposition,       ///< Compensated constant-mobility grand-potential composition density.
  GrandPotentialVariableComposition  ///< Chain-rule flux with endpoint mobilities and one reference split.
};

/**
 * \brief Numeric coefficient represented either as a literal or a named parameter.
 */
class ScalarRef {
 public:
  /// \brief Construct a literal zero coefficient.
  ScalarRef() = default;

  /**
   * \brief Construct a literal floating-point coefficient.
   * \param value Numeric literal value (validated during `resolve()`).
   */
  ScalarRef(double value);  // NOLINT(google-explicit-constructor)

  /**
   * \brief Construct a reference to a named system parameter.
   * \param param_name Name of a parameter declared on `EquationSystem`.
   * \return A parameter-referencing `ScalarRef`.
   */
  static ScalarRef parameter(std::string param_name);

  /// \return True when this reference names a system parameter.
  bool isParameter() const noexcept { return is_parameter_; }
  /// \return Literal numeric value when `!isParameter()`, else `0.0`.
  double literalValue() const noexcept { return value_; }
  /// \return Referenced parameter name when `isParameter()`, else empty string.
  const std::string& parameterName() const noexcept { return param_name_; }

 private:
  bool is_parameter_{false};
  double value_{0.0};
  std::string param_name_{};
};

/**
 * \brief Immutable-style descriptor for one verified bulk free-energy law.
 *
 * Binds bulk energy evaluation and its analytical partial derivatives together
 * with an explicit law version tag. Declared once on `EquationSystem` so
 * multiple equations referencing the same law never double-count energy.
 */
class BulkEnergyLaw {
 public:
  /// \brief Construct a default empty bulk-energy law descriptor.
  BulkEnergyLaw() = default;

  /// \return Unique identifier of this law declaration within a system.
  const std::string& id() const noexcept { return id_; }
  /// \return Bulk free-energy law family.
  BulkEnergyKind kind() const noexcept { return kind_; }
  /// \return Explicit versioned law string identifier.
  const char* version() const noexcept;
  /// \return Semantic field names participating in this potential.
  const std::vector<std::string>& fields() const noexcept { return fields_; }
  /// \return Scale / barrier height coefficient reference.
  const ScalarRef& scale() const noexcept { return scale_; }
  /// \return Off-diagonal interaction parameter (used for `MultiPhaseBarrier`).
  const ScalarRef& interaction() const noexcept { return interaction_; }
  /// \return Ordered parabolic phase specifications for `GrandPotentialParabolic`.
  const std::vector<GrandPotentialPhase>& grandPotentialPhases() const noexcept {
    return gp_phases_;
  }
  /// \return Interpolation used by `GrandPotentialParabolic`.
  GrandPotentialInterpolation grandPotentialInterpolation() const noexcept {
    return gp_interpolation_;
  }
  /// \return Common chemical-potential shift in the generated convention.
  double grandPotentialMuEq() const noexcept { return gp_mu_eq_; }

 private:
  friend BulkEnergyLaw doubleWellZeroOne(std::string id, std::string field,
                                         ScalarRef barrier_height);
  friend BulkEnergyLaw doubleWellSymmetric(std::string id, std::string field,
                                           ScalarRef scale);
  friend BulkEnergyLaw multiPhaseBarrier(std::string id,
                                         std::vector<std::string> fields,
                                         ScalarRef scale, ScalarRef gamma);
  friend BulkEnergyLaw grandPotentialParabolic(
      std::string id, std::string phi_field, std::string comp_field,
      std::vector<GrandPotentialPhase> phases,
      GrandPotentialInterpolation interpolation, double mu_eq,
      ScalarRef barrier_height);
  friend BulkEnergyLaw grandPotentialParabolic(
      std::string id, std::vector<std::string> phi_fields, std::string comp_field,
      std::vector<GrandPotentialPhase> phases,
      GrandPotentialInterpolation interpolation, double mu_eq,
      ScalarRef barrier_height);

  std::string id_{};
  BulkEnergyKind kind_{BulkEnergyKind::DoubleWellZeroOne};
  std::vector<std::string> fields_{};
  ScalarRef scale_{1.0};
  ScalarRef interaction_{0.0};
  std::vector<GrandPotentialPhase> gp_phases_{};
  GrandPotentialInterpolation gp_interpolation_{GrandPotentialInterpolation::Cubic};
  double gp_mu_eq_{0.0};
};

/**
 * \brief Declare a zero-one double-well bulk energy law.
 *
 * Represents \verbatim f(u) = W * u^2 * (1 - u)^2 \endverbatim backed by
 * `MaterialLaw::DoubleWell` (version `"double_well_zero_one_v1"`).
 *
 * \param id             Unique law identifier within `EquationSystem`.
 * \param field          Name of the field argument.
 * \param barrier_height Non-negative finite barrier height \verbatim W \endverbatim.
 * \return Configured `BulkEnergyLaw` descriptor.
 */
BulkEnergyLaw doubleWellZeroOne(std::string id, std::string field,
                                ScalarRef barrier_height = ScalarRef(1.0));

/**
 * \brief Declare a symmetric double-well bulk energy law (`spinodal_ch` convention).
 *
 * Represents \verbatim f(u) = scale * (u^2 - 1)^2 / 4 \endverbatim backed by
 * `MaterialLaw::MultiPhaseBarrier(scale, 1, 0.0)` (version
 * `"double_well_symmetric_v1"`).
 *
 * \param id    Unique law identifier within `EquationSystem`.
 * \param field Name of the field argument.
 * \param scale Non-negative finite energy scale factor.
 * \return Configured `BulkEnergyLaw` descriptor.
 */
BulkEnergyLaw doubleWellSymmetric(std::string id, std::string field,
                                  ScalarRef scale = ScalarRef(1.0));

/**
 * \brief Declare a multi-phase Moelans barrier bulk energy law.
 *
 * Represents \verbatim B(eta) = m * [sum (eta_i^4/4 - eta_i^2/2) + sum_{i<j} gamma * eta_i^2 * eta_j^2 + 1/4] \endverbatim
 * backed by `MaterialLaw::MultiPhaseBarrier` (version `"multi_phase_barrier_v1"`).
 *
 * \param id     Unique law identifier within `EquationSystem`.
 * \param fields Ordered names of participating fields (`1..64` distinct fields).
 * \param scale  Non-negative finite barrier scale \verbatim m \endverbatim.
 * \param gamma  Finite off-diagonal interaction parameter \verbatim gamma \endverbatim.
 * \return Configured `BulkEnergyLaw` descriptor.
 */
BulkEnergyLaw multiPhaseBarrier(std::string id, std::vector<std::string> fields,
                                ScalarRef scale = ScalarRef(1.0),
                                ScalarRef gamma = ScalarRef(1.5));

/**
 * \brief Declare a two-phase, one-order-parameter parabolic grand-potential law.
 *
 * The phase convention is
 * \verbatim
 *   f_a(c) = (c - c_eq_a)^2 / (2 * chi_a) + mu_eq * c + offset_a
 * \endverbatim
 * with exactly two ordered fields `(phi, c)` and two ordered phases
 * `(alpha, beta)`. The interpolation h(phi) weights alpha and 1-h(phi)
 * weights beta. The barrier scale multiplies the zero-one double well on phi.
 *
 * \param id             Unique law identifier within `EquationSystem`.
 * \param phi_field      Non-conserved order-parameter field name.
 * \param comp_field     Conserved composition field name.
 * \param phases         Exactly two parabolic phase specifications.
 * \param interpolation  Cubic or quintic interpolation.
 * \param mu_eq          Finite common chemical-potential shift.
 * \param barrier_height Non-negative finite double-well barrier height.
 * \return Configured `BulkEnergyLaw` descriptor.
 */
BulkEnergyLaw grandPotentialParabolic(
    std::string id, std::string phi_field, std::string comp_field,
    std::vector<GrandPotentialPhase> phases,
    GrandPotentialInterpolation interpolation, double mu_eq = 0.0,
    ScalarRef barrier_height = ScalarRef(1.0));

/**
 * \brief Declare a multi-order-parameter parabolic grand-potential law.
 *
 * The ordered fields are `(eta_0, ..., eta_{N-1}, c)`, with one phase per OP
 * and `interpolation == MultiPhaseSwitch`. The barrier scale multiplies the
 * sum of zero-one double wells on the OP fields.
 *
 * \param id             Unique law identifier within `EquationSystem`.
 * \param phi_fields     Ordered non-conserved OP field names.
 * \param comp_field     Distinct conserved composition field name.
 * \param phases         One parabolic phase per OP, in matching order.
 * \param interpolation  Must be `MultiPhaseSwitch`.
 * \param mu_eq          Finite common chemical-potential shift.
 * \param barrier_height Non-negative finite double-well barrier height.
 * \return Configured `BulkEnergyLaw` descriptor.
 */
BulkEnergyLaw grandPotentialParabolic(
    std::string id, std::vector<std::string> phi_fields, std::string comp_field,
    std::vector<GrandPotentialPhase> phases,
    GrandPotentialInterpolation interpolation, double mu_eq = 0.0,
    ScalarRef barrier_height = ScalarRef(1.0));

/**
 * \brief One signed mathematical contribution to an equation's RHS.
 *
 * `Contribution` is an immutable-style value type carrying no memory ownership,
 * MPI handles, or backend state. Recipe helpers may tag contributions with a
 * diagnostic `origin` string without changing physics identity.
 */
class Contribution {
 public:
  /// \brief Construct a default empty diffusion contribution.
  Contribution() = default;

  /**
   * \brief Construct a copy with an updated diagnostic origin label.
   * \param origin Human-readable provenance label (excluded from physics identity).
   * \return Copy of this contribution carrying `origin`.
   */
  Contribution withOrigin(std::string origin) const;

  /// \return Contribution kind.
  ContributionKind kind() const noexcept { return kind_; }
  /// \return Sign multiplier (`+1.0` or `-1.0`).
  double sign() const noexcept { return sign_; }
  /// \return Diffusivity reference (used for `SelfDiffusion`).
  const ScalarRef& diffusivity() const noexcept { return diffusivity_; }
  /// \return Scalar coefficient reference (`SelfDiffusion`, `DissipativeBiharmonic`, `ScaledLaplacian`, bulk derivative terms).
  const ScalarRef& coefficient() const noexcept { return diffusivity_; }

  /// \return Physical gradient operand for `ConservativeTransport`.
  const std::string& transportInput() const noexcept { return var_field_; }
  /// \return True when this contribution stores a second multiplicative factor (e.g. `mobility * kappa`).
  bool hasFactor() const noexcept { return has_factor_; }
  /// \return Second multiplicative factor when `hasFactor()` is true, else `1.0`.
  const ScalarRef& factor() const noexcept { return factor_; }
  /// \return Referenced bulk-energy law identifier for bulk-derivative contributions.
  const std::string& bulkLawId() const noexcept { return bulk_law_id_; }
  /// \return Differentiation field name for bulk-derivative contributions.
  const std::string& varField() const noexcept { return var_field_; }
  /// \return Law-backed derived slot read by a grand-potential contribution.
  const std::string& derivedName() const noexcept { return derived_name_; }
  /// \return Alpha-endpoint mobility for variable GP composition transport.
  const ScalarRef& alphaMobility() const noexcept { return alpha_mobility_; }
  /// \return Scalar expression formula (used for `LocalReaction` and `ScaledLaplacian`).
  const std::string& expr() const noexcept { return expr_; }
  /// \return Optional explicit variable dependency list.
  const std::vector<std::string>& deps() const noexcept { return deps_; }
  /// \return Optional diagnostic origin tag (excluded from physics identity).
  const std::string& origin() const noexcept { return origin_; }

 private:
  friend Contribution selfDiffusion(ScalarRef diffusivity);
  friend Contribution selfDiffusion(ScalarRef mobility, ScalarRef kappa);
  friend Contribution reaction(std::string expr, std::vector<std::string> deps);
  friend Contribution transport(std::string input, std::string coefficient_expr, double reference);
  friend Contribution biharmonic(ScalarRef coeff);
  friend Contribution biharmonic(ScalarRef mobility, ScalarRef kappa);
  friend Contribution scaledLaplacian(ScalarRef scale, std::string expr,
                                      std::vector<std::string> deps);
  friend Contribution bulkDerivative(ScalarRef scale, std::string bulk_law_id,
                                     std::string var_field);
  friend Contribution scaledLaplacianBulkDerivative(ScalarRef scale,
                                                    std::string bulk_law_id,
                                                    std::string var_field);
  friend Contribution grandPotentialPhase(ScalarRef scale,
                                          std::string bulk_law_id,
                                          std::string mu_derived);
  friend Contribution grandPotentialComposition(ScalarRef mobility,
                                                ScalarRef reference,
                                                std::string bulk_law_id,
                                                std::string mu_derived);
  friend Contribution grandPotentialVariableComposition(
      ScalarRef alpha_mobility, ScalarRef beta_mobility, ScalarRef reference,
      std::string bulk_law_id, std::string mu_derived);
  friend Contribution operator-(Contribution c);

  ContributionKind kind_{ContributionKind::SelfDiffusion};
  double sign_{1.0};
  ScalarRef diffusivity_{};
  ScalarRef factor_{1.0};
  ScalarRef alpha_mobility_{};
  bool has_factor_{false};
  std::string bulk_law_id_{};
  std::string var_field_{};
  std::string derived_name_{};
  std::string expr_{};
  std::vector<std::string> deps_{};
  std::string origin_{};
};

/**
 * \brief Create a self-diffusion RHS contribution \verbatim +D * lap(u) \endverbatim.
 * \param diffusivity Non-negative finite diffusivity literal or parameter ref.
 * \return Signed diffusion contribution.
 */
Contribution selfDiffusion(ScalarRef diffusivity);

/**
 * \brief Create a factored self-diffusion RHS contribution \verbatim +(mobility * kappa) * lap(u) \endverbatim.
 * \param mobility Non-negative finite mobility literal or parameter ref.
 * \param kappa    Non-negative finite gradient coefficient literal or parameter ref.
 * \return Signed diffusion contribution validating both factors individually.
 */
Contribution selfDiffusion(ScalarRef mobility, ScalarRef kappa);

/**
 * \brief Create a local pointwise reaction/source contribution \verbatim +r(u, params) \endverbatim.
 * \param expr Scalar expression text compiled by `ScalarExpr` during `resolve()`.
 * \param deps Optional explicit dependency names; empty auto-binds identifiers.
 * \return Signed local reaction contribution.
 */
Contribution reaction(std::string expr, std::vector<std::string> deps = {});

/**
 * \brief Create a conservative scalar transport term \verbatim +div(A grad input) \endverbatim.
 * \param input Physical field or frozen input whose filtered spectral gradient is used.
 * \param coefficient_expr Pointwise scalar expression on filtered state (may read derived values).
 * \param reference Optional finite nonnegative numerical reference for positive self transport.
 *        Its Laplacian goes into the implicit symbol and is subtracted once on the filtered
 *        explicit spectrum. It does not change the sampled flux.
 * \return Conservative transport contribution.
 */
Contribution transport(std::string input, std::string coefficient_expr, double reference = 0.0);

/**
 * \brief Create a dissipative biharmonic contribution \verbatim -b * lap^2(u) \endverbatim.
 * \param coeff Non-negative finite biharmonic coefficient \verbatim b >= 0 \endverbatim.
 * \return Signed biharmonic contribution (contributes \verbatim -(b/C) * k^4 \endverbatim).
 */
Contribution biharmonic(ScalarRef coeff);

/**
 * \brief Create a factored dissipative biharmonic contribution \verbatim -(mobility * kappa) * lap^2(u) \endverbatim.
 * \param mobility Non-negative finite mobility literal or parameter ref.
 * \param kappa    Non-negative finite gradient coefficient literal or parameter ref.
 * \return Signed biharmonic contribution validating both factors individually.
 */
Contribution biharmonic(ScalarRef mobility, ScalarRef kappa);

/**
 * \brief Create a scaled Laplacian-of-local-law contribution \verbatim +a * lap(g(u, params)) \endverbatim.
 * \param scale Finite multiplier scale \verbatim a \endverbatim.
 * \param expr  Scalar expression text for \verbatim g(u, params) \endverbatim.
 * \param deps  Optional explicit dependency names; empty auto-binds identifiers.
 * \return Signed scaled-Laplacian contribution (multiplier \verbatim -(a/C) * k^2 \endverbatim).
 */
Contribution scaledLaplacian(ScalarRef scale, std::string expr,
                             std::vector<std::string> deps = {});

/**
 * \brief Create a pointwise bulk free-energy derivative contribution \verbatim +scale * df/d(var_field) \endverbatim.
 * \param scale       Finite multiplier scale (negate with unary `-` for Allen-Cahn).
 * \param bulk_law_id Identifier of a `BulkEnergyLaw` declared on `EquationSystem`.
 * \param var_field   Name of the field argument to differentiate with respect to.
 * \return Signed bulk-derivative contribution (identity multiplier group).
 */
Contribution bulkDerivative(ScalarRef scale, std::string bulk_law_id,
                            std::string var_field);

/**
 * \brief Create a scaled Laplacian of a bulk free-energy derivative \verbatim +scale * lap(df/d(var_field)) \endverbatim.
 * \param scale       Finite multiplier scale (e.g. mobility \verbatim M \endverbatim for Cahn-Hilliard).
 * \param bulk_law_id Identifier of a `BulkEnergyLaw` declared on `EquationSystem`.
 * \param var_field   Name of the field argument to differentiate with respect to.
 * \return Signed scaled-Laplacian bulk-derivative contribution (multiplier \verbatim -(scale/C) * k^2 \endverbatim).
 */
Contribution scaledLaplacianBulkDerivative(ScalarRef scale,
                                           std::string bulk_law_id,
                                           std::string var_field);

/**
 * \brief Create the order-parameter driving density of a two-phase GP law.
 *
 * The positive density is
 * \verbatim
 *   W * g'(phi) + h'(phi) * (omega_alpha(mu) - omega_beta(mu))
 * \endverbatim
 * and uses the law-backed `mu_derived` slot. Negate the contribution for the
 * usual Allen-Cahn mobility factor.
 *
 * \param scale       Finite mobility scale.
 * \param bulk_law_id Identifier of a `GrandPotentialParabolic` law.
 * \param mu_derived  Name of the law-backed chemical-potential derived slot.
 * \return Signed identity-multiplier contribution.
 */
Contribution grandPotentialPhase(ScalarRef scale, std::string bulk_law_id,
                                 std::string mu_derived);

/**
 * \brief Create the compensated constant-mobility GP composition density.
 *
 * The local density is \verbatim M * mu - D_ref * c \endverbatim and its
 * spectral multiplier is \verbatim -q / C \endverbatim. The matching
 * `selfDiffusion(D_ref)` contribution supplies \verbatim L_c = -D_ref*q/C \endverbatim.
 *
 * \param mobility    Non-negative finite constant chemical mobility M.
 * \param reference   Non-negative finite numerical reference diffusivity D_ref.
 * \param bulk_law_id Identifier of a `GrandPotentialParabolic` law.
 * \param mu_derived  Name of the law-backed chemical-potential derived slot.
 * \return Signed scaled-Laplacian-multiplier contribution.
 */
Contribution grandPotentialComposition(ScalarRef mobility, ScalarRef reference,
                                       std::string bulk_law_id,
                                       std::string mu_derived);

/**
 * \brief Create the two-phase variable-mobility GP composition transport.
 *
 * The sampled flux is\verbatim
 *   J = M(phi) / chi(phi) * [grad(c) - h'(phi) (c_alpha-c_beta) grad(phi)]
 * \endverbatim
 * with `M = h*alpha_mobility + (1-h)*beta_mobility`. The reference enters only
 * the implicit/explicit split and is compensated once by the integrator.
 *
 * \param alpha_mobility Non-negative finite alpha-endpoint mobility.
 * \param beta_mobility  Non-negative finite beta-endpoint mobility.
 * \param reference      Non-negative finite numerical reference diffusivity.
 * \param bulk_law_id    Identifier of a two-phase, one-OP GP law.
 * \param mu_derived     Name of the law-backed chemical-potential slot.
 * \return Conservative chain-rule flux contribution.
 */
Contribution grandPotentialVariableComposition(
    ScalarRef alpha_mobility, ScalarRef beta_mobility, ScalarRef reference,
    std::string bulk_law_id, std::string mu_derived);

/**
 * \brief Negate the sign of a contribution.
 * \param c Contribution to negate.
 * \return Copy of `c` with negated `sign()`.
 */
Contribution operator-(Contribution c);

/**
 * \brief One evolved target equation \verbatim C * dt(u) = sum(RHS) \endverbatim.
 */
class Equation {
 public:
  /**
   * \brief Construct an equation for target field `target`.
   * \param target           Name of the evolved field governed by this equation.
   * \param time_coefficient Positive finite time coefficient \verbatim C \endverbatim.
   */
  explicit Equation(std::string target,
                    ScalarRef time_coefficient = ScalarRef(1.0));

  /**
   * \brief Override the time coefficient \verbatim C \endverbatim.
   * \param time_coefficient Positive finite literal or parameter reference.
   * \return Reference to `*this` for fluent chaining.
   */
  Equation& setTimeCoefficient(ScalarRef time_coefficient);

  /**
   * \brief Set the explicit balance classification for this equation.
   * \param balance Desired balance policy (`Auto` by default).
   * \return Reference to `*this` for fluent chaining.
   */
  Equation& setBalance(BalanceClass balance);

  /**
   * \brief Append one signed RHS contribution, preserving insertion order.
   * \param contribution Contribution to append.
   * \return Reference to `*this` for fluent chaining.
   */
  Equation& add(Contribution contribution);

  /**
   * \brief Append an ordered list of RHS contributions.
   * \param contributions Contributions to append in order.
   * \return Reference to `*this` for fluent chaining.
   */
  Equation& add(const std::vector<Contribution>& contributions);

  /// \return Target field name.
  const std::string& target() const noexcept { return target_; }
  /// \return Time coefficient reference.
  const ScalarRef& timeCoefficient() const noexcept { return time_coefficient_; }
  /// \return Configured balance classification.
  BalanceClass balance() const noexcept { return balance_; }
  /// \return Ordered list of RHS contributions.
  const std::vector<Contribution>& rhs() const noexcept { return rhs_; }

 private:
  std::string target_{};
  ScalarRef time_coefficient_{1.0};
  BalanceClass balance_{BalanceClass::Auto};
  std::vector<Contribution> rhs_{};
};

}  // namespace alouette
