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
 * \brief Elementary RHS contribution kinds supported in P1.
 */
enum class ContributionKind {
  SelfDiffusion,          ///< Diagonal diffusion \verbatim +D * lap(u) \endverbatim.
  LocalReaction,          ///< Pointwise reaction/source \verbatim +r(u, params) \endverbatim.
  DissipativeBiharmonic,  ///< Fourth-order dissipation \verbatim -b * lap^2(u) \endverbatim.
  ScaledLaplacian,        ///< Scaled Laplacian \verbatim +a * lap(g(u, params)) \endverbatim.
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
  /// \return Scalar coefficient reference (`SelfDiffusion`, `DissipativeBiharmonic`, `ScaledLaplacian`).
  const ScalarRef& coefficient() const noexcept { return diffusivity_; }
  /// \return Scalar expression formula (used for `LocalReaction` and `ScaledLaplacian`).
  const std::string& expr() const noexcept { return expr_; }
  /// \return Optional explicit variable dependency list.
  const std::vector<std::string>& deps() const noexcept { return deps_; }
  /// \return Optional diagnostic origin tag (excluded from physics identity).
  const std::string& origin() const noexcept { return origin_; }

 private:
  friend Contribution selfDiffusion(ScalarRef diffusivity);
  friend Contribution reaction(std::string expr, std::vector<std::string> deps);
  friend Contribution biharmonic(ScalarRef coeff);
  friend Contribution scaledLaplacian(ScalarRef scale, std::string expr,
                                      std::vector<std::string> deps);
  friend Contribution operator-(Contribution c);

  ContributionKind kind_{ContributionKind::SelfDiffusion};
  double sign_{1.0};
  ScalarRef diffusivity_{};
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
 * \brief Create a local pointwise reaction/source contribution \verbatim +r(u, params) \endverbatim.
 * \param expr Scalar expression text compiled by `ScalarExpr` during `resolve()`.
 * \param deps Optional explicit dependency names; empty auto-binds identifiers.
 * \return Signed local reaction contribution.
 */
Contribution reaction(std::string expr, std::vector<std::string> deps = {});

/**
 * \brief Create a dissipative biharmonic contribution \verbatim -b * lap^2(u) \endverbatim.
 * \param coeff Non-negative finite biharmonic coefficient \verbatim b >= 0 \endverbatim.
 * \return Signed biharmonic contribution (contributes \verbatim -(b/C) * k^4 \endverbatim).
 */
Contribution biharmonic(ScalarRef coeff);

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
