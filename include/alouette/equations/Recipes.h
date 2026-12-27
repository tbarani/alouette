// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file Recipes.h
 * \brief Pure C++ equation recipe helpers expanding to elementary contributions.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"

#include <optional>
#include <string>
#include <vector>

namespace alouette {

/**
 * \brief Build a constant-coefficient heat equation recipe.
 *
 * Expands \verbatim C * dt(T) = div(lambda * grad(T)) \endverbatim into an
 * `Equation` with time coefficient `capacity` and a `selfDiffusion(conductivity)`
 * contribution tagged with origin `"recipe:heat"`. Any subsequent `.add(...)`
 * contribution (such as a volumetric source) is also divided by `capacity`
 * during resolution.
 *
 * \param target       Name of the evolved temperature field.
 * \param capacity     Positive finite heat capacity \verbatim C \endverbatim.
 * \param conductivity Non-negative finite conductivity \verbatim lambda \endverbatim.
 * \return Editable `Equation` value.
 */
Equation heat(std::string target, ScalarRef capacity, ScalarRef conductivity);

/**
 * \brief Build a unit-capacity heat equation recipe.
 *
 * Expands \verbatim dt(T) = div(lambda * grad(T)) \endverbatim.
 *
 * \param target       Name of the evolved temperature field.
 * \param conductivity Non-negative finite conductivity \verbatim lambda \endverbatim.
 * \return Editable `Equation` value.
 */
Equation heat(std::string target, ScalarRef conductivity);

/**
 * \brief Build a constant-diffusivity reaction-diffusion equation recipe.
 *
 * Expands \verbatim C * dt(u) = D * lap(u) + r(u, params) \endverbatim into an
 * `Equation` with time coefficient `time_coefficient`, `selfDiffusion(diffusivity)`,
 * and `reaction(reaction_expr, deps)`, each tagged with origin
 * `"recipe:reaction_diffusion"`.
 *
 * \param target           Name of the evolved field.
 * \param time_coefficient Positive finite time coefficient \verbatim C \endverbatim.
 * \param diffusivity      Non-negative finite diffusivity \verbatim D \endverbatim.
 * \param reaction_expr    Scalar expression text for the local reaction/source.
 * \param deps             Optional explicit dependency names (empty auto-binds).
 * \return Editable `Equation` value.
 */
Equation reactionDiffusion(std::string target, ScalarRef time_coefficient,
                           ScalarRef diffusivity, std::string reaction_expr,
                           std::vector<std::string> deps = {});

/**
 * \brief Build a unit-time-coefficient reaction-diffusion equation recipe.
 *
 * Expands \verbatim dt(u) = D * lap(u) + r(u, params) \endverbatim.
 *
 * \param target        Name of the evolved field.
 * \param diffusivity   Non-negative finite diffusivity \verbatim D \endverbatim.
 * \param reaction_expr Scalar expression text for the local reaction/source.
 * \param deps          Optional explicit dependency names (empty auto-binds).
 * \return Editable `Equation` value.
 */
Equation reactionDiffusion(std::string target, ScalarRef diffusivity,
                           std::string reaction_expr,
                           std::vector<std::string> deps = {});

/**
 * \brief Build a closed Allen-Cahn equation recipe.
 *
 * Expands \verbatim C * dt(phi) = L_phi * kappa * lap(phi) - L_phi * df/d(phi) \endverbatim
 * into `selfDiffusion(mobility, kappa)` and `-bulkDerivative(mobility, bulk_law_id, target)`,
 * tagged with origin `"recipe:allen_cahn"`. Declare the same `kappa` for energy
 * via `EquationSystem::setGradientEnergy` or `addField(..., kappa)`;
 * resolution rejects a mismatch. A matching recipe contributes to a
 * continuous dissipation proof, not a guarantee of monotonicity at every time step.
 *
 * \param target           Name of the evolved order parameter field.
 * \param time_coefficient Positive finite time coefficient \verbatim C \endverbatim.
 * \param mobility         Non-negative finite constant mobility \verbatim L_phi \endverbatim.
 * \param kappa            Non-negative finite gradient coefficient \verbatim kappa \endverbatim.
 * \param bulk_law_id      Identifier of a `BulkEnergyLaw` declared on `EquationSystem`.
 * \return Editable `Equation` value.
 */
Equation allenCahn(std::string target, ScalarRef time_coefficient,
                   ScalarRef mobility, ScalarRef kappa,
                   std::string bulk_law_id);

/**
 * \brief Build a unit-time-coefficient Allen-Cahn equation recipe.
 *
 * Expands \verbatim dt(phi) = L_phi * kappa * lap(phi) - L_phi * df/d(phi) \endverbatim.
 *
 * \param target      Name of the evolved order parameter field.
 * \param mobility    Non-negative finite constant mobility \verbatim L_phi \endverbatim.
 * \param kappa       Non-negative finite gradient coefficient \verbatim kappa \endverbatim.
 * \param bulk_law_id Identifier of a `BulkEnergyLaw` declared on `EquationSystem`.
 * \return Editable `Equation` value.
 */
Equation allenCahn(std::string target, ScalarRef mobility, ScalarRef kappa,
                   std::string bulk_law_id);

/**
 * \brief Build a constant-mobility Cahn-Hilliard equation recipe.
 *
 * Expands \verbatim C * dt(c) = -M * kappa * lap^2(c) + M * lap(df/dc) \endverbatim
 * into `biharmonic(mobility, kappa)` and `scaledLaplacianBulkDerivative(mobility, bulk_law_id, target)`,
 * tagged with origin `"recipe:cahn_hilliard"`. Declare the same `kappa` for energy
 * via `EquationSystem::setGradientEnergy` or `addField(..., kappa)`;
 * resolution rejects a mismatch. Callers may append `.add(reaction(...))`
 * without modifying the recipe to form a driven Cahn-Hilliard equation; the reaction
 * stays in its own identity multiplier group rather than being differentiated by `M * lap`.
 *
 * \param target           Name of the evolved conserved field.
 * \param time_coefficient Positive finite time coefficient \verbatim C \endverbatim.
 * \param mobility         Non-negative finite constant mobility \verbatim M \endverbatim.
 * \param kappa            Non-negative finite gradient coefficient \verbatim kappa \endverbatim.
 * \param bulk_law_id      Identifier of a `BulkEnergyLaw` declared on `EquationSystem`.
 * \return Editable `Equation` value.
 */
Equation cahnHilliard(std::string target, ScalarRef time_coefficient,
                      ScalarRef mobility, ScalarRef kappa,
                      std::string bulk_law_id);

/**
 * \brief Build a unit-time-coefficient constant-mobility Cahn-Hilliard equation recipe.
 *
 * Expands \verbatim dt(c) = -M * kappa * lap^2(c) + M * lap(df/dc) \endverbatim.
 *
 * \param target      Name of the evolved conserved field.
 * \param mobility    Non-negative finite constant mobility \verbatim M \endverbatim.
 * \param kappa       Non-negative finite gradient coefficient \verbatim kappa \endverbatim.
 * \param bulk_law_id Identifier of a `BulkEnergyLaw` declared on `EquationSystem`.
 * \return Editable `Equation` value.
 */
Equation cahnHilliard(std::string target, ScalarRef mobility, ScalarRef kappa,
                      std::string bulk_law_id);

/**
 * \brief Parameters for the two-phase, one-OP GP recipe.
 *
 * The stored fields are named `phi` and `c`. Each phase uses the generated
 * convention
 * \verbatim
 *   f_a(c) = (c - c_eq_a)^2 / (2 * chi_a) + mu_eq * c + offset_a
 * \endverbatim
 * and the order parameter uses h(phi) for alpha and 1-h(phi) for beta.
 */
struct GrandPotentialParams {
  GrandPotentialPhase alpha{};  ///< Phase weighted by h(phi).
  GrandPotentialPhase beta{};   ///< Phase weighted by 1-h(phi).
  double mu_eq{0.0};            ///< Common finite chemical-potential shift.
  double mobility{0.0};         ///< Constant M, or beta endpoint when alpha_mobility is set.
  double phi_mobility{1.0};     ///< Allen-Cahn mobility L_phi >= 0.
  double barrier_W{0.0};        ///< Zero-one double-well barrier W >= 0.
  double kappa{0.0};            ///< Order-parameter gradient coefficient >= 0.
  double stabilization{0.0};    ///< Order-parameter SSI stabilization S >= 0.
  double reference_diffusivity{-1.0};  ///< D_ref >= 0, or -1 for M/min(chi).
  GrandPotentialInterpolation interpolation{GrandPotentialInterpolation::Cubic};
  /// Optional alpha-endpoint mobility; presence selects chain-rule flux transport.
  std::optional<double> alpha_mobility{};
};

/**
 * \brief Build the two-phase, one-order-parameter GP system.
 *
 * The composition split is exactly
 * \verbatim
 *   L_c = -D_ref * q,  P_c = -q,  n_c = M * mu - D_ref * c
 * \endverbatim
 * with D_ref numerical and automatic D_ref = M/min(chi_alpha, chi_beta) when
 * `reference_diffusivity == -1`. The order parameter uses the matching
 * Allen-Cahn gradient term and the GP driving density. The law-backed derived
 * output `mu` is available through `SpectralModel::derivedField`.
 *
 * Leaving `alpha_mobility` unset preserves the diagonal constant-M path above.
 * Setting it selects flux transport with `mobility` as the beta endpoint, even
 * when both endpoints are equal. Automatic variable-path D_ref is
 * `max(M_alpha, M_beta)/min(chi_alpha, chi_beta)`.
 *
 * \param params GP thermodynamic, mobility, interpolation and split parameters.
 * \return Editable EquationSystem builder; pass it to assembleSpectral.
 * \throws std::invalid_argument On invalid susceptibility or other invalid parameters.
 */
EquationSystem grandPotential(const GrandPotentialParams& params);

/**
 * \brief Parameters for the validated multi-OP, constant-mobility GP recipe.
 *
 * One OP and one parabolic phase are required per array entry. The switch
 * weights are `h_a = eta_a^2/sum_b eta_b^2`; degenerate zero/non-finite switch
 * states are rejected during evaluation rather than assigned equal weights.
 */
struct MultiOpGrandPotentialParams {
  std::vector<std::string> phi_fields{};  ///< Ordered OP names, at least two.
  std::string comp_field{"c"};          ///< Distinct conserved composition field.
  std::vector<GrandPotentialPhase> phases{};  ///< One phase per OP.
  double mu_eq{0.0};
  double mobility{0.0};
  double phi_mobility{1.0};
  double barrier_W{0.0};  ///< Multiplies the sum of zero-one OP double wells.
  double kappa{0.0};
  double stabilization{0.0};
  double reference_diffusivity{-1.0};
  GrandPotentialInterpolation interpolation{GrandPotentialInterpolation::MultiPhaseSwitch};
};

/**
 * \brief Build a multi-OP, constant-mobility GP system.
 *
 * Matches the GrandPotentialTerm multi-phase-switch convention and preserves
 * the constant-M split `L_c=-D_ref*q`, `P_c=-q`, `n_c=M*mu-D_ref*c`.
 * Variable mobility is intentionally limited to the two-phase overload above.
 *
 * \param params Multi-OP fields, phases, mobilities and numerical split.
 * \return Editable EquationSystem builder; pass it to assembleSpectral.
 * \throws std::invalid_argument On invalid counts, names, interpolation or parameters.
 */
EquationSystem grandPotential(const MultiOpGrandPotentialParams& params);

// Parameter type defined in alouette/models/ThermalPhaseField.h; callers of
// thermalPhaseField include that header for the complete type.
struct ThermalPhaseFieldParams;

/**
 * \brief Build the coupled thermal / phase-field recipe of ThermalPhaseField.
 *
 * Assembles the two-field system (phi, H) with
 * \verbatim H = cp*T - S_L*h(phi) \endverbatim, the phase driving derivative
 * at FIXED T, the chain-rule flux
 * \verbatim J_H = alpha(phi)*(grad H + S_L*h'(phi)*grad phi)/cp \endverbatim
 * carried as conservative transport, the implicit reference split A*lap(H)
 * with \verbatim A = (alpha_alpha + alpha_beta)/(2*cp) \endverbatim, and an
 * optional spatially uniform signed volumetric source Q on H. The temperature
 * is reported through the derived output T (and the conductivity through
 * alpha); neither is evolved. The barrier energy W*g(phi) is attached as a
 * diagnostic bulk law.
 *
 * \param params Thermal parameters, identical to ThermalPhaseFieldParams and
 *        validated exactly like the ThermalPhaseField constructor.
 * \param Q      Signed uniform volumetric heat source on H (default zero).
 * \return Editable EquationSystem builder; pass it to assembleSpectral.
 * \throws std::invalid_argument On the same invalid parameters as
 *         ThermalPhaseField, or on a non-finite Q.
 */
EquationSystem thermalPhaseField(const ThermalPhaseFieldParams& params,
                                 double Q = 0.0);

}  // namespace alouette
