// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file Recipes.h
 * \brief Pure C++ equation recipe helpers expanding to elementary contributions.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/equations/Equation.h"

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

}  // namespace alouette
