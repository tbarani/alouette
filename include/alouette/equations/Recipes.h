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

}  // namespace alouette
