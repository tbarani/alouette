// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PhysicsIdentity.h
 * \brief Canonical generated-model declarations and mismatch validation.
 * \author Tommaso Barani
 */
#pragma once

#include <string>

namespace alouette {
class Model;

/**
 * \brief Canonicalize a declaration, excluding only top-level run annotations.
 * \param declaration JSON object text; numeric values use binary64 semantics.
 * \return Sorted compact JSON, without grid, initialCondition, notes or description.
 * \throws std::invalid_argument For invalid JSON, non-objects or non-finite numbers.
 */
std::string canonicalPhysicsDefinition(const std::string& declaration);

/**
 * \brief A versioned diagnostic fingerprint, not a cryptographic authenticator.
 * \param declaration JSON declaration; empty means identity is unavailable.
 * \return FNV-1a-64 over the canonical definition, or an empty string.
 * Exact canonical definitions, not hashes, are compared at trust boundaries.
 */
std::string physicsFingerprint(const std::string& declaration);

/**
 * \brief Refuse a runtime declaration that differs from compiled physics.
 * \param model The compiled generated model.
 * \param declaration Runtime JSON declaration, including optional grid/IC.
 * \throws std::invalid_argument For unavailable identity or mismatched physics.
 */
void validatePhysicsDefinition(const Model& model,
                                 const std::string& declaration);
}  // namespace alouette
