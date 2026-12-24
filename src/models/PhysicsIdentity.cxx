// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PhysicsIdentity.cxx
 * \brief Canonical generated-model declarations and mismatch validation.
 * \author Tommaso Barani
 */
#include "alouette/models/PhysicsIdentity.h"
#include "alouette/models/Model.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace alouette {
namespace {
constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
constexpr int kHexWidth = 16;

// The generator resolves coefficients as double. Normalize JSON integers and
// floats alike, so 1, 1.0 and 1e0 do not spuriously identify different physics.
void normalizeNumbers(nlohmann::json& value) {
  if (value.is_number()) {
    double number = value.get<double>();
    if (!std::isfinite(number)) {
      throw std::invalid_argument("physics definition: non-finite number");
    }
    if (number == 0.0) number = 0.0;  // canonical positive zero
    value = number;
  } else if (value.is_structured()) {
    for (auto& child : value) normalizeNumbers(child);
  }
}
}  // namespace

std::string canonicalPhysicsDefinition(const std::string& declaration) {
  try {
    auto spec = nlohmann::json::parse(declaration);
    if (!spec.is_object()) {
      throw std::invalid_argument("physics definition: expected a JSON object");
    }
    for (const char* key : {"grid", "initialCondition", "notes", "description"}) {
      spec.erase(key);
    }
    normalizeNumbers(spec);
    return spec.dump();
  } catch (const nlohmann::json::exception& error) {
    throw std::invalid_argument(std::string("physics definition: ") + error.what());
  }
}

std::string physicsFingerprint(const std::string& declaration) {
  if (declaration.empty()) return {};
  const std::string canonical = canonicalPhysicsDefinition(declaration);
  std::uint64_t hash = kFnvOffset;
  for (const unsigned char byte : canonical) {
    hash ^= byte;
    hash *= kFnvPrime;
  }
  std::ostringstream out;
  out << "alouette-physics-v1:fnv1a64:" << std::hex << std::setfill('0')
      << std::setw(kHexWidth) << hash;
  return out.str();
}

void validatePhysicsDefinition(const Model& model,
                                 const std::string& declaration) {
  const std::string compiled = model.physicsDefinition();
  if (compiled.empty()) {
    throw std::invalid_argument("model '" + model.name() +
                                "' does not provide a compiled physics definition");
  }
  if (canonicalPhysicsDefinition(compiled) !=
      canonicalPhysicsDefinition(declaration)) {
    throw std::invalid_argument(
        "compiled physics mismatch for model '" + model.name() +
        "' (compiled " + physicsFingerprint(compiled) + ", requested " +
        physicsFingerprint(declaration) +
        "). Rebuild after changing the free-energy declaration; grid and "
        "initialCondition may change without rebuilding.");
  }
}
}  // namespace alouette
