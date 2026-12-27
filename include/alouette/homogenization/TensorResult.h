// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file TensorResult.h
 * \brief Shared typed evidence for homogenized tensor results.
 * \author Tommaso Barani
 */
#pragma once

#include <limits>

namespace alouette {
namespace homogenization {

/// The mathematical object stored in a typed homogenization result.
enum class TensorKind {
  Secant,            ///< Mean response to finite unit loads.
  ConsistentTangent  ///< Derivative at one accepted state.
};

/**
 * \brief Convergence evidence for one unit-load column.
 *
 * An unattempted column has \c attempted == false. Its iteration count is zero
 * and its residual is positive infinity; these values never describe an earlier
 * solve. An attempted column records the monitor and count of that column only.
 */
struct SolveEvidence {
  /// Whether this column's solve was attempted.
  bool attempted{false};
  /// Whether this column reached its tolerance within its iteration budget.
  bool converged{false};
  /// Outer iterations run for this column.
  int iterations{0};
  /// Final convergence monitor for this column, or infinity if none was measured.
  double residual{std::numeric_limits<double>::infinity()};
};

}  // namespace homogenization
}  // namespace alouette
