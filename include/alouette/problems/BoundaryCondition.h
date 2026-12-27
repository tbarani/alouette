// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryCondition.h
 * \brief Boundary side, kind, and value/coefficient specifications.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Coefficient.h"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

namespace alouette {

/**
 * \brief Domain boundary face selection for non-periodic problems.
 */
enum class BoundarySide {
  XMin,   ///< Minimum-x boundary (`x = x_origin`).
  XMax,   ///< Maximum-x boundary (`x = x_origin + Lx`).
  YMin,   ///< Minimum-y boundary (`y = y_origin`).
  YMax,   ///< Maximum-y boundary (`y = y_origin + Ly`).
  XBoth,  ///< Both `XMin` and `XMax` boundaries.
  YBoth,  ///< Both `YMin` and `YMax` boundaries.
  All     ///< All domain boundaries.
};

/**
 * \brief Physical type of boundary condition applied on a `BoundarySide`.
 */
enum class BoundaryKind {
  Insulated,  ///< Homogeneous Neumann (zero normal flux).
  Dirichlet   ///< Prescribed scalar value or spatio-temporal coefficient.
};

/**
 * \brief Boundary condition specification pairing a side, kind, and data.
 *
 * For `BoundaryKind::Dirichlet`, if `coefficient` is non-null it takes
 * precedence over the constant scalar `value`.
 */
struct BoundaryCondition {
  BoundarySide side{BoundarySide::All};  ///< Target boundary face selection.
  BoundaryKind kind{BoundaryKind::Insulated};  ///< Condition kind.
  double value{0.0};  ///< Constant value for uniform Dirichlet conditions.
  std::shared_ptr<const Coefficient> coefficient{};  ///< Optional varying Dirichlet data.

  /**
   * \brief Create a homogeneous Neumann (insulated) boundary condition.
   * \param side Target boundary face selection.
   * \return Configured insulated `BoundaryCondition`.
   */
  static BoundaryCondition insulated(BoundarySide side) noexcept {
    BoundaryCondition bc;
    bc.side = side;
    bc.kind = BoundaryKind::Insulated;
    bc.value = 0.0;
    return bc;
  }

  /**
   * \brief Create a uniform Dirichlet boundary condition.
   * \param side  Target boundary face selection.
   * \param value Constant finite boundary value.
   * \return Configured Dirichlet `BoundaryCondition`.
   * \throws std::invalid_argument If `value` is not finite.
   */
  static BoundaryCondition dirichlet(BoundarySide side, double value) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument(
          "BoundaryCondition::dirichlet: value must be finite");
    }
    BoundaryCondition bc;
    bc.side = side;
    bc.kind = BoundaryKind::Dirichlet;
    bc.value = value;
    return bc;
  }

  /**
   * \brief Create a coefficient-backed Dirichlet boundary condition.
   *
   * The direct FV problems evaluate one value at each face midpoint, not
   * a profile along the face. The assembled FV subset requires constant data.
   * \param side  Target boundary face selection.
   * \param coeff Non-null coefficient providing boundary values.
   * \return Configured Dirichlet `BoundaryCondition`.
   * \throws std::invalid_argument If `coeff` is null.
   */
  static BoundaryCondition dirichlet(BoundarySide side,
                                     std::shared_ptr<const Coefficient> coeff) {
    if (!coeff) {
      throw std::invalid_argument(
          "BoundaryCondition::dirichlet: coefficient must not be null");
    }
    BoundaryCondition bc;
    bc.side = side;
    bc.kind = BoundaryKind::Dirichlet;
    bc.value = 0.0;
    bc.coefficient = std::move(coeff);
    return bc;
  }
};

}  // namespace alouette
