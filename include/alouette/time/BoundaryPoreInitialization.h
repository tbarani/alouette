// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryPoreInitialization.h
 * \brief Initialization controls for the mixed-boundary pore driver.
 * \author Tommaso Barani
 */
#pragma once

#include <functional>
#include <optional>

namespace alouette {
template <class T> class Field;
namespace time {
class BoundaryPoreSolver;

/// Analytic initialization or the reserved, not yet supported reference preparation.
enum class BoundaryPoreInitialization { Analytic, Test5Precalc };

/// Physical coordinates and controls for a fresh analytic start.
struct BoundaryPoreInitialConditions {
  BoundaryPoreInitialization mode = BoundaryPoreInitialization::Analytic; ///< Initialization mode.
  double center_x = 0.0; ///< Pore centre x, including the grid origin.
  double center_y = 0.0; ///< Pore centre y, including the grid origin.
  double radius = 0.0; ///< Pore radius.
  double temperature = 0.0; ///< Linear profile's midpoint temperature.
  double gradient = 0.0; ///< Negative y derivative of the initial temperature.
  bool prepare_heat = false; ///< Joint-test6 heat-only demonstration preparation.
};

/// Read-only stage observer; field references are valid only during the call.
using BoundaryPoreInitialObserver = std::function<void(
    const char*, const Field<double>&, const Field<double>&, const Field<double>&)>;

/// Diagnostics from the optional, zero-source steady heat preparation.
struct BoundaryPoreInitialHeat {
  int iterations; ///< Accepted heat iterations.
  double residual; ///< Heat solver residual.
  double bottom_flux; ///< Integrated outward heat flux at the bottom.
  double top_flux; ///< Integrated outward heat flux at the top.
};

/**
 * \brief Initialize a fresh solver without advancing its clock or relaxing phase.
 * \param solver Solver to initialize; provides the grid, model and heat controls.
 * \param initial Identical initialization settings on all ranks.
 * \param observe Optional observer of named stages (phi, temperature, potential).
 *                Called on all ranks; any observer failure must be collective.
 * \return Heat diagnostics if heat was prepared, otherwise no heat solve.
 * \throws std::invalid_argument If the inputs are invalid or request test5-precalc.
 */
std::optional<BoundaryPoreInitialHeat> initialize_boundary_pore(
    BoundaryPoreSolver& solver, const BoundaryPoreInitialConditions& initial,
    const BoundaryPoreInitialObserver& observe = {});

}  // namespace time
}  // namespace alouette
