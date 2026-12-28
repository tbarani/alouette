// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file SteadyConductionProblem.h
 * \brief Generic 2D mixed-boundary steady conduction problem.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Coefficient.h"
#include "alouette/core/Execution.h"
#include "alouette/core/FieldState.h"
#include "alouette/problems/BoundaryCondition.h"
#include "alouette/problems/Problem.h"
#include "alouette/thermal/BoundaryConduction.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace alouette {

/**
 * \brief Generic steady conduction `Problem` solving:
 * \verbatim
 *   -div(k(x) grad T) = S(x)
 * \endverbatim
 * on a 2D cell-centred `core::BoundaryGrid` via `thermal::BoundaryConduction`.
 *
 * Supports spatially/temporally varying `Coefficient` inputs, direct field
 * references, and field-to-conductivity transfer laws. Device-resident fields
 * in `FieldState` are staged cleanly to and from Host buffers.
 */
class SteadyConductionProblem final : public Problem {
 public:
  /**
   * \brief Construct a steady conduction problem on a 2D boundary grid.
   * \param name         Human-readable problem identifier.
   * \param grid         Distributed 2D cell-centred boundary grid.
   * \param target_field Name of the temperature field written in `FieldState`.
   * \param execution    Execution space (`Host` or `Device`; Host-staged if Device).
   * \throws std::invalid_argument If `name` or `target_field` is empty.
   */
  SteadyConductionProblem(std::string name, core::BoundaryGrid grid,
                          std::string target_field = "T",
                          ExecutionKind execution = ExecutionKind::Host);
  /// \brief Release host or device solver workspace.
  ~SteadyConductionProblem() override;

  /**
   * \brief Set thermal conductivity from an analytic/grid `Coefficient`.
   * \param coeff Non-null conductivity coefficient.
   * \throws std::invalid_argument If `coeff` is null.
   */
  void setConductivity(std::shared_ptr<const Coefficient> coeff);

  /**
   * \brief Read thermal conductivity directly from a named `FieldState` field.
   * \param field_name Non-empty field name providing positive conductivity values.
   * \throws std::invalid_argument If `field_name` is empty.
   */
  void setConductivityField(const std::string& field_name);

  /**
   * \brief Read a state field and map its values through a `Coefficient` law.
   *
   * Evaluates `law->evalPoint(v, 0.0, 0.0, Lx, Ly, 1.0, t)` for each cell
   * value `v` when `law` is non-null, or uses `v` directly when `law` is null.
   *
   * \param field_name Non-empty field name read from `FieldState`.
   * \param law        Optional coefficient law mapping field value `v` (as `x`) to `k`.
   * \throws std::invalid_argument If `field_name` is empty.
   */
  void setConductivityField(const std::string& field_name,
                              std::shared_ptr<const Coefficient> law);

  /**
   * \brief Read a state field and map its values pointwise to conductivity `k`.
   * \param field_name Non-empty field name read from `FieldState`.
   * \param map_fn     Non-empty callable mapping scalar field value to conductivity.
   * \throws std::invalid_argument If `field_name` is empty or `map_fn` is empty.
   */
  void setConductivityField(const std::string& field_name,
                              std::function<double(double)> map_fn);

  /**
   * \brief Set volumetric heat source from a `Coefficient` (defaults to 0).
   * \param coeff Non-null source coefficient.
   * \throws std::invalid_argument If `coeff` is null.
   */
  void setSource(std::shared_ptr<const Coefficient> coeff);

  /**
   * \brief Read volumetric heat source directly from a named `FieldState` field.
   * \param field_name Non-empty field name providing volumetric source values.
   * \throws std::invalid_argument If `field_name` is empty.
   */
  void setSourceField(const std::string& field_name);

  /**
   * \brief Add or override a boundary condition specification.
   * \param bc Boundary side, kind, and value/coefficient specification.
   */
  void addBoundaryCondition(const BoundaryCondition& bc);

  /// \copydoc Problem::name
  std::string name() const override;

  /// \copydoc Problem::reads
  std::vector<std::string> reads() const override;

  /// \copydoc Problem::writes
  std::vector<std::string> writes() const override;

  /**
   * \brief Validate that the target field and all input fields exist in `state`.
   * \param state Shared field state to validate.
   * \throws std::out_of_range If a required field is missing.
   * \throws std::invalid_argument If any field shape disagrees with `grid_`.
   */
  void initialize(FieldState& state) override;

  /**
   * \brief Solve `-div(k grad T) = S` into `state.current(target_field)`.
   *
   * Optional `solver_params_` overrides: `"max_iter"` (default 500),
   * `"rtol"` (default 1e-10), `"atol"` (default 1e-12).
   * Records `"iterations"`, `"residual"`, `"rhs_norm"`, `"sourceIntegral"`,
   * `"heat_out_bottom"`, `"heat_out_top"`, `"heat_out_left"`,
   * `"heat_out_right"`, and `"balance_error"` in `SolveReport::metrics`.
   *
   * \param state Shared field state providing inputs and receiving the temperature.
   * \param t     Current simulation time (for time-varying coefficients/BCs).
   * \param dt    Time-step size (unused by steady conduction, must be finite).
   * \return Solve report with convergence status and heat-balance metrics.
   * \throws std::logic_error If conductivity has not been configured.
   * \throws std::invalid_argument On invalid boundary conditions or slab shapes.
   * \throws std::runtime_error If PCG fails to converge or returns non-finite data.
   */
  SolveReport solve(FieldState& state, double t, double dt) override;

 private:
  enum class ConductivityMode { Unset, Coefficient, Field };
  enum class SourceMode { Zero, Coefficient, Field };

  thermal::BoundaryData buildBoundaryData(double t) const;
  void ensureSolver(const thermal::BoundaryData& bdata);
  void validateSlab(const Field<double>& field, const std::string& label) const;

  std::string name_;
  core::BoundaryGrid grid_;
  std::string target_field_;
  ExecutionKind execution_;
  CoefficientGrid coeff_grid_;

  ConductivityMode k_mode_{ConductivityMode::Unset};
  std::shared_ptr<const Coefficient> k_coeff_;
  std::string k_field_;
  std::shared_ptr<const Coefficient> k_law_;
  std::function<double(double)> k_map_fn_;

  SourceMode s_mode_{SourceMode::Zero};
  std::shared_ptr<const Coefficient> s_coeff_;
  std::string s_field_;

  std::vector<BoundaryCondition> bcs_;
  std::unique_ptr<thermal::BoundaryConduction> solver_;
  thermal::BoundaryData cached_bdata_{};
  bool has_cached_bdata_{false};

  Field<double> k_host_;
  Field<double> s_host_;
  Field<double> aux_host_;

  struct DeviceState;
  std::unique_ptr<DeviceState> device_state_;
};

}  // namespace alouette
