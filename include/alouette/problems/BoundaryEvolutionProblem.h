// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryEvolutionProblem.h
 * \brief Generic 2D mixed-boundary semi-implicit diffusion-reaction problem.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/BoundaryFaces.h"
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Coefficient.h"
#include "alouette/core/ConjugateGradient.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/ScalarExpr.h"
#include "alouette/problems/BoundaryCondition.h"
#include "alouette/problems/Problem.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace alouette {

/**
 * \brief Generic 2D mixed-boundary semi-implicit diffusion-reaction `Problem`
 *        built directly on `core::FVOperator2D` and `core::preconditionedCg`:
 * \verbatim
 *   (c / dt) (u^{n+1} - u^n) - div(D(u^n, ...) grad u^{n+1}) = R(u^n, ...)
 * \endverbatim
 *
 * Uses a Jacobi diagonal preconditioner (`1 / diag`) for the SPD linear system
 * `(c / dt * I + A_hom) u^{n+1} = (c / dt) u^n + R + b_bc`. Supports Host
 * directly and stages Device-resident `FieldState` buffers cleanly.
 */
class BoundaryEvolutionProblem final : public Problem {
 public:
  /**
   * \brief Construct a 2D mixed-boundary diffusion-reaction evolution problem.
   * \param name         Human-readable problem identifier.
   * \param grid         Distributed 2D cell-centred boundary grid.
   * \param target_field Name of the evolved scalar field in `FieldState`.
   * \param execution    Execution space (`Host` or `Device`; Host-staged if Device).
   * \throws std::invalid_argument If `name` or `target_field` is empty.
   */
  BoundaryEvolutionProblem(std::string name, core::BoundaryGrid grid,
                           std::string target_field,
                           ExecutionKind execution = ExecutionKind::Host);
  /// \brief Release host or device FV evolution workspace.
  ~BoundaryEvolutionProblem() override;

  /**
   * \brief Set a constant scalar diffusivity `D >= 0`.
   * \param constant_D Finite non-negative diffusivity value.
   * \throws std::invalid_argument If `constant_D` is negative or non-finite.
   */
  void setDiffusivity(double constant_D);

  /**
   * \brief Set diffusivity from a spatio-temporal `Coefficient`.
   * \param coeff Non-null diffusivity coefficient.
   * \throws std::invalid_argument If `coeff` is null.
   */
  void setDiffusivity(std::shared_ptr<const Coefficient> coeff);

  /**
   * \brief Set state-dependent diffusivity `D(u)` evaluated pointwise on `u^n`.
   * \param fn          Non-empty callable mapping scalar `u` to diffusivity `D >= 0`.
   * \param extra_reads Optional additional field names declared in `reads()`.
   * \throws std::invalid_argument If `fn` is empty, any extra field name is empty,
   *         or `execution() == ExecutionKind::Device`.
   */
  void setDiffusivityFn(std::function<double(double u)> fn,
                          std::vector<std::string> extra_reads = {});

  /**
   * \brief Set a portable 1-variable `ScalarExpr` diffusivity `D(u) >= 0`.
   *
   * Evaluates pointwise on both Host and Device without Host-Device staging.
   *
   * \param expr Compiled scalar expression with at most 1 input variable (`u`).
   * \throws std::invalid_argument If `expr` accepts more than 1 variable.
   */
  void setDiffusivityExpr(const ScalarExpr& expr);

  /**
   * \brief Set an explicit volumetric reaction/source coefficient `R(x, t)`.
   * \param coeff Non-null reaction coefficient.
   * \throws std::invalid_argument If `coeff` is null.
   */
  void setReaction(std::shared_ptr<const Coefficient> coeff);

  /**
   * \brief Set the positive mass coefficient `c` multiplying `(u^{n+1} - u^n) / dt`.
   * \param c Strictly positive finite mass scale (default `1.0`).
   * \throws std::invalid_argument If `c` is non-positive or non-finite.
   */
  void setMassScale(double c = 1.0);

  /**
   * \brief Add or override a boundary condition specification.
   * \param bc Boundary side, kind, and value/coefficient specification.
   */
  void addBoundaryCondition(const BoundaryCondition& bc);

  /**
   * \brief Control whether non-Host `FieldState` slabs are refused instead of staged.
   *
   * Defaults to `false` to preserve legacy Wave 3 behavior. Assembled P9
   * `boundary_fv` problems enable this so Device-resident state is rejected
   * without silent Device-to-Host staging.
   *
   * \param require True to refuse non-Host field slabs during `initialize()`/`solve()`.
   */
  void setRequireHostResidency(bool require = true) noexcept;

  /// \return True when non-Host `FieldState` slabs are refused without staging.
  bool requiresHostResidency() const noexcept;

  /// \return Configured execution space (`Host` or `Device`).
  ExecutionKind execution() const noexcept { return execution_; }

  /**
   * \brief Compute the integrated outward flux `-D grad(u) . n` over one face.
   * \param face  Face index: `0` bottom, `1` top, `2` left, `3` right.
   * \param state FieldState holding the target field slab.
   * \return Globally reduced outward flux.
   */
  double boundaryFluxOut(int face, const FieldState& state) const;

  /// \copydoc Problem::name
  std::string name() const override;

  /// \copydoc Problem::reads
  std::vector<std::string> reads() const override;

  /// \copydoc Problem::writes
  std::vector<std::string> writes() const override;

  /**
   * \brief Validate that the target field and any extra reads exist in `state`.
   * \param state Shared field state to validate.
   * \throws std::out_of_range If a required field is missing.
   * \throws std::invalid_argument If any field shape disagrees with `grid_`.
   */
  void initialize(FieldState& state) override;

  /**
   * \brief Capture the accepted target field before a coupled trial.
   * \param state Shared field state before the first sweep.
   * \param dt    Proposed time-step size.
   */
  void beginTrial(const FieldState& state, double dt) override;

  /// \copydoc Problem::update
  void update(FieldState& state) override;

  /// \copydoc Problem::revert
  void revert(FieldState& state) override;

  /**
   * \brief Advance `target_field` across `[t, t + dt]` with Jacobi-preconditioned CG.
   *
   * Optional `solver_params_` overrides: `"max_iter"` (default 500),
   * `"rtol"` (default 1e-10), `"atol"` (default 1e-12).
   * Records `"iterations"`, `"residual"`, `"tolerance"`, `"rtol"`,
   * `"atol"`, and `"rhsNorm"` in `SolveReport::metrics`. The residual and
   * tolerance are comparable absolute weighted norms:
   * \verbatim
   *   tolerance = atol + rtol * rhsNorm
   * \endverbatim
   *
   * \param state Shared field state updated in place.
   * \param t     Start time of the step (must be finite).
   * \param dt    Time-step size (must be strictly positive and finite).
   * \return Solve report with convergence status, iterations, absolute residual,
   *         and the corresponding absolute stopping threshold.
   * \throws std::invalid_argument On invalid `t`, `dt`, boundary conditions,
   *         or slab shapes.
   * \throws std::runtime_error If PCG fails to converge or breaks down.
   */
  SolveReport solve(FieldState& state, double t, double dt) override;

 private:
  enum class DiffusivityMode { Constant, Coefficient, Function, Expr };

  core::BoundaryData buildBoundaryData(double t) const;
  void validateSlab(const Field<double>& field, const std::string& label) const;

  std::string name_;
  core::BoundaryGrid grid_;
  std::string target_field_;
  ExecutionKind execution_;
  CoefficientGrid coeff_grid_;

  DiffusivityMode diff_mode_{DiffusivityMode::Constant};
  double diff_const_{1.0};
  std::shared_ptr<const Coefficient> diff_coeff_;
  std::function<double(double)> diff_fn_;
  CompiledExpr diff_expr_{};
  std::vector<std::string> extra_reads_;

  std::shared_ptr<const Coefficient> reaction_coeff_;
  double mass_scale_{1.0};
  bool require_host_residency_{false};
  std::vector<BoundaryCondition> bcs_;

  struct Trial {
    Field<double> accepted_u;
    SolveReport pending_report;
    bool has_pending{false};
  };

  core::PcgWorkspace pcg_ws_;
  Field<double> u_host_;
  Field<double> d_host_;
  Field<double> r_host_;
  Field<double> mass_host_;
  Field<double> rhs_host_;
  Field<double> bc_rhs_host_;
  Field<double> diag_host_;
  Field<double> x_host_;
  std::unique_ptr<Trial> trial_;
  struct DeviceState;
  std::unique_ptr<DeviceState> device_state_;
  core::BoundaryData last_bdata_{};
  bool has_last_bdata_{false};
};

}  // namespace alouette
