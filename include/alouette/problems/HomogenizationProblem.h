// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file HomogenizationProblem.h
 * \brief Periodic thermal and elastic homogenization problem wrapping
 *        `PhaseFieldMap`, `ThermalCell`, and `MechanicsCell`.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Execution.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/homogenization/thermal/ThermalCell.h"
#include "alouette/problems/Problem.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace alouette {

/**
 * \brief Physical homogenization problem kind for `HomogenizationProblem`.
 */
enum class HomogenizationKind {
  Thermal,  ///< Effective thermal conductivity tensor via `ThermalCell`.
  Elastic   ///< Effective elastic stiffness tensor via `MechanicsCell`.
};

/**
 * \brief Periodic homogenization `Problem` evaluating `PhaseFieldMap` and
 *        `ThermalCell` or `MechanicsCell` on a configurable step cadence.
 *
 * For `HomogenizationKind::Thermal`, `lastEffectiveTensor()` stores the 3x3
 * row-major effective conductivity tensor `k_eff` (9 entries; `k_eff_xx`,
 * `k_eff_yy`, and in 3D `k_eff_zz` recorded in metrics).
 * For `HomogenizationKind::Elastic`, `lastEffectiveTensor()` stores the 6x6
 * row-major effective stiffness tensor `C_eff` in TFEL true-shear order
 * (36 entries; diagonal components including `C_eff_00`, `C_eff_11`,
 * `C_eff_55` recorded in metrics).
 */
class HomogenizationProblem final : public Problem {
 public:
  /**
   * \brief Construct a periodic homogenization problem.
   * \param name      Human-readable problem identifier.
   * \param grid      Global periodic spectral grid.
   * \param kind      `HomogenizationKind::Thermal` or `HomogenizationKind::Elastic`.
   * \param execution Execution space (`Host` or `Device`).
   * \param mpi_comm  Optional opaque `MPI_Comm` pointer (`nullptr` uses
   *                  `Runtime::mpiComm()`).
   * \throws std::invalid_argument If `name` is empty.
   */
  HomogenizationProblem(std::string name, const SpectralGrid& grid,
                        HomogenizationKind kind,
                        ExecutionKind execution = ExecutionKind::Host,
                        void* mpi_comm = nullptr);
  ~HomogenizationProblem() override;

  /**
   * \brief Select the phase field and coexistence composition pair `(phi0, phi1)`.
   * \param field_name Name of the phase field in `FieldState`.
   * \param phi_phase0 Phase-0 coexistence value (must satisfy `phi_phase0 < phi_phase1`).
   * \param phi_phase1 Phase-1 coexistence value.
   * \throws std::invalid_argument If `field_name` is empty, values are non-finite,
   *         or `phi_phase0 >= phi_phase1`.
   */
  void setPhaseField(const std::string& field_name, double phi_phase0 = 0.0,
                       double phi_phase1 = 1.0);

  /**
   * \brief Configure scalar property interpolation for thermal homogenization.
   * \param rule  `ScalarMap` interpolation rule applied across the interface band.
   * \param prop0 Phase-0 positive finite conductivity.
   * \param prop1 Phase-1 positive finite conductivity.
   * \throws std::invalid_argument If either property is non-positive or non-finite.
   */
  void setScalarMap(homogenization::composite::ScalarMap rule, double prop0,
                      double prop1);

  /**
   * \brief Configure two isotropic elastic phases for `LaminateLaw` + `MechanicsCell`.
   *
   * Converts `(E, nu)` to Lamé parameters:
   * \verbatim
   *   mu     = E / (2 (1 + nu))
   *   lambda = E nu / ((1 + nu) (1 - 2 nu))
   * \endverbatim
   *
   * \param E0  Phase-0 Young's modulus (`> 0`).
   * \param nu0 Phase-0 Poisson's ratio (`-1 < nu0 < 0.5`).
   * \param E1  Phase-1 Young's modulus (`> 0`).
   * \param nu1 Phase-1 Poisson's ratio (`-1 < nu1 < 0.5`).
   * \throws std::invalid_argument If any parameter is non-finite or out of range.
   */
  void setElasticIsotropicPhases(double E0, double nu0, double E1,
                                    double nu1);

  /**
   * \brief Set how often homogenization is evaluated.
   * \param every_steps Positive integer cadence (`1` runs every step).
   *
   * Outside a trial each `solve()` call is one step; inside a trial the
   * cadence advances once per accepted step, so every `solve()` call of the
   * same trial shares one schedule. Explicit trial conductivity overrides
   * force evaluation even off cadence. The cadence and step count must
   * agree across every rank of the problem communicator: `beginTrial` and
   * `solve` refuse collectively on rank-disagreeing values before any
   * cadence branch.
   * \throws std::invalid_argument If `every_steps < 1`.
   */
  void setCadence(int every_steps);

  /**
   * \brief Guard against using Host-only MGIS laws with non-Host execution.
   * \param active True to throw loudly when `execution != ExecutionKind::Host`.
   * \throws std::invalid_argument If `active` is true and execution is non-Host.
   */
  void setMgisHostOnlyGuard(bool active);

  /// \copydoc Problem::name
  std::string name() const override;

  /// \copydoc Problem::reads
  std::vector<std::string> reads() const override;

  /// \copydoc Problem::writes
  std::vector<std::string> writes() const override;

  /**
   * \brief Validate configuration and phase field presence in `state`.
   * \param state Shared field state to validate.
   * \throws std::invalid_argument If the MGIS Host-only guard is violated.
   * \throws std::logic_error If the phase field name has not been set.
   * \throws std::out_of_range If the phase field is absent from `state`.
   */
  void initialize(FieldState& state) override;

  /**
   * \brief Prepare persistent thermal mapping and cell plans without solving.
   *
   * The accepted field is read-only. Repeated calls reuse the existing map and
   * cell; conductivity refreshes use `ThermalCell::updateConductivity` and do
   * not rebuild their FFT backends.
   * \param state Accepted field state supplying the phase field.
   */
  void prepare(const FieldState& state);

  /**
   * \brief Capture accepted homogenization state before a trial.
   *
   * Pending tensor and typed conductivity results start cleared; the accepted
   * snapshots are preserved for `revert` and for cadence-skipped solves.
   * \param state Accepted field state.
   * \param dt Proposed trial step; must be finite and non-negative. Zero is
   *        allowed for `HomogenizationKind::Thermal` (steady-state sweeps);
   *        `HomogenizationKind::Elastic` requires a positive step.
   */
  void beginTrial(const FieldState& state, double dt) override;

  /**
   * \brief Override phase conductivities for the active trial.
   *
   * The values are used by the next homogenization call. They become accepted
   * only on commit; reject restores the previous mapping.
   * \param prop0 Phase-0 positive finite conductivity.
   * \param prop1 Phase-1 positive finite conductivity.
   */
  void setTrialConductivity(double prop0, double prop1);

  /**
   * \brief Supply an already mapped Host conductivity field for the active trial.
   *
   * This bypasses phase-property interpolation for the next homogenization
   * call and uses the existing cell update hook without rebuilding FFT plans.
   * \param conductivity Caller-mapped local Host conductivity slab.
   */
  void setTrialConductivity(const Field<double>& conductivity);

  /**
   * \brief Invalidate pending homogenization after the working state advances.
   *
   * Collective over the problem communicator. Pending tensor and typed
   * conductivity results are cleared; accepted snapshots are preserved. The
   * next commit requires a new homogenization call.
   * \throws std::logic_error If no trial is active.
   */
  void invalidateTrialEvaluation();

  /**
   * \brief Collectively verify that pending state is ready to publish.
   * \throws std::logic_error If a conductivity override has not been homogenized.
   */
  void validateTrialCommit() const;

  /// \copydoc Problem::update
  void update(FieldState& state) override;
  /// \copydoc Problem::revert
  void revert(FieldState& state) override;

  /**
   * \brief Check that this problem and a coupling driver use congruent communicators.
   * \param coupling_comm Opaque communicator on which the coupling executes.
   */
  void validateCouplingCommunicator(void* coupling_comm) const;

  /// \return The resolved opaque communicator used by maps and cells.
  void* mpiComm() const noexcept;
  /// \return The configured execution space.
  ExecutionKind execution() const noexcept;
  /// \return The configured homogenization kind.
  HomogenizationKind kind() const noexcept;
  /// \return Accepted cadence step counter.
  int stepCount() const noexcept;
  /**
   * \brief Restore the accepted cadence step counter (e.g., on restart).
   * \param step_count Non-negative accepted step count.
   * \throws std::invalid_argument If `step_count < 0`.
   * \throws std::logic_error If a trial is currently active.
   */
  void setStepCount(int step_count);
  /// \return Cumulative persistent phase-map constructions.
  std::size_t phaseMapConstructionCount() const noexcept;
  /// \return Cumulative persistent thermal-cell constructions.
  std::size_t thermalCellConstructionCount() const noexcept;

  /**
   * \brief Run homogenization on cadence steps and record effective tensor metrics.
   *
   * Optional `solver_params_` overrides: `"max_iter"` (default 500),
   * `"eta_tol"` (default 1e-8), `"fft"` (`"r2c"` default or `"c2c"`).
   *
   * \param state Shared field state supplying the phase field (staged to Host if needed).
   * \param t     Current simulation time; must be finite.
   * \param dt    Time-step size; must be finite and non-negative (zero is
   *              allowed, e.g. steady-state thermal sweeps).
   * \return Solve report carrying effective tensor entries and convergence stats.
   * \throws std::runtime_error Collective refusal, identical on every rank,
   *         when any rank fails validation (non-finite `t`/`dt`, negative
   *         `dt`, MGIS Host-only guard, unset or missing phase field,
   *         invalid solver parameters) or when the cadence/step count
   *         disagrees across ranks; raised before any rank-local branch.
   * \throws std::logic_error If required phase/property parameters are unset
   *         during evaluation.
   */
  SolveReport solve(FieldState& state, double t, double dt) override;

  /**
   * \brief Effective tensor from the most recent evaluated homogenization step.
   * \return Row-major tensor entries (9 for thermal 3x3, 36 for elastic 6x6;
   *         empty before the first evaluation).
   */
  const std::vector<double>& lastEffectiveTensor() const noexcept;

  /**
   * \brief Effective tensor produced by the active trial, or the accepted tensor.
   *
   * Unlike `lastEffectiveTensor()`, this exposes the pending value for an
   * accept/reject decision without publishing it as accepted state. The
   * pending value is cleared on `beginTrial`, `invalidateTrialEvaluation`,
   * and failed solves; an intentional cadence skip repopulates it from the
   * accepted snapshot so skipped steps keep the accepted results.
   * \return Pending row-major tensor entries, or the accepted snapshot between trials.
   */
  const std::vector<double>& trialEffectiveTensor() const noexcept;

  /**
   * \brief Accepted typed conductivity result, including failure evidence.
   * \return The latest accepted result.
   * \throws std::logic_error If no thermal sweep has completed or the kind is not thermal.
   */
  const homogenization::thermal::ConductivityResult&
  acceptedConductivityResult() const;

  /**
   * \brief Pending typed conductivity result for the active trial.
   *
   * Cleared on `beginTrial`, `invalidateTrialEvaluation`, and failed
   * solves; an intentional cadence skip repopulates it from the accepted
   * snapshot.
   * \return The pending result, or the accepted result between trials.
   * \throws std::logic_error If no thermal sweep has completed or the kind is not thermal.
   */
  const homogenization::thermal::ConductivityResult&
  trialConductivityResult() const;

 private:
  friend class ThermalRve;
  void* problemCommunicator() const;
  /// \brief Clear pending trial results on begin, invalidation, and failure.
  void clearPendingEvaluation() noexcept;
  Field<double> mapConductivity(const FieldState& state, long* band_voxels,
                                long* fallback_voxels);
  void refreshThermalCell(const FieldState& state, long* band_voxels,
                          long* fallback_voxels);

  struct Trial {
    /// Step count snapshot when the trial began.
    int accepted_step_count{0};
    /// Step count published on commit: the cadence advances once per accepted
    /// step, not per `solve()` call inside the trial.
    int pending_step_count{0};
    SolveReport accepted_report;
    SolveReport pending_report;
    /// True after a solve call in this trial, including an intentional cadence
    /// skip; cleared on begin, invalidation, and failure.
    bool pending_evaluated{false};
    std::vector<double> accepted_tensor;
    /// Pending tensor; cleared on begin/invalidation/failure and repopulated
    /// from `accepted_tensor` on an intentional cadence skip.
    std::vector<double> pending_tensor;
    std::optional<homogenization::thermal::ConductivityResult>
        accepted_conductivity_result;
    /// Pending typed result; cleared like `pending_tensor`.
    std::optional<homogenization::thermal::ConductivityResult>
        pending_conductivity_result;
    std::unique_ptr<Field<double>> accepted_conductivity;
    double accepted_lambda_ref{0.0};
    std::unique_ptr<Field<double>> conductivity_override;
    bool has_property_override{false};
    double prop0{0.0};
    double prop1{0.0};
    bool conductivity_dirty{false};
    bool accepted_conductivity_from_caller{false};
    bool pending_conductivity_from_caller{false};
  };

  std::string name_;
  SpectralGrid grid_;
  HomogenizationKind kind_;
  ExecutionKind execution_;
  void* mpi_comm_;

  std::string phi_field_;
  double phi_phase0_{0.0};
  double phi_phase1_{1.0};

  bool has_scalar_map_{false};
  homogenization::composite::ScalarMap scalar_map_{
      homogenization::composite::ScalarMap::HInterpolation};
  double prop0_{1.0};
  double prop1_{1.0};

  bool has_elastic_phases_{false};
  double lambda0_{0.0};
  double mu0_{0.0};
  double lambda1_{0.0};
  double mu1_{0.0};

  int every_steps_{1};
  int step_count_{0};
  bool mgis_host_only_guard_{false};
  std::vector<double> last_effective_tensor_;
  std::optional<homogenization::thermal::ConductivityResult>
      last_conductivity_result_;

  std::unique_ptr<homogenization::composite::PhaseFieldMap> phase_map_;
  std::unique_ptr<homogenization::thermal::ThermalCell> thermal_cell_;
  std::unique_ptr<Field<double>> thermal_conductivity_;
  bool conductivity_from_caller_{false};
  FftKind thermal_fft_kind_{FftKind::R2C};
  bool thermal_fft_initialized_{false};
  std::size_t phase_map_construction_count_{0};
  std::size_t thermal_cell_construction_count_{0};
  std::unique_ptr<Trial> trial_;
};

}  // namespace alouette
