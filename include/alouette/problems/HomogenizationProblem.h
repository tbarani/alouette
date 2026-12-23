// SPDX-License-Identifier: GPL-3.0-or-later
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
#include "alouette/problems/Problem.h"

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
 * For `HomogenizationKind::Thermal`, `last_effective_tensor()` stores the 3x3
 * row-major effective conductivity tensor `k_eff` (9 entries; `k_eff_xx`,
 * `k_eff_yy`, and in 3D `k_eff_zz` recorded in metrics).
 * For `HomogenizationKind::Elastic`, `last_effective_tensor()` stores the 6x6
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
   *                  `Runtime::mpi_comm()`).
   * \throws std::invalid_argument If `name` is empty.
   */
  HomogenizationProblem(std::string name, const SpectralGrid& grid,
                        HomogenizationKind kind,
                        ExecutionKind execution = ExecutionKind::Host,
                        void* mpi_comm = nullptr);

  /**
   * \brief Select the phase field and coexistence composition pair `(phi0, phi1)`.
   * \param field_name Name of the phase field in `FieldState`.
   * \param phi_phase0 Phase-0 coexistence value (must satisfy `phi_phase0 < phi_phase1`).
   * \param phi_phase1 Phase-1 coexistence value.
   * \throws std::invalid_argument If `field_name` is empty, values are non-finite,
   *         or `phi_phase0 >= phi_phase1`.
   */
  void set_phase_field(const std::string& field_name, double phi_phase0 = 0.0,
                       double phi_phase1 = 1.0);

  /**
   * \brief Configure scalar property interpolation for thermal homogenization.
   * \param rule  `ScalarMap` interpolation rule applied across the interface band.
   * \param prop0 Phase-0 positive finite conductivity.
   * \param prop1 Phase-1 positive finite conductivity.
   * \throws std::invalid_argument If either property is non-positive or non-finite.
   */
  void set_scalar_map(homogenization::composite::ScalarMap rule, double prop0,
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
  void set_elastic_isotropic_phases(double E0, double nu0, double E1,
                                    double nu1);

  /**
   * \brief Set how often (in `solve()` calls) homogenization is evaluated.
   * \param every_steps Positive integer cadence (`1` runs every call).
   * \throws std::invalid_argument If `every_steps < 1`.
   */
  void set_cadence(int every_steps);

  /**
   * \brief Guard against using Host-only MGIS laws with non-Host execution.
   * \param active True to throw loudly when `execution != ExecutionKind::Host`.
   * \throws std::invalid_argument If `active` is true and execution is non-Host.
   */
  void set_mgis_host_only_guard(bool active);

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
   * \brief Run homogenization on cadence steps and record effective tensor metrics.
   *
   * Optional `solver_params_` overrides: `"max_iter"` (default 500),
   * `"eta_tol"` (default 1e-8), `"fft"` (`"r2c"` default or `"c2c"`).
   *
   * \param state Shared field state supplying the phase field (staged to Host if needed).
   * \param t     Current simulation time.
   * \param dt    Time-step size.
   * \return Solve report carrying effective tensor entries and convergence stats.
   * \throws std::invalid_argument If the MGIS Host-only guard is violated or
   *         solver parameters are invalid.
   * \throws std::logic_error If required phase/property parameters are unset.
   * \throws std::out_of_range If the phase field is absent from `state`.
   */
  SolveReport solve(FieldState& state, double t, double dt) override;

  /**
   * \brief Effective tensor from the most recent evaluated homogenization step.
   * \return Row-major tensor entries (9 for thermal 3x3, 36 for elastic 6x6;
   *         empty before the first evaluation).
   */
  const std::vector<double>& last_effective_tensor() const noexcept;

 private:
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
};

}  // namespace alouette
