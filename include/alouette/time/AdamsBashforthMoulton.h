// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file AdamsBashforthMoulton.h
 * \brief AdamsBashforthMoulton: semi-implicit Adams-Bashforth-Moulton time integrator.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <complex>
#include <vector>

namespace alouette {

/**
 * \brief Semi-implicit Adams-Bashforth-Moulton integrator: Marlin's scheme,
 *        available but NOT the default.
 *
 * SEMI-IMPLICIT, not explicit: the stiff linear term is still treated
 * implicitly and only the nonlinear term gets the multistep extrapolation.
 * Per substep, per field a, the predictor is
 *
 *   uhat_a^* = [ uhat_a^n + h * sum_{i=0}^{p-1} beta_i * Nhat_a^{n-i} ]
 *              / [ 1 - h * Lhat_a(k) ]
 *
 * and, when correctorSteps() > 0, the corrector is
 *
 *   uhat_a^{n+1} = [ uhat_a^n + h * sum_{i=0}^{q-1} alpha_i * Nhat_a^{n+1-i} ]
 *                  / [ 1 - h * Lhat_a(k) ] ,
 *
 * with the standard AB/AM weights listed in the file header (identical to
 * Marlin's `beta` and `alpha`).
 *
 * There is NO stabilization constant S here -- Marlin's scheme has none.
 * Stability comes from the implicit linear term plus substepping
 * (setSubsteps), which is why Marlin runs these cases with substeps = 2000.
 *
 * Requested order k selects the ABk rule (k samples in the sum). A change of
 * step size DISCARDS the multistep history and the scheme ramps back up on
 * new-spacing samples; the changed update runs AB1 with its corrector capped
 * at AM2. The corrector evaluates the manufactured source at the stage END
 * t + h, with t the stage time handed to applyUpdate (audit F03/F05/F06).
 *
 * The scheme is FIRST ORDER regardless of predictor_order, because the
 * backward-Euler linear term caps the order (measured: AB1/AB2/AB3 dt-halving
 * ratios all about 2.0). That measurement is why the stabilized scheme remains
 * the default.
 *
 * Only applyUpdate differs from the base class, so the FFT plumbing,
 * dealiasing, source term and Lyapunov gather are shared.
 */
class AdamsBashforthMoulton : public StabilizedSemiImplicit {
 public:
  /// Highest supported AB/AM order (Marlin's `max_order`).
  static constexpr int kMaxOrder = 5;

  /**
   * \brief Construct the scheme and pre-allocate its multistep history.
   *
   * The history cannot be sized lazily -- Field has no default constructor --
   * so it is allocated here: kMaxOrder - 1 past Nhat values per field plus one
   * uhat^n copy per field. All of them are SPECTRAL, so they are sized from
   * the backend's outbox (snx/sny/snz): a half-spectrum solver must allocate
   * Nx/2+1 modes per line, not Nx (docs/DESIGN_R2C.md A2).
   *
   * \param grid  Global box, copied by the base constructor (use grid()).
   * \param model Model to integrate. Must outlive the solver.
   * \param dt    Initial time step.
   * \param mpi_comm Communicator for every collective (the FFT backend,
   *         lyapunov(), both checkpoint paths), inherited from the base
   *         constructor and used nowhere else here: this scheme overrides only
   *         applyUpdate. `nullptr`, the default, means Runtime::mpiComm()
   *         and is byte-identical to the pre-parameter behaviour.
   * \param kind  Transform kind (FftKind::R2C default, FftKind::C2C full
   *         spectrum), forwarded to the base constructor (docs/DESIGN_R2C.md
   *         D7/A5).
   * \throws std::invalid_argument Propagated from the base constructor: dt
   *         <= 0, or a model with no fields, or a refused decomposition.
   */
  AdamsBashforthMoulton(const SpectralGrid2D& grid, const Model& model,
                        double dt, void* mpi_comm = nullptr,
                        FftKind kind = FftKind::R2C);

  /**
   * \brief Construct with explicit execution selection.
   *
   * Host is unchanged and remains the default through the constructor above.
   * CUDA keeps the multistep history and the u^n copy in existing device
   * Field storage; no host vector of Fields is handed to a kernel.
   *
   * \param grid Global periodic box.
   * \param model Model to integrate; CUDA requires a supported companion.
   * \param dt Positive finite time step.
   * \param mpi_comm Solver communicator; nullptr uses Runtime's world.
   * \param kind r2c or c2c transform.
   * \param execution Host or opt-in CUDA.
   * \param transport CUDA MPI buffer policy (must be Staged for Host).
   */
  AdamsBashforthMoulton(const SpectralGrid2D& grid, const Model& model,
                        double dt, void* mpi_comm, FftKind kind,
                        ExecutionKind execution,
                        CudaTransport transport = CudaTransport::Staged);

  /**
   * \brief Adams-Bashforth predictor order, 1..kMaxOrder. Default 2.
   *
   * Order k selects the ABk rule (k samples: the current value plus k - 1
   * past ones), so the implemented order ramps up as history accumulates. The
   * scheme ramps up from AB1 on the first update and after any change of step
   * size (the history is discarded), so a higher order buys no accuracy while
   * the linear term stays backward-Euler.
   *
   * \param order Requested order.
   * \throws std::invalid_argument If order is outside 1..kMaxOrder.
   */
  void setPredictorOrder(int order);
  /**
   * \brief Adams-Moulton corrector order, 1..kMaxOrder. Default 2.
   * \param order Requested corrector order.
   * \throws std::invalid_argument If order is outside 1..kMaxOrder.
   */
  void setCorrectorOrder(int order);
  /**
   * \brief Number of corrector iterations. Default 0, i.e. predictor only --
   *        which is what Marlin's benchmarks use.
   *
   * Each iteration re-evaluates Nhat at the current iterate and re-applies the
   * update from u^n, not from the predicted value.
   *
   * \param steps Number of corrector iterations per substep.
   * \throws std::invalid_argument If steps < 0.
   */
  void setCorrectorSteps(int steps);

  /**
   * \brief Requested Adams-Bashforth predictor order.
   * \return pred_order_, in 1..kMaxOrder.
   */
  int predictorOrder() const { return pred_order_; }
  /**
   * \brief Requested Adams-Moulton corrector order.
   * \return corr_order_, in 1..kMaxOrder.
   */
  int correctorOrder() const { return corr_order_; }
  /**
   * \brief Number of corrector iterations per substep.
   * \return corr_steps_; 0 means predictor only.
   */
  int correctorSteps() const { return corr_steps_; }

  /**
   * \brief Record ABM orders and multistep history availability.
   *
   * When active history slots exist (`hist_len_ > 0`), `history` is recorded
   * as `"saved"` so checkpoints serialize the real-space history slots and
   * strict restart restores exact multistep continuation without requiring
   * `allow_history_reset = true`. When no history has accumulated yet,
   * `history` is `"omitted_reset_required"`.
   * \return Version-one numerical configuration with history status.
   */
  CheckpointIntegration integrationMetadata() const override;

  /**
   * \brief Inverse-transform active `hist_[a][s]` slots into Host real fields.
   *
   * Non-mutating on `hist_`: stages through a scratch buffer on Host so FFTW's
   * c2r planner cannot overwrite live history, and downloads from device on CUDA.
   *
   * \return Staged history payload (empty when `hist_len_ == 0`).
   */
  CheckpointHistoryPayload stageCheckpointHistory() const override;

  /**
   * \brief Validate and forward-transform staged real-space slots back into `hist_`.
   *
   * \param payload Host-staged history slots read from a checkpoint.
   * \throws std::invalid_argument If `hist_len`, `last_h`, slot count, residency,
   *         or field shapes are invalid.
   * \throws std::runtime_error If any restored slot contains non-finite values.
   */
  void restoreCheckpointHistory(const CheckpointHistoryPayload& payload) override;

  /**
   * \brief Validate and forward-transform checkpoint history into staging buffers.
   *
   * Live `hist_`, `hist_len_`, and `last_h_` remain untouched until
   * `commitStagedCheckpointHistory()` is called.
   *
   * \param payload Host-staged history slots read from a checkpoint.
   * \throws std::invalid_argument If `hist_len`, `last_h`, slot count, residency,
   *         or field shapes are invalid.
   * \throws std::runtime_error If any staged slot contains non-finite values.
   */
  void stageCheckpointHistoryRestore(
      const CheckpointHistoryPayload& payload) override;

  /**
   * \brief Swap previously staged multistep history into live `hist_`.
   */
  void commitStagedCheckpointHistory() noexcept override;

  /**
   * \brief Release any staged multistep history without modifying live state.
   */
  void discardStagedCheckpointHistory() noexcept override;

  /// Capture predictor history in native spectral layout and residency.
  void captureTrialHistory() override;
  /// Restore captured history without a transform or Host staging.
  void restoreTrialHistory() override;
  /// Invalidate the accepted snapshot, retaining its buffers for reuse.
  void discardTrialHistory() noexcept override;

 protected:
  /** \brief Drop history only after a successful explicitly permitted restart. */
  void resetCheckpointHistory() noexcept override;
  /**
   * \brief Bytes in the pre-allocated Nhat history and the u^n copy.
   *
   * Both are spectral and per field, so the base solver's four-buffers-per-
   * field accounting does not see them. Resident trial slots are included
   * once allocated; they are reused across intervals.
   *
   * \return The scheme-owned bytes.
   */
  std::size_t schemeHistoryBytes() const override;
  /**
   * \brief One Adams-Bashforth predictor plus optional Adams-Moulton
   *        corrector iterations.
   *
   * Overrides the base hook and nothing else, so the transforms, dealiasing,
   * source term and Lyapunov gather stay shared. A change of step size
   * discards the multistep history, so the changed update runs AB1 (with its
   * corrector capped at AM2) and the order ramps back up on new-spacing
   * samples; u^n is kept because the corrector re-applies the update from u^n
   * rather than from the predicted value.
   *
   * \param h Length of this update.
   * \param t Physical time at the START of this update; the corrector
   *          evaluates the manufactured source at the stage END t + h.
   */
  void applyUpdate(double h, double t) override;

 private:
  /// Requested Adams-Bashforth predictor order (default 2).
  int pred_order_{2};
  /// Requested Adams-Moulton corrector order (default 2).
  int corr_order_{2};
  /// Number of corrector iterations per substep (0 = predictor only).
  int corr_steps_{0};

  /// Nhat history per field, most recent first: hist_[a][0] is Nhat^{n-1}.
  ///
  /// The slots are pre-allocated (Field has no default constructor), so
  /// `hist_len_` -- not size() -- says how many are actually valid.
  std::vector<std::vector<Field<std::complex<double>>>> hist_;
  /// Number of valid history slots per field; ramps up from 0, which selects
  /// AB1.
  int hist_len_{0};

  /// uhat^n, saved because the corrector re-applies the update from u^n rather
  /// than from the predicted value.
  std::vector<Field<std::complex<double>>> un_;

  /// The h of the previous update; a change resets the predictor to AB1.
  double last_h_{-1.0};

  /// Staged spectral history slots prepared before transactional commit.
  std::vector<std::vector<Field<std::complex<double>>>> staged_hist_;
  /// Number of valid staged history slots per field.
  int staged_hist_len_{0};
  /// Substep size associated with `staged_hist_`.
  double staged_last_h_{-1.0};
  /// True when a checkpoint history payload has been staged for commit.
  bool has_staged_hist_{false};

  std::vector<std::vector<Field<std::complex<double>>>> trial_hist_;
  int trial_hist_len_{0};
  double trial_last_h_{-1.0};
  bool has_trial_hist_{false};
};

}  // namespace alouette
