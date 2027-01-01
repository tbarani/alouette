// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file ImexBdf2.h
 * \brief ImexBdf2: variable-step stabilized IMEX-BDF2 integrator with ARS(2,2,2) startup.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <complex>
#include <cstddef>
#include <vector>

namespace alouette {

/**
 * \brief Variable-step second-order stabilized IMEX-BDF2 spectral integrator.
 *
 * Uses L-stable ARS(2,2,2) for the first step (and whenever history is absent
 * or `h / prev_h > maxStepRatio()`), then advances with single-stage
 * variable-step stabilized IMEX-BDF2:
 * \verbatim
 *   (alpha0 + h*(S - L)) u^{n+1}
 *     = (1 + omega)*(1 + h*S) u^n
 *       - omega*(omega/(1 + omega) + h*S) u^{n-1}
 *       + h*(1 + omega) N^n - h*omega N^{n-1}
 * \endverbatim
 * where `omega = h / h_prev` and `alpha0 = (1 + 2*omega) / (1 + omega)`.
 * The stabilization term `S*(u^{n+1} - (1+omega)*u^n + omega*u^{n-1})` is
 * second-order, preserving full global order 2 for any `S >= 0` and variable
 * step-size sequences.
 *
 * Each update computes a zero-extra-FFT embedded first-order SSI comparison
 * in spectral space using Parseval Hermitian weighting, producing collective
 * global RMS error and scale diagnostics per field for adaptive time control.
 */
class ImexBdf2 : public StabilizedSemiImplicit {
 public:
  /// Default maximum allowed step-size growth ratio before ARS(2,2,2) restart.
  static constexpr double kDefaultMaxStepRatio = 2.0;

  /**
   * \brief Construct a Host IMEX-BDF2 solver over a copy of `grid`.
   * \param grid     Global periodic box (copied; ask grid() for the active layout).
   * \param model    Model to integrate; must outlive the solver.
   * \param dt       Initial positive finite time step.
   * \param mpi_comm Optional opaque communicator (`nullptr` resolves to `Runtime::mpiComm()`).
   * \param kind     Transform kind (`FftKind::R2C` default or `FftKind::C2C`).
   */
  ImexBdf2(const SpectralGrid2D& grid, const Model& model, double dt,
           void* mpi_comm = nullptr, FftKind kind = FftKind::R2C);

  /**
   * \brief Construct an IMEX-BDF2 solver with explicit execution backend selection.
   * \param grid      Global periodic box.
   * \param model     Model to integrate; must outlive the solver.
   * \param dt        Initial positive finite time step.
   * \param mpi_comm  Optional opaque communicator (`nullptr` resolves to `Runtime::mpiComm()`).
   * \param kind      Transform kind (`FftKind::R2C` or `FftKind::C2C`).
   * \param execution Host or opt-in Device execution backend.
   * \param transport CUDA MPI transport policy (must be Staged on Host).
   */
  ImexBdf2(const SpectralGrid2D& grid, const Model& model, double dt,
           void* mpi_comm, FftKind kind, ExecutionKind execution,
           CudaTransport transport = CudaTransport::Staged);

  /**
   * \brief Set maximum step-size growth ratio `h / prev_h` permitted before ARS(2,2,2) restart.
   * \param ratio Finite growth ratio strictly inside `(1.0, 2.414)`.
   * \throws std::invalid_argument If `ratio` is non-finite or out of range.
   */
  void setMaxStepRatio(double ratio);

  /// \return Maximum allowed step-size growth ratio before ARS(2,2,2) restart.
  double maxStepRatio() const noexcept { return max_step_ratio_; }

  /// \return True when valid `(u^{n-1}, N^{n-1})` multistep history is active.
  bool hasHistory() const noexcept { return has_history_; }

  /// \return Previous update step size `h_prev`, or `-1.0` when history is empty.
  double previousDt() const noexcept { return prev_h_; }

  /// \return True once at least one update has populated error diagnostics.
  bool hasErrorEstimate() const noexcept { return has_error_estimate_; }

  /// \return True if the most recent spectral update and error sums were finite on all ranks.
  bool lastUpdateFinite() const noexcept { return last_finite_; }

  /// \return Per-field global RMS difference between the 2nd-order update and embedded 1st-order SSI.
  const std::vector<double>& lastFieldErrorRms() const noexcept { return last_err_rms_; }

  /// \return Per-field global RMS reference scale `max(||u_new||_rms, ||u_old||_rms)`.
  const std::vector<double>& lastFieldScaleRms() const noexcept { return last_scale_rms_; }

  /**
   * \brief Compute the normalized mixed-tolerance temporal error across active fields.
   * \param rtol Strictly positive finite relative tolerance.
   * \param atol Strictly positive finite absolute tolerance.
   * \return `max_a (err_rms[a] / (atol + rtol * scale_rms[a]))`, or NaN if non-finite.
   * \throws std::invalid_argument If `rtol` or `atol` is non-positive or non-finite.
   * \throws std::logic_error If no error estimate has been produced yet.
   */
  double normalizedError(double rtol, double atol) const;

  /**
   * \brief Record IMEX-BDF2 integration metadata and history availability.
   * \return Version-one metadata with `scheme = "imex_bdf2"`.
   */
  CheckpointIntegration integrationMetadata() const override;

  /**
   * \brief Stage `(u_prev, n_prev)` onto Host real fields for checkpointing.
   * \return Payload with `hist_len = 2` (`s=0` is `u_prev`, `s=1` is `n_prev`), or empty.
   */
  CheckpointHistoryPayload stageCheckpointHistory() const override;

  /**
   * \brief Validate and forward-transform staged checkpoint history into live buffers.
   * \param payload Host-staged history payload (`hist_len` must be 0 or 2).
   */
  void restoreCheckpointHistory(const CheckpointHistoryPayload& payload) override;

  /**
   * \brief Validate and stage checkpoint history without mutating live state.
   * \param payload Host-staged history payload (`hist_len` must be 0 or 2).
   */
  void stageCheckpointHistoryRestore(const CheckpointHistoryPayload& payload) override;

  /// \brief Swap previously staged checkpoint history into live buffers.
  void commitStagedCheckpointHistory() noexcept override;

  /// \brief Discard any staged checkpoint history without modifying live state.
  void discardStagedCheckpointHistory() noexcept override;

  /// \brief Capture multistep history and error state in native residency for trial rollback.
  void captureTrialHistory() override;

  /// \brief Restore captured trial history and error state without transforms.
  void restoreTrialHistory() override;

  /// \brief Invalidate the captured trial snapshot, retaining buffers for reuse.
  void discardTrialHistory() noexcept override;

 protected:
  /// \brief Reset multistep history after an explicitly permitted restart without history.
  void resetCheckpointHistory() noexcept override;

  /// \return Bytes owned by live and allocated trial spectral history buffers.
  std::size_t schemeHistoryBytes() const override;

  /**
   * \brief Advance by `h` using ARS(2,2,2) startup or variable-step stabilized IMEX-BDF2.
   * \param h Length of this update.
   * \param t Physical time at the start of this update.
   */
  void applyUpdate(double h, double t) override;

 private:
  double max_step_ratio_{kDefaultMaxStepRatio};
  bool has_history_{false};
  double prev_h_{-1.0};
  bool has_error_estimate_{false};
  bool last_finite_{true};
  std::vector<double> last_err_rms_;
  std::vector<double> last_scale_rms_;

  std::vector<Field<std::complex<double>>> u_prev_;
  std::vector<Field<std::complex<double>>> n_prev_;

  std::vector<Field<std::complex<double>>> staged_u_prev_;
  std::vector<Field<std::complex<double>>> staged_n_prev_;
  bool staged_has_history_{false};
  double staged_prev_h_{-1.0};
  bool has_staged_hist_{false};

  std::vector<Field<std::complex<double>>> trial_u_prev_;
  std::vector<Field<std::complex<double>>> trial_n_prev_;
  bool trial_has_history_{false};
  double trial_prev_h_{-1.0};
  bool trial_has_error_estimate_{false};
  bool trial_last_finite_{true};
  std::vector<double> trial_last_err_rms_;
  std::vector<double> trial_last_scale_rms_;
  bool has_trial_hist_{false};
};

}  // namespace alouette
