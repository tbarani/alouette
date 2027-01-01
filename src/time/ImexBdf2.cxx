// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file ImexBdf2.cxx
 * \brief Implementation of the variable-step stabilized IMEX-BDF2 time integrator.
 * \author Tommaso Barani
 */
#include "alouette/time/ImexBdf2.h"

#include "time/DeviceStep.h"
#include "core/MpiComm.h"
#include "alouette/core/Collective.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace {

constexpr double kArsGamma = 1.0 - 0.70710678118654752440084436210485;
constexpr double kMaxAllowedStepRatio = 2.414;
constexpr int kImexHistorySlots = 2;

void allocateBuffers(std::vector<Field<std::complex<double>>>& u_prev,
                     std::vector<Field<std::complex<double>>>& n_prev,
                     int fields, int snx, int sny, int snz,
                     FieldResidency residency) {
  u_prev.reserve(static_cast<std::size_t>(fields));
  n_prev.reserve(static_cast<std::size_t>(fields));
  for (int a = 0; a < fields; ++a) {
    u_prev.emplace_back("imex_u_prev", snx, sny, snz, residency);
    n_prev.emplace_back("imex_n_prev", snx, sny, snz, residency);
  }
}

}  // namespace

ImexBdf2::ImexBdf2(const SpectralGrid2D& grid, const Model& model, double dt,
                   void* mpi_comm, FftKind kind)
    : StabilizedSemiImplicit(grid, model, dt, mpi_comm, kind),
      last_err_rms_(static_cast<std::size_t>(nFields()), 0.0),
      last_scale_rms_(static_cast<std::size_t>(nFields()), 0.0) {
  allocateBuffers(u_prev_, n_prev_, nFields(), snx(), sny(), snz(),
                  FieldResidency::Host);
}

ImexBdf2::ImexBdf2(const SpectralGrid2D& grid, const Model& model, double dt,
                   void* mpi_comm, FftKind kind, ExecutionKind execution,
                   CudaTransport transport)
    : StabilizedSemiImplicit(grid, model, dt, mpi_comm, kind, execution, transport),
      last_err_rms_(static_cast<std::size_t>(nFields()), 0.0),
      last_scale_rms_(static_cast<std::size_t>(nFields()), 0.0) {
  allocateBuffers(u_prev_, n_prev_, nFields(), snx(), sny(), snz(),
                  stepOps()->residency());
}

void ImexBdf2::setMaxStepRatio(double ratio) {
  if (!std::isfinite(ratio) || !(ratio > 1.0) || !(ratio < kMaxAllowedStepRatio)) {
    throw std::invalid_argument(
        "ImexBdf2::setMaxStepRatio: ratio must be finite and in (1.0, 2.414)");
  }
  max_step_ratio_ = ratio;
}

double ImexBdf2::normalizedError(double rtol, double atol) const {
  if (!std::isfinite(rtol) || !(rtol > 0.0) ||
      !std::isfinite(atol) || !(atol > 0.0)) {
    throw std::invalid_argument(
        "ImexBdf2::normalizedError: rtol and atol must be positive and finite");
  }
  if (!has_error_estimate_) {
    throw std::logic_error(
        "ImexBdf2::normalizedError: no error estimate available yet");
  }
  if (!last_finite_) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  double max_norm = 0.0;
  const int nf = nFields();
  for (int a = 0; a < nf; ++a) {
    if (caps_[static_cast<std::size_t>(a)].frozen) {
      continue;
    }
    const auto idx = static_cast<std::size_t>(a);
    const double denom = atol + rtol * last_scale_rms_[idx];
    const double e = last_err_rms_[idx] / denom;
    if (!std::isfinite(e)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    max_norm = std::max(max_norm, e);
  }
  return max_norm;
}

CheckpointIntegration ImexBdf2::integrationMetadata() const {
  auto data = StabilizedSemiImplicit::integrationMetadata();
  data.scheme = "imex_bdf2";
  data.predictor_order = 0;
  data.corrector_order = 0;
  data.corrector_steps = 0;
  data.history =
      (has_history_ && prev_h_ > 0.0) ? "saved" : "omitted_reset_required";
  return data;
}

CheckpointHistoryPayload ImexBdf2::stageCheckpointHistory() const {
  CheckpointHistoryPayload payload;
  if (!has_history_ || !(prev_h_ > 0.0) || !std::isfinite(prev_h_)) {
    return payload;
  }
  const int nf = nFields();
  payload.hist_len = kImexHistorySlots;
  payload.last_h = prev_h_;
  payload.real_slots.reserve(static_cast<std::size_t>(kImexHistorySlots) *
                             static_cast<std::size_t>(nf));

  if (cudaExecution()) {
    Field<double> dev_real("imex_hist_stage_dev", lnx(), lny(), lnz(),
                           FieldResidency::Device);
    for (int a = 0; a < nf; ++a) {
      inverse(u_prev_[static_cast<std::size_t>(a)], dev_real);
      payload.real_slots.emplace_back("imex_u_prev_f" + std::to_string(a),
                                      lnx(), lny(), lnz(), FieldResidency::Host);
      payload.real_slots.back().copyFrom(dev_real);
    }
    for (int a = 0; a < nf; ++a) {
      inverse(n_prev_[static_cast<std::size_t>(a)], dev_real);
      payload.real_slots.emplace_back("imex_n_prev_f" + std::to_string(a),
                                      lnx(), lny(), lnz(), FieldResidency::Host);
      payload.real_slots.back().copyFrom(dev_real);
    }
    stepOps()->fence();
    return payload;
  }

  // Copy each spectral slot into scratch before inverse() to avoid aliasing
  // live history during inverse transforms.
  Field<std::complex<double>> spec_scratch(
      "imex_hist_spec_scratch", snx(), sny(), snz(), FieldResidency::Host);
  for (int a = 0; a < nf; ++a) {
    stepOps()->copySpectrum(u_prev_[static_cast<std::size_t>(a)], spec_scratch);
    payload.real_slots.emplace_back("imex_u_prev_f" + std::to_string(a),
                                    lnx(), lny(), lnz(), FieldResidency::Host);
    inverse(spec_scratch, payload.real_slots.back());
  }
  for (int a = 0; a < nf; ++a) {
    stepOps()->copySpectrum(n_prev_[static_cast<std::size_t>(a)], spec_scratch);
    payload.real_slots.emplace_back("imex_n_prev_f" + std::to_string(a),
                                    lnx(), lny(), lnz(), FieldResidency::Host);
    inverse(spec_scratch, payload.real_slots.back());
  }
  return payload;
}

void ImexBdf2::stageCheckpointHistoryRestore(
    const CheckpointHistoryPayload& payload) {
  const int nf = nFields();
  const auto expected_shape = localShape();
  core::collectiveGuard(mpi_comm_, "ImexBdf2::restoreCheckpointHistory preflight", [&] {
    if (payload.hist_len != 0 && payload.hist_len != kImexHistorySlots) {
      throw std::invalid_argument(
          "ImexBdf2::restoreCheckpointHistory: hist_len must be 0 or 2");
    }
    if (payload.hist_len == 0) {
      if (!payload.real_slots.empty()) {
        throw std::invalid_argument(
            "ImexBdf2::restoreCheckpointHistory: non-empty slots with zero hist_len");
      }
      return;
    }
    if (!(payload.last_h > 0.0) || !std::isfinite(payload.last_h)) {
      throw std::invalid_argument(
          "ImexBdf2::restoreCheckpointHistory: last_h must be positive and finite");
    }
    const std::size_t want_slots =
        static_cast<std::size_t>(kImexHistorySlots) * static_cast<std::size_t>(nf);
    if (payload.real_slots.size() != want_slots) {
      throw std::invalid_argument(
          "ImexBdf2::restoreCheckpointHistory: slot count mismatch");
    }
    for (const Field<double>& slot : payload.real_slots) {
      if (slot.residency() != FieldResidency::Host) {
        throw std::invalid_argument(
            "ImexBdf2::restoreCheckpointHistory: history slots must be Host-resident");
      }
      if (slot.shape3() != expected_shape) {
        throw std::invalid_argument(
            "ImexBdf2::restoreCheckpointHistory: history slot shape mismatch");
      }
      if (!std::all_of(slot.data(), slot.data() + slot.size(),
                       [](double x) { return std::isfinite(x); })) {
        throw std::runtime_error(
            "ImexBdf2::restoreCheckpointHistory: nonfinite history slot payload");
      }
    }
  });

  if (payload.hist_len == 0) {
    staged_u_prev_.clear();
    staged_n_prev_.clear();
    staged_has_history_ = false;
    staged_prev_h_ = -1.0;
    has_staged_hist_ = true;
    return;
  }

  std::vector<Field<std::complex<double>>> next_u;
  std::vector<Field<std::complex<double>>> next_n;
  std::unique_ptr<Field<double>> dev_real;
  const FieldResidency residency = stepOps()->residency();

  core::collectiveGuard(mpi_comm_, "ImexBdf2::restoreCheckpointHistory staging", [&] {
    if (cudaExecution()) {
      dev_real = std::make_unique<Field<double>>(
          "imex_hist_restore_dev", lnx(), lny(), lnz(), FieldResidency::Device);
    }
    allocateBuffers(next_u, next_n, nf, snx(), sny(), snz(), residency);
  });

  if (cudaExecution()) {
    for (int a = 0; a < nf; ++a) {
      const Field<double>& slot = payload.real_slots[static_cast<std::size_t>(a)];
      core::collectiveGuard(mpi_comm_, "ImexBdf2::restoreCheckpointHistory upload",
                            [&] { dev_real->copyFrom(slot); });
      forward(*dev_real, next_u[static_cast<std::size_t>(a)]);
    }
    for (int a = 0; a < nf; ++a) {
      const Field<double>& slot =
          payload.real_slots[static_cast<std::size_t>(nf + a)];
      core::collectiveGuard(mpi_comm_, "ImexBdf2::restoreCheckpointHistory upload",
                            [&] { dev_real->copyFrom(slot); });
      forward(*dev_real, next_n[static_cast<std::size_t>(a)]);
    }
    stepOps()->fence();
  } else {
    for (int a = 0; a < nf; ++a) {
      forward(payload.real_slots[static_cast<std::size_t>(a)],
              next_u[static_cast<std::size_t>(a)]);
    }
    for (int a = 0; a < nf; ++a) {
      forward(payload.real_slots[static_cast<std::size_t>(nf + a)],
              next_n[static_cast<std::size_t>(a)]);
    }
  }

  staged_u_prev_ = std::move(next_u);
  staged_n_prev_ = std::move(next_n);
  staged_has_history_ = true;
  staged_prev_h_ = payload.last_h;
  has_staged_hist_ = true;
}

void ImexBdf2::commitStagedCheckpointHistory() noexcept {
  if (!has_staged_hist_) {
    return;
  }
  if (!staged_has_history_) {
    has_history_ = false;
    prev_h_ = -1.0;
  } else {
    const int nf = static_cast<int>(staged_u_prev_.size());
    for (int a = 0; a < nf; ++a) {
      const auto idx = static_cast<std::size_t>(a);
      std::swap(u_prev_[idx], staged_u_prev_[idx]);
      std::swap(n_prev_[idx], staged_n_prev_[idx]);
    }
    has_history_ = true;
    prev_h_ = staged_prev_h_;
  }
  has_error_estimate_ = false;
  last_finite_ = true;
  staged_u_prev_.clear();
  staged_n_prev_.clear();
  staged_has_history_ = false;
  staged_prev_h_ = -1.0;
  has_staged_hist_ = false;
}

void ImexBdf2::discardStagedCheckpointHistory() noexcept {
  staged_u_prev_.clear();
  staged_n_prev_.clear();
  staged_has_history_ = false;
  staged_prev_h_ = -1.0;
  has_staged_hist_ = false;
}

void ImexBdf2::restoreCheckpointHistory(const CheckpointHistoryPayload& payload) {
  stageCheckpointHistoryRestore(payload);
  commitStagedCheckpointHistory();
}

void ImexBdf2::resetCheckpointHistory() noexcept {
  has_history_ = false;
  prev_h_ = -1.0;
  has_error_estimate_ = false;
  last_finite_ = true;
}

void ImexBdf2::captureTrialHistory() {
  has_trial_hist_ = false;
  const int nf = nFields();
  if (trial_u_prev_.empty() && nf > 0) {
    allocateBuffers(trial_u_prev_, trial_n_prev_, nf, snx(), sny(), snz(),
                    stepOps()->residency());
  }
  if (has_history_) {
    for (int a = 0; a < nf; ++a) {
      const auto idx = static_cast<std::size_t>(a);
      stepOps()->copySpectrum(u_prev_[idx], trial_u_prev_[idx]);
      stepOps()->copySpectrum(n_prev_[idx], trial_n_prev_[idx]);
    }
  }
  trial_has_history_ = has_history_;
  trial_prev_h_ = prev_h_;
  trial_has_error_estimate_ = has_error_estimate_;
  trial_last_finite_ = last_finite_;
  trial_last_err_rms_ = last_err_rms_;
  trial_last_scale_rms_ = last_scale_rms_;
  has_trial_hist_ = true;
}

void ImexBdf2::restoreTrialHistory() {
  if (!has_trial_hist_) {
    return;
  }
  const int nf = nFields();
  if (trial_has_history_) {
    for (int a = 0; a < nf; ++a) {
      const auto idx = static_cast<std::size_t>(a);
      stepOps()->copySpectrum(trial_u_prev_[idx], u_prev_[idx]);
      stepOps()->copySpectrum(trial_n_prev_[idx], n_prev_[idx]);
    }
  }
  has_history_ = trial_has_history_;
  prev_h_ = trial_prev_h_;
  has_error_estimate_ = trial_has_error_estimate_;
  last_finite_ = trial_last_finite_;
  last_err_rms_ = trial_last_err_rms_;
  last_scale_rms_ = trial_last_scale_rms_;
}

void ImexBdf2::discardTrialHistory() noexcept {
  has_trial_hist_ = false;
}

std::size_t ImexBdf2::schemeHistoryBytes() const {
  std::size_t bytes = 0;
  for (const auto* vec : {&u_prev_, &n_prev_, &trial_u_prev_, &trial_n_prev_}) {
    for (const auto& entry : *vec) {
      bytes += entry.size() * sizeof(std::complex<double>);
    }
  }
  return bytes;
}

void ImexBdf2::applyUpdate(double h, double t) {
  const int nf = nFields();
  detail::StepOpsBase* ops = stepOps();
  const bool use_bdf2 =
      has_history_ && (prev_h_ > 0.0) && (h / prev_h_ <= max_step_ratio_);

  std::vector<double> local(static_cast<std::size_t>(3 * nf + 1), 0.0);
  if (!use_bdf2) {
    // ARS(2,2,2) startup: u_prev_ retains u^n and n_prev_ retains N^n so
    // the next step can enter variable-step IMEX-BDF2 directly.
    for (int a = 0; a < nf; ++a) {
      if (caps_[static_cast<std::size_t>(a)].frozen) {
        continue;
      }
      const auto idx = static_cast<std::size_t>(a);
      ops->copySpectrum(uhat_[idx], u_prev_[idx]);
      ops->copySpectrum(nhat_[idx], n_prev_[idx]);
      ops->imexArs222Stage1(uhat_[idx], u_prev_[idx], n_prev_[idx],
                            Lhat_[idx], h, S_[idx]);
    }
    computeNhat(t + kArsGamma * h);
    for (int a = 0; a < nf; ++a) {
      if (caps_[static_cast<std::size_t>(a)].frozen) {
        continue;
      }
      const auto idx = static_cast<std::size_t>(a);
      const detail::ImexErrorReduction r = ops->imexArs222Stage2(
          grid_, uhat_[idx], u_prev_[idx], n_prev_[idx], nhat_[idx],
          Lhat_[idx], h, S_[idx]);
      local[static_cast<std::size_t>(3 * a)] = r.err_sq;
      local[static_cast<std::size_t>(3 * a + 1)] = r.new_sq;
      local[static_cast<std::size_t>(3 * a + 2)] = r.old_sq;
      if (!r.finite) {
        local[static_cast<std::size_t>(3 * nf)] = 1.0;
      }
    }
    has_history_ = true;
    prev_h_ = h;
  } else {
    const double omega = h / prev_h_;
    for (int a = 0; a < nf; ++a) {
      if (caps_[static_cast<std::size_t>(a)].frozen) {
        continue;
      }
      const auto idx = static_cast<std::size_t>(a);
      const detail::ImexErrorReduction r = ops->imexBdf2Step(
          grid_, uhat_[idx], u_prev_[idx], nhat_[idx], n_prev_[idx],
          Lhat_[idx], h, omega, S_[idx]);
      local[static_cast<std::size_t>(3 * a)] = r.err_sq;
      local[static_cast<std::size_t>(3 * a + 1)] = r.new_sq;
      local[static_cast<std::size_t>(3 * a + 2)] = r.old_sq;
      if (!r.finite) {
        local[static_cast<std::size_t>(3 * nf)] = 1.0;
      }
    }
    prev_h_ = h;
  }

  std::vector<double> global(local.size(), 0.0);
  // Sanctioned void* <-> MPI_Comm boundary.
  MPI_Comm comm = core::toMpiComm(mpi_comm_);
  int comm_size = 1;
  MPI_Comm_size(comm, &comm_size);
  if (comm_size > 1) {
    MPI_Allreduce(local.data(), global.data(), static_cast<int>(local.size()),
                  MPI_DOUBLE, MPI_SUM, comm);
  } else {
    global = local;
  }

  bool all_finite = (global[static_cast<std::size_t>(3 * nf)] == 0.0);
  for (double v : global) {
    if (!std::isfinite(v)) {
      all_finite = false;
      break;
    }
  }
  last_finite_ = all_finite;

  const double inv_cells =
      1.0 / (static_cast<double>(grid_.Nx) * static_cast<double>(grid_.Ny) *
             static_cast<double>(grid_.Nz));
  for (int a = 0; a < nf; ++a) {
    const auto idx = static_cast<std::size_t>(a);
    if (caps_[idx].frozen || !all_finite) {
      last_err_rms_[idx] = 0.0;
      last_scale_rms_[idx] = 0.0;
      continue;
    }
    const double err_sq = std::max(0.0, global[static_cast<std::size_t>(3 * a)]);
    const double new_sq = std::max(0.0, global[static_cast<std::size_t>(3 * a + 1)]);
    const double old_sq = std::max(0.0, global[static_cast<std::size_t>(3 * a + 2)]);
    last_err_rms_[idx] = std::sqrt(err_sq) * inv_cells;
    last_scale_rms_[idx] = std::sqrt(std::max(new_sq, old_sq)) * inv_cells;
  }
  has_error_estimate_ = true;
}

}  // namespace alouette
