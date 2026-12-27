// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file AdamsBashforthMoulton.cxx
 * \brief AdamsBashforthMoulton: Marlin's AB/AM scheme, available but NOT the
 *        default.
 * \author Tommaso Barani
 */
#include "alouette/time/AdamsBashforthMoulton.h"
#include "DeviceStep.h"

#include "alouette/core/Runtime.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {

namespace detail {
/// \cond INTERNAL
void beginAbmSourceCache(const StabilizedSemiImplicit* solver, double t);
void endAbmSourceCache() noexcept;
/// \endcond
}  // namespace detail

namespace {

struct SourceCacheGuard {
  bool active = false;
  SourceCacheGuard(bool enable, const StabilizedSemiImplicit* solver, double t)
      : active(enable) {
    if (active) detail::beginAbmSourceCache(solver, t);
  }
  ~SourceCacheGuard() {
    if (active) detail::endAbmSourceCache();
  }
  SourceCacheGuard(const SourceCacheGuard&) = delete;
  SourceCacheGuard& operator=(const SourceCacheGuard&) = delete;
};

// Standard Adams-Bashforth (predictor) weights, zero-padded. Row k is the
// k-th order scheme; entry 0 multiplies Nhat^n, entry i multiplies Nhat^{n-i}.
// Identical to Marlin's `beta`.
//
// F04: the first AB5 weight is 1901/720. It was transcribed as 190/720, which
// made the row sum to -991/720 instead of 1, so a constant forcing was
// integrated as -1.3764*h. Every other entry of every row was checked against
// the standard table. The constant-forcing and Lagrange-reference checks in
// tests/test_abm.cxx pin this for all five orders.
constexpr double kBeta[AdamsBashforthMoulton::kMaxOrder]
                      [AdamsBashforthMoulton::kMaxOrder] = {
    {1.0, 0.0, 0.0, 0.0, 0.0},                          // AB1
    {3.0 / 2.0, -1.0 / 2.0, 0.0, 0.0, 0.0},             // AB2
    {23.0 / 12.0, -16.0 / 12.0, 5.0 / 12.0, 0.0, 0.0},  // AB3
    {55.0 / 24.0, -59.0 / 24.0, 37.0 / 24.0, -9.0 / 24.0, 0.0},  // AB4
    {1901.0 / 720.0, -2774.0 / 720.0, 2616.0 / 720.0, -1274.0 / 720.0,
     251.0 / 720.0},  // AB5
};

// Standard Adams-Moulton (corrector) weights, zero-padded. Row k is the k-th
// order scheme; entry 0 multiplies Nhat^{n+1}, entry i multiplies Nhat^{n+1-i}.
// Identical to Marlin's `alpha`.
constexpr double kAlpha[AdamsBashforthMoulton::kMaxOrder]
                       [AdamsBashforthMoulton::kMaxOrder] = {
    {1.0, 0.0, 0.0, 0.0, 0.0},                           // AM1
    {0.5, 0.5, 0.0, 0.0, 0.0},                           // AM2
    {5.0 / 12.0, 8.0 / 12.0, -1.0 / 12.0, 0.0, 0.0},     // AM3
    {9.0 / 24.0, 19.0 / 24.0, -5.0 / 24.0, 1.0 / 24.0, 0.0},  // AM4
    {251.0 / 720.0, 646.0 / 720.0, -264.0 / 720.0, 106.0 / 720.0,
     -19.0 / 720.0},  // AM5
};

void checkOrder(int order, const char* what) {
  if (order < 1 || order > AdamsBashforthMoulton::kMaxOrder) {
    throw std::invalid_argument(std::string("AdamsBashforthMoulton: ") + what +
                                " must be in 1.." +
                                std::to_string(AdamsBashforthMoulton::kMaxOrder));
  }
}

// Allocate the pre-sized spectral history and u^n copy in the execution's own
// residency. The slots are allocated once here; updates copy into them.
void allocateHistory(std::vector<std::vector<Field<std::complex<double>>>>& hist,
                      std::vector<Field<std::complex<double>>>& un, int fields,
                      int snx, int sny, int snz, FieldResidency residency) {
  hist.reserve(static_cast<std::size_t>(fields));
  for (int a = 0; a < fields; ++a) {
    hist.emplace_back();
    hist.back().reserve(static_cast<std::size_t>(AdamsBashforthMoulton::kMaxOrder - 1));
    for (int i = 0; i < AdamsBashforthMoulton::kMaxOrder - 1; ++i) {
      hist.back().emplace_back("nhist", snx, sny, snz, residency);
    }
  }
  un.reserve(static_cast<std::size_t>(fields));
  for (int a = 0; a < fields; ++a) {
    un.emplace_back("un", snx, sny, snz, residency);
  }
}

}  // namespace

AdamsBashforthMoulton::AdamsBashforthMoulton(const SpectralGrid2D& grid,
                                             const Model& model, double dt,
                                             void* mpi_comm, FftKind kind)
    : StabilizedSemiImplicit(grid, model, dt, mpi_comm, kind) {
  allocateHistory(hist_, un_, nFields(), snx(), sny(), snz(),
                   FieldResidency::Host);
}

AdamsBashforthMoulton::AdamsBashforthMoulton(const SpectralGrid2D& grid,
                                              const Model& model, double dt,
                                              void* mpi_comm, FftKind kind,
                                              ExecutionKind execution,
                                              CudaTransport transport)
    : StabilizedSemiImplicit(grid, model, dt, mpi_comm, kind, execution, transport) {
  allocateHistory(hist_, un_, nFields(), snx(), sny(), snz(),
                   stepOps()->residency());
}

void AdamsBashforthMoulton::setPredictorOrder(int order) {
  checkOrder(order, "predictorOrder");
  pred_order_ = order;
}

void AdamsBashforthMoulton::setCorrectorOrder(int order) {
  checkOrder(order, "correctorOrder");
  corr_order_ = order;
}

void AdamsBashforthMoulton::setCorrectorSteps(int steps) {
  if (steps < 0) {
    throw std::invalid_argument(
        "AdamsBashforthMoulton: correctorSteps must be >= 0");
  }
  corr_steps_ = steps;
}

CheckpointIntegration AdamsBashforthMoulton::integrationMetadata() const {
  auto data = StabilizedSemiImplicit::integrationMetadata();
  data.scheme = "adams_bashforth_moulton";
  data.predictor_order = pred_order_;
  data.corrector_order = corr_order_;
  data.corrector_steps = corr_steps_;
  data.history =
      (hist_len_ > 0 && last_h_ > 0.0) ? "saved" : "omitted_reset_required";
  return data;
}

void AdamsBashforthMoulton::captureTrialHistory() {
  has_trial_hist_ = false;
  trial_hist_.resize(hist_.size());
  for (std::size_t a = 0; a < hist_.size(); ++a) {
    trial_hist_[a].reserve(kMaxOrder - 1);
    for (int s = 0; s < hist_len_; ++s) {
      const auto& slot = hist_[a][s];
      if (static_cast<std::size_t>(s) == trial_hist_[a].size()) {
        trial_hist_[a].emplace_back("abm_trial", snx(), sny(), snz(), slot.residency());
      }
      trial_hist_[a][s].copyFrom(slot);
    }
  }
  trial_hist_len_ = hist_len_;
  trial_last_h_ = last_h_;
  has_trial_hist_ = true;
}

void AdamsBashforthMoulton::restoreTrialHistory() {
  if (!has_trial_hist_) {
    return;
  }
  for (std::size_t a = 0; a < trial_hist_.size(); ++a) {
    for (int s = 0; s < trial_hist_len_; ++s) {
      hist_[a][s].copyFrom(trial_hist_[a][s]);
    }
  }
  hist_len_ = trial_hist_len_;
  last_h_ = trial_last_h_;
}

void AdamsBashforthMoulton::discardTrialHistory() noexcept {
  has_trial_hist_ = false;
}

CheckpointHistoryPayload AdamsBashforthMoulton::stageCheckpointHistory() const {
  CheckpointHistoryPayload payload;
  if (hist_len_ <= 0 || last_h_ <= 0.0 || !std::isfinite(last_h_)) {
    return payload;
  }
  const int nf = nFields();
  payload.hist_len = hist_len_;
  payload.last_h = last_h_;
  payload.real_slots.reserve(static_cast<std::size_t>(hist_len_) *
                             static_cast<std::size_t>(nf));

  if (cudaExecution()) {
    Field<double> dev_real("abm_hist_stage_dev", lnx(), lny(), lnz(),
                           FieldResidency::Device);
    for (int s = 0; s < hist_len_; ++s) {
      for (int a = 0; a < nf; ++a) {
        inverse(hist_[static_cast<std::size_t>(a)]
                     [static_cast<std::size_t>(s)],
                dev_real);
        payload.real_slots.emplace_back(
            "abm_hist_s" + std::to_string(s) + "_f" + std::to_string(a),
            lnx(), lny(), lnz(), FieldResidency::Host);
        payload.real_slots.back().copyFrom(dev_real);
      }
    }
    stepOps()->fence();
    return payload;
  }

  // Copy each spectral slot into scratch before inverse() to avoid aliasing
  // live hist_[a][s] during inverse transforms.
  Field<std::complex<double>> spec_scratch(
      "abm_hist_spec_scratch", snx(), sny(), snz(), FieldResidency::Host);
  for (int s = 0; s < hist_len_; ++s) {
    for (int a = 0; a < nf; ++a) {
      stepOps()->copySpectrum(
          hist_[static_cast<std::size_t>(a)][static_cast<std::size_t>(s)],
          spec_scratch);
      payload.real_slots.emplace_back(
          "abm_hist_s" + std::to_string(s) + "_f" + std::to_string(a),
          lnx(), lny(), lnz(), FieldResidency::Host);
      inverse(spec_scratch, payload.real_slots.back());
    }
  }
  return payload;
}

void AdamsBashforthMoulton::stageCheckpointHistoryRestore(
    const CheckpointHistoryPayload& payload) {
  const int nf = nFields();
  const auto expected_shape = localShape();
  core::collectiveGuard(mpi_comm_, "restoreCheckpointHistory preflight", [&] {
    if (payload.hist_len < 0 || payload.hist_len > kMaxOrder - 1) {
      throw std::invalid_argument(
          "AdamsBashforthMoulton::restoreCheckpointHistory: invalid hist_len");
    }
    if (payload.hist_len == 0) {
      if (!payload.real_slots.empty()) {
        throw std::invalid_argument(
            "AdamsBashforthMoulton::restoreCheckpointHistory: non-empty "
            "slots with zero hist_len");
      }
      return;
    }
    if (!(payload.last_h > 0.0) || !std::isfinite(payload.last_h)) {
      throw std::invalid_argument(
          "AdamsBashforthMoulton::restoreCheckpointHistory: last_h must be "
          "positive and finite");
    }
    const std::size_t want_slots =
        static_cast<std::size_t>(payload.hist_len) * static_cast<std::size_t>(nf);
    if (payload.real_slots.size() != want_slots) {
      throw std::invalid_argument(
          "AdamsBashforthMoulton::restoreCheckpointHistory: slot count "
          "mismatch");
    }
    if (static_cast<int>(hist_.size()) != nf) {
      throw std::logic_error(
          "AdamsBashforthMoulton::restoreCheckpointHistory: history field "
          "count mismatch");
    }
    for (int a = 0; a < nf; ++a) {
      if (static_cast<int>(hist_[static_cast<std::size_t>(a)].size()) <
          payload.hist_len) {
        throw std::logic_error(
            "AdamsBashforthMoulton::restoreCheckpointHistory: history slot "
            "capacity mismatch");
      }
    }
    for (const Field<double>& slot : payload.real_slots) {
      if (slot.residency() != FieldResidency::Host) {
        throw std::invalid_argument(
            "AdamsBashforthMoulton::restoreCheckpointHistory: history slots "
            "must be Host-resident");
      }
      if (slot.shape3() != expected_shape) {
        throw std::invalid_argument(
            "AdamsBashforthMoulton::restoreCheckpointHistory: history slot "
            "shape mismatch");
      }
      if (!std::all_of(slot.data(), slot.data() + slot.size(),
                       [](double x) { return std::isfinite(x); })) {
        throw std::runtime_error(
            "AdamsBashforthMoulton::restoreCheckpointHistory: nonfinite "
            "history slot payload");
      }
    }
  });

  if (payload.hist_len == 0) {
    staged_hist_.clear();
    staged_hist_len_ = 0;
    staged_last_h_ = -1.0;
    has_staged_hist_ = true;
    return;
  }

  std::vector<std::vector<Field<std::complex<double>>>> next_hist(
      static_cast<std::size_t>(nf));
  const FieldResidency residency = stepOps()->residency();

  std::unique_ptr<Field<double>> dev_real;
  core::collectiveGuard(mpi_comm_, "restoreCheckpointHistory staging", [&] {
    if (cudaExecution()) {
      dev_real = std::make_unique<Field<double>>(
          "abm_hist_restore_dev", lnx(), lny(), lnz(), FieldResidency::Device);
    }
    for (int a = 0; a < nf; ++a) {
      auto& per_field = next_hist[static_cast<std::size_t>(a)];
      per_field.reserve(static_cast<std::size_t>(payload.hist_len));
      for (int s = 0; s < payload.hist_len; ++s) {
        const auto& shape = hist_[static_cast<std::size_t>(a)]
                                 [static_cast<std::size_t>(s)]
                                     .shape3();
        per_field.emplace_back("abm_hist_staged", shape[0], shape[1], shape[2],
                               residency);
      }
    }
  });

  if (cudaExecution()) {
    for (int s = 0; s < payload.hist_len; ++s) {
      for (int a = 0; a < nf; ++a) {
        const Field<double>& slot =
            payload.real_slots[static_cast<std::size_t>(s) *
                                   static_cast<std::size_t>(nf) +
                               static_cast<std::size_t>(a)];
        core::collectiveGuard(mpi_comm_, "restoreCheckpointHistory upload",
                               [&] { dev_real->copyFrom(slot); });
        forward(*dev_real,
                next_hist[static_cast<std::size_t>(a)]
                         [static_cast<std::size_t>(s)]);
      }
    }
    stepOps()->fence();
  } else {
    for (int s = 0; s < payload.hist_len; ++s) {
      for (int a = 0; a < nf; ++a) {
        const Field<double>& slot =
            payload.real_slots[static_cast<std::size_t>(s) *
                                   static_cast<std::size_t>(nf) +
                               static_cast<std::size_t>(a)];
        forward(slot,
                next_hist[static_cast<std::size_t>(a)]
                         [static_cast<std::size_t>(s)]);
      }
    }
  }

  staged_hist_ = std::move(next_hist);
  staged_hist_len_ = payload.hist_len;
  staged_last_h_ = payload.last_h;
  has_staged_hist_ = true;
}

void AdamsBashforthMoulton::commitStagedCheckpointHistory() noexcept {
  if (!has_staged_hist_) {
    return;
  }
  if (staged_hist_len_ == 0) {
    hist_len_ = 0;
    last_h_ = -1.0;
  } else {
    const int nf = static_cast<int>(staged_hist_.size());
    for (int a = 0; a < nf; ++a) {
      for (int s = 0; s < staged_hist_len_; ++s) {
        std::swap(hist_[static_cast<std::size_t>(a)]
                       [static_cast<std::size_t>(s)],
                  staged_hist_[static_cast<std::size_t>(a)]
                              [static_cast<std::size_t>(s)]);
      }
    }
    hist_len_ = staged_hist_len_;
    last_h_ = staged_last_h_;
  }
  staged_hist_.clear();
  staged_hist_len_ = 0;
  staged_last_h_ = -1.0;
  has_staged_hist_ = false;
}

void AdamsBashforthMoulton::discardStagedCheckpointHistory() noexcept {
  staged_hist_.clear();
  staged_hist_len_ = 0;
  staged_last_h_ = -1.0;
  has_staged_hist_ = false;
}

void AdamsBashforthMoulton::restoreCheckpointHistory(
    const CheckpointHistoryPayload& payload) {
  stageCheckpointHistoryRestore(payload);
  commitStagedCheckpointHistory();
}

void AdamsBashforthMoulton::resetCheckpointHistory() noexcept {
  // See the header: the extrapolation history is not physical state and cannot
  // be recovered from one, so reset it rather than risk reusing a stale one.
  hist_len_ = 0;
  last_h_ = -1.0;
}

std::size_t AdamsBashforthMoulton::schemeHistoryBytes() const {
  std::size_t bytes = 0;
  for (const auto* history : {&hist_, &trial_hist_}) {
    for (const auto& per_field : *history) {
      for (const auto& entry : per_field) {
        bytes += entry.size() * sizeof(std::complex<double>);
      }
    }
  }
  for (const auto& entry : un_) {
    bytes += entry.size() * sizeof(std::complex<double>);
  }
  return bytes;
}

void AdamsBashforthMoulton::applyUpdate(double h, double t) {
  const int nf = nFields();

  // A change of step size invalidates EVERY stored sample: the multistep
  // weights assume a constant spacing. Discard the history and ramp back up on
  // new-spacing samples (audit F05). Resetting the length here -- rather than
  // merely forcing one AB1 update -- is what keeps later steps and correctors
  // from mixing spacings under equal-spacing weights. The changed update then
  // runs AB1, and its corrector is capped at AM2 (only the current interval's
  // two samples are compatible with the new h), by the `hist_len_`-driven
  // corrector cap below.
  const bool dt_changed = (h != last_h_);
  last_h_ = h;
  if (dt_changed) {
    hist_len_ = 0;
  }

  detail::StepOpsBase* ops = stepOps();

  // Keep u^n: the corrector re-applies the update from u^n, not from the
  // predicted value.
  for (int a = 0; a < nf; ++a) {
    if (caps_[static_cast<std::size_t>(a)].frozen) {
      continue;
    }
    ops->copySpectrum(uhat_[a], un_[a]);
  }

  // ---- Adams-Bashforth predictor ----------------------------------------
  // Available samples: hist_len_ past values plus the current Nhat. Row k-1 is
  // the ABk rule, so a request for order k is capped at
  // min(hist_len_, pred_order_ - 1).
  for (int a = 0; a < nf; ++a) {
    if (caps_[static_cast<std::size_t>(a)].frozen) {
      continue;
    }
    const int order = std::min(hist_len_, pred_order_ - 1);
    ops->abmCombine(uhat_[a], un_[a], nhat_[a], Lhat_[a],
                     hist_[a].data(), order + 1, kBeta[order], h);
  }

  // Record Nhat^n for the next step's history, BEFORE any corrector
  // overwrites nhat_. hist_[a][0] must become Nhat^n for the next call, so the
  // valid entries shift right by one.
  const int cap = kMaxOrder - 1;
  if (hist_len_ < cap) {
    ++hist_len_;
  }
  for (int a = 0; a < nf; ++a) {
    if (caps_[static_cast<std::size_t>(a)].frozen) {
      continue;
    }
    for (int i = hist_len_ - 1; i > 0; --i) {
      ops->copySpectrum(hist_[a][static_cast<std::size_t>(i - 1)],
                         hist_[a][static_cast<std::size_t>(i)]);
    }
    ops->copySpectrum(nhat_[a], hist_[a][0]);
  }

  // ---- Adams-Moulton corrector (optional) -------------------------------
  if (corr_steps_ <= 0) {
    return;
  }

  // Each corrector iteration: evaluate Nhat at the current iterate, then
  // re-apply the update from u^n with the AM weights. The source is evaluated
  // at the stage END t + h -- NOT at time_ + h, which coincides with it only
  // during the first substep of a step() (audit F06).
  SourceCacheGuard source_cache(corr_steps_ >= 2 && model_->hasSource(), this, t + h);
  for (int it = 0; it < corr_steps_; ++it) {
    computeNhat(t + h);

    // The available history after the push above: hist_[a][0] is Nhat^n,
    // hist_[a][1] is Nhat^{n-1}, ...  The AM row of order q uses
    // Nhat^{n+1} (the value just computed) plus the first q-1 history
    // entries.
    const int order = std::min(1 + hist_len_, corr_order_);
    for (int a = 0; a < nf; ++a) {
      if (caps_[static_cast<std::size_t>(a)].frozen) {
        continue;
      }
      ops->abmCombine(uhat_[a], un_[a], nhat_[a], Lhat_[a],
                       hist_[a].data(), order, kAlpha[order - 1], h);
    }
  }
}

}  // namespace alouette
