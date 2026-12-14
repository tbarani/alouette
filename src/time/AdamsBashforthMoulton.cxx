// SPDX-License-Identifier: GPL-3.0-or-later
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
void begin_abm_source_cache(const StabilizedSemiImplicit* solver, double t);
void end_abm_source_cache() noexcept;
/// \endcond
}  // namespace detail

namespace {

struct SourceCacheGuard {
  bool active = false;
  SourceCacheGuard(bool enable, const StabilizedSemiImplicit* solver, double t)
      : active(enable) {
    if (active) detail::begin_abm_source_cache(solver, t);
  }
  ~SourceCacheGuard() {
    if (active) detail::end_abm_source_cache();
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

void check_order(int order, const char* what) {
  if (order < 1 || order > AdamsBashforthMoulton::kMaxOrder) {
    throw std::invalid_argument(std::string("AdamsBashforthMoulton: ") + what +
                                " must be in 1.." +
                                std::to_string(AdamsBashforthMoulton::kMaxOrder));
  }
}

// Allocate the pre-sized spectral history and u^n copy in the execution's own
// residency. The slots are allocated once here; updates copy into them.
void allocate_history(std::vector<std::vector<Field<std::complex<double>>>>& hist,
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
  allocate_history(hist_, un_, n_fields(), snx(), sny(), snz(),
                   FieldResidency::Host);
}

AdamsBashforthMoulton::AdamsBashforthMoulton(const SpectralGrid2D& grid,
                                              const Model& model, double dt,
                                              void* mpi_comm, FftKind kind,
                                              ExecutionKind execution,
                                              CudaTransport transport)
    : StabilizedSemiImplicit(grid, model, dt, mpi_comm, kind, execution, transport) {
  allocate_history(hist_, un_, n_fields(), snx(), sny(), snz(),
                   execution == ExecutionKind::Cuda ? FieldResidency::Cuda
                                                    : FieldResidency::Host);
}

void AdamsBashforthMoulton::set_predictor_order(int order) {
  check_order(order, "predictor_order");
  pred_order_ = order;
}

void AdamsBashforthMoulton::set_corrector_order(int order) {
  check_order(order, "corrector_order");
  corr_order_ = order;
}

void AdamsBashforthMoulton::set_corrector_steps(int steps) {
  if (steps < 0) {
    throw std::invalid_argument(
        "AdamsBashforthMoulton: corrector_steps must be >= 0");
  }
  corr_steps_ = steps;
}

CheckpointIntegration AdamsBashforthMoulton::integration_metadata() const {
  auto data = StabilizedSemiImplicit::integration_metadata();
  data.scheme = "adams_bashforth_moulton";
  data.predictor_order = pred_order_;
  data.corrector_order = corr_order_;
  data.corrector_steps = corr_steps_;
  data.history =
      (hist_len_ > 0 && last_h_ > 0.0) ? "saved" : "omitted_reset_required";
  return data;
}

CheckpointHistoryPayload AdamsBashforthMoulton::stage_checkpoint_history() const {
  CheckpointHistoryPayload payload;
  if (hist_len_ <= 0 || last_h_ <= 0.0 || !std::isfinite(last_h_)) {
    return payload;
  }
  const int nf = n_fields();
  payload.hist_len = hist_len_;
  payload.last_h = last_h_;
  payload.real_slots.reserve(static_cast<std::size_t>(hist_len_) *
                             static_cast<std::size_t>(nf));

#ifdef ALOUETTE_HAVE_GPU
  if (cuda_execution()) {
    Field<double> dev_real("abm_hist_stage_dev", lnx(), lny(), lnz(),
                           FieldResidency::Cuda);
    for (int s = 0; s < hist_len_; ++s) {
      for (int a = 0; a < nf; ++a) {
        inverse(hist_[static_cast<std::size_t>(a)]
                     [static_cast<std::size_t>(s)],
                dev_real);
        payload.real_slots.emplace_back(
            "abm_hist_s" + std::to_string(s) + "_f" + std::to_string(a),
            lnx(), lny(), lnz(), FieldResidency::Host);
        payload.real_slots.back().copy_from(dev_real);
      }
    }
    Kokkos::DefaultExecutionSpace().fence();
    return payload;
  }
#endif

  // Copy each spectral slot into scratch before inverse() so FFTW's c2r
  // executor cannot overwrite live hist_[a][s] on non-reshaped line grids.
  Field<std::complex<double>> spec_scratch(
      "abm_hist_spec_scratch", snx(), sny(), snz(), FieldResidency::Host);
  for (int s = 0; s < hist_len_; ++s) {
    for (int a = 0; a < nf; ++a) {
      spec_scratch.copy_from(
          hist_[static_cast<std::size_t>(a)][static_cast<std::size_t>(s)]);
      payload.real_slots.emplace_back(
          "abm_hist_s" + std::to_string(s) + "_f" + std::to_string(a),
          lnx(), lny(), lnz(), FieldResidency::Host);
      inverse(spec_scratch, payload.real_slots.back());
    }
  }
  return payload;
}

void AdamsBashforthMoulton::stage_checkpoint_history_restore(
    const CheckpointHistoryPayload& payload) {
  const int nf = n_fields();
  const auto expected_shape = local_shape();
  core::collective_guard(mpi_comm_, "restore_checkpoint_history preflight", [&] {
    if (payload.hist_len < 0 || payload.hist_len > kMaxOrder - 1) {
      throw std::invalid_argument(
          "AdamsBashforthMoulton::restore_checkpoint_history: invalid hist_len");
    }
    if (payload.hist_len == 0) {
      if (!payload.real_slots.empty()) {
        throw std::invalid_argument(
            "AdamsBashforthMoulton::restore_checkpoint_history: non-empty "
            "slots with zero hist_len");
      }
      return;
    }
    if (!(payload.last_h > 0.0) || !std::isfinite(payload.last_h)) {
      throw std::invalid_argument(
          "AdamsBashforthMoulton::restore_checkpoint_history: last_h must be "
          "positive and finite");
    }
    const std::size_t want_slots =
        static_cast<std::size_t>(payload.hist_len) * static_cast<std::size_t>(nf);
    if (payload.real_slots.size() != want_slots) {
      throw std::invalid_argument(
          "AdamsBashforthMoulton::restore_checkpoint_history: slot count "
          "mismatch");
    }
    if (static_cast<int>(hist_.size()) != nf) {
      throw std::logic_error(
          "AdamsBashforthMoulton::restore_checkpoint_history: history field "
          "count mismatch");
    }
    for (int a = 0; a < nf; ++a) {
      if (static_cast<int>(hist_[static_cast<std::size_t>(a)].size()) <
          payload.hist_len) {
        throw std::logic_error(
            "AdamsBashforthMoulton::restore_checkpoint_history: history slot "
            "capacity mismatch");
      }
    }
    for (const Field<double>& slot : payload.real_slots) {
      if (slot.residency() != FieldResidency::Host) {
        throw std::invalid_argument(
            "AdamsBashforthMoulton::restore_checkpoint_history: history slots "
            "must be Host-resident");
      }
      if (slot.shape3() != expected_shape) {
        throw std::invalid_argument(
            "AdamsBashforthMoulton::restore_checkpoint_history: history slot "
            "shape mismatch");
      }
      if (!std::all_of(slot.data(), slot.data() + slot.size(),
                       [](double x) { return std::isfinite(x); })) {
        throw std::runtime_error(
            "AdamsBashforthMoulton::restore_checkpoint_history: nonfinite "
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
  const FieldResidency residency =
      cuda_execution() ? FieldResidency::Cuda : FieldResidency::Host;

#ifdef ALOUETTE_HAVE_GPU
  std::unique_ptr<Field<double>> dev_real;
#endif
  core::collective_guard(mpi_comm_, "restore_checkpoint_history staging", [&] {
#ifdef ALOUETTE_HAVE_GPU
    if (cuda_execution()) {
      dev_real = std::make_unique<Field<double>>(
          "abm_hist_restore_dev", lnx(), lny(), lnz(), FieldResidency::Cuda);
    }
#endif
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

#ifdef ALOUETTE_HAVE_GPU
  if (cuda_execution()) {
    for (int s = 0; s < payload.hist_len; ++s) {
      for (int a = 0; a < nf; ++a) {
        const Field<double>& slot =
            payload.real_slots[static_cast<std::size_t>(s) *
                                   static_cast<std::size_t>(nf) +
                               static_cast<std::size_t>(a)];
        core::collective_guard(mpi_comm_, "restore_checkpoint_history upload",
                               [&] { dev_real->copy_from(slot); });
        forward(*dev_real,
                next_hist[static_cast<std::size_t>(a)]
                         [static_cast<std::size_t>(s)]);
      }
    }
    Kokkos::DefaultExecutionSpace().fence();
  } else
#endif
  {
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

void AdamsBashforthMoulton::commit_staged_checkpoint_history() noexcept {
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

void AdamsBashforthMoulton::discard_staged_checkpoint_history() noexcept {
  staged_hist_.clear();
  staged_hist_len_ = 0;
  staged_last_h_ = -1.0;
  has_staged_hist_ = false;
}

void AdamsBashforthMoulton::restore_checkpoint_history(
    const CheckpointHistoryPayload& payload) {
  stage_checkpoint_history_restore(payload);
  commit_staged_checkpoint_history();
}

void AdamsBashforthMoulton::reset_checkpoint_history() noexcept {
  // See the header: the extrapolation history is not physical state and cannot
  // be recovered from one, so reset it rather than risk reusing a stale one.
  hist_len_ = 0;
  last_h_ = -1.0;
}

std::size_t AdamsBashforthMoulton::scheme_history_bytes() const {
  std::size_t bytes = 0;
  for (const auto& per_field : hist_) {
    for (const auto& entry : per_field) {
      bytes += entry.size() * sizeof(std::complex<double>);
    }
  }
  for (const auto& entry : un_) {
    bytes += entry.size() * sizeof(std::complex<double>);
  }
  return bytes;
}

void AdamsBashforthMoulton::apply_update(double h, double t) {
  const int nf = n_fields();
  // un_, hist_, uhat_, nhat_ and Lhat_ are all SPECTRAL: outbox extents
  // (Nx/2+1 along x under r2c; identical to the real extents under c2c).
  const int nx = snx();
  const int ny = sny();
  const int nz = snz();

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

#ifdef ALOUETTE_HAVE_GPU
  if (detail::DeviceStep* cuda = cuda_step()) {
    (void)cuda;
    // Device-resident ABM: same order caps, history invalidation, stage-end
    // source and restart policy as the Host path below. Every operation copies
    // into pre-allocated spectral Fields; no host vector crosses a kernel.
    for (int a = 0; a < nf; ++a)
      detail::DeviceStep::copy_spectrum(uhat_[a], un_[a]);

    for (int a = 0; a < nf; ++a) {
      const int order = std::min(hist_len_, pred_order_ - 1);
      detail::DeviceStep::abm_combine(uhat_[a], un_[a], nhat_[a], Lhat_[a],
                                    hist_[a].data(), order + 1, kBeta[order], h);
    }

    const int cap = kMaxOrder - 1;
    if (hist_len_ < cap) ++hist_len_;
    for (int a = 0; a < nf; ++a) {
      for (int i = hist_len_ - 1; i > 0; --i)
        detail::DeviceStep::copy_spectrum(hist_[a][static_cast<std::size_t>(i - 1)],
                                        hist_[a][static_cast<std::size_t>(i)]);
      detail::DeviceStep::copy_spectrum(nhat_[a], hist_[a][0]);
    }

    SourceCacheGuard source_cache(corr_steps_ >= 2 && model_->has_source(), this, t + h);
    for (int it = 0; it < corr_steps_; ++it) {
      compute_nhat(t + h);
      const int order = std::min(1 + hist_len_, corr_order_);
      for (int a = 0; a < nf; ++a) {
        detail::DeviceStep::abm_combine(uhat_[a], un_[a], nhat_[a], Lhat_[a],
                                      hist_[a].data(), order, kAlpha[order - 1], h);
      }
    }
    return;
  }
#endif

  // Keep u^n: the corrector re-applies the update from u^n, not from the
  // predicted value.
  for (int a = 0; a < nf; ++a) {
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          un_[a].host(i, j, k) = uhat_[a].host(i, j, k);
        }
      }
    }
  }

  // ---- Adams-Bashforth predictor ----------------------------------------
  // Available samples: hist_len_ past values plus the current Nhat. Row k-1 is
  // the ABk rule, so a request for order k is capped at
  // min(hist_len_, pred_order_ - 1). The old `min(dt_changed ? 0 : hist_len_,
  // pred_order_)` indexed the table with a term-count and thus ran AB(k+1) for
  // a request of ABk (audit F03); with the F05 reset above, a spacing change
  // simply drives hist_len_ to 0, which selects AB1 (row 0).
  for (int a = 0; a < nf; ++a) {
    const int order = std::min(hist_len_, pred_order_ - 1);
    const Field<std::complex<double>>& la = Lhat_[a];
    const Field<std::complex<double>>& na = nhat_[a];
    const std::vector<Field<std::complex<double>>>& ha = hist_[a];
    Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
      std::complex<double> num =
          un_[a].host(ijk.i, ijk.j, ijk.k) +
          (h * kBeta[order][0]) * na.host(ijk.i, ijk.j, ijk.k);
      for (int i = 1; i <= order; ++i) {
        num += (h * kBeta[order][i]) *
               ha[static_cast<std::size_t>(i - 1)].host(ijk.i, ijk.j, ijk.k);
      }
      const double den = 1.0 - h * la.host(ijk.i, ijk.j, ijk.k).real();
      uhat_[a].host(ijk.i, ijk.j, ijk.k) = num / den;
    });
  }

  // Record Nhat^n for the next step's history, BEFORE any corrector
  // overwrites nhat_. hist_[a][0] must become Nhat^n for the next call, so the
  // valid entries shift right by one.
  const int cap = kMaxOrder - 1;
  if (hist_len_ < cap) {
    ++hist_len_;
  }
  for (int a = 0; a < nf; ++a) {
    for (int i = hist_len_ - 1; i > 0; --i) {
      hist_[a][static_cast<std::size_t>(i)].copy_from(
          hist_[a][static_cast<std::size_t>(i - 1)]);
    }
    hist_[a][0].copy_from(nhat_[a]);
  }

  // ---- Adams-Moulton corrector (optional) -------------------------------
  if (corr_steps_ <= 0) {
    return;
  }

  // Each corrector iteration: evaluate Nhat at the current iterate, then
  // re-apply the update from u^n with the AM weights. The source is evaluated
  // at the stage END t + h -- NOT at time_ + h, which coincides with it only
  // during the first substep of a step() (audit F06).
  SourceCacheGuard source_cache(corr_steps_ >= 2 && model_->has_source(), this, t + h);
  for (int it = 0; it < corr_steps_; ++it) {
    compute_nhat(t + h);

    // The available history after the push above: hist_[a][0] is Nhat^n,
    // hist_[a][1] is Nhat^{n-1}, ...  The AM row of order q uses
    // Nhat^{n+1} (the value just computed) plus the first q-1 history
    // entries.
    const int order = std::min(1 + hist_len_,
                               corr_order_);
    for (int a = 0; a < nf; ++a) {
      const Field<std::complex<double>>& la = Lhat_[a];
      const Field<std::complex<double>>& nnew = nhat_[a];
      const std::vector<Field<std::complex<double>>>& ha = hist_[a];
      Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
        std::complex<double> num =
            un_[a].host(ijk.i, ijk.j, ijk.k) +
            (h * kAlpha[order - 1][0]) * nnew.host(ijk.i, ijk.j, ijk.k);
        for (int i = 1; i < order; ++i) {
          num += (h * kAlpha[order - 1][i]) *
                 ha[static_cast<std::size_t>(i - 1)].host(ijk.i, ijk.j, ijk.k);
        }
        const double den = 1.0 - h * la.host(ijk.i, ijk.j, ijk.k).real();
        uhat_[a].host(ijk.i, ijk.j, ijk.k) = num / den;
      });
    }
  }
}

}  // namespace alouette
