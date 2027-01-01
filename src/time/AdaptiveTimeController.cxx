// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file AdaptiveTimeController.cxx
 * \brief Implementation of the collective PI adaptive timestep controller.
 * \author Tommaso Barani
 */
#include "alouette/time/AdaptiveTimeController.h"

#include "../core/FieldOps.h"
#include "../core/MpiComm.h"
#include "alouette/core/Collective.h"
#include "alouette/time/ImexBdf2.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {
namespace {

constexpr double kMinErrClamp = 1e-15;
constexpr double kMaxRejectFactor = 0.8;

bool allFieldsFiniteCollective(const StabilizedSemiImplicit& solver) {
  int local_finite = 1;
  for (int a = 0; a < solver.nFields(); ++a) {
    if (!detail::FieldOps::finite(solver.field(a))) {
      local_finite = 0;
      break;
    }
  }
  int global_finite = 0;
  // Sanctioned void* <-> MPI_Comm boundary.
  MPI_Allreduce(&local_finite, &global_finite, 1, MPI_INT, MPI_LAND,
                core::toMpiComm(solver.mpiComm()));
  return global_finite != 0;
}

}  // namespace

void AdaptiveTimeOptions::validate() const {
  if (!std::isfinite(rtol) || !(rtol > 0.0)) {
    throw std::invalid_argument("AdaptiveTimeOptions: rtol must be positive and finite");
  }
  if (!std::isfinite(atol) || !(atol > 0.0)) {
    throw std::invalid_argument("AdaptiveTimeOptions: atol must be positive and finite");
  }
  if (!std::isfinite(dt_min) || !(dt_min > 0.0) ||
      !std::isfinite(dt_max) || !(dt_max >= dt_min)) {
    throw std::invalid_argument("AdaptiveTimeOptions: require 0 < dt_min <= dt_max");
  }
  if (!std::isfinite(safety) || !(safety > 0.0) || !(safety < 1.0)) {
    throw std::invalid_argument("AdaptiveTimeOptions: safety must be in (0, 1)");
  }
  if (!std::isfinite(min_shrink) || !(min_shrink > 0.0) || !(min_shrink < 1.0)) {
    throw std::invalid_argument("AdaptiveTimeOptions: min_shrink must be in (0, 1)");
  }
  if (!std::isfinite(max_growth) || !(max_growth > 1.0)) {
    throw std::invalid_argument("AdaptiveTimeOptions: max_growth must be > 1");
  }
  if (!std::isfinite(reject_shrink) || !(reject_shrink > 0.0) ||
      !(reject_shrink < 1.0)) {
    throw std::invalid_argument("AdaptiveTimeOptions: reject_shrink must be in (0, 1)");
  }
  if (!std::isfinite(deadband_low) || !(deadband_low > 0.0) ||
      !(deadband_low <= 1.0)) {
    throw std::invalid_argument("AdaptiveTimeOptions: deadband_low must be in (0, 1]");
  }
  if (!std::isfinite(deadband_high) || !(deadband_high >= 1.0)) {
    throw std::invalid_argument("AdaptiveTimeOptions: deadband_high must be >= 1");
  }
  if (max_rejections < 1) {
    throw std::invalid_argument("AdaptiveTimeOptions: max_rejections must be >= 1");
  }
  if (max_steps < 1) {
    throw std::invalid_argument("AdaptiveTimeOptions: max_steps must be >= 1");
  }
}

AdaptiveTimeController::AdaptiveTimeController(
    const AdaptiveTimeOptions& options)
    : opts_(options) {
  opts_.validate();
}

void AdaptiveTimeController::reset(double initial_dt) {
  current_dt_ = (initial_dt > 0.0 && std::isfinite(initial_dt))
                    ? std::clamp(initial_dt, opts_.dt_min, opts_.dt_max)
                    : -1.0;
  prev_err_ = 1.0;
  has_prev_err_ = false;
  prev_rejected_ = false;
}

double AdaptiveTimeController::proposeAcceptedDt(double dt_used,
                                                 double error_norm,
                                                 int rejections_this_step,
                                                 int estimator_order) {
  const double q = static_cast<double>(std::max(1, estimator_order) + 1);
  const double e_now = std::max(error_norm, kMinErrClamp);
  double fac = 1.0;
  if (opts_.use_pi && has_prev_err_ && !prev_rejected_ &&
      rejections_this_step == 0) {
    const double beta1 = 0.7 / q;
    const double beta2 = 0.4 / q;
    fac = opts_.safety * std::pow(e_now, -beta1) *
          std::pow(std::max(prev_err_, kMinErrClamp), beta2);
  } else {
    fac = opts_.safety * std::pow(e_now, -1.0 / q);
  }
  if (prev_rejected_ || rejections_this_step > 0) {
    fac = std::min(fac, 1.0);
  }
  if (!std::isfinite(fac)) {
    fac = 1.0;
  }
  fac = std::clamp(fac, opts_.min_shrink, opts_.max_growth);
  if (fac >= opts_.deadband_low && fac <= opts_.deadband_high) {
    fac = 1.0;
  }
  prev_err_ = e_now;
  has_prev_err_ = true;
  prev_rejected_ = (rejections_this_step > 0);
  return std::clamp(dt_used * fac, opts_.dt_min, opts_.dt_max);
}

double AdaptiveTimeController::proposeRejectedDt(double dt_tried,
                                                 double error_norm,
                                                 int estimator_order) const {
  if (!std::isfinite(error_norm) || error_norm <= 1.0) {
    return dt_tried * opts_.reject_shrink;
  }
  const double q = static_cast<double>(std::max(1, estimator_order) + 1);
  const double fac = std::clamp(opts_.safety * std::pow(error_norm, -1.0 / q),
                                opts_.min_shrink, kMaxRejectFactor);
  return dt_tried * fac;
}

void AdaptiveTimeController::ensureScratch(const StabilizedSemiImplicit& solver,
                                           bool need_full) {
  const int nf = solver.nFields();
  const auto shape = solver.localShape();
  const auto res = solver.field(0).residency();
  const bool resize_backup =
      static_cast<int>(backup_fields_.size()) != nf ||
      (nf > 0 && (backup_fields_[0].shape3() != shape ||
                  backup_fields_[0].residency() != res));
  if (resize_backup) {
    backup_fields_.clear();
    backup_fields_.reserve(static_cast<std::size_t>(nf));
    for (int a = 0; a < nf; ++a) {
      backup_fields_.emplace_back("adaptive_backup", shape[0], shape[1], shape[2], res);
    }
    full_fields_.clear();
    diff_fields_.clear();
  }
  if (need_full && static_cast<int>(full_fields_.size()) != nf) {
    full_fields_.clear();
    diff_fields_.clear();
    full_fields_.reserve(static_cast<std::size_t>(nf));
    diff_fields_.reserve(static_cast<std::size_t>(nf));
    for (int a = 0; a < nf; ++a) {
      full_fields_.emplace_back("adaptive_full", shape[0], shape[1], shape[2], res);
      diff_fields_.emplace_back("adaptive_diff", shape[0], shape[1], shape[2], res);
    }
  }
}

double AdaptiveTimeController::stepDoublingError(
    StabilizedSemiImplicit& solver, double dt_trial, bool& all_finite,
    std::string& failure_msg) {
  const int nf = solver.nFields();
  const double t0 = solver.time();
  const double half_dt = 0.5 * dt_trial;
  all_finite = false;

  bool step_ok = true;
  try {
    solver.setDt(dt_trial);
    solver.step();
    for (int a = 0; a < nf; ++a) {
      full_fields_[static_cast<std::size_t>(a)].copyFrom(solver.field(a));
    }
  } catch (const std::exception& e) {
    step_ok = false;
    failure_msg = e.what();
  }
  int global_ok = 0;
  const int local_ok_full = step_ok ? 1 : 0;
  MPI_Allreduce(&local_ok_full, &global_ok, 1, MPI_INT, MPI_LAND,
                core::toMpiComm(solver.mpiComm()));
  if (global_ok == 0 || !allFieldsFiniteCollective(solver)) {
    return std::numeric_limits<double>::quiet_NaN();
  }

  for (int a = 0; a < nf; ++a) {
    solver.field(a).copyFrom(backup_fields_[static_cast<std::size_t>(a)]);
  }
  solver.setTime(t0);
  solver.restoreTrialHistory();

  step_ok = true;
  try {
    solver.setDt(half_dt);
    solver.step();
    solver.step();
  } catch (const std::exception& e) {
    step_ok = false;
    failure_msg = e.what();
  }
  const int local_ok_half = step_ok ? 1 : 0;
  MPI_Allreduce(&local_ok_half, &global_ok, 1, MPI_INT, MPI_LAND,
                core::toMpiComm(solver.mpiComm()));
  if (global_ok == 0 || !allFieldsFiniteCollective(solver)) {
    return std::numeric_limits<double>::quiet_NaN();
  }

  std::vector<double> local_sq(static_cast<std::size_t>(3 * nf), 0.0);
  for (int a = 0; a < nf; ++a) {
    const auto idx = static_cast<std::size_t>(a);
    diff_fields_[idx].copyFrom(solver.field(a));
    detail::FieldOps::axpy(diff_fields_[idx], -1.0, full_fields_[idx]);
    local_sq[static_cast<std::size_t>(3 * a)] =
        detail::FieldOps::sumSquares(diff_fields_[idx]);
    local_sq[static_cast<std::size_t>(3 * a + 1)] =
        detail::FieldOps::sumSquares(solver.field(a));
    local_sq[static_cast<std::size_t>(3 * a + 2)] =
        detail::FieldOps::sumSquares(backup_fields_[idx]);
  }
  std::vector<double> global_sq(local_sq.size(), 0.0);
  MPI_Allreduce(local_sq.data(), global_sq.data(),
                static_cast<int>(local_sq.size()), MPI_DOUBLE, MPI_SUM,
                core::toMpiComm(solver.mpiComm()));

  const auto& g = solver.grid();
  const double inv_cells =
      1.0 / (static_cast<double>(g.Nx) * static_cast<double>(g.Ny) *
             static_cast<double>(g.Nz));
  double max_norm = 0.0;
  for (int a = 0; a < nf; ++a) {
    const double d_sq = global_sq[static_cast<std::size_t>(3 * a)];
    const double n_sq = global_sq[static_cast<std::size_t>(3 * a + 1)];
    const double o_sq = global_sq[static_cast<std::size_t>(3 * a + 2)];
    if (!std::isfinite(d_sq) || !std::isfinite(n_sq) || !std::isfinite(o_sq)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    const double err_rms = std::sqrt(std::max(0.0, d_sq) * inv_cells);
    const double scale_rms =
        std::sqrt(std::max(0.0, std::max(n_sq, o_sq)) * inv_cells);
    max_norm = std::max(max_norm, err_rms / (opts_.atol + opts_.rtol * scale_rms));
  }
  all_finite = std::isfinite(max_norm);
  return max_norm;
}

AdaptiveStepResult AdaptiveTimeController::stepAdaptive(
    StabilizedSemiImplicit& solver, double t_limit) {
  auto* imex = dynamic_cast<ImexBdf2*>(&solver);
  const bool use_embedded = (imex != nullptr);
  ensureScratch(solver, !use_embedded);

  const int nf = solver.nFields();
  const double t0 = solver.time();
  const double dt0 = solver.dt();
  for (int a = 0; a < nf; ++a) {
    backup_fields_[static_cast<std::size_t>(a)].copyFrom(solver.field(a));
  }
  solver.captureTrialHistory();

  const double saved_current_dt = (current_dt_ > 0.0) ? current_dt_ : dt0;
  double dt_trial = std::clamp(saved_current_dt, opts_.dt_min, opts_.dt_max);
  int rejections = 0;
  bool hit_target = false;

  while (true) {
    if (std::isfinite(t_limit) && t0 + dt_trial >= t_limit) {
      dt_trial = t_limit - t0;
      if (!(dt_trial > 0.0)) {
        solver.discardTrialHistory();
        return AdaptiveStepResult{true, t0, t0, 0.0, saved_current_dt, 0.0, rejections};
      }
      hit_target = true;
    }

    double err = std::numeric_limits<double>::quiet_NaN();
    bool step_ok = true;
    std::string failure_msg;
    if (use_embedded) {
      try {
        solver.setDt(dt_trial);
        solver.step();
      } catch (const std::exception& e) {
        step_ok = false;
        failure_msg = e.what();
      }
      int global_ok = 0;
      const int local_ok = step_ok ? 1 : 0;
      MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT, MPI_LAND,
                    core::toMpiComm(solver.mpiComm()));
      step_ok = (global_ok != 0);
      if (step_ok && imex->lastUpdateFinite() &&
          allFieldsFiniteCollective(solver)) {
        err = imex->normalizedError(opts_.rtol, opts_.atol);
      } else {
        step_ok = false;
      }
    } else {
      bool finite_ok = false;
      err = stepDoublingError(solver, dt_trial, finite_ok, failure_msg);
      step_ok = finite_ok;
    }

    if (step_ok && std::isfinite(err) && err <= 1.0) {
      if (hit_target) {
        solver.setTime(t_limit);
        const double suggested =
            proposeAcceptedDt(dt_trial, err, rejections, 1);
        current_dt_ = std::min(saved_current_dt, suggested);
      } else {
        current_dt_ = proposeAcceptedDt(dt_trial, err, rejections, 1);
      }
      solver.setDt(current_dt_);
      solver.discardTrialHistory();
      return AdaptiveStepResult{true, t0, solver.time(), dt_trial,
                                current_dt_, err, rejections};
    }

    // Reject trial and restore exact accepted state and history.
    for (int a = 0; a < nf; ++a) {
      solver.field(a).copyFrom(backup_fields_[static_cast<std::size_t>(a)]);
    }
    solver.setTime(t0);
    solver.setDt(dt0);
    solver.restoreTrialHistory();

    ++rejections;
    const double next_trial = proposeRejectedDt(dt_trial, err, 1);
    if (rejections > opts_.max_rejections || next_trial < opts_.dt_min ||
        (dt_trial <= opts_.dt_min && !hit_target)) {
      solver.discardTrialHistory();
      throw std::runtime_error(
          "AdaptiveTimeController: step rejected beyond limits (rejections=" +
          std::to_string(rejections) + ", dt_tried=" + std::to_string(dt_trial) +
          ", error_norm=" + std::to_string(err) +
          ", dt_min=" + std::to_string(opts_.dt_min) +
          (failure_msg.empty() ? "" : ", last_error=" + failure_msg) + ")");
    }
    dt_trial = std::max(next_trial, opts_.dt_min);
    hit_target = false;
  }
}

AdaptiveRunReport AdaptiveTimeController::advanceTo(
    StabilizedSemiImplicit& solver, double t_end,
    const std::function<void(const AdaptiveStepResult&)>& on_step) {
  if (!std::isfinite(t_end) || t_end < solver.time()) {
    throw std::invalid_argument(
        "AdaptiveTimeController::advanceTo: t_end must be finite and >= solver.time()");
  }
  AdaptiveRunReport report;
  report.t_start = solver.time();
  report.t_end = solver.time();
  report.dt_next = (current_dt_ > 0.0) ? current_dt_ : solver.dt();
  if (t_end == solver.time()) {
    return report;
  }

  bool first = true;
  while (solver.time() < t_end) {
    if (report.accepted_steps >= opts_.max_steps) {
      throw std::runtime_error(
          "AdaptiveTimeController::advanceTo: exceeded max_steps=" +
          std::to_string(opts_.max_steps));
    }
    const AdaptiveStepResult res = stepAdaptive(solver, t_end);
    ++report.accepted_steps;
    report.rejected_steps += res.rejections;
    report.t_end = res.t_new;
    report.dt_next = res.dt_next;
    report.max_error_norm = std::max(report.max_error_norm, res.error_norm);
    if (first) {
      report.dt_min_used = res.dt_used;
      report.dt_max_used = res.dt_used;
      first = false;
    } else {
      report.dt_min_used = std::min(report.dt_min_used, res.dt_used);
      report.dt_max_used = std::max(report.dt_max_used, res.dt_used);
    }
    if (on_step) {
      on_step(res);
    }
  }
  return report;
}

}  // namespace alouette
