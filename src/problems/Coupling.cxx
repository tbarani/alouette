// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file Coupling.cxx
 * \brief Implementation of transactional staggered and Picard coupling drivers.
 * \author Tommaso Barani
 */
#include "alouette/problems/Coupling.h"

#include "core/FieldOps.h"
#include "core/MpiComm.h"
#include "problems/StateFieldPreflight.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Field.h"
#include "alouette/problems/BoundaryEvolutionProblem.h"
#include "alouette/problems/HomogenizationProblem.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace alouette {
namespace {

MPI_Comm asComm(void* comm) { return core::toMpiComm(comm); }

bool isBuiltInTransactional(const Problem* problem) {
  return dynamic_cast<const SpectralEvolutionProblem*>(problem) != nullptr ||
         dynamic_cast<const HomogenizationProblem*>(problem) != nullptr ||
         dynamic_cast<const BoundaryEvolutionProblem*>(problem) != nullptr;
}

bool ownsFieldSnapshot(const Problem* problem) {
  return dynamic_cast<const SpectralEvolutionProblem*>(problem) != nullptr ||
         dynamic_cast<const BoundaryEvolutionProblem*>(problem) != nullptr;
}

void revertProblem(Problem* problem, FieldState& state) {
  problem->revert(state);
  if (!isBuiltInTransactional(problem)) {
    problem->Problem::revert(state);
  }
}

void commitAll(FieldState& state, const std::vector<Problem*>& problems) {
  for (const auto* problem : problems) {
    if (const auto* homogenization =
            dynamic_cast<const HomogenizationProblem*>(problem)) {
      homogenization->validateTrialCommit();
    }
  }
  state.update();
  for (auto* problem : problems) {
    problem->update(state);
  }
}

std::vector<std::string> collectWrittenFields(
    const std::vector<Problem*>& problems) {
  std::vector<std::string> unique_names;
  std::unordered_set<std::string> seen;
  for (const auto* problem : problems) {
    for (const auto& name : problem->writes()) {
      if (seen.insert(name).second) {
        unique_names.push_back(name);
      }
    }
  }
  return unique_names;
}

void validateEquationCommunicators(const std::vector<Problem*>& problems,
                                   void* comm) {
  const bool has_assembled_spectral =
      std::any_of(problems.begin(), problems.end(), [](const auto* problem) {
        const auto* spectral =
            dynamic_cast<const SpectralEvolutionProblem*>(problem);
        return spectral && spectral->usesEquationSystem();
      });
  const bool has_spectral =
      std::any_of(problems.begin(), problems.end(), [](const auto* problem) {
        return dynamic_cast<const SpectralEvolutionProblem*>(problem) !=
               nullptr;
      });
  const bool has_homogenization =
      std::any_of(problems.begin(), problems.end(), [](const auto* problem) {
        return dynamic_cast<const HomogenizationProblem*>(problem) != nullptr;
      });
  if (!has_spectral && !has_homogenization) {
    return;
  }
  core::collectiveGuard(comm, "Coupling", [&] {
    for (const auto* problem : problems) {
      if (const auto* spectral =
              dynamic_cast<const SpectralEvolutionProblem*>(problem)) {
        if (has_assembled_spectral && !spectral->usesEquationSystem()) {
          throw std::invalid_argument(
              "Coupling: legacy spectral problem does not support assembled "
              "trial rollback");
        }
        spectral->validateCouplingCommunicator(comm);
      }
      if (const auto* homogenization =
              dynamic_cast<const HomogenizationProblem*>(problem)) {
        homogenization->validateCouplingCommunicator(comm);
      }
    }
  });
}

// Snapshot entry values for external problems' declared writes and arm every
// problem's beginTrial() hook so rollback restores accepted fields, solver
// history, and Problem::lastReport() without touching read-only inputs.
class CouplingTrials {
 public:
  explicit CouplingTrials(const std::vector<Problem*>& problems)
      : has_assembled_spectral_(std::any_of(
            problems.begin(), problems.end(),
            [](const auto* problem) {
              const auto* spectral =
                  dynamic_cast<const SpectralEvolutionProblem*>(problem);
              return spectral && spectral->usesEquationSystem();
            })),
        has_homogenization_(std::any_of(
            problems.begin(), problems.end(), [](const auto* problem) {
              return dynamic_cast<const HomogenizationProblem*>(problem) !=
                     nullptr;
            })) {}

  void begin(FieldState& state, const std::vector<Problem*>& problems,
             double dt, void* comm) {
    validateEquationCommunicators(problems, comm);
    core::collectiveGuard(comm, "Coupling", [&] {
      const auto [nx, ny, nz] = state.localShape();
      if (has_assembled_spectral_ || has_homogenization_) {
        // Commit promotes all FieldState history, not merely one problem's
        // writes.
        for (const auto& name : state.fieldNames()) {
          if (state.hasHistory(name)) {
            const auto& current = state.current(name);
            const auto& previous = state.previous(name);
            if (current.shape3() != state.localShape() ||
                previous.shape3() != state.localShape()) {
              throw std::invalid_argument(
                  "Coupling: invalid FieldState history layout");
            }
            detail::preflightStateField(current, state.residency());
            detail::preflightStateField(previous, state.residency());
          }
        }
      }
      std::vector<Problem*> external;
      for (auto* problem : problems) {
        if (!ownsFieldSnapshot(problem)) {
          external.push_back(problem);
        }
      }
      auto names = collectWrittenFields(external);
      std::vector<Field<double>> values;
      values.reserve(names.size());
      for (const auto& name : names) {
        const auto& field = state.current(name);
        values.emplace_back("accepted_write", nx, ny, nz, field.residency());
        values.back().copyFrom(field);
      }
      names_.swap(names);
      values_.swap(values);
    });
    for (auto* problem : problems) {
      problem->beginTrial(state, dt);
      ++begun_;
    }
    armed_ = true;
  }

  void rollback(FieldState& state,
                const std::vector<Problem*>& problems) const {
    if (!armed_) {
      for (std::size_t k = 0; k < begun_; ++k) {
        revertProblem(problems[k], state);
      }
      return;
    }
    for (std::size_t k = 0; k < names_.size(); ++k) {
      state.current(names_[k]).copyFrom(values_[k]);
    }
    for (auto* problem : problems) {
      revertProblem(problem, state);
    }
  }

 private:
  bool has_assembled_spectral_{false};
  bool has_homogenization_{false};
  std::vector<std::string> names_;
  std::vector<Field<double>> values_;
  std::size_t begun_{0};
  bool armed_{false};
};

}  // namespace

void CouplingBase::addProblem(Problem& problem) {
  problems_.push_back(&problem);
}

const std::vector<Problem*>& CouplingBase::problems() const noexcept {
  return problems_;
}

const SolveReport& CouplingBase::lastReport() const noexcept {
  return last_report_;
}

void CouplingBase::initialize(FieldState& state) {
  // Validate relative communicator membership before entering any solver
  // constructor's collectives. FieldState itself has no communicator handle.
  validateEquationCommunicators(problems_,
                                core::fromMpiComm(asComm(mpi_comm_)));
  for (auto* problem : problems_) {
    problem->initialize(state);
  }
}

void CouplingBase::executePostProcessings(const FieldState& state, double t,
                                            double dt) {
  for (auto* problem : problems_) {
    problem->executePostProcessings(state, t, dt);
  }
}

StaggeredCoupling::StaggeredCoupling(void* mpi_comm) { mpi_comm_ = mpi_comm; }

SolveReport StaggeredCoupling::execute(FieldState& state, double t, double dt) {
  MPI_Comm comm = asComm(mpi_comm_);
  void* opaque_comm = core::fromMpiComm(comm);

  const int n_problems = static_cast<int>(problems_.size());
  SolveReport agg;
  agg.converged = true;
  agg.iterations = 0;
  agg.residual = 0.0;
  agg.tolerance = 0.0;
  agg.failing_problem.clear();
  CouplingTrials trials(problems_);

  int local_conv = 1;
  int local_nonfinite = 0;
  int local_fail_idx = n_problems;
  std::vector<double> local_residuals(
      static_cast<std::size_t>(n_problems), 0.0);
  std::vector<double> local_tolerances(
      static_cast<std::size_t>(n_problems), 0.0);
  std::string active_problem = "StaggeredCoupling";

  try {
    trials.begin(state, problems_, dt, opaque_comm);
    for (int idx = 0; idx < n_problems; ++idx) {
      auto* problem = problems_[static_cast<std::size_t>(idx)];
      active_problem = problem->name();
      SolveReport report;
      core::collectiveGuard(opaque_comm, active_problem.c_str(),
                            [&] { report = problem->solve(state, t, dt); });
      const bool res_finite = std::isfinite(report.residual);
      const bool tol_finite = std::isfinite(report.tolerance);
      const auto slot = static_cast<std::size_t>(idx);
      local_residuals[slot] =
          res_finite ? std::max(0.0, report.residual) : 0.0;
      local_tolerances[slot] =
          tol_finite ? std::max(0.0, report.tolerance) : 0.0;
      if (!res_finite) {
        local_nonfinite = 1;
      }
      const bool ok = report.converged && res_finite;
      if (!ok) {
        local_conv = 0;
        local_fail_idx = std::min(local_fail_idx, idx);
      }
      agg.iterations += report.iterations;
      if (!report.metrics.empty()) {
        agg.metrics.set(problem->name(), report.metrics);
      }
    }

    active_problem = "StaggeredCoupling";
    int field_fail_idx = n_problems;
    // Declared writes must be finite on every rank before history promotion.
    core::collectiveGuard(opaque_comm, active_problem.c_str(), [&] {
      for (int idx = 0; idx < n_problems && field_fail_idx == n_problems;
           ++idx) {
        const auto* problem = problems_[static_cast<std::size_t>(idx)];
        for (const auto& name : problem->writes()) {
          if (!detail::FieldOps::finite(state.current(name))) {
            local_conv = 0;
            local_nonfinite = 1;
            field_fail_idx = idx;
            break;
          }
        }
      }
    });
    local_fail_idx = std::min(local_fail_idx, field_fail_idx);
  } catch (const std::exception&) {
    agg.converged = false;
    agg.failing_problem = active_problem;
    last_report_ = agg;
    trials.rollback(state, problems_);
    throw;
  }

  int global_conv = 0;
  MPI_Allreduce(&local_conv, &global_conv, 1, MPI_INT, MPI_LAND, comm);
  int global_nonfinite = 0;
  MPI_Allreduce(&local_nonfinite, &global_nonfinite, 1, MPI_INT, MPI_LOR, comm);
  int global_fail_idx = n_problems;
  MPI_Allreduce(&local_fail_idx, &global_fail_idx, 1, MPI_INT, MPI_MIN, comm);
  int local_iters = agg.iterations;
  int global_iters = 0;
  MPI_Allreduce(&local_iters, &global_iters, 1, MPI_INT, MPI_MAX, comm);
  std::vector<double> global_residuals(static_cast<std::size_t>(n_problems),
                                       0.0);
  std::vector<double> global_tolerances(static_cast<std::size_t>(n_problems),
                                        0.0);
  if (n_problems > 0) {
    MPI_Allreduce(local_residuals.data(), global_residuals.data(), n_problems,
                  MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(local_tolerances.data(), global_tolerances.data(), n_problems,
                  MPI_DOUBLE, MPI_MAX, comm);
  }

  // Never pair a residual with a tolerance from a different subproblem.
  int aggregate_idx = global_fail_idx;
  if (aggregate_idx == n_problems && n_problems > 0) {
    aggregate_idx = static_cast<int>(
        std::max_element(global_residuals.begin(), global_residuals.end()) -
        global_residuals.begin());
  }

  agg.converged = (global_conv != 0 && global_nonfinite == 0);
  agg.iterations = global_iters;
  if (global_nonfinite != 0) {
    agg.residual = std::numeric_limits<double>::quiet_NaN();
  } else if (aggregate_idx < n_problems) {
    agg.residual =
        global_residuals[static_cast<std::size_t>(aggregate_idx)];
  }
  if (aggregate_idx < n_problems) {
    agg.tolerance =
        global_tolerances[static_cast<std::size_t>(aggregate_idx)];
  }
  if (!agg.converged) {
    agg.failing_problem =
        (global_fail_idx < n_problems)
            ? problems_[static_cast<std::size_t>(global_fail_idx)]->name()
            : std::string("StaggeredCoupling");
  } else {
    agg.failing_problem.clear();
  }
  last_report_ = agg;

  if (agg.converged) {
    commitAll(state, problems_);
  } else {
    trials.rollback(state, problems_);
  }
  return agg;
}

PicardCoupling::PicardCoupling(void* mpi_comm, int max_iters, double rtol)
    : max_iters_(max_iters), rtol_(rtol) {
  mpi_comm_ = mpi_comm;
  if (max_iters_ < 1) {
    throw std::invalid_argument("PicardCoupling: max_iters must be >= 1");
  }
  if (!std::isfinite(rtol_) || rtol_ < 0.0) {
    throw std::invalid_argument(
        "PicardCoupling: rtol must be finite and >= 0");
  }
}

SolveReport PicardCoupling::execute(FieldState& state, double t, double dt) {
  MPI_Comm comm = asComm(mpi_comm_);
  void* opaque_comm = core::fromMpiComm(comm);

  const int n_problems = static_cast<int>(problems_.size());
  const std::vector<std::string> written = collectWrittenFields(problems_);
  const std::size_t nf = written.size();
  const auto [lnx, lny, lnz] = state.localShape();
  const FieldResidency residency = state.residency();
  CouplingTrials trials(problems_);

  SolveReport agg;
  agg.converged = false;
  agg.iterations = 0;
  agg.residual = 0.0;
  agg.tolerance = rtol_;
  agg.failing_problem.clear();

  std::vector<std::unique_ptr<Field<double>>> prev_sweep;
  std::unique_ptr<Field<double>> diff_buf;
  try {
    trials.begin(state, problems_, dt, opaque_comm);
    core::collectiveGuard(opaque_comm, "PicardCoupling", [&] {
      prev_sweep.reserve(nf);
      for (const auto& name : written) {
        auto buf = std::make_unique<Field<double>>(name + "_picard_prev", lnx,
                                                   lny, lnz, residency);
        buf->copyFrom(state.current(name));
        prev_sweep.push_back(std::move(buf));
      }
      if (nf > 0) {
        diff_buf = std::make_unique<Field<double>>("picard_diff", lnx, lny, lnz,
                                                   residency);
      }
    });
  } catch (const std::exception&) {
    agg.converged = false;
    agg.iterations = 0;
    agg.residual = 0.0;
    agg.tolerance = rtol_;
    agg.failing_problem = "PicardCoupling";
    last_report_ = agg;
    trials.rollback(state, problems_);
    throw;
  }

  int current_iter = 0;
  int last_fail_idx = n_problems;
  std::string active_problem = "PicardCoupling";

  try {
    for (int iter = 0; iter < max_iters_; ++iter) {
      current_iter = iter + 1;
      int local_conv = 1;
      int local_fail_idx = n_problems;
      Parameters sweep_metrics;

      for (int idx = 0; idx < n_problems; ++idx) {
        auto* problem = problems_[static_cast<std::size_t>(idx)];
        active_problem = problem->name();
        SolveReport report;
        core::collectiveGuard(opaque_comm, active_problem.c_str(),
                              [&] { report = problem->solve(state, t, dt); });
        const bool ok = report.converged && std::isfinite(report.residual);
        if (!ok) {
          local_conv = 0;
          local_fail_idx = std::min(local_fail_idx, idx);
        }
        if (!report.metrics.empty()) {
          sweep_metrics.set(problem->name(), report.metrics);
        }
      }

      int global_conv = 0;
      MPI_Allreduce(&local_conv, &global_conv, 1, MPI_INT, MPI_LAND, comm);
      int global_fail_idx = n_problems;
      MPI_Allreduce(&local_fail_idx, &global_fail_idx, 1, MPI_INT, MPI_MIN,
                    comm);

      double max_rel = 0.0;
      bool finite_rel = true;
      if (nf > 0) {
        std::vector<double> local_sq(2 * nf, 0.0);
        core::collectiveGuard(opaque_comm, "PicardCoupling", [&] {
          for (std::size_t k = 0; k < nf; ++k) {
            const auto& curr = state.current(written[k]);
            diff_buf->copyFrom(curr);
            detail::FieldOps::axpy(*diff_buf, -1.0, *prev_sweep[k]);
            local_sq[2 * k] = detail::FieldOps::sumSquares(*diff_buf);
            local_sq[2 * k + 1] = detail::FieldOps::sumSquares(curr);
          }
        });

        std::vector<double> global_sq(2 * nf, 0.0);
        MPI_Allreduce(local_sq.data(), global_sq.data(),
                      static_cast<int>(2 * nf), MPI_DOUBLE, MPI_SUM, comm);

        for (std::size_t k = 0; k < nf; ++k) {
          if (!std::isfinite(global_sq[2 * k]) ||
              !std::isfinite(global_sq[2 * k + 1]) ||
              global_sq[2 * k] < 0.0 || global_sq[2 * k + 1] < 0.0) {
            finite_rel = false;
            max_rel = std::numeric_limits<double>::quiet_NaN();
            break;
          }
          const double diff_norm = std::sqrt(global_sq[2 * k]);
          const double curr_norm = std::sqrt(global_sq[2 * k + 1]);
          const double rel =
              curr_norm > 0.0 ? diff_norm / curr_norm : diff_norm;
          if (!std::isfinite(rel)) {
            finite_rel = false;
            max_rel = std::numeric_limits<double>::quiet_NaN();
            break;
          }
          max_rel = std::max(max_rel, rel);
        }
      }

      agg.iterations = iter + 1;
      agg.residual = max_rel;
      agg.tolerance = rtol_;
      agg.metrics = std::move(sweep_metrics);

      if (global_conv != 0 && finite_rel && max_rel < rtol_) {
        agg.converged = true;
        agg.failing_problem.clear();
        commitAll(state, problems_);
        last_report_ = agg;
        return agg;
      }

      last_fail_idx = global_fail_idx;
      active_problem = "PicardCoupling";
      core::collectiveGuard(opaque_comm, "PicardCoupling", [&] {
        for (std::size_t k = 0; k < nf; ++k) {
          prev_sweep[k]->copyFrom(state.current(written[k]));
        }
      });
    }
  } catch (const std::exception&) {
    agg.converged = false;
    agg.iterations = current_iter;
    agg.tolerance = rtol_;
    agg.failing_problem = active_problem;
    last_report_ = agg;
    trials.rollback(state, problems_);
    throw;
  }

  agg.converged = false;
  agg.tolerance = rtol_;
  agg.failing_problem =
      (last_fail_idx < n_problems)
          ? problems_[static_cast<std::size_t>(last_fail_idx)]->name()
          : std::string("PicardCoupling");
  last_report_ = agg;
  trials.rollback(state, problems_);
  throw std::runtime_error(
      "PicardCoupling: failed to converge in " +
      std::to_string(agg.iterations) +
      " iterations (residual=" + std::to_string(agg.residual) +
      ", tolerance=" + std::to_string(rtol_) +
      ", failing_problem=" + agg.failing_problem + ")");
}

namespace {

struct ErrorGatingGuard {
  std::vector<SpectralEvolutionProblem*> armed;
  ErrorGatingGuard(CouplingBase& coupling, double rtol, double atol) {
    for (Problem* problem : coupling.problems()) {
      auto* spectral = dynamic_cast<SpectralEvolutionProblem*>(problem);
      if (spectral != nullptr &&
          spectral->timeIntegratorScheme() == "ImexBdf2") {
        spectral->setTrialErrorTolerance(rtol, atol);
        armed.push_back(spectral);
      }
    }
  }
  ~ErrorGatingGuard() {
    for (auto* spectral : armed) {
      spectral->clearTrialErrorTolerance();
    }
  }
  ErrorGatingGuard(const ErrorGatingGuard&) = delete;
  ErrorGatingGuard& operator=(const ErrorGatingGuard&) = delete;
};

double extractTemporalError(const Parameters& metrics, bool& found) {
  double max_err = 0.0;
  for (const auto& [key, val] : metrics.entries()) {
    if (key == "temporal_error_norm") {
      double e = std::numeric_limits<double>::quiet_NaN();
      if (val.is<double>()) {
        e = val.getOrThrow<double>(key);
      }
      found = true;
      if (!std::isfinite(e)) {
        return std::numeric_limits<double>::quiet_NaN();
      }
      max_err = std::max(max_err, e);
    } else if (const auto* nested = val.tryParameters()) {
      bool sub_found = false;
      const double sub_err = extractTemporalError(*nested, sub_found);
      if (sub_found) {
        found = true;
        if (!std::isfinite(sub_err)) {
          return std::numeric_limits<double>::quiet_NaN();
        }
        max_err = std::max(max_err, sub_err);
      }
    }
  }
  return max_err;
}

}  // namespace

AdaptiveCoupling::AdaptiveCoupling(const AdaptiveTimeOptions& options)
    : controller_(options) {}

AdaptiveStepResult AdaptiveCoupling::stepAdaptive(CouplingBase& coupling,
                                                  FieldState& state, double& t,
                                                  double t_limit) {
  auto* staggered = dynamic_cast<StaggeredCoupling*>(&coupling);
  auto* picard = dynamic_cast<PicardCoupling*>(&coupling);
  if (staggered == nullptr && picard == nullptr) {
    throw std::invalid_argument(
        "AdaptiveCoupling: expected StaggeredCoupling or PicardCoupling");
  }
  if (!std::isfinite(t)) {
    throw std::invalid_argument("AdaptiveCoupling: time t must be finite");
  }

  const auto& opts = controller_.options();
  ErrorGatingGuard guard(coupling, opts.rtol, opts.atol);

  const double saved_current_dt = controller_.currentDt();
  double dt_trial =
      saved_current_dt > 0.0
          ? std::clamp(saved_current_dt, opts.dt_min, opts.dt_max)
          : opts.dt_min;
  int rejections = 0;
  bool hit_target = false;

  while (true) {
    if (std::isfinite(t_limit) && t + dt_trial >= t_limit) {
      dt_trial = t_limit - t;
      if (!(dt_trial > 0.0)) {
        return AdaptiveStepResult{true, t, t, 0.0, saved_current_dt, 0.0,
                                  rejections};
      }
      hit_target = true;
    }

    SolveReport report;
    bool threw = false;
    std::string failure_msg;
    try {
      report = staggered != nullptr ? staggered->execute(state, t, dt_trial)
                                    : picard->execute(state, t, dt_trial);
    } catch (const std::exception& e) {
      threw = true;
      failure_msg = e.what();
      report = coupling.lastReport();
    }
    last_report_ = report;

    bool found_err = false;
    double err = extractTemporalError(report.metrics, found_err);
    if (!found_err) {
      err = (!threw && report.converged)
                ? 0.5
                : std::numeric_limits<double>::quiet_NaN();
    }

    if (!threw && report.converged && std::isfinite(err) && err <= 1.0) {
      const double t_old = t;
      const double t_new = hit_target ? t_limit : (t + dt_trial);
      double dt_next = 0.0;
      if (hit_target) {
        const double suggested =
            controller_.proposeAcceptedDt(dt_trial, err, rejections, 1);
        dt_next = std::min(saved_current_dt > 0.0 ? saved_current_dt : dt_trial,
                           suggested);
        controller_.reset(dt_next);
      } else {
        dt_next = controller_.proposeAcceptedDt(dt_trial, err, rejections, 1);
      }
      t = t_new;
      return AdaptiveStepResult{true, t_old, t_new, dt_trial, dt_next, err,
                                rejections};
    }

    ++rejections;
    const double next_trial = controller_.proposeRejectedDt(dt_trial, err, 1);
    if (rejections > opts.max_rejections || next_trial < opts.dt_min ||
        (dt_trial <= opts.dt_min && !hit_target)) {
      throw std::runtime_error(
          "AdaptiveCoupling: step rejected beyond limits (rejections=" +
          std::to_string(rejections) + ", dt_tried=" + std::to_string(dt_trial) +
          ", error_norm=" + std::to_string(err) +
          ", dt_min=" + std::to_string(opts.dt_min) +
          (failure_msg.empty() ? "" : ", last_error=" + failure_msg) + ")");
    }
    dt_trial = std::max(next_trial, opts.dt_min);
    hit_target = false;
  }
}

AdaptiveRunReport AdaptiveCoupling::advanceTo(
    CouplingBase& coupling, FieldState& state, double& t, double t_end,
    double dt_init,
    const std::function<void(const AdaptiveStepResult&, const SolveReport&)>&
        on_step) {
  if (!std::isfinite(t) || !std::isfinite(t_end) || t_end < t) {
    throw std::invalid_argument(
        "AdaptiveCoupling::advanceTo: require finite t <= t_end");
  }
  if (!std::isfinite(dt_init) || !(dt_init > 0.0)) {
    throw std::invalid_argument(
        "AdaptiveCoupling::advanceTo: dt_init must be positive and finite");
  }
  controller_.reset(dt_init);
  AdaptiveRunReport report;
  report.t_start = t;
  report.t_end = t;
  report.dt_next = controller_.currentDt();
  if (t_end == t) {
    return report;
  }

  const auto& opts = controller_.options();
  bool first = true;
  while (t < t_end) {
    if (report.accepted_steps >= opts.max_steps) {
      throw std::runtime_error(
          "AdaptiveCoupling::advanceTo: exceeded max_steps=" +
          std::to_string(opts.max_steps));
    }
    const AdaptiveStepResult res = stepAdaptive(coupling, state, t, t_end);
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
      on_step(res, last_report_);
    }
  }
  return report;
}

}  // namespace alouette
