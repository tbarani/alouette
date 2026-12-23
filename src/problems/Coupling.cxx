// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Coupling.cxx
 * \brief Implementation of transactional staggered and Picard coupling drivers.
 * \author Tommaso Barani
 */
#include "alouette/problems/Coupling.h"

#include "../core/MpiComm.h"
#include "../core/FieldOps.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Field.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace alouette {
namespace {

MPI_Comm as_comm(void* comm) { return core::to_mpi_comm(comm); }

void rollback_all(FieldState& state, const std::vector<Problem*>& problems) {
  state.revert();
  for (auto* problem : problems) {
    problem->revert(state);
  }
}

void commit_all(FieldState& state, const std::vector<Problem*>& problems) {
  state.update();
  for (auto* problem : problems) {
    problem->update(state);
  }
}

std::vector<std::string> collect_written_fields(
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

}  // namespace

void CouplingBase::add_problem(Problem& problem) {
  problems_.push_back(&problem);
}

const std::vector<Problem*>& CouplingBase::problems() const noexcept {
  return problems_;
}

void CouplingBase::initialize(FieldState& state) {
  for (auto* problem : problems_) {
    problem->initialize(state);
  }
}

void CouplingBase::execute_post_processings(const FieldState& state, double t,
                                            double dt) {
  for (auto* problem : problems_) {
    problem->execute_post_processings(state, t, dt);
  }
}

StaggeredCoupling::StaggeredCoupling(void* mpi_comm) : mpi_comm_(mpi_comm) {}

SolveReport StaggeredCoupling::execute(FieldState& state, double t, double dt) {
  MPI_Comm comm = as_comm(mpi_comm_);
  void* opaque_comm = core::from_mpi_comm(comm);

  SolveReport agg;
  agg.converged = true;
  agg.iterations = 0;
  agg.residual = 0.0;

  try {
    for (auto* problem : problems_) {
      SolveReport report;
      core::collective_guard(opaque_comm, problem->name().c_str(),
                             [&] { report = problem->solve(state, t, dt); });
      agg.converged = agg.converged && report.converged;
      agg.iterations += report.iterations;
      agg.residual = std::max(agg.residual, report.residual);
      if (!report.metrics.empty()) {
        agg.metrics.set(problem->name(), report.metrics);
      }
    }
  } catch (const std::runtime_error&) {
    rollback_all(state, problems_);
    throw;
  }

  int local_conv = agg.converged ? 1 : 0;
  int global_conv = 0;
  MPI_Allreduce(&local_conv, &global_conv, 1, MPI_INT, MPI_LAND, comm);
  int local_iters = agg.iterations;
  int global_iters = 0;
  MPI_Allreduce(&local_iters, &global_iters, 1, MPI_INT, MPI_MAX, comm);
  double local_res = agg.residual;
  double global_res = 0.0;
  MPI_Allreduce(&local_res, &global_res, 1, MPI_DOUBLE, MPI_MAX, comm);

  agg.converged = (global_conv != 0);
  agg.iterations = global_iters;
  agg.residual = global_res;

  if (agg.converged) {
    commit_all(state, problems_);
  } else {
    rollback_all(state, problems_);
  }
  return agg;
}

PicardCoupling::PicardCoupling(void* mpi_comm, int max_iters, double rtol)
    : mpi_comm_(mpi_comm), max_iters_(max_iters), rtol_(rtol) {
  if (max_iters_ < 1) {
    throw std::invalid_argument("PicardCoupling: max_iters must be >= 1");
  }
  if (!std::isfinite(rtol_) || rtol_ < 0.0) {
    throw std::invalid_argument(
        "PicardCoupling: rtol must be finite and >= 0");
  }
}

SolveReport PicardCoupling::execute(FieldState& state, double t, double dt) {
  MPI_Comm comm = as_comm(mpi_comm_);
  void* opaque_comm = core::from_mpi_comm(comm);

  const std::vector<std::string> written = collect_written_fields(problems_);
  const std::size_t nf = written.size();
  const auto [lnx, lny, lnz] = state.local_shape();
  const FieldResidency residency = state.residency();

  std::vector<std::unique_ptr<Field<double>>> prev_sweep;
  std::unique_ptr<Field<double>> diff_buf;
  try {
    core::collective_guard(opaque_comm, "PicardCoupling", [&] {
      prev_sweep.reserve(nf);
      for (const auto& name : written) {
        auto buf = std::make_unique<Field<double>>(name + "_picard_prev", lnx,
                                                   lny, lnz, residency);
        buf->copy_from(state.current(name));
        prev_sweep.push_back(std::move(buf));
      }
      if (nf > 0) {
        diff_buf = std::make_unique<Field<double>>("picard_diff", lnx, lny, lnz,
                                                   residency);
      }
    });
  } catch (const std::runtime_error&) {
    rollback_all(state, problems_);
    throw;
  }

  SolveReport agg;
  agg.converged = false;
  agg.iterations = 0;
  agg.residual = 0.0;

  try {
    for (int iter = 0; iter < max_iters_; ++iter) {
      bool sweep_conv = true;
      Parameters sweep_metrics;

      for (auto* problem : problems_) {
        SolveReport report;
        core::collective_guard(opaque_comm, problem->name().c_str(),
                               [&] { report = problem->solve(state, t, dt); });
        sweep_conv = sweep_conv && report.converged;
        if (!report.metrics.empty()) {
          sweep_metrics.set(problem->name(), report.metrics);
        }
      }

      int local_conv = sweep_conv ? 1 : 0;
      int global_conv = 0;
      MPI_Allreduce(&local_conv, &global_conv, 1, MPI_INT, MPI_LAND, comm);

      double max_rel = 0.0;
      if (nf > 0) {
        std::vector<double> local_sq(2 * nf, 0.0);
        core::collective_guard(opaque_comm, "PicardCoupling", [&] {
          for (std::size_t k = 0; k < nf; ++k) {
            const auto& curr = state.current(written[k]);
            diff_buf->copy_from(curr);
            detail::FieldOps::axpy(*diff_buf, -1.0, *prev_sweep[k]);
            local_sq[2 * k] = detail::FieldOps::sum_squares(*diff_buf);
            local_sq[2 * k + 1] = detail::FieldOps::sum_squares(curr);
          }
        });

        std::vector<double> global_sq(2 * nf, 0.0);
        MPI_Allreduce(local_sq.data(), global_sq.data(),
                      static_cast<int>(2 * nf), MPI_DOUBLE, MPI_SUM, comm);

        for (std::size_t k = 0; k < nf; ++k) {
          const double diff_norm = std::sqrt(global_sq[2 * k]);
          const double curr_norm = std::sqrt(global_sq[2 * k + 1]);
          const double rel =
              curr_norm > 0.0 ? diff_norm / curr_norm : diff_norm;
          max_rel = std::max(max_rel, rel);
        }
      }

      agg.iterations = iter + 1;
      agg.residual = max_rel;
      agg.metrics = std::move(sweep_metrics);

      if (global_conv != 0 && max_rel < rtol_) {
        agg.converged = true;
        commit_all(state, problems_);
        return agg;
      }

      core::collective_guard(opaque_comm, "PicardCoupling", [&] {
        for (std::size_t k = 0; k < nf; ++k) {
          prev_sweep[k]->copy_from(state.current(written[k]));
        }
      });
    }
  } catch (const std::runtime_error&) {
    rollback_all(state, problems_);
    throw;
  }

  rollback_all(state, problems_);
  throw std::runtime_error(
      "PicardCoupling: failed to converge in " + std::to_string(max_iters_) +
      " iterations (residual=" + std::to_string(agg.residual) +
      ", rtol=" + std::to_string(rtol_) + ")");
}

}  // namespace alouette
