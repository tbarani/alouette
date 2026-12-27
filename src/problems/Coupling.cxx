// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file Coupling.cxx
 * \brief Implementation of transactional staggered and Picard coupling drivers.
 * \author Tommaso Barani
 */
#include "alouette/problems/Coupling.h"

#include "../core/MpiComm.h"
#include "../core/FieldOps.h"
#include "StateFieldPreflight.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Field.h"
#include "alouette/problems/HomogenizationProblem.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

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

MPI_Comm asComm(void* comm) { return core::toMpiComm(comm); }

void rollbackAll(FieldState& state, const std::vector<Problem*>& problems) {
  state.revert();
  for (auto* problem : problems) {
    problem->revert(state);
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

void validateEquationCommunicators(const std::vector<Problem*>& problems, void* comm) {
  const bool has_assembled_spectral =
      std::any_of(problems.begin(), problems.end(), [](const auto* problem) {
        const auto* spectral = dynamic_cast<const SpectralEvolutionProblem*>(problem);
        return spectral && spectral->usesEquationSystem();
      });
  const bool has_legacy_spectral =
      std::any_of(problems.begin(), problems.end(), [](const auto* problem) {
        const auto* spectral = dynamic_cast<const SpectralEvolutionProblem*>(problem);
        return spectral && !spectral->usesEquationSystem();
      });
  const bool has_homogenization =
      std::any_of(problems.begin(), problems.end(), [](const auto* problem) {
        return dynamic_cast<const HomogenizationProblem*>(problem) != nullptr;
      });
  if (!has_assembled_spectral &&
      (!has_homogenization || has_legacy_spectral)) {
    return;
  }
  core::collectiveGuard(comm, "Coupling", [&] {
    for (const auto* problem : problems) {
      if (const auto* spectral = dynamic_cast<const SpectralEvolutionProblem*>(problem)) {
        if (has_assembled_spectral && !spectral->usesEquationSystem()) {
          throw std::invalid_argument(
              "Coupling: legacy spectral problem does not support assembled trial rollback");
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

// Keep the legacy FieldState lifecycle unless an assembled problem participates.
// In mixed runs the entry values of the declared writes are the accepted fields;
// reverting every FieldState field would overwrite external read-only inputs.
class EquationTrials {
 public:
  explicit EquationTrials(const std::vector<Problem*>& problems) {
    const bool has_legacy_spectral =
        std::any_of(problems.begin(), problems.end(), [](const auto* problem) {
          const auto* spectral =
              dynamic_cast<const SpectralEvolutionProblem*>(problem);
          return spectral && !spectral->usesEquationSystem();
        });
    const bool has_assembled_spectral =
        std::any_of(problems.begin(), problems.end(), [](const auto* problem) {
          const auto* spectral =
              dynamic_cast<const SpectralEvolutionProblem*>(problem);
          return spectral && spectral->usesEquationSystem();
        });
    for (auto* problem : problems) {
      auto* spectral = dynamic_cast<SpectralEvolutionProblem*>(problem);
      const bool homogenization_transaction =
          dynamic_cast<HomogenizationProblem*>(problem) != nullptr &&
          (!has_legacy_spectral || has_assembled_spectral);
      if ((spectral && spectral->usesEquationSystem()) ||
          homogenization_transaction) {
        transactions_.push_back(problem);
      }
    }
  }

  void begin(FieldState& state, const std::vector<Problem*>& problems,
             double dt, void* comm) {
    if (transactions_.empty()) {
      return;
    }
    validateEquationCommunicators(problems, comm);
    core::collectiveGuard(comm, "Coupling", [&] {
      const auto [nx, ny, nz] = state.localShape();
      // Commit promotes all FieldState history, not merely this problem's writes.
      for (const auto& name : state.fieldNames()) {
        if (state.hasHistory(name)) {
          const auto& current = state.current(name);
          const auto& previous = state.previous(name);
          if (current.shape3() != state.localShape() || previous.shape3() != state.localShape()) {
            throw std::invalid_argument("Coupling: invalid FieldState history layout");
          }
          detail::preflightStateField(current, state.residency());
          detail::preflightStateField(previous, state.residency());
        }
      }
      std::vector<Problem*> external;
      for (auto* problem : problems) {
        const auto* spectral = dynamic_cast<const SpectralEvolutionProblem*>(problem);
        if (!spectral || !spectral->usesEquationSystem()) {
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
    for (auto* problem : transactions_) {
      if (auto* spectral = dynamic_cast<SpectralEvolutionProblem*>(problem)) {
        spectral->beginTrial(state, dt);
      } else if (auto* homogenization =
                     dynamic_cast<HomogenizationProblem*>(problem)) {
        homogenization->beginTrial(state, dt);
      }
      ++begun_;
    }
    armed_ = true;
  }

  void rollback(FieldState& state, const std::vector<Problem*>& problems) const {
    if (transactions_.empty()) {
      rollbackAll(state, problems);
      return;
    }
    if (!armed_) {
      for (std::size_t k = 0; k < begun_; ++k) {
        transactions_[k]->revert(state);
      }
      return;
    }
    for (std::size_t k = 0; k < names_.size(); ++k) {
      state.current(names_[k]).copyFrom(values_[k]);
    }
    for (auto* problem : problems) {
      problem->revert(state);
    }
  }

 private:
  std::vector<Problem*> transactions_;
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

void CouplingBase::initialize(FieldState& state) {
  // Validate relative communicator membership before entering any solver
  // constructor's collectives. FieldState itself has no communicator handle.
  validateEquationCommunicators(problems_, core::fromMpiComm(asComm(mpi_comm_)));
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

  SolveReport agg;
  agg.converged = true;
  agg.iterations = 0;
  agg.residual = 0.0;
  EquationTrials trials(problems_);

  try {
    trials.begin(state, problems_, dt, opaque_comm);
    for (auto* problem : problems_) {
      SolveReport report;
      core::collectiveGuard(opaque_comm, problem->name().c_str(),
                             [&] { report = problem->solve(state, t, dt); });
      agg.converged = agg.converged && report.converged;
      agg.iterations += report.iterations;
      agg.residual = std::max(agg.residual, report.residual);
      if (!report.metrics.empty()) {
        agg.metrics.set(problem->name(), report.metrics);
      }
    }
  } catch (const std::runtime_error&) {
    trials.rollback(state, problems_);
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

  const std::vector<std::string> written = collectWrittenFields(problems_);
  const std::size_t nf = written.size();
  const auto [lnx, lny, lnz] = state.localShape();
  const FieldResidency residency = state.residency();
  EquationTrials trials(problems_);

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
  } catch (const std::runtime_error&) {
    trials.rollback(state, problems_);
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
        core::collectiveGuard(opaque_comm, problem->name().c_str(),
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
        commitAll(state, problems_);
        return agg;
      }

      core::collectiveGuard(opaque_comm, "PicardCoupling", [&] {
        for (std::size_t k = 0; k < nf; ++k) {
          prev_sweep[k]->copyFrom(state.current(written[k]));
        }
      });
    }
  } catch (const std::runtime_error&) {
    trials.rollback(state, problems_);
    throw;
  }

  trials.rollback(state, problems_);
  throw std::runtime_error(
      "PicardCoupling: failed to converge in " + std::to_string(max_iters_) +
      " iterations (residual=" + std::to_string(agg.residual) +
      ", rtol=" + std::to_string(rtol_) + ")");
}

}  // namespace alouette
