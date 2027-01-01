// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file SpectralEvolutionProblem.cxx
 * \brief Implementation of the periodic spectral evolution `Problem`.
 * \author Tommaso Barani
 */
#include "alouette/problems/SpectralEvolutionProblem.h"

#include "core/FieldOps.h"
#include "core/MpiComm.h"
#include "problems/FieldStateH5Internal.h"
#include "problems/StateFieldPreflight.h"
#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/ImexBdf2.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace alouette {
namespace {

FftKind parseFftKind(const Parameters& params) {
  const std::string fft_name = params.getOr<std::string>("fft", "r2c");
  if (fft_name == "r2c" || fft_name == "R2C") {
    return FftKind::R2C;
  }
  if (fft_name == "c2c" || fft_name == "C2C") {
    return FftKind::C2C;
  }
  throw std::invalid_argument(
      "SpectralEvolutionProblem: unsupported fft kind '" + fft_name +
      "' (expected 'r2c' or 'c2c')");
}

DeviceTransport parseTransport(const Parameters& params) {
  const std::string transport_name =
      params.getOr<std::string>("transport", "staged");
  if (transport_name == "staged" || transport_name == "Staged") {
    return DeviceTransport::Staged;
  }
  if (transport_name == "aware" || transport_name == "Aware") {
    return DeviceTransport::Aware;
  }
  throw std::invalid_argument(
      "SpectralEvolutionProblem: unsupported transport '" + transport_name +
      "' (expected 'staged' or 'aware')");
}

void validateSchemeName(const std::string& scheme) {
  if (scheme != "StabilizedSemiImplicit" &&
      scheme != "AdamsBashforthMoulton" &&
      scheme != "ImexBdf2") {
    throw std::invalid_argument(
        "SpectralEvolutionProblem: unknown time integrator scheme '" + scheme +
        "' (expected 'StabilizedSemiImplicit', 'AdamsBashforthMoulton', or 'ImexBdf2')");
  }
}

void validateUniqueFieldNames(const std::vector<std::string>& names,
                                 int expected_count) {
  if (static_cast<int>(names.size()) != expected_count) {
    throw std::invalid_argument(
        "SpectralEvolutionProblem::setModel: expected " +
        std::to_string(expected_count) + " field name(s), got " +
        std::to_string(names.size()));
  }
  std::unordered_set<std::string> seen;
  for (const auto& name : names) {
    if (name.empty()) {
      throw std::invalid_argument(
          "SpectralEvolutionProblem::setModel: field name must not be empty");
    }
    if (!seen.insert(name).second) {
      throw std::invalid_argument(
          "SpectralEvolutionProblem::setModel: duplicate field name '" + name +
          "'");
    }
  }
}

void verifyOptions(std::string local, void* opaque_comm) {
  const MPI_Comm comm = core::toMpiComm(opaque_comm);
  int size = static_cast<int>(local.size());
  MPI_Bcast(&size, 1, MPI_INT, 0, comm);
  std::string root = local;
  root.resize(size);
  MPI_Bcast(root.data(), size, MPI_CHAR, 0, comm);
  core::collectiveGuard(opaque_comm, "SpectralEvolutionProblem", [&] {
    if (local != root) {
      throw std::invalid_argument("ranks disagree on problem mapping or solver options");
    }
  });
}

}  // namespace

SpectralEvolutionProblem::SpectralEvolutionProblem(std::string name,
                                                   const SpectralGrid& grid,
                                                   ExecutionKind execution,
                                                   void* mpi_comm)
    : name_(std::move(name)),
      grid_(grid),
      execution_(execution),
      mpi_comm_(mpi_comm) {
  if (name_.empty()) {
    throw std::invalid_argument(
        "SpectralEvolutionProblem: name must not be empty");
  }
}

void SpectralEvolutionProblem::setModel(
    std::shared_ptr<Model> model,
    const std::vector<std::string>& field_names) {
  if (trial_) {
    throw std::logic_error("SpectralEvolutionProblem: cannot replace a model during a trial");
  }
  if (!model) {
    throw std::invalid_argument(
        "SpectralEvolutionProblem::setModel: model must not be null");
  }
  const int n_fields = model->nFields();
  if (n_fields <= 0) {
    throw std::invalid_argument(
        "SpectralEvolutionProblem::setModel: model must declare at least one field");
  }

  std::vector<std::string> resolved_names;
  if (field_names.empty()) {
    resolved_names.reserve(static_cast<std::size_t>(n_fields));
    for (int a = 0; a < n_fields; ++a) {
      resolved_names.push_back(model->fieldName(a));
    }
  } else {
    resolved_names = field_names;
  }
  validateUniqueFieldNames(resolved_names, n_fields);

  model_ = std::move(model);
  field_names_ = std::move(resolved_names);
  solver_.reset();
}

void SpectralEvolutionProblem::setTimeIntegrator(const std::string& scheme,
                                                   const Parameters& params) {
  if (trial_) {
    throw std::logic_error("SpectralEvolutionProblem: cannot replace a scheme during a trial");
  }
  validateSchemeName(scheme);
  (void)parseFftKind(params);
  (void)parseTransport(params);
  scheme_ = scheme;
  integrator_params_ = params;
  solver_.reset();
}

void SpectralEvolutionProblem::setTrialErrorTolerance(double rtol,
                                                      double atol) {
  if (!std::isfinite(rtol) || !(rtol > 0.0) ||
      !std::isfinite(atol) || !(atol > 0.0)) {
    throw std::invalid_argument(
        "SpectralEvolutionProblem::setTrialErrorTolerance: rtol and atol must "
        "be positive and finite");
  }
  error_gating_ = true;
  error_rtol_ = rtol;
  error_atol_ = atol;
}

void SpectralEvolutionProblem::clearTrialErrorTolerance() noexcept {
  error_gating_ = false;
}

void SpectralEvolutionProblem::setSolverParameters(const Parameters& params) {
  if (usesEquationSystem() && solver_) {
    throw std::logic_error("SpectralEvolutionProblem: configure solver options before initialization");
  }
  Problem::setSolverParameters(params);
}

std::string SpectralEvolutionProblem::name() const { return name_; }

std::vector<std::string> SpectralEvolutionProblem::reads() const {
  return field_names_;
}

std::vector<std::string> SpectralEvolutionProblem::writes() const {
  if (!usesEquationSystem()) {
    return field_names_;
  }
  std::vector<std::string> written;
  for (int a = 0; a < model_->nFields(); ++a) {
    if (!model_->fieldCapabilities(a).frozen) {
      written.push_back(field_names_[a]);
    }
  }
  return written;
}

bool SpectralEvolutionProblem::usesEquationSystem() const noexcept {
  return dynamic_cast<const SpectralModel*>(model_.get()) != nullptr;
}

const SpectralModel* SpectralEvolutionProblem::spectralModel() const noexcept {
  return dynamic_cast<const SpectralModel*>(model_.get());
}

void* SpectralEvolutionProblem::problemCommunicator() const {
  return mpi_comm_ ? mpi_comm_ : Runtime::mpiComm();
}

void SpectralEvolutionProblem::validateCouplingCommunicator(void* coupling_comm) const {
  int relation = MPI_UNEQUAL;
  MPI_Comm_compare(core::toMpiComm(solver_ ? solver_->mpiComm() : problemCommunicator()),
                   core::toMpiComm(coupling_comm), &relation);
  if (relation != MPI_IDENT && relation != MPI_CONGRUENT) {
    throw std::invalid_argument("SpectralEvolutionProblem: coupling communicator mismatch");
  }
}

Parameters SpectralEvolutionProblem::effectiveIntegratorParams() const {
  Parameters merged = integrator_params_;
  merged.merge(solver_params_);
  return merged;
}

void SpectralEvolutionProblem::ensureSolver(double initial_dt) {
  if (!model_) {
    throw std::logic_error(
        "SpectralEvolutionProblem: model must be set before initialize()/solve()");
  }
  if (solver_) {
    return;
  }
  void* comm = problemCommunicator();
  Parameters params;
  FftKind fft_kind = FftKind::R2C;
  DeviceTransport transport = DeviceTransport::Staged;
  auto configure = [&] {
    if (!(initial_dt > 0.0) || !std::isfinite(initial_dt)) {
      throw std::invalid_argument("SpectralEvolutionProblem: dt must be positive and finite");
    }
    params = effectiveIntegratorParams();
    fft_kind = parseFftKind(params);
    transport = parseTransport(params);
  };
  if (usesEquationSystem()) {
    std::string options;
    core::collectiveGuard(comm, name_.c_str(), [&] {
      configure();
      auto document = nlohmann::json::parse(Problem::identity());
      document["integrator"] = nlohmann::json::parse(params.toJsonString());
      document["scheme"] = scheme_;
      document["execution"] = static_cast<int>(execution_);
      options = document.dump();
      if (options.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("SpectralEvolutionProblem: oversized options");
      }
    });
    verifyOptions(std::move(options), comm);
  } else {
    configure();
  }
  model_->setMpiComm(comm);

  std::unique_ptr<StabilizedSemiImplicit> next;
  if (scheme_ == "StabilizedSemiImplicit") {
    next = std::make_unique<StabilizedSemiImplicit>(
        grid_, *model_, initial_dt, comm, fft_kind, execution_, transport);
  } else if (scheme_ == "ImexBdf2") {
    auto imex = std::make_unique<ImexBdf2>(
        grid_, *model_, initial_dt, comm, fft_kind, execution_, transport);
    if (params.contains("maxStepRatio")) {
      imex->setMaxStepRatio(params.get<double>("maxStepRatio"));
    }
    next = std::move(imex);
  } else {
    auto abm = std::make_unique<AdamsBashforthMoulton>(
        grid_, *model_, initial_dt, comm, fft_kind, execution_, transport);
    if (params.contains("order")) {
      const int order = params.get<int>("order");
      abm->setPredictorOrder(order);
      abm->setCorrectorOrder(order);
    }
    if (params.contains("predictorOrder")) {
      abm->setPredictorOrder(params.get<int>("predictorOrder"));
    }
    if (params.contains("correctorOrder")) {
      abm->setCorrectorOrder(params.get<int>("correctorOrder"));
    }
    if (params.contains("correctors")) {
      abm->setCorrectorSteps(params.get<int>("correctors"));
    } else if (params.contains("correctorSteps")) {
      abm->setCorrectorSteps(params.get<int>("correctorSteps"));
    }
    next = std::move(abm);
  }

  if (params.contains("substeps")) {
    next->setSubsteps(params.get<int>("substeps"));
  }
  const bool has_bool_dealias = params.contains("dealiasing");
  const bool has_policy_dealias = params.contains("dealiasingPolicy");
  if (has_bool_dealias && has_policy_dealias) {
    const bool flag = params.get<bool>("dealiasing");
    const auto policy = StabilizedSemiImplicit::parseDealiasingPolicy(
        params.get<std::string>("dealiasingPolicy"));
    if (flag != (policy != DealiasingPolicy::None)) {
      throw std::invalid_argument(
          "SpectralEvolutionProblem: conflicting 'dealiasing' and 'dealiasingPolicy'");
    }
    next->setDealiasingPolicy(policy);
  } else if (has_policy_dealias) {
    next->setDealiasingPolicy(StabilizedSemiImplicit::parseDealiasingPolicy(
        params.get<std::string>("dealiasingPolicy")));
  } else if (has_bool_dealias) {
    next->setDealiasing(params.get<bool>("dealiasing"));
  }
  solver_ = std::move(next);
  ++solver_construction_count_;
}

void SpectralEvolutionProblem::validateStateFields(
    const FieldState& state) const {
  const auto solver_shape = solver_->localShape();
  if (usesEquationSystem()) {
    const auto& g = state.geometry();
    const auto& s = solver_->grid();
    if (g.cell_centered || g.x_origin != 0.0 || g.y_origin != 0.0 || g.z_origin != 0.0 ||
        g.nx != s.Nx || g.ny != s.Ny || g.nz != s.Nz ||
        g.lx != s.Lx || g.ly != s.Ly || g.lz != s.Lz ||
        g.ox0 != s.ox0 || g.oy0 != s.oy0 || g.oz0 != s.oz0 ||
        state.localShape() != solver_shape || state.execution() != execution_) {
      throw std::invalid_argument("SpectralEvolutionProblem: FieldState geometry/layout mismatch");
    }
  }
  for (std::size_t a = 0; a < field_names_.size(); ++a) {
    const auto& field_name = field_names_[a];
    const Field<double>& field = state.current(field_name);
    if (field.shape3() != solver_shape) {
      throw std::invalid_argument(
          "SpectralEvolutionProblem: field '" + field_name +
          "' local shape disagrees with solver slab shape");
    }
    if (usesEquationSystem()) {
      detail::preflightStateField(field, state.residency());
      detail::preflightStateField(solver_->field(static_cast<int>(a)), state.residency());
    }
  }
}

void SpectralEvolutionProblem::beginTrial(const FieldState& state, double dt) {
  auto* comm = problemCommunicator();
  const bool assembled = usesEquationSystem();
  core::collectiveGuard(comm, name_.c_str(), [&] {
    if (trial_ || !(dt > 0.0) || !std::isfinite(dt)) {
      throw std::invalid_argument("SpectralEvolutionProblem: active trial or invalid trial dt");
    }
  });
  core::collectiveGuard(comm, name_.c_str(), [&] { ensureSolver(dt); });
  std::unique_ptr<Trial> next;
  try {
    core::collectiveGuard(comm, name_.c_str(), [&] {
      validateStateFields(state);
      next = std::make_unique<Trial>();
      next->time = solver_->time();
      next->dt = solver_->dt();
      next->substeps = solver_->substeps();
      next->pending_substeps = next->substeps;
      const auto [nx, ny, nz] = solver_->localShape();
      for (int a = 0; a < model_->nFields(); ++a) {
        const auto& field = solver_->field(a);
        next->solver_fields.emplace_back("accepted_solver", nx, ny, nz, field.residency());
        next->solver_fields.back().copyFrom(field);
        const bool is_evolved = !assembled || !model_->fieldCapabilities(a).frozen;
        if (is_evolved) {
          const auto& accepted = state.current(field_names_[a]);
          next->accepted_fields.emplace_back("accepted_state", nx, ny, nz, accepted.residency());
          next->accepted_fields.back().copyFrom(accepted);
        }
      }
      solver_->captureTrialHistory();
    });
  } catch (...) {
    solver_->discardTrialHistory();
    throw;
  }
  trial_ = std::move(next);
}

void SpectralEvolutionProblem::restoreSolverTrial() {
  solver_->setDt(trial_->dt);
  solver_->setTime(trial_->time);
  solver_->setSubsteps(trial_->pending_substeps);
  solver_->restoreTrialHistory();
}

void SpectralEvolutionProblem::setTrialSubsteps(int nsub) {
  void* comm = problemCommunicator();
  int root_nsub = nsub;
  MPI_Bcast(&root_nsub, 1, MPI_INT, 0, core::toMpiComm(comm));
  core::collectiveGuard(comm, "SpectralEvolutionProblem::setTrialSubsteps", [&] {
    if (!usesEquationSystem()) {
      throw std::logic_error(
          "SpectralEvolutionProblem: substeps require an assembled trial");
    }
    if (!trial_) {
      throw std::logic_error(
          "SpectralEvolutionProblem: substeps require an active assembled trial");
    }
    if (nsub != root_nsub) {
      throw std::invalid_argument(
          "SpectralEvolutionProblem: ranks disagree on trial substeps");
    }
    if (nsub < 1) {
      throw std::invalid_argument(
          "SpectralEvolutionProblem: trial substeps must be >= 1");
    }
  });
  // No rank mutates its solver or pending trial before uniform validation.
  solver_->setSubsteps(root_nsub);
  trial_->pending_substeps = root_nsub;
}

void SpectralEvolutionProblem::update(FieldState&) {
  if (trial_) {
    last_report_ = std::move(trial_->pending_report);
    solver_->discardTrialHistory();
    trial_.reset();
  }
}

void SpectralEvolutionProblem::revert(FieldState& state) {
  if (trial_) {
    const bool assembled = usesEquationSystem();
    trial_->pending_substeps = trial_->substeps;
    restoreSolverTrial();
    std::size_t evolved = 0;
    for (int a = 0; a < model_->nFields(); ++a) {
      solver_->field(a).copyFrom(trial_->solver_fields[a]);
      const bool is_evolved = !assembled || !model_->fieldCapabilities(a).frozen;
      if (is_evolved) {
        state.current(field_names_[a]).copyFrom(trial_->accepted_fields[evolved++]);
      }
    }
    solver_->discardTrialHistory();
    trial_.reset();
  }
}

void SpectralEvolutionProblem::initialize(FieldState& state) {
  if (usesEquationSystem()) {
    double dt = 1.0;
    core::collectiveGuard(problemCommunicator(), name_.c_str(), [&] {
      if (trial_) {
        throw std::logic_error("SpectralEvolutionProblem: cannot initialize during a trial");
      }
      dt = effectiveIntegratorParams().getDoubleOr("dt", 1.0);
    });
    core::collectiveGuard(problemCommunicator(), name_.c_str(), [&] { ensureSolver(dt); });
    core::collectiveGuard(problemCommunicator(), name_.c_str(), [&] {
      validateStateFields(state);
      for (int a = 0; a < model_->nFields(); ++a) {
        solver_->field(a).copyFrom(state.current(field_names_[a]));
      }
    });
    return;
  }
  if (!model_) {
    throw std::logic_error(
        "SpectralEvolutionProblem::initialize: model has not been set");
  }
  for (const auto& field_name : field_names_) {
    if (!state.hasField(field_name)) {
      throw std::out_of_range(
          "SpectralEvolutionProblem::initialize: missing field '" + field_name +
          "' in FieldState");
    }
  }
  const Parameters params = effectiveIntegratorParams();
  const double initial_dt = params.getDoubleOr("dt", 1.0);
  ensureSolver(initial_dt);
  validateStateFields(state);

  for (int a = 0; a < static_cast<int>(field_names_.size()); ++a) {
    solver_->field(a).copyFrom(state.current(field_names_[static_cast<std::size_t>(a)]));
  }
}

SolveReport SpectralEvolutionProblem::solve(FieldState& state, double t,
                                            double dt) {
  if (usesEquationSystem()) {
    auto* comm = problemCommunicator();
    core::collectiveGuard(comm, name_.c_str(), [&] {
      if (!std::isfinite(t) || !(dt > 0.0) || !std::isfinite(t + dt)) {
        throw std::invalid_argument("SpectralEvolutionProblem: invalid trial interval");
      }
    });
    const std::array<double, 2> interval{t, dt};
    auto root_interval = interval;
    MPI_Bcast(root_interval.data(), static_cast<int>(root_interval.size()), MPI_DOUBLE, 0,
              core::toMpiComm(comm));
    core::collectiveGuard(comm, name_.c_str(), [&] {
      if (interval != root_interval) {
        throw std::invalid_argument("SpectralEvolutionProblem: ranks disagree on trial interval");
      }
    });
    const bool standalone = !trial_;
    try {
      if (standalone) {
        beginTrial(state, dt);
      }
      core::collectiveGuard(comm, name_.c_str(), [&] {
        validateStateFields(state);
        restoreSolverTrial();
        std::size_t evolved = 0;
        for (int a = 0; a < model_->nFields(); ++a) {
          const auto& source = model_->fieldCapabilities(a).frozen
                                   ? state.current(field_names_[a])
                                   : trial_->accepted_fields[evolved++];
          solver_->field(a).copyFrom(source);
        }
        solver_->setTime(t);
        solver_->setDt(dt);
      });
      solver_->step();
      SolveReport report;
      report.converged = true;
      report.iterations = 1;
      report.residual = 0.0;
      report.tolerance = 0.0;
      report.failing_problem.clear();
      const auto* imex = dynamic_cast<const ImexBdf2*>(solver_.get());
      const bool finite_step = (imex == nullptr) || imex->lastUpdateFinite();
      if (finite_step && static_cast<const SpectralModel&>(*model_).hasEnergy()) {
        report.metrics.set("lyapunov", solver_->lyapunov());
      }
      if (imex != nullptr && imex->hasErrorEstimate() && error_gating_) {
        const double err = imex->normalizedError(error_rtol_, error_atol_);
        report.metrics.set("temporal_error_norm", err);
        report.residual = err;
        report.tolerance = 1.0;
        report.converged = finite_step && std::isfinite(err) && (err <= 1.0);
      }
      core::collectiveGuard(comm, name_.c_str(), [&] {
        report.metrics.set("time", solver_->time());
        report.metrics.set("dt", dt);
        for (int a = 0; a < model_->nFields(); ++a) {
          if (!model_->fieldCapabilities(a).frozen) {
            state.current(field_names_[a]).copyFrom(solver_->field(a));
          }
        }
        trial_->pending_report = report;
      });
      if (standalone) {
        update(state);
      }
      return report;
    } catch (...) {
      if (standalone) {
        revert(state);
      }
      throw;
    }
  }
  if (!std::isfinite(t)) {
    throw std::invalid_argument(
        "SpectralEvolutionProblem::solve: time t must be finite");
  }
  if (!(dt > 0.0) || !std::isfinite(dt)) {
    throw std::invalid_argument(
        "SpectralEvolutionProblem::solve: dt must be positive and finite");
  }
  ensureSolver(dt);
  validateStateFields(state);

  const int n_fields = static_cast<int>(field_names_.size());
  if (trial_) {
    restoreSolverTrial();
    for (int a = 0; a < n_fields; ++a) {
      solver_->field(a).copyFrom(trial_->accepted_fields[static_cast<std::size_t>(a)]);
    }
  } else {
    for (int a = 0; a < n_fields; ++a) {
      solver_->field(a).copyFrom(
          state.current(field_names_[static_cast<std::size_t>(a)]));
    }
  }

  solver_->setTime(t);
  if (solver_->dt() != dt) {
    solver_->setDt(dt);
  }
  solver_->step();

  for (int a = 0; a < n_fields; ++a) {
    state.current(field_names_[static_cast<std::size_t>(a)])
        .copyFrom(solver_->field(a));
  }

  const auto* imex = dynamic_cast<const ImexBdf2*>(solver_.get());
  const bool finite_step = (imex == nullptr) || imex->lastUpdateFinite();
  SolveReport report;
  report.converged = true;
  report.iterations = 1;
  report.residual = 0.0;
  report.tolerance = 0.0;
  report.failing_problem.clear();
  if (finite_step) {
    report.metrics.set("lyapunov", solver_->lyapunov());
  }
  if (imex != nullptr && imex->hasErrorEstimate() && error_gating_) {
    const double err = imex->normalizedError(error_rtol_, error_atol_);
    report.metrics.set("temporal_error_norm", err);
    report.residual = err;
    report.tolerance = 1.0;
    report.converged = finite_step && std::isfinite(err) && (err <= 1.0);
  }
  report.metrics.set("time", solver_->time());
  report.metrics.set("dt", dt);
  if (trial_) {
    trial_->pending_report = report;
  } else {
    last_report_ = report;
  }
  return report;
}

std::string SpectralEvolutionProblem::identity() const {
  if (!usesEquationSystem()) {
    return Problem::identity();
  }
  auto result = nlohmann::json::parse(Problem::identity());
  result.erase("solver_parameters");
  result["equationProblemVersion"] = 1;
  result["slots"] = field_names_;
  result["physics"] = nlohmann::json::parse(model_->physicsDefinition());
  result["scheme"] = scheme_;
  auto params = nlohmann::json::parse(effectiveIntegratorParams().toJsonString());
  // The actual accepted dt is clock data, not a restart permission.
  params.erase("dt");
  result["integrator"] = std::move(params);
  return result.dump();
}

void SpectralEvolutionProblem::validateStateCheckpoint() const {
  if (!usesEquationSystem() || trial_) {
    throw std::logic_error(
        "SpectralEvolutionProblem: state restart requires an accepted assembled problem; "
        "legacy models must use direct Solver::saveCheckpoint/loadCheckpoint");
  }
  if (scheme_ != "StabilizedSemiImplicit" &&
      scheme_ != "AdamsBashforthMoulton" &&
      scheme_ != "ImexBdf2") {
    throw std::logic_error(
        "SpectralEvolutionProblem: unsupported scheme '" + scheme_ +
        "' for state restart");
  }
}

std::string SpectralEvolutionProblem::checkpointIdentity() const {
  auto result = nlohmann::json::parse(identity());
  result["fft"] = solver_->fftKind() == FftKind::R2C ? "r2c" : "c2c";
  result["substeps"] = solver_->substeps();
  result["dealiasing"] = solver_->dealiasing();
  if (solver_->dealiasingPolicy() == DealiasingPolicy::HalfBand ||
      solver_->dealiasingPolicy() == DealiasingPolicy::Padded) {
    result["dealiasingPolicy"] =
        StabilizedSemiImplicit::dealiasingPolicyName(solver_->dealiasingPolicy());
  }
  if (const auto* abm =
          dynamic_cast<const AdamsBashforthMoulton*>(solver_.get())) {
    result["equationProblemVersion"] = 2;
    result["predictorOrder"] = abm->predictorOrder();
    result["correctorOrder"] = abm->correctorOrder();
    result["correctorSteps"] = abm->correctorSteps();
    if (result.contains("integrator") && result["integrator"].is_object()) {
      for (const char* alias : {"order", "predictorOrder", "correctorOrder",
                                "correctors", "correctorSteps"}) {
        result["integrator"].erase(alias);
      }
    }
  } else if (const auto* imex =
                 dynamic_cast<const ImexBdf2*>(solver_.get())) {
    result["equationProblemVersion"] = 2;
    result["maxStepRatio"] = imex->maxStepRatio();
  }
  return result.dump();
}

void SpectralEvolutionProblem::saveStateCheckpoint(const std::string& path,
                                                   const FieldState& state) const {
  auto* comm = problemCommunicator();
  std::unique_ptr<FieldState> staged;
  Parameters metadata;
  bool is_multistep = false;
  core::collectiveGuard(comm, name_.c_str(), [&] {
    validateStateCheckpoint();
    if (!solver_) {
      throw std::logic_error("SpectralEvolutionProblem: initialize before saving state");
    }
    validateStateFields(state);
    const auto& g = state.geometry();
    staged = std::make_unique<FieldState>(grid_, execution_, g.local_nx, g.local_ny,
                                          g.local_nz, g.ox0, g.oy0, g.oz0);
    for (const auto& field : writes()) {
      staged->addField(field, state.hasHistory(field));
      staged->current(field).copyFrom(state.current(field));
      if (state.hasHistory(field)) {
        staged->previous(field).copyFrom(state.previous(field));
      }
    }
    is_multistep =
        (dynamic_cast<const AdamsBashforthMoulton*>(solver_.get()) != nullptr) ||
        (dynamic_cast<const ImexBdf2*>(solver_.get()) != nullptr);
    metadata.set("equationProblemIdentity", checkpointIdentity());
  });
  const CheckpointHistoryPayload abm_history = solver_->stageCheckpointHistory();
  if (is_multistep) {
    metadata.set("abmHistLen", abm_history.hist_len);
  }
  detail::saveFieldStateH5WithHistory(
      path, *staged, solver_->time(), solver_->dt(), metadata,
      abm_history.hist_len > 0 ? &abm_history : nullptr,
      abm_history.hist_len > 0 ? model_->nFields() : 0, comm);
}

void SpectralEvolutionProblem::loadStateCheckpoint(const std::string& path, FieldState& state) {
  auto* comm = problemCommunicator();
  core::collectiveGuard(comm, name_.c_str(), [&] { validateStateCheckpoint(); });
  const bool had_solver = static_cast<bool>(solver_);
  const bool is_abm = (scheme_ == "AdamsBashforthMoulton");
  const bool is_imex_bdf2 = (scheme_ == "ImexBdf2");
  const bool is_multistep = is_abm || is_imex_bdf2;
  try {
    core::collectiveGuard(comm, name_.c_str(), [&] { ensureSolver(1.0); });
    std::unique_ptr<FieldState> staged;
    const auto fields = writes();
    core::collectiveGuard(comm, name_.c_str(), [&] {
      validateStateFields(state);
      const auto& g = state.geometry();
      staged = std::make_unique<FieldState>(grid_, execution_, g.local_nx, g.local_ny,
                                            g.local_nz, g.ox0, g.oy0, g.oz0);
      for (const auto& field : fields) {
        if (state.hasHistory(field)) {
          const auto& previous = state.previous(field);
          if (previous.shape3() != state.localShape()) {
            throw std::invalid_argument("SpectralEvolutionProblem: invalid previous field shape");
          }
          detail::preflightStateField(previous, state.residency());
        }
        staged->addField(field, state.hasHistory(field));
      }
    });
    CheckpointHistoryPayload abm_history;
    const auto info = detail::loadFieldStateH5WithHistory(
        path, *staged, is_multistep ? &abm_history : nullptr, comm);
    SolveReport restored;
    core::collectiveGuard(comm, name_.c_str(), [&] {
      if (info.metrics.getOr<std::string>("equationProblemIdentity", "") != checkpointIdentity()) {
        throw std::invalid_argument("SpectralEvolutionProblem: checkpoint identity mismatch");
      }
      if (!std::isfinite(info.time) || !(info.dt > 0.0) || !std::isfinite(info.dt)) {
        throw std::invalid_argument("SpectralEvolutionProblem: invalid checkpoint clock");
      }
      if (is_abm) {
        if (info.format_version < 2) {
          throw std::invalid_argument(
              "SpectralEvolutionProblem: exact ABM state restart requires format version 2");
        }
        const int recorded_len = info.metrics.getOr<int>("abmHistLen", -1);
        if (info.abm_hist_len != recorded_len) {
          throw std::invalid_argument(
              "SpectralEvolutionProblem: ABM history metadata missing or stripped");
        }
        if (info.abm_hist_len > 0) {
          if (info.abm_hist_fields != model_->nFields()) {
            throw std::invalid_argument(
                "SpectralEvolutionProblem: ABM history field count mismatch");
          }
          const double expected_h = info.dt / solver_->substeps();
          if (!std::isfinite(info.abm_last_h) || !(info.abm_last_h > 0.0) ||
              std::abs(info.abm_last_h - expected_h) >
                  1e-12 * std::max(1.0, info.abm_last_h)) {
            throw std::invalid_argument(
                "SpectralEvolutionProblem: ABM history substep spacing mismatch");
          }
        }
      } else if (is_imex_bdf2) {
        if (info.format_version < 2) {
          throw std::invalid_argument(
              "SpectralEvolutionProblem: exact IMEX-BDF2 state restart requires format version 2");
        }
        const int recorded_len = info.metrics.getOr<int>("abmHistLen", -1);
        if (info.abm_hist_len != recorded_len) {
          throw std::invalid_argument(
              "SpectralEvolutionProblem: IMEX-BDF2 history metadata missing or stripped");
        }
        if (info.abm_hist_len > 0) {
          if (info.abm_hist_len != 2 || info.abm_hist_fields != model_->nFields()) {
            throw std::invalid_argument(
                "SpectralEvolutionProblem: IMEX-BDF2 history metadata mismatch");
          }
          if (!std::isfinite(info.abm_last_h) || !(info.abm_last_h > 0.0)) {
            throw std::invalid_argument(
                "SpectralEvolutionProblem: IMEX-BDF2 history previous dt invalid");
          }
        }
      } else if (info.abm_hist_len != 0) {
        throw std::invalid_argument(
            "SpectralEvolutionProblem: unexpected ABM history in SSI checkpoint");
      }
      restored.converged = true;
      restored.metrics.set("time", info.time);
      restored.metrics.set("dt", info.dt);
      for (const auto& field : fields) {
        if (!detail::FieldOps::finite(staged->current(field)) ||
            (staged->hasHistory(field) && !detail::FieldOps::finite(staged->previous(field)))) {
          throw std::invalid_argument("SpectralEvolutionProblem: non-finite checkpoint field " +
                                      field);
        }
      }
    });
    if (is_multistep) {
      solver_->stageCheckpointHistoryRestore(abm_history);
    }
    for (const auto& field : fields) {
      state.current(field).copyFrom(staged->current(field));
      if (state.hasHistory(field)) {
        state.previous(field).copyFrom(staged->previous(field));
      }
    }
    for (int a = 0; a < model_->nFields(); ++a) {
      solver_->field(a).copyFrom(state.current(field_names_[a]));
    }
    if (is_multistep) {
      solver_->commitStagedCheckpointHistory();
    }
    solver_->setDt(info.dt);
    solver_->setTime(info.time);
    last_report_ = std::move(restored);
  } catch (...) {
    if (solver_) {
      solver_->discardStagedCheckpointHistory();
    }
    if (!had_solver) {
      solver_.reset();
    }
    throw;
  }
}

double SpectralEvolutionProblem::lyapunov() const {
  if (!solver_) {
    throw std::logic_error(
        "SpectralEvolutionProblem::lyapunov: solver has not been initialized");
  }
  return solver_->lyapunov();
}

ExecutionKind SpectralEvolutionProblem::execution() const noexcept {
  return execution_;
}

void* SpectralEvolutionProblem::mpiComm() const noexcept {
  return solver_ ? solver_->mpiComm() : problemCommunicator();
}

std::size_t SpectralEvolutionProblem::solverConstructionCount() const noexcept {
  return solver_construction_count_;
}

DeviceTransport SpectralEvolutionProblem::transport() const {
  return solver_ ? solver_->cudaTransport()
                 : parseTransport(effectiveIntegratorParams());
}

const StabilizedSemiImplicit& SpectralEvolutionProblem::solver() const {
  if (!solver_) {
    throw std::logic_error(
        "SpectralEvolutionProblem::solver: solver has not been initialized");
  }
  return *solver_;
}

double SpectralEvolutionProblem::acceptedTime() const {
  if (!solver_) {
    throw std::logic_error(
        "SpectralEvolutionProblem::acceptedTime: solver has not been initialized");
  }
  return trial_ ? trial_->time : solver_->time();
}

double SpectralEvolutionProblem::trialTime() const {
  return solver().time();
}

}  // namespace alouette
