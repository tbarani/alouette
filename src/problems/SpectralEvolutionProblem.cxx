// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file SpectralEvolutionProblem.cxx
 * \brief Implementation of the periodic spectral evolution `Problem`.
 * \author Tommaso Barani
 */
#include "alouette/problems/SpectralEvolutionProblem.h"

#include "alouette/core/Runtime.h"
#include "alouette/time/AdamsBashforthMoulton.h"

#include <cmath>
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
      scheme != "AdamsBashforthMoulton") {
    throw std::invalid_argument(
        "SpectralEvolutionProblem: unknown time integrator scheme '" + scheme +
        "' (expected 'StabilizedSemiImplicit' or 'AdamsBashforthMoulton')");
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
  validateSchemeName(scheme);
  (void)parseFftKind(params);
  (void)parseTransport(params);
  scheme_ = scheme;
  integrator_params_ = params;
  solver_.reset();
}

std::string SpectralEvolutionProblem::name() const { return name_; }

std::vector<std::string> SpectralEvolutionProblem::reads() const {
  return field_names_;
}

std::vector<std::string> SpectralEvolutionProblem::writes() const {
  return field_names_;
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
  if (!(initial_dt > 0.0) || !std::isfinite(initial_dt)) {
    throw std::invalid_argument(
        "SpectralEvolutionProblem: dt must be positive and finite");
  }

  const Parameters params = effectiveIntegratorParams();
  const FftKind fft_kind = parseFftKind(params);
  const DeviceTransport transport = parseTransport(params);
  void* comm = (mpi_comm_ != nullptr) ? mpi_comm_ : Runtime::mpiComm();
  model_->setMpiComm(comm);

  if (scheme_ == "StabilizedSemiImplicit") {
    solver_ = std::make_unique<StabilizedSemiImplicit>(
        grid_, *model_, initial_dt, comm, fft_kind, execution_, transport);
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
    solver_ = std::move(abm);
  }

  if (params.contains("substeps")) {
    solver_->setSubsteps(params.get<int>("substeps"));
  }
  if (params.contains("dealiasing")) {
    solver_->setDealiasing(params.get<bool>("dealiasing"));
  }
}

void SpectralEvolutionProblem::validateStateFields(
    const FieldState& state) const {
  const auto solver_shape = solver_->localShape();
  for (const auto& field_name : field_names_) {
    const Field<double>& field = state.current(field_name);
    if (field.shape3() != solver_shape) {
      throw std::invalid_argument(
          "SpectralEvolutionProblem: field '" + field_name +
          "' local shape disagrees with solver slab shape");
    }
  }
}

void SpectralEvolutionProblem::initialize(FieldState& state) {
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
  for (int a = 0; a < n_fields; ++a) {
    solver_->field(a).copyFrom(
        state.current(field_names_[static_cast<std::size_t>(a)]));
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

  const double energy = solver_->lyapunov();
  SolveReport report;
  report.converged = true;
  report.iterations = 1;
  report.residual = 0.0;
  report.metrics.set("lyapunov", energy);
  report.metrics.set("time", solver_->time());
  report.metrics.set("dt", dt);
  last_report_ = report;
  return report;
}

double SpectralEvolutionProblem::lyapunov() const {
  if (!solver_) {
    throw std::logic_error(
        "SpectralEvolutionProblem::lyapunov: solver has not been initialized");
  }
  return solver_->lyapunov();
}

const StabilizedSemiImplicit& SpectralEvolutionProblem::solver() const {
  if (!solver_) {
    throw std::logic_error(
        "SpectralEvolutionProblem::solver: solver has not been initialized");
  }
  return *solver_;
}

}  // namespace alouette
