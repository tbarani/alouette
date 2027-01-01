// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file Problem.cxx
 * \brief Default implementations for the abstract `Problem` interface.
 * \author Tommaso Barani
 */
#include "alouette/problems/Problem.h"
#include "../core/MpiComm.h"

#include <nlohmann/json.hpp>

#include <stdexcept>
#include <utility>

namespace alouette {

int ExecutionContext::size() const {
  int count = 0;
  MPI_Comm_size(core::toMpiComm(mpi_comm_), &count);
  return count;
}

void Problem::initialize(FieldState& /*state*/) {}

void Problem::setSolverParameters(const Parameters& params) {
  solver_params_.merge(params);
}

void Problem::beginTrial(const FieldState& /*state*/, double /*dt*/) {
  accepted_report_ = last_report_;
  has_accepted_report_ = true;
}

void Problem::update(FieldState& /*state*/) {
  has_accepted_report_ = false;
}

void Problem::revert(FieldState& /*state*/) {
  if (has_accepted_report_) {
    last_report_ = accepted_report_;
    has_accepted_report_ = false;
  }
}

void Problem::addPostProcessing(std::unique_ptr<PostProcessing> pp) {
  if (!pp) {
    throw std::invalid_argument(
        "Problem::addPostProcessing: post-processing must not be null");
  }
  post_processings_.push_back(std::move(pp));
}

void Problem::executePostProcessings(const FieldState& state, double t,
                                       double dt) {
  for (auto& pp : post_processings_) {
    pp->execute(state, t, dt, last_report_.metrics);
  }
}

const SolveReport& Problem::lastReport() const noexcept {
  return last_report_;
}

std::string Problem::identity() const {
  nlohmann::json doc;
  doc["name"] = name();
  doc["reads"] = reads();
  doc["solver_parameters"] =
      nlohmann::json::parse(solver_params_.toJsonString());
  doc["writes"] = writes();
  return doc.dump();
}

}  // namespace alouette
