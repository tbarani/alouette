// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Problem.cxx
 * \brief Default implementations for the abstract `Problem` interface.
 * \author Tommaso Barani
 */
#include "alouette/problems/Problem.h"

#include <nlohmann/json.hpp>

#include <stdexcept>
#include <utility>

namespace alouette {

void Problem::initialize(FieldState& /*state*/) {}

void Problem::set_solver_parameters(const Parameters& params) {
  solver_params_.merge(params);
}

void Problem::update(FieldState& /*state*/) {}

void Problem::revert(FieldState& /*state*/) {}

void Problem::add_post_processing(std::unique_ptr<PostProcessing> pp) {
  if (!pp) {
    throw std::invalid_argument(
        "Problem::add_post_processing: post-processing must not be null");
  }
  post_processings_.push_back(std::move(pp));
}

void Problem::execute_post_processings(const FieldState& state, double t,
                                       double dt) {
  for (auto& pp : post_processings_) {
    pp->execute(state, t, dt, last_report_.metrics);
  }
}

const SolveReport& Problem::last_report() const noexcept {
  return last_report_;
}

std::string Problem::identity() const {
  nlohmann::json doc;
  doc["name"] = name();
  doc["reads"] = reads();
  doc["solver_parameters"] =
      nlohmann::json::parse(solver_params_.to_json_string());
  doc["writes"] = writes();
  return doc.dump();
}

}  // namespace alouette
