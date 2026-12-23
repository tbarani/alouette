// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file FieldState.cxx
 * \brief Implementation of the named two-state field storage manager.
 * \author Tommaso Barani
 */
#include "alouette/core/FieldState.h"

#include "FieldOps.h"
#include "alouette/core/Collective.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace alouette {
namespace {

FieldResidency residency_for(ExecutionKind execution) {
  switch (execution) {
    case ExecutionKind::Host:
      return FieldResidency::Host;
    case ExecutionKind::Cuda:
      if (!cuda_execution_compiled()) {
        throw std::invalid_argument(
            "FieldState: device execution requires ALOUETTE_WITH_GPU=ON");
      }
      return FieldResidency::Cuda;
  }
  throw std::invalid_argument("FieldState: unknown ExecutionKind");
}

}  // namespace

FieldState::FieldState(const SpectralGrid& grid, ExecutionKind execution,
                       int local_nx, int local_ny, int local_nz, int ox0,
                       int oy0, int oz0)
    : execution_(execution),
      residency_(residency_for(execution)),
      geometry_(CoefficientGrid::from_spectral(
          grid, local_nx == -1 ? grid.Nx : local_nx,
          local_ny == -1 ? grid.Ny : local_ny,
          local_nz == -1 ? grid.Nz : local_nz, ox0 == -1 ? grid.ox0 : ox0,
          oy0 == -1 ? grid.oy0 : oy0, oz0 == -1 ? grid.oz0 : oz0)) {}

FieldState::FieldState(const core::BoundaryGrid& grid, ExecutionKind execution)
    : execution_(execution),
      residency_(residency_for(execution)),
      geometry_(CoefficientGrid::from_boundary(grid)) {}

void FieldState::add_field(const std::string& name, bool with_history) {
  if (name.empty()) {
    throw std::invalid_argument(
        "FieldState::add_field: field name must not be empty");
  }
  if (index_.count(name) != 0) {
    throw std::invalid_argument("FieldState::add_field: duplicate field '" +
                                name + "'");
  }
  Entry entry;
  entry.name = name;
  entry.current = std::make_unique<Field<double>>(
      name, geometry_.local_nx, geometry_.local_ny, geometry_.local_nz,
      residency_);
  if (with_history) {
    entry.previous = std::make_unique<Field<double>>(
        name + "_prev", geometry_.local_nx, geometry_.local_ny,
        geometry_.local_nz, residency_);
  }
  const std::size_t slot = entries_.size();
  entries_.push_back(std::move(entry));
  index_.emplace(name, slot);
}

bool FieldState::has_field(const std::string& name) const noexcept {
  return index_.find(name) != index_.end();
}

bool FieldState::has_history(const std::string& name) const noexcept {
  const auto it = index_.find(name);
  if (it == index_.end()) {
    return false;
  }
  return entries_[it->second].previous != nullptr;
}

std::vector<std::string> FieldState::field_names() const {
  std::vector<std::string> names;
  names.reserve(entries_.size());
  for (const auto& entry : entries_) {
    names.push_back(entry.name);
  }
  return names;
}

const FieldState::Entry& FieldState::find_entry(const std::string& name) const {
  const auto it = index_.find(name);
  if (it == index_.end()) {
    throw std::out_of_range("FieldState: unknown field '" + name + "'");
  }
  return entries_[it->second];
}

FieldState::Entry& FieldState::find_entry(const std::string& name) {
  const auto it = index_.find(name);
  if (it == index_.end()) {
    throw std::out_of_range("FieldState: unknown field '" + name + "'");
  }
  return entries_[it->second];
}

Field<double>& FieldState::current(const std::string& name) {
  return *find_entry(name).current;
}

const Field<double>& FieldState::current(const std::string& name) const {
  return *find_entry(name).current;
}

Field<double>& FieldState::previous(const std::string& name) {
  Entry& entry = find_entry(name);
  if (!entry.previous) {
    throw std::logic_error("FieldState::previous: field '" + name +
                           "' has no history");
  }
  return *entry.previous;
}

const Field<double>& FieldState::previous(const std::string& name) const {
  const Entry& entry = find_entry(name);
  if (!entry.previous) {
    throw std::logic_error("FieldState::previous: field '" + name +
                           "' has no history");
  }
  return *entry.previous;
}

void FieldState::project(const std::string& name, const Coefficient& coeff,
                         double t) {
  coeff.evaluate(geometry_, t, current(name));
}

void FieldState::initialize_field(const std::string& name,
                                  const Coefficient& coeff, double t) {
  Entry& entry = find_entry(name);
  coeff.evaluate(geometry_, t, *entry.current);
  if (entry.previous) {
    entry.previous->copy_from(*entry.current);
  }
}

void FieldState::update() {
  for (auto& entry : entries_) {
    if (entry.previous) {
      entry.previous->copy_from(*entry.current);
    }
  }
}

void FieldState::revert() {
  for (auto& entry : entries_) {
    if (entry.previous) {
      entry.current->copy_from(*entry.previous);
    }
  }
}

void FieldState::check_finite(void* mpi_comm) const {
  if (mpi_comm == nullptr) {
    throw std::invalid_argument(
        "FieldState::check_finite: mpi_comm must not be null");
  }
  bool local_ok = true;
  std::string local_message;
  for (const auto& entry : entries_) {
    if (!detail::FieldOps::finite(*entry.current)) {
      local_ok = false;
      local_message = "non-finite value in field '" + entry.name + "'";
      break;
    }
  }
  const std::string failure =
      core::collective_failure(local_ok, local_message, mpi_comm);
  if (!failure.empty()) {
    throw std::runtime_error("FieldState::check_finite: " + failure);
  }
}

std::vector<std::reference_wrapper<const Field<double>>>
FieldState::const_views(const std::vector<std::string>& names) const {
  std::vector<std::reference_wrapper<const Field<double>>> views;
  views.reserve(names.size());
  for (const auto& name : names) {
    views.emplace_back(current(name));
  }
  return views;
}

std::vector<std::reference_wrapper<Field<double>>> FieldState::mutable_views(
    const std::vector<std::string>& names) {
  std::vector<std::reference_wrapper<Field<double>>> views;
  views.reserve(names.size());
  for (const auto& name : names) {
    views.emplace_back(current(name));
  }
  return views;
}

}  // namespace alouette
