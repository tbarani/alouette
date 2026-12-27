// SPDX-License-Identifier: BSD-3-Clause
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

FieldResidency residencyFor(ExecutionKind execution) {
  switch (execution) {
    case ExecutionKind::Host:
      return FieldResidency::Host;
    case ExecutionKind::Cuda:
      if (!cudaExecutionCompiled()) {
        throw std::invalid_argument(
            "FieldState: device execution requires ALOUETTE_WITH_GPU=ON");
      }
      return FieldResidency::Cuda;
  }
  throw std::invalid_argument("FieldState: unknown ExecutionKind");
}

void checkBindingGeometry(const FieldBinding& binding,
                          const CoefficientGrid& geometry,
                          FieldResidency residency) {
  const std::array<int, 3> expected_shape{geometry.local_nx, geometry.local_ny,
                                          geometry.local_nz};
  const std::array<int, 3> expected_offsets{geometry.ox0, geometry.oy0,
                                            geometry.oz0};
  if (binding.extents != expected_shape || binding.offsets != expected_offsets) {
    throw std::invalid_argument(
        "FieldState::bindField: binding extents or offsets do not match geometry");
  }
  if (binding.scalar_type != FieldScalarType::Float64) {
    throw std::invalid_argument(
        "FieldState::bindField: FieldState bindings must contain double values");
  }
  if (binding.residency != residency) {
    throw std::invalid_argument(
        "FieldState::bindField: binding residency does not match state residency");
  }
}

}  // namespace

FieldState::FieldState(const SpectralGrid& grid, ExecutionKind execution,
                       int local_nx, int local_ny, int local_nz, int ox0,
                       int oy0, int oz0)
    : execution_(execution),
      residency_(residencyFor(execution)),
      geometry_(CoefficientGrid::fromSpectral(
          grid, local_nx == -1 ? grid.Nx : local_nx,
          local_ny == -1 ? grid.Ny : local_ny,
          local_nz == -1 ? grid.Nz : local_nz, ox0 == -1 ? grid.ox0 : ox0,
          oy0 == -1 ? grid.oy0 : oy0, oz0 == -1 ? grid.oz0 : oz0)) {}

FieldState::FieldState(const core::BoundaryGrid& grid, ExecutionKind execution)
    : execution_(execution),
      residency_(residencyFor(execution)),
      geometry_(CoefficientGrid::fromBoundary(grid)) {}

void FieldState::addField(const std::string& name, bool with_history) {
  if (name.empty()) {
    throw std::invalid_argument(
        "FieldState::addField: field name must not be empty");
  }
  if (index_.count(name) != 0) {
    throw std::invalid_argument("FieldState::addField: duplicate field '" +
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

void FieldState::bindField(const FieldBinding& binding) {
  if (binding.name.empty()) {
    throw std::invalid_argument(
        "FieldState::bindField: field name must not be empty");
  }
  checkBindingGeometry(binding, geometry_, residency_);
  const auto it = index_.find(binding.name);
  if (it == index_.end()) {
    Entry entry;
    entry.name = binding.name;
    entry.current = std::make_unique<Field<double>>(binding);
    entry.binding = binding;
    entry.borrowed = true;
    const std::size_t slot = entries_.size();
    entries_.push_back(std::move(entry));
    index_.emplace(binding.name, slot);
    return;
  }
  Entry& entry = entries_[it->second];
  if (entry.previous) {
    throw std::logic_error(
        "FieldState::bindField: cannot rebind a field with history");
  }
  entry.current->rebind(binding);
  entry.binding = binding;
  entry.borrowed = true;
}

void FieldState::rebindField(const FieldBinding& binding) {
  if (index_.find(binding.name) == index_.end()) {
    throw std::out_of_range("FieldState::rebindField: unknown field '" +
                            binding.name + "'");
  }
  bindField(binding);
}

bool FieldState::isBorrowed(const std::string& name) const noexcept {
  const auto it = index_.find(name);
  return it != index_.end() && entries_[it->second].borrowed;
}

const FieldBinding& FieldState::binding(const std::string& name) const {
  const Entry& entry = findEntry(name);
  if (!entry.borrowed) {
    throw std::logic_error("FieldState::binding: field '" + name +
                           "' is not borrowed");
  }
  return entry.binding;
}

bool FieldState::hasField(const std::string& name) const noexcept {
  return index_.find(name) != index_.end();
}

bool FieldState::hasHistory(const std::string& name) const noexcept {
  const auto it = index_.find(name);
  if (it == index_.end()) {
    return false;
  }
  return entries_[it->second].previous != nullptr;
}

std::vector<std::string> FieldState::fieldNames() const {
  std::vector<std::string> names;
  names.reserve(entries_.size());
  for (const auto& entry : entries_) {
    names.push_back(entry.name);
  }
  return names;
}

const FieldState::Entry& FieldState::findEntry(const std::string& name) const {
  const auto it = index_.find(name);
  if (it == index_.end()) {
    throw std::out_of_range("FieldState: unknown field '" + name + "'");
  }
  return entries_[it->second];
}

FieldState::Entry& FieldState::findEntry(const std::string& name) {
  const auto it = index_.find(name);
  if (it == index_.end()) {
    throw std::out_of_range("FieldState: unknown field '" + name + "'");
  }
  return entries_[it->second];
}

Field<double>& FieldState::current(const std::string& name) {
  return *findEntry(name).current;
}

const Field<double>& FieldState::current(const std::string& name) const {
  return *findEntry(name).current;
}

Field<double>& FieldState::previous(const std::string& name) {
  Entry& entry = findEntry(name);
  if (!entry.previous) {
    throw std::logic_error("FieldState::previous: field '" + name +
                           "' has no history");
  }
  return *entry.previous;
}

const Field<double>& FieldState::previous(const std::string& name) const {
  const Entry& entry = findEntry(name);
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

void FieldState::initializeField(const std::string& name,
                                  const Coefficient& coeff, double t) {
  Entry& entry = findEntry(name);
  coeff.evaluate(geometry_, t, *entry.current);
  if (entry.previous) {
    entry.previous->copyFrom(*entry.current);
  }
}

void FieldState::update() {
  for (auto& entry : entries_) {
    if (entry.previous) {
      entry.previous->copyFrom(*entry.current);
    }
  }
}

void FieldState::revert() {
  for (auto& entry : entries_) {
    if (entry.previous) {
      entry.current->copyFrom(*entry.previous);
    }
  }
}

void FieldState::checkFinite(void* mpi_comm) const {
  if (mpi_comm == nullptr) {
    throw std::invalid_argument(
        "FieldState::checkFinite: mpi_comm must not be null");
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
      core::collectiveFailure(local_ok, local_message, mpi_comm);
  if (!failure.empty()) {
    throw std::runtime_error("FieldState::checkFinite: " + failure);
  }
}

std::vector<std::reference_wrapper<const Field<double>>>
FieldState::constViews(const std::vector<std::string>& names) const {
  std::vector<std::reference_wrapper<const Field<double>>> views;
  views.reserve(names.size());
  for (const auto& name : names) {
    views.emplace_back(current(name));
  }
  return views;
}

std::vector<std::reference_wrapper<Field<double>>> FieldState::mutableViews(
    const std::vector<std::string>& names) {
  std::vector<std::reference_wrapper<Field<double>>> views;
  views.reserve(names.size());
  for (const auto& name : names) {
    views.emplace_back(current(name));
  }
  return views;
}

}  // namespace alouette
