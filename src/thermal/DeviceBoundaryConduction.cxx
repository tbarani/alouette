// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceBoundaryConduction.cxx
 * \brief CUDA PCG with volume-weighted true-residual acceptance.
 * \author Tommaso Barani
 */
#include "DeviceBoundaryConduction.h"
#include "alouette/core/Collective.h"
#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"
#include "../core/FieldOps.h"
#include "../core/MpiComm.h"

#include <algorithm>
#include <cmath>
#include <mpi.h>
#include <stdexcept>
#include <string>

namespace alouette::detail {
namespace {
Field<double> slab(const core::BoundaryGrid& g, const char* name) {
  return Field<double>(name, g.nx(), g.local_ny(), 1, FieldResidency::Cuda);
}

using ConstView = ConstRealView<DeviceExec>;
using View = RealView<DeviceExec>;
using Range = RangePolicy<DeviceExec>;

void apply_diagonal_inverse(const ConstView& r, const ConstView& d, const View& z) {
  const DeviceExec exec;
  Kokkos::parallel_for("boundary Jacobi inverse", Range(exec, 0, z.extent(0)),
      KOKKOS_LAMBDA(std::size_t i) { z(i) = r(i) / d(i); });
}

MPI_Comm comm(const core::BoundaryGrid& g) {
  // BoundaryGrid carries the MPI handle as an opaque value.
  return core::to_mpi_comm(g.communicator());
}
}  // namespace

DeviceBoundaryConduction::DeviceBoundaryConduction(const core::BoundaryGrid& grid,
                                               const thermal::BoundaryData& faces,
                                               const Field<double>& conductivity,
                                               DeviceTransport transport)
    : grid_(grid), stencil_(grid, faces, conductivity, transport), lift_(slab(grid, "boundary lift")),
      rhs_(slab(grid, "boundary rhs")), x_(slab(grid, "boundary theta")),
      r_(slab(grid, "boundary residual")), z_(slab(grid, "boundary preconditioned")),
      p_(slab(grid, "boundary direction")), ap_(slab(grid, "boundary image")),
      diagonal_(slab(grid, "boundary diagonal")) {
  stencil_.lift(lift_);
}

void DeviceBoundaryConduction::set_conductivity(const Field<double>& conductivity) {
  stencil_.set_conductivity(conductivity);
}

void DeviceBoundaryConduction::jacobi(const Field<double>& r, Field<double>& z) const {
  apply_diagonal_inverse(FieldAccess::view<DeviceExec>(r, true), FieldAccess::view<DeviceExec>(diagonal_, true),
                         FieldAccess::view<DeviceExec>(z, false));
  FieldAccess::mark_written<DeviceExec>(z);
}

double DeviceBoundaryConduction::inner(const Field<double>& a, const Field<double>& b) const {
  const double sum = (&a == &b) ? FieldOps::sum_squares(a) : FieldOps::dot(a, b);
  const double local = sum * grid_.cell_measure();
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, comm(grid_));
  return global;
}

DeviceBoundaryConduction::Report DeviceBoundaryConduction::solve_jacobi(
    const Field<double>& source, Field<double>& temperature, int cap, double rtol, double atol) {
  return solve(source, temperature, cap, rtol, atol, {});
}

DeviceBoundaryConduction::Report DeviceBoundaryConduction::solve(
    const Field<double>& source, Field<double>& temperature, int cap, double rtol, double atol,
    const Inverse& inverse) {
  core::collective_guard(grid_.communicator(), "CUDA boundary conduction", [&] {
    FieldAccess::check<DeviceExec>(source);
    FieldAccess::check<DeviceExec>(temperature);
    if (source.shape3() != rhs_.shape3() || temperature.shape3() != rhs_.shape3() ||
        &source == &temperature)
      throw std::invalid_argument("source and temperature require distinct matching CUDA slabs");
    if (cap < 1 || !std::isfinite(rtol) || rtol < 0.0 || !std::isfinite(atol) || atol <= 0.0)
      throw std::invalid_argument("expected positive cap and atol and nonnegative finite rtol");
    if (!FieldOps::finite(source)) throw std::invalid_argument("nonfinite volumetric source");
  });
  if (grid_.size() > 1) {
    const double cap_d = static_cast<double>(cap);
    const double packed[6] = {cap_d, rtol, atol, -cap_d, -rtol, -atol};
    double reduced[6]{};
    MPI_Allreduce(packed, reduced, 6, MPI_DOUBLE, MPI_MIN, comm(grid_));
    if (reduced[0] != -reduced[3] || reduced[1] != -reduced[4] || reduced[2] != -reduced[5])
      throw std::invalid_argument("DeviceBoundaryConduction: solver controls differ across ranks");
  }
  stencil_.rhs(source, rhs_);
  stencil_.apply_unchecked(lift_, ap_);
  FieldOps::axpy(rhs_, -1.0, ap_);
  const double rhs_norm = std::sqrt(inner(rhs_, rhs_));
  const double target = atol + rtol * rhs_norm;
  if (!std::isfinite(rhs_norm) || !std::isfinite(target))
    throw std::runtime_error("CUDA boundary conduction: nonfinite residual scale");
  FieldOps::fill(x_, 0.0);
  auto accept = [&](int it, double residual) {
    FieldOps::axpy(x_, 1.0, lift_);
    const auto refusal = core::collective_failure(FieldOps::finite(x_), "nonfinite temperature",
                                                   grid_.communicator());
    if (!refusal.empty()) throw std::runtime_error(refusal);
    temperature.copy_from(x_);
    return Report{it, residual, rhs_norm};
  };
  if (rhs_norm <= target) return accept(0, rhs_norm);

  if (!inverse) stencil_.diagonal(diagonal_);
  auto precondition = [&] {
    if (inverse) inverse(r_, z_);
    else jacobi(r_, z_);
  };
  FieldOps::combine(r_, rhs_, 0.0);
  auto start_direction = [&] {
    precondition();
    const double rz = inner(r_, z_);
    if (!std::isfinite(rz) || rz <= 0.0)
      throw std::runtime_error("CUDA boundary conduction: nonpositive/nonfinite r.P^-1.r");
    FieldOps::combine(p_, z_, 0.0);
    return rz;
  };
  double rz = start_direction();
  double residual = rhs_norm;
  for (int it = 0; it < cap; ++it) {
    stencil_.apply_unchecked(p_, ap_);
    const double pap = inner(p_, ap_);
    if (!std::isfinite(pap) || pap <= 0.0)
      throw std::runtime_error("CUDA boundary conduction: PCG p.Ap breakdown at iteration " +
                               std::to_string(it + 1));
    FieldOps::axpy(x_, rz / pap, p_);
    FieldOps::axpy(r_, -rz / pap, ap_);

    precondition();
    auto local = FieldOps::dot_pair(r_, r_, z_);
    for (auto& v : local) v *= grid_.cell_measure();
    std::array<double, 2> global{};
    MPI_Allreduce(local.data(), global.data(), static_cast<int>(global.size()), MPI_DOUBLE,
                  MPI_SUM, comm(grid_));
    residual = std::sqrt(global[0]);
    if (!std::isfinite(residual) || !std::isfinite(global[1]))
      throw std::runtime_error("CUDA boundary conduction: nonfinite preconditioned residual");
    if (residual <= target) {
      stencil_.apply_unchecked(x_, ap_);
      FieldOps::combine(r_, rhs_, 0.0);
      FieldOps::axpy(r_, -1.0, ap_);
      residual = std::sqrt(inner(r_, r_));
      if (!std::isfinite(residual))
        throw std::runtime_error("CUDA boundary conduction: nonfinite true residual");
      if (residual <= target) return accept(it + 1, residual);
      rz = start_direction();
    } else {
      if (global[1] <= 0.0)
        throw std::runtime_error("CUDA boundary conduction: nonpositive r.P^-1.r");
      FieldOps::combine(p_, z_, global[1] / rz);
      rz = global[1];
    }
  }
  throw std::runtime_error("CUDA boundary conduction: PCG exhausted max_iter=" +
                           std::to_string(cap) + ", residual=" + std::to_string(residual));
}
}  // namespace alouette::detail
