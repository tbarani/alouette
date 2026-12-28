// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceBoundaryConduction.cxx
 * \brief Portable Kokkos PCG with volume-weighted true-residual acceptance.
 * \author Tommaso Barani
 */
#include "DeviceBoundaryConduction.h"
#include "alouette/core/Collective.h"
#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"
#include "../core/FieldOps.h"
#include "../core/MpiComm.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <mpi.h>
#include <stdexcept>
#include <string>

namespace alouette::detail {
namespace {
template <class Exec>
Field<double> slab(const core::BoundaryGrid& g, const char* name) {
  const FieldResidency residency =
      is_device_exec_v<Exec> ? FieldResidency::Device : FieldResidency::Host;
  return Field<double>(name, g.nx(), g.localNy(), 1, residency);
}

template <class Exec>
void applyDiagonalInverse(const ConstRealView<Exec>& r, const ConstRealView<Exec>& d,
                            const RealView<Exec>& z) {
  if (z.extent(0) == 0) return;
  const Exec exec;
  Kokkos::parallel_for("boundary Jacobi inverse", RangePolicy<Exec>(exec, 0, z.extent(0)),
                       KOKKOS_LAMBDA(std::size_t i) { z(i) = r(i) / d(i); });
}

template <class Exec>
std::array<double, 2> conductivityExtremes(const ConstRealView<Exec>& k) {
  using MinMax = Kokkos::MinMax<double>;
  typename MinMax::value_type result{
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity()};
  if (k.extent(0) > 0) {
    const Exec exec;
    Kokkos::parallel_reduce(
        "boundary conductivity extremes",
        RangePolicy<Exec>(exec, 0, k.extent(0)),
        KOKKOS_LAMBDA(std::size_t i, typename MinMax::value_type& r) {
          const double v = k(i);
          if (v < r.min_val) r.min_val = v;
          if (v > r.max_val) r.max_val = v;
        },
        MinMax(result));
  }
  return {result.min_val, result.max_val};
}

MPI_Comm comm(const core::BoundaryGrid& g) {
  // BoundaryGrid carries the MPI handle as an opaque value.
  return core::toMpiComm(g.communicator());
}
}  // namespace

template <class Exec>
BoundaryConductionDriver<Exec>::BoundaryConductionDriver(const core::BoundaryGrid& grid,
                                                         const thermal::BoundaryData& faces,
                                                         const Field<double>& conductivity,
                                                         DeviceTransport transport)
    : grid_(grid),
      faces_(faces),
      transport_(transport),
      stencil_(grid, faces, conductivity, transport),
      lift_(slab<Exec>(grid, "boundary lift")),
      rhs_(slab<Exec>(grid, "boundary rhs")),
      x_(slab<Exec>(grid, "boundary theta")),
      r_(slab<Exec>(grid, "boundary residual")),
      z_(slab<Exec>(grid, "boundary preconditioned")),
      p_(slab<Exec>(grid, "boundary direction")),
      ap_(slab<Exec>(grid, "boundary image")),
      diagonal_(slab<Exec>(grid, "boundary diagonal")) {
  stencil_.lift(lift_);
}

template <class Exec>
void BoundaryConductionDriver<Exec>::setConductivity(const Field<double>& conductivity) {
  stencil_.setConductivity(conductivity);
  k0_dirty_ = true;
}

template <class Exec>
void BoundaryConductionDriver<Exec>::updateSpectralReference() {
  if (!k0_dirty_) return;
  const auto extremes =
      conductivityExtremes<Exec>(FieldAccess::view<Exec>(stencil_.conductivity(), true));
  double k_min = extremes[0];
  double k_max = extremes[1];
  if (grid_.size() > 1) {
    const double packed[2] = {k_min, -k_max};
    double reduced[2]{};
    MPI_Allreduce(packed, reduced, 2, MPI_DOUBLE, MPI_MIN, comm(grid_));
    k_min = reduced[0];
    k_max = -reduced[1];
  }
  k0_ = 0.5 * (k_min + k_max);
  k0_dirty_ = false;
}

template <class Exec>
BoundaryConductionReport BoundaryConductionDriver<Exec>::solveSpectral(
    const Field<double>& source, Field<double>& temperature, int cap, double rtol, double atol) {
  if (!spectral_) {
    const bool x_dir = faces_.x_faces == thermal::FaceKind::Dirichlet;
    const bool y_dir = faces_.y_faces == thermal::FaceKind::Dirichlet;
    const fft::RealBasis bx = x_dir ? fft::RealBasis::SineII : fft::RealBasis::CosineII;
    const fft::RealBasis by = y_dir ? fft::RealBasis::SineII : fft::RealBasis::CosineII;
    const ExecutionKind kind =
        is_device_exec_v<Exec> ? ExecutionKind::Device : ExecutionKind::Host;
    spectral_ = std::make_unique<FieldRealTransform>(grid_, bx, by, kind, transport_);
  }
  updateSpectralReference();
  const double k0 = k0_;
  return solve(source, temperature, cap, rtol, atol,
               [this, k0](const Field<double>& r, Field<double>& z) {
                 spectral_->applyInverseUnchecked(r, z, 0.0, k0);
               });
}

template <class Exec>
void BoundaryConductionDriver<Exec>::jacobi(const Field<double>& r, Field<double>& z) const {
  applyDiagonalInverse<Exec>(FieldAccess::view<Exec>(r, true),
                               FieldAccess::view<Exec>(diagonal_, true),
                               FieldAccess::view<Exec>(z, false));
  FieldAccess::markWritten<Exec>(z);
}

template <class Exec>
double BoundaryConductionDriver<Exec>::inner(const Field<double>& a, const Field<double>& b) const {
  const double sum = (&a == &b) ? FieldOps::sumSquares(a) : FieldOps::dot(a, b);
  const double local = sum * grid_.cellMeasure();
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, comm(grid_));
  return global;
}

template <class Exec>
BoundaryConductionReport BoundaryConductionDriver<Exec>::solveJacobi(
    const Field<double>& source, Field<double>& temperature, int cap, double rtol, double atol) {
  return solve(source, temperature, cap, rtol, atol, {});
}

template <class Exec>
BoundaryConductionReport BoundaryConductionDriver<Exec>::solve(
    const Field<double>& source, Field<double>& temperature, int cap, double rtol, double atol,
    const Inverse& inverse) {
  core::collectiveGuard(grid_.communicator(), "boundary conduction", [&] {
    FieldAccess::check<Exec>(source);
    FieldAccess::check<Exec>(temperature);
    if (source.shape3() != rhs_.shape3() || temperature.shape3() != rhs_.shape3() ||
        &source == &temperature)
      throw std::invalid_argument("source and temperature require distinct matching resident slabs");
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
      throw std::invalid_argument("BoundaryConductionDriver: solver controls differ across ranks");
  }
  stencil_.rhs(source, rhs_);
  stencil_.applyUnchecked(lift_, ap_);
  FieldOps::axpy(rhs_, -1.0, ap_);
  const double rhs_norm = std::sqrt(inner(rhs_, rhs_));
  const double target = atol + rtol * rhs_norm;
  if (!std::isfinite(rhs_norm) || !std::isfinite(target))
    throw std::runtime_error("boundary conduction: nonfinite residual scale");
  FieldOps::fill(x_, 0.0);
  auto accept = [&](int it, double residual) {
    FieldOps::axpy(x_, 1.0, lift_);
    const auto refusal = core::collectiveFailure(FieldOps::finite(x_), "nonfinite temperature",
                                                   grid_.communicator());
    if (!refusal.empty()) throw std::runtime_error(refusal);
    temperature.copyFrom(x_);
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
      throw std::runtime_error("boundary conduction: nonpositive/nonfinite r.P^-1.r");
    FieldOps::combine(p_, z_, 0.0);
    return rz;
  };
  double rz = start_direction();
  double residual = rhs_norm;
  for (int it = 0; it < cap; ++it) {
    stencil_.applyUnchecked(p_, ap_);
    const double pap = inner(p_, ap_);
    if (!std::isfinite(pap) || pap <= 0.0)
      throw std::runtime_error("boundary conduction: PCG p.Ap breakdown at iteration " +
                               std::to_string(it + 1));
    FieldOps::axpy(x_, rz / pap, p_);
    FieldOps::axpy(r_, -rz / pap, ap_);

    precondition();
    auto local = FieldOps::dotPair(r_, r_, z_);
    for (auto& v : local) v *= grid_.cellMeasure();
    std::array<double, 2> global{};
    MPI_Allreduce(local.data(), global.data(), static_cast<int>(global.size()), MPI_DOUBLE,
                  MPI_SUM, comm(grid_));
    residual = std::sqrt(global[0]);
    if (!std::isfinite(residual) || !std::isfinite(global[1]))
      throw std::runtime_error("boundary conduction: nonfinite preconditioned residual");
    if (residual <= target) {
      stencil_.applyUnchecked(x_, ap_);
      FieldOps::combine(r_, rhs_, 0.0);
      FieldOps::axpy(r_, -1.0, ap_);
      residual = std::sqrt(inner(r_, r_));
      if (!std::isfinite(residual))
        throw std::runtime_error("boundary conduction: nonfinite true residual");
      if (residual <= target) return accept(it + 1, residual);
      rz = start_direction();
    } else {
      if (global[1] <= 0.0)
        throw std::runtime_error("boundary conduction: nonpositive r.P^-1.r");
      FieldOps::combine(p_, z_, global[1] / rz);
      rz = global[1];
    }
  }
  throw std::runtime_error("boundary conduction: PCG exhausted max_iter=" +
                           std::to_string(cap) + ", residual=" + std::to_string(residual));
}

template class BoundaryConductionDriver<HostExec>;
#ifdef ALOUETTE_HAVE_GPU
template class BoundaryConductionDriver<DeviceExec>;
#endif

}  // namespace alouette::detail
