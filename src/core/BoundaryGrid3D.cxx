// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryGrid3D.cxx
 * \brief Implementation of the cell-centred 3D Cartesian z-slab boundary grid.
 * \author Tommaso Barani
 */
#include "alouette/core/BoundaryGrid3D.h"

#include "core/MpiComm.h"
#include "alouette/core/BoundaryGrid.h"

#include <mpi.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace alouette::core {

BoundaryGrid3D::BoundaryGrid3D(int nx, int ny, int nz, double lx, double ly,
                               double lz, void* mpi_comm, double x_origin,
                               double y_origin, double z_origin)
    : nx_(nx),
      ny_(ny),
      nz_(nz),
      lx_(lx),
      ly_(ly),
      lz_(lz),
      x0_(x_origin),
      y0_(y_origin),
      z0_(z_origin),
      mpi_comm_(mpi_comm) {
  if (mpi_comm_ == nullptr) {
    throw std::invalid_argument("BoundaryGrid3D: mpi_comm must not be null");
  }
  if (nx_ < 1 || ny_ < 1 || nz_ < 1) {
    throw std::invalid_argument("BoundaryGrid3D: extents must be >= 1");
  }
  if (!std::isfinite(lx_) || !(lx_ > 0.0) || !std::isfinite(ly_) ||
      !(ly_ > 0.0) || !std::isfinite(lz_) || !(lz_ > 0.0)) {
    throw std::invalid_argument(
        "BoundaryGrid3D: domain lengths must be positive and finite");
  }
  if (!std::isfinite(x0_) || !std::isfinite(y0_) || !std::isfinite(z0_)) {
    throw std::invalid_argument("BoundaryGrid3D: origins must be finite");
  }
  MPI_Comm comm = toMpiComm(mpi_comm_);
  MPI_Comm_rank(comm, &rank_);
  MPI_Comm_size(comm, &size_);
  if (size_ > nz_) {
    throw std::invalid_argument(
        "BoundaryGrid3D: rank count (" + std::to_string(size_) +
        ") exceeds nz (" + std::to_string(nz_) + "); empty z-slabs refused");
  }
  hx_ = lx_ / static_cast<double>(nx_);
  hy_ = ly_ / static_cast<double>(ny_);
  hz_ = lz_ / static_cast<double>(nz_);
  local_z0_ = BoundaryGrid::blockStart(nz_, size_, rank_);
  local_nz_ = BoundaryGrid::blockCount(nz_, size_, rank_);
}

double BoundaryGrid3D::globalCellCount() const noexcept {
  return static_cast<double>(nx_) * static_cast<double>(ny_) *
         static_cast<double>(nz_);
}

double BoundaryGrid3D::xCenter(int i) const {
  if (i < 0 || i >= nx_) {
    throw std::out_of_range("BoundaryGrid3D::xCenter: index out of range");
  }
  return x0_ + (static_cast<double>(i) + 0.5) * hx_;
}

double BoundaryGrid3D::yCenter(int j) const {
  if (j < 0 || j >= ny_) {
    throw std::out_of_range("BoundaryGrid3D::yCenter: index out of range");
  }
  return y0_ + (static_cast<double>(j) + 0.5) * hy_;
}

double BoundaryGrid3D::zCenter(int k) const {
  if (k < 0 || k >= nz_) {
    throw std::out_of_range("BoundaryGrid3D::zCenter: index out of range");
  }
  return z0_ + (static_cast<double>(k) + 0.5) * hz_;
}

}  // namespace alouette::core
