// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryGrid.cxx
 * \brief BoundaryGrid: cell-centred rectangle geometry and rank layouts.
 * \author Tommaso Barani
 */
#include "alouette/core/BoundaryGrid.h"
#include "MpiComm.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include <mpi.h>

namespace alouette {
namespace core {
namespace {

/// The largest count a single MPI message may carry (an `int` count in every
/// MPI call this path makes).
constexpr int kMaxMessageCount = std::numeric_limits<int>::max();

/**
 * \brief Refuse anything that is not a strictly positive, finite, representable
 *        extent or length before any of the geometry is derived from it.
 *
 * \param value  The value to check.
 * \param name   Its name, for the refusal message.
 * \param integral Whether the value is a cell count (an integer quantity).
 * \return `value`, unchanged.
 * \throws std::invalid_argument If non-finite, non-positive, or (for a cell
 *         count) beyond `kMaxMessageCount`.
 */
double require_positive(double value, const char* name, bool integral) {
  if (!std::isfinite(value) || value <= 0.0) {
    throw std::invalid_argument(std::string("BoundaryGrid: ") + name +
                                " must be positive and finite, got " +
                                std::to_string(value));
  }
  if (integral && value > static_cast<double>(kMaxMessageCount)) {
    throw std::invalid_argument(std::string("BoundaryGrid: ") + name +
                                " exceeds the largest representable MPI count");
  }
  return value;
}

}  // namespace

BoundaryGrid::BoundaryGrid(int nx, int ny, double lx, double ly,
                           void* mpi_comm, double x_origin, double y_origin)
    : nx_(nx),
      ny_(ny),
      lx_(lx),
      ly_(ly),
      x0_(x_origin),
      y0_(y_origin),
      mpi_comm_(mpi_comm) {
  if (mpi_comm_ == nullptr) {
    throw std::invalid_argument(
        "BoundaryGrid: a null communicator: the layouts are defined by the "
        "rank partition, so there is no grid without one");
  }
  require_positive(static_cast<double>(nx_), "nx", true);
  require_positive(static_cast<double>(ny_), "ny", true);
  require_positive(lx_, "lx", false);
  require_positive(ly_, "ly", false);

  hx_ = lx_ / static_cast<double>(nx_);
  hy_ = ly_ / static_cast<double>(ny_);

  MPI_Comm comm = to_mpi_comm(mpi_comm_);
  MPI_Comm_rank(comm, &rank_);
  MPI_Comm_size(comm, &size_);

  // The v1 rank ceiling. Both inputs are GLOBAL, so every rank evaluates this
  // predicate identically and a plain throw is already a uniform refusal
  // (house rule 9 asks for collective_failure only where the verdict can
  // differ from rank to rank).
  const int ceiling = (nx_ < ny_) ? nx_ : ny_;
  if (size_ > ceiling) {
    throw std::invalid_argument(
        "BoundaryGrid: v1 supports at most min(nx, ny) = " +
        std::to_string(ceiling) + " ranks, got " + std::to_string(size_) +
        " (a finer partition would leave a rank with an empty row or column "
        "block, and an empty block is not a transformable rank)");
  }

  local_ny_ = block_count(ny_, size_, rank_);
  local_y0_ = block_start(ny_, size_, rank_);
  local_nx_ = block_count(nx_, size_, rank_);
  local_x0_ = block_start(nx_, size_, rank_);
}

double BoundaryGrid::global_cell_count() const {
  return static_cast<double>(nx_) * static_cast<double>(ny_);
}

double BoundaryGrid::cell_measure() const { return hx_ * hy_; }

double BoundaryGrid::x_center(int i) const {
  if (i < 0 || i >= nx_) {
    throw std::out_of_range(
        "BoundaryGrid::x_center: global cell index " + std::to_string(i) +
        " outside [0, " + std::to_string(nx_) + ")");
  }
  return x0_ + (static_cast<double>(i) + 0.5) * hx_;
}

double BoundaryGrid::y_center(int j) const {
  if (j < 0 || j >= ny_) {
    throw std::out_of_range(
        "BoundaryGrid::y_center: global cell index " + std::to_string(j) +
        " outside [0, " + std::to_string(ny_) + ")");
  }
  return y0_ + (static_cast<double>(j) + 0.5) * hy_;
}

int BoundaryGrid::block_count(int n, int size, int rank) {
  if (size < 1 || rank < 0 || rank >= size) {
    throw std::invalid_argument(
        "BoundaryGrid::block_count: rank must satisfy 0 <= rank < size");
  }
  const int base = n / size;
  const int rem = n % size;
  return base + (rank < rem ? 1 : 0);
}

int BoundaryGrid::block_start(int n, int size, int rank) {
  if (size < 1 || rank < 0 || rank >= size) {
    throw std::invalid_argument(
        "BoundaryGrid::block_start: rank must satisfy 0 <= rank < size");
  }
  const int base = n / size;
  const int rem = n % size;
  // The ranks below `rank` are the first `rank` of the partition: the ones
  // below min(rank, rem) each carry the extra cell.
  const int boosted = (rank < rem) ? rank : rem;
  return base * rank + boosted;
}

}  // namespace core
}  // namespace alouette
