// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file SlabHalo2D.cxx
 * \brief Non-wrapping y-slab halo exchange with packed multi-component MPI shifts.
 * \author Tommaso Barani
 */
#include "alouette/core/SlabHalo2D.h"

#include "MpiComm.h"

#include <algorithm>
#include <limits>
#include <mpi.h>
#include <stdexcept>

namespace alouette::core {

SlabHaloExchanger2D::SlabHaloExchanger2D(const BoundaryGrid& grid)
    : nx_(grid.nx()),
      local_ny_(grid.local_ny()),
      rank_(grid.rank()),
      size_(grid.size()),
      mpi_comm_(grid.communicator()) {}

SlabHaloView SlabHaloExchanger2D::exchange(const double* interior) const {
  if (buffers_.empty()) {
    buffers_.resize(1);
  }
  exchange_into(interior, buffers_[0]);
  return buffers_[0].view();
}

void SlabHaloExchanger2D::exchange(std::span<const double* const> interiors,
                                   std::vector<SlabHaloView>& views) const {
  const std::size_t count = interiors.size();
  if (buffers_.size() < count) {
    buffers_.resize(count);
  }
  std::vector<SlabHaloBuffer*> ptrs(count);
  for (std::size_t k = 0; k < count; ++k) {
    ptrs[k] = &buffers_[k];
  }
  exchange_into(interiors, ptrs);
  views.resize(count);
  for (std::size_t k = 0; k < count; ++k) {
    views[k] = buffers_[k].view();
  }
}

void SlabHaloExchanger2D::exchange_into(const double* interior, SlabHaloBuffer& out) const {
  const double* interiors[1] = {interior};
  SlabHaloBuffer* outputs[1] = {&out};
  exchange_into(interiors, outputs);
}

void SlabHaloExchanger2D::exchange_into(std::span<const double* const> interiors,
                                        std::span<SlabHaloBuffer* const> outputs) const {
  if (interiors.size() != outputs.size()) {
    throw std::invalid_argument("SlabHaloExchanger2D: interior and output count mismatch");
  }
  const std::size_t k_count = interiors.size();
  if (k_count == 0) {
    return;
  }
  if (nx_ > 0 && k_count > static_cast<std::size_t>(std::numeric_limits<int>::max() / nx_)) {
    throw std::overflow_error("SlabHaloExchanger2D: packed message length exceeds MPI int count");
  }
  const std::size_t row = static_cast<std::size_t>(nx_);
  for (std::size_t k = 0; k < k_count; ++k) {
    if (outputs[k] == nullptr) {
      throw std::invalid_argument("SlabHaloExchanger2D: null output buffer");
    }
    if (nx_ > 0 && local_ny_ > 0 && interiors[k] == nullptr) {
      throw std::invalid_argument("SlabHaloExchanger2D: null interior slab pointer");
    }
    SlabHaloBuffer& buf = *outputs[k];
    buf.interior = interiors[k];
    buf.nx = nx_;
    buf.local_ny = local_ny_;
    buf.below.assign(row, 0.0);
    buf.above.assign(row, 0.0);
  }
  if (local_ny_ < 1 || nx_ < 1) {
    return;
  }
  const int below_rank = (rank_ == 0) ? MPI_PROC_NULL : rank_ - 1;
  const int above_rank = (rank_ + 1 == size_) ? MPI_PROC_NULL : rank_ + 1;
  if (below_rank == MPI_PROC_NULL && above_rank == MPI_PROC_NULL) {
    return;
  }
  MPI_Comm comm = to_mpi_comm(mpi_comm_);
  const std::size_t last_offset = row * static_cast<std::size_t>(local_ny_ - 1);

  if (k_count == 1) {
    SlabHaloBuffer& buf = *outputs[0];
    const double* src = interiors[0];
    MPI_Sendrecv(src, nx_, MPI_DOUBLE, below_rank, 0,
                 buf.above.data(), nx_, MPI_DOUBLE, above_rank, 0,
                 comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(src + last_offset, nx_, MPI_DOUBLE, above_rank, 0,
                 buf.below.data(), nx_, MPI_DOUBLE, below_rank, 0,
                 comm, MPI_STATUS_IGNORE);
    return;
  }

  const std::size_t total_len = k_count * row;
  send_buf_.resize(total_len);
  recv_buf_.resize(total_len);
  const int msg_len = static_cast<int>(total_len);

  for (std::size_t k = 0; k < k_count; ++k) {
    std::copy_n(interiors[k], row, send_buf_.data() + k * row);
  }
  MPI_Sendrecv(send_buf_.data(), msg_len, MPI_DOUBLE, below_rank, 0,
               recv_buf_.data(), msg_len, MPI_DOUBLE, above_rank, 0,
               comm, MPI_STATUS_IGNORE);
  if (above_rank != MPI_PROC_NULL) {
    for (std::size_t k = 0; k < k_count; ++k) {
      std::copy_n(recv_buf_.data() + k * row, row, outputs[k]->above.data());
    }
  }

  for (std::size_t k = 0; k < k_count; ++k) {
    std::copy_n(interiors[k] + last_offset, row, send_buf_.data() + k * row);
  }
  MPI_Sendrecv(send_buf_.data(), msg_len, MPI_DOUBLE, above_rank, 0,
               recv_buf_.data(), msg_len, MPI_DOUBLE, below_rank, 0,
               comm, MPI_STATUS_IGNORE);
  if (below_rank != MPI_PROC_NULL) {
    for (std::size_t k = 0; k < k_count; ++k) {
      std::copy_n(recv_buf_.data() + k * row, row, outputs[k]->below.data());
    }
  }
}

}  // namespace alouette::core
