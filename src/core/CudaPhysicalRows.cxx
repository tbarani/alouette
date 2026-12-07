// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CudaPhysicalRows.cxx
 * \brief Packed physical row exchange with host staging of faces only.
 * \author Tommaso Barani
 */
#include "CudaPhysicalRows.h"
#include "MpiComm.h"

#include <limits>
#include <mpi.h>
#include <stdexcept>
#include <utility>

namespace alouette::detail {
namespace {
int length(int nx, int capacity) {
  if (capacity < 1 || nx > std::numeric_limits<int>::max() / capacity)
    throw std::invalid_argument("CUDA physical rows: invalid exchange capacity");
  return nx * capacity;
}
}

CudaPhysicalRows::CudaPhysicalRows(const core::BoundaryGrid& g, int capacity)
    : grid_(g), send_gpu_("physical row send on device", length(g.nx(), capacity)),
      recv_gpu_("physical row receive on device", send_gpu_.extent(0)),
      send_("physical row send", send_gpu_.extent(0)), recv_("physical row receive", send_gpu_.extent(0)) {}

void CudaPhysicalRows::exchange(std::initializer_list<Component> components) const {
  if (grid_.size() == 1) return;
  const auto nx = static_cast<std::size_t>(grid_.nx());
  const auto count = nx * components.size();
  if (count > send_.extent(0))
    throw std::logic_error("CUDA physical rows: exchange capacity exceeded");
  const auto last = nx * (grid_.local_ny() - 1);
  const int low = grid_.rank() == 0 ? MPI_PROC_NULL : grid_.rank() - 1;
  const int high = grid_.rank() + 1 == grid_.size() ? MPI_PROC_NULL : grid_.rank() + 1;
  const auto comm = core::to_mpi_comm(grid_.communicator());  // Opaque handle value.
  const std::pair<std::size_t, std::size_t> used{0, count};
  const Kokkos::Cuda exec;
  auto shift = [&](std::size_t row, int dest, int src, std::size_t halo_row) {
    if (dest != MPI_PROC_NULL) {
      if (components.size() == 1) {
        const auto& c = *components.begin();
        Kokkos::deep_copy(exec, Kokkos::subview(send_, used),
                          Kokkos::subview(c.slab, std::pair{c.offset + row, c.offset + row + nx}));
      } else {
        std::size_t packed = 0;
        for (const auto& c : components) {
          Kokkos::deep_copy(exec, Kokkos::subview(send_gpu_, std::pair{packed, packed + nx}),
                            Kokkos::subview(c.slab, std::pair{c.offset + row, c.offset + row + nx}));
          packed += nx;
        }
        Kokkos::deep_copy(exec, Kokkos::subview(send_, used), Kokkos::subview(send_gpu_, used));
      }
    }
    exec.fence();
    if (MPI_Sendrecv(send_.data(), static_cast<int>(count), MPI_DOUBLE, dest, 0,
                     recv_.data(), static_cast<int>(count), MPI_DOUBLE, src, 0,
                     comm, MPI_STATUS_IGNORE) != MPI_SUCCESS)
      throw std::runtime_error("CUDA physical rows: MPI_Sendrecv failed");
    if (src == MPI_PROC_NULL) return;
    if (components.size() == 1) {
      Kokkos::deep_copy(exec, Kokkos::subview(components.begin()->halo, std::pair{halo_row, halo_row + nx}),
                        Kokkos::subview(recv_, used));
    } else {
      Kokkos::deep_copy(exec, Kokkos::subview(recv_gpu_, used), Kokkos::subview(recv_, used));
      std::size_t packed = 0;
      for (const auto& c : components) {
        Kokkos::deep_copy(exec, Kokkos::subview(c.halo, std::pair{halo_row, halo_row + nx}),
                          Kokkos::subview(recv_gpu_, std::pair{packed, packed + nx}));
        packed += nx;
      }
    }
    // The next Sendrecv reuses recv_, so the upload must be complete.
    exec.fence();
  };
  shift(0, low, high, nx);
  shift(last, high, low, 0);
}
}  // namespace alouette::detail
