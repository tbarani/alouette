// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DevicePhysicalRows.cxx
 * \brief Packed physical row exchange supporting both host-staged and GPU-aware MPI.
 * \author Tommaso Barani
 */
#include "DevicePhysicalRows.h"
#include "MpiComm.h"
#include "alouette/core/Collective.h"

#include <limits>
#include <mpi.h>
#if defined(OMPI_MAJOR_VERSION)
#include <mpi-ext.h>
#endif
#include <stdexcept>
#include <utility>

namespace alouette::detail {
namespace {
int length(int nx, int capacity) {
  if (capacity < 1 || nx > std::numeric_limits<int>::max() / capacity)
    throw std::invalid_argument("Device physical rows: invalid exchange capacity");
  return nx * capacity;
}

bool has_gpu_aware_mpi() {
#if defined(ALOUETTE_GPU_BACKEND_CUDA)
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
  return MPIX_Query_cuda_support() != 0;
#elif defined(MPIX_GPU_SUPPORT_CUDA)
  int supported = 0;
  return MPIX_GPU_query_support(MPIX_GPU_SUPPORT_CUDA, &supported) == MPI_SUCCESS &&
         supported != 0;
#else
  return false;
#endif
#elif defined(ALOUETTE_GPU_BACKEND_HIP)
#if defined(MPIX_ROCM_AWARE_SUPPORT) && MPIX_ROCM_AWARE_SUPPORT
  return MPIX_Query_rocm_support() != 0;
#elif defined(MPIX_GPU_SUPPORT_HIP)
  int supported = 0;
  return MPIX_GPU_query_support(MPIX_GPU_SUPPORT_HIP, &supported) == MPI_SUCCESS &&
         supported != 0;
#else
  return false;
#endif
#elif defined(ALOUETTE_GPU_BACKEND_SYCL)
#if defined(MPIX_ZE_AWARE_SUPPORT) && MPIX_ZE_AWARE_SUPPORT
  return MPIX_Query_ze_support() != 0;
#elif defined(MPIX_GPU_SUPPORT_ZE)
  int supported = 0;
  return MPIX_GPU_query_support(MPIX_GPU_SUPPORT_ZE, &supported) == MPI_SUCCESS &&
         supported != 0;
#else
  return false;
#endif
#else
  return false;
#endif
}

void zero_halo(const DeviceExec& exec, const DevicePhysicalRows::Component& c,
               std::size_t halo_row, std::size_t len) {
  Kokkos::deep_copy(
      exec, Kokkos::subview(c.halo, std::pair<std::size_t, std::size_t>{halo_row, halo_row + len}),
      0.0);
}
}  // namespace

DevicePhysicalRows::DevicePhysicalRows(const core::BoundaryGrid& g, int capacity,
                                       DeviceTransport transport)
    : grid_(g),
      use_aware_(transport == DeviceTransport::Aware),
      capacity_(static_cast<std::size_t>(length(g.nx(), capacity))) {
  const bool valid_transport =
      transport == DeviceTransport::Staged || transport == DeviceTransport::Aware;
  const auto transport_why = core::collective_failure(
      valid_transport, "DevicePhysicalRows: invalid device transport", grid_.communicator());
  if (!transport_why.empty()) throw std::invalid_argument(transport_why);
  if (grid_.size() > 1 && use_aware_) {
    const auto aware_why = core::collective_failure(
        has_gpu_aware_mpi(),
        "GPU-aware MPI unavailable for physical row exchanges; select staged transport",
        grid_.communicator());
    if (!aware_why.empty()) throw std::invalid_argument(aware_why);
  }
  if (grid_.size() == 1) return;
  const std::size_t dev_len = capacity > 1 ? capacity_ : 0;
  if (dev_len > 0) {
    send_down_ = Device("physical row send down on device", dev_len);
    send_up_ = Device("physical row send up on device", dev_len);
    recv_up_ = Device("physical row receive up on device", dev_len);
    recv_down_ = Device("physical row receive down on device", dev_len);
  }
  if (!use_aware_) {
    h_send_down_ = Kokkos::View<double*, Kokkos::HostSpace>("physical row send down", capacity_);
    h_send_up_ = Kokkos::View<double*, Kokkos::HostSpace>("physical row send up", capacity_);
    h_recv_up_ = Kokkos::View<double*, Kokkos::HostSpace>("physical row receive up", capacity_);
    h_recv_down_ = Kokkos::View<double*, Kokkos::HostSpace>("physical row receive down", capacity_);
  }
}

DevicePhysicalRows::~DevicePhysicalRows() {
  if (grid_.size() > 1) {
    const DeviceExec exec;
    exec.fence();
  }
}

void DevicePhysicalRows::exchange(std::initializer_list<Component> components) const {
  if (components.size() == 0) return;
  const auto nx = static_cast<std::size_t>(grid_.nx());
  if (components.size() > capacity_ / nx)
    throw std::logic_error("Device physical rows: exchange capacity exceeded");
  const DeviceExec exec;
  if (grid_.size() == 1) {
    for (const auto& c : components) zero_halo(exec, c, 0, 2 * nx);
    return;
  }

  const auto count = nx * components.size();
  const auto last = nx * (static_cast<std::size_t>(grid_.local_ny()) - 1);
  const int low = grid_.rank() == 0 ? MPI_PROC_NULL : grid_.rank() - 1;
  const int high = grid_.rank() + 1 == grid_.size() ? MPI_PROC_NULL : grid_.rank() + 1;
  const auto comm = core::to_mpi_comm(grid_.communicator());  // Opaque handle value.
  const std::pair<std::size_t, std::size_t> used{0, count};
  const int mpi_count = static_cast<int>(count);

  auto pack_row = [&](std::size_t row, const Device& dst) {
    std::size_t packed = 0;
    for (const auto& c : components) {
      Kokkos::deep_copy(exec, Kokkos::subview(dst, std::pair{packed, packed + nx}),
                        Kokkos::subview(c.slab, std::pair{c.offset + row, c.offset + row + nx}));
      packed += nx;
    }
  };
  auto unpack_halo = [&](const Device& src, std::size_t halo_row) {
    std::size_t packed = 0;
    for (const auto& c : components) {
      Kokkos::deep_copy(exec, Kokkos::subview(c.halo, std::pair{halo_row, halo_row + nx}),
                        Kokkos::subview(src, std::pair{packed, packed + nx}));
      packed += nx;
    }
  };

  if (use_aware_) {
    if (components.size() > 1) {
      if (low != MPI_PROC_NULL) pack_row(0, send_down_);
      if (high != MPI_PROC_NULL) pack_row(last, send_up_);
    }
  } else {
    if (components.size() == 1) {
      const auto& c = *components.begin();
      if (low != MPI_PROC_NULL) {
        Kokkos::deep_copy(exec, Kokkos::subview(h_send_down_, used),
                          Kokkos::subview(c.slab, std::pair{c.offset, c.offset + nx}));
      }
      if (high != MPI_PROC_NULL) {
        Kokkos::deep_copy(exec, Kokkos::subview(h_send_up_, used),
                          Kokkos::subview(c.slab, std::pair{c.offset + last, c.offset + last + nx}));
      }
    } else {
      if (low != MPI_PROC_NULL) {
        pack_row(0, send_down_);
        Kokkos::deep_copy(exec, Kokkos::subview(h_send_down_, used), Kokkos::subview(send_down_, used));
      }
      if (high != MPI_PROC_NULL) {
        pack_row(last, send_up_);
        Kokkos::deep_copy(exec, Kokkos::subview(h_send_up_, used), Kokkos::subview(send_up_, used));
      }
    }
  }
  exec.fence();

  const double* send_down_ptr = nullptr;
  double* recv_up_ptr = nullptr;
  const double* send_up_ptr = nullptr;
  double* recv_down_ptr = nullptr;
  if (use_aware_ && components.size() == 1) {
    const auto& c = *components.begin();
    send_down_ptr = c.slab.data() + c.offset;
    recv_up_ptr = c.halo.data() + nx;
    send_up_ptr = c.slab.data() + c.offset + last;
    recv_down_ptr = c.halo.data();
  } else if (use_aware_) {
    send_down_ptr = send_down_.data();
    recv_up_ptr = recv_up_.data();
    send_up_ptr = send_up_.data();
    recv_down_ptr = recv_down_.data();
  } else {
    send_down_ptr = h_send_down_.data();
    recv_up_ptr = h_recv_up_.data();
    send_up_ptr = h_send_up_.data();
    recv_down_ptr = h_recv_down_.data();
  }

  if (MPI_Sendrecv(send_down_ptr, mpi_count, MPI_DOUBLE, low, 0,
                   recv_up_ptr, mpi_count, MPI_DOUBLE, high, 0,
                   comm, MPI_STATUS_IGNORE) != MPI_SUCCESS)
    throw std::runtime_error("Device physical rows: MPI_Sendrecv failed");
  if (MPI_Sendrecv(send_up_ptr, mpi_count, MPI_DOUBLE, high, 1,
                   recv_down_ptr, mpi_count, MPI_DOUBLE, low, 1,
                   comm, MPI_STATUS_IGNORE) != MPI_SUCCESS)
    throw std::runtime_error("Device physical rows: MPI_Sendrecv failed");

  if (high == MPI_PROC_NULL) {
    for (const auto& c : components) zero_halo(exec, c, nx, nx);
  } else if (use_aware_) {
    if (components.size() > 1) unpack_halo(recv_up_, nx);
  } else if (components.size() == 1) {
    Kokkos::deep_copy(exec, Kokkos::subview(components.begin()->halo, std::pair{nx, 2 * nx}),
                      Kokkos::subview(h_recv_up_, used));
  } else {
    Kokkos::deep_copy(exec, Kokkos::subview(recv_up_, used), Kokkos::subview(h_recv_up_, used));
    unpack_halo(recv_up_, nx);
  }

  if (low == MPI_PROC_NULL) {
    for (const auto& c : components) zero_halo(exec, c, 0, nx);
  } else if (use_aware_) {
    if (components.size() > 1) unpack_halo(recv_down_, 0);
  } else if (components.size() == 1) {
    Kokkos::deep_copy(exec,
                      Kokkos::subview(components.begin()->halo, std::pair<std::size_t, std::size_t>{0, nx}),
                      Kokkos::subview(h_recv_down_, used));
  } else {
    Kokkos::deep_copy(exec, Kokkos::subview(recv_down_, used), Kokkos::subview(h_recv_down_, used));
    unpack_halo(recv_down_, 0);
  }
}

}  // namespace alouette::detail
