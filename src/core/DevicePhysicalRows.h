// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DevicePhysicalRows.h
 * \brief Face-only exchanges for resident nonperiodic row slabs (Staged or GPU-aware MPI).
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Execution.h"
#include "ExecSpace.h"

#include <cstddef>
#include <initializer_list>

namespace alouette::detail {

/// Non-wrapping physical face exchange with preallocated workspaces on DeviceMem.
class DevicePhysicalRows {
 public:
  /// Contiguous one-dimensional workspace in device memory.
  using Device = RealView<DeviceExec>;
  /// A component's first interior entry and two-row halo destination.
  struct Component {
    Device::const_type slab;  ///< Read-only interior data.
    std::size_t offset;       ///< First entry of this component within `slab`.
    Device halo;              ///< Two separate receive rows, below then above.
  };

  /// \brief Allocate the face-only exchange buffers.
  /// \param grid      Boundary grid with nonempty local rows.
  /// \param capacity  Maximum simultaneous component count.
  /// \param transport MPI buffer location (Staged default, Aware opt-in).
  DevicePhysicalRows(const core::BoundaryGrid& grid, int capacity,
                     DeviceTransport transport = DeviceTransport::Staged);
  /// \brief Fence pending host-staged transfers before buffer teardown.
  ~DevicePhysicalRows();

  DevicePhysicalRows(const DevicePhysicalRows&) = delete;
  DevicePhysicalRows& operator=(const DevicePhysicalRows&) = delete;

  /// \brief Exchange faces in a single message per direction, no wrap.
  /// \param components Matching validated slabs; halos store below then above.
  void exchange(std::initializer_list<Component> components) const;

 private:
  core::BoundaryGrid grid_;
  bool use_aware_{false};
  std::size_t capacity_{0};
  Device send_down_, send_up_, recv_up_, recv_down_;
  Kokkos::View<double*, Kokkos::HostSpace> h_send_down_, h_send_up_, h_recv_up_, h_recv_down_;
};

}  // namespace alouette::detail
