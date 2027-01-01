// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file DevicePhysicalRows.h
 * \brief Face-only exchanges for resident nonperiodic row slabs on Host or Device.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Execution.h"
#include "core/ExecSpace.h"

#include <cstddef>
#include <initializer_list>

namespace alouette::detail {

/**
 * \brief Non-wrapping physical face exchange with preallocated workspaces in Exec's space.
 * \tparam Exec Kokkos execution space (HostExec or DeviceExec).
 */
template <class Exec>
class PhysicalRows {
 public:
  /// Contiguous one-dimensional workspace in Exec's memory space.
  using View = RealView<Exec>;
  /// Compatibility alias for the workspace view type.
  using Device = View;
  /// A component's first interior entry and two-row halo destination.
  struct Component {
    typename View::const_type slab;  ///< Read-only interior data.
    std::size_t offset;              ///< First entry of this component within `slab`.
    View halo;                       ///< Two separate receive rows, below then above.
  };

  /// \brief Allocate the face-only exchange buffers.
  /// \param grid      Boundary grid with nonempty local rows.
  /// \param capacity  Maximum simultaneous component count.
  /// \param transport MPI buffer location (Staged default, Aware opt-in on Device).
  PhysicalRows(const core::BoundaryGrid& grid, int capacity,
               DeviceTransport transport = DeviceTransport::Staged);
  /// \brief Fence pending transfers before buffer teardown.
  ~PhysicalRows();

  PhysicalRows(const PhysicalRows&) = delete;
  PhysicalRows& operator=(const PhysicalRows&) = delete;

  /// \brief Exchange faces in a single message per direction, no wrap.
  /// \param components Matching validated slabs; halos store below then above.
  void exchange(std::initializer_list<Component> components) const;

 private:
  core::BoundaryGrid grid_;
  bool use_aware_{false};
  std::size_t capacity_{0};
  View send_down_, send_up_, recv_up_, recv_down_;
  Kokkos::View<double*, Kokkos::HostSpace> h_send_down_, h_send_up_, h_recv_up_, h_recv_down_;
};

extern template class PhysicalRows<HostExec>;
#ifdef ALOUETTE_HAVE_GPU
extern template class PhysicalRows<DeviceExec>;
/// Compatibility alias for device physical row exchanges.
using DevicePhysicalRows = PhysicalRows<DeviceExec>;
#endif

}  // namespace alouette::detail
