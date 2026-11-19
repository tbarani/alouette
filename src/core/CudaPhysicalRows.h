// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CudaPhysicalRows.h
 * \brief Face-only staged exchanges for resident nonperiodic row slabs.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/BoundaryGrid.h"
#include <Kokkos_Core.hpp>
#include <initializer_list>

namespace alouette::detail {

/// Non-wrapping physical face exchange with preallocated workspaces.
class CudaPhysicalRows {
 public:
  /// Contiguous one-dimensional workspace in CUDA memory.
  using Device = Kokkos::View<double*, Kokkos::CudaSpace>;
  /// A component's first interior entry and two-row halo destination.
  struct Component {
    Device::const_type slab;  ///< Read-only interior data.
    std::size_t offset;       ///< First entry of this component within `slab`.
    Device halo;              ///< Two separate receive rows, below then above.
  };

  /// \brief Allocate the face-only staging buffers.
  /// \param grid Boundary grid with nonempty local rows.
  /// \param capacity Maximum simultaneous component count.
  CudaPhysicalRows(const core::BoundaryGrid& grid, int capacity);

  /// \brief Exchange faces in a single message per direction, no wrap.
  /// \param components Matching validated slabs; halos store below then above.
  void exchange(std::initializer_list<Component> components) const;

 private:
  core::BoundaryGrid grid_;
  Device send_gpu_, recv_gpu_;
  Kokkos::View<double*, Kokkos::HostSpace> send_, recv_;
};
}  // namespace alouette::detail
