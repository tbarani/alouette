// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CudaFft.h
 * \brief Compatibility wrapper forwarding CudaFft to FieldFft(ExecutionKind::Device).
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/fft/FieldFft.h"

namespace alouette {

/// Compatibility wrapper around FieldFft with ExecutionKind::Device.
class CudaFft : public FieldFft {
 public:
  /**
   * \brief Construct a device FFT plan with persistent workspace.
   * \param kind      Transform representation.
   * \param shape     Real-space extents (x, y, z), all positive.
   * \param mpi_comm  Opaque communicator; distributed plans require Runtime device placement.
   * \param transport MPI buffer location, with Host staging as the default.
   */
  CudaFft(FftKind kind, std::array<int, 3> shape, void* mpi_comm,
          DeviceTransport transport = DeviceTransport::Staged)
      : FieldFft(kind, shape, mpi_comm, ExecutionKind::Device, transport) {}
  /// \brief Release the compatibility wrapper and its underlying FieldFft plan.
  ~CudaFft() override = default;
  /// \brief Move the plan and its buffers; the source is left empty.
  CudaFft(CudaFft&&) noexcept = default;
  /// \brief Move-assign the plan and its buffers; the source is left empty.
  /// \param other Source plan to move from.
  /// \return Reference to `*this`.
  CudaFft& operator=(CudaFft&& other) noexcept = default;
};

}  // namespace alouette
