// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Execution.h
 * \brief Backend-independent execution selection.
 * \author Tommaso Barani
 */
#pragma once

namespace alouette {

/// Execution is selected separately from transform representation.
enum class ExecutionKind {
  Host,    ///< CPU host execution.
  Device,  ///< Explicit GPU device execution (Kokkos::DefaultExecutionSpace).
  Cuda = Device,  ///< Compatibility alias for ExecutionKind::Device.
};

/// Buffer location passed by distributed device reshapes and halos to MPI.
enum class DeviceTransport {
  Staged,  ///< Host buffers (default and explicit fallback).
  Aware,   ///< Device buffers; requires a GPU-aware MPI runtime.
};

/// Compatibility alias for DeviceTransport.
using CudaTransport = DeviceTransport;

/// \return Whether GPU device execution was compiled in, not whether a device is visible.
inline constexpr bool device_execution_compiled() noexcept {
#ifdef ALOUETTE_HAVE_GPU
  return true;
#else
  return false;
#endif
}

/// \return Compatibility alias for device_execution_compiled().
inline constexpr bool cuda_execution_compiled() noexcept {
  return device_execution_compiled();
}

}  // namespace alouette
