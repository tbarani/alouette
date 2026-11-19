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
  Host,  ///< Existing CPU execution.
  Cuda,  ///< Explicit device execution; rejected by unsupported services.
};

/// Buffer location passed by the distributed heFFTe CUDA reshapes to MPI.
enum class CudaTransport {
  Staged,  ///< Host buffers (default and explicit fallback).
  Aware,   ///< CUDA device buffers; requires a CUDA-aware MPI runtime.
};

/// \return Whether CUDA execution was compiled in, not whether a device is visible.
inline constexpr bool cuda_execution_compiled() noexcept {
#ifdef ALOUETTE_HAVE_GPU
  return true;
#else
  return false;
#endif
}

}  // namespace alouette
