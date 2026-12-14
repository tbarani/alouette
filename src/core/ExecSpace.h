// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file ExecSpace.h
 * \brief Internal Kokkos execution-space aliases and runtime Host/Device dispatch.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Execution.h"

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace alouette::detail {

/// Host execution space used for ExecutionKind::Host.
using HostExec = Kokkos::DefaultHostExecutionSpace;
/// Host memory space paired with HostExec.
using HostMem = typename HostExec::memory_space;

#ifdef ALOUETTE_HAVE_GPU
/// Portable device execution space (CUDA, HIP, or SYCL via Kokkos).
using DeviceExec = Kokkos::DefaultExecutionSpace;
/// Device memory space paired with DeviceExec.
using DeviceMem = typename DeviceExec::memory_space;
static_assert(!std::is_same_v<DeviceExec, HostExec>,
              "ALOUETTE_HAVE_GPU=1 requires Kokkos::DefaultExecutionSpace to be a device space");
#endif

/// Mutable flat real view in an execution space's memory.
template <class Exec>
using RealView = Kokkos::View<double*, typename Exec::memory_space>;

/// Const flat real view in an execution space's memory.
template <class Exec>
using ConstRealView = Kokkos::View<const double*, typename Exec::memory_space>;

/// Mutable flat complex view in an execution space's memory (Kokkos::complex<double>).
template <class Exec>
using ComplexView = Kokkos::View<Kokkos::complex<double>*, typename Exec::memory_space>;

/// Const flat complex view in an execution space's memory (Kokkos::complex<double>).
template <class Exec>
using ConstComplexView = Kokkos::View<const Kokkos::complex<double>*, typename Exec::memory_space>;

/// Standard 1D range policy for flat field kernels.
template <class Exec>
using RangePolicy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;

/// \brief True when Exec is a device execution space (not HostExec).
template <class Exec>
inline constexpr bool is_device_exec_v = !std::is_same_v<Exec, HostExec>;

/// \brief Tag passed to generic lambdas in dispatch_exec().
template <class Exec>
struct ExecTag {
  /// Execution space represented by this tag.
  using type = Exec;
};

/**
 * \brief Dispatch a generic callable onto HostExec or DeviceExec at runtime.
 * \tparam Fn Callable accepting ExecTag<Exec>.
 * \param kind Requested execution kind.
 * \param fn   Generic callable invoked as fn(ExecTag<Exec>{}).
 * \return Whatever fn returns.
 */
template <class Fn>
decltype(auto) dispatch_exec(ExecutionKind kind, Fn&& fn) {
  if (kind == ExecutionKind::Host) {
    return std::forward<Fn>(fn)(ExecTag<HostExec>{});
  }
#ifdef ALOUETTE_HAVE_GPU
  if (kind == ExecutionKind::Device) {
    return std::forward<Fn>(fn)(ExecTag<DeviceExec>{});
  }
#else
  if (kind == ExecutionKind::Device) {
    throw std::invalid_argument("ExecutionKind::Device requires ALOUETTE_WITH_GPU=ON");
  }
#endif
  throw std::invalid_argument("Unknown ExecutionKind");
}

}  // namespace alouette::detail
