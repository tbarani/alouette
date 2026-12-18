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

/**
 * \brief Mutable portable complex view wrapper over Kokkos::complex<double>.
 *
 * Uses native Kokkos::complex<double>* views on Device spaces and a 2N double*
 * representation on Host (legal via C++20 [complex.numbers.general]/4).
 *
 * \tparam Exec     Execution space (HostExec or DeviceExec).
 * \tparam IsDevice True for device spaces, false for HostExec.
 */
template <class Exec, bool IsDevice = is_device_exec_v<Exec>>
struct ComplexSpan;

/**
 * \brief Read-only portable complex view wrapper over Kokkos::complex<double>.
 * \tparam Exec     Execution space (HostExec or DeviceExec).
 * \tparam IsDevice True for device spaces, false for HostExec.
 */
template <class Exec, bool IsDevice = is_device_exec_v<Exec>>
struct ConstComplexSpan;

/// \cond INTERNAL
template <class Exec>
struct ComplexSpan<Exec, true> {
  ComplexView<Exec> view;

  /// \brief Load the element at flat index \p i.
  /// \param i Flat element index.
  /// \return Complex value at \p i.
  KOKKOS_INLINE_FUNCTION Kokkos::complex<double> load(std::size_t i) const {
    return view(i);
  }
  /// \brief Store \p z at flat index \p i.
  /// \param i Flat element index.
  /// \param z Complex value to write.
  KOKKOS_INLINE_FUNCTION void store(std::size_t i, Kokkos::complex<double> z) const {
    view(i) = z;
  }
  /// \return Number of complex elements in the span.
  KOKKOS_INLINE_FUNCTION std::size_t size() const noexcept {
    return view.size();
  }
};

template <class Exec>
struct ConstComplexSpan<Exec, true> {
  ConstComplexView<Exec> view;

  ConstComplexSpan() = default;
  ConstComplexSpan(const ComplexSpan<Exec, true>& s) : view(s.view) {}
  explicit ConstComplexSpan(ConstComplexView<Exec> v) : view(v) {}

  /// \brief Load the element at flat index \p i.
  /// \param i Flat element index.
  /// \return Complex value at \p i.
  KOKKOS_INLINE_FUNCTION Kokkos::complex<double> load(std::size_t i) const {
    return view(i);
  }
  /// \return Number of complex elements in the span.
  KOKKOS_INLINE_FUNCTION std::size_t size() const noexcept {
    return view.size();
  }
};

template <class Exec>
struct ComplexSpan<Exec, false> {
  RealView<Exec> raw;

  /// \brief Load the element at flat index \p i.
  /// \param i Flat element index.
  /// \return Complex value at \p i.
  KOKKOS_INLINE_FUNCTION Kokkos::complex<double> load(std::size_t i) const {
    return Kokkos::complex<double>(raw(2 * i), raw(2 * i + 1));
  }
  /// \brief Store \p z at flat index \p i.
  /// \param i Flat element index.
  /// \param z Complex value to write.
  KOKKOS_INLINE_FUNCTION void store(std::size_t i, Kokkos::complex<double> z) const {
    raw(2 * i) = z.real();
    raw(2 * i + 1) = z.imag();
  }
  /// \return Number of complex elements in the span.
  KOKKOS_INLINE_FUNCTION std::size_t size() const noexcept {
    return raw.size() / 2;
  }
};

template <class Exec>
struct ConstComplexSpan<Exec, false> {
  ConstRealView<Exec> raw;

  ConstComplexSpan() = default;
  ConstComplexSpan(const ComplexSpan<Exec, false>& s) : raw(s.raw) {}
  explicit ConstComplexSpan(ConstRealView<Exec> v) : raw(v) {}

  /// \brief Load the element at flat index \p i.
  /// \param i Flat element index.
  /// \return Complex value at \p i.
  KOKKOS_INLINE_FUNCTION Kokkos::complex<double> load(std::size_t i) const {
    return Kokkos::complex<double>(raw(2 * i), raw(2 * i + 1));
  }
  /// \return Number of complex elements in the span.
  KOKKOS_INLINE_FUNCTION std::size_t size() const noexcept {
    return raw.size() / 2;
  }
};
/// \endcond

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
