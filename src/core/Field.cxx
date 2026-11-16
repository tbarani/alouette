// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Field.cxx
 * \brief Field<T> implementation: the pimpl, the host accessors, and the two
 *        guards that turn silent wrong answers into errors.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <atomic>
#include <complex>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace alouette {
namespace detail {

namespace {
/// Process-wide backing-store allocation counters (Field<T> instrumentation).
std::atomic<std::size_t> g_field_total_allocations{0};
std::atomic<std::size_t> g_field_live_allocations{0};
}  // namespace

/// Record one new Field backing store.
void count_field_allocation() noexcept {
  g_field_total_allocations.fetch_add(1, std::memory_order_relaxed);
  g_field_live_allocations.fetch_add(1, std::memory_order_relaxed);
}

/// Record one released Field backing store.
void count_field_release() noexcept {
  g_field_live_allocations.fetch_sub(1, std::memory_order_relaxed);
}

/// \brief Total Field backing-store allocations since process start.
/// \return The counter value.
std::size_t field_total_allocations() noexcept {
  return g_field_total_allocations.load(std::memory_order_relaxed);
}

/// \brief Currently live Field backing stores.
/// \return The counter value.
std::size_t field_live_allocations() noexcept {
  return g_field_live_allocations.load(std::memory_order_relaxed);
}

/**
 * \brief Opaque backing store for Field: a type-erased view plus the two facts
 *        the accessors need.
 *
 * `host_accessible` is the MEMORY SPACE's answer, not ours: on a CPU build the
 * view lives in host memory and `host()` is a direct reference; on a device
 * build it does not, and `host()` must refuse rather than dereference device
 * memory.
 *
 * The constructor/destructor maintain the process-wide allocation counters.
 * They live here, not on Field, so a move (which transfers the unique_ptr)
 * does not count as a new allocation and a deep copy (which creates a new
 * FieldImpl) does.
 *
 * (This struct used to store Nx/Ny/Nz as well, duplicating Field's own extents.
 * They were written and never read -- state that could only ever drift -- so
 * they are gone.)
 */
struct FieldImpl {
  FieldImpl() noexcept { count_field_allocation(); }
  ~FieldImpl() { count_field_release(); }
  FieldImpl(const FieldImpl&) = delete;
  FieldImpl& operator=(const FieldImpl&) = delete;

  void* ptr{nullptr};            ///< First element of the view (device memory
                                 ///< on a device build).
  std::shared_ptr<void> owner;   ///< Keeps the Kokkos view alive.
  bool host_accessible{true};    ///< May the host dereference `ptr` directly?
};

namespace {

// Map a scalar type T to the Kokkos view that stores it.
template <typename T>
struct ViewFor;

template <>
struct ViewFor<double> {
  using view_type = Kokkos::View<double***>;

  // True when the host may dereference the backing store directly.
  static constexpr bool host_accessible =
      Kokkos::SpaceAccessibility<Kokkos::HostSpace,
                                 typename view_type::memory_space>::accessible;

  static void* make(std::shared_ptr<void>& owner, const std::string& name,
                    int Nx, int Ny, int Nz) {
    auto v = std::make_shared<view_type>(name, Nx, Ny, Nz);
    owner = std::static_pointer_cast<void>(v);
    return v->data();
  }
};

// Kokkos::complex<double> is layout-compatible with std::complex<double>
// (two doubles), which is what heFFTe expects on the FFT call sites.
template <>
struct ViewFor<std::complex<double>> {
  using view_type = Kokkos::View<Kokkos::complex<double>***>;

  static constexpr bool host_accessible =
      Kokkos::SpaceAccessibility<Kokkos::HostSpace,
                                 typename view_type::memory_space>::accessible;

  static void* make(std::shared_ptr<void>& owner, const std::string& name,
                    int Nx, int Ny, int Nz) {
    auto v = std::make_shared<view_type>(name, Nx, Ny, Nz);
    owner = std::static_pointer_cast<void>(v);
    return v->data();
  }
};

template <typename T>
std::size_t linear_index(int Nx, int Ny, int i, int j, int k) {
  // Kokkos default layout for a host CPU build is LayoutLeft: axis 0 is the
  // fast (contiguous) index, i.e. offset = i + Nx*(j + Ny*k). For Nz == 1
  // this is i + Nx*j, exactly the M0/M1 2D layout.
  return static_cast<std::size_t>(i) +
         static_cast<std::size_t>(Nx) *
             (static_cast<std::size_t>(j) +
              static_cast<std::size_t>(Ny) * static_cast<std::size_t>(k));
}

void check_extents(int Nx, int Ny, int Nz) {
  // Zero is allowed: with a pencil decomposition a rank can own no cells (the
  // decomposition split an axis with fewer points than there are ranks), and an
  // empty rank must be representable rather than fatal. Negative is a bug.
  if (Nx < 0 || Ny < 0 || Nz < 0) {
    throw std::invalid_argument("Field: extents must be non-negative");
  }
}

}  // namespace

}  // namespace detail

template <typename T>
Field<T>::Field(const std::string& name, int Nx, int Ny)
    : Field(name, Nx, Ny, 1) {}

template <typename T>
Field<T>::Field(const std::string& name, int Nx, int Ny, int Nz)
    : Nx_(Nx), Ny_(Ny), Nz_(Nz) {
  detail::check_extents(Nx, Ny, Nz);
  impl_ = std::make_unique<detail::FieldImpl>();
  impl_->host_accessible = detail::ViewFor<T>::host_accessible;
  impl_->ptr = detail::ViewFor<T>::make(impl_->owner, name, Nx, Ny, Nz);
}

template <typename T>
Field<T>::~Field() = default;

template <typename T>
std::size_t Field<T>::total_allocations() {
  return detail::field_total_allocations();
}

template <typename T>
std::size_t Field<T>::live_allocations() {
  return detail::field_live_allocations();
}

template <typename T>
Field<T>::Field(Field&&) noexcept = default;

template <typename T>
Field<T>& Field<T>::operator=(Field&&) noexcept = default;

template <typename T>
Field<T>::Field(const Field& other)
    : Nx_(other.Nx_), Ny_(other.Ny_), Nz_(other.Nz_) {
  impl_ = std::make_unique<detail::FieldImpl>();
  impl_->host_accessible = detail::ViewFor<T>::host_accessible;
  impl_->ptr =
      detail::ViewFor<T>::make(impl_->owner, "field_copy", Nx_, Ny_, Nz_);
  const std::size_t n =
      static_cast<std::size_t>(Nx_) * static_cast<std::size_t>(Ny_) *
      static_cast<std::size_t>(Nz_);
  std::copy_n(static_cast<const T*>(other.impl_->ptr), n,
              static_cast<T*>(impl_->ptr));
}

template <typename T>
Field<T>& Field<T>::operator=(const Field& other) {
  if (this == &other) {
    return *this;
  }
  Field tmp(other);
  *this = std::move(tmp);
  return *this;
}

// Guards. Both are cheap (a predictable branch) and both exist because the
// failure they prevent is SILENT: a wrong element, or a device pointer
// dereferenced on the host.
template <typename T>
void Field<T>::check_host_accessible() const {
  if (!impl_->host_accessible) {
    throw std::logic_error(
        "Field::host(): the backing store is not host-accessible, so it cannot "
        "be read on the host. There is no host mirror yet -- see the "
        "host/device contract in Field.h.");
  }
}

template <typename T>
void Field<T>::require_2d() const {
  if (Nz_ != 1) {
    throw std::logic_error(
        "Field::host(i, j): this field has Nz=" + std::to_string(Nz_) +
        ", so the 2-argument form would silently address the k = 0 plane. Use "
        "host(i, j, k) instead.");
  }
}

template <typename T>
T& Field<T>::host(int i, int j) {
  check_host_accessible();
  require_2d();
  return static_cast<T*>(impl_->ptr)[detail::linear_index<T>(Nx_, Ny_, i, j, 0)];
}

template <typename T>
const T& Field<T>::host(int i, int j) const {
  check_host_accessible();
  require_2d();
  return static_cast<const T*>(impl_->ptr)[detail::linear_index<T>(Nx_, Ny_, i,
                                                                   j, 0)];
}

template <typename T>
T& Field<T>::host(int i, int j, int k) {
  check_host_accessible();
  return static_cast<T*>(impl_->ptr)[detail::linear_index<T>(Nx_, Ny_, i, j, k)];
}

template <typename T>
const T& Field<T>::host(int i, int j, int k) const {
  check_host_accessible();
  return static_cast<const T*>(impl_->ptr)[detail::linear_index<T>(Nx_, Ny_, i,
                                                                   j, k)];
}

// M0 CPU build: the backing store is host memory, so these are no-ops.
template <typename T>
void Field<T>::sync_host() {}

template <typename T>
void Field<T>::sync_device() {}

template <typename T>
int Field<T>::extent(int dim) const {
  if (dim == 0) {
    return Nx_;
  }
  if (dim == 1) {
    return Ny_;
  }
  if (dim == 2) {
    return Nz_;
  }
  throw std::out_of_range("Field::extent: dim must be 0, 1 or 2");
}

template <typename T>
T* Field<T>::data() {
  return static_cast<T*>(impl_->ptr);
}

template <typename T>
const T* Field<T>::data() const {
  return static_cast<const T*>(impl_->ptr);
}

// The guarded counterpart of data(): the same pointer on a host build, a clear
// error instead of a device pointer on a device build. This is the accessor the
// M8 Python binding goes through, so the guard is the tripwire that keeps the
// zero-copy numpy view from reading device memory once M7 lands.
template <typename T>
T* Field<T>::host_data() {
  check_host_accessible();
  return data();
}

template <typename T>
const T* Field<T>::host_data() const {
  check_host_accessible();
  return data();
}

// Only these two scalar types are needed across M0.
template class Field<double>;
template class Field<std::complex<double>>;

}  // namespace alouette
