// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Field.cxx
 * \brief Field<T> implementation: the pimpl, the host accessors, and the two
 *        guards that turn silent wrong answers into errors.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "FieldOps.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <atomic>
#include <complex>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace alouette {
namespace detail {

namespace {
/// Process-wide backing-store allocation counters (Field<T> instrumentation).
std::atomic<std::size_t> g_field_total_allocations{0};
std::atomic<std::size_t> g_field_live_allocations{0};
#ifdef ALOUETTE_HAVE_GPU
struct TransferCounter {
  std::atomic<std::size_t> calls{0};
  std::atomic<std::size_t> bytes{0};
  void record(std::size_t count) noexcept {
    calls.fetch_add(1, std::memory_order_relaxed);
    bytes.fetch_add(count * sizeof(double), std::memory_order_relaxed);
  }
};
TransferCounter g_h2d, g_d2h, g_d2d;
#endif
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
 * \brief Opaque backing store; one logical allocation regardless of residency.
 */
struct FieldImpl {
  FieldImpl() noexcept { count_field_allocation(); }
  ~FieldImpl() { count_field_release(); }
  FieldImpl(const FieldImpl&) = delete;
  FieldImpl& operator=(const FieldImpl&) = delete;

  FieldResidency residency{FieldResidency::Host};  ///< Primary memory location.
  void* ptr{nullptr};            ///< Host pointer only, never a device pointer.
  std::shared_ptr<void> owner;   ///< Keeps the Host view alive.
  bool leased{false};           ///< Exclusive staging lease in progress.
#ifdef ALOUETTE_HAVE_GPU
  enum class Current { Device, Host, Both };  ///< Authoritative copies.
  Kokkos::View<double*, Kokkos::CudaSpace> real_device;  ///< Primary allocation.
  std::vector<double> staging;  ///< Lazy cached host copy.
  Current current{Current::Device};  ///< Initial zero values are on CUDA only.

  using HostSpan = Kokkos::View<double*, Kokkos::HostSpace,
                                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using ConstHostSpan = Kokkos::View<const double*, Kokkos::HostSpace,
                                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  void ensure_host() {
    if (current != Current::Device) return;
    staging.resize(real_device.extent(0));
    if (!staging.empty()) {
      Kokkos::deep_copy(HostSpan(staging.data(), staging.size()), real_device);
      g_d2h.record(staging.size());
    }
    current = Current::Both;
  }

  void ensure_device() {
    if (current != Current::Host) return;
    if (!staging.empty()) {
      Kokkos::deep_copy(real_device, ConstHostSpan(staging.data(), staging.size()));
      g_h2d.record(staging.size());
    }
    current = Current::Both;
  }
#endif
};

namespace {

// A flat View makes the x-fastest offset independent of backend layout defaults.
template <typename T>
struct ViewFor {
  using view_type = Kokkos::View<T*, Kokkos::HostSpace>;

  static void* make(std::shared_ptr<void>& owner, const std::string& name,
                    std::size_t count) {
    // Host complex storage owns actual std::complex objects, rather than
    // aliasing Kokkos::complex objects through a different pointer type.
    auto v = std::make_shared<view_type>(name, count);
    owner = std::static_pointer_cast<void>(v);
    return v->data();
  }
};

template <typename T>
std::size_t linear_index(int Nx, int Ny, int i, int j, int k) {
  // The flat allocation has explicit x-fastest indexing. For Nz == 1 this is
  // i + Nx*j, exactly the M0/M1 2D layout.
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

#ifdef ALOUETTE_HAVE_GPU
detail::FieldOps::View detail::FieldOps::view(const Field<double>& field, bool preserve) {
  if (preserve) field.impl_->ensure_device();
  return field.impl_->real_device;
}

void detail::FieldOps::device_written(Field<double>& field) noexcept {
  field.impl_->current = FieldImpl::Current::Device;
}
#endif

FieldTransfers field_transfers() noexcept {
#ifdef ALOUETTE_HAVE_GPU
  return {detail::g_h2d.calls.load(), detail::g_h2d.bytes.load(),
          detail::g_d2h.calls.load(), detail::g_d2h.bytes.load(),
          detail::g_d2d.calls.load(), detail::g_d2d.bytes.load()};
#else
  return {};
#endif
}

template <typename T>
Field<T>::Field(const std::string& name, int Nx, int Ny)
    : Field(name, Nx, Ny, 1) {}

template <typename T>
Field<T>::Field(const std::string& name, int Nx, int Ny, int Nz)
    : Field(name, Nx, Ny, Nz, FieldResidency::Host) {}

template <typename T>
Field<T>::Field(const std::string& name, int Nx, int Ny, int Nz, FieldResidency residency)
    : Nx_(Nx), Ny_(Ny), Nz_(Nz) {
  detail::check_extents(Nx, Ny, Nz);
  if (residency == FieldResidency::Host) {
    impl_ = std::make_shared<detail::FieldImpl>();
    impl_->ptr = detail::ViewFor<T>::make(impl_->owner, name, size());
    return;
  }
  if (residency != FieldResidency::Cuda) {
    throw std::invalid_argument("Field: unknown residency");
  }
#ifdef ALOUETTE_HAVE_GPU
  if constexpr (std::is_same_v<T, double>) {
    if (!Kokkos::is_initialized()) {
      throw std::logic_error("Field: initialize Runtime before allocating CUDA storage");
    }
    impl_ = std::make_shared<detail::FieldImpl>();
    impl_->real_device = decltype(impl_->real_device)(name, size());
    impl_->residency = residency;
  } else {
    throw std::invalid_argument("Field: CUDA complex storage is not supported yet");
  }
#else
  throw std::invalid_argument("Field: CUDA residency requires ALOUETTE_WITH_GPU=ON");
#endif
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
Field<T>::Field(Field&& other) noexcept
    : Nx_(std::exchange(other.Nx_, 0)), Ny_(std::exchange(other.Ny_, 0)),
      Nz_(std::exchange(other.Nz_, 1)), impl_(std::move(other.impl_)) {}

template <typename T>
Field<T>& Field<T>::operator=(Field&& other) noexcept {
  if (this != &other) {
    impl_ = std::move(other.impl_);
    Nx_ = std::exchange(other.Nx_, 0);
    Ny_ = std::exchange(other.Ny_, 0);
    Nz_ = std::exchange(other.Nz_, 1);
  }
  return *this;
}

template <typename T>
Field<T>::Field(const Field& other)
    : Field("field_copy", other.Nx_, other.Ny_, other.Nz_, other.residency()) {
  copy_from(other);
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

template <typename T>
FieldResidency Field<T>::residency() const noexcept {
  return impl_ ? impl_->residency : FieldResidency::Host;
}

template <typename T>
void Field<T>::copy_from(const Field& other) {
  if (!impl_ || !other.impl_) {
    throw std::logic_error("Field::copy_from: moved-from field");
  }
  if (impl_->leased || other.impl_->leased) {
    throw std::logic_error("Field::copy_from: host staging lease is active");
  }
  if (shape3() != other.shape3()) {
    throw std::invalid_argument("Field::copy_from: local shapes differ");
  }
  if (this == &other || size() == 0) return;
  const bool dst_host = residency() == FieldResidency::Host;
  const bool src_host = other.residency() == FieldResidency::Host;
  if (dst_host && src_host) {
    std::copy_n(other.data(), size(), data());
    return;
  }
#ifdef ALOUETTE_HAVE_GPU
  if constexpr (std::is_same_v<T, double>) {
    using Impl = detail::FieldImpl;
    if (dst_host) {
      if (other.impl_->current == Impl::Current::Device) {
        Kokkos::deep_copy(Impl::HostSpan(data(), size()), other.impl_->real_device);
        detail::g_d2h.record(size());
      } else {
        std::copy_n(other.impl_->staging.data(), size(), data());
      }
    } else if (src_host) {
      Kokkos::deep_copy(impl_->real_device, Impl::ConstHostSpan(other.data(), size()));
      detail::g_h2d.record(size());
      impl_->current = Impl::Current::Device;
    } else {
      other.impl_->ensure_device();
      Kokkos::deep_copy(impl_->real_device, other.impl_->real_device);
      detail::g_d2d.record(size());
      impl_->current = Impl::Current::Device;
    }
    return;
  }
#endif
  throw std::logic_error("Field::copy_from: unsupported CUDA storage");
}

template <typename T>
Field<T>::HostRead::HostRead(std::shared_ptr<detail::FieldImpl> impl,
                             std::span<const T> values)
    : impl_(std::move(impl)), values_(values) {
  impl_->leased = true;
}

template <typename T>
Field<T>::HostRead::~HostRead() { impl_->leased = false; }

template <typename T>
Field<T>::HostEdit::HostEdit(std::shared_ptr<detail::FieldImpl> impl,
                             std::vector<T> scratch)
    : impl_(std::move(impl)), scratch_(std::move(scratch)) {
  impl_->leased = true;
}

template <typename T>
Field<T>::HostEdit::~HostEdit() {
  if (impl_) impl_->leased = false;
}

template <typename T>
std::span<T> Field<T>::HostEdit::values() {
  if (!impl_) throw std::logic_error("Field: edit already committed");
  return scratch_;
}

template <typename T>
void Field<T>::HostEdit::commit() {
  if (!impl_) throw std::logic_error("Field: edit already committed");
#ifdef ALOUETTE_HAVE_GPU
  if constexpr (std::is_same_v<T, double>) {
    // Keep scratch separate from the authoritative values. In particular no
    // writable span obtained from the edit ever becomes a mirror alias.
    impl_->staging = scratch_;
    impl_->current = detail::FieldImpl::Current::Host;
    impl_->leased = false;
    impl_.reset();
    return;
  }
#endif
  throw std::logic_error("Field: unsupported host edit");
}

template <typename T>
void Field<T>::require_cuda_staging() const {
  if (residency() != FieldResidency::Cuda) {
    throw std::logic_error("Field: host staging requires a CUDA field");
  }
  if (impl_->leased) throw std::logic_error("Field: host staging lease is active");
}

template <typename T>
typename Field<T>::HostRead Field<T>::read_host() const {
  require_cuda_staging();
#ifdef ALOUETTE_HAVE_GPU
  if constexpr (std::is_same_v<T, double>) {
    impl_->ensure_host();
    return HostRead(impl_, impl_->staging);
  }
#endif
  throw std::logic_error("Field: unsupported host read");
}

template <typename T>
typename Field<T>::HostEdit Field<T>::edit_host() {
  require_cuda_staging();
#ifdef ALOUETTE_HAVE_GPU
  if constexpr (std::is_same_v<T, double>) {
    impl_->ensure_host();
    return HostEdit(impl_, impl_->staging);
  }
#endif
  throw std::logic_error("Field: unsupported host edit");
}

template <typename T>
typename Field<T>::HostEdit Field<T>::overwrite_host() {
  require_cuda_staging();
  return HostEdit(impl_, std::vector<T>(size()));
}

// Guards. Both are cheap (a predictable branch) and both exist because the
// failure they prevent is SILENT: a wrong element, or a device pointer
// dereferenced on the host.
template <typename T>
void Field<T>::check_host_accessible() const {
  if (!impl_) {
    throw std::logic_error("Field: moved-from field has no storage");
  }
  if (residency() != FieldResidency::Host) {
    throw std::logic_error("Field: CUDA storage is not host-accessible; use an explicit copy");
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

template <typename T>
void Field<T>::sync_host() { check_host_accessible(); }

template <typename T>
void Field<T>::sync_device() { check_host_accessible(); }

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
  check_host_accessible();
  return static_cast<T*>(impl_->ptr);
}

template <typename T>
const T* Field<T>::data() const {
  check_host_accessible();
  return static_cast<const T*>(impl_->ptr);
}

// The guarded counterpart of data(): the same pointer on a host build, a clear
// error instead of a device pointer on a device build. This is the accessor the
// M8 Python binding goes through, so the guard is the tripwire that keeps the
// zero-copy numpy view from reading device memory once M7 lands.
template <typename T>
T* Field<T>::host_data() {
  return data();
}

template <typename T>
const T* Field<T>::host_data() const {
  return data();
}

// Only these two scalar types are needed across M0.
template class Field<double>;
template class Field<std::complex<double>>;

}  // namespace alouette
