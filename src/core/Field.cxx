// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Field.cxx
 * \brief Field<T> implementation: the pimpl, the host accessors, and the two
 *        guards that turn silent wrong answers into errors.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "FieldAccess.h"
#include "FieldOps.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <atomic>
#include <complex>
#include <cstring>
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
std::atomic<std::size_t> g_host_bytes{0};
std::atomic<std::size_t> g_device_bytes{0};
std::atomic<std::size_t> g_staging_bytes{0};

void resize_accounting(std::atomic<std::size_t>& counter, std::size_t old_size,
                       std::size_t new_size) noexcept {
  if (new_size >= old_size) {
    counter.fetch_add(new_size - old_size, std::memory_order_relaxed);
  } else {
    counter.fetch_sub(old_size - new_size, std::memory_order_relaxed);
  }
}
#ifdef ALOUETTE_HAVE_GPU
struct TransferCounter {
  std::atomic<std::size_t> calls{0};
  std::atomic<std::size_t> bytes{0};
  void record(std::size_t transferred_bytes) noexcept {
    calls.fetch_add(1, std::memory_order_relaxed);
    bytes.fetch_add(transferred_bytes, std::memory_order_relaxed);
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

#ifdef ALOUETTE_HAVE_GPU
namespace {
enum class Current { Device, Host, Both };

template <class T>
struct DeviceStorage {
  using Native = std::conditional_t<std::is_same_v<T, double>, double, Kokkos::complex<double>>;
  using DeviceView = Kokkos::View<Native*, DeviceMem>;
  using HostSpan = Kokkos::View<Native*, Kokkos::HostSpace,
                                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using ConstHostSpan = Kokkos::View<const Native*, Kokkos::HostSpace,
                                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  static_assert(sizeof(T) == sizeof(Native),
                "Field element type must have the same size as Kokkos Native type");

  DeviceStorage(const std::string& name, std::size_t count) : device(name, count) {}
  ~DeviceStorage() {
    resize_accounting(g_staging_bytes, staging.size() * sizeof(T), 0);
  }

  DeviceView device;
  std::vector<T> staging;
  Current current{Current::Device};

  void download(T* dest) const {
    const auto n = device.extent(0);
    if (n == 0) return;
    if constexpr (std::is_same_v<T, Native>) {
      Kokkos::deep_copy(HostSpan(dest, n), device);
    } else {
      Kokkos::View<Native*, Kokkos::HostSpace> mirror(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, "field_d2h_mirror"), n);
      Kokkos::deep_copy(mirror, device);
      for (std::size_t i = 0; i < n; ++i) {
        dest[i] = T(mirror(i).real(), mirror(i).imag());
      }
    }
    g_d2h.record(n * sizeof(Native));
  }

  void upload(const T* src) {
    const auto n = device.extent(0);
    if (n == 0) return;
    if constexpr (std::is_same_v<T, Native>) {
      Kokkos::deep_copy(device, ConstHostSpan(src, n));
    } else {
      Kokkos::View<Native*, Kokkos::HostSpace> mirror(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, "field_h2d_mirror"), n);
      for (std::size_t i = 0; i < n; ++i) {
        mirror(i) = Native(src[i].real(), src[i].imag());
      }
      Kokkos::deep_copy(device, mirror);
    }
    g_h2d.record(n * sizeof(Native));
  }

  void release_staging() noexcept {
    if (!staging.empty()) {
      resize_accounting(g_staging_bytes, staging.size() * sizeof(T), 0);
      std::vector<T>{}.swap(staging);
    }
  }

  void mark_device_written() noexcept {
    release_staging();
    current = Current::Device;
  }

  void ensure_host() {
    if (current != Current::Device) return;
    const auto old_size = staging.size();
    staging.resize(device.extent(0));
    resize_accounting(g_staging_bytes, old_size * sizeof(T), staging.size() * sizeof(T));
    download(staging.data());
    current = Current::Both;
  }

  void ensure_device() {
    if (current != Current::Host) return;
    upload(staging.data());
    current = Current::Both;
  }

  void publish(std::vector<T>&& values) {
    const auto old_size = staging.size();
    staging = std::move(values);
    resize_accounting(g_staging_bytes, old_size * sizeof(T), staging.size() * sizeof(T));
    current = Current::Host;
  }
};
}  // namespace
#endif

/**
 * \brief Opaque backing store; one logical allocation regardless of residency.
 */
struct FieldImpl {
  FieldImpl() noexcept { count_field_allocation(); }
  ~FieldImpl() {
    resize_accounting(residency == FieldResidency::Host ? g_host_bytes : g_device_bytes,
                      primary_bytes, 0);
    count_field_release();
  }
  FieldImpl(const FieldImpl&) = delete;
  FieldImpl& operator=(const FieldImpl&) = delete;

  FieldResidency residency{FieldResidency::Host};  ///< Primary memory location.
  void* ptr{nullptr};            ///< Host pointer only, never a device pointer.
  std::shared_ptr<void> owner;   ///< Keeps the typed storage alive.
  bool leased{false};           ///< Exclusive staging lease in progress.
  std::size_t primary_bytes{};  ///< Counted logical primary payload, not allocator capacity.

  /**
   * \brief Account for a newly constructed primary allocation.
   * \param bytes Its logical payload size.
   */
  void account_primary(std::size_t bytes) noexcept {
    primary_bytes = bytes;
    resize_accounting(residency == FieldResidency::Host ? g_host_bytes : g_device_bytes,
                      0, bytes);
  }
#ifdef ALOUETTE_HAVE_GPU
  template <class T>
  DeviceStorage<T>& device_storage() const {
    return *static_cast<DeviceStorage<T>*>(owner.get());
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

/// \cond INTERNAL
template <>
void detail::FieldAccess::check<detail::HostExec>(const Field<double>& field) {
  field.check_host_accessible();
}

template <>
void detail::FieldAccess::check<detail::HostExec>(const Field<std::complex<double>>& field) {
  field.check_host_accessible();
}

template <>
detail::RealView<detail::HostExec> detail::FieldAccess::view<detail::HostExec>(
    const Field<double>& field, bool /*preserve*/) {
  field.check_host_accessible();
  return RealView<HostExec>(static_cast<double*>(field.impl_->ptr), field.size());
}

template <>
detail::ComplexView<detail::HostExec> detail::FieldAccess::view<detail::HostExec>(
    const Field<std::complex<double>>& field, bool /*preserve*/) {
  field.check_host_accessible();
  throw std::logic_error(
      "FieldAccess::view<HostExec>(Field<std::complex<double>>): unsupported on Host; use host_data()");
}

template <>
detail::ComplexSpan<detail::HostExec> detail::FieldAccess::complex_span<detail::HostExec>(
    Field<std::complex<double>>& field, bool /*preserve*/) {
  field.check_host_accessible();
  static_assert(sizeof(std::complex<double>) == 2 * sizeof(double) &&
                    alignof(std::complex<double>) >= alignof(double),
                "std::complex<double> must match double[2] layout per C++20 [complex.numbers.general]/4");
  return ComplexSpan<HostExec>{RealView<HostExec>(
      reinterpret_cast<double*>(static_cast<std::complex<double>*>(field.impl_->ptr)),
      2 * field.size())};
}

template <>
detail::ConstComplexSpan<detail::HostExec> detail::FieldAccess::const_complex_span<detail::HostExec>(
    const Field<std::complex<double>>& field, bool /*preserve*/) {
  field.check_host_accessible();
  static_assert(sizeof(std::complex<double>) == 2 * sizeof(double) &&
                    alignof(std::complex<double>) >= alignof(double),
                "std::complex<double> must match double[2] layout per C++20 [complex.numbers.general]/4");
  return ConstComplexSpan<HostExec>{ConstRealView<HostExec>(
      reinterpret_cast<const double*>(static_cast<const std::complex<double>*>(field.impl_->ptr)),
      2 * field.size())};
}

template <>
void detail::FieldAccess::mark_written<detail::HostExec>(Field<double>&) noexcept {}

template <>
void detail::FieldAccess::mark_written<detail::HostExec>(Field<std::complex<double>>&) noexcept {}

#ifdef ALOUETTE_HAVE_GPU
template <>
void detail::FieldAccess::check<detail::DeviceExec>(const Field<double>& field) {
  field.require_cuda_staging();
}

template <>
void detail::FieldAccess::check<detail::DeviceExec>(const Field<std::complex<double>>& field) {
  field.require_cuda_staging();
}

template <>
detail::RealView<detail::DeviceExec> detail::FieldAccess::view<detail::DeviceExec>(
    const Field<double>& field, bool preserve) {
  field.require_cuda_staging();
  auto& storage = field.impl_->device_storage<double>();
  if (preserve) storage.ensure_device();
  return storage.device;
}

template <>
detail::ComplexView<detail::DeviceExec> detail::FieldAccess::view<detail::DeviceExec>(
    const Field<std::complex<double>>& field, bool preserve) {
  field.require_cuda_staging();
  auto& storage = field.impl_->device_storage<std::complex<double>>();
  if (preserve) storage.ensure_device();
  return storage.device;
}

template <>
detail::ComplexSpan<detail::DeviceExec> detail::FieldAccess::complex_span<detail::DeviceExec>(
    Field<std::complex<double>>& field, bool preserve) {
  return ComplexSpan<DeviceExec>{view<DeviceExec>(field, preserve)};
}

template <>
detail::ConstComplexSpan<detail::DeviceExec> detail::FieldAccess::const_complex_span<detail::DeviceExec>(
    const Field<std::complex<double>>& field, bool preserve) {
  return ConstComplexSpan<DeviceExec>{ConstComplexView<DeviceExec>(view<DeviceExec>(field, preserve))};
}

template <>
void detail::FieldAccess::mark_written<detail::DeviceExec>(Field<double>& field) noexcept {
  field.impl_->device_storage<double>().mark_device_written();
}

template <>
void detail::FieldAccess::mark_written<detail::DeviceExec>(
    Field<std::complex<double>>& field) noexcept {
  field.impl_->device_storage<std::complex<double>>().mark_device_written();
}
#endif
/// \endcond

FieldTransfers field_transfers() noexcept {
#ifdef ALOUETTE_HAVE_GPU
  return {detail::g_h2d.calls.load(), detail::g_h2d.bytes.load(),
          detail::g_d2h.calls.load(), detail::g_d2h.bytes.load(),
          detail::g_d2d.calls.load(), detail::g_d2d.bytes.load()};
#else
  return {};
#endif
}

FieldStorageBytes field_storage_bytes() noexcept {
  return {detail::g_host_bytes.load(std::memory_order_relaxed),
          detail::g_device_bytes.load(std::memory_order_relaxed),
          detail::g_staging_bytes.load(std::memory_order_relaxed)};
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
    impl_->account_primary(size() * sizeof(T));
    return;
  }
  if (residency != FieldResidency::Device) {
    throw std::invalid_argument("Field: unknown residency");
  }
#ifdef ALOUETTE_HAVE_GPU
  if (!Kokkos::is_initialized()) {
    throw std::logic_error("Field: initialize Runtime before allocating device storage");
  }
  impl_ = std::make_shared<detail::FieldImpl>();
  impl_->owner = std::make_shared<detail::DeviceStorage<T>>(name, size());
  impl_->residency = residency;
  impl_->account_primary(size() * sizeof(typename detail::DeviceStorage<T>::Native));
#else
  throw std::invalid_argument("Field: device residency requires ALOUETTE_WITH_GPU=ON");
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
  if (dst_host) {
    const auto& src = other.impl_->device_storage<T>();
    if (src.current == detail::Current::Device) {
      src.download(data());
    } else {
      std::copy_n(src.staging.data(), size(), data());
    }
  } else if (src_host) {
    auto& dst = impl_->device_storage<T>();
    dst.upload(other.data());
    dst.mark_device_written();
  } else {
    auto& src = other.impl_->device_storage<T>();
    auto& dst = impl_->device_storage<T>();
    src.ensure_device();
    Kokkos::deep_copy(dst.device, src.device);
    detail::g_d2d.record(size() * sizeof(typename detail::DeviceStorage<T>::Native));
    dst.mark_device_written();
  }
#else
  throw std::logic_error("Field::copy_from: unsupported device storage");
#endif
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
  // Scratch never becomes a writable alias of the authoritative staging copy.
  impl_->device_storage<T>().publish(std::move(scratch_));
  impl_->leased = false;
  impl_.reset();
#else
  throw std::logic_error("Field: unsupported host edit");
#endif
}

template <typename T>
void Field<T>::require_cuda_staging() const {
  if (residency() != FieldResidency::Device) {
    throw std::logic_error("Field: host staging requires a device field");
  }
  if (impl_->leased) throw std::logic_error("Field: host staging lease is active");
}

template <typename T>
typename Field<T>::HostRead Field<T>::read_host() const {
  require_cuda_staging();
#ifdef ALOUETTE_HAVE_GPU
  auto& storage = impl_->device_storage<T>();
  storage.ensure_host();
  return HostRead(impl_, storage.staging);
#else
  throw std::logic_error("Field: unsupported host read");
#endif
}

template <typename T>
typename Field<T>::HostEdit Field<T>::edit_host() {
  require_cuda_staging();
#ifdef ALOUETTE_HAVE_GPU
  auto& storage = impl_->device_storage<T>();
  if (storage.current == detail::Current::Device) {
    std::vector<T> scratch(size());
    storage.download(scratch.data());
    return HostEdit(impl_, std::move(scratch));
  }
  return HostEdit(impl_, storage.staging);
#else
  throw std::logic_error("Field: unsupported host edit");
#endif
}

template <typename T>
typename Field<T>::HostEdit Field<T>::overwrite_host() {
  require_cuda_staging();
  return HostEdit(impl_, std::vector<T>(size()));
}

template <typename T>
void Field<T>::release_host_staging() {
  if (!impl_) {
    throw std::logic_error("Field::release_host_staging: moved-from field");
  }
  if (impl_->leased) {
    throw std::logic_error("Field::release_host_staging: host staging lease is active");
  }
  if (residency() == FieldResidency::Host) return;
#ifdef ALOUETTE_HAVE_GPU
  auto& storage = impl_->cuda<T>();
  if (storage.current == detail::Current::Host) {
    storage.ensure_device();
  }
  storage.release_staging();
  storage.current = detail::Current::Device;
#endif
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
