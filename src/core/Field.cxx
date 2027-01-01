// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file Field.cxx
 * \brief Field<T> implementation: the pimpl, the host accessors, and the two
 *        guards that turn silent wrong answers into errors.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "core/FieldAccess.h"
#include "core/FieldOps.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace alouette {
namespace {

std::size_t checkedElementCount(const std::array<int, 3>& extents) {
  for (const int extent : extents) {
    if (extent < 0) {
      throw std::invalid_argument("Field: extents must be non-negative");
    }
  }
  const auto nx = static_cast<std::size_t>(extents[0]);
  const auto ny = static_cast<std::size_t>(extents[1]);
  const auto nz = static_cast<std::size_t>(extents[2]);
  const auto max = std::numeric_limits<std::size_t>::max();
  if (ny != 0 && nx > max / ny) {
    throw std::invalid_argument("Field: element count overflows size_t");
  }
  const std::size_t plane = nx * ny;
  if (nz != 0 && plane > max / nz) {
    throw std::invalid_argument("Field: element count overflows size_t");
  }
  return plane * nz;
}

void validateBindingAccess(FieldAccessMode access) {
  if (access != FieldAccessMode::ReadOnly &&
      access != FieldAccessMode::ReadWrite) {
    throw std::invalid_argument("Field: unknown binding access mode");
  }
}

std::size_t fieldScalarAlignment(FieldScalarType scalar_type) {
  switch (scalar_type) {
    case FieldScalarType::Float64:
      return alignof(double);
    case FieldScalarType::ComplexFloat64:
      return alignof(std::complex<double>);
  }
  throw std::invalid_argument("Field: unknown binding scalar type");
}

void validateBindingAlignment(const void* data, FieldScalarType scalar_type) {
  const std::size_t alignment = fieldScalarAlignment(scalar_type);
  if (data == nullptr) return;
  const auto address = std::bit_cast<std::uintptr_t>(data);
  if (address % alignment != 0) {
    throw std::invalid_argument(
        "Field: binding data pointer is misaligned for its scalar type");
  }
}

}  // namespace

std::array<std::ptrdiff_t, 3> contiguousFieldStrides(
    const std::array<int, 3>& extents) {
  const std::size_t count = checkedElementCount(extents);
  (void)count;
  const auto nx = static_cast<std::size_t>(extents[0]);
  const auto ny = static_cast<std::size_t>(extents[1]);
  const auto max = static_cast<std::size_t>(
      std::numeric_limits<std::ptrdiff_t>::max());
  if (nx > max || nx * ny > max) {
    throw std::invalid_argument("Field: contiguous stride overflows ptrdiff_t");
  }
  return {1, static_cast<std::ptrdiff_t>(nx),
          static_cast<std::ptrdiff_t>(nx * ny)};
}

bool compatibleFieldStrides(
    const std::array<int, 3>& extents,
    const std::array<std::ptrdiff_t, 3>& strides) {
  const auto expected = contiguousFieldStrides(extents);
  if (extents[0] == 0 || extents[1] == 0 || extents[2] == 0) {
    return true;
  }
  for (std::size_t axis = 0; axis < extents.size(); ++axis) {
    if (extents[axis] > 1 && strides[axis] != expected[axis]) {
      return false;
    }
  }
  return true;
}

std::size_t fieldElementCount(const std::array<int, 3>& extents) {
  return checkedElementCount(extents);
}

FieldBinding FieldBinding::contiguous(
    std::string name, const void* data, std::array<int, 3> extents,
    std::array<int, 3> offsets, FieldAccessMode access,
    FieldScalarType scalar_type, std::shared_ptr<const void> lifetime) {
  validateBindingAccess(access);
  validateBindingAlignment(data, scalar_type);
  FieldBinding binding;
  binding.name = std::move(name);
  binding.data = data;
  binding.extents = extents;
  binding.offsets = offsets;
  binding.strides = contiguousFieldStrides(extents);
  binding.scalar_type = scalar_type;
  binding.access = access;
  binding.lifetime = std::move(lifetime);
  return binding;
}

namespace detail {

namespace {
/// Process-wide backing-store allocation counters (Field<T> instrumentation).
std::atomic<std::size_t> g_field_total_allocations{0};
std::atomic<std::size_t> g_field_live_allocations{0};
std::atomic<std::size_t> g_host_bytes{0};
std::atomic<std::size_t> g_device_bytes{0};
std::atomic<std::size_t> g_staging_bytes{0};

void resizeAccounting(std::atomic<std::size_t>& counter, std::size_t old_size,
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
void countFieldAllocation() noexcept {
  g_field_total_allocations.fetch_add(1, std::memory_order_relaxed);
  g_field_live_allocations.fetch_add(1, std::memory_order_relaxed);
}

/// Record one released Field backing store.
void countFieldRelease() noexcept {
  g_field_live_allocations.fetch_sub(1, std::memory_order_relaxed);
}

/// \brief Total Field backing-store allocations since process start.
/// \return The counter value.
std::size_t fieldTotalAllocations() noexcept {
  return g_field_total_allocations.load(std::memory_order_relaxed);
}

/// \brief Currently live Field backing stores.
/// \return The counter value.
std::size_t fieldLiveAllocations() noexcept {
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
    resizeAccounting(g_staging_bytes, staging.size() * sizeof(T), 0);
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

  void releaseStaging() noexcept {
    if (!staging.empty()) {
      resizeAccounting(g_staging_bytes, staging.size() * sizeof(T), 0);
      std::vector<T>{}.swap(staging);
    }
  }

  void markDeviceWritten() noexcept {
    releaseStaging();
    current = Current::Device;
  }

  void ensureHost() {
    if (current != Current::Device) return;
    const auto old_size = staging.size();
    staging.resize(device.extent(0));
    resizeAccounting(g_staging_bytes, old_size * sizeof(T), staging.size() * sizeof(T));
    download(staging.data());
    current = Current::Both;
  }

  void ensureDevice() {
    if (current != Current::Host) return;
    upload(staging.data());
    current = Current::Both;
  }

  void publish(std::vector<T>&& values) {
    const auto old_size = staging.size();
    staging = std::move(values);
    resizeAccounting(g_staging_bytes, old_size * sizeof(T), staging.size() * sizeof(T));
    current = Current::Host;
  }
};
}  // namespace
#endif

/**
 * \brief Opaque backing store; one logical allocation regardless of residency.
 */
struct FieldImpl {
  /**
   * \brief Construct an opaque field backing store.
   * \param count_allocation Whether to include this store in live allocation counts.
   */
  explicit FieldImpl(bool count_allocation = true) noexcept
      : counted(count_allocation) {
    if (counted) countFieldAllocation();
  }
  ~FieldImpl() {
    resizeAccounting(residency == FieldResidency::Host ? g_host_bytes : g_device_bytes,
                      primary_bytes, 0);
    if (counted) countFieldRelease();
  }
  FieldImpl(const FieldImpl&) = delete;
  FieldImpl& operator=(const FieldImpl&) = delete;

  FieldResidency residency{FieldResidency::Host};  ///< Primary memory location.
  void* ptr{nullptr};            ///< Host pointer only, never a device pointer.
  std::shared_ptr<void> owner;   ///< Keeps the typed storage alive.
  std::shared_ptr<const void> lifetime;  ///< Optional borrowed-allocation owner.
  std::string name{};            ///< Semantic or diagnostic field name.
  std::array<int, 3> offsets{0, 0, 0};  ///< Global origin indices of the local slab.
  std::array<std::ptrdiff_t, 3> strides{1, 0, 0};  ///< Element strides along x, y, z.
  FieldAccessMode access{FieldAccessMode::ReadWrite};  ///< Declared access permission.
  FieldSynchronization synchronization{FieldSynchronization::None};  ///< Sync policy for bindings.
  bool leased{false};           ///< Exclusive staging lease in progress.
  bool borrowed{false};         ///< True when ptr aliases caller storage.
  bool writable{true};          ///< False for a read-only external binding.
  bool counted{true};           ///< Whether this impl owns accounted storage.
  std::size_t primary_bytes{};  ///< Counted logical primary payload, not allocator capacity.

  /**
   * \brief Account for a newly constructed primary allocation.
   * \param bytes Its logical payload size.
   */
  void accountPrimary(std::size_t bytes) noexcept {
    primary_bytes = bytes;
    resizeAccounting(residency == FieldResidency::Host ? g_host_bytes : g_device_bytes,
                      0, bytes);
  }
#ifdef ALOUETTE_HAVE_GPU
  template <class T>
  DeviceStorage<T>& deviceStorage() const {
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
std::size_t linearIndex(int Nx, int Ny, int i, int j, int k) {
  // The flat allocation has explicit x-fastest indexing. For Nz == 1 this is
  // i + Nx*j, exactly the M0/M1 2D layout.
  return static_cast<std::size_t>(i) +
         static_cast<std::size_t>(Nx) *
             (static_cast<std::size_t>(j) +
              static_cast<std::size_t>(Ny) * static_cast<std::size_t>(k));
}

void checkExtents(int Nx, int Ny, int Nz) {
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
  field.checkHostAccessible();
}

template <>
void detail::FieldAccess::check<detail::HostExec>(const Field<std::complex<double>>& field) {
  field.checkHostAccessible();
}

template <>
detail::RealView<detail::HostExec> detail::FieldAccess::view<detail::HostExec>(
    Field<double>& field, bool /*preserve*/) {
  field.checkHostAccessible();
  field.checkHostWritable();
  return RealView<HostExec>(static_cast<double*>(field.impl_->ptr), field.size());
}

template <>
detail::ConstRealView<detail::HostExec> detail::FieldAccess::view<detail::HostExec>(
    const Field<double>& field, bool /*preserve*/) {
  field.checkHostAccessible();
  return ConstRealView<HostExec>(static_cast<const double*>(field.impl_->ptr),
                                 field.size());
}

template <>
detail::ComplexView<detail::HostExec> detail::FieldAccess::view<detail::HostExec>(
    Field<std::complex<double>>& field, bool /*preserve*/) {
  field.checkHostAccessible();
  field.checkHostWritable();
  throw std::logic_error(
      "FieldAccess::view<HostExec>(Field<std::complex<double>>): unsupported on Host; use hostData()");
}

template <>
detail::ConstComplexView<detail::HostExec> detail::FieldAccess::view<detail::HostExec>(
    const Field<std::complex<double>>& field, bool /*preserve*/) {
  field.checkHostAccessible();
  throw std::logic_error(
      "FieldAccess::view<HostExec>(Field<std::complex<double>>): unsupported on Host; use hostData()");
}

template <>
detail::ComplexSpan<detail::HostExec> detail::FieldAccess::complexSpan<detail::HostExec>(
    Field<std::complex<double>>& field, bool /*preserve*/) {
  field.checkHostAccessible();
  field.checkHostWritable();
  static_assert(sizeof(std::complex<double>) == 2 * sizeof(double) &&
                    alignof(std::complex<double>) >= alignof(double),
                "std::complex<double> must match double[2] layout per C++20 [complex.numbers.general]/4");
  return ComplexSpan<HostExec>{RealView<HostExec>(
      reinterpret_cast<double*>(static_cast<std::complex<double>*>(field.impl_->ptr)),
      2 * field.size())};
}

template <>
detail::ConstComplexSpan<detail::HostExec> detail::FieldAccess::constComplexSpan<detail::HostExec>(
    const Field<std::complex<double>>& field, bool /*preserve*/) {
  field.checkHostAccessible();
  static_assert(sizeof(std::complex<double>) == 2 * sizeof(double) &&
                    alignof(std::complex<double>) >= alignof(double),
                "std::complex<double> must match double[2] layout per C++20 [complex.numbers.general]/4");
  return ConstComplexSpan<HostExec>{ConstRealView<HostExec>(
      reinterpret_cast<const double*>(static_cast<const std::complex<double>*>(field.impl_->ptr)),
      2 * field.size())};
}

template <>
void detail::FieldAccess::markWritten<detail::HostExec>(Field<double>&) noexcept {}

template <>
void detail::FieldAccess::markWritten<detail::HostExec>(Field<std::complex<double>>&) noexcept {}

#ifdef ALOUETTE_HAVE_GPU
template <>
void detail::FieldAccess::check<detail::DeviceExec>(const Field<double>& field) {
  field.requireCudaStaging();
}

template <>
void detail::FieldAccess::check<detail::DeviceExec>(const Field<std::complex<double>>& field) {
  field.requireCudaStaging();
}

template <>
detail::RealView<detail::DeviceExec> detail::FieldAccess::view<detail::DeviceExec>(
    Field<double>& field, bool preserve) {
  field.requireCudaStaging();
  field.checkHostWritable();
  auto& storage = field.impl_->deviceStorage<double>();
  if (preserve) storage.ensureDevice();
  return storage.device;
}

template <>
detail::ConstRealView<detail::DeviceExec> detail::FieldAccess::view<detail::DeviceExec>(
    const Field<double>& field, bool preserve) {
  field.requireCudaStaging();
  auto& storage = field.impl_->deviceStorage<double>();
  if (preserve) storage.ensureDevice();
  return ConstRealView<DeviceExec>(storage.device);
}

template <>
detail::ComplexView<detail::DeviceExec> detail::FieldAccess::view<detail::DeviceExec>(
    Field<std::complex<double>>& field, bool preserve) {
  field.requireCudaStaging();
  field.checkHostWritable();
  auto& storage = field.impl_->deviceStorage<std::complex<double>>();
  if (preserve) storage.ensureDevice();
  return storage.device;
}

template <>
detail::ConstComplexView<detail::DeviceExec> detail::FieldAccess::view<detail::DeviceExec>(
    const Field<std::complex<double>>& field, bool preserve) {
  field.requireCudaStaging();
  auto& storage = field.impl_->deviceStorage<std::complex<double>>();
  if (preserve) storage.ensureDevice();
  return ConstComplexView<DeviceExec>(storage.device);
}

template <>
detail::ComplexSpan<detail::DeviceExec> detail::FieldAccess::complexSpan<detail::DeviceExec>(
    Field<std::complex<double>>& field, bool preserve) {
  return ComplexSpan<DeviceExec>{view<DeviceExec>(field, preserve)};
}

template <>
detail::ConstComplexSpan<detail::DeviceExec> detail::FieldAccess::constComplexSpan<detail::DeviceExec>(
    const Field<std::complex<double>>& field, bool preserve) {
  return ConstComplexSpan<DeviceExec>{ConstComplexView<DeviceExec>(view<DeviceExec>(field, preserve))};
}

template <>
void detail::FieldAccess::markWritten<detail::DeviceExec>(Field<double>& field) noexcept {
  field.impl_->deviceStorage<double>().markDeviceWritten();
}

template <>
void detail::FieldAccess::markWritten<detail::DeviceExec>(
    Field<std::complex<double>>& field) noexcept {
  field.impl_->deviceStorage<std::complex<double>>().markDeviceWritten();
}
#endif
/// \endcond

FieldTransfers fieldTransfers() noexcept {
#ifdef ALOUETTE_HAVE_GPU
  return {detail::g_h2d.calls.load(), detail::g_h2d.bytes.load(),
          detail::g_d2h.calls.load(), detail::g_d2h.bytes.load(),
          detail::g_d2d.calls.load(), detail::g_d2d.bytes.load()};
#else
  return {};
#endif
}

FieldStorageBytes fieldStorageBytes() noexcept {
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
  detail::checkExtents(Nx, Ny, Nz);
  if (residency == FieldResidency::Host) {
    impl_ = std::make_shared<detail::FieldImpl>();
    impl_->name = name;
    impl_->strides = contiguousFieldStrides({Nx, Ny, Nz});
    impl_->ptr = detail::ViewFor<T>::make(impl_->owner, name, size());
    impl_->accountPrimary(size() * sizeof(T));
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
  impl_->name = name;
  impl_->strides = contiguousFieldStrides({Nx, Ny, Nz});
  impl_->owner = std::make_shared<detail::DeviceStorage<T>>(name, size());
  impl_->residency = residency;
  impl_->accountPrimary(size() * sizeof(typename detail::DeviceStorage<T>::Native));
#else
  throw std::invalid_argument("Field: device residency requires ALOUETTE_WITH_GPU=ON");
#endif
}

template <typename T>
Field<T>::Field(const FieldBinding& binding)
    : Nx_(binding.extents[0]), Ny_(binding.extents[1]), Nz_(binding.extents[2]) {
  detail::checkExtents(Nx_, Ny_, Nz_);
  constexpr FieldScalarType expected_type =
      std::is_same_v<T, double> ? FieldScalarType::Float64
                                : FieldScalarType::ComplexFloat64;
  if (binding.scalar_type != expected_type) {
    throw std::invalid_argument("Field: binding scalar type does not match Field<T>");
  }
  if (binding.name.empty()) {
    throw std::invalid_argument("Field: borrowed field name must not be empty");
  }
  if (binding.residency != FieldResidency::Host) {
    throw std::invalid_argument(
        "Field: direct borrowed storage currently requires Host residency");
  }
  if (binding.synchronization != FieldSynchronization::None) {
    throw std::invalid_argument(
        "Field: explicit staging was requested but no staging path is attached");
  }
  validateBindingAccess(binding.access);
  for (const int offset : binding.offsets) {
    if (offset < 0) {
      throw std::invalid_argument("Field: binding offsets must be non-negative");
    }
  }
  if (!compatibleFieldStrides(binding.extents, binding.strides)) {
    throw std::invalid_argument(
        "Field: direct borrowed storage requires contiguous x-fastest strides");
  }
  const std::size_t count = fieldElementCount(binding.extents);
  if (count != 0 && binding.data == nullptr) {
    throw std::invalid_argument("Field: non-empty binding has a null data pointer");
  }
  validateBindingAlignment(binding.data, binding.scalar_type);
  impl_ = std::make_shared<detail::FieldImpl>(false);
  impl_->name = binding.name;
  impl_->ptr = const_cast<void*>(binding.data);
  impl_->lifetime = binding.lifetime;
  impl_->offsets = binding.offsets;
  impl_->strides = binding.strides;
  impl_->access = binding.access;
  impl_->synchronization = binding.synchronization;
  impl_->borrowed = true;
  impl_->writable = binding.access == FieldAccessMode::ReadWrite;
}

template <typename T>
void Field<T>::rebind(const FieldBinding& binding) {
  if (impl_ && shape3() != binding.extents) {
    throw std::invalid_argument("Field::rebind: local shapes differ");
  }
  if (impl_ && impl_->leased) {
    throw std::logic_error("Field::rebind: host staging lease is active");
  }
  if (impl_ && impl_->borrowed && impl_->offsets != binding.offsets) {
    throw std::invalid_argument(
        "Field::rebind: borrowed field offsets cannot change");
  }
  Field replacement(binding);
  *this = std::move(replacement);
}

template <typename T>
Field<T>::~Field() = default;

template <typename T>
std::size_t Field<T>::totalAllocations() {
  return detail::fieldTotalAllocations();
}

template <typename T>
std::size_t Field<T>::liveAllocations() {
  return detail::fieldLiveAllocations();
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
  copyFrom(other);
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
bool Field<T>::isBorrowed() const noexcept {
  return impl_ && impl_->borrowed;
}

template <typename T>
bool Field<T>::writable() const noexcept {
  return impl_ && impl_->writable;
}

template <typename T>
FieldAccessMode Field<T>::accessMode() const noexcept {
  return impl_ ? impl_->access : FieldAccessMode::ReadWrite;
}

template <typename T>
FieldSynchronization Field<T>::synchronization() const noexcept {
  return impl_ ? impl_->synchronization : FieldSynchronization::None;
}

template <typename T>
FieldScalarType Field<T>::scalarType() const noexcept {
  return std::is_same_v<T, double> ? FieldScalarType::Float64
                                   : FieldScalarType::ComplexFloat64;
}

template <typename T>
std::array<int, 3> Field<T>::offsets() const {
  if (!impl_) throw std::logic_error("Field::offsets: moved-from field");
  return impl_->offsets;
}

template <typename T>
std::array<std::ptrdiff_t, 3> Field<T>::strides() const {
  if (!impl_) throw std::logic_error("Field::strides: moved-from field");
  return impl_->strides;
}

template <typename T>
FieldBinding Field<T>::binding() {
  auto result = std::as_const(*this).binding();
  result.access = impl_->access;
  return result;
}

template <typename T>
FieldBinding Field<T>::binding() const {
  if (!impl_) throw std::logic_error("Field::binding: moved-from field");
  FieldBinding result;
  result.name = impl_->name;
  result.data = impl_->ptr;
  result.extents = shape3();
  result.offsets = impl_->offsets;
  result.strides = impl_->strides;
  result.scalar_type = scalarType();
  result.residency = residency();
  result.access = impl_->borrowed ? impl_->access : FieldAccessMode::ReadOnly;
  result.synchronization = impl_->synchronization;
  result.lifetime = impl_->lifetime;
  if (!result.lifetime) {
    // Keep an owning source allocation alive when its descriptor is reused.
    result.lifetime = impl_->owner;
  }
  return result;
}

template <typename T>
void Field<T>::copyFrom(const Field& other) {
  if (!impl_ || !other.impl_) {
    throw std::logic_error("Field::copyFrom: moved-from field");
  }
  if (impl_->leased || other.impl_->leased) {
    throw std::logic_error("Field::copyFrom: host staging lease is active");
  }
  if (shape3() != other.shape3()) {
    throw std::invalid_argument("Field::copyFrom: local shapes differ");
  }
  if (this == &other || size() == 0) return;
  checkHostWritable();
  const bool dst_host = residency() == FieldResidency::Host;
  const bool src_host = other.residency() == FieldResidency::Host;
  if (dst_host && src_host) {
    std::copy_n(other.data(), size(), data());
    return;
  }
#ifdef ALOUETTE_HAVE_GPU
  if (dst_host) {
    const auto& src = other.impl_->deviceStorage<T>();
    if (src.current == detail::Current::Device) {
      src.download(data());
    } else {
      std::copy_n(src.staging.data(), size(), data());
    }
  } else if (src_host) {
    auto& dst = impl_->deviceStorage<T>();
    dst.upload(other.data());
    dst.markDeviceWritten();
  } else {
    auto& src = other.impl_->deviceStorage<T>();
    auto& dst = impl_->deviceStorage<T>();
    src.ensureDevice();
    Kokkos::deep_copy(dst.device, src.device);
    detail::g_d2d.record(size() * sizeof(typename detail::DeviceStorage<T>::Native));
    dst.markDeviceWritten();
  }
#else
  throw std::logic_error("Field::copyFrom: unsupported device storage");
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
  impl_->deviceStorage<T>().publish(std::move(scratch_));
  impl_->leased = false;
  impl_.reset();
#else
  throw std::logic_error("Field: unsupported host edit");
#endif
}

template <typename T>
void Field<T>::requireCudaStaging() const {
  if (residency() != FieldResidency::Device) {
    throw std::logic_error("Field: host staging requires a device field");
  }
  if (impl_->leased) throw std::logic_error("Field: host staging lease is active");
}

template <typename T>
typename Field<T>::HostRead Field<T>::readHost() const {
  requireCudaStaging();
#ifdef ALOUETTE_HAVE_GPU
  auto& storage = impl_->deviceStorage<T>();
  storage.ensureHost();
  return HostRead(impl_, storage.staging);
#else
  throw std::logic_error("Field: unsupported host read");
#endif
}

template <typename T>
typename Field<T>::HostEdit Field<T>::editHost() {
  requireCudaStaging();
  checkHostWritable();
#ifdef ALOUETTE_HAVE_GPU
  auto& storage = impl_->deviceStorage<T>();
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
typename Field<T>::HostEdit Field<T>::overwriteHost() {
  requireCudaStaging();
  checkHostWritable();
  return HostEdit(impl_, std::vector<T>(size()));
}

template <typename T>
void Field<T>::releaseHostStaging() {
  if (!impl_) {
    throw std::logic_error("Field::releaseHostStaging: moved-from field");
  }
  if (impl_->leased) {
    throw std::logic_error("Field::releaseHostStaging: host staging lease is active");
  }
  if (residency() == FieldResidency::Host) return;
#ifdef ALOUETTE_HAVE_GPU
  auto& storage = impl_->deviceStorage<T>();
  if (storage.current == detail::Current::Host) {
    storage.ensureDevice();
  }
  storage.releaseStaging();
  storage.current = detail::Current::Device;
#endif
}

// Guards. Both are cheap (a predictable branch) and both exist because the
// failure they prevent is SILENT: a wrong element, or a device pointer
// dereferenced on the host.
template <typename T>
void Field<T>::checkHostAccessible() const {
  if (!impl_) {
    throw std::logic_error("Field: moved-from field has no storage");
  }
  if (residency() != FieldResidency::Host) {
    throw std::logic_error("Field: CUDA storage is not host-accessible; use an explicit copy");
  }
}

template <typename T>
void Field<T>::checkHostWritable() const {
  if (!impl_) {
    throw std::logic_error("Field: moved-from field has no storage");
  }
  if (!impl_->writable) {
    throw std::logic_error("Field: read-only binding does not permit mutation");
  }
}

template <typename T>
void Field<T>::require2d() const {
  if (Nz_ != 1) {
    throw std::logic_error(
        "Field::host(i, j): this field has Nz=" + std::to_string(Nz_) +
        ", so the 2-argument form would silently address the k = 0 plane. Use "
        "host(i, j, k) instead.");
  }
}

template <typename T>
T& Field<T>::host(int i, int j) {
  checkHostAccessible();
  checkHostWritable();
  require2d();
  return static_cast<T*>(impl_->ptr)[detail::linearIndex<T>(Nx_, Ny_, i, j, 0)];
}

template <typename T>
const T& Field<T>::host(int i, int j) const {
  checkHostAccessible();
  require2d();
  return static_cast<const T*>(impl_->ptr)[detail::linearIndex<T>(Nx_, Ny_, i,
                                                                   j, 0)];
}

template <typename T>
T& Field<T>::host(int i, int j, int k) {
  checkHostAccessible();
  checkHostWritable();
  return static_cast<T*>(impl_->ptr)[detail::linearIndex<T>(Nx_, Ny_, i, j, k)];
}

template <typename T>
const T& Field<T>::host(int i, int j, int k) const {
  checkHostAccessible();
  return static_cast<const T*>(impl_->ptr)[detail::linearIndex<T>(Nx_, Ny_, i,
                                                                   j, k)];
}

template <typename T>
void Field<T>::syncHost() { checkHostAccessible(); }

template <typename T>
void Field<T>::syncDevice() { checkHostAccessible(); }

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
  checkHostAccessible();
  checkHostWritable();
  return static_cast<T*>(impl_->ptr);
}

template <typename T>
const T* Field<T>::data() const {
  checkHostAccessible();
  return static_cast<const T*>(impl_->ptr);
}

// The guarded counterpart of data(): the same pointer on a host build, a clear
// error instead of a device pointer on a device build. This is the accessor the
// M8 Python binding goes through, so the guard is the tripwire that keeps the
// zero-copy numpy view from reading device memory once M7 lands.
template <typename T>
T* Field<T>::hostData() {
  return data();
}

template <typename T>
const T* Field<T>::hostData() const {
  return data();
}

// Only these two scalar types are needed across M0.
template class Field<double>;
template class Field<std::complex<double>>;

}  // namespace alouette
