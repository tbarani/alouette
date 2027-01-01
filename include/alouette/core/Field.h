// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file Field.h
 * \brief A named field of T (double or std::complex<double>) with a
 *        backend-free public surface.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Runtime.h"

#include <array>
#include <complex>
#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace alouette {

/// Primary memory location; ordinary Fields default to Host.
enum class FieldResidency {
  Host,    ///< Host memory (Kokkos::HostSpace).
  Device,  ///< Device memory (Kokkos::DefaultExecutionSpace::memory_space).
  Cuda = Device,  ///< Compatibility alias for FieldResidency::Device.
};

/// Scalar representation declared by an external field buffer.
enum class FieldScalarType {
  Float64,
  ComplexFloat64,
};

/// Permissions declared by an external field buffer.
enum class FieldAccessMode {
  ReadOnly,
  ReadWrite,
};

/// Synchronization requested for an external field buffer.
///
/// `None` means the caller synchronizes the buffer around execution. The other
/// values are explicit staging requests; direct borrowed fields refuse them
/// rather than hiding a full-field copy inside an execution call.
enum class FieldSynchronization {
  None,
  HostToDevice,
  DeviceToHost,
  Bidirectional,
};

/**
 * \brief Description of a caller-provided field buffer.
 *
 * `data` points to the first logical local element. `offsets` are global grid
 * indices of that element, and `strides` are measured in elements along the
 * fast, middle, and slow axes. An empty `lifetime` denotes a caller-owned
 * buffer that must outlive every Field using the binding; a non-empty token is
 * retained by the Field and keeps the referenced allocation alive.
 *
 * `ReadWrite` is an explicit caller assertion that `data` points to non-const,
 * writable storage of the declared scalar type, with sufficient size and
 * alignment. Passing a truly const object with `ReadWrite` is invalid even
 * though the type-erased pointer is accepted as `const void*`.
 */
struct FieldBinding {
  std::string name{};                           ///< Semantic field name.
  const void* data{nullptr};                    ///< Pointer to first logical element.
  std::array<int, 3> extents{0, 0, 0};          ///< Local extents along x, y, z.
  std::array<int, 3> offsets{0, 0, 0};          ///< Global indices of first local element.
  std::array<std::ptrdiff_t, 3> strides{1, 0, 0};  ///< Element strides along x, y, z.
  FieldScalarType scalar_type{FieldScalarType::Float64};  ///< Element scalar type.
  FieldResidency residency{FieldResidency::Host};  ///< Memory residency of `data`.
  FieldAccessMode access{FieldAccessMode::ReadOnly};  ///< Caller-declared access permission.
  FieldSynchronization synchronization{FieldSynchronization::None};  ///< Explicit sync mode.
  std::shared_ptr<const void> lifetime{};       ///< Optional shared ownership token.

  /**
   * \brief Describe a contiguous Host buffer with x-fastest element order.
   * \param name Semantic field name.
   * \param data First logical element; may be null only for an empty slab.
   * \param extents Local extents along the three axes.
   * \param offsets Global indices of the first local element.
   * \param access Declared permission; defaults to ReadOnly. ReadWrite requires
   *        the caller to guarantee mutable, non-const storage.
   * \param scalar_type Element representation.
   * \param lifetime Optional shared ownership token retained by the Field.
   * \return A binding with canonical contiguous strides and no implicit staging.
   * \throws std::invalid_argument On invalid access, misaligned data, or invalid extents.
   */
  static FieldBinding contiguous(
      std::string name, const void* data, std::array<int, 3> extents,
      std::array<int, 3> offsets = {0, 0, 0},
      FieldAccessMode access = FieldAccessMode::ReadOnly,
      FieldScalarType scalar_type = FieldScalarType::Float64,
      std::shared_ptr<const void> lifetime = {});
};

/// \brief Copies and bytes performed while satisfying external bindings.
struct FieldBindingReport {
  std::size_t direct_fields{0};   ///< Fields used without a full-field copy.
  std::size_t staged_fields{0};   ///< Fields using an explicit staging path.
  std::size_t copy_calls{0};      ///< Full-field copy operations performed.
  std::size_t bytes_staged{0};    ///< Bytes copied into or out of staging.
};

/**
 * \brief Return canonical x-fastest strides for local extents.
 * \param extents Local extents along the three axes.
 * \return Strides `{1, Nx, Nx*Ny}` in elements.
 * \throws std::invalid_argument On negative extents or size overflow.
 */
std::array<std::ptrdiff_t, 3> contiguousFieldStrides(
    const std::array<int, 3>& extents);

/**
 * \brief Check strides for a direct contiguous x-fastest field.
 *
 * Strides on axes with extent zero or one are ignored because those axes have
 * no nonzero index; an empty slab ignores all strides. Every other axis must
 * have its canonical contiguous stride.
 *
 * \param extents Local extents along the three axes.
 * \param strides Candidate element strides along the three axes.
 * \return True when the layout is directly addressable without staging.
 * \throws std::invalid_argument On negative extents or size overflow.
 */
bool compatibleFieldStrides(
    const std::array<int, 3>& extents,
    const std::array<std::ptrdiff_t, 3>& strides);

/**
 * \brief Return the number of elements in a local slab.
 * \param extents Local extents along the three axes.
 * \return Product of the extents.
 * \throws std::invalid_argument On negative extents or size overflow.
 */
std::size_t fieldElementCount(const std::array<int, 3>& extents);

/// Process-wide counts of explicit Field transfers; zero-size copies are excluded.
struct FieldTransfers {
  std::size_t host_to_device_calls{};  ///< Completed host-to-device copies.
  std::size_t host_to_device_bytes{};  ///< Bytes copied to device from host.
  std::size_t device_to_host_calls{};  ///< Completed device-to-host copies.
  std::size_t device_to_host_bytes{};  ///< Bytes copied to host from device.
  std::size_t device_to_device_calls{};  ///< Completed device-to-device copies.
  std::size_t device_to_device_bytes{};  ///< Bytes copied between device buffers.
};

/// \return Transfer counters for explicit Field copies and staging, not backend traffic.
FieldTransfers fieldTransfers() noexcept;

/// Live, process-wide Field payload bytes, excluding allocator and scratch overhead.
struct FieldStorageBytes {
  std::size_t host{};     ///< Primary Host field payloads.
  std::size_t device{};   ///< Primary CUDA field payloads.
  std::size_t staging{};  ///< Cached host mirrors for CUDA fields, including stale mirrors.
};

/// \return Current logical storage bytes; excludes leases and conversion scratch.
FieldStorageBytes fieldStorageBytes() noexcept;

namespace detail {
struct FieldImpl;  // opaque; defined in Field.cxx
struct FieldAccess;
}  // namespace detail

/**
 * \brief A named, 3D array of T with a backend-agnostic interface.
 *
 * Fields own their payload by default and can alternatively borrow a validated
 * external buffer. Movable and deep-copyable; copying a borrowed Field makes an
 * owning deep copy. The element type is restricted to the two types
 * the FFT layer can carry, which is enforced by explicit instantiation in
 * Field.cxx rather than by a static assertion.
 * Legacy constructors remain host-resident, including CUDA-capable builds.
 *
 * \tparam T Element type: `double` or `std::complex<double>`.
 */
template <typename T>
class Field {
 public:
  /**
   * \brief Allocate a 2D field: a single plane in z (Nz = 1).
   * \param name Label used for backend debugging output.
   * \param Nx   Extent along the fast/contiguous axis.
   * \param Ny   Extent along the slow axis.
   * \throws std::invalid_argument If any extent is not positive.
   */
  Field(const std::string& name, int Nx, int Ny);

  /**
   * \brief Allocate a 3D field.
   * \param name Label used for backend debugging output.
   * \param Nx   Extent along the fast/contiguous axis.
   * \param Ny   Extent along the middle axis.
   * \param Nz   Extent along the slow axis.
   * \throws std::invalid_argument If any extent is not positive.
   */
  Field(const std::string& name, int Nx, int Ny, int Nz);

  /**
   * \brief Allocate zero-initialized storage at the requested residency.
   * \param name Label used for backend debugging output.
   * \param Nx Extent along the fast axis.
   * \param Ny Extent along the middle axis.
   * \param Nz Extent along the slow axis.
   * \param residency Primary memory location; CUDA requires a CUDA-capable build.
   * \throws std::invalid_argument On negative extents or unsupported residency.
   */
  Field(const std::string& name, int Nx, int Ny, int Nz, FieldResidency residency);

  /**
   * \brief Borrow a compatible external buffer without allocating a payload.
   * \param binding Buffer description; direct borrowing currently supports
   *        contiguous Host storage with `FieldSynchronization::None`.
   * \throws std::invalid_argument On an unsupported or inconsistent description.
   */
  explicit Field(const FieldBinding& binding);

  /// \brief Construct a borrowed Field from `binding`.
  /// \param binding Buffer description to borrow.
  /// \return A non-owning Field retaining any supplied lifetime token.
  static Field borrow(const FieldBinding& binding) { return Field(binding); }

  /**
   * \brief Replace Field storage with a compatible borrowed buffer.
   * \param binding New buffer description with matching extents. A field
   * already borrowing a slab also requires matching global offsets.
   * \throws std::invalid_argument On an incompatible description or geometry.
   */
  void rebind(const FieldBinding& binding);

  ~Field();

  /// \brief Move construction: the source is left empty.
  /// \param other The field to move from.
  Field(Field&& other) noexcept;
  /**
   * \brief Move assignment: the source is left empty.
   * \param other The field to move from.
   * \return `*this`.
   */
  Field& operator=(Field&& other) noexcept;

  /**
   * \brief Deep copy: the destination gets its own storage.
   * \param other The field to copy.
   */
  Field(const Field& other);
  /**
   * \brief Deep copy: the destination gets its own storage.
   * \param other The field to copy.
   * \return `*this`.
   */
  Field& operator=(const Field& other);

  /// \return The primary memory location (Host for a moved-from field).
  FieldResidency residency() const noexcept;

  /// \return True when this Field aliases caller-provided storage.
  bool isBorrowed() const noexcept;
  /// \return True when mutable access is permitted by the binding.
  bool writable() const noexcept;
  /// \return Declared access mode (ReadWrite for owning and moved-from Fields).
  FieldAccessMode accessMode() const noexcept;
  /// \return Declared synchronization mode.
  FieldSynchronization synchronization() const noexcept;
  /// \return Scalar representation of this Field.
  FieldScalarType scalarType() const noexcept;
  /// \return Global offsets of the first local element.
  /// \throws std::logic_error If the Field is moved from.
  std::array<int, 3> offsets() const;
  /// \return Element strides along the three axes.
  /// \throws std::logic_error If the Field is moved from.
  std::array<std::ptrdiff_t, 3> strides() const;
  /// \return A descriptor preserving access to the same storage, not a copy.
  /// \throws std::logic_error If the Field is moved from.
  FieldBinding binding();
  /// \return A read-only view of owned storage. Borrowed descriptors retain
  /// the caller's explicit access mode for rebinding canonical solver slots.
  /// \throws std::logic_error If the Field is moved from.
  FieldBinding binding() const;

  /**
   * \brief Synchronously copy into existing storage without reallocating either field.
   * \param other Source field with the same local shape; residency may differ.
   * \throws std::invalid_argument On a shape mismatch.
   * \throws std::logic_error If either field is moved from.
   */
  void copyFrom(const Field& other);

  /// Exclusive scoped read of CUDA host staging. The span expires with the lease.
  /// Leases borrow an allocation, not a Field handle; release before Runtime finalization.
  class HostRead {
   public:
    ~HostRead();
    HostRead(const HostRead&) = delete;
    HostRead& operator=(const HostRead&) = delete;
    /// \return Read-only staged values in local storage order.
    std::span<const T> values() const noexcept { return values_; }

   private:
    friend class Field;
    HostRead(std::shared_ptr<detail::FieldImpl> impl, std::span<const T> values);
    std::shared_ptr<detail::FieldImpl> impl_;
    std::span<const T> values_;
  };

  /// Exclusive transactional host edit. Destruction without commit discards it.
  /// The edit follows its allocation through moves. Replacing the last handle
  /// does not redirect a pending commit to the replacement. Commit first if
  /// the result must remain accessible through that handle.
  class HostEdit {
   public:
    ~HostEdit();
    HostEdit(const HostEdit&) = delete;
    HostEdit& operator=(const HostEdit&) = delete;
    /// \return Scratch values; the span expires on commit or destruction.
    std::span<T> values();
    /// Publish edits and release the lease. A second commit is refused.
    void commit();

   private:
    friend class Field;
    HostEdit(std::shared_ptr<detail::FieldImpl> impl, std::vector<T> scratch);
    std::shared_ptr<detail::FieldImpl> impl_;
    std::vector<T> scratch_;
  };

  /// \return A scoped read of current values for a CUDA field.
  HostRead readHost() const;
  /// \return An exclusive edit initialized from current values for a CUDA field.
  HostEdit editHost();
  /// \return An exclusive zero-initialized edit without downloading old CUDA values.
  HostEdit overwriteHost();

  /**
   * \brief Release any cached host mirror for a device-resident field.
   *
   * Uploads pending host edits to device before freeing the mirror. No-op for
   * host-resident fields.
   * \throws std::logic_error If moved-from or a host staging lease is active.
   */
  void releaseHostStaging();

  /**
   * \brief Element access on host storage, 2D form.
   *
   * Row-major usage is `for k: for j: for i: host(i, j, k)` (i is the
   * fast/contiguous axis).
   *
   * \warning This is the 2D accessor and is GUARDED. On a field with Nz > 1 it
   *          would silently address the k = 0 plane, so it throws rather than
   *          handing out a wrong element. Use host(i, j, k) for anything 3D.
   * \param i Index along the fast axis.
   * \param j Index along the slow axis.
   * \return A reference into this rank's local storage.
   * \throws std::logic_error If Nz != 1, or if the storage is not
   *         host-accessible (see the host/device contract above).
   */
  T& host(int i, int j);
  /// \copydoc host(int,int)
  const T& host(int i, int j) const;

  /**
   * \brief Element access on host storage, 3D form.
   * \param i Index along the fast axis.
   * \param j Index along the middle axis.
   * \param k Index along the slow axis.
   * \return A reference into this rank's local storage.
   * \throws std::logic_error If the storage is not host-accessible.
   */
  T& host(int i, int j, int k);
  /// \copydoc host(int,int,int)
  const T& host(int i, int j, int k) const;

   /// Legacy synchronization hook; no-op for Host, refuses CUDA.
  void syncHost();
   /// Legacy synchronization hook; no-op for Host, refuses CUDA.
  void syncDevice();

  /**
   * \brief Extent along one axis.
   * \param dim 0 (fast), 1 (middle) or 2 (slow).
   * \return The LOCAL extent, which for a distributed field is this rank's
   *         slab and not the global grid.
   */
  int extent(int dim) const;

  /**
   * \brief Raw contiguous host storage.
   *
   * \warning Implementation detail: use only for FFT plumbing and I/O inside
   *          `alouette::*`. Use explicit copies for CUDA fields.
   * \return Pointer to the first element.
   * \throws std::logic_error On CUDA residency, a moved-from field, or a
   *         read-only binding. This mutable overload is intentionally not noexcept.
   */
  T* data();
  /// \copydoc data()
  const T* data() const;

  /**
   * \brief Raw contiguous storage, restricted to host-side consumers.
   *
   * Like data(), this applies the same refusal as host(), so it never hands
   * out a device pointer. The M8 Python binding uses it for live zero-copy views.
   *
   * \return Pointer to the first element, valid on the host.
   * \throws std::logic_error On CUDA residency, a moved-from field, or a
   *         read-only binding. This mutable overload is intentionally not noexcept.
   * \see tests/test_field_contract.cxx (ctest `field.access_contract`)
   *      for the check on this contract.
   */
  T* hostData();
  /// \copydoc hostData()
  const T* hostData() const;

  /**
   * \brief Shape introspection for backend plumbing.
   * \return The local extents as (Nx, Ny).
   */
  std::array<int, 2> shape() const { return {Nx_, Ny_}; }
  /**
   * \brief Shape introspection for backend plumbing.
   * \return The local extents as (Nx, Ny, Nz).
   */
  std::array<int, 3> shape3() const { return {Nx_, Ny_, Nz_}; }

  /**
   * \brief Number of stored elements.
   * \return The local element count, Nx*Ny*Nz.
   */
  std::size_t size() const {
    return static_cast<std::size_t>(Nx_) * static_cast<std::size_t>(Ny_) *
           static_cast<std::size_t>(Nz_);
  }

  /**
   * \brief Process-wide count of Field backing-store allocations since start.
   *
   * Instrumentation for allocation gates (for example "no full-slab
   * allocation after warm-up"), not a performance metric. The count is
   * process-wide across both element types and increments once per backing
   * store; a move transfers the store and does not increment it. A deep copy
   * allocates a new store and does.
   *
   * \return The total number of Field backing-store allocations.
   */
  static std::size_t totalAllocations();
  /**
   * \brief Process-wide count of currently live Field backing stores.
   * \return The live allocation count.
   */
  static std::size_t liveAllocations();

 private:
  friend struct detail::FieldAccess;
  /// Guard for the 2D accessor. See the warning on host(i, j).
  ///
  /// This is a programming error, not a recoverable condition -- but an
  /// `assert` would be compiled out in the Release build that is actually
  /// tested, which is the whole reason the hazard survived this long.
  void require2d() const;

   /// Refuses CUDA and moved-from storage.
  void checkHostAccessible() const;
  /// Refuses mutation through a read-only binding.
  void checkHostWritable() const;
  void requireCudaStaging() const;

  int Nx_{0};
  int Ny_{0};
  int Nz_{1};
  std::shared_ptr<detail::FieldImpl> impl_;
};

}  // namespace alouette
