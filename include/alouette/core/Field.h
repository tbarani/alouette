// SPDX-License-Identifier: GPL-3.0-or-later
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
FieldTransfers field_transfers() noexcept;

/// Live, process-wide Field payload bytes, excluding allocator and scratch overhead.
struct FieldStorageBytes {
  std::size_t host{};     ///< Primary Host field payloads.
  std::size_t device{};   ///< Primary CUDA field payloads.
  std::size_t staging{};  ///< Cached host mirrors for CUDA fields, including stale mirrors.
};

/// \return Current logical storage bytes; excludes leases and conversion scratch.
FieldStorageBytes field_storage_bytes() noexcept;

namespace detail {
struct FieldImpl;  // opaque; defined in Field.cxx
struct FieldAccess;
}  // namespace detail

/**
 * \brief An owning, named, 3D array of T with a backend-agnostic interface.
 *
 * Movable and deep-copyable. The element type is restricted to the two types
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

  /**
   * \brief Synchronously copy into existing storage without reallocating either field.
   * \param other Source field with the same local shape; residency may differ.
   * \throws std::invalid_argument On a shape mismatch.
   * \throws std::logic_error If either field is moved from.
   */
  void copy_from(const Field& other);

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
  HostRead read_host() const;
  /// \return An exclusive edit initialized from current values for a CUDA field.
  HostEdit edit_host();
  /// \return An exclusive zero-initialized edit without downloading old CUDA values.
  HostEdit overwrite_host();

  /**
   * \brief Release any cached host mirror for a device-resident field.
   *
   * Uploads pending host edits to device before freeing the mirror. No-op for
   * host-resident fields.
   * \throws std::logic_error If moved-from or a host staging lease is active.
   */
  void release_host_staging();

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
  void sync_host();
   /// Legacy synchronization hook; no-op for Host, refuses CUDA.
  void sync_device();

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
   * \throws std::logic_error On CUDA residency or a moved-from field.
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
   * \throws std::logic_error On CUDA residency or a moved-from field.
   * \see tests/test_field_contract.cxx (ctest `field.access_contract`)
   *      for the check on this contract.
   */
  T* host_data();
  /// \copydoc host_data()
  const T* host_data() const;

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
  static std::size_t total_allocations();
  /**
   * \brief Process-wide count of currently live Field backing stores.
   * \return The live allocation count.
   */
  static std::size_t live_allocations();

 private:
  friend struct detail::FieldAccess;
  /// Guard for the 2D accessor. See the warning on host(i, j).
  ///
  /// This is a programming error, not a recoverable condition -- but an
  /// `assert` would be compiled out in the Release build that is actually
  /// tested, which is the whole reason the hazard survived this long.
  void require_2d() const;

   /// Refuses CUDA and moved-from storage.
  void check_host_accessible() const;
  void require_cuda_staging() const;

  int Nx_{0};
  int Ny_{0};
  int Nz_{1};
  std::shared_ptr<detail::FieldImpl> impl_;
};

}  // namespace alouette
