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
#include <string>

namespace alouette {

namespace detail {
struct FieldImpl;  // opaque; defined in Field.cxx
}  // namespace detail

/**
 * \brief An owning, named, 3D array of T with a backend-agnostic interface.
 *
 * Movable and deep-copyable. The element type is restricted to the two types
 * the FFT layer can carry, which is enforced by explicit instantiation in
 * Field.cxx rather than by a static assertion.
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

  ~Field();

  /// Move construction: the source is left empty.
  Field(Field&&) noexcept;
  /**
   * \brief Move assignment: the source is left empty.
   * \return `*this`.
   */
  Field& operator=(Field&&) noexcept;

  /**
   * \brief Deep copy: the destination gets its own storage.
   * \param other The field to copy.
   */
  Field(const Field&);
  /**
   * \brief Deep copy: the destination gets its own storage.
   * \param other The field to copy.
   * \return `*this`.
   */
  Field& operator=(const Field&);

  /**
   * \brief Element access on the host mirror, 2D form.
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
   * \brief Element access on the host mirror, 3D form.
   * \param i Index along the fast axis.
   * \param j Index along the middle axis.
   * \param k Index along the slow axis.
   * \return A reference into this rank's local storage.
   * \throws std::logic_error If the storage is not host-accessible.
   */
  T& host(int i, int j, int k);
  /// \copydoc host(int,int,int)
  const T& host(int i, int j, int k) const;

  /// Mirror to the host. No-op on a CPU build (see the contract above).
  void sync_host();
  /// Mirror to the device. No-op on a CPU build (see the contract above).
  void sync_device();

  /**
   * \brief Extent along one axis.
   * \param dim 0 (fast), 1 (middle) or 2 (slow).
   * \return The LOCAL extent, which for a distributed field is this rank's
   *         slab and not the global grid.
   */
  int extent(int dim) const;

  /**
   * \brief Raw contiguous storage.
   *
   * \warning Implementation detail: use only for FFT plumbing and I/O inside
   *          `alouette::*`. On a device build this is a device pointer.
   * \return Pointer to the first element.
   */
  T* data();
  /// \copydoc data()
  const T* data() const;

  /**
   * \brief Raw contiguous storage, restricted to host-side consumers.
   *
   * This is the safe, host-mirror-only counterpart of data(). It applies the
   * same refusal host() does (`check_host_accessible`), so it can never hand
   * out a device pointer. The M8 Python binding uses it to expose this rank's
   * slab to numpy as a zero-copy view: written against data() it would work on
   * this CPU build and then silently leak a device pointer on the M7 build,
   * whereas against host_data() a device build throws and the binding reports
   * a clear error. On this CPU build the guard does not fire and host_data()
   * is exactly data(); the refusal path is not exercised here because there is
   * no GPU on this box.
   *
   * \return Pointer to the first element, valid on the host.
   * \throws std::logic_error If the storage is not host-accessible.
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
  /// Guard for the 2D accessor. See the warning on host(i, j).
  ///
  /// This is a programming error, not a recoverable condition -- but an
  /// `assert` would be compiled out in the Release build that is actually
  /// tested, which is the whole reason the hazard survived this long.
  void require_2d() const;

  /// Refuses to hand out a host reference to storage that is not host memory.
  ///
  /// On this CPU build it never fires; on a device build it turns what would be
  /// a device-pointer dereference on the host into a clear error.
  void check_host_accessible() const;

  int Nx_{0};
  int Ny_{0};
  int Nz_{1};
  std::unique_ptr<detail::FieldImpl> impl_;
};

}  // namespace alouette
