// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file SlabHalo2D.h
 * \brief Non-wrapping y-slab halo view and packed multi-component exchanger.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/BoundaryGrid.h"

#include <cstddef>
#include <span>
#include <vector>

namespace alouette::core {

/**
 * \brief Non-owning view of a local `(nx, local_ny)` x-fastest slab plus its
 *        two neighbouring y-halo rows (`below` and `above`).
 *
 * The interior pointer is never copied by halo exchange; `below` and `above`
 * point to external row buffers of length `nx` (zero-filled at physical ends).
 */
struct SlabHaloView {
  /// Non-owning pointer to this rank's contiguous `(nx, local_ny)` interior.
  const double* interior = nullptr;
  /// Non-owning pointer to the row `j = -1` from the rank below (length `nx`).
  const double* below = nullptr;
  /// Non-owning pointer to the row `j = local_ny` from the rank above (length `nx`).
  const double* above = nullptr;
  /// Number of columns along the fast axis.
  int nx = 0;
  /// Number of local rows along the slow axis.
  int local_ny = 0;

  /**
   * \brief Return a pointer to local row `j` (`0 <= j < local_ny`).
   * \param j Local row index.
   * \return Pointer to the start of row `j` in `interior`.
   */
  const double* row_ptr(int j) const noexcept {
    return interior + static_cast<std::size_t>(nx) * static_cast<std::size_t>(j);
  }

  /**
   * \brief Return a pointer to the row immediately below local row `j`.
   * \param j Local row index (`0 <= j < local_ny`).
   * \return `row_ptr(j - 1)` when `j > 0`, otherwise `below`.
   */
  const double* below_row(int j) const noexcept {
    return (j > 0) ? row_ptr(j - 1) : below;
  }

  /**
   * \brief Return a pointer to the row immediately above local row `j`.
   * \param j Local row index (`0 <= j < local_ny`).
   * \return `row_ptr(j + 1)` when `j + 1 < local_ny`, otherwise `above`.
   */
  const double* above_row(int j) const noexcept {
    return (j + 1 < local_ny) ? row_ptr(j + 1) : above;
  }
};

/**
 * \brief Owning pair of y-halo row buffers paired with a non-owning interior pointer.
 */
struct SlabHaloBuffer {
  /// Received row immediately below `j = 0` (length `nx`, zero at global `y = 0`).
  std::vector<double> below;
  /// Received row immediately above `j = local_ny - 1` (length `nx`, zero at global `y = ny - 1`).
  std::vector<double> above;
  /// Non-owning pointer to the local `(nx, local_ny)` interior slab.
  const double* interior = nullptr;
  /// Number of columns along the fast axis.
  int nx = 0;
  /// Number of local rows along the slow axis.
  int local_ny = 0;

  /**
   * \brief Create a non-owning view referencing these halo buffers and `interior`.
   * \return A `SlabHaloView` pointing into `interior`, `below`, and `above`.
   */
  SlabHaloView view() const noexcept {
    return SlabHaloView{interior, below.data(), above.data(), nx, local_ny};
  }
};

/**
 * \brief Reusable non-wrapping 2D y-slab halo exchanger for 1..K fields at once.
 *
 * Uses directed `MPI_Sendrecv` shifts with `MPI_PROC_NULL` at physical ends
 * (`rank == 0` and `rank == size - 1`) and packs multiple components into one
 * message per direction using reusable staging buffers.
 */
class SlabHaloExchanger2D {
 public:
  /**
   * \brief Construct an exchanger for a `BoundaryGrid`'s physical row layout.
   * \param grid Distributed 2D rectangle defining `nx`, `local_ny`, rank, size, and comm.
   */
  explicit SlabHaloExchanger2D(const BoundaryGrid& grid);

  /**
   * \brief Exchange y-halos for a single local slab using internal reusable buffers.
   * \param interior Non-owning pointer to `nx * local_ny` doubles (x-fastest).
   * \return A `SlabHaloView` valid until the next single/multi `exchange` call on this exchanger.
   */
  SlabHaloView exchange(const double* interior) const;

  /**
   * \brief Exchange y-halos for `K` local slabs in one packed `MPI_Sendrecv` pair.
   * \param interiors Span of `K` non-owning interior slab pointers.
   * \param views     Output vector resized to `K`, populated with views into internal buffers.
   */
  void exchange(std::span<const double* const> interiors,
                std::vector<SlabHaloView>& views) const;

  /**
   * \brief Exchange y-halos for a single slab into a caller-owned `SlabHaloBuffer`.
   * \param interior Non-owning pointer to `nx * local_ny` doubles.
   * \param out      Caller-owned halo buffer resized/populated in place.
   */
  void exchange_into(const double* interior, SlabHaloBuffer& out) const;

  /**
   * \brief Exchange y-halos for `K` slabs in one packed `MPI_Sendrecv` pair into caller buffers.
   * \param interiors Span of `K` non-owning interior slab pointers.
   * \param outputs   Span of `K` non-null caller-owned `SlabHaloBuffer*` destinations.
   */
  void exchange_into(std::span<const double* const> interiors,
                     std::span<SlabHaloBuffer* const> outputs) const;

  /// \return Fast-axis cell count `nx`.
  int nx() const noexcept { return nx_; }
  /// \return Local slow-axis row count `local_ny`.
  int local_ny() const noexcept { return local_ny_; }

 private:
  int nx_ = 0;
  int local_ny_ = 0;
  int rank_ = 0;
  int size_ = 1;
  void* mpi_comm_ = nullptr;
  mutable std::vector<SlabHaloBuffer> buffers_;
  mutable std::vector<double> send_buf_;
  mutable std::vector<double> recv_buf_;
};

}  // namespace alouette::core
