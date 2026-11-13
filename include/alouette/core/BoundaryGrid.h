// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryGrid.h
 * \brief BoundaryGrid: the cell-centred 2D rectangle of the mixed-boundary
 *        path, with the row (physical) and column (coefficient) rank layouts.
 * \author Tommaso Barani
 */
#pragma once

namespace alouette {
namespace core {

/**
 * \brief A cell-centred 2D rectangle, its geometry, and the two rank layouts
 *        the mixed-boundary path needs.
 *
 * WHY THIS IS NOT A `SpectralGrid`. `SpectralGrid` samples POINTS of a
 * periodic box and carries FFT-ordered wavenumbers; this grid holds CELLS of
 * a rectangle whose faces carry boundary conditions, and its modes are the
 * cosine/sine indices of `fft::RealTransform`, whose meaning depends on the
 * cell-centred placement below. The two coordinate systems must not be
 * confused, so they are not shared (docs/HANDOFF_NONPERIODIC_BC.md section 4).
 *
 * \verbatim
 *   Geometry (cell-centred, x fastest):
 *     hx = Lx / Nx,   hy = Ly / Ny
 *     x_i = x_origin + (i + 1/2) hx,   i = 0 .. Nx-1     (cell CENTRES)
 *     y_j = y_origin + (j + 1/2) hy,   j = 0 .. Ny-1
 *   The boundary data live on the FACES at x = x_origin, x_origin + Lx and
 *   y = y_origin, y_origin + Ly, i.e. half a cell outside the samples.
 * \endverbatim
 *
 * \verbatim
 *   Layout 1, the ROW (physical) layout:  rank r owns the contiguous global
 *     rows [y0_r, y0_r + ny_r), with ALL Nx columns. This is where the fields
 *     live and where the finite-volume stencil works.
 *   Layout 2, the COLUMN (coefficient) layout: rank r owns the contiguous
 *     global columns [x0_r, x0_r + nx_r), with ALL Ny rows. This is the layout
 *     the distributed real transform needs to transform whole lines.
 *   Both are contiguous block partitions: the first rem = N % size ranks get
 *   floor(N/size) + 1, the rest floor(N/size). Neither wraps: rank 0 has no
 *   neighbour below and the last rank none above, which is what makes a
 *   boundary row a boundary row instead of a periodic wrap.
 * \endverbatim
 *
 * The v1 rank ceiling is `size <= min(Nx, Ny)`: a block partition of rows (or
 * of columns) over more ranks than there are rows (columns) would hand a rank
 * an empty block, and an empty block is not a transformable rank
 * (docs/HEFFTE_LIMITATION.md records the same hazard in the periodic path).
 * The refusal is decided from GLOBAL inputs that every rank evaluates
 * identically, so a plain `throw` is already uniform: no
 * `core::collective_failure` is needed for it.
 */
class BoundaryGrid {
 public:
  /**
   * \brief Build the rectangle and its two rank layouts.
   *
   * \param nx       Global cell count along the fast axis (>= 1).
   * \param ny       Global cell count along the slow axis (>= 1).
   * \param lx       Domain length along the fast axis (> 0, finite).
   * \param ly       Domain length along the slow axis (> 0, finite).
   * \param mpi_comm The communicator to distribute over (the house's opaque
   *                 `void*`; must not be null).
   * \param x_origin Coordinate of the left face.
   * \param y_origin Coordinate of the bottom face.
   * \throws std::invalid_argument On a non-positive or non-finite extent or
   *         length, on a null communicator, or on `size > min(nx, ny)`.
   */
  BoundaryGrid(int nx, int ny, double lx, double ly, void* mpi_comm,
               double x_origin = 0.0, double y_origin = 0.0);

  /// Global cell count along the fast axis.
  /// \return `nx_`.
  int nx() const { return nx_; }
  /// Global cell count along the slow axis.
  /// \return `ny_`.
  int ny() const { return ny_; }
  /// Total number of cells in the box, in the form the reductions and means use.
  /// \return `nx * ny`, as a double.
  double global_cell_count() const;

  /// Domain length along the fast axis.
  /// \return `lx_`.
  double lx() const { return lx_; }
  /// Domain length along the slow axis.
  /// \return `ly_`.
  double ly() const { return ly_; }
  /// Cell size along the fast axis.
  /// \return `lx / nx`, i.e. `hx_`.
  double hx() const { return hx_; }
  /// Cell size along the slow axis.
  /// \return `ly / ny`, i.e. `hy_`.
  double hy() const { return hy_; }
  /// Cell measure `hx * hy` (in 2D: per unit out-of-plane depth).
  /// \return `hx * hy`.
  double cell_measure() const;
  /// Left face coordinate.
  /// \return `x0_`, the coordinate of the left face.
  double x_origin() const { return x0_; }
  /// Bottom face coordinate.
  /// \return `y0_`, the coordinate of the bottom face.
  double y_origin() const { return y0_; }

  /**
   * \brief Coordinate of a cell centre along the fast axis.
   * \param i GLOBAL cell index, `0 <= i < nx()`.
   * \return `x_origin + (i + 1/2) hx`.
   * \throws std::out_of_range If `i` is not a global cell index.
   */
  double x_center(int i) const;
  /**
   * \brief Coordinate of a cell centre along the slow axis.
   * \param j GLOBAL cell index, `0 <= j < ny()`.
   * \return `y_origin + (j + 1/2) hy`.
   * \throws std::out_of_range If `j` is not a global cell index.
   */
  double y_center(int j) const;

  /// Rank of this process on the grid's communicator.
  /// \return The rank on `communicator()`.
  int rank() const { return rank_; }
  /// Number of ranks the grid is distributed over.
  /// \return The number of ranks on `communicator()`.
  int size() const { return size_; }
  /// The communicator (opaque `void*`), for every collective this grid's
  /// users perform.
  /// \return The pointer passed to the constructor, as an opaque `void*`.
  void* communicator() const { return mpi_comm_; }

  /// First GLOBAL row this rank owns (its own `j = 0`).
  /// \return `local_y0_`.
  int local_y0() const { return local_y0_; }
  /// Number of rows this rank owns.
  /// \return `local_ny_`.
  int local_ny() const { return local_ny_; }
  /// First GLOBAL column this rank owns in the column layout (its own `p = 0`).
  /// \return `local_x0_`.
  int local_x0() const { return local_x0_; }
  /// Number of columns this rank owns in the column layout.
  /// \return `local_nx_`.
  int local_nx() const { return local_nx_; }

  /**
   * \brief Cell count of one rank's contiguous block (the shared partition).
   *
   * The single definition of the block rule, used by the grid, by the
   * transform's transposes and by the tests, so the three cannot disagree.
   *
   * \param n    Total count to partition.
   * \param size Rank count (>= 1).
   * \param rank Rank to measure, `0 <= rank < size`.
   * \return `n / size + (rank < n % size ? 1 : 0)`.
   */
  static int block_count(int n, int size, int rank);
  /**
   * \brief First index of one rank's contiguous block (the shared partition).
   * \param n    Total count to partition.
   * \param size Rank count (>= 1).
   * \param rank Rank to measure, `0 <= rank < size`.
   * \return The sum of `block_count` over the ranks below `rank`.
   */
  static int block_start(int n, int size, int rank);

 private:
  int nx_;
  int ny_;
  double lx_;
  double ly_;
  double hx_;
  double hy_;
  double x0_;
  double y0_;
  void* mpi_comm_;
  int rank_ = 0;
  int size_ = 1;
  int local_y0_ = 0;
  int local_ny_ = 0;
  int local_x0_ = 0;
  int local_nx_ = 0;
};

}  // namespace core
}  // namespace alouette
