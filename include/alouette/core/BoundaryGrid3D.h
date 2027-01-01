// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryGrid3D.h
 * \brief Cell-centred 3D Cartesian box with non-wrapping z-slab MPI partition.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/BoundaryFaces.h"

namespace alouette::core {

/**
 * \brief Six-face boundary configuration for the 3D Cartesian FV prototype.
 *
 * Both faces of each axis share one `FaceKind` (`Insulated` or `Dirichlet`).
 * Prescribed values on an `Insulated` axis must be `0.0`.
 */
struct BoundaryData3D {
  FaceKind x_faces{FaceKind::Insulated};  ///< Kind for xmin (`left`) and xmax (`right`).
  FaceKind y_faces{FaceKind::Insulated};  ///< Kind for ymin (`south`) and ymax (`north`).
  FaceKind z_faces{FaceKind::Insulated};  ///< Kind for zmin (`bottom`) and zmax (`top`).
  double left{0.0};    ///< Prescribed value at `x = x_origin` (face 4).
  double right{0.0};   ///< Prescribed value at `x = x_origin + Lx` (face 5).
  double south{0.0};   ///< Prescribed value at `y = y_origin` (face 2).
  double north{0.0};   ///< Prescribed value at `y = y_origin + Ly` (face 3).
  double bottom{0.0};  ///< Prescribed value at `z = z_origin` (face 0).
  double top{0.0};     ///< Prescribed value at `z = z_origin + Lz` (face 1).
};

/**
 * \brief Cell-centred 3D Cartesian box partitioned by contiguous z-slabs.
 *
 * Memory layout is x-fastest, y-middle, z-slowest (`(k * ny + j) * nx + i`).
 * Rank ceiling is `size <= nz`, ensuring every rank owns at least one plane
 * (`local_nz >= 1`). One-cell local slabs (`local_nz == 1`) are supported.
 */
class BoundaryGrid3D {
 public:
  /**
   * \brief Construct the 3D box and its z-slab MPI partition.
   * \param nx       Global cell count along x (`>= 1`).
   * \param ny       Global cell count along y (`>= 1`).
   * \param nz       Global cell count along z (`>= 1`, `>= size`).
   * \param lx       Domain length along x (`> 0`, finite).
   * \param ly       Domain length along y (`> 0`, finite).
   * \param lz       Domain length along z (`> 0`, finite).
   * \param mpi_comm Non-null opaque `MPI_Comm` handle.
   * \param x_origin Coordinate of the `xmin` face.
   * \param y_origin Coordinate of the `ymin` face.
   * \param z_origin Coordinate of the `zmin` face.
   * \throws std::invalid_argument On invalid extents/lengths/origins, null
   *         communicator, or `size > nz`.
   */
  BoundaryGrid3D(int nx, int ny, int nz, double lx, double ly, double lz,
                 void* mpi_comm, double x_origin = 0.0, double y_origin = 0.0,
                 double z_origin = 0.0);

  /// \return Global cell count along x.
  int nx() const noexcept { return nx_; }
  /// \return Global cell count along y.
  int ny() const noexcept { return ny_; }
  /// \return Global cell count along z.
  int nz() const noexcept { return nz_; }
  /// \return Total global cell count `nx * ny * nz`.
  double globalCellCount() const noexcept;

  /// \return Domain length along x.
  double lx() const noexcept { return lx_; }
  /// \return Domain length along y.
  double ly() const noexcept { return ly_; }
  /// \return Domain length along z.
  double lz() const noexcept { return lz_; }
  /// \return Cell spacing along x.
  double hx() const noexcept { return hx_; }
  /// \return Cell spacing along y.
  double hy() const noexcept { return hy_; }
  /// \return Cell spacing along z.
  double hz() const noexcept { return hz_; }
  /// \return Cell volume `hx * hy * hz`.
  double cellMeasure() const noexcept { return hx_ * hy_ * hz_; }
  /// \return Coordinate of the `xmin` face.
  double xOrigin() const noexcept { return x0_; }
  /// \return Coordinate of the `ymin` face.
  double yOrigin() const noexcept { return y0_; }
  /// \return Coordinate of the `zmin` face.
  double zOrigin() const noexcept { return z0_; }

  /**
   * \brief Coordinate of cell centre along x.
   * \param i Global index in `[0, nx)`.
   * \return `x_origin + (i + 0.5) * hx`.
   */
  double xCenter(int i) const;
  /**
   * \brief Coordinate of cell centre along y.
   * \param j Global index in `[0, ny)`.
   * \return `y_origin + (j + 0.5) * hy`.
   */
  double yCenter(int j) const;
  /**
   * \brief Coordinate of cell centre along z.
   * \param k Global index in `[0, nz)`.
   * \return `z_origin + (k + 0.5) * hz`.
   */
  double zCenter(int k) const;

  /// \return Rank on `communicator()`.
  int rank() const noexcept { return rank_; }
  /// \return Rank count on `communicator()`.
  int size() const noexcept { return size_; }
  /// \return Borrowed opaque MPI communicator handle.
  void* communicator() const noexcept { return mpi_comm_; }

  /// \return First global z-plane owned by this rank.
  int localZ0() const noexcept { return local_z0_; }
  /// \return Number of z-planes owned by this rank (`>= 1`).
  int localNz() const noexcept { return local_nz_; }

 private:
  int nx_{0};
  int ny_{0};
  int nz_{0};
  double lx_{0.0};
  double ly_{0.0};
  double lz_{0.0};
  double hx_{0.0};
  double hy_{0.0};
  double hz_{0.0};
  double x0_{0.0};
  double y0_{0.0};
  double z0_{0.0};
  void* mpi_comm_{nullptr};
  int rank_{0};
  int size_{1};
  int local_z0_{0};
  int local_nz_{0};
};

}  // namespace alouette::core
