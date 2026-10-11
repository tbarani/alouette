// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file pvti.h
 * \brief pvti: hand-written ParaView parallel ImageData (.pvti) mosaic.
 * \author Tommaso Barani
 *
 * A .pvti names one .vti piece per rank and states the global WholeExtent plus
 * each piece's extent. ParaView stitches the pieces together, so their union
 * must be exactly the global grid.
 *
 * IMPORTANT VTK CONVENTION (measured, not assumed): adjacent pieces must SHARE
 * one point layer. A disjoint partition such as [0..15], [16..31] makes
 * vtkXMLPImageDataReader fail with "No available piece provides data for the
 * following extents"; the overlapping form [0..15], [15..31] loads and yields
 * the correct field. So a piece for a slab ending at index i has to also carry
 * index i+1 -- the first layer of the next rank -- which is a one-layer halo
 * exchange. write_pvti_mosaic does that for you, along whichever axis the
 * decomposition splits (y for a 2D grid, z for 3D).
 *
 * Prefer io/Output.h (OutputSeries) over calling this directly.
 */
#pragma once

#include "alouette/io/vti.h"

#include <string>
#include <vector>

namespace alouette {

/**
 * \brief One mosaic tile: its global extent (inclusive) and the file holding
 *        its data.
 *
 * Extents are point indices on the GLOBAL grid, and adjacent pieces overlap
 * by one point layer (see the header above): the union covers the whole grid,
 * with the shared layer carried by both pieces.
 */
struct PvtiPiece {
  int x0{0};  ///< First global index along x (inclusive).
  int x1{0};  ///< Last global index along x (inclusive).
  int y0{0};  ///< First global index along y (inclusive).
  int y1{0};  ///< Last global index along y (inclusive).
  int z0{0};  ///< First global index along z (inclusive).
  int z1{0};  ///< Last global index along z (inclusive).
  std::string source;  ///< path as it appears in the .pvti (usually relative)
};

/**
 * \brief Write a .pvti mosaic from an explicit piece list (rank 0 only,
 *        typically).
 *
 * `array_names` lists the arrays every piece provides, in order.
 *
 * \param path        Destination .pvti file.
 * \param array_names Arrays provided by every piece, in order.
 * \param global_nx   Global extent along x.
 * \param global_ny   Global extent along y.
 * \param origin_x    Physical coordinate of global index 0 along x.
 * \param origin_y    Physical coordinate of global index 0 along y.
 * \param dx          Spacing along x.
 * \param dy          Spacing along y.
 * \param pieces      One entry per piece; observe the one-layer overlap
 *                    convention described in the header above.
 * \throws std::invalid_argument If a global extent is not positive, or the
 *         piece or array list is empty.
 * \throws std::runtime_error If the file cannot be opened.
 */
void write_pvti_2d(const std::string& path,
                   const std::vector<std::string>& array_names, int global_nx,
                   int global_ny, double origin_x, double origin_y, double dx,
                   double dy, const std::vector<PvtiPiece>& pieces);

/**
 * \brief The 3D form of the collector.
 *
 * Same contract as write_pvti_2d, for a grid with a genuine z extent.
 *
 * \param path        Destination .pvti file.
 * \param array_names Arrays provided by every piece, in order.
 * \param global_nx   Global extent along x.
 * \param global_ny   Global extent along y.
 * \param global_nz   Global extent along z.
 * \param origin_x    Physical coordinate of global index 0 along x.
 * \param origin_y    Physical coordinate of global index 0 along y.
 * \param origin_z    Physical coordinate of global index 0 along z.
 * \param dx          Spacing along x.
 * \param dy          Spacing along y.
 * \param dz          Spacing along z.
 * \param pieces      One entry per piece; observe the one-layer overlap
 *                    convention described in the header above.
 * \throws std::invalid_argument If a global extent is not positive, or the
 *         piece or array list is empty.
 * \throws std::runtime_error If the file cannot be opened.
 */
void write_pvti_3d(const std::string& path,
                   const std::vector<std::string>& array_names, int global_nx,
                   int global_ny, int global_nz, double origin_x,
                   double origin_y, double origin_z, double dx, double dy,
                   double dz, const std::vector<PvtiPiece>& pieces);

/**
 * \brief Write a seamless parallel mosaic: every rank writes its own piece
 *        .vti and rank 0 writes the .pvti collector.
 *
 *   * `fields` are this rank's LOCAL slabs (their extents give the slab size);
 *   * (`slab_x0`, `slab_y0`, `slab_z0`) is the global index of the slab's
 *     local (0,0,0);
 *   * the decomposition splits y when `global_nz == 1` and z otherwise, which
 *     is what the pencil backend does;
 *   * `pvti_path` is written by rank 0; the piece files are written next to it
 *     as `<piece_prefix>_r<rank>.vti`, and the .pvti records the bare names
 *     (VTK resolves a Piece Source relative to the .pvti's directory).
 *
 * COLLECTIVE over `mpi_comm` (the opaque communicator, see Runtime::mpi_comm):
 * every rank must call it, because the one-layer halo is a send/recv between
 * neighbours.
 *
 * \param pvti_path    Destination .pvti, written by rank 0.
 * \param piece_prefix Stem of the per-rank piece file names.
 * \param fields       This rank's local slabs: at least one, all one shape.
 * \param global_nx    Global extent along x.
 * \param global_ny    Global extent along y.
 * \param global_nz    Global extent along z.
 * \param slab_x0      Global x index of this rank's local (0,0,0).
 * \param slab_y0      Global y index of this rank's local (0,0,0).
 * \param slab_z0      Global z index of this rank's local (0,0,0).
 * \param origin_x     Physical coordinate of global index 0 along x.
 * \param origin_y     Physical coordinate of global index 0 along y.
 * \param origin_z     Physical coordinate of global index 0 along z.
 * \param dx           Spacing along x.
 * \param dy           Spacing along y.
 * \param dz           Spacing along z.
 * \param mpi_comm     Opaque communicator (see Runtime::mpi_comm).
 * \throws std::invalid_argument If `fields` is empty, a field pointer is null,
 *         this rank owns no cells, the fields do not share one shape, an idle
 *         rank is present, or the decomposition splits BOTH y and z (this
 *         writer's one-layer halo assumes a single split axis -- see
 *         docs/HEFFTE_LIMITATION.md).
 * \throws std::runtime_error If the box or halo exchange fails, or a piece
 *         cannot be written.
 */
void write_pvti_mosaic(const std::string& pvti_path,
                       const std::string& piece_prefix,
                       const std::vector<NamedField>& fields, int global_nx,
                       int global_ny, int global_nz, int slab_x0, int slab_y0,
                       int slab_z0, double origin_x, double origin_y,
                       double origin_z, double dx, double dy, double dz,
                       void* mpi_comm);

}  // namespace alouette
