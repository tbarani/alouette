// pvti: hand-written ParaView parallel ImageData (.pvti) mosaic.
//
// A .pvti names one .vti piece per rank and states the global WholeExtent plus
// each piece's extent. ParaView stitches the pieces together, so their union
// must be exactly the global grid.
//
// IMPORTANT VTK CONVENTION (measured, not assumed): adjacent pieces must SHARE
// one point layer. A disjoint partition such as [0..15], [16..31] makes
// vtkXMLPImageDataReader fail with "No available piece provides data for the
// following extents"; the overlapping form [0..15], [15..31] loads and yields
// the correct field. So a piece for a slab ending at index i has to also carry
// index i+1 -- the first layer of the next rank -- which is a one-layer halo
// exchange. write_pvti_mosaic does that for you, along whichever axis the
// decomposition splits (y for a 2D grid, z for 3D).
//
// Prefer io/Output.h (OutputSeries) over calling this directly.
#pragma once

#include "alouette/io/vti.h"

#include <string>
#include <vector>

namespace alouette {

// One mosaic tile: its global extent (inclusive) and the file holding its data.
struct PvtiPiece {
  int x0{0};
  int x1{0};
  int y0{0};
  int y1{0};
  int z0{0};
  int z1{0};
  std::string source;  // path as it appears in the .pvti (usually relative)
};

// Write a .pvti mosaic from an explicit piece list (rank 0 only, typically).
// `array_names` lists the arrays every piece provides, in order.
void write_pvti_2d(const std::string& path,
                   const std::vector<std::string>& array_names, int global_nx,
                   int global_ny, double origin_x, double origin_y, double dx,
                   double dy, const std::vector<PvtiPiece>& pieces);

// The 3D form of the collector.
void write_pvti_3d(const std::string& path,
                   const std::vector<std::string>& array_names, int global_nx,
                   int global_ny, int global_nz, double origin_x,
                   double origin_y, double origin_z, double dx, double dy,
                   double dz, const std::vector<PvtiPiece>& pieces);

// Write a seamless parallel mosaic: every rank writes its own piece .vti and
// rank 0 writes the .pvti collector.
//
//   * `fields` are this rank's LOCAL slabs (their extents give the slab size);
//   * (`slab_x0`, `slab_y0`, `slab_z0`) is the global index of the slab's
//     local (0,0,0);
//   * the decomposition splits y when `global_nz == 1` and z otherwise, which
//     is what the pencil backend does;
//   * `pvti_path` is written by rank 0; the piece files are written next to it
//     as `<piece_prefix>_r<rank>.vti`, and the .pvti records the bare names
//     (VTK resolves a Piece Source relative to the .pvti's directory).
//
// `mpi_comm` is the opaque communicator (see Runtime::mpi_comm).
void write_pvti_mosaic(const std::string& pvti_path,
                       const std::string& piece_prefix,
                       const std::vector<NamedField>& fields, int global_nx,
                       int global_ny, int global_nz, int slab_x0, int slab_y0,
                       int slab_z0, double origin_x, double origin_y,
                       double origin_z, double dx, double dy, double dz,
                       void* mpi_comm);

}  // namespace alouette
