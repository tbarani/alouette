// vti: hand-written ParaView ImageData (.vti) writer.
//
// ParaView XML ImageData format spec:
//   - VTKFile > ImageData
//   - <ImageData WholeExtent="x0 x1 y0 y1 z0 z1" Origin="ox oy oz"
//             Spacing="sx sy sz" Direction="...">
//   - <Piece Extent="x0 x1 y0 y1 z0 z1">
//   - <PointData Scalars="name">
//   - <DataArray Name="..." type="Float64" format="ascii">
//
// The writer uses format="ascii", and that is now a MEASURED conclusion rather
// than a precaution. The appended forms were implemented and tested against the
// real vtkXMLImageDataReader (VTK 9.2) and all of them failed:
//
//   * encoding="raw" -- the reader's XML parser never switches to raw mode and
//     dies on the first non-printable byte. This is not specific to this
//     writer: vtkXMLImageDataWriter's OWN uncompressed appended output cannot
//     be read back by VTK's own reader either (a 128x128 array returns 0
//     points). Any block whose byte count has a leading 0x00 is affected.
//   * encoding="base64" (VTK's own default transport, with and without zlib) --
//     also fails to read back in this build.
//   * Explicit inline ASCII -- reads back correctly.
//
// The payload is streamed value by value and wrapped (12 per line) so the file
// is not materialised in memory and is diff-able; %.17g round-trips a double
// exactly.
//
// The writer is 3D; a 2D problem is Nz = 1 (a single plane), which is exactly
// how the rest of the code models it. For Nz = 1 the emitted Piece extent is
// "x0 x1 y0 y1 0 0", i.e. byte-for-byte what the 2D writer produced.
//
// A snapshot may carry SEVERAL named arrays (that is the natural VTK shape and
// what io/Output.h writes); each array's `name` is the label that ends up in
// the file.
//
// M2 adds the slab-aware forms: with the MPI pencil decomposition each rank
// owns a sub-box of the global grid, so the file has to carry the global
// WholeExtent and the local Piece Extent.
//
// Backend-agnostic: takes Field<double>.
#pragma once

#include "alouette/core/Field.h"

#include <string>
#include <vector>

namespace alouette {

// One labelled real field inside a snapshot.
//
// `data` is NON-OWNING: the Field must outlive the write call. A pointer (not
// a reference) so the struct is assignable and can live in a std::vector.
struct NamedField {
  std::string name;           // label written into the file (DataArray Name)
  const Field<double>* data;  // borrowed
};

// Write a 2D real field to `path` as a ParaView .vti (XML ImageData).
// Single-rank form: the field's own extents are the global extents and the
// slab starts at (0, 0, 0).
void write_vti_2d(const std::string& path, const std::string& array_name,
                  const Field<double>& field, double origin_x,
                  double origin_y, double dx, double dy);

// Slab-aware single-array 2D form (kept for the M2 pencil tests).
void write_vti_2d_slab(const std::string& path, const std::string& array_name,
                       const Field<double>& field, int global_nx, int global_ny,
                       int slab_x0, int slab_y0, double origin_x,
                       double origin_y, double dx, double dy);

// Slab-aware single-array 2D multi-array form (kept for compatibility).
void write_vti_2d_slab_arrays(const std::string& path,
                              const std::vector<NamedField>& fields,
                              int global_nx, int global_ny, int slab_x0,
                              int slab_y0, double origin_x, double origin_y,
                              double dx, double dy);

// General (3D) slab-aware multi-array writer.
//
//   * `global_nx` x `global_ny` x `global_nz` is the WHOLE grid (the ImageData
//     WholeExtent), identical on every rank;
//   * (`slab_x0`, `slab_y0`, `slab_z0`) is the global index of this rank's
//     local (0, 0, 0), and each field's own extents give the slab size;
//   * every field must have the same extents.
void write_vti_slab_arrays(const std::string& path,
                           const std::vector<NamedField>& fields, int global_nx,
                           int global_ny, int global_nz, int slab_x0,
                           int slab_y0, int slab_z0, double origin_x,
                           double origin_y, double origin_z, double dx,
                           double dy, double dz);

}  // namespace alouette
