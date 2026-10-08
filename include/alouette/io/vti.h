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
// The writer uses format="ascii" deliberately: the appended-binary form has
// several mutually-dependent pieces (file version, header_type, the length
// prefix, the DataArray offset) and getting any one wrong makes ParaView
// refuse the file while leaving the XML superficially well-formed.
//
// A snapshot may carry SEVERAL named arrays (that is the natural VTK shape and
// what io/Output.h writes); each array's `name` is the label that ends up in
// the file. The single-array entry points are kept as thin wrappers.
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
// The field is laid out (Nx, Ny) with axis-0 the row index.
// The field is interpreted as a slice in the z=0 plane.
//
// This is the single-rank form: the field's own extents are the global
// extents and the slab starts at (0, 0).
void write_vti_2d(const std::string& path, const std::string& array_name,
                  const Field<double>& field, double origin_x,
                  double origin_y, double dx, double dy);

// Slab-aware single-array form used by the M2 pencil decomposition.
void write_vti_2d_slab(const std::string& path, const std::string& array_name,
                       const Field<double>& field, int global_nx, int global_ny,
                       int slab_x0, int slab_y0, double origin_x,
                       double origin_y, double dx, double dy);

// Slab-aware multi-array form: writes every named field into one .vti.
//
//   * `global_nx` x `global_ny` is the WHOLE grid (the ImageData
//     WholeExtent), identical on every rank;
//   * (`slab_x0`, `slab_y0`) is the global index of this rank's local (0, 0),
//     and each field's own extents give the slab size (the Piece Extent);
//   * every field must have the same extents.
void write_vti_2d_slab_arrays(const std::string& path,
                              const std::vector<NamedField>& fields,
                              int global_nx, int global_ny, int slab_x0,
                              int slab_y0, double origin_x, double origin_y,
                              double dx, double dy);

}  // namespace alouette
