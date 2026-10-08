// vti: hand-written ParaView ImageData (.vti) writer (M0).
//
// ParaView XML ImageData format spec:
//   - VTKFile > ImageData
//   - <ImageData WholeExtent="x0 x1 y0 y1 z0 z1" Origin="ox oy oz"
//             Spacing="sx sy sz" Direction="...">
//   - <Piece Extent="x0 x1 y0 y1 z0 z1">
//   - <PointData Scalars="name">
//   - <DataArray Name="..." type="Float64" format="appended" offset="0">
//   - <AppendedData encoding="base64">_DATA_</AppendedData>
//
// M0: 2D single-rank. We emit a single .vti file. 3D and parallel
// .pvti pieces are M2 work.
//
// Backend-agnostic: takes a Field<double>.
#pragma once

#include "alouette/core/Field.h"

#include <string>

namespace alouette {

// Write a 2D real field to `path` as a ParaView .vti (XML ImageData).
// The field is laid out (Nx, Ny) with axis-0 the row index.
// The field is interpreted as a slice in the z=0 plane.
void write_vti_2d(const std::string& path,
                  const std::string& array_name,
                  const Field<double>& field,
                  double origin_x, double origin_y,
                  double dx, double dy);

}  // namespace alouette
