#include "alouette/io/vti.h"

#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

namespace alouette {

void write_vti_2d_slab(const std::string& path,
                       const std::string& array_name,
                       const Field<double>& field,
                       int global_nx, int global_ny,
                       int slab_x0, int slab_y0,
                       double origin_x, double origin_y,
                       double dx, double dy) {
  const int lnx = field.extent(0);
  const int lny = field.extent(1);
  const std::size_t count = static_cast<std::size_t>(lnx) * lny;

  if (global_nx <= 0 || global_ny <= 0) {
    throw std::invalid_argument(
        "write_vti_2d_slab: global extents must be positive");
  }
  if (lnx <= 0 || lny <= 0) {
    throw std::invalid_argument(
        "write_vti_2d_slab: refusing to write an empty slab (a rank owns no "
        "cells; skip it rather than emitting an invalid Piece extent)");
  }
  if (slab_x0 < 0 || slab_y0 < 0 || slab_x0 + lnx > global_nx ||
      slab_y0 + lny > global_ny) {
    throw std::invalid_argument(
        "write_vti_2d_slab: slab [x0..x1]x[y0..y1] leaves the global grid");
  }

  // VTK XML ImageData, format="ascii".
  //
  // % .17g guarantees a double round-trips exactly.
  const double* data = field.data();

  std::ostringstream xml;
  xml << "<?xml version=\"1.0\"?>\n";
  xml << "<VTKFile type=\"ImageData\" version=\"0.1\" "
         "byte_order=\"LittleEndian\">\n";
  // WholeExtent is the GLOBAL grid for every rank; Piece Extent is this
  // rank's slab, which is what makes the pieces a seamless mosaic.
  xml << "  <ImageData WholeExtent=\"0 " << global_nx - 1 << " 0 "
      << global_ny - 1 << " 0 0\" Origin=\"" << origin_x << " " << origin_y
      << " 0\" Spacing=\"" << dx << " " << dy << " 1\">\n";
  xml << "    <Piece Extent=\"" << slab_x0 << " " << slab_x0 + lnx - 1 << " "
      << slab_y0 << " " << slab_y0 + lny - 1 << " 0 0\">\n";
  xml << "      <PointData Scalars=\"" << array_name << "\">\n";
  xml << "        <DataArray type=\"Float64\" Name=\"" << array_name
      << "\" format=\"ascii\" NumberOfComponents=\"1\">\n";
  xml << std::setprecision(17);
  for (std::size_t k = 0; k < count; ++k) {
    xml << " " << data[k];
  }
  xml << "\n        </DataArray>\n";
  xml << "      </PointData>\n";
  xml << "      <CellData>\n";
  xml << "      </CellData>\n";
  xml << "    </Piece>\n";
  xml << "  </ImageData>\n";
  xml << "</VTKFile>\n";

  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("write_vti_2d_slab: cannot open " + path);
  }
  out << xml.str();
}

void write_vti_2d(const std::string& path, const std::string& array_name,
                  const Field<double>& field, double origin_x, double origin_y,
                  double dx, double dy) {
  // Single-rank form: the field is the whole grid and the slab starts at 0,0.
  write_vti_2d_slab(path, array_name, field, field.extent(0), field.extent(1),
                    0, 0, origin_x, origin_y, dx, dy);
}

}  // namespace alouette
