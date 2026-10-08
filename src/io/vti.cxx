#include "alouette/io/vti.h"

#include <iomanip>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace alouette {

void write_vti_2d(const std::string& path,
                  const std::string& array_name,
                  const Field<double>& field,
                  double origin_x, double origin_y, double dx, double dy) {
  const int Nx = field.extent(0);
  const int Ny = field.extent(1);
  const std::size_t count = static_cast<std::size_t>(Nx) * Ny;

  // On the M0 CPU build the backing store is host memory, so data() is a
  // direct host pointer. (A device build would sync_host() first.)
  //
  // VTK XML ImageData, format="ascii".
  //
  // This is deliberately NOT the binary appended-data form. VTK's binary
  // appended encoding has several mutually-dependent pieces (file format
  // version, header_type UInt32 vs UInt64, the 8-byte length prefix, the
  // DataArray offset) and getting any one wrong makes ParaView refuse to open
  // the file while still leaving the XML superficially well-formed -- which is
  // exactly how a broken writer shipped unnoticed in M0. ASCII has no such
  // hidden coupling, renders identically in ParaView, and is easy to eyeball.
  // The cost is ~2.5x file size, which is irrelevant for visualization output.
  //
  // % .17g guarantees a double round-trips exactly.
  const double* data = field.data();

  std::ostringstream xml;
  xml << "<?xml version=\"1.0\"?>\n";
  xml << "<VTKFile type=\"ImageData\" version=\"0.1\" "
         "byte_order=\"LittleEndian\">\n";
  xml << "  <ImageData WholeExtent=\"0 " << Nx - 1 << " 0 " << Ny - 1
      << " 0 0\" Origin=\"" << origin_x << " " << origin_y
      << " 0\" Spacing=\"" << dx << " " << dy << " 1\">\n";
  xml << "    <Piece Extent=\"0 " << Nx - 1 << " 0 " << Ny - 1 << " 0 0\">\n";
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
    throw std::runtime_error("write_vti_2d: cannot open " + path);
  }
  out << xml.str();
  if (!out) {
    throw std::runtime_error("write_vti_2d: write failed for " + path);
  }
}

}  // namespace alouette
