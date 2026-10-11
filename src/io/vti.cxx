// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file vti.cxx
 * \brief Hand-written .vti writer. ASCII only, and that is a MEASURED result.
 * \author Tommaso Barani
 *
 * Every appended form (raw and base64, with and without compression) was
 * implemented and tested against the real VTK reader, and all failed --
 * including vtkXMLImageDataWriter's OWN uncompressed appended output, which
 * VTK's own reader cannot read back on this stack. ASCII is the only form this
 * reader accepts. Full evidence is in include/alouette/io/vti.h.
 *
 * The payload is streamed and wrapped at 12 values per line (an earlier
 * revision built the whole file in an ostringstream and emitted one unbounded
 * line -- about 300 MB of text for a 256-cubed field), and both the values and
 * the GEOMETRY are written at full precision (setprecision(17)). The geometry
 * used to use the default 6 digits, which put ~3e-7 relative error into Spacing
 * while the field values stayed exact.
 */
#include "alouette/io/vti.h"

#include <cstddef>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {

namespace {

// Shared validation for the slab writers.
void check_slab(const std::vector<NamedField>& fields, int global_nx,
                int global_ny, int global_nz, int slab_x0, int slab_y0,
                int slab_z0) {
  if (global_nx <= 0 || global_ny <= 0 || global_nz <= 0) {
    throw std::invalid_argument(
        "write_vti: global extents must be positive");
  }
  if (fields.empty()) {
    throw std::invalid_argument("write_vti: no fields given");
  }
  for (const NamedField& f : fields) {
    if (f.data == nullptr) {
      throw std::invalid_argument("write_vti: null field pointer");
    }
  }
  const int lnx = fields.front().data->extent(0);
  const int lny = fields.front().data->extent(1);
  const int lnz = fields.front().data->extent(2);
  if (lnx <= 0 || lny <= 0 || lnz <= 0) {
    throw std::invalid_argument(
        "write_vti: refusing to write an empty slab (this rank owns no cells; "
        "the caller must skip it rather than emit an invalid Piece extent)");
  }
  for (const NamedField& f : fields) {
    if (f.data->extent(0) != lnx || f.data->extent(1) != lny ||
        f.data->extent(2) != lnz) {
      throw std::invalid_argument(
          "write_vti: all fields in one snapshot must share the same extents");
    }
  }
  if (slab_x0 < 0 || slab_y0 < 0 || slab_z0 < 0 ||
      slab_x0 + lnx > global_nx || slab_y0 + lny > global_ny ||
      slab_z0 + lnz > global_nz) {
    throw std::invalid_argument("write_vti: the slab leaves the global grid");
  }
}

// Values per output line. One unbounded line made a 256^3 file a single ~300 MB
// text line; wrapping keeps the file diff-able and the writes streamed.
constexpr std::size_t kValuesPerLine = 12;

}  // namespace

void write_vti_slab_arrays(const std::string& path,
                           const std::vector<NamedField>& fields, int global_nx,
                           int global_ny, int global_nz, int slab_x0,
                           int slab_y0, int slab_z0, double origin_x,
                           double origin_y, double origin_z, double dx,
                           double dy, double dz) {
  check_slab(fields, global_nx, global_ny, global_nz, slab_x0, slab_y0,
             slab_z0);
  const int lnx = fields.front().data->extent(0);
  const int lny = fields.front().data->extent(1);
  const int lnz = fields.front().data->extent(2);
  const std::size_t count = static_cast<std::size_t>(lnx) * lny * lnz;

  // VTK XML ImageData, format="ascii".
  //
  // WHY ASCII, MEASURED. The appended forms were tried and rejected on this
  // stack, with the real vtkXMLImageDataReader (VTK 9.2):
  //
  //   * encoding="raw": the reader's XML parser does not switch to raw mode and
  //     chokes on the first non-printable byte. This is not specific to us --
  //     vtkXMLImageDataWriter's OWN uncompressed appended output fails to read
  //     back the same way (verified: a 128x128 array written and re-read by VTK
  //     itself returns 0 points). The length prefix of any block larger than
  //     16 MB starts with a 0x00 byte, which is what breaks the parser.
  //   * encoding="base64" (VTK's own default transport, with and without zlib):
  //     also fails to read back in this build ("junk after document element").
  //   * Explicit inline ASCII: reads back correctly (16384 points).
  //
  // So ASCII is not a stylistic choice here, it is the only form that the real
  // reader accepts. What IS under our control is not materialising the whole
  // file in memory: the header goes through a small stream and the payload is
  // streamed value by value, wrapped over lines. %.17g round-trips a double
  // exactly.
  std::ostringstream xml;
  // Full precision for the GEOMETRY as well as the payload. These used to be
  // emitted at the default 6 significant digits, so a file recorded
  // Spacing="0.0981748" for a true 0.098174770424681035 -- ~3e-7 relative error
  // in the coordinates, invisible because the field values themselves are
  // exact. Anything that reconstructs coordinates or differentiates using the
  // recorded spacing inherits that error.
  xml << std::setprecision(17);
  xml << "<?xml version=\"1.0\"?>\n";
  xml << "<VTKFile type=\"ImageData\" version=\"0.1\" "
         "byte_order=\"LittleEndian\">\n";
  // WholeExtent is the GLOBAL grid for every rank; Piece Extent is this rank's
  // slab, which is what makes the pieces a seamless mosaic.
  xml << "  <ImageData WholeExtent=\"0 " << global_nx - 1 << " 0 "
      << global_ny - 1 << " 0 " << global_nz - 1 << "\" Origin=\"" << origin_x
      << " " << origin_y << " " << origin_z << "\" Spacing=\"" << dx << " "
      << dy << " " << dz << "\">\n";
  xml << "    <Piece Extent=\"" << slab_x0 << " " << slab_x0 + lnx - 1 << " "
      << slab_y0 << " " << slab_y0 + lny - 1 << " " << slab_z0 << " "
      << slab_z0 + lnz - 1 << "\">\n";
  // The first array is the default scalar; the rest are still selectable in
  // ParaView's array list.
  xml << "      <PointData Scalars=\"" << fields.front().name << "\">\n";

  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("write_vti: cannot open " + path);
  }
  out << xml.str();

  out << std::setprecision(17);
  for (const NamedField& f : fields) {
    const double* data = f.data->data();
    out << "        <DataArray type=\"Float64\" Name=\"" << f.name
        << "\" format=\"ascii\" NumberOfComponents=\"1\">\n";
    for (std::size_t k = 0; k < count; ++k) {
      if (k % kValuesPerLine == 0) {
        out << "          ";
      }
      out << data[k];
      if (k % kValuesPerLine == kValuesPerLine - 1 || k + 1 == count) {
        out << "\n";
      } else {
        out << " ";
      }
    }
    out << "        </DataArray>\n";
  }

  out << "      </PointData>\n";
  out << "      <CellData>\n";
  out << "      </CellData>\n";
  out << "    </Piece>\n";
  out << "  </ImageData>\n";
  out << "</VTKFile>\n";
  if (!out) {
    throw std::runtime_error("write_vti: failed while writing " + path);
  }
}

void write_vti_2d_slab_arrays(const std::string& path,
                              const std::vector<NamedField>& fields,
                              int global_nx, int global_ny, int slab_x0,
                              int slab_y0, double origin_x, double origin_y,
                              double dx, double dy) {
  write_vti_slab_arrays(path, fields, global_nx, global_ny, 1, slab_x0, slab_y0,
                        0, origin_x, origin_y, 0.0, dx, dy, 1.0);
}

void write_vti_2d_slab(const std::string& path, const std::string& array_name,
                       const Field<double>& field, int global_nx, int global_ny,
                       int slab_x0, int slab_y0, double origin_x,
                       double origin_y, double dx, double dy) {
  const std::vector<NamedField> fields{{array_name, &field}};
  write_vti_2d_slab_arrays(path, fields, global_nx, global_ny, slab_x0, slab_y0,
                           origin_x, origin_y, dx, dy);
}

void write_vti_2d(const std::string& path, const std::string& array_name,
                  const Field<double>& field, double origin_x, double origin_y,
                  double dx, double dy) {
  // Single-rank form: the field is the whole grid and the slab starts at 0,0.
  write_vti_2d_slab(path, array_name, field, field.extent(0), field.extent(1),
                    0, 0, origin_x, origin_y, dx, dy);
}

}  // namespace alouette
