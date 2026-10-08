#include "alouette/io/vti.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace alouette {

namespace {

// Base64-encode raw bytes (the .vti appended-data encoding). Layout assumes
// little-endian doubles; true on the only environment we target.
std::string base64_encode(const unsigned char* p, std::size_t bytes) {
  static const char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((bytes + 2) / 3) * 4 + 4);
  for (std::size_t i = 0; i < bytes; i += 3) {
    unsigned int v = static_cast<unsigned int>(p[i]) << 16;
    if (i + 1 < bytes) v |= static_cast<unsigned int>(p[i + 1]) << 8;
    if (i + 2 < bytes) v |= static_cast<unsigned int>(p[i + 2]);
    out.push_back(kAlphabet[(v >> 18) & 0x3F]);
    out.push_back(kAlphabet[(v >> 12) & 0x3F]);
    out.push_back(i + 1 < bytes ? kAlphabet[(v >> 6) & 0x3F] : '=');
    out.push_back(i + 2 < bytes ? kAlphabet[v & 0x3F] : '=');
  }
  return out;
}

}  // namespace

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
  // VTK appended data with encoding="base64": the 8-byte UInt64 length
  // prefix and the payload are base64-encoded together as one block.
  const double* data = field.data();
  const std::uint64_t nbytes =
      static_cast<std::uint64_t>(count * sizeof(double));

  std::string block;
  block.resize(sizeof(nbytes));
  std::memcpy(block.data(), &nbytes, sizeof(nbytes));
  // reinterpreting because the VTI appended-data section is raw little-endian
  // bytes (the sanctioned raw-bytes boundary in io/vti.cxx).
  block.append(reinterpret_cast<const char*>(data), nbytes);
  const std::string encoded = base64_encode(
      // reinterpreting because base64_encode consumes raw bytes.
      reinterpret_cast<const unsigned char*>(block.data()), block.size());

  std::ostringstream xml;
  xml << "<?xml version=\"1.0\"?>\n";
  xml << "<VTKFile type=\"ImageData\" byte_order=\"LittleEndian\" "
         "header_type=\"UInt64\">\n";
  xml << "  <ImageData WholeExtent=\"0 " << Nx - 1 << " 0 " << Ny - 1
      << " 0 0\" Origin=\"" << origin_x << " " << origin_y << " 0\" Spacing=\""
      << dx << " " << dy << " 1\">\n";
  xml << "    <Piece Extent=\"0 " << Nx - 1 << " 0 " << Ny - 1 << " 0 0\">\n";
  xml << "      <PointData Scalars=\"" << array_name << "\">\n";
  xml << "        <DataArray Name=\"" << array_name
      << "\" type=\"Float64\" format=\"appended\" offset=\"0\"/>\n";
  xml << "      </PointData>\n";
  xml << "    </Piece>\n";
  // appended + base64: a single base64 block containing the UInt64 length
  // prefix followed by the payload.
  xml << "    <AppendedData encoding=\"base64\">_";
  xml << encoded;
  xml << "\n    </AppendedData>\n";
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
