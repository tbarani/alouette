// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file vti.cxx
 * \brief Hand-written .vti writer. ASCII only, and that is a MEASURED result.
 * \author Tommaso Barani
 */
#include "alouette/io/vti.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <ostream>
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

constexpr char kBase64Alphabet[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

void pack_le_u64(std::uint64_t value, unsigned char* dst) {
  if constexpr (std::endian::native == std::endian::little) {
    std::memcpy(dst, &value, sizeof(value));
  } else {
    for (int b = 0; b < 8; ++b) {
      dst[b] = static_cast<unsigned char>((value >> (8 * b)) & 0xFFu);
    }
  }
}

constexpr std::size_t kBase64ChunkTriples = 4096;
constexpr std::size_t kRawChunkBytes = 3 * kBase64ChunkTriples;
constexpr std::size_t kB64ChunkChars = 4 * kBase64ChunkTriples;

static_assert(kRawChunkBytes % 3 == 0);
static_assert(kRawChunkBytes % sizeof(double) == 0);

void write_base64_chunk(std::ostream& out, const unsigned char* raw,
                        std::size_t len,
                        std::array<char, kB64ChunkChars>& b64_chunk) {
  std::size_t in_pos = 0;
  std::size_t out_pos = 0;
  while (in_pos + 3 <= len) {
    const std::uint32_t triple =
        (static_cast<std::uint32_t>(raw[in_pos]) << 16) |
        (static_cast<std::uint32_t>(raw[in_pos + 1]) << 8) |
        static_cast<std::uint32_t>(raw[in_pos + 2]);
    b64_chunk[out_pos++] = kBase64Alphabet[(triple >> 18) & 0x3Fu];
    b64_chunk[out_pos++] = kBase64Alphabet[(triple >> 12) & 0x3Fu];
    b64_chunk[out_pos++] = kBase64Alphabet[(triple >> 6) & 0x3Fu];
    b64_chunk[out_pos++] = kBase64Alphabet[triple & 0x3Fu];
    in_pos += 3;
  }
  const std::size_t rem = len - in_pos;
  if (rem == 1) {
    const std::uint32_t v = static_cast<std::uint32_t>(raw[in_pos]) << 16;
    b64_chunk[out_pos++] = kBase64Alphabet[(v >> 18) & 0x3Fu];
    b64_chunk[out_pos++] = kBase64Alphabet[(v >> 12) & 0x3Fu];
    b64_chunk[out_pos++] = '=';
    b64_chunk[out_pos++] = '=';
  } else if (rem == 2) {
    const std::uint32_t v =
        (static_cast<std::uint32_t>(raw[in_pos]) << 16) |
        (static_cast<std::uint32_t>(raw[in_pos + 1]) << 8);
    b64_chunk[out_pos++] = kBase64Alphabet[(v >> 18) & 0x3Fu];
    b64_chunk[out_pos++] = kBase64Alphabet[(v >> 12) & 0x3Fu];
    b64_chunk[out_pos++] = kBase64Alphabet[(v >> 6) & 0x3Fu];
    b64_chunk[out_pos++] = '=';
  }
  if (out_pos > 0) {
    out.write(b64_chunk.data(), static_cast<std::streamsize>(out_pos));
  }
}

void write_base64_vti_payload(std::ostream& out, const double* data,
                              std::size_t count) {
  if (count > (std::numeric_limits<std::uint64_t>::max() - sizeof(std::uint64_t)) /
                  sizeof(double)) {
    throw std::runtime_error("write_vti: binary payload size overflows uint64_t");
  }
  const std::uint64_t byte_len =
      static_cast<std::uint64_t>(count) * sizeof(double);

  // RFC 4648 base64 without internal newlines or whitespace (VTK 9.1.0 contract).
  std::array<unsigned char, kRawChunkBytes> raw_chunk;
  std::array<char, kB64ChunkChars> b64_chunk;

  pack_le_u64(byte_len, raw_chunk.data());
  std::size_t raw_fill = sizeof(std::uint64_t);

  if constexpr (std::endian::native == std::endian::little) {
    std::size_t pos = 0;
    while (pos < count) {
      if (raw_fill == raw_chunk.size()) {
        write_base64_chunk(out, raw_chunk.data(), raw_fill, b64_chunk);
        raw_fill = 0;
      }
      const std::size_t avail_elems =
          (raw_chunk.size() - raw_fill) / sizeof(double);
      const std::size_t chunk_elems = std::min(avail_elems, count - pos);
      std::memcpy(raw_chunk.data() + raw_fill, data + pos,
                  chunk_elems * sizeof(double));
      raw_fill += chunk_elems * sizeof(double);
      pos += chunk_elems;
    }
  } else {
    for (std::size_t k = 0; k < count; ++k) {
      if (raw_fill == raw_chunk.size()) {
        write_base64_chunk(out, raw_chunk.data(), raw_fill, b64_chunk);
        raw_fill = 0;
      }
      pack_le_u64(std::bit_cast<std::uint64_t>(data[k]),
                  raw_chunk.data() + raw_fill);
      raw_fill += sizeof(double);
    }
  }

  if (raw_fill > 0) {
    write_base64_chunk(out, raw_chunk.data(), raw_fill, b64_chunk);
  }
}

}  // namespace

void write_vti_slab_arrays(const std::string& path,
                           const std::vector<NamedField>& fields, int global_nx,
                           int global_ny, int global_nz, int slab_x0,
                           int slab_y0, int slab_z0, double origin_x,
                           double origin_y, double origin_z, double dx,
                           double dy, double dz, VtiEncoding encoding) {
  check_slab(fields, global_nx, global_ny, global_nz, slab_x0, slab_y0,
             slab_z0);
  const int lnx = fields.front().data->extent(0);
  const int lny = fields.front().data->extent(1);
  const int lnz = fields.front().data->extent(2);
  const std::size_t count = static_cast<std::size_t>(lnx) * lny * lnz;

  std::ostringstream xml;
  xml << std::setprecision(17);
  xml << "<?xml version=\"1.0\"?>\n";
  if (encoding == VtiEncoding::Binary) {
    xml << "<VTKFile type=\"ImageData\" version=\"0.1\" "
           "byte_order=\"LittleEndian\" header_type=\"UInt64\">\n";
  } else {
    xml << "<VTKFile type=\"ImageData\" version=\"0.1\" "
           "byte_order=\"LittleEndian\">\n";
  }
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

  if (encoding == VtiEncoding::Binary) {
    for (const NamedField& f : fields) {
      const double* data = f.data->data();
      out << "        <DataArray type=\"Float64\" Name=\"" << f.name
          << "\" format=\"binary\" NumberOfComponents=\"1\">\n";
      out << "          ";
      write_base64_vti_payload(out, data, count);
      out << "\n        </DataArray>\n";
    }
  } else {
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
                              double dx, double dy, VtiEncoding encoding) {
  write_vti_slab_arrays(path, fields, global_nx, global_ny, 1, slab_x0, slab_y0,
                        0, origin_x, origin_y, 0.0, dx, dy, 1.0, encoding);
}

void write_vti_2d_slab(const std::string& path, const std::string& array_name,
                       const Field<double>& field, int global_nx, int global_ny,
                       int slab_x0, int slab_y0, double origin_x,
                       double origin_y, double dx, double dy,
                       VtiEncoding encoding) {
  const std::vector<NamedField> fields{{array_name, &field}};
  write_vti_2d_slab_arrays(path, fields, global_nx, global_ny, slab_x0, slab_y0,
                           origin_x, origin_y, dx, dy, encoding);
}

void write_vti_2d(const std::string& path, const std::string& array_name,
                  const Field<double>& field, double origin_x, double origin_y,
                  double dx, double dy, VtiEncoding encoding) {
  // Single-rank form: the field is the whole grid and the slab starts at 0,0.
  write_vti_2d_slab(path, array_name, field, field.extent(0), field.extent(1),
                    0, 0, origin_x, origin_y, dx, dy, encoding);
}

}  // namespace alouette
