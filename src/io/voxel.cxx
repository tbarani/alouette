// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file voxel.cxx
 * \brief The VTK-legacy voxel reader and the phase map.
 * \author Tommaso Barani
 */
#include "alouette/io/voxel.h"

#include "../core/MpiComm.h"
#include "alouette/core/Collective.h"

#include <mpi.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <istream>
#include <iterator>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace alouette {
namespace voxel {

namespace {

// ---- constants -----------------------------------------------------------

/// STRUCTURED_POINTS is three-dimensional in this reader (a 2D file carries
/// `DIMENSIONS z = 1`); axis loops use this rather than a literal.
constexpr int kAxes = 3;

/// The largest phase id the format can carry (unsigned_short SCALARS, and the
/// Coeffs.txt line index).
constexpr long long kMaxPhaseId =
    static_cast<long long>(std::numeric_limits<std::uint16_t>::max());

/// Bits per byte and the low-byte mask, for the byte-reversal loop.
constexpr int kBitsPerByte = 8;
constexpr unsigned int kByteMask = 0xFFu;

// ---- text helpers --------------------------------------------------------

/// Whitespace-separated tokens of one line (`\r` falls out as whitespace).
std::vector<std::string> tokenize(const std::string& line) {
  std::istringstream stream(line);
  std::vector<std::string> tokens;
  std::string token;
  while (stream >> token) {
    tokens.push_back(token);
  }
  return tokens;
}

/// The prefix every message from read_structure carries.
std::string file_context(const std::string& path) {
  return "read_structure: " + path;
}

/// The same prefix, located at a header line (1-based).
std::string line_context(const std::string& context, int line_no) {
  return context + ":" + std::to_string(line_no);
}

/// One header line; a file that ends before the line is read is refused with
/// the reason rather than parsed from a truncated stream.
std::string read_line(std::istream& in, int& line_no,
                      const std::string& context, const std::string& what) {
  std::string line;
  if (!std::getline(in, line)) {
    throw std::runtime_error(context +
                             ": unexpected end of file while reading the " +
                             what);
  }
  ++line_no;
  return line;
}

/// Parse one token as an integer; the whole token must be consumed.
long long parse_integer(const std::string& token, const std::string& where) {
  long long value = 0;
  const char* first = token.data();
  const char* last = first + token.size();
  const std::from_chars_result result = std::from_chars(first, last, value);
  if (result.ec != std::errc() || result.ptr != last) {
    throw std::runtime_error(where + ": expected an integer, got '" + token +
                             "'");
  }
  return value;
}

/// Parse one token as a real; the whole token must be consumed.
double parse_real(const std::string& token, const std::string& where) {
  double value = 0.0;
  const char* first = token.data();
  const char* last = first + token.size();
  const std::from_chars_result result = std::from_chars(first, last, value);
  if (result.ec != std::errc() || result.ptr != last) {
    throw std::runtime_error(where + ": expected a number, got '" + token +
                             "'");
  }
  return value;
}

/// One DIMENSIONS entry, refused at the cause rather than narrowed silently
/// (the structure stores the per-axis counts as int).
int parse_node_count(const std::string& token, const std::string& where,
                     const char* axis) {
  const long long value = parse_integer(token, where);
  if (value < 1) {
    throw std::runtime_error(where + ": DIMENSIONS " + axis +
                             " must be positive (got " +
                             std::to_string(value) + ")");
  }
  if (value > static_cast<long long>(std::numeric_limits<int>::max())) {
    throw std::runtime_error(where + ": DIMENSIONS " + axis +
                             " is out of range (got " +
                             std::to_string(value) + ")");
  }
  return static_cast<int>(value);
}

/// `Product` of the per-axis voxel counts with an overflow check: an absurd
/// DIMENSIONS line must be refused, not wrapped (all payload arithmetic is
/// std::size_t).
std::size_t checked_voxel_product(int nx, int ny, int nz,
                                  const std::string& where) {
  const std::array<int, kAxes> counts = {nx, ny, nz};
  std::size_t product = 1;
  for (const int count : counts) {
    const std::size_t n = static_cast<std::size_t>(count);
    if (n != 0 && product > std::numeric_limits<std::size_t>::max() / n) {
      throw std::runtime_error(where +
                               ": the voxel count overflows the address space");
    }
    product *= n;
  }
  return product;
}

// ---- payload types and byte order ----------------------------------------

/// The SCALARS dtype set: the writer's, not Mérope's own reader's (design
/// note 2.4). Anything else is refused.
enum class ScalarType { Uint16, Float, Double };

/// Map a SCALARS dtype token to the pinned set.
ScalarType require_scalar_type(const std::string& token,
                               const std::string& where) {
  if (token == "unsigned_short") {
    return ScalarType::Uint16;
  }
  if (token == "float") {
    return ScalarType::Float;
  }
  if (token == "double") {
    return ScalarType::Double;
  }
  throw std::runtime_error(where + ": unsupported SCALARS dtype '" + token +
                           "' (expected unsigned_short, float or double)");
}

/// The width in bytes of one payload element.
std::size_t element_size(ScalarType type) {
  switch (type) {
    case ScalarType::Uint16:
      return sizeof(std::uint16_t);
    case ScalarType::Float:
      return sizeof(float);
    case ScalarType::Double:
      return sizeof(double);
  }
  throw std::logic_error("voxel: unreachable SCALARS dtype");
}

/// Reverse the bytes of an unsigned integer.
template <typename UInt>
UInt reverse_bytes(UInt value) {
  UInt reversed = 0;
  for (std::size_t byte = 0; byte < sizeof(UInt); ++byte) {
    reversed =
        static_cast<UInt>((reversed << kBitsPerByte) | (value & kByteMask));
    value = static_cast<UInt>(value >> kBitsPerByte);
  }
  return reversed;
}

/// One big-endian element -> host order. BINARY VTK-legacy payloads are
/// big-endian on every platform; the swap is guarded by std::endian so a
/// big-endian host does no work (D6).
template <typename UInt>
UInt decode_big_endian(const char* source) {
  UInt value = 0;
  std::memcpy(&value, source, sizeof(UInt));
  if constexpr (std::endian::native == std::endian::little) {
    return reverse_bytes(value);
  }
  return value;
}

/// The value at file position p, decoded from the big-endian payload.
/// `width` is element_size(type), hoisted by the caller out of the loop.
double sample_binary(const std::vector<char>& bytes, ScalarType type,
                     std::size_t width, std::size_t p) {
  if (type == ScalarType::Uint16) {
    return static_cast<double>(
        decode_big_endian<std::uint16_t>(bytes.data() + p * width));
  }
  if (type == ScalarType::Float) {
    const std::uint32_t bits =
        decode_big_endian<std::uint32_t>(bytes.data() + p * width);
    // float -> double, the mandated widening.
    return static_cast<double>(std::bit_cast<float>(bits));
  }
  const std::uint64_t bits =
      decode_big_endian<std::uint64_t>(bytes.data() + p * width);
  return std::bit_cast<double>(bits);
}

/// BINARY payload: decode count elements into the populated payload vector.
void decode_binary_into(const std::vector<char>& bytes, ScalarType type,
                        std::size_t count, std::vector<std::uint16_t>& ids_out,
                        std::vector<double>& values_out) {
  const std::size_t width = element_size(type);
  if (type == ScalarType::Uint16) {
    std::vector<std::uint16_t> ids(count);
    for (std::size_t p = 0; p < count; ++p) {
      ids[p] =
          static_cast<std::uint16_t>(sample_binary(bytes, type, width, p));
    }
    ids_out = std::move(ids);
    values_out.clear();
    return;
  }
  std::vector<double> values(count);
  for (std::size_t p = 0; p < count; ++p) {
    values[p] = sample_binary(bytes, type, width, p);
  }
  values_out = std::move(values);
  ids_out.clear();
}

void decode_binary_payload(const std::vector<char>& bytes, ScalarType type,
                           std::size_t count, VoxelStructure& structure) {
  decode_binary_into(bytes, type, count, structure.ids, structure.values);
}

/// The "read or parse failed" message of the ASCII path (EOF and a malformed
/// token are refused the same way, with the position).
std::runtime_error ascii_value_error(const std::string& context,
                                     std::size_t read, std::size_t count) {
  return std::runtime_error(
      context + ": malformed or truncated ASCII payload at value " +
      std::to_string(read) + " of " + std::to_string(count));
}

/// ASCII payload: whitespace-separated values in file order, parsed with
/// streams; `float` parses as float and widens. A missing value is a
/// truncated payload; an extra token after the last value is the same
/// "longer than CELL_DATA" refusal as the BINARY path.
void decode_ascii_payload(std::istream& in, ScalarType type, std::size_t count,
                          const std::string& context,
                          VoxelStructure& structure) {
  if (type == ScalarType::Uint16) {
    std::vector<std::uint16_t> ids;
    for (std::size_t p = 0; p < count; ++p) {
      unsigned long value = 0;
      if (!(in >> value)) {
        throw ascii_value_error(context, p, count);
      }
      if (value > static_cast<unsigned long>(
                      std::numeric_limits<std::uint16_t>::max())) {
        throw std::runtime_error(
            context + ": ASCII value " + std::to_string(value) +
            " does not fit an unsigned_short SCALARS payload");
      }
      ids.push_back(static_cast<std::uint16_t>(value));
    }
    structure.ids = std::move(ids);
  } else if (type == ScalarType::Float) {
    std::vector<double> values;
    for (std::size_t p = 0; p < count; ++p) {
      float value = 0.0F;
      if (!(in >> value)) {
        throw ascii_value_error(context, p, count);
      }
      values.push_back(static_cast<double>(value));
    }
    structure.values = std::move(values);
  } else {
    std::vector<double> values;
    for (std::size_t p = 0; p < count; ++p) {
      double value = 0.0;
      if (!(in >> value)) {
        throw ascii_value_error(context, p, count);
      }
      values.push_back(value);
    }
    structure.values = std::move(values);
  }
  std::string extra;
  if (in >> extra) {
    throw std::runtime_error(
        context + ": ASCII payload holds more values than CELL_DATA (" +
        std::to_string(count) + ")");
  }
}

// ---- fill_local guards ----------------------------------------------------

/// The field IS the slab: the extents come from the field's own shape3(), and
/// the box [ox, ox+lnx) x [oy, oy+lny) x [oz, oz+lnz) must lie inside the
/// structure. Every guard is an explicit throw: host(i, j, k) is unchecked
/// pointer arithmetic, so an unchecked disagreement would be undefined
/// behaviour, not an exception.
std::array<int, kAxes> require_box(const VoxelStructure& s,
                                   const Field<double>& out, int ox, int oy,
                                   int oz) {
  // The payload-length invariant first: fill_box indexes ids[p]/values[p]
  // directly, so a hand-built structure whose payload does not match its
  // declared dims would be out-of-bounds reads (UB), not a refusal.
  // read_structure never produces one; a hand-built structure must.
  const std::size_t declared = static_cast<std::size_t>(s.nx) *
                                static_cast<std::size_t>(s.ny) *
                                static_cast<std::size_t>(s.nz);
  if (s.voxel_count() != declared) {
    throw std::invalid_argument(
        "fill_local: the structure's payload length (" +
        std::to_string(s.voxel_count()) + ") does not match its declared "
        "voxel count (" + std::to_string(declared) + " = " +
        std::to_string(s.nx) + " x " + std::to_string(s.ny) + " x " +
        std::to_string(s.nz) + ") -- a corrupt VoxelStructure");
  }
  const std::array<int, kAxes> shape = out.shape3();
  if (shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0) {
    throw std::invalid_argument(
        "fill_local: the field shape must be positive (got (" +
        std::to_string(shape[0]) + ", " + std::to_string(shape[1]) + ", " +
        std::to_string(shape[2]) + "))");
  }
  if (ox < 0 || oy < 0 || oz < 0) {
    throw std::invalid_argument(
        "fill_local: the box origin must be non-negative (got (" +
        std::to_string(ox) + ", " + std::to_string(oy) + ", " +
        std::to_string(oz) + "))");
  }
  if (static_cast<std::size_t>(ox) + static_cast<std::size_t>(shape[0]) >
          static_cast<std::size_t>(s.nx) ||
      static_cast<std::size_t>(oy) + static_cast<std::size_t>(shape[1]) >
          static_cast<std::size_t>(s.ny) ||
      static_cast<std::size_t>(oz) + static_cast<std::size_t>(shape[2]) >
          static_cast<std::size_t>(s.nz)) {
    throw std::invalid_argument(
        "fill_local: the box (" + std::to_string(ox) + ", " +
        std::to_string(oy) + ", " + std::to_string(oz) + ") + slab (" +
        std::to_string(shape[0]) + ", " + std::to_string(shape[1]) + ", " +
        std::to_string(shape[2]) + ") does not fit the structure (" +
        std::to_string(s.nx) + " x " + std::to_string(s.ny) + " x " +
        std::to_string(s.nz) + ")");
  }
  return shape;
}

/// Walk the box in C order and write one field value per voxel. `value_at`
/// receives (file position p, global x, global y, global z), may throw (the
/// unmapped-id refusal, the non-physical-value refusal), and is called BEFORE
/// the field is written, so a refusal never leaves a half-decoded value in the
/// slot it names.
template <typename ValueAt>
void fill_box(const VoxelStructure& s, const std::array<int, kAxes>& shape,
              int ox, int oy, int oz, Field<double>& out, ValueAt value_at) {
  const std::size_t nx = static_cast<std::size_t>(s.nx);
  const std::size_t ny = static_cast<std::size_t>(s.ny);
  for (int k = 0; k < shape[2]; ++k) {
    for (int j = 0; j < shape[1]; ++j) {
      for (int i = 0; i < shape[0]; ++i) {
        const std::size_t gx =
            static_cast<std::size_t>(ox) + static_cast<std::size_t>(i);
        const std::size_t gy =
            static_cast<std::size_t>(oy) + static_cast<std::size_t>(j);
        const std::size_t gz =
            static_cast<std::size_t>(oz) + static_cast<std::size_t>(k);
        const std::size_t p = gx + nx * (gy + ny * gz);
        out.host(i, j, k) = value_at(p, gx, gy, gz);
      }
    }
  }
}

ScalarType to_internal_scalar(VoxelScalarType t) {
  switch (t) {
    case VoxelScalarType::Uint16:
      return ScalarType::Uint16;
    case VoxelScalarType::Float:
      return ScalarType::Float;
    case VoxelScalarType::Double:
      return ScalarType::Double;
  }
  throw std::logic_error("voxel: unreachable VoxelScalarType");
}

VoxelScalarType to_public_scalar(ScalarType t) {
  switch (t) {
    case ScalarType::Uint16:
      return VoxelScalarType::Uint16;
    case ScalarType::Float:
      return VoxelScalarType::Float;
    case ScalarType::Double:
      return VoxelScalarType::Double;
  }
  throw std::logic_error("voxel: unreachable ScalarType");
}

VoxelHeader parse_vtk_header(std::istream& in, const std::string& context) {
  int line_no = 0;

  // 1. The magic: `# vtk DataFile` plus any version token.
  const std::vector<std::string> magic =
      tokenize(read_line(in, line_no, context, "VTK header line"));
  if (magic.size() < 4 || magic[0] != "#" || magic[1] != "vtk" ||
      magic[2] != "DataFile") {
    throw std::runtime_error(line_context(context, line_no) +
                             ": not a VTK legacy file (expected "
                             "'# vtk DataFile Version ...')");
  }

  // 2. The title line is arbitrary and may be empty.
  read_line(in, line_no, context, "title line");

  // 3. BINARY or ASCII.
  const std::vector<std::string> format =
      tokenize(read_line(in, line_no, context, "FORMAT line"));
  if (format.empty() || (format[0] != "BINARY" && format[0] != "ASCII")) {
    throw std::runtime_error(line_context(context, line_no) +
                             ": the FORMAT line must be BINARY or ASCII");
  }
  const bool binary = (format[0] == "BINARY");

  // 4. DATASET STRUCTURED_POINTS.
  const std::vector<std::string> dataset =
      tokenize(read_line(in, line_no, context, "DATASET line"));
  if (dataset.size() < 2 || dataset[0] != "DATASET" ||
      dataset[1] != "STRUCTURED_POINTS") {
    throw std::runtime_error(line_context(context, line_no) +
                             ": unsupported DATASET (expected "
                             "'DATASET STRUCTURED_POINTS')");
  }

  // 5. DIMENSIONS: NODE counts; the voxel counts subtract one, except z where
  //    the 2D rule gives max(DIM_z - 1, 1) (D3).
  const std::vector<std::string> dims =
      tokenize(read_line(in, line_no, context, "DIMENSIONS line"));
  const std::string dim_context = line_context(context, line_no);
  if (dims.size() != static_cast<std::size_t>(kAxes) + 1 ||
      dims[0] != "DIMENSIONS") {
    throw std::runtime_error(dim_context +
                             ": malformed DIMENSIONS line (expected "
                             "'DIMENSIONS d0 d1 d2')");
  }
  const char* const axes[kAxes] = {"x", "y", "z"};
  std::array<int, kAxes> nodes{};
  for (int a = 0; a < kAxes; ++a) {
    nodes[static_cast<std::size_t>(a)] = parse_node_count(
        dims[static_cast<std::size_t>(a) + 1], dim_context, axes[a]);
  }
  const int nx = nodes[0] - 1;
  const int ny = nodes[1] - 1;
  const int nz = std::max(nodes[2] - 1, 1);
  if (nx <= 0 || ny <= 0 || nz <= 0) {
    throw std::runtime_error(dim_context + ": non-positive voxel count (" +
                             std::to_string(nx) + ", " + std::to_string(ny) +
                             ", " + std::to_string(nz) +
                             "); DIMENSIONS are NODE counts");
  }

  // 6. ORIGIN: only 0 0 0 is this format's meaning (SPACING is the pitch).
  const std::vector<std::string> origin =
      tokenize(read_line(in, line_no, context, "ORIGIN line"));
  if (origin.size() != static_cast<std::size_t>(kAxes) + 1 ||
      origin[0] != "ORIGIN") {
    throw std::runtime_error(line_context(context, line_no) +
                             ": malformed ORIGIN line (expected "
                             "'ORIGIN 0 0 0')");
  }
  for (int a = 0; a < kAxes; ++a) {
    const double value = parse_real(origin[static_cast<std::size_t>(a) + 1],
                                    line_context(context, line_no));
    if (value != 0.0) {
      throw std::runtime_error(
          line_context(context, line_no) +
          ": ORIGIN must be 0 0 0 (a nonzero origin is not this format's "
          "meaning of spacing; got " + std::to_string(value) + ")");
    }
  }

  // 7. SPACING: the voxel pitch, refused at the cause.
  const std::vector<std::string> spacing =
      tokenize(read_line(in, line_no, context, "SPACING line"));
  if (spacing.size() != static_cast<std::size_t>(kAxes) + 1 ||
      spacing[0] != "SPACING") {
    throw std::runtime_error(line_context(context, line_no) +
                             ": malformed SPACING line (expected "
                             "'SPACING dx dy dz')");
  }
  std::array<double, kAxes> pitch{};
  for (int a = 0; a < kAxes; ++a) {
    const std::string where = line_context(context, line_no);
    double& value = pitch[static_cast<std::size_t>(a)];
    value = parse_real(spacing[static_cast<std::size_t>(a) + 1], where);
    if (!std::isfinite(value)) {
      throw std::runtime_error(where + ": SPACING must be finite (got " +
                               std::to_string(value) + ")");
    }
    if (value <= 0.0) {
      throw std::runtime_error(where + ": SPACING must be positive (got " +
                               std::to_string(value) + ")");
    }
  }

  // 8. CELL_DATA: the authoritative voxel count (D3).
  const std::vector<std::string> cell =
      tokenize(read_line(in, line_no, context, "CELL_DATA line"));
  if (cell.size() != 2 || cell[0] != "CELL_DATA") {
    throw std::runtime_error(line_context(context, line_no) +
                             ": malformed CELL_DATA line (expected "
                             "'CELL_DATA <count>')");
  }
  const std::string cell_context = line_context(context, line_no);
  const long long cell_value = parse_integer(cell[1], cell_context);
  if (cell_value <= 0) {
    throw std::runtime_error(cell_context +
                             ": CELL_DATA must be positive (got " +
                             std::to_string(cell_value) +
                             "; a structure with no cells is refused)");
  }
  const std::size_t cell_data = static_cast<std::size_t>(cell_value);

  const std::size_t voxel_count =
      checked_voxel_product(nx, ny, nz, dim_context);
  if (voxel_count != cell_data) {
    throw std::runtime_error(
        cell_context + ": DIMENSIONS imply " + std::to_string(voxel_count) +
        " voxels but CELL_DATA is " + std::to_string(cell_data) +
        " (the file contradicts its own header)");
  }

  // 9. SCALARS <name> <dtype>.
  const std::vector<std::string> scalars =
      tokenize(read_line(in, line_no, context, "SCALARS line"));
  if (scalars.size() != 3 || scalars[0] != "SCALARS") {
    throw std::runtime_error(line_context(context, line_no) +
                             ": malformed SCALARS line (expected "
                             "'SCALARS <name> <dtype>')");
  }
  const ScalarType type =
      require_scalar_type(scalars[2], line_context(context, line_no));

  // 10. LOOKUP_TABLE: required because the payload starts at the byte after
  //     this line's newline; any table name is accepted.
  const std::vector<std::string> lookup =
      tokenize(read_line(in, line_no, context, "LOOKUP_TABLE line"));
  if (lookup.empty() || lookup[0] != "LOOKUP_TABLE") {
    throw std::runtime_error(
        line_context(context, line_no) +
        ": missing LOOKUP_TABLE line (any table name is accepted, but the "
        "line is required: the payload starts after it)");
  }

  const std::istream::pos_type data_pos = in.tellg();
  if (data_pos < 0) {
    throw std::runtime_error(context +
                             ": cannot determine payload offset after header");
  }

  VoxelHeader header;
  header.nx = nx;
  header.ny = ny;
  header.nz = nz;
  header.dx = pitch[0];
  header.dy = pitch[1];
  header.dz = pitch[2];
  header.scalar_name = scalars[1];
  header.integral = (type == ScalarType::Uint16);
  header.binary = binary;
  header.scalar_type = to_public_scalar(type);
  header.data_offset = static_cast<std::size_t>(data_pos);
  return header;
}

class MpiTypeGuard {
 public:
  MpiTypeGuard() = default;
  ~MpiTypeGuard() { reset(); }
  MpiTypeGuard(const MpiTypeGuard&) = delete;
  MpiTypeGuard& operator=(const MpiTypeGuard&) = delete;
  MPI_Datatype* ptr() { return &type_; }
  MPI_Datatype get() const { return type_; }
  void reset() {
    if (type_ != MPI_DATATYPE_NULL) {
      MPI_Type_free(&type_);
      type_ = MPI_DATATYPE_NULL;
    }
  }

 private:
  MPI_Datatype type_{MPI_DATATYPE_NULL};
};

class MpiFileGuard {
 public:
  MpiFileGuard() = default;
  ~MpiFileGuard() {
    if (file_ != MPI_FILE_NULL) {
      MPI_File_close(&file_);
    }
  }
  MpiFileGuard(const MpiFileGuard&) = delete;
  MpiFileGuard& operator=(const MpiFileGuard&) = delete;
  MPI_File* ptr() { return &file_; }
  MPI_File get() const { return file_; }
  int close() {
    if (file_ == MPI_FILE_NULL) return MPI_SUCCESS;
    const int rc = MPI_File_close(&file_);
    file_ = MPI_FILE_NULL;
    return rc;
  }

 private:
  MPI_File file_{MPI_FILE_NULL};
};

struct RankBox {
  int ox{0};
  int oy{0};
  int oz{0};
  int lnx{0};
  int lny{0};
  int lnz{0};
};

constexpr int kAsciiSliceTag = 19;

}  // namespace

// ---- the reader -----------------------------------------------------------

VoxelStructure read_structure(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("read_structure: cannot open " + path +
                             " for reading");
  }
  const std::string context = file_context(path);
  const VoxelHeader header = parse_vtk_header(in, context);
  const ScalarType type = to_internal_scalar(header.scalar_type);
  const std::size_t voxel_count = static_cast<std::size_t>(header.nx) *
                                  static_cast<std::size_t>(header.ny) *
                                  static_cast<std::size_t>(header.nz);

  VoxelStructure structure;
  structure.nx = header.nx;
  structure.ny = header.ny;
  structure.nz = header.nz;
  structure.dx = header.dx;
  structure.dy = header.dy;
  structure.dz = header.dz;
  structure.scalar_name = header.scalar_name;
  structure.integral = header.integral;

  if (header.binary) {
    const std::istreambuf_iterator<char> first(in);
    const std::istreambuf_iterator<char> last;
    const std::vector<char> bytes(first, last);
    const std::size_t width = element_size(type);
    const std::size_t found = bytes.size() / width;
    if (found < voxel_count) {
      throw std::runtime_error(context + ": truncated BINARY payload (expected " +
                               std::to_string(voxel_count) +
                               " elements, found " + std::to_string(found) +
                               ")");
    }
    if (voxel_count * width < bytes.size()) {
      throw std::runtime_error(
          context + ": BINARY payload longer than CELL_DATA (" +
          std::to_string(bytes.size()) + " bytes after the header, " +
          std::to_string(voxel_count * width) +
          " expected; trailing bytes mean the file contradicts its own "
          "header)");
    }
    decode_binary_payload(bytes, type, voxel_count, structure);
  } else {
    decode_ascii_payload(in, type, voxel_count, context, structure);
  }
  return structure;
}

VoxelSlab read_structure_parallel(const std::string& path, void* mpi_comm,
                                  const std::array<int, 3>& origin,
                                  const std::array<int, 3>& local_extents) {
  MPI_Comm comm = core::to_mpi_comm(mpi_comm);
  void* const opaque_comm = core::from_mpi_comm(comm);
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &np);

  core::collective_guard(opaque_comm, "read_structure_parallel preflight",
                         [&] {
                           if (path.empty()) {
                             throw std::invalid_argument(
                                 "read_structure_parallel: path must not be empty");
                           }
                           if (origin[0] < 0 || origin[1] < 0 || origin[2] < 0) {
                             throw std::invalid_argument(
                                 "read_structure_parallel: origin must be "
                                 "non-negative");
                           }
                           if (local_extents[0] <= 0 || local_extents[1] <= 0 ||
                               local_extents[2] <= 0) {
                             throw std::invalid_argument(
                                 "read_structure_parallel: local extents must "
                                 "be positive");
                           }
                         });

  const std::string context = "read_structure_parallel: " + path;
  VoxelHeader header;
  std::ifstream ascii_in;
  bool header_ok = true;
  std::string header_err;
  if (rank == 0) {
    try {
      std::ifstream in(path, std::ios::binary);
      if (!in) {
        throw std::runtime_error("read_structure_parallel: cannot open " +
                                 path + " for reading");
      }
      header = parse_vtk_header(in, context);
      if (header.binary) {
        in.seekg(0, std::ios::end);
        const std::ifstream::pos_type end_pos = in.tellg();
        if (end_pos < 0 ||
            static_cast<std::size_t>(end_pos) < header.data_offset) {
          throw std::runtime_error(context + ": cannot determine file size");
        }
        const std::size_t payload_bytes =
            static_cast<std::size_t>(end_pos) - header.data_offset;
        const ScalarType st = to_internal_scalar(header.scalar_type);
        const std::size_t width = element_size(st);
        const std::size_t voxel_count = static_cast<std::size_t>(header.nx) *
                                        static_cast<std::size_t>(header.ny) *
                                        static_cast<std::size_t>(header.nz);
        const std::size_t found = payload_bytes / width;
        if (found < voxel_count) {
          throw std::runtime_error(
              context + ": truncated BINARY payload (expected " +
              std::to_string(voxel_count) + " elements, found " +
              std::to_string(found) + ")");
        }
        if (voxel_count * width < payload_bytes) {
          throw std::runtime_error(
              context + ": BINARY payload longer than CELL_DATA (" +
              std::to_string(payload_bytes) + " bytes after the header, " +
              std::to_string(voxel_count * width) + " expected)");
        }
      } else {
        ascii_in = std::move(in);
      }
    } catch (const std::exception& e) {
      header_ok = false;
      header_err = e.what();
    }
  }
  const std::string header_failure =
      core::collective_failure(header_ok, header_err, opaque_comm);
  if (!header_failure.empty()) {
    throw std::runtime_error(header_failure);
  }

  int ints[6] = {header.nx,
                 header.ny,
                 header.nz,
                 header.integral ? 1 : 0,
                 header.binary ? 1 : 0,
                 static_cast<int>(header.scalar_type)};
  double reals[3] = {header.dx, header.dy, header.dz};
  std::uint64_t u64s[2] = {static_cast<std::uint64_t>(header.data_offset),
                           static_cast<std::uint64_t>(header.scalar_name.size())};
  MPI_Bcast(ints, 6, MPI_INT, 0, comm);
  MPI_Bcast(reals, 3, MPI_DOUBLE, 0, comm);
  MPI_Bcast(u64s, 2, MPI_UINT64_T, 0, comm);
  if (rank != 0) {
    header.nx = ints[0];
    header.ny = ints[1];
    header.nz = ints[2];
    header.integral = (ints[3] != 0);
    header.binary = (ints[4] != 0);
    header.scalar_type = static_cast<VoxelScalarType>(ints[5]);
    header.dx = reals[0];
    header.dy = reals[1];
    header.dz = reals[2];
    header.data_offset = static_cast<std::size_t>(u64s[0]);
    header.scalar_name.resize(static_cast<std::size_t>(u64s[1]));
  }
  if (u64s[1] > 0) {
    MPI_Bcast(header.scalar_name.data(), static_cast<int>(u64s[1]), MPI_CHAR, 0,
              comm);
  }

  core::collective_guard(opaque_comm, "read_structure_parallel box", [&] {
    if (static_cast<std::size_t>(origin[0]) +
                static_cast<std::size_t>(local_extents[0]) >
            static_cast<std::size_t>(header.nx) ||
        static_cast<std::size_t>(origin[1]) +
                static_cast<std::size_t>(local_extents[1]) >
            static_cast<std::size_t>(header.ny) ||
        static_cast<std::size_t>(origin[2]) +
                static_cast<std::size_t>(local_extents[2]) >
            static_cast<std::size_t>(header.nz)) {
      throw std::invalid_argument(
          "read_structure_parallel: local box leaves global structure");
    }
  });

  const std::size_t local_count =
      static_cast<std::size_t>(local_extents[0]) *
      static_cast<std::size_t>(local_extents[1]) *
      static_cast<std::size_t>(local_extents[2]);
  core::collective_guard(opaque_comm, "read_structure_parallel count", [&] {
    if (local_count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::runtime_error(
          "read_structure_parallel: local slab exceeds MPI count range");
    }
  });

  VoxelSlab slab;
  slab.header = header;
  slab.origin = origin;
  slab.extents = local_extents;
  const ScalarType st = to_internal_scalar(header.scalar_type);

  if (header.binary) {
    const std::size_t width = element_size(st);
    MpiFileGuard fh;
    const int open_rc = MPI_File_open(comm, path.c_str(), MPI_MODE_RDONLY,
                                      MPI_INFO_NULL, fh.ptr());
    const std::string open_fail = core::collective_failure(
        open_rc == MPI_SUCCESS,
        "read_structure_parallel: MPI_File_open failed on " + path,
        opaque_comm);
    if (!open_fail.empty()) {
      throw std::runtime_error(open_fail);
    }

    MpiTypeGuard elem_type;
    MpiTypeGuard file_type;
    core::collective_guard(opaque_comm, "read_structure_parallel view", [&] {
      if (MPI_Type_contiguous(static_cast<int>(width), MPI_BYTE,
                              elem_type.ptr()) != MPI_SUCCESS ||
          MPI_Type_commit(elem_type.ptr()) != MPI_SUCCESS) {
        throw std::runtime_error(
            "read_structure_parallel: failed to build MPI element type");
      }
      int sizes[3] = {header.nz, header.ny, header.nx};
      int subsizes[3] = {local_extents[2], local_extents[1], local_extents[0]};
      int starts[3] = {origin[2], origin[1], origin[0]};
      if (MPI_Type_create_subarray(3, sizes, subsizes, starts, MPI_ORDER_C,
                                   elem_type.get(),
                                   file_type.ptr()) != MPI_SUCCESS ||
          MPI_Type_commit(file_type.ptr()) != MPI_SUCCESS) {
        throw std::runtime_error(
            "read_structure_parallel: failed to build MPI subarray type");
      }
      if (MPI_File_set_view(fh.get(),
                            static_cast<MPI_Offset>(header.data_offset),
                            elem_type.get(), file_type.get(), "native",
                            MPI_INFO_NULL) != MPI_SUCCESS) {
        throw std::runtime_error(
            "read_structure_parallel: MPI_File_set_view failed");
      }
    });

    std::vector<char> raw(local_count * width);
    const int read_rc =
        MPI_File_read_all(fh.get(), raw.data(), static_cast<int>(local_count),
                          elem_type.get(), MPI_STATUS_IGNORE);
    const int close_rc = fh.close();
    const std::string io_fail = core::collective_failure(
        read_rc == MPI_SUCCESS && close_rc == MPI_SUCCESS,
        "read_structure_parallel: MPI_File_read_all failed", opaque_comm);
    if (!io_fail.empty()) {
      throw std::runtime_error(io_fail);
    }
    decode_binary_into(raw, st, local_count, slab.ids, slab.values);
    return slab;
  }

  // ASCII path: rank 0 streams one z-plane (nx * ny) at a time and distributes
  // only each rank's local slice, keeping memory O(nx*ny) on rank 0 and
  // O(lnx*lny*lnz) on every rank.
  RankBox my_box{origin[0],       origin[1],       origin[2],
                 local_extents[0], local_extents[1], local_extents[2]};
  std::vector<RankBox> boxes(static_cast<std::size_t>(np));
  MPI_Allgather(&my_box, 6, MPI_INT, boxes.data(), 6, MPI_INT, comm);

  if (header.integral) {
    slab.ids.resize(local_count);
  } else {
    slab.values.resize(local_count);
  }

  const std::size_t plane_count =
      static_cast<std::size_t>(header.nx) * static_cast<std::size_t>(header.ny);
  const std::size_t total_count =
      plane_count * static_cast<std::size_t>(header.nz);
  std::vector<std::uint16_t> plane_ids;
  std::vector<double> plane_vals;
  std::vector<std::uint16_t> send_ids;
  std::vector<double> send_vals;
  if (rank == 0) {
    if (header.integral) {
      plane_ids.resize(plane_count);
    } else {
      plane_vals.resize(plane_count);
    }
  }

  for (int gz = 0; gz < header.nz; ++gz) {
    bool slice_ok = true;
    std::string slice_err;
    if (rank == 0) {
      try {
        const std::size_t base_p = static_cast<std::size_t>(gz) * plane_count;
        for (std::size_t q = 0; q < plane_count; ++q) {
          if (st == ScalarType::Uint16) {
            unsigned long value = 0;
            if (!(ascii_in >> value)) {
              throw ascii_value_error(context, base_p + q, total_count);
            }
            if (value > static_cast<unsigned long>(
                            std::numeric_limits<std::uint16_t>::max())) {
              throw std::runtime_error(
                  context + ": ASCII value " + std::to_string(value) +
                  " does not fit an unsigned_short SCALARS payload");
            }
            plane_ids[q] = static_cast<std::uint16_t>(value);
          } else if (st == ScalarType::Float) {
            float value = 0.0F;
            if (!(ascii_in >> value)) {
              throw ascii_value_error(context, base_p + q, total_count);
            }
            plane_vals[q] = static_cast<double>(value);
          } else {
            double value = 0.0;
            if (!(ascii_in >> value)) {
              throw ascii_value_error(context, base_p + q, total_count);
            }
            plane_vals[q] = value;
          }
        }
        if (gz + 1 == header.nz) {
          std::string extra;
          if (ascii_in >> extra) {
            throw std::runtime_error(
                context + ": ASCII payload holds more values than CELL_DATA (" +
                std::to_string(total_count) + ")");
          }
        }
      } catch (const std::exception& e) {
        slice_ok = false;
        slice_err = e.what();
      }
    }
    const std::string slice_fail =
        core::collective_failure(slice_ok, slice_err, opaque_comm);
    if (!slice_fail.empty()) {
      throw std::runtime_error(slice_fail);
    }

    if (rank == 0) {
      for (int r = 0; r < np; ++r) {
        const RankBox& b = boxes[static_cast<std::size_t>(r)];
        if (gz < b.oz || gz >= b.oz + b.lnz) {
          continue;
        }
        const std::size_t slice_cells =
            static_cast<std::size_t>(b.lnx) * static_cast<std::size_t>(b.lny);
        const int lk = gz - b.oz;
        if (header.integral) {
          send_ids.resize(slice_cells);
          for (int j = 0; j < b.lny; ++j) {
            const std::size_t src_row =
                static_cast<std::size_t>(b.oy + j) *
                    static_cast<std::size_t>(header.nx) +
                static_cast<std::size_t>(b.ox);
            const std::size_t dst_row =
                static_cast<std::size_t>(j) * static_cast<std::size_t>(b.lnx);
            std::copy_n(plane_ids.data() + src_row, b.lnx,
                        send_ids.data() + dst_row);
          }
          if (r == 0) {
            const std::size_t dst_off =
                static_cast<std::size_t>(lk) * slice_cells;
            std::copy_n(send_ids.data(), slice_cells,
                        slab.ids.data() + dst_off);
          } else {
            MPI_Send(send_ids.data(), static_cast<int>(slice_cells),
                     MPI_UINT16_T, r, kAsciiSliceTag, comm);
          }
        } else {
          send_vals.resize(slice_cells);
          for (int j = 0; j < b.lny; ++j) {
            const std::size_t src_row =
                static_cast<std::size_t>(b.oy + j) *
                    static_cast<std::size_t>(header.nx) +
                static_cast<std::size_t>(b.ox);
            const std::size_t dst_row =
                static_cast<std::size_t>(j) * static_cast<std::size_t>(b.lnx);
            std::copy_n(plane_vals.data() + src_row, b.lnx,
                        send_vals.data() + dst_row);
          }
          if (r == 0) {
            const std::size_t dst_off =
                static_cast<std::size_t>(lk) * slice_cells;
            std::copy_n(send_vals.data(), slice_cells,
                        slab.values.data() + dst_off);
          } else {
            MPI_Send(send_vals.data(), static_cast<int>(slice_cells),
                     MPI_DOUBLE, r, kAsciiSliceTag, comm);
          }
        }
      }
    } else if (gz >= my_box.oz && gz < my_box.oz + my_box.lnz) {
      const std::size_t slice_cells = static_cast<std::size_t>(my_box.lnx) *
                                      static_cast<std::size_t>(my_box.lny);
      const std::size_t dst_off =
          static_cast<std::size_t>(gz - my_box.oz) * slice_cells;
      if (header.integral) {
        MPI_Recv(slab.ids.data() + dst_off, static_cast<int>(slice_cells),
                 MPI_UINT16_T, 0, kAsciiSliceTag, comm, MPI_STATUS_IGNORE);
      } else {
        MPI_Recv(slab.values.data() + dst_off, static_cast<int>(slice_cells),
                 MPI_DOUBLE, 0, kAsciiSliceTag, comm, MPI_STATUS_IGNORE);
      }
    }
  }

  return slab;
}

// ---- the phase map --------------------------------------------------------

PhaseMap PhaseMap::from_coeffs(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("PhaseMap::from_coeffs: cannot open " + path +
                             " for reading");
  }
  PhaseMap map;
  std::string line;
  std::size_t phase = 0;
  while (std::getline(in, line)) {
    const std::string where = "PhaseMap::from_coeffs: " + path + ":" +
                              std::to_string(phase + 1);
    const std::vector<std::string> tokens = tokenize(line);
    if (tokens.empty()) {
      throw std::runtime_error(
          where + ": empty line (the table is dense: line i is phase i)");
    }
    if (tokens.size() != 1) {
      throw std::runtime_error(where + ": expected one number, got '" + line +
                               "'");
    }
    const double lambda = parse_real(tokens.front(), where);
    if (!std::isfinite(lambda) || lambda <= 0.0) {
      throw std::runtime_error(where +
                               ": the coefficient must be finite and positive "
                               "(got " + std::to_string(lambda) + ")");
    }
    if (phase > static_cast<std::size_t>(kMaxPhaseId)) {
      throw std::runtime_error(
          where + ": more than 65536 phases (the id space is unsigned_short)");
    }
    map.table_.emplace(static_cast<std::uint16_t>(phase), lambda);
    ++phase;
  }
  if (in.bad()) {
    throw std::runtime_error("PhaseMap::from_coeffs: read error on " + path);
  }
  return map;
}

PhaseMap PhaseMap::from_json(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("PhaseMap::from_json: cannot open " + path +
                             " for reading");
  }
  nlohmann::json document;
  try {
    in >> document;
  } catch (const nlohmann::json::exception& error) {
    throw std::runtime_error("PhaseMap::from_json: " + path +
                             ": invalid JSON: " + error.what());
  }
  if (!document.is_object() || !document.contains("phases") ||
      !document.at("phases").is_array()) {
    throw std::runtime_error(
        "PhaseMap::from_json: " + path +
        ": expected an object with a 'phases' array of "
        "{\"id\": ..., \"lambda\": ...} entries");
  }
  PhaseMap map;
  for (const nlohmann::json& entry : document.at("phases")) {
    if (!entry.is_object()) {
      throw std::runtime_error(
          "PhaseMap::from_json: " + path +
          ": every 'phases' entry must be an object with 'id' and 'lambda'");
    }
    const auto id_it = entry.find("id");
    const auto lambda_it = entry.find("lambda");
    if (id_it == entry.end() || lambda_it == entry.end()) {
      throw std::runtime_error("PhaseMap::from_json: " + path +
                               ": a phase entry is missing 'id' or 'lambda'");
    }
    const nlohmann::json& id_json = *id_it;
    long long id = 0;
    if (id_json.is_number_unsigned()) {
      const std::uint64_t raw = id_json.get<std::uint64_t>();
      if (raw > static_cast<std::uint64_t>(kMaxPhaseId)) {
        throw std::runtime_error("PhaseMap::from_json: " + path +
                                 ": phase id " + std::to_string(raw) +
                                 " exceeds the unsigned_short range");
      }
      id = static_cast<long long>(raw);
    } else if (id_json.is_number_integer()) {
      id = id_json.get<long long>();
      if (id < 0) {
        throw std::runtime_error("PhaseMap::from_json: " + path +
                                 ": phase id " + std::to_string(id) +
                                 " is negative");
      }
      if (id > kMaxPhaseId) {
        throw std::runtime_error("PhaseMap::from_json: " + path +
                                 ": phase id " + std::to_string(id) +
                                 " exceeds the unsigned_short range");
      }
    } else {
      throw std::runtime_error("PhaseMap::from_json: " + path +
                               ": phase id must be an integer (got " +
                               id_json.dump() + ")");
    }
    if (!lambda_it->is_number()) {
      throw std::runtime_error("PhaseMap::from_json: " + path +
                               ": lambda must be a number (got " +
                               lambda_it->dump() + ")");
    }
    const double lambda = lambda_it->get<double>();
    const std::uint16_t phase = static_cast<std::uint16_t>(id);
    if (!std::isfinite(lambda) || lambda <= 0.0) {
      throw std::runtime_error(
          "PhaseMap::from_json: " + path + ": phase " +
          std::to_string(phase) + " lambda must be finite and positive (got " +
          std::to_string(lambda) + ")");
    }
    if (map.table_.count(phase) != 0) {
      throw std::runtime_error("PhaseMap::from_json: " + path +
                               ": duplicate phase id " +
                               std::to_string(phase));
    }
    map.table_.emplace(phase, lambda);
  }
  return map;
}

void PhaseMap::define(std::uint16_t id, double lambda) {
  if (!std::isfinite(lambda) || lambda <= 0.0) {
    throw std::invalid_argument(
        "PhaseMap::define: conductivity must be finite and positive (phase " +
        std::to_string(id) + " got " + std::to_string(lambda) + ")");
  }
  table_[id] = lambda;
}

double PhaseMap::at(std::uint16_t id) const {
  const auto it = table_.find(id);
  if (it == table_.end()) {
    throw std::out_of_range("PhaseMap::at: phase id " + std::to_string(id) +
                            " is not mapped (no default conductivity; add it "
                            "to the map)");
  }
  return it->second;
}

// ---- slab filling ---------------------------------------------------------

void fill_local(const VoxelStructure& s, const PhaseMap& m, int ox, int oy,
                int oz, Field<double>& out) {
  if (!s.integral) {
    throw std::invalid_argument(
        "fill_local: the structure is real-valued (float/double SCALARS); "
        "the PhaseMap overload applies to unsigned_short structures only");
  }
  const std::array<int, kAxes> shape = require_box(s, out, ox, oy, oz);
  fill_box(s, shape, ox, oy, oz, out,
           [&s, &m](std::size_t p, std::size_t gx, std::size_t gy,
                    std::size_t gz) {
             const std::uint16_t id = s.ids[p];
             if (!m.covers(id)) {
               throw std::out_of_range(
                   "fill_local: phase id " + std::to_string(id) +
                   " at voxel (" + std::to_string(gx) + ", " +
                   std::to_string(gy) + ", " + std::to_string(gz) +
                   ") is not mapped (no default conductivity; add it to the "
                   "phase map)");
             }
             return m.at(id);
           });
}

void fill_local(const VoxelStructure& s, int ox, int oy, int oz,
                Field<double>& out) {
  if (s.integral) {
    throw std::invalid_argument(
        "fill_local: the structure is integral (unsigned_short SCALARS); the "
        "unmapped overload applies to real-valued structures only");
  }
  const std::array<int, kAxes> shape = require_box(s, out, ox, oy, oz);
  fill_box(s, shape, ox, oy, oz, out,
           [&s](std::size_t p, std::size_t gx, std::size_t gy, std::size_t gz) {
             const double value = s.values[p];
             if (!std::isfinite(value) || value <= 0.0) {
               throw std::invalid_argument(
                   "fill_local: value " + std::to_string(value) +
                   " at voxel (" + std::to_string(gx) + ", " +
                   std::to_string(gy) + ", " + std::to_string(gz) +
                   ") is not finite and positive");
             }
             return value;
           });
}

void fill_local_slab(const VoxelSlab& slab, const PhaseMap& map,
                     Field<double>& out) {
  if (!slab.header.integral) {
    throw std::invalid_argument(
        "fill_local_slab: the slab is real-valued (float/double SCALARS); "
        "the PhaseMap overload applies to unsigned_short structures only");
  }
  if (out.residency() != FieldResidency::Host) {
    throw std::invalid_argument(
        "fill_local_slab: destination Field must be Host-resident");
  }
  const std::array<int, kAxes> shape = out.shape3();
  if (shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0) {
    throw std::invalid_argument(
        "fill_local_slab: the field shape must be positive");
  }
  if (shape != slab.extents) {
    throw std::invalid_argument(
        "fill_local_slab: destination shape does not match slab extents");
  }
  const std::size_t expected = static_cast<std::size_t>(shape[0]) *
                               static_cast<std::size_t>(shape[1]) *
                               static_cast<std::size_t>(shape[2]);
  if (slab.ids.size() != expected) {
    throw std::invalid_argument(
        "fill_local_slab: slab payload length does not match extents");
  }
  for (int k = 0; k < shape[2]; ++k) {
    for (int j = 0; j < shape[1]; ++j) {
      for (int i = 0; i < shape[0]; ++i) {
        const std::size_t p =
            static_cast<std::size_t>(i) +
            static_cast<std::size_t>(shape[0]) *
                (static_cast<std::size_t>(j) +
                 static_cast<std::size_t>(shape[1]) *
                     static_cast<std::size_t>(k));
        const std::uint16_t id = slab.ids[p];
        if (!map.covers(id)) {
          throw std::out_of_range(
              "fill_local_slab: phase id " + std::to_string(id) +
              " at voxel (" + std::to_string(slab.origin[0] + i) + ", " +
              std::to_string(slab.origin[1] + j) + ", " +
              std::to_string(slab.origin[2] + k) +
              ") is not mapped (no default conductivity; add it to the phase "
              "map)");
        }
        out.host(i, j, k) = map.at(id);
      }
    }
  }
}

void fill_local_slab(const VoxelSlab& slab, Field<double>& out) {
  if (slab.header.integral) {
    throw std::invalid_argument(
        "fill_local_slab: the slab is integral (unsigned_short SCALARS); the "
        "unmapped overload applies to real-valued structures only");
  }
  if (out.residency() != FieldResidency::Host) {
    throw std::invalid_argument(
        "fill_local_slab: destination Field must be Host-resident");
  }
  const std::array<int, kAxes> shape = out.shape3();
  if (shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0) {
    throw std::invalid_argument(
        "fill_local_slab: the field shape must be positive");
  }
  if (shape != slab.extents) {
    throw std::invalid_argument(
        "fill_local_slab: destination shape does not match slab extents");
  }
  const std::size_t expected = static_cast<std::size_t>(shape[0]) *
                               static_cast<std::size_t>(shape[1]) *
                               static_cast<std::size_t>(shape[2]);
  if (slab.values.size() != expected) {
    throw std::invalid_argument(
        "fill_local_slab: slab payload length does not match extents");
  }
  for (int k = 0; k < shape[2]; ++k) {
    for (int j = 0; j < shape[1]; ++j) {
      for (int i = 0; i < shape[0]; ++i) {
        const std::size_t p =
            static_cast<std::size_t>(i) +
            static_cast<std::size_t>(shape[0]) *
                (static_cast<std::size_t>(j) +
                 static_cast<std::size_t>(shape[1]) *
                     static_cast<std::size_t>(k));
        const double value = slab.values[p];
        if (!std::isfinite(value) || value <= 0.0) {
          throw std::invalid_argument(
              "fill_local_slab: value " + std::to_string(value) +
              " at voxel (" + std::to_string(slab.origin[0] + i) + ", " +
              std::to_string(slab.origin[1] + j) + ", " +
              std::to_string(slab.origin[2] + k) +
              ") is not finite and positive");
        }
        out.host(i, j, k) = value;
      }
    }
  }
}

}  // namespace voxel
}  // namespace alouette
