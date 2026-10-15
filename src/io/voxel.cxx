// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file voxel.cxx
 * \brief The VTK-legacy voxel reader and the phase map.
 * \author Tommaso Barani
 *
 * The format facts below are the design note's section 2
 * (docs/DESIGN_VOXEL_INPUT.md), extracted from Mérope's source at commit
 * 6aaaa00; they are restated here only where the code would look arbitrary
 * without them.
 *
 * 1. The header is TOKENIZED (whitespace-separated, `\r\n` tolerated), never
 *    byte-matched: the writer emits `ORIGIN  0. 0. 0.` with two spaces
 *    (VTKStream.cxx:56).
 * 2. DIMENSIONS are NODE counts (voxels + 1) and CELL_DATA is the
 *    authoritative voxel count; the two must agree through
 *    `Product(max(DIM_i - 1, 1))`. The max() is the 2D rule: Mérope's 2D
 *    printer delegates to the 3D one with `nz = 0` and emits
 *    `DIMENSIONS nx+1 ny+1 1`, so the z voxel count is `max(1 - 1, 1) = 1` --
 *    a 2D file becomes alouette's `Nz = 1`, exactly Mérope's own reader's
 *    rule (it decrements nz only when nz > 1).
 * 3. File position p holds voxel (x = p mod Nx, y = (p/Nx) mod Ny,
 *    z = p/(Nx*Ny)): x-fastest C order, the same layout as Field storage
 *    (offset = i + Nx*(j + Ny*k)), so the payload drops in with no transpose.
 *    All payload index arithmetic is std::size_t.
 * 4. BINARY payloads are BIG-ENDIAN (the VTK legacy convention); the swap to
 *    host order is guarded by std::endian so a big-endian host skips it.
 *    ASCII payloads are whitespace-separated values in the same order, and a
 *    `float` dtype parses as float and widens -- the ASCII mirror of a
 *    BINARY float payload then stays exact.
 * 5. The payload starts at the byte immediately after the LOOKUP_TABLE line's
 *    newline, which is why that line is REQUIRED here even though Mérope's
 *    own reader treats it as optional.
 *
 * Every malformed input throws with the file and the reason (the
 * no-silent-fallthrough rule), including a payload LONGER than CELL_DATA,
 * which Mérope's own reader silently ignores and we refuse because trailing
 * bytes mean the file contradicts its own header. fill_local's guards are
 * explicit throws because Field::host(i, j, k) is unchecked pointer
 * arithmetic: a disagreement between the box and the field would be undefined
 * behaviour, not an exception (design note review change 2). The reader is
 * serial and includes no MPI header (D1).
 */
#include "alouette/io/voxel.h"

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
std::string read_line(std::ifstream& in, int& line_no,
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
void decode_binary_payload(const std::vector<char>& bytes, ScalarType type,
                           std::size_t count, VoxelStructure& structure) {
  const std::size_t width = element_size(type);
  if (type == ScalarType::Uint16) {
    std::vector<std::uint16_t> ids(count);
    for (std::size_t p = 0; p < count; ++p) {
      ids[p] =
          static_cast<std::uint16_t>(sample_binary(bytes, type, width, p));
    }
    structure.ids = std::move(ids);
    return;
  }
  std::vector<double> values(count);
  for (std::size_t p = 0; p < count; ++p) {
    values[p] = sample_binary(bytes, type, width, p);
  }
  structure.values = std::move(values);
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

}  // namespace

// ---- the reader -----------------------------------------------------------

VoxelStructure read_structure(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("read_structure: cannot open " + path +
                             " for reading");
  }
  const std::string context = file_context(path);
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

  // 7. SPACING: the voxel pitch, refused at the cause (not downstream where
  //    SpectralGrid's L validation would report it far from the file).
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

  // ---- the cross-check: Product(max(DIM_i - 1, 1)) == CELL_DATA ----------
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

  VoxelStructure structure;
  structure.nx = nx;
  structure.ny = ny;
  structure.nz = nz;
  structure.dx = pitch[0];
  structure.dy = pitch[1];
  structure.dz = pitch[2];
  structure.scalar_name = scalars[1];
  structure.integral = (type == ScalarType::Uint16);

  if (binary) {
    // The payload is exactly the rest of the file. Reading it whole is what
    // makes the truncated AND the trailing-bytes refusals decidable without
    // trusting CELL_DATA for an allocation: an absurd count is refused as
    // truncated against the bytes that are actually there.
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
    // Safe: found >= voxel_count implies voxel_count * width <= bytes.size().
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

}  // namespace voxel
}  // namespace alouette
