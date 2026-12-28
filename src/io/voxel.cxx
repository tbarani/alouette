// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file voxel.cxx
 * \brief The VTK-legacy voxel reader (serial and MPI-parallel).
 * \author Tommaso Barani
 */
#include "alouette/io/voxel.h"

#include "../core/MpiComm.h"
#include "VoxelText.h"
#include "alouette/core/Collective.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <istream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace voxel {
namespace {

using detail::kAxes;
using detail::parseInteger;
using detail::parseReal;
using detail::tokenize;

/// Bits per byte and the low-byte mask, for the byte-reversal loop.
constexpr int kBitsPerByte = 8;
constexpr unsigned int kByteMask = 0xFFu;
constexpr int kAsciiSliceTag = 19;

std::string fileContext(const std::string& path) {
  return "readStructure: " + path;
}

std::string lineContext(const std::string& context, int line_no) {
  return context + ":" + std::to_string(line_no);
}

std::string readLine(std::istream& in, int& line_no, const std::string& context,
                     const std::string& what) {
  std::string line;
  if (!std::getline(in, line)) {
    throw std::runtime_error(context +
                             ": unexpected end of file while reading the " +
                             what);
  }
  ++line_no;
  return line;
}

int parseNodeCount(const std::string& token, const std::string& where,
                   const char* axis) {
  const long long value = parseInteger(token, where);
  if (value < 1) {
    throw std::runtime_error(where + ": DIMENSIONS " + axis +
                             " must be positive (got " + std::to_string(value) +
                             ")");
  }
  if (value > static_cast<long long>(std::numeric_limits<int>::max())) {
    throw std::runtime_error(where + ": DIMENSIONS " + axis +
                             " is out of range (got " + std::to_string(value) +
                             ")");
  }
  return static_cast<int>(value);
}

std::size_t checkedVoxelProduct(int nx, int ny, int nz,
                                const std::string& where) {
  const std::array<int, kAxes> counts = {nx, ny, nz};
  std::size_t product = 1;
  for (const int count : counts) {
    const std::size_t n = static_cast<std::size_t>(count);
    if (n != 0 && product > std::numeric_limits<std::size_t>::max() / n) {
      throw std::runtime_error(
          where + ": the voxel count overflows the address space");
    }
    product *= n;
  }
  return product;
}

// ---- payload types and byte order ----------------------------------------

enum class ScalarType { Uint16, Float, Double };

ScalarType requireScalarType(const std::string& token,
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

std::size_t elementSize(ScalarType type) {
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

template <typename UInt>
UInt reverseBytes(UInt value) {
  UInt reversed = 0;
  for (std::size_t byte = 0; byte < sizeof(UInt); ++byte) {
    reversed =
        static_cast<UInt>((reversed << kBitsPerByte) | (value & kByteMask));
    value = static_cast<UInt>(value >> kBitsPerByte);
  }
  return reversed;
}

template <typename UInt>
UInt decodeBigEndian(const char* source) {
  UInt value = 0;
  std::memcpy(&value, source, sizeof(UInt));
  if constexpr (std::endian::native == std::endian::little) {
    return reverseBytes(value);
  }
  return value;
}

double sampleBinary(const std::vector<char>& bytes, ScalarType type,
                    std::size_t width, std::size_t p) {
  if (type == ScalarType::Uint16) {
    return static_cast<double>(
        decodeBigEndian<std::uint16_t>(bytes.data() + p * width));
  }
  if (type == ScalarType::Float) {
    const std::uint32_t bits =
        decodeBigEndian<std::uint32_t>(bytes.data() + p * width);
    return static_cast<double>(std::bit_cast<float>(bits));
  }
  const std::uint64_t bits =
      decodeBigEndian<std::uint64_t>(bytes.data() + p * width);
  return std::bit_cast<double>(bits);
}

void decodeBinaryInto(const std::vector<char>& bytes, ScalarType type,
                      std::size_t count, std::vector<std::uint16_t>& ids_out,
                      std::vector<double>& values_out) {
  const std::size_t width = elementSize(type);
  if (type == ScalarType::Uint16) {
    std::vector<std::uint16_t> ids(count);
    for (std::size_t p = 0; p < count; ++p) {
      ids[p] = static_cast<std::uint16_t>(sampleBinary(bytes, type, width, p));
    }
    ids_out = std::move(ids);
    values_out.clear();
    return;
  }
  std::vector<double> values(count);
  for (std::size_t p = 0; p < count; ++p) {
    values[p] = sampleBinary(bytes, type, width, p);
  }
  values_out = std::move(values);
  ids_out.clear();
}

void decodeBinaryPayload(const std::vector<char>& bytes, ScalarType type,
                         std::size_t count, VoxelStructure& structure) {
  decodeBinaryInto(bytes, type, count, structure.ids, structure.values);
}

std::runtime_error asciiValueError(const std::string& context, std::size_t read,
                                   std::size_t count) {
  return std::runtime_error(
      context + ": malformed or truncated ASCII payload at value " +
      std::to_string(read) + " of " + std::to_string(count));
}

void decodeAsciiPayload(std::istream& in, ScalarType type, std::size_t count,
                        const std::string& context, VoxelStructure& structure) {
  if (type == ScalarType::Uint16) {
    std::vector<std::uint16_t> ids;
    for (std::size_t p = 0; p < count; ++p) {
      unsigned long value = 0;
      if (!(in >> value)) {
        throw asciiValueError(context, p, count);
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
        throw asciiValueError(context, p, count);
      }
      values.push_back(static_cast<double>(value));
    }
    structure.values = std::move(values);
  } else {
    std::vector<double> values;
    for (std::size_t p = 0; p < count; ++p) {
      double value = 0.0;
      if (!(in >> value)) {
        throw asciiValueError(context, p, count);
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

ScalarType toInternalScalar(VoxelScalarType t) {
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

VoxelScalarType toPublicScalar(ScalarType t) {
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

VoxelHeader parseVtkHeader(std::istream& in, const std::string& context) {
  int line_no = 0;

  const std::vector<std::string> magic =
      tokenize(readLine(in, line_no, context, "VTK header line"));
  if (magic.size() < 4 || magic[0] != "#" || magic[1] != "vtk" ||
      magic[2] != "DataFile") {
    throw std::runtime_error(lineContext(context, line_no) +
                             ": not a VTK legacy file (expected "
                             "'# vtk DataFile Version ...')");
  }

  readLine(in, line_no, context, "title line");

  const std::vector<std::string> format =
      tokenize(readLine(in, line_no, context, "FORMAT line"));
  if (format.empty() || (format[0] != "BINARY" && format[0] != "ASCII")) {
    throw std::runtime_error(lineContext(context, line_no) +
                             ": the FORMAT line must be BINARY or ASCII");
  }
  const bool binary = (format[0] == "BINARY");

  const std::vector<std::string> dataset =
      tokenize(readLine(in, line_no, context, "DATASET line"));
  if (dataset.size() < 2 || dataset[0] != "DATASET" ||
      dataset[1] != "STRUCTURED_POINTS") {
    throw std::runtime_error(lineContext(context, line_no) +
                             ": unsupported DATASET (expected "
                             "'DATASET STRUCTURED_POINTS')");
  }

  const std::vector<std::string> dims =
      tokenize(readLine(in, line_no, context, "DIMENSIONS line"));
  const std::string dim_context = lineContext(context, line_no);
  if (dims.size() != static_cast<std::size_t>(kAxes) + 1 ||
      dims[0] != "DIMENSIONS") {
    throw std::runtime_error(dim_context +
                             ": malformed DIMENSIONS line (expected "
                             "'DIMENSIONS d0 d1 d2')");
  }
  const char* const axes[kAxes] = {"x", "y", "z"};
  std::array<int, kAxes> nodes{};
  for (int a = 0; a < kAxes; ++a) {
    nodes[static_cast<std::size_t>(a)] = parseNodeCount(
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

  const std::vector<std::string> origin =
      tokenize(readLine(in, line_no, context, "ORIGIN line"));
  if (origin.size() != static_cast<std::size_t>(kAxes) + 1 ||
      origin[0] != "ORIGIN") {
    throw std::runtime_error(lineContext(context, line_no) +
                             ": malformed ORIGIN line (expected "
                             "'ORIGIN 0 0 0')");
  }
  for (int a = 0; a < kAxes; ++a) {
    const double value = parseReal(origin[static_cast<std::size_t>(a) + 1],
                                   lineContext(context, line_no));
    if (value != 0.0) {
      throw std::runtime_error(
          lineContext(context, line_no) +
          ": ORIGIN must be 0 0 0 (a nonzero origin is not this format's "
          "meaning of spacing; got " +
          std::to_string(value) + ")");
    }
  }

  const std::vector<std::string> spacing =
      tokenize(readLine(in, line_no, context, "SPACING line"));
  if (spacing.size() != static_cast<std::size_t>(kAxes) + 1 ||
      spacing[0] != "SPACING") {
    throw std::runtime_error(lineContext(context, line_no) +
                             ": malformed SPACING line (expected "
                             "'SPACING dx dy dz')");
  }
  std::array<double, kAxes> pitch{};
  for (int a = 0; a < kAxes; ++a) {
    const std::string where = lineContext(context, line_no);
    double& value = pitch[static_cast<std::size_t>(a)];
    value = parseReal(spacing[static_cast<std::size_t>(a) + 1], where);
    if (!std::isfinite(value)) {
      throw std::runtime_error(where + ": SPACING must be finite (got " +
                               std::to_string(value) + ")");
    }
    if (value <= 0.0) {
      throw std::runtime_error(where + ": SPACING must be positive (got " +
                               std::to_string(value) + ")");
    }
  }

  const std::vector<std::string> cell =
      tokenize(readLine(in, line_no, context, "CELL_DATA line"));
  if (cell.size() != 2 || cell[0] != "CELL_DATA") {
    throw std::runtime_error(lineContext(context, line_no) +
                             ": malformed CELL_DATA line (expected "
                             "'CELL_DATA <count>')");
  }
  const std::string cell_context = lineContext(context, line_no);
  const long long cell_value = parseInteger(cell[1], cell_context);
  if (cell_value <= 0) {
    throw std::runtime_error(cell_context +
                             ": CELL_DATA must be positive (got " +
                             std::to_string(cell_value) +
                             "; a structure with no cells is refused)");
  }
  const std::size_t cell_data = static_cast<std::size_t>(cell_value);

  const std::size_t voxel_count = checkedVoxelProduct(nx, ny, nz, dim_context);
  if (voxel_count != cell_data) {
    throw std::runtime_error(
        cell_context + ": DIMENSIONS imply " + std::to_string(voxel_count) +
        " voxels but CELL_DATA is " + std::to_string(cell_data) +
        " (the file contradicts its own header)");
  }

  const std::vector<std::string> scalars =
      tokenize(readLine(in, line_no, context, "SCALARS line"));
  if (scalars.size() != 3 || scalars[0] != "SCALARS") {
    throw std::runtime_error(lineContext(context, line_no) +
                             ": malformed SCALARS line (expected "
                             "'SCALARS <name> <dtype>')");
  }
  const ScalarType type =
      requireScalarType(scalars[2], lineContext(context, line_no));

  const std::vector<std::string> lookup =
      tokenize(readLine(in, line_no, context, "LOOKUP_TABLE line"));
  if (lookup.empty() || lookup[0] != "LOOKUP_TABLE") {
    throw std::runtime_error(
        lineContext(context, line_no) +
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
  header.scalar_type = toPublicScalar(type);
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

VoxelHeader readAndBroadcastVtkHeader(const std::string& path,
                                      const std::string& context, MPI_Comm comm,
                                      void* opaque_comm, int rank,
                                      std::ifstream& ascii_in) {
  VoxelHeader header;
  bool header_ok = true;
  std::string header_err;
  if (rank == 0) {
    try {
      std::ifstream in(path, std::ios::binary);
      if (!in) {
        throw std::runtime_error("readStructureParallel: cannot open " + path +
                                 " for reading");
      }
      header = parseVtkHeader(in, context);
      if (header.binary) {
        in.seekg(0, std::ios::end);
        const std::ifstream::pos_type end_pos = in.tellg();
        if (end_pos < 0 ||
            static_cast<std::size_t>(end_pos) < header.data_offset) {
          throw std::runtime_error(context + ": cannot determine file size");
        }
        const std::size_t payload_bytes =
            static_cast<std::size_t>(end_pos) - header.data_offset;
        const ScalarType st = toInternalScalar(header.scalar_type);
        const std::size_t width = elementSize(st);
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
      core::collectiveFailure(header_ok, header_err, opaque_comm);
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
  std::uint64_t u64s[2] = {
      static_cast<std::uint64_t>(header.data_offset),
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
  return header;
}

void readBinarySlabParallel(const std::string& path, const VoxelHeader& header,
                            ScalarType st, const std::array<int, 3>& origin,
                            const std::array<int, 3>& local_extents,
                            std::size_t local_count, MPI_Comm comm,
                            void* opaque_comm, VoxelSlab& slab) {
  const std::size_t width = elementSize(st);
  MpiFileGuard fh;
  const int open_rc = MPI_File_open(comm, path.c_str(), MPI_MODE_RDONLY,
                                    MPI_INFO_NULL, fh.ptr());
  const std::string open_fail = core::collectiveFailure(
      open_rc == MPI_SUCCESS,
      "readStructureParallel: MPI_File_open failed on " + path, opaque_comm);
  if (!open_fail.empty()) {
    throw std::runtime_error(open_fail);
  }

  MpiTypeGuard elem_type;
  MpiTypeGuard file_type;
  core::collectiveGuard(opaque_comm, "readStructureParallel view", [&] {
    if (MPI_Type_contiguous(static_cast<int>(width), MPI_BYTE,
                            elem_type.ptr()) != MPI_SUCCESS ||
        MPI_Type_commit(elem_type.ptr()) != MPI_SUCCESS) {
      throw std::runtime_error(
          "readStructureParallel: failed to build MPI element type");
    }
    int sizes[3] = {header.nz, header.ny, header.nx};
    int subsizes[3] = {local_extents[2], local_extents[1], local_extents[0]};
    int starts[3] = {origin[2], origin[1], origin[0]};
    if (MPI_Type_create_subarray(3, sizes, subsizes, starts, MPI_ORDER_C,
                                 elem_type.get(),
                                 file_type.ptr()) != MPI_SUCCESS ||
        MPI_Type_commit(file_type.ptr()) != MPI_SUCCESS) {
      throw std::runtime_error(
          "readStructureParallel: failed to build MPI subarray type");
    }
    if (MPI_File_set_view(fh.get(),
                          static_cast<MPI_Offset>(header.data_offset),
                          elem_type.get(), file_type.get(), "native",
                          MPI_INFO_NULL) != MPI_SUCCESS) {
      throw std::runtime_error(
          "readStructureParallel: MPI_File_set_view failed");
    }
  });

  std::vector<char> raw(local_count * width);
  const int read_rc =
      MPI_File_read_all(fh.get(), raw.data(), static_cast<int>(local_count),
                        elem_type.get(), MPI_STATUS_IGNORE);
  const int close_rc = fh.close();
  const std::string io_fail = core::collectiveFailure(
      read_rc == MPI_SUCCESS && close_rc == MPI_SUCCESS,
      "readStructureParallel: MPI_File_read_all failed", opaque_comm);
  if (!io_fail.empty()) {
    throw std::runtime_error(io_fail);
  }
  decodeBinaryInto(raw, st, local_count, slab.ids, slab.values);
}

void readAsciiSlabParallel(std::ifstream& ascii_in, const std::string& context,
                           const VoxelHeader& header, ScalarType st,
                           const std::array<int, 3>& origin,
                           const std::array<int, 3>& local_extents,
                           std::size_t local_count, MPI_Comm comm,
                           void* opaque_comm, int rank, int np,
                           VoxelSlab& slab) {
  // Rank 0 streams one z-plane (nx * ny) at a time and distributes only each
  // rank's local slice, keeping memory O(nx*ny) on rank 0.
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
              throw asciiValueError(context, base_p + q, total_count);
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
              throw asciiValueError(context, base_p + q, total_count);
            }
            plane_vals[q] = static_cast<double>(value);
          } else {
            double value = 0.0;
            if (!(ascii_in >> value)) {
              throw asciiValueError(context, base_p + q, total_count);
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
        core::collectiveFailure(slice_ok, slice_err, opaque_comm);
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
}

}  // namespace

VoxelStructure readStructure(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("readStructure: cannot open " + path +
                             " for reading");
  }
  const std::string context = fileContext(path);
  const VoxelHeader header = parseVtkHeader(in, context);
  const ScalarType type = toInternalScalar(header.scalar_type);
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
    const std::size_t width = elementSize(type);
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
    decodeBinaryPayload(bytes, type, voxel_count, structure);
  } else {
    decodeAsciiPayload(in, type, voxel_count, context, structure);
  }
  return structure;
}

VoxelSlab readStructureParallel(const std::string& path, void* mpi_comm,
                                const std::array<int, 3>& origin,
                                const std::array<int, 3>& local_extents) {
  MPI_Comm comm = core::toMpiComm(mpi_comm);
  void* const opaque_comm = core::fromMpiComm(comm);
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &np);

  core::collectiveGuard(opaque_comm, "readStructureParallel preflight", [&] {
    if (path.empty()) {
      throw std::invalid_argument(
          "readStructureParallel: path must not be empty");
    }
    if (origin[0] < 0 || origin[1] < 0 || origin[2] < 0) {
      throw std::invalid_argument(
          "readStructureParallel: origin must be non-negative");
    }
    if (local_extents[0] <= 0 || local_extents[1] <= 0 ||
        local_extents[2] <= 0) {
      throw std::invalid_argument(
          "readStructureParallel: local extents must be positive");
    }
  });

  const std::string context = "readStructureParallel: " + path;
  std::ifstream ascii_in;
  const VoxelHeader header =
      readAndBroadcastVtkHeader(path, context, comm, opaque_comm, rank, ascii_in);

  core::collectiveGuard(opaque_comm, "readStructureParallel box", [&] {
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
          "readStructureParallel: local box leaves global structure");
    }
  });

  const std::size_t local_count = static_cast<std::size_t>(local_extents[0]) *
                                  static_cast<std::size_t>(local_extents[1]) *
                                  static_cast<std::size_t>(local_extents[2]);
  core::collectiveGuard(opaque_comm, "readStructureParallel count", [&] {
    if (local_count >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::runtime_error(
          "readStructureParallel: local slab exceeds MPI count range");
    }
  });

  VoxelSlab slab;
  slab.header = header;
  slab.origin = origin;
  slab.extents = local_extents;
  const ScalarType st = toInternalScalar(header.scalar_type);

  if (header.binary) {
    readBinarySlabParallel(path, header, st, origin, local_extents, local_count,
                           comm, opaque_comm, slab);
  } else {
    readAsciiSlabParallel(ascii_in, context, header, st, origin, local_extents,
                          local_count, comm, opaque_comm, rank, np, slab);
  }
  return slab;
}

}  // namespace voxel
}  // namespace alouette
