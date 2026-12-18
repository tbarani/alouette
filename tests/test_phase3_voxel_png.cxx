// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_phase3_voxel_png.cxx
 * \brief Phase 3 tests for parallel voxel reading and libpng 1/2/4/8/16-bit + palette + Adam7 PNGs.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/io/png.h"
#include "alouette/io/voxel.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_phase3_voxel_png: " + msg);
  }
}

template <typename UInt>
void append_be(std::vector<unsigned char>& out, UInt v) {
  for (int b = static_cast<int>(sizeof(UInt)) - 1; b >= 0; --b) {
    out.push_back(static_cast<unsigned char>((v >> (8 * b)) & 0xFFu));
  }
}

void append_be_float64(std::vector<unsigned char>& out, double v) {
  append_be<std::uint64_t>(out, std::bit_cast<std::uint64_t>(v));
}

std::uint32_t png_crc32(const unsigned char* data, std::size_t len) {
  std::uint32_t crc = 0xFFFFFFFFu;
  for (std::size_t i = 0; i < len; ++i) {
    crc ^= static_cast<std::uint32_t>(data[i]);
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc & 1u) != 0u ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
    }
  }
  return crc ^ 0xFFFFFFFFu;
}

void append_png_chunk(std::vector<unsigned char>& out, const char (&type)[5],
                      const std::vector<unsigned char>& data) {
  append_be<std::uint32_t>(out, static_cast<std::uint32_t>(data.size()));
  const std::size_t crc_start = out.size();
  for (int i = 0; i < 4; ++i) {
    out.push_back(static_cast<unsigned char>(type[i]));
  }
  out.insert(out.end(), data.begin(), data.end());
  const std::uint32_t crc =
      png_crc32(out.data() + crc_start, out.size() - crc_start);
  append_be<std::uint32_t>(out, crc);
}

std::vector<unsigned char> zlib_store(const std::vector<unsigned char>& raw) {
  std::vector<unsigned char> out;
  out.push_back(0x78u);
  out.push_back(0x01u);

  std::size_t pos = 0;
  do {
    const std::size_t chunk = std::min<std::size_t>(65535u, raw.size() - pos);
    const bool last = (pos + chunk == raw.size());
    out.push_back(last ? 0x01u : 0x00u);
    const std::uint16_t len = static_cast<std::uint16_t>(chunk);
    const std::uint16_t nlen = static_cast<std::uint16_t>(~len);
    out.push_back(static_cast<unsigned char>(len & 0xFFu));
    out.push_back(static_cast<unsigned char>((len >> 8) & 0xFFu));
    out.push_back(static_cast<unsigned char>(nlen & 0xFFu));
    out.push_back(static_cast<unsigned char>((nlen >> 8) & 0xFFu));
    out.insert(out.end(), raw.begin() + static_cast<std::ptrdiff_t>(pos),
               raw.begin() + static_cast<std::ptrdiff_t>(pos + chunk));
    pos += chunk;
  } while (pos < raw.size());

  std::uint32_t s1 = 1;
  std::uint32_t s2 = 0;
  for (unsigned char b : raw) {
    s1 = (s1 + b) % 65521u;
    s2 = (s2 + s1) % 65521u;
  }
  append_be<std::uint32_t>(out, (s2 << 16) | s1);
  return out;
}

std::vector<unsigned char> pack_scanline(const std::vector<std::uint16_t>& row,
                                         int bit_depth, int color_type) {
  std::vector<unsigned char> line;
  line.push_back(0u);  // filter type 0
  if (color_type == 2) {  // RGB 8-bit
    for (std::uint16_t v : row) {
      line.push_back(static_cast<unsigned char>(v & 0xFFu));
      line.push_back(static_cast<unsigned char>((v + 1) & 0xFFu));
      line.push_back(static_cast<unsigned char>((v + 2) & 0xFFu));
    }
    return line;
  }
  if (color_type == 4) {  // Gray+Alpha 8-bit
    for (std::uint16_t v : row) {
      line.push_back(static_cast<unsigned char>(v & 0xFFu));
      line.push_back(255u);
    }
    return line;
  }
  if (color_type == 6) {  // RGBA 8-bit
    for (std::uint16_t v : row) {
      line.push_back(static_cast<unsigned char>(v & 0xFFu));
      line.push_back(0u);
      line.push_back(0u);
      line.push_back(255u);
    }
    return line;
  }
  if (bit_depth == 16) {
    for (std::uint16_t v : row) {
      append_be<std::uint16_t>(line, v);
    }
    return line;
  }
  if (bit_depth == 8) {
    for (std::uint16_t v : row) {
      line.push_back(static_cast<unsigned char>(v & 0xFFu));
    }
    return line;
  }
  const int spp = 8 / bit_depth;
  const unsigned mask = (1u << bit_depth) - 1u;
  unsigned char cur = 0;
  int count_in_byte = 0;
  for (std::uint16_t v : row) {
    const int shift = 8 - bit_depth * (count_in_byte + 1);
    cur = static_cast<unsigned char>(cur | ((v & mask) << shift));
    ++count_in_byte;
    if (count_in_byte == spp) {
      line.push_back(cur);
      cur = 0;
      count_in_byte = 0;
    }
  }
  if (count_in_byte > 0) {
    line.push_back(cur);
  }
  return line;
}

std::vector<unsigned char> build_png(
    int w, int h, int bit_depth, int color_type, bool interlaced,
    const std::vector<std::uint16_t>& pixels) {
  std::vector<unsigned char> png = {0x89u, 0x50u, 0x4Eu, 0x47u,
                                    0x0Du, 0x0Au, 0x1Au, 0x0Au};
  std::vector<unsigned char> ihdr;
  append_be<std::uint32_t>(ihdr, static_cast<std::uint32_t>(w));
  append_be<std::uint32_t>(ihdr, static_cast<std::uint32_t>(h));
  ihdr.push_back(static_cast<unsigned char>(bit_depth));
  ihdr.push_back(static_cast<unsigned char>(color_type));
  ihdr.push_back(0u);
  ihdr.push_back(0u);
  ihdr.push_back(interlaced ? 1u : 0u);
  append_png_chunk(png, "IHDR", ihdr);

  if (color_type == 3) {
    const int n_entries = (bit_depth < 8) ? (1 << bit_depth) : 256;
    std::vector<unsigned char> plte;
    plte.reserve(static_cast<std::size_t>(n_entries) * 3);
    for (int i = 0; i < n_entries; ++i) {
      // Deliberately distinct RGB values so palette->RGB expansion would fail.
      plte.push_back(static_cast<unsigned char>((255 - i) & 0xFF));
      plte.push_back(static_cast<unsigned char>((i * 37) & 0xFF));
      plte.push_back(static_cast<unsigned char>((i * 73 + 11) & 0xFF));
    }
    append_png_chunk(png, "PLTE", plte);
  }

  std::vector<unsigned char> raw;
  if (!interlaced) {
    for (int y = 0; y < h; ++y) {
      std::vector<std::uint16_t> row(
          pixels.begin() + static_cast<std::ptrdiff_t>(y) * w,
          pixels.begin() + static_cast<std::ptrdiff_t>(y + 1) * w);
      auto line = pack_scanline(row, bit_depth, color_type);
      raw.insert(raw.end(), line.begin(), line.end());
    }
  } else {
    constexpr int x0[7] = {0, 4, 0, 2, 0, 1, 0};
    constexpr int dx[7] = {8, 8, 4, 4, 2, 2, 1};
    constexpr int y0[7] = {0, 0, 4, 0, 2, 0, 1};
    constexpr int dy[7] = {8, 8, 8, 4, 4, 2, 2};
    for (int p = 0; p < 7; ++p) {
      if (w <= x0[p] || h <= y0[p]) continue;
      for (int y = y0[p]; y < h; y += dy[p]) {
        std::vector<std::uint16_t> row;
        for (int x = x0[p]; x < w; x += dx[p]) {
          row.push_back(pixels[static_cast<std::size_t>(y) * w + x]);
        }
        auto line = pack_scanline(row, bit_depth, color_type);
        raw.insert(raw.end(), line.begin(), line.end());
      }
    }
  }

  append_png_chunk(png, "IDAT", zlib_store(raw));
  append_png_chunk(png, "IEND", {});
  return png;
}

void write_bytes(const std::string& path,
                 const std::vector<unsigned char>& bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  require(static_cast<bool>(out), "cannot write " + path);
  out.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  require(static_cast<bool>(out), "write failed for " + path);
}

void test_png_variants(const std::string& work_dir) {
  using namespace alouette::voxel;
  const int w = 13;
  const int h = 11;

  // 1. Grayscale 1, 2, 4, 8, 16-bit (both sequential and Adam7 interlaced).
  for (int bd : {1, 2, 4, 8, 16}) {
    for (bool interlace : {false, true}) {
      std::vector<std::uint16_t> expected(static_cast<std::size_t>(w) * h);
      const std::uint32_t mod = (bd == 16) ? 65535u : (1u << bd);
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          std::uint16_t v =
              static_cast<std::uint16_t>((7 * x + 13 * y + 3) % mod);
          if (bd == 16) {
            v = static_cast<std::uint16_t>(0x1200u + (x * 17 + y * 31));
          }
          expected[static_cast<std::size_t>(y) * w + x] = v;
        }
      }
      const std::string p = work_dir + "/gray_" + std::to_string(bd) + "_" +
                            (interlace ? "adam7" : "seq") + ".png";
      write_bytes(p, build_png(w, h, bd, 0, interlace, expected));
      const VoxelStructure s = read_png_gray(p);
      require(s.nx == w && s.ny == h && s.nz == 1 && s.integral,
              "gray PNG dims/integral mismatch");
      require(s.ids == expected,
              "gray PNG unpacked values mismatch for depth " + std::to_string(bd));
    }
  }

  // 2. Indexed palette 1, 2, 4, 8-bit (sequential & Adam7).
  for (int bd : {1, 2, 4, 8}) {
    for (bool interlace : {false, true}) {
      std::vector<std::uint16_t> expected(static_cast<std::size_t>(w) * h);
      const std::uint32_t mod = (1u << bd);
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          expected[static_cast<std::size_t>(y) * w + x] =
              static_cast<std::uint16_t>((5 * x + 11 * y + 1) % mod);
        }
      }
      const std::string p = work_dir + "/palette_" + std::to_string(bd) + "_" +
                            (interlace ? "adam7" : "seq") + ".png";
      write_bytes(p, build_png(w, h, bd, 3, interlace, expected));
      const VoxelStructure s = read_png_gray(p);
      require(s.nx == w && s.ny == h && s.nz == 1 && s.integral,
              "palette PNG dims/integral mismatch");
      require(s.ids == expected,
              "palette PNG raw indices mismatch for depth " + std::to_string(bd));
    }
  }

  // 3. Refusals: RGB (2), Gray+Alpha (4), RGBA (6), trailing bytes after IEND.
  const std::vector<std::uint16_t> dummy(16, 1);
  for (int bad_ct : {2, 4, 6}) {
    const std::string p =
        work_dir + "/bad_ct_" + std::to_string(bad_ct) + ".png";
    write_bytes(p, build_png(4, 4, 8, bad_ct, false, dummy));
    bool threw = false;
    try {
      (void)read_png_gray(p);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("color") != std::string::npos;
    }
    require(threw, "failed to refuse color_type " + std::to_string(bad_ct));
  }

  {
    const std::string p = work_dir + "/trailing.png";
    auto bytes = build_png(4, 4, 8, 0, false, dummy);
    bytes.push_back(0xAAu);
    bytes.push_back(0xBBu);
    write_bytes(p, bytes);
    bool threw = false;
    try {
      (void)read_png_gray(p);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("trailing") != std::string::npos;
    }
    require(threw, "failed to refuse trailing bytes after IEND");
  }
}

void write_vtk_u16(const std::string& path, int nx, int ny, int nz, bool binary,
                   const std::vector<std::uint16_t>& ids) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << "# vtk DataFile Version 3.0\n"
      << "test\n"
      << (binary ? "BINARY\n" : "ASCII\n")
      << "DATASET STRUCTURED_POINTS\n"
      << "DIMENSIONS " << nx + 1 << " " << ny + 1 << " "
      << (nz == 1 ? 1 : nz + 1) << "\n"
      << "ORIGIN 0 0 0\n"
      << "SPACING 0.5 0.25 1.0\n"
      << "CELL_DATA " << static_cast<std::size_t>(nx) * ny * nz << "\n"
      << "SCALARS MaterialId unsigned_short\n"
      << "LOOKUP_TABLE default\n";
  if (binary) {
    std::vector<unsigned char> raw;
    raw.reserve(ids.size() * 2);
    for (std::uint16_t v : ids) {
      append_be<std::uint16_t>(raw, v);
    }
    out.write(reinterpret_cast<const char*>(raw.data()),
              static_cast<std::streamsize>(raw.size()));
  } else {
    for (std::size_t i = 0; i < ids.size(); ++i) {
      out << ids[i] << ((i + 1) % static_cast<std::size_t>(nx) == 0 ? '\n' : ' ');
    }
  }
  require(static_cast<bool>(out), "failed writing vtk u16 fixture");
}

void write_vtk_double(const std::string& path, int nx, int ny, int nz,
                      bool binary, const std::vector<double>& vals) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << "# vtk DataFile Version 3.0\n"
      << "test\n"
      << (binary ? "BINARY\n" : "ASCII\n")
      << "DATASET STRUCTURED_POINTS\n"
      << "DIMENSIONS " << nx + 1 << " " << ny + 1 << " "
      << (nz == 1 ? 1 : nz + 1) << "\n"
      << "ORIGIN 0 0 0\n"
      << "SPACING 0.5 0.25 1.0\n"
      << "CELL_DATA " << static_cast<std::size_t>(nx) * ny * nz << "\n"
      << "SCALARS Conductivity double\n"
      << "LOOKUP_TABLE default\n";
  if (binary) {
    std::vector<unsigned char> raw;
    raw.reserve(vals.size() * 8);
    for (double v : vals) {
      append_be_float64(raw, v);
    }
    out.write(reinterpret_cast<const char*>(raw.data()),
              static_cast<std::streamsize>(raw.size()));
  } else {
    for (std::size_t i = 0; i < vals.size(); ++i) {
      out << vals[i] << ((i + 1) % static_cast<std::size_t>(nx) == 0 ? '\n' : ' ');
    }
  }
  require(static_cast<bool>(out), "failed writing vtk double fixture");
}

void test_parallel_voxel(const std::string& work_dir) {
  using namespace alouette::voxel;
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  const int nx = 8;
  const int ny = 6;
  const int nz = 4;
  const std::size_t total = static_cast<std::size_t>(nx) * ny * nz;
  std::vector<std::uint16_t> ids(total);
  std::vector<double> vals(total);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const std::size_t p =
            static_cast<std::size_t>(i) + nx * (j + ny * k);
        ids[p] = static_cast<std::uint16_t>((i + 2 * j + 3 * k) % 3);
        vals[p] = 1.0 + 0.1 * i + 0.01 * j + 0.5 * k;
      }
    }
  }

  const std::string bin_u16 = work_dir + "/vox_bin_u16.vtk";
  const std::string asc_u16 = work_dir + "/vox_asc_u16.vtk";
  const std::string bin_dbl = work_dir + "/vox_bin_dbl.vtk";
  const std::string asc_dbl = work_dir + "/vox_asc_dbl.vtk";
  if (rank == 0) {
    write_vtk_u16(bin_u16, nx, ny, nz, true, ids);
    write_vtk_u16(asc_u16, nx, ny, nz, false, ids);
    write_vtk_double(bin_dbl, nx, ny, nz, true, vals);
    write_vtk_double(asc_dbl, nx, ny, nz, false, vals);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  // Split z across ranks cleanly (or y if np > nz).
  const int oz = (rank * nz) / np;
  const int oz_next = ((rank + 1) * nz) / np;
  const int lnz = (np <= nz) ? (oz_next - oz) : 1;
  const int use_oz = (np <= nz) ? oz : 0;
  const int oy = (np <= nz) ? 0 : (rank * ny) / np;
  const int oy_next = (np <= nz) ? ny : ((rank + 1) * ny) / np;
  const int lny = oy_next - oy;
  const std::array<int, 3> origin{0, oy, use_oz};
  const std::array<int, 3> extents{nx, lny, lnz};

  PhaseMap map;
  map.define(0, 1.25);
  map.define(1, 3.5);
  map.define(2, 7.75);

  for (const std::string& p : {bin_u16, asc_u16}) {
    const VoxelStructure serial = read_structure(p);
    const VoxelSlab slab = read_structure_parallel(
        p, alouette::Runtime::mpi_comm(), origin, extents);
    alouette::Field<double> f_par("par", extents[0], extents[1], extents[2]);
    alouette::Field<double> f_ser("ser", extents[0], extents[1], extents[2]);
    fill_local_slab(slab, map, f_par);
    fill_local(serial, map, origin[0], origin[1], origin[2], f_ser);
    for (int k = 0; k < extents[2]; ++k) {
      for (int j = 0; j < extents[1]; ++j) {
        for (int i = 0; i < extents[0]; ++i) {
          require(f_par.host(i, j, k) == f_ser.host(i, j, k),
                  "parallel integral slab mismatch vs serial");
        }
      }
    }
  }

  for (const std::string& p : {bin_dbl, asc_dbl}) {
    const VoxelStructure serial = read_structure(p);
    const VoxelSlab slab = read_structure_parallel(
        p, alouette::Runtime::mpi_comm(), origin, extents);
    alouette::Field<double> f_par("par", extents[0], extents[1], extents[2]);
    alouette::Field<double> f_ser("ser", extents[0], extents[1], extents[2]);
    fill_local_slab(slab, f_par);
    fill_local(serial, origin[0], origin[1], origin[2], f_ser);
    for (int k = 0; k < extents[2]; ++k) {
      for (int j = 0; j < extents[1]; ++j) {
        for (int i = 0; i < extents[0]; ++i) {
          require(std::abs(f_par.host(i, j, k) - f_ser.host(i, j, k)) < 1e-14,
                  "parallel real slab mismatch vs serial");
        }
      }
    }
  }

  // Out-of-bounds box refusal (coordinated across ranks).
  bool oob_threw = false;
  try {
    (void)read_structure_parallel(bin_u16, alouette::Runtime::mpi_comm(),
                                  {0, 0, 0}, {nx + 1, lny, lnz});
  } catch (const std::exception& e) {
    oob_threw = std::string(e.what()).find("local box") != std::string::npos;
  }
  require(oob_threw, "out-of-bounds parallel slab must throw");

  // Unmapped phase id refusal in fill_local_slab.
  PhaseMap incomplete;
  incomplete.define(0, 1.0);
  const VoxelSlab slab = read_structure_parallel(
      bin_u16, alouette::Runtime::mpi_comm(), origin, extents);
  alouette::Field<double> out("out", extents[0], extents[1], extents[2]);
  bool unmapped_threw = false;
  try {
    fill_local_slab(slab, incomplete, out);
  } catch (const std::out_of_range&) {
    unmapped_threw = true;
  }
  require(unmapped_threw, "unmapped id in fill_local_slab must throw");
}

}  // namespace

/**
 * \brief Entry point for Phase 3 parallel voxel and libpng tests.
 * \param argc Argument count forwarded to Runtime::init.
 * \param argv Argument values forwarded to Runtime::init.
 * \return Zero on success.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int status = 0;
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const std::string work_dir = "phase3_voxel_png_tmp";
  if (rank == 0) {
    std::filesystem::remove_all(work_dir);
    std::filesystem::create_directories(work_dir);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  try {
    if (rank == 0) {
      test_png_variants(work_dir);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    test_parallel_voxel(work_dir);
    if (rank == 0) {
      std::cout << "PASS phase3_voxel_png (parallel voxel + 1/2/4/8/16-bit/palette/Adam7 PNG)\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "FAIL [rank " << rank << "]: " << e.what() << '\n';
    status = 1;
  }

  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    std::filesystem::remove_all(work_dir);
  }
  alouette::Runtime::finalize();
  return status;
}
