// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_phase3_io.cxx
 * \brief Phase 3 tests for binary .vti/.pvti, HDF5+XDMF, and .pvd/.xmf append restart.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/io/Output.h"
#include "alouette/io/pvd.h"
#include "alouette/io/pvti.h"
#include "alouette/io/vti.h"
#include "alouette/io/xdmf.h"

#include <hdf5.h>
#include <mpi.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_phase3_io: " + msg);
  }
}

std::string slurp(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  require(static_cast<bool>(in), "cannot open " + path);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

int base64_val(unsigned char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}

std::vector<unsigned char> decode_base64(const std::string& b64) {
  require(b64.size() % 4 == 0 && !b64.empty(), "invalid base64 length");
  std::vector<unsigned char> out;
  out.reserve((b64.size() / 4) * 3);
  for (std::size_t i = 0; i < b64.size(); i += 4) {
    const int a = base64_val(static_cast<unsigned char>(b64[i]));
    const int b = base64_val(static_cast<unsigned char>(b64[i + 1]));
    const bool pad2 = (b64[i + 2] == '=');
    const bool pad3 = (b64[i + 3] == '=');
    const int c = pad2 ? 0 : base64_val(static_cast<unsigned char>(b64[i + 2]));
    const int d = pad3 ? 0 : base64_val(static_cast<unsigned char>(b64[i + 3]));
    require(a >= 0 && b >= 0 && c >= 0 && d >= 0, "invalid base64 char");
    const std::uint32_t v =
        (static_cast<std::uint32_t>(a) << 18) |
        (static_cast<std::uint32_t>(b) << 12) |
        (static_cast<std::uint32_t>(c) << 6) |
        static_cast<std::uint32_t>(d);
    out.push_back(static_cast<unsigned char>((v >> 16) & 0xFFu));
    if (!pad2) out.push_back(static_cast<unsigned char>((v >> 8) & 0xFFu));
    if (!pad3) out.push_back(static_cast<unsigned char>(v & 0xFFu));
  }
  return out;
}

std::uint64_t read_le_u64(const unsigned char* src) {
  std::uint64_t v = 0;
  for (int b = 0; b < 8; ++b) {
    v |= static_cast<std::uint64_t>(src[b]) << (8 * b);
  }
  return v;
}

std::string trim_ws(const std::string& s) {
  const std::size_t first = s.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return "";
  const std::size_t last = s.find_last_not_of(" \t\r\n");
  return s.substr(first, last - first + 1);
}

void verify_vti_binary_file(const std::string& path,
                            const std::string& array_name,
                            const std::vector<double>& expected) {
  const std::string xml = slurp(path);
  require(xml.find("header_type=\"UInt64\"") != std::string::npos,
          "binary vti missing header_type=\"UInt64\"");
  require(xml.find("byte_order=\"LittleEndian\"") != std::string::npos,
          "binary vti missing byte_order=\"LittleEndian\"");
  const std::string marker = "Name=\"" + array_name + "\" format=\"binary\"";
  const std::size_t mpos = xml.find(marker);
  require(mpos != std::string::npos, "missing binary DataArray " + array_name);
  const std::size_t gt = xml.find('>', mpos);
  const std::size_t close = xml.find("</DataArray>", gt + 1);
  require(gt != std::string::npos && close != std::string::npos,
          "malformed binary DataArray tags");
  const std::string payload = trim_ws(xml.substr(gt + 1, close - gt - 1));
  require(payload.find('\n') == std::string::npos &&
              payload.find('\r') == std::string::npos &&
              payload.find(' ') == std::string::npos,
          "binary base64 payload must be a single contiguous line");
  const std::vector<unsigned char> raw = decode_base64(payload);
  require(raw.size() == 8 + expected.size() * sizeof(double),
          "binary payload byte size mismatch");
  const std::uint64_t hdr_len = read_le_u64(raw.data());
  require(hdr_len == expected.size() * sizeof(double),
          "binary UInt64 byte length header mismatch");
  for (std::size_t k = 0; k < expected.size(); ++k) {
    const double v = std::bit_cast<double>(
        read_le_u64(raw.data() + 8 + k * sizeof(double)));
    require(v == expected[k], "decoded binary vti value mismatch");
  }
}

std::vector<double> read_hdf5_dataset(const std::string& path,
                                      const std::string& dset_name, int nx,
                                      int ny, int nz) {
  const hid_t f = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  require(f >= 0, "cannot open HDF5 snapshot " + path);
  const hid_t d = H5Dopen2(f, ("/" + dset_name).c_str(), H5P_DEFAULT);
  require(d >= 0, "cannot open dataset /" + dset_name);
  const hid_t s = H5Dget_space(d);
  require(H5Sget_simple_extent_ndims(s) == 3, "dataset must be 3D");
  hsize_t dims[3]{};
  H5Sget_simple_extent_dims(s, dims, nullptr);
  require(dims[0] == static_cast<hsize_t>(nz) &&
              dims[1] == static_cast<hsize_t>(ny) &&
              dims[2] == static_cast<hsize_t>(nx),
          "HDF5 dataset shape is not (nz, ny, nx)");
  std::vector<double> vals(static_cast<std::size_t>(nx) * ny * nz);
  require(H5Dread(d, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT,
                  vals.data()) >= 0,
          "H5Dread failed");
  H5Sclose(s);
  H5Dclose(d);
  H5Fclose(f);
  return vals;
}

void test_binary_vti_and_pvti(const std::string& base_dir) {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  if (rank == 0) {
    alouette::Field<double> f2d("phi", 6, 4);
    std::vector<double> expected;
    for (int j = 0; j < 4; ++j) {
      for (int i = 0; i < 6; ++i) {
        const double val = 0.1 * i - 0.25 * j + 1.5;
        f2d.host(i, j) = val;
        expected.push_back(val);
      }
    }
    const std::string bin_path = base_dir + "/single_bin.vti";
    alouette::write_vti_2d(bin_path, "phi", f2d, 0.0, 0.0, 0.5, 0.25,
                           alouette::VtiEncoding::Binary);
    verify_vti_binary_file(bin_path, "phi", expected);

    const std::string asc_path = base_dir + "/single_asc.vti";
    alouette::write_vti_2d(asc_path, "phi", f2d, 0.0, 0.0, 0.5, 0.25);
    const std::string asc = slurp(asc_path);
    require(asc.find("format=\"ascii\"") != std::string::npos,
            "default vti must remain ascii");
    require(asc.find("header_type=") == std::string::npos,
            "ascii vti must not emit header_type");
  }
  MPI_Barrier(MPI_COMM_WORLD);

  // Parallel OutputSeries with VtiBinary (works on 1 or multiple ranks).
  const int nx = 8;
  const int ny = 6;
  const int nz = 4;
  auto fft = alouette::make_heffte_backend(alouette::FftKind::R2C, nx, ny, nz,
                                           alouette::Runtime::mpi_comm());
  const auto lo = fft->inbox_low();
  const auto hi = fft->inbox_high();
  const int lnx = hi[0] - lo[0] + 1;
  const int lny = hi[1] - lo[1] + 1;
  const int lnz = hi[2] - lo[2] + 1;

  alouette::SpectralGrid grid(nx, ny, nz, 4.0, 3.0, 2.0);
  grid.ox0 = lo[0];
  grid.oy0 = lo[1];
  grid.oz0 = lo[2];

  alouette::Field<double> phi("phi", lnx, lny, lnz);
  alouette::Field<double> mu("mu", lnx, lny, lnz);
  std::vector<double> local_phi;
  for (int k = 0; k < lnz; ++k) {
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        const double v = (lo[0] + i) + 10.0 * (lo[1] + j) + 100.0 * (lo[2] + k);
        phi.host(i, j, k) = v;
        mu.host(i, j, k) = -2.0 * v;
        local_phi.push_back(v);
      }
    }
  }

  alouette::OutputSeries series(
      base_dir + "/bin_series", "snap", alouette::output_grid(grid),
      alouette::Runtime::mpi_comm(), alouette::OutputFormat::VtiBinary);
  series.add("phi", phi).add("mu", mu);
  series.write(0.25);

  if (np == 1) {
    verify_vti_binary_file(series.frame_path(0), "phi", local_phi);
  } else if (rank == 0) {
    const std::string pvti = slurp(series.frame_path(0));
    require(pvti.find("<PImageData") != std::string::npos, "missing PImageData");
    for (int r = 0; r < np; ++r) {
      const std::string piece =
          base_dir + "/bin_series/snap_000000_r" + std::to_string(r) + ".vti";
      const std::string piece_xml = slurp(piece);
      require(piece_xml.find("format=\"binary\"") != std::string::npos,
              "pvti piece must use binary encoding");
      require(piece_xml.find("header_type=\"UInt64\"") != std::string::npos,
              "pvti piece missing UInt64 header_type");
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

void test_hdf5_xdmf_and_append(const std::string& base_dir, int nz) {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  const int nx = 8;
  const int ny = 6;
  auto fft = alouette::make_heffte_backend(alouette::FftKind::R2C, nx, ny, nz,
                                           alouette::Runtime::mpi_comm());
  const auto lo = fft->inbox_low();
  const auto hi = fft->inbox_high();
  const int lnx = hi[0] - lo[0] + 1;
  const int lny = hi[1] - lo[1] + 1;
  const int lnz = hi[2] - lo[2] + 1;

  alouette::SpectralGrid grid(nx, ny, nz, 8.0, 6.0, nz == 1 ? 1.0 : 4.0);
  grid.ox0 = lo[0];
  grid.oy0 = lo[1];
  grid.oz0 = lo[2];

  alouette::Field<double> phi("phi", lnx, lny, lnz);
  alouette::Field<double> mu("mu", lnx, lny, lnz);
  auto fill_fields = [&](double t) {
    for (int k = 0; k < lnz; ++k) {
      for (int j = 0; j < lny; ++j) {
        for (int i = 0; i < lnx; ++i) {
          const int gi = lo[0] + i;
          const int gj = lo[1] + j;
          const int gk = lo[2] + k;
          phi.host(i, j, k) = t + 0.01 * (gi + nx * (gj + ny * gk));
          mu.host(i, j, k) = 2.0 * phi.host(i, j, k);
        }
      }
    }
  };

  const std::string xdmf_dir = base_dir + "/xdmf_nz" + std::to_string(nz);
  {
    alouette::OutputSeries series(xdmf_dir, "run", alouette::output_grid(grid),
                                 alouette::Runtime::mpi_comm(),
                                 alouette::OutputFormat::Hdf5Xdmf);
    series.add("phi", phi).add("mu", mu);
    for (int f = 0; f < 4; ++f) {
      const double t = 0.5 * f;
      fill_fields(t);
      series.write(t);
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);

  if (rank == 0) {
    const std::string xmf = slurp(xdmf_dir + "/run.xmf");
    require(xmf.find("TopologyType=\"3DCoRectMesh\"") != std::string::npos,
            "XDMF must always use 3DCoRectMesh");
    const std::string dims =
        std::to_string(nz) + " " + std::to_string(ny) + " " + std::to_string(nx);
    require(xmf.find("Dimensions=\"" + dims + "\"") != std::string::npos,
            "XDMF missing (Nz Ny Nx) Dimensions");
    require(xmf.find("run_000000.h5:/phi") != std::string::npos &&
                xmf.find("run_000003.h5:/mu") != std::string::npos,
            "XDMF missing HDF5 DataItem references");
    if (nz == 1) {
      require(xmf.find(">0 0 0</DataItem>") != std::string::npos,
              "2D XDMF Origin must start with 0");
      require(xmf.find(">1 1 1</DataItem>") != std::string::npos,
              "2D XDMF DxDyDz must start with 1");
    }
    const auto vals = read_hdf5_dataset(xdmf_dir + "/run_000002.h5", "phi",
                                        nx, ny, nz);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const std::size_t idx =
              static_cast<std::size_t>(i) + nx * (j + ny * k);
          const double want = 1.0 + 0.01 * static_cast<double>(idx);
          require(std::abs(vals[idx] - want) < 1e-15,
                  "HDF5 snapshot data mismatch");
        }
      }
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);

  // Resume with append = true and restart_time = 1.0 -> keeps 0.0 and 0.5
  // (frames 0 and 1), drops 1.0 and 1.5, broadcasts frame_ == 2 to all ranks.
  {
    alouette::OutputSeries resumed(xdmf_dir, "run", alouette::output_grid(grid),
                                   alouette::Runtime::mpi_comm(),
                                   alouette::OutputFormat::Hdf5Xdmf, true, 1.0);
    require(resumed.frame_count() == 2,
            "resumed OutputSeries frame_count must be 2 on every rank");
    resumed.add("phi", phi).add("mu", mu);
    fill_fields(1.25);
    resumed.write(1.25);
    require(resumed.frame_count() == 3, "post-append frame_count mismatch");
  }
  MPI_Barrier(MPI_COMM_WORLD);

  if (rank == 0) {
    const std::string xmf = slurp(xdmf_dir + "/run.xmf");
    require(xmf.find("<Time Value=\"0\"/>") != std::string::npos,
            "retained t=0 missing");
    require(xmf.find("<Time Value=\"0.5\"/>") != std::string::npos,
            "retained t=0.5 missing");
    require(xmf.find("<Time Value=\"1\"/>") == std::string::npos,
            "dropped t=1.0 still present");
    require(xmf.find("<Time Value=\"1.5\"/>") == std::string::npos,
            "dropped t=1.5 still present");
    require(xmf.find("<Time Value=\"1.25\"/>") != std::string::npos,
            "appended t=1.25 missing");
    require(xmf.find("run_000002.h5:/phi") != std::string::npos,
            "resumed frame did not reuse _000002");

    // Check PvdWriter append/restart_time directly as well.
    const std::string pvd_path = base_dir + "/append_test.pvd";
    {
      alouette::PvdWriter pw(pvd_path);
      pw.append(0.0, "f_000000.vti");
      pw.append(0.25, "f_000001.vti");
      pw.append(0.5, "f_000002.vti");
      pw.append(0.75, "f_000003.vti");
      require(pw.entry_count() == 4 && pw.next_frame_index() == 4,
              "PvdWriter count/index mismatch");
    }
    {
      alouette::PvdWriter pw(pvd_path, true, 0.5);
      require(pw.entry_count() == 2 && pw.next_frame_index() == 2,
              "PvdWriter restart_time trim mismatch");
      pw.append(0.6, "f_000002.vti");
      require(pw.entry_count() == 3 && pw.next_frame_index() == 3,
              "PvdWriter post-append count/index mismatch");
    }
    const std::string pvd = slurp(pvd_path);
    require(pvd.find("timestep=\"0.5\"") == std::string::npos &&
                pvd.find("timestep=\"0.75\"") == std::string::npos &&
                pvd.find("timestep=\"0.6\"") != std::string::npos,
            "PvdWriter retained/appended entries wrong");

    // Append with NaN restart_time retains all entries.
    {
      alouette::PvdWriter pw(pvd_path, true,
                             std::numeric_limits<double>::quiet_NaN());
      require(pw.entry_count() == 3 && pw.next_frame_index() == 3,
              "PvdWriter append with NaN dropped entries");
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

}  // namespace

/**
 * \brief Entry point for Phase 3 I/O tests.
 * \param argc Argument count forwarded to Runtime::init.
 * \param argv Argument values forwarded to Runtime::init.
 * \return Zero on success.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int status = 0;
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const std::string work_dir = "phase3_io_tmp";
  if (rank == 0) {
    std::filesystem::remove_all(work_dir);
    std::filesystem::create_directories(work_dir);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  try {
    test_binary_vti_and_pvti(work_dir);
    test_hdf5_xdmf_and_append(work_dir, 1);
    test_hdf5_xdmf_and_append(work_dir, 4);
    if (rank == 0) {
      std::cout << "PASS phase3_io (binary vti/pvti, HDF5+XDMF, pvd/xmf append)\n";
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
