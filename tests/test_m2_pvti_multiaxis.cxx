// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m2_pvti_multiaxis.cxx
 * \brief Two-axis `.pvti` output: shared layers in y and z, read by real VTK.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kNx = 32;
constexpr int kNy = 32;
constexpr int kNz = 4;  // thin: np=8 forces the two-axis y/z split
constexpr double kLx = 16.0;
constexpr double kLy = 16.0;
constexpr double kLz = 2.0;
constexpr double kDt = 0.05;
constexpr double kPi = 3.14159265358979323846;

// Parse `<Piece Extent="a b c d e f"` occurrences out of a VTK XML body.
// The key includes `<Piece ` so the collector's WholeExtent is not counted.
std::vector<std::array<int, 6>> parse_extents(const std::string& body) {
  std::vector<std::array<int, 6>> out;
  const std::string key = "<Piece Extent=\"";
  std::size_t pos = 0;
  while ((pos = body.find(key, pos)) != std::string::npos) {
    std::istringstream ls(body.substr(pos + key.size()));
    std::array<int, 6> e{};
    ls >> e[0] >> e[1] >> e[2] >> e[3] >> e[4] >> e[5];
    out.push_back(e);
    pos += key.size();
  }
  return out;
}

std::string slurp(const std::string& path) {
  std::ifstream in(path);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

}  // namespace

/**
 * \brief Test body.
 * \param script  Path to scripts/verify_vti.sh (the real VTK reader).
 * \param out_dir Output directory for the frame.
 * \return 0 on success, non-zero if any check failed.
 */
static int run(const std::string& script, const std::string& out_dir) {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kNx, kNy, kNz, kLx, kLy, kLz);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);

  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const int z0 = solver.local_z0();
  const int lnx = solver.field(0).extent(0);
  const int lny = solver.field(0).extent(1);
  const int lnz = solver.field(0).extent(2);
  for (int k = 0; k < lnz; ++k) {
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        const double gx = static_cast<double>(x0 + i) / kNx;
        const double gy = static_cast<double>(y0 + j) / kNy;
        const double gz = static_cast<double>(z0 + k) / kNz;
        solver.field(0).host(i, j, k) =
            0.1 * std::sin(2.0 * kPi * (gx + 2.0 * gy + 3.0 * gz));
      }
    }
  }
  for (int n = 0; n < 5; ++n) {
    solver.step();
  }

  // The two-axis path is the point of the test: np > Nz must split both y and
  // z. Fail loudly rather than silently testing the single-axis path.
  int failures = 0;
  if (np <= kNz || lny >= kNy || lnz >= kNz) {
    if (rank == 0) {
      std::fprintf(stderr,
                   "FAIL: np=%d on %dx%dx%d did not split both y and z "
                   "(local ny=%d nz=%d); run this test with np > %d\n",
                   np, kNx, kNy, kNz, lny, lnz, kNz);
    }
    ++failures;
  }

  alouette::OutputSeries out(out_dir, "m2_multiaxis",
                             alouette::output_grid(solver.grid()),
                             alouette::Runtime::mpi_comm());
  out.add("u0", solver.field(0));
  out.write(solver.time());
  const std::string frame = out.frame_path(0);

  if (rank == 0) {
    // 1. The real VTK reader accepts the mosaic. This is the authoritative
    //    check: a missing y or z shared layer, or a hole at the corner, makes
    //    vtkXMLPImageDataReader reject the file or return a broken image.
    const std::string command = "bash " + script + " " + out_dir + " 2>&1";
    const int status = std::system(command.c_str());
    if (status != 0) {
      std::fprintf(stderr, "FAIL: verify_vti.sh rejected the mosaic (status %d)\n",
                   status);
      ++failures;
    } else {
      std::printf("ok    real VTK reader accepted the two-axis mosaic\n");
    }

    // 2. Structural checks: every piece spans the whole x, and the y and z
    //    piece lengths sum to MORE than the global extents (the shared layers).
    const std::string body = slurp(frame);
    const std::vector<std::array<int, 6>> extents = parse_extents(body);
    if (static_cast<int>(extents.size()) != np) {
      std::fprintf(stderr, "FAIL: %zu pieces in the .pvti, expected %d\n",
                   extents.size(), np);
      ++failures;
    }
    long long y_sum = 0;
    long long z_sum = 0;
    int y_lo = kNy;
    int y_hi = -1;
    int z_lo = kNz;
    int z_hi = -1;
    for (const std::array<int, 6>& e : extents) {
      if (e[0] != 0 || e[1] != kNx - 1) {
        std::fprintf(stderr, "FAIL: piece x extent [%d,%d] is not [0,%d]\n",
                     e[0], e[1], kNx - 1);
        ++failures;
      }
      y_sum += static_cast<long long>(e[3]) - e[2] + 1;
      z_sum += static_cast<long long>(e[5]) - e[4] + 1;
      y_lo = std::min(y_lo, e[2]);
      y_hi = std::max(y_hi, e[3]);
      z_lo = std::min(z_lo, e[4]);
      z_hi = std::max(z_hi, e[5]);
    }
    if (y_lo != 0 || y_hi != kNy - 1 || z_lo != 0 || z_hi != kNz - 1) {
      std::fprintf(stderr,
                   "FAIL: piece coverage y [%d,%d] z [%d,%d], expected "
                   "[0,%d] and [0,%d]\n",
                   y_lo, y_hi, z_lo, z_hi, kNy - 1, kNz - 1);
      ++failures;
    }
    if (y_sum <= kNy) {
      std::fprintf(stderr,
                   "FAIL: y pieces sum to %lld, not more than %d: no shared "
                   "layer in y\n",
                   y_sum, kNy);
      ++failures;
    }
    if (z_sum <= kNz) {
      std::fprintf(stderr,
                   "FAIL: z pieces sum to %lld, not more than %d: no shared "
                   "layer in z\n",
                   z_sum, kNz);
      ++failures;
    }
    if (failures == 0) {
      std::printf("ok    two-axis mosaic: %zu pieces, y sum %lld > %d, "
                  "z sum %lld > %d\n",
                  extents.size(), y_sum, kNy, z_sum, kNz);
    }
  }

  MPI_Barrier(MPI_COMM_WORLD);
  if (failures != 0) {
    if (rank == 0) {
      std::fprintf(stderr, "FAIL: m2.pvti_multiaxis: %d check(s) failed\n",
                   failures);
    }
    return 1;
  }
  if (rank == 0) {
    std::printf("PASS: m2.pvti_multiaxis (32x32x4, np=%d, real VTK reader)\n",
                np);
  }
  return 0;
}

/**
 * \brief Test entry point.
 * \param argc Expects the verify script and the output directory.
 * \param argv `argv[1]` = verify_vti.sh, `argv[2]` = output directory.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <verify_vti.sh> <out_dir>\n", argv[0]);
    return 2;
  }
  // Read the arguments BEFORE MPI_Init: MPI may remove its own arguments and
  // shift argv.
  const std::string script = argv[1];
  const std::string out_dir = argv[2];
  alouette::Runtime::init(argc, argv);
  const int rc = run(script, out_dir);
  alouette::Runtime::finalize();
  return rc;
}
