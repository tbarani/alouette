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

  // Distinct analytical 3D marker field so every voxel of every .vti piece
  // (including the y-halo seam for k >= 1, the z-halo seam, and the (ny, nz)
  // corner) is verified against f(gi, gj, gk) = 10000*gk + 100*gj + gi.
  alouette::Field<double> exact("exact", lnx, lny, lnz);
  for (int k = 0; k < lnz; ++k) {
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        const int gi = x0 + i;
        const int gj = y0 + j;
        const int gk = z0 + k;
        exact.host(i, j, k) = 10000.0 * static_cast<double>(gk) +
                              100.0 * static_cast<double>(gj) +
                              static_cast<double>(gi);
      }
    }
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
  out.add("exact", exact);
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

    // 3. Verify (a) the full stitched mosaic via vtkXMLPImageDataReader and
    //    (b) EVERY .vti piece XML (<Piece Extent>, <DataArray Name="exact">
    //    element count, and every voxel including the y-halo seam for k >= 1,
    //    the z-halo seam, and the (ny, nz) corner) matches 10000*gk + 100*gj + gi.
    const std::string piece_cmd =
        "env -u LD_LIBRARY_PATH -u PYTHONPATH -u PYTHONHOME "
        "/usr/bin/python3 - \"" +
        frame + "\" \"" + std::to_string(kNx) + "\" \"" +
        std::to_string(kNy) + "\" \"" + std::to_string(kNz) + "\" <<'PY'\n"
        "import os, re, sys, vtk\n"
        "import xml.etree.ElementTree as ET\n"
        "pvti_path = sys.argv[1]\n"
        "nx_g, ny_g, nz_g = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])\n"
        "pvti_dir = os.path.dirname(pvti_path)\n"
        "pr = vtk.vtkXMLPImageDataReader()\n"
        "pr.SetFileName(pvti_path)\n"
        "pr.Update()\n"
        "pimg = pr.GetOutput()\n"
        "if pimg is None or pimg.GetNumberOfPoints() != nx_g * ny_g * nz_g:\n"
        "    print('FAIL: stitched mosaic point count mismatch on', pvti_path)\n"
        "    sys.exit(1)\n"
        "pext = pimg.GetExtent()\n"
        "if pext != (0, nx_g - 1, 0, ny_g - 1, 0, nz_g - 1):\n"
        "    print(f'FAIL: stitched mosaic extent {pext} != {(0, nx_g - 1, 0, ny_g - 1, 0, nz_g - 1)}')\n"
        "    sys.exit(1)\n"
        "parr = pimg.GetPointData().GetArray('exact')\n"
        "if parr is None:\n"
        "    print('FAIL: stitched mosaic missing exact array')\n"
        "    sys.exit(1)\n"
        "for gk in range(nz_g):\n"
        "    for gj in range(ny_g):\n"
        "        for gi in range(nx_g):\n"
        "            pid = pimg.ComputePointId([gi, gj, gk])\n"
        "            got = parr.GetTuple1(pid)\n"
        "            want = 10000.0 * gk + 100.0 * gj + gi\n"
        "            if abs(got - want) > 1e-12:\n"
        "                print(f'FAIL: mosaic ({gi},{gj},{gk}): got {got}, want {want}')\n"
        "                sys.exit(1)\n"
        "txt = open(pvti_path, encoding='utf-8').read()\n"
        "pieces = re.findall(\n"
        "    r'<Piece\\s+Extent=\"(-?\\d+) (-?\\d+) (-?\\d+) (-?\\d+) (-?\\d+) (-?\\d+)\"\\s+Source=\"([^\"]+)\"',\n"
        "    txt)\n"
        "if not pieces:\n"
        "    print('FAIL: no pieces with Source found in', pvti_path)\n"
        "    sys.exit(1)\n"
        "checked_voxels = 0\n"
        "saw_y_seam_k_ge_1 = False\n"
        "saw_z_seam = False\n"
        "saw_corner = False\n"
        "for sx0, sx1, sy0, sy1, sz0, sz1, src in pieces:\n"
        "    x0, x1, y0, y1, z0, z1 = map(int, (sx0, sx1, sy0, sy1, sz0, sz1))\n"
        "    vti_path = os.path.join(pvti_dir, src) if pvti_dir else src\n"
        "    root = ET.parse(vti_path).getroot()\n"
        "    piece = root.find('.//ImageData/Piece')\n"
        "    if piece is None or 'Extent' not in piece.attrib:\n"
        "        print('FAIL: missing Piece Extent in', vti_path)\n"
        "        sys.exit(1)\n"
        "    ext = tuple(int(v) for v in piece.attrib['Extent'].split())\n"
        "    if ext != (x0, x1, y0, y1, z0, z1):\n"
        "        print(f'FAIL: {src} <Piece Extent> {ext} != {(x0, x1, y0, y1, z0, z1)}')\n"
        "        sys.exit(1)\n"
        "    da = piece.find(\"./PointData/DataArray[@Name='exact']\")\n"
        "    if da is None:\n"
        "        print(f'FAIL: {src} missing exact DataArray')\n"
        "        sys.exit(1)\n"
        "    vals = [float(t) for t in (da.text or '').split()]\n"
        "    nx_p, ny_p, nz_p = x1 - x0 + 1, y1 - y0 + 1, z1 - z0 + 1\n"
        "    if len(vals) != nx_p * ny_p * nz_p:\n"
        "        print(f'FAIL: {src} exact count {len(vals)} != {nx_p * ny_p * nz_p}')\n"
        "        sys.exit(1)\n"
        "    has_y_halo = (y1 < ny_g - 1)\n"
        "    has_z_halo = (z1 < nz_g - 1)\n"
        "    if has_y_halo and z1 >= 1:\n"
        "        saw_y_seam_k_ge_1 = True\n"
        "    if has_z_halo:\n"
        "        saw_z_seam = True\n"
        "    if has_y_halo and has_z_halo:\n"
        "        saw_corner = True\n"
        "    for gk in range(z0, z1 + 1):\n"
        "        for gj in range(y0, y1 + 1):\n"
        "            for gi in range(x0, x1 + 1):\n"
        "                idx = ((gk - z0) * ny_p + (gj - y0)) * nx_p + (gi - x0)\n"
        "                got = vals[idx]\n"
        "                want = 10000.0 * gk + 100.0 * gj + gi\n"
        "                if abs(got - want) > 1e-12:\n"
        "                    print(f'FAIL: {src} ({gi},{gj},{gk}): got {got}, want {want}')\n"
        "                    sys.exit(1)\n"
        "                checked_voxels += 1\n"
        "if not (saw_y_seam_k_ge_1 and saw_z_seam and saw_corner):\n"
        "    print(f'FAIL: missing two-axis seam coverage: y_k>=1={saw_y_seam_k_ge_1}, z={saw_z_seam}, corner={saw_corner}')\n"
        "    sys.exit(1)\n"
        "print(f'ok    verified stitched mosaic and {checked_voxels} voxels across {len(pieces)} .vti pieces (including y(k>=1), z, and corner seams)')\n"
        "PY\n";
    const int piece_status = std::system(piece_cmd.c_str());
    if (piece_status != 0) {
      std::fprintf(stderr,
                   "FAIL: per-piece .vti voxel verification failed (status %d)\n",
                   piece_status);
      ++failures;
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
