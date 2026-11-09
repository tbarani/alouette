// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m2_pvti.cxx
 * \brief M2 check 4: the parallel .pvti tiles the global grid without seams.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <mpi.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kN = 64;
/// The domain length. 2 pi is deliberate: it makes the true spacing
/// irrational-looking in decimal, so the A11 precision check can distinguish
/// the collector's 6-digit geometry from the piece's 17-digit geometry.
constexpr double kL = 6.283185307179586476925286766559;
constexpr double kDt = 0.05;

/// Extract the quoted value of the `Spacing="..."` attribute, or `""`.
std::string spacing_attr(const std::string& body) {
  const std::string key = "Spacing=\"";
  const std::size_t at = body.find(key);
  if (at == std::string::npos) {
    return "";
  }
  const std::size_t open = at + key.size();
  const std::size_t close = body.find('"', open);
  if (close == std::string::npos) {
    return "";
  }
  return body.substr(open, close - open);
}

// Parse `Extent="a b c d 0 0"` occurrences out of a VTK XML body.
std::vector<std::array<int, 4>> parse_extents(const std::string& body,
                                              const std::string& key) {
  std::vector<std::array<int, 4>> out;
  std::size_t pos = 0;
  while ((pos = body.find(key, pos)) != std::string::npos) {
    std::istringstream ls(body.substr(pos + key.size()));
    std::array<int, 4> e{};
    ls >> e[0] >> e[1] >> e[2] >> e[3];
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
 * \param out_dir Input for the test.
 * \return 0 on success, non-zero if any check failed.
 */
static int run(const std::string& out_dir) {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);

  // A smooth, position-dependent field so a transposed or shifted slab is
  // visible rather than looking plausible.
  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double gx = static_cast<double>(x0 + i) / kN;
      const double gy = static_cast<double>(y0 + j) / kN;
      solver.field(0).host(i, j) =
          0.5 * std::sin(2.0 * M_PI * gx) * std::cos(2.0 * M_PI * gy);
    }
  }
  for (int n = 0; n < 5; ++n) {
    solver.step();
  }

  // The whole post-processing story, in four lines.
  alouette::OutputSeries out(out_dir, "m2_mosaic",
                             alouette::output_grid(solver.grid()),
                             alouette::Runtime::mpi_comm());
  out.add("u0", solver.field(0));
  out.write(solver.time());
  const std::string frame = out.frame_path(0);
  const std::string pvd = out.collector_path();

  int failures = 0;
  if (rank == 0) {
    // 1. the collector exists and points at the frame.
    const std::string pvd_body = slurp(pvd);
    const std::string frame_name = frame.substr(frame.find_last_of('/') + 1);
    if (pvd_body.find(frame_name) == std::string::npos) {
      std::fprintf(stderr, "FAIL: collector does not list %s\n",
                   frame_name.c_str());
      ++failures;
    }

    // 2. the mosaic covers every global cell. For np==1 the frame is a .vti;
    //    for np>1 it is a .pvti listing pieces that SHARE one point layer.
    const std::string body = slurp(frame);
    const bool is_pvti = frame.size() > 5 &&
                         frame.compare(frame.size() - 5, 5, ".pvti") == 0;
    const std::string key = is_pvti ? "<Piece Extent=\"" : "<Piece Extent=\"";
    const auto ext = parse_extents(body, key);
    if (ext.empty()) {
      std::fprintf(stderr, "FAIL: %s declares no pieces\n", frame.c_str());
      ++failures;
    }
    std::vector<int> cover(static_cast<std::size_t>(kN) * kN, 0);
    for (const auto& e : ext) {
      for (int j = e[2]; j <= e[3]; ++j) {
        for (int i = e[0]; i <= e[1]; ++i) {
          if (i < 0 || i >= kN || j < 0 || j >= kN) {
            std::fprintf(stderr, "FAIL: piece leaves the global grid\n");
            ++failures;
            continue;
          }
          ++cover[static_cast<std::size_t>(j) * kN + i];
        }
      }
    }
    int gaps = 0;
    for (int c : cover) {
      if (c == 0) ++gaps;
    }
    std::printf("frame %s: %zu pieces, %d uncovered cells\n", frame_name.c_str(),
                ext.size(), gaps);
    if (gaps != 0) {
      std::fprintf(stderr, "FAIL: mosaic leaves %d cells uncovered\n", gaps);
      ++failures;
    }

    // 3. every piece declares the shared global WholeExtent.
    const std::string whole = "WholeExtent=\"0 " + std::to_string(kN - 1) +
                              " 0 " + std::to_string(kN - 1) + " 0 0\"";
    const std::string dir = out_dir;
    const std::string stem = frame_name.substr(0, frame_name.find_last_of('.'));
    for (int r = 0; r < np; ++r) {
      const std::string piece =
          is_pvti ? dir + "/" + stem + "_r" + std::to_string(r) + ".vti" : frame;
      const std::string pb = slurp(piece);
      if (pb.empty()) {
        std::fprintf(stderr, "FAIL: missing piece %s\n", piece.c_str());
        ++failures;
      } else if (pb.find(whole) == std::string::npos) {
        std::fprintf(stderr, "FAIL: %s has the wrong WholeExtent\n",
                     piece.c_str());
        ++failures;
      }
    }

    // 4. A11 (the 2026-11-09 audit): the collector records the geometry at
    //    the SAME precision as its pieces. With Lx = 2 pi the default
    //    6-digit stream would print Spacing="0.0981748" here while the
    //    _r0.vti piece prints 0.098174770424681035.
    if (is_pvti) {
      const std::string piece0 = dir + "/" + stem + "_r0.vti";
      const std::string collector_spacing = spacing_attr(body);
      const std::string piece_spacing = spacing_attr(slurp(piece0));
      std::printf("  Spacing collector=\"%s\" piece_r0=\"%s\"\n",
                  collector_spacing.c_str(), piece_spacing.c_str());
      if (collector_spacing.empty() || collector_spacing != piece_spacing) {
        std::fprintf(stderr,
                     "FAIL: the .pvti Spacing (\"%s\") differs from its "
                     "_r0.vti piece (\"%s\")\n",
                     collector_spacing.c_str(), piece_spacing.c_str());
        ++failures;
      }
    } else {
      std::printf("  (np=1 writes a .vti only; the collector Spacing check "
                  "needs a .pvti)\n");
    }
  }

  int total = 0;
  MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0 && total == 0) {
    std::printf("PASS: M2 parallel mosaic via OutputSeries (np=%d)\n", np);
  }
  return total == 0 ? 0 : 1;
}

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const std::string out = (argc > 1) ? argv[1] : "out_pvti";
  const int rc = run(out);
  alouette::Runtime::finalize();
  return rc;
}
