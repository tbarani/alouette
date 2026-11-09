// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_io_output_3d.cxx
 * \brief 3D ParaView output: a 3D snapshot series writes correctly, single-rank and
 *         under the pencil decomposition.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"

#include "free_energy_double_well_ch.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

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

constexpr int kN = 16;  // kN^3 grid: small, but 3D everywhere
constexpr double kL = 8.0;
constexpr double kDt = 0.05;

std::string slurp(const std::string& path) {
  std::ifstream in(path);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// Parse `Extent="a b c d e f"` occurrences.
std::vector<std::array<int, 6>> parse_extents(const std::string& body,
                                              const std::string& key) {
  std::vector<std::array<int, 6>> out;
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

}  // namespace

/**
 * \brief Test body.
 * \param dir Input for the test.
 * \return 0 on success, non-zero if any check failed.
 */
static int run(const std::string& dir) {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  if (rank == 0) {
    std::filesystem::remove_all(dir);
    std::filesystem::remove_all(dir + "_extent");
  }
  MPI_Barrier(MPI_COMM_WORLD);

  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid grid(kN, kN, kN, kL, kL, kL);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);

  // A position-dependent field, so a transposed or shifted slab is visible.
  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const int z0 = solver.local_z0();
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  const int nz = solver.field(0).extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double gx = static_cast<double>(x0 + i) / kN;
        const double gy = static_cast<double>(y0 + j) / kN;
        const double gz = static_cast<double>(z0 + k) / kN;
        solver.field(0).host(i, j, k) =
            0.4 * std::sin(2.0 * M_PI * gx) * std::cos(2.0 * M_PI * gy) *
                std::sin(2.0 * M_PI * gz) +
            0.1 * gz;
      }
    }
  }
  for (int n = 0; n < 3; ++n) {
    solver.step();
  }

  // Two labelled arrays, so the multi-array 3D path is covered too.
  alouette::Field<double> second("second", nx, ny, nz);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        second.host(i, j, k) = solver.field(0).host(i, j, k) * 2.0;
      }
    }
  }

  alouette::OutputSeries out(dir, "s3d", alouette::output_grid(solver.grid()),
                             alouette::Runtime::mpi_comm());
  out.add("u0", solver.field(0)).add("u0x2", second);
  out.write(0.0);

  const std::string frame = out.frame_path(0);
  int failures = 0;

  // A12 (the 2026-11-09 audit): add() must compare the z extent as well. A
  // 4x4x2 field registered on a 4x4x4 frame used to pass registration and be
  // refused later by the writer, after the series was already producing
  // frames. The probe is a separate 4x4x4 series with plain fields, so the
  // refusal cannot disturb the frame written above, and the check does not
  // depend on the decomposition.
  {
    const std::string probe_dir = dir + "_extent";
    alouette::OutputGrid probe_grid;
    probe_grid.global_nx = 4;
    probe_grid.global_ny = 4;
    probe_grid.global_nz = 4;
    probe_grid.lx = 4.0;
    probe_grid.ly = 4.0;
    probe_grid.lz = 4.0;
    alouette::OutputSeries probe(probe_dir, "extent", probe_grid,
                                 alouette::Runtime::mpi_comm());
    alouette::Field<double> full("full", 4, 4, 4);
    alouette::Field<double> short_z("short_z", 4, 4, 2);
    probe.add("full", full);
    bool refused = false;
    std::string message;
    try {
      probe.add("short_z", short_z);
    } catch (const std::invalid_argument& error) {
      refused = true;
      message = error.what();
    }
    if (!refused) {
      std::fprintf(stderr,
                   "FAIL: add() accepted a field with a mismatched z extent\n");
      ++failures;
    } else if (message.find("OutputSeries::add") == std::string::npos) {
      std::fprintf(stderr,
                   "FAIL: the z-extent refusal did not come from add(): %s\n",
                   message.c_str());
      ++failures;
    } else if (rank == 0) {
      std::printf("  A12: add() refused a 4x4x2 field on a 4x4x4 series (%s)\n",
                  message.c_str());
    }
  }
  if (rank == 0) {
    std::filesystem::remove_all(dir + "_extent");
  }
  MPI_Barrier(MPI_COMM_WORLD);

  if (rank == 0) {
    const std::string body = slurp(frame);
    if (body.empty()) {
      std::fprintf(stderr, "FAIL: %s was not written\n", frame.c_str());
      return 1;
    }

    // A 3D grid must declare a 3D WholeExtent.
    const std::string whole = "WholeExtent=\"0 " + std::to_string(kN - 1) +
                              " 0 " + std::to_string(kN - 1) + " 0 " +
                              std::to_string(kN - 1) + "\"";
    if (body.find(whole) == std::string::npos) {
      std::fprintf(stderr, "FAIL: 3D WholeExtent missing (wanted %s)\n",
                   whole.c_str());
      ++failures;
    }
    if (body.find("Spacing=\"0.5 0.5 0.5\"") == std::string::npos) {
      std::fprintf(stderr, "FAIL: 3D Spacing missing\n");
      ++failures;
    }
    if (body.find("Name=\"u0\"") == std::string::npos ||
        body.find("Name=\"u0x2\"") == std::string::npos) {
      std::fprintf(stderr, "FAIL: 3D frame does not carry both arrays\n");
      ++failures;
    }

    // The piece extents must cover every cell exactly (shared-layer
    // convention: adjacent pieces legitimately repeat one layer).
    const bool is_pvti = frame.size() > 5 &&
                         frame.compare(frame.size() - 5, 5, ".pvti") == 0;
    const std::string key =
        is_pvti ? "<Piece Extent=\"" : "<Piece Extent=\"";
    const auto ext = parse_extents(body, key);
    if (ext.empty()) {
      std::fprintf(stderr, "FAIL: 3D frame declares no Piece extent\n");
      ++failures;
    }
    std::vector<int> cover(static_cast<std::size_t>(kN) * kN * kN, 0);
    for (const auto& e : ext) {
      for (int k = e[4]; k <= e[5]; ++k) {
        for (int j = e[2]; j <= e[3]; ++j) {
          for (int i = e[0]; i <= e[1]; ++i) {
            if (i < 0 || i >= kN || j < 0 || j >= kN || k < 0 || k >= kN) {
              std::fprintf(stderr, "FAIL: 3D piece leaves the global grid\n");
              ++failures;
              continue;
            }
            ++cover[(static_cast<std::size_t>(k) * kN + j) * kN + i];
          }
        }
      }
    }
    int gaps = 0;
    for (int c : cover) {
      if (c == 0) ++gaps;
    }
    std::printf("3D frame %s: %zu piece(s), %d uncovered cells\n",
                frame.substr(frame.find_last_of('/') + 1).c_str(), ext.size(),
                gaps);
    if (gaps != 0) {
      std::fprintf(stderr, "FAIL: 3D mosaic leaves %d cells uncovered\n", gaps);
      ++failures;
    }

    // Payload round-trip. For np == 1 the frame IS the data; for np > 1 the
    // frame is the collector and the data lives in the per-rank pieces, so the
    // arrays must be checked there.
    auto check_arrays = [&](const std::string& text, std::size_t want,
                            const char* what) {
      std::size_t found = 0;
      std::size_t at = 0;
      while ((at = text.find("NumberOfComponents=\"1\">", at)) !=
             std::string::npos) {
        const std::size_t open = text.find('>', at) + 1;
        const std::size_t close = text.find("</DataArray>", open);
        std::istringstream pay(text.substr(open, close - open));
        double v = 0.0;
        std::size_t n = 0;
        while (pay >> v) {
          if (!std::isfinite(v) || std::abs(v) > 5.0) {
            std::fprintf(stderr, "FAIL: %s value %g out of range\n", what, v);
            ++failures;
            break;
          }
          ++n;
        }
        if (n != want) {
          std::fprintf(stderr, "FAIL: %s array has %zu values, expected %zu\n",
                       what, n, want);
          ++failures;
        }
        ++found;
        at = close;
      }
      if (found != 2) {
        std::fprintf(stderr, "FAIL: %s expected 2 arrays, parsed %zu\n", what,
                     found);
        ++failures;
      }
    };

    if (!is_pvti) {
      check_arrays(body, static_cast<std::size_t>(kN) * kN * kN, "3D frame");
    } else {
      const std::string dir_only = dir;
      const std::string stem =
          frame.substr(frame.find_last_of('/') + 1).substr(0,
                                                           std::string("s3d_000000").size());
      for (int r = 0; r < np; ++r) {
        const std::string piece =
            dir_only + "/" + stem + "_r" + std::to_string(r) + ".vti";
        const std::string pb = slurp(piece);
        if (pb.empty()) {
          std::fprintf(stderr, "FAIL: missing piece %s\n", piece.c_str());
          ++failures;
          continue;
        }
        // The piece's own extent gives the expected payload size.
        const auto pe = parse_extents(pb, "<Piece Extent=\"");
        if (pe.empty()) {
          std::fprintf(stderr, "FAIL: %s has no Piece extent\n", piece.c_str());
          ++failures;
          continue;
        }
        const std::size_t vol =
            static_cast<std::size_t>(pe[0][1] - pe[0][0] + 1) *
            (pe[0][3] - pe[0][2] + 1) * (pe[0][5] - pe[0][4] + 1);
        check_arrays(pb, vol, piece.c_str());
        if (pb.find("Name=\"u0\"") == std::string::npos ||
            pb.find("Name=\"u0x2\"") == std::string::npos) {
          std::fprintf(stderr, "FAIL: %s does not carry both arrays\n",
                       piece.c_str());
          ++failures;
        }
      }
    }
  }

  int total = 0;
  MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0 && total == 0) {
    std::printf("PASS: 3D ParaView output (np=%d, %s, %d^3, 2 arrays)\n", np,
                np == 1 ? ".vti" : ".pvti mosaic", kN);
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
  const std::string dir = (argc > 1) ? argv[1] : "out_pvti_3d";
  const int rc = run(dir);
  alouette::Runtime::finalize();
  return rc;
}
