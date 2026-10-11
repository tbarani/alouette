// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_io_output.cxx
 * \brief Tests for the post-processing API (io/Output.h).
 * \author Tommaso Barani
 *
 * The point of OutputSeries is that a caller describes WHAT to save (labels and
 * a directory) and the writer handles the file layout, the frame numbering,
 * the collector and the single-rank/.pvti split. This test pins that contract:
 *
 *   * the label names the files and the .pvd;
 *   * the directory is created and is where everything lands;
 *   * several named fields land in ONE file, under their labels;
 *   * frame numbering is zero-padded so lexicographic order is chronological;
 *   * the .pvd lists every frame with its timestamp, and is readable while the
 *     series is still open.
 *
 * It drives a real solver rather than hand-built fields: with the pencil
 * decomposition the fields are LOCAL slabs, and only the solver knows their
 * size and origin (asking the caller's own grid is the mistake that
 * AGENTS.md's "M2 MPI / pencil gotchas" warns about).
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace {

constexpr int kN = 32;
constexpr double kL = 16.0;
constexpr double kDt = 0.05;

std::string slurp(const std::string& path) {
  std::ifstream in(path);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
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

  // Clean up any previous run. Rank 0 does it, then a barrier: if every rank
  // removed the directory there is a window where a lagging rank deletes the
  // tree that rank 0 has already re-created for this run.
  if (rank == 0) {
    std::filesystem::remove_all(dir);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);

  // A second field, so the multi-array path is exercised. It is a plain Field
  // sized like the solver's own, i.e. this rank's slab.
  alouette::Field<double> psi("psi", solver.field(0).extent(0),
                              solver.field(0).extent(1));
  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      solver.field(0).host(i, j) =
          std::sin(2.0 * M_PI * (x0 + i) / kN);
      psi.host(i, j) = std::cos(2.0 * M_PI * (y0 + j) / kN);
    }
  }

  int failures = 0;

  // The whole user-facing story: a directory, a label, the grid, and fields.
  alouette::OutputSeries out(dir, "series", alouette::output_grid(solver.grid()),
                             alouette::Runtime::mpi_comm());
  out.add("phi", solver.field(0)).add("psi", psi);  // chaining
  out.write(0.0);
  out.write(0.5);

  if (out.frame_count() != 2) {
    std::fprintf(stderr, "FAIL: frame_count=%d, expected 2\n",
                 out.frame_count());
    ++failures;
  }
  if (out.field_count() != 2) {
    std::fprintf(stderr, "FAIL: field_count=%d, expected 2\n",
                 out.field_count());
    ++failures;
  }
  if (out.label() != "series") {
    std::fprintf(stderr, "FAIL: label was not preserved\n");
    ++failures;
  }

  const std::string expect_pvd = dir + "/series.pvd";
  if (out.collector_path() != expect_pvd) {
    std::fprintf(stderr, "FAIL: collector_path='%s', expected '%s'\n",
                 out.collector_path().c_str(), expect_pvd.c_str());
    ++failures;
  }

  if (rank == 0) {
    if (!std::filesystem::is_directory(dir)) {
      std::fprintf(stderr, "FAIL: %s was not created\n", dir.c_str());
      ++failures;
    }

    const std::string f0 = out.frame_path(0);
    const std::string f1 = out.frame_path(1);
    if (f0.find("series_000000") == std::string::npos ||
        f1.find("series_000001") == std::string::npos) {
      std::fprintf(stderr, "FAIL: unexpected frame names '%s', '%s'\n",
                   f0.c_str(), f1.c_str());
      ++failures;
    }
    if (f0 >= f1) {
      std::fprintf(stderr, "FAIL: frame names do not sort chronologically\n");
      ++failures;
    }
    if (!std::filesystem::exists(f0) || !std::filesystem::exists(f1)) {
      std::fprintf(stderr, "FAIL: a frame file is missing\n");
      ++failures;
    }

    // Both fields live in one file, under their labels, and the global
    // geometry is recorded.
    const std::string body = slurp(f0);
    if (body.find("Name=\"phi\"") == std::string::npos ||
        body.find("Name=\"psi\"") == std::string::npos) {
      std::fprintf(stderr, "FAIL: frame does not carry both labelled arrays\n");
      ++failures;
    }
    if (body.find("WholeExtent=\"0 31 0 31 0 0\"") == std::string::npos) {
      std::fprintf(stderr, "FAIL: frame has the wrong WholeExtent\n");
      ++failures;
    }

    // The collector lists both frames with their timestamps, and is readable
    // while the series is still open.
    const std::string pvd = slurp(expect_pvd);
    if (pvd.find("timestep=\"0\"") == std::string::npos ||
        pvd.find("timestep=\"0.5\"") == std::string::npos) {
      std::fprintf(stderr, "FAIL: collector is missing a timestamp\n");
      ++failures;
    }
    if (pvd.find("series_000000") == std::string::npos ||
        pvd.find("series_000001") == std::string::npos) {
      std::fprintf(stderr, "FAIL: collector is missing a frame\n");
      ++failures;
    }
  }

  int total = 0;
  MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0 && total == 0) {
    std::printf("PASS: OutputSeries contract (np=%d, label, path, %d fields, "
                "collector)\n",
                np, out.field_count());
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
  const std::string dir = (argc > 1) ? argv[1] : "out_output_test";
  const int rc = run(dir);
  alouette::Runtime::finalize();
  return rc;
}
