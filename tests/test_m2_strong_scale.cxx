// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m2_strong_scale.cxx
 * \brief M2 gate 3: strong scaling 1 -> 8 ranks on this machine.
 * \author Tommaso Barani
 *
 * HONEST SCOPE. This box has 4 physical cores (8 hyperthreads), so "1 -> 8
 * cores" is really 1 -> 4 cores plus hyperthread contention. The test reports
 * the measured speedups and only gates the part that is physically meaningful
 * here (real speedup up to the physical core count). The plan's
 * thousands-of-cores weak-scaling gate cannot be measured on this hardware and
 * is explicitly NOT claimed.
 *
 * Structure: argv[1] == "worker" runs the timed workload under mpirun;
 * otherwise this program is the driver, shells out to mpirun for each rank
 * count, and reports the table.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <mpi.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int kN = 256;
constexpr double kL = 128.0;
constexpr double kDt = 0.05;
constexpr int kSteps = 200;

double noise_at(int i, int j) {
  unsigned int h = 0x9E3779B9u;
  h ^= static_cast<unsigned int>(i) * 0x85EBCA6Bu;
  h ^= static_cast<unsigned int>(j) * 0xC2B2AE35u;
  h *= 0x27D4EB2Fu;
  h ^= h >> 15;
  return -0.05 + 0.10 * (static_cast<double>(h & 0xFFFFFFu) / 16777216.0);
}
}  // namespace

/**
 * \brief Timed workload, run under mpirun.
 * \return 0 on success, non-zero if any check failed.
 */
static int worker() {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit s(grid, model, kDt);
  const int y0 = s.local_y0();
  const int nx = s.field(0).extent(0);
  const int ny = s.field(0).extent(1);
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i) s.field(0).host(i, j) = noise_at(i, y0 + j);

  MPI_Barrier(MPI_COMM_WORLD);
  const auto t0 = std::chrono::steady_clock::now();
  for (int n = 0; n < kSteps; ++n) s.step();
  MPI_Barrier(MPI_COMM_WORLD);
  const auto t1 = std::chrono::steady_clock::now();
  const double secs =
      std::chrono::duration<double>(t1 - t0).count();
  if (rank == 0) {
    // Machine-readable so the driver can parse it.
    std::printf("TIME %.6f\n", secs);
  }
  return 0;
}

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "worker") == 0) {
    alouette::Runtime::init(argc, argv);
    const int rc = worker();
    alouette::Runtime::finalize();
    return rc;
  }

  // Driver: not an MPI program; it launches workers.
  const std::string self = argv[0];
  const std::vector<int> ranks{1, 2, 4, 8};
  std::vector<double> times;
  for (int np : ranks) {
    std::string cmd = "OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpirun -np " +
                      std::to_string(np) + " --oversubscribe " + self +
                      " worker 2>/dev/null";
    std::FILE* p = popen(cmd.c_str(), "r");
    if (!p) {
      std::fprintf(stderr, "FAIL: cannot run mpirun for np=%d\n", np);
      return 1;
    }
    char line[256];
    double t = -1.0;
    while (std::fgets(line, sizeof(line), p)) {
      if (std::sscanf(line, "TIME %lf", &t) == 1) break;
    }
    pclose(p);
    if (t < 0.0) {
      std::fprintf(stderr, "FAIL: np=%d produced no timing\n", np);
      return 1;
    }
    times.push_back(t);
  }

  std::printf("M2 strong scaling: %dx%d grid, %d steps\n", kN, kN, kSteps);
  std::printf("  %-6s %-12s %-10s %s\n", "ranks", "wall (s)", "speedup",
              "efficiency");
  for (std::size_t i = 0; i < ranks.size(); ++i) {
    const double sp = times[0] / times[i];
    std::printf("  %-6d %-12.4f %-10.2f %.0f%%\n", ranks[i], times[i], sp,
                100.0 * sp / ranks[i]);
  }

  // Gate: real speedup must exist up to the physical core count. Beyond that
  // we are on hyperthreads and no claim is made.
  const double sp2 = times[0] / times[1];
  const double sp4 = times[0] / times[2];
  int rc = 0;
  if (sp2 < 1.3) {
    std::fprintf(stderr, "FAIL: np=2 speedup %.2f is below 1.3x\n", sp2);
    rc = 1;
  }
  if (sp4 < 1.8) {
    std::fprintf(stderr,
                 "FAIL: np=4 speedup %.2f is below 1.8x (4 physical cores)\n",
                 sp4);
    rc = 1;
  }
  if (rc == 0) {
    std::printf(
        "PASS: M2 strong scaling has real speedup up to the physical core "
        "count (this box: 4 cores / 8 hyperthreads; the >=1024-rank gate is "
        "not measurable here and is not claimed)\n");
  }
  return rc;
}
