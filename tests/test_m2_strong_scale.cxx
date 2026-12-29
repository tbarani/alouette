// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_m2_strong_scale.cxx
 * \brief M2 check 3: strong scaling 1 -> 8 ranks on this machine.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <mpi.h>

#include <algorithm>
#include <array>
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
constexpr int kSteps = 40;
constexpr int kSamples = 5;  // 200 steps total; median excludes a cold-start outlier.
constexpr double kEnergyTolerance = 1e-9;

double noiseAt(int i, int j) {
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
  const int x0 = s.localX0();
  const int y0 = s.localY0();
  const int nx = s.field(0).extent(0);
  const int ny = s.field(0).extent(1);
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i) s.field(0).host(i, j) = noiseAt(x0 + i, y0 + j);

  std::array<double, kSamples> samples{};
  for (double& sample : samples) {
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    for (int n = 0; n < kSteps; ++n) s.step();
    const double elapsed = MPI_Wtime() - start;
    MPI_Reduce(&elapsed, &sample, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  }
  const double energy = s.lyapunov();
  int size = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (rank == 0) {
    // Machine-readable so the driver can parse it.
    std::sort(samples.begin(), samples.end());
    std::printf("RESULT %d %.9f %.17g\n", size, samples[kSamples / 2], energy);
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
  double reference_energy = 0.0;
  for (int np : ranks) {
    std::string cmd = "OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpirun -np " +
                      std::to_string(np) + " --oversubscribe --map-by core "
                      "--bind-to core:overload-allowed \"" + self + "\" worker";
    std::FILE* p = popen(cmd.c_str(), "r");
    if (!p) {
      std::fprintf(stderr, "FAIL: cannot run mpirun for np=%d\n", np);
      return 1;
    }
    char line[256];
    double t = -1.0;
    double energy = 0.0;
    int actual = 0;
    int results = 0;
    while (std::fgets(line, sizeof(line), p)) {
      if (std::sscanf(line, "RESULT %d %lf %lf", &actual, &t, &energy) == 3)
        ++results;
    }
    if (pclose(p) != 0 || results != 1 || actual != np ||
        !std::isfinite(t) || t <= 0.0) {
      std::fprintf(stderr, "FAIL: np=%d worker failed or produced invalid timing\n", np);
      return 1;
    }
    if (np == 1) reference_energy = energy;
    if (!std::isfinite(energy) ||
        std::abs(energy - reference_energy) > kEnergyTolerance) {
      std::fprintf(stderr, "FAIL: np=%d energy %.17g vs np=1 %.17g\n",
                   np, energy, reference_energy);
      return 1;
    }
    times.push_back(t);
  }

  std::printf("M2 strong scaling: %dx%d grid, median of %d x %d steps\n",
              kN, kN, kSamples, kSteps);
  std::printf("  %-6s %-12s %-10s %s\n", "ranks", "wall (s)", "speedup",
              "efficiency");
  for (std::size_t i = 0; i < ranks.size(); ++i) {
    const double sp = times[0] / times[i];
    std::printf("  %-6d %-12.4f %-10.2f %.0f%%\n", ranks[i], times[i], sp,
                100.0 * sp / ranks[i]);
  }

  // Only enforce wall-time ratios on a dedicated benchmark host.
  const char* setting = std::getenv("ALOUETTE_STRICT_SCALING");
  const bool strict = setting && std::strcmp(setting, "1") == 0;
  const auto meets_target = [&](std::size_t index, double target) {
    const double speedup = times[0] / times[index];
    if (speedup >= target) return true;
    std::fprintf(stderr, "%s: np=%d speedup %.2f is below %.1fx\n",
                 strict ? "FAIL" : "WARNING", ranks[index], speedup, target);
    return false;
  };
  const bool two_ok = meets_target(1, 1.3);
  const bool four_ok = meets_target(2, 1.8);
  if (!two_ok || !four_ok) {
    if (strict) return 1;
    std::puts("Timing targets missed; set ALOUETTE_STRICT_SCALING=1 to enforce.");
  }
  std::puts("PASS: MPI world sizes and final energy agree across rank counts");
  return 0;
}
