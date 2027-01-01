// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_m2_strong_scale.cxx
 * \brief M2 check 3: strong scaling 1 -> 8 ranks on this machine.
 * \author Tommaso Barani
 */
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"
#include "free_energy_grain_growth.h"

#include <Kokkos_Core.hpp>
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
constexpr int kVolumeSteps = 2;
constexpr int kSamples = 5;
constexpr double kEnergyTolerance = 1e-9;

double noiseAt(int i, int j, int k) {
  unsigned int h = 0x9E3779B9u;
  h ^= static_cast<unsigned int>(i) * 0x85EBCA6Bu;
  h ^= static_cast<unsigned int>(j) * 0xC2B2AE35u;
  h ^= static_cast<unsigned int>(k) * 0x165667B1u;
  h *= 0x27D4EB2Fu;
  h ^= h >> 15;
  return -0.05 + 0.10 * (static_cast<double>(h & 0xFFFFFFu) / 16777216.0);
}
}  // namespace

/**
 * \brief Timed workload, run under mpirun.
 * \param edge Global grid edge length along each active axis.
 * \param volume Run a 3D cube (`edge^3`) rather than a 2D square (`edge^2`).
 * \param ac Run the two-field Allen-Cahn diagnostic instead of the CH gate.
 * \param device Run single-GPU device execution (`ExecutionKind::Device`).
 * \return 0 on success, non-zero if any check failed.
 */
static int worker(int edge, bool volume, bool ac, bool device) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (device) {
    if (!alouette::deviceExecutionCompiled()) {
      if (rank == 0) {
        std::fprintf(stderr, "FAIL: --device requested on a build without GPU support\n");
      }
      return 1;
    }
    if (size != 1) {
      if (rank == 0) {
        std::fprintf(stderr,
                     "FAIL: --device scaling mode is single-GPU (np=1) only; got np=%d\n",
                     size);
      }
      return 1;
    }
  }
  alouette::generated::FreeEnergy_double_well_ch ch_model;
  alouette::generated::FreeEnergy_grain_growth ac_model;
  const alouette::Model& model = ac ? static_cast<const alouette::Model&>(ac_model)
                                    : ch_model;
  const int steps = volume ? kVolumeSteps : kSteps;
  alouette::SpectralGrid grid(edge, edge, volume ? edge : 1,
                              kL, kL, volume ? kL : 1.0);
  constexpr double ac_dt = 0.01;
  const alouette::ExecutionKind exec =
      device ? alouette::ExecutionKind::Device : alouette::ExecutionKind::Host;
  alouette::StabilizedSemiImplicit s(grid, model, ac ? ac_dt : kDt, nullptr,
                                     alouette::FftKind::R2C, exec);
  const int x0 = s.localX0();
  const int y0 = s.localY0();
  const int z0 = s.localZ0();
  const int nx = s.field(0).extent(0);
  const int ny = s.field(0).extent(1);
  const int nz = s.field(0).extent(2);
  const double width = std::sqrt(8.0 / 3.0);
  if (device) {
    alouette::Field<double> f0("init_0", nx, ny, nz);
    alouette::Field<double> f1("init_1", nx, ny, nz);
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
          if (!ac) {
            f0.host(i, j, k) = noiseAt(x0 + i, y0 + j, z0 + k);
            continue;
          }
          const double x = (x0 + i) * grid.dx - 0.5 * kL;
          const double y = (y0 + j) * grid.dy - 0.5 * kL;
          const double z = volume ? (z0 + k) * grid.dz - 0.5 * kL : 0.0;
          const double r = std::sqrt(x * x + y * y + z * z);
          const double inside = 0.5 * (1.0 - std::tanh((r - 0.25 * kL) / width));
          f0.host(i, j, k) = inside;
          f1.host(i, j, k) = 1.0 - inside;
        }
    s.field(0).copyFrom(f0);
    if (ac) s.field(1).copyFrom(f1);
  } else {
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
          if (!ac) {
            s.field(0).host(i, j, k) = noiseAt(x0 + i, y0 + j, z0 + k);
            continue;
          }
          // Same diffuse grain as test_pf_lyapunov, extended to a sphere in 3D.
          const double x = (x0 + i) * grid.dx - 0.5 * kL;
          const double y = (y0 + j) * grid.dy - 0.5 * kL;
          const double z = volume ? (z0 + k) * grid.dz - 0.5 * kL : 0.0;
          const double r = std::sqrt(x * x + y * y + z * z);
          const double inside = 0.5 * (1.0 - std::tanh((r - 0.25 * kL) / width));
          s.field(0).host(i, j, k) = inside;
          s.field(1).host(i, j, k) = 1.0 - inside;
        }
  }

  const double initial = ac ? s.lyapunov() : 0.0;
  const alouette::FieldTransfers transfers_before = alouette::fieldTransfers();
  std::array<double, kSamples> samples{};
  for (double& sample : samples) {
    MPI_Barrier(MPI_COMM_WORLD);
    // Device steps enqueue asynchronous kernels: fence before the clock starts
    // (draining the IC upload) and after the step loop, so each sample measures
    // full device completion rather than kernel-launch time only.
    if (device) Kokkos::fence();
    const double start = MPI_Wtime();
    for (int n = 0; n < steps; ++n) s.step();
    if (device) Kokkos::fence();
    const double elapsed = MPI_Wtime() - start;
    MPI_Reduce(&elapsed, &sample, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  }
  const alouette::FieldTransfers transfers_after = alouette::fieldTransfers();
  if (device &&
      (transfers_after.host_to_device_calls != transfers_before.host_to_device_calls ||
       transfers_after.device_to_host_calls != transfers_before.device_to_host_calls)) {
    if (rank == 0) {
      std::fprintf(stderr, "FAIL: unexpected H2D/D2H Field transfer during timed device loop\n");
    }
    return 1;
  }
  const double energy = s.lyapunov();
  if (!std::isfinite(energy)) {
    if (rank == 0) std::fprintf(stderr, "FAIL: non-finite final energy\n");
    return 1;
  }
  if (ac && (!std::isfinite(initial) || energy >= initial)) {
    if (rank == 0) std::fprintf(stderr, "AC energy did not decrease: %.17g -> %.17g\n",
                                initial, energy);
    return 1;
  }
  if (rank == 0) {
    if (device) {
      const alouette::FieldStorageBytes mem = alouette::fieldStorageBytes();
      const alouette::SolverWorkload wl = s.workloadReport();
      std::printf("DEVICE_MEM field_dev=%zu field_host=%zu field_stage=%zu fft_ws=%zu\n",
                  mem.device, mem.host, mem.staging, wl.cuda_fft_workspace_bytes);
    }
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
  const auto usage = [&] {
    std::fprintf(stderr,
                 "usage: %s [worker[-ac] [256x256|512x512|1024x1024|128x128x128|256x256x256] [--device]]\n",
                 argv[0]);
    return 2;
  };
  const bool ac = argc > 1 && std::strcmp(argv[1], "worker-ac") == 0;
  if (ac || (argc > 1 && std::strcmp(argv[1], "worker") == 0)) {
    int edge = kN;
    bool volume = false;
    bool device = false;
    bool grid_set = false;
    for (int idx = 2; idx < argc; ++idx) {
      if (std::strcmp(argv[idx], "--device") == 0) {
        if (device) return usage();
        device = true;
        continue;
      }
      if (grid_set) return usage();
      grid_set = true;
      if (std::strcmp(argv[idx], "256x256") == 0) {
        edge = 256;
      } else if (std::strcmp(argv[idx], "512x512") == 0) {
        edge = 512;
      } else if (std::strcmp(argv[idx], "1024x1024") == 0) {
        edge = 1024;
      } else if (std::strcmp(argv[idx], "128x128x128") == 0) {
        edge = 128;
        volume = true;
      } else if (std::strcmp(argv[idx], "256x256x256") == 0) {
        edge = 256;
        volume = true;
      } else {
        return usage();
      }
    }
    alouette::Runtime::init(argc, argv);
    const int rc = worker(edge, volume, ac, device);
    alouette::Runtime::finalize();
    return rc;
  }

  // Driver: not an MPI program; it launches workers.
  if (argc != 1) return usage();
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
