// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_fission_gas_rank_invariance.cxx
 * \brief Stage 5, the rank-invariance trio (docs/DESIGN_STAGE5_MULTID.md):
 *        `fission_gas.rank_invariance_{1,2,4}`.
 * \author Tommaso Barani
 */
#include "alouette/core/Collective.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Runtime.h"
#include "alouette/models/FissionGas.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kNx = 32;
constexpr int kNy = 32;
constexpr int kNz = 4;
constexpr int kSteps = 20;
constexpr double kDt = 0.01;
constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr int kPhases = 3;
constexpr int kFields = kPhases + 2;  // the order parameters and c_g, c_v

/// The pinned parameter set, repeated nowhere else.
alouette::FissionGasParams pinnedParameters() {
  alouette::FissionGasParams p;
  p.phases = kPhases;
  p.barrier_coeff = 1.0;
  p.kappa = 1.0;
  p.interaction = {0.0, 0.922, 0.922, 0.922, 0.0, 1.5, 0.922, 1.5, 0.0};
  p.mobility = 1.0;
  p.stabilization = 0.0;
  p.atomic_volume = 1.0;
  p.gas = {1.0, 4.0, 0.0, 0.5};
  p.vacancy = {1.0, 4.0, 0.0, 0.5};
  p.diffusivity_gas = 1.0;
  p.diffusivity_vacancy = 1.0;
  p.reference_diffusivity_gas = 1.0;
  p.reference_diffusivity_vacancy = 1.0;
  p.production_gas = 0.0;
  p.production_vacancy = 0.0;
  return p;
}

/// The deterministic initial condition, a function of the GLOBAL index
/// (never of the local one: with a pencil decomposition each rank owns a
/// different slab, so a local-index formula would change the run with np).
double initialValue(int field, int i, int j, int k, const alouette::SpectralGrid& grid) {
  const double x = kTwoPi * i / grid.Nx;
  const double y = kTwoPi * j / grid.Ny;
  const double z = kTwoPi * k / grid.Nz;
  switch (field) {
    case 0:
      return 0.30 + 0.10 * std::cos(x) * std::sin(y) + 0.03 * std::cos(z);
    case 1:
      return 0.40 + 0.08 * std::cos(y) + 0.04 * std::sin(2.0 * x);
    case 2:
      return 0.35 + 0.06 * std::sin(x + y) + 0.03 * std::sin(z);
    case 3:
      return 0.20 + 0.05 * std::cos(x) * std::cos(y) * std::cos(z);  // c_g
    default:
      return 0.25 + 0.05 * std::sin(y + z);                          // c_v
  }
}

/// Lay the IC down on a solver, looping over THIS RANK'S LOCAL slab with the
/// physical coordinate from the GLOBAL index.
void initIc(alouette::StabilizedSemiImplicit& solver) {
  const int x0 = solver.localX0();
  const int y0 = solver.localY0();
  const int z0 = solver.localZ0();
  const bool device = solver.execution() == alouette::ExecutionKind::Device;
  for (int a = 0; a < kFields; ++a) {
    alouette::Field<double>& f = solver.field(a);
    const int nx = f.extent(0);
    const int ny = f.extent(1);
    const int nz = f.extent(2);
    if (device) {
      alouette::Field<double> staged("fg_ic", nx, ny, nz);
      for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
          for (int i = 0; i < nx; ++i)
            staged.host(i, j, k) = initialValue(a, x0 + i, y0 + j, z0 + k, solver.grid());
      f.copyFrom(staged);
    } else {
      for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
          for (int i = 0; i < nx; ++i)
            f.host(i, j, k) = initialValue(a, x0 + i, y0 + j, z0 + k, solver.grid());
    }
  }
}

/// Exercise equilibrium recovery across the one-plane MPI slab boundary.
void checkSlabEquilibrium(const alouette::SpectralGrid& grid) {
  auto params = pinnedParameters();
  params.mobility = 0.0;
  const alouette::FissionGas model(params);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);
  initIc(solver);
  auto& gas = solver.field(kPhases);
  auto& vacancy = solver.field(kPhases + 1);
  std::vector<double> initial(gas.size());
  for (std::size_t i = 0; i < gas.size(); ++i) {
    const double b = solver.field(0).hostData()[i];
    const double a = solver.field(1).hostData()[i];
    const double c = solver.field(2).hostData()[i];
    const double h = b * b / (b * b + a * a + c * c);
    // Both species have the same coexistence fractions in pinnedParameters.
    initial[i] = h * params.gas.equilibrium_bubble;
    gas.hostData()[i] = vacancy.hostData()[i] = initial[i];
  }
  for (int step = 0; step < 4; ++step) solver.step();
  alouette::core::collectiveGuard(solver.mpiComm(), "3D frozen equilibrium", [&] {
    for (std::size_t i = 0; i < gas.size(); ++i) {
      if (!(std::abs(gas.hostData()[i] - initial[i]) < 1e-12 &&
            std::abs(vacancy.hostData()[i] - initial[i]) < 1e-12)) {
        throw std::runtime_error("inventory drift at uniform chemical potential");
      }
    }
  });
}

}  // namespace

/**
 * \brief The rank-invariance check entry point.
 * \param argc Argument count including the program name.
 * \param argv Anchor directory and optional anchor or scaling mode.
 * \return 0 when every check passed; 1 on the first failure; 2 on usage.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  try {
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const std::string mode = argc >= 3 ? argv[2] : "";
    const bool planar = mode == "--scale-2d";
    const bool volume = mode == "--scale-3d";
    const bool scaling = planar || volume;
    const bool device = (argc == 4 && scaling && std::strcmp(argv[3], "--device") == 0);
    if (argc < 2 || argc > 4 ||
        (argc == 3 && !scaling && mode != "--anchor") ||
        (argc == 4 && !device)) {
      std::fprintf(stderr,
                   "usage: test_fission_gas_rank_invariance <dir> [--anchor|--scale-2d [--device]|--scale-3d [--device]]\n");
      alouette::Runtime::finalize();
      return 2;
    }
    if (device) {
      if (!alouette::deviceExecutionCompiled()) {
        throw std::runtime_error("--device requested on a build without GPU support");
      }
      if (size != 1) {
        throw std::runtime_error("--device scaling mode is single-GPU (np=1) only");
      }
    }
    std::filesystem::path dir(argv[1]);
    if (scaling) dir /= planar ? "scale-2d" : "scale-3d";
    const bool anchor = device ? false : (scaling ? size == 1 : mode == "--anchor");

    const alouette::FissionGas model(pinnedParameters());
    const int edge = planar ? 256 : 64;
    const double length = kTwoPi * edge / kNx;
    const auto grid = scaling
        ? alouette::SpectralGrid(edge, edge, planar ? 1 : edge, length, length,
                                 planar ? 1.0 : length)
        : alouette::SpectralGrid(kNx, kNy, kNz, kTwoPi, kTwoPi, kTwoPi);
    if (!scaling) checkSlabEquilibrium(grid);
    const auto evolve = [&](alouette::StabilizedSemiImplicit& solver) {
      initIc(solver);
      if (!scaling) {
        for (int s = 0; s < kSteps; ++s) solver.step();
        return;
      }
      constexpr int windows = 5;
      static_assert(kSteps % windows == 0);
      constexpr int steps = kSteps / windows;
      const alouette::FieldTransfers transfers_before = alouette::fieldTransfers();
      std::array<double, windows> samples{};
      for (double& sample : samples) {
        MPI_Barrier(MPI_COMM_WORLD);
        const double start = MPI_Wtime();
        for (int s = 0; s < steps; ++s) solver.step();
        const double elapsed = MPI_Wtime() - start;
        MPI_Reduce(&elapsed, &sample, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
      }
      const alouette::FieldTransfers transfers_after = alouette::fieldTransfers();
      if (device &&
          (transfers_after.host_to_device_calls != transfers_before.host_to_device_calls ||
           transfers_after.device_to_host_calls != transfers_before.device_to_host_calls)) {
        throw std::runtime_error(
            "unexpected H2D/D2H Field transfer during timed device loop");
      }
      if (rank == 0) {
        std::sort(samples.begin(), samples.end());
        std::printf("SECONDS_PER_STEP %d %.9f\n", size, samples[windows / 2] / steps);
      }
    };

    if (device) {
      if (!std::filesystem::exists(dir / "anchor.h5") ||
          !std::filesystem::exists(dir / "anchor.txt")) {
        throw std::runtime_error("device mode requires pre-existing Host anchor.h5 and anchor.txt in " +
                                 dir.string());
      }
      alouette::StabilizedSemiImplicit evolved(grid, model, kDt, nullptr,
                                               alouette::FftKind::R2C,
                                               alouette::ExecutionKind::Device);
      evolve(evolved);
      const alouette::FieldStorageBytes mem = alouette::fieldStorageBytes();
      const alouette::SolverWorkload wl = evolved.workloadReport();
      std::printf("DEVICE_MEM field_dev=%zu field_host=%zu field_stage=%zu fft_ws=%zu\n",
                  mem.device, mem.host, mem.staging, wl.cuda_fft_workspace_bytes);

      alouette::StabilizedSemiImplicit from_anchor(grid, model, kDt);
      from_anchor.loadCheckpoint((dir / "anchor.h5").string());

      double max_field_err = 0.0;
      for (int a = 0; a < kFields; ++a) {
        const auto& dev_f = evolved.field(a);
        const auto& host_f = from_anchor.field(a);
        alouette::Field<double> staged("fg_readback", dev_f.extent(0),
                                       dev_f.extent(1), dev_f.extent(2));
        staged.copyFrom(dev_f);
        for (std::size_t idx = 0; idx < staged.size(); ++idx) {
          const double ref = host_f.hostData()[idx];
          const double scale = std::max(1.0, std::abs(ref));
          const double err = std::abs(staged.hostData()[idx] - ref) / scale;
          if (!std::isfinite(err)) {
            throw std::runtime_error("nonfinite field difference on field " + std::to_string(a));
          }
          max_field_err = std::max(max_field_err, err);
        }
      }
      if (max_field_err >= 1e-10) {
        throw std::runtime_error("device field error exceeds 1e-10: " +
                                 std::to_string(max_field_err));
      }

      std::ifstream txt(dir / "anchor.txt");
      std::string label, token;
      if (!(txt >> label >> token) || label != "F")
        throw std::runtime_error("malformed anchor.txt");
      char* end = nullptr;
      const double anchor_f = std::strtod(token.c_str(), &end);
      if (end == token.c_str() || *end != '\0' || !std::isfinite(anchor_f))
        throw std::runtime_error("invalid anchor energy");
      const double f = evolved.lyapunov();
      const double scale = std::max(std::abs(anchor_f), 1e-280);
      const double lyapunov_rel_err = std::abs(f - anchor_f) / scale;
      if (!std::isfinite(f) || lyapunov_rel_err >= 1e-11) {
        throw std::runtime_error("device lyapunov differs from Host anchor beyond 1e-11 relative");
      }
      std::printf("DEVICE_VS_HOST max_field_err=%.3e lyapunov_rel_err=%.3e\n",
                  max_field_err, lyapunov_rel_err);
    } else if (anchor) {
      if (size != 1) {
        throw std::runtime_error("the anchor is written at np = 1 only");
      }
      std::filesystem::create_directories(dir);
      alouette::StabilizedSemiImplicit solver(grid, model, kDt);
      evolve(solver);
      solver.saveCheckpoint((dir / "anchor.h5").string());
      std::ofstream txt(dir / "anchor.txt");
      const double f = solver.lyapunov();
      if (!std::isfinite(f)) throw std::runtime_error("nonfinite anchor energy");
      txt << "F " << std::hexfloat << f << std::endl;
      for (int a = 0; a < kFields; ++a) {
        double total = 0.0;
        const auto& field = solver.field(a);
        for (int k = 0; k < field.extent(2); ++k)
          for (int j = 0; j < field.extent(1); ++j)
            for (int i = 0; i < field.extent(0); ++i)
              total += field.host(i, j, k);
        const double mean =
            total / static_cast<double>(grid.Nx * grid.Ny * grid.Nz);
        txt << "mean " << a << " " << std::hexfloat << mean << std::endl;
      }
      if (!txt) throw std::runtime_error("cannot write anchor.txt");
      std::printf("anchor written: %s (np=1, %d steps)\n",
                  (dir / "anchor.h5").string().c_str(), kSteps);
    } else {
      // The comparison entry. Evolve the pinned problem, then load the np=1
      // anchor into a second solver with the same model and grid; the load
      // is the gather, and the two solvers share this rank's decomposition,
      // so their local slabs compare with a memcmp.
      alouette::StabilizedSemiImplicit evolved(grid, model, kDt);
      evolve(evolved);

      alouette::StabilizedSemiImplicit from_anchor(grid, model, kDt);
      from_anchor.loadCheckpoint((dir / "anchor.h5").string());

      double anchor_f = 0.0;
      alouette::core::collectiveGuard(evolved.mpiComm(), "rank invariance", [&] {
        // The pinned regression must exercise one plane per rank, not a y split.
        if (!scaling && size == 4 && evolved.field(0).extent(2) != 1) {
          throw std::runtime_error("at np=4 the local z extent must be 1 (one-plane slab)");
        }

        for (int a = 0; a < kFields; ++a) {
          const auto& fa = evolved.field(a);
          const auto& fb = from_anchor.field(a);
          if (std::memcmp(fa.hostData(), fb.hostData(), fa.size() * sizeof(double)) != 0) {
            throw std::runtime_error("field " + std::to_string(a) +
                                     " differs from the np=1 anchor (np=" +
                                     std::to_string(size) + ")");
          }
        }

        std::ifstream txt(dir / "anchor.txt");
        std::string label, token;
        if (!(txt >> label >> token) || label != "F")
          throw std::runtime_error("malformed anchor.txt");
        // strtod parses C99 hexfloats; stream extraction of %a is not portable.
        char* end = nullptr;
        anchor_f = std::strtod(token.c_str(), &end);
        if (end == token.c_str() || *end != '\0' || !std::isfinite(anchor_f))
          throw std::runtime_error("invalid anchor energy");
      });
      const double f = evolved.lyapunov();
      const double scale = std::max(std::abs(anchor_f), 1e-280);
      if (!std::isfinite(f) || std::abs(f - anchor_f) > 1e-12 * scale) {
        throw std::runtime_error("lyapunov differs from the anchor beyond "
                                 "1e-12 relative (np=" +
                                 std::to_string(size) + ")");
      }
      std::printf("GOLD fission_gas.rank_lyapunov np=%d computed=%a "
                  "anchor=%a\n",
                  size, f, anchor_f);
      std::printf("PASS: fission_gas.rank_invariance_%d (fields bit-exact "
                  "against the anchor)\n",
                  size);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_fission_gas_rank_invariance: %s\n", e.what());
    alouette::Runtime::finalize();
    return 1;
  }
  alouette::Runtime::finalize();
  return 0;
}
