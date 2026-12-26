// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file installed_p2_heat_test.cxx
 * \brief Standalone installed-prefix test for P2 heat recipe + spectral assembly.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Recipes.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <numbers>
#include <stdexcept>
#include <string>

namespace {
constexpr double kTwoPi = 2.0 * std::numbers::pi;
}  // namespace

/**
 * \brief Build, assemble, step, and verify a driven heat equation from installed headers.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  const bool device = argc == 2 && std::string(argv[1]) == "--device";
  if (device) {
    alouette::Runtime::configureDevice(alouette::Runtime::mpiComm(), true);
  }
  alouette::Runtime::init(argc, argv);
  int rc = 0;
  {
    try {
      constexpr int kNx = 32;
      constexpr int kNy = 24;
      constexpr double kC = 2.5;
      constexpr double kD = 0.7;
      constexpr double kH = 0.01;
      constexpr double kSrc = 0.3;
      constexpr double kKx = 2.0;
      constexpr double kKy = 1.5;
      constexpr double kQ = 6.25;

      alouette::EquationSystem sys("installed_heat");
      sys.addField("T", alouette::FieldLayout::Conserved);
      sys.addEquation(
          alouette::heat("T", kC, kD).add(alouette::reaction("0.3")));
      auto model = alouette::assembleSpectral(sys);

      void* opaque_world =
          reinterpret_cast<void*>(MPI_COMM_WORLD);  // MPI_Comm handle as void*
      alouette::SpectralGrid grid(kNx, kNy, kTwoPi, 2.0 * kTwoPi);
      alouette::StabilizedSemiImplicit solver(
          grid, *model, kH, opaque_world, alouette::FftKind::R2C,
          device ? alouette::ExecutionKind::Device : alouette::ExecutionKind::Host);

      const auto& g = solver.grid();
      auto state = solver.stageHostState();
      auto& f = state.front();
      for (int j = 0; j < f.extent(1); ++j) {
        const double y = (solver.localY0() + j) * g.dy;
        for (int i = 0; i < f.extent(0); ++i) {
          const double x = (solver.localX0() + i) * g.dx;
          f.host(i, j, 0) = 1.2 + 0.4 * std::cos(kKx * x + kKy * y);
        }
      }
      solver.field(0).copyFrom(f);
      solver.step();
      f.copyFrom(solver.field(0));

      const double gain = 1.0 / (1.0 + kH * kD * kQ / kC);
      const double shift = kH * kSrc / kC;
      double local_err = 0.0;
      for (int j = 0; j < f.extent(1); ++j) {
        const double y = (solver.localY0() + j) * g.dy;
        for (int i = 0; i < f.extent(0); ++i) {
          const double x = (solver.localX0() + i) * g.dx;
          const double exact =
              (1.2 + shift) + 0.4 * gain * std::cos(kKx * x + kKy * y);
          const double error = std::fabs(f.host(i, j, 0) - exact);
          local_err = std::isfinite(error) ? std::fmax(local_err, error) : HUGE_VAL;
        }
      }
      double global_err = 0.0;
      MPI_Allreduce(&local_err, &global_err, 1, MPI_DOUBLE, MPI_MAX,
                    MPI_COMM_WORLD);
      if (!(global_err <= 1e-12)) {
        throw std::runtime_error("installed heat error exceeded 1e-12");
      }

      bool refused_energy = false;
      try {
        (void)solver.lyapunov();
      } catch (const std::logic_error&) {
        refused_energy = true;
      }
      if (!refused_energy) {
        throw std::runtime_error("expected lyapunov() refusal on EnergyPolicy::None");
      }

      if (rank == 0) {
        std::printf("PASS: eq.installed_p2_heat (np=%d, max_err=%.3e)\n", np,
                    global_err);
      }
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL [rank %d]: %s\n", rank, e.what());
      rc = 1;
    }
  }
  alouette::Runtime::finalize();
  MPI_Finalize();
  return rc;
}
