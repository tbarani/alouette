// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file installed_p4_system_test.cxx
 * \brief Standalone installed-prefix test for P4 AC/CH recipes, driven CH
 *        without editing recipes, concurrent solvers, grid offsets, and
 *        mutable frozen inputs.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Recipes.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "free_energy_registry.h"

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <numbers>
#include <stdexcept>
#include <string>

namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi;

/**
 * \brief Throw when a contract check fails.
 * \param condition Required condition.
 * \param msg       Diagnostic text.
 */
void require(bool condition, const std::string& msg) {
  if (!condition) {
    throw std::runtime_error("installed_p4_system_test failed: " + msg);
  }
}

/**
 * \brief Compute global mean of a distributed real field.
 * \param f     Local field slab.
 * \param cells Total global cell count.
 * \param comm  MPI communicator.
 * \return Global mean.
 */
double globalMean(const alouette::Field<double>& f, double cells,
                  MPI_Comm comm) {
  double local = 0.0;
  for (int k = 0; k < f.extent(2); ++k) {
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = 0; i < f.extent(0); ++i) {
        local += f.host(i, j, k);
      }
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, comm);
  return total / cells;
}

}  // namespace

/**
 * \brief Entry point for `eq.installed_system` / `eq.installed_system_mpi`.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on pass, 1 on failure.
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
  const auto exec = device ? alouette::ExecutionKind::Device : alouette::ExecutionKind::Host;
  alouette::Runtime::init(argc, argv);
  int rc = 0;
  {
    try {
      void* opaque_world =
          reinterpret_cast<void*>(MPI_COMM_WORLD);  // MPI_Comm handle as void*
      constexpr int kNx = 16;
      constexpr int kNy = 12;
      const double cells = static_cast<double>(kNx * kNy);
      alouette::SpectralGrid grid(kNx, kNy, 12.0, 10.0);

      // 1. Closed CH parity with installed generated spinodal_ch.
      alouette::EquationSystem ch_sys("inst_closed_ch");
      ch_sys.addField("phi", alouette::FieldLayout::Conserved, 2.0, 0.125)
          .addBulkEnergy(alouette::doubleWellSymmetric("f", "phi", 1.0))
          .addEquation(alouette::cahnHilliard("phi", 1.0, 0.125, "f"));
      auto ch_model = alouette::assembleSpectral(ch_sys);
      auto gen_model = alouette::generated::makeModel("spinodal_ch");
      require(ch_model->conservesMass(0), "closed CH conservesMass is true");

      // 2. Driven CH constructed concurrently by adding reaction without editing recipe.
      alouette::EquationSystem drv_sys("inst_driven_ch");
      drv_sys.setParameter("rate", 0.3)
          .addField("c", alouette::FieldLayout::Conserved, 1.5, 0.125)
          .addInput("T", alouette::FieldLayout::Nonconserved)
          .addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0))
          .addEquation(alouette::cahnHilliard("c", 1.0, 0.125, "f")
                           .add(alouette::reaction("rate * (T - c)")));
      auto drv_model = alouette::assembleSpectral(drv_sys);
      const int c_slot = drv_model->fieldSlot("c");
      const int t_slot = drv_model->fieldSlot("T");
      require(!drv_model->conservesMass(c_slot),
              "driven CH conservesMass must be false");

      // Two concurrent solvers + legacy reference sharing MPI_COMM_WORLD.
      constexpr auto kind = alouette::FftKind::R2C;
      alouette::StabilizedSemiImplicit s_closed(grid, *ch_model, 0.05, opaque_world, kind, exec);
      alouette::StabilizedSemiImplicit s_gen(grid, *gen_model, 0.05,
                                             opaque_world);
      alouette::StabilizedSemiImplicit s_driven(grid, *drv_model, 0.02, opaque_world, kind, exec);

      auto closed = s_closed.stageHostState();
      auto driven = s_driven.stageHostState();
      auto& f_c = closed.front();
      auto& f_g = s_gen.field(0);
      auto& d_c = driven[c_slot];
      auto& d_t = driven[t_slot];
      for (int j = 0; j < f_c.extent(1); ++j) {
        const double y =
            kTwoPi * (s_closed.localY0() + j) / s_closed.grid().Ny;
        for (int i = 0; i < f_c.extent(0); ++i) {
          const double x =
              kTwoPi * (s_closed.localX0() + i) / s_closed.grid().Nx;
          const double v = 0.08 + 0.25 * std::cos(x) - 0.15 * std::sin(y);
          f_c.host(i, j, 0) = v;
          f_g.host(i, j, 0) = v;
          d_c.host(i, j, 0) = v;
          d_t.host(i, j, 0) = 0.9 + 0.2 * std::sin(x);
        }
      }

      s_closed.field(0).copyFrom(f_c);
      s_driven.field(c_slot).copyFrom(d_c);
      s_driven.field(t_slot).copyFrom(d_t);
      const double d_mean0 = globalMean(d_c, cells, MPI_COMM_WORLD);
      for (int step = 0; step < 3; ++step) {
        s_closed.step();
        s_gen.step();
      }
      s_driven.step();
      f_c.copyFrom(s_closed.field(0));
      d_c.copyFrom(s_driven.field(c_slot));
      const double d_mean1 = globalMean(d_c, cells, MPI_COMM_WORLD);

      // Verify closed parity against generated spinodal_ch.
      double local_diff = 0.0;
      for (int j = 0; j < f_c.extent(1); ++j) {
        for (int i = 0; i < f_c.extent(0); ++i) {
          const double error = std::fabs(f_c.host(i, j, 0) - f_g.host(i, j, 0));
          local_diff = std::isfinite(error) ? std::fmax(local_diff, error) : HUGE_VAL;
        }
      }
      double global_diff = 0.0;
      MPI_Allreduce(&local_diff, &global_diff, 1, MPI_DOUBLE, MPI_MAX,
                    MPI_COMM_WORLD);
      require(global_diff <= 1e-12, "closed CH parity exceeded 1e-12");
      require(std::fabs(s_closed.lyapunov() - s_gen.lyapunov()) <= 1e-12,
              "closed CH lyapunov parity exceeded 1e-12");

      // Change frozen input T between steps and verify production increases.
      for (int j = 0; j < d_t.extent(1); ++j) {
        for (int i = 0; i < d_t.extent(0); ++i) {
          d_t.host(i, j, 0) = 2.4;
        }
      }
      s_driven.field(t_slot).copyFrom(d_t);
      s_driven.step();
      d_c.copyFrom(s_driven.field(c_slot));
      const double d_mean2 = globalMean(d_c, cells, MPI_COMM_WORLD);
      require(d_mean1 > d_mean0 && (d_mean2 - d_mean1) > (d_mean1 - d_mean0),
              "driven CH production must track updated frozen T");

      if (rank == 0) {
        std::printf(
            "PASS: eq.installed_system (np=%d, parity=%.3e, dm1=%.6e, dm2=%.6e)\n",
            np, global_diff, d_mean1 - d_mean0, d_mean2 - d_mean1);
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
