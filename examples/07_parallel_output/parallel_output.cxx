// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file parallel_output.cxx
 * \brief Example 07: running under mpirun with FieldState, NoiseCoefficient,
 *        SpectralEvolutionProblem, and VtiPostProcessing (.vti / .pvti).
 * \author Tommaso Barani
 */

#include "alouette/core/Coefficient.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

#include "free_energy_spinodal_ch.h"
#include "support.h"

#include <mpi.h>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>

namespace {

constexpr int kN = 128;          ///< Cells per axis.
constexpr double kL = 64.0;      ///< Domain [0, 64)^2.
constexpr double kDt = 0.05;     ///< Time step.
constexpr long kSnapEvery = 30;  ///< Steps between frames.
constexpr unsigned kSeed = 7u;   ///< Deterministic global-index noise seed.
constexpr double kMean = 0.0;    ///< Zero-mean noise for spinodal separation.
constexpr double kAmp = 0.05;    ///< Perturbation half-width.

}  // namespace

/**
 * \brief Example 07 entry point.
 * \param argc Argument count; forwarded to alouette::Runtime::init.
 * \param argv Argument vector; argv[1] = output directory, argv[2] = steps.
 * \return 0 on success, 1 if the run threw.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  const std::string out_dir = (argc > 1) ? argv[1] : "out_parallel";
  const long steps = (argc > 2) ? std::atol(argv[2]) : 600;

  int rc = 0;
  try {
    void* comm = alouette::Runtime::mpi_comm();

    // ---- 1. model and global grid ------------------------------------------
    auto model = std::make_shared<alouette::generated::FreeEnergy_spinodal_ch>();
    const alouette::SpectralGrid2D grid(kN, kN, kL, kL);

    // ---- 2. decomposition-matched FieldState -------------------------------
    alouette::FieldState state = alouette_examples::make_periodic_state(
        grid, alouette::ExecutionKind::Host, alouette::FftKind::R2C, comm);
    state.add_field("phi", true);

    // Every rank reports its own slab once. This is the ONE place where
    // per-rank output is the point: it makes the decomposition visible.
    {
      int rank = 0;
      int np = 1;
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
      MPI_Comm_size(MPI_COMM_WORLD, &np);
      const alouette::CoefficientGrid& g = state.geometry();
      std::printf(
          "  rank %d/%d: slab = [%d..%d] x [%d..%d] (local %dx%d)\n", rank,
          np, g.ox0, g.ox0 + g.local_nx - 1, g.oy0, g.oy0 + g.local_ny - 1,
          g.local_nx, g.local_ny);
    }

    // ---- 3. MPI-invariant initial condition --------------------------------
    // NoiseCoefficient hashes the GLOBAL index (ox0 + i, oy0 + j, oz0 + k), so
    // every rank count starts from the exact same physical field.
    const alouette::NoiseCoefficient ic(kMean, kAmp, kSeed);
    state.initialize_field("phi", ic, 0.0);

    // ---- 4. composable evolution problem -----------------------------------
    alouette::SpectralEvolutionProblem problem(
        "spinodal_ch", grid, alouette::ExecutionKind::Host, comm);
    problem.set_model(model, {"phi"});
    problem.set_time_integrator(
        "StabilizedSemiImplicit",
        alouette::Parameters{{"fft", "r2c"}, {"dt", kDt}});
    problem.initialize(state);

    // ---- 5. post-processing (.vti at np = 1, .pvti mosaic at np > 1) -------
    alouette::VtiPostProcessing vti_pp(
        out_dir, "parallel", {"phi"}, 1, comm);

    const double F0 = problem.lyapunov();  // collective
    if (alouette_examples::is_rank0()) {
      std::printf("parallel_output: %dx%d, L=%g, dt=%g, steps=%ld\n", kN, kN,
                  kL, kDt, steps);
      std::printf("  F(0) = %.12g\n", F0);
    }

    // ---- 6. time loop ------------------------------------------------------
    double t = 0.0;
    int frame_count = 0;
    for (long n = 0; n < steps; ++n) {
      const alouette::SolveReport report = problem.solve(state, t, kDt);
      t += kDt;
      if ((n + 1) % kSnapEvery == 0) {
        vti_pp.execute(state, t, kDt, report.metrics);  // collective
        ++frame_count;
      }
    }

    // ---- 7. final report ---------------------------------------------------
    const double F1 = problem.lyapunov();  // collective
    const double mean = alouette_examples::global_mean(state.current("phi"),
                                                       grid);
    const std::string pvd = out_dir + "/parallel.pvd";
    if (alouette_examples::is_rank0()) {
      std::printf("  F(%ld) = %.12g  (compare across np: must agree)\n", steps,
                  F1);
      std::printf("  mean phi = %.12g  (conserved)\n", mean);
      std::printf("  wrote %d frames + %s\n", frame_count, pvd.c_str());
      std::printf("  verify with:  ./scripts/verify_vti.sh %s\n",
                  out_dir.c_str());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "parallel_output: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
