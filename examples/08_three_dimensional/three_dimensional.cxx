// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file three_dimensional.cxx
 * \brief Example 08: a genuine 3D run using FieldState, NoiseCoefficient,
 *        SpectralEvolutionProblem, and VtiPostProcessing.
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

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

constexpr int kN = 48;           ///< Cells per axis (48^3).
constexpr double kL = 24.0;      ///< Domain [0, 24)^3; dx = 0.5 resolves the
                                 ///< spinodal wavelength (~3.1) and interface.
constexpr double kDt = 0.05;     ///< Time step.
constexpr long kSnapEvery = 40;  ///< Steps between frames.
constexpr unsigned kSeed = 48u;  ///< Deterministic global-index noise seed.
constexpr double kMean = 0.0;    ///< IC mean.
constexpr double kAmp = 0.05;    ///< IC noise amplitude.

}  // namespace

/**
 * \brief Example 08 entry point.
 * \param argc Argument count; forwarded to alouette::Runtime::init.
 * \param argv Argument vector; argv[1] = output directory, argv[2] = steps.
 * \return 0 on success, 1 if the run threw.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  const std::string out_dir = (argc > 1) ? argv[1] : "out_3d";
  const long steps = (argc > 2) ? std::atol(argv[2]) : 400;

  int rc = 0;
  try {
    void* comm = alouette::Runtime::mpi_comm();

    // ---- 1. model ----------------------------------------------------------
    // The model is dimensionality-agnostic: the same generated class serves 2D
    // and 3D, because it only ever sees ksq() at this rank's global modes.
    auto model = std::make_shared<alouette::generated::FreeEnergy_spinodal_ch>();

    // ---- 2. 3D grid and decomposition-matched FieldState -------------------
    // Three extents, three lengths. A 2D run is this with Nz = 1 and Lz = 1.
    const alouette::SpectralGrid2D grid(kN, kN, kN, kL, kL, kL);
    alouette::FieldState state = alouette_examples::make_periodic_state(
        grid, alouette::ExecutionKind::Host, alouette::FftKind::R2C, comm);
    state.add_field("phi", true);

    // ---- 3. initial state via NoiseCoefficient -----------------------------
    // Evaluates the global-index hash on all three axes (ox0+i, oy0+j, oz0+k).
    // For a smooth spherical inclusion instead of noise, swap in:
    //   alouette::TanhSphereCoefficient ic(0.5*kL, 0.5*kL, 0.5*kL, 6.0, 1.0,
    //                                      1.0, -1.0);
    const alouette::NoiseCoefficient ic(kMean, kAmp, kSeed);
    state.initialize_field("phi", ic, 0.0);

    // A documented trap, triggered once on purpose. Remove this block in your
    // own code; it is here so you can recognise the refusal.
    try {
      (void)state.current("phi").host(0, 0);
      if (alouette_examples::is_rank0()) {
        std::printf("  host(i,j) did NOT refuse a 3D field (unexpected)\n");
      }
    } catch (const std::logic_error& e) {
      if (alouette_examples::is_rank0()) {
        std::printf("  host(i,j) on a 3D field refuses, as documented: %s\n",
                    e.what());
      }
    }

    // ---- 4. composable evolution problem -----------------------------------
    alouette::SpectralEvolutionProblem problem(
        "spinodal_ch_3d", grid, alouette::ExecutionKind::Host, comm);
    problem.set_model(model, {"phi"});
    problem.set_time_integrator(
        "StabilizedSemiImplicit",
        alouette::Parameters{{"fft", "r2c"}, {"dt", kDt}});
    problem.initialize(state);

    // ---- 5. post-processing ------------------------------------------------
    // The same VtiPostProcessing as in 2D: 3D volumes follow from Nz > 1.
    alouette::VtiPostProcessing vti_pp(
        out_dir, "three_dimensional", {"phi"}, 1, comm);

    const double F0 = problem.lyapunov();  // collective
    if (alouette_examples::is_rank0()) {
      std::printf("three_dimensional: %dx%dx%d, L=%g, dt=%g, steps=%ld\n", kN,
                  kN, kN, kL, kDt, steps);
      std::printf("  F(0) = %.10g\n", F0);
    }

    // ---- 6. time loop ------------------------------------------------------
    double t = 0.0;
    int frame_count = 0;
    for (long n = 0; n < steps; ++n) {
      const alouette::SolveReport report = problem.solve(state, t, kDt);
      t += kDt;
      if ((n + 1) % kSnapEvery == 0) {
        const double F_now = report.metrics.get_double("lyapunov");
        vti_pp.execute(state, t, kDt, report.metrics);  // collective
        ++frame_count;
        if (alouette_examples::is_rank0()) {
          std::printf("  t=%7.3f  F=%.10g\n", t, F_now);
        }
      }
    }

    // ---- 7. final report ---------------------------------------------------
    const double F1 = problem.lyapunov();
    const std::string pvd = out_dir + "/three_dimensional.pvd";
    if (alouette_examples::is_rank0()) {
      std::printf("  F(%ld) = %.10g  (%s)\n", steps, F1,
                  F1 < F0 ? "decreased" : "DID NOT DECREASE");
      std::printf("  wrote %d frames + %s\n", frame_count, pvd.c_str());
      std::printf("  open in ParaView:  paraview %s\n", pvd.c_str());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "three_dimensional: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
