// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file spinodal_decomposition.cxx
 * \brief Example 01: binary Cahn-Hilliard spinodal decomposition on the
 *        composable FieldState + SpectralEvolutionProblem API.
 * \author Tommaso Barani
 */

#include "alouette/core/Coefficient.h"
#include "alouette/core/Execution.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

// Generated from free_energies/spinodal_ch.json by tools/codegen_free_energy.py
// at build time. Adding or editing a declaration regenerates this class; see
// example 10 for that workflow.
#include "free_energy_spinodal_ch.h"
// examples/support.h: decomposition-matched FieldState and global reductions.
#include "support.h"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int kN = 128;      ///< Cells per axis (128^2).
constexpr double kL = 64.0;  ///< Domain [0, 64)^2. The spinodal wavelength is
                             ///< 2*pi*sqrt(2*kappa) ~ 3.14 for kappa = 0.125,
                             ///< so the box holds ~20 wavelengths.
constexpr double kDt = 0.05;     ///< Time step.
constexpr int kSnapEvery = 50;   ///< Steps between VTI/CSV outputs and prints.
constexpr double kMeanPhi = 0.0; ///< Initial mean composition.
constexpr double kNoiseAmp = 0.05;  ///< Initial perturbation amplitude.
constexpr unsigned kSeed = 20261013u;  ///< IC seed, fixed so runs are
                                       ///< reproducible.

}  // namespace

/**
 * \brief Example 01 entry point.
 * \param argc Argument count; forwarded to alouette::Runtime::init.
 * \param argv Argument vector; argv[1] = output directory, argv[2] = steps.
 * \return 0 on success, 1 if the run threw (the message goes to stderr).
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  const std::string out_dir = (argc > 1) ? argv[1] : "out_spinodal";
  const long steps = (argc > 2) ? std::atol(argv[2]) : 1000;

  int rc = 0;
  try {
    void* comm = alouette::Runtime::mpi_comm();

    // ---- 1. grid and decomposition-matched FieldState ----------------------
    // A 2D problem is Nz = 1; a 3D one passes three extents (example 08).
    // make_periodic_state queries heFFTe's r2c pencil layout so FieldState
    // owns the exact local slab used by SpectralEvolutionProblem.
    const alouette::SpectralGrid2D grid(kN, kN, kL, kL);
    alouette::FieldState state = alouette_examples::make_periodic_state(
        grid, alouette::ExecutionKind::Host, alouette::FftKind::R2C, comm);
    state.add_field("phi", true);

    // ---- 2. initial state --------------------------------------------------
    // NoiseCoefficient hashes the GLOBAL index (ox0 + i, oy0 + j, oz0 + k), so
    // the initial condition is identical regardless of MPI rank count.
    const alouette::NoiseCoefficient ic(kMeanPhi, kNoiseAmp, kSeed);
    state.initialize_field("phi", ic, 0.0);

    // ---- 3. model and SpectralEvolutionProblem -----------------------------
    // The generated Model subclass of free_energies/spinodal_ch.json. Its
    // parameters (kappa, M, S) come from the declaration: to change them, edit
    // the JSON and rebuild (example 10).
    auto model = std::make_shared<alouette::generated::FreeEnergy_spinodal_ch>();
    alouette::SpectralEvolutionProblem problem(
        "spinodal_ch", grid, alouette::ExecutionKind::Host, comm);
    problem.set_model(model, {"phi"});
    problem.set_time_integrator("StabilizedSemiImplicit",
                                alouette::Parameters{{"fft", "r2c"}});

    // ---- 4. post-processing observers --------------------------------------
    // VtiPostProcessing writes .vti/.pvti frames + .pvd collector;
    // CsvDiagnosticsPostProcessing logs globally reduced mass/min/max and all
    // numeric metrics emitted by SolveReport (including lyapunov).
    const std::string csv_path = out_dir + "/diagnostics.csv";
    problem.add_post_processing(std::make_unique<alouette::VtiPostProcessing>(
        out_dir, "spinodal", std::vector<std::string>{"phi"}, kSnapEvery,
        comm));
    problem.add_post_processing(
        std::make_unique<alouette::CsvDiagnosticsPostProcessing>(
            csv_path, std::vector<std::string>{"phi"}, comm, kSnapEvery));

    // Validate fields, build the underlying spectral solver, and stage state.
    problem.initialize(state);

    // Collective calls BEFORE the guard: lyapunov() and global_mean() reduce
    // across ranks, so every rank must call them.
    const double F0 = problem.lyapunov();
    const double mean0 = alouette_examples::global_mean(
        state.current("phi"), problem.solver().grid());
    if (alouette_examples::is_rank0()) {
      std::printf("spinodal_decomposition: %dx%d, L=%g, dt=%g, steps=%ld\n",
                  kN, kN, kL, kDt, steps);
      std::printf("  F(0) = %.10g   mean phi = %.12g\n", F0, mean0);
    }

    // ---- 5. explicit user-owned time loop ----------------------------------
    double t = 0.0;
    for (long n = 0; n < steps; ++n) {
      const alouette::SolveReport report = problem.solve(state, t, kDt);
      state.update();
      t += kDt;
      problem.execute_post_processings(state, t, kDt);
      if ((n + 1) % kSnapEvery == 0) {
        const double F_now = report.metrics.get_double("lyapunov");
        const double vmax =
            alouette_examples::global_max_abs(state.current("phi"));
        if (alouette_examples::is_rank0()) {
          std::printf("  t=%7.3f  F=%.10g  max|phi|=%.4f\n", t, F_now, vmax);
        }
      }
    }

    // ---- 6. final report ---------------------------------------------------
    const double F1 = problem.lyapunov();
    const double mean1 = alouette_examples::global_mean(
        state.current("phi"), problem.solver().grid());
    if (alouette_examples::is_rank0()) {
      std::printf("  F(%ld) = %.10g  (%s)\n", steps, F1,
                  F1 < F0 ? "decreased" : "DID NOT DECREASE");
      std::printf("  mean phi drift = %.3g  (conserved to roundoff)\n",
                  mean1 - mean0);
      std::printf("  wrote %s/spinodal.pvd and %s\n", out_dir.c_str(),
                  csv_path.c_str());
      std::printf("  open in ParaView:  paraview %s/spinodal.pvd\n",
                  out_dir.c_str());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "spinodal_decomposition: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
