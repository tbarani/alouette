// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file checkpoint_restart.cxx
 * \brief Example 06: FieldState HDF5 checkpoint and restart using
 *        SpectralEvolutionProblem and save_field_state_h5 / load_field_state_h5.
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

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>

namespace {

constexpr int kN = 64;           ///< Cells per axis.
constexpr double kL = 32.0;      ///< Domain [0, 32)^2.
constexpr double kDt = 0.05;     ///< Time step.
constexpr unsigned kSeed = 11u;  ///< IC seed: the SAME for both runs.
constexpr double kMean = 0.0;    ///< IC mean.
constexpr double kAmp = 0.05;    ///< IC noise amplitude.

}  // namespace

/**
 * \brief Example 06 entry point.
 * \param argc Argument count; forwarded to alouette::Runtime::init.
 * \param argv Argument vector; argv[1] = output directory, argv[2] = steps.
 * \return 0 on success, 1 if the run threw.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  const std::string out_dir = (argc > 1) ? argv[1] : "out_checkpoint";
  const long steps = (argc > 2) ? std::atol(argv[2]) : 400;
  const long half = steps / 2;
  const std::string ckpt = out_dir + "/state.h5";

  int rc = 0;
  try {
    void* comm = alouette::Runtime::mpi_comm();

    // ---- 1. model, grid, and initial-condition coefficient -----------------
    auto model = std::make_shared<alouette::generated::FreeEnergy_spinodal_ch>();
    const alouette::SpectralGrid2D grid(kN, kN, kL, kL);
    const alouette::NoiseCoefficient ic(kMean, kAmp, kSeed);
    const alouette::Parameters int_params{{"fft", "r2c"}, {"dt", kDt}};

    // ---- 2. run A: uninterrupted reference trajectory ----------------------
    alouette::FieldState state_a = alouette_examples::make_periodic_state(
        grid, alouette::ExecutionKind::Host, alouette::FftKind::R2C, comm);
    state_a.add_field("phi", true);
    state_a.initialize_field("phi", ic, 0.0);

    alouette::SpectralEvolutionProblem run_a(
        "spinodal_ch_a", grid, alouette::ExecutionKind::Host, comm);
    run_a.set_model(model, {"phi"});
    run_a.set_time_integrator("StabilizedSemiImplicit", int_params);
    run_a.initialize(state_a);

    double t_a = 0.0;
    for (long n = 0; n < steps; ++n) {
      run_a.solve(state_a, t_a, kDt);
      t_a += kDt;
    }

    // ---- 3. run B (first half): run, save FieldState to HDF5, destroy ------
    // Everything for the first half lives in its own scope, so after the save
    // the state exists ONLY in the HDF5 checkpoint file.
    {
      alouette::FieldState first_state = alouette_examples::make_periodic_state(
          grid, alouette::ExecutionKind::Host, alouette::FftKind::R2C, comm);
      first_state.add_field("phi", true);
      first_state.initialize_field("phi", ic, 0.0);

      alouette::SpectralEvolutionProblem first_half(
          "spinodal_ch_b", grid, alouette::ExecutionKind::Host, comm);
      first_half.set_model(model, {"phi"});
      first_half.set_time_integrator("StabilizedSemiImplicit", int_params);
      first_half.initialize(first_state);

      double t_half = 0.0;
      alouette::SolveReport last_report;
      for (long n = 0; n < half; ++n) {
        last_report = first_half.solve(first_state, t_half, kDt);
        t_half += kDt;
      }
      // Collective: every rank must call save_field_state_h5. The writer
      // creates the parent directory automatically and writes atomically.
      alouette::save_field_state_h5(ckpt, first_state, t_half, kDt,
                                    last_report.metrics, comm);
      if (alouette_examples::is_rank0()) {
        std::printf("checkpoint_restart: saved %s at t=%g (%ld steps)\n",
                    ckpt.c_str(), t_half, half);
      }
    }

    // ---- 4. run B (second half): load FieldState from HDF5 and continue ----
    alouette::FieldState state_b = alouette_examples::make_periodic_state(
        grid, alouette::ExecutionKind::Host, alouette::FftKind::R2C, comm);
    state_b.add_field("phi", true);
    // NOT initialized from `ic`: the HDF5 checkpoint IS the initial condition.
    const alouette::FieldStateCheckpointInfo info =
        alouette::load_field_state_h5(ckpt, state_b, comm);

    alouette::SpectralEvolutionProblem run_b(
        "spinodal_ch_b", grid, alouette::ExecutionKind::Host, comm);
    run_b.set_model(model, {"phi"});
    run_b.set_time_integrator("StabilizedSemiImplicit", int_params);
    run_b.initialize(state_b);

    double t_b = info.time;
    for (long n = 0; n < steps - half; ++n) {
      run_b.solve(state_b, t_b, info.dt);
      t_b += info.dt;
    }

    // ---- 5. final report ---------------------------------------------------
    // Both states share the same decomposition, so compare elementwise over
    // this rank's slab and reduce globally.
    const alouette::Field<double>& phi_a = state_a.current("phi");
    const alouette::Field<double>& phi_b = state_b.current("phi");
    const int nx = phi_a.extent(0);
    const int ny = phi_a.extent(1);
    const int nz = phi_a.extent(2);
    alouette::Field<double> diff_field("diff", nx, ny, nz);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          diff_field.host(i, j, k) =
              std::abs(phi_a.host(i, j, k) - phi_b.host(i, j, k));
        }
      }
    }
    const double max_diff = alouette_examples::global_max_abs(diff_field);
    const double fa = run_a.lyapunov();  // collective
    const double fb = run_b.lyapunov();  // collective

    if (alouette_examples::is_rank0()) {
      std::printf("  t: uninterrupted %.17g  restarted %.17g\n", t_a, t_b);
      std::printf("  F: uninterrupted %.17g  restarted %.17g\n", fa, fb);
      std::printf("  max |phi_A - phi_B| = %.3g  -> %s\n", max_diff,
                  max_diff == 0.0 ? "bit-for-bit identical"
                                  : "DIFFERENT (the restart is not exact!)");
      std::printf("  inspect the file:  h5dump -H %s\n", ckpt.c_str());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "checkpoint_restart: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
