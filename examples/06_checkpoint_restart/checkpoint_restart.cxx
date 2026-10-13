// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file checkpoint_restart.cxx
 * \brief Example 06: checkpoint and restart -- stop a run and continue the SAME
 *        trajectory.
 * \author Tommaso Barani
 *
 * WHAT THIS SHOWS
 * ---------------
 * A long run has to survive a wall-clock limit, so the checkpoint has to be
 * exact: a restarted run must continue the same trajectory, not a similar one.
 * The example proves it on itself, in one process:
 *
 *   run A: 400 steps, uninterrupted;
 *   run B: 200 steps, save, DESTROY the solver, build a fresh one, load,
 *          finish the remaining 200 steps;
 *   then compare the two final fields elementwise.
 *
 * The destroyed solver is the point: after the save, the state exists only in
 * the file. The two runs start from the same initial condition (same seed) and
 * the difference printed at the end must be exactly 0.
 *
 * WHAT IS (AND IS NOT) IN THE FILE
 * --------------------------------
 * The checkpoint stores the PHYSICAL state -- every field plus the clock -- in
 * a canonical, decomposition-independent layout (HDF5, written collectively
 * with parallel HDF5). It does NOT store a multistep integrator's
 * extrapolation history: that is a numerical artifact, not state, and the
 * default scheme here has none. A checkpoint written on 4 ranks restarts on 1
 * and vice versa. The header also records the model name, and a restart into a
 * DIFFERENT model is refused rather than silently run.
 *
 * Inspect a file with `h5dump -H <path>` (attributes: nx/ny/nz, lx/ly/lz,
 * time, model, n_fields; one dataset per field).
 *
 * RUN IT
 * ------
 *   ./build/examples/checkpoint_restart [out_dir] [steps]
 *   # defaults: out_checkpoint, 400 steps of dt = 0.05
 *   # the checkpoint file lands in <out_dir>/state.h5
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_spinodal_ch.h"
#include "support.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>

namespace {

constexpr int kN = 64;       ///< Cells per axis.
constexpr double kL = 32.0;  ///< Domain [0, 32)^2.
constexpr double kDt = 0.05; ///< Time step.
constexpr unsigned kSeed = 11u;  ///< IC seed: the SAME for both runs.

}  // namespace

/**
 * \brief Fill the initial condition (identical in both runs).
 * \param s The solver, already constructed.
 */
void init(alouette::StabilizedSemiImplicit& s) {
  alouette_examples::fill_noise(s.field(0), s.local_x0(), s.local_y0(), 0.0,
                                0.05, kSeed);
}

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
    // The checkpoint writer needs its directory to exist (unlike the output
    // series, which creates its own).
    std::filesystem::create_directories(out_dir);

    // ---- 1. model ----------------------------------------------------------
    alouette::generated::FreeEnergy_spinodal_ch model;

    // ---- 2. grid -----------------------------------------------------------
    alouette::SpectralGrid2D grid(kN, kN, kL, kL);

    // ---- 3. solver ---------------------------------------------------------
    // Run A: the uninterrupted reference trajectory, all `steps` of it.
    alouette::StabilizedSemiImplicit run_a(grid, model, kDt);
    init(run_a);
    for (long n = 0; n < steps; ++n) {
      run_a.step();
    }

    // ---- 4..6. run B: stop, checkpoint, restart ---------------------------
    // The first half runs in its own scope, so the solver is DESTROYED at the
    // closing brace: after the save, the state exists only in the file.
    {
      alouette::StabilizedSemiImplicit first_half(grid, model, kDt);
      init(first_half);
      for (long n = 0; n < half; ++n) {
        first_half.step();
      }
      // Collective: every rank must call it. The path is created or
      // overwritten; the directory must exist.
      first_half.save_checkpoint(ckpt);
      if (alouette_examples::is_rank0()) {
        std::printf("checkpoint_restart: saved %s at t=%g (%ld steps)\n",
                    ckpt.c_str(), first_half.time(), half);
      }
    }

    alouette::StabilizedSemiImplicit run_b(grid, model, kDt);
    // NOT initialised afterwards: the checkpoint IS the initial condition.
    run_b.load_checkpoint(ckpt);
    for (long n = 0; n < steps - half; ++n) {
      run_b.step();
    }

    // ---- 7. final report ---------------------------------------------------
    // Both solvers live on the same decomposition, so the comparison is
    // elementwise over this rank's slab, then one global reduction.
    const int nx = run_a.field(0).extent(0);
    const int ny = run_a.field(0).extent(1);
    const int nz = run_a.field(0).extent(2);
    alouette::Field<double> diff_field("diff", nx, ny, nz);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          diff_field.host(i, j, k) =
              std::abs(run_a.field(0).host(i, j, k) -
                       run_b.field(0).host(i, j, k));
        }
      }
    }
    const double max_diff = alouette_examples::global_max_abs(diff_field);
    const double fa = run_a.lyapunov();  // collective
    const double fb = run_b.lyapunov();  // collective

    if (alouette_examples::is_rank0()) {
      std::printf("  t: uninterrupted %.17g  restarted %.17g\n", run_a.time(),
                  run_b.time());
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
