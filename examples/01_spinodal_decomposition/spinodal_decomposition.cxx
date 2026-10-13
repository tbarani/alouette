// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file spinodal_decomposition.cxx
 * \brief Example 01: binary Cahn-Hilliard spinodal decomposition -- the minimal
 *        complete workflow.
 * \author Tommaso Barani
 *
 * WHAT THIS SHOWS
 * ---------------
 * The seven steps every alouette driver is made of, in the order every other
 * example uses (see examples/README.md for the skeleton and the index):
 *
 *   1. model   2. grid   3. solver   4. initial state   5. output
 *   6. time loop   7. final report
 *
 * THE PHYSICS
 * -----------
 * A symmetric double well f(phi) = (phi^2 - 1)^2 / 4 with conserved dynamics
 *
 *   dphi/dt = M lap(df/dphi) = M lap(phi^3 - phi),
 *
 * declared in free_energies/spinodal_ch.json (kappa = 0.125, M = 1). The
 * initial state is small noise around phi = 0, which is inside the spinodal
 * (f''(0) = -1 < 0), so every mode below k = sqrt(1/(2 kappa)) grows; the
 * pattern then coarsens. Two invariants to watch: the Lyapunov F must
 * decrease, and the mean phi must not move at all.
 *
 * RUN IT
 * ------
 *   ./build/examples/spinodal_decomposition [out_dir] [steps]
 *   # defaults: out_spinodal, 1000 steps of dt = 0.05
 *   paraview out_spinodal/spinodal.pvd
 *
 * The GATED version of this run is ctest `demo.spinodal_vti`
 * (tests/test_spinodal_demo.cxx), which asserts on the output files. This
 * example is the same workflow written to be read and adapted.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

// Generated from free_energies/spinodal_ch.json by tools/codegen_free_energy.py
// at build time. Adding or editing a declaration regenerates this class; see
// example 10 for that workflow.
#include "free_energy_spinodal_ch.h"
// examples/support.h: decomposition-safe noise and global reductions.
#include "support.h"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

namespace {

constexpr int kN = 128;      ///< Cells per axis (128^2).
constexpr double kL = 64.0;  ///< Domain [0, 64)^2. The spinodal wavelength is
                             ///< 2*pi*sqrt(2*kappa) ~ 3.14 for kappa = 0.125,
                             ///< so the box holds ~20 wavelengths.
constexpr double kDt = 0.05;     ///< Time step.
constexpr long kSnapEvery = 50;  ///< Steps between frames.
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
    // ---- 1. model ----------------------------------------------------------
    // The generated Model subclass of free_energies/spinodal_ch.json. Its
    // parameters (kappa, M, S) come from the declaration: to change them, edit
    // the JSON and rebuild (example 10). To hand-write a model instead of
    // declaring one, see example 05.
    alouette::generated::FreeEnergy_spinodal_ch model;

    // ---- 2. grid -----------------------------------------------------------
    // A 2D problem is Nz = 1; a 3D one passes three extents (example 08). The
    // grid is the GLOBAL box: the solver copies it and fills in this rank's
    // pencil decomposition, which is why every later query goes to the solver
    // and never to this object.
    alouette::SpectralGrid2D grid(kN, kN, kL, kL);

    // ---- 3. solver ---------------------------------------------------------
    // The stabilized semi-implicit integrator (the default scheme). dt is
    // re-read at every step, so set_dt() can change it mid-run.
    alouette::StabilizedSemiImplicit solver(grid, model, kDt);

    // ---- 4. initial state --------------------------------------------------
    // Fill the solver's OWN fields, over this rank's local slab. The noise is
    // a function of the GLOBAL cell index (support.h): an IC built from local
    // indices would give every rank the same rows and the run would silently
    // change with np.
    alouette_examples::fill_noise(solver.field(0), solver.local_x0(),
                                  solver.local_y0(), 0.0, 0.05, kSeed);

    // ---- 5. output ---------------------------------------------------------
    // One series = one directory, one .pvd collector, every registered array in
    // every frame. The grid description MUST come from the solver
    // (output_grid(solver.grid())), never from the grid built above: the
    // solver works on a copy and is the only authority on this rank's slab.
    alouette::OutputSeries out(out_dir, "spinodal",
                               alouette::output_grid(solver.grid()),
                               alouette::Runtime::mpi_comm());
    out.add("phi", solver.field(0));

    // A DERIVED array: anything computable from the fields. The series owns the
    // buffer and refills it inside write(), so a frame can never carry a stale
    // copy. Here: the local free-energy density f(phi), straight from the
    // model -- the landscape whose gradient drives the dynamics.
    alouette::ConstFields us{std::cref(solver.field(0))};
    out.add_derived("f", [&model, &us](alouette::Field<double>& dst) {
      model.bulk_density(us, dst);
      return true;
    });

    // Collective calls BEFORE the guard: lyapunov() reduces across ranks, so
    // every rank must call it. Printing stays inside the guard, or the same
    // numbers appear np times.
    const double F0 = solver.lyapunov();
    const double mean0 = alouette_examples::global_mean(solver.field(0),
                                                        solver.grid());
    if (alouette_examples::is_rank0()) {
      std::printf("spinodal_decomposition: %dx%d, L=%g, dt=%g, steps=%ld\n",
                  kN, kN, kL, kDt, steps);
      std::printf("  F(0) = %.10g   mean phi = %.12g\n", F0, mean0);
    }

    // ---- 6. time loop ------------------------------------------------------
    for (long n = 0; n < steps; ++n) {
      solver.step();
      if ((n + 1) % kSnapEvery == 0) {
        // Collectives first (every rank), then the report (rank 0 only).
        const double F_now = solver.lyapunov();
        const double vmax = alouette_examples::global_max_abs(solver.field(0));
        out.write(solver.time());
        if (alouette_examples::is_rank0()) {
          std::printf("  t=%7.3f  F=%.10g  max|phi|=%.4f\n", solver.time(),
                      F_now, vmax);
        }
      }
    }

    // ---- 7. final report ---------------------------------------------------
    const double F1 = solver.lyapunov();
    const double mean1 = alouette_examples::global_mean(solver.field(0),
                                                        solver.grid());
    if (alouette_examples::is_rank0()) {
      std::printf("  F(%ld) = %.10g  (%s)\n", steps, F1,
                  F1 < F0 ? "decreased" : "DID NOT DECREASE");
      std::printf("  mean phi drift = %.3g  (conserved to roundoff)\n",
                  mean1 - mean0);
      std::printf("  wrote %d frames + %s\n", out.frame_count(),
                  out.collector_path().c_str());
      std::printf("  open in ParaView:  paraview %s\n",
                  out.collector_path().c_str());
    }
  } catch (const std::exception& e) {
    // Every failure path in alouette_core reports through exceptions; without
    // this catch a bad parameter aborts with std::terminate and hides the
    // message.
    std::fprintf(stderr, "spinodal_decomposition: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
