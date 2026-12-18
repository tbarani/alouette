// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file three_dimensional.cxx
 * \brief Example 08: a genuine 3D run -- the 3D grid, host(i, j, k), and the
 *        2D-accessor trap.
 * \author Tommaso Barani
 */

#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_spinodal_ch.h"
#include "support.h"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>

namespace {

constexpr int kN = 48;       ///< Cells per axis (48^3).
constexpr double kL = 24.0;  ///< Domain [0, 24)^3; dx = 0.5 resolves the
                             ///< spinodal wavelength (~3.1) and the interface.
constexpr double kDt = 0.05; ///< Time step.
constexpr long kSnapEvery = 40;  ///< Steps between frames.
constexpr unsigned kSeed = 48u;  ///< IC seed.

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
    // ---- 1. model ----------------------------------------------------------
    // The model is dimensionality-agnostic: the same generated class serves 2D
    // and 3D, because it only ever sees ksq() at this rank's global modes.
    alouette::generated::FreeEnergy_spinodal_ch model;

    // ---- 2. grid -----------------------------------------------------------
    // Three extents, three lengths. A 2D run is this with Nz = 1 and Lz = 1.
    alouette::SpectralGrid2D grid(kN, kN, kN, kL, kL, kL);

    // ---- 3. solver ---------------------------------------------------------
    alouette::StabilizedSemiImplicit solver(grid, model, kDt);

    // ---- 4. initial state --------------------------------------------------
    // The 3D fill: local extents, GLOBAL coordinates on all three axes.
    alouette_examples::fill_noise_3d(solver.field(0), solver.local_x0(),
                                     solver.local_y0(), solver.local_z0(), 0.0,
                                     0.05, kSeed);

    // A documented trap, triggered once on purpose. Remove this block in your
    // own code; it is here so you can recognise the refusal.
    try {
      (void)solver.field(0).host(0, 0);
      if (alouette_examples::is_rank0()) {
        std::printf("  host(i,j) did NOT refuse a 3D field (unexpected)\n");
      }
    } catch (const std::logic_error& e) {
      if (alouette_examples::is_rank0()) {
        std::printf("  host(i,j) on a 3D field refuses, as documented: %s\n",
                    e.what());
      }
    }

    // ---- 5. output ---------------------------------------------------------
    // The same OutputSeries as in 2D: the 3D frames are picked up from the
    // grid description (global_nz > 1).
    alouette::OutputSeries out(out_dir, "three_dimensional",
                               alouette::output_grid(solver.grid()),
                               alouette::Runtime::mpi_comm());
    out.add("phi", solver.field(0));

    const double F0 = solver.lyapunov();  // collective
    if (alouette_examples::is_rank0()) {
      std::printf("three_dimensional: %dx%dx%d, L=%g, dt=%g, steps=%ld\n", kN,
                  kN, kN, kL, kDt, steps);
      std::printf("  F(0) = %.10g\n", F0);
    }

    // ---- 6. time loop ------------------------------------------------------
    for (long n = 0; n < steps; ++n) {
      solver.step();
      if ((n + 1) % kSnapEvery == 0) {
        const double F_now = solver.lyapunov();  // collective
        out.write(solver.time());                // collective
        if (alouette_examples::is_rank0()) {
          std::printf("  t=%7.3f  F=%.10g\n", solver.time(), F_now);
        }
      }
    }

    // ---- 7. final report ---------------------------------------------------
    const double F1 = solver.lyapunov();
    if (alouette_examples::is_rank0()) {
      std::printf("  F(%ld) = %.10g  (%s)\n", steps, F1,
                  F1 < F0 ? "decreased" : "DID NOT DECREASE");
      std::printf("  wrote %d frames + %s\n", out.frame_count(),
                  out.collector_path().c_str());
      std::printf("  open in ParaView:  paraview %s\n",
                  out.collector_path().c_str());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "three_dimensional: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
