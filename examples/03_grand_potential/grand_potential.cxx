// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file grand_potential.cxx
 * \brief Example 03: grand-potential (KKS/Plapp) two-phase model -- the
 *        chemical potential is a DERIVED field, and why.
 * \author Tommaso Barani
 *
 * WHAT THIS SHOWS
 * ---------------
 * The same seven steps, with the model kind that has a genuinely different
 * post-processing story:
 *
 *   * the fields are (phi, c): a NON-CONSERVED order parameter and a CONSERVED
 *     composition. The chemical potential mu is NOT a field -- it is recovered
 *     pointwise from (phi, c), so `add()` cannot take it at all;
 *   * the series registers it with the model-aware form
 *     `add_derived("mu", model, us)`, and every frame then carries mu;
 *   * composition is conserved BY CONSTRUCTION (the model's equation is two
 *     constant-coefficient Laplacians), so the mean of c must not move.
 *
 * THE PHYSICS
 * -----------
 * The conformance fixture free_energies/gp_fixture.json: two parabolic phases
 * with UNEQUAL susceptibilities (chi_alpha = 0.8, chi_beta = 1.2 -- deliberately
 * unequal, "to expose coupling mistakes"), common-tangent offsets
 * ca_eq = 0.7 / cb_eq = 0.2, and a double-well barrier on phi. The interface
 * width is sqrt(2 kappa / W) = 0.2; the domain is 8 x 8, so the structure is
 * well resolved.
 *
 * THE MEAN COMPOSITION IS PHYSICS. At the common-tangent chemical potential
 * (mu* = mu_eq = 0.1 for this fixture) the two phases sit at
 *
 *   c_alpha = ca_eq + chi_alpha (mu* - mu_eq) = 0.70,
 *   c_beta  = cb_eq  + chi_beta  (mu* - mu_eq) = 0.20,
 *
 * so the TWO-PHASE WINDOW is 0.20 < c < 0.70. The example starts at c = 0.45,
 * the middle of that window (equal phase fractions), with phi = 0.5 + noise.
 * Starting at c = 0.75 instead -- outside the window -- makes the whole domain
 * the alpha phase: the run converges, F stops moving, and nothing is
 * simulated. That is why the initial condition belongs with the physics (see
 * the initial_condition block of free_energies/kks_two_phase.json) and why
 * this example sets it explicitly.
 *
 * WHAT TO LOOK AT IN PARAVIEW
 * ---------------------------
 *   * `c` -- the conserved composition;
 *   * `mu` -- the recovered chemical potential. It should be nearly UNIFORM at
 *     equilibrium: equal mu in both phases is the common-tangent condition
 *     this whole formulation exists to satisfy. If your run shows mu jumping
 *     across the interface at equilibrium, the coupling is wrong.
 *
 * RUN IT
 * ------
 *   ./build/examples/grand_potential [out_dir] [steps]
 *   # defaults: out_grand_potential, 1000 steps of dt = 0.05
 *   paraview out_grand_potential/grand_potential.pvd
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_gp_fixture.h"
#include "support.h"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

namespace {

constexpr int kN = 128;      ///< Cells per axis.
constexpr double kL = 8.0;   ///< Domain [0, 8)^2: 40 interface widths across.
constexpr double kDt = 0.05; ///< Time step.
constexpr long kSnapEvery = 50;  ///< Steps between frames.
constexpr double kC0 = 0.45;  ///< Mean composition: the middle of the
                              ///< two-phase window [0.20, 0.70], so the
                              ///< equilibrium is an equal alpha/beta mixture
                              ///< and the mean mu settles near mu* = 0.1.
constexpr unsigned kSeedPhi = 31u;  ///< Seed for the phi noise.

}  // namespace

/**
 * \brief Example 03 entry point.
 * \param argc Argument count; forwarded to alouette::Runtime::init.
 * \param argv Argument vector; argv[1] = output directory, argv[2] = steps.
 * \return 0 on success, 1 if the run threw.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  const std::string out_dir = (argc > 1) ? argv[1] : "out_grand_potential";
  const long steps = (argc > 2) ? std::atol(argv[2]) : 1000;

  int rc = 0;
  try {
    // ---- 1. model ----------------------------------------------------------
    // The generated subclass of free_energies/gp_fixture.json. Field layout:
    // 0 = phi (non-conserved), 1 = c (conserved).
    alouette::generated::FreeEnergy_gp_fixture model;

    // ---- 2. grid -----------------------------------------------------------
    alouette::SpectralGrid2D grid(kN, kN, kL, kL);

    // ---- 3. solver ---------------------------------------------------------
    alouette::StabilizedSemiImplicit solver(grid, model, kDt);

    // ---- 4. initial state --------------------------------------------------
    // phi: 0.5 (the barrier top, so both phases are present) plus noise to
    // select the pattern. c: uniform 0.45, inside the two-phase window
    // [0.20, 0.70] -- outside it the whole domain becomes ONE phase and the
    // run converges to nothing (see the file header).
    alouette_examples::fill_noise(solver.field(0), solver.local_x0(),
                                  solver.local_y0(), 0.5, 0.05, kSeedPhi);
    alouette_examples::fill_noise(solver.field(1), solver.local_x0(),
                                  solver.local_y0(), kC0, 0.0, 0u);

    // ---- 5. output ---------------------------------------------------------
    alouette::OutputSeries out(out_dir, "grand_potential",
                               alouette::output_grid(solver.grid()),
                               alouette::Runtime::mpi_comm());
    out.add("phi", solver.field(0));
    out.add("c", solver.field(1));

    // The model-aware derived form: the series asks the MODEL for "mu" (a name
    // it does not answer to is refused HERE, not written as an empty array for
    // the whole run) and owns the buffer, refilling it inside every write().
    alouette::ConstFields us{std::cref(solver.field(0)),
                             std::cref(solver.field(1))};
    out.add_derived("mu", model, us);

    const double F0 = solver.lyapunov();  // collective
    const double c0 = alouette_examples::global_mean(solver.field(1),
                                                     solver.grid());
    if (alouette_examples::is_rank0()) {
      std::printf("grand_potential: %dx%d, L=%g, dt=%g, steps=%ld\n", kN, kN,
                  kL, kDt, steps);
      std::printf("  F(0) = %.10g   mean c = %.12g\n", F0, c0);
    }

    // ---- 6. time loop ------------------------------------------------------
    for (long n = 0; n < steps; ++n) {
      solver.step();
      if ((n + 1) % kSnapEvery == 0) {
        // Recover mu locally, exactly as the writer does, so the progress line
        // reports the same quantity the frames carry.
        alouette::Field<double> mu("mu", solver.field(0).extent(0),
                                   solver.field(0).extent(1),
                                   solver.field(0).extent(2));
        const bool have_mu = model.derived_field("mu", us, mu);
        const double mu_mean =
            have_mu ? alouette_examples::global_mean(mu, solver.grid()) : 0.0;
        const double F_now = solver.lyapunov();  // collective
        const double c_now = alouette_examples::global_mean(solver.field(1),
                                                            solver.grid());
        out.write(solver.time());  // collective
        if (alouette_examples::is_rank0()) {
          std::printf("  t=%7.3f  F=%.10g  mean c=%.12g  mean mu=%.6g\n",
                      solver.time(), F_now, c_now, mu_mean);
        }
      }
    }

    // ---- 7. final report ---------------------------------------------------
    const double F1 = solver.lyapunov();
    const double c1 = alouette_examples::global_mean(solver.field(1),
                                                     solver.grid());
    if (alouette_examples::is_rank0()) {
      std::printf("  F(%ld) = %.10g\n", steps, F1);
      std::printf("  mean c drift = %.3g  (conserved by construction)\n",
                  c1 - c0);
      std::printf("  wrote %d frames + %s  (each frame carries phi, c AND mu)\n",
                  out.frame_count(), out.collector_path().c_str());
      std::printf("  open in ParaView:  paraview %s\n",
                  out.collector_path().c_str());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "grand_potential: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
