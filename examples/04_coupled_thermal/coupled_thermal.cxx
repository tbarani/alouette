// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file coupled_thermal.cxx
 * \brief Example 04: coupled thermal / phase-field -- enthalpy + order
 *        parameter, phase-dependent conductivity, derived T and alpha.
 * \author Tommaso Barani
 */

#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/models/Model.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "support.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

namespace {

constexpr int kN = 64;         ///< Cells per axis.
constexpr double kL = 8.0;     ///< Domain [0, 8)^2.
constexpr double kDt = 1e-3;   ///< Time step (thermal diffusion needs a small
                               ///< one; the diffusion part itself is
                               ///< unconditionally stable, the couplings are
                               ///< not -- see docs/DESIGN_MOBILITY_CEILING.md).
constexpr long kSnapEvery = 200;  ///< Steps between frames.
constexpr double kTM = 1.0;       ///< Melting temperature.
constexpr double kSeedRadius = 0.3 * kL;  ///< Radius of the solid seed.

}  // namespace

/**
 * \brief Fill the fields with a solid seed in an undercooled liquid.
 *
 * phi is a tanh profile (1 inside the seed, 0 outside, width sqrt(2 kappa/W)),
 * and H is set CONSISTENTLY from the model's own enthalpy() -- H = c_p T +
 * S_L h(phi) -- rather than by hand. Writing H = c_p T would silently drop the
 * latent part of the initial state.
 *
 * Coordinates come from the GLOBAL index, as everywhere.
 *
 * \param s            The solver, already constructed.
 * \param model        The thermal model, used for enthalpy().
 * \param undercooling T_m - T of the liquid; the seed grows only when the
 *                     undercooling exceeds the curvature penalty Gamma/R.
 */
void init_solid_seed(alouette::StabilizedSemiImplicit& s,
                     const alouette::ThermalPhaseField& model,
                     double undercooling) {
  const alouette::SpectralGrid& g = s.grid();
  const double width = std::sqrt(2.0 * model.gradient_coeff(0));
  const double t0 = kTM - undercooling;
  const double cx = 0.5 * g.Lx;
  const double cy = 0.5 * g.Ly;
  const int x0 = s.local_x0();
  const int y0 = s.local_y0();
  alouette::Field<double>& phi = s.field(0);
  alouette::Field<double>& H = s.field(1);
  const int nx = phi.extent(0);
  const int ny = phi.extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double x = (x0 + i) * g.dx - cx;
      const double y = (y0 + j) * g.dy - cy;
      const double r = std::sqrt(x * x + y * y);
      const double p = 0.5 * (1.0 - std::tanh((r - kSeedRadius) / width));
      phi.host(i, j) = p;
      H.host(i, j) = model.enthalpy(p, t0);
    }
  }
}

/**
 * \brief Example 04 entry point.
 * \param argc Argument count; forwarded to alouette::Runtime::init.
 * \param argv Argument vector; argv[1] = output directory, argv[2] = steps.
 * \return 0 on success, 1 if the run threw.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  const std::string out_dir = (argc > 1) ? argv[1] : "out_coupled_thermal";
  const long steps = (argc > 2) ? std::atol(argv[2]) : 2000;
  const double undercooling = (argc > 3) ? std::atof(argv[3]) : 0.5;

  int rc = 0;
  try {
    // ---- 1. model ----------------------------------------------------------
    alouette::ThermalPhaseFieldParams p;
    p.alpha_alpha = 3.0;  // solid (phi = 1): the high-conductivity phase
    p.alpha_beta = 1.0;   // liquid (phi = 0)
    p.latent = 0.4;       // S_L = L / c_p
    p.melting = kTM;
    p.cp = 1.0;
    p.W = 1.0;            // barrier height
    p.kappa = 1.0;        // gradient coefficient
    p.L_phi = 1.0;        // WELL below the mobility ceiling (~3)
    p.stabilization = 0.1;
    alouette::ThermalPhaseField model(p);

    // ---- 2. grid -----------------------------------------------------------
    alouette::SpectralGrid2D grid(kN, kN, kL, kL);

    // ---- 3. solver ---------------------------------------------------------
    alouette::StabilizedSemiImplicit solver(grid, model, kDt);

    // ---- 4. initial state --------------------------------------------------
    init_solid_seed(solver, model, undercooling);

    // ---- 5. output ---------------------------------------------------------
    alouette::OutputSeries out(out_dir, "coupled_thermal",
                               alouette::output_grid(solver.grid()),
                               alouette::Runtime::mpi_comm());
    out.add("phi", solver.field(0));
    out.add("H", solver.field(1));

    // T and alpha are DERIVED: the model recovers them pointwise from (phi, H).
    // T is what you actually want to look at, and it is not a field.
    alouette::ConstFields us{std::cref(solver.field(0)),
                             std::cref(solver.field(1))};
    out.add_derived("T", model, us);
    out.add_derived("alpha", model, us);

    const double H0 = alouette_examples::global_mean(solver.field(1),
                                                     solver.grid());
    if (alouette_examples::is_rank0()) {
      std::printf("coupled_thermal: %dx%d, L=%g, dt=%g, steps=%ld\n", kN, kN,
                  kL, kDt, steps);
      std::printf("  solid seed r=%.3f in liquid T=%.2f (T_m=%g, S_L=%g)\n",
                  kSeedRadius, kTM - undercooling, kTM, p.latent);
      std::printf("  mean H(0) = %.12g\n", H0);
    }

    // ---- 6. time loop ------------------------------------------------------
    for (long n = 0; n < steps; ++n) {
      solver.step();
      if ((n + 1) % kSnapEvery == 0) {
        // T min/max: recover T exactly as the writer does, then reduce.
        alouette::Field<double> T("T", solver.field(0).extent(0),
                                  solver.field(0).extent(1),
                                  solver.field(0).extent(2));
        model.derived_field("T", us, T);
        double tmin = 0.0;
        double tmax = 0.0;
        alouette_examples::global_min_max(T, tmin, tmax);  // collective
        const double H_now = alouette_examples::global_mean(solver.field(1),
                                                            solver.grid());
        const double phi_mean = alouette_examples::global_mean(
            solver.field(0), solver.grid());
        out.write(solver.time());  // collective
        if (alouette_examples::is_rank0()) {
          std::printf(
              "  t=%6.3f  mean phi=%.4f  T in [%.4f, %.4f]  mean H=%.12g\n",
              solver.time(), phi_mean, tmin, tmax, H_now);
        }
      }
    }

    // ---- 7. final report ---------------------------------------------------
    const double H1 = alouette_examples::global_mean(solver.field(1),
                                                     solver.grid());
    if (alouette_examples::is_rank0()) {
      std::printf("  mean H drift = %.3g  (conserved to roundoff; this is the\n"
                  "                   check for this model -- NOT lyapunov())\n",
                  H1 - H0);
      std::printf("  wrote %d frames + %s  (each frame carries phi, H, T AND "
                  "alpha)\n",
                  out.frame_count(), out.collector_path().c_str());
      std::printf("  open in ParaView:  paraview %s\n",
                  out.collector_path().c_str());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "coupled_thermal: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
