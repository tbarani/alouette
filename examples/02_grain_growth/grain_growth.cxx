// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file grain_growth.cxx
 * \brief Example 02: multi-phase grain growth -- four non-conserved fields,
 *        curvature-driven shrinkage, and why stabilization exists.
 * \author Tommaso Barani
 */

#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

// Generated from free_energies/grain_growth.json: four non-conserved fields.
#include "free_energy_grain_growth.h"
#include "support.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

namespace {

constexpr int kN = 128;      ///< Cells per axis.
constexpr double kL = 64.0;  ///< Domain [0, 64)^2.
constexpr double kDt = 0.1;  ///< Time step.
constexpr long kSnapEvery = 30;  ///< Steps between frames.
constexpr int kGrains = 4;       ///< One field per grain (the model's layout).

}  // namespace

/**
 * \brief Fill the four fields with four circular grains.
 *
 * Each field a is 1 inside grain a and 0 outside, with a tanh interface of
 * width sqrt(2 kappa / W) = sqrt(2) for this model. The grains are disjoint
 * and interior, so the initial state is a valid multi-well state: exactly one
 * field is non-zero at each point.
 *
 * The coordinate of each cell is built from the GLOBAL index (x0 + i): under
 * mpirun a local-index-only coordinate would place every rank's grains at its
 * own origin and the run would change with np.
 *
 * \param s The solver, already constructed.
 */
void init_grains(alouette::StabilizedSemiImplicit& s) {
  const alouette::SpectralGrid& g = s.grid();
  const double radius = 0.18 * std::min(g.Lx, g.Ly);
  const double width = std::sqrt(2.0);
  const double cx[kGrains] = {0.25 * g.Lx, 0.75 * g.Lx, 0.25 * g.Lx,
                              0.75 * g.Lx};
  const double cy[kGrains] = {0.25 * g.Ly, 0.25 * g.Ly, 0.75 * g.Ly,
                              0.75 * g.Ly};
  const int x0 = s.local_x0();
  const int y0 = s.local_y0();
  for (int a = 0; a < kGrains; ++a) {
    alouette::Field<double>& f = s.field(a);
    const int nx = f.extent(0);
    const int ny = f.extent(1);
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = (x0 + i) * g.dx - cx[a];
        const double y = (y0 + j) * g.dy - cy[a];
        const double r = std::sqrt(x * x + y * y);
        f.host(i, j) = 0.5 * (1.0 - std::tanh((r - radius) / width));
      }
    }
  }
}

/**
 * \brief Example 02 entry point.
 * \param argc Argument count; forwarded to alouette::Runtime::init.
 * \param argv Argument vector; argv[1] = output directory, argv[2] = steps.
 * \return 0 on success, 1 if the run threw.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  const std::string out_dir = (argc > 1) ? argv[1] : "out_grain_growth";
  const long steps = (argc > 2) ? std::atol(argv[2]) : 600;

  int rc = 0;
  try {
    // ---- 1. model ----------------------------------------------------------
    alouette::generated::FreeEnergy_grain_growth model;

    // ---- 2. grid -----------------------------------------------------------
    alouette::SpectralGrid2D grid(kN, kN, kL, kL);

    // ---- 3. solver ---------------------------------------------------------
    alouette::StabilizedSemiImplicit solver(grid, model, kDt);

    // ---- 4. initial state --------------------------------------------------
    init_grains(solver);

    // ---- 5. output ---------------------------------------------------------
    // Every field goes in the SAME frames under its declared name, so a
    // ParaView session can contour any single grain or the sum of squares.
    alouette::OutputSeries out(out_dir, "grain_growth",
                               alouette::output_grid(solver.grid()),
                               alouette::Runtime::mpi_comm());
    out.add("phi0", solver.field(0));
    out.add("phi1", solver.field(1));
    out.add("phi2", solver.field(2));
    out.add("phi3", solver.field(3));

    // A derived array across ALL fields: sum_a phi_a^2 is ~1 inside any grain
    // and ~0 in the matrix, which is the cheapest "is there still a grain
    // here" indicator to look at. The series refills it at every write().
    alouette::ConstFields us{std::cref(solver.field(0)),
                             std::cref(solver.field(1)),
                             std::cref(solver.field(2)),
                             std::cref(solver.field(3))};
    out.add_derived("sumsq", [&us](alouette::Field<double>& dst) {
      const int nx = dst.extent(0);
      const int ny = dst.extent(1);
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          double sum = 0.0;
          for (const auto& u : us) {
            const double v = u.get().host(i, j);
            sum += v * v;
          }
          dst.host(i, j) = sum;
        }
      }
      return true;
    });

    const double F0 = solver.lyapunov();  // collective: every rank
    if (alouette_examples::is_rank0()) {
      std::printf("grain_growth: %dx%d, L=%g, dt=%g, steps=%ld, S=%g\n", kN, kN,
                  kL, kDt, steps, model.stabilization(0));
      std::printf("  F(0) = %.10g  (four grains of radius %.2f)\n", F0,
                  0.18 * kL);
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
    std::fprintf(stderr, "grain_growth: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
