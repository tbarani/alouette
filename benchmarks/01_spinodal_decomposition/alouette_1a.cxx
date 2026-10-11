// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file alouette_1a.cxx
 * \brief Benchmark 01a — spinodal decomposition (PFHub Benchmark 1a).
 * \author Tommaso Barani
 *
 * This is the same case as the Marlin benchmark of the same name:
 *
 *   benchmarks/01_spinodal_decomposition/1a.i
 *     https://github.com/idaholab/marlin/blob/devel/benchmarks/01_spinodal_decomposition/1a.i
 *
 * which is itself PFHub Benchmark 1a
 * (https://pages.nist.gov/pfhub/benchmarks/benchmark1.ipynb). The case is:
 *
 *   F      = int [ f(c) + (kappa/2)|grad c|^2 ]
 *   f(c)   = rho_s (c - c_alpha)^2 (c_beta - c)^2
 *   dc/dt  = div{ M grad( df/dc - kappa lap c ) }
 *
 *   rho_s = 5, c_alpha = 0.3, c_beta = 0.7, kappa = 2, M = 5
 *   domain 200 x 200, dx = 1, periodic
 *   \verbatim
 *   IC: c = 0.5 + 0.01 ( cos(0.105 x) cos(0.11 y)
 *                      + (cos(0.13 x) cos(0.087 y))^2
 *                      + cos(0.025 x - 0.15 y) cos(0.07 x - 0.02 y) )
 *   \endverbatim
 *
 * In Marlin the mobility enters as `ReciprocalLaplacianFactor factor = 5` and
 * the linear term as `ReciprocalLaplacianSquareFactor factor = -10 # -kappa*M`,
 * i.e. M = 5 and kappa*M = 10. The codegen model free_energies/pfhub_bm1.json
 * declares the same numbers, so this runner only has to supply the grid, the
 * IC and the time stepping.
 *
 * Time stepping mirrors Marlin's [Executioner]: IterationAdaptiveDT with
 * dt = 1, growth_factor = 1.1, dtmax = 300. The run stops at t >= kTmax, which
 * covers every time in the reference curves.
 *
 * Output: CSV with the same columns Marlin's postprocessors emit, so the
 * comparison script can treat both identically:
 *     time,F,min_c,max_c
 *
 * Build/run (see ../README.md for the full recipe):
 *   ./build/benchmarks/alouette_1a out_1a.csv
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_pfhub_bm1.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <string>

namespace {

constexpr int kN = 200;        // nx = ny
constexpr double kL = 200.0;   // dx = 1

double ic(double x, double y) {
  return 0.5 + 0.01 * (std::cos(0.105 * x) * std::cos(0.11 * y) +
                       (std::cos(0.13 * x) * std::cos(0.087 * y)) *
                           (std::cos(0.13 * x) * std::cos(0.087 * y)) +
                       std::cos(0.025 * x - 0.15 * y) *
                           std::cos(0.07 * x - 0.02 * y));
}

}  // namespace

static int run(int argc, char** argv);

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run(argc, argv);
  alouette::Runtime::finalize();
  return rc;
}

/**
 * \brief Test body.
 * \param argc Input for the test.
 * \param argv Input for the test.
 * \return 0 on success, non-zero if any check failed.
 */
static int run(int argc, char** argv) {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  const std::string out_csv = (argc > 1) ? argv[1] : "alouette_1a.csv";
  // Marlin steps an adaptive OUTER dt (1, growth 1.1, dtmax 300) and divides
  // each step into `spectral_solve_substeps = 1000` substeps, so the dt that
  // actually enters the update is at most 0.3. Two ways to reproduce that:
  //   * a fixed EFFECTIVE dt of the same order (the default, `dt`);
  //   * Marlin's actual schedule, by passing substeps > 1 (see below).
  const double dt = (argc > 2) ? std::atof(argv[2]) : 0.01;
  const double tmax = (argc > 3) ? std::atof(argv[3]) : 100.0;
  const int substeps = (argc > 4) ? std::atoi(argv[4]) : 1;
  const double growth = (argc > 5) ? std::atof(argv[5]) : 1.1;
  const double dtmax = (argc > 6) ? std::atof(argv[6]) : 300.0;

  alouette::generated::FreeEnergy_pfhub_bm1 model;
  alouette::SpectralGrid grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit solver(grid, model, dt);
  solver.set_substeps(substeps);

  // IC in global coordinates (the slab offset keeps every rank consistent).
  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      solver.field(0).host(i, j) = ic((x0 + i) * grid.dx, (y0 + j) * grid.dy);
    }
  }

  std::ofstream csv;
  if (rank == 0) {
    csv.open(out_csv);
    if (!csv) {
      std::fprintf(stderr, "cannot open %s\n", out_csv.c_str());
      return 1;
    }
    csv << "time,F,min_c,max_c\n";
    csv << "0," << solver.lyapunov() << ",,\n";
  }

  int step = 0;
  double outer = dt;
  while (solver.time() < tmax) {
    // With substeps == 1 this is a fixed dt; with substeps > 1 it is Marlin's
    // adaptive outer dt with the substeps taken inside step().
    solver.set_dt(substeps > 1 ? outer : dt);
    solver.step();
    ++step;
    if (substeps > 1) {
      outer = std::min(outer * growth, dtmax);
    }

    // Marlin writes a row at TIMESTEP_END.
    const alouette::Field<double>& c = solver.field(0);
    double lmin = 1e300;
    double lmax = -1e300;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        lmin = std::min(lmin, c.host(i, j));
        lmax = std::max(lmax, c.host(i, j));
      }
    }
    double cmin = 0.0;
    double cmax = 0.0;
    MPI_Allreduce(&lmin, &cmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&lmax, &cmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    const double F = solver.lyapunov();
    if (rank == 0) {
      csv << solver.time() << "," << F << "," << cmin << "," << cmax << "\n";
    }
  }

  if (rank == 0) {
    csv.close();
    std::printf("alouette 1a: dt=%g substeps=%d, %d steps, t=%.6g, wrote %s\n", dt, substeps, step,
                solver.time(), out_csv.c_str());
  }
  return 0;
}
