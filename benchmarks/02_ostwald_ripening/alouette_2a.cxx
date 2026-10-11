// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file alouette_2a.cxx
 * \brief Benchmark 02a — Ostwald ripening (coupled Cahn-Hilliard + 4 Allen-Cahn).
 * \author Tommaso Barani
 *
 * Same case as the Marlin benchmark of the same name:
 *
 *   benchmarks/02_ostwald_ripening/2a.i   (our copy; Marlin spells its own
 *   directory 02_oswald_ripening -- that URL is kept verbatim)
 *
 * Five coupled fields: a conserved concentration `c` and four non-conserved
 * grain order parameters `n1..n4`.
 *
 *   F      = int [ f(c, n) + sum_a (kappa/2)|grad a|^2 ]
 *   f      = fa (1 - h) + fb h + w g
 *   fa     = rho^2 (c - ca)^2          (rho = sqrt(2), ca = 0.3)
 *   fb     = rho^2 (cb - c)^2          (cb = 0.7)
 *   h      = sum_i n_i^3 (6 n_i^2 - 15 n_i + 10)      (grain interpolation)
 *   \verbatim
 *   g      = sum_i n_i^2 (1 - n_i)^2
 *            + alpha sum_{i<j} n_i^2 n_j^2            (alpha = 5)
 *   \endverbatim
 *   dc/dt  = div{ M grad( df/dc - kappa_c  lap c ) }
 *   dn_i/dt= -L ( df/dn_i - kappa_ni lap n_i )
 *
 * Marlin sets M = 5, L = 5, kappa*M = 15 and kappa*L = 15 (the
 * `ReciprocalLaplacianSquareFactor factor = -15` and
 * `ReciprocalLaplacianFactor factor = 15` entries), and the gradient factor
 * 1.5 = kappa/2, so kappa = 3 for every field. free_energies/ostwald_ripening
 * .json declares exactly that.
 *
 * IC (from 2a.i, `c` and the `nic` expression with idx = 1..4, epsilon = 0.1,
 * psi = 1.5):
 *
 *   \verbatim
 *   c     = 0.5 + 0.01 ( cos(0.105 x) cos(0.11 y)
 *                      + (cos(0.13 x) cos(0.087 y))^2
 *                      + cos(0.025 x - 0.15 y) cos(0.07 x - 0.02 y) )
 *   n_idx = [ epsilon ( cos(0.01 idx x - 4) cos((0.007 + 0.01 idx) y)
 *                     + cos((0.11 + 0.01 idx) x) cos((0.11 + 0.01 idx) y)
 *                     + psi cos((0.046 + 0.001 idx) x + (0.0405 + 0.001 idx) y)
 *                           cos((0.031 + 0.001 idx) x - (0.004 + 0.001 idx) y) ) ]^2
 *   \endverbatim
 *
 * Output: CSV with time,F (the same quantity Marlin's F postprocessor writes).
 *
 * Usage: ./build/benchmarks/alouette_2a out.csv [dt] [tmax]
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_ostwald_ripening.h"

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <fstream>
#include <string>

namespace {

constexpr int kN = 200;
constexpr double kL = 200.0;  // dx = dy = 1

double ic_c(double x, double y) {
  return 0.5 + 0.01 * (std::cos(0.105 * x) * std::cos(0.11 * y) +
                       (std::cos(0.13 * x) * std::cos(0.087 * y)) *
                           (std::cos(0.13 * x) * std::cos(0.087 * y)) +
                       std::cos(0.025 * x - 0.15 * y) *
                           std::cos(0.07 * x - 0.02 * y));
}

double ic_n(double x, double y, int idx) {
  const double eps = 0.1;
  const double psi = 1.5;
  const double d = static_cast<double>(idx);
  const double a = std::cos((0.01 * d) * x - 4.0) *
                   std::cos((0.007 + 0.01 * d) * y);
  const double b = std::cos((0.11 + 0.01 * d) * x) *
                   std::cos((0.11 + 0.01 * d) * y);
  const double cc = std::cos((0.046 + 0.001 * d) * x +
                             (0.0405 + 0.001 * d) * y) *
                    std::cos((0.031 + 0.001 * d) * x -
                             (0.004 + 0.001 * d) * y);
  const double inner = a + b + psi * cc * cc;
  // Marlin's expression is `epsilon*( ... )^2`: epsilon multiplies the SQUARE,
  // it is not squared with it.
  return eps * inner * inner;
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

  const std::string out_csv = (argc > 1) ? argv[1] : "alouette_2a.csv";
  const double dt = (argc > 2) ? std::atof(argv[2]) : 0.01;
  const double tmax = (argc > 3) ? std::atof(argv[3]) : 100.0;
  // Marlin runs this case with [TensorSolver] AdamsBashforthMoulton
  // (predictor_order = 2, corrector_order = 2, corrector_steps = 0) and
  // substeps = 2000. That is 2e6 substeps to t~1e4, which is out of reach for
  // a 200x200 five-field problem here, so instead we take the SAME scheme with
  // a fixed effective dt inside Marlin's own effective-dt range (its outer dt
  // runs 0.001..10, so dt/2000 runs 5e-7..5e-3).
  const std::string scheme = (argc > 4) ? argv[4] : "si";

  alouette::generated::FreeEnergy_ostwald_ripening model;
  alouette::SpectralGrid grid(kN, kN, kL, kL);
  std::unique_ptr<alouette::StabilizedSemiImplicit> solver;
  if (scheme == "abm") {
    auto abm = std::make_unique<alouette::AdamsBashforthMoulton>(grid, model, dt);
    abm->set_predictor_order(2);
    abm->set_corrector_order(2);
    abm->set_corrector_steps(0);
    solver = std::move(abm);
  } else {
    solver = std::make_unique<alouette::StabilizedSemiImplicit>(grid, model, dt);
  }
  if (rank == 0) {
    std::printf("alouette 2a: scheme=%s dt=%g\n", scheme.c_str(), dt);
  }

  // Field layout: 0..3 are n1..n4 (non-conserved), 4 is c (conserved).
  const int x0 = solver->local_x0();
  const int y0 = solver->local_y0();
  const int nx = solver->field(0).extent(0);
  const int ny = solver->field(0).extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double x = (x0 + i) * grid.dx;
      const double y = (y0 + j) * grid.dy;
      for (int a = 0; a < 4; ++a) {
        solver->field(a).host(i, j) = ic_n(x, y, a + 1);
      }
      solver->field(4).host(i, j) = ic_c(x, y);
    }
  }

  std::ofstream csv;
  if (rank == 0) {
    csv.open(out_csv);
    if (!csv) {
      std::fprintf(stderr, "cannot open %s\n", out_csv.c_str());
      return 1;
    }
    csv << "time,F\n";
    csv << "0," << solver->lyapunov() << "\n";
  }

  int step = 0;
  while (solver->time() < tmax) {
    solver->step();
    ++step;
    const double F = solver->lyapunov();
    if (rank == 0) {
      csv << solver->time() << "," << F << "\n";
    }
  }

  if (rank == 0) {
    csv.close();
    std::printf("alouette 2a: dt=%g, %d steps, t=%.6g, wrote %s\n", dt, step,
                solver->time(), out_csv.c_str());
  }
  return 0;
}
