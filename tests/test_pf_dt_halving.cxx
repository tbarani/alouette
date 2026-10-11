// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_pf_dt_halving.cxx
 * \brief M1 gate 5: the stabilized semi-implicit scheme is first order in dt.
 * \author Tommaso Barani
 *
 * Halving dt halves the L2 error against a manufactured (MMS) Allen-Cahn
 * solution; the ratio must be 2.0 +/- 0.1.
 *
 * Reference: docs/DEVELOPMENT_PLAN.md §6 M1 gate 5.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_mms_ac.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {
constexpr int kN = 32;
constexpr double kTwoPi = 6.283185307179586;
constexpr double kT = 0.2;
constexpr double kDtCoarse = 2e-3;
constexpr double kDtFine = 1e-3;

double manufactured(double x, double y, double t) {
  return std::exp(-t) * std::sin(x) * std::sin(y);
}

double l2_error(const alouette::Field<double>& f,
                const alouette::SpectralGrid2D& g, double t) {
  double s = 0.0;
  for (int j = 0; j < g.Ny; ++j) {
    for (int i = 0; i < g.Nx; ++i) {
      const double d = f.host(i, j) - manufactured(i * g.dx, j * g.dy, t);
      s += d * d;
    }
  }
  return std::sqrt(s / static_cast<double>(g.Nx) / static_cast<double>(g.Ny));
}

double run_error(double dt) {
  alouette::generated::FreeEnergy_mms_ac model;
  alouette::SpectralGrid2D grid(kN, kN, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, model, dt);
  auto& phi = solver.field(0);
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      phi.host(i, j) = manufactured(i * grid.dx, j * grid.dy, 0.0);
    }
  }
  const int steps = static_cast<int>(std::lround(kT / dt));
  for (int n = 0; n < steps; ++n) {
    solver.step();
  }
  return l2_error(solver.field(0), grid, kT);
}
}  // namespace

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  const double e_coarse = run_error(kDtCoarse);
  const double e_fine = run_error(kDtFine);
  const double ratio = e_coarse / e_fine;
  std::printf("MMS AC dt-halving: E(dt=%.0e)=%.6e E(dt/2)=%.6e ratio=%.4f\n",
              kDtCoarse, e_coarse, e_fine, ratio);
  if (std::abs(ratio - 2.0) > 0.1) {
    std::fprintf(stderr, "FAIL: dt-halving ratio %.4f not in 2.0 +/- 0.1\n",
                 ratio);
    return 1;
  }
  std::printf("PASS: first-order dt convergence (ratio %.4f)\n", ratio);
  return 0;
}

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run();
  alouette::Runtime::finalize();
  return rc;
}
