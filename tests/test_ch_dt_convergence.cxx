// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_ch_dt_convergence.cxx
 * \brief Cahn-Hilliard temporal convergence (extends the MMS Allen-Cahn dt-halving
 *         check to the conserved k^4 operator).
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_mms_ch.h"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {
constexpr int kN = 32;
constexpr double kTwoPi = 6.283185307179586;
constexpr double kT = 0.2;
constexpr double kRatioTarget = 2.0;
constexpr double kRatioTol = 0.1;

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
  alouette::generated::FreeEnergy_mms_ch model;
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
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 0;

  const std::vector<double> dts = {2e-3, 1e-3, 5e-4};
  std::vector<double> errs;
  for (double dt : dts) {
    errs.push_back(run_error(dt));
  }
  std::printf("MMS CH dt-halving (N=%d, T=%g):\n", kN, kT);
  for (std::size_t k = 0; k < dts.size(); ++k) {
    std::printf("  dt=%.1e  L2=%.6e\n", dts[k], errs[k]);
  }
  for (std::size_t k = 0; k + 1 < dts.size(); ++k) {
    const double ratio = errs[k] / errs[k + 1];
    std::printf("  ratio E(dt=%.1e)/E(dt=%.1e) = %.4f (target %.1f +/- %.1f)\n",
                dts[k], dts[k + 1], ratio, kRatioTarget, kRatioTol);
    if (std::abs(ratio - kRatioTarget) > kRatioTol) {
      std::fprintf(stderr, "FAIL: CH dt-halving ratio %.4f outside %.1f +/- %.1f\n",
                   ratio, kRatioTarget, kRatioTol);
      rc = 1;
    }
  }

  alouette::Runtime::finalize();
  if (rc == 0) {
    std::printf("PASS: CH first-order dt convergence (two halvings)\n");
  }
  return rc;
}
