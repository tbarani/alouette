// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_regression_mms_ac.cxx
 * \brief M1 gate 6b (regression anchor): MMS Allen-Cahn. The manufactured solution
 *         phi*(x,y,t) = exp(-t) sin(x) sin(y) is imposed by a source term emitted by
 * \author Tommaso Barani
 *
 * the free-energy codegen (free_energies/mms_ac.json "source"). The numerical
 * solution is checked against phi* at sample times.
 *
 * For this phi*, with f = (phi^2-1)^2/4, kappa = M = 1:
 *   d_t phi* = -phi*,  Lap phi* = -2 phi*,  f'(phi*) = phi*^3 - phi*
 * so the MMS source is d_t phi* + M (f'(phi*) - kappa Lap phi*) = phi*^3.
 *
 * Reference: docs/DEVELOPMENT_PLAN.md §6 M1 gate 6, §9 (PFHub BM7 MMS).
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_mms_ac.h"

#include <cmath>
#include <cstdio>
#include <string>

#include "gold.h"
#include <vector>

namespace {
constexpr int kN = 64;
constexpr double kTwoPi = 6.283185307179586;
constexpr double kDt = 1e-4;
constexpr double kTol = 2e-4;

double manufactured(double x, double y, double t) {
  return std::exp(-t) * std::sin(x) * std::sin(y);
}
}  // namespace

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  alouette::generated::FreeEnergy_mms_ac model;
  if (!model.has_source()) {
    std::fprintf(stderr, "FAIL: mms_ac model has no source\n");
    return 1;
  }
  alouette::SpectralGrid2D grid(kN, kN, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);
  auto& phi = solver.field(0);
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      phi.host(i, j) = manufactured(i * grid.dx, j * grid.dy, 0.0);
    }
  }

  const std::vector<double> sample_times = {0.25, 0.5, 1.0};
  std::size_t next = 0;
  const int total = static_cast<int>(std::lround(sample_times.back() / kDt));
  int bad = 0;
  int gold_fail = 0;
  // Stored L2 error against the MANUFACTURED solution at each sample time.
  const double gold_l2[] = {4.63098539838e-05, 6.77382859785e-05,
                             8.05349816584e-05};
  for (int n = 1; n <= total; ++n) {
    solver.step();
    if (next < sample_times.size() &&
        std::abs(solver.time() - sample_times[next]) < 0.5 * kDt) {
      double s = 0.0;
      for (int j = 0; j < kN; ++j) {
        for (int i = 0; i < kN; ++i) {
          const double d =
              phi.host(i, j) -
              manufactured(i * grid.dx, j * grid.dy, solver.time());
          s += d * d;
        }
      }
      const double l2 = std::sqrt(s / static_cast<double>(kN) / kN);
      std::printf("  t=%.2f  L2=%.6e (tol %.1e)\n", solver.time(), l2, kTol);
      if (next < 3) {
        gold_fail |= gold::check(
            (std::string("mms_ac.L2_t") + std::to_string(next)).c_str(), l2,
            gold_l2[next], 1e-6);
      }
      if (l2 > kTol) {
        bad = 1;
      }
      ++next;
    }
  }
  if (bad || gold_fail != 0) {
    std::fprintf(stderr, "FAIL: MMS AC L2 above tolerance\n");
    return 1;
  }
  std::printf("PASS: MMS Allen-Cahn regression\n");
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
