// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_ch_linear_mode.cxx
 * \brief Linear-mode Cahn-Hilliard verification (M1 code verification).
 * \author Tommaso Barani
 *
 * Binary Cahn-Hilliard with a single Fourier-mode initial condition, compared
 * at sample times against the exact linear solution
 *
 *   phi(x,t) = A0 exp(sigma t) cos(k x),  sigma = -M k^2 (f'' + kappa k^2),
 *
 * which is exact for this initial condition in the small-amplitude limit. The
 * domain is chosen so the mode sits on the spinodal peak
 * (k = 1/sqrt(2 kappa), sigma = M/(4 kappa)).
 *
 * IMPORTANT (naming): this test is NOT the PFHub BM1 dataset and its numbers
 * are NOT the published PFHub reference values. It is a closed-form *linear*
 * solution check. The real PFHub benchmark 1(a) regression (published
 * initial condition, free_energy_1a.csv reference, seam discussion) lives in
 * tests/test_pfhub_bm1a.cxx. This file was previously misnamed
 * test_regression_pfhub_bm1.cxx; the numerics are unchanged.
 *
 * Reference: docs/DEVELOPMENT_PLAN.md §6 M1 gate 6, §9.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <cmath>
#include <cstdio>
#include <string>

#include "gold.h"
#include <vector>

namespace {
constexpr int kN = 64;
constexpr double kSqrt2 = 1.4142135623730951;
constexpr double kTwoPi = 6.283185307179586;
constexpr double kL = kTwoPi * kSqrt2;  // so mode 1 has k = 1/sqrt(2)
constexpr double kKappa = 1.0;
constexpr double kM = 1.0;
constexpr double kA0 = 1e-3;
constexpr double kDt = 1e-4;
constexpr double kTol = 1e-6;

double analytic(double x, double t, double sigma) {
  return kA0 * std::exp(sigma * t) * std::cos(x / kSqrt2);
}
}  // namespace

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  const double k2 = 0.5;  // (1/sqrt2)^2
  const double sigma = -kM * k2 * (-1.0 + kKappa * k2);  // f''(0) = -1

  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);
  auto& phi = solver.field(0);
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      phi.host(i, j) = analytic(i * grid.dx, 0.0, sigma);
    }
  }

  const std::vector<double> sample_times = {0.2, 0.4, 0.6};
  std::size_t next = 0;
  const int total = static_cast<int>(std::lround(sample_times.back() / kDt));
  int bad = 0;
  int gold_fail = 0;
  // Stored L2 error of the numerical solution against the CLOSED-FORM
  // solution at each sample time. These are regression anchors: the reference
  // is analytic, so the error should stay at the scheme's truncation level.
  const double gold_l2[] = {1.63124229808e-08, 3.43035317404e-08,
                             5.41037573842e-08};
  for (int n = 1; n <= total; ++n) {
    solver.step();
    if (next < sample_times.size() &&
        std::abs(solver.time() - sample_times[next]) < 0.5 * kDt) {
      double s = 0.0;
      for (int j = 0; j < kN; ++j) {
        for (int i = 0; i < kN; ++i) {
          const double d =
              phi.host(i, j) -
              analytic(i * grid.dx, solver.time(), sigma);
          s += d * d;
        }
      }
      const double l2 = std::sqrt(s / static_cast<double>(kN) / kN);
      std::printf("  t=%.2f  L2=%.6e (tol %.1e)\n", solver.time(), l2, kTol);
      if (next < 3) {
        gold_fail |= gold::check(
            (std::string("ch_linear.L2_t") + std::to_string(next)).c_str(), l2,
            gold_l2[next], 1e-6);
      }
      if (l2 > kTol) {
        bad = 1;
      }
      ++next;
    }
  }
  if (bad || gold_fail != 0) {
    std::fprintf(stderr, "FAIL: linear-mode CH L2 above tolerance\n");
    return 1;
  }
  std::printf("PASS: linear-mode CH regression (closed-form solution)\n");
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
