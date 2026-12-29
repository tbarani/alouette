// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_pf_lyapunov.cxx
 * \brief M1 check 2: the declared Lyapunov functional F = int [f + sum (k/2)|grad|^2]
 *         is monotonically non-increasing, every step, for both the conserved
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"
#include "free_energy_grain_growth.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

#include "gold.h"

namespace {
constexpr int kN = 64;
constexpr double kTwoPi = 6.283185307179586;
constexpr double kRiseTol = 1e-9;  // relative to |F|, per step

struct RunResult {
  double F0{0.0};
  double Fmin_rise{0.0};  // most negative per-step change
  double Fmax_rise{0.0};  // most positive per-step change (should be <= tol)
  double F1{0.0};
};

RunResult runAndTrack(alouette::StabilizedSemiImplicit& solver, int steps) {
  RunResult r;
  r.F0 = solver.lyapunov();
  double prev = r.F0;
  for (int n = 0; n < steps; ++n) {
    solver.step();
    const double F = solver.lyapunov();
    const double d = F - prev;
    r.Fmax_rise = std::max(r.Fmax_rise, d);
    r.Fmin_rise = std::min(r.Fmin_rise, d);
    prev = F;
  }
  r.F1 = prev;
  return r;
}
}  // namespace

/**
 * \brief The Cahn-Hilliard case: the declared Lyapunov functional must decrease.
 * \return 0 on success, non-zero if any check failed.
 */
static int chCase() {
  alouette::generated::FreeEnergy_double_well_ch model;
  if constexpr (std::numeric_limits<long double>::digits >
                std::numeric_limits<double>::digits) {
    // Uniform phi has zero gradient. On a unit square the energy is
    // (0.1² - 1)² / 4; repeated double addition loses about 1.5e-13.
    constexpr int edge = 256;
    alouette::SpectralGrid2D unit(edge, edge, 1.0, 1.0);
    alouette::StabilizedSemiImplicit uniform(unit, model, 1e-3);
    auto& field = uniform.field(0);
    for (int j = 0; j < edge; ++j)
      for (int i = 0; i < edge; ++i) field.host(i, j) = 0.1;
    if (gold::checkAbs("ch_lyap.uniform", uniform.lyapunov(), 0.245025, 1e-14))
      return 1;
  }
  alouette::SpectralGrid2D grid(kN, kN, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, model, 1e-3);
  auto& phi = solver.field(0);
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      const double x = i * grid.dx;
      const double y = j * grid.dy;
      phi.host(i, j) =
          0.3 * (std::cos(x) + std::cos(y) + std::cos(x + y) + std::cos(2 * x)) /
          4.0;
    }
  }
  const RunResult r = runAndTrack(solver, 3000);
  const double tol = kRiseTol * (std::abs(r.F0) + 1.0);
  std::printf("CH lyapunov: F0=%.12g F1=%.12g max_rise=%.3e (tol %.1e)\n",
              r.F0, r.F1, r.Fmax_rise, tol);
  // Gold samples: the endpoints of the decay curve. The reference is the
  // value this deterministic IC has always produced; a change in the
  // discretisation or integrator shows up here even if the monotonicity
  // assertion still passes.
  int gold_fail = 0;
  gold_fail |= gold::check("ch_lyap.F_start", r.F0, 1.0095886286200e+01, 1e-9);
  gold_fail |= gold::check("ch_lyap.F_end", r.F1, 9.8702047010100e+00, 1e-8);
  gold_fail |= gold::checkAbs("ch_lyap.max_rise", r.Fmax_rise, 0.0, tol);

  if (r.Fmax_rise > tol) {
    std::fprintf(stderr, "FAIL: CH Lyapunov increased by %.3e\n", r.Fmax_rise);
    return 1;
  }
  if (gold_fail != 0) {
    std::fprintf(stderr, "FAIL: a gold sample drifted\n");
    return 1;
  }
  return 0;
}

/**
 * \brief The Allen-Cahn case: the declared Lyapunov functional must decrease.
 * \return 0 on success, non-zero if any check failed.
 */
static int acCase() {
  alouette::generated::FreeEnergy_grain_growth model;
  alouette::SpectralGrid2D grid(kN, kN, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, model, 1e-2);
  const double cx = 0.5 * grid.Lx;
  const double cy = 0.5 * grid.Ly;
  const double R0 = 0.25 * grid.Lx;
  const double w = std::sqrt(8.0 / 3.0);
  auto& p0 = solver.field(0);
  auto& p1 = solver.field(1);
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      const double x = i * grid.dx - cx;
      const double y = j * grid.dy - cy;
      const double r = std::sqrt(x * x + y * y);
      const double inside = 0.5 * (1.0 - std::tanh((r - R0) / w));
      p0.host(i, j) = inside;
      p1.host(i, j) = 1.0 - inside;
    }
  }
  const RunResult r = runAndTrack(solver, 2000);
  const double tol = kRiseTol * (std::abs(r.F0) + 1.0);
  std::printf("AC lyapunov: F0=%.12g F1=%.12g max_rise=%.3e (tol %.1e)\n",
              r.F0, r.F1, r.Fmax_rise, tol);
  int gold_fail = 0;
  gold_fail |= gold::check("ac_lyap.F_start", r.F0, 3.3453887060400e+01, 1e-9);
  gold_fail |= gold::check("ac_lyap.F_end", r.F1, 2.9608813203300e+01, 1e-8);
  gold_fail |= gold::checkAbs("ac_lyap.max_rise", r.Fmax_rise, 0.0, tol);

  if (r.Fmax_rise > tol) {
    std::fprintf(stderr, "FAIL: AC Lyapunov increased by %.3e\n", r.Fmax_rise);
    return 1;
  }
  if (gold_fail != 0) {
    std::fprintf(stderr, "FAIL: a gold sample drifted\n");
    return 1;
  }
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
  int rc = 0;
  rc |= chCase();
  rc |= acCase();
  alouette::Runtime::finalize();
  if (rc == 0) {
    std::printf("PASS: Lyapunov monotone (CH + multi-OP AC)\n");
  }
  return rc;
}
