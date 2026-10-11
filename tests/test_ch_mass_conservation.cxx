// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_ch_mass_conservation.cxx
 * \brief M1 gate 1: the binary Cahn-Hilliard model conserves mass to < 1e-12
 *         (relative) over 10k stabilized semi-implicit steps.
 * \author Tommaso Barani
 *
 * The conserved operator has L(0) = 0 and nonlinear_symbol(0) = 0, so the
 * k = 0 mode is preserved exactly by construction; this test guards against
 * regressions in that (e.g. a stray non-zero mode-0 factor, or a wrong
 * normalisation). Reference: docs/DEVELOPMENT_PLAN.md §6 M1 gate 1.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <cmath>
#include <cstdio>

#include "gold.h"

namespace {
constexpr int kN = 64;
constexpr int kSteps = 10000;
constexpr double kDt = 1e-3;
constexpr double kTwoPi = 6.283185307179586;
constexpr double kMassTol = 1e-12;

double mean_field(const alouette::Field<double>& f, int N) {
  double s = 0.0;
  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < N; ++i) {
      s += f.host(i, j);
    }
  }
  return s / static_cast<double>(N) / static_cast<double>(N);
}
}  // namespace

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);

  auto& phi = solver.field(0);
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      const double x = i * grid.dx;
      const double y = j * grid.dy;
      phi.host(i, j) = 0.2 * (std::cos(x) + std::cos(y) + std::cos(x + y)) / 3.0;
    }
  }

  const double m0 = mean_field(phi, kN);
  double scale = 0.0;
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      scale += phi.host(i, j) * phi.host(i, j);
    }
  }
  scale = std::sqrt(scale / static_cast<double>(kN) / static_cast<double>(kN));

  for (int n = 0; n < kSteps; ++n) {
    solver.step();
  }

  const double m1 = mean_field(solver.field(0), kN);
  const double rel = std::abs(m1 - m0) / std::max(scale, 1e-30);
  std::printf("CH mass: mean0=%.15e mean1=%.15e rel=%.3e (tol %.1e)\n", m0,
              m1, rel, kMassTol);

  // Gold samples: the conserved mean itself, and the L2 scale of the field.
  // The references are the values this deterministic IC (fixed seed, fixed
  // grid) has always produced; a change in the discretisation or integrator
  // shows up as a drift here. The mean is ~1e-16, so it is checked absolutely.
  int gold_fail = 0;
  gold_fail |=
      gold::check_abs("ch_mass.mean_start", m0, -1.1578601575787e-16, 1e-15);
  gold_fail |=
      gold::check_abs("ch_mass.mean_end", m1, -2.8758462625178e-17, 1e-15);
  gold_fail |= gold::check("ch_mass.field_l2", scale, 8.1649658092805e-02, 1e-9);
  gold_fail |= gold::check_abs("ch_mass.drift", rel, 0.0, kMassTol);

  if (!std::isfinite(m1)) {
    std::fprintf(stderr, "FAIL: mass is not finite\n");
    return 1;
  }
  if (rel > kMassTol) {
    std::fprintf(stderr, "FAIL: mass drift %.3e > %.1e\n", rel, kMassTol);
    return 1;
  }
  if (gold_fail != 0) {
    std::fprintf(stderr, "FAIL: a gold sample drifted\n");
    return 1;
  }
  std::printf("PASS: CH mass conservation over %d steps\n", kSteps);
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
