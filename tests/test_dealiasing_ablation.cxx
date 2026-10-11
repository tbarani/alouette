// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_dealiasing_ablation.cxx
 * \brief Dealiasing ablation (M1 gate 2/§5): prove the 2/3 rule is actually wired in.
 * \author Tommaso Barani
 *
 * The same Cahn-Hilliard setup is run twice: once with dealiasing on (the
 * default) and once with set_dealiasing(false). A cubic nonlinearity aliases
 * high modes back onto the resolved band, so a broad-spectrum initial
 * condition makes the two runs diverge measurably. We assert:
 *
 *   * the two final fields differ by more than kDiffTol (relative L2), and
 *   * the dealiased run keeps the Lyapunov functional monotone (bounded),
 *
 * while reporting the undealiased run's energy behaviour for comparison.
 *
 * A smooth single-mode IC would NOT show aliasing at this resolution (the
 * nonlinearity generates modes 3k, still below Nyquist); the deterministic
 * broad-spectrum IC below is chosen so the effect is real. Resolution N=64
 * with modes up to Nyquist: 3*Nyquist aliases back into the band.
 *
 * Reference: docs/DEVELOPMENT_PLAN.md §5 (2/3-rule dealiasing).
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
constexpr int kN = 64;
constexpr double kTwoPi = 6.283185307179586;
// Runtime-tunable so the ablation can be probed without a rebuild; the
// committed defaults give a clearly measurable aliasing effect.
//
// Why a large amplitude is needed: the Cahn-Hilliard linear operator is -Mk^4,
// so high modes (which carry the aliasing error) decay almost instantly. A
// modest broad-spectrum IC shows only ~1e-4 relative difference; amplitude 1.0
// and a short, stiff run push it to ~6e-3 (see printed value).
double g_dt = 1e-2;
int g_steps = 100;
double g_amp = 1.0;
// Relative L2 difference between the two runs must exceed this to prove the
// dealiasing branch is live (measured effect is ~6x larger; see printed value).
constexpr double kDiffTol = 1e-3;
constexpr double kRiseTolRel = 1e-9;

struct RunResult {
  std::vector<double> field;
  double F0{0.0};
  double F1{0.0};
  double max_rise{0.0};
  bool finite{true};
};

RunResult run(bool dealias) {
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, model, g_dt);
  solver.set_dealiasing(dealias);
  auto& phi = solver.field(0);

  std::mt19937_64 rng(0xA110E7ULL);
  std::uniform_real_distribution<double> dist(-g_amp, g_amp);
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      phi.host(i, j) = dist(rng);
    }
  }

  RunResult r;
  r.F0 = solver.lyapunov();
  double prev = r.F0;
  for (int n = 0; n < g_steps; ++n) {
    solver.step();
    const double F = solver.lyapunov();
    if (!std::isfinite(F)) {
      r.finite = false;
      r.max_rise = 1e300;
      break;
    }
    r.max_rise = std::max(r.max_rise, F - prev);
    prev = F;
  }
  r.F1 = prev;
  r.field.resize(static_cast<std::size_t>(kN) * kN);
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      r.field[static_cast<std::size_t>(i) + j * kN] = phi.host(i, j);
    }
  }
  return r;
}
}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  if (argc > 1) {
    g_dt = std::atof(argv[1]);
  }
  if (argc > 2) {
    g_steps = std::atoi(argv[2]);
  }
  if (argc > 3) {
    g_amp = std::atof(argv[3]);
  }
  alouette::Runtime::init(argc, argv);
  int rc = 0;

  const RunResult on = run(true);
  const RunResult off = run(false);

  double s = 0.0, scale = 0.0;
  for (std::size_t k = 0; k < on.field.size(); ++k) {
    const double d = on.field[k] - off.field[k];
    s += d * d;
    scale += on.field[k] * on.field[k];
  }
  const double rel_l2 = std::sqrt(s / std::max(scale, 1e-30));

  const double tol_on = kRiseTolRel * (std::abs(on.F0) + 1.0);

  std::printf("dealiasing ON : F0=%.6g F1=%.6g max_rise=%.3e finite=%d\n",
              on.F0, on.F1, on.max_rise, on.finite ? 1 : 0);
  std::printf("dealiasing OFF: F0=%.6g F1=%.6g max_rise=%.3e finite=%d\n",
              off.F0, off.F1, off.max_rise, off.finite ? 1 : 0);
  std::printf("rel L2 difference (on vs off) = %.3e (tol %.1e)\n", rel_l2,
              kDiffTol);

  if (!(rel_l2 > kDiffTol)) {
    std::fprintf(stderr,
                 "FAIL: dealiasing on/off differ by only %.3e -- the 2/3 rule "
                 "does not appear to be active\n",
                 rel_l2);
    rc = 1;
  }
  if (!on.finite || on.max_rise > tol_on) {
    std::fprintf(stderr, "FAIL: dealiased run not monotone (rise %.3e)\n",
                 on.max_rise);
    rc = 1;
  }

  alouette::Runtime::finalize();
  if (rc == 0) {
    std::printf("PASS: dealiasing ablation (2/3 rule active)\n");
  }
  return rc;
}
