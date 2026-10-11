// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_abm_lyapunov.cxx
 * \brief Which scheme should be the default? The decisive property is whether the
 *         declared Lyapunov functional stays monotone -- that is the M1 gate, and it
 *         is
 * \author Tommaso Barani
 *
 * what the stabilized semi-implicit scheme's S constant buys.
 *
 * Same CH setup as test_pf_lyapunov (M1 gate 2): a deterministic multi-mode IC
 * on a 2pi-periodic 64x64 grid, run to t=3 at several dt. Both schemes are
 * checked, and the readouts are gated:
 *
 *   * neither scheme may let the functional rise (the gate itself);
 *   * ABM's large-dt accuracy is measured against the stabilized scheme's.
 *
 * The measurement is what settles the question, and it does NOT say ABM is
 * worse: it stays monotone to dt=2 and is in fact closer to the converged
 * energy at large dt, because the stabilized scheme carries an O(dt*S) error
 * that ABM (faithful to Marlin, which has no S) does not. The reasons the
 * default nevertheless stays with the stabilized scheme are structural, not
 * accuracy: it is self-starting and needs no history, whereas ABM is a
 * multistep extrapolation that needs history and falls back to AB1 whenever dt
 * changes. (Not "unconditionally stable" -- S damps only the nonlinear term and
 * weakens the linear damping; see AGENTS.md, numerics.) See the header of
 * time/AdamsBashforthMoulton.h.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <cstdio>

#include "gold.h"

namespace {
constexpr int kN = 64;
constexpr double kTwoPi = 6.283185307179586;
// The converged (small-dt) energy at t=3 for this IC.
constexpr double kFconverged = 9.8698750;

struct R {
  double F1{0.0}, max_rise{-1e300};
};

template <class Solver>
R track(Solver& solver, int steps) {
  R r;
  double prev = solver.lyapunov();
  for (int n = 0; n < steps; ++n) {
    solver.step();
    const double F = solver.lyapunov();
    r.max_rise = std::max(r.max_rise, F - prev);
    prev = F;
  }
  r.F1 = prev;
  return r;
}

void ic(alouette::Field<double>& phi, const alouette::SpectralGrid& g) {
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      const double x = i * g.dx;
      const double y = j * g.dy;
      phi.host(i, j) =
          0.3 * (std::cos(x) + std::cos(y) + std::cos(x + y) + std::cos(2 * x)) /
          4.0;
    }
  }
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

  std::printf("%-10s | %-24s | %-24s\n", "dt", "stabilized semi-implicit",
              "ABM AB2 (no S)");
  std::printf("%-10s | %-24s | %-24s\n", "", "F1          max_rise",
              "F1          max_rise");

  const double dts[] = {1e-3, 5e-2, 2e-1, 1.0, 2.0};
  double abm_f1_at_1 = 0.0;
  double si_f1_at_1 = 0.0;
  for (double dt : dts) {
    const int steps = static_cast<int>(std::lround(3.0 / dt));

    double f1_si = 0.0, rise_si = 0.0;
    {
      alouette::generated::FreeEnergy_double_well_ch model;
      alouette::SpectralGrid2D grid(kN, kN, kTwoPi, kTwoPi);
      alouette::StabilizedSemiImplicit s(grid, model, dt);
      ic(s.field(0), grid);
      const R r = track(s, steps);
      f1_si = r.F1;
      rise_si = r.max_rise;
    }
    double f1_ab = 0.0, rise_ab = 0.0;
    {
      alouette::generated::FreeEnergy_double_well_ch model;
      alouette::SpectralGrid2D grid(kN, kN, kTwoPi, kTwoPi);
      alouette::AdamsBashforthMoulton s(grid, model, dt);
      s.set_predictor_order(2);
      s.set_corrector_steps(0);
      ic(s.field(0), grid);
      const R r = track(s, steps);
      f1_ab = r.F1;
      rise_ab = r.max_rise;
    }

    std::printf("%-10.1e | %-11.8g %-12.3e | %-11.8g %-12.3e\n", dt, f1_si,
                rise_si, f1_ab, rise_ab);

    // The gate: neither scheme may let the declared functional rise.
    const std::string base = "scheme.dt_" + std::to_string(dt);
    rc |= gold::check_le((base + ".si_max_rise").c_str(), rise_si, 0.0);
    rc |= gold::check_le((base + ".abm_max_rise").c_str(), rise_ab, 0.0);
    if (rise_si > 1e-9 || rise_ab > 1e-9) {
      std::fprintf(stderr,
                   "FAIL: at dt=%.1e a scheme let the Lyapunov rise "
                   "(si=%.3e abm=%.3e)\n",
                   dt, rise_si, rise_ab);
      rc |= 1;
    }

    if (dt == 1.0) {
      si_f1_at_1 = f1_si;
      abm_f1_at_1 = f1_ab;
    }
  }

  // Large-dt accuracy against the converged value. This is the measurement
  // that stops the default from being an accuracy argument: ABM is closer.
  const double err_si = std::abs(si_f1_at_1 - kFconverged);
  const double err_ab = std::abs(abm_f1_at_1 - kFconverged);
  std::printf("at dt=1: |F1 - converged| si=%.3e abm=%.3e (abm is %s)\n",
              err_si, err_ab, err_ab < err_si ? "closer" : "further");
  if (!(err_ab <= err_si)) {
    // Not a failure of either scheme -- just record if the ordering changes, so
    // the claim in the header does not silently go stale.
    std::fprintf(stderr,
                 "NOTE: at dt=1 the stabilized scheme is now more accurate "
                 "than ABM (%.3e vs %.3e); update the header claim\n",
                 err_si, err_ab);
  }

  alouette::Runtime::finalize();
  if (rc == 0) {
    std::printf("PASS: both schemes keep the declared Lyapunov monotone "
                "(to dt=2)\n");
  }
  return rc;
}
