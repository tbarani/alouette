// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_advance_contract.cxx
 * \brief A06 (the 2026-11-09 audit): `StabilizedSemiImplicit::advance`
 *        refuses an invalid stage step and leaves the state and the clock
 *        BIT-IDENTICAL.
 * \author Tommaso Barani
 *
 * WHY THIS CHECK EXISTS. `advance(h, t)` is public (and bound in Python) but
 * used to validate neither argument, although the constructor and set_dt
 * refuse `!(dt > 0) || !isfinite(dt)` for exactly this reason (NaN
 * comparisons are false). `h` scales every update and `t` feeds the
 * manufactured source, so `advance(NaN, 0)` returned normally and left every
 * field non-finite. The fix validates both at the top, before the first
 * transform: a refused call touches nothing.
 *
 * The clock stays at its value through a VALID `advance` too, which pins the
 * documented semantics: `advance` is the low-level stage primitive, `step()`
 * is the clock-advancing entry point.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_spinodal_ch.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

/// Cells along x (h = 1, L = 2 pi: the M1 fixture convention).
constexpr int kN = 16;
/// 2 pi; strict -std=c++20 has no M_PI.
constexpr double kTwoPi = 6.283185307179586476925286766559;
/// The solver's time step (the clock bookkeeping the test pins).
constexpr double kDt = 0.01;

/// \brief One invalid-argument case.
struct BadCall {
  const char* label;  ///< Printed label naming the invalid value.
  double h;           ///< The step handed to advance().
  double t;           ///< The time handed to advance().
};

/**
 * \brief One boolean check: print on failure, count it in the caller.
 * \param ok   The condition.
 * \param what Human-readable description.
 * \return 0 when `ok`, 1 otherwise.
 */
int check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    return 1;
  }
  return 0;
}

/**
 * \brief Run every invalid `advance` case and assert refusal plus no change.
 *
 * \param solver The solver (its state is compared against the saved bytes).
 * \param before The field's bytes before the first call.
 * \return The number of failed checks.
 */
int check_bad_calls(alouette::StabilizedSemiImplicit& solver,
                    const std::vector<double>& before) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  const BadCall cases[] = {
      {"advance(NaN, 0)", nan, 0.0},
      {"advance(0, 0)", 0.0, 0.0},
      {"advance(-0.01, 0)", -0.01, 0.0},
      {"advance(0.01, NaN)", kDt, nan},
      // `!(h > 0)` alone accepts +inf and `!isfinite(t)` is not implied by a
      // NaN test, so pin the whole predicate, not only the four mandated
      // values.
      {"advance(+inf, 0)", inf, 0.0},
      {"advance(0.01, +inf)", kDt, inf},
  };
  const double time_before = solver.time();
  const alouette::Field<double>& phi = solver.field(0);
  int failures = 0;
  for (const BadCall& bad : cases) {
    bool threw = false;
    bool invalid = false;
    try {
      solver.advance(bad.h, bad.t);
    } catch (const std::invalid_argument&) {
      threw = true;
      invalid = true;
    } catch (const std::exception&) {
      threw = true;
    }
    failures += check(threw && invalid,
                      std::string(bad.label) +
                          " must throw std::invalid_argument");
    const bool same_bytes =
        std::memcmp(before.data(), phi.host_data(),
                    before.size() * sizeof(double)) == 0;
    failures += check(
        same_bytes,
        std::string(bad.label) + " must leave the field bit-identical");
    failures += check(solver.time() == time_before,
                      std::string(bad.label) + " must leave the clock alone");
    std::printf("  %-22s threw=%s state_identical=%s clock=%.17g\n",
                bad.label, threw ? "yes" : "no", same_bytes ? "yes" : "no",
                solver.time());
  }
  return failures;
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to `Runtime::init`.
 * \param argv The argument vector.
 * \return 0 when every check passes, 1 otherwise.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int failures = 0;
  {
    // Every Field lives in this block: the Kokkos views must be destroyed
    // BEFORE finalize().
    alouette::generated::FreeEnergy_spinodal_ch model;
    const alouette::SpectralGrid grid(kN, kN, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit solver(grid, model, kDt);
    alouette::Field<double>& phi = solver.field(0);
    for (int j = 0; j < phi.extent(1); ++j) {
      for (int i = 0; i < phi.extent(0); ++i) {
        const double x = static_cast<double>(i) * grid.dx;
        const double y = static_cast<double>(j) * grid.dy;
        phi.host(i, j) = 0.5 + 0.1 * std::cos(x) * std::cos(y);
      }
    }

    const std::vector<double> before(
        phi.host_data(), phi.host_data() + phi.size());
    failures += check_bad_calls(solver, before);

    // The positive control: a VALID advance integrates and does NOT move the
    // clock (the documented stage-primitive semantics).
    const double time_before = solver.time();
    bool threw = false;
    try {
      solver.advance(kDt, time_before);
    } catch (const std::exception&) {
      threw = true;
    }
    failures += check(!threw, "a valid advance(0.01, 0) must not throw");
    failures += check(solver.time() == time_before,
                      "a valid advance must not move the clock");
    const bool changed =
        std::memcmp(before.data(), phi.host_data(),
                    before.size() * sizeof(double)) != 0;
    failures += check(changed, "a valid advance must change the state");
    std::printf("  positive control: advance(%.17g, %.17g) clock=%.17g "
                "state_changed=%s\n",
                kDt, time_before, solver.time(), changed ? "yes" : "no");
  }

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: advance.contract: %d check(s) failed\n",
                 failures);
  } else {
    std::printf("PASS: advance.contract (invalid stage steps are refused "
                "without touching the state)\n");
  }
  alouette::Runtime::finalize();
  return failures == 0 ? 0 : 1;
}
