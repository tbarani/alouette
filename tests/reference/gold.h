// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file gold.h
 * \brief gold.h: sampled reference ("gold") values for the physically significant
 *         tests.
 * \author Tommaso Barani
 *
 * The checks in tests/ already fail loudly when something is wrong, but a bare
 * PASS/FAIL does not tell you WHAT the solver computed, so a slow drift or a
 * sign error can hide behind a loose tolerance. Each physically significant
 * test therefore samples one or more quantities at a defined point and checks
 * them against a stored reference, printing both:
 *
 *   GOLD ch_mass.mean_end        computed=0.0001234...  reference=0.0001234...  rel=1.2e-16 ok
 *
 * Rules of thumb for using this:
 *   * the reference must be a value you can DEFEND: an analytic result, an
 *     independently recomputed number, or a published benchmark value. Not
 *     merely "whatever the code printed last time". Where it is the latter,
 *     say so and tie the tolerance to the discretisation error that justifies
 *     it.
 *   * prefer `check` (relative) for quantities with a natural scale, and
 *     `check_abs` for ones near zero or whose scale lives elsewhere.
 *   * a gold sample is not a substitute for the test's own assertion; it is an
 *     additional, visible readout.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace gold {

/**
 * \brief Check `computed` against `reference` with a RELATIVE tolerance.
 * \param name Label printed in the GOLD line.
 * \param computed The value the code produced.
 * \param reference The value it must reproduce.
 * \param rel_tol Relative tolerance; the reference is floored at 1e-300 so a
 *        zero reference does not divide by zero (use check_abs for those).
 * \return 0 if the check passed, 1 otherwise, so callers can sum failures.
 */
inline int check(const char* name, double computed, double reference,
                 double rel_tol) {
  const double scale = std::max(std::abs(reference), 1e-300);
  const double rel = std::abs(computed - reference) / scale;
  const bool ok = rel <= rel_tol;
  std::printf(
      "  GOLD %-32s computed=%-19.12g reference=%-19.12g rel=%-9.2e %s\n",
      name, computed, reference, rel, ok ? "ok" : "MISMATCH");
  return ok ? 0 : 1;
}

/**
 * \brief Check with an ABSOLUTE tolerance.
 *
 * For quantities whose reference is ~0, or whose scale is set by another
 * quantity.
 *
 * \param name Label printed in the GOLD line.
 * \param computed The value the code produced.
 * \param reference The value it must reproduce.
 * \param abs_tol Absolute tolerance.
 * \return 0 if the check passed, 1 otherwise.
 */
inline int check_abs(const char* name, double computed, double reference,
                     double abs_tol) {
  const double err = std::abs(computed - reference);
  const bool ok = err <= abs_tol;
  std::printf(
      "  GOLD %-32s computed=%-19.12g reference=%-19.12g err=%-9.2e %s\n",
      name, computed, reference, err, ok ? "ok" : "MISMATCH");
  return ok ? 0 : 1;
}

/**
 * \brief Print a value that is worth recording but has no defensible reference.
 *
 * Never fails; it exists so the number is visible in the ctest log rather than
 * only in a report. Use it for a benchmark quantity whose reference is not
 * trustworthy enough to check against.
 *
 * \param name Label printed in the GOLD line.
 * \param value The value to record.
 */
inline void record(const char* name, double value) {
  std::printf("  GOLD %-32s computed=%-19.12g (recorded, not checked)\n", name,
              value);
}

/**
 * \brief One-sided check: `computed` must not exceed `limit`.
 *
 * The right shape for a PROPERTY rather than a value -- e.g. "the Lyapunov
 * functional must not rise", where any non-positive number is acceptable and
 * there is no single reference to compare against.
 *
 * \param name Label printed in the GOLD line.
 * \param computed The value the code produced.
 * \param limit The value it must not exceed.
 * \return 0 if the check passed, 1 otherwise.
 */
inline int check_le(const char* name, double computed, double limit) {
  const bool ok = computed <= limit;
  std::printf("  GOLD %-32s computed=%-19.12g must_be<=%-11.6g %s\n", name,
              computed, limit, ok ? "ok" : "MISMATCH");
  return ok ? 0 : 1;
}

}  // namespace gold
