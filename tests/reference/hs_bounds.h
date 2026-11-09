// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file hs_bounds.h
 * \brief The Hashin-Shtrikman bounds of a two-phase isotropic composite,
 *        2D (generalized plane strain) and 3D, plus the slope-tie self-check
 *        that pins them against the dilute-inclusion reference.
 * \author Tommaso Barani
 *
 * PROVENANCE. The 3D forms are the standard elastic Hashin-Shtrikman bounds
 * (Hashin & Shtrikman 1963; Willis 1977; transcribed in Hashin 1983 eqs.
 * (3.2.6)/(3.2.9) and in docs/DESIGN_M5_ELASTICITY.md section 3(f)); the 2D
 * forms are the same variational structure for the plane-strain material
 * pair `(kappa_2D, mu)` with `kappa_2D = lambda + mu` (the plane-strain bulk
 * identity; Mityushev et al. 2018, eqs. (2.20)/(3.19); Tang & Ye 2022, eq.
 * (3.7)). Pinned by the project oracle on 2026-10-17 and cross-verified by
 * the slope tie below. The numeric anchors -- the (0.6, 0.6) -> (6, 6) with
 * f2 = 0.02 fixture, nu = 0.25 -- are checked in `check_hs_reference_math()`.
 *
 * THE ROLE SWAP. The LOWER bound is referenced on phase 1 (the matrix), the
 * UPPER bound is the same expression with the roles of the phases exchanged;
 * `f2` is the fraction of phase 2 (the inclusion), ALWAYS the measured one at
 * the call site. `kappa1..mu2` are the phases' (bulk, shear) pair in the
 * grid's DIMENSIONALITY: `kappa_2D = lambda + mu` for the 2D forms, the 3D
 * `kappa = lambda + 2 mu/3` for the 3D ones. Running a 2D fixture against the
 * 3D formulae admits values the 2D problem cannot produce (the M4 dimension
 * trap, docs/DESIGN_M5_ELASTICITY.md section 3(f)).
 *
 * THE SLOPE TIES (the load-bearing cross-check). The `f2 -> 0` slope of each
 * LOWER bound is the corresponding dilute-inclusion coefficient:
 * \verbatim
 *   d kappa_HS-/df2 |_0 = (kappa2 - kappa1) A_k
 *   d mu_HS-/df2    |_0 = (mu2 - mu1) A_m       (2D in-plane)
 *   d mu_anti_HS-/df2|_0 = (mu2 - mu1) A_a       (2D anti-plane)
 *   d mu_HS-/df2    |_0 = (mu2 - mu1) A_mu      (3D)
 * \endverbatim
 * and the ALGEBRAIC IDENTITY that forces them: every HS geometric factor
 * equals the Eshelby constrained-strain factor of the reference (phase 1)
 * medium DIVIDED BY the reference property, `B = s/property`:
 * \verbatim
 *   2D: s_kappa = kappa/(kappa + mu)            -> B_k  = 1/(kappa1 + mu1)
 *       s_mu    = (kappa + 2 mu)/(2 (kappa+mu)) -> B_m  = (kappa1+2 mu1)/(2 mu1 (kappa1+mu1))
 *       s_anti  = 1/2                            -> B_a  = 1/(2 mu1)
 *   3D: s_kappa = 3 kappa/(3 kappa + 4 mu)      -> B_k  = 3/(3 kappa1 + 4 mu1)
 *       s_mu    = 6 (kappa + 2 mu)/(5 (3 kappa + 4 mu))
 *                                               -> B_mu = 6 (kappa1+2 mu1)/(5 mu1 (3 kappa1+4 mu1))
 * \endverbatim
 * (the `s` values are `eshelby_dilute.h`'s stored S factors; that identity,
 * not the bounds, is why the two independently-derived formulas agree). Both
 * the identity and the FD slope are checked numerically below.
 *
 * THE ORDERING TRAP -- DO NOT ASSERT "THE DILUTE IS INSIDE THE BOUNDS". The
 * dilute estimate is the TANGENT of the `HS-` bound at `f2 = 0`, and the
 * bound is convex in `f2`, so the dilute line lies strictly BELOW `HS-` for
 * every `0 < f2 < 1` (and above `HS+` on the other side). It leaves the
 * bound interval at the first order in `f2`. Only the SOLVER's measured `C*`
 * must sit inside `[HS-, HS+]`; the dilute reference must not be asserted to.
 * The self-check asserts the true orderings instead: `HS- <= HS+`, and
 * `dilute < HS-` strictly -- and the ordering itself is CONDITIONAL on the
 * phase pair being ordered in BOTH `(kappa, mu)`: the HS variational
 * principle compares ELASTICITY TENSORS, so the bound referenced on phase 1
 * is the lower bound only when phase 1 is the weaker phase in both moduli.
 * For an unordered pair (kappa up, mu down) neither formula is a bound and
 * they CROSS in the interior of `[0, 1]` (measured at `f2 = 0.5` for
 * `{1.2, 0.6, 12.0, 0.3}`: `2.55 > 2.374`); the self-check therefore
 * asserts the ordering with the reference chosen per fixture, never with an
 * unordered fixture (an earlier revision did, and the assert was false).
 *
 * DO NOT PORT THE M4 SCALAR COLLAPSE ASSERT. `m4.hs_bounds_2d` can collapse
 * its scalar bound at `mu -> 0` to the M4 conductivity result `f1/(2 lam_1)`
 * because the scalar problem's polarization is rank one; the ELASTIC bulk
 * bound at `mu -> 0` gives `f1/kappa_1` (its geometric factor is
 * `1/(kappa1 + mu1)`), a factor of two away. The polarization RANKS differ
 * (rank-2 in the scalar Green kernel, rank-4 in elasticity), so an equality
 * between them is not a checkable statement and must not be asserted.
 *
 * Self-asserts: `check_hs_reference_math()` carries the slope ties (FD at
 * `f2 = 1e-9`, rel tol `kHsFdRel`), the s/property identity, the collapses
 * (`f2 -> 0`, `f2 -> 1`, equal phases), the ordering (`HS- <= HS+`,
 * `dilute < HS-`), the anchors, and the dimension/positivity guards. It
 * THROWS on the first violation (the transcription proof must fire in the
 * Release build; `assert()` is stripped there -- AGENTS.md).
 */
#pragma once

#include "eshelby_dilute.h"
#include "m5_fixtures.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace m5ref {

/// The FD step of the slope-tie checks: `f2 = 1e-9`, as pre-registered (the
/// forward-difference truncation is O(1e-9), the cancellation noise relative
/// to the slope is ~1e-7, so the tolerance below absorbs only FD noise).
inline constexpr double kHsFdStep = 1e-9;

/// The relative tolerance of the FD slope ties (spec: 1e-6, for FD noise).
inline constexpr double kHsFdRel = 1e-6;

/// The relative tolerance of the algebraic checks (identity, collapses,
/// anchors): all are exact algebra, so only roundoff is admitted.
inline constexpr double kHsCheckRel = 1e-12;

/// The scale floor of the comparisons (an expected exact zero fails on any
/// nonzero value; the `gold.h` convention).
inline constexpr double kHsFloor = 1e-300;

/**
 * \brief The report of `check_hs_reference_math()`.
 *
 * The function throws on the first violation, so a returned report always
 * describes a clean run; `checks` and `worst_rel` are the evidence a check
 * logs.
 */
struct HsCheckReport {
  /// The number of comparisons run.
  int checks = 0;
  /// The largest relative deviation seen across all comparisons.
  double worst_rel = 0.0;
};

namespace hs_detail {

/**
 * \brief Validate a two-phase modulus set and the fraction.
 *
 * Both phases must be strictly positive definite (`kappa > 0`, `mu > 0`):
 * the bounds divide by the reference phase's properties, and a degenerate
 * phase would make the formula a limit rather than a value (refused, not
 * silently infinities).
 *
 * \param kappa1 Phase 1 bulk modulus.
 * \param mu1    Phase 1 shear modulus.
 * \param kappa2 Phase 2 bulk modulus.
 * \param mu2    Phase 2 shear modulus.
 * \param f2     The phase 2 fraction.
 * \param who    The caller's name, for the message.
 */
inline void check_inputs(double kappa1, double mu1, double kappa2, double mu2,
                         double f2, const char* who) {
  const auto finite_pos = [](double x) {
    return std::isfinite(x) && x > 0.0;
  };
  if (!finite_pos(kappa1) || !finite_pos(mu1) || !finite_pos(kappa2) ||
      !finite_pos(mu2)) {
    throw std::invalid_argument(
        std::string("m5ref::") + who +
        ": requires finite kappa, mu > 0 for BOTH phases (the bounds divide "
        "by the reference phase's properties)");
  }
  if (!std::isfinite(f2) || f2 < 0.0 || f2 > 1.0) {
    throw std::invalid_argument(std::string("m5ref::") + who +
                                ": f2 must be finite and in [0, 1]");
  }
}

}  // namespace hs_detail

/**
 * \brief The 2D lower Hashin-Shtrikman bound on the plane-strain bulk
 *        modulus, referenced on phase 1.
 *
 * \param kappa1 Phase 1 (reference) `lambda + mu`.
 * \param mu1    Phase 1 shear modulus.
 * \param kappa2 Phase 2 `lambda + mu`.
 * \param mu2    Phase 2 shear modulus.
 * \param f2     The measured phase 2 area fraction.
 * \return `kappa1 + f2 / (1/(kappa2-kappa1) + f1/(kappa1+mu1))`.
 * \throws std::invalid_argument On non-positive phases or `f2` outside
 *         `[0, 1]`.
 */
inline double kappa_hs_lower_2d(double kappa1, double mu1, double kappa2,
                                double mu2, double f2) {
  hs_detail::check_inputs(kappa1, mu1, kappa2, mu2, f2, "kappa_hs_lower_2d");
  const double f1 = 1.0 - f2;
  return kappa1 + f2 / (1.0 / (kappa2 - kappa1) + f1 / (kappa1 + mu1));
}

/**
 * \brief The 2D upper Hashin-Shtrikman bound on the plane-strain bulk
 *        modulus (the role swap of the lower form).
 *
 * \param kappa1 Phase 1 `lambda + mu`.
 * \param mu1    Phase 1 shear modulus.
 * \param kappa2 Phase 2 (reference) `lambda + mu`.
 * \param mu2    Phase 2 shear modulus.
 * \param f2     The measured phase 2 area fraction.
 * \return `kappa2 + f1 / (1/(kappa1-kappa2) + f2/(kappa2+mu2))`.
 * \throws std::invalid_argument As `kappa_hs_lower_2d`.
 */
inline double kappa_hs_upper_2d(double kappa1, double mu1, double kappa2,
                                double mu2, double f2) {
  hs_detail::check_inputs(kappa1, mu1, kappa2, mu2, f2, "kappa_hs_upper_2d");
  const double f1 = 1.0 - f2;
  return kappa2 + f1 / (1.0 / (kappa1 - kappa2) + f2 / (kappa2 + mu2));
}

/**
 * \brief The 2D lower Hashin-Shtrikman bound on the IN-PLANE shear modulus,
 *        referenced on phase 1.
 *
 * \param kappa1 Phase 1 `lambda + mu`.
 * \param mu1    Phase 1 shear modulus.
 * \param kappa2 Phase 2 `lambda + mu`.
 * \param mu2    Phase 2 shear modulus.
 * \param f2     The measured phase 2 area fraction.
 * \return `mu1 + f2 / (1/(mu2-mu1) + f1 (kappa1+2 mu1)/(2 mu1 (kappa1+mu1)))`.
 * \throws std::invalid_argument As `kappa_hs_lower_2d`.
 */
inline double mu_hs_lower_2d(double kappa1, double mu1, double kappa2,
                             double mu2, double f2) {
  hs_detail::check_inputs(kappa1, mu1, kappa2, mu2, f2, "mu_hs_lower_2d");
  const double f1 = 1.0 - f2;
  return mu1 + f2 / (1.0 / (mu2 - mu1) +
                     f1 * (kappa1 + 2.0 * mu1) /
                         (2.0 * mu1 * (kappa1 + mu1)));
}

/**
 * \brief The 2D upper Hashin-Shtrikman bound on the IN-PLANE shear modulus
 *        (the role swap).
 *
 * \param kappa1 Phase 1 `lambda + mu`.
 * \param mu1    Phase 1 shear modulus.
 * \param kappa2 Phase 2 (reference) `lambda + mu`.
 * \param mu2    Phase 2 shear modulus.
 * \param f2     The measured phase 2 area fraction.
 * \return `mu2 + f1 / (1/(mu1-mu2) + f2 (kappa2+2 mu2)/(2 mu2 (kappa2+mu2)))`.
 * \throws std::invalid_argument As `kappa_hs_lower_2d`.
 */
inline double mu_hs_upper_2d(double kappa1, double mu1, double kappa2,
                             double mu2, double f2) {
  hs_detail::check_inputs(kappa1, mu1, kappa2, mu2, f2, "mu_hs_upper_2d");
  const double f1 = 1.0 - f2;
  return mu2 + f1 / (1.0 / (mu1 - mu2) +
                     f2 * (kappa2 + 2.0 * mu2) /
                         (2.0 * mu2 * (kappa2 + mu2)));
}

/**
 * \brief The 2D lower Hashin-Shtrikman bound on the ANTI-PLANE shear
 *        modulus, referenced on phase 1.
 *
 * A DIFFERENT form from the in-plane bound: the anti-plane problem is the
 * scalar one, so its geometric factor is `1/(2 mu1)` -- the `s_anti = 1/2`
 * row of the identity table in the file header.
 *
 * \param kappa1 Phase 1 `lambda + mu` (carried for a uniform signature; the
 *               anti-plane bound does not depend on it).
 * \param mu1    Phase 1 shear modulus.
 * \param kappa2 Phase 2 `lambda + mu` (carried; unused).
 * \param mu2    Phase 2 shear modulus.
 * \param f2     The measured phase 2 area fraction.
 * \return `mu1 + f2 / (1/(mu2-mu1) + f1/(2 mu1))`.
 * \throws std::invalid_argument As `kappa_hs_lower_2d`.
 */
inline double mu_anti_hs_lower_2d(double kappa1, double mu1, double kappa2,
                                  double mu2, double f2) {
  hs_detail::check_inputs(kappa1, mu1, kappa2, mu2, f2,
                          "mu_anti_hs_lower_2d");
  const double f1 = 1.0 - f2;
  return mu1 + f2 / (1.0 / (mu2 - mu1) + f1 / (2.0 * mu1));
}

/**
 * \brief The 2D upper Hashin-Shtrikman bound on the ANTI-PLANE shear modulus
 *        (the role swap).
 *
 * \param kappa1 Phase 1 `lambda + mu` (carried; unused).
 * \param mu1    Phase 1 shear modulus.
 * \param kappa2 Phase 2 (reference) `lambda + mu` (carried; unused).
 * \param mu2    Phase 2 shear modulus.
 * \param f2     The measured phase 2 area fraction.
 * \return `mu2 + f1 / (1/(mu1-mu2) + f2/(2 mu2))`.
 * \throws std::invalid_argument As `kappa_hs_lower_2d`.
 */
inline double mu_anti_hs_upper_2d(double kappa1, double mu1, double kappa2,
                                  double mu2, double f2) {
  hs_detail::check_inputs(kappa1, mu1, kappa2, mu2, f2,
                          "mu_anti_hs_upper_2d");
  const double f1 = 1.0 - f2;
  return mu2 + f1 / (1.0 / (mu1 - mu2) + f2 / (2.0 * mu2));
}

/**
 * \brief The 3D lower Hashin-Shtrikman bound on the bulk modulus,
 *        referenced on phase 1.
 *
 * \param kappa1 Phase 1 3D bulk modulus `lambda + 2 mu/3`.
 * \param mu1    Phase 1 shear modulus.
 * \param kappa2 Phase 2 3D bulk modulus.
 * \param mu2    Phase 2 shear modulus.
 * \param f2     The measured phase 2 volume fraction.
 * \return `kappa1 + f2 / (1/(kappa2-kappa1) + 3 f1/(3 kappa1+4 mu1))`.
 * \throws std::invalid_argument On non-positive phases or `f2` outside
 *         `[0, 1]`.
 */
inline double kappa_hs_lower_3d(double kappa1, double mu1, double kappa2,
                                double mu2, double f2) {
  hs_detail::check_inputs(kappa1, mu1, kappa2, mu2, f2, "kappa_hs_lower_3d");
  const double f1 = 1.0 - f2;
  return kappa1 + f2 / (1.0 / (kappa2 - kappa1) +
                        3.0 * f1 / (3.0 * kappa1 + 4.0 * mu1));
}

/**
 * \brief The 3D upper Hashin-Shtrikman bound on the bulk modulus (the role
 *        swap).
 *
 * \param kappa1 Phase 1 3D bulk modulus.
 * \param mu1    Phase 1 shear modulus.
 * \param kappa2 Phase 2 (reference) 3D bulk modulus.
 * \param mu2    Phase 2 shear modulus.
 * \param f2     The measured phase 2 volume fraction.
 * \return `kappa2 + f1 / (1/(kappa1-kappa2) + 3 f2/(3 kappa2+4 mu2))`.
 * \throws std::invalid_argument As `kappa_hs_lower_3d`.
 */
inline double kappa_hs_upper_3d(double kappa1, double mu1, double kappa2,
                                double mu2, double f2) {
  hs_detail::check_inputs(kappa1, mu1, kappa2, mu2, f2, "kappa_hs_upper_3d");
  const double f1 = 1.0 - f2;
  return kappa2 + f1 / (1.0 / (kappa1 - kappa2) +
                        3.0 * f2 / (3.0 * kappa2 + 4.0 * mu2));
}

/**
 * \brief The 3D lower Hashin-Shtrikman bound on the shear modulus,
 *        referenced on phase 1.
 *
 * \param kappa1 Phase 1 3D bulk modulus.
 * \param mu1    Phase 1 shear modulus.
 * \param kappa2 Phase 2 3D bulk modulus.
 * \param mu2    Phase 2 shear modulus.
 * \param f2     The measured phase 2 volume fraction.
 * \return `mu1 + f2 / (1/(mu2-mu1) + 6 f1 (kappa1+2 mu1)/(5 mu1 (3 kappa1+4 mu1)))`.
 * \throws std::invalid_argument As `kappa_hs_lower_3d`.
 */
inline double mu_hs_lower_3d(double kappa1, double mu1, double kappa2,
                             double mu2, double f2) {
  hs_detail::check_inputs(kappa1, mu1, kappa2, mu2, f2, "mu_hs_lower_3d");
  const double f1 = 1.0 - f2;
  return mu1 + f2 / (1.0 / (mu2 - mu1) +
                     6.0 * f1 * (kappa1 + 2.0 * mu1) /
                         (5.0 * mu1 * (3.0 * kappa1 + 4.0 * mu1)));
}

/**
 * \brief The 3D upper Hashin-Shtrikman bound on the shear modulus (the role
 *        swap).
 *
 * \param kappa1 Phase 1 3D bulk modulus.
 * \param mu1    Phase 1 shear modulus.
 * \param kappa2 Phase 2 (reference) 3D bulk modulus.
 * \param mu2    Phase 2 shear modulus.
 * \param f2     The measured phase 2 volume fraction.
 * \return `mu2 + f1 / (1/(mu1-mu2) + 6 f2 (kappa2+2 mu2)/(5 mu2 (3 kappa2+4 mu2)))`.
 * \throws std::invalid_argument As `kappa_hs_lower_3d`.
 */
inline double mu_hs_upper_3d(double kappa1, double mu1, double kappa2,
                             double mu2, double f2) {
  hs_detail::check_inputs(kappa1, mu1, kappa2, mu2, f2, "mu_hs_upper_3d");
  const double f1 = 1.0 - f2;
  return mu2 + f1 / (1.0 / (mu1 - mu2) +
                     6.0 * f2 * (kappa2 + 2.0 * mu2) /
                         (5.0 * mu2 * (3.0 * kappa2 + 4.0 * mu2)));
}

/**
 * \brief The reference checks: slope ties, identity, collapses, ordering and
 *        anchors.
 *
 * Every check against the equivalent `eshelby_dilute.h` quantity uses the
 * (lambda, mu) pairs reconstructed from the (kappa, mu) inputs in the
 * caller's DIMENSIONALITY (`lambda = kappa - mu` in 2D, `kappa - 2 mu/3` in
 * 3D), so the tie is between the two independently transcribed references,
 * never within one of them.
 *
 * \return The number of comparisons and the worst relative deviation seen.
 * \throws std::runtime_error On the first violated check, naming it.
 */
inline HsCheckReport check_hs_reference_math() {
  HsCheckReport rep;
  auto compare = [&rep](double a, double b, double tol,
                        const std::string& what) {
    const double scale =
        std::max(std::max(std::fabs(a), std::fabs(b)), kHsFloor);
    const double rel = std::fabs(a - b) / scale;
    if (rel > rep.worst_rel) {
      rep.worst_rel = rel;
    }
    ++rep.checks;
    if (!(rel <= tol)) {
      throw std::runtime_error(
          "m5ref::check_hs_reference_math: " + what + ": computed " +
          std::to_string(a) + " vs reference " + std::to_string(b) +
          " (rel " + std::to_string(rel) + " > " + std::to_string(tol) + ")");
    }
  };
  auto require = [&rep](bool ok, const std::string& what) {
    ++rep.checks;
    if (!ok) {
      throw std::runtime_error("m5ref::check_hs_reference_math: " + what);
    }
  };

  // ---- (1) the anchors ((0.6, 0.6) -> (6, 6), f2 = 0.02) ------------------
  {
    const double f2 = 0.02;
    compare(kappa_hs_lower_2d(1.2, 0.6, 12.0, 6.0, f2), 1.23139534883721,
            kHsCheckRel, "2D anchor kappa_HS-");
    compare(kappa_hs_upper_2d(1.2, 0.6, 12.0, 6.0, f2), 1.28744939271255,
            kHsCheckRel, "2D anchor kappa_HS+");
    compare(mu_hs_lower_2d(1.2, 0.6, 12.0, 6.0, f2), 0.615697674418605,
            kHsCheckRel, "2D anchor mu_HS-");
    compare(mu_hs_upper_2d(1.2, 0.6, 12.0, 6.0, f2), 0.643724696356275,
            kHsCheckRel, "2D anchor mu_HS+");
    compare(mu_anti_hs_lower_2d(1.2, 0.6, 12.0, 6.0, f2), 0.619963031423290,
            kHsCheckRel, "2D anchor mu_anti_HS-");
    compare(mu_anti_hs_upper_2d(1.2, 0.6, 12.0, 6.0, f2), 0.659939455095862,
            kHsCheckRel, "2D anchor mu_anti_HS+");
    compare(kappa_hs_lower_3d(1.0, 0.6, 10.0, 6.0, f2), 1.03050847457627,
            kHsCheckRel, "3D anchor kappa_HS-");
    compare(kappa_hs_upper_3d(1.0, 0.6, 10.0, 6.0, f2), 1.09090909090909,
            kHsCheckRel, "3D anchor kappa_HS+");
    compare(mu_hs_lower_3d(1.0, 0.6, 10.0, 6.0, f2), 0.620331325301205,
            kHsCheckRel, "3D anchor mu_HS-");
    compare(mu_hs_upper_3d(1.0, 0.6, 10.0, 6.0, f2), 0.661016949152542,
            kHsCheckRel, "3D anchor mu_HS+");
  }

  // ---- (2) the s/property identity, executably ---------------------------
  // A_dilute = 1/(1 + B (M2 - M1)) with B = s/property (the file header's
  // table); each comparison is against eshelby_dilute.h's own coefficient.
  {
    const double kappa1 = 1.2;
    const double mu1 = 0.6;
    const double kappa2 = 12.0;
    const double mu2 = 6.0;
    const double lam1 = kappa1 - mu1;
    const double lam2 = kappa2 - mu2;
    const EshelbyDilute2d d =
        eshelby_dilute_coefficients_2d(lam1, mu1, lam2, mu2, 0.0);
    const double b_k = 1.0 / (kappa1 + mu1);
    const double b_m = (kappa1 + 2.0 * mu1) / (2.0 * mu1 * (kappa1 + mu1));
    const double b_a = 0.5 / mu1;
    compare(d.A_k, 1.0 / (1.0 + b_k * (kappa2 - kappa1)), kHsCheckRel,
            "2D identity A_k = 1/(1 + B_k dkappa)");
    compare(d.A_m, 1.0 / (1.0 + b_m * (mu2 - mu1)), kHsCheckRel,
            "2D identity A_m = 1/(1 + B_m dmu)");
    compare(d.A_a, 1.0 / (1.0 + b_a * (mu2 - mu1)), kHsCheckRel,
            "2D identity A_a = 1/(1 + B_a dmu)");
    const double kappa1_3 = 1.0;
    const double mu1_3 = 0.6;
    const double kappa2_3 = 10.0;
    const double mu2_3 = 6.0;
    const EshelbyDilute3d d3 = eshelby_dilute_coefficients_3d(
        kappa1_3 - 2.0 * mu1_3 / 3.0, mu1_3, kappa2_3 - 2.0 * mu2_3 / 3.0,
        mu2_3, 0.0);
    const double b_k3 = 3.0 / (3.0 * kappa1_3 + 4.0 * mu1_3);
    const double b_m3 = 6.0 * (kappa1_3 + 2.0 * mu1_3) /
                        (5.0 * mu1_3 * (3.0 * kappa1_3 + 4.0 * mu1_3));
    compare(d3.A_k, 1.0 / (1.0 + b_k3 * (kappa2_3 - kappa1_3)), kHsCheckRel,
            "3D identity A_k = 1/(1 + B_k dkappa)");
    compare(d3.A_mu, 1.0 / (1.0 + b_m3 * (mu2_3 - mu1_3)), kHsCheckRel,
            "3D identity A_mu = 1/(1 + B_mu dmu)");
  }

  // ---- (3) the slope ties (FD at f2 = 1e-9, LOWER bounds) -----------------
  {
    const double h = kHsFdStep;
    const double kappa1 = 1.2;
    const double mu1 = 0.6;
    const double kappa2 = 12.0;
    const double mu2 = 6.0;
    const double lam1 = kappa1 - mu1;
    const double lam2 = kappa2 - mu2;
    const EshelbyDilute2d d =
        eshelby_dilute_coefficients_2d(lam1, mu1, lam2, mu2, 0.0);
    const double fd_k =
        (kappa_hs_lower_2d(kappa1, mu1, kappa2, mu2, h) -
         kappa_hs_lower_2d(kappa1, mu1, kappa2, mu2, 0.0)) /
        h;
    compare(fd_k, (kappa2 - kappa1) * d.A_k, kHsFdRel, "2D slope tie kappa");
    const double fd_m =
        (mu_hs_lower_2d(kappa1, mu1, kappa2, mu2, h) -
         mu_hs_lower_2d(kappa1, mu1, kappa2, mu2, 0.0)) /
        h;
    compare(fd_m, (mu2 - mu1) * d.A_m, kHsFdRel, "2D slope tie mu (in-plane)");
    const double fd_a =
        (mu_anti_hs_lower_2d(kappa1, mu1, kappa2, mu2, h) -
         mu_anti_hs_lower_2d(kappa1, mu1, kappa2, mu2, 0.0)) /
        h;
    compare(fd_a, (mu2 - mu1) * d.A_a, kHsFdRel, "2D slope tie mu (anti-plane)");
    const double kappa1_3 = 1.0;
    const double mu1_3 = 0.6;
    const double kappa2_3 = 10.0;
    const double mu2_3 = 6.0;
    const EshelbyDilute3d d3 = eshelby_dilute_coefficients_3d(
        kappa1_3 - 2.0 * mu1_3 / 3.0, mu1_3, kappa2_3 - 2.0 * mu2_3 / 3.0,
        mu2_3, 0.0);
    const double fd_k3 =
        (kappa_hs_lower_3d(kappa1_3, mu1_3, kappa2_3, mu2_3, h) -
         kappa_hs_lower_3d(kappa1_3, mu1_3, kappa2_3, mu2_3, 0.0)) /
        h;
    compare(fd_k3, (kappa2_3 - kappa1_3) * d3.A_k, kHsFdRel,
            "3D slope tie kappa");
    const double fd_m3 =
        (mu_hs_lower_3d(kappa1_3, mu1_3, kappa2_3, mu2_3, h) -
         mu_hs_lower_3d(kappa1_3, mu1_3, kappa2_3, mu2_3, 0.0)) /
        h;
    compare(fd_m3, (mu2_3 - mu1_3) * d3.A_mu, kHsFdRel,
            "3D slope tie mu (shear)");
  }

  // ---- (4) the collapses -------------------------------------------------
  // f2 -> 0 and f2 -> 1 reproduce the single-phase moduli (of the phase the
  // bound is referenced on, respectively); the equal-phase set collapses to
  // the phase value. The equal-phase evaluation divides by an exact zero
  // difference, so it relies on IEEE inf arithmetic (no fast-math in this
  // project's builds): 1/(+/-0) = +/-inf and x/inf = 0.
  {
    const double kappa1 = 1.2;
    const double mu1 = 0.6;
    const double kappa2 = 12.0;
    const double mu2 = 6.0;
    compare(kappa_hs_lower_2d(kappa1, mu1, kappa2, mu2, 0.0), kappa1,
            kHsCheckRel, "2D kappa_HS- collapse f2=0");
    compare(kappa_hs_lower_2d(kappa1, mu1, kappa2, mu2, 1.0), kappa2,
            kHsCheckRel, "2D kappa_HS- collapse f2=1");
    compare(kappa_hs_upper_2d(kappa1, mu1, kappa2, mu2, 0.0), kappa1,
            kHsCheckRel, "2D kappa_HS+ collapse f2=0");
    compare(kappa_hs_upper_2d(kappa1, mu1, kappa2, mu2, 1.0), kappa2,
            kHsCheckRel, "2D kappa_HS+ collapse f2=1");
    compare(mu_hs_lower_2d(kappa1, mu1, kappa2, mu2, 0.0), mu1, kHsCheckRel,
            "2D mu_HS- collapse f2=0");
    compare(mu_hs_lower_2d(kappa1, mu1, kappa2, mu2, 1.0), mu2, kHsCheckRel,
            "2D mu_HS- collapse f2=1");
    compare(mu_hs_upper_2d(kappa1, mu1, kappa2, mu2, 0.0), mu1, kHsCheckRel,
            "2D mu_HS+ collapse f2=0");
    compare(mu_hs_upper_2d(kappa1, mu1, kappa2, mu2, 1.0), mu2, kHsCheckRel,
            "2D mu_HS+ collapse f2=1");
    compare(mu_anti_hs_lower_2d(kappa1, mu1, kappa2, mu2, 0.0), mu1,
            kHsCheckRel, "2D mu_anti_HS- collapse f2=0");
    compare(mu_anti_hs_lower_2d(kappa1, mu1, kappa2, mu2, 1.0), mu2,
            kHsCheckRel, "2D mu_anti_HS- collapse f2=1");
    compare(mu_anti_hs_upper_2d(kappa1, mu1, kappa2, mu2, 0.0), mu1,
            kHsCheckRel, "2D mu_anti_HS+ collapse f2=0");
    compare(mu_anti_hs_upper_2d(kappa1, mu1, kappa2, mu2, 1.0), mu2,
            kHsCheckRel, "2D mu_anti_HS+ collapse f2=1");
    compare(kappa_hs_lower_3d(1.0, 0.6, 10.0, 6.0, 0.0), 1.0, kHsCheckRel,
            "3D kappa_HS- collapse f2=0");
    compare(kappa_hs_lower_3d(1.0, 0.6, 10.0, 6.0, 1.0), 10.0, kHsCheckRel,
            "3D kappa_HS- collapse f2=1");
    compare(kappa_hs_upper_3d(1.0, 0.6, 10.0, 6.0, 0.0), 1.0, kHsCheckRel,
            "3D kappa_HS+ collapse f2=0");
    compare(kappa_hs_upper_3d(1.0, 0.6, 10.0, 6.0, 1.0), 10.0, kHsCheckRel,
            "3D kappa_HS+ collapse f2=1");
    compare(mu_hs_lower_3d(1.0, 0.6, 10.0, 6.0, 0.0), 0.6, kHsCheckRel,
            "3D mu_HS- collapse f2=0");
    compare(mu_hs_lower_3d(1.0, 0.6, 10.0, 6.0, 1.0), 6.0, kHsCheckRel,
            "3D mu_HS- collapse f2=1");
    compare(mu_hs_upper_3d(1.0, 0.6, 10.0, 6.0, 0.0), 0.6, kHsCheckRel,
            "3D mu_HS+ collapse f2=0");
    compare(mu_hs_upper_3d(1.0, 0.6, 10.0, 6.0, 1.0), 6.0, kHsCheckRel,
            "3D mu_HS+ collapse f2=1");
    for (double f2 : {0.0, 0.2, 1.0}) {
      compare(kappa_hs_lower_2d(1.2, 0.6, 1.2, 0.6, f2), 1.2, kHsCheckRel,
              "2D kappa_HS- equal-phase collapse");
      compare(kappa_hs_upper_2d(1.2, 0.6, 1.2, 0.6, f2), 1.2, kHsCheckRel,
              "2D kappa_HS+ equal-phase collapse");
      compare(mu_hs_lower_2d(1.2, 0.6, 1.2, 0.6, f2), 0.6, kHsCheckRel,
              "2D mu_HS- equal-phase collapse");
      compare(mu_hs_upper_2d(1.2, 0.6, 1.2, 0.6, f2), 0.6, kHsCheckRel,
              "2D mu_HS+ equal-phase collapse");
      compare(mu_anti_hs_lower_2d(1.2, 0.6, 1.2, 0.6, f2), 0.6, kHsCheckRel,
              "2D mu_anti_HS- equal-phase collapse");
      compare(mu_anti_hs_upper_2d(1.2, 0.6, 1.2, 0.6, f2), 0.6, kHsCheckRel,
              "2D mu_anti_HS+ equal-phase collapse");
      compare(kappa_hs_lower_3d(1.0, 0.6, 1.0, 0.6, f2), 1.0, kHsCheckRel,
              "3D kappa_HS- equal-phase collapse");
      compare(kappa_hs_upper_3d(1.0, 0.6, 1.0, 0.6, f2), 1.0, kHsCheckRel,
              "3D kappa_HS+ equal-phase collapse");
      compare(mu_hs_lower_3d(1.0, 0.6, 1.0, 0.6, f2), 0.6, kHsCheckRel,
              "3D mu_HS- equal-phase collapse");
      compare(mu_hs_upper_3d(1.0, 0.6, 1.0, 0.6, f2), 0.6, kHsCheckRel,
              "3D mu_HS+ equal-phase collapse");
    }
  }

  // ---- (5) the ordering (and the trap) -----------------------------------
  // The ordering `HS- <= HS+` needs the phase pair ORDERED in the (kappa, mu)
  // plane: the HS variational principle compares ELASTICITY TENSORS, so the
  // bound "referenced on phase 1" is the lower bound only when phase 1 is the
  // weaker phase in BOTH moduli. The fixtures are therefore the two unordered-
  // free contrast directions (a stiffening inclusion and a softening one),
  // each asserted with its OWN correct reference: the formula referenced on
  // the weak phase is the lower bound, for any fractions. An UNORDERED pair
  // (e.g. {1.2, 0.6, 12.0, 0.3}: kappa up, mu down) admits no such reference,
  // the two formulas are then not bounds at all and they CROSS in the
  // interior: at f2 = 0.5 that pair gives kappa_HS- = 2.55 > kappa_HS+ =
  // 2.374 (measured; recorded here, never asserted -- the assertion below
  // would be false for it, which is why the fixture set was corrected).
  // The dilute line is NOT inside either: it is the tangent of HS- at
  // f2 = 0 and lies strictly BELOW it for every 0 < f2 < 1 (the file
  // header's trap). Only the solver's measured C* must sit inside [HS-, HS+].
  {
    struct OrderingFixture {
      double kappa1;
      double mu1;
      double kappa2;
      double mu2;
      bool phase1_is_weak;  // weaker in BOTH kappa and mu
    };
    const OrderingFixture fixtures[2] = {
        {1.2, 0.6, 12.0, 6.0, true},   // stiffening inclusion
        {12.0, 6.0, 1.2, 0.6, false}};  // softening inclusion
    for (const auto& fi : fixtures) {
      for (double f2 : {0.02, 0.5}) {
        const auto pick = [&fi](double referenced_on_phase1,
                                double referenced_on_phase2) {
          return fi.phase1_is_weak ? referenced_on_phase1
                                   : referenced_on_phase2;
        };
        const double k_lo = pick(
            kappa_hs_lower_2d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2),
            kappa_hs_upper_2d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2));
        const double k_hi = pick(
            kappa_hs_upper_2d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2),
            kappa_hs_lower_2d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2));
        require(k_lo <= k_hi, "2D ordering kappa_HS- <= kappa_HS+");
        const double m_lo = pick(
            mu_hs_lower_2d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2),
            mu_hs_upper_2d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2));
        const double m_hi = pick(
            mu_hs_upper_2d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2),
            mu_hs_lower_2d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2));
        require(m_lo <= m_hi, "2D ordering mu_HS- <= mu_HS+");
        const double a_lo = pick(
            mu_anti_hs_lower_2d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2),
            mu_anti_hs_upper_2d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2));
        const double a_hi = pick(
            mu_anti_hs_upper_2d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2),
            mu_anti_hs_lower_2d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2));
        require(a_lo <= a_hi, "2D ordering mu_anti_HS- <= mu_anti_HS+");
      }
    }
    for (const OrderingFixture fi :
         {OrderingFixture{1.0, 0.6, 10.0, 6.0, true},
          OrderingFixture{10.0, 6.0, 1.0, 0.6, false}}) {
      for (double f2 : {0.02, 0.5}) {
        const auto pick = [&fi](double referenced_on_phase1,
                                double referenced_on_phase2) {
          return fi.phase1_is_weak ? referenced_on_phase1
                                   : referenced_on_phase2;
        };
        require(pick(kappa_hs_lower_3d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2),
                     kappa_hs_upper_3d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2)) <=
                    pick(kappa_hs_upper_3d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2),
                         kappa_hs_lower_3d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2)),
                "3D ordering kappa_HS- <= kappa_HS+");
        require(pick(mu_hs_lower_3d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2),
                     mu_hs_upper_3d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2)) <=
                    pick(mu_hs_upper_3d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2),
                         mu_hs_lower_3d(fi.kappa1, fi.mu1, fi.kappa2, fi.mu2, f2)),
                "3D ordering mu_HS- <= mu_HS+");
      }
    }
    const EshelbyDilute2d d2 =
        eshelby_dilute_coefficients_2d(0.6, 0.6, 6.0, 6.0, 0.0);
    const EshelbyDilute3d d3 =
        eshelby_dilute_coefficients_3d(0.6, 0.6, 6.0, 6.0, 0.0);
    for (double f2 : {0.02, 0.25}) {
      const double dil_k2 = 1.2 + f2 * (12.0 - 1.2) * d2.A_k;
      const double dil_m2 = 0.6 + f2 * (6.0 - 0.6) * d2.A_m;
      require(dil_k2 < kappa_hs_lower_2d(1.2, 0.6, 12.0, 6.0, f2),
              "2D trap: the dilute kappa must lie strictly below kappa_HS-");
      require(dil_m2 < mu_hs_lower_2d(1.2, 0.6, 12.0, 6.0, f2),
              "2D trap: the dilute mu must lie strictly below mu_HS-");
      const double dil_k3 = 1.0 + f2 * (10.0 - 1.0) * d3.A_k;
      const double dil_m3 = 0.6 + f2 * (6.0 - 0.6) * d3.A_mu;
      require(dil_k3 < kappa_hs_lower_3d(1.0, 0.6, 10.0, 6.0, f2),
              "3D trap: the dilute kappa must lie strictly below kappa_HS-");
      require(dil_m3 < mu_hs_lower_3d(1.0, 0.6, 10.0, 6.0, f2),
              "3D trap: the dilute mu must lie strictly below mu_HS-");
    }
  }

  return rep;
}

}  // namespace m5ref
