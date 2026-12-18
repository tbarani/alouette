// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file laminate_stiffness.h
 * \brief The EXACT continuum stiffness of a two-phase laminate with layers
 *        normal to x1, in the true-component storage -- the reference of the
 *        `m5.laminate_exact` check.
 * \author Tommaso Barani
 *
 * WHY THIS IS A CHECK REFERENCE AND NOT AN ESTIMATE. The M5 solver samples the
 * constitutive law at VOXEL CENTRES (the voxel-centered structure,
 * docs/DESIGN_M5_ELASTICITY.md section 3(b) v3). For a laminate with layers
 * normal to x1 the exact continuum solution -- per-layer constant `eps_11`,
 * uniform tractions `sigma_i1`, uniform transverse strains -- sampled at
 * voxel centres satisfies that discrete scheme IDENTICALLY: `sigma_11(x) =
 * (lambda(x) + 2 mu(x)) eps_11(x) + lambda(x)(eps_22 + eps_33)` is uniform by
 * construction, every equilibrium direction closes, and the means are the
 * volume-fraction-weighted closed form below EXACTLY -- every component,
 * every load, every contrast, ZERO interface corrections. So the discrete
 * `C*` IS this continuum laminate stiffness, and the check's tolerance is the
 * SOLVE tolerance, not a discretization error (the derivation is recorded in
 * the design note; it is why the tensor scheme has no face rules at all).
 *
 * THE DERIVATION (verified independently, 2026-10-17, before any code ran;
 * recorded here so a future reader does not have to re-derive it, and so a
 * later "simplification" is visibly a departure). Let `<f>` be the
 * volume-fraction-weighted mean over the two phases (`f1 + f2 = 1`), and
 *
 * \verbatim
 *   A          = < 1/(lam + 2 mu) >
 *   B          = < lam/(lam + 2 mu) >
 *   Cc         = < lam^2/(lam + 2 mu) >
 *   mu_series  = 1 / < 1/mu >              (the harmonic mu)
 * \endverbatim
 *
 * Uniform fields of the laminate (layers normal to x1): the tractions
 * `sigma_11, sigma_12, sigma_13` are uniform (equilibrium across the
 * interfaces); the strains `eps_22, eps_33, eps_23, eps_12, eps_13` are
 * uniform (compatibility); `eps_11` varies per layer and is fixed by the
 * mean condition `<eps_11> = E_11`, and `sigma_22, sigma_33, sigma_23` are
 * the per-layer reactions.
 *
 * - Series load `E = E_11`: uniform transverse strains are 0, and per layer
 *   `eps_11^a = S_1/(lam_a + 2 mu_a)` with the uniform traction
 *   `S_1 = sigma_11`; `<eps_11> = E_11` fixes `S_1 = E_11/A`, and
 *   `sigma_22^a = lam_a eps_11^a`. Hence `C*_{1111} = 1/A` and
 *   `C*_{2211} = C*_{3311} = B/A`.
 * - Coupling load `E = (0, E_22, 0)`: `eps_22 = E_22` is uniform and the
 *   tractions `S_2 = sigma_12`, `S_3 = sigma_13` vanish;
 *   `S_1 = E_22 B/A` from `<eps_11> = 0`, and per layer
 *   `eps_11^a = (S_1 - lam_a E_22)/(lam_a + 2 mu_a)`,
 *   `sigma_22^a = lam_a eps_11^a + (lam_a + 2 mu_a) E_22`,
 *   `sigma_33^a = lam_a eps_11^a + lam_a E_22`. Averaging gives
 *   `C*_{1122} = B/A` (the same `B/A`, which is the major symmetry the
 *   builder asserts) and `C*_{2222} = C*_{3333} = B^2/A - Cc + <lam + 2 mu>`,
 *   `C*_{3322} = C*_{2233} = B^2/A - Cc + <lam>`.
 * - Shears, with TRUE tensor components: `sigma_12` is uniform with
 *   `eps_12^a = sigma_12/(2 mu_a)`, so `<eps_12> = E_12` gives
 *   `sigma_12 = 2 mu_series` and `C*_{1212} = C*_{1313} = 2 mu_series`;
 *   `eps_23` is uniform with `sigma_23^a = 2 mu_a eps_23`, so
 *   `C*_{2323} = 2 <mu>`. The `2 *` factors are the true-component storage:
 *   the stored `C*_{1212}` multiplies `eps_12` DIRECTLY and is `2 mu`, NOT
 *   the `mu` an engineering-shear storage would carry (the measured MGIS
 *   convention, design note section 3(g)-iii -- the same `2 mu` the
 *   isotropic law shows on its shear diagonal).
 *
 * Everything else vanishes by the laminate's orthotropy (a laminate of
 * isotropic phases does not couple normal stresses to shears).
 *
 * THE NUMERIC ANCHORS (independently computed, 2026-10-17) with
 * `lam = (0.4, 4.0)`, `mu = (0.6, 6.0)`, `f2 = 0.25` -- exact rational
 * values, reproduced by the builder to roundoff:
 *
 * \verbatim
 *   C*_{1111} = 64/31      = 2.064516129032258...
 *   C*_{2222} = 1241/248   = 5.004032258064516...
 *   C*_{2211} = 16/31      = 0.5161290322580645...
 *   C*_{3322} = 1369/1240  = 1.104032258064516...
 * \endverbatim
 *
 * `C*_{1111}` is worth a note: the record that came with these anchors
 * PRINTED it as 2.0639..., which does not reproduce and is inconsistent with
 * the other three (all reproduced) and with the exact identity
 * `A = 3/4 / 1.6 + 1/4 / 16 = 31/64`, `1/A = 64/31`. The value above is the
 * derived one; the printed 2.0639 is a transcription slip and is recorded so
 * nobody "fixes" the formula to match it (verified 2026-10-17 in
 * `/tmp`-resident scratch runs, pasted into the M5 reference-math report).
 *
 * Self-asserts the builder carries: the two homogeneous collapses
 * (`f2 = 0` and `f2 = 1` must reduce every entry to the single-phase
 * isotropic stiffness) and the major symmetry on the assembled entries.
 * They are `assert()` preconditions on the TRANSCRIPTION ("cannot happen"),
 * so they are stripped under `NDEBUG` -- which is the build the check suite
 * runs -- and the always-on referee is the check's own comparison of every
 * component against a fixture whose (lambda, mu) pair and measured f2 fix
 * this closed form. That belt-and-braces shape is deliberate: the house rule
 * that an `assert` in Release does not fire is exactly why the numeric
 * anchors above exist.
 */
#pragma once

#include "m5_fixtures.h"

#include <algorithm>
#include <cassert>
#include <cmath>

namespace m5ref {

/// The relative tolerance of the builder's debug-only self-asserts: the
/// closed-form evaluation of `f2 = 0`/`f2 = 1` can differ from the exact
/// single-phase entries only by the rounding of `B/A`-type quotients, so the
/// margin only has to absorb a few ulps.
inline constexpr double kSelfCheckRel = 1e-12;

/// The floor `gold.h` uses for a zero reference: an expected EXACT zero (an
/// entry the formula never writes) is compared at this scale, so the
/// comparison demands bit-zero arithmetic there rather than a tolerance.
inline constexpr double kSelfCheckFloor = 1e-300;

/// The spec's name for the returned type: the shared 6x6 struct of
/// `m5_fixtures.h`, so a check can say `LaminateStiffness` where it wants the
/// closed form's return type by name.
using LaminateStiffness = Stiffness6;

/**
 * \brief `true` when `a` and `b` agree to `rel` relative.
 *
 * A debug-only helper for the builder's transcription asserts. The scale is
 * floored at `kSelfCheckFloor` (the `gold.h` convention), so an expected
 * exact zero fails on any nonzero entry.
 *
 * \param a   One value.
 * \param b   The other value.
 * \param rel The relative tolerance.
 * \return `true` when the difference is within `rel` of the larger magnitude.
 */
inline bool approx_equal(double a, double b, double rel) {
  const double scale = std::max(std::max(std::fabs(a), std::fabs(b)),
                                kSelfCheckFloor);
  return std::fabs(a - b) <= rel * scale;
}

namespace detail {

/**
 * \brief The raw closed form: write every nonzero entry of the x1-laminate
 *        stiffness for the given phase fractions. The public builder below
 *        adds the self-asserts.
 *
 * \param lam1 Phase 1 first Lame coefficient.
 * \param mu1  Phase 1 shear modulus.
 * \param lam2 Phase 2 first Lame coefficient.
 * \param mu2  Phase 2 shear modulus.
 * \param f2   The MEASURED volume fraction of phase 2 (the fixtures never
 *             pass the nominal design value; the m4 discipline).
 * \return The stiffness, every nonzero entry as derived in the file header.
 */
inline Stiffness6 laminate_x1_entries(double lam1, double mu1, double lam2,
                                      double mu2, double f2) {
  const double f1 = 1.0 - f2;
  const double inv1 = 1.0 / (lam1 + 2.0 * mu1);
  const double inv2 = 1.0 / (lam2 + 2.0 * mu2);
  // The four weighted means (named as in the file header's derivation).
  const double A = f1 * inv1 + f2 * inv2;
  const double B = f1 * lam1 * inv1 + f2 * lam2 * inv2;
  const double Cc = f1 * lam1 * lam1 * inv1 + f2 * lam2 * lam2 * inv2;
  const double lam_bar = f1 * lam1 + f2 * lam2;
  const double l2m_bar = f1 * (lam1 + 2.0 * mu1) + f2 * (lam2 + 2.0 * mu2);
  const double mu_series = 1.0 / (f1 / mu1 + f2 / mu2);
  const double mu_bar = f1 * mu1 + f2 * mu2;
  // The seven distinct entry values.
  const double k_series = 1.0 / A;
  const double k_coupling = B / A;
  const double k_parallel = B * B / A - Cc + l2m_bar;
  const double k_parallel_cross = B * B / A - Cc + lam_bar;
  const double k_shear_series = 2.0 * mu_series;
  const double k_shear_parallel = 2.0 * mu_bar;

  Stiffness6 c;
  c.at(kCompXX, kCompXX) = k_series;
  c.at(kCompYY, kCompYY) = k_parallel;
  c.at(kCompZZ, kCompZZ) = k_parallel;
  c.at(kCompXX, kCompYY) = k_coupling;
  c.at(kCompYY, kCompXX) = k_coupling;
  c.at(kCompXX, kCompZZ) = k_coupling;
  c.at(kCompZZ, kCompXX) = k_coupling;
  c.at(kCompYY, kCompZZ) = k_parallel_cross;
  c.at(kCompZZ, kCompYY) = k_parallel_cross;
  c.at(kCompXY, kCompXY) = k_shear_series;
  c.at(kCompXZ, kCompXZ) = k_shear_series;
  c.at(kCompYZ, kCompYZ) = k_shear_parallel;
  return c;
}

/**
 * \brief The single-phase isotropic stiffness an entry must reduce to, as a
 *        function of the entry's indices -- the expected value of the
 *        homogeneous-collapse assert.
 *
 * In the true-component storage: the three normal diagonal entries are
 * `lam + 2 mu`, the six normal off-diagonal pairs `lam`, the shear diagonal
 * entries `2 mu`, and everything else zero.
 *
 * \param ij  The stress component (TFEL order, 0..5).
 * \param kl  The strain component (TFEL order, 0..5).
 * \param lam The phase's first Lame coefficient.
 * \param mu  The phase's shear modulus.
 * \return The expected homogeneous entry.
 */
inline double isotropic_entry(int ij, int kl, double lam, double mu) {
  if (ij < kCompXY && kl < kCompXY) {
    return (ij == kl) ? lam + 2.0 * mu : lam;
  }
  return (ij == kl) ? 2.0 * mu : 0.0;
}

}  // namespace detail

/**
 * \brief The exact continuum stiffness `C*` of a two-phase laminate with
 *        layers normal to x1, in the true-component 6x6 storage.
 *
 * The volume-fraction-weighted closed form of the file header, evaluated for
 * the two phase pairs and the MEASURED fraction of phase 2; the caller
 * measures `f2` on the raster it actually built (`m5_fixtures.h`) and passes
 * that, never the nominal design value.
 *
 * Two debug-only transcription asserts run inside: both homogeneous
 * collapses (`f2 = 0` and `f2 = 1` reduce every one of the 36 entries to the
 * single-phase isotropic stiffness) and the major symmetry
 * `C*_{ij,kl} = C*_{kl,ij}` on the assembled entries. They are compiled out
 * under `NDEBUG` (see the file header on the always-on referee).
 *
 * \param lam1 Phase 1 first Lame coefficient (layers `x1 < split`).
 * \param mu1  Phase 1 shear modulus.
 * \param lam2 Phase 2 first Lame coefficient.
 * \param mu2  Phase 2 shear modulus.
 * \param f2   The MEASURED volume fraction of phase 2, in `[0, 1]`.
 * \return The 6x6 stiffness in the TFEL order with true shear components.
 */
inline Stiffness6 laminate_stiffness_x1(double lam1, double mu1, double lam2,
                                        double mu2, double f2) {
  const Stiffness6 c = detail::laminate_x1_entries(lam1, mu1, lam2, mu2, f2);
#ifndef NDEBUG
  // The homogeneous collapses: all phase 1 and all phase 2.
  const Stiffness6 c1 = detail::laminate_x1_entries(lam1, mu1, lam2, mu2, 0.0);
  const Stiffness6 c2 = detail::laminate_x1_entries(lam1, mu1, lam2, mu2, 1.0);
  for (int ij = 0; ij < alouette::homogenization::mechanics::kStrainComponents; ++ij) {
    for (int kl = 0; kl < alouette::homogenization::mechanics::kStrainComponents; ++kl) {
      assert(approx_equal(c1.at(ij, kl),
                          detail::isotropic_entry(ij, kl, lam1, mu1),
                          kSelfCheckRel));
      assert(approx_equal(c2.at(ij, kl),
                          detail::isotropic_entry(ij, kl, lam2, mu2),
                          kSelfCheckRel));
      // The major symmetry on the assembled entries.
      assert(approx_equal(c.at(ij, kl), c.at(kl, ij), kSelfCheckRel));
    }
  }
#endif
  return c;
}

}  // namespace m5ref
