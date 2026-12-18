// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file m6_reference.h
 * \brief The M6 reference math and fixtures: the laminate composite-voxel rule
 *        in TWO independent forms, the Backus closed forms, the scalar
 *        degeneration, the 1D reduction of the periodic tilted laminate, the
 *        known-wells fixtures and the contrast-degeneracy record.
 * \author Tommaso Barani
 *
 * This header is REFERENCE MATH, the `m5_fixtures.h` / `laminate_stiffness.h`
 * pattern: it is the in-test counterpart of the `m6.*` checks, so its job is to
 * be UNAMBIGUOUS about every convention the checks compare against. The design
 * authority is `docs/DESIGN_M6_PIPELINE.md` section 3.1-3.2 and the check table
 * (section 6, rows `m6.laminate_rule`, `m6.normal_spectral`, `m6.scalar_maps`).
 * Every formula below is that note's, transcribed once; where a transcription
 * needed a decision, the decision is recorded here rather than left implicit.
 *
 * THE TWO FORMS, AND WHY BOTH EXIST. Section 3.1's direct rule (P11 eqs.
 * 2.15-2.20) is the definition; the lambda-regularised implicit form (P10
 * eqs. 18-19) is an INDEPENDENT path to the same tensor, and their agreement is
 * the transcription proof -- neither form alone is evidence, exactly the
 * `m3.varcoeff` discipline. Implemented here:
 *
 * \verbatim
 *   DIRECT:  eps_1 = <eps> + f2 (a (x)^s n),   eps_2 = <eps> - f1 (a (x)^s n)
 *            (f2 D(C_1) + f1 D(C_2)) a = ([C_2 - C_1] : <eps>) n
 *            D(C)_ik = C_ijkl n_j n_l
 *            <sigma> = (f1 C_1 + f2 C_2) : <eps> + f1 f2 (C_1 - C_2) : (a (x)^s n)
 *
 *   LAMBDA:  Q(C) = (P + lam (C - lam I)^-1)^-1,   Q* = f1 Q(C_1) + f2 Q(C_2)
 *            C*   = lam I + lam (Q*^-1 - P)^-1
 *            P_ijkl = 1/2 (N_i d_jk N_l + N_i d_jl N_k
 *                          + N_j d_ik N_l + N_j d_il N_k) - N_i N_j N_k N_l
 * \endverbatim
 *
 * THE MINUS IN P IS LOAD-BEARING. With it P is the (symmetrized-gradient)
 * projector onto the symmetric tensors annihilated by two contractions with
 * the normal, and `P^2 = P` holds to roundoff (measured <= 1.1e-16, asserted
 * below). With `+N_iN_jN_kN_l` it is not a projector (measured
 * `max|P^2 - P| = 1.33`) and the lambda form disagrees with the direct rule
 * (measured 0.892 to 3.568 stored units with `lambda_reference` on the
 * finite-contrast fixtures, far above the `kSignTrapFloor` of 1e-2); the
 * check REFUSES that variant by asserting the disagreement exists.
 *
 * THE STORAGE CONVENTION, MEASURED AND NAMED. Three 6x6 matrices circulate in
 * composite-voxel algebra and confusing them fakes a factor-2 shear error (it
 * did, in this file's own first scratch run):
 *
 * - PAIR: `C_ab` is the 4-tensor entry `C_ijkl` of the component pair `a`,
 *   with NO weight. This is what `D(C)` and every tensor contraction consume.
 * - STORED: `sigma_a = sum_b stored_ab eps_b`, i.e.
 *   `stored_ab = W_b C_ab`, `W = {1,1,1,2,2,2}`. This is the TRUE-component
 *   storage of `m5ref::Stiffness6` (the measured MGIS convention: the stored
 *   `C_1212` of an isotropic phase is `2 mu`, not `mu`).
 * - MANDEL: `M_ab = sqrt(W_a W_b) C_ab`, the isometry in which contracting a
 *   symmetric tensor is a plain matrix-vector product and the 6x6 identity is
 *   the identity. The lambda form is DERIVED in Mandel and is evaluated there.
 *
 * The conversions are `stored_ab = W_b pair_ab` and `M_ab = sqrt(W_a W_b)
 * pair_ab`; `pair_from_mandel` / `stored_from_pair` below are the only paths
 * between them. `laminate_direct` and `laminate_lambda` BOTH return STORED, so
 * a caller never has to know which form produced the matrix.
 *
 * THE SCALAR DEGENERATION, AND THE FINDING ABOUT IT. The note's scalar result
 * is exact and is what the thermal checks use:
 *
 * \verbatim
 *   lam*(n) = [<1/lam>]^-1 (n (x) n) + <lam> (I - n (x) n)
 *           = harmonic across the interface, arithmetic along it.
 * \endverbatim
 *
 * It is checked against a SCALAR 3x3 jump solve (the scalar analogue of the
 * direct rule, transcribed independently), never against the elastic rule.
 * MEASURED FINDING, recorded so nobody "unifies" the two: the elastic direct
 * rule with `C_i = lam_i I4s` is NOT this tensor. Its normal and uniaxial
 * blocks match the scalar tensor, but a shear load `sym(n (x) t)` returns
 * `lam_h` where the scalar embedding `lam_a I4s + (lam_h - lam_a) N4` returns
 * `lam_a` (measured stored gap 2.14 at lam = (1, 10), f2 = 0.3, n = e_1). The
 * reason is structural: the scalar problem's load is a VECTOR and the elastic
 * problem's is a symmetric TENSOR, so `I4s` is not the scalar identity. The
 * check PINS the finding on both sides (normal block equal, shear slot apart)
 * so a future "fix" that makes one form mirror the other fires loudly.
 *
 * THE 1D REDUCTION OF THE PERIODIC TILTED LAMINATE (the `m6.scalar_maps`
 * leg-b reference). A field that varies only along the tilted coordinate
 * `t = frac((p (i+1/2) + q (j+1/2)) / N)` has a periodic quadrature that is
 * EXACTLY the N-point midpoint rule on `[0, 1)` (with `gcd(p,q,N) = 1` and
 * `p+q` odd, `t` takes each value `(k+1/2)/N` exactly N times), so the volume
 * mean of any function of the fraction IS the midpoint rule at N points, and
 * N is a multiple of the check's resolution. Through a band with fraction
 * profile `f(t)`, writing `lam(x) = rule(f(t))`:
 *
 * - series response (load along the normal, `R_series = 1/<1/lam>`):
 *   the Reuss map is EXACTLY the sharp laminate's normal response, because
 *   `<f/lam_2 + (1-f)/lam_1>` is linear in `f` and `1/<1/lam_reuss>`
 *   telescopes to `1/(<f>/lam_2 + (1-<f>)/lam_1)`;
 * - parallel response (`R_parallel = <lam>`): the Voigt map is EXACTLY the
 *   arithmetic sharp value, for the same linearity reason.
 *
 * Those two identities are exact at ANY profile and are asserted. The
 * h-interpolation and the threshold are not: the quintic re-weights the
 * fraction (at `f = 0.5`, `h = 0.5`; the bias is symmetric about it), and the
 * threshold is a staircase, mid-point sampled. Both are BIASED, and the
 * measured bias on the pinned profile is recorded in `check_m6_reference_math`.
 *
 * TWO findings the pinned profile carries, both MEASURED:
 *
 * - The 1D fixture's profile must be ONE-SIDED (`mean = 0.3`, `first = 0.12`,
 *   so `f` in [0.18, 0.42] and the threshold sees only phase 1). A SYMMETRIC
 *   profile (`mean = 0.5`) makes the threshold map EXACT on the series
 *   response (`p = f_bar` and `f_bar = 1/2` is the staircase's own mean, so
 *   the harmonic mean telescopes): measured 4.2e-14 where the one-sided
 *   profile's threshold error is 27.0 %. A symmetric fixture would therefore
 *   make the "threshold is biased" claim vacuous.
 * - The order prior is DIRECTION-DEPENDENT. The h map lies between the
 *   mixtures in BOTH responses (series: Reuss 1.3699 < h 2.2566 < Voigt
 *   3.5389; parallel: Reuss 1.3851 < h 2.6268 < Voigt 3.7), so "h between" is
 *   a genuine order; "threshold worst" holds ONLY on the parallel response
 *   (threshold 72.97 % > Voigt 62.57 % > h 29.01 % > Reuss 0). On the SERIES
 *   response the Voigt map is worst (158.3 %) and the threshold is third
 *   (27.0 %). The note's one-liner is correct for the load direction it
 *   measured; the builder states the direction with every number.
 *
 * CONVENTIONS. Components are TFEL (`m5ref::kCompXX..kCompYZ`, true shear).
 * `f2` is the phase-2 LEVER fraction and is always the MEASURED one at a check's
 * call site. Normals are unit. The scalar rules' semantics are the production
 * ones (`homogenization/composite/PhaseFieldMap.cxx`): pure voxels (`f = 0/1`)
 * are the exact phase, the threshold is `f > 0.5`, `h = f^3 (6f^2 - 15f +
 * 10)`, Reuss is `1/(f/lam_2 + (1-f)/lam_1)`, Voigt is
 * `f lam_2 + (1-f) lam_1`; the band is STRICT (`c1 < phi < c2`) and the
 * sub-floor fallback snaps to the nearest well, the exact midpoint TIE
 * resolving to phase 1 (the production decision, pinned by the planted-crest
 * fixture below).
 *
 * NOTHING HERE IS A CHECK. The checks own their margins; this file only throws
 * on a violated IDENTITY or a pinned fixture constant, so a returned
 * `M6CheckReport` always describes a clean run.
 */
#pragma once

#include "m5_fixtures.h"
#include "laminate_stiffness.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace m6ref {

// The shared 6x6 storage and component order: ONE convention for M5 and M6.
using m5ref::kCompXX;
using m5ref::kCompXY;
using m5ref::kCompXZ;
using m5ref::kCompYY;
using m5ref::kCompYZ;
using m5ref::kCompZZ;
using m5ref::Stiffness6;

/// 2 pi; `m5ref`'s named constant (strict C++20 has no `M_PI`).
inline constexpr double kTwoPi = m5ref::kTwoPi;

/// The relative tolerance of the reference's own identities: the two forms
/// differ only by inversion rounding (measured worst 3.6e-15 on matrices of
/// scale ~16), so this absorbs a few hundred ulps and nothing else.
inline constexpr double kRoundoffRel = 1e-12;

/// The floor `gold.h` uses for a zero reference: an expected EXACT zero is
/// compared at this scale, so the identity demands bit-zero arithmetic there.
inline constexpr double kRoundoffFloor = 1e-300;

/// The minimum stored disagreement the `+NNNN` sign trap must show. MEASURED
/// with `lambda_reference` on the finite-contrast fixtures: 0.892 at
/// `n = (1,1,1)/sqrt(3)` (the smallest) up to 3.568 (the largest), on
/// matrices of scale ~14. The trap fires on a disagreement ABOVE this floor;
/// 1e-2 sits two orders below the smallest measurement and ten above the
/// correct form's roundoff.
inline constexpr double kSignTrapFloor = 1e-2;

/// The sub-floor gradient magnitude of the band normal, the production value
/// (`PhaseFieldMap.cxx`'s private `kGradFloor`): a band voxel below it takes
/// the loud, counted nearest-well fallback. KEEP THE TWO IN SYNC; the check
/// `m6.normal_spectral` measures the real count against this reference.
inline constexpr double kGradFloor = 1e-10;

/// The smallest `|x|` at which `std::tanh(x)` evaluates to exactly `1.0`:
/// MEASURED on this platform (the previous double gives
/// 0.99999999999999989). Used only to PREDICT a tanh fixture's band in exact
/// arithmetic; the payload and the production band test remain authoritative,
/// because the true boundary carries a one-ulp shell.
inline constexpr double kTanhSaturation = 19.061547465398498;

/// The contrast ceiling of the finite-contrast class (design note section
/// 3.5): `|scale_2/scale_1| <= 1e4` is FINITE contrast; outside it the phase
/// pair is void-like or rigid-like and the laminate rule degenerates. A
/// RECORD, never a switch: `classify_*` reports the class and the literature's
/// rule selection, and the caller names its choice.
inline constexpr double kContrastFiniteCeiling = 1e4;

/// The midpoint-rule point count of the 1D reduction. MEASURED: on the pinned
/// analytic profile the Reuss identity is already exact to roundoff at N = 64
/// (6.7e-16), so 4096 is a generous pin, not a convergence requirement; the
/// check asserts the 512 vs 4096 agreement.
inline constexpr int kQuadraturePoints = 4096;

/// The lambda separation of `lambda_reference`: a regulariser within this
/// distance of an eigenvalue `{3 kappa_i, 2 mu_i}` or of zero is refused,
/// because the lambda-form inverses are ill-conditioned there.
inline constexpr double kLambdaSeparation = 1e-2;

/// The deterministic nudge of `lambda_reference` (see `kLambdaSeparation`).
inline constexpr double kLambdaNudge = 0.37;

// ---------------------------------------------------------------------------
// The basic containers
// ---------------------------------------------------------------------------

/// A 3-vector: a unit normal, a jump vector, or a vector load.
using Normal3 = std::array<double, 3>;

/// A 3x3 matrix: the acoustic tensor, the scalar conductivity tensor, or the
/// scalar direct rule's system matrix.
using Matrix3 = std::array<std::array<double, 3>, 3>;

/// A raw 6x6 matrix. Its MEANING (pair, stored or Mandel) is always named by
/// the function that takes or returns it; the named conversions below are the
/// only sanctioned paths between the three.
using Matrix6 = std::array<std::array<double, 6>, 6>;

/**
 * \brief Which lambda-form projector to use.
 *
 * `Minus` is the correct form (`P_ijkl` with `- N_i N_j N_k N_l`, the
 * projector). `Plus` exists ONLY so the sign trap can be exercised: it is the
 * transcription error the design note section 3.1 names, and the check asserts
 * it DISAGREES. Never use `Plus` in production or in a check's reference.
 */
enum class LaminateForm {
  /// The correct projector: `- N_i N_j N_k N_l`.
  Minus,
  /// The `+NNNN` transcription trap: not a projector, wrong answer.
  Plus
};

/**
 * \brief The isotropic phase pairs of the M6 fixtures, in the `m5ref` table
 *        convention.
 *
 * The default is a finite-contrast pair of the checks' own fixture class
 * (`(0.4, 0.6)` against `(4, 6)`, contrast 10). This is a convenience for the
 * check's sweep, not a fixture the checks must use.
 */
struct PhasePair {
  /// Phase 1 (matrix convention) first Lame coefficient.
  double lambda1 = 0.4;
  /// Phase 1 shear modulus.
  double mu1 = 0.6;
  /// Phase 2 (inclusion convention) first Lame coefficient.
  double lambda2 = 4.0;
  /// Phase 2 shear modulus.
  double mu2 = 6.0;
};

// ---------------------------------------------------------------------------
// The conversions and small dense algebra (internal)
// ---------------------------------------------------------------------------

namespace detail {

/// The two indices of component `a` in the TFEL order (xx, yy, zz, xy, xz,
/// yz), as (i, j) with i <= j.
inline constexpr std::array<std::array<int, 2>, 6> kPairIndex = {{
    {{0, 0}}, {{1, 1}}, {{2, 2}}, {{0, 1}}, {{0, 2}}, {{1, 2}}}};

/// The pair weights `W = {1,1,1,2,2,2}`: `stored_ab = W_b pair_ab`,
/// `Mandel_ab = sqrt(W_a W_b) pair_ab`.
inline constexpr std::array<double, 6> kPairWeight = {{1.0, 1.0, 1.0,
                                                       2.0, 2.0, 2.0}};

/**
 * \brief The component index of the pair `(i, j)`, order-insensitive.
 *
 * \param i One tensor index, 0..2.
 * \param j The other tensor index, 0..2.
 * \return The TFEL component index 0..5.
 * \throws std::invalid_argument On an index outside 0..2.
 */
inline int component(int i, int j) {
  if (i < 0 || i > 2 || j < 0 || j > 2) {
    throw std::invalid_argument(
        "m6ref::detail::component: tensor indices must be 0..2");
  }
  if (i > j) {
    std::swap(i, j);
  }
  for (int a = 0; a < 6; ++a) {
    if (kPairIndex[static_cast<std::size_t>(a)][0] == i &&
        kPairIndex[static_cast<std::size_t>(a)][1] == j) {
      return a;
    }
  }
  throw std::invalid_argument(
      "m6ref::detail::component: no component for the pair (unreachable)");
}

/**
 * \brief Throw `std::invalid_argument` when `ok` is false.
 *
 * \param ok  The condition.
 * \param msg The message, prefixed with the header's name.
 */
inline void require(bool ok, const std::string& msg) {
  if (!ok) {
    throw std::invalid_argument("m6ref: " + msg);
  }
}

/**
 * \brief Validate a phase fraction: finite and in `[0, 1]`.
 *
 * \param f   The phase-2 volume fraction.
 * \param who The caller's name, for the message.
 */
inline void check_fraction(double f, const char* who) {
  require(std::isfinite(f) && f >= 0.0 && f <= 1.0,
          std::string(who) + ": f2 must be finite and in [0, 1]");
}

/**
 * \brief Validate a lambda-form regulariser: finite and at least
 *        `kLambdaSeparation` away from zero.
 *
 * The eigenvalue separation is the CALLER's (see `lambda_reference`); a
 * general 6x6 phase has no cheap eigenvalue list here, and the inverse guard
 * in `invert6` refuses an exactly singular one.
 *
 * \param lambda The regulariser.
 * \param who    The caller's name, for the message.
 */
inline void check_lambda(double lambda, const char* who) {
  require(std::isfinite(lambda) && std::fabs(lambda) >= kLambdaSeparation,
          std::string(who) + ": lambda must be finite and separated from 0 by "
                              "kLambdaSeparation");
}

/**
 * \brief The Mandel transform of a PAIR matrix: `sqrt(W_a W_b) C_ab`.
 *
 * \param pair The pair matrix.
 * \return The Mandel matrix.
 */
inline Matrix6 mandel_from_pair(const Matrix6& pair) {
  Matrix6 out{};
  for (int a = 0; a < 6; ++a) {
    for (int b = 0; b < 6; ++b) {
      out[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] =
          std::sqrt(kPairWeight[static_cast<std::size_t>(a)] *
                    kPairWeight[static_cast<std::size_t>(b)]) *
          pair[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)];
    }
  }
  return out;
}

/**
 * \brief The inverse Mandel transform: `M_ab / sqrt(W_a W_b)`.
 *
 * \param mandel The Mandel matrix.
 * \return The pair matrix.
 */
inline Matrix6 pair_from_mandel(const Matrix6& mandel) {
  Matrix6 out{};
  for (int a = 0; a < 6; ++a) {
    for (int b = 0; b < 6; ++b) {
      out[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] =
          mandel[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] /
          std::sqrt(kPairWeight[static_cast<std::size_t>(a)] *
                    kPairWeight[static_cast<std::size_t>(b)]);
    }
  }
  return out;
}

/**
 * \brief The STORED matrix of a PAIR matrix: `stored_ab = W_b pair_ab`.
 *
 * This is the conversion that cost time: the direct rule naturally assembles
 * `sigma_a` columns (stored), the lambda form naturally returns a pair matrix
 * (in Mandel, before `pair_from_mandel`), and comparing the two without this
 * weight fakes a factor-2 error on every shear column.
 *
 * \param pair The pair matrix.
 * \return The stored matrix.
 */
inline Stiffness6 stored_from_pair(const Matrix6& pair) {
  Stiffness6 out;
  for (int a = 0; a < 6; ++a) {
    for (int b = 0; b < 6; ++b) {
      out.at(a, b) = kPairWeight[static_cast<std::size_t>(b)] *
                     pair[static_cast<std::size_t>(a)]
                         [static_cast<std::size_t>(b)];
    }
  }
  return out;
}

/**
 * \brief The PAIR matrix of a STORED matrix: `pair_ab = stored_ab / W_b`.
 *
 * \param stored The stored matrix.
 * \return The pair matrix.
 */
inline Matrix6 pair_from_stored(const Stiffness6& stored) {
  Matrix6 out{};
  for (int a = 0; a < 6; ++a) {
    for (int b = 0; b < 6; ++b) {
      out[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] =
          stored.at(a, b) / kPairWeight[static_cast<std::size_t>(b)];
    }
  }
  return out;
}

/**
 * \brief The isotropic PAIR stiffness: `lam d_ij d_kl + mu (d_ik d_jl +
 *        d_il d_jk)`, no weights.
 *
 * \param lambda The first Lame coefficient.
 * \param mu     The shear modulus.
 * \return The pair matrix.
 * \throws std::invalid_argument On non-finite input.
 */
inline Matrix6 isotropic_pair(double lambda, double mu) {
  require(std::isfinite(lambda) && std::isfinite(mu),
          "isotropic_pair: (lambda, mu) must be finite");
  Matrix6 out{};
  for (int a = 0; a < 6; ++a) {
    const int i = kPairIndex[static_cast<std::size_t>(a)][0];
    const int j = kPairIndex[static_cast<std::size_t>(a)][1];
    for (int b = 0; b < 6; ++b) {
      const int k = kPairIndex[static_cast<std::size_t>(b)][0];
      const int l = kPairIndex[static_cast<std::size_t>(b)][1];
      const double dij = (i == j) ? 1.0 : 0.0;
      const double dkl = (k == l) ? 1.0 : 0.0;
      double d = 0.0;
      if (i == k && j == l) {
        d += 1.0;
      }
      if (i == l && j == k) {
        d += 1.0;
      }
      out[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] =
          lambda * dij * dkl + mu * d;
    }
  }
  return out;
}

/**
 * \brief Invert a 6x6 matrix by Gauss-Jordan with partial pivoting.
 *
 * \param m   The matrix (Mandel or pair; the inverse is in the same space).
 * \param who The caller's name, for the message.
 * \return The inverse.
 * \throws std::runtime_error On an exactly zero pivot or a non-finite result.
 */
inline Matrix6 invert6(Matrix6 m, const char* who) {
  Matrix6 inv{};
  for (int i = 0; i < 6; ++i) {
    inv[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)] = 1.0;
  }
  for (int col = 0; col < 6; ++col) {
    int pivot = col;
    for (int r = col + 1; r < 6; ++r) {
      if (std::fabs(m[static_cast<std::size_t>(r)]
                     [static_cast<std::size_t>(col)]) >
          std::fabs(m[static_cast<std::size_t>(pivot)]
                     [static_cast<std::size_t>(col)])) {
        pivot = r;
      }
    }
    const double d = m[static_cast<std::size_t>(pivot)]
                      [static_cast<std::size_t>(col)];
    if (d == 0.0 || !std::isfinite(d)) {
      throw std::runtime_error(std::string("m6ref::detail::invert6: ") + who +
                              ": singular 6x6 (zero pivot in column " +
                              std::to_string(col) + ")");
    }
    if (pivot != col) {
      for (int c = 0; c < 6; ++c) {
        std::swap(m[static_cast<std::size_t>(pivot)]
                   [static_cast<std::size_t>(c)],
                  m[static_cast<std::size_t>(col)]
                   [static_cast<std::size_t>(c)]);
        std::swap(inv[static_cast<std::size_t>(pivot)]
                     [static_cast<std::size_t>(c)],
                  inv[static_cast<std::size_t>(col)]
                     [static_cast<std::size_t>(c)]);
      }
    }
    for (int c = 0; c < 6; ++c) {
      m[static_cast<std::size_t>(col)][static_cast<std::size_t>(c)] /= d;
      inv[static_cast<std::size_t>(col)][static_cast<std::size_t>(c)] /= d;
    }
    for (int r = 0; r < 6; ++r) {
      if (r == col) {
        continue;
      }
      const double f = m[static_cast<std::size_t>(r)]
                        [static_cast<std::size_t>(col)];
      if (f == 0.0) {
        continue;
      }
      for (int c = 0; c < 6; ++c) {
        m[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] -=
            f * m[static_cast<std::size_t>(col)][static_cast<std::size_t>(c)];
        inv[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] -=
            f * inv[static_cast<std::size_t>(col)]
                   [static_cast<std::size_t>(c)];
      }
    }
  }
  for (int a = 0; a < 6; ++a) {
    for (int b = 0; b < 6; ++b) {
      if (!std::isfinite(inv[static_cast<std::size_t>(a)]
                             [static_cast<std::size_t>(b)])) {
        throw std::runtime_error(std::string("m6ref::detail::invert6: ") +
                                 who + ": non-finite inverse");
      }
    }
  }
  return inv;
}

/**
 * \brief Solve a 3x3 system `m x = rhs` by Gauss-Jordan with partial pivoting.
 *
 * \param m   The 3x3 system matrix.
 * \param rhs The right-hand side.
 * \param who The caller's name, for the message.
 * \return The solution.
 * \throws std::runtime_error On a singular system.
 */
inline Normal3 solve3(Matrix3 m, const Normal3& rhs, const char* who) {
  Normal3 b = rhs;
  for (int col = 0; col < 3; ++col) {
    int pivot = col;
    for (int r = col + 1; r < 3; ++r) {
      if (std::fabs(m[static_cast<std::size_t>(r)]
                     [static_cast<std::size_t>(col)]) >
          std::fabs(m[static_cast<std::size_t>(pivot)]
                     [static_cast<std::size_t>(col)])) {
        pivot = r;
      }
    }
    const double d = m[static_cast<std::size_t>(pivot)]
                      [static_cast<std::size_t>(col)];
    if (d == 0.0 || !std::isfinite(d)) {
      throw std::runtime_error(std::string("m6ref::detail::solve3: ") + who +
                              ": singular 3x3 (zero pivot in column " +
                              std::to_string(col) + ")");
    }
    if (pivot != col) {
      for (int c = 0; c < 3; ++c) {
        std::swap(m[static_cast<std::size_t>(pivot)]
                   [static_cast<std::size_t>(c)],
                  m[static_cast<std::size_t>(col)]
                   [static_cast<std::size_t>(c)]);
      }
      std::swap(b[static_cast<std::size_t>(pivot)],
                b[static_cast<std::size_t>(col)]);
    }
    for (int c = 0; c < 3; ++c) {
      m[static_cast<std::size_t>(col)][static_cast<std::size_t>(c)] /= d;
    }
    b[static_cast<std::size_t>(col)] /= d;
    for (int r = 0; r < 3; ++r) {
      if (r == col) {
        continue;
      }
      const double f = m[static_cast<std::size_t>(r)]
                        [static_cast<std::size_t>(col)];
      for (int c = 0; c < 3; ++c) {
        m[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] -=
            f * m[static_cast<std::size_t>(col)][static_cast<std::size_t>(c)];
      }
      b[static_cast<std::size_t>(r)] -=
          f * b[static_cast<std::size_t>(col)];
    }
  }
  return b;
}

/**
 * \brief The acoustic tensor of a PAIR stiffness: `D_ik = C_ijkl n_j n_l`.
 *
 * \param pair The pair matrix.
 * \param n    The unit normal (not renormalised here; callers pass a unit).
 * \return The 3x3 acoustic tensor.
 */
inline Matrix3 acoustic_tensor(const Matrix6& pair, const Normal3& n) {
  Matrix3 d{};
  for (int i = 0; i < 3; ++i) {
    for (int k = 0; k < 3; ++k) {
      double v = 0.0;
      for (int j = 0; j < 3; ++j) {
        for (int l = 0; l < 3; ++l) {
          v += pair[static_cast<std::size_t>(component(i, j))]
                   [static_cast<std::size_t>(component(k, l))] *
               n[static_cast<std::size_t>(j)] *
               n[static_cast<std::size_t>(l)];
        }
      }
      d[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] = v;
    }
  }
  return d;
}

/**
 * \brief The true stress of a PAIR stiffness on a true strain:
 *        `sigma_a = sum_b W_b C_ab eps_b`.
 *
 * \param pair The pair matrix.
 * \param eps  The strain in TRUE components.
 * \return The stress in TRUE components (stored-contractible).
 */
inline std::array<double, 6> contract_pair(const Matrix6& pair,
                                           const std::array<double, 6>& eps) {
  std::array<double, 6> sigma{};
  for (int a = 0; a < 6; ++a) {
    double v = 0.0;
    for (int b = 0; b < 6; ++b) {
      v += kPairWeight[static_cast<std::size_t>(b)] *
           pair[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] *
           eps[static_cast<std::size_t>(b)];
    }
    sigma[static_cast<std::size_t>(a)] = v;
  }
  return sigma;
}

/**
 * \brief The symmetric product `a (x)^s n = (a (x) n + n (x) a)/2`, true
 *        components.
 *
 * \param a The jump vector.
 * \param n The unit normal.
 * \return The six true components.
 */
inline std::array<double, 6> symmetric_product(const Normal3& a,
                                               const Normal3& n) {
  std::array<double, 6> s{};
  for (int q = 0; q < 6; ++q) {
    const int i = kPairIndex[static_cast<std::size_t>(q)][0];
    const int j = kPairIndex[static_cast<std::size_t>(q)][1];
    s[static_cast<std::size_t>(q)] =
        0.5 * (a[static_cast<std::size_t>(i)] *
                   n[static_cast<std::size_t>(j)] +
               n[static_cast<std::size_t>(i)] *
                   a[static_cast<std::size_t>(j)]);
  }
  return s;
}

/**
 * \brief The 4-tensor `I4s` components in the pair ordering.
 *
 * The pair entry is
 * \verbatim
 * 1/2 (d_ik d_jl + d_il d_jk)
 * \endverbatim
 * so `I4s` is the symmetrized identity on symmetric second-order tensors.
 *
 * \param a One component index.
 * \param b The other component index.
 * \return The pair entry.
 */
inline double i4s_pair(int a, int b) {
  const int i = kPairIndex[static_cast<std::size_t>(a)][0];
  const int j = kPairIndex[static_cast<std::size_t>(a)][1];
  const int k = kPairIndex[static_cast<std::size_t>(b)][0];
  const int l = kPairIndex[static_cast<std::size_t>(b)][1];
  double d = 0.0;
  if (i == k && j == l) {
    d += 0.5;
  }
  if (i == l && j == k) {
    d += 0.5;
  }
  return d;
}

/**
 * \brief The elasticity projector in MANDEL form.
 *
 * `P_ijkl = 1/2 (N_i d_jk N_l + N_i d_jl N_k + N_j d_ik N_l + N_j d_il N_k)
 * -/+ N_i N_j N_k N_l` with the sign given by `n4_sign`; `-1` is the correct
 * projector (`LaminateForm::Minus`), `+1` is the transcription trap.
 *
 * \param n       The unit normal.
 * \param n4_sign `-1.0` for the correct form, `+1.0` for the trap.
 * \return The Mandel matrix.
 */
inline Matrix6 projector_mandel(const Normal3& n, double n4_sign) {
  Matrix6 p{};
  auto delta = [](int i, int j) { return (i == j) ? 1.0 : 0.0; };
  for (int a = 0; a < 6; ++a) {
    const int i = kPairIndex[static_cast<std::size_t>(a)][0];
    const int j = kPairIndex[static_cast<std::size_t>(a)][1];
    for (int b = 0; b < 6; ++b) {
      const int k = kPairIndex[static_cast<std::size_t>(b)][0];
      const int l = kPairIndex[static_cast<std::size_t>(b)][1];
      const double ni = n[static_cast<std::size_t>(i)];
      const double nj = n[static_cast<std::size_t>(j)];
      const double nk = n[static_cast<std::size_t>(k)];
      const double nl = n[static_cast<std::size_t>(l)];
      double t = 0.5 * (ni * delta(j, k) * nl + ni * delta(j, l) * nk +
                        nj * delta(i, k) * nl + nj * delta(i, l) * nk);
      t += n4_sign * ni * nj * nk * nl;
      p[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] = t;
    }
  }
  return mandel_from_pair(p);
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Stiffness builders and the two laminate forms
// ---------------------------------------------------------------------------

/**
 * \brief Normalise a vector to a unit normal.
 *
 * \param v The vector (must be finite and nonzero).
 * \return The unit vector.
 * \throws std::invalid_argument On non-finite components or a zero vector.
 */
inline Normal3 unit_normal(const Normal3& v) {
  const double n2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  detail::require(std::isfinite(v[0]) && std::isfinite(v[1]) &&
                      std::isfinite(v[2]) && n2 > 0.0,
                  "unit_normal: requires a finite nonzero vector");
  const double norm = std::sqrt(n2);
  return {v[0] / norm, v[1] / norm, v[2] / norm};
}

/**
 * \brief The isotropic STORED stiffness, in the shared TFEL convention.
 *
 * `stored_ab = W_b (lam d_ij d_kl + mu (d_ik d_jl + d_il d_jk))`: the three
 * normal diagonals are `lam + 2 mu`, the normal off-diagonals `lam`, the shear
 * diagonals `2 mu`, everything else zero -- the same entries
 * `m5ref::detail::isotropic_entry` produces, so the M5 anchors and the M6
 * rules share one storage.
 *
 * \param lambda The first Lame coefficient.
 * \param mu     The shear modulus.
 * \return The stored 6x6.
 * \throws std::invalid_argument On non-finite input.
 */
inline Stiffness6 isotropic_stiffness(double lambda, double mu) {
  return detail::stored_from_pair(detail::isotropic_pair(lambda, mu));
}

/**
 * \brief The stiffness of a scalar (thermal) phase EMBEDDED as `lam I4s`.
 *
 * `C_pair = lam * I4s`, i.e. `C : eps = lam sym(eps)`; the stored shear
 * diagonal is `lam`. This is the embedding the scalar degeneration is ABOUT
 * (see the file header): it is the elastic problem whose only modulus is the
 * scalar one, and the check measures where it does and does not reproduce the
 * scalar laminate tensor.
 *
 * \param lambda The scalar conductivity (also the Lame coefficient).
 * \return The stored 6x6.
 */
inline Stiffness6 scalar_stiffness(double lambda) {
  detail::require(std::isfinite(lambda),
                  "scalar_stiffness: lambda must be finite");
  Matrix6 pair{};
  for (int a = 0; a < 6; ++a) {
    for (int b = 0; b < 6; ++b) {
      pair[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] =
          lambda * detail::i4s_pair(a, b);
    }
  }
  return detail::stored_from_pair(pair);
}

/**
 * \brief The rank-one laminate rule, DIRECT form (the design note section
 *        3.1's definition).
 *
 * The strains split as `eps_1 = <eps> + f2 (a (x)^s n)`,
 * `eps_2 = <eps> - f1 (a (x)^s n)` with `a` solving
 * `(f2 D(C_1) + f1 D(C_2)) a = ([C_2 - C_1] : <eps>) n`, and the effective
 * stress is `(f1 C_1 + f2 C_2) : <eps> + f1 f2 (C_1 - C_2) : (a (x)^s n)`.
 * Assembled one unit strain column at a time, exactly as written: the `+`
 * and `-` of the stress term and of the 3x3 right-hand side are OPPOSITE,
 * and reversing the stress term breaks the Backus anchors (the check pins
 * them).
 *
 * \param c1 Phase 1 (the `f1 = 1 - f2` phase) stored stiffness.
 * \param c2 Phase 2 (the `f2` phase) stored stiffness.
 * \param f2 The MEASURED volume fraction of phase 2, in `[0, 1]`.
 * \param n  The interface normal (normalised here if not unit).
 * \return The effective stiffness, STORED.
 * \throws std::invalid_argument On a non-finite or out-of-range fraction, or a
 *         singular 3x3 system.
 */
inline Stiffness6 laminate_direct(const Stiffness6& c1, const Stiffness6& c2,
                                  double f2, const Normal3& n) {
  detail::check_fraction(f2, "laminate_direct");
  const Normal3 unit = unit_normal(n);
  const double f1 = 1.0 - f2;
  const Matrix6 p1 = detail::pair_from_stored(c1);
  const Matrix6 p2 = detail::pair_from_stored(c2);
  const Matrix3 d1 = detail::acoustic_tensor(p1, unit);
  const Matrix3 d2 = detail::acoustic_tensor(p2, unit);
  Matrix3 system{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      system[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
          f2 * d1[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] +
          f1 * d2[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
    }
  }
  Matrix6 diff_pair{};
  Matrix6 neg_diff_pair{};
  for (int a = 0; a < 6; ++a) {
    for (int b = 0; b < 6; ++b) {
      diff_pair[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] =
          p2[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] -
          p1[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)];
      neg_diff_pair[static_cast<std::size_t>(a)]
                   [static_cast<std::size_t>(b)] =
          -diff_pair[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)];
    }
  }
  Stiffness6 out;
  for (int b = 0; b < 6; ++b) {
    std::array<double, 6> e{};
    e[static_cast<std::size_t>(b)] = 1.0;
    const std::array<double, 6> jump_stress =
        detail::contract_pair(diff_pair, e);
    Normal3 rhs{};
    for (int a = 0; a < 6; ++a) {
      const int i = detail::kPairIndex[static_cast<std::size_t>(a)][0];
      const int j = detail::kPairIndex[static_cast<std::size_t>(a)][1];
      if (i == j) {
        rhs[static_cast<std::size_t>(i)] +=
            jump_stress[static_cast<std::size_t>(a)] *
            unit[static_cast<std::size_t>(i)];
      } else {
        rhs[static_cast<std::size_t>(i)] +=
            jump_stress[static_cast<std::size_t>(a)] *
            unit[static_cast<std::size_t>(j)];
        rhs[static_cast<std::size_t>(j)] +=
            jump_stress[static_cast<std::size_t>(a)] *
            unit[static_cast<std::size_t>(i)];
      }
    }
    const Normal3 a_vec = detail::solve3(system, rhs, "laminate_direct");
    const std::array<double, 6> s = detail::symmetric_product(a_vec, unit);
    const std::array<double, 6> b1 = detail::contract_pair(p1, e);
    const std::array<double, 6> b2 = detail::contract_pair(p2, e);
    const std::array<double, 6> ds = detail::contract_pair(neg_diff_pair, s);
    for (int a = 0; a < 6; ++a) {
      out.at(a, b) = f1 * b1[static_cast<std::size_t>(a)] +
                     f2 * b2[static_cast<std::size_t>(a)] +
                     f1 * f2 * ds[static_cast<std::size_t>(a)];
    }
  }
  return out;
}

/**
 * \brief The lambda-regularised form (the design note section 3.1's
 *        independent path).
 *
 * `Q(C) = (P + lam (C - lam I)^-1)^-1`, `Q* = f1 Q(C_1) + f2 Q(C_2)`,
 * `C* = lam I + lam (Q*^-1 - P)^-1`, evaluated in Mandel and returned STORED.
 * The identity holds for every `lam` outside the phases' spectra; the choice
 * of `lam` is NOT part of the answer, and `check_m6_reference_math` asserts
 * that independence. `lambda_reference` produces a safe one.
 *
 * \param c1     Phase 1 stored stiffness.
 * \param c2     Phase 2 stored stiffness.
 * \param f2     The MEASURED volume fraction of phase 2, in `[0, 1]`.
 * \param n      The interface normal (normalised here if not unit).
 * \param lambda The regulariser (finite, separated from 0).
 * \param form   `Minus` for the correct projector; `Plus` is the trap only.
 * \return The effective stiffness, STORED.
 * \throws std::invalid_argument On a bad fraction or regulariser.
 * \throws std::runtime_error On a singular intermediate inverse.
 */
inline Stiffness6 laminate_lambda(const Stiffness6& c1, const Stiffness6& c2,
                                  double f2, const Normal3& n, double lambda,
                                  LaminateForm form = LaminateForm::Minus) {
  detail::check_fraction(f2, "laminate_lambda");
  detail::check_lambda(lambda, "laminate_lambda");
  const Normal3 unit = unit_normal(n);
  const double f1 = 1.0 - f2;
  const Matrix6 p = detail::projector_mandel(
      unit, form == LaminateForm::Minus ? -1.0 : 1.0);
  Matrix6 identity{};
  for (int i = 0; i < 6; ++i) {
    identity[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)] = 1.0;
  }
  const auto q_of = [&](const Stiffness6& c) {
    const Matrix6 cm = detail::mandel_from_pair(detail::pair_from_stored(c));
    Matrix6 shifted = cm;
    for (int i = 0; i < 6; ++i) {
      shifted[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)] -=
          lambda;
    }
    const Matrix6 inv = detail::invert6(shifted, "laminate_lambda (C - lam I)");
    Matrix6 inside = inv;
    for (int a = 0; a < 6; ++a) {
      for (int b = 0; b < 6; ++b) {
        inside[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] =
            p[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] +
            lambda * inv[static_cast<std::size_t>(a)]
                        [static_cast<std::size_t>(b)];
      }
    }
    return detail::invert6(inside, "laminate_lambda (P + lam inv)");
  };
  Matrix6 qstar{};
  const Matrix6 q1 = q_of(c1);
  const Matrix6 q2 = q_of(c2);
  for (int a = 0; a < 6; ++a) {
    for (int b = 0; b < 6; ++b) {
      qstar[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] =
          f1 * q1[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] +
          f2 * q2[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)];
    }
  }
  const Matrix6 qinv = detail::invert6(qstar, "laminate_lambda (Q* inverse)");
  Matrix6 bracket = qinv;
  for (int a = 0; a < 6; ++a) {
    for (int b = 0; b < 6; ++b) {
      bracket[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] -=
          p[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)];
    }
  }
  // C* = lam I + lam (Q*^-1 - P)^-1; evaluate the product before inverting by
  // writing (Q*^-1 - P)^-1 * lam = ((Q*^-1 - P) / lam)^-1, which keeps the
  // inversion on an O(1) matrix (the pair matrix's scale cancels).
  Matrix6 scaled = bracket;
  for (int a = 0; a < 6; ++a) {
    for (int b = 0; b < 6; ++b) {
      scaled[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] /=
          lambda;
    }
  }
  const Matrix6 inv_scaled =
      detail::invert6(scaled, "laminate_lambda (Q*^-1 - P)");
  Matrix6 result = inv_scaled;
  for (int a = 0; a < 6; ++a) {
    for (int b = 0; b < 6; ++b) {
      result[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] +=
          (a == b) ? lambda : 0.0;
    }
  }
  return detail::stored_from_pair(detail::pair_from_mandel(result));
}

/**
 * \brief A safe lambda-form regulariser for an isotropic phase pair.
 *
 * The four relevant eigenvalues are `{3 kappa_1, 2 mu_1, 3 kappa_2, 2 mu_2}`
 * with `kappa_i = lambda_i + 2 mu_i/3` (the Mandel spectrum of an isotropic
 * stiffness: one multiplicity-1 eigenvalue `3 kappa`, five of `2 mu`). The
 * returned value is the mean of the four plus `offset`, nudged by
 * `kLambdaNudge` until it is at least `kLambdaSeparation` from zero and from
 * every eigenvalue -- deterministic, so a check records one number.
 *
 * \param lambda1 Phase 1 first Lame coefficient.
 * \param mu1     Phase 1 shear modulus.
 * \param lambda2 Phase 2 first Lame coefficient.
 * \param mu2     Phase 2 shear modulus.
 * \param offset  The offset from the mean (default 0; the check sweeps it).
 * \return A regulariser safe for `laminate_lambda`.
 * \throws std::invalid_argument On non-finite input.
 * \throws std::runtime_error If no safe value is found (cannot happen for
 *         finite input; bounded search).
 */
inline double lambda_reference(double lambda1, double mu1, double lambda2,
                               double mu2, double offset = 0.0) {
  detail::require(std::isfinite(lambda1) && std::isfinite(mu1) &&
                      std::isfinite(lambda2) && std::isfinite(mu2) &&
                      std::isfinite(offset),
                  "lambda_reference: all inputs must be finite");
  const std::array<double, 4> eig = {
      3.0 * (lambda1 + 2.0 * mu1 / 3.0), 2.0 * mu1,
      3.0 * (lambda2 + 2.0 * mu2 / 3.0), 2.0 * mu2};
  double lambda = 0.25 * (eig[0] + eig[1] + eig[2] + eig[3]) + offset;
  auto safe = [&](double x) {
    if (std::fabs(x) < kLambdaSeparation) {
      return false;
    }
    for (double e : eig) {
      if (std::fabs(x - e) < kLambdaSeparation) {
        return false;
      }
    }
    return true;
  };
  for (int tries = 0; tries < 10000 && !safe(lambda); ++tries) {
    lambda += kLambdaNudge;
  }
  if (!safe(lambda)) {
    throw std::runtime_error(
        "m6ref::lambda_reference: no safe regulariser found");
  }
  return lambda;
}

/**
 * \brief The Backus (1962) closed forms in the NOTE's notation.
 *
 * The note (P18) uses Voigt indices 1..6 with **x3 the layer normal** and
 * **ENGINEERING shear strains** (a Voigt `C_66 = mu` multiplies
 * `gamma_12 = 2 eps_12`). The entries are the standard aligned-laminate
 * averages, written with the note's mean `<.>` over the two phases:
 *
 * \verbatim
 *   A = <1/(lam + 2 mu)>,  B = <lam/(lam + 2 mu)>,  Cc = <lam^2/(lam + 2 mu)>
 *   C_33 = 1/A                              (harmonic in lam + 2 mu)
 *   C_13 = C_23 = B/A                       (the coupled combination)
 *   C_11 = C_22 = B^2/A - Cc + <lam + 2 mu>
 *   C_12 = B^2/A - Cc + <lam>
 *   C_44 = C_55 = 1/<1/mu>                  (harmonic in mu, "across")
 *   C_66 = <mu>                             (arithmetic in mu, "along")
 * \endverbatim
 *
 * In this notation the layering axis is 3, so the "across" shears are the
 * `13`/`23` pair (Voigt 5/4) and the "along" shear is `12` (Voigt 6).
 *
 * \param lambda1 Phase 1 first Lame coefficient.
 * \param mu1     Phase 1 shear modulus.
 * \param lambda2 Phase 2 first Lame coefficient.
 * \param mu2     Phase 2 shear modulus.
 * \param f2      The MEASURED volume fraction of phase 2.
 * \return The 6x6 in the note's Voigt order with ENGINEERING shear entries.
 * \throws std::invalid_argument On a bad fraction.
 */
inline Matrix6 backus_voigt(double lambda1, double mu1, double lambda2,
                            double mu2, double f2) {
  detail::check_fraction(f2, "backus_voigt");
  const double f1 = 1.0 - f2;
  const double inv1 = 1.0 / (lambda1 + 2.0 * mu1);
  const double inv2 = 1.0 / (lambda2 + 2.0 * mu2);
  const double a = f1 * inv1 + f2 * inv2;
  const double b = f1 * lambda1 * inv1 + f2 * lambda2 * inv2;
  const double cc = f1 * lambda1 * lambda1 * inv1 +
                    f2 * lambda2 * lambda2 * inv2;
  const double lam_bar = f1 * lambda1 + f2 * lambda2;
  const double l2m_bar = f1 * (lambda1 + 2.0 * mu1) +
                         f2 * (lambda2 + 2.0 * mu2);
  const double mu_series = 1.0 / (f1 / mu1 + f2 / mu2);
  const double mu_bar = f1 * mu1 + f2 * mu2;
  Matrix6 c{};
  c[1][1] = b * b / a - cc + l2m_bar;  // Voigt 2 (x1) -- <lam + 2mu> branch
  c[0][0] = c[1][1];                   // Voigt 1
  c[2][2] = 1.0 / a;                   // Voigt 3 (normal)
  c[0][1] = c[1][0] = b * b / a - cc + lam_bar;  // Voigt 12
  c[0][2] = c[2][0] = b / a;                     // Voigt 13
  c[1][2] = c[2][1] = b / a;                     // Voigt 23
  c[3][3] = mu_series;                 // Voigt 4 (23), engineering shear
  c[4][4] = mu_series;                 // Voigt 5 (13)
  c[5][5] = mu_bar;                    // Voigt 6 (12), arithmetic along
  return c;
}

/**
 * \brief The Backus closed form mapped into the file's TFEL stored frame.
 *
 * The mapping (the note's `x3` is the layering axis; the file's is `x`):
 *
 * \verbatim
 *   note 3 -> xx (0)     note 1 -> yy (1)      note 2 -> zz (2)
 *   note 4 = 23 -> xz (4)   note 5 = 13 -> xy (3)   note 6 = 12 -> yz (5)
 * \endverbatim
 *
 * (the shear map follows the coordinate map: `23` is `(z, x)`, `13` is
 * `(y, x)`, `12` is `(y, z)`). The ENGINEERING-to-TRUE shear conversion
 * multiplies each shear diagonal by 2 (the stored `C_1212` of an isotropic
 * phase is `2 mu`), which is the one place the two conventions meet.
 *
 * \param lambda1 Phase 1 first Lame coefficient.
 * \param mu1     Phase 1 shear modulus.
 * \param lambda2 Phase 2 first Lame coefficient.
 * \param mu2     Phase 2 shear modulus.
 * \param f2      The MEASURED volume fraction of phase 2.
 * \return The stored 6x6 in the TFEL frame of `m5ref::Stiffness6`.
 */
inline Stiffness6 backus_x1(double lambda1, double mu1, double lambda2,
                            double mu2, double f2) {
  const Matrix6 v = backus_voigt(lambda1, mu1, lambda2, mu2, f2);
  Stiffness6 s;
  s.at(kCompXX, kCompXX) = v[2][2];
  s.at(kCompYY, kCompYY) = v[0][0];
  s.at(kCompZZ, kCompZZ) = v[1][1];
  s.at(kCompXX, kCompYY) = v[2][0];
  s.at(kCompYY, kCompXX) = v[0][2];
  s.at(kCompXX, kCompZZ) = v[2][1];
  s.at(kCompZZ, kCompXX) = v[1][2];
  s.at(kCompYY, kCompZZ) = v[0][1];
  s.at(kCompZZ, kCompYY) = v[1][0];
  s.at(kCompXY, kCompXY) = 2.0 * v[4][4];
  s.at(kCompXZ, kCompXZ) = 2.0 * v[3][3];
  s.at(kCompYZ, kCompYZ) = 2.0 * v[5][5];
  return s;
}

// ---------------------------------------------------------------------------
// The scalar degeneration
// ---------------------------------------------------------------------------

/**
 * \brief The exact scalar laminate tensor `lam_h N + lam_a (I - N)`.
 *
 * `lam_h = 1/<1/lam>` (harmonic, across the interface) and
 * `lam_a = <lam>` (arithmetic, along it), the design note section 3.1's
 * formula. This is the thermal check's reference.
 *
 * \param lambda1 Phase 1 conductivity.
 * \param lambda2 Phase 2 conductivity.
 * \param f2      The MEASURED phase-2 fraction, in `[0, 1]`.
 * \param n       The interface normal (normalised here if not unit).
 * \return The 3x3 conductivity tensor.
 * \throws std::invalid_argument On a bad fraction or a non-positive
 *         conductivity.
 */
inline Matrix3 scalar_laminate_tensor(double lambda1, double lambda2,
                                      double f2, const Normal3& n) {
  detail::check_fraction(f2, "scalar_laminate_tensor");
  detail::require(std::isfinite(lambda1) && std::isfinite(lambda2) &&
                      lambda1 > 0.0 && lambda2 > 0.0,
                  "scalar_laminate_tensor: conductivities must be finite and "
                  "positive");
  const Normal3 u = unit_normal(n);
  const double f1 = 1.0 - f2;
  const double lam_h = 1.0 / (f1 / lambda1 + f2 / lambda2);
  const double lam_a = f1 * lambda1 + f2 * lambda2;
  Matrix3 t{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      const double ni = u[static_cast<std::size_t>(i)];
      const double nj = u[static_cast<std::size_t>(j)];
      t[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
          lam_h * ni * nj + lam_a * ((i == j ? 1.0 : 0.0) - ni * nj);
    }
  }
  return t;
}

/**
 * \brief The scalar laminate rule by its own 3x3 jump solve -- the
 *        INDEPENDENT transcription of the scalar degeneration.
 *
 * The scalar problem's jump vector is `a_vec = a n` with the scalar `a` from
 * normal-flux continuity `lam_1 (E + f2 a n).n = lam_2 (E - f1 a n).n`, i.e.
 * `(f2 lam_1 + f1 lam_2) a_vec = (lam_2 - lam_1)(E.n) n`, and
 * `<q> = lam_a E + f1 f2 (lam_1 - lam_2) a_vec`. Assembled over the three unit
 * vector loads `e_b`, this returns the 3x3 tensor whose columns are the mean
 * fluxes.
 *
 * NOTE the structural difference from `laminate_direct`: the scalar rule
 * contracts `a_vec` DIRECTLY into the flux (a vector equation), where the
 * elastic rule symmetrises `a (x) n` (a tensor equation). That difference is
 * exactly why the elastic rule does not degenerate to this tensor; see the
 * file header.
 *
 * \param lambda1 Phase 1 conductivity.
 * \param lambda2 Phase 2 conductivity.
 * \param f2      The MEASURED phase-2 fraction, in `[0, 1]`.
 * \param n       The interface normal (normalised here if not unit).
 * \return The 3x3 conductivity tensor, columns = unit loads.
 * \throws std::invalid_argument On a bad fraction or non-positive
 *         conductivity.
 */
inline Matrix3 scalar_laminate_direct(double lambda1, double lambda2,
                                      double f2, const Normal3& n) {
  detail::check_fraction(f2, "scalar_laminate_direct");
  detail::require(std::isfinite(lambda1) && std::isfinite(lambda2) &&
                      lambda1 > 0.0 && lambda2 > 0.0,
                  "scalar_laminate_direct: conductivities must be finite and "
                  "positive");
  const Normal3 u = unit_normal(n);
  const double f1 = 1.0 - f2;
  const double lam_a = f1 * lambda1 + f2 * lambda2;
  const double system = f2 * lambda1 + f1 * lambda2;
  Matrix3 t{};
  for (int b = 0; b < 3; ++b) {
    Normal3 e{};
    e[static_cast<std::size_t>(b)] = 1.0;
    double e_dot_n = 0.0;
    for (int i = 0; i < 3; ++i) {
      e_dot_n += e[static_cast<std::size_t>(i)] *
                 u[static_cast<std::size_t>(i)];
    }
    Normal3 q{};
    for (int i = 0; i < 3; ++i) {
      const double a_i =
          (lambda2 - lambda1) * e_dot_n * u[static_cast<std::size_t>(i)] /
          system;
      q[static_cast<std::size_t>(i)] =
          lam_a * e[static_cast<std::size_t>(i)] +
          f1 * f2 * (lambda1 - lambda2) * a_i;
    }
    for (int i = 0; i < 3; ++i) {
      t[static_cast<std::size_t>(i)][static_cast<std::size_t>(b)] =
          q[static_cast<std::size_t>(i)];
    }
  }
  return t;
}

// ---------------------------------------------------------------------------
// The scalar rules and the 1D reduction
// ---------------------------------------------------------------------------

/**
 * \brief The four scalar `phi -> lambda(x)` maps of the design note section
 *        3.2 (D3), reproduced with the production semantics.
 *
 * `Threshold` is `f > 0.5`; `HInterpolation` the Moelans quintic
 * `h = f^3 (6 f^2 - 15 f + 10)`; `ReussMixture` `1/(f/lam_2 +
 * (1-f)/lam_1)`; `VoigtMixture` `f lam_2 + (1-f) lam_1`. The laminate-scalar
 * (anisotropic) rule is NOT in this enum: it is the tensor, the scalar problem
 * cannot express it, and the design note's D5 records why. The enum is
 * transcribed independently of `alouette::homogenization::composite::
 * ScalarMap` so the reference does not mirror the production code it checks.
 */
enum class ScalarRule {
  /// `f > 0.5 ? lam_2 : lam_1` -- the plan's baseline.
  Threshold,
  /// The quintic smoothstep interpolation.
  HInterpolation,
  /// The harmonic (series) mixture.
  ReussMixture,
  /// The arithmetic (parallel) mixture.
  VoigtMixture
};

/**
 * \brief The Moelans quintic `h(f) = f^3 (6 f^2 - 15 f + 10)`.
 *
 * `h(0) = 0`, `h(1) = 1`, `h'(0) = h'(1) = 0`; the house's own property
 * interpolation (`ThermalPhaseField`'s `alpha(phi)`).
 *
 * \param f The phase-2 fraction, in `[0, 1]`.
 * \return `h(f)`.
 */
inline double quintic_weight(double f) {
  return f * f * f * (6.0 * f * f - 15.0 * f + 10.0);
}

/**
 * \brief Evaluate one scalar rule at a fraction.
 *
 * The pure fractions are the EXACT phases (`f <= 0` returns `lambda1`,
 * `f >= 1` returns `lambda2`) before any mixture arithmetic, so a pure voxel
 * never carries a reciprocal's roundoff -- the production pure-phase rule.
 *
 * \param rule    The map.
 * \param f       The phase-2 LEVER fraction, in `[0, 1]`.
 * \param lambda1 Phase 1 property.
 * \param lambda2 Phase 2 property.
 * \return The mapped property.
 * \throws std::invalid_argument On a non-finite fraction or property.
 */
inline double scalar_rule_value(ScalarRule rule, double f, double lambda1,
                                double lambda2) {
  detail::require(std::isfinite(f) && std::isfinite(lambda1) &&
                      std::isfinite(lambda2),
                  "scalar_rule_value: f and the properties must be finite");
  if (f <= 0.0) {
    return lambda1;
  }
  if (f >= 1.0) {
    return lambda2;
  }
  switch (rule) {
    case ScalarRule::Threshold:
      return (f > 0.5) ? lambda2 : lambda1;
    case ScalarRule::HInterpolation: {
      const double h = quintic_weight(f);
      return (1.0 - h) * lambda1 + h * lambda2;
    }
    case ScalarRule::ReussMixture:
      return 1.0 / (f / lambda2 + (1.0 - f) / lambda1);
    case ScalarRule::VoigtMixture:
      return f * lambda2 + (1.0 - f) * lambda1;
  }
  throw std::invalid_argument("m6ref::scalar_rule_value: unknown rule");
}

/**
 * \brief A one-parameter fraction profile through a band.
 *
 * `f(t) = mean + first cos(2 pi t) + second cos(4 pi t)`. The tinyprofiles are
 * analytic and periodic, so the midpoint rule is spectrally accurate on them
 * (measured: exact to roundoff at 64 points for the pinned profile).
 */
struct FractionProfile {
  /// The volume mean of the profile.
  double mean = 0.3;
  /// The first-harmonic amplitude.
  double first = 0.12;
  /// The second-harmonic amplitude.
  double second = 0.0;

  /**
   * \brief Evaluate the profile.
   * \param t The tilted coordinate, in `[0, 1)`.
   * \return `f(t)`, in `[0, 1]` for the pinned profiles (validated at build).
   */
  double at(double t) const {
    return mean + first * std::cos(kTwoPi * t) +
           second * std::cos(2.0 * kTwoPi * t);
  }
};

/**
 * \brief The PINNED 1D fixture profile: `0.3 + 0.12 cos(2 pi t)`.
 *
 * One-sided by construction (`f` in [0.18, 0.42], always below the threshold's
 * 0.5), which is what makes the threshold's staircase bias visible; a
 * SYMMETRIC profile makes the threshold exact on the series response (see the
 * file header). The mean 0.3 is the `m6.scalar_maps` leg-b fraction.
 *
 * \return The pinned profile.
 */
inline FractionProfile pinned_fraction_profile() { return FractionProfile{}; }

/**
 * \brief The SYMMETRIC profile `0.5 + 0.25 cos(2 pi t)`.
 *
 * Kept as the measured NEGATIVE control of the pinned choice: on it the
 * threshold map reproduces the sharp series response to 4.2e-14 (and the
 * parallel one exactly), because `p = f_bar = 1/2` is the staircase's own
 * mean. The check asserts that degeneracy so the one-sided fixture's teeth
 * are provably not an accident of the arithmetic.
 *
 * \return The symmetric profile.
 */
inline FractionProfile symmetric_fraction_profile() {
  FractionProfile p;
  p.mean = 0.5;
  p.first = 0.25;
  p.second = 0.0;
  return p;
}

/**
 * \brief The two responses of a sharp scalar laminate at a fraction.
 *
 * `normal` is the series (harmonic) value `1/(f2/lam_2 + f1/lam_1)`;
 * `tangential` the arithmetic `f1 lam_1 + f2 lam_2`.
 */
struct SharpScalarLaminate {
  /// The normal (series) response.
  double normal = 0.0;
  /// The tangential (arithmetic) response.
  double tangential = 0.0;
};

/**
 * \brief The exact sharp-laminate responses at a fraction.
 *
 * \param lambda1 Phase 1 conductivity.
 * \param lambda2 Phase 2 conductivity.
 * \param f2      The phase-2 fraction (the profile's MEAN at a check's call
 *                site).
 * \return The normal and tangential responses.
 * \throws std::invalid_argument On a bad fraction or non-positive
 *         conductivities.
 */
inline SharpScalarLaminate sharp_scalar_laminate(double lambda1,
                                                 double lambda2, double f2) {
  detail::check_fraction(f2, "sharp_scalar_laminate");
  detail::require(lambda1 > 0.0 && lambda2 > 0.0,
                  "sharp_scalar_laminate: conductivities must be positive");
  SharpScalarLaminate out;
  out.normal = 1.0 / ((1.0 - f2) / lambda1 + f2 / lambda2);
  out.tangential = (1.0 - f2) * lambda1 + f2 * lambda2;
  return out;
}

/**
 * \brief The two 1D responses of a map through a fraction profile.
 *
 * `series = 1 / <1/lam(x)>` (the load along the normal) and
 * `parallel = <lam(x)>` (the load along the layers), evaluated by the
 * midpoint rule at `points` points -- which IS the periodic quadrature of a
 * tilted field (see `tilt_coordinate`).
 */
struct OneDResponses {
  /// `1 / <1/lam>` over the profile.
  double series = 0.0;
  /// `<lam>` over the profile.
  double parallel = 0.0;
};

/**
 * \brief Evaluate a map's two 1D responses through a profile.
 *
 * \param rule     The scalar map.
 * \param profile  The fraction profile.
 * \param lambda1  Phase 1 conductivity.
 * \param lambda2  Phase 2 conductivity.
 * \param points   The midpoint-rule point count (the check's resolution, or a
 *                 multiple of it); at least 2.
 * \param offset   The profile's coordinate offset (default 0; a non-zero
 *                 value shifts the quadrature, which the exact identities are
 *                 invariant to and the biased maps are not -- the check uses
 *                 it to prove the bias is not a quadrature artifact).
 * \return The series and parallel responses.
 * \throws std::invalid_argument On a point count below 2 or a non-finite
 *         property.
 */
inline OneDResponses one_d_responses(ScalarRule rule,
                                     const FractionProfile& profile,
                                     double lambda1, double lambda2,
                                     int points = kQuadraturePoints,
                                     double offset = 0.0) {
  detail::require(points >= 2,
                  "one_d_responses: points must be at least 2");
  detail::require(std::isfinite(lambda1) && std::isfinite(lambda2),
                  "one_d_responses: properties must be finite");
  double sum = 0.0;
  double sum_inv = 0.0;
  for (int m = 0; m < points; ++m) {
    const double t = (static_cast<double>(m) + 0.5) /
                         static_cast<double>(points) +
                     offset;
    double tt = t - std::floor(t);
    const double f = profile.at(tt);
    detail::require(std::isfinite(f) && f >= 0.0 && f <= 1.0,
                    "one_d_responses: the profile left [0, 1] at t = " +
                        std::to_string(tt));
    const double v = scalar_rule_value(rule, f, lambda1, lambda2);
    detail::require(std::isfinite(v) && v != 0.0,
                    "one_d_responses: a mapped value is non-finite or zero");
    sum += v;
    sum_inv += 1.0 / v;
  }
  OneDResponses out;
  out.series = 1.0 / (sum_inv / static_cast<double>(points));
  out.parallel = sum / static_cast<double>(points);
  return out;
}

/**
 * \brief The tilted coordinate of a periodic tilted-laminate fixture.
 *
 * `t = frac((p (i + 1/2) + q (j + 1/2)) / n)`. With `n` the (square) lateral
 * extent and `gcd(p, q, n) = 1`, `p + q` odd, the global box takes exactly
 * the `n` midpoint values `(k + 1/2)/n`, each `n` times -- so the volume mean
 * of any function of `t` IS the `n`-point midpoint rule, and the 1D reduction
 * above is the fixture's exact reference (see the file header).
 *
 * \param p The x tilt numerator (nonzero integer).
 * \param q The y tilt numerator (nonzero integer).
 * \param i The GLOBAL x index.
 * \param j The GLOBAL y index.
 * \param n The square box extent.
 * \return `t`, in `[0, 1)`.
 * \throws std::invalid_argument On a non-positive extent or `p = q = 0`.
 */
inline double tilt_coordinate(int p, int q, int i, int j, int n) {
  detail::require(n > 0, "tilt_coordinate: n must be positive");
  detail::require(p != 0 || q != 0,
                  "tilt_coordinate: the tilt (p, q) must be nonzero");
  const double raw = (static_cast<double>(p) *
                          (static_cast<double>(i) + 0.5) +
                      static_cast<double>(q) *
                          (static_cast<double>(j) + 0.5)) /
                     static_cast<double>(n);
  return raw - std::floor(raw);
}

// ---------------------------------------------------------------------------
// The contrast-degeneracy record (design note section 3.5)
// ---------------------------------------------------------------------------

/// The contrast class of a phase pair, after the design note section 3.5 and
/// P11/P16/P17: the laminate is for FINITE contrast; at the degenerate ends
/// the literature's rule selection is Voigt for voids and Reuss for rigid
/// inclusions.
enum class ContrastClass {
  /// Finite contrast: the laminate rule is the literature's choice.
  Finite,
  /// A void-like phase (`ratio < 1/kContrastFiniteCeiling`).
  VoidLike,
  /// A rigid-like phase (`ratio > kContrastFiniteCeiling`).
  RigidLike
};

/// The rule selection the contrast class carries. RECORDED, never applied:
/// the design note's section 3.5 requirement is an explicit, named choice by
/// the caller, so `classify_*` reports this and every consumer must audit
/// with it rather than switch rules silently.
enum class RuleSelection {
  /// The laminate rule (finite contrast).
  Laminate,
  /// The Voigt (arithmetic) composite (void-like second phase).
  Voigt,
  /// The Reuss (harmonic) composite (rigid-like second phase).
  Reuss
};

/**
 * \brief The contrast record of a phase pair.
 *
 * `ratio = scale_2 / scale_1` with phase 1 as the MATRIX (the reference
 * phase): `scale = lambda + 2 mu` for an elastic pair (the plane-wave
 * modulus) and `scale = lambda` for a scalar pair.
 */
struct ContrastRecord {
  /// The class.
  ContrastClass classification = ContrastClass::Finite;
  /// The rule selection the class carries (the literature's, recorded).
  RuleSelection rule = RuleSelection::Laminate;
  /// The directional contrast `scale_2 / scale_1` that produced the class.
  double ratio = 0.0;
  /// A stable label: `"finite"`, `"void-like"` or `"rigid-like"`.
  const char* label = "finite";
};

namespace detail {

/**
 * \brief Turn a scale ratio into a record.
 *
 * \param ratio The directional contrast `scale_2 / scale_1`.
 * \return The record.
 */
inline ContrastRecord contrast_from_ratio(double ratio) {
  ContrastRecord rec;
  rec.ratio = ratio;
  if (ratio > kContrastFiniteCeiling) {
    rec.classification = ContrastClass::RigidLike;
    rec.rule = RuleSelection::Reuss;
    rec.label = "rigid-like";
  } else if (ratio < 1.0 / kContrastFiniteCeiling) {
    rec.classification = ContrastClass::VoidLike;
    rec.rule = RuleSelection::Voigt;
    rec.label = "void-like";
  } else {
    rec.classification = ContrastClass::Finite;
    rec.rule = RuleSelection::Laminate;
    rec.label = "finite";
  }
  return rec;
}

}  // namespace detail

/**
 * \brief Classify a scalar phase pair's contrast (phase 1 = the matrix).
 *
 * \param lambda1 The matrix (phase 1) conductivity.
 * \param lambda2 The inclusion (phase 2) conductivity.
 * \return The record.
 * \throws std::invalid_argument On non-finite or non-positive conductivities.
 */
inline ContrastRecord classify_scalar_pair(double lambda1, double lambda2) {
  detail::require(std::isfinite(lambda1) && std::isfinite(lambda2) &&
                      lambda1 > 0.0 && lambda2 > 0.0,
                  "classify_scalar_pair: conductivities must be finite and "
                  "positive");
  return detail::contrast_from_ratio(lambda2 / lambda1);
}

/**
 * \brief Classify an elastic phase pair's contrast (phase 1 = the matrix).
 *
 * The scale is `lambda + 2 mu` (the plane-wave modulus), positive for every
 * stable isotropic phase.
 *
 * \param lambda1 Phase 1 first Lame coefficient.
 * \param mu1     Phase 1 shear modulus.
 * \param lambda2 Phase 2 first Lame coefficient.
 * \param mu2     Phase 2 shear modulus.
 * \return The record.
 * \throws std::invalid_argument On a non-finite pair or a non-positive scale.
 */
inline ContrastRecord classify_phase_pair(double lambda1, double mu1,
                                          double lambda2, double mu2) {
  detail::require(std::isfinite(lambda1) && std::isfinite(mu1) &&
                      std::isfinite(lambda2) && std::isfinite(mu2),
                  "classify_phase_pair: moduli must be finite");
  const double s1 = lambda1 + 2.0 * mu1;
  const double s2 = lambda2 + 2.0 * mu2;
  detail::require(s1 > 0.0 && s2 > 0.0,
                  "classify_phase_pair: lambda + 2 mu must be positive for "
                  "both phases");
  return detail::contrast_from_ratio(s2 / s1);
}

// ---------------------------------------------------------------------------
// The fixtures
// ---------------------------------------------------------------------------

/**
 * \brief The GLOBAL origin of a field's local slab.
 *
 * A fixture is built over the GLOBAL box and copied into a field's own
 * (local-slab) storage by `fill_phi`; this offset says where the slab starts.
 * `{0, 0, 0}` is the serial frame (np = 1).
 */
struct SlabOffset {
  /// The global x index of the slab's first voxel.
  int ox0 = 0;
  /// The global y index of the slab's first voxel.
  int oy0 = 0;
  /// The global z index of the slab's first voxel.
  int oz0 = 0;
};

/**
 * \brief A global-box fixture payload: the field a check copies into its slab.
 *
 * Values are stored C-order over the GLOBAL box (`i + nx (j + ny k)`), the
 * same layout as `alouette::Field` storage, so `fill_phi` is a copy. Keeping
 * the payload independent of `alouette::Field` is deliberate: the reference
 * math can be checked without constructing a Field (and therefore without
 * linking the core library), which is what lets the self-check run in a
 * header-only scratch build.
 */
struct FixtureField {
  /// The global x extent.
  int nx = 0;
  /// The global y extent.
  int ny = 0;
  /// The global z extent (1 for a 2D fixture).
  int nz = 1;
  /// The payload, `i + nx (j + ny k)`.
  std::vector<double> values;

  /**
   * \brief The number of voxels.
   * \return `nx * ny * nz` as stored.
   */
  std::size_t size() const { return values.size(); }

  /**
   * \brief Read one GLOBAL voxel.
   * \param i The global x index.
   * \param j The global y index.
   * \param k The global z index.
   * \return The value.
   * \throws std::out_of_range On an index outside the box, or a payload whose
   *         length disagrees with the declared extents (a hand-built field).
   */
  double at(int i, int j, int k = 0) const {
    if (i < 0 || i >= nx || j < 0 || j >= ny || k < 0 || k >= nz) {
      throw std::out_of_range(
          "m6ref::FixtureField::at: index outside the global box");
    }
    if (values.size() != static_cast<std::size_t>(nx) *
                              static_cast<std::size_t>(ny) *
                              static_cast<std::size_t>(nz)) {
      throw std::out_of_range(
          "m6ref::FixtureField::at: payload length disagrees with the "
          "declared extents");
    }
    const std::size_t idx =
        static_cast<std::size_t>(i) +
        static_cast<std::size_t>(nx) *
            (static_cast<std::size_t>(j) +
             static_cast<std::size_t>(ny) * static_cast<std::size_t>(k));
    return values[idx];
  }

  /**
   * \brief The arithmetic mean of the payload.
   * \return The mean, or 0 for an empty field.
   */
  double mean() const {
    double sum = 0.0;
    for (double v : values) {
      sum += v;
    }
    return values.empty() ? 0.0
                          : sum / static_cast<double>(values.size());
  }
};

/**
 * \brief Copy a global fixture payload into a field's local slab.
 *
 * The ONLY bridge from the payloads above to `alouette::Field`: a straight
 * copy at the given global origin, with the slab's extent checked against the
 * payload's box so a mismatched offset is a named refusal, not a shifted
 * fixture (the M2 global-index bug class).
 *
 * \param phi    OUT: the field (the solver's own local slab).
 * \param source The global payload.
 * \param offset The slab's GLOBAL origin.
 * \throws std::invalid_argument If the slab plus offset does not fit the
 *         payload's box.
 */
inline void fill_phi(alouette::Field<double>& phi, const FixtureField& source,
                     const SlabOffset& offset = SlabOffset{}) {
  const int lx = phi.extent(0);
  const int ly = phi.extent(1);
  const int lz = phi.extent(2);
  detail::require(offset.ox0 >= 0 && offset.oy0 >= 0 && offset.oz0 >= 0 &&
                      offset.ox0 + lx <= source.nx &&
                      offset.oy0 + ly <= source.ny &&
                      offset.oz0 + lz <= source.nz,
                  "fill_phi: the slab plus its offset does not fit the "
                  "fixture's global box");
  for (int k = 0; k < lz; ++k) {
    for (int j = 0; j < ly; ++j) {
      for (int i = 0; i < lx; ++i) {
        phi.host(i, j, k) = source.at(offset.ox0 + i, offset.oy0 + j,
                                      offset.oz0 + k);
      }
    }
  }
}

/**
 * \brief The coexistence compositions of a two-phase fixture.
 *
 * The design note's R1: a fixture is parameterized by its WELLS, never by the
 * raw `[0, 1]` range, because the check's own models have wells at +-1
 * (`spinodal_ch.json`) and 0.3/0.7 (`pfhub_bm1.json`). The defaults are the
 * BM1 pair.
 */
struct KnownWells {
  /// The phase-1 (lower) well.
  double c1 = 0.3;
  /// The phase-2 (upper) well.
  double c2 = 0.7;

  /**
   * \brief The midpoint `(c1 + c2)/2`, the nearest-well split.
   * \return The midpoint.
   */
  double midpoint() const { return 0.5 * (c1 + c2); }
  /**
   * \brief The well span `c2 - c1`.
   * \return The span.
   */
  double span() const { return c2 - c1; }
};

namespace detail {

/**
 * \brief Validate a well pair: finite and strictly ordered.
 *
 * \param w   The pair.
 * \param who The caller's name, for the message.
 */
inline void check_wells(const KnownWells& w, const char* who) {
  require(std::isfinite(w.c1) && std::isfinite(w.c2) && w.c1 < w.c2,
          std::string(who) + ": the wells must be finite with c1 < c2");
}

}  // namespace detail

/**
 * \brief Whether a value is an INTERFACE (band) value: strictly between the
 *        wells.
 *
 * The design note's D2 band definition, transcribed: `c1 < phi < c2`, strict.
 * Pure-phase voxels are everything else and need no normal.
 *
 * \param phi   The field value.
 * \param wells The coexistence pair.
 * \return `true` inside the open band.
 */
inline bool is_band(double phi, const KnownWells& wells) {
  detail::check_wells(wells, "is_band");
  return phi > wells.c1 && phi < wells.c2;
}

/**
 * \brief The lever-rule fraction `f2 = (phi - c1)/(c2 - c1)`.
 *
 * Exact for the symmetric double well whose wells ARE the binodal
 * compositions (the design note's stated assumption); the `(0, 1)` pair is
 * the special case.
 *
 * \param phi   The field value.
 * \param wells The coexistence pair.
 * \return The phase-2 fraction (outside `[0, 1]` outside the band, by
 *         construction).
 */
inline double lever_fraction(double phi, const KnownWells& wells) {
  detail::check_wells(wells, "lever_fraction");
  return (phi - wells.c1) / wells.span();
}

/**
 * \brief The nearest well's phase, with the production TIE RULE.
 *
 * `phi > midpoint` is phase 2, everything else phase 1: the exact midpoint
 * TIE resolves to the LOWER well (phase 1), a stated production decision
 * (design note R7/D2), pinned by the planted-crest fixture.
 *
 * \param phi   The field value.
 * \param wells The coexistence pair.
 * \return 1 or 2.
 */
inline int nearest_well_phase(double phi, const KnownWells& wells) {
  detail::check_wells(wells, "nearest_well_phase");
  return (phi > wells.midpoint()) ? 2 : 1;
}

// ---------------------------------------------------------------------------
// The known-wells ramp
// ---------------------------------------------------------------------------

/**
 * \brief The specification of the known-wells ramp.
 *
 * `phi = lo + (hi - lo) (i + 1/2)/nx`, constant in y and z. The default
 * (`lo = 0.1`, `hi = 0.9`, wells 0.3/0.7, 64x64) puts exactly 16 columns
 * below c1, 32 inside the band and 16 above c2, i.e. the pinned measured
 * counts 1024 / 2048 / 1024.
 */
struct RampSpec {
  /// The global x extent.
  int nx = 64;
  /// The global y extent.
  int ny = 64;
  /// The global z extent (1 for the 2D check).
  int nz = 1;
  /// The value at the left edge.
  double lo = 0.1;
  /// The value at the right edge.
  double hi = 0.9;
  /// The coexistence pair.
  KnownWells wells{};
};

/**
 * \brief The known-wells ramp, with its MEASURED band and phase counts.
 *
 * The design note's `m6.normal_spectral` leg (i): the analytic band must be
 * exactly the `(c1, c2)` voxels and the lever rule must hold at a swept set.
 * The ramp is NOT periodic along x, so it is a BAND/LEVER fixture only: it
 * carries no normal reference (the tanh and circle fixtures do), and that is
 * stated rather than left for a check to discover.
 */
struct RampFixture {
  /// The global payload.
  FixtureField field;
  /// The coexistence pair.
  KnownWells wells;
  /// The number of band voxels (strict `c1 < phi < c2`).
  long long band_count = 0;
  /// The number of voxels with `phi <= c1`.
  long long count1 = 0;
  /// The number of voxels with `phi >= c2`.
  long long count2 = 0;
  /// The measured phase-1 fraction of the PURE voxels plus band (see below).
  double f1 = 0.0;
  /// The measured phase-2 fraction of the PURE voxels plus band (see below).
  double f2 = 0.0;

  /**
   * \brief The lever fraction at a global voxel.
   * \param i The global x index.
   * \param j The global y index.
   * \param k The global z index.
   * \return `(phi - c1)/(c2 - c1)`.
   */
  double lever_at(int i, int j, int k = 0) const {
    return lever_fraction(field.at(i, j, k), wells);
  }
};

/**
 * \brief Build the known-wells ramp.
 *
 * \param spec The specification.
 * \return The payload and the measured counts; `f1`/`f2` are the PURE-voxel
 *         fractions (the threshold map's own bookkeeping: the ramp's band
 *         voxels are counted separately by `band_count`, and the design
 *         note's threshold envelope uses the pure counts).
 * \throws std::invalid_argument On a non-positive extent, `lo >= hi`, a bad
 *         well pair, or a value outside `[0, 1]`.
 */
inline RampFixture make_known_wells_ramp(const RampSpec& spec = RampSpec{}) {
  detail::require(spec.nx > 0 && spec.ny > 0 && spec.nz > 0,
                  "make_known_wells_ramp: extents must be positive");
  detail::check_wells(spec.wells, "make_known_wells_ramp");
  detail::require(std::isfinite(spec.lo) && std::isfinite(spec.hi) &&
                      spec.lo < spec.hi && spec.lo >= 0.0 && spec.hi <= 1.0,
                  "make_known_wells_ramp: requires 0 <= lo < hi <= 1");
  RampFixture out;
  out.wells = spec.wells;
  out.field.nx = spec.nx;
  out.field.ny = spec.ny;
  out.field.nz = spec.nz;
  out.field.values.resize(static_cast<std::size_t>(spec.nx) *
                          static_cast<std::size_t>(spec.ny) *
                          static_cast<std::size_t>(spec.nz));
  for (int k = 0; k < spec.nz; ++k) {
    for (int j = 0; j < spec.ny; ++j) {
      for (int i = 0; i < spec.nx; ++i) {
        const double phi =
            spec.lo + (spec.hi - spec.lo) *
                          (static_cast<double>(i) + 0.5) /
                          static_cast<double>(spec.nx);
        const std::size_t idx =
            static_cast<std::size_t>(i) +
            static_cast<std::size_t>(spec.nx) *
                (static_cast<std::size_t>(j) +
                 static_cast<std::size_t>(spec.ny) *
                     static_cast<std::size_t>(k));
        out.field.values[idx] = phi;
        if (phi <= out.wells.c1) {
          ++out.count1;
        } else if (phi >= out.wells.c2) {
          ++out.count2;
        } else {
          ++out.band_count;
        }
      }
    }
  }
  const double pure = static_cast<double>(out.count1 + out.count2);
  detail::require(pure > 0.0,
                  "make_known_wells_ramp: no pure voxels (degenerate ramp)");
  out.f1 = static_cast<double>(out.count1) / pure;
  out.f2 = static_cast<double>(out.count2) / pure;
  return out;
}

// ---------------------------------------------------------------------------
// The tilted tanh interface
// ---------------------------------------------------------------------------

/**
 * \brief The specification of a periodic tilted tanh interface.
 *
 * `phi = c1 + (c2 - c1) * 0.5 (1 + tanh(sin(2 pi t)/width))` with
 * `t = tilt_coordinate(p, q, i, j, n)`; the box is `n x n` (square, so the
 * uniform-sampling theorem applies) and 2D (`nz = 1`). The profile is
 * periodic by construction, so the spectral gradient has no seam.
 */
struct TanhSpec {
  /// The square lateral extent.
  int n = 64;
  /// The x tilt numerator.
  int p = 1;
  /// The y tilt numerator.
  int q = 2;
  /// The interface width in `t` units.
  double width = 0.03;
  /// The coexistence pair.
  KnownWells wells{};
};

/**
 * \brief The tilted tanh fixture, with its measured band and counts.
 *
 * The design note's `m6.normal_spectral` leg (ii): a smooth field whose
 * analytic normal is `sign(cos 2 pi t) (p, q, 0)/sqrt(p^2 + q^2)` on every
 * band voxel (the saturated pure voxels carry no normal).
 */
struct TanhFixture {
  /// The global payload.
  FixtureField field;
  /// The coexistence pair.
  KnownWells wells;
  /// The square lateral extent.
  int n = 64;
  /// The x tilt numerator.
  int p = 1;
  /// The y tilt numerator.
  int q = 2;
  /// The interface width.
  double width = 0.03;
  /// The number of band voxels.
  long long band_count = 0;
  /// The number of voxels at the lower well exactly.
  long long count1 = 0;
  /// The number of voxels at the upper well exactly.
  long long count2 = 0;

  /**
   * \brief The lever fraction at a global voxel.
   * \param i The global x index.
   * \param j The global y index.
   * \return `(phi - c1)/(c2 - c1)`.
   */
  double fraction(int i, int j) const {
    return lever_fraction(field.at(i, j, 0), wells);
  }

  /**
   * \brief The analytic unit normal at a global voxel.
   *
   * The continuum normal `sign(cos 2 pi t) (p, q, 0)/sqrt(p^2 + q^2)`,
   * returned as `{0, 0, 0}` where the gradient vanishes (the profile's
   * extrema, which are pure voxels for the pinned width).
   *
   * \param i The global x index.
   * \param j The global y index.
   * \return The unit normal, or a zero vector where it is undefined.
   * \throws std::out_of_range On an index outside the box.
   */
  Normal3 analytic_normal(int i, int j) const {
    const double t = tilt_coordinate(p, q, i, j, n);
    const double c = std::cos(kTwoPi * t);
    const double norm = std::sqrt(static_cast<double>(p) * p +
                                  static_cast<double>(q) * q);
    if (c == 0.0) {
      return {0.0, 0.0, 0.0};
    }
    const double s = (c > 0.0) ? 1.0 : -1.0;
    return {s * static_cast<double>(p) / norm,
            s * static_cast<double>(q) / norm, 0.0};
  }
};

/**
 * \brief Build the periodic tilted tanh interface.
 *
 * \param spec The specification.
 * \return The payload and the measured counts.
 * \throws std::invalid_argument On a non-positive extent, a zero tilt, a
 *         non-positive width, a bad well pair, or a value outside `[0, 1]`.
 */
inline TanhFixture make_tilted_tanh(const TanhSpec& spec = TanhSpec{}) {
  detail::require(spec.n > 0, "make_tilted_tanh: n must be positive");
  detail::require(spec.p != 0 || spec.q != 0,
                  "make_tilted_tanh: the tilt (p, q) must be nonzero");
  detail::require(std::isfinite(spec.width) && spec.width > 0.0,
                  "make_tilted_tanh: width must be finite and positive");
  detail::check_wells(spec.wells, "make_tilted_tanh");
  TanhFixture out;
  out.wells = spec.wells;
  out.n = spec.n;
  out.p = spec.p;
  out.q = spec.q;
  out.width = spec.width;
  out.field.nx = spec.n;
  out.field.ny = spec.n;
  out.field.nz = 1;
  out.field.values.resize(static_cast<std::size_t>(spec.n) *
                          static_cast<std::size_t>(spec.n));
  for (int j = 0; j < spec.n; ++j) {
    for (int i = 0; i < spec.n; ++i) {
      const double t = tilt_coordinate(spec.p, spec.q, i, j, spec.n);
      const double g =
          0.5 * (1.0 + std::tanh(std::sin(kTwoPi * t) / spec.width));
      const double phi = spec.wells.c1 + spec.wells.span() * g;
      detail::require(std::isfinite(phi) && phi >= 0.0 && phi <= 1.0,
                      "make_tilted_tanh: phi left [0, 1]");
      const std::size_t idx =
          static_cast<std::size_t>(i) +
          static_cast<std::size_t>(spec.n) * static_cast<std::size_t>(j);
      out.field.values[idx] = phi;
      if (phi == spec.wells.c1) {
        ++out.count1;
      } else if (phi == spec.wells.c2) {
        ++out.count2;
      } else {
        ++out.band_count;
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// The circle
// ---------------------------------------------------------------------------

/**
 * \brief The specification of a periodic circular interface.
 *
 * `phi = c1 + (c2 - c1) * 0.5 (1 - tanh((r - r0)/width))` with
 * `r = hypot(X - cx, Y - cy)` and `X = i + 1/2`. The centre `(32, 32)` is a
 * cell CORNER, so no voxel sits at `r = 0`.
 */
struct CircleSpec {
  /// The square lateral extent.
  int n = 64;
  /// The centre along x, in voxel units.
  double cx = 32.0;
  /// The centre along y, in voxel units.
  double cy = 32.0;
  /// The interface radius, in voxel units.
  double r0 = 12.0;
  /// The interface width, in voxel units.
  double width = 0.5;
  /// The coexistence pair.
  KnownWells wells{};
};

/**
 * \brief The circle fixture, with its measured band and counts.
 *
 * The design note's `m6.normal_spectral` leg (ii): the normals rotate through
 * the band, so this is the curved-interface exercise of the rule.
 */
struct CircleFixture {
  /// The global payload.
  FixtureField field;
  /// The coexistence pair.
  KnownWells wells;
  /// The square lateral extent.
  int n = 64;
  /// The centre along x.
  double cx = 32.0;
  /// The centre along y.
  double cy = 32.0;
  /// The interface radius.
  double r0 = 12.0;
  /// The interface width.
  double width = 0.5;
  /// The number of band voxels.
  long long band_count = 0;
  /// The number of voxels at the lower well exactly (the matrix).
  long long count1 = 0;
  /// The number of voxels at the upper well exactly (the inclusion).
  long long count2 = 0;

  /**
   * \brief The lever fraction at a global voxel.
   * \param i The global x index.
   * \param j The global y index.
   * \return `(phi - c1)/(c2 - c1)`.
   */
  double fraction(int i, int j) const {
    return lever_fraction(field.at(i, j, 0), wells);
  }

  /**
   * \brief The analytic unit normal at a global voxel.
   *
   * `-(X - cx, Y - cy, 0)/r`: phi increases INWARD (the disk is phase 2), and
   * the expression is the same on both sides of the ring because the profile
   * is monotone in `r`.
   *
   * \param i The global x index.
   * \param j The global y index.
   * \return The unit normal, or `{0, 0, 0}` at `r == 0`.
   * \throws std::out_of_range On an index outside the box.
   */
  Normal3 analytic_normal(int i, int j) const {
    const double x = static_cast<double>(i) + 0.5 - cx;
    const double y = static_cast<double>(j) + 0.5 - cy;
    const double r = std::sqrt(x * x + y * y);
    if (r == 0.0) {
      return {0.0, 0.0, 0.0};
    }
    return {-x / r, -y / r, 0.0};
  }
};

/**
 * \brief Build the circular interface fixture.
 *
 * \param spec The specification.
 * \return The payload and the measured counts.
 * \throws std::invalid_argument On a non-positive extent or width, a bad well
 *         pair, or a value outside `[0, 1]`.
 */
inline CircleFixture make_circle(const CircleSpec& spec = CircleSpec{}) {
  detail::require(spec.n > 0, "make_circle: n must be positive");
  detail::require(std::isfinite(spec.width) && spec.width > 0.0,
                  "make_circle: width must be finite and positive");
  detail::check_wells(spec.wells, "make_circle");
  CircleFixture out;
  out.wells = spec.wells;
  out.n = spec.n;
  out.cx = spec.cx;
  out.cy = spec.cy;
  out.r0 = spec.r0;
  out.width = spec.width;
  out.field.nx = spec.n;
  out.field.ny = spec.n;
  out.field.nz = 1;
  out.field.values.resize(static_cast<std::size_t>(spec.n) *
                          static_cast<std::size_t>(spec.n));
  for (int j = 0; j < spec.n; ++j) {
    for (int i = 0; i < spec.n; ++i) {
      const double x = static_cast<double>(i) + 0.5 - spec.cx;
      const double y = static_cast<double>(j) + 0.5 - spec.cy;
      const double r = std::sqrt(x * x + y * y);
      const double g = 0.5 * (1.0 - std::tanh((r - spec.r0) / spec.width));
      const double phi = spec.wells.c1 + spec.wells.span() * g;
      detail::require(std::isfinite(phi) && phi >= 0.0 && phi <= 1.0,
                      "make_circle: phi left [0, 1]");
      const std::size_t idx =
          static_cast<std::size_t>(i) +
          static_cast<std::size_t>(spec.n) * static_cast<std::size_t>(j);
      out.field.values[idx] = phi;
      if (phi == spec.wells.c1) {
        ++out.count1;
      } else if (phi == spec.wells.c2) {
        ++out.count2;
      } else {
        ++out.band_count;
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// The flat-band plant
// ---------------------------------------------------------------------------

/**
 * \brief The specification of the planted sub-floor band voxel.
 *
 * `phi = c1 + (c2 - c1) amplitude exp(-r^2/(2 sigma^2))` about the cell
 * centre `(i0 + 1/2, j0 + 1/2)`. The crest is a band voxel whose CONTINUUM
 * gradient vanishes; because the payload is even about the crest, the
 * spectral gradient there cancels to roundoff, BELOW `kGradFloor`, so
 * production takes the loud nearest-well fallback. At `amplitude = 0.5` the
 * crest value is the exact midpoint, which pins the TIE rule (phase 1); the
 * other amplitudes pin the two nearest-well branches.
 */
struct FlatPlantSpec {
  /// The square lateral extent.
  int n = 64;
  /// The crest cell's global x index.
  int i0 = 32;
  /// The crest cell's global y index.
  int j0 = 32;
  /// The Gaussian width, in voxel units.
  double sigma = 2.0;
  /// The crest's lever fraction (`0.5` = the exact midpoint).
  double amplitude = 0.5;
  /// The coexistence pair.
  KnownWells wells{};
};

/**
 * \brief The flat-band plant, with the crest record and the measured counts.
 */
struct FlatBandPlant {
  /// The global payload.
  FixtureField field;
  /// The coexistence pair.
  KnownWells wells;
  /// The crest cell's global x index.
  int i0 = 0;
  /// The crest cell's global y index.
  int j0 = 0;
  /// The crest's payload value (the tie at `amplitude = 0.5`).
  double crest_phi = 0.0;
  /// The nearest well's phase at the crest (the tie rule applies).
  int crest_phase = 1;
  /// The number of band voxels.
  long long band_count = 0;
  /// The number of voxels at the lower well exactly.
  long long count1 = 0;
  /// The number of voxels at the upper well exactly.
  long long count2 = 0;

  /**
   * \brief The lever fraction at a global voxel.
   * \param i The global x index.
   * \param j The global y index.
   * \return `(phi - c1)/(c2 - c1)`.
   */
  double fraction(int i, int j) const {
    return lever_fraction(field.at(i, j, 0), wells);
  }

  /**
   * \brief The analytic unit normal at a global voxel.
   *
   * `-(X - x0, Y - y0, 0)/r` (uphill, i.e. toward the crest), or
   * `{0, 0, 0}` at the crest, where the continuum gradient vanishes.
   *
   * \param i The global x index.
   * \param j The global y index.
   * \return The unit normal, or a zero vector at the crest.
   * \throws std::out_of_range On an index outside the box.
   */
  Normal3 analytic_normal(int i, int j) const {
    const double x = static_cast<double>(i) + 0.5 -
                     (static_cast<double>(i0) + 0.5);
    const double y = static_cast<double>(j) + 0.5 -
                     (static_cast<double>(j0) + 0.5);
    const double r = std::sqrt(x * x + y * y);
    if (r == 0.0) {
      return {0.0, 0.0, 0.0};
    }
    return {-x / r, -y / r, 0.0};
  }
};

/**
 * \brief Build the flat-band plant.
 *
 * \param spec The specification.
 * \return The payload, the crest record and the measured counts.
 * \throws std::invalid_argument On a non-positive extent, a bad well pair, an
 *         amplitude outside `(0, 1)`, or a crest outside the box.
 */
inline FlatBandPlant make_flat_band_plant(
    const FlatPlantSpec& spec = FlatPlantSpec{}) {
  detail::require(spec.n > 0, "make_flat_band_plant: n must be positive");
  detail::require(spec.i0 >= 0 && spec.i0 < spec.n && spec.j0 >= 0 &&
                      spec.j0 < spec.n,
                  "make_flat_band_plant: the crest must lie inside the box");
  detail::require(std::isfinite(spec.sigma) && spec.sigma > 0.0,
                  "make_flat_band_plant: sigma must be finite and positive");
  detail::require(std::isfinite(spec.amplitude) && spec.amplitude > 0.0 &&
                      spec.amplitude < 1.0,
                  "make_flat_band_plant: amplitude must be in (0, 1)");
  detail::check_wells(spec.wells, "make_flat_band_plant");
  FlatBandPlant out;
  out.wells = spec.wells;
  out.i0 = spec.i0;
  out.j0 = spec.j0;
  out.field.nx = spec.n;
  out.field.ny = spec.n;
  out.field.nz = 1;
  out.field.values.resize(static_cast<std::size_t>(spec.n) *
                          static_cast<std::size_t>(spec.n));
  const double x0 = static_cast<double>(spec.i0) + 0.5;
  const double y0 = static_cast<double>(spec.j0) + 0.5;
  for (int j = 0; j < spec.n; ++j) {
    for (int i = 0; i < spec.n; ++i) {
      const double x = static_cast<double>(i) + 0.5 - x0;
      const double y = static_cast<double>(j) + 0.5 - y0;
      const double a = spec.amplitude *
                       std::exp(-(x * x + y * y) /
                                (2.0 * spec.sigma * spec.sigma));
      const double phi = spec.wells.c1 + spec.wells.span() * a;
      detail::require(std::isfinite(phi) && phi >= 0.0 && phi <= 1.0,
                      "make_flat_band_plant: phi left [0, 1]");
      const std::size_t idx =
          static_cast<std::size_t>(i) +
          static_cast<std::size_t>(spec.n) * static_cast<std::size_t>(j);
      out.field.values[idx] = phi;
      if (phi == spec.wells.c1) {
        ++out.count1;
      } else if (phi == spec.wells.c2) {
        ++out.count2;
      } else {
        ++out.band_count;
      }
    }
  }
  out.crest_phi = out.field.at(spec.i0, spec.j0);
  out.crest_phase = nearest_well_phase(out.crest_phi, spec.wells);
  return out;
}

// ---------------------------------------------------------------------------
// The periodic tilted laminate
// ---------------------------------------------------------------------------

/**
 * \brief The specification of the periodic tilted laminate.
 *
 * `phi = c1 + (c2 - c1) f(t)` with `t = tilt_coordinate(p, q, i, j, n)` and
 * `f` the one-parameter profile. The default profile is
 * `pinned_fraction_profile()` (`0.3 + 0.12 cos 2 pi t`), which stays strictly
 * inside `(0, 1)`, so every voxel is a band voxel and the 1D reduction is
 * the fixture's exact reference.
 */
struct TiltedLaminateSpec {
  /// The square lateral extent.
  int n = 64;
  /// The x tilt numerator.
  int p = 1;
  /// The y tilt numerator.
  int q = 2;
  /// The fraction profile along the tilt.
  FractionProfile profile{};
  /// The coexistence pair.
  KnownWells wells{};
};

/**
 * \brief The periodic tilted laminate, with its measured fraction record.
 */
struct TiltedLaminateFixture {
  /// The global payload.
  FixtureField field;
  /// The coexistence pair.
  KnownWells wells;
  /// The square lateral extent.
  int n = 64;
  /// The x tilt numerator.
  int p = 1;
  /// The y tilt numerator.
  int q = 2;
  /// The fraction profile.
  FractionProfile profile;
  /// The number of band voxels (expected: all of them).
  long long band_count = 0;
  /// The number of voxels at the lower well exactly.
  long long count1 = 0;
  /// The number of voxels at the upper well exactly.
  long long count2 = 0;
  /// The MEASURED volume mean of the lever fraction.
  double mean_fraction = 0.0;

  /**
   * \brief The lever fraction at a global voxel.
   * \param i The global x index.
   * \param j The global y index.
   * \return `(phi - c1)/(c2 - c1)`.
   */
  double fraction(int i, int j) const {
    return lever_fraction(field.at(i, j, 0), wells);
  }

  /**
   * \brief The analytic unit normal at a global voxel.
   *
   * `sign(df/dt) (p, q, 0)/sqrt(p^2 + q^2)`, the direction of increasing
   * `phi`; `{0, 0, 0}` where `|df/dt|` is below `kGradFloor` (a profile
   * extremum, where the continuum normal is undefined).
   *
   * \param i The global x index.
   * \param j The global y index.
   * \return The unit normal, or a zero vector at a profile extremum.
   * \throws std::out_of_range On an index outside the box.
   */
  Normal3 analytic_normal(int i, int j) const {
    const double t = tilt_coordinate(p, q, i, j, n);
    const double df = -kTwoPi * profile.first * std::sin(kTwoPi * t) -
                      2.0 * kTwoPi * profile.second *
                          std::sin(2.0 * kTwoPi * t);
    if (std::fabs(df) < kGradFloor) {
      return {0.0, 0.0, 0.0};
    }
    const double s = (df > 0.0) ? 1.0 : -1.0;
    const double norm = std::sqrt(static_cast<double>(p) * p +
                                  static_cast<double>(q) * q);
    return {s * static_cast<double>(p) / norm,
            s * static_cast<double>(q) / norm, 0.0};
  }
};

/**
 * \brief Build the periodic tilted laminate.
 *
 * \param spec The specification.
 * \return The payload and the measured fraction record.
 * \throws std::invalid_argument On a non-positive extent, a zero tilt, a bad
 *         well pair, or a profile that leaves `(0, 1)` (this fixture has no
 *         pure voxels by design).
 */
inline TiltedLaminateFixture make_tilted_laminate(
    const TiltedLaminateSpec& spec = TiltedLaminateSpec{}) {
  detail::require(spec.n > 0, "make_tilted_laminate: n must be positive");
  detail::require(spec.p != 0 || spec.q != 0,
                  "make_tilted_laminate: the tilt (p, q) must be nonzero");
  detail::check_wells(spec.wells, "make_tilted_laminate");
  TiltedLaminateFixture out;
  out.wells = spec.wells;
  out.n = spec.n;
  out.p = spec.p;
  out.q = spec.q;
  out.profile = spec.profile;
  out.field.nx = spec.n;
  out.field.ny = spec.n;
  out.field.nz = 1;
  out.field.values.resize(static_cast<std::size_t>(spec.n) *
                          static_cast<std::size_t>(spec.n));
  double sum = 0.0;
  for (int j = 0; j < spec.n; ++j) {
    for (int i = 0; i < spec.n; ++i) {
      const double t = tilt_coordinate(spec.p, spec.q, i, j, spec.n);
      const double f = spec.profile.at(t);
      detail::require(std::isfinite(f) && f > 0.0 && f < 1.0,
                      "make_tilted_laminate: the profile must stay strictly "
                      "inside (0, 1) (this fixture has no pure voxels)");
      const double phi = spec.wells.c1 + spec.wells.span() * f;
      const std::size_t idx =
          static_cast<std::size_t>(i) +
          static_cast<std::size_t>(spec.n) * static_cast<std::size_t>(j);
      out.field.values[idx] = phi;
      sum += f;
      ++out.band_count;
    }
  }
  out.mean_fraction =
      sum / static_cast<double>(spec.n) / static_cast<double>(spec.n);
  return out;
}

// ---------------------------------------------------------------------------
// The self-check
// ---------------------------------------------------------------------------

/**
 * \brief The report of `check_m6_reference_math()`.
 *
 * The function throws on the first violation, so a returned report always
 * describes a clean run; `checks` and `worst_rel` are the evidence a check
 * logs (never a pass/fail decision on their own).
 */
struct M6CheckReport {
  /// The number of comparisons run.
  int checks = 0;
  /// The largest relative deviation seen across all comparisons, against the
  /// MATRIX scale that checks it (a true relative, not a tolerance fraction),
  /// so `worst_rel <= kRoundoffRel` is the invariant of a clean run.
  double worst_rel = 0.0;
};

namespace detail {

/**
 * \brief The maximum absolute row sum of a stored 6x6.
 *
 * \param s The matrix.
 * \return The infinity-norm scale.
 */
inline double row_norm(const Stiffness6& s) {
  double worst = 0.0;
  for (int i = 0; i < 6; ++i) {
    double row = 0.0;
    for (int j = 0; j < 6; ++j) {
      row += std::fabs(s.at(i, j));
    }
    worst = std::max(worst, row);
  }
  return worst;
}

/**
 * \brief The largest absolute entry of `a - b`.
 *
 * \param a One stored matrix.
 * \param b The other.
 * \return The max absolute difference.
 */
inline double max_stored_diff(const Stiffness6& a, const Stiffness6& b) {
  double worst = 0.0;
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      worst = std::max(worst, std::fabs(a.at(i, j) - b.at(i, j)));
    }
  }
  return worst;
}

/**
 * \brief Multiply two 6x6 matrices.
 *
 * \param a The left factor.
 * \param b The right factor.
 * \return `a b`.
 */
inline Matrix6 matmul(const Matrix6& a, const Matrix6& b) {
  Matrix6 out{};
  for (int i = 0; i < 6; ++i) {
    for (int k = 0; k < 6; ++k) {
      const double v = a[static_cast<std::size_t>(i)]
                        [static_cast<std::size_t>(k)];
      if (v == 0.0) {
        continue;
      }
      for (int j = 0; j < 6; ++j) {
        out[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] +=
            v * b[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)];
      }
    }
  }
  return out;
}

/**
 * \brief The largest absolute entry of `a - b`.
 *
 * \param a One raw 6x6.
 * \param b The other.
 * \return The max absolute difference.
 */
inline double max_abs_diff(const Matrix6& a, const Matrix6& b) {
  double worst = 0.0;
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      worst = std::max(worst, std::fabs(a[static_cast<std::size_t>(i)]
                                         [static_cast<std::size_t>(j)] -
                                         b[static_cast<std::size_t>(i)]
                                          [static_cast<std::size_t>(j)]));
    }
  }
  return worst;
}

/**
 * \brief The largest absolute entry of a raw 6x6.
 *
 * \param a The matrix.
 * \return The max absolute entry.
 */
inline double max_abs(const Matrix6& a) {
  double worst = 0.0;
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      worst = std::max(worst, std::fabs(a[static_cast<std::size_t>(i)]
                                         [static_cast<std::size_t>(j)]));
    }
  }
  return worst;
}

}  // namespace detail

/**
 * \brief Run every identity and pinned constant the M6 reference carries.
 *
 * The checks, in order (each throws `std::runtime_error` on the first
 * violation, naming itself and both values):
 *
 * 1. the DIRECT and LAMBDA forms agree to roundoff, over three phase pairs,
 *    six fractions (including the homogeneous ends), five normals (in-plane,
 *    `(1,1,1)/sqrt(3)` and a near-axis out-of-plane case) and four
 *    regularisers -- the lambda-INDEPENDENCE included;
 * 2. the `+NNNN` projector is NOT a projector and the `Plus` form does not
 *    reproduce the direct rule (the refusing sign trap);
 * 3. the Backus closed forms reproduce `m5ref::laminate_stiffness_x1`, the
 *    four rational anchors, the direct rule at `n = e_1`, and the homogeneous
 *    collapses;
 * 4. the scalar degeneration: the scalar direct 3x3 jump solve equals
 *    `lam_h N + lam_a (I - N)`, and the elastic-embedding FINDING is pinned
 *    (normal and uniaxial blocks equal, shear slot apart);
 * 5. the 1D reduction: the two exact identities, the pinned one-sided values,
 *    the measured order, the symmetric-profile negative control and the
 *    quadrature adequacy;
 * 6. the fixtures' self-asserts: the ramp's pinned counts, the tanh/circle
 *    band and well structure, the plant's exact-midpoint tie and both
 *    nearest-well branches, and the tilted laminate's uniform midpoint
 *    sampling and measured mean fraction;
 * 7. the contrast record's classes and rule selections, including the
 *    boundary cases.
 *
 * \return The number of comparisons and the worst relative deviation seen.
 * \throws std::runtime_error On the first violated check.
 */
inline M6CheckReport check_m6_reference_math() {
  M6CheckReport rep;
  auto compare = [&rep](double a, double b, const std::string& what) {
    const double scale =
        std::max(std::max(std::fabs(a), std::fabs(b)), kRoundoffFloor);
    const double rel = std::fabs(a - b) / scale;
    rep.worst_rel = std::max(rep.worst_rel, rel);
    ++rep.checks;
    if (!(rel <= kRoundoffRel)) {
      throw std::runtime_error(
          "m6ref::check_m6_reference_math: " + what + ": computed " +
          std::to_string(a) + " vs reference " + std::to_string(b) + " (rel " +
          std::to_string(rel) + " > " + std::to_string(kRoundoffRel) + ")");
    }
  };
  auto compare_stored = [&rep](const Stiffness6& a, const Stiffness6& b,
                               const std::string& what) {
    const double scale =
        std::max({detail::row_norm(a), detail::row_norm(b), kRoundoffFloor});
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        const double rel = std::fabs(a.at(i, j) - b.at(i, j)) / scale;
        rep.worst_rel = std::max(rep.worst_rel, rel);
        ++rep.checks;
        if (!(rel <= kRoundoffRel)) {
          throw std::runtime_error(
              "m6ref::check_m6_reference_math: " + what + " entry (" +
              std::to_string(i) + "," + std::to_string(j) + "): computed " +
              std::to_string(a.at(i, j)) + " vs reference " +
              std::to_string(b.at(i, j)) + " (norm-scaled rel " +
              std::to_string(rel) + " > " + std::to_string(kRoundoffRel) +
              ")");
        }
      }
    }
  };
  auto compare_matrix3 = [&rep](const Matrix3& a, const Matrix3& b,
                                const std::string& what) {
    double scale = 0.0;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        scale = std::max({scale, std::fabs(a[i][j]), std::fabs(b[i][j])});
      }
    }
    scale = std::max(scale, kRoundoffFloor);
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        const double rel = std::fabs(a[i][j] - b[i][j]) / scale;
        rep.worst_rel = std::max(rep.worst_rel, rel);
        ++rep.checks;
        if (!(rel <= kRoundoffRel)) {
          throw std::runtime_error(
              "m6ref::check_m6_reference_math: " + what + " entry (" +
              std::to_string(i) + "," + std::to_string(j) + "): computed " +
              std::to_string(a[i][j]) + " vs reference " +
              std::to_string(b[i][j]) + " (norm-scaled rel " +
              std::to_string(rel) + " > " + std::to_string(kRoundoffRel) +
              ")");
        }
      }
    }
  };
  auto require = [&rep](bool ok, const std::string& what) {
    ++rep.checks;
    if (!ok) {
      throw std::runtime_error(
          "m6ref::check_m6_reference_math: " + what);
    }
  };

  // ---- (1) the two forms, mutual assert -----------------------------------
  const PhasePair pairs[3] = {{0.4, 0.6, 4.0, 6.0},
                              {0.75, 0.5, 7.5, 5.0},
                              {1.0, 0.3, 10.0, 3.0}};
  const double fractions[6] = {0.0, 0.1, 0.25, 0.5, 0.9, 1.0};
  const Normal3 directions[5] = {{1.0, 0.0, 0.0},
                                 {0.6, 0.8, 0.0},
                                 {1.0, 1.0, 1.0},
                                 {0.2, 0.4, 0.9},
                                 {0.02, 0.0, 0.9998}};
  const double offsets[4] = {0.0, 0.5, -0.7, 3.1};
  for (const PhasePair& p : pairs) {
    const Stiffness6 c1 = isotropic_stiffness(p.lambda1, p.mu1);
    const Stiffness6 c2 = isotropic_stiffness(p.lambda2, p.mu2);
    for (double f : fractions) {
      for (const Normal3& dir : directions) {
        const Stiffness6 direct = laminate_direct(c1, c2, f, dir);
        for (double offset : offsets) {
          const double lambda =
              lambda_reference(p.lambda1, p.mu1, p.lambda2, p.mu2, offset);
          const Stiffness6 via_lambda =
              laminate_lambda(c1, c2, f, dir, lambda);
          compare_stored(direct, via_lambda,
                         "two forms (pair " + std::to_string(p.lambda1) +
                             "/" + std::to_string(p.lambda2) + ", f=" +
                             std::to_string(f) + ", n=(" +
                             std::to_string(dir[0]) + "," +
                             std::to_string(dir[1]) + "," +
                             std::to_string(dir[2]) + "), lambda=" +
                             std::to_string(lambda) + ")");
        }
      }
    }
    // Identical phases -> the identity, in both forms.
    const Stiffness6 self_direct = laminate_direct(c1, c1, 0.3, {0.6, 0.8, 0.0});
    const Stiffness6 self_lambda = laminate_lambda(
        c1, c1, 0.3, {0.6, 0.8, 0.0},
        lambda_reference(p.lambda1, p.mu1, p.lambda1, p.mu1));
    compare_stored(c1, self_direct, "identical phases, direct");
    compare_stored(c1, self_lambda, "identical phases, lambda form");
  }

  // ---- (2) the sign trap --------------------------------------------------
  {
    const PhasePair p{0.4, 0.6, 4.0, 6.0};
    const Stiffness6 c1 = isotropic_stiffness(p.lambda1, p.mu1);
    const Stiffness6 c2 = isotropic_stiffness(p.lambda2, p.mu2);
    double smallest_gap = std::numeric_limits<double>::infinity();
    for (const Normal3& dir : directions) {
      const double lambda = lambda_reference(p.lambda1, p.mu1, p.lambda2, p.mu2);
      const Stiffness6 right = laminate_direct(c1, c2, 0.25, dir);
      const Stiffness6 wrong =
          laminate_lambda(c1, c2, 0.25, dir, lambda, LaminateForm::Plus);
      smallest_gap = std::min(smallest_gap,
                              detail::max_stored_diff(right, wrong));
      // The correct form IS a projector; the trap is not.
      const Normal3 u = unit_normal(dir);
      const Matrix6 p_minus = detail::projector_mandel(u, -1.0);
      const Matrix6 p_plus = detail::projector_mandel(u, 1.0);
      require(detail::max_abs_diff(detail::matmul(p_minus, p_minus),
                                   p_minus) <= kRoundoffRel,
              "the minus projector is not idempotent (P^2 != P)");
      require(detail::max_abs_diff(detail::matmul(p_plus, p_plus), p_plus) >
                  kSignTrapFloor,
              "the plus projector is (wrongly) a projector");
    }
    require(smallest_gap > kSignTrapFloor,
            "the +NNNN sign trap was NOT caught: the wrong lambda form agrees "
            "with the direct rule to " + std::to_string(smallest_gap) +
                " (floor " + std::to_string(kSignTrapFloor) + ")");
  }

  // ---- (3) Backus / P18 ---------------------------------------------------
  {
    const PhasePair backus_pairs[3] = {{0.4, 0.6, 4.0, 6.0},
                                       {0.75, 0.5, 7.5, 5.0},
                                       {1.0, 0.5, 100.0, 50.0}};
    const double backus_f[3] = {0.0, 0.25, 1.0};
    for (const PhasePair& p : backus_pairs) {
      for (double f : backus_f) {
        const Stiffness6 backus =
            backus_x1(p.lambda1, p.mu1, p.lambda2, p.mu2, f);
        const Stiffness6 m5 =
            m5ref::laminate_stiffness_x1(p.lambda1, p.mu1, p.lambda2, p.mu2, f);
        compare_stored(backus, m5,
                       "Backus vs m5 laminate_stiffness_x1 (f=" +
                           std::to_string(f) + ")");
        const Stiffness6 direct = laminate_direct(
            isotropic_stiffness(p.lambda1, p.mu1),
            isotropic_stiffness(p.lambda2, p.mu2), f, {1.0, 0.0, 0.0});
        compare_stored(backus, direct,
                       "Backus vs direct at n = e1 (f=" + std::to_string(f) +
                           ")");
      }
      // The homogeneous collapses: all phase 1 / all phase 2.
      compare_stored(backus_x1(p.lambda1, p.mu1, p.lambda2, p.mu2, 0.0),
                     isotropic_stiffness(p.lambda1, p.mu1),
                     "Backus f = 0 collapse");
      compare_stored(backus_x1(p.lambda1, p.mu1, p.lambda2, p.mu2, 1.0),
                     isotropic_stiffness(p.lambda2, p.mu2),
                     "Backus f = 1 collapse");
    }
    // The four independent rational anchors (laminate_stiffness.h's table).
    const Stiffness6 anchors = backus_x1(0.4, 0.6, 4.0, 6.0, 0.25);
    compare(anchors.at(kCompXX, kCompXX), 64.0 / 31.0,
            "anchor C_1111 = 64/31");
    compare(anchors.at(kCompYY, kCompYY), 1241.0 / 248.0,
            "anchor C_2222 = 1241/248");
    compare(anchors.at(kCompYY, kCompXX), 16.0 / 31.0,
            "anchor C_2211 = 16/31");
    compare(anchors.at(kCompZZ, kCompYY), 1369.0 / 1240.0,
            "anchor C_3322 = 1369/1240");
  }

  // ---- (4) the scalar degeneration ---------------------------------------
  {
    const double scalar_normals[4][3] = {
        {1.0, 0.0, 0.0}, {0.6, 0.8, 0.0}, {1.0, 1.0, 1.0}, {0.2, 0.4, 0.9}};
    const double scalar_pairs[2][2] = {{1.0, 10.0}, {2.5, 0.4}};
    const double scalar_f[5] = {0.0, 0.3, 0.5, 0.75, 1.0};
    for (const auto& sp : scalar_pairs) {
      for (double f : scalar_f) {
        for (const auto& raw : scalar_normals) {
          const Normal3 n = unit_normal({raw[0], raw[1], raw[2]});
          const Matrix3 tensor = scalar_laminate_tensor(sp[0], sp[1], f, n);
          const Matrix3 direct = scalar_laminate_direct(sp[0], sp[1], f, n);
          compare_matrix3(tensor, direct,
                          "scalar degeneration (lam=" +
                              std::to_string(sp[0]) + "/" +
                              std::to_string(sp[1]) + ", f=" +
                              std::to_string(f) + ")");
        }
      }
      // The harmonic/arithmetic identities, on the tensor's action.
      const Normal3 n = unit_normal({0.6, 0.8, 0.0});
      const Normal3 t = unit_normal({-n[1], n[0], 0.0});
      const double f = 0.3;
      const double lam_h = 1.0 / ((1.0 - f) / sp[0] + f / sp[1]);
      const double lam_a = (1.0 - f) * sp[0] + f * sp[1];
      const Matrix3 tensor = scalar_laminate_tensor(sp[0], sp[1], f, n);
      for (int i = 0; i < 3; ++i) {
        double qn = 0.0;
        double qt = 0.0;
        for (int j = 0; j < 3; ++j) {
          qn += tensor[i][j] * n[j];
          qt += tensor[i][j] * t[j];
        }
        compare(qn, lam_h * n[i], "scalar normal identity (lam_h)");
        compare(qt, lam_a * t[i], "scalar tangential identity (lam_a)");
      }
    }
    // THE FINDING, pinned on both sides: the elastic direct rule with
    // C_i = lam_i I4s matches the scalar tensor on the normal and uniaxial
    // blocks, and does NOT in the shear slot.
    const double l1 = 1.0;
    const double l2 = 10.0;
    const double f = 0.3;
    const Normal3 e1 = {1.0, 0.0, 0.0};
    const Stiffness6 elastic =
        laminate_direct(scalar_stiffness(l1), scalar_stiffness(l2), f, e1);
    const double lam_h = 1.0 / ((1.0 - f) / l1 + f / l2);
    const double lam_a = (1.0 - f) * l1 + f * l2;
    Matrix6 embed_pair{};
    for (int a = 0; a < 6; ++a) {
      const int i = detail::kPairIndex[static_cast<std::size_t>(a)][0];
      const int j = detail::kPairIndex[static_cast<std::size_t>(a)][1];
      for (int b = 0; b < 6; ++b) {
        const int k = detail::kPairIndex[static_cast<std::size_t>(b)][0];
        const int l = detail::kPairIndex[static_cast<std::size_t>(b)][1];
        embed_pair[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] =
            lam_a * detail::i4s_pair(a, b) + (lam_h - lam_a) * e1[i] * e1[j] *
                                                 e1[k] * e1[l];
      }
    }
    const Stiffness6 embedded = detail::stored_from_pair(embed_pair);
    compare(elastic.at(kCompXX, kCompXX), lam_h,
            "elastic scalar embedding: normal block = lam_h");
    compare(embedded.at(kCompXX, kCompXX), lam_h,
            "scalar embedding: normal block = lam_h");
    compare(elastic.at(kCompYY, kCompYY), lam_a,
            "elastic scalar embedding: uniaxial block = lam_a");
    compare(embedded.at(kCompYY, kCompYY), lam_a,
            "scalar embedding: uniaxial block = lam_a");
    compare(elastic.at(kCompXY, kCompXY), lam_h,
            "elastic scalar embedding: shear slot = lam_h (the finding)");
    compare(embedded.at(kCompXY, kCompXY), lam_a,
            "scalar embedding: shear slot = lam_a (the finding)");
    require(std::fabs(elastic.at(kCompXY, kCompXY) -
                      embedded.at(kCompXY, kCompXY)) > kSignTrapFloor,
            "the scalar-embedding finding disappeared: the elastic direct "
            "rule now reproduces the scalar embedding's shear slot (the two "
            "are NOT the same tensor; see the file header)");
  }

  // ---- (5) the 1D reduction ----------------------------------------------
  {
    const double l1 = 1.0;
    const double l2 = 10.0;
    const FractionProfile pinned = pinned_fraction_profile();
    const SharpScalarLaminate sharp =
        sharp_scalar_laminate(l1, l2, pinned.mean);
    const OneDResponses reuss =
        one_d_responses(ScalarRule::ReussMixture, pinned, l1, l2);
    const OneDResponses voigt =
        one_d_responses(ScalarRule::VoigtMixture, pinned, l1, l2);
    const OneDResponses h =
        one_d_responses(ScalarRule::HInterpolation, pinned, l1, l2);
    const OneDResponses thr =
        one_d_responses(ScalarRule::Threshold, pinned, l1, l2);
    // The two EXACT identities (any profile).
    compare(reuss.series, sharp.normal, "Reuss series identity");
    compare(voigt.parallel, sharp.tangential, "Voigt parallel identity");
    // The pinned one-sided values (measured at 4096 points).
    compare(reuss.parallel, 1.38510532318858, "pinned Reuss parallel");
    compare(voigt.series, 3.53886987610452, "pinned Voigt series");
    compare(h.series, 2.25662554852728, "pinned h series");
    compare(h.parallel, 2.62681695999998, "pinned h parallel");
    compare(thr.series, 1.0, "pinned threshold series");
    compare(thr.parallel, 1.0, "pinned threshold parallel");
    // The measured order: h between the mixtures in BOTH directions.
    require(reuss.series < h.series && h.series < voigt.series,
            "the h series response is not between Reuss and Voigt");
    require(reuss.parallel < h.parallel && h.parallel < voigt.parallel,
            "the h parallel response is not between Reuss and Voigt");
    // The direction-dependent correction to the note's one-liner: threshold
    // is worst on the PARALLEL response only (27.0 % vs Voigt 62.6 % on the
    // series, where the threshold is 27.0 % and Voigt is the worst).
    const auto rel = [](double a, double b) {
      return std::fabs(a - b) / std::fabs(b);
    };
    require(rel(thr.parallel, sharp.tangential) >
                rel(voigt.parallel, sharp.tangential),
            "the threshold is not the worst map on the parallel response");
    require(rel(thr.series, sharp.normal) <
                rel(voigt.series, sharp.normal),
            "the threshold is (wrongly) the worst map on the series response");
    // The symmetric-profile negative control: with p = f_bar = 1/2 the
    // threshold reproduces BOTH sharp values (the reason the 1D fixture is
    // one-sided).
    const FractionProfile symmetric = symmetric_fraction_profile();
    const SharpScalarLaminate sharp_sym =
        sharp_scalar_laminate(l1, l2, symmetric.mean);
    const OneDResponses thr_sym =
        one_d_responses(ScalarRule::Threshold, symmetric, l1, l2);
    compare(thr_sym.series, sharp_sym.normal,
            "symmetric-profile threshold series (the degeneracy)");
    compare(thr_sym.parallel, sharp_sym.tangential,
            "symmetric-profile threshold parallel (the degeneracy)");
    // The quadrature adequacy: 64 points already reproduce the identities
    // (the periodic midpoint rule is exact for these analytic profiles), and
    // a coordinate OFFSET leaves the identities untouched.
    const OneDResponses reuss64 =
        one_d_responses(ScalarRule::ReussMixture, pinned, l1, l2, 64);
    compare(reuss64.series, sharp.normal, "Reuss identity at 64 points");
    const OneDResponses reuss_shifted = one_d_responses(
        ScalarRule::ReussMixture, pinned, l1, l2, kQuadraturePoints, 0.137);
    compare(reuss_shifted.series, sharp.normal,
            "Reuss identity under a coordinate offset");
    const OneDResponses voigt_shifted = one_d_responses(
        ScalarRule::VoigtMixture, pinned, l1, l2, kQuadraturePoints, 0.137);
    compare(voigt_shifted.parallel, sharp.tangential,
            "Voigt identity under a coordinate offset");
    const OneDResponses reuss512 =
        one_d_responses(ScalarRule::ReussMixture, pinned, l1, l2, 512);
    compare(reuss512.series, reuss.series, "quadrature 512 vs 4096");
  }

  // ---- (6) the fixtures --------------------------------------------------
  {
    // (a) the known-wells ramp: the pinned measured counts and the lever.
    const RampFixture ramp = make_known_wells_ramp();
    require(ramp.band_count == 2048 && ramp.count1 == 1024 &&
                ramp.count2 == 1024,
            "the ramp's measured counts are not 2048/1024/1024 (computed " +
                std::to_string(ramp.band_count) + "/" +
                std::to_string(ramp.count1) + "/" +
                std::to_string(ramp.count2) + ")");
    for (int i = 0; i < ramp.field.nx; ++i) {
      const double phi = ramp.field.at(i, 0, 0);
      for (int j = 0; j < ramp.field.ny; ++j) {
        require(ramp.field.at(i, j, 0) == phi,
                "the ramp is not constant along y");
      }
      if (is_band(phi, ramp.wells)) {
        const double f = ramp.lever_at(i, 0, 0);
        require(f > 0.0 && f < 1.0, "the ramp's lever left (0, 1)");
        require(std::fabs(phi - (ramp.wells.c1 + ramp.wells.span() * f)) <=
                    kRoundoffRel * ramp.wells.span(),
                "the ramp lever does not invert the payload");
      }
    }
    for (int i = 1; i < ramp.field.nx; ++i) {
      require(ramp.field.at(i, 0, 0) > ramp.field.at(i - 1, 0, 0),
              "the ramp is not strictly increasing along x");
    }

    // (b) the tilted tanh: band/well structure and the analytic normal.
    const TanhFixture tanh = make_tilted_tanh();
    require(tanh.band_count + tanh.count1 + tanh.count2 ==
                static_cast<long long>(tanh.field.size()),
            "the tanh fixture's counts do not cover the box");
    require(tanh.count1 > 0 && tanh.count2 > 0 && tanh.band_count > 0,
            "the tanh fixture is degenerate (an empty class)");
    for (int j = 0; j < tanh.n; ++j) {
      for (int i = 0; i < tanh.n; ++i) {
        const double phi = tanh.field.at(i, j, 0);
        if (is_band(phi, tanh.wells)) {
          const Normal3 n = tanh.analytic_normal(i, j);
          compare(std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]), 1.0,
                  "tanh analytic normal is unit");
          compare(n[2], 0.0, "tanh analytic normal's nz is 0 (the 2D field)");
          const double t = tilt_coordinate(tanh.p, tanh.q, i, j, tanh.n);
          const double c = std::cos(kTwoPi * t);
          const double sign = (c > 0.0) ? 1.0 : (c < 0.0 ? -1.0 : 0.0);
          const double norm = std::sqrt(static_cast<double>(tanh.p) * tanh.p +
                                        static_cast<double>(tanh.q) * tanh.q);
          if (sign != 0.0) {
            compare(n[0], sign * static_cast<double>(tanh.p) / norm,
                    "tanh analytic normal nx");
            compare(n[1], sign * static_cast<double>(tanh.q) / norm,
                    "tanh analytic normal ny");
          }
        } else {
          require(phi == tanh.wells.c1 || phi == tanh.wells.c2,
                  "a tanh pure voxel is not exactly a well");
        }
      }
    }
    // The band prediction: a voxel is in the band exactly when `tanh` has not
    // saturated, i.e. `|sin(2 pi t)|/width < kTanhSaturation`, and the well it
    // falls in is the sign of the sine. `kTanhSaturation` is a platform
    // measurement, so this makes it load-bearing rather than documentation.
    // The fixture's `t` values are exact binary fractions (the 2D midpoint
    // grid), so the prediction is deterministic here; the one-ulp shell
    // around the threshold is why it is a CHECK on the pinned fixture and not
    // a construction rule.
    long long predicted_band = 0;
    long long predicted1 = 0;
    long long predicted2 = 0;
    for (int j = 0; j < tanh.n; ++j) {
      for (int i = 0; i < tanh.n; ++i) {
        const double t = tilt_coordinate(tanh.p, tanh.q, i, j, tanh.n);
        const double s = std::sin(kTwoPi * t);
        if (std::fabs(s) / tanh.width < kTanhSaturation) {
          ++predicted_band;
        } else if (s > 0.0) {
          ++predicted2;
        } else {
          ++predicted1;
        }
      }
    }
    require(predicted_band == tanh.band_count,
            "the tanh saturation prediction disagrees with the payload: "
            "predicted " +
                std::to_string(predicted_band) + " band voxels, measured " +
                std::to_string(tanh.band_count));
    require(predicted1 == tanh.count1 && predicted2 == tanh.count2,
            "the tanh saturation prediction disagrees on the well split: "
            "predicted " +
                std::to_string(predicted1) + "/" + std::to_string(predicted2) +
                ", measured " + std::to_string(tanh.count1) + "/" +
                std::to_string(tanh.count2));

    // (c) the circle: the same structure, plus the radial direction.
    const CircleFixture circle = make_circle();
    require(circle.band_count + circle.count1 + circle.count2 ==
                static_cast<long long>(circle.field.size()),
            "the circle fixture's counts do not cover the box");
    require(circle.count1 > 0 && circle.count2 > 0 && circle.band_count > 0,
            "the circle fixture is degenerate (an empty class)");
    for (int j = 0; j < circle.n; ++j) {
      for (int i = 0; i < circle.n; ++i) {
        const double phi = circle.field.at(i, j, 0);
        if (is_band(phi, circle.wells)) {
          const Normal3 n = circle.analytic_normal(i, j);
          compare(std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]), 1.0,
                  "circle analytic normal is unit");
          require(n[2] == 0.0, "the circle normal's nz is not 0");
          const double x = static_cast<double>(i) + 0.5 - circle.cx;
          const double y = static_cast<double>(j) + 0.5 - circle.cy;
          require(n[0] * x + n[1] * y < 0.0,
                  "the circle normal does not point inward");
        } else {
          require(phi == circle.wells.c1 || phi == circle.wells.c2,
                  "a circle pure voxel is not exactly a well");
        }
      }
    }

    // (d) the flat plant: the exact-midpoint TIE and both branches.
    const FlatBandPlant tie = make_flat_band_plant();
    require(tie.crest_phi == tie.wells.midpoint(),
            "the planted crest is not the exact midpoint: computed " +
                std::to_string(tie.crest_phi) + " vs " +
                std::to_string(tie.wells.midpoint()));
    require(tie.crest_phase == 1,
            "the exact-midpoint tie did not resolve to phase 1");
    require(tie.band_count > 0, "the plant has no band voxels");
    for (int d = 1; d <= 3; ++d) {
      compare(tie.field.at(tie.i0 + d, tie.j0, 0),
              tie.field.at(tie.i0 - d, tie.j0, 0),
              "the plant is not even about the crest (the spectral gradient "
              "would not cancel)");
    }
    FlatPlantSpec lower;
    lower.amplitude = 0.4;
    const FlatBandPlant low = make_flat_band_plant(lower);
    require(low.crest_phi < low.wells.midpoint() && low.crest_phase == 1,
            "the below-midpoint plant did not take phase 1");
    FlatPlantSpec upper;
    upper.amplitude = 0.6;
    const FlatBandPlant high = make_flat_band_plant(upper);
    require(high.crest_phi > high.wells.midpoint() && high.crest_phase == 2,
            "the above-midpoint plant did not take phase 2");

    // (e) the tilted laminate: uniform midpoint sampling and mean fraction.
    const TiltedLaminateFixture lam = make_tilted_laminate();
    require(lam.band_count ==
                static_cast<long long>(lam.field.size()),
            "the tilted laminate is not all band");
    compare(lam.mean_fraction, lam.profile.mean,
            "tilted laminate measured mean fraction");
    std::vector<int> multiplicity(static_cast<std::size_t>(lam.n), 0);
    for (int j = 0; j < lam.n; ++j) {
      for (int i = 0; i < lam.n; ++i) {
        const double t = tilt_coordinate(lam.p, lam.q, i, j, lam.n);
        const int k = static_cast<int>(std::floor(t * lam.n));
        require(k >= 0 && k < lam.n,
                "the tilt coordinate left [0, 1)");
        ++multiplicity[static_cast<std::size_t>(k)];
      }
    }
    for (int k = 0; k < lam.n; ++k) {
      require(multiplicity[static_cast<std::size_t>(k)] == lam.n,
              "the tilt coordinate is not uniform: the midpoint " +
                  std::to_string(k) + " appears " +
                  std::to_string(multiplicity[static_cast<std::size_t>(k)]) +
                  " times, expected " + std::to_string(lam.n));
    }
    // The fixture's own resolution IS the midpoint rule: 64 points reproduce
    // the exact Reuss identity to roundoff.
    const OneDResponses reuss64 = one_d_responses(ScalarRule::ReussMixture,
                                                  lam.profile, 1.0, 10.0, lam.n);
    const SharpScalarLaminate sharp =
        sharp_scalar_laminate(1.0, 10.0, lam.profile.mean);
    compare(reuss64.series, sharp.normal,
            "1D reduction at the fixture's own resolution");
  }

  // ---- (7) the contrast record -------------------------------------------
  {
    const ContrastRecord finite = classify_phase_pair(0.4, 0.6, 4.0, 6.0);
    require(finite.classification == ContrastClass::Finite &&
                finite.rule == RuleSelection::Laminate,
            "a finite-contrast pair was not classified Finite/Laminate");
    compare(finite.ratio, 10.0, "finite-contrast ratio (lambda + 2 mu)");
    const ContrastRecord scalar_finite = classify_scalar_pair(2.0, 4.0);
    require(scalar_finite.classification == ContrastClass::Finite &&
                scalar_finite.rule == RuleSelection::Laminate,
            "a finite scalar pair was not classified Finite/Laminate");
    compare(scalar_finite.ratio, 2.0, "scalar ratio uses lambda");
    const ContrastRecord v = classify_scalar_pair(1.0, 1.0e-6);
    require(v.classification == ContrastClass::VoidLike &&
                v.rule == RuleSelection::Voigt,
            "a void-like pair was not classified VoidLike/Voigt");
    const ContrastRecord r = classify_scalar_pair(1.0, 1.0e6);
    require(r.classification == ContrastClass::RigidLike &&
                r.rule == RuleSelection::Reuss,
            "a rigid-like pair was not classified RigidLike/Reuss");
    // The boundary is inclusive on the FINITE side (|ratio| <= 1e4).
    const ContrastRecord edge_hi =
        classify_scalar_pair(1.0, kContrastFiniteCeiling);
    require(edge_hi.classification == ContrastClass::Finite,
            "the upper contrast boundary is not Finite");
    const ContrastRecord edge_lo =
        classify_scalar_pair(1.0, 1.0 / kContrastFiniteCeiling);
    require(edge_lo.classification == ContrastClass::Finite,
            "the lower contrast boundary is not Finite");
  }

  return rep;
}

}  // namespace m6ref
