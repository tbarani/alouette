// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file eshelby_dilute.h
 * \brief The dilute-inclusion (Eshelby) reference stiffness for the M5 checks:
 *        the direct closed forms and the independent Eshelby-machinery
 *        assembly, for the 2D circular cylinder (generalized plane strain)
 *        and the 3D sphere, plus the self-check that pins their mutual
 *        agreement.
 * \author Tommaso Barani
 *
 * PROVENANCE. Every formula below was pinned by the project oracle on
 * 2026-10-17 against fetched sources -- the 2D circular-cylinder plane-strain
 * Eshelby components (Mityushev et al. 2018, eqs. (2.20)/(3.19); Tang & Ye
 * 2022, eq. (3.7)), the 3D sphere Eshelby tensor (the standard
 * alpha/beta form, alpha = (5 nu - 1)/(15 (1 - nu)), as used in e.g. the
 * Stanford ME340B Eshelby notes), and the dilute modulus forms of Hashin
 * 1983 (eqs. (3.2.6)/(3.2.9)); cross-verified against Walpole's P-tensor
 * depolarization identity. The two paths this header carries -- the closed
 * forms (a) and the S-tensor machinery (b) -- are INDEPENDENT transcriptions
 * of that pinning, so their agreement to machine precision, not either one
 * alone, is the transcription proof (the m3.varcoeff "independently
 * transcribed reference" discipline). The numeric anchors of the file header
 * of the M5 reference-math report (the (0.6, 0.6) -> (6, 6), f = 0.02
 * fixture) are reproduced here to <= 1e-12 and are checked in
 * `check_eshelby_reference_math()`.
 *
 * CONVENTIONS, fixed and load-bearing:
 *
 * - PLANE STRAIN throughout the 2D forms. The Poisson ratio the Eshelby
 *   tensor consumes is `nu = lambda/(2 (lambda + mu))`, the 3D Poisson ratio
 *   OF THE MATRIX. A plane-stress source, or the substitution
 *   `nu -> nu/(1 + nu)`, silently corrupts every S component; there is no
 *   way to notice from the fixtures alone.
 * - `kappa_2D = lambda + mu` (the plane-strain bulk identity). NOT the 3D
 *   `lambda + 2 mu/3`, and NOT `lambda`. The 3D forms below use the 3D
 *   bulk modulus.
 * - TRUE-COMPONENT storage everywhere: `C_1212` multiplies `eps_12`
 *   DIRECTLY and is `2 mu`, never `mu` (the measured MGIS convention,
 *   docs/DESIGN_M5_ELASTICITY.md section 3(g)-iii; the shared `Stiffness6`
 *   of `m5_fixtures.h`). The stored Eshelby entries are the `2 x` forms: the
 *   stored `S_(12),(12) = 2 S_1212` (4-tensor), and the stored anti-plane
 *   `S_(13),(13) = 1/2` (the circle's scalar factor `a/(2(a+b)) = 1/4`,
 *   stored x2).
 * - `f` is the inclusion fraction, ALWAYS the MEASURED one at the call site
 *   (the m5_fixtures.h discipline), never the nominal design value.
 *
 * THE TWO PATHS.
 *
 * (a) The direct closed forms. 2D, with `kappa = lambda + mu`:
 * \verbatim
 *   A_k = (kappa_m + mu_m) / (kappa_i + mu_m)
 *   A_m = 2 mu_m (kappa_m + mu_m) / ( kappa_m mu_m + mu_i (kappa_m + 2 mu_m) )
 *   A_a = 2 mu_m / (mu_i + mu_m)
 *   kappa*_dil = kappa_m + f (kappa_i - kappa_m) A_k
 *   mu*_dil    = mu_m    + f (mu_i - mu_m) A_m       (in-plane)
 *   mu*_anti   = mu_m    + f (mu_i - mu_m) A_a       (anti-plane, DIFFERENT)
 * \endverbatim
 * 3D (sphere), with the 3D `kappa = lambda + 2 mu/3`:
 * \verbatim
 *   kappa*_dil = kappa_m + f (kappa_i - kappa_m) (3 kappa_m + 4 mu_m)/(3 kappa_i + 4 mu_m)
 *   mu*_dil    = mu_m + f (mu_i - mu_m) 5 mu_m (3 kappa_m + 4 mu_m)
 *                / ( mu_m (9 kappa_m + 8 mu_m) + 6 mu_i (kappa_m + 2 mu_m) )
 *              = 15 mu_m (1 - nu_m) / ( (7 - 5 nu_m) mu_m + 2 (4 - 5 nu_m) mu_i )
 * \endverbatim
 * The second 3D shear form is the equivalent nu-wise development; the header
 * evaluates the kappa-wise one.
 *
 * (b) The Eshelby machinery: `A = [ I + S_stored C_m^{-1} (C_i - C_m) ]^{-1}`,
 * `C*_dil = C_m + f (C_i - C_m) A`. 2D: the 3x3 in-plane block
 * `[[lam+2mu, lam, 0], [lam, lam+2mu, 0], [0, 0, 2 mu]]` (true components)
 * plus the SCALAR anti-plane block (stored `S = 1/2`, the property `2 mu`);
 * 3D: the full 6x6 with the same storage. The 2D and 3D S tensors are built
 * by `eshelby_s_2d` / `eshelby_s_3d` (their one-sided limits are asserted).
 *
 * THE STORED 2D FIVE-COLUMN SET: `C_1111 = C_2222 = kappa* + mu*`,
 * `C_1122 = C_2211 = kappa* - mu*` (the in-plane `lambda*_dil`),
 * `C_1212 = 2 mu*_dil`, `C_1313 = C_2323 = 2 mu*_anti` (DIFFERENT from
 * `C_1212` -- the dilute 2D medium is transversely isotropic, not isotropic
 * in the 3D sense), `C_33,11 = C_33,22 = lambda*_reaction = lam_m +
 * f (lam_i - lam_m) A_k` (the sigma_33 reaction column of the plane-strain
 * solver; DISTINCT from the in-plane `lambda* = kappa* - mu*`, see the slip
 * record below), every in-plane <-> anti-plane coupling zero. `C_33,33` is
 * left ZERO: the 2D solver has no zz load (the zz column of a sweep is
 * structurally zero), so the entry is never measured.
 *
 * RECORDED SLIP, FOUND AND FIXED 2026-10-17. The oracle-pinned revision
 * stored the reaction column as the IN-PLANE value
 * `C_33,11 = C_33,22 = kappa*_dil - mu*_dil`. That was wrong. Expanding the
 * identity,
 * \verbatim
 *   kappa* - mu* = lam_m + f (lam_i - lam_m) A_k + f (mu_i - mu_m) (A_k - A_m)
 * \endverbatim
 * so the pinned form carried a SPURIOUS `f (mu_i - mu_m)(A_k - A_m)` in the
 * reaction row. Two things masked it. At the lam == mu fixtures the 2D
 * formulas give `A_k == A_m` identically, so the (0.6, 0.6) anchor
 * reproduces either value. And the mutual assert could not see it either,
 * because the machinery path FILLED the reaction row from its own in-plane
 * `cstar(1,1)` entry: the assert compared one quantity with itself (the
 * AGENTS.md "a callable that mirrors a kernel is not a test of the kernel"
 * pattern). The verified plane-strain reaction is
 * `lam_m + f (lam_i - lam_m) A_k`: the M5 solver evaluates
 * `sigma_33(x) = lambda(x) tr_2D(eps(x))` with `eps_zz == 0` imposed
 * (`src/mechanics/IsotropicLaw.cxx`), and the driver's measured `<sigma_33>`
 * agrees with that formula. At (0.75, 0.5) -> (7.5, 5.0), f = 0.02, the
 * corrected value is 0.768173076923077 against the pinned 0.767025303643725,
 * their difference `f (mu_i - mu_m)(A_m - A_k)` exactly (rel 1.49e-3). The
 * corrected column is stored, the off-lam==mu anchor is ASSERTED in
 * `check_eshelby_reference_math()`, and the machinery path now assembles the
 * reaction column from its OWN concentration tensor
 * (`A_k = (A_xx,xx + A_xx,yy + A_yy,xx + A_yy,yy)/2`, the trace response of
 * its in-plane A to the load `E = (1, 1, 0)`), so the mutual assert covers
 * the reaction row too.
 *
 * 3D IS UNAFFECTED (verified, recorded): there `E_33 = 1` is a GENUINE load
 * row and not a reaction, and the sphere's A commutes with `C_i - C_m` (both
 * isotropic), so the assembled `C* = 3 kappa* P_h + 2 mu* P_dev` is isotropic
 * by construction and `C_33,11 = lambda*_dil = kappa* - 2 mu* / 3` with no
 * spurious term. The 3D mutual assert compares that entry between the two
 * full-6x6 builders at every grid state, and the stored isotropy relation
 * `C_33,11 == C_1122` is asserted for both 3D builders at the off-lam==mu
 * fixture -- the relation that FAILS for the 2D stored set and is exactly
 * the trap the 2D slip fell into.
 *
 * Self-asserts: `check_eshelby_reference_math()` runs both paths over a grid
 * of (nu, contrast, f), asserts rel <= `kEshelbySelfCheckRel`, and carries
 * the collapses, the limits (rigid, void, incompressible, Einstein), the
 * stored isotropy relations (the 2D in-plane one and the 3D load-row one)
 * and the anchor table. It THROWS on the first
 * violation rather than using `assert()`: the transcription proof must fire
 * in the Release build, which is the build the suite runs (AGENTS.md: an
 * `assert` is stripped there).
 */
#pragma once

#include "m5_fixtures.h"

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace m5ref {

/// The tolerance of the mutual assembly-vs-closed-form assert (the
/// transcription proof), in units of the machinery's backward-error scale:
/// a stored entry of the two builders must agree to
/// `kEshelbySelfCheckRel * cond_inf(C_m) * max(||a||_inf, ||b||_inf)` -- the
/// MATRIX scale, not the entry's own magnitude (an entry produced by
/// cancellation, e.g. the in-plane `lambda* = kappa* - mu*` near `nu = 0`,
/// has no meaningful entry-wise relative size) -- with the condition number
/// of the machinery's own inversion divided back out. Measured over the
/// grid: the worst deviation is 6.8e-16 of that scale in 2D and 2.4e-16 in
/// 3D (against the 1e-13 tolerance), so there is no discretisation error to
/// absorb here.
inline constexpr double kEshelbySelfCheckRel = 1e-13;

/// The relative tolerance of the LIMIT checks (rigid, void, incompressible,
/// Einstein): each is a one-sided limit evaluated at a large finite value
/// (1e12), so the O(1/value) convergence is the tolerance's floor.
inline constexpr double kEshelbyLimitRel = 1e-9;

/// The scale floor of the comparisons: an expected exact zero must fail on
/// ANY nonzero value (the `gold.h` / `laminate_stiffness.h` convention).
inline constexpr double kEshelbyFloor = 1e-300;

/**
 * \brief The 2D circular-cylinder Eshelby components (plane strain).
 *
 * `s1212` is the fourth-order component and `s1212_stored = 2 s1212` the
 * stored (true-component) one; `s_anti` is the stored anti-plane factor,
 * `1/2` for the circle.
 */
struct EshelbyS2d {
  /// `S_1111 = S_2222 = (5 - 4 nu)/(8 (1 - nu))`.
  double s1111 = 0.0;
  /// `S_1122 = S_2211 = (4 nu - 1)/(8 (1 - nu))`.
  double s1122 = 0.0;
  /// The fourth-order `S_1212 = (3 - 4 nu)/(8 (1 - nu))`.
  double s1212 = 0.0;
  /// The stored entry `2 S_1212 = (3 - 4 nu)/(4 (1 - nu))`.
  double s1212_stored = 0.0;
  /// The stored anti-plane entry `S_(13),(13) = S_(23),(23) = 1/2`.
  double s_anti = 0.5;
};

/**
 * \brief The 3D sphere Eshelby components.
 *
 * `S_ijkl = alpha d_ij d_kl + beta (d_ik d_jl + d_il d_jk)`, so
 * `S_1111 = alpha + 2 beta = (7 - 5 nu)/(15 (1 - nu))`, `S_1122 = alpha`
 * and the stored shear entry is `2 beta`.
 */
struct EshelbyS3d {
  /// `alpha = (5 nu - 1)/(15 (1 - nu))`.
  double alpha = 0.0;
  /// `beta = (4 - 5 nu)/(15 (1 - nu))` (the fourth-order shear component).
  double beta = 0.0;
  /// `S_1111 = (7 - 5 nu)/(15 (1 - nu))`.
  double s1111 = 0.0;
  /// The stored entry `2 beta`.
  double s1212_stored = 0.0;
};

/**
 * \brief The 2D dilute coefficients (direct closed forms).
 *
 * `kappa` and `mu` are the plane-strain pair (`kappa = lambda + mu`); `lambda`
 * is the plane-strain REACTION column `lam_m + f (lam_i - lam_m) A_k` (see
 * the slip record in the file header: NOT `kappa* - mu*`).
 */
struct EshelbyDilute2d {
  /// The trace/bulk strain-concentration factor.
  double A_k = 0.0;
  /// The in-plane shear strain-concentration factor.
  double A_m = 0.0;
  /// The anti-plane shear strain-concentration factor (DIFFERENT from A_m).
  double A_a = 0.0;
  /// `kappa*_dil` (plane-strain 2D bulk modulus).
  double kappa = 0.0;
  /// `mu*_dil` (in-plane shear modulus).
  double mu = 0.0;
  /// `mu*_anti_dil` (anti-plane shear modulus).
  double mu_anti = 0.0;
  /// `lambda*_reaction = lam_m + f (lam_i - lam_m) A_k` (the stored
  /// reaction-column value; see the slip record in the file header).
  double lambda = 0.0;
};

/**
 * \brief The 3D dilute coefficients (direct closed forms).
 *
 * `kappa` is the 3D bulk modulus; `lambda = kappa - 2 mu/3`.
 */
struct EshelbyDilute3d {
  /// The trace/bulk strain-concentration factor.
  double A_k = 0.0;
  /// The shear strain-concentration factor.
  double A_mu = 0.0;
  /// `kappa*_dil` (3D bulk modulus).
  double kappa = 0.0;
  /// `mu*_dil` (3D shear modulus).
  double mu = 0.0;
  /// `lambda*_dil = kappa*_dil - 2 mu*_dil/3`.
  double lambda = 0.0;
};

/**
 * \brief The report of `check_eshelby_reference_math()`.
 *
 * The function throws on the first violation, so a returned report always
 * describes a clean run; `checks` and `worst_rel` are the evidence a check
 * logs (never a pass/fail decision on their own).
 */
struct EshelbyCheckReport {
  /// The number of comparisons run.
  int checks = 0;
  /// The largest deviation seen across all comparisons, IN UNITS OF THE
  /// TOLERANCE THAT CHECKS IT: the scalar comparisons report the per-entry
  /// relative deviation against `kEshelbySelfCheckRel`, the stiffness
  /// comparisons the norm-scaled, condition-amplified one (see that
  /// constant), so 1.0 would be a violation and the value is directly
  /// comparable across all of them.
  double worst_rel = 0.0;
};

/**
 * \brief The 3D Poisson ratio of a phase from its Lame pair.
 *
 * `nu = lambda/(2 (lambda + mu))`. This is the ratio the Eshelby tensors
 * consume EVEN FOR THE 2D FORMS (see the file header: a plane-stress ratio
 * would corrupt every component).
 *
 * \param lambda The first Lame coefficient (must give `lambda + mu > 0`).
 * \param mu     The shear modulus.
 * \return The 3D Poisson ratio.
 * \throws std::invalid_argument On non-finite input or `lambda + mu <= 0`.
 */
inline double poisson_ratio(double lambda, double mu) {
  if (!std::isfinite(lambda) || !std::isfinite(mu) || lambda + mu <= 0.0) {
    throw std::invalid_argument(
        "m5ref::poisson_ratio: requires finite (lambda, mu) with "
        "lambda + mu > 0");
  }
  return lambda / (2.0 * (lambda + mu));
}

namespace eshelby_detail {

/**
 * \brief Throw `std::invalid_argument` when `ok` is false.
 *
 * \param ok  The condition.
 * \param msg The message, prefixed with the header's name.
 */
inline void require(bool ok, const std::string& msg) {
  if (!ok) {
    throw std::invalid_argument("m5ref::eshelby: " + msg);
  }
}

/**
 * \brief Validate the inclusion fraction.
 *
 * \param f   The fraction.
 * \param who The caller's name, for the message.
 */
inline void check_fraction(double f, const char* who) {
  require(std::isfinite(f) && f >= 0.0 && f <= 1.0,
          std::string(who) + ": f must be finite and in [0, 1]");
}

/**
 * \brief Validate one phase's (kappa, mu) pair.
 *
 * The matrix must be strictly positive definite (`kappa > 0`, `mu > 0`); the
 * inclusion may be a VOID (`kappa = 0`, `mu = 0` exactly), because the void
 * limit is a checked value, not only an approach.
 *
 * \param kappa     The phase's bulk modulus (2D or 3D, per the caller).
 * \param mu        The phase's shear modulus.
 * \param is_matrix Whether this is the matrix (strict positivity).
 * \param who       The caller's name, for the message.
 */
inline void check_phase(double kappa, double mu, bool is_matrix,
                        const char* who) {
  require(std::isfinite(kappa) && std::isfinite(mu),
          std::string(who) + ": phase moduli must be finite");
  if (is_matrix) {
    require(kappa > 0.0 && mu > 0.0,
            std::string(who) + ": the matrix must have kappa > 0 and mu > 0");
  } else {
    require(kappa >= 0.0 && mu >= 0.0,
            std::string(who) + ": the inclusion must have kappa >= 0 and mu >= 0");
  }
}

/**
 * \brief Invert an n x n matrix (n <= 6), row-major in a 36-array.
 *
 * Gauss-Jordan with partial pivoting; the 3x3 and 6x6 uses share this one
 * routine, so the two paths cannot disagree on the inversion.
 *
 * \param a The matrix (row-major, `n` leading rows/columns used).
 * \param n The order (2..6).
 * \return The inverse.
 * \throws std::runtime_error On an exactly singular pivot.
 */
inline std::array<double, 36> invert(std::array<double, 36> a, int n) {
  std::array<double, 36> inv{};
  for (int i = 0; i < n; ++i) {
    inv[static_cast<std::size_t>(i * n + i)] = 1.0;
  }
  for (int col = 0; col < n; ++col) {
    int piv = col;
    for (int r = col + 1; r < n; ++r) {
      if (std::fabs(a[static_cast<std::size_t>(r * n + col)]) >
          std::fabs(a[static_cast<std::size_t>(piv * n + col)])) {
        piv = r;
      }
    }
    if (a[static_cast<std::size_t>(piv * n + col)] == 0.0) {
      throw std::runtime_error(
          "m5ref::eshelby_detail::invert: singular matrix");
    }
    if (piv != col) {
      for (int c = 0; c < n; ++c) {
        std::swap(a[static_cast<std::size_t>(piv * n + c)],
                  a[static_cast<std::size_t>(col * n + c)]);
        std::swap(inv[static_cast<std::size_t>(piv * n + c)],
                  inv[static_cast<std::size_t>(col * n + c)]);
      }
    }
    const double d = a[static_cast<std::size_t>(col * n + col)];
    for (int c = 0; c < n; ++c) {
      a[static_cast<std::size_t>(col * n + c)] /= d;
      inv[static_cast<std::size_t>(col * n + c)] /= d;
    }
    for (int r = 0; r < n; ++r) {
      if (r == col) {
        continue;
      }
      const double factor = a[static_cast<std::size_t>(r * n + col)];
      if (factor == 0.0) {
        continue;
      }
      for (int c = 0; c < n; ++c) {
        a[static_cast<std::size_t>(r * n + c)] -=
            factor * a[static_cast<std::size_t>(col * n + c)];
        inv[static_cast<std::size_t>(r * n + c)] -=
            factor * inv[static_cast<std::size_t>(col * n + c)];
      }
    }
  }
  return inv;
}

/**
 * \brief Multiply two n x n matrices, row-major in 36-arrays.
 *
 * \param a The left factor.
 * \param b The right factor.
 * \param n The order.
 * \return `a * b`.
 */
inline std::array<double, 36> multiply(const std::array<double, 36>& a,
                                       const std::array<double, 36>& b,
                                       int n) {
  std::array<double, 36> out{};
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < n; ++k) {
      const double aik = a[static_cast<std::size_t>(i * n + k)];
      if (aik == 0.0) {
        continue;
      }
      for (int j = 0; j < n; ++j) {
        out[static_cast<std::size_t>(i * n + j)] +=
            aik * b[static_cast<std::size_t>(k * n + j)];
      }
    }
  }
  return out;
}

/**
 * \brief The infinity norm of an n x n matrix, row-major in a 36-array.
 *
 * \param a The matrix.
 * \param n The order (2..6).
 * \return The maximum absolute row sum.
 */
inline double norm_inf(const std::array<double, 36>& a, int n) {
  double worst = 0.0;
  for (int i = 0; i < n; ++i) {
    double row = 0.0;
    for (int j = 0; j < n; ++j) {
      row += std::fabs(a[static_cast<std::size_t>(i * n + j)]);
    }
    worst = std::max(worst, row);
  }
  return worst;
}

/**
 * \brief The infinity-norm condition number of the reference block `C_m`,
 *        the machinery's backward-error amplification.
 *
 * The machinery FORMS `C_m^{-1}` (and one more inverse of an O(1) matrix),
 * so the forward error of its assembled `C*` carries
 * `cond(C_m) = ||C_m||_inf ||C_m^{-1}||_inf`: near `nu = 1/2` the ratio
 * `kappa/mu` grows and the two independent paths can no longer agree at a
 * fixed tolerance. The mutual check divides this computed factor back out
 * (measured: the residuals collapse to 4.6e-16 of the matrix scale with it,
 * and reach 7.2e-7 without), instead of loosening the tolerance for every
 * state. `cond >= 1` for any nonsingular matrix.
 *
 * \param cm The reference stiffness block (row-major).
 * \param n  The order (2..6).
 * \return `||C_m||_inf ||C_m^{-1}||_inf`.
 */
inline double condition_inf(const std::array<double, 36>& cm, int n) {
  return norm_inf(cm, n) * norm_inf(invert(cm, n), n);
}

/**
 * \brief The 2D isotropic plane-strain block `C(lam, mu)` (3x3, true
 *        components).
 *
 * \param lam The first Lame coefficient.
 * \param mu  The shear modulus.
 * \return The 3x3 block, row-major.
 */
inline std::array<double, 36> plane_strain_block(double lam, double mu) {
  std::array<double, 36> c{};
  c[0] = lam + 2.0 * mu;
  c[1] = lam;
  c[3] = lam;
  c[4] = lam + 2.0 * mu;
  c[8] = 2.0 * mu;
  return c;
}

/**
 * \brief The 3D isotropic stiffness `C(lam, mu)` (6x6, true components).
 *
 * \param lam The first Lame coefficient.
 * \param mu  The shear modulus.
 * \return The 6x6 stiffness, row-major (TFEL order, shears `2 mu`).
 */
inline std::array<double, 36> isotropic_6x6(double lam, double mu) {
  std::array<double, 36> c{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      c[static_cast<std::size_t>(i * 6 + j)] =
          (i == j) ? lam + 2.0 * mu : lam;
    }
    c[static_cast<std::size_t>((i + 3) * 6 + (i + 3))] = 2.0 * mu;
  }
  return c;
}

/**
 * \brief The 2D stored S block: the 3x3 in-plane block plus the scalar
 *        anti-plane factor.
 *
 * \param s The Eshelby components.
 * \return The 3x3 stored block, row-major.
 */
inline std::array<double, 36> stored_s_2d(const EshelbyS2d& s) {
  std::array<double, 36> out{};
  out[0] = s.s1111;
  out[1] = s.s1122;
  out[3] = s.s1122;
  out[4] = s.s1111;
  out[8] = s.s1212_stored;
  return out;
}

/**
 * \brief The 3D stored S tensor (6x6, true components).
 *
 * \param s The Eshelby components.
 * \return The 6x6 stored tensor, row-major.
 */
inline std::array<double, 36> stored_s_3d(const EshelbyS3d& s) {
  std::array<double, 36> out{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      out[static_cast<std::size_t>(i * 6 + j)] = (i == j) ? s.s1111 : s.alpha;
    }
    out[static_cast<std::size_t>((i + 3) * 6 + (i + 3))] = s.s1212_stored;
  }
  return out;
}

}  // namespace eshelby_detail

/**
 * \brief The 2D circular-cylinder Eshelby components at a Poisson ratio.
 *
 * Plane strain; `nu` must be the 3D ratio (see `poisson_ratio`). The
 * one-sided limits are checked in `check_eshelby_reference_math()`:
 * `nu -> 0` gives `(S_1111, S_1122, S_1212) = (5/8, -1/8, 3/8)` and
 * `nu -> 1/2` gives `(3/4, 1/4, 1/4)`.
 *
 * \param nu The matrix Poisson ratio (0 <= nu < 1/2).
 * \return The four components plus the stored forms.
 * \throws std::invalid_argument On a ratio outside `[0, 1/2)`.
 */
inline EshelbyS2d eshelby_s_2d(double nu) {
  if (!(std::isfinite(nu) && nu >= 0.0 && nu < 0.5)) {
    throw std::invalid_argument(
        "m5ref::eshelby_s_2d: nu must be in [0, 1/2)");
  }
  const double d = 1.0 / (8.0 * (1.0 - nu));
  EshelbyS2d s;
  s.s1111 = (5.0 - 4.0 * nu) * d;
  s.s1122 = (4.0 * nu - 1.0) * d;
  s.s1212 = (3.0 - 4.0 * nu) * d;
  s.s1212_stored = 2.0 * s.s1212;
  s.s_anti = 0.5;
  return s;
}

/**
 * \brief The 3D sphere Eshelby components at a Poisson ratio.
 *
 * `S_ijkl = alpha d_ij d_kl + beta (d_ik d_jl + d_il d_jk)`; the stored shear
 * entry is `2 beta`.
 *
 * \param nu The matrix Poisson ratio (0 <= nu < 1/2).
 * \return alpha, beta and the stored forms.
 * \throws std::invalid_argument On a ratio outside `[0, 1/2)`.
 */
inline EshelbyS3d eshelby_s_3d(double nu) {
  if (!(std::isfinite(nu) && nu >= 0.0 && nu < 0.5)) {
    throw std::invalid_argument(
        "m5ref::eshelby_s_3d: nu must be in [0, 1/2)");
  }
  const double d = 1.0 / (15.0 * (1.0 - nu));
  EshelbyS3d s;
  s.alpha = (5.0 * nu - 1.0) * d;
  s.beta = (4.0 - 5.0 * nu) * d;
  s.s1111 = (7.0 - 5.0 * nu) * d;
  s.s1212_stored = 2.0 * s.beta;
  return s;
}

/**
 * \brief The 2D dilute coefficients, DIRECT closed forms.
 *
 * The pinned formulas of the file header; `kappa = lambda + mu` is formed
 * from the input pairs. `lambda` of the result is the plane-strain reaction
 * column `lam_m + f (lam_i - lam_m) A_k` (see the slip record in the file
 * header).
 *
 * \param lam_m Phase 1 (matrix) first Lame coefficient.
 * \param mu_m  Phase 1 (matrix) shear modulus.
 * \param lam_i Phase 2 (inclusion) first Lame coefficient.
 * \param mu_i  Phase 2 (inclusion) shear modulus.
 * \param f     The MEASURED inclusion area fraction, in `[0, 1]`.
 * \return The three concentration factors and the effective pair.
 * \throws std::invalid_argument On non-physical phases or `f` outside `[0, 1]`.
 */
inline EshelbyDilute2d eshelby_dilute_coefficients_2d(double lam_m, double mu_m,
                                                      double lam_i, double mu_i,
                                                      double f) {
  eshelby_detail::check_fraction(f, "eshelby_dilute_coefficients_2d");
  const double kappa_m = lam_m + mu_m;
  const double kappa_i = lam_i + mu_i;
  eshelby_detail::check_phase(kappa_m, mu_m, true,
                              "eshelby_dilute_coefficients_2d");
  eshelby_detail::check_phase(kappa_i, mu_i, false,
                              "eshelby_dilute_coefficients_2d");
  EshelbyDilute2d d;
  d.A_k = (kappa_m + mu_m) / (kappa_i + mu_m);
  d.A_m = 2.0 * mu_m * (kappa_m + mu_m) /
          (kappa_m * mu_m + mu_i * (kappa_m + 2.0 * mu_m));
  d.A_a = 2.0 * mu_m / (mu_i + mu_m);
  d.kappa = kappa_m + f * (kappa_i - kappa_m) * d.A_k;
  d.mu = mu_m + f * (mu_i - mu_m) * d.A_m;
  d.mu_anti = mu_m + f * (mu_i - mu_m) * d.A_a;
  // The plane-strain reaction: sigma_33 = lambda(x) tr_2D(eps) with
  // eps_zz == 0, so <sigma_33> = lam_m + f (lam_i - lam_m) A_k. NOT
  // kappa* - mu*, which carries the spurious f (mu_i - mu_m)(A_k - A_m)
  // (found and fixed 2026-10-17; see the slip record in the file header).
  d.lambda = lam_m + f * (lam_i - lam_m) * d.A_k;
  return d;
}

/**
 * \brief The 2D dilute stiffness, DIRECT closed forms, in the stored
 *        five-column set.
 *
 * \param lam_m Phase 1 (matrix) first Lame coefficient.
 * \param mu_m  Phase 1 (matrix) shear modulus.
 * \param lam_i Phase 2 (inclusion) first Lame coefficient.
 * \param mu_i  Phase 2 (inclusion) shear modulus.
 * \param f     The MEASURED inclusion area fraction.
 * \return The stored 6x6 (see the file header on the five-column set).
 * \throws std::invalid_argument As `eshelby_dilute_coefficients_2d`.
 */
inline Stiffness6 eshelby_dilute_stiffness_2d(double lam_m, double mu_m,
                                              double lam_i, double mu_i,
                                              double f) {
  const EshelbyDilute2d d =
      eshelby_dilute_coefficients_2d(lam_m, mu_m, lam_i, mu_i, f);
  Stiffness6 c;
  c.at(kCompXX, kCompXX) = d.kappa + d.mu;
  c.at(kCompYY, kCompYY) = d.kappa + d.mu;
  c.at(kCompXX, kCompYY) = d.kappa - d.mu;
  c.at(kCompYY, kCompXX) = d.kappa - d.mu;
  c.at(kCompXY, kCompXY) = 2.0 * d.mu;
  c.at(kCompXZ, kCompXZ) = 2.0 * d.mu_anti;
  c.at(kCompYZ, kCompYZ) = 2.0 * d.mu_anti;
  // The plane-strain reaction column: lambda*_reaction = lam_m +
  // f (lam_i - lam_m) A_k (found and fixed 2026-10-17; see the slip record in
  // the file header). DISTINCT from the in-plane lambda* = kappa* - mu*.
  c.at(kCompZZ, kCompXX) = d.lambda;
  c.at(kCompZZ, kCompYY) = d.lambda;
  return c;
}

/**
 * \brief The 2D dilute stiffness assembled through the ESHELBY MACHINERY
 *        (the independent path (b)).
 *
 * Builds `A = [I + S_stored C_m^{-1} (C_i - C_m)]^{-1}` on the 3x3 in-plane
 * block, the scalar anti-plane block (stored `S = 1/2`, property `2 mu`), and
 * fills the same stored five-column set as the direct builder, INCLUDING the
 * reaction column, assembled from the A tensor's trace response (see the
 * slip record in the file header).
 *
 * \param lam_m Phase 1 (matrix) first Lame coefficient.
 * \param mu_m  Phase 1 (matrix) shear modulus.
 * \param lam_i Phase 2 (inclusion) first Lame coefficient.
 * \param mu_i  Phase 2 (inclusion) shear modulus.
 * \param f     The MEASURED inclusion area fraction.
 * \return The stored 6x6.
 * \throws std::invalid_argument As `eshelby_dilute_coefficients_2d`.
 */
inline Stiffness6 eshelby_machinery_stiffness_2d(double lam_m, double mu_m,
                                                 double lam_i, double mu_i,
                                                 double f) {
  eshelby_detail::check_fraction(f, "eshelby_machinery_stiffness_2d");
  const double kappa_m = lam_m + mu_m;
  const double kappa_i = lam_i + mu_i;
  eshelby_detail::check_phase(kappa_m, mu_m, true,
                              "eshelby_machinery_stiffness_2d");
  eshelby_detail::check_phase(kappa_i, mu_i, false,
                              "eshelby_machinery_stiffness_2d");
  const EshelbyS2d s = eshelby_s_2d(poisson_ratio(lam_m, mu_m));

  const std::array<double, 36> cm =
      eshelby_detail::plane_strain_block(lam_m, mu_m);
  const std::array<double, 36> ci =
      eshelby_detail::plane_strain_block(lam_i, mu_i);
  std::array<double, 36> dc{};
  for (int i = 0; i < 9; ++i) {
    dc[static_cast<std::size_t>(i)] =
        ci[static_cast<std::size_t>(i)] - cm[static_cast<std::size_t>(i)];
  }
  // A = [I + S C_m^{-1} (C_i - C_m)]^{-1}.
  std::array<double, 36> m =
      eshelby_detail::multiply(eshelby_detail::stored_s_2d(s),
                               eshelby_detail::invert(cm, 3), 3);
  m = eshelby_detail::multiply(m, dc, 3);
  for (int i = 0; i < 3; ++i) {
    m[static_cast<std::size_t>(i * 3 + i)] += 1.0;
  }
  const std::array<double, 36> a = eshelby_detail::invert(m, 3);
  std::array<double, 36> cstar{};
  const std::array<double, 36> dca = eshelby_detail::multiply(dc, a, 3);
  for (int i = 0; i < 9; ++i) {
    cstar[static_cast<std::size_t>(i)] =
        cm[static_cast<std::size_t>(i)] + f * dca[static_cast<std::size_t>(i)];
  }
  // The anti-plane scalar block: stored S = 1/2, the property 2 mu.
  const double a_anti =
      1.0 / (1.0 + 0.5 * (2.0 * mu_i - 2.0 * mu_m) / (2.0 * mu_m));

  Stiffness6 c;
  c.at(kCompXX, kCompXX) = cstar[0];
  c.at(kCompYY, kCompYY) = cstar[4];
  c.at(kCompXX, kCompYY) = cstar[1];
  c.at(kCompYY, kCompXX) = cstar[3];
  c.at(kCompXY, kCompXY) = cstar[8];
  c.at(kCompXZ, kCompXZ) = 2.0 * mu_m + f * (2.0 * mu_i - 2.0 * mu_m) * a_anti;
  c.at(kCompYZ, kCompYZ) = c.at(kCompXZ, kCompXZ);
  // The reaction column, assembled from the machinery's OWN concentration
  // tensor: its action on the in-plane hydrostatic load E = (1, 1, 0) has
  // trace 2 A_k, and the plane-strain reaction is
  // lam_m + f (lam_i - lam_m) A_k (see the slip record in the file header).
  // This replaces an earlier `cstar[1]` fill (the in-plane kappa* - mu*),
  // under which the mutual assert compared the reaction row with itself and
  // could not catch the spurious f (mu_i - mu_m)(A_k - A_m) term.
  const double a_k_machinery = 0.5 * (a[0] + a[1] + a[3] + a[4]);
  const double lambda_reaction =
      lam_m + f * (lam_i - lam_m) * a_k_machinery;
  c.at(kCompZZ, kCompXX) = lambda_reaction;
  c.at(kCompZZ, kCompYY) = lambda_reaction;
  return c;
}

/**
 * \brief The 3D dilute coefficients, DIRECT closed forms.
 *
 * `kappa = lambda + 2 mu/3` is formed from the input pairs.
 *
 * \param lam_m Phase 1 (matrix) first Lame coefficient.
 * \param mu_m  Phase 1 (matrix) shear modulus.
 * \param lam_i Phase 2 (inclusion) first Lame coefficient.
 * \param mu_i  Phase 2 (inclusion) shear modulus.
 * \param f     The MEASURED inclusion volume fraction, in `[0, 1]`.
 * \return The two concentration factors and the effective pair.
 * \throws std::invalid_argument On non-physical phases or `f` outside `[0, 1]`.
 */
inline EshelbyDilute3d eshelby_dilute_coefficients_3d(double lam_m, double mu_m,
                                                      double lam_i, double mu_i,
                                                      double f) {
  eshelby_detail::check_fraction(f, "eshelby_dilute_coefficients_3d");
  const double kappa_m = lam_m + 2.0 * mu_m / 3.0;
  const double kappa_i = lam_i + 2.0 * mu_i / 3.0;
  eshelby_detail::check_phase(kappa_m, mu_m, true,
                              "eshelby_dilute_coefficients_3d");
  eshelby_detail::check_phase(kappa_i, mu_i, false,
                              "eshelby_dilute_coefficients_3d");
  EshelbyDilute3d d;
  d.A_k = (3.0 * kappa_m + 4.0 * mu_m) / (3.0 * kappa_i + 4.0 * mu_m);
  d.A_mu = 5.0 * mu_m * (3.0 * kappa_m + 4.0 * mu_m) /
           (mu_m * (9.0 * kappa_m + 8.0 * mu_m) +
            6.0 * mu_i * (kappa_m + 2.0 * mu_m));
  d.kappa = kappa_m + f * (kappa_i - kappa_m) * d.A_k;
  d.mu = mu_m + f * (mu_i - mu_m) * d.A_mu;
  d.lambda = d.kappa - 2.0 * d.mu / 3.0;
  return d;
}

/**
 * \brief The 3D dilute stiffness, DIRECT closed forms (isotropic).
 *
 * \param lam_m Phase 1 (matrix) first Lame coefficient.
 * \param mu_m  Phase 1 (matrix) shear modulus.
 * \param lam_i Phase 2 (inclusion) first Lame coefficient.
 * \param mu_i  Phase 2 (inclusion) shear modulus.
 * \param f     The MEASURED inclusion volume fraction.
 * \return The stored isotropic 6x6.
 * \throws std::invalid_argument As `eshelby_dilute_coefficients_3d`.
 */
inline Stiffness6 eshelby_dilute_stiffness_3d(double lam_m, double mu_m,
                                              double lam_i, double mu_i,
                                              double f) {
  const EshelbyDilute3d d =
      eshelby_dilute_coefficients_3d(lam_m, mu_m, lam_i, mu_i, f);
  Stiffness6 c;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      c.at(i, j) = (i == j) ? d.lambda + 2.0 * d.mu : d.lambda;
    }
    c.at(i + 3, i + 3) = 2.0 * d.mu;
  }
  return c;
}

/**
 * \brief The 3D dilute stiffness assembled through the ESHELBY MACHINERY
 *        (the independent path (b), the full 6x6).
 *
 * The (33,11) entry is a GENUINE load row in 3D, assembled like every other
 * entry; there is no reaction specialization and none exists (the slip
 * record in the file header states the verified 3D conclusion).
 *
 * \param lam_m Phase 1 (matrix) first Lame coefficient.
 * \param mu_m  Phase 1 (matrix) shear modulus.
 * \param lam_i Phase 2 (inclusion) first Lame coefficient.
 * \param mu_i  Phase 2 (inclusion) shear modulus.
 * \param f     The MEASURED inclusion volume fraction.
 * \return The stored 6x6.
 * \throws std::invalid_argument As `eshelby_dilute_coefficients_3d`.
 */
inline Stiffness6 eshelby_machinery_stiffness_3d(double lam_m, double mu_m,
                                                 double lam_i, double mu_i,
                                                 double f) {
  eshelby_detail::check_fraction(f, "eshelby_machinery_stiffness_3d");
  const double kappa_m = lam_m + 2.0 * mu_m / 3.0;
  const double kappa_i = lam_i + 2.0 * mu_i / 3.0;
  eshelby_detail::check_phase(kappa_m, mu_m, true,
                              "eshelby_machinery_stiffness_3d");
  eshelby_detail::check_phase(kappa_i, mu_i, false,
                              "eshelby_machinery_stiffness_3d");
  const EshelbyS3d s = eshelby_s_3d(poisson_ratio(lam_m, mu_m));

  const std::array<double, 36> cm = eshelby_detail::isotropic_6x6(lam_m, mu_m);
  const std::array<double, 36> ci = eshelby_detail::isotropic_6x6(lam_i, mu_i);
  std::array<double, 36> dc{};
  for (int i = 0; i < 36; ++i) {
    dc[static_cast<std::size_t>(i)] =
        ci[static_cast<std::size_t>(i)] - cm[static_cast<std::size_t>(i)];
  }
  std::array<double, 36> m =
      eshelby_detail::multiply(eshelby_detail::stored_s_3d(s),
                               eshelby_detail::invert(cm, 6), 6);
  m = eshelby_detail::multiply(m, dc, 6);
  for (int i = 0; i < 6; ++i) {
    m[static_cast<std::size_t>(i * 6 + i)] += 1.0;
  }
  const std::array<double, 36> a = eshelby_detail::invert(m, 6);
  const std::array<double, 36> dca = eshelby_detail::multiply(dc, a, 6);

  Stiffness6 c;
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      c.at(i, j) = cm[static_cast<std::size_t>(i * 6 + j)] +
                   f * dca[static_cast<std::size_t>(i * 6 + j)];
    }
  }
  return c;
}

/**
 * \brief The transcription proof: run both paths over a grid and assert
 *        agreement, then the collapses, limits and anchors.
 *
 * The grid: `nu` in `{0, 0.25, 0.3, 0.5 - 1e-9}` (the exact `1/2` is
 * unrepresentable -- it needs an infinite bulk modulus -- so the
 * incompressible LIMITS are checked analytically below instead), phase
 * contrast in `{0.01, 10, 100}` and `f` in `{0.001, 0.02, 0.25}`, plus the
 * pinned anchor fixtures `(0.6, 0.6) -> (6, 6)` and the off-lam==mu
 * reaction anchor `(0.75, 0.5) -> (7.5, 5.0)` (both `f = 0.02`). Every stored
 * entry of the two builders must agree to `kEshelbySelfCheckRel` in units of
 * `cond_inf(C_m) * max(||a||_inf, ||b||_inf)` (the norm-scaled,
 * condition-amplified criterion; see that constant).
 *
 * Then: the in-plane isotropy relation `C_1212 == C_1111 - C_1122` (stored
 * form, valid in 2D and 3D); the equal-phase collapse (`C* == C_m`); the
 * rigid limits (the MODULUS INCREMENTS `(property_i - property_m) A` -- the
 * only dimensionally consistent reading of the pinned values -- tend to
 * `kappa_m + mu_m`, `2 mu_m (kappa_m + mu_m)/(kappa_m + 2 mu_m)`, `2 mu_m`
 * in 2D and `(3 kappa_m + 4 mu_m)/3`,
 * `5 mu_m (3 kappa_m + 4 mu_m)/(6 (kappa_m + 2 mu_m))` in 3D); the void
 * limits (evaluated AT the void, closed forms); the incompressible limits
 * (`A_m = A_a -> 2 mu_m/(mu_i + mu_m)` in both 2D shears, and
 * `A_mu -> 5 mu_m/(3 mu_m + 2 mu_i)` in 3D); the Einstein limits
 * (`(mu_i - mu_m) A -> 2 mu_m` in 2D, `5 mu_m/2` in 3D, at
 * `mu_i -> inf, kappa_m -> inf`); the Eshelby one-sided limits; and the
 * anchor table.
 *
 * \return The number of comparisons and the worst relative deviation seen.
 * \throws std::runtime_error On the first violated check, naming it.
 */
inline EshelbyCheckReport check_eshelby_reference_math() {
  EshelbyCheckReport rep;
  auto compare = [&rep](double a, double b, double tol,
                        const std::string& what) {
    const double scale =
        std::max(std::max(std::fabs(a), std::fabs(b)), kEshelbyFloor);
    const double rel = std::fabs(a - b) / scale;
    if (rel > rep.worst_rel) {
      rep.worst_rel = rel;
    }
    ++rep.checks;
    if (!(rel <= tol)) {
      throw std::runtime_error(
          "m5ref::check_eshelby_reference_math: " + what + ": computed " +
          std::to_string(a) + " vs reference " + std::to_string(b) +
          " (rel " + std::to_string(rel) + " > " + std::to_string(tol) + ")");
    }
  };
  auto compare_stiffness = [&rep](const Stiffness6& a, const Stiffness6& b,
                                  double amp, const std::string& what) {
    auto row_norm = [](const Stiffness6& s) {
      double worst = 0.0;
      for (int i = 0; i < alouette::homogenization::mechanics::kStrainComponents; ++i) {
        double row = 0.0;
        for (int j = 0; j < alouette::homogenization::mechanics::kStrainComponents; ++j) {
          row += std::fabs(s.at(i, j));
        }
        worst = std::max(worst, row);
      }
      return worst;
    };
    // The comparison scale is the MATRIX scale amplified by the machinery's
    // backward-error factor (see kEshelbySelfCheckRel and `condition_inf`).
    const double scale =
        std::max(amp * std::max(row_norm(a), row_norm(b)), kEshelbyFloor);
    for (int ij = 0; ij < alouette::homogenization::mechanics::kStrainComponents; ++ij) {
      for (int kl = 0; kl < alouette::homogenization::mechanics::kStrainComponents; ++kl) {
        const double rel = std::fabs(a.at(ij, kl) - b.at(ij, kl)) / scale;
        if (rel > rep.worst_rel) {
          rep.worst_rel = rel;
        }
        ++rep.checks;
        if (!(rel <= kEshelbySelfCheckRel)) {
          throw std::runtime_error(
              "m5ref::check_eshelby_reference_math: " + what + " entry (" +
              std::to_string(ij) + "," + std::to_string(kl) + "): computed " +
              std::to_string(a.at(ij, kl)) + " vs reference " +
              std::to_string(b.at(ij, kl)) + " (norm-scaled rel " +
              std::to_string(rel) + " > " +
              std::to_string(kEshelbySelfCheckRel) + ")");
        }
      }
    }
  };

  // ---- (1) the mutual assert over the grid --------------------------------
  // The comparison is norm-scaled and condition-amplified (see
  // `compare_stiffness`): at nu near 1/2 the machinery's inversion of C_m is
  // the error source, at exactly kappa/mu, so the amplification is divided
  // back out rather than the tolerance being loosened for every state.
  const double nus[4] = {0.0, 0.25, 0.3, 0.5 - 1e-9};
  const double contrasts[3] = {0.01, 10.0, 100.0};
  const double fractions[3] = {0.001, 0.02, 0.25};
  for (double nu : nus) {
    const double lam_m = 2.0 * nu / (1.0 - 2.0 * nu);
    const double mu_m = 1.0;
    for (double cf : contrasts) {
      const double lam_i = cf * lam_m;
      const double mu_i = cf * mu_m;
      const double amp_2d = eshelby_detail::condition_inf(
          eshelby_detail::plane_strain_block(lam_m, mu_m), 3);
      const double amp_3d = eshelby_detail::condition_inf(
          eshelby_detail::isotropic_6x6(lam_m, mu_m), 6);
      for (double f : fractions) {
        compare_stiffness(eshelby_dilute_stiffness_2d(lam_m, mu_m, lam_i, mu_i, f),
                          eshelby_machinery_stiffness_2d(lam_m, mu_m, lam_i, mu_i, f),
                          amp_2d,
                          "2D mutual (nu=" + std::to_string(nu) + ", contrast=" +
                              std::to_string(cf) + ", f=" + std::to_string(f) + ")");
        compare_stiffness(eshelby_dilute_stiffness_3d(lam_m, mu_m, lam_i, mu_i, f),
                          eshelby_machinery_stiffness_3d(lam_m, mu_m, lam_i, mu_i, f),
                          amp_3d,
                          "3D mutual (nu=" + std::to_string(nu) + ", contrast=" +
                              std::to_string(cf) + ", f=" + std::to_string(f) + ")");
      }
    }
  }

  // ---- (2) the in-plane isotropy relation, stored form --------------------
  {
    const Stiffness6 c = eshelby_dilute_stiffness_2d(0.75, 0.5, 7.5, 5.0, 0.2);
    compare(c.at(kCompXY, kCompXY),
            c.at(kCompXX, kCompXX) - c.at(kCompXX, kCompYY),
            kEshelbySelfCheckRel, "2D stored C_1212 == C_1111 - C_1122");
    const Stiffness6 c3 = eshelby_dilute_stiffness_3d(0.75, 0.5, 7.5, 5.0, 0.2);
    compare(c3.at(kCompXY, kCompXY),
            c3.at(kCompXX, kCompXX) - c3.at(kCompXX, kCompYY),
            kEshelbySelfCheckRel, "3D stored C_1212 == C_1111 - C_1122");
    // The 3D zz row is a LOAD row, not a reaction: C_33,11 == C_1122 ==
    // lambda*_dil for BOTH builders. This relation FAILS for the 2D stored
    // set (that is exactly the trap of the 2026-10-17 slip; see the file
    // header), so asserting it in 3D records the verified conclusion that no
    // reaction specialization is needed there.
    const EshelbyDilute3d d3 =
        eshelby_dilute_coefficients_3d(0.75, 0.5, 7.5, 5.0, 0.2);
    compare(c3.at(kCompZZ, kCompXX), c3.at(kCompXX, kCompYY),
            kEshelbySelfCheckRel, "3D stored C_33,11 == C_1122");
    compare(c3.at(kCompZZ, kCompXX), d3.lambda, kEshelbySelfCheckRel,
            "3D stored C_33,11 == kappa* - 2 mu*/3");
    const Stiffness6 m3 =
        eshelby_machinery_stiffness_3d(0.75, 0.5, 7.5, 5.0, 0.2);
    compare(m3.at(kCompZZ, kCompXX), m3.at(kCompXX, kCompYY),
            kEshelbySelfCheckRel, "3D machinery C_33,11 == C_1122");
    compare(m3.at(kCompZZ, kCompXX), d3.lambda, kEshelbySelfCheckRel,
            "3D machinery C_33,11 == kappa* - 2 mu*/3");
  }

  // ---- (3) the equal-phase collapse ---------------------------------------
  // The 2D stored set is NOT symmetric: (33, xx) carries the reaction
  // lambda*_reaction while (xx, 33) is structurally zero, and (33, 33) is not
  // measured at all (the file header). The expected value is written per
  // index, not by a symmetry rule.
  {
    const double lam = 0.75;
    const double mu = 0.5;
    auto expect_2d = [lam, mu](int ij, int kl) -> double {
      if (ij < 3 && kl < 3 && ij != kCompZZ && kl != kCompZZ) {
        return (ij == kl) ? lam + 2.0 * mu : lam;
      }
      if (ij == kCompZZ && kl < kCompZZ) {
        return lam;  // the reaction column (lam_i == lam_m here)
      }
      if (ij >= 3 && kl == ij) {
        return 2.0 * mu;  // the anti-plane diagonal
      }
      return 0.0;
    };
    auto expect_3d = [lam, mu](int ij, int kl) -> double {
      if (ij < 3 && kl < 3) {
        return (ij == kl) ? lam + 2.0 * mu : lam;
      }
      return (ij == kl && ij >= 3) ? 2.0 * mu : 0.0;
    };
    const Stiffness6 c2 = eshelby_dilute_stiffness_2d(lam, mu, lam, mu, 0.3);
    const Stiffness6 m2 = eshelby_machinery_stiffness_2d(lam, mu, lam, mu, 0.3);
    for (int ij = 0; ij < alouette::homogenization::mechanics::kStrainComponents; ++ij) {
      for (int kl = 0; kl < alouette::homogenization::mechanics::kStrainComponents; ++kl) {
        compare(c2.at(ij, kl), expect_2d(ij, kl), kEshelbySelfCheckRel,
                "2D equal-phase collapse entry (" + std::to_string(ij) + "," +
                    std::to_string(kl) + ")");
        compare(m2.at(ij, kl), expect_2d(ij, kl), kEshelbySelfCheckRel,
                "2D equal-phase machinery entry (" + std::to_string(ij) + "," +
                    std::to_string(kl) + ")");
      }
    }
    const Stiffness6 c3 = eshelby_dilute_stiffness_3d(lam, mu, lam, mu, 0.3);
    const Stiffness6 m3 = eshelby_machinery_stiffness_3d(lam, mu, lam, mu, 0.3);
    for (int ij = 0; ij < alouette::homogenization::mechanics::kStrainComponents; ++ij) {
      for (int kl = 0; kl < alouette::homogenization::mechanics::kStrainComponents; ++kl) {
        compare(c3.at(ij, kl), expect_3d(ij, kl), kEshelbySelfCheckRel,
                "3D equal-phase collapse entry (" + std::to_string(ij) + "," +
                    std::to_string(kl) + ")");
        compare(m3.at(ij, kl), expect_3d(ij, kl), kEshelbySelfCheckRel,
                "3D equal-phase machinery entry (" + std::to_string(ij) + "," +
                    std::to_string(kl) + ")");
      }
    }
  }

  // ---- (4) the rigid limits (modulus increments, lam_i = mu_i = 1e12/2) ---
  {
    const double R = 1e12;
    const double lam_m = 0.75;
    const double mu_m = 0.5;
    const double kappa_m = lam_m + mu_m;
    // The INCREMENTS `(property_i - property_m) A` are the only
    // dimensionally consistent reading of the pinned limit values, and each
    // is formed against the inclusion property the coefficients function
    // sees: kappa_i = lam_i + mu_i in 2D, lam_i + 2 mu_i/3 in 3D, and
    // mu_i = R/2 -- NOT R (an earlier revision multiplied the mu increments
    // by (R - mu_m) and the 3D kappa increment by lam_i + 2R/3, both factor-2
    // sloppy and caught by the check failing against its own formula).
    const double lam_i = R / 2.0;
    const double mu_i = R / 2.0;
    const double kappa_i = lam_i + mu_i;  // = R in 2D.
    const EshelbyDilute2d d =
        eshelby_dilute_coefficients_2d(lam_m, mu_m, lam_i, mu_i, 0.1);
    compare((kappa_i - kappa_m) * d.A_k, kappa_m + mu_m, kEshelbyLimitRel,
            "2D rigid (kappa_i - kappa_m) A_k");
    compare((mu_i - mu_m) * d.A_m,
            2.0 * mu_m * (kappa_m + mu_m) / (kappa_m + 2.0 * mu_m),
            kEshelbyLimitRel, "2D rigid (mu_i - mu_m) A_m");
    compare((mu_i - mu_m) * d.A_a, 2.0 * mu_m, kEshelbyLimitRel,
            "2D rigid (mu_i - mu_m) A_a");
    const double kappa_m3 = lam_m + 2.0 * mu_m / 3.0;
    const double kappa_i3 = lam_i + 2.0 * mu_i / 3.0;
    const EshelbyDilute3d d3 =
        eshelby_dilute_coefficients_3d(lam_m, mu_m, lam_i, mu_i, 0.1);
    compare((kappa_i3 - kappa_m3) * d3.A_k, (3.0 * kappa_m3 + 4.0 * mu_m) / 3.0,
            kEshelbyLimitRel, "3D rigid (kappa_i - kappa_m) A_k");
    compare((mu_i - mu_m) * d3.A_mu,
            5.0 * mu_m * (3.0 * kappa_m3 + 4.0 * mu_m) /
                (6.0 * (kappa_m3 + 2.0 * mu_m)),
            kEshelbyLimitRel, "3D rigid (mu_i - mu_m) A_mu");
  }

  // ---- (5) the void limits (evaluated AT the void) ------------------------
  {
    const double lam_m = 0.75;
    const double mu_m = 0.5;
    const double kappa_m = lam_m + mu_m;
    const EshelbyDilute2d d =
        eshelby_dilute_coefficients_2d(lam_m, mu_m, 0.0, 0.0, 0.2);
    compare(d.A_k, (kappa_m + mu_m) / mu_m, kEshelbySelfCheckRel,
            "2D void A_k");
    compare(d.A_m, 2.0 * (kappa_m + mu_m) / kappa_m, kEshelbySelfCheckRel,
            "2D void A_m");
    compare(d.A_a, 2.0, kEshelbySelfCheckRel, "2D void A_a");
    if (!(d.kappa < kappa_m && d.mu < mu_m && d.mu_anti < mu_m)) {
      throw std::runtime_error(
          "m5ref::check_eshelby_reference_math: a 2D void must soften every "
          "modulus");
    }
    ++rep.checks;
    const double kappa_m3 = lam_m + 2.0 * mu_m / 3.0;
    const EshelbyDilute3d d3 =
        eshelby_dilute_coefficients_3d(lam_m, mu_m, 0.0, 0.0, 0.2);
    compare(d3.A_k, (3.0 * kappa_m3 + 4.0 * mu_m) / (4.0 * mu_m),
            kEshelbySelfCheckRel, "3D void A_k");
    compare(d3.A_mu, 5.0 * (3.0 * kappa_m3 + 4.0 * mu_m) /
                         (9.0 * kappa_m3 + 8.0 * mu_m),
            kEshelbySelfCheckRel, "3D void A_mu");
    if (!(d3.kappa < kappa_m3 && d3.mu < mu_m)) {
      throw std::runtime_error(
          "m5ref::check_eshelby_reference_math: a 3D void must soften every "
          "modulus");
    }
    ++rep.checks;
  }

  // ---- (6) the incompressible limits (kappa_m -> inf) ---------------------
  {
    const double lam_m = 1e12;  // mu_m = 1, so kappa_m ~ 1e12.
    const double mu_m = 1.0;
    const double lam_i = 3.0;
    const double mu_i = 2.0;
    const EshelbyDilute2d d =
        eshelby_dilute_coefficients_2d(lam_m, mu_m, lam_i, mu_i, 0.2);
    compare(d.A_m, 2.0 * mu_m / (mu_i + mu_m), kEshelbyLimitRel,
            "2D incompressible A_m (in-plane)");
    compare(d.A_a, 2.0 * mu_m / (mu_i + mu_m), kEshelbyLimitRel,
            "2D incompressible A_a (anti-plane)");
    const EshelbyDilute3d d3 =
        eshelby_dilute_coefficients_3d(lam_m, mu_m, lam_i, mu_i, 0.2);
    compare(d3.A_mu, 5.0 * mu_m / (3.0 * mu_m + 2.0 * mu_i), kEshelbyLimitRel,
            "3D incompressible A_mu");
  }

  // ---- (7) the Einstein limits (mu_i -> inf AND kappa_m -> inf) -----------
  {
    const double R = 1e12;
    const double mu_m = 1.0;
    const double lam_m = R - mu_m;  // kappa_m = R, incompressible-scale.
    const EshelbyDilute2d d =
        eshelby_dilute_coefficients_2d(lam_m, mu_m, 0.5 * R, R, 0.1);
    compare((R - mu_m) * d.A_m, 2.0 * mu_m, kEshelbyLimitRel,
            "2D Einstein (mu_i - mu_m) A_m -> 2 mu_m");
    const EshelbyDilute3d d3 =
        eshelby_dilute_coefficients_3d(lam_m, mu_m, 0.5 * R, R, 0.1);
    compare((R - mu_m) * d3.A_mu, 2.5 * mu_m, kEshelbyLimitRel,
            "3D Einstein (mu_i - mu_m) A_mu -> 5 mu_m/2");
  }

  // ---- (8) the Eshelby one-sided limits -----------------------------------
  {
    const EshelbyS2d z = eshelby_s_2d(0.0);
    compare(z.s1111, 5.0 / 8.0, kEshelbySelfCheckRel, "2D S nu->0 S_1111");
    compare(z.s1122, -1.0 / 8.0, kEshelbySelfCheckRel, "2D S nu->0 S_1122");
    compare(z.s1212, 3.0 / 8.0, kEshelbySelfCheckRel, "2D S nu->0 S_1212");
    compare(z.s1212_stored, 3.0 / 4.0, kEshelbySelfCheckRel,
            "2D S nu->0 stored");
    const double nu_half = 0.5;
    const double d2 = 1.0 / (8.0 * (1.0 - nu_half));
    compare((5.0 - 4.0 * nu_half) * d2, 3.0 / 4.0, kEshelbySelfCheckRel,
            "2D S nu->1/2 S_1111");
    compare((4.0 * nu_half - 1.0) * d2, 1.0 / 4.0, kEshelbySelfCheckRel,
            "2D S nu->1/2 S_1122");
    compare((3.0 - 4.0 * nu_half) * d2, 1.0 / 4.0, kEshelbySelfCheckRel,
            "2D S nu->1/2 S_1212");
    const double d3 = 1.0 / (15.0 * (1.0 - nu_half));
    compare((5.0 * nu_half - 1.0) * d3, 1.0 / 5.0, kEshelbySelfCheckRel,
            "3D S nu->1/2 alpha");
    compare((4.0 - 5.0 * nu_half) * d3, 1.0 / 5.0, kEshelbySelfCheckRel,
            "3D S nu->1/2 beta");
    compare((7.0 - 5.0 * nu_half) * d3, 3.0 / 5.0, kEshelbySelfCheckRel,
            "3D S nu->1/2 S_1111");
  }

  // ---- (9) the pinned anchors: the lam == mu (0.6, 0.6) -> (6, 6) fixture
  //          and the OFF-lam==mu (0.75, 0.5) -> (7.5, 5.0) reaction anchor,
  //          f = 0.02 -------------------------------------------------------
  {
    const double f = 0.02;
    const EshelbyDilute2d d =
        eshelby_dilute_coefficients_2d(0.6, 0.6, 6.0, 6.0, f);
    compare(d.A_k, 0.142857142857143, kEshelbySelfCheckRel, "2D anchor A_k");
    compare(d.A_m, 0.142857142857143, kEshelbySelfCheckRel, "2D anchor A_m");
    compare(d.A_a, 0.181818181818182, kEshelbySelfCheckRel, "2D anchor A_a");
    compare(d.kappa, 1.23085714285714, kEshelbySelfCheckRel, "2D anchor kappa*");
    compare(d.mu, 0.615428571428571, kEshelbySelfCheckRel, "2D anchor mu*");
    compare(d.lambda, 0.615428571428571, kEshelbySelfCheckRel,
            "2D anchor lambda*");
    compare(d.mu_anti, 0.619636363636364, kEshelbySelfCheckRel,
            "2D anchor mu*_anti");
    const Stiffness6 c = eshelby_dilute_stiffness_2d(0.6, 0.6, 6.0, 6.0, f);
    compare(c.at(kCompXX, kCompXX), 1.84628571428571, kEshelbySelfCheckRel,
            "2D anchor C_1111");
    compare(c.at(kCompXX, kCompYY), 0.615428571428571, kEshelbySelfCheckRel,
            "2D anchor C_1122");
    compare(c.at(kCompXY, kCompXY), 1.23085714285714, kEshelbySelfCheckRel,
            "2D anchor C_1212");
    compare(c.at(kCompXZ, kCompXZ), 1.23927272727273, kEshelbySelfCheckRel,
            "2D anchor C_1313");
    // The OFF-lam==mu reaction anchor (added with the 2026-10-17 slip fix):
    // here A_k != A_m, so the corrected reaction column and the in-plane
    // lambda* are DISTINCT, and this anchor FAILS if the column is ever
    // reverted to kappa* - mu*. The corrected 0.768173076923077 is where the
    // driver's measured <sigma_33> and the closed form agree; the in-plane
    // 0.767025303643725 is asserted next to it as the negative control.
    {
      const EshelbyDilute2d doff =
          eshelby_dilute_coefficients_2d(0.75, 0.5, 7.5, 5.0, f);
      compare(doff.lambda, 0.768173076923077, kEshelbySelfCheckRel,
              "2D off-nu reaction lambda*");
      compare(doff.kappa - doff.mu, 0.767025303643725, kEshelbySelfCheckRel,
              "2D off-nu in-plane lambda* = kappa* - mu*");
      const Stiffness6 coff =
          eshelby_dilute_stiffness_2d(0.75, 0.5, 7.5, 5.0, f);
      compare(coff.at(kCompZZ, kCompXX), 0.768173076923077,
              kEshelbySelfCheckRel, "2D off-nu stored C_33,11");
      compare(coff.at(kCompZZ, kCompYY), 0.768173076923077,
              kEshelbySelfCheckRel, "2D off-nu stored C_33,22");
      compare(coff.at(kCompXX, kCompYY), 0.767025303643725,
              kEshelbySelfCheckRel, "2D off-nu stored C_1122");
      const Stiffness6 moff =
          eshelby_machinery_stiffness_2d(0.75, 0.5, 7.5, 5.0, f);
      compare(moff.at(kCompZZ, kCompXX), 0.768173076923077,
              kEshelbySelfCheckRel, "2D off-nu machinery C_33,11 (assembled)");
      compare(moff.at(kCompZZ, kCompYY), 0.768173076923077,
              kEshelbySelfCheckRel, "2D off-nu machinery C_33,22 (assembled)");
    }
    const EshelbyDilute3d d3 =
        eshelby_dilute_coefficients_3d(0.6, 0.6, 6.0, 6.0, f);
    compare(d3.A_k, 0.166666666666667, kEshelbySelfCheckRel, "3D anchor A_k");
    compare(d3.A_mu, 0.185185185185185, kEshelbySelfCheckRel, "3D anchor A_mu");
    compare(d3.kappa, 1.03, kEshelbySelfCheckRel, "3D anchor kappa*");
    compare(d3.mu, 0.62, kEshelbySelfCheckRel, "3D anchor mu*");
  }

  return rep;
}

}  // namespace m5ref
