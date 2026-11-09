// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file GreenOperator.cxx
 * \brief The tensor Green-operator symbol evaluator: the implementation.
 * \author Tommaso Barani
 *
 * The operator is Willot 2015's general modified operator (his eq. 24),
 * assembled PER LOCAL MODE from the difference symbols of the kind. This
 * file is where the physics of M5 lives, so the full derivation is
 * transcribed here, together with the traps that cost time elsewhere.
 *
 * THE SYMBOLS (physical units, M4's D6 amendment -- the per-axis 1/h is
 * kept so eps is a physical strain and C* comes out in physical units):
 *
 *   WillotHEX1  k_m = (e^{i q_m h_m} - 1) / h_m
 *                   = (2i/h_m) sin(q_m h_m / 2) e^{+i q_m h_m / 2},
 *               k*_m = conj(k_m) = (e^{-i q_m h_m} - 1) / h_m;
 *               with q_m h_m = 2 pi n_m / N_m this is exactly the gated M4
 *               scalar construction (same h_m = L_m/N_m bookkeeping, same
 *               complex assembly) -- the direct continuation of M4's
 *               WillotFD kind. (The frozen header's D2 bullet writes the
 *               pixel-unit shorthand k_i = e^{i q_i h} - 1; its D6
 *               paragraph -- and M4's gated form -- keep the 1/h, which is
 *               what is implemented here.)
 *   Continuum   k_m = i q_m, k*_m = -i q_m (the classical
 *               Moulinec-Suquet operator, the NEGATIVE CONTROL).
 *
 * THE REFERENCE ACOUSTIC TENSOR (C0 isotropic, lambda0/mu0):
 *
 *   A_ik = k*_j C0_ij,kl k_l
 *        = lambda0 k*_i k_k + mu0 (delta_ik |k|^2 + k_i k*_k),
 *   |k|^2 = k . k* = sum_m |k_m|^2 (Hermitian, real positive).
 *   The BACKWARD symbol sits on the STRESS slot and the forward one on
 *   the displacement slot -- the frozen header's ONE RECORDED DEVIATION
 *   from the printed pair: Willot 2015 eq. (24) prints the TRANSPOSE
 *   bracket [k_m C0_mj,kn k*_n], and the two coincide only at
 *   lambda0 == mu0, on real-symbol modes and on 1D-support fields (the
 *   paper's own nu = 0.25 3D fixtures have lambda == mu exactly, so its
 *   measurements are blind to the difference). The frozen header records
 *   the equilibrium residual as the referee: the implemented orientation
 *   4.9e-16, the printed one 8.3e-2. The implemented assembly is the
 *   equilibrium one.
 *
 * TRAP, measured-grade: A is NOT symmetric for the complex HEX1 symbols
 * (A_pn = conj(A_np) holds, A_pn = A_np does not: k_p conj(k_n) is not
 * conj(k_p) k_n). The 3x3 solve is therefore a GENERAL Gaussian
 * elimination with partial pivoting -- never a symmetric shortcut.
 *
 * THE OPERATOR (Willot 2015 eq. 24, and the EQUIVALENT structural route
 * the frozen header prescribes). The derivation's four-index form is
 *
 *   Gamma'_(ij),(pq) = 1/4 [ k_i Ainv(j,p) k*_q + k_i Ainv(j,q) k*_p +
 *                            k_j Ainv(i,p) k*_q + k_j Ainv(i,q) k*_p ]
 *   eps_corr = - Gamma' : tau,   the contraction running over the NINE
 *                                ORDERED tensor pairs (p, q),
 *
 * with (i,j) and (p,q) Cartesian pairs, TRUE tensor shears, and Ainv the
 * inverse of A above. This file implements the header's structural route
 * -- assemble through the displacement, no stored-contraction bookkeeping
 * to get wrong:
 *
 *   b_i = sum_j k*_j tau_ij   (the FULL symmetric tau: each stored shear
 *                             component contributes to BOTH of its rows)
 *   u   = - A^{-1} b
 *   eps_corr_(ij) = ( k_i u_j + k_j u_i ) / 2.
 *
 * TRAP, measured-grade: the derivation's 1/4 form is the operator ONLY
 * when the contraction runs over the nine ORDERED pairs, where each shear
 * pair (p, q) and its transpose (q, p) contribute twice. Folded onto the
 * SIX STORED components it needs the shear-column weight
 *
 *   w = (1, 1, 1, 2, 2, 2)   for   (xx, yy, zz, xy, xz, yz);
 *
 * with uniform 1/4 the six-component form is WRONG BY 2X ON EVERY SHEAR
 * COLUMN -- the frozen header records exactly this (its apply_operator
 * brief: "the naive stored form is WRONG BY 2X", residual 0.43 against
 * 4.9e-16 for the structural route). Measured on random symmetric tau
 * across four modes and both kinds: the structural route's discrete
 * equilibrium k*_j sigma_ij = 0 (sigma = C0:eps_corr + tau) holds at
 * 5.6e-16..3.1e-15 and EQUALS the nine-pair 1/4 contraction to
 * 1.3e-16..3.6e-16 relative, while uniform 1/4 over the six stored
 * components fails the identity at |k* sigma| = 1.45..4.90 -- O(1), an
 * operator that does not solve the problem it is named after. The
 * structural route needs none of that bookkeeping, which is why it is the
 * one implemented (the header's stated reason, verbatim).
 *
 * THE k = 0 MODE maps to ZERO, explicitly, guarded BEFORE any division
 * (|k|^2 == 0): the driver injects the applied mean strain AFTER
 * apply_operator(), and that ordering is what makes `<eps> = E` exact.
 *
 * SPECTRAL BUFFER SHAPE AND THE HERMITIAN WEIGHTS (docs/DESIGN_R2C.md
 * A3/A4). The configured (nx_, ny_, nz_) are the caller's SPECTRAL extents,
 * i.e. the backend's OUTBOX: the real box for c2c, `Nx/2+1` wide along x for
 * r2c. The per-mode loops iterate those extents and form the global mode as
 * `outbox low + local`; the wave-number tables stay full length. The
 * residual monitor's L2 sum multiplies each MODE by the Hermitian weight
 * (1 at `gx = 0` and at `gx = Nx/2` for even `Nx`, 2 otherwise when
 * `half_axis() == 0`; 1 for c2c), once per mode and not per component.
 *
 * THE CONTINUUM NYQUIST CONVENTION (the control's DECLARED identity,
 * design note section 3(c); Willot 2015 eqs. 13-14): at any mode whose
 * GLOBAL index along an even axis equals N_m/2 -- q_m = pi/h_m -- the
 * classical operator does not define a valid operator (its limit is
 * direction-dependent) and is replaced by the reference COMPLIANCE
 * S = (C0)^{-1}, built the way the frozen header specifies: the STORED
 * 6x6 reference stiffness (the normal block lambda0 / lambda0 + 2 mu0,
 * the SHEAR DIAGONAL 2 mu0, the true-component storage) is inverted, so
 * every convention -- the 1/(2 mu0) shear entries included -- carries by
 * construction rather than being hand-written. Willot's symmetrization
 * (his eq. 15) is recorded as his measured-inferior alternative and is
 * NOT implemented. A negative control with an undeclared convention is
 * not a control.
 * WillotHEX1 needs NO such convention: its symbol is REAL at q_m = pi
 * ((e^{i pi} - 1)/h = -2/h), so A and Gamma' stay Hermitian there -- which
 * is exactly why the discrete operator has no Nyquist pathology.
 *
 * ON THE FLY (design note section 3(h)): the symbols are evaluated at
 * every application, per mode -- a stored 6x6 complex table would be
 * ~9.7 GB at 256^3, while the per-mode assembly is a 3x3 inverse plus a
 * fixed contraction, noise against the transforms. The global-mode rule
 * of M2 applies verbatim: a rank holding local index li owns global mode
 * grid.ox0 + li; a local-only symbol collapses the operator at np = N, the
 * single most dangerous M2 bug class and a plausible-looking one.
 *
 * SELF-CHECKS of this assembly (true by construction; the gates pin them):
 *
 * (i)  Anti-plane: at k_z = 0 the (i3),(l3) block reduces to
 *      (1/2) k_i k*_l / (mu0 |k|^2) -- the block that makes the tensor
 *      problem reduce EXACTLY to the gated M4 scalar scheme in the
 *      gradient variables g_i = 2 eps_i3 (design note section 3(a)).
 *      The structural route shows it directly: A_3k = mu0 delta_3k |k|^2
 *      at k_z = 0 (the k_3 = k*_3 = 0 terms drop out), so
 *      u_3 = -b_3/(mu0 |k|^2) and eps_corr_(i3) = k_i u_3 / 2. Mapping to
 *      the gradient variables absorbs the 1/2 -- g_corr = 2 eps_corr =
 *      -G~ tau_l3 = -G~ (mu - mu0) g_l, the M4 scalar map verbatim -- so
 *      the fixed points and lambda* coincide to the solve tolerance
 *      (never the operator entries, never bit-identity).
 * (ii) Continuum: for k = i q, A is real symmetric and the route reduces
 *      to Willot 2015's closed forms (his eqs. 8/25/39).
 * (iii) Route equivalence: the structural route equals the derivation's
 *      nine-pair 1/4 contraction to 1.3e-16..3.6e-16 relative on the
 *      measured modes, with the same equilibrium residual -- the two are
 *      one operator, and only the structural one is implemented.
 *
 * At d = 2 nothing is special-cased: Nz = 1 gives kz = 0, so the k_3
 * symbols vanish naturally and the zz row/column follow; the anti-plane
 * components (13, 23) REMAIN LIVE (generalized plane strain) and are
 * carried through the same assembly. Nothing is zeroed by hand beyond
 * what the natural symbols do.
 */
#include "alouette/homogenization/mechanics/GreenOperator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace alouette {
namespace homogenization {
namespace mechanics {

namespace {

// pi as a named constant: M_PI is not defined under strict -std=c++20
// (CMAKE_CXX_EXTENSIONS is OFF in this project), and a bare literal is a
// magic number (house rule 6).
constexpr double kPi = 3.141592653589793238462643383279502884;

// The Cartesian axes of the 3x3 tensors. The component tables below are
// 3x3 even in a 2D run: under generalized plane strain the anti-plane
// components stay live, and only the symbols vanish along z.
constexpr int kCartesianAxes = 3;

// sigma_ij = lambda eps_mm delta_ij + 2 mu eps_ij: the stored shear
// components are TRUE tensor components, so the factor is 2, never 1
// (measured against MFront/MGIS; design note section 3(g)-iii). It also
// scales the stored stiffness' shear diagonal in the reference compliance.
constexpr double kIsotropicShearFactor = 2.0;

// The largest matrix the shared solver below inverts: the per-mode 3x3
// acoustic tensor and the once-per-call 6x6 stored reference stiffness.
constexpr int kMaxInvertSize = 6;

// Relative pivot floor of the Gauss-Jordan solves. Unreachable for both
// callers: positive lambda0/mu0 and |k|^2 > 0 make A Hermitian positive
// definite with eigenvalues in [mu0 |k|^2, (lambda0 + 2 mu0) |k|^2], and
// the stored 6x6 stiffness has det = (2 mu0)^2 (3 lambda0 + 2 mu0) *
// (2 mu0)^3 > 0. It exists so that a wrong configuration refuses loudly
// instead of dividing by ~0.
constexpr double kMinRelativePivot = 1e-12;

// The Hermitian pair weight of a STORED half-spectrum mode that is not
// self-conjugate: its partner U(-k) = conj(U(k)) is not stored, so a
// full-spectrum sum counts such a mode twice (docs/DESIGN_R2C.md sections 2
// and 6, the A4 amendment). The self-conjugate modes (gx = 0, and gx = Nx/2
// for even Nx) are stored once and weigh 1. The weight is per MODE: it
// multiplies all three force rows of that mode at once.
constexpr double kHermitianPairWeight = 2.0;
constexpr double kSelfConjugateWeight = 1.0;

// Component -> Cartesian pair (TFEL order, true tensor shear components:
// LocalLaw.h's kStrainComponents). The upper triangle is the stored set.
constexpr int kComponentCartesian[kSymComponents][2] = {
    {0, 0},  // 0: xx
    {1, 1},  // 1: yy
    {2, 2},  // 2: zz
    {0, 1},  // 3: xy
    {0, 2},  // 4: xz
    {1, 2},  // 5: yz
};

// The inverse table: Cartesian pair -> component index, for ANY ordered
// pair -- the table is symmetric because eps_ij = eps_ji, so a pair and
// its transpose name the same stored component. Using it with an ordered
// (i, j) is what lets the monitor index sigma_ij for every i, j without a
// min/max dance.
constexpr int kPairToComponent[kCartesianAxes][kCartesianAxes] = {
    {0, 3, 4},
    {3, 1, 5},
    {4, 5, 2},
};

// The two tables must be inverses of each other (compile-time self-check:
// a transposed pair would silently assemble the wrong physics).
constexpr bool pair_table_agrees(int a) {
  return kPairToComponent[kComponentCartesian[a][0]]
                         [kComponentCartesian[a][1]] == a;
}
static_assert(pair_table_agrees(0) && pair_table_agrees(1) &&
                  pair_table_agrees(2) && pair_table_agrees(3) &&
                  pair_table_agrees(4) && pair_table_agrees(5),
              "the component <-> Cartesian-pair tables must be inverses "
              "(TFEL order xx, yy, zz, xy, xz, yz)");

// Signed FFT frequency of an index n (n = 0..N-1). The M4 form, verbatim.
int signed_mode(int n, int N) { return (n < (N + 1) / 2) ? n : n - N; }

// sin(pi n / N) for a signed mode index n (|n| <= N/2).
double sin_pi_n_over_N(int n_signed, int N) {
  return std::sin(kPi * static_cast<double>(n_signed) /
                  static_cast<double>(N));
}

// Willot forward-difference symbol at a single mode, PHYSICAL units:
//   k_m = (e^{i q_m h_m} - 1)/h_m
//       = (2i/h_m) sin(q_m h_m/2) e^{+i q_m h_m/2}
//   real = -2 sin^2(pi n/N)/h, imag = +sin(2 pi n/N)/h.
// q_m h_m = 2 pi n/N (h_m = L_m/N_m), so the signed mode index and h
// carry the whole symbol -- exactly the gated M4 construction.
std::complex<double> willot_k(int n_signed, int N, double h) {
  const double s = sin_pi_n_over_N(n_signed, N);
  return {-2.0 * s * s / h, std::sin(2.0 * kPi * n_signed / N) / h};
}

// Willot backward-difference symbol k*_m = conj(k_m) (physical units):
//   real = -2 sin^2(pi n/N)/h, imag = -sin(2 pi n/N)/h.
std::complex<double> willot_kstar(int n_signed, int N, double h) {
  const double s = sin_pi_n_over_N(n_signed, N);
  return {-2.0 * s * s / h, -std::sin(2.0 * kPi * n_signed / N) / h};
}

// inv = a^{-1} for a GENERAL complex n x n matrix (n <= kMaxInvertSize),
// by Gauss-Jordan elimination with partial pivoting. Two callers with two
// very different characters share it -- the reference acoustic tensor
// (n = 3, per mode, Hermitian but NOT symmetric for the HEX1 symbols, so
// its complex structure must not be exploited) and the stored 6x6
// reference stiffness whose inverse is the Continuum kind's Nyquist
// compliance (n = 6, once per apply_operator call): one solver, one pivot
// policy, no second convention. Returns false when a pivot is negligible
// relative to the largest entry of a -- unreachable for these matrices
// (see kMinRelativePivot); the caller refuses loudly instead of using it.
bool invert_square(const std::complex<double> a[], int n,
                   std::complex<double> inv[]) {
  std::complex<double> m[kMaxInvertSize][2 * kMaxInvertSize];
  double scale = 0.0;
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      m[r][c] = a[n * r + c];
      m[r][n + c] = (r == c) ? std::complex<double>(1.0, 0.0)
                             : std::complex<double>(0.0, 0.0);
      scale = std::max(scale, std::abs(m[r][c]));
    }
  }
  for (int col = 0; col < n; ++col) {
    int pivot = col;
    for (int r = col + 1; r < n; ++r) {
      if (std::abs(m[r][col]) > std::abs(m[pivot][col])) {
        pivot = r;
      }
    }
    if (std::abs(m[pivot][col]) <= kMinRelativePivot * scale) {
      return false;
    }
    if (pivot != col) {
      for (int c = 0; c < 2 * n; ++c) {
        std::swap(m[col][c], m[pivot][c]);
      }
    }
    const std::complex<double> d = m[col][col];
    for (int c = 0; c < 2 * n; ++c) {
      m[col][c] /= d;
    }
    for (int r = 0; r < n; ++r) {
      if (r == col) {
        continue;
      }
      const std::complex<double> f = m[r][col];
      if (f == std::complex<double>(0.0, 0.0)) {
        continue;
      }
      for (int c = 0; c < 2 * n; ++c) {
        m[r][c] -= f * m[col][c];
      }
    }
  }
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      inv[n * r + c] = m[r][n + c];
    }
  }
  return true;
}

// S = (C0)^{-1} in the TFEL stored convention (true shear components),
// built THE WAY THE FROZEN HEADER SPECIFIES it: invert the stored 6x6
// reference stiffness -- the normal block (lambda0 off-diagonal, lambda0 +
// 2 mu0 on the diagonal) and the SHEAR DIAGONAL 2 mu0 -- so every
// convention (the 1/(2 mu0) shear entries included) carries by
// construction instead of being hand-written. This is the value the
// Continuum kind substitutes at its Nyquist modes (Willot 2015 eqs.
// 13-14).
//
// The header pins the inversion "once at construction"; the frozen
// private surface carries NO member to store it, so it is recomputed once
// per apply_operator call (a 6x6 inversion, no per-mode cost) -- the same
// matrix every call, since it is a pure function of lambda0 and mu0.
void reference_compliance(double lambda0, double mu0, double s[6][6]) {
  std::complex<double> c0[36];
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c < 6; ++c) {
      double value = 0.0;
      if (r < 3 && c < 3) {
        value = (r == c) ? lambda0 + kIsotropicShearFactor * mu0 : lambda0;
      } else if (r >= 3 && r == c) {
        value = kIsotropicShearFactor * mu0;
      }
      c0[6 * r + c] = std::complex<double>(value, 0.0);
    }
  }
  std::complex<double> inv[36];
  if (!invert_square(c0, 6, inv)) {
    // Unreachable: det = (2 mu0)^2 (3 lambda0 + 2 mu0) * (2 mu0)^3 > 0
    // for the constructor-validated references. Loud, never a garbage
    // compliance.
    throw std::runtime_error(
        "GreenOperator: the stored 6x6 reference stiffness cannot be "
        "inverted -- lambda0 and mu0 must be positive and finite");
  }
  // Real in, real out (every operation of the solve is on real values);
  // the imaginary parts are exactly 0 and the stored compliance is real.
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c < 6; ++c) {
      s[r][c] = inv[6 * r + c].real();
    }
  }
}

// True when the GLOBAL mode index along some even axis is the Nyquist
// index N_m/2 (q_m = pi/h_m): the Continuum kind's declared convention
// applies there, and only there.
bool is_nyquist_mode(const int global[3], const int dims[3]) {
  for (int m = 0; m < kCartesianAxes; ++m) {
    if (dims[m] % 2 == 0 && global[m] == dims[m] / 2) {
      return true;
    }
  }
  return false;
}

// The per-mode configuration the symbol assembly consumes: the kind's
// symbol table (HEX1 / continuum), the reference constants and, for the
// Continuum control, its declared Nyquist compliance replacement. Built
// once per apply_operator call (its 6x6 inversion is once-per-call there)
// and once per symbol() call.
//
// ONE ASSEMBLY, TWO FRONTS (the D13 requirement). symbol_action() below is
// the single per-mode source of the 6x6 strain Green matrix: apply_operator
// feeds it the polarisation mode and gets the correction mode, symbol()
// feeds it the six unit vectors and gets the matrix columns. The Newton
// driver's J = I - Ghat (K - C0) therefore CANNOT drift from the operator
// that defines the fixed point -- there is only one place to change.
struct SymbolContext {
  GreenOperatorKind kind{GreenOperatorKind::WillotHEX1};
  double lambda0{0.0};
  double mu0{0.0};
  int dims[3]{0, 0, 0};
  double h[3]{0.0, 0.0, 0.0};
  bool has_compliance{false};
  double compliance[6][6]{};
};

// \brief Fill the per-mode context (see SymbolContext).
// \param kind        Which operator.
// \param lambda0     The reference first Lamé coefficient.
// \param mu0         The reference shear modulus.
// \param dims        The GLOBAL extents (for signed_mode and the Nyquist test).
// \param h           The physical grid spacings.
// \param ctx         OUT: the context; the compliance is computed only for
//                    the Continuum kind (its declared convention).
void build_symbol_context(GreenOperatorKind kind, double lambda0, double mu0,
                          const int dims[3], const double h[3],
                          SymbolContext& ctx) {
  ctx.kind = kind;
  ctx.lambda0 = lambda0;
  ctx.mu0 = mu0;
  for (int m = 0; m < kCartesianAxes; ++m) {
    ctx.dims[m] = dims[m];
    ctx.h[m] = h[m];
  }
  ctx.has_compliance = (kind == GreenOperatorKind::Continuum);
  if (ctx.has_compliance) {
    reference_compliance(lambda0, mu0, ctx.compliance);
  }
}

/**
 * \brief The per-mode action of the operator: `out = Ghat(k) tau`, the
 *        6-vector form of the structural route.
 *
 * This is the ONE transcription of the file header's derivation (the
 * difference symbols of the kind, the k = 0 zero guard, the Continuum
 * Nyquist compliance branch, the acoustic tensor with the backward symbol
 * on the stress slot, and the symmetrized displacement gradient). The
 * sequence of operations reproduces the original fused apply_operator
 * loop statement by statement, so the fixed-point path stays bit-identical
 * (the m5 gates are pinned); `apply_operator` calls this per mode with the
 * polarisation and `symbol()` calls it six times with the unit vectors.
 *
 * \param ctx    The per-mode configuration (kind, references, dims, h).
 * \param global The GLOBAL mode indices (M2 rule: local index + offset).
 * \param q      The physical wave numbers at that global mode.
 * \param tau    The polarisation mode (6 true-shear components).
 * \param out    OUT: the correction mode (6 true-shear components).
 * \throws std::runtime_error If the reference acoustic tensor is singular
 *         (unreachable for positive lambda0/mu0; loud, never garbage).
 */
void symbol_action(const SymbolContext& ctx, const int global[3],
                   const double q[3], const std::complex<double> tau[6],
                   std::complex<double> out[6]) {
  // The difference symbols of the kind at this mode.
  std::complex<double> km[3];
  std::complex<double> ksm[3];
  if (ctx.kind == GreenOperatorKind::WillotHEX1) {
    for (int m = 0; m < kCartesianAxes; ++m) {
      const int n = signed_mode(global[m], ctx.dims[m]);
      km[m] = willot_k(n, ctx.dims[m], ctx.h[m]);
      ksm[m] = willot_kstar(n, ctx.dims[m], ctx.h[m]);
    }
  } else {
    for (int m = 0; m < kCartesianAxes; ++m) {
      km[m] = std::complex<double>(0.0, q[m]);
      ksm[m] = std::complex<double>(0.0, -q[m]);
    }
  }

  // |k|^2 = k . k* = sum_m |k_m|^2 (real; exactly 0 at the DC mode).
  double ksq = 0.0;
  for (int m = 0; m < kCartesianAxes; ++m) {
    ksq += std::norm(km[m]);
  }

  // ---- the k = 0 mode: zero, explicitly, BEFORE any division. The
  // driver injects the applied mean strain after this call; the ordering
  // is what makes <eps> = E exact.
  if (ksq == 0.0) {
    for (int a = 0; a < kSymComponents; ++a) {
      out[a] = std::complex<double>(0.0, 0.0);
    }
    return;
  }

  // ---- the Continuum Nyquist convention (the control's DECLARED
  // identity): the whole operator is replaced by the compliance there.
  // WillotHEX1 never takes this branch (its symbol is real at q_m = pi --
  // no convention needed).
  if (ctx.kind == GreenOperatorKind::Continuum &&
      is_nyquist_mode(global, ctx.dims)) {
    for (int a = 0; a < kSymComponents; ++a) {
      std::complex<double> corr{0.0, 0.0};
      for (int b = 0; b < kSymComponents; ++b) {
        corr -= ctx.compliance[a][b] * tau[b];
      }
      out[a] = corr;
    }
    return;
  }

  // ---- the equilibrium right-hand side, THROUGH THE DISPLACEMENT:
  //   b_i = sum_j k*_j tau_ij.
  // The stored set reconstructs the FULL symmetric tau (each shear
  // component enters BOTH b rows); getting this fold wrong is the 2x trap
  // of the file header.
  std::complex<double> b[3] = {};
  for (int c = 0; c < kSymComponents; ++c) {
    const int i = kComponentCartesian[c][0];
    const int j = kComponentCartesian[c][1];
    b[i] += ksm[j] * tau[c];
    if (i != j) {
      b[j] += ksm[i] * tau[c];
    }
  }

  // ---- the reference acoustic tensor A (the BACKWARD symbol on the
  // stress slot -- the recorded deviation from the printed eq. (24) pair):
  // A_ik = lambda0 k*_i k_k + mu0 (delta_ik |k|^2 + k_i k*_k).
  std::complex<double> a[9];
  for (int p = 0; p < kCartesianAxes; ++p) {
    for (int s = 0; s < kCartesianAxes; ++s) {
      a[3 * p + s] = ctx.lambda0 * ksm[p] * km[s] +
                     ctx.mu0 * ((p == s ? ksq : 0.0) + km[p] * ksm[s]);
    }
  }

  // NOT symmetric for the HEX1 symbols (A_pn = conj(A_np), but
  // A_pn != A_np): a general complex 3x3 inverse, partial pivoting.
  std::complex<double> ainv[9];
  if (!invert_square(a, 3, ainv)) {
    throw std::runtime_error(
        "GreenOperator: singular reference acoustic tensor at global mode (" +
        std::to_string(global[0]) + ", " + std::to_string(global[1]) + ", " +
        std::to_string(global[2]) + ")");
  }

  // u = -A^{-1} b (A u = -b).
  std::complex<double> u[3] = {};
  for (int i = 0; i < kCartesianAxes; ++i) {
    std::complex<double> acc{0.0, 0.0};
    for (int m = 0; m < kCartesianAxes; ++m) {
      acc += ainv[3 * i + m] * b[m];
    }
    u[i] = -acc;
  }

  // ---- eps_corr_(ij) = ( k_i u_j + k_j u_i ) / 2, the symmetrized
  // displacement gradient (the 1/4 of eq. 24 obtained without any
  // stored-contraction bookkeeping).
  for (int c = 0; c < kSymComponents; ++c) {
    const int i = kComponentCartesian[c][0];
    const int j = kComponentCartesian[c][1];
    out[c] = 0.5 * (km[i] * u[j] + km[j] * u[i]);
  }
}

}  // namespace

GreenOperator::GreenOperator(int nx, int ny, int nz, const SpectralGrid& grid,
                             int d, GreenOperatorKind kind, double lambda0,
                             double mu0, int half_axis)
    : kind_(kind),
      lambda0_(lambda0),
      mu0_(mu0),
      d_(d),
      half_axis_(half_axis),
      nx_(nx),
      ny_(ny),
      nz_(nz),
      grid_(grid) {
  if (nx_ <= 0 || ny_ <= 0 || nz_ <= 0) {
    throw std::invalid_argument(
        "GreenOperator: local extents (nx, ny, nz) must be positive");
  }
  if (d_ != 2 && d_ != 3) {
    throw std::invalid_argument("GreenOperator: d must be 2 (2D) or 3 (3D)");
  }
  if (half_axis_ != -1 && half_axis_ != 0) {
    throw std::invalid_argument(
        "GreenOperator: half_axis must be -1 (c2c, full spectrum) or 0 (r2c "
        "half spectrum along x)");
  }
  if (!(lambda0_ > 0.0) || !std::isfinite(lambda0_) || !(mu0_ > 0.0) ||
      !std::isfinite(mu0_)) {
    throw std::invalid_argument(
        "GreenOperator: lambda0 and mu0 must be positive and finite");
  }
  if (grid_.Nx <= 0 || grid_.Ny <= 0 || grid_.Nz <= 0) {
    throw std::invalid_argument(
        "GreenOperator: grid global extents must be positive");
  }
  // The symbols are evaluated on the fly (file header); nothing per mode
  // is stored, so there is nothing else to assemble here.
}

void GreenOperator::symbol(int gi, int gj, int gk,
                          std::complex<double> out[36]) const {
  if (gi < 0 || gi >= grid_.Nx || gj < 0 || gj >= grid_.Ny || gk < 0 ||
      gk >= grid_.Nz) {
    throw std::invalid_argument(
        "GreenOperator::symbol: the GLOBAL mode indices must lie in [0, N) "
        "along every axis (got (" +
        std::to_string(gi) + ", " + std::to_string(gj) + ", " +
        std::to_string(gk) + ") for a " + std::to_string(grid_.Nx) + " x " +
        std::to_string(grid_.Ny) + " x " + std::to_string(grid_.Nz) +
        " grid)");
  }

  const int dims[3] = {grid_.Nx, grid_.Ny, grid_.Nz};
  const double h[3] = {grid_.dx, grid_.dy, grid_.dz};
  SymbolContext ctx;
  build_symbol_context(kind_, lambda0_, mu0_, dims, h, ctx);

  const int global[3] = {gi, gj, gk};
  // The physical wave numbers at that GLOBAL mode (the grid's tables are
  // FFT-ordered by global index -- the M2 rule at the symbol level: the
  // caller passes local + offset, and this indexing is the global one).
  const double q[3] = {grid_.kx[static_cast<std::size_t>(gi)],
                       grid_.ky[static_cast<std::size_t>(gj)],
                       grid_.kz[static_cast<std::size_t>(gk)]};

  // Column d of the 6x6 matrix: the action on the unit polarisation e_d.
  // Row-major out[a*6+b], row = the correction component a, column = the
  // polarisation component b (the header's contract). One assembly, two
  // fronts: this is exactly the operator apply_operator applies per mode.
  for (int d = 0; d < kSymComponents; ++d) {
    std::complex<double> unit[6] = {};
    unit[d] = std::complex<double>(1.0, 0.0);
    std::complex<double> col[6];
    symbol_action(ctx, global, q, unit, col);
    for (int a = 0; a < kSymComponents; ++a) {
      out[a * kSymComponents + d] = col[a];
    }
  }
}

void GreenOperator::apply_operator(
    const std::vector<Field<std::complex<double>>>& tau_hat,
    std::vector<Field<std::complex<double>>>& eps_corr_hat) const {
  if (tau_hat.size() != static_cast<std::size_t>(kSymComponents) ||
      eps_corr_hat.size() != static_cast<std::size_t>(kSymComponents)) {
    throw std::invalid_argument(
        "GreenOperator::apply_operator: needs the 6 polarisation fields "
        "and the 6 correction fields (TFEL order, true shear components)");
  }
  for (int a = 0; a < kSymComponents; ++a) {
    const std::array<int, 3> in = tau_hat[static_cast<std::size_t>(a)].shape3();
    const std::array<int, 3> out =
        eps_corr_hat[static_cast<std::size_t>(a)].shape3();
    if (in[0] != nx_ || in[1] != ny_ || in[2] != nz_ || out[0] != nx_ ||
        out[1] != ny_ || out[2] != nz_) {
      throw std::invalid_argument(
          "GreenOperator::apply_operator: every field must carry the "
          "configured local slab extents (nx, ny, nz)");
    }
  }

  // The Continuum Nyquist replacement, S = (C0)^{-1}, is a pure function
  // of (lambda0_, mu0_) -- computed once per call, only for the kind that
  // declares the convention (see reference_compliance for why this is not
  // a constructor member).
  const int dims[3] = {grid_.Nx, grid_.Ny, grid_.Nz};
  const int off[3] = {grid_.ox0, grid_.oy0, grid_.oz0};
  const double h[3] = {grid_.dx, grid_.dy, grid_.dz};
  SymbolContext ctx;
  build_symbol_context(kind_, lambda0_, mu0_, dims, h, ctx);

  std::complex<double>* out[6];
  const std::complex<double>* tau[6];
  for (int a = 0; a < kSymComponents; ++a) {
    out[a] = eps_corr_hat[static_cast<std::size_t>(a)].data();
    tau[a] = tau_hat[static_cast<std::size_t>(a)].data();
  }

  for (int kk = 0; kk < nz_; ++kk) {
    for (int jj = 0; jj < ny_; ++jj) {
      for (int ii = 0; ii < nx_; ++ii) {
        const std::size_t idx =
            static_cast<std::size_t>(ii) +
            static_cast<std::size_t>(nx_) *
                (static_cast<std::size_t>(jj) +
                 static_cast<std::size_t>(ny_) * static_cast<std::size_t>(kk));

        // The GLOBAL mode index (M2 rule: off + local), and the physical
        // wave numbers from the grid's tables at that index.
        const int global[3] = {off[0] + ii, off[1] + jj, off[2] + kk};
        const double q[3] = {grid_.kx_at(ii), grid_.ky_at(jj),
                             grid_.kz_at(kk)};

        // The ONE per-mode assembly (symbol_action): the same function
        // symbol() probes with the unit vectors, so the operator the Newton
        // driver linearizes cannot drift from the operator applied here.
        // The register copies are arithmetic-free: the sequence of floating
        // operations is the original fused loop's, statement for statement.
        std::complex<double> tau_mode[6];
        for (int a = 0; a < kSymComponents; ++a) {
          tau_mode[a] = tau[a][idx];
        }
        std::complex<double> out_mode[6];
        symbol_action(ctx, global, q, tau_mode, out_mode);
        for (int a = 0; a < kSymComponents; ++a) {
          out[a][idx] = out_mode[a];
        }
      }
    }
  }
}

double GreenOperator::residual_norm2_local(
    const std::vector<Field<std::complex<double>>>& eps_hat,
    const std::vector<Field<std::complex<double>>>& tau_hat) const {
  if (eps_hat.size() != static_cast<std::size_t>(kSymComponents) ||
      tau_hat.size() != static_cast<std::size_t>(kSymComponents)) {
    throw std::invalid_argument(
        "GreenOperator::residual_norm2_local: needs the 6 strain fields and "
        "the 6 polarisation fields (TFEL order, true shear components)");
  }
  for (int a = 0; a < kSymComponents; ++a) {
    const std::array<int, 3> e =
        eps_hat[static_cast<std::size_t>(a)].shape3();
    const std::array<int, 3> t =
        tau_hat[static_cast<std::size_t>(a)].shape3();
    if (e[0] != nx_ || e[1] != ny_ || e[2] != nz_ || t[0] != nx_ ||
        t[1] != ny_ || t[2] != nz_) {
      throw std::invalid_argument(
          "GreenOperator::residual_norm2_local: every field must carry the "
          "configured local slab extents (nx, ny, nz)");
    }
  }

  const int dims[3] = {grid_.Nx, grid_.Ny, grid_.Nz};
  const int off[3] = {grid_.ox0, grid_.oy0, grid_.oz0};
  const double h[3] = {grid_.dx, grid_.dy, grid_.dz};

  // The monitor is the spectral stress divergence of the CURRENT iterate,
  // reconstructed from the polarisation identity sigma = C0:eps + tau (no
  // extra transforms): r_i = sum_j k*_j sigma_hat_ij.
  //
  // THE SYMBOLS ARE ALWAYS THE HEX1 BACKWARD PHYSICAL SYMBOLS
  // (willot_kstar), INDEPENDENT OF THE OPERATOR KIND -- exactly as M4
  // fills its sym_res_ unconditionally: the monitor judges the DISCRETE
  // equilibrium, so the Continuum control's pathology shows up as a
  // residual instead of being hidden by judging the control against its
  // own continuum equilibrium.
  //
  // The row range is ALL THREE FORCE ROWS always: the equilibrium
  // sigma_ij,j = 0 has one row per force direction, and in a 2D
  // generalized-plane-strain run the x3 row (k*_0 sigma_13 + k*_1
  // sigma_23 = 0) IS the anti-plane equilibrium — omitting it made the
  // anti-plane loads converge vacuously after one iteration (found by
  // the m5.antiplane_reduction gate, 2026-10-17; the operator itself was
  // proven correct by forcing the iteration count). The divergence
  // COLUMNS run over the axes only (j = 0..d-1; at d = 2 the kz = 0
  // symbols vanish anyway). The C0:eps trace carries eps_zz even at
  // d = 2 (generalized plane strain: sigma_11 = lambda0 (eps_xx +
  // eps_yy + eps_zz) + 2 mu0 eps_xx).
  //
  // The local sum below is serial; the caller does the MPI_Allreduce and
  // the normalisation by the mean stress (Parseval under the unnormalised
  // forward transform, as in M4).
  //
  // HERMITIAN WEIGHTS (docs/DESIGN_R2C.md A4): the stored spectrum is the
  // full one for c2c (weight 1 everywhere) and the half along x for r2c. In
  // the latter case every stored mode whose kx is neither 0 nor the Nyquist
  // index Nx/2 stands for its un-stored conjugate partner and is counted
  // twice; the self-conjugate ones once. The weight is per MODE and covers
  // ALL THREE FORCE ROWS at once (the rows of one mode share the same
  // mode), never per component.
  const bool half_spectrum = (half_axis_ == 0);
  const bool even_nx = (grid_.Nx % 2 == 0);
  const int nyquist_x = grid_.Nx / 2;
  double acc = 0.0;
  for (int kk = 0; kk < nz_; ++kk) {
    for (int jj = 0; jj < ny_; ++jj) {
      for (int ii = 0; ii < nx_; ++ii) {
        const int global[3] = {off[0] + ii, off[1] + jj, off[2] + kk};

        double weight = kSelfConjugateWeight;
        if (half_spectrum) {
          const int gx = global[0];
          const bool self_conjugate =
              (gx == 0) || (even_nx && gx == nyquist_x);
          weight = self_conjugate ? kSelfConjugateWeight : kHermitianPairWeight;
        }

        // Always the HEX1 backward symbols, whatever the kind.
        std::complex<double> ksm[3];
        for (int m = 0; m < kCartesianAxes; ++m) {
          const int n = signed_mode(global[m], dims[m]);
          ksm[m] = willot_kstar(n, dims[m], h[m]);
        }

        std::complex<double> e[kSymComponents];
        std::complex<double> t[kSymComponents];
        for (int c = 0; c < kSymComponents; ++c) {
          e[c] = eps_hat[static_cast<std::size_t>(c)].host(ii, jj, kk);
          t[c] = tau_hat[static_cast<std::size_t>(c)].host(ii, jj, kk);
        }

        // sigma_hat_ij = (C0:eps_hat)_ij + tau_hat_ij with
        // (C0:eps)_ij = lambda0 (eps_xx + eps_yy + eps_zz) delta_ij
        //               + 2 mu0 eps_ij   (true tensor shear components).
        const std::complex<double> trace = e[0] + e[1] + e[2];
        for (int i = 0; i < kCartesianAxes; ++i) {
          std::complex<double> r{0.0, 0.0};
          for (int j = 0; j < d_; ++j) {
            const int c = kPairToComponent[i][j];
            const std::complex<double> sigma =
                lambda0_ * ((i == j) ? trace : std::complex<double>(0.0, 0.0)) +
                kIsotropicShearFactor * mu0_ * e[c] + t[c];
            r += ksm[j] * sigma;
          }
          acc += weight * std::norm(r);
        }
      }
    }
  }
  return acc;
}

}  // namespace mechanics
}  // namespace homogenization
}  // namespace alouette
