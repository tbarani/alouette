// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file GreenOperator.cxx
 * \brief The tensor Green-operator symbol evaluator: the implementation.
 * \author Tommaso Barani
 */
#include "alouette/homogenization/mechanics/GreenOperator.h"
#include "../../core/ExecSpace.h"
#include "../../core/FieldAccess.h"

#include <Kokkos_MathematicalFunctions.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace alouette {
namespace homogenization {
namespace mechanics {

namespace {

using DeviceZ = Kokkos::complex<double>;

#ifdef ALOUETTE_HAVE_GPU
using detail::DeviceExec;
using detail::FieldAccess;
using Range = detail::RangePolicy<DeviceExec>;
/// Annotation for the shared Host and Device spectral kernels.
#define ALOUETTE_CELL_INLINE KOKKOS_INLINE_FUNCTION
#else
/// Annotation for the shared spectral kernels in a Host-only build.
#define ALOUETTE_CELL_INLINE inline
#endif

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
ALOUETTE_CELL_INLINE int signed_mode(int n, int N) {
  return (n <= (N - 1) / 2) ? n : n - N;
}

// sin(pi n / N) for a signed mode index n (|n| <= N/2).
ALOUETTE_CELL_INLINE double sin_pi_n_over_N(int n_signed, int N) {
  return Kokkos::sin(kPi * static_cast<double>(n_signed) /
                     static_cast<double>(N));
}

// Willot forward-difference symbol at a single mode, PHYSICAL units:
//   k_m = (e^{i q_m h_m} - 1)/h_m
//       = (2i/h_m) sin(q_m h_m/2) e^{+i q_m h_m/2}
//   real = -2 sin^2(pi n/N)/h, imag = +sin(2 pi n/N)/h.
// q_m h_m = 2 pi n/N (h_m = L_m/N_m), so the signed mode index and h
// carry the whole symbol -- exactly the construction the M4 checks pin.
template <class Z>
ALOUETTE_CELL_INLINE Z willot_k(int n_signed, int N, double h) {
  const double s = sin_pi_n_over_N(n_signed, N);
  return {-2.0 * s * s / h, Kokkos::sin(2.0 * kPi * n_signed / N) / h};
}

// Willot backward-difference symbol k*_m = conj(k_m) (physical units):
//   real = -2 sin^2(pi n/N)/h, imag = -sin(2 pi n/N)/h.
template <class Z>
ALOUETTE_CELL_INLINE Z willot_kstar(int n_signed, int N, double h) {
  const double s = sin_pi_n_over_N(n_signed, N);
  return {-2.0 * s * s / h, -Kokkos::sin(2.0 * kPi * n_signed / N) / h};
}

std::complex<double> host_willot_kstar(int n_signed, int N, double h) {
  const double s = sin_pi_n_over_N(n_signed, N);
  return {-2.0 * s * s / h, -::sin(2.0 * kPi * n_signed / N) / h};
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
template <int Max, class Z>
inline bool invert_square(const Z a[], int n, Z inv[]) {
  using std::abs;
  Z m[Max][2 * Max];
  double scale = 0.0;
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      m[r][c] = a[n * r + c];
      m[r][n + c] = (r == c) ? Z(1.0, 0.0) : Z(0.0, 0.0);
      const double magnitude = abs(m[r][c]);
      if (magnitude > scale) scale = magnitude;
    }
  }
  for (int col = 0; col < n; ++col) {
    int pivot = col;
    for (int r = col + 1; r < n; ++r) {
      if (abs(m[r][col]) > abs(m[pivot][col])) {
        pivot = r;
      }
    }
    if (!(abs(m[pivot][col]) > kMinRelativePivot * scale)) {
      return false;
    }
    if (pivot != col) {
      for (int c = 0; c < 2 * n; ++c) {
        const Z entry = m[col][c];
        m[col][c] = m[pivot][c];
        m[pivot][c] = entry;
      }
    }
    const Z d = m[col][col];
    for (int c = 0; c < 2 * n; ++c) {
      m[col][c] /= d;
    }
    for (int r = 0; r < n; ++r) {
      if (r == col) {
        continue;
      }
      const Z f = m[r][col];
      if (f == Z(0.0, 0.0)) {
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
  if (!invert_square<kMaxInvertSize>(c0, 6, inv)) {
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
ALOUETTE_CELL_INLINE bool is_nyquist_mode(const int global[3], const int dims[3]) {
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
 * (the m5 checks pin it); `apply_operator` calls this per mode with the
 * polarisation and `symbol()` calls it six times with the unit vectors.
 *
 * \param ctx    The per-mode configuration (kind, references, dims, h).
 * \param global The GLOBAL mode indices (M2 rule: local index + offset).
 * \param q      The physical wave numbers at that global mode.
 * \param tau    The polarisation mode (6 true-shear components).
 * \param out    OUT: the correction mode (6 true-shear components).
 * \return False if the reference acoustic tensor could not be inverted.
 */
ALOUETTE_CELL_INLINE bool try_symbol_action(const SymbolContext& ctx, const int global[3],
                                           const double q[3], const DeviceZ tau[6],
                                           DeviceZ out[6]) {
  using Z = DeviceZ;
  constexpr int pairs[kSymComponents][2] = {
    {0,0}, {1,1}, {2,2}, {0,1}, {0,2}, {1,2}
  };
  // The difference symbols of the kind at this mode.
  Z km[3];
  Z ksm[3];
  if (ctx.kind == GreenOperatorKind::WillotHEX1) {
    for (int m = 0; m < kCartesianAxes; ++m) {
      const int n = signed_mode(global[m], ctx.dims[m]);
      km[m] = willot_k<Z>(n, ctx.dims[m], ctx.h[m]);
      ksm[m] = willot_kstar<Z>(n, ctx.dims[m], ctx.h[m]);
    }
  } else {
    for (int m = 0; m < kCartesianAxes; ++m) {
      km[m] = Z(0.0, q[m]);
      ksm[m] = Z(0.0, -q[m]);
    }
  }

  // |k|^2 = k . k* = sum_m |k_m|^2 (real; exactly 0 at the DC mode).
  double ksq = 0.0;
  for (int m = 0; m < kCartesianAxes; ++m) {
    ksq += km[m].real() * km[m].real() + km[m].imag() * km[m].imag();
  }

  // ---- the k = 0 mode: zero, explicitly, BEFORE any division. The
  // driver injects the applied mean strain after this call; the ordering
  // is what makes <eps> = E exact.
  if (ksq == 0.0) {
    for (int a = 0; a < kSymComponents; ++a) {
      out[a] = Z(0.0, 0.0);
    }
    return true;
  }

  // ---- the Continuum Nyquist convention (the control's DECLARED
  // identity): the whole operator is replaced by the compliance there.
  // WillotHEX1 never takes this branch (its symbol is real at q_m = pi --
  // no convention needed).
  if (ctx.kind == GreenOperatorKind::Continuum &&
      is_nyquist_mode(global, ctx.dims)) {
    for (int a = 0; a < kSymComponents; ++a) {
      Z corr{0.0, 0.0};
      for (int b = 0; b < kSymComponents; ++b) {
        corr -= ctx.compliance[a][b] * tau[b];
      }
      out[a] = corr;
    }
    return true;
  }

  // ---- the equilibrium right-hand side, THROUGH THE DISPLACEMENT:
  //   b_i = sum_j k*_j tau_ij.
  // The stored set reconstructs the FULL symmetric tau (each shear
  // component enters BOTH b rows); getting this fold wrong is the 2x trap
  // of the file header.
  Z b[3] = {};
  for (int c = 0; c < kSymComponents; ++c) {
    const int i = pairs[c][0], j = pairs[c][1];
    b[i] += ksm[j] * tau[c];
    if (i != j) {
      b[j] += ksm[i] * tau[c];
    }
  }

  // ---- the reference acoustic tensor A (the BACKWARD symbol on the
  // stress slot -- the recorded deviation from the printed eq. (24) pair):
  // A_ik = lambda0 k*_i k_k + mu0 (delta_ik |k|^2 + k_i k*_k).
  // Exact closed-form rank-2 Hermitian Woodbury solve for A u = -b:
  //   A = mu0 s I + lambda0 v v^H + mu0 w w^H
  // with s = |k|^2, v = k*, w = k, gamma = sum_m km[m]^2,
  // p1 = sum_m km[m] b[m], p2 = sum_m ksm[m] b[m].
  const double s = ksq;
  Z gamma{0.0, 0.0};
  Z p1{0.0, 0.0};
  Z p2{0.0, 0.0};
  for (int m = 0; m < kCartesianAxes; ++m) {
    gamma += km[m] * km[m];
    p1 += km[m] * b[m];
    p2 += ksm[m] * b[m];
  }
  const double gamma_sq =
      gamma.real() * gamma.real() + gamma.imag() * gamma.imag();
  const double d =
      2.0 * (ctx.lambda0 + ctx.mu0) * s * s - ctx.lambda0 * gamma_sq;
  const double abs_lambda0 = ctx.lambda0 < 0.0 ? -ctx.lambda0 : ctx.lambda0;
  const double abs_mu0 = ctx.mu0 < 0.0 ? -ctx.mu0 : ctx.mu0;
  const double d_abs = d < 0.0 ? -d : d;
  const double denom = ctx.mu0 * s;
  const double denom_abs = denom < 0.0 ? -denom : denom;
  if (!(d_abs > kMinRelativePivot * (abs_lambda0 + abs_mu0) * s * s) ||
      !(denom_abs > 0.0)) {
    return false;
  }
  const Z gamma_conj(gamma.real(), -gamma.imag());
  const Z c1 = (ctx.lambda0 * (2.0 * s * p1 - gamma * p2)) / d;
  const Z c2 =
      ((ctx.lambda0 + ctx.mu0) * s * p2 - ctx.lambda0 * gamma_conj * p1) / d;

  // u = -A^{-1} b (A u = -b).
  Z u[3];
  for (int m = 0; m < kCartesianAxes; ++m) {
    u[m] = -(b[m] - c1 * ksm[m] - c2 * km[m]) / denom;
  }

  // ---- eps_corr_(ij) = ( k_i u_j + k_j u_i ) / 2, the symmetrized
  // displacement gradient (the 1/4 of eq. 24 obtained without any
  // stored-contraction bookkeeping).
  for (int c = 0; c < kSymComponents; ++c) {
    const int i = pairs[c][0], j = pairs[c][1];
    out[c] = 0.5 * (km[i] * u[j] + km[j] * u[i]);
  }
  return true;
}

void symbol_action(const SymbolContext& ctx, const int global[3], const double q[3],
                   const std::complex<double> tau[6], std::complex<double> out[6]) {
  DeviceZ device_tau[kSymComponents];
  DeviceZ device_out[kSymComponents];
  for (int a = 0; a < kSymComponents; ++a) {
    device_tau[a] = DeviceZ(tau[a].real(), tau[a].imag());
  }
  if (!try_symbol_action(ctx, global, q, device_tau, device_out))
    throw std::runtime_error(
        "GreenOperator: singular reference acoustic tensor at global mode (" +
        std::to_string(global[0]) + ", " + std::to_string(global[1]) + ", " +
        std::to_string(global[2]) + ")");
  for (int a = 0; a < kSymComponents; ++a) {
    out[a] = std::complex<double>(device_out[a].real(), device_out[a].imag());
  }
}

#undef ALOUETTE_CELL_INLINE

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

#ifdef ALOUETTE_HAVE_GPU
  if (tau_hat[0].residency() == FieldResidency::Device) {
    using View = detail::ComplexView<DeviceExec>;
    Kokkos::Array<detail::ConstComplexView<DeviceExec>, kSymComponents> in{};
    Kokkos::Array<View, kSymComponents> out{};
    for (int a = 0; a < kSymComponents; ++a) {
      FieldAccess::check<DeviceExec>(tau_hat[a]);
      FieldAccess::check<DeviceExec>(eps_corr_hat[a]);
      in[a] = FieldAccess::view<DeviceExec>(tau_hat[a], true);
      out[a] = FieldAccess::view<DeviceExec>(eps_corr_hat[a], false);
    }
    const int nx = nx_, ny = ny_;
    const Kokkos::Array<int, 3> origin{off[0], off[1], off[2]};
    const Kokkos::Array<double, 3> dk{2.0*kPi/grid_.Lx, 2.0*kPi/grid_.Ly, 2.0*kPi/grid_.Lz};
    const DeviceExec exec;
    std::size_t bad = 0;
    Kokkos::parallel_reduce("elastic Green", Range(exec, 0, in[0].size()),
        KOKKOS_LAMBDA(std::size_t index, std::size_t& count) {
      const int global[3] = {
          origin[0] + static_cast<int>(index % nx),
          origin[1] + static_cast<int>(index / nx % ny),
          origin[2] + static_cast<int>(index / nx / ny)};
      const double q[3] = {dk[0]*signed_mode(global[0],ctx.dims[0]),
                           dk[1]*signed_mode(global[1],ctx.dims[1]),
                           dk[2]*signed_mode(global[2],ctx.dims[2])};
      DeviceZ input[kSymComponents], output[kSymComponents];
      for (int a = 0; a < kSymComponents; ++a) input[a] = in[a](index);
      if (!try_symbol_action(ctx, global, q, input, output)) {
        ++count;
        return;
      }
      for (int a = 0; a < kSymComponents; ++a) out[a](index) = output[a];
    }, bad);
    for (auto& out_field : eps_corr_hat) FieldAccess::mark_written<DeviceExec>(out_field);
    if (bad != 0) throw std::runtime_error("GreenOperator: singular device reference acoustic tensor");
    return;
  }
#endif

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
  // the m5.antiplane_reduction check, 2026-10-17; the operator itself was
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
#ifdef ALOUETTE_HAVE_GPU
  if (eps_hat[0].residency() == FieldResidency::Device) {
    using In = detail::ConstComplexView<DeviceExec>;
    Kokkos::Array<In, kSymComponents> eps{}, tau{};
    for (int a = 0; a < kSymComponents; ++a) {
      FieldAccess::check<DeviceExec>(eps_hat[a]);
      FieldAccess::check<DeviceExec>(tau_hat[a]);
      eps[a] = FieldAccess::view<DeviceExec>(eps_hat[a], true);
      tau[a] = FieldAccess::view<DeviceExec>(tau_hat[a], true);
    }
    const Kokkos::Array<int, 3> origin{off[0], off[1], off[2]};
    const Kokkos::Array<int, 3> global_shape{dims[0], dims[1], dims[2]};
    const Kokkos::Array<double, 3> spacing{h[0], h[1], h[2]};
    const int nx = nx_, ny = ny_, axes = d_;
    const double lambda = lambda0_, two_mu = kIsotropicShearFactor * mu0_;
    const Kokkos::Array<Kokkos::Array<int, 3>, 3> pair{{
        {kPairToComponent[0][0], kPairToComponent[0][1], kPairToComponent[0][2]},
        {kPairToComponent[1][0], kPairToComponent[1][1], kPairToComponent[1][2]},
        {kPairToComponent[2][0], kPairToComponent[2][1], kPairToComponent[2][2]}}};
    const DeviceExec exec;
    Kokkos::parallel_reduce("elastic divergence", Range(exec, 0, eps[0].size()),
        KOKKOS_LAMBDA(std::size_t index, double& sum) {
      const int global[3] = {
          origin[0] + static_cast<int>(index % nx),
          origin[1] + static_cast<int>(index / nx % ny),
          origin[2] + static_cast<int>(index / nx / ny)};
      DeviceZ kstar[3], e[kSymComponents], t[kSymComponents];
      for (int j = 0; j < axes; ++j)
        kstar[j] = willot_kstar<DeviceZ>(signed_mode(global[j], global_shape[j]),
                                       global_shape[j], spacing[j]);
      for (int a = 0; a < kSymComponents; ++a) {
        e[a] = eps[a](index);
        t[a] = tau[a](index);
      }
      const DeviceZ trace = lambda * (e[0] + e[1] + e[2]);
      const bool paired = half_spectrum && global[0] != 0 &&
                          !(even_nx && global[0] == nyquist_x);
      for (int i = 0; i < kCartesianAxes; ++i) {
        DeviceZ r{};
        for (int j = 0; j < axes; ++j) {
          const int a = pair[i][j];
          const DeviceZ sigma = (i == j ? trace : DeviceZ{}) + two_mu * e[a] + t[a];
          r += kstar[j] * sigma;
        }
        sum += (paired ? kHermitianPairWeight : kSelfConjugateWeight) *
               (r.real() * r.real() + r.imag() * r.imag());
      }
    }, acc);
    return acc;
  }
#endif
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
          ksm[m] = host_willot_kstar(n, dims[m], h[m]);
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
