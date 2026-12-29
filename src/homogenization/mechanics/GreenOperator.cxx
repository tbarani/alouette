// SPDX-License-Identifier: BSD-3-Clause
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
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace alouette {
namespace homogenization {
namespace mechanics {

namespace {

using DeviceZ = Kokkos::complex<double>;

/// Map field residency to its matching Kokkos execution kind.
ExecutionKind execOf(FieldResidency residency) noexcept {
  return residency == FieldResidency::Device ? ExecutionKind::Device
                                             : ExecutionKind::Host;
}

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
constexpr bool pairTableAgrees(int a) {
  return kPairToComponent[kComponentCartesian[a][0]]
                         [kComponentCartesian[a][1]] == a;
}
static_assert(pairTableAgrees(0) && pairTableAgrees(1) &&
                  pairTableAgrees(2) && pairTableAgrees(3) &&
                  pairTableAgrees(4) && pairTableAgrees(5),
              "the component <-> Cartesian-pair tables must be inverses "
              "(TFEL order xx, yy, zz, xy, xz, yz)");

// Signed FFT frequency of an index n (n = 0..N-1). The M4 form, verbatim.
KOKKOS_INLINE_FUNCTION int signedMode(int n, int N) {
  return (n <= (N - 1) / 2) ? n : n - N;
}

// sin(pi n / N) for a signed mode index n (|n| <= N/2).
KOKKOS_INLINE_FUNCTION double sinPiNOverN(int n_signed, int N) {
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
KOKKOS_INLINE_FUNCTION Z willotK(int n_signed, int N, double h) {
  const double s = sinPiNOverN(n_signed, N);
  return {-2.0 * s * s / h, Kokkos::sin(2.0 * kPi * n_signed / N) / h};
}

// Willot backward-difference symbol k*_m = conj(k_m) (physical units):
//   real = -2 sin^2(pi n/N)/h, imag = -sin(2 pi n/N)/h.
template <class Z>
KOKKOS_INLINE_FUNCTION Z willotKstar(int n_signed, int N, double h) {
  const double s = sinPiNOverN(n_signed, N);
  return {-2.0 * s * s / h, -Kokkos::sin(2.0 * kPi * n_signed / N) / h};
}

// inv = a^{-1} for a GENERAL complex n x n matrix (n <= kMaxInvertSize),
// by Gauss-Jordan elimination with partial pivoting. Two callers with two
// very different characters share it -- the reference acoustic tensor
// (n = 3, per mode, Hermitian but NOT symmetric for the HEX1 symbols, so
// its complex structure must not be exploited) and the stored 6x6
// reference stiffness whose inverse is the Continuum kind's Nyquist
// compliance (n = 6, once per applyOperator call): one solver, one pivot
// policy, no second convention. Returns false when a pivot is negligible
// relative to the largest entry of a -- unreachable for these matrices
// (see kMinRelativePivot); the caller refuses loudly instead of using it.
template <int Max, class Z>
inline bool invertSquare(const Z a[], int n, Z inv[]) {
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
// 13-14). Computed once at construction for the Continuum kind and stored
// inside SymbolTables.
void referenceCompliance(double lambda0, double mu0, double s[6][6]) {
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
  if (!invertSquare<kMaxInvertSize>(c0, 6, inv)) {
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
KOKKOS_INLINE_FUNCTION bool isNyquistMode(const int global[3], const int dims[3]) {
  for (int m = 0; m < kCartesianAxes; ++m) {
    if (dims[m] % 2 == 0 && global[m] == dims[m] / 2) {
      return true;
    }
  }
  return false;
}

template <class Exec>
using Policy3D = Kokkos::MDRangePolicy<
    Exec, Kokkos::Rank<3, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;

template <class Exec>
Policy3D<Exec> makeModePolicy(const Exec& exec, int nz, int ny, int nx) {
  if (nz == 1) {
    return Policy3D<Exec>(exec, {0, 0, 0}, {nz, ny, nx}, {1, 4, 32});
  }
  return Policy3D<Exec>(exec, {0, 0, 0}, {nz, ny, nx});
}

template <class Exec>
using ConstZView = Kokkos::View<const DeviceZ*, typename Exec::memory_space,
                                Kokkos::MemoryUnmanaged>;

template <class Exec>
using ConstFlagView = Kokkos::View<const std::uint8_t*,
                                   typename Exec::memory_space,
                                   Kokkos::MemoryUnmanaged>;

template <class Exec>
struct TableViews {
  ConstZView<Exec> op_kx;
  ConstZView<Exec> op_ky;
  ConstZView<Exec> op_kz;
  ConstZView<Exec> res_kstar_x;
  ConstZView<Exec> res_kstar_y;
  ConstZView<Exec> res_kstar_z;
  ConstFlagView<Exec> nyquist_x;
  ConstFlagView<Exec> nyquist_y;
  ConstFlagView<Exec> nyquist_z;
};

#ifdef ALOUETTE_HAVE_GPU
template <class T>
Kokkos::View<T*, detail::DeviceMem> uploadTable(const char* label,
                                                const std::vector<T>& src) {
  Kokkos::View<T*, detail::DeviceMem> dst(
      Kokkos::view_alloc(std::string(label), Kokkos::WithoutInitializing),
      src.size());
  Kokkos::View<const T*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> h_src(
      src.data(), src.size());
  Kokkos::deep_copy(dst, h_src);
  return dst;
}
#endif

// Per-kernel parameters copied by value into device/host kernels.
struct SymbolParams {
  double lambda0{0.0};
  double mu0{0.0};
  bool is_continuum{false};
  double compliance[kSymComponents][kSymComponents]{};
};

// Fill the kernel parameter struct from the operator configuration and
// precomputed reference compliance table.
SymbolParams makeSymbolParams(GreenOperatorKind kind, double lambda0,
                              double mu0,
                              const double compliance[kSymComponents]
                                                     [kSymComponents]) {
  SymbolParams params;
  params.lambda0 = lambda0;
  params.mu0 = mu0;
  params.is_continuum = (kind == GreenOperatorKind::Continuum);
  if (params.is_continuum) {
    for (int r = 0; r < kSymComponents; ++r) {
      for (int c = 0; c < kSymComponents; ++c) {
        params.compliance[r][c] = compliance[r][c];
      }
    }
  }
  return params;
}

/**
 * \brief The per-mode action of the operator: `out = Ghat(k) tau`, the
 *        6-vector form of the structural route.
 *
 * This is the ONE transcription of the file header's derivation (the
 * k = 0 zero guard, the Continuum Nyquist compliance branch, the acoustic
 * tensor with the backward symbol on the stress slot, and the symmetrized
 * displacement gradient). `applyOperator` calls this per mode with the
 * precomputed forward symbol `km` and Nyquist flag; `symbol()` calls it
 * six times with freshly evaluated `km` for arbitrary global indices and
 * the six unit vectors.
 *
 * \param params     The operator parameters (lambda0, mu0, kind flag,
 *                   precomputed compliance for Continuum).
 * \param km         The forward difference symbols at this mode
 *                   (`ksm = conj(km)`).
 * \param is_nyquist True when this mode sits on an even axis's Nyquist index.
 * \param tau        The polarisation mode (6 true-shear components).
 * \param out        OUT: the correction mode (6 true-shear components).
 * \return False if the reference acoustic tensor could not be inverted.
 */
KOKKOS_INLINE_FUNCTION bool trySymbolAction(const SymbolParams& params,
                                            const DeviceZ km[3],
                                            bool is_nyquist,
                                            const DeviceZ tau[6],
                                            DeviceZ out[6]) {
  using Z = DeviceZ;
  constexpr int pairs[kSymComponents][2] = {
    {0,0}, {1,1}, {2,2}, {0,1}, {0,2}, {1,2}
  };
  const Z ksm[3] = {Z(km[0].real(), -km[0].imag()),
                    Z(km[1].real(), -km[1].imag()),
                    Z(km[2].real(), -km[2].imag())};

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
  if (params.is_continuum && is_nyquist) {
    for (int a = 0; a < kSymComponents; ++a) {
      Z corr{0.0, 0.0};
      for (int b = 0; b < kSymComponents; ++b) {
        corr -= params.compliance[a][b] * tau[b];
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
      2.0 * (params.lambda0 + params.mu0) * s * s - params.lambda0 * gamma_sq;
  const double abs_lambda0 = Kokkos::fabs(params.lambda0);
  const double abs_mu0 = Kokkos::fabs(params.mu0);
  const double d_abs = Kokkos::fabs(d);
  const double denom = params.mu0 * s;
  const double denom_abs = Kokkos::fabs(denom);
  if (!(d_abs > kMinRelativePivot * (abs_lambda0 + abs_mu0) * s * s) ||
      !(denom_abs > 0.0)) {
    return false;
  }
  const Z gamma_conj(gamma.real(), -gamma.imag());
  const Z c1 = (params.lambda0 * (2.0 * s * p1 - gamma * p2)) / d;
  const Z c2 = ((params.lambda0 + params.mu0) * s * p2 -
                params.lambda0 * gamma_conj * p1) /
               d;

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

void symbolAction(const SymbolParams& params, const int global[3],
                  const DeviceZ km[3], bool is_nyquist,
                  const std::complex<double> tau[6],
                  std::complex<double> out[6]) {
  DeviceZ device_tau[kSymComponents];
  DeviceZ device_out[kSymComponents];
  for (int a = 0; a < kSymComponents; ++a) {
    device_tau[a] = DeviceZ(tau[a].real(), tau[a].imag());
  }
  if (!trySymbolAction(params, km, is_nyquist, device_tau, device_out))
    throw std::runtime_error(
        "GreenOperator: singular reference acoustic tensor at global mode (" +
        std::to_string(global[0]) + ", " + std::to_string(global[1]) + ", " +
        std::to_string(global[2]) + ")");
  for (int a = 0; a < kSymComponents; ++a) {
    out[a] = std::complex<double>(device_out[a].real(), device_out[a].imag());
  }
}

/// Apply the elastic Green operator across the local spectral slab in `Exec`.
template <class Exec>
void applyOperatorImpl(
    int nx, int ny, int nz, const SymbolParams& params,
    const ConstZView<Exec>& op_kx, const ConstZView<Exec>& op_ky,
    const ConstZView<Exec>& op_kz, const ConstFlagView<Exec>& nyquist_x,
    const ConstFlagView<Exec>& nyquist_y, const ConstFlagView<Exec>& nyquist_z,
    const std::vector<Field<std::complex<double>>>& tau_hat,
    std::vector<Field<std::complex<double>>>& eps_corr_hat) {
  Kokkos::Array<detail::ConstComplexSpan<Exec>, kSymComponents> in{};
  Kokkos::Array<detail::ComplexSpan<Exec>, kSymComponents> out{};
  for (int a = 0; a < kSymComponents; ++a) {
    const std::size_t idx = static_cast<std::size_t>(a);
    detail::FieldAccess::check<Exec>(tau_hat[idx]);
    detail::FieldAccess::check<Exec>(eps_corr_hat[idx]);
    in[a] = detail::FieldAccess::constComplexSpan<Exec>(tau_hat[idx], true);
    out[a] = detail::FieldAccess::complexSpan<Exec>(eps_corr_hat[idx], false);
  }
  if (in[0].size() == 0) {
    return;
  }
  const Exec exec;
  const std::size_t unx = static_cast<std::size_t>(nx);
  const std::size_t uny = static_cast<std::size_t>(ny);
  const bool is_continuum = params.is_continuum;
  std::size_t bad = 0;
  Kokkos::parallel_reduce(
      "elastic Green", makeModePolicy<Exec>(exec, nz, ny, nx),
      KOKKOS_LAMBDA(int k, int j, int i, std::size_t& bad_count) {
        const std::size_t index =
            (static_cast<std::size_t>(k) * uny + static_cast<std::size_t>(j)) *
                unx +
            static_cast<std::size_t>(i);
        const DeviceZ km[3] = {op_kx(i), op_ky(j), op_kz(k)};
        const bool is_nyquist =
            is_continuum &&
            ((nyquist_x(i) | nyquist_y(j) | nyquist_z(k)) != 0);
        DeviceZ input[kSymComponents];
        DeviceZ output[kSymComponents];
        for (int a = 0; a < kSymComponents; ++a) {
          input[a] = in[a].load(index);
        }
        if (!trySymbolAction(params, km, is_nyquist, input, output)) {
          ++bad_count;
          return;
        }
        for (int a = 0; a < kSymComponents; ++a) {
          out[a].store(index, output[a]);
        }
      },
      bad);
  for (auto& out_field : eps_corr_hat) {
    detail::FieldAccess::markWritten<Exec>(out_field);
  }
  if (bad != 0) {
    throw std::runtime_error(
        "GreenOperator: singular reference acoustic tensor");
  }
}

/// Accumulate the rank-local squared spectral stress divergence norm in `Exec`.
template <class Exec>
double residualNorm2LocalImpl(
    int nx, int ny, int nz, int d, double lambda0, double mu0,
    bool half_spectrum, int origin_x, const ConstZView<Exec>& res_kstar_x,
    const ConstZView<Exec>& res_kstar_y, const ConstZView<Exec>& res_kstar_z,
    const ConstFlagView<Exec>& nyquist_x,
    const std::vector<Field<std::complex<double>>>& eps_hat,
    const std::vector<Field<std::complex<double>>>& tau_hat) {
  Kokkos::Array<detail::ConstComplexSpan<Exec>, kSymComponents> eps{};
  Kokkos::Array<detail::ConstComplexSpan<Exec>, kSymComponents> tau{};
  for (int a = 0; a < kSymComponents; ++a) {
    const std::size_t idx = static_cast<std::size_t>(a);
    detail::FieldAccess::check<Exec>(eps_hat[idx]);
    detail::FieldAccess::check<Exec>(tau_hat[idx]);
    eps[a] = detail::FieldAccess::constComplexSpan<Exec>(eps_hat[idx], true);
    tau[a] = detail::FieldAccess::constComplexSpan<Exec>(tau_hat[idx], true);
  }
  if (eps[0].size() == 0) {
    return 0.0;
  }
  const double two_mu = kIsotropicShearFactor * mu0;
  const Kokkos::Array<Kokkos::Array<int, 3>, 3> pair{{
      {kPairToComponent[0][0], kPairToComponent[0][1], kPairToComponent[0][2]},
      {kPairToComponent[1][0], kPairToComponent[1][1], kPairToComponent[1][2]},
      {kPairToComponent[2][0], kPairToComponent[2][1], kPairToComponent[2][2]}}};
  const Exec exec;
  const std::size_t unx = static_cast<std::size_t>(nx);
  const std::size_t uny = static_cast<std::size_t>(ny);
  double acc = 0.0;
  Kokkos::parallel_reduce(
      "elastic divergence", makeModePolicy<Exec>(exec, nz, ny, nx),
      KOKKOS_LAMBDA(int k, int j, int i, double& sum) {
        const std::size_t index =
            (static_cast<std::size_t>(k) * uny + static_cast<std::size_t>(j)) *
                unx +
            static_cast<std::size_t>(i);
        DeviceZ kstar[3];
        kstar[0] = res_kstar_x(i);
        kstar[1] = res_kstar_y(j);
        if (d == 3) {
          kstar[2] = res_kstar_z(k);
        }
        DeviceZ e[kSymComponents];
        DeviceZ t[kSymComponents];
        for (int a = 0; a < kSymComponents; ++a) {
          e[a] = eps[a].load(index);
          t[a] = tau[a].load(index);
        }
        const DeviceZ trace = lambda0 * (e[0] + e[1] + e[2]);
        const bool paired =
            half_spectrum && (origin_x + i) != 0 && (nyquist_x(i) == 0);
        const double weight =
            paired ? kHermitianPairWeight : kSelfConjugateWeight;
        for (int r = 0; r < kCartesianAxes; ++r) {
          DeviceZ div{};
          for (int c = 0; c < d; ++c) {
            const int a = pair[r][c];
            const DeviceZ sigma =
                (r == c ? trace : DeviceZ{}) + two_mu * e[a] + t[a];
            div += kstar[c] * sigma;
          }
          sum += weight * (div.real() * div.real() + div.imag() * div.imag());
        }
      },
      acc);
  return acc;
}

}  // namespace

/// \cond INTERNAL
struct GreenOperator::SymbolTables {
  double compliance[kSymComponents][kSymComponents]{};

  std::vector<DeviceZ> op_kx;
  std::vector<DeviceZ> op_ky;
  std::vector<DeviceZ> op_kz;

  std::vector<DeviceZ> res_kstar_x;
  std::vector<DeviceZ> res_kstar_y;
  std::vector<DeviceZ> res_kstar_z;

  std::vector<std::uint8_t> nyquist_x;
  std::vector<std::uint8_t> nyquist_y;
  std::vector<std::uint8_t> nyquist_z;

#ifdef ALOUETTE_HAVE_GPU
  std::once_flag device_once;
  Kokkos::View<DeviceZ*, detail::DeviceMem> d_op_kx;
  Kokkos::View<DeviceZ*, detail::DeviceMem> d_op_ky;
  Kokkos::View<DeviceZ*, detail::DeviceMem> d_op_kz;

  Kokkos::View<DeviceZ*, detail::DeviceMem> d_res_kstar_x;
  Kokkos::View<DeviceZ*, detail::DeviceMem> d_res_kstar_y;
  Kokkos::View<DeviceZ*, detail::DeviceMem> d_res_kstar_z;

  Kokkos::View<std::uint8_t*, detail::DeviceMem> d_nyquist_x;
  Kokkos::View<std::uint8_t*, detail::DeviceMem> d_nyquist_y;
  Kokkos::View<std::uint8_t*, detail::DeviceMem> d_nyquist_z;

  void ensureDevice() {
    std::call_once(device_once, [this]() {
      d_op_kx = uploadTable("green_op_kx", op_kx);
      d_op_ky = uploadTable("green_op_ky", op_ky);
      d_op_kz = uploadTable("green_op_kz", op_kz);
      d_res_kstar_x = uploadTable("green_res_kstar_x", res_kstar_x);
      d_res_kstar_y = uploadTable("green_res_kstar_y", res_kstar_y);
      d_res_kstar_z = uploadTable("green_res_kstar_z", res_kstar_z);
      d_nyquist_x = uploadTable("green_nyquist_x", nyquist_x);
      d_nyquist_y = uploadTable("green_nyquist_y", nyquist_y);
      d_nyquist_z = uploadTable("green_nyquist_z", nyquist_z);
    });
  }
#endif

  template <class Exec>
  TableViews<Exec> views() {
#ifdef ALOUETTE_HAVE_GPU
    if constexpr (detail::is_device_exec_v<Exec>) {
      ensureDevice();
      return {
          ConstZView<Exec>(d_op_kx.data(), d_op_kx.size()),
          ConstZView<Exec>(d_op_ky.data(), d_op_ky.size()),
          ConstZView<Exec>(d_op_kz.data(), d_op_kz.size()),
          ConstZView<Exec>(d_res_kstar_x.data(), d_res_kstar_x.size()),
          ConstZView<Exec>(d_res_kstar_y.data(), d_res_kstar_y.size()),
          ConstZView<Exec>(d_res_kstar_z.data(), d_res_kstar_z.size()),
          ConstFlagView<Exec>(d_nyquist_x.data(), d_nyquist_x.size()),
          ConstFlagView<Exec>(d_nyquist_y.data(), d_nyquist_y.size()),
          ConstFlagView<Exec>(d_nyquist_z.data(), d_nyquist_z.size()),
      };
    } else
#endif
    {
      return {
          ConstZView<Exec>(op_kx.data(), op_kx.size()),
          ConstZView<Exec>(op_ky.data(), op_ky.size()),
          ConstZView<Exec>(op_kz.data(), op_kz.size()),
          ConstZView<Exec>(res_kstar_x.data(), res_kstar_x.size()),
          ConstZView<Exec>(res_kstar_y.data(), res_kstar_y.size()),
          ConstZView<Exec>(res_kstar_z.data(), res_kstar_z.size()),
          ConstFlagView<Exec>(nyquist_x.data(), nyquist_x.size()),
          ConstFlagView<Exec>(nyquist_y.data(), nyquist_y.size()),
          ConstFlagView<Exec>(nyquist_z.data(), nyquist_z.size()),
      };
    }
  }
};
/// \endcond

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

  tables_ = std::make_shared<SymbolTables>();
  if (kind_ == GreenOperatorKind::Continuum) {
    referenceCompliance(lambda0_, mu0_, tables_->compliance);
  }
  const auto fillAxis = [this](int local_len, int origin, int global_len,
                               double h, double length,
                               std::vector<DeviceZ>& op_k,
                               std::vector<DeviceZ>& res_kstar,
                               std::vector<std::uint8_t>& nyquist) {
    const std::size_t count = static_cast<std::size_t>(local_len);
    op_k.resize(count);
    res_kstar.resize(count);
    nyquist.resize(count);
    const double dk = 2.0 * kPi / length;
    const bool even = (global_len % 2 == 0);
    const int nyq_idx = global_len / 2;
    for (int idx = 0; idx < local_len; ++idx) {
      const std::size_t u = static_cast<std::size_t>(idx);
      const int g = origin + idx;
      const int n = signedMode(g, global_len);
      if (kind_ == GreenOperatorKind::WillotHEX1) {
        op_k[u] = willotK<DeviceZ>(n, global_len, h);
      } else {
        op_k[u] = DeviceZ(0.0, dk * static_cast<double>(n));
      }
      res_kstar[u] = willotKstar<DeviceZ>(n, global_len, h);
      nyquist[u] = (even && g == nyq_idx) ? std::uint8_t{1} : std::uint8_t{0};
    }
  };
  fillAxis(nx_, grid_.ox0, grid_.Nx, grid_.dx, grid_.Lx, tables_->op_kx,
           tables_->res_kstar_x, tables_->nyquist_x);
  fillAxis(ny_, grid_.oy0, grid_.Ny, grid_.dy, grid_.Ly, tables_->op_ky,
           tables_->res_kstar_y, tables_->nyquist_y);
  fillAxis(nz_, grid_.oz0, grid_.Nz, grid_.dz, grid_.Lz, tables_->op_kz,
           tables_->res_kstar_z, tables_->nyquist_z);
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
  const int global[3] = {gi, gj, gk};
  const SymbolParams params =
      makeSymbolParams(kind_, lambda0_, mu0_, tables_->compliance);
  // The physical wave numbers at that GLOBAL mode (the grid's tables are
  // FFT-ordered by global index -- the M2 rule at the symbol level: the
  // caller passes local + offset, and this indexing is the global one).
  DeviceZ km[3];
  if (kind_ == GreenOperatorKind::WillotHEX1) {
    km[0] = willotK<DeviceZ>(signedMode(gi, grid_.Nx), grid_.Nx, grid_.dx);
    km[1] = willotK<DeviceZ>(signedMode(gj, grid_.Ny), grid_.Ny, grid_.dy);
    km[2] = willotK<DeviceZ>(signedMode(gk, grid_.Nz), grid_.Nz, grid_.dz);
  } else {
    km[0] = DeviceZ(0.0, grid_.kx[static_cast<std::size_t>(gi)]);
    km[1] = DeviceZ(0.0, grid_.ky[static_cast<std::size_t>(gj)]);
    km[2] = DeviceZ(0.0, grid_.kz[static_cast<std::size_t>(gk)]);
  }
  const bool is_nyquist =
      params.is_continuum && isNyquistMode(global, dims);

  // Column d of the 6x6 matrix: the action on the unit polarisation e_d.
  // Row-major out[a*6+b], row = the correction component a, column = the
  // polarisation component b (the header's contract). One assembly, two
  // fronts: this is exactly the operator applyOperator applies per mode.
  for (int d = 0; d < kSymComponents; ++d) {
    std::complex<double> unit[6] = {};
    unit[d] = std::complex<double>(1.0, 0.0);
    std::complex<double> col[6];
    symbolAction(params, global, km, is_nyquist, unit, col);
    for (int a = 0; a < kSymComponents; ++a) {
      out[a * kSymComponents + d] = col[a];
    }
  }
}

void GreenOperator::applyOperator(
    const std::vector<Field<std::complex<double>>>& tau_hat,
    std::vector<Field<std::complex<double>>>& eps_corr_hat) const {
  if (tau_hat.size() != static_cast<std::size_t>(kSymComponents) ||
      eps_corr_hat.size() != static_cast<std::size_t>(kSymComponents)) {
    throw std::invalid_argument(
        "GreenOperator::applyOperator: needs the 6 polarisation fields "
        "and the 6 correction fields (TFEL order, true shear components)");
  }
  for (int a = 0; a < kSymComponents; ++a) {
    const std::array<int, 3> in = tau_hat[static_cast<std::size_t>(a)].shape3();
    const std::array<int, 3> out =
        eps_corr_hat[static_cast<std::size_t>(a)].shape3();
    if (in[0] != nx_ || in[1] != ny_ || in[2] != nz_ || out[0] != nx_ ||
        out[1] != ny_ || out[2] != nz_) {
      throw std::invalid_argument(
          "GreenOperator::applyOperator: every field must carry the "
          "configured local slab extents (nx, ny, nz)");
    }
  }

  const SymbolParams params =
      makeSymbolParams(kind_, lambda0_, mu0_, tables_->compliance);

  detail::dispatchExec(execOf(tau_hat[0].residency()), [&](auto tag) {
    using Exec = typename decltype(tag)::type;
    const auto tbl = tables_->template views<Exec>();
    applyOperatorImpl<Exec>(nx_, ny_, nz_, params, tbl.op_kx, tbl.op_ky,
                            tbl.op_kz, tbl.nyquist_x, tbl.nyquist_y,
                            tbl.nyquist_z, tau_hat, eps_corr_hat);
  });
}

double GreenOperator::residualNorm2Local(
    const std::vector<Field<std::complex<double>>>& eps_hat,
    const std::vector<Field<std::complex<double>>>& tau_hat) const {
  if (eps_hat.size() != static_cast<std::size_t>(kSymComponents) ||
      tau_hat.size() != static_cast<std::size_t>(kSymComponents)) {
    throw std::invalid_argument(
        "GreenOperator::residualNorm2Local: needs the 6 strain fields and "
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
          "GreenOperator::residualNorm2Local: every field must carry the "
          "configured local slab extents (nx, ny, nz)");
    }
  }

  // The monitor is the spectral stress divergence of the CURRENT iterate,
  // reconstructed from the polarisation identity sigma = C0:eps + tau (no
  // extra transforms): r_i = sum_j k*_j sigma_hat_ij.
  //
  // THE SYMBOLS ARE ALWAYS THE HEX1 BACKWARD PHYSICAL SYMBOLS
  // (willotKstar), INDEPENDENT OF THE OPERATOR KIND -- exactly as M4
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
  // The local sum below is rank-local; the caller does the MPI_Allreduce and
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
  return detail::dispatchExec(execOf(eps_hat[0].residency()), [&](auto tag) {
    using Exec = typename decltype(tag)::type;
    const auto tbl = tables_->template views<Exec>();
    return residualNorm2LocalImpl<Exec>(
        nx_, ny_, nz_, d_, lambda0_, mu0_, half_spectrum, grid_.ox0,
        tbl.res_kstar_x, tbl.res_kstar_y, tbl.res_kstar_z, tbl.nyquist_x,
        eps_hat, tau_hat);
  });
}

}  // namespace mechanics
}  // namespace homogenization
}  // namespace alouette
