// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file MechanicsCell.cxx
 * \brief The M5 steady tensor cell solver: the implementation.
 * \author Tommaso Barani
 */
#include "alouette/homogenization/mechanics/MechanicsCell.h"

// IsotropicLaw.h is not pulled in by the frozen MechanicsCell.h (its member is
// the LocalLaw base); the (lambda, mu) constructor owns the built-in law, so
// the concrete header is included here.
#include "alouette/homogenization/mechanics/IsotropicLaw.h"

#include "alouette/core/CellSupport.h"
#include "alouette/core/Collective.h"
#include "alouette/core/FlexibleGmres.h"
#ifdef ALOUETTE_HAVE_GPU
#include "../../core/DeviceFlexibleGmres.h"
#endif
#include "../CellFft.h"
#include "../../core/ExecSpace.h"
#include "../../core/FieldAccess.h"
#include "../../core/FieldOps.h"
#include "../../core/MpiComm.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace homogenization {
namespace mechanics {

namespace {

/// The AA(m) history depth: M4's D7 default, inherited (five residual pairs
/// is the design default for the shared accelerator).
constexpr int kAndersonM = 5;

/// A01 (the 2026-11-09 audit): the monitor is evaluated BEFORE the
/// projection (`apply_operator_with_E_mode()`), so the iterate at `it == 0`
/// is the CALLER's seed. A seed can be divergence-free yet carry a wrong mean
/// or a curl-incompatible mode: `eta <= eta_tol` alone is then not
/// sufficient. The convergence exit is therefore permitted only from the
/// first PROJECTED iterate. A genuinely converged seed costs one extra
/// iteration; the converged answer is unchanged.
constexpr int kFirstProjectedIteration = 1;

/// The number of normal (diagonal) components, in TFEL order (xx, yy, zz).
constexpr int kNormalComponents = 3;

/// The 6x6 per-voxel tangent entry count, row-major `K[a*6+b]` (the D13
/// Newton driver's tangent layout, LocalLaw.h).
constexpr int kTangentComponents = kSymComponents * kSymComponents;

/// `sigma_ij = lambda eps_mm delta_ij + 2 mu eps_ij`: the stored shear
/// components are TRUE tensor components, so the stored stiffness' shear
/// diagonal reads `2 mu`, never `mu` (measured against MFront/MGIS; design
/// note section 3(g)-iii: `K[0] = lambda + 2 mu`, `K[1] = lambda`,
/// `K[21] = 2 mu`). The same factor the GreenOperator's reference
/// compliance is built with, so C0 and K share one convention by
/// construction.
constexpr double kIsotropicShearFactor = 2.0;

#ifdef ALOUETTE_HAVE_GPU
using detail::DeviceExec;
using detail::FieldAccess;
using detail::FieldOps;
using Range = detail::RangePolicy<DeviceExec>;
using Real = detail::RealView<DeviceExec>;

struct ElasticPolarization {
  Kokkos::Array<Real, kSymComponents> strain, stress, dst;
  double lambda, two_mu;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
    const double trace = strain[0](i) + strain[1](i) + strain[2](i);
    for (int a = 0; a < kSymComponents; ++a)
      dst[a](i) = stress[a](i) - (lambda * (a < kNormalComponents ? trace : 0.0) +
                                  two_mu * strain[a](i));
  }
};

template <int N>
struct CudaFieldSums {
  using value_type = double[];
  int value_count = N;
  Kokkos::Array<Real::const_type, N> fields;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, double* out) const {
    for (int a = 0; a < N; ++a) out[a] += fields[a](i);
  }
};

struct CudaApplyTangent {
  Kokkos::Array<const double*, kTangentComponents> k_ptrs;
  Kokkos::Array<Real::const_type, kSymComponents> v;
  Kokkos::Array<Real, kSymComponents> d_sigma;
  Kokkos::Array<Real, kSymComponents> d_tau;
  double lambda0;
  double two_mu0;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
    double v_loc[kSymComponents];
    for (int a = 0; a < kSymComponents; ++a) v_loc[a] = v[a](i);
    const double tr_v = v_loc[0] + v_loc[1] + v_loc[2];
    for (int a = 0; a < kSymComponents; ++a) {
      double ds = 0.0;
      for (int b = 0; b < kSymComponents; ++b) {
        ds += k_ptrs[a * kSymComponents + b][i] * v_loc[b];
      }
      d_sigma[a](i) = ds;
      const double c0v = lambda0 * (a < kNormalComponents ? tr_v : 0.0) +
                         two_mu0 * v_loc[a];
      d_tau[a](i) = ds - c0v;
    }
  }
};

struct CudaUnpackSix {
  Real::const_type packed;
  Kokkos::Array<Real, kSymComponents> dst;
  std::size_t n_voxels;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
    for (int a = 0; a < kSymComponents; ++a) {
      dst[a](i) = packed(static_cast<std::size_t>(a) * n_voxels + i);
    }
  }
};

struct CudaDiffShiftPack {
  Kokkos::Array<Real::const_type, kSymComponents> lhs;
  Kokkos::Array<Real::const_type, kSymComponents> rhs;
  Kokkos::Array<double, kSymComponents> shift;
  Real packed;
  std::size_t n_voxels;
  double sign;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
    for (int a = 0; a < kSymComponents; ++a) {
      const double val = lhs[a](i) - rhs[a](i) + shift[a];
      packed(static_cast<std::size_t>(a) * n_voxels + i) = sign * val;
    }
  }
};
#endif

double local_field_sum(const Field<double>& field) {
  const int nx = field.extent(0);
  const int ny = field.extent(1);
  const int nz = field.extent(2);
  double local = 0.0;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        local += field.host(i, j, k);
      }
    }
  }
  return local;
}

/// The v1 Newton driver's tangent-constancy floor (the D13 homogeneous
/// scope). MEASURED: a homogeneous law -- the built-in isotropic law on
/// constant (lambda, mu) fields, or a law with a state-independent tangent
/// -- returns BIT-IDENTICAL tangent values at every voxel, so the global
/// spread is exactly 0.0 (the scratch rehearsal prints it). A spatially
/// heterogeneous law returns spreads of O(contrast) (measured 1.0 at a
/// 2x two-region fixture, i.e. twelve orders above this floor). The floor
/// is the roundoff scale of the solver's O(1) normalized moduli (the h = 1
/// bookkeeping); a non-bit-identical per-voxel computation (same physical
/// value, different arithmetic path) still sits far below it, while a real
/// heterogeneity cannot. A relative floor is the recorded v2 refinement if
/// a real-units law ever needs it.
constexpr double kNewtonTangentSpread = 1e-12;

/// Relative pivot floor of the Newton system's 6x6 Gauss-Jordan solve.
/// The reference split (I + Ghat (K - C0)) must be invertible per mode for
/// a Newton step to exist; like the operator's own kMinRelativePivot this
/// is unreachable for a positive-definite K and a positive reference
/// medium, and it exists so that a pathological configuration refuses
/// LOUDLY instead of returning garbage (the v1 policy: never a silent use
/// of an approximate inverse).
constexpr double kNewtonMinRelativePivot = 1e-12;

/**
 * \brief The stored 6x6 reference stiffness `C0` in the TFEL TRUE-shear
 *        convention (the same matrix GreenOperator::reference_compliance
 *        builds: the normal block lambda0 / lambda0 + 2 mu0, the shear
 *        diagonal 2 mu0).
 *
 * \param lambda0 The reference first Lamé coefficient.
 * \param mu0     The reference shear modulus.
 * \param c0      OUT: 36 entries, row-major `C0[a*6+b]`.
 */
void build_reference_stiffness(double lambda0, double mu0, double c0[36]) {
  for (int r = 0; r < kSymComponents; ++r) {
    for (int c = 0; c < kSymComponents; ++c) {
      double value = 0.0;
      if (r < kNormalComponents && c < kNormalComponents) {
        value = (r == c) ? lambda0 + kIsotropicShearFactor * mu0 : lambda0;
      } else if (r >= kNormalComponents && r == c) {
        value = kIsotropicShearFactor * mu0;
      }
      c0[kSymComponents * r + c] = value;
    }
  }
}

/**
 * \brief `tau_a = sigma_a - (lambda0 tr(eps) dnorm_a + 2 mu0 eps_a)`,
 *        pointwise over the local slab.
 *
 * The tail of assemble_polarisation(), extracted so the Newton driver
 * assembles F from the stress its OWN stress_and_tangent call produced
 * (a second law evaluation per step would be wasted work, and with a
 * state-carrying law it is work whose consistency rests on the restart
 * discipline). The expressions are the original loop's, statement for
 * statement, so the fixed-point path's arithmetic -- and the pinned m5
 * numbers -- do not move.
 *
 * \param nx, ny, nz The local slab extents.
 * \param lambda0    The reference first Lamé coefficient.
 * \param mu0        The reference shear modulus.
 * \param eps        The 6 strain components (read-only).
 * \param sigma      The 6 stress components (read-only).
 * \param tau        OUT: the 6 polarisation components (overwritten).
 */
void assemble_tau_from_sigma(int nx, int ny, int nz, double lambda0,
                             double mu0,
                             const std::vector<Field<double>>& eps,
                             const std::vector<Field<double>>& sigma,
                             std::vector<Field<double>>& tau) {
  for (int a = 0; a < kSymComponents; ++a) {
    const Field<double>& e0 = eps[0];
    const Field<double>& e1 = eps[1];
    const Field<double>& e2 = eps[2];
    const Field<double>& ea = eps[static_cast<std::size_t>(a)];
    const Field<double>& sa = sigma[static_cast<std::size_t>(a)];
    Field<double>& ta = tau[static_cast<std::size_t>(a)];
    const double dnorm = (a < kNormalComponents) ? 1.0 : 0.0;
    Runtime::for_each_3d(nx, ny, nz, [&](Index3D c) {
      const double tr = e0.host(c.i, c.j, c.k) + e1.host(c.i, c.j, c.k) +
                        e2.host(c.i, c.j, c.k);
      ta.host(c.i, c.j, c.k) =
          sa.host(c.i, c.j, c.k) -
          (lambda0 * tr * dnorm + 2.0 * mu0 * ea.host(c.i, c.j, c.k));
    });
  }
}

/**
 * \brief Solve the per-mode 6x6 complex Newton system `M x = rhs` by
 *        Gauss-Jordan elimination with partial pivoting (no LAPACK: a
 *        6x6 system is a few hundred flops, and the operator's own
 *        per-mode inverse is hand-rolled the same way).
 *
 * \param m   The 6x6 matrix, row-major `M[a*6+b]`.
 * \param rhs The right-hand side, 6 entries.
 * \param x   OUT: the solution, 6 entries.
 * \throws std::runtime_error If the pivot is negligible relative to the
 *         largest matrix entry (a singular Newton system: the reference
 *         split cannot be inverted at that mode).
 */
void solve_dense_6x6(const std::complex<double> m[36],
                     const std::complex<double> rhs[6],
                     std::complex<double> x[6]) {
  std::complex<double> a[6][12];
  double scale = 0.0;
  for (int r = 0; r < kSymComponents; ++r) {
    for (int c = 0; c < kSymComponents; ++c) {
      a[r][c] = m[kSymComponents * r + c];
      a[r][kSymComponents + c] = (r == c) ? std::complex<double>(1.0, 0.0)
                                          : std::complex<double>(0.0, 0.0);
      const double mag = std::abs(a[r][c]);
      if (mag > scale) {
        scale = mag;
      }
    }
  }
  for (int col = 0; col < kSymComponents; ++col) {
    int pivot = col;
    for (int r = col + 1; r < kSymComponents; ++r) {
      if (std::abs(a[r][col]) > std::abs(a[pivot][col])) {
        pivot = r;
      }
    }
    if (std::abs(a[pivot][col]) <= kNewtonMinRelativePivot * scale) {
      throw std::runtime_error(
          "MechanicsCell::solve_newton: singular Newton system -- the "
          "per-mode matrix I + Ghat (K - C0) cannot be inverted (a "
          "negligible pivot relative to the largest entry)");
    }
    if (pivot != col) {
      for (int c = 0; c < 2 * kSymComponents; ++c) {
        std::swap(a[col][c], a[pivot][c]);
      }
    }
    const std::complex<double> d = a[col][col];
    for (int c = 0; c < 2 * kSymComponents; ++c) {
      a[col][c] /= d;
    }
    for (int r = 0; r < kSymComponents; ++r) {
      if (r == col) {
        continue;
      }
      const std::complex<double> f = a[r][col];
      if (f == std::complex<double>(0.0, 0.0)) {
        continue;
      }
      for (int c = 0; c < 2 * kSymComponents; ++c) {
        a[r][c] -= f * a[col][c];
      }
    }
  }
  for (int r = 0; r < kSymComponents; ++r) {
    std::complex<double> acc{0.0, 0.0};
    for (int c = 0; c < kSymComponents; ++c) {
      acc += a[r][kSymComponents + c] * rhs[c];
    }
    x[r] = acc;
  }
}

/**
 * \brief Check whether the law's tangent is spatially constant over the
 *        global grid to the roundoff floor (`kNewtonTangentSpread`).
 *
 * Returns `false` if any component varies spatially beyond the floor (never
 * throws on spatial heterogeneity, so the caller can dispatch to matrix-free
 * Newton-Krylov). Still throws on non-finite tangent entries (coordinated via
 * `core::collective_failure`).
 *
 * \param tangent  The 36 per-voxel tangent fields from the law.
 * \param mpi_comm The communicator (opaque `void*`).
 * \param k_out    OUT: 36 entries, row-major `K[a*6+b]` (populated when true).
 * \return `true` if all 36 tangent components are globally constant within the
 *         floor, `false` if spatially varying.
 * \throws std::runtime_error On any non-finite tangent entry.
 */
bool is_tangent_constant(const std::vector<Field<double>>& tangent,
                         void* mpi_comm, double k_out[36]) {
  std::string local_nonfinite;
  for (int c = 0; c < kTangentComponents && local_nonfinite.empty(); ++c) {
    const Field<double>& t = tangent[static_cast<std::size_t>(c)];
    const int nx = t.extent(0);
    const int ny = t.extent(1);
    const int nz = t.extent(2);
    for (int k = 0; k < nz && local_nonfinite.empty(); ++k) {
      for (int j = 0; j < ny && local_nonfinite.empty(); ++j) {
        for (int i = 0; i < nx; ++i) {
          if (!std::isfinite(t.host(i, j, k))) {
            local_nonfinite =
                "MechanicsCell::solve_newton: the law's tangent contains a "
                "non-finite value at K[" +
                std::to_string(c / kSymComponents) + "," +
                std::to_string(c % kSymComponents) + "](" +
                std::to_string(i) + ", " + std::to_string(j) + ", " +
                std::to_string(k) + ")";
            break;
          }
        }
      }
    }
  }
  const std::string nonfinite_failure = core::collective_failure(
      local_nonfinite.empty(), local_nonfinite, mpi_comm);
  if (!nonfinite_failure.empty()) {
    throw std::runtime_error(nonfinite_failure);
  }

  bool is_const = true;
  for (int c = 0; c < kTangentComponents; ++c) {
    const Field<double>& t = tangent[static_cast<std::size_t>(c)];
    const std::array<double, 2> extremes =
        core::cell::global_minmax(t, mpi_comm);
    const double spread = extremes[1] - extremes[0];
    if (!std::isfinite(extremes[0]) || !std::isfinite(extremes[1]) ||
        !std::isfinite(spread)) {
      throw std::runtime_error(
          "MechanicsCell::solve_newton: the law's tangent has non-finite "
          "global extremes at K[" +
          std::to_string(c / kSymComponents) + "," +
          std::to_string(c % kSymComponents) + "]");
    }
    const double scale =
        std::max(1.0, std::max(std::abs(extremes[0]), std::abs(extremes[1])));
    const double floor = kNewtonTangentSpread * scale;
    if (spread > floor) {
      is_const = false;
      break;
    }
    k_out[c] = (t.size() > 0) ? t.host(0, 0, 0) : extremes[0];
  }
  return is_const;
}

/**
 * \brief Solve an `m x m` symmetric positive-definite principal submatrix
 *        `C0_{SS} x = rhs` via Cholesky factorization (`m <= 6`).
 *
 * \param c0    Full 6x6 reference stiffness matrix `C0[a*6+b]`.
 * \param s_idx Component indices forming subset `S`.
 * \param rhs   Right-hand side vector of length `s_idx.size()`.
 * \param dx    OUT: solution vector of length `s_idx.size()`.
 */
void solve_spd_submatrix(const double c0[36], const std::vector<int>& s_idx,
                         const double* rhs, double* dx) {
  const int m = static_cast<int>(s_idx.size());
  if (m == 0) return;
  double L[kSymComponents][kSymComponents] = {};
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j <= i; ++j) {
      double sum = c0[s_idx[static_cast<std::size_t>(i)] * kSymComponents +
                      s_idx[static_cast<std::size_t>(j)]];
      for (int k = 0; k < j; ++k) {
        sum -= L[i][k] * L[j][k];
      }
      if (i == j) {
        if (!(sum > 0.0) || !std::isfinite(sum)) {
          throw std::runtime_error(
              "MechanicsCell: reference stiffness submatrix C0_SS is not SPD");
        }
        L[i][j] = std::sqrt(sum);
      } else {
        L[i][j] = sum / L[j][j];
      }
    }
  }
  double y[kSymComponents] = {};
  for (int i = 0; i < m; ++i) {
    double sum = rhs[i];
    for (int k = 0; k < i; ++k) sum -= L[i][k] * y[k];
    y[i] = sum / L[i][i];
  }
  for (int i = m - 1; i >= 0; --i) {
    double sum = y[i];
    for (int k = i + 1; k < m; ++k) sum -= L[k][i] * dx[k];
    dx[i] = sum / L[i][i];
  }
}

bool has_stress_components(const MacroLoad& load) {
  for (int a = 0; a < kSymComponents; ++a) {
    if (load.bc[static_cast<std::size_t>(a)] == ComponentBC::Stress) {
      return true;
    }
  }
  return false;
}

std::array<double, kSymComponents> compute_initial_strain(
    double lambda0, double mu0, const MacroLoad& load) {
  std::array<double, kSymComponents> e{};
  std::vector<int> s_idx;
  for (int a = 0; a < kSymComponents; ++a) {
    if (load.bc[static_cast<std::size_t>(a)] == ComponentBC::Strain) {
      e[static_cast<std::size_t>(a)] = load.target[static_cast<std::size_t>(a)];
    } else {
      s_idx.push_back(a);
    }
  }
  if (s_idx.empty()) return e;
  double c0[36];
  build_reference_stiffness(lambda0, mu0, c0);
  double rhs[kSymComponents] = {};
  double sol[kSymComponents] = {};
  for (std::size_t p = 0; p < s_idx.size(); ++p) {
    const int s = s_idx[p];
    double val = load.target[static_cast<std::size_t>(s)];
    for (int a = 0; a < kSymComponents; ++a) {
      if (load.bc[static_cast<std::size_t>(a)] == ComponentBC::Strain) {
        val -= c0[s * kSymComponents + a] * e[static_cast<std::size_t>(a)];
      }
    }
    rhs[p] = val;
  }
  solve_spd_submatrix(c0, s_idx, rhs, sol);
  for (std::size_t p = 0; p < s_idx.size(); ++p) {
    e[static_cast<std::size_t>(s_idx[p])] = sol[p];
  }
  return e;
}

double compute_eta(double r2, const double mean_sig[kSymComponents],
                   const MacroLoad& load, double mu0, double ntot) {
  double stress_norm2 = 0.0;
  for (int a = 0; a < kSymComponents; ++a) {
    stress_norm2 += mean_sig[a] * mean_sig[a];
  }
  const double stress_norm = std::sqrt(stress_norm2);
  const double scale = (stress_norm > 0.0) ? stress_norm : mu0;
  const double eta_div = std::sqrt(r2) / (ntot * scale);

  double bc_err2 = 0.0;
  double target_norm2 = 0.0;
  bool has_stress = false;
  for (int a = 0; a < kSymComponents; ++a) {
    if (load.bc[static_cast<std::size_t>(a)] == ComponentBC::Stress) {
      has_stress = true;
      const double t = load.target[static_cast<std::size_t>(a)];
      const double diff = t - mean_sig[a];
      bc_err2 += diff * diff;
      target_norm2 += t * t;
    }
  }
  if (!has_stress) return eta_div;
  const double bc_scale = std::max(scale, std::sqrt(target_norm2));
  const double eta_bc = std::sqrt(bc_err2) / bc_scale;
  return std::hypot(eta_div, eta_bc);
}

/// The construction skeleton both constructors share: validation, the FFT
/// backend and the local slab it owns. (The frozen header declares no
/// private init helper, so the shared construction path lives in the
/// file-local builders below.)
struct Skeleton {
  std::unique_ptr<detail::CellFft> fft;
  FieldResidency residency{FieldResidency::Host};
  std::array<int, 3> low{0, 0, 0};
  /// The OUTBOX low corner (the spectral buffers' global origin; it equals
  /// `low` on every rank under the D2 invariant, x is never split).
  std::array<int, 3> out_low{0, 0, 0};
  /// The REAL slab extents (the backend's inbox).
  int nx{0};
  int ny{0};
  int nz{0};
  /// The SPECTRAL buffer extents (the backend's outbox; `Nx/2+1` along x
  /// under an r2c transform).
  int snx{0};
  int sny{0};
  int snz{0};
  /// `FftBackend::half_axis()` (-1 c2c, 0 r2c along x): the residual
  /// monitor's mode weights.
  int half_axis{-1};
  int n_ranks{1};
  int my_rank{0};
};

/**
 * \brief Validate the global inputs, build the backend, and read the local
 *        slab off its inbox (the only authority on the real slab, the M2
 *        rule) and its spectral box off its outbox (docs/DESIGN_R2C.md A1).
 *
 * \param grid     The caller's grid (global extents and lengths).
 * \param mpi_comm The communicator (opaque `void*`).
 * \param fft_kind Which transform the backend implements.
 * \param execution Execution backend.
 * \param transport CUDA transpose transport.
 * \return The skeleton: the backend, the real and spectral extents, the
 *         half-spectrum axis and the rank info.
 * \throws std::invalid_argument On a null communicator or non-positive
 *         global extents.
 */
Skeleton build_skeleton(const SpectralGrid& grid, void* mpi_comm,
                        FftKind fft_kind, ExecutionKind execution, CudaTransport transport) {
  if (mpi_comm == nullptr) {
    throw std::invalid_argument("MechanicsCell: mpi_comm must not be null");
  }
  if (grid.Nx <= 0 || grid.Ny <= 0 || grid.Nz <= 0) {
    throw std::invalid_argument("MechanicsCell: grid extents must be positive");
  }
  // The sanctioned MPI_Comm <-> void* boundary (house rule 5): mpi.h stays out
  // of the public headers.
  MPI_Comm comm = core::to_mpi_comm(mpi_comm);
  Skeleton s;
  MPI_Comm_rank(comm, &s.my_rank);
  MPI_Comm_size(comm, &s.n_ranks);
  s.fft = std::make_unique<detail::CellFft>(fft_kind, std::array{grid.Nx, grid.Ny, grid.Nz},
                                            mpi_comm, execution, transport);
  s.residency = s.fft->residency();
  s.half_axis = s.fft->half_axis();
  s.low = s.fft->origin();
  const auto real = s.fft->real_shape();
  s.nx = real[0]; s.ny = real[1]; s.nz = real[2];
  s.out_low = s.fft->spectral_origin();
  const auto spectral = s.fft->spectral_shape();
  s.snx = spectral[0]; s.sny = spectral[1]; s.snz = spectral[2];
  return s;
}

/**
 * \brief Refuse a voxel field whose slab is not this rank's backend slab.
 *
 * The message mirrors M4's refusal shape: the conductivity/modulus must be
 * exactly this rank's slab, because a field built on the global grid would
 * be silently misindexed at np > 1.
 *
 * \param voxels The per-voxel coefficient field (local slab).
 * \param name   The parameter name, for the message.
 * \param nx     The backend slab extent along axis 0.
 * \param ny     The backend slab extent along axis 1.
 * \param nz     The backend slab extent along axis 2.
 * \throws std::invalid_argument On any extent mismatch. The CALLER runs this
 *         through core::collective_guard: the mismatch is rank-local data, so
 *         one rank's refusal must be reduced before the next collective or its
 *         peers block (the 2026-11-09 audit, A03).
 */
void check_field_slab(const Field<double>& voxels, const char* name, int nx,
                      int ny, int nz) {
  if (voxels.extent(0) != nx || voxels.extent(1) != ny ||
      voxels.extent(2) != nz) {
    throw std::invalid_argument(
        std::string(name) + " has local shape (" +
        std::to_string(voxels.extent(0)) + ", " +
        std::to_string(voxels.extent(1)) + ", " +
        std::to_string(voxels.extent(2)) +
        ") but this rank's backend slab is (" + std::to_string(nx) + ", " +
        std::to_string(ny) + ", " + std::to_string(nz) + ")");
  }
}

/**
 * \brief Resolve one reference Lame coefficient of the (lambda, mu)
 *        constructor: NaN -> the midpoint of the field's GLOBAL extremes
 *        (Willot's measured direct-scheme optimum, note D4); otherwise the
 *        explicit value.
 *
 * The extremes are global reductions (`core::cell::global_minmax`): a
 * rank-local midpoint would differ from rank to rank and the operator would
 * not be one operator anymore.
 *
 * \param voxels     The per-voxel coefficient field (local slab).
 * \param ref        The requested reference; NaN means "midpoint".
 * \param mpi_comm   The communicator (opaque `void*`).
 * \param field_name The field's name, for the "midpoint" message.
 * \param ref_name   The reference's name, for both messages.
 * \return The resolved, validated reference.
 * \throws std::invalid_argument On a non-positive/non-finite explicit value,
 *         a midpoint that is not positive and finite, or rank disagreement on
 *         whether auto-midpoint is requested.
 * \throws std::runtime_error If local voxel access/reduction fails on any rank
 *         (coordinated through core::collective_failure before MPI_Allreduce).
 */
double resolve_reference(const Field<double>& voxels, double ref,
                         void* mpi_comm, const char* field_name,
                         const char* ref_name) {
  MPI_Comm comm = core::to_mpi_comm(mpi_comm);
  const int local_auto = std::isnan(ref) ? 1 : 0;
  int min_auto = local_auto;
  int max_auto = local_auto;
  MPI_Allreduce(&local_auto, &min_auto, 1, MPI_INT, MPI_MIN, comm);
  MPI_Allreduce(&local_auto, &max_auto, 1, MPI_INT, MPI_MAX, comm);
  if (min_auto != max_auto) {
    throw std::invalid_argument(
        std::string("MechanicsCell: ") + ref_name +
        " must either be NaN (auto midpoint) on every rank or an explicit "
        "value on every rank");
  }

  if (!std::isnan(ref)) {
    std::string local_error;
    if (!(ref > 0.0) || !std::isfinite(ref)) {
      local_error = std::string("MechanicsCell: ") + ref_name +
                    " must be positive and finite";
    }
    const std::string failure =
        core::collective_failure(local_error.empty(), local_error, mpi_comm);
    if (!failure.empty()) {
      throw std::invalid_argument(failure);
    }
    return ref;
  }

  std::array<double, 2> local_extremes{
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity()};
  std::string local_error;
  try {
#ifdef ALOUETTE_HAVE_GPU
    if (voxels.residency() == FieldResidency::Cuda) {
      local_extremes = FieldOps::positive_extrema(voxels);
    } else
#endif
    {
      const int nx = voxels.extent(0);
      const int ny = voxels.extent(1);
      const int nz = voxels.extent(2);
      for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
          for (int i = 0; i < nx; ++i) {
            const double v = voxels.host(i, j, k);
            if (v < local_extremes[0]) local_extremes[0] = v;
            if (v > local_extremes[1]) local_extremes[1] = v;
          }
        }
      }
    }
  } catch (const std::exception& error) {
    local_error = std::string("MechanicsCell: ") + error.what();
  }
  const std::string failure =
      core::collective_failure(local_error.empty(), local_error, mpi_comm);
  if (!failure.empty()) {
    throw std::runtime_error(failure);
  }

  std::array<double, 2> extremes{};
  MPI_Allreduce(&local_extremes[0], &extremes[0], 1, MPI_DOUBLE, MPI_MIN, comm);
  MPI_Allreduce(&local_extremes[1], &extremes[1], 1, MPI_DOUBLE, MPI_MAX, comm);
  const double midpoint = 0.5 * (extremes[0] + extremes[1]);
  if (!(midpoint > 0.0) || !std::isfinite(midpoint)) {
    throw std::invalid_argument(
        std::string("MechanicsCell: the midpoint of the ") + field_name +
        " extremes is not positive and finite; pass an explicit " + ref_name);
  }
  return midpoint;
}

/// The per-component workspace both constructors share (see Skeleton): the
/// Green operator, the six-per-component buffer set and the accelerator.
struct Workspace {
  std::unique_ptr<GreenOperator> green_op;
  std::vector<Field<double>> eps;
  std::vector<Field<double>> sigma;
  std::vector<Field<double>> tau;
  std::vector<Field<std::complex<double>>> eps_hat;
  std::vector<Field<std::complex<double>>> tau_hat;
  std::vector<Field<std::complex<double>>> corr_hat;
  std::vector<Field<double>> g_eps;
  std::vector<Field<double>> fp_residual;
  std::unique_ptr<core::Anderson> anderson;
};

/**
 * \brief Build the Green operator and the per-component buffer set on the
 *        local slab (real) and the backend's outbox (spectral).
 *
 * The operator's own grid carries the GLOBAL extents and physical wave
 * numbers plus this rank's global-mode offsets (the M2 rule: a
 * local-index-only symbol would collapse the operator at np = Ny), taken
 * from the OUTBOX low corner (docs/DESIGN_R2C.md A1/A3). Every real buffer
 * is the LOCAL slab, every spectral buffer the OUTBOX, never the global
 * grid.
 *
 * \param grid      The caller's grid.
 * \param skeleton  The slab and backend facts from build_skeleton.
 * \param d         The dimensionality (2 or 3).
 * \param kind      Which Green operator.
 * \param lambda0   The reference first Lame coefficient.
 * \param mu0       The reference shear modulus.
 * \param use_anderson Build the AA(m) accelerator.
 * \param mpi_comm  The communicator (opaque `void*`).
 * \return The workspace, ready to be moved into the members.
 */
Workspace build_workspace(const SpectralGrid& grid, const Skeleton& skeleton,
                          int d, GreenOperatorKind kind, double lambda0,
                          double mu0, bool use_anderson, void* mpi_comm) {
  Workspace ws;

  // The operator's grid: global extents and physical wave numbers plus this
  // rank's global-mode offsets, taken from the OUTBOX low corner
  // (docs/DESIGN_R2C.md A1/A3: the spectral buffers' origin; it equals the
  // inbox one because x is never split).
  const SpectralGrid g(grid.Nx, grid.Ny, grid.Nz, grid.Lx, grid.Ly, grid.Lz,
                       skeleton.out_low[0], skeleton.out_low[1],
                       skeleton.out_low[2]);
  ws.green_op = std::make_unique<GreenOperator>(
      skeleton.snx, skeleton.sny, skeleton.snz, g, d, kind, lambda0, mu0,
      skeleton.half_axis);

  ws.eps.reserve(static_cast<std::size_t>(kSymComponents));
  ws.sigma.reserve(static_cast<std::size_t>(kSymComponents));
  ws.tau.reserve(static_cast<std::size_t>(kSymComponents));
  ws.eps_hat.reserve(static_cast<std::size_t>(kSymComponents));
  ws.tau_hat.reserve(static_cast<std::size_t>(kSymComponents));
  ws.corr_hat.reserve(static_cast<std::size_t>(kSymComponents));
  ws.g_eps.reserve(static_cast<std::size_t>(kSymComponents));
  ws.fp_residual.reserve(static_cast<std::size_t>(kSymComponents));
  for (int a = 0; a < kSymComponents; ++a) {
    const std::string tag = std::to_string(a);
    const auto r = skeleton.residency;
    ws.eps.emplace_back("eps_" + tag, skeleton.nx, skeleton.ny, skeleton.nz, r);
    ws.sigma.emplace_back("sigma_" + tag, skeleton.nx, skeleton.ny, skeleton.nz, r);
    ws.tau.emplace_back("tau_" + tag, skeleton.nx, skeleton.ny, skeleton.nz, r);
    // The spectral fields are sized from the OUTBOX (docs/DESIGN_R2C.md A2).
    ws.eps_hat.emplace_back("eps_hat_" + tag, skeleton.snx, skeleton.sny,
                            skeleton.snz, r);
    ws.tau_hat.emplace_back("tau_hat_" + tag, skeleton.snx, skeleton.sny,
                            skeleton.snz, r);
    ws.corr_hat.emplace_back("corr_hat_" + tag, skeleton.snx, skeleton.sny,
                             skeleton.snz, r);
    ws.g_eps.emplace_back("g_eps_" + tag, skeleton.nx, skeleton.ny, skeleton.nz, r);
    ws.fp_residual.emplace_back("fp_residual_" + tag, skeleton.nx, skeleton.ny,
                                skeleton.nz, r);
  }

  // The per-iteration buffers start clean. eps_ = 0 is the "no load yet"
  // state; set_applied_strain() establishes the real one.
  const auto zero_real = [&](Field<double>& f) {
    Runtime::for_each_3d(skeleton.nx, skeleton.ny, skeleton.nz,
                         [&f](Index3D c) { f.host(c.i, c.j, c.k) = 0.0; });
  };
  const auto zero_cplx = [&](Field<std::complex<double>>& f) {
    Runtime::for_each_3d(skeleton.snx, skeleton.sny, skeleton.snz,
                         [&f](Index3D c) {
                           f.host(c.i, c.j, c.k) =
                               std::complex<double>(0.0, 0.0);
                         });
  };
  for (int a = 0; a < kSymComponents && skeleton.residency == FieldResidency::Host; ++a) {
    zero_real(ws.eps[static_cast<std::size_t>(a)]);
    zero_real(ws.sigma[static_cast<std::size_t>(a)]);
    zero_real(ws.tau[static_cast<std::size_t>(a)]);
    zero_real(ws.g_eps[static_cast<std::size_t>(a)]);
    zero_real(ws.fp_residual[static_cast<std::size_t>(a)]);
    zero_cplx(ws.eps_hat[static_cast<std::size_t>(a)]);
    zero_cplx(ws.tau_hat[static_cast<std::size_t>(a)]);
    zero_cplx(ws.corr_hat[static_cast<std::size_t>(a)]);
  }

  // `FftBackend::forward` takes the real field directly (docs/DESIGN_R2C.md
  // D3), so `corr_hat_` no longer doubles as an embed staging slot: it is
  // only ever the operator's spectral output.

  if (use_anderson) {
    // The component count is kSymComponents (6), NOT d (2 or 3): the M5
    // iterate carries all six symmetric components, the zeros included.
    ws.anderson = std::make_unique<core::Anderson>(
        skeleton.nx, skeleton.ny, skeleton.nz, kSymComponents, kAndersonM,
        mpi_comm, skeleton.residency);
  }
  return ws;
}

}  // namespace

void MechanicsCell::assemble_tau_dispatch(
    int nx, int ny, int nz, double lambda0, double mu0,
    FieldResidency residency, const std::vector<Field<double>>& eps,
    const std::vector<Field<double>>& sigma, std::vector<Field<double>>& tau) {
#ifdef ALOUETTE_HAVE_GPU
  if (residency == FieldResidency::Cuda) {
    ElasticPolarization op{{}, {}, {}, lambda0, kIsotropicShearFactor * mu0};
    for (int a = 0; a < kSymComponents; ++a) {
      op.strain[a] = FieldAccess::view<DeviceExec>(eps[a], true);
      op.stress[a] = FieldAccess::view<DeviceExec>(sigma[a], true);
      op.dst[a] = FieldAccess::view<DeviceExec>(tau[a], false);
    }
    const DeviceExec exec;
    Kokkos::parallel_for("elastic polarization", Range(exec, 0, tau[0].size()), op);
    for (auto& field : tau) FieldAccess::mark_written<DeviceExec>(field);
    return;
  }
#else
  (void)residency;
#endif
  assemble_tau_from_sigma(nx, ny, nz, lambda0, mu0, eps, sigma, tau);
}

void MechanicsCell::sum_six_fields(const std::vector<Field<double>>& fields,
                                   FieldResidency residency,
                                   double out[kSymComponents]) {
#ifdef ALOUETTE_HAVE_GPU
  if (residency == FieldResidency::Cuda) {
    if (fields[0].size() == 0) {
      for (int a = 0; a < kSymComponents; ++a) out[a] = 0.0;
      return;
    }
    CudaFieldSums<kSymComponents> sum_op{};
    for (int a = 0; a < kSymComponents; ++a) {
      FieldAccess::check<DeviceExec>(fields[a]);
      sum_op.fields[a] = FieldAccess::view<DeviceExec>(fields[a], true);
    }
    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> output(
        out, kSymComponents);
    Kokkos::parallel_reduce("mechanics six field sums",
                            Range(0, fields[0].size()), sum_op, output);
    return;
  }
#else
  (void)residency;
#endif
  for (int a = 0; a < kSymComponents; ++a) {
    out[a] = local_field_sum(fields[static_cast<std::size_t>(a)]);
  }
}

/**
 * \brief Construct the cell with the built-in isotropic law: backend first,
 *        then the slab check, the references, the law, the operator and the
 *        buffers.
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in MechanicsCell.h; repeating them here would create a second parameter
 * section for the same argument, which Doxygen reports as a warning. The
 * construction order is load-bearing: the backend is built first because its
 * inbox is the only authority on the local slab, the voxel fields are checked
 * against that slab before anything consumes them, and lambda0/mu0 are
 * resolved before the Green operator, which consumes them. The shared path
 * lives in the file-local build_skeleton/build_workspace builders because the
 * frozen header declares no private init helper.
 *
 * \throws std::invalid_argument On a null communicator, non-positive extents,
 *         a voxel-field slab mismatch, a non-positive/non-finite reference
 *         (explicit or midpoint), or a non-physical Lame value (from
 *         IsotropicLaw).
 */
MechanicsCell::MechanicsCell(const SpectralGrid& grid, void* mpi_comm,
                             const Field<double>& lambda_voxels,
                             const Field<double>& mu_voxels,
                             GreenOperatorKind kind, double lambda_ref,
                             double mu_ref, bool use_anderson,
                             FftKind fft_kind, ExecutionKind execution, CudaTransport transport)
    : mpi_comm_(mpi_comm),
      d_((grid.Nz > 1) ? 3 : 2),
      kind_(kind),
      lambda0_(0.0),
      mu0_(0.0),
      use_anderson_(use_anderson),
      load_{},
      E_cur_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      has_load_(false),
      nx_(0),
      ny_(0),
      nz_(0),
      sx_(0),
      sy_(0),
      sz_(0),
      Nx_(grid.Nx),
      Ny_(grid.Ny),
      Nz_(grid.Nz),
      n_ranks_(1),
      my_rank_(0),
      law_(nullptr) {
  Skeleton skel = build_skeleton(grid, mpi_comm_, fft_kind, execution, transport);
  nx_ = skel.nx;
  ny_ = skel.ny;
  nz_ = skel.nz;
  sx_ = skel.snx;
  sy_ = skel.sny;
  sz_ = skel.snz;
  n_ranks_ = skel.n_ranks;
  my_rank_ = skel.my_rank;
  fft_ = std::move(skel.fft);

  // The 2026-11-09 audit, A03: every one of these checks reads THIS rank's
  // voxel data, so a refusal must be reduced before the next collective
  // (resolve_reference's global_minmax, then build_workspace). Each stage is
  // its own guard so a failure in the first cannot leave a peer inside the
  // second's reduction.
  core::collective_guard(mpi_comm_, "MechanicsCell", [&] {
    check_field_slab(lambda_voxels, "lambda_voxels", nx_, ny_, nz_);
    check_field_slab(mu_voxels, "mu_voxels", nx_, ny_, nz_);
    for (const auto* voxels : {&lambda_voxels, &mu_voxels}) {
#ifdef ALOUETTE_HAVE_GPU
      if (execution == ExecutionKind::Cuda && voxels->residency() == FieldResidency::Cuda)
        FieldAccess::check<DeviceExec>(*voxels);
      else
#endif
        (void)voxels->data();
    }
  });
  lambda0_ = resolve_reference(lambda_voxels, lambda_ref, mpi_comm_,
                               "lambda_voxels", "lambda_ref");
  mu0_ = resolve_reference(mu_voxels, mu_ref, mpi_comm_, "mu_voxels",
                           "mu_ref");

  // The built-in law is OWNED here (the header documents the ownership); its
  // constructor re-validates the voxel values (non-physical Lamé coefficients
  // are a loud refusal, not a NaN that propagates into a plausible C*). That
  // refusal is rank-local data too, so it is coordinated before the operator
  // is built.
  core::collective_guard(mpi_comm_, "MechanicsCell", [&] {
    owned_law_ = std::make_unique<IsotropicLaw>(lambda_voxels, mu_voxels, execution);
  });
  law_ = owned_law_.get();

  // No halo code, no face code and no multi-axis decomposition refusal
  // anywhere in this driver, deliberately: under the voxel-centered
  // constitutive sampling (docs/DESIGN_M5_ELASTICITY.md section 3(b), v3)
  // the constitutive work is pointwise at voxel centres and the monitor is
  // spectral, so the tensor path has NO real-space stencil. M4's single-axis
  // restriction was a halo limitation (its D9) and therefore does not apply
  // here; a multi-axis decomposition is handled by the global-mode offsets
  // the operator's grid already carries.
  Workspace ws = build_workspace(grid, skel, d_, kind_, lambda0_, mu0_,
                                 use_anderson_, mpi_comm_);
  green_op_ = std::move(ws.green_op);
  eps_ = std::move(ws.eps);
  sigma_ = std::move(ws.sigma);
  tau_ = std::move(ws.tau);
  eps_hat_ = std::move(ws.eps_hat);
  tau_hat_ = std::move(ws.tau_hat);
  corr_hat_ = std::move(ws.corr_hat);
  g_eps_ = std::move(ws.g_eps);
  fp_residual_ = std::move(ws.fp_residual);
  anderson_ = std::move(ws.anderson);
}

/**
 * \brief Construct the cell with an explicit local law (the MGIS path, or a
 *        test-local anisotropic law).
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in MechanicsCell.h. The law is BORROWED (the caller must outlive the cell);
 * the reference medium is REQUIRED here (note D4): a law exposes no voxel
 * moduli to derive Willot's midpoint from, so `kAutoMidpoint` (NaN) is not
 * positive and the check below refuses it.
 *
 * \throws std::invalid_argument On a null communicator, non-positive extents,
 *         or a non-positive/non-finite lambda_ref or mu_ref.
 */
MechanicsCell::MechanicsCell(const SpectralGrid& grid, void* mpi_comm,
                             LocalLaw& law, GreenOperatorKind kind,
                             double lambda_ref, double mu_ref,
                             bool use_anderson, FftKind fft_kind,
                             ExecutionKind execution, CudaTransport transport)
    : mpi_comm_(mpi_comm),
      d_((grid.Nz > 1) ? 3 : 2),
      kind_(kind),
      lambda0_(0.0),
      mu0_(0.0),
      use_anderson_(use_anderson),
      load_{},
      E_cur_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      has_load_(false),
      nx_(0),
      ny_(0),
      nz_(0),
      sx_(0),
      sy_(0),
      sz_(0),
      Nx_(grid.Nx),
      Ny_(grid.Ny),
      Nz_(grid.Nz),
      n_ranks_(1),
      my_rank_(0),
      law_(&law) {
  if (!mpi_comm_) throw std::invalid_argument("MechanicsCell: mpi_comm must not be null");
  core::collective_guard(mpi_comm_, "MechanicsCell: law execution", [&] {
    if (!law.supports_execution(execution))
      throw std::invalid_argument("constitutive law does not support requested execution");
  });
  Skeleton skel = build_skeleton(grid, mpi_comm_, fft_kind, execution, transport);
  nx_ = skel.nx;
  ny_ = skel.ny;
  nz_ = skel.nz;
  sx_ = skel.snx;
  sy_ = skel.sny;
  sz_ = skel.snz;
  n_ranks_ = skel.n_ranks;
  my_rank_ = skel.my_rank;
  fft_ = std::move(skel.fft);

  if (!(lambda_ref > 0.0) || !std::isfinite(lambda_ref)) {
    throw std::invalid_argument(
        "MechanicsCell: lambda_ref must be positive and finite (a LocalLaw "
        "has no voxel moduli to derive a midpoint from)");
  }
  if (!(mu_ref > 0.0) || !std::isfinite(mu_ref)) {
    throw std::invalid_argument(
        "MechanicsCell: mu_ref must be positive and finite (a LocalLaw has no "
        "voxel moduli to derive a midpoint from)");
  }
  lambda0_ = lambda_ref;
  mu0_ = mu_ref;

  // See the (lambda, mu) constructor: no real-space stencil, no halo, no
  // multi-axis refusal (section 3(b), v3).
  Workspace ws = build_workspace(grid, skel, d_, kind_, lambda0_, mu0_,
                                 use_anderson_, mpi_comm_);
  green_op_ = std::move(ws.green_op);
  eps_ = std::move(ws.eps);
  sigma_ = std::move(ws.sigma);
  tau_ = std::move(ws.tau);
  eps_hat_ = std::move(ws.eps_hat);
  tau_hat_ = std::move(ws.tau_hat);
  corr_hat_ = std::move(ws.corr_hat);
  g_eps_ = std::move(ws.g_eps);
  fp_residual_ = std::move(ws.fp_residual);
  anderson_ = std::move(ws.anderson);
}

MechanicsCell::~MechanicsCell() = default;
MechanicsCell::MechanicsCell(MechanicsCell&&) noexcept = default;
MechanicsCell& MechanicsCell::operator=(MechanicsCell&&) noexcept = default;

/**
 * \brief The dimensionality (2 or 3).
 * \return 2 when the grid is a single plane, 3 otherwise.
 */
int MechanicsCell::d() const { return d_; }

/**
 * \brief Set an arbitrary finite macroscopic strain and reset the iterate.
 *
 * Parameter documentation and refusal conditions live on the declaration
 * in MechanicsCell.h.
 *
 * \throws std::invalid_argument If any component is non-finite, or if `E[2]`
 *         is non-zero in a 2D run.
 */
void MechanicsCell::set_applied_strain(
    const std::array<double, kSymComponents>& E) {
  for (int a = 0; a < kSymComponents; ++a) {
    if (!std::isfinite(E[static_cast<std::size_t>(a)])) {
      throw std::invalid_argument(
          "MechanicsCell::set_applied_strain: strain components must be finite");
    }
  }
  if (d_ == 2 && E[2] != 0.0) {
    throw std::invalid_argument(
        "MechanicsCell::set_applied_strain: the zz load is refused in a 2D run "
        "(eps_zz == 0 is the generalized plane-strain constraint)");
  }
  set_macro_load(MacroLoad::strain(E));
}

/**
 * \brief Set an arbitrary finite macroscopic stress and reset the iterate.
 *
 * \throws std::invalid_argument If any component is non-finite, or if
 *         `Sigma[2] != 0.0` in a 2D run.
 */
void MechanicsCell::set_applied_stress(
    const std::array<double, kSymComponents>& Sigma) {
  set_macro_load(MacroLoad::stress(Sigma));
}

/**
 * \brief Set an arbitrary finite mixed strain/stress macroscopic load and
 *        reset the iterate.
 *
 * \throws std::invalid_argument If any target component is non-finite, or if
 *         `target[2] != 0.0` in a 2D run.
 */
void MechanicsCell::set_macro_load(const MacroLoad& load) {
  for (int a = 0; a < kSymComponents; ++a) {
    if (!std::isfinite(load.target[static_cast<std::size_t>(a)])) {
      throw std::invalid_argument(
          "MechanicsCell::set_macro_load: target components must be finite");
    }
  }
  if (d_ == 2 && load.target[2] != 0.0) {
    throw std::invalid_argument(
        "MechanicsCell::set_macro_load: zz target must be 0.0 in a 2D run "
        "(plane strain or plane stress)");
  }
  load_ = load;
  E_cur_ = compute_initial_strain(lambda0_, mu0_, load_);
  has_load_ = true;

#ifdef ALOUETTE_HAVE_GPU
  if (fft_->residency() == FieldResidency::Cuda) {
    core::collective_guard(mpi_comm_, "MechanicsCell::set_macro_load", [&] {
      for (int a = 0; a < kSymComponents; ++a) FieldAccess::check<DeviceExec>(eps_[a]);
    });
  }
#endif
  for (int a = 0; a < kSymComponents; ++a) {
    Field<double>& xa = eps_[static_cast<std::size_t>(a)];
#ifdef ALOUETTE_HAVE_GPU
    if (fft_->residency() == FieldResidency::Cuda) FieldOps::fill(xa, E_cur_[a]);
    else
#endif
    Runtime::for_each_3d(nx_, ny_, nz_, [&](Index3D c) {
      xa.host(c.i, c.j, c.k) = E_cur_[static_cast<std::size_t>(a)];
    });
    fft_->forward(xa, eps_hat_[a]);
  }

  if (anderson_) {
    anderson_->reset();
  }
}

bool MechanicsCell::solve_newton(int max_iter, double eta_tol) {
  return solve_newton(max_iter, eta_tol, NewtonOptions{});
}

bool MechanicsCell::solve_newton(int max_iter, double eta_tol,
                                 const NewtonOptions& opts) {
  if (!has_load_) {
    throw std::runtime_error(
        "MechanicsCell::solve_newton: no applied load -- call "
        "set_applied_strain(), set_applied_stress(), or set_macro_load() first");
  }
  if (!law_->supports_tangent()) {
    throw std::runtime_error(
        "MechanicsCell::solve_newton: the law supports no consistent tangent "
        "(supports_tangent() is false). The Newton driver requires "
        "LocalLaw::stress_and_tangent; the MGIS path maps this to "
        "INTEGRATION_CONSISTENT_TANGENT_OPERATOR");
  }
  if (max_iter < 0 || !(eta_tol >= 0.0) || !std::isfinite(eta_tol) ||
      !(opts.krylov_rtol > 0.0 && opts.krylov_rtol < 1.0) ||
      opts.krylov_max_iter < 1 || opts.krylov_restart < 1 ||
      !(opts.armijo_c1 >= 0.0) || !std::isfinite(opts.armijo_c1) ||
      opts.max_backtracks < 0) {
    throw std::invalid_argument(
        "MechanicsCell::solve_newton: invalid Newton or Krylov options");
  }

  MPI_Comm comm = core::to_mpi_comm(mpi_comm_);
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);
  const auto low = fft_->spectral_origin();
  const FieldResidency residency = fft_->residency();
  const bool is_cuda = (residency == FieldResidency::Cuda);
  const bool has_stress_bc = has_stress_components(load_);
  const std::size_t n_voxels =
      static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_) *
      static_cast<std::size_t>(nz_);

#ifdef ALOUETTE_HAVE_GPU
  if (is_cuda) {
    core::collective_guard(mpi_comm_, "MechanicsCell::solve_newton", [&] {
      for (int a = 0; a < kSymComponents; ++a) FieldAccess::check<DeviceExec>(eps_[a]);
    });
  }
#endif

  iterations_ = 0;
  for (int a = 0; a < kSymComponents; ++a) {
    fft_->forward(eps_[a], eps_hat_[a]);
  }

  std::vector<Field<double>> tangent;
  tangent.reserve(static_cast<std::size_t>(kTangentComponents));
  for (int c = 0; c < kTangentComponents; ++c) {
    tangent.emplace_back("K_" + std::to_string(c), nx_, ny_, nz_, residency);
  }

  double c0[36];
  build_reference_stiffness(lambda0_, mu0_, c0);

  // Lazy Newton-Krylov scratch (only allocated when the NK path is entered).
  bool nk_initialized = false;
  std::vector<Field<double>> trial;
  std::vector<Field<double>> sigma_tmp;
  std::vector<Field<double>> tau_tmp;
  std::vector<Field<double>> g_tmp;
  std::vector<Field<std::complex<double>>> tau_hat_tmp;
  std::vector<Field<std::complex<double>>> corr_hat_tmp;
  // Host NK scratch
  core::KrylovVector host_rhs;
  core::KrylovVector host_delta;
  core::FlexibleGmresWorkspace host_gmres_ws;
  std::vector<Field<double>> host_v_comp;
#ifdef ALOUETTE_HAVE_GPU
  std::unique_ptr<Field<double>> cuda_rhs_pack;
  std::unique_ptr<Field<double>> cuda_delta_pack;
  std::unique_ptr<detail::DeviceFlexibleGmres> cuda_gmres;
  std::vector<Field<double>> cuda_v_comp;
  std::vector<Field<double>> cuda_d_sigma;
#endif

  auto ensure_nk_workspace = [&]() {
    if (nk_initialized) return;
    nk_initialized = true;
    trial.reserve(kSymComponents);
    sigma_tmp.reserve(kSymComponents);
    tau_tmp.reserve(kSymComponents);
    g_tmp.reserve(kSymComponents);
    tau_hat_tmp.reserve(kSymComponents);
    corr_hat_tmp.reserve(kSymComponents);
    for (int a = 0; a < kSymComponents; ++a) {
      const std::string tag = std::to_string(a);
      trial.emplace_back("nk_trial_" + tag, nx_, ny_, nz_, residency);
      sigma_tmp.emplace_back("nk_sigma_" + tag, nx_, ny_, nz_, residency);
      tau_tmp.emplace_back("nk_tau_" + tag, nx_, ny_, nz_, residency);
      g_tmp.emplace_back("nk_g_" + tag, nx_, ny_, nz_, residency);
      tau_hat_tmp.emplace_back("nk_tau_hat_" + tag, sx_, sy_, sz_, residency);
      corr_hat_tmp.emplace_back("nk_corr_hat_" + tag, sx_, sy_, sz_, residency);
    }
#ifdef ALOUETTE_HAVE_GPU
    if (is_cuda) {
      cuda_rhs_pack = std::make_unique<Field<double>>(
          "nk_pack", kSymComponents * nx_, ny_, nz_, FieldResidency::Cuda);
      cuda_delta_pack = std::make_unique<Field<double>>(
          "nk_delta", kSymComponents * nx_, ny_, nz_, FieldResidency::Cuda);
      cuda_gmres = std::make_unique<detail::DeviceFlexibleGmres>(
          std::array<int, 3>{kSymComponents * nx_, ny_, nz_},
          std::min(opts.krylov_restart, opts.krylov_max_iter), mpi_comm_);
      cuda_v_comp.reserve(kSymComponents);
      cuda_d_sigma.reserve(kSymComponents);
      for (int a = 0; a < kSymComponents; ++a) {
        const std::string tag = std::to_string(a);
        cuda_v_comp.emplace_back("nk_v_" + tag, nx_, ny_, nz_,
                                 FieldResidency::Cuda);
        cuda_d_sigma.emplace_back("nk_dsig_" + tag, nx_, ny_, nz_,
                                  FieldResidency::Cuda);
      }
      return;
    }
#endif
    host_rhs.resize(static_cast<std::size_t>(kSymComponents) * n_voxels);
    host_delta.resize(static_cast<std::size_t>(kSymComponents) * n_voxels);
    host_v_comp.reserve(kSymComponents);
    for (int a = 0; a < kSymComponents; ++a) {
      host_v_comp.emplace_back("nk_v_" + std::to_string(a), nx_, ny_, nz_);
    }
  };

  for (int it = 0; it < max_iter; ++it) {
    core::collective_guard(mpi_comm_, "MechanicsCell::solve_newton", [&] {
      law_->stress_and_tangent(eps_, sigma_, tangent);
#ifdef ALOUETTE_HAVE_GPU
      if (is_cuda) {
        for (int c = 0; c < kTangentComponents; ++c) {
          if (!FieldOps::finite(tangent[static_cast<std::size_t>(c)])) {
            throw std::runtime_error(
                "MechanicsCell::solve_newton: CUDA tangent is not finite");
          }
        }
      }
#endif
    });

    assemble_tau_dispatch(nx_, ny_, nz_, lambda0_, mu0_, residency, eps_,
                          sigma_, tau_);
    run_fft_pair();

    // Monitor reduction: r2, sigma sums, and eps sums in one Allreduce.
    std::array<double, 1 + 2 * kSymComponents> packed{};
    packed[0] = green_op_->residual_norm2_local(eps_hat_, tau_hat_);
    sum_six_fields(sigma_, residency, packed.data() + 1);
    sum_six_fields(eps_, residency, packed.data() + 1 + kSymComponents);
    MPI_Allreduce(MPI_IN_PLACE, packed.data(), 1 + 2 * kSymComponents,
                  MPI_DOUBLE, MPI_SUM, comm);

    const double r2 = packed[0];
    double mean_sig[kSymComponents];
    double mean_eps[kSymComponents];
    for (int a = 0; a < kSymComponents; ++a) {
      mean_sig[a] = packed[1 + static_cast<std::size_t>(a)] / ntot;
      mean_eps[a] =
          packed[1 + kSymComponents + static_cast<std::size_t>(a)] / ntot;
    }

    const double eta = compute_eta(r2, mean_sig, load_, mu0_, ntot);
    residual_ = eta;
    iterations_ = it + 1;
    if (it >= kFirstProjectedIteration && eta <= eta_tol) {
      compute_means();
      return true;
    }

    double k_const[36];
    const bool use_direct =
        !is_cuda && !has_stress_bc &&
        is_tangent_constant(tangent, mpi_comm_, k_const);

    if (use_direct) {
      green_op_->apply_operator(tau_hat_, corr_hat_);
      core::cell::inject_mean_mode(low, corr_hat_, load_.target.data(),
                                   kSymComponents, ntot);
      for (int a = 0; a < kSymComponents; ++a) {
        Field<std::complex<double>>& fa = tau_hat_[static_cast<std::size_t>(a)];
        const Field<std::complex<double>>& ea =
            eps_hat_[static_cast<std::size_t>(a)];
        const Field<std::complex<double>>& ga =
            corr_hat_[static_cast<std::size_t>(a)];
        Runtime::for_each_3d(sx_, sy_, sz_, [&](Index3D c) {
          fa.host(c.i, c.j, c.k) =
              ea.host(c.i, c.j, c.k) - ga.host(c.i, c.j, c.k);
        });
      }

      double d[36];
      for (int c = 0; c < kTangentComponents; ++c) {
        d[c] = k_const[c] - c0[c];
      }
      core::collective_guard(mpi_comm_, "MechanicsCell::solve_newton", [&] {
        for (int kk = 0; kk < sz_; ++kk) {
          for (int jj = 0; jj < sy_; ++jj) {
            for (int ii = 0; ii < sx_; ++ii) {
              std::complex<double> s_hat[36];
              green_op_->symbol(low[0] + ii, low[1] + jj, low[2] + kk, s_hat);
              std::complex<double> m[36];
              for (int a = 0; a < kSymComponents; ++a) {
                for (int b = 0; b < kSymComponents; ++b) {
                  std::complex<double> acc =
                      (a == b) ? std::complex<double>(1.0, 0.0)
                               : std::complex<double>(0.0, 0.0);
                  for (int c = 0; c < kSymComponents; ++c) {
                    acc -= s_hat[a * kSymComponents + c] *
                           d[c * kSymComponents + b];
                  }
                  m[a * kSymComponents + b] = acc;
                }
              }
              std::complex<double> rhs[6];
              std::complex<double> delta[6];
              for (int a = 0; a < kSymComponents; ++a) {
                rhs[a] =
                    -tau_hat_[static_cast<std::size_t>(a)].host(ii, jj, kk);
              }
              solve_dense_6x6(m, rhs, delta);
              for (int a = 0; a < kSymComponents; ++a) {
                corr_hat_[static_cast<std::size_t>(a)].host(ii, jj, kk) =
                    delta[a];
              }
            }
          }
        }
      });

      for (int a = 0; a < kSymComponents; ++a) {
        fft_->inverse(corr_hat_[a], g_eps_[a]);
      }
      for (int a = 0; a < kSymComponents; ++a) {
        Field<double>& xa = eps_[static_cast<std::size_t>(a)];
        const Field<double>& da = g_eps_[static_cast<std::size_t>(a)];
        Runtime::for_each_3d(nx_, ny_, nz_, [&](Index3D c) {
          xa.host(c.i, c.j, c.k) += da.host(c.i, c.j, c.k);
        });
      }
      for (int a = 0; a < kSymComponents; ++a) {
        fft_->forward(eps_[a], eps_hat_[a]);
      }
      continue;
    }

    // ---- Matrix-free Newton-Krylov (Host and CUDA) -------------------------
    ensure_nk_workspace();

    // Helper to compute shifts for F(x) = x - g + shift so that <F_a> encodes
    // either <x_a> - E_target[a] or (<sigma_a> - Sigma_target[a]) / (2 mu0).
    const auto compute_residual_shifts =
        [&](const double x_mean[kSymComponents],
            const double sig_mean[kSymComponents],
            const double g_mean[kSymComponents],
            std::array<double, kSymComponents>& shift) {
          for (int a = 0; a < kSymComponents; ++a) {
            if (load_.bc[static_cast<std::size_t>(a)] == ComponentBC::Strain) {
              shift[static_cast<std::size_t>(a)] =
                  -load_.target[static_cast<std::size_t>(a)] + g_mean[a];
            } else {
              shift[static_cast<std::size_t>(a)] =
                  -x_mean[a] + g_mean[a] +
                  (sig_mean[a] - load_.target[static_cast<std::size_t>(a)]) /
                      (kIsotropicShearFactor * mu0_);
            }
          }
        };

    const core::FlexibleGmresParams fgmres_params{
        opts.krylov_restart, opts.krylov_max_iter, opts.krylov_rtol, false};

#ifdef ALOUETTE_HAVE_GPU
    if (is_cuda) {
      // 1. Assemble F_cur into cuda_rhs_pack (as -F_cur) using tau_hat_ already computed.
      green_op_->apply_operator(tau_hat_, corr_hat_tmp);
      for (int a = 0; a < kSymComponents; ++a) {
        fft_->inverse(corr_hat_tmp[a], g_tmp[a]);
      }
      double g_sum[kSymComponents]{};
      sum_six_fields(g_tmp, residency, g_sum);
      MPI_Allreduce(MPI_IN_PLACE, g_sum, kSymComponents, MPI_DOUBLE, MPI_SUM,
                    comm);
      double g_mean[kSymComponents];
      for (int a = 0; a < kSymComponents; ++a) g_mean[a] = g_sum[a] / ntot;

      std::array<double, kSymComponents> shift{};
      compute_residual_shifts(mean_eps, mean_sig, g_mean, shift);
      {
        CudaDiffShiftPack op{{}, {}, {}, FieldAccess::view<DeviceExec>(*cuda_rhs_pack, false),
                             n_voxels, -1.0};
        for (int a = 0; a < kSymComponents; ++a) {
          op.lhs[a] = FieldAccess::view<DeviceExec>(eps_[a], true);
          op.rhs[a] = FieldAccess::view<DeviceExec>(g_tmp[a], true);
          op.shift[a] = shift[static_cast<std::size_t>(a)];
        }
        const DeviceExec exec;
        Kokkos::parallel_for("nk cuda rhs", Range(exec, 0, n_voxels), op);
        FieldAccess::mark_written<DeviceExec>(*cuda_rhs_pack);
      }

      double norm_F_sq_local = FieldOps::sum_squares(*cuda_rhs_pack);
      double eps_norm_sq_local = 0.0;
      for (int a = 0; a < kSymComponents; ++a) {
        eps_norm_sq_local += FieldOps::sum_squares(eps_[a]);
      }
      double norm_pair[2] = {norm_F_sq_local, eps_norm_sq_local};
      MPI_Allreduce(MPI_IN_PLACE, norm_pair, 2, MPI_DOUBLE, MPI_SUM, comm);
      const double norm_F = std::sqrt(norm_pair[0]);
      const double eps_norm = std::sqrt(norm_pair[1]);

      // 2. Jacobian action on device-packed field.
      Kokkos::Array<const double*, kTangentComponents> k_ptrs{};
      for (int c = 0; c < kTangentComponents; ++c) {
        k_ptrs[c] = FieldAccess::view<DeviceExec>(tangent[static_cast<std::size_t>(c)], true).data();
      }
      const auto apply_J = [&](const Field<double>& v_pack,
                               Field<double>& w_pack) {
        const DeviceExec exec;
        {
          CudaUnpackSix unpack{FieldAccess::view<DeviceExec>(v_pack, true), {}, n_voxels};
          for (int a = 0; a < kSymComponents; ++a) {
            unpack.dst[a] = FieldAccess::view<DeviceExec>(cuda_v_comp[a], false);
          }
          Kokkos::parallel_for("nk unpack v", Range(exec, 0, n_voxels), unpack);
          for (auto& f : cuda_v_comp) FieldAccess::mark_written<DeviceExec>(f);
        }
        {
          CudaApplyTangent tan_op{k_ptrs, {}, {}, {}, lambda0_,
                                  kIsotropicShearFactor * mu0_};
          for (int a = 0; a < kSymComponents; ++a) {
            tan_op.v[a] = FieldAccess::view<DeviceExec>(cuda_v_comp[a], true);
            tan_op.d_sigma[a] = FieldAccess::view<DeviceExec>(cuda_d_sigma[a], false);
            tan_op.d_tau[a] = FieldAccess::view<DeviceExec>(tau_tmp[a], false);
          }
          Kokkos::parallel_for("nk apply K", Range(exec, 0, n_voxels), tan_op);
          for (auto& f : cuda_d_sigma) FieldAccess::mark_written<DeviceExec>(f);
          for (auto& f : tau_tmp) FieldAccess::mark_written<DeviceExec>(f);
        }

        double vd_sums[2 * kSymComponents]{};
        sum_six_fields(cuda_v_comp, residency, vd_sums);
        sum_six_fields(cuda_d_sigma, residency, vd_sums + kSymComponents);
        MPI_Allreduce(MPI_IN_PLACE, vd_sums, 2 * kSymComponents, MPI_DOUBLE,
                      MPI_SUM, comm);

        for (int a = 0; a < kSymComponents; ++a) {
          fft_->forward(tau_tmp[a], tau_hat_tmp[a]);
        }
        green_op_->apply_operator(tau_hat_tmp, corr_hat_tmp);
        for (int a = 0; a < kSymComponents; ++a) {
          fft_->inverse(corr_hat_tmp[a], g_tmp[a]);
        }

        double jg_sum[kSymComponents]{};
        sum_six_fields(g_tmp, residency, jg_sum);
        MPI_Allreduce(MPI_IN_PLACE, jg_sum, kSymComponents, MPI_DOUBLE, MPI_SUM,
                      comm);

        Kokkos::Array<double, kSymComponents> j_shift{};
        for (int a = 0; a < kSymComponents; ++a) {
          const double v_mean = vd_sums[a] / ntot;
          const double dsig_mean = vd_sums[kSymComponents + a] / ntot;
          const double g_m = jg_sum[a] / ntot;
          const double target_m =
              (load_.bc[static_cast<std::size_t>(a)] == ComponentBC::Strain)
                  ? v_mean
                  : dsig_mean / (kIsotropicShearFactor * mu0_);
          j_shift[a] = target_m - (v_mean - g_m);
        }
        CudaDiffShiftPack pack_op{{}, {}, j_shift,
                                  FieldAccess::view<DeviceExec>(w_pack, false), n_voxels, 1.0};
        for (int a = 0; a < kSymComponents; ++a) {
          pack_op.lhs[a] = FieldAccess::view<DeviceExec>(cuda_v_comp[a], true);
          pack_op.rhs[a] = FieldAccess::view<DeviceExec>(g_tmp[a], true);
        }
        Kokkos::parallel_for("nk pack w", Range(exec, 0, n_voxels), pack_op);
        FieldAccess::mark_written<DeviceExec>(w_pack);
      };
      const auto precond = [](const Field<double>& in, Field<double>& out) {
        out.copy_from(in);
      };

      cuda_gmres->solve(apply_J, precond, *cuda_rhs_pack, *cuda_delta_pack,
                        fgmres_params);

      // Unpack delta into cuda_v_comp.
      {
        const DeviceExec exec;
        CudaUnpackSix unpack{FieldAccess::view<DeviceExec>(*cuda_delta_pack, true), {},
                             n_voxels};
        for (int a = 0; a < kSymComponents; ++a) {
          unpack.dst[a] = FieldAccess::view<DeviceExec>(cuda_v_comp[a], false);
        }
        Kokkos::parallel_for("nk unpack delta", Range(exec, 0, n_voxels),
                             unpack);
        for (auto& f : cuda_v_comp) FieldAccess::mark_written<DeviceExec>(f);
      }

      // 3. Armijo backtracking line search (or full step).
      if (!opts.use_line_search) {
        for (int a = 0; a < kSymComponents; ++a) {
          FieldOps::axpy(eps_[a], 1.0, cuda_v_comp[a]);
        }
      } else {
        double alpha = 1.0;
        bool accepted = false;
        for (int bt = 0; bt <= opts.max_backtracks; ++bt) {
          for (int a = 0; a < kSymComponents; ++a) {
            trial[a].copy_from(eps_[a]);
            FieldOps::axpy(trial[a], alpha, cuda_v_comp[a]);
          }
          core::collective_guard(mpi_comm_, "MechanicsCell::solve_newton",
                                 [&] { law_->stress(trial, sigma_tmp); });
          assemble_tau_dispatch(nx_, ny_, nz_, lambda0_, mu0_, residency, trial,
                                sigma_tmp, tau_tmp);
          for (int a = 0; a < kSymComponents; ++a) {
            fft_->forward(tau_tmp[a], tau_hat_tmp[a]);
          }
          green_op_->apply_operator(tau_hat_tmp, corr_hat_tmp);
          for (int a = 0; a < kSymComponents; ++a) {
            fft_->inverse(corr_hat_tmp[a], g_tmp[a]);
          }
          double tr_sums[3 * kSymComponents]{};
          sum_six_fields(trial, residency, tr_sums);
          sum_six_fields(sigma_tmp, residency, tr_sums + kSymComponents);
          sum_six_fields(g_tmp, residency, tr_sums + 2 * kSymComponents);
          MPI_Allreduce(MPI_IN_PLACE, tr_sums, 3 * kSymComponents, MPI_DOUBLE,
                        MPI_SUM, comm);

          double x_m[kSymComponents], s_m[kSymComponents], gm[kSymComponents];
          for (int a = 0; a < kSymComponents; ++a) {
            x_m[a] = tr_sums[a] / ntot;
            s_m[a] = tr_sums[kSymComponents + a] / ntot;
            gm[a] = tr_sums[2 * kSymComponents + a] / ntot;
          }
          std::array<double, kSymComponents> tr_shift{};
          compute_residual_shifts(x_m, s_m, gm, tr_shift);
          {
            CudaDiffShiftPack res_op{{}, {}, {},
                                     FieldAccess::view<DeviceExec>(*cuda_rhs_pack, false),
                                     n_voxels, 1.0};
            for (int a = 0; a < kSymComponents; ++a) {
              res_op.lhs[a] = FieldAccess::view<DeviceExec>(trial[a], true);
              res_op.rhs[a] = FieldAccess::view<DeviceExec>(g_tmp[a], true);
              res_op.shift[a] = tr_shift[static_cast<std::size_t>(a)];
            }
            const DeviceExec exec;
            Kokkos::parallel_for("nk trial residual", Range(exec, 0, n_voxels),
                                 res_op);
            FieldAccess::mark_written<DeviceExec>(*cuda_rhs_pack);
          }
          const double local_r2 = FieldOps::sum_squares(*cuda_rhs_pack);
          double global_r2 = 0.0;
          MPI_Allreduce(&local_r2, &global_r2, 1, MPI_DOUBLE, MPI_SUM, comm);
          const double norm_trial = std::sqrt(global_r2);
          if (norm_trial <= (1.0 - opts.armijo_c1 * alpha) * norm_F) {
            for (int a = 0; a < kSymComponents; ++a) {
              eps_[a].copy_from(trial[a]);
            }
            accepted = true;
            break;
          }
          alpha *= 0.5;
        }
        if (!accepted) {
          if (norm_F <= 1e-13 * std::max(1.0, eps_norm)) {
            for (int a = 0; a < kSymComponents; ++a) {
              FieldOps::axpy(eps_[a], 1.0, cuda_v_comp[a]);
            }
          } else {
            throw std::runtime_error(
                "MechanicsCell::solve_newton: Armijo line search exhausted");
          }
        }
      }

      for (int a = 0; a < kSymComponents; ++a) {
        fft_->forward(eps_[a], eps_hat_[a]);
      }
      continue;
    }
#endif

    // ---- Host Matrix-Free Newton-Krylov -----------------------------------
    green_op_->apply_operator(tau_hat_, corr_hat_tmp);
    for (int a = 0; a < kSymComponents; ++a) {
      fft_->inverse(corr_hat_tmp[a], g_tmp[a]);
    }
    double g_sum[kSymComponents]{};
    sum_six_fields(g_tmp, residency, g_sum);
    MPI_Allreduce(MPI_IN_PLACE, g_sum, kSymComponents, MPI_DOUBLE, MPI_SUM,
                  comm);
    double g_mean[kSymComponents];
    for (int a = 0; a < kSymComponents; ++a) g_mean[a] = g_sum[a] / ntot;

    std::array<double, kSymComponents> shift{};
    compute_residual_shifts(mean_eps, mean_sig, g_mean, shift);

    double local_F_sq = 0.0;
    double local_eps_sq = 0.0;
    for (int a = 0; a < kSymComponents; ++a) {
      const double* ep = eps_[static_cast<std::size_t>(a)].data();
      const double* gp = g_tmp[static_cast<std::size_t>(a)].data();
      const double sa = shift[static_cast<std::size_t>(a)];
      const std::size_t off_a = static_cast<std::size_t>(a) * n_voxels;
      for (std::size_t i = 0; i < n_voxels; ++i) {
        const double fval = ep[i] - gp[i] + sa;
        host_rhs[off_a + i] = -fval;
        local_F_sq += fval * fval;
        local_eps_sq += ep[i] * ep[i];
      }
    }
    double norm_pair[2] = {local_F_sq, local_eps_sq};
    MPI_Allreduce(MPI_IN_PLACE, norm_pair, 2, MPI_DOUBLE, MPI_SUM, comm);
    const double norm_F = std::sqrt(norm_pair[0]);
    const double eps_norm = std::sqrt(norm_pair[1]);

    const auto apply_J_host = [&](const core::KrylovVector& v_vec,
                                  core::KrylovVector& w_vec) {
      w_vec.resize(v_vec.size());
      double vd_sums[2 * kSymComponents]{};
      for (int a = 0; a < kSymComponents; ++a) {
        double* vp = host_v_comp[static_cast<std::size_t>(a)].data();
        const std::size_t off_a = static_cast<std::size_t>(a) * n_voxels;
        double vs = 0.0;
        for (std::size_t i = 0; i < n_voxels; ++i) {
          vp[i] = v_vec[off_a + i];
          vs += vp[i];
        }
        vd_sums[a] = vs;
      }
      for (std::size_t i = 0; i < n_voxels; ++i) {
        double v_loc[kSymComponents];
        for (int a = 0; a < kSymComponents; ++a) {
          v_loc[a] = host_v_comp[static_cast<std::size_t>(a)].data()[i];
        }
        const double tr_v = v_loc[0] + v_loc[1] + v_loc[2];
        for (int a = 0; a < kSymComponents; ++a) {
          double ds = 0.0;
          for (int b = 0; b < kSymComponents; ++b) {
            ds += tangent[static_cast<std::size_t>(a * kSymComponents + b)]
                      .data()[i] *
                  v_loc[b];
          }
          vd_sums[kSymComponents + a] += ds;
          const double c0v =
              lambda0_ * (a < kNormalComponents ? tr_v : 0.0) +
              kIsotropicShearFactor * mu0_ * v_loc[a];
          tau_tmp[static_cast<std::size_t>(a)].data()[i] = ds - c0v;
        }
      }
      MPI_Allreduce(MPI_IN_PLACE, vd_sums, 2 * kSymComponents, MPI_DOUBLE,
                    MPI_SUM, comm);

      for (int a = 0; a < kSymComponents; ++a) {
        fft_->forward(tau_tmp[a], tau_hat_tmp[a]);
      }
      green_op_->apply_operator(tau_hat_tmp, corr_hat_tmp);
      for (int a = 0; a < kSymComponents; ++a) {
        fft_->inverse(corr_hat_tmp[a], g_tmp[a]);
      }

      double jg_sum[kSymComponents]{};
      sum_six_fields(g_tmp, residency, jg_sum);
      MPI_Allreduce(MPI_IN_PLACE, jg_sum, kSymComponents, MPI_DOUBLE, MPI_SUM,
                    comm);

      for (int a = 0; a < kSymComponents; ++a) {
        const double v_mean = vd_sums[a] / ntot;
        const double dsig_mean = vd_sums[kSymComponents + a] / ntot;
        const double g_m = jg_sum[a] / ntot;
        const double target_m =
            (load_.bc[static_cast<std::size_t>(a)] == ComponentBC::Strain)
                ? v_mean
                : dsig_mean / (kIsotropicShearFactor * mu0_);
        const double j_shift = target_m - (v_mean - g_m);
        const double* vp = host_v_comp[static_cast<std::size_t>(a)].data();
        const double* gp = g_tmp[static_cast<std::size_t>(a)].data();
        const std::size_t off_a = static_cast<std::size_t>(a) * n_voxels;
        for (std::size_t i = 0; i < n_voxels; ++i) {
          w_vec[off_a + i] = vp[i] - gp[i] + j_shift;
        }
      }
    };
    const auto precond_host = [](const core::KrylovVector& in,
                                 core::KrylovVector& out) { out = in; };

    core::flexible_gmres(apply_J_host, precond_host, host_rhs, host_delta,
                         mpi_comm_, fgmres_params, nullptr, &host_gmres_ws);

    if (!opts.use_line_search) {
      for (int a = 0; a < kSymComponents; ++a) {
        double* xp = eps_[static_cast<std::size_t>(a)].data();
        const std::size_t off_a = static_cast<std::size_t>(a) * n_voxels;
        for (std::size_t i = 0; i < n_voxels; ++i) {
          xp[i] += host_delta[off_a + i];
        }
      }
    } else {
      double alpha = 1.0;
      bool accepted = false;
      for (int bt = 0; bt <= opts.max_backtracks; ++bt) {
        for (int a = 0; a < kSymComponents; ++a) {
          const double* xp = eps_[static_cast<std::size_t>(a)].data();
          double* tp = trial[static_cast<std::size_t>(a)].data();
          const std::size_t off_a = static_cast<std::size_t>(a) * n_voxels;
          for (std::size_t i = 0; i < n_voxels; ++i) {
            tp[i] = xp[i] + alpha * host_delta[off_a + i];
          }
        }
        core::collective_guard(mpi_comm_, "MechanicsCell::solve_newton",
                               [&] { law_->stress(trial, sigma_tmp); });
        assemble_tau_from_sigma(nx_, ny_, nz_, lambda0_, mu0_, trial, sigma_tmp,
                                tau_tmp);
        for (int a = 0; a < kSymComponents; ++a) {
          fft_->forward(tau_tmp[a], tau_hat_tmp[a]);
        }
        green_op_->apply_operator(tau_hat_tmp, corr_hat_tmp);
        for (int a = 0; a < kSymComponents; ++a) {
          fft_->inverse(corr_hat_tmp[a], g_tmp[a]);
        }
        double tr_sums[3 * kSymComponents]{};
        sum_six_fields(trial, residency, tr_sums);
        sum_six_fields(sigma_tmp, residency, tr_sums + kSymComponents);
        sum_six_fields(g_tmp, residency, tr_sums + 2 * kSymComponents);
        MPI_Allreduce(MPI_IN_PLACE, tr_sums, 3 * kSymComponents, MPI_DOUBLE,
                      MPI_SUM, comm);

        double x_m[kSymComponents], s_m[kSymComponents], gm[kSymComponents];
        for (int a = 0; a < kSymComponents; ++a) {
          x_m[a] = tr_sums[a] / ntot;
          s_m[a] = tr_sums[kSymComponents + a] / ntot;
          gm[a] = tr_sums[2 * kSymComponents + a] / ntot;
        }
        std::array<double, kSymComponents> tr_shift{};
        compute_residual_shifts(x_m, s_m, gm, tr_shift);
        double local_tr_r2 = 0.0;
        for (int a = 0; a < kSymComponents; ++a) {
          const double* tp = trial[static_cast<std::size_t>(a)].data();
          const double* gp = g_tmp[static_cast<std::size_t>(a)].data();
          const double sa = tr_shift[static_cast<std::size_t>(a)];
          for (std::size_t i = 0; i < n_voxels; ++i) {
            const double fv = tp[i] - gp[i] + sa;
            local_tr_r2 += fv * fv;
          }
        }
        double global_tr_r2 = 0.0;
        MPI_Allreduce(&local_tr_r2, &global_tr_r2, 1, MPI_DOUBLE, MPI_SUM,
                      comm);
        const double norm_trial = std::sqrt(global_tr_r2);
        if (norm_trial <= (1.0 - opts.armijo_c1 * alpha) * norm_F) {
          for (int a = 0; a < kSymComponents; ++a) {
            eps_[static_cast<std::size_t>(a)].copy_from(
                trial[static_cast<std::size_t>(a)]);
          }
          accepted = true;
          break;
        }
        alpha *= 0.5;
      }
      if (!accepted) {
        if (norm_F <= 1e-13 * std::max(1.0, eps_norm)) {
          for (int a = 0; a < kSymComponents; ++a) {
            double* xp = eps_[static_cast<std::size_t>(a)].data();
            const std::size_t off_a = static_cast<std::size_t>(a) * n_voxels;
            for (std::size_t i = 0; i < n_voxels; ++i) {
              xp[i] += host_delta[off_a + i];
            }
          }
        } else {
          throw std::runtime_error(
              "MechanicsCell::solve_newton: Armijo line search exhausted");
        }
      }
    }

    for (int a = 0; a < kSymComponents; ++a) {
      fft_->forward(eps_[a], eps_hat_[a]);
    }
  }

  core::collective_guard(mpi_comm_, "MechanicsCell::solve_newton",
                         [&] { law_->stress(eps_, sigma_); });
  compute_means();
  return false;
}

/**
 * \brief Run the fixed-point iteration to the monitor tolerance.
 *
 * Parameter documentation lives on the declaration in MechanicsCell.h; the
 * declaration also documents the \return value.
 *
 * \throws std::runtime_error If no applied load was set.
 */
bool MechanicsCell::solve(int max_iter, double eta_tol) {
  if (!has_load_) {
    throw std::runtime_error(
        "MechanicsCell::solve: no applied load -- call "
        "set_applied_strain(), set_applied_stress(), or set_macro_load() first");
  }
  MPI_Comm comm = core::to_mpi_comm(mpi_comm_);
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);
  const FieldResidency residency = fft_->residency();
  const bool has_stress_bc = has_stress_components(load_);
  std::vector<int> stress_indices;
  if (has_stress_bc) {
    for (int a = 0; a < kSymComponents; ++a) {
      if (load_.bc[static_cast<std::size_t>(a)] == ComponentBC::Stress) {
        stress_indices.push_back(a);
      }
    }
  }
  double c0[36];
  if (has_stress_bc) {
    build_reference_stiffness(lambda0_, mu0_, c0);
  }

#ifdef ALOUETTE_HAVE_GPU
  if (residency == FieldResidency::Cuda) {
    core::collective_guard(mpi_comm_, "MechanicsCell::solve", [&] {
      for (int a = 0; a < kSymComponents; ++a) FieldAccess::check<DeviceExec>(eps_[a]);
    });
  }
#endif
  iterations_ = 0;
  for (int a = 0; a < kSymComponents; ++a) {
    fft_->forward(eps_[a], eps_hat_[a]);
  }

  for (int it = 0; it < max_iter; ++it) {
    assemble_polarisation();
    run_fft_pair();

    std::array<double, 1 + 2 * kSymComponents> packed{};
    packed[0] = green_op_->residual_norm2_local(eps_hat_, tau_hat_);
    sum_six_fields(sigma_, residency, packed.data() + 1);
    const int n_reduce =
        has_stress_bc ? (1 + 2 * kSymComponents) : (1 + kSymComponents);
    if (has_stress_bc) {
      sum_six_fields(eps_, residency, packed.data() + 1 + kSymComponents);
    }
    MPI_Allreduce(MPI_IN_PLACE, packed.data(), n_reduce, MPI_DOUBLE, MPI_SUM,
                  comm);
    const double r2 = packed[0];

    double mean_sig[kSymComponents];
    for (int a = 0; a < kSymComponents; ++a) {
      mean_sig[a] = packed[1 + static_cast<std::size_t>(a)] / ntot;
    }

    const double eta = compute_eta(r2, mean_sig, load_, mu0_, ntot);
    residual_ = eta;
    iterations_ = it + 1;
    if (it >= kFirstProjectedIteration && eta <= eta_tol) {
      compute_means();
      return true;
    }

    if (has_stress_bc) {
      double mean_eps[kSymComponents];
      for (int a = 0; a < kSymComponents; ++a) {
        mean_eps[a] =
            packed[1 + kSymComponents + static_cast<std::size_t>(a)] / ntot;
      }
      double rhs_s[kSymComponents]{};
      double de_s[kSymComponents]{};
      for (std::size_t p = 0; p < stress_indices.size(); ++p) {
        const int s = stress_indices[p];
        rhs_s[p] = load_.target[static_cast<std::size_t>(s)] - mean_sig[s];
      }
      solve_spd_submatrix(c0, stress_indices, rhs_s, de_s);
      for (int a = 0; a < kSymComponents; ++a) {
        if (load_.bc[static_cast<std::size_t>(a)] == ComponentBC::Strain) {
          E_cur_[static_cast<std::size_t>(a)] =
              load_.target[static_cast<std::size_t>(a)];
        }
      }
      for (std::size_t p = 0; p < stress_indices.size(); ++p) {
        const int s = stress_indices[p];
        E_cur_[static_cast<std::size_t>(s)] = mean_eps[s] + de_s[p];
      }
    }

    apply_operator_with_E_mode();

    if (anderson_) {
      for (int a = 0; a < kSymComponents; ++a) {
        fft_->inverse(eps_hat_[a], g_eps_[a]);
      }
      for (int a = 0; a < kSymComponents; ++a) {
        const Field<double>& g = g_eps_[static_cast<std::size_t>(a)];
        const Field<double>& x = eps_[static_cast<std::size_t>(a)];
        Field<double>& f = fp_residual_[static_cast<std::size_t>(a)];
#ifdef ALOUETTE_HAVE_GPU
        if (residency == FieldResidency::Cuda) {
          f.copy_from(g);
          FieldOps::axpy(f, -1.0, x);
          continue;
        }
#endif
        Runtime::for_each_3d(nx_, ny_, nz_, [&](Index3D c) {
          f.host(c.i, c.j, c.k) =
              g.host(c.i, c.j, c.k) - x.host(c.i, c.j, c.k);
        });
      }
      std::vector<Field<double>*> xs;
      std::vector<Field<double>*> gs;
      std::vector<Field<double>*> fs;
      xs.reserve(static_cast<std::size_t>(kSymComponents));
      gs.reserve(static_cast<std::size_t>(kSymComponents));
      fs.reserve(static_cast<std::size_t>(kSymComponents));
      for (int a = 0; a < kSymComponents; ++a) {
        xs.push_back(&eps_[static_cast<std::size_t>(a)]);
        gs.push_back(&g_eps_[static_cast<std::size_t>(a)]);
        fs.push_back(&fp_residual_[static_cast<std::size_t>(a)]);
      }
      anderson_->step(xs, gs, fs);
      for (int a = 0; a < kSymComponents; ++a) {
        fft_->forward(eps_[a], eps_hat_[a]);
      }
    } else {
      for (int a = 0; a < kSymComponents; ++a) {
        fft_->inverse(eps_hat_[a], eps_[a]);
      }
    }
  }

  core::collective_guard(mpi_comm_, "MechanicsCell::solve",
                         [&] { law_->stress(eps_, sigma_); });
  compute_means();
  return false;
}

const Field<double>& MechanicsCell::strain(int component) const {
  if (component < 0 || component >= kSymComponents) {
    throw std::invalid_argument(
        "MechanicsCell::strain: component out of range for a " +
        std::to_string(kSymComponents) +
        "-component strain vector (TFEL order)");
  }
  return eps_[static_cast<std::size_t>(component)];
}

/**
 * \brief The iterate along one component, writable (initial conditions).
 *
 * Parameter documentation lives on the declaration in MechanicsCell.h.
 */
Field<double>& MechanicsCell::strain(int component) {
  if (component < 0 || component >= kSymComponents) {
    throw std::invalid_argument(
        "MechanicsCell::strain: component out of range for a " +
        std::to_string(kSymComponents) +
        "-component strain vector (TFEL order)");
  }
  return eps_[static_cast<std::size_t>(component)];
}

const Field<double>& MechanicsCell::stress(int component) const {
  if (component < 0 || component >= kSymComponents) {
    throw std::invalid_argument(
        "MechanicsCell::stress: component out of range for a " +
        std::to_string(kSymComponents) +
        "-component stress vector (TFEL order)");
  }
  return sigma_[static_cast<std::size_t>(component)];
}

/**
 * \brief Evaluate the law and assemble the real-space polarisation
 *        `tau_a = sigma_a - (lambda0 tr(eps) dnorm_a + 2 mu0 eps_a)`.
 *
 * The constitutive evaluation goes through the seam (`LocalLaw::stress`), so
 * this helper is law-agnostic: the built-in isotropic law and any MGIS or
 * test-local implementation plug in here. The `C0 : eps` tail itself is
 * assemble_tau_from_sigma() -- the SAME function the Newton driver calls, so
 * the fixed-point and Newton paths cannot drift in the C0 bookkeeping. It is
 * pointwise and uses the TFEL true-shear convention: the trace term carries
 * `dnorm == 1` for the three normal components only, and the shear
 * components keep the `2 mu0 eps_a` factor with no trace contribution. The
 * trace is computed inside the kernel from the three normal strain fields:
 * the frozen header carries no spare trace buffer, and one pass per
 * component is M4's shape.
 */
void MechanicsCell::assemble_polarisation() {
  // A law refuses per-voxel data (a non-finite strain is a rank-local bad
  // datum), so the call is coordinated BEFORE the next collective: the
  // forward FFT in run_fft_pair would otherwise strand this rank's peers
  // (the 2026-11-09 audit, A03).
  core::collective_guard(mpi_comm_, "MechanicsCell::assemble_polarisation",
                         [&] { law_->stress(eps_, sigma_); });
#ifdef ALOUETTE_HAVE_GPU
  if (fft_->residency() == FieldResidency::Cuda) {
    ElasticPolarization op{{}, {}, {}, lambda0_, kIsotropicShearFactor * mu0_};
    for (int a = 0; a < kSymComponents; ++a) {
      op.strain[a] = FieldAccess::view<DeviceExec>(eps_[a], true);
      op.stress[a] = FieldAccess::view<DeviceExec>(sigma_[a], true);
      op.dst[a] = FieldAccess::view<DeviceExec>(tau_[a], false);
    }
    const DeviceExec exec;
    Kokkos::parallel_for("elastic polarization", Range(exec, 0, tau_[0].size()), op);
    for (auto& field : tau_) FieldAccess::mark_written<DeviceExec>(field);
    return;
  }
#endif
  assemble_tau_from_sigma(nx_, ny_, nz_, lambda0_, mu0_, eps_, sigma_, tau_);
}

/**
 * \brief Apply the Green operator, copy its output into the iterate's
 *        spectral buffer, and pin the k = 0 mode to the applied load.
 *
 * `apply_operator` zeroes `k = 0` itself (the symbols divide by |k|^2), so
 * the injection comes AFTER it: that ordering is what makes `<eps> = E`
 * exact (the `m5.mean_strain` check). `inject_mean_mode` lets the unique rank
 * owning global mode (0,0,0) write `Ntot * E` into every component.
 */
void MechanicsCell::apply_operator_with_E_mode() {
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);
  const auto origin = fft_->spectral_origin();
#ifdef ALOUETTE_HAVE_GPU
  if (fft_->residency() == FieldResidency::Cuda) {
    green_op_->apply_operator(tau_hat_, eps_hat_);
    if (origin == std::array{0, 0, 0})
      for (int a = 0; a < kSymComponents; ++a) FieldOps::set_dc(eps_hat_[a], ntot * E_cur_[a]);
    return;
  }
#endif
  green_op_->apply_operator(tau_hat_, corr_hat_);
  // Both buffers are SPECTRAL: the copy runs over the outbox extents
  // (docs/DESIGN_R2C.md A2), not the real slab.
  for (int a = 0; a < kSymComponents; ++a) {
    const Field<std::complex<double>>& src = corr_hat_[static_cast<std::size_t>(a)];
    Field<std::complex<double>>& dst = eps_hat_[static_cast<std::size_t>(a)];
    Runtime::for_each_3d(sx_, sy_, sz_, [&](Index3D c) {
      dst.host(c.i, c.j, c.k) = src.host(c.i, c.j, c.k);
    });
  }
  core::cell::inject_mean_mode(origin, eps_hat_, E_cur_.data(), kSymComponents, ntot);
}

/**
 * \brief The forward half of the per-iteration FFT pair: `tau_hat =
 *        FFT(tau)` for all six components.
 *
 * The inverse half is driven by solve(), which chooses its destination (the
 * iterate directly, or the Anderson candidate `g`) and re-establishes the
 * eps/eps_hat invariant afterwards. The real `tau_` fields go straight into
 * `forward` (docs/DESIGN_R2C.md D3).
 */
void MechanicsCell::run_fft_pair() {
  for (int a = 0; a < kSymComponents; ++a) {
    fft_->forward(tau_[a], tau_hat_[a]);
  }
}

/**
 * \brief Recompute the six mean stresses and strains from the final iterate.
 *
 * Both are GLOBAL reductions (house rule 8). `mean_stress(a)` is the
 * effective-stiffness column entry `C*_{a,(kl)}` of the applied unit load,
 * and `mean_strain(a)` must equal `E_[a]` to roundoff at the fixed point
 * (the `m5.mean_strain` check reads it).
 */
void MechanicsCell::compute_means() {
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);
  std::array<double, 2 * kSymComponents> packed{};
#ifdef ALOUETTE_HAVE_GPU
  if (fft_->residency() == FieldResidency::Cuda) {
    if (sigma_[0].size() > 0) {
      CudaFieldSums<2 * kSymComponents> sum_op{};
      for (int a = 0; a < kSymComponents; ++a) {
        FieldAccess::check<DeviceExec>(sigma_[a]);
        FieldAccess::check<DeviceExec>(eps_[a]);
        sum_op.fields[a] = FieldAccess::view<DeviceExec>(sigma_[a], true);
        sum_op.fields[kSymComponents + a] = FieldAccess::view<DeviceExec>(eps_[a], true);
      }
      Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> output(
          packed.data(), 2 * kSymComponents);
      Kokkos::parallel_reduce("mechanics final means",
                              Range(0, sigma_[0].size()), sum_op, output);
    }
  } else
#endif
  {
    for (int a = 0; a < kSymComponents; ++a) {
      packed[static_cast<std::size_t>(a)] =
          local_field_sum(sigma_[static_cast<std::size_t>(a)]);
      packed[static_cast<std::size_t>(kSymComponents + a)] =
          local_field_sum(eps_[static_cast<std::size_t>(a)]);
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, packed.data(), 2 * kSymComponents, MPI_DOUBLE,
                MPI_SUM, core::to_mpi_comm(mpi_comm_));
  for (int a = 0; a < kSymComponents; ++a) {
    mean_stress_[static_cast<std::size_t>(a)] =
        packed[static_cast<std::size_t>(a)] / ntot;
    mean_strain_[static_cast<std::size_t>(a)] =
        packed[static_cast<std::size_t>(kSymComponents + a)] / ntot;
    E_cur_[static_cast<std::size_t>(a)] =
        mean_strain_[static_cast<std::size_t>(a)];
  }
}

}  // namespace mechanics
}  // namespace homogenization
}  // namespace alouette
