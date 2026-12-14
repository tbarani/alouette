// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file GreenOperator.cxx
 * \brief The Green-operator symbol assembler: the implementation.
 * \author Tommaso Barani
 */
#include "alouette/homogenization/thermal/GreenOperator.h"
#include "../../core/ExecSpace.h"
#include "../../core/FieldAccess.h"

#include <array>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>

namespace alouette {
namespace homogenization {
namespace thermal {

namespace {

// pi as a named constant: M_PI is not defined under strict -std=c++20
// (CMAKE_CXX_EXTENSIONS is OFF in this project), and a bare literal is
// a magic number (house rule 6).
constexpr double kPi = 3.141592653589793238462643383279502884;

// The Hermitian pair weight of a STORED half-spectrum mode that is not
// self-conjugate: the partner U(-k) = conj(U(k)) is not stored, so a
// full-spectrum sum counts every such mode twice (docs/DESIGN_R2C.md
// sections 2 and 6, and the A4 amendment). The self-conjugate modes
// (gx = 0, and gx = Nx/2 for even Nx) are stored once and weigh 1.
constexpr double kHermitianPairWeight = 2.0;
constexpr double kSelfConjugateWeight = 1.0;

#ifdef ALOUETTE_HAVE_GPU
using detail::DeviceExec;
using detail::FieldAccess;
using Range = detail::RangePolicy<DeviceExec>;
using Spectrum = detail::ConstComplexView<DeviceExec>;
#endif

// sin(pi * n_signed / N) for a signed mode index n (|n| <= N/2).
double sin_pi_n_over_N(int n_signed, int N) {
  return std::sin(kPi * static_cast<double>(n_signed) /
                  static_cast<double>(N));
}

// Signed FFT frequency of an index n (n = 0..N-1).
int signed_mode(int n, int N) {
  return (n < (N + 1) / 2) ? n : n - N;
}

// Willot forward-difference symbol at a single mode (physical units):
//   k_i = (2i/h) * sin(pi n / N) * exp(+i pi n / N)
// Closed form: real = -2 sin^2(pi n/N) / h,  imag = +sin(2 pi n / N) / h.
std::complex<double> willot_k(int n_signed, int N, double h) {
  const double s = sin_pi_n_over_N(n_signed, N);
  return {-2.0 * s * s / h, std::sin(2.0 * kPi * n_signed / N) / h};
}

// Willot backward-difference symbol k_i* = conj(k_i) (physical units):
//   real = -2 sin^2 / h,  imag = -sin(2 pi n / N) / h.
std::complex<double> willot_kstar(int n_signed, int N, double h) {
  const double s = sin_pi_n_over_N(n_signed, N);
  return {-2.0 * s * s / h, -std::sin(2.0 * kPi * n_signed / N) / h};
}

// Physical backward-difference symbol (see willot_kstar). The residual R_a
// below is the PHYSICAL divergence's per-axis symbol: the pixel-unit form
// (h_a * kb_a) is a divergence only when every h is equal, which is why the
// monitor previously stalled on anisotropic grids AT the exact fixed point
// (the m4.anisotropic_monitor check's disk fixture floors at eta = 9.4e-2 /
// 4.8e-2 under the old form; the physical form is roundoff there and
// converges in a few hundred iterations). At h = 1 the two forms are
// bit-identical (x/1.0 == x), so every isotropic pin -- all the m4 checks
// -- is unchanged by this.

}  // namespace

GreenOperator::GreenOperator(int nx, int ny, int nz, const SpectralGrid& grid,
                             int d, GreenOperatorKind kind, double lambda0,
                             int half_axis, FieldResidency residency)
    : kind_(kind),
      lambda0_(lambda0),
      d_(d),
      half_axis_(half_axis),
      off_x_(grid.ox0),
      nx_global_(grid.Nx) {
  if (nx <= 0 || ny <= 0 || nz <= 0) {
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
  if (!(lambda0_ > 0.0) || !std::isfinite(lambda0_)) {
    throw std::invalid_argument(
        "GreenOperator: lambda0 must be positive and finite");
  }
  if (grid.Nx <= 0 || grid.Ny <= 0 || grid.Nz <= 0) {
    throw std::invalid_argument(
        "GreenOperator: grid global extents must be positive");
  }
  const int dims[3] = {grid.Nx, grid.Ny, grid.Nz};
  const double h[3] = {grid.dx, grid.dy, grid.dz};
  const int off[3] = {grid.ox0, grid.oy0, grid.oz0};

  // Allocate the symbol fields. Sizes match the local spectral buffer.
  for (int i = 0; i < d_; ++i) {
    std::vector<Field<std::complex<double>>> row;
    row.reserve(static_cast<std::size_t>(d_));
    for (int j = 0; j < d_; ++j) {
      const std::string name = "G_" + std::to_string(i) + std::to_string(j);
      row.emplace_back(name, nx, ny, nz);
    }
    sym_op_.push_back(std::move(row));
  }
  for (int a = 0; a < d_; ++a) {
    sym_res_.emplace_back("R_" + std::to_string(a), nx, ny, nz);
  }

  // Fill, one local mode at a time. The signed mode index uses the
  // GLOBAL index (off + local) so the M2 offset rule is honoured.
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const int n[3] = {
            signed_mode(off[0] + i, dims[0]),
            signed_mode(off[1] + j, dims[1]),
            signed_mode(off[2] + k, dims[2]),
        };
        const bool at_zero = (n[0] == 0 && n[1] == 0 && n[2] == 0);

        // ksq = sum_m 4 sin^2(pi n_m / N_m) / h_m^2. The d=2 case has the
        // z-component zero by construction (sin(0)=0) so the sum is right.
        double ksq = 0.0;
        for (int a = 0; a < d_; ++a) {
          const double s = sin_pi_n_over_N(n[a], dims[a]);
          ksq += 4.0 * s * s / (h[a] * h[a]);
        }

        if (kind_ == GreenOperatorKind::WillotFD) {
          std::complex<double> kf[3];
          std::complex<double> kb[3];
          for (int a = 0; a < d_; ++a) {
            kf[a] = willot_k(n[a], dims[a], h[a]);
            kb[a] = willot_kstar(n[a], dims[a], h[a]);
          }
          for (int ii = 0; ii < d_; ++ii) {
            for (int jj = 0; jj < d_; ++jj) {
              if (at_zero) {
                sym_op_[ii][jj].host(i, j, k) = {0.0, 0.0};
              } else {
                sym_op_[ii][jj].host(i, j, k) =
                    kf[ii] * kb[jj] / (lambda0_ * ksq);
              }
            }
          }
        } else {
          // Classical: q_i q_j / (lambda0 |q|^2) using grid.kx/ky/kz in 1/L.
          const double qx = grid.kx[static_cast<std::size_t>(off[0] + i)];
          const double qy = grid.ky[static_cast<std::size_t>(off[1] + j)];
          const double qz = (d_ == 3)
              ? grid.kz[static_cast<std::size_t>(off[2] + k)]
              : 0.0;
          const double q[3] = {qx, qy, qz};
          const double qsq = qx * qx + qy * qy + qz * qz;
          for (int ii = 0; ii < d_; ++ii) {
            for (int jj = 0; jj < d_; ++jj) {
              if (at_zero) {
                sym_op_[ii][jj].host(i, j, k) = {0.0, 0.0};
              } else {
                sym_op_[ii][jj].host(i, j, k) =
                    std::complex<double>(q[ii] * q[jj] / (lambda0_ * qsq),
                                         0.0);
              }
            }
          }
        }

        for (int a = 0; a < d_; ++a) {
          sym_res_[a].host(i, j, k) = willot_kstar(n[a], dims[a], h[a]);
        }
      }
    }
  }
  if (residency == FieldResidency::Cuda) {
    const auto upload = [=](Field<std::complex<double>>& field) {
      Field<std::complex<double>> device("thermal symbol", nx, ny, nz, residency);
      device.copy_from(field);
      field = std::move(device);
    };
    for (auto& row : sym_op_)
      for (auto& entry : row) upload(entry);
    for (auto& entry : sym_res_) upload(entry);
  }
}

void GreenOperator::apply_operator(
    const std::vector<Field<std::complex<double>>>& P_hat,
    std::vector<Field<std::complex<double>>>& eps_corr_hat) const {
  const std::size_t n_axes = static_cast<std::size_t>(d_);
  if (P_hat.size() != n_axes || eps_corr_hat.size() != n_axes) {
    throw std::invalid_argument(
        "GreenOperator::apply_operator: expected " + std::to_string(d_) +
        " polarisation and correction fields, got " +
        std::to_string(P_hat.size()) + " and " +
        std::to_string(eps_corr_hat.size()));
  }
  const std::array<int, 3> expected = sym_op_[0][0].shape3();
  for (int a = 0; a < d_; ++a) {
    const std::size_t idx = static_cast<std::size_t>(a);
    if (P_hat[idx].shape3() != expected ||
        eps_corr_hat[idx].shape3() != expected) {
      throw std::invalid_argument(
          "GreenOperator::apply_operator: every field must carry the "
          "configured local spectral slab extents (nx, ny, nz)");
    }
  }
#ifdef ALOUETTE_HAVE_GPU
  if (sym_op_[0][0].residency() == FieldResidency::Device) {
    Kokkos::Array<Spectrum, 3> p{};
    for (int a = 0; a < d_; ++a) {
      FieldAccess::check<DeviceExec>(P_hat[a]);
      FieldAccess::check<DeviceExec>(eps_corr_hat[a]);
      p[a] = FieldAccess::view<DeviceExec>(P_hat[a], true);
    }
    const int axes = d_;
    const DeviceExec exec;
    for (int a = 0; a < axes; ++a) {
      Kokkos::Array<Spectrum, 3> green{};
      for (int b = 0; b < axes; ++b) green[b] = FieldAccess::view<DeviceExec>(sym_op_[a][b], true);
      auto out = FieldAccess::view<DeviceExec>(eps_corr_hat[a], false);
      Kokkos::parallel_for("thermal Green", Range(exec, 0, out.size()),
          KOKKOS_LAMBDA(std::size_t i) {
        double zr = 0.0, zi = 0.0;
        for (int b = 0; b < axes; ++b) {
          const auto g = green[b](i);
          const auto v = p[b](i);
          zr -= g.real() * v.real() - g.imag() * v.imag();
          zi -= g.real() * v.imag() + g.imag() * v.real();
        }
        out(i) = Kokkos::complex<double>(zr, zi);
      });
      FieldAccess::mark_written<DeviceExec>(eps_corr_hat[a]);
    }
    return;
  }
#endif
  const int nx = sym_op_[0][0].extent(0);
  const int ny = sym_op_[0][0].extent(1);
  const int nz = sym_op_[0][0].extent(2);
  for (int i = 0; i < d_; ++i) {
    std::complex<double>* out = eps_corr_hat[i].data();
    const std::size_t n = eps_corr_hat[i].size();
    for (std::size_t kk = 0; kk < n; ++kk) {
      out[kk] = std::complex<double>(0.0, 0.0);
    }
  }
  for (int i = 0; i < d_; ++i) {
    for (int j = 0; j < d_; ++j) {
      const std::complex<double>* gij = sym_op_[i][j].data();
      const std::complex<double>* pj = P_hat[j].data();
      std::complex<double>* outi = eps_corr_hat[i].data();
      const std::size_t n = P_hat[j].size();
      for (std::size_t kk = 0; kk < n; ++kk) {
        outi[kk] -= gij[kk] * pj[kk];
      }
    }
  }
  (void)nx; (void)ny; (void)nz;
}

double GreenOperator::residual_norm2_local(
    const std::vector<Field<std::complex<double>>>& eps_hat,
    const std::vector<Field<std::complex<double>>>& P_hat) const {
  const std::size_t n_axes = static_cast<std::size_t>(d_);
  if (eps_hat.size() != n_axes || P_hat.size() != n_axes) {
    throw std::invalid_argument(
        "GreenOperator::residual_norm2_local: expected " + std::to_string(d_) +
        " gradient and polarisation fields, got " +
        std::to_string(eps_hat.size()) + " and " +
        std::to_string(P_hat.size()));
  }
  const std::array<int, 3> expected = sym_res_[0].shape3();
  for (int a = 0; a < d_; ++a) {
    const std::size_t idx = static_cast<std::size_t>(a);
    if (eps_hat[idx].shape3() != expected || P_hat[idx].shape3() != expected) {
      throw std::invalid_argument(
          "GreenOperator::residual_norm2_local: every field must carry the "
          "configured local spectral slab extents (nx, ny, nz)");
    }
  }
  const int nx = sym_res_[0].extent(0);
  const int ny = sym_res_[0].extent(1);
  const int nz = sym_res_[0].extent(2);
  // HERMITIAN WEIGHTS (docs/DESIGN_R2C.md A4): the stored spectrum is the
  // full one for c2c (weight 1 everywhere) and the half along x for r2c.
  // In the latter case every stored mode whose kx is neither 0 nor the
  // Nyquist index Nx/2 stands for its un-stored conjugate partner and must
  // be counted twice; the self-conjugate ones are counted once. The weight
  // is per MODE (one |r_hat|^2 per mode), never per axis.
  const bool half_spectrum = (half_axis_ == 0);
  const bool even_nx = (nx_global_ % 2 == 0);
  const int nyquist_x = nx_global_ / 2;
  double local = 0.0;
#ifdef ALOUETTE_HAVE_GPU
  if (sym_res_[0].residency() == FieldResidency::Device) {
    Kokkos::Array<Spectrum, 3> symbol{}, eps{}, p{};
    for (int a = 0; a < d_; ++a) {
      FieldAccess::check<DeviceExec>(eps_hat[a]);
      FieldAccess::check<DeviceExec>(P_hat[a]);
      symbol[a] = FieldAccess::view<DeviceExec>(sym_res_[a], true);
      eps[a] = FieldAccess::view<DeviceExec>(eps_hat[a], true);
      p[a] = FieldAccess::view<DeviceExec>(P_hat[a], true);
    }
    const int axes = d_, offset = off_x_;
    const double reference = lambda0_;
    const DeviceExec exec;
    Kokkos::parallel_reduce("thermal divergence", Range(exec, 0, symbol[0].size()),
        KOKKOS_LAMBDA(std::size_t i, double& sum) {
      double rx = 0.0, ry = 0.0;
      for (int a = 0; a < axes; ++a) {
        const auto r = symbol[a](i);
        const auto e = eps[a](i);
        const auto v = p[a](i);
        const double jx = reference * e.real() + v.real();
        const double jy = reference * e.imag() + v.imag();
        rx += r.real() * jx - r.imag() * jy;
        ry += r.real() * jy + r.imag() * jx;
      }
      const int gx = offset + static_cast<int>(i % nx);
      const double weight = half_spectrum && gx != 0 && !(even_nx && gx == nyquist_x)
          ? kHermitianPairWeight : kSelfConjugateWeight;
      sum += weight * (rx * rx + ry * ry);
    }, local);
    return local;
  }
#endif
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        std::complex<double> r{0.0, 0.0};
        for (int a = 0; a < d_; ++a) {
          const std::complex<double> Ra = sym_res_[a].host(i, j, k);
          const std::complex<double> Ja =
              lambda0_ * eps_hat[a].host(i, j, k) + P_hat[a].host(i, j, k);
          r += Ra * Ja;
        }
        double weight = kSelfConjugateWeight;
        if (half_spectrum) {
          const int gx = off_x_ + i;
          const bool self_conjugate =
              (gx == 0) || (even_nx && gx == nyquist_x);
          weight = self_conjugate ? kSelfConjugateWeight : kHermitianPairWeight;
        }
        local += weight * (r.real() * r.real() + r.imag() * r.imag());
      }
    }
  }
  return local;
}

}  // namespace thermal
}  // namespace homogenization
}  // namespace alouette
