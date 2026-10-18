// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file SpectralGrid.cxx
 * \brief SpectralGrid: extent validation, FFT wave numbers, and the spectral
 *        first derivatives.
 * \author Tommaso Barani
 *
 * The wave numbers use the SIGNED mode ordering (n < (N+1)/2 ? n : n - N), so
 * a field indexed by a local mode i is at global mode ox0 + i. Every caller
 * must add its own offset; see the M2 gotcha in AGENTS.md -- a local-index-only
 * ksq silently collapses everything to k = 0 at np == Ny.
 *
 * The derivatives are evaluated in the spectral domain, so they are exact for a
 * periodic band-limited field (pinned by fft.spectral_derivative).
 */
#include "alouette/core/SpectralGrid.h"

#include "alouette/core/Runtime.h"

#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {

namespace {

// Reject a grid that cannot be built. Without this, Nx = 0 gives dx = inf/NaN
// and an empty wavenumber table, and the failure surfaces much later as an
// out-of-range index in ksq()/apply_dx().
void check_grid(int Nx, int Ny, int Nz, double Lx, double Ly, double Lz) {
  if (Nx <= 0 || Ny <= 0 || Nz <= 0) {
    throw std::invalid_argument(
        "SpectralGrid: extents must be positive (got " + std::to_string(Nx) +
        "x" + std::to_string(Ny) + "x" + std::to_string(Nz) + ")");
  }
  if (!(Lx > 0.0) || !(Ly > 0.0) || !(Lz > 0.0) || !std::isfinite(Lx) ||
      !std::isfinite(Ly) || !std::isfinite(Lz)) {
    // The `>` test alone accepts +inf (and rejects NaN), but +inf is not a
    // usable length: dx degrades to inf and every wavenumber to 0, so the
    // message would claim "positive and finite" while the grid is degenerate
    // (audit "Additional concerns" 1). Finiteness is checked explicitly.
    throw std::invalid_argument(
        "SpectralGrid: domain lengths must be positive and finite");
  }
}

// Wavenumbers in FFT order: 0, 1, ..., N/2-1, -N/2, ..., -1 (even N);
// 0, 1, ..., (N-1)/2, -(N-1)/2, ..., -1 (odd N).
std::vector<double> fft_wavenumbers(int N, double L) {
  std::vector<double> k(static_cast<std::size_t>(N));
  const double dk = 2.0 * M_PI / L;
  for (int n = 0; n < N; ++n) {
    const int m = (n < (N + 1) / 2) ? n : (n - N);
    k[static_cast<std::size_t>(n)] = dk * m;
  }
  return k;
}

}  // namespace

SpectralGrid::SpectralGrid(int Nx_, int Ny_, double Lx_, double Ly_,
                           int origin_x, int origin_y)
    : Nx(Nx_), Ny(Ny_), Nz(1), Lx(Lx_), Ly(Ly_), Lz(1.0),
      ox0(origin_x), oy0(origin_y), oz0(0) {
  check_grid(Nx, Ny, Nz, Lx, Ly, Lz);
  dx = Lx / Nx;
  dy = Ly / Ny;
  dz = 1.0;
  kx = fft_wavenumbers(Nx, Lx);
  ky = fft_wavenumbers(Ny, Ly);
  kz.assign(1, 0.0);  // a single plane contributes no z wavenumber
}

SpectralGrid::SpectralGrid(int Nx_, int Ny_, int Nz_, double Lx_, double Ly_,
                           double Lz_, int origin_x, int origin_y,
                           int origin_z)
    : Nx(Nx_), Ny(Ny_), Nz(Nz_), Lx(Lx_), Ly(Ly_), Lz(Lz_), ox0(origin_x),
      oy0(origin_y), oz0(origin_z) {
  check_grid(Nx, Ny, Nz, Lx, Ly, Lz);
  dx = Lx / Nx;
  dy = Ly / Ny;
  dz = Lz / Nz;
  kx = fft_wavenumbers(Nx, Lx);
  ky = fft_wavenumbers(Ny, Ly);
  kz = fft_wavenumbers(Nz, Lz);
}

double SpectralGrid::ksq(int i, int j) const {
  const double k0 = kx[static_cast<std::size_t>(i + ox0)];
  const double k1 = ky[static_cast<std::size_t>(j + oy0)];
  return k0 * k0 + k1 * k1;
}

double SpectralGrid::ksq(int i, int j, int k) const {
  const double k0 = kx[static_cast<std::size_t>(i + ox0)];
  const double k1 = ky[static_cast<std::size_t>(j + oy0)];
  const double k2 = kz[static_cast<std::size_t>(k + oz0)];
  return k0 * k0 + k1 * k1 + k2 * k2;
}

void SpectralGrid::apply_dx(Field<std::complex<double>>& buf) const {
  const int nx = buf.extent(0);
  const int ny = buf.extent(1);
  const int nz = buf.extent(2);
  const std::vector<double>* ktab = &kx;
  const int ox = ox0;
  Runtime::for_each_3d(nx, ny, nz, [&buf, ktab, ox](Index3D ijk) {
    // i*k_x * phi_hat
    const double kx = (*ktab)[static_cast<std::size_t>(ijk.i + ox)];
    const std::complex<double> v = buf.host(ijk.i, ijk.j, ijk.k);
    buf.host(ijk.i, ijk.j, ijk.k) =
        std::complex<double>(-kx * v.imag(), kx * v.real());
  });
}

void SpectralGrid::apply_dy(Field<std::complex<double>>& buf) const {
  const int nx = buf.extent(0);
  const int ny = buf.extent(1);
  const int nz = buf.extent(2);
  const std::vector<double>* ktab = &ky;
  const int oy = oy0;
  Runtime::for_each_3d(nx, ny, nz, [&buf, ktab, oy](Index3D ijk) {
    // i*k_y * phi_hat
    const double ky = (*ktab)[static_cast<std::size_t>(ijk.j + oy)];
    const std::complex<double> v = buf.host(ijk.i, ijk.j, ijk.k);
    buf.host(ijk.i, ijk.j, ijk.k) =
        std::complex<double>(-ky * v.imag(), ky * v.real());
  });
}

void SpectralGrid::apply_dz(Field<std::complex<double>>& buf) const {
  const int nx = buf.extent(0);
  const int ny = buf.extent(1);
  const int nz = buf.extent(2);
  const std::vector<double>* ktab = &kz;
  const int oz = oz0;
  Runtime::for_each_3d(nx, ny, nz, [&buf, ktab, oz](Index3D ijk) {
    // i*k_z * phi_hat
    const double kz = (*ktab)[static_cast<std::size_t>(ijk.k + oz)];
    const std::complex<double> v = buf.host(ijk.i, ijk.j, ijk.k);
    buf.host(ijk.i, ijk.j, ijk.k) =
        std::complex<double>(-kz * v.imag(), kz * v.real());
  });
}

}  // namespace alouette
