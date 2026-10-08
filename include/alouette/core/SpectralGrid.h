// SpectralGrid: extents + wavenumbers for 2D (M0).
//
// Wave numbers follow the standard c2c convention on [0, L) with periodic
// boundary conditions:
//
//   k_i = 2π/L * n,  n = 0, 1, ..., N/2-1, -N/2, -N/2+1, ..., -1
//
// For 2D, wavenumbers[i] is the array of k-values along axis i. Layout:
// axis 0 is the row index, axis 1 is the column index.
//
// This header is backend-agnostic: the spectral buffer is a
// Field<std::complex<double>> and the pointwise kernels go through
// Runtime::for_each_2d.
#pragma once

#include "alouette/core/Field.h"

#include <complex>
#include <vector>

namespace alouette {

struct SpectralGrid2D {
  int Nx{0};          // grid points along axis 0
  int Ny{0};          // grid points along axis 1
  double Lx{0.0};     // domain length along axis 0
  double Ly{0.0};     // domain length along axis 1
  double dx{0.0};     // grid spacing along axis 0 (Lx / Nx)
  double dy{0.0};     // grid spacing along axis 1 (Ly / Ny)
  std::vector<double> kx;  // length Nx, axis 0 wavenumbers (FFT-ordered)
  std::vector<double> ky;  // length Ny, axis 1 wavenumbers (FFT-ordered)

  // Build a SpectralGrid2D with the standard 2π-periodic wavenumbers.
  SpectralGrid2D(int Nx_, int Ny_, double Lx_, double Ly_);

  // |k|^2 at (i, j), useful for isotropic operators (e.g. CH/AC L(k) = -|k|^2).
  double ksq(int i, int j) const { return kx[i] * kx[i] + ky[j] * ky[j]; }

  // Multiply the spectral field by i*k_along_axis (pointwise), in place.
  // `axis` is 0 (apply ∂x) or 1 (apply ∂y).
  void apply_dx(Field<std::complex<double>>& buf) const;
  void apply_dy(Field<std::complex<double>>& buf) const;
};

}  // namespace alouette
