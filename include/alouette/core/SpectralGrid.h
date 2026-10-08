// SpectralGrid: extents + wavenumbers for 2D (M0), with the local-origin
// offset needed by the M2 pencil decomposition.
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
//
// M2 adds `ox0` / `oy0`: the GLOBAL index of this rank's local (0,0) entry.
// A caller holding a local index therefore has to ask for the wavenumber at
// `ox0 + i` / `oy0 + j`, which is exactly what `ksq(i, j)`, `kx(i)` and
// `ky(j)` do. On np=1 the offsets are 0 and every expression reduces to the
// M1 form, so the serial path is bit-identical.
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
  int ox0{0};         // global index of local i=0 (M2 pencil decomposition)
  int oy0{0};         // global index of local j=0 (M2 pencil decomposition)

  // Build a SpectralGrid2D with the standard 2π-periodic wavenumbers.
  // `origin_x` / `origin_y` are the global indices of this rank's local (0,0);
  // they default to 0, i.e. the whole grid is owned locally.
  SpectralGrid2D(int Nx_, int Ny_, double Lx_, double Ly_, int origin_x = 0,
                 int origin_y = 0);

  // |k|^2 at the LOCAL index (i, j), using the wavenumbers of the
  // corresponding GLOBAL indices.
  double ksq(int i, int j) const;

  // Wavenumber along an axis at the local index, same rule as ksq.
  double kx_at(int i) const { return kx[static_cast<std::size_t>(i + ox0)]; }
  double ky_at(int j) const { return ky[static_cast<std::size_t>(j + oy0)]; }

  // Global axis index of a local index.
  int global_i(int i) const { return i + ox0; }
  int global_j(int j) const { return j + oy0; }

  // Multiply the spectral field by i*k_along_axis (pointwise), in place.
  // `axis` is 0 (apply ∂x) or 1 (apply ∂y).
  //
  // `buf` is the LOCAL spectral buffer: it carries its own extents, so we
  // iterate over those rather than over the global Nx/Ny.
  void apply_dx(Field<std::complex<double>>& buf) const;
  void apply_dy(Field<std::complex<double>>& buf) const;
};

}  // namespace alouette
