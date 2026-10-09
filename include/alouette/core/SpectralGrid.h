// SpectralGrid: extents + wavenumbers.
//
// The grid is 3D; a 2D problem is Nz = 1 (a single plane), exactly as heFFTe
// models it (`heffte::fft2d` is an alias of `heffte::fft3d`). For Nz = 1 the
// kz component is identically zero and every expression below reduces to the
// M0/M1 2D form, so the 2D results stay bit-identical.
//
// Wave numbers follow the standard c2c convention on [0, L) with periodic
// boundary conditions:
//
//   k_i = 2π/L * n,  n = 0, 1, ..., N/2-1, -N/2, -N/2+1, ..., -1
//
// Layout: axis 0 is the fast/contiguous index, then 1, then 2.
//
// This header is backend-agnostic: the spectral buffer is a
// Field<std::complex<double>> and the pointwise kernels go through
// Runtime::for_each_3d.
//
// M2 adds `ox0` / `oy0` / `oz0`: the GLOBAL index of this rank's local (0,0,0)
// entry. A caller holding a local index therefore has to ask for the
// wavenumber at `ox0 + i` etc., which is exactly what `ksq(...)` and
// `kx_at(...)` do. On a single rank the offsets are 0 and every expression
// reduces to the serial form.
#pragma once

#include "alouette/core/Field.h"

#include <complex>
#include <vector>

namespace alouette {

struct SpectralGrid {
  int Nx{0};          // grid points along axis 0
  int Ny{0};          // grid points along axis 1
  int Nz{1};          // grid points along axis 2 (1 for a 2D problem)
  double Lx{0.0};     // domain length along axis 0
  double Ly{0.0};     // domain length along axis 1
  double Lz{1.0};     // domain length along axis 2
  double dx{0.0};     // grid spacing along axis 0 (Lx / Nx)
  double dy{0.0};     // grid spacing along axis 1 (Ly / Ny)
  double dz{1.0};     // grid spacing along axis 2 (Lz / Nz)
  std::vector<double> kx;  // length Nx, axis 0 wavenumbers (FFT-ordered)
  std::vector<double> ky;  // length Ny, axis 1 wavenumbers (FFT-ordered)
  std::vector<double> kz;  // length Nz, axis 2 wavenumbers (FFT-ordered)
  int ox0{0};         // global index of local i=0 (pencil decomposition)
  int oy0{0};         // global index of local j=0 (pencil decomposition)
  int oz0{0};         // global index of local k=0 (pencil decomposition)

  // True when this grid is a 2D problem (a single plane).
  bool is_2d() const { return Nz == 1; }

  // Build a 2D grid (Nz = 1, Lz = 1). `origin_x`/`origin_y` are the global
  // indices of this rank's local (0,0); they default to 0.
  SpectralGrid(int Nx_, int Ny_, double Lx_, double Ly_, int origin_x = 0,
               int origin_y = 0);

  // Build a 3D grid.
  SpectralGrid(int Nx_, int Ny_, int Nz_, double Lx_, double Ly_, double Lz_,
               int origin_x = 0, int origin_y = 0, int origin_z = 0);

  // |k|^2 at the LOCAL index, using the wavenumbers of the corresponding
  // GLOBAL indices. The 2-argument form is the k = 0 plane.
  double ksq(int i, int j) const;
  double ksq(int i, int j, int k) const;

  // Wavenumber along an axis at the local index, same rule as ksq.
  double kx_at(int i) const { return kx[static_cast<std::size_t>(i + ox0)]; }
  double ky_at(int j) const { return ky[static_cast<std::size_t>(j + oy0)]; }
  double kz_at(int k) const { return kz[static_cast<std::size_t>(k + oz0)]; }

  // Global axis index of a local index.
  int global_i(int i) const { return i + ox0; }
  int global_j(int j) const { return j + oy0; }
  int global_k(int k) const { return k + oz0; }

  // Multiply the spectral field by i*k_along_axis (pointwise), in place.
  // `axis` is 0 (∂x), 1 (∂y) or 2 (∂z).
  //
  // `buf` is the LOCAL spectral buffer: it carries its own extents, so we
  // iterate over those rather than over the global extents.
  void apply_dx(Field<std::complex<double>>& buf) const;
  void apply_dy(Field<std::complex<double>>& buf) const;
  void apply_dz(Field<std::complex<double>>& buf) const;
};

// The 2D name is kept so M0/M1 call sites and tests are unchanged.
using SpectralGrid2D = SpectralGrid;

}  // namespace alouette
