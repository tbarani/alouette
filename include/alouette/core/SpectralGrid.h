// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file SpectralGrid.h
 * \brief SpectralGrid: extents + wavenumbers.
 * \author Tommaso Barani
 *
 * The grid is 3D; a 2D problem is Nz = 1 (a single plane), exactly as heFFTe
 * models it (`heffte::fft2d` is an alias of `heffte::fft3d`). For Nz = 1 the
 * kz component is identically zero and every expression below reduces to the
 * M0/M1 2D form, so the 2D results stay bit-identical.
 *
 * Wave numbers follow the standard c2c convention on [0, L) with periodic
 * boundary conditions:
 *
 *   k_i = 2π/L * n,  n = 0, 1, ..., N/2-1, -N/2, -N/2+1, ..., -1
 *
 * Layout: axis 0 is the fast/contiguous index, then 1, then 2.
 *
 * This header is backend-agnostic: the spectral buffer is a
 * Field<std::complex<double>> and the pointwise kernels go through
 * Runtime::for_each_3d.
 *
 * M2 adds `ox0` / `oy0` / `oz0`: the GLOBAL index of this rank's local (0,0,0)
 * entry. A caller holding a local index therefore has to ask for the
 * wavenumber at `ox0 + i` etc., which is exactly what `ksq(...)` and
 * `kx_at(...)` do. On a single rank the offsets are 0 and every expression
 * reduces to the serial form.
 */
#pragma once

#include "alouette/core/Field.h"

#include <complex>
#include <vector>

namespace alouette {

/**
 * \brief Extents, spacings and FFT-ordered wavenumbers of the spectral grid.
 *
 * A plain aggregate: the extents and lengths are public data because callers
 * and tests read them directly, while the constructors below fill in the
 * spacings, the wavenumber tables and the M2 pencil offsets. See the header
 * block above for the wavenumber convention, the axis layout and what
 * `ox0`/`oy0`/`oz0` mean.
 */
struct SpectralGrid {
  /// Grid points along axis 0.
  int Nx{0};
  /// Grid points along axis 1.
  int Ny{0};
  /// Grid points along axis 2 (1 for a 2D problem).
  int Nz{1};
  /// Domain length along axis 0.
  double Lx{0.0};
  /// Domain length along axis 1.
  double Ly{0.0};
  /// Domain length along axis 2.
  double Lz{1.0};
  /// Grid spacing along axis 0 (Lx / Nx).
  double dx{0.0};
  /// Grid spacing along axis 1 (Ly / Ny).
  double dy{0.0};
  /// Grid spacing along axis 2 (Lz / Nz).
  double dz{1.0};
  /// Length Nx, axis 0 wavenumbers (FFT-ordered).
  std::vector<double> kx;
  /// Length Ny, axis 1 wavenumbers (FFT-ordered).
  std::vector<double> ky;
  /// Length Nz, axis 2 wavenumbers (FFT-ordered).
  std::vector<double> kz;
  /// Global index of local i = 0 (pencil decomposition).
  int ox0{0};
  /// Global index of local j = 0 (pencil decomposition).
  int oy0{0};
  /// Global index of local k = 0 (pencil decomposition).
  int oz0{0};

  /**
   * \brief True when this grid is a 2D problem (a single plane).
   * \return `Nz == 1`.
   */
  bool is_2d() const { return Nz == 1; }

  /**
   * \brief Build a 2D grid (Nz = 1, Lz = 1).
   *
   * `origin_x`/`origin_y` are the global indices of this rank's local (0,0);
   * they default to 0.
   *
   * \param Nx_      Grid points along axis 0.
   * \param Ny_      Grid points along axis 1.
   * \param Lx_      Domain length along axis 0.
   * \param Ly_      Domain length along axis 1.
   * \param origin_x Global index of local i = 0.
   * \param origin_y Global index of local j = 0.
   * \throws std::invalid_argument If an extent is not positive, or if a domain
   *         length is not positive and finite -- without the check, a
   *         non-positive extent yields an empty wavenumber table and the
   *         failure surfaces much later as an out-of-range index in
   *         `ksq()`/`apply_dx()` (see SpectralGrid.cxx).
   */
  SpectralGrid(int Nx_, int Ny_, double Lx_, double Ly_, int origin_x = 0,
               int origin_y = 0);

  /**
   * \brief Build a 3D grid.
   * \param Nx_      Grid points along axis 0.
   * \param Ny_      Grid points along axis 1.
   * \param Nz_      Grid points along axis 2.
   * \param Lx_      Domain length along axis 0.
   * \param Ly_      Domain length along axis 1.
   * \param Lz_      Domain length along axis 2.
   * \param origin_x Global index of local i = 0.
   * \param origin_y Global index of local j = 0.
   * \param origin_z Global index of local k = 0.
   * \throws std::invalid_argument Same validation as the 2D constructor: every
   *         extent must be positive and every domain length positive and
   *         finite.
   */
  SpectralGrid(int Nx_, int Ny_, int Nz_, double Lx_, double Ly_, double Lz_,
               int origin_x = 0, int origin_y = 0, int origin_z = 0);

  /**
   * \brief |k|^2 at the LOCAL index, using the wavenumbers of the corresponding
   *        GLOBAL indices.
   *
   * The 2-argument form is the k = 0 plane.
   *
   * \param i Local index along axis 0; the global mode is `ox0 + i`.
   * \param j Local index along axis 1; the global mode is `oy0 + j`.
   * \return `kx[ox0+i]^2 + ky[oy0+j]^2`.
   */
  double ksq(int i, int j) const;

  /**
   * \brief |k|^2 at the LOCAL index, using the wavenumbers of the corresponding
   *        GLOBAL indices.
   * \param i Local index along axis 0; the global mode is `ox0 + i`.
   * \param j Local index along axis 1; the global mode is `oy0 + j`.
   * \param k Local index along axis 2; the global mode is `oz0 + k`.
   * \return `kx[ox0+i]^2 + ky[oy0+j]^2 + kz[oz0+k]^2`.
   */
  double ksq(int i, int j, int k) const;

  /**
   * \brief Wavenumber along an axis at the local index, same rule as ksq.
   * \param i Local index along axis 0.
   * \return The wavenumber at the GLOBAL index `ox0 + i`.
   */
  double kx_at(int i) const { return kx[static_cast<std::size_t>(i + ox0)]; }
  /**
   * \brief Wavenumber along an axis at the local index, same rule as ksq.
   * \param j Local index along axis 1.
   * \return The wavenumber at the GLOBAL index `oy0 + j`.
   */
  double ky_at(int j) const { return ky[static_cast<std::size_t>(j + oy0)]; }
  /**
   * \brief Wavenumber along an axis at the local index, same rule as ksq.
   * \param k Local index along axis 2.
   * \return The wavenumber at the GLOBAL index `oz0 + k`.
   */
  double kz_at(int k) const { return kz[static_cast<std::size_t>(k + oz0)]; }

  /**
   * \brief Global axis index of a local index.
   * \param i Local index along axis 0.
   * \return `i + ox0`.
   */
  int global_i(int i) const { return i + ox0; }
  /**
   * \brief Global axis index of a local index.
   * \param j Local index along axis 1.
   * \return `j + oy0`.
   */
  int global_j(int j) const { return j + oy0; }
  /**
   * \brief Global axis index of a local index.
   * \param k Local index along axis 2.
   * \return `k + oz0`.
   */
  int global_k(int k) const { return k + oz0; }

  /**
   * \brief Multiply the spectral field by i*k_along_axis (pointwise), in place.
   *
   * `axis` is 0 (∂x) for `apply_dx`, 1 (∂y) for `apply_dy` and 2 (∂z) for
   * `apply_dz`. The derivative is evaluated in the spectral domain, so it is
   * exact for a periodic band-limited field (pinned by
   * fft.spectral_derivative).
   *
   * `buf` is the LOCAL spectral buffer: it carries its own extents, so we
   * iterate over those rather than over the global extents.
   *
   * \param buf The local spectral buffer, multiplied in place.
   */
  void apply_dx(Field<std::complex<double>>& buf) const;
  /**
   * \brief Multiply the spectral field by i*k_along_axis (pointwise), in place.
   *
   * `axis` is 1 (∂y) for this overload.
   *
   * `buf` is the LOCAL spectral buffer: it carries its own extents, so we
   * iterate over those rather than over the global extents.
   *
   * \param buf The local spectral buffer, multiplied in place.
   */
  void apply_dy(Field<std::complex<double>>& buf) const;
  /**
   * \brief Multiply the spectral field by i*k_along_axis (pointwise), in place.
   *
   * `axis` is 2 (∂z) for this overload; on a 2D grid `kz` is identically zero,
   * so this is a no-op.
   *
   * `buf` is the LOCAL spectral buffer: it carries its own extents, so we
   * iterate over those rather than over the global extents.
   *
   * \param buf The local spectral buffer, multiplied in place.
   */
  void apply_dz(Field<std::complex<double>>& buf) const;
};

/**
 * \brief Alias of SpectralGrid.
 *
 * The 2D name is kept so M0/M1 call sites and tests are unchanged.
 */
using SpectralGrid2D = SpectralGrid;

}  // namespace alouette
