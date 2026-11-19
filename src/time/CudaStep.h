// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CudaStep.h
 * \brief Internal CUDA operations and spectral metadata for the stabilized step.
 * \author Tommaso Barani
 */
#pragma once

#ifdef ALOUETTE_HAVE_GPU
#include "alouette/fft/CudaFft.h"
#include "../models/CudaThermodynamics.h"

#include <Kokkos_Core.hpp>
#endif

namespace alouette::detail {

#ifdef ALOUETTE_HAVE_GPU
/// Owns the device FFT and cached spectral metadata; orchestration stays in the integrator.
class CudaStep {
 public:
  using Real = Field<double>;                         ///< Real field.
  using Spectrum = Field<std::complex<double>>;       ///< Native-complex device field.
  using Mask = Kokkos::View<unsigned char*, Kokkos::CudaSpace>; ///< Cached spectral mask.

  /**
   * \brief Adopt a plan and upload its spectral metadata.
   * \param grid Periodic grid with the plan's global origins.
   * \param hooks Generated device hooks for the selected model.
   * \param kind Requested FFT representation.
   * \param plan Prepared CUDA FFT.
   */
  CudaStep(const SpectralGrid& grid, const CudaThermodynamics& hooks,
           FftKind kind, CudaFft&& plan);

  const CudaThermodynamics& model; ///< Device hooks for the selected generated model.
  mutable CudaFft fft;            ///< Synchronous plan, also used by const diagnostics.
  const bool hermitian;           ///< True for the half spectrum along x.
  Real k2;                        ///< Local squared wavenumbers, also used to generate symbols.
  Real kx, ky, kz;                ///< Local signed wavenumbers for spectral derivatives.
  ConstFields state;               ///< Cached state references used by the bulk diagnostic.
  ConstFields band;                ///< Cached band-limited inputs for density.
  ConstFields grad;                ///< Cached gradient references (layout a*dim+c).
  ConstFields lap;                 ///< Cached Laplacian references.
  Fields density;                  ///< Cached density output references.
  Fields flux;                     ///< Cached flux output references (layout a*dim+c).

  /// \return Bytes of owned device spectral metadata, excluding the FFT.
  std::size_t metadata_bytes() const;

  /**
   * \brief Initialize a state field on device.
   * \param field Destination field.
   */
  static void zero(Real& field);

  /**
   * \brief Verify a live state field may be replaced by a restart candidate.
   * \param field CUDA field, with no active host lease.
   */
  static void check_restart_field(const Real& field);

  /**
   * \brief Copy into existing storage and optionally apply the cached mask.
   * \param in Input spectrum; may alias out.
   * \param out Destination spectrum.
   * \param filter Whether to mask the rejected modes.
   */
  void copy_filtered(const Spectrum& in, Spectrum& out, bool filter) const;

  /**
   * \brief Multiply by the real nonlinear symbol.
   * \param target Spectrum to scale.
   * \param p Generated nonlinear symbol with zero imaginary part.
   */
  static void multiply(Spectrum& target, const Spectrum& p);

  /**
   * \brief Write `dst = -k^2 src` over the spectral slab.
   * \param src Input spectrum.
   * \param dst Output spectrum; may alias src.
   */
  void laplacian_symbol(const Spectrum& src, Spectrum& dst) const;

  /**
   * \brief Write `dst = i k_axis src` over the spectral slab.
   * \param axis 0, 1 or 2.
   * \param src Input spectrum.
   * \param dst Output spectrum; may alias src.
   */
  void derivative_symbol(int axis, const Spectrum& src, Spectrum& dst) const;

  /**
   * \brief Apply `i k_axis` in place; the k=0 coefficient is exactly zero.
   * \param axis 0, 1 or 2.
   * \param buf Spectrum to modify.
   */
  void multiply_ik_inplace(int axis, Spectrum& buf) const;

  /**
   * \brief Add a spectrum without filtering it.
   * \param target Spectrum to modify.
   * \param source Spectrum to add.
   */
  static void add(Spectrum& target, const Spectrum& source);

  /**
   * \brief Apply the shared stabilized update componentwise.
   * \param state Spectrum to advance.
   * \param density Explicit spectral term.
   * \param linear Linear symbol.
   * \param h Stage step.
   * \param s Stabilization coefficient.
   */
  static void update(Spectrum& state, const Spectrum& density, const Spectrum& linear,
                     double h, double s);

  /**
   * \brief Reduce finite values and check for nonfinite cells.
   * \param field Resident real field.
   * \return Finite partial sum and flag (true when all values are finite).
   */
  static std::pair<double, bool> sum_finite(const Real& field);

  /**
   * \brief Reduce the unnormalized spectral gradient-energy sum.
   * \param grid Resolved grid for the Hermitian weights.
   * \param field Resident spectrum.
   * \param kappa Energy gradient coefficient.
   * \return Rank-local contribution before Parseval scaling.
   */
  double gradient_sum(const SpectralGrid& grid, const Spectrum& field, double kappa) const;

 private:
  Mask mask_;
};
#else
/// Inert implementation type when CUDA capability is not compiled.
class CudaStep {};
#endif

}  // namespace alouette::detail
