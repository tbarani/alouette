// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceStep.h
 * \brief Internal portable Kokkos device operations and spectral metadata for the stabilized step.
 * \author Tommaso Barani
 */
#pragma once

#ifdef ALOUETTE_HAVE_GPU
#include "alouette/fft/FieldFft.h"
#include "../core/ExecSpace.h"
#include "../models/DeviceThermodynamics.h"
#endif

namespace alouette::detail {

#ifdef ALOUETTE_HAVE_GPU
/// Owns the device FFT and cached spectral metadata; orchestration stays in the integrator.
class DeviceStep {
 public:
  using Real = Field<double>;                         ///< Real field.
  using Spectrum = Field<std::complex<double>>;       ///< Native-complex device field.
  using Mask = Kokkos::View<unsigned char*, DeviceMem>; ///< Cached spectral mask.

  /**
   * \brief Adopt a plan and upload its spectral metadata.
   * \param grid Periodic grid with the plan's global origins.
   * \param hooks Generated device hooks for the selected model.
   * \param kind Requested FFT representation.
   * \param plan Prepared device FieldFft.
   */
  DeviceStep(const SpectralGrid& grid, DeviceThermodynamics hooks,
             FftKind kind, FieldFft&& plan);

  const DeviceThermodynamics model; ///< Device hooks and POD pack for the selected model.
  mutable FieldFft fft;             ///< Periodic device FFT, also used by const diagnostics.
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
   * \brief Copy one spectrum into existing storage; allocates nothing.
   * \param source Input spectrum.
   * \param destination Destination spectrum of the same shape.
   */
  static void copy_spectrum(const Spectrum& source, Spectrum& destination);

  /**
   * \brief One AB/AM weighted update on device.
   *
   * Computes `state = (previous + h * (w[0]*current + sum_i w[i]*history[i-1]))`
   * divided by `1 - h*linear.real`, componentwise. The weights are copied into
   * a fixed-size device-capturable array and the history views are
   * materialized before launch, so no host vector of Fields crosses into the
   * kernel.
   *
   * \param state Advanced spectrum; may differ from `previous`.
   * \param previous The u^n the corrector re-applies from.
   * \param current The current Nhat (N^n or N^{n+1}).
   * \param linear Linear symbol Lhat.
   * \param history Most-recent-first history; may be null when entries == 1.
   * \param entries Number of weights, 1..5.
   * \param weights Host weights; copied by value into the kernel launch.
   * \param h Stage step.
   */
  static void abm_combine(Spectrum& state, const Spectrum& previous,
                          const Spectrum& current, const Spectrum& linear,
                          const Spectrum* history, int entries,
                          const double* weights, double h);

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
class DeviceStep {};
#endif

}  // namespace alouette::detail
