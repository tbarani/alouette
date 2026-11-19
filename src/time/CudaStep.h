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
   * \brief Prepare a single-rank plan and upload its spectral metadata.
   * \param grid Resolved periodic grid, with zero origins on the single rank.
   * \param model Model used to select the generated device hooks.
   * \param kind Requested FFT representation.
   * \param comm Solver communicator.
   */
  CudaStep(const SpectralGrid& grid, const Model& model, FftKind kind, void* comm);

  const CudaThermodynamics& model; ///< Device hooks for the selected generated model.
  mutable CudaFft fft;            ///< Synchronous plan, also used by const diagnostics.
  const bool hermitian;           ///< True for the half spectrum along x.
  Real k2;                        ///< Local squared wavenumbers, also used to generate symbols.
  ConstFields state;               ///< Cached state references used by the bulk diagnostic.
  ConstFields band;                ///< Cached band-limited inputs for density.
  Fields density;                  ///< Cached density output references.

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
