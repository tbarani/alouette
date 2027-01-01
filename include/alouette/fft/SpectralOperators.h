// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file SpectralOperators.h
 * \brief Reusable periodic spectral derivatives and two-thirds filtering on an existing FFT plan.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/fft/FieldFft.h"

#include <array>
#include <complex>
#include <cstddef>
#include <memory>

namespace alouette {

/// Spectral mask applied before a derivative symbol or filter.
enum class SpectralFilter {
  None,       ///< Retain every stored mode.
  TwoThirds,  ///< Reject modes outside the inclusive two-thirds cutoff (`|m| <= floor(N/3)`).
  HalfBand    ///< Reject modes outside the strict cubic half-band cutoff (`4|m| < N`).
};

/**
 * \brief Gradient, divergence, Laplacian and dealiasing filters reusing one FieldFft plan.
 *
 * The facade owns two exclusive spectral scratch fields, allocated at setup and
 * reused by every call. It never creates another plan. The referenced plan must
 * remain alive and unmoved while this facade is used. A moved-from plan is
 * refused collectively before any plan-based operation. Calls on one facade
 * are sequential, not thread-safe.
 *
 * This implementation accepts Host plans; Device plans are refused at setup and
 * require separate hardware qualification. Every operation is collective over
 * plan().mpiComm(), including filterSpectrum(): every rank must call the same
 * operation with the same filter selection. Local operand errors are reduced
 * before any transform so every rank throws instead of entering an MPI call
 * alone.
 *
 * Forward transforms are unnormalized and inverse transforms carry the global
 * normalization inherited from FieldFft. Physical lengths and signed FFT modes set
 * the wavenumbers:
 * \verbatim
 * inverse_scale = 1/(Nx*Ny*Nz)
 * k_axis = 2*pi*m_axis/L_axis
 * \endverbatim
 * Global FFT mode offsets come from plan().origin(); R2C stores the Hermitian
 * half along x and C2C stores the full spectrum. For an even extent, a first
 * derivative uses a zero symbol at that axis' Nyquist mode. The Laplacian uses
 * the real symbol below, including the signed even-grid Nyquist mode:
 * \verbatim
 * laplacian_symbol = -(kx^2 + ky^2 + kz^2)
 * \endverbatim
 * The two-thirds rule rejects a mode when any axis is outside the inclusive
 * cutoff; a mode exactly at the cutoff is retained:
 * \verbatim
 * rejected = any_axis(abs(m_axis) > floor(N_axis/3))
 * \endverbatim
 *
 * Inputs are read-only and are staged by FieldFft before vendor transforms.
 * No input may alias an output. Gradient outputs must be pairwise distinct;
 * divergence inputs may alias one another because they are all read before the
 * inverse transform. filterSpectrum() likewise requires distinct input and
 * output spectra.
 */
class SpectralOperators {
 public:
  /**
   * \brief Bind reusable operators to an existing compatible Host plan.
   * \param plan Existing plan whose layout, communicator and workspace are reused.
   * \param lengths Positive finite physical domain lengths (Lx, Ly, Lz), identical on every rank.
   * \throws std::runtime_error If setup validation or scratch allocation fails on any rank;
   *         the coordinated message identifies the refusing rank and reason.
   */
  SpectralOperators(FieldFft& plan, std::array<double, 3> lengths);
  /// \brief Release the exclusive scratch fields; the referenced plan is not owned.
  ~SpectralOperators();

  /// \brief Copying is disabled because the scratch is exclusive.
  /// \param other Source facade.
  SpectralOperators(const SpectralOperators& other) = delete;
  /// \brief Copy assignment is disabled because the scratch is exclusive.
  /// \param other Source facade.
  /// \return Never returns; the operation is deleted.
  SpectralOperators& operator=(const SpectralOperators& other) = delete;

  /// \return The reused plan; ownership remains with the caller.
  FieldFft& plan() noexcept { return *plan_; }
  /// \return The reused plan read-only; ownership remains with the caller.
  const FieldFft& plan() const noexcept { return *plan_; }
  /// \return Global real-space extents of the reused plan.
  std::array<int, 3> globalShape() const noexcept { return global_shape_; }
  /// \return Physical domain lengths used for wavenumbers.
  std::array<double, 3> lengths() const noexcept { return lengths_; }
  /// \return Bytes in the two exclusive spectral scratch fields.
  std::size_t scratchBytes() const noexcept;

  /**
   * \brief Test the solver's legacy two-thirds cutoff for one global FFT index.
   * \param global_index Global FFT-ordered index in [0, extent).
   * \param extent Positive global extent along the axis.
   * \return True when the signed mode is outside the inclusive cutoff.
   * \throws std::invalid_argument If the index or extent is outside its stated domain.
   */
  static bool twoThirdsRejects(int global_index, int extent);

  /**
   * \brief Test the strict half-band cubic cutoff (`4|m| < N`) for one global FFT index.
   * \param global_index Global FFT-ordered index in [0, extent).
   * \param extent Positive global extent along the axis.
   * \return True when `extent > 1` and the signed mode exceeds `(extent - 1) / 4`.
   * \throws std::invalid_argument If the index or extent is outside its stated domain.
   */
  static bool halfBandRejects(int global_index, int extent);

  /**
   * \brief Compute all three periodic first derivatives of a real field.
   * \param in Read-only local real field with plan().realShape().
   * \param out_x Writable local x-derivative with plan().realShape().
   * \param out_y Writable local y-derivative with plan().realShape().
   * \param out_z Writable local z-derivative with plan().realShape(); zero for Nz = 1.
   * \param filter_selection Mask applied before each first-derivative symbol.
   */
  void gradient(const Field<double>& in, Field<double>& out_x, Field<double>& out_y,
                Field<double>& out_z,
                SpectralFilter filter_selection = SpectralFilter::None);

  /**
   * \brief Compute the periodic divergence of three real component fields.
   * \param in_x Read-only local x component with plan().realShape().
   * \param in_y Read-only local y component with plan().realShape().
   * \param in_z Read-only local z component with plan().realShape(); for Nz = 1 its
   *        values are not transformed, but layout, residency and aliasing are validated.
   * \param out Writable local divergence with plan().realShape().
   * \param filter_selection Mask applied before each component derivative symbol.
   */
  void divergence(const Field<double>& in_x, const Field<double>& in_y,
                  const Field<double>& in_z, Field<double>& out,
                  SpectralFilter filter_selection = SpectralFilter::None);

  /**
   * \brief Compute the periodic Laplacian of a real field.
   * \param in Read-only local real field with plan().realShape().
   * \param out Writable local Laplacian with plan().realShape().
   * \param filter_selection Mask applied before the real squared-wavenumber symbol.
   */
  void laplacian(const Field<double>& in, Field<double>& out,
                 SpectralFilter filter_selection = SpectralFilter::None);

  /**
   * \brief Apply a spectral mask to a real field through the reused plan.
   * \param in Read-only local real field with plan().realShape().
   * \param out Writable filtered local real field with plan().realShape().
   * \param filter_selection Mask to apply (defaults to `SpectralFilter::TwoThirds`).
   */
  void filter(const Field<double>& in, Field<double>& out,
              SpectralFilter filter_selection = SpectralFilter::TwoThirds);

  /**
   * \brief Apply a spectral mask to an existing local spectrum without another FFT.
   * \param in Read-only local spectrum with plan().spectralShape().
   * \param out Writable filtered local spectrum with plan().spectralShape().
   * \param filter_selection Mask to apply (defaults to `SpectralFilter::TwoThirds`).
   */
  void filterSpectrum(const Field<std::complex<double>>& in,
                      Field<std::complex<double>>& out,
                      SpectralFilter filter_selection = SpectralFilter::TwoThirds);

 private:
  struct Impl;

  FieldFft* plan_;
  std::array<int, 3> global_shape_;
  std::array<double, 3> lengths_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace alouette
