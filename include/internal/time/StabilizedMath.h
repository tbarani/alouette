// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file StabilizedMath.h
 * \brief Shared mode and update expressions for the stabilized step.
 * \author Tommaso Barani
 */
#pragma once

#include <Kokkos_Macros.hpp>

namespace alouette::detail {

/**
 * \brief Convert a global FFT index into its signed mode index.
 * \param index Global FFT index along the axis in `[0, n)`.
 * \param n Global extent along the axis.
 * \return Signed mode index centered around zero.
 */
KOKKOS_INLINE_FUNCTION int signedSpectralMode(int index, int n) noexcept {
  return index < n / 2 + n % 2 ? index : index - n;
}

/**
 * \brief Test the legacy two-thirds cutoff, retaining exactly |mode| = N/3.
 * \param index Global FFT index along the axis.
 * \param n Global extent along the axis.
 * \return True if the mode is rejected.
 */
KOKKOS_INLINE_FUNCTION bool filteredMode(int index, int n) noexcept {
  const int mode = signedSpectralMode(index, n);
  const int edge = n / 3;
  return mode < -edge || mode > edge;
}

/**
 * \brief Test the strict half-band cutoff for exact cubic Galerkin dealiasing.
 *
 * Retains modes satisfying `4|m| < N` (`|m| <= (N - 1) / 4`), so threefold
 * products cannot alias back into the retained band. Degenerate axes
 * (`n <= 1`) always retain mode 0.
 *
 * \param index Global FFT index along the axis.
 * \param n Global extent along the axis.
 * \return True if the mode is rejected.
 */
KOKKOS_INLINE_FUNCTION bool halfBandFilteredMode(int index, int n) noexcept {
  if (n <= 1) return false;
  const int mode = signedSpectralMode(index, n);
  const int edge = (n - 1) / 4;
  return mode < -edge || mode > edge;
}

/**
 * \brief Test whether a global FFT index sits on an even-extent Nyquist plane.
 * \param index Global FFT index along the axis.
 * \param n Global extent along the axis.
 * \return True when `n > 1` is even and `index == n / 2`.
 */
KOKKOS_INLINE_FUNCTION bool nyquistMode(int index, int n) noexcept {
  return n > 1 && n % 2 == 0 && index == n / 2;
}

/// Shared scalar arithmetic for each complex component of the stabilized update.
struct StabilizedMath {
  double h;     ///< Stage step.
  double s;     ///< Stabilization coefficient.
  double inv1;  ///< Precomputed multiplier 1 + s*h.

  /// \param linear Real linear symbol.
  /// \return Implicit denominator for either component.
  KOKKOS_INLINE_FUNCTION double denominator(double linear) const {
    return 1.0 + h * (s - linear);
  }

  /// \param state Component of the state spectrum.
  /// \param density Matching component of the explicit term.
  /// \return Explicit numerator for that component.
  KOKKOS_INLINE_FUNCTION double numerator(double state, double density) const {
    return inv1 * state + h * density;
  }
};

}  // namespace alouette::detail
