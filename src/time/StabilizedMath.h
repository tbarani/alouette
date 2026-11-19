// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file StabilizedMath.h
 * \brief Shared mode and update expressions for the stabilized step.
 * \author Tommaso Barani
 */
#pragma once

#ifdef ALOUETTE_HAVE_GPU
#include <Kokkos_Macros.hpp>
/// Annotate a scalar step expression for Host and CUDA.
#define ALOUETTE_STEP_INLINE KOKKOS_INLINE_FUNCTION
#else
/// Annotate a scalar step expression in a Host-only build.
#define ALOUETTE_STEP_INLINE inline
#endif

namespace alouette::detail {

/**
 * \brief Test the legacy two-thirds cutoff, retaining exactly |mode| = N/3.
 * \param index Global FFT index along the axis.
 * \param n Global extent along the axis.
 * \return True if the mode is rejected.
 */
inline bool filtered_mode(int index, int n) {
  const int mode = index < n / 2 + n % 2 ? index : index - n;
  const int edge = n / 3;
  return mode < -edge || mode > edge;
}

/// Shared scalar arithmetic for each complex component of the stabilized update.
struct StabilizedMath {
  double h;     ///< Stage step.
  double s;     ///< Stabilization coefficient.
  double inv1;  ///< Precomputed multiplier 1 + s*h.

  /// \param linear Real linear symbol.
  /// \return Implicit denominator for either component.
  ALOUETTE_STEP_INLINE double denominator(double linear) const {
    return 1.0 + h * (s - linear);
  }

  /// \param state Component of the state spectrum.
  /// \param density Matching component of the explicit term.
  /// \return Explicit numerator for that component.
  ALOUETTE_STEP_INLINE double numerator(double state, double density) const {
    return inv1 * state + h * density;
  }
};

#undef ALOUETTE_STEP_INLINE

}  // namespace alouette::detail
