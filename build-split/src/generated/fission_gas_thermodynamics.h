// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file fission_gas_thermodynamics.h
 * \brief GENERATED parabolic thermodynamics; do not edit by hand.
 * \author Tommaso Barani
 */
#pragma once
#include <cmath>
#include <stdexcept>

#ifdef ALOUETTE_HAVE_GPU
#include <Kokkos_Core.hpp>
#include <Kokkos_MathematicalFunctions.hpp>
#define ALOUETTE_FG_INLINE KOKKOS_INLINE_FUNCTION
#define ALOUETTE_FG_MATH(fn) Kokkos::fn
#else
#define ALOUETTE_FG_INLINE inline
#define ALOUETTE_FG_MATH(fn) std::fn
#endif

namespace alouette::fission_gas {
/** \brief Thermodynamic state of ONE species (evaluate for gas and vacancy).
 * SI convention: mu [J/defect], chi [1/(J m^3)], c [site fraction],
 * omega and helmholtz [J/m^3]. mu_c and mu_h are partials at fixed h and c.
 */
struct SpeciesState {
  double mu; ///< Chemical potential per defect.
  double chi; ///< Derivative of number density with respect to mu.
  double matrix_c; ///< Matrix phase site fraction at common mu.
  double bubble_c; ///< Bubble phase site fraction at common mu.
  double matrix_omega; ///< Matrix grand-potential density.
  double bubble_omega; ///< Bubble grand-potential density.
  double helmholtz; ///< Mixture Helmholtz density (without interface energy).
  double mu_c; ///< Partial derivative of mu with respect to total site fraction.
  double mu_h; ///< Partial derivative of mu with respect to bubble weight.
};

namespace detail {
/** \brief Outcome code for single-source species evaluation. */
enum class SpeciesStatus {
  Ok, ///< Evaluation succeeded and wrote output.
  NonFiniteInput, ///< At least one input argument is non-finite.
  InvalidCoefficient, ///< Weight out of [0, 1] or non-positive coefficient.
  NonFiniteResult, ///< At least one computed output quantity is non-finite.
  LostSusceptibility ///< Computed chi <= 0 or mu_c <= 0.
};

/**
 * \brief Single-source Host/Device core for one-species parabolic thermodynamics.
 * \param h Bubble interpolation weight, in [0,1].
 * \param c Total species site fraction.
 * \param va Reference atomic volume [m^3].
 * \param km Matrix parabola curvature [J/m^3].
 * \param kb Bubble parabola curvature [J/m^3].
 * \param cm Matrix equilibrium site fraction.
 * \param cb Bubble equilibrium site fraction.
 * \param out Recovered state; left untouched when returning false.
 * \param status_out Optional failure classification on refusal.
 * \return Whether inputs and computed quantities are admissible.
 */
ALOUETTE_FG_INLINE bool evaluate_species_core(
    double h, double c, double va, double km, double kb, double cm, double cb,
    SpeciesState& out, SpeciesStatus* status_out = nullptr) {
  const double inputs[]{h, c, va, km, kb, cm, cb};
  for (double value : inputs) {
    if (!ALOUETTE_FG_MATH(isfinite)(value)) {
      if (status_out != nullptr) *status_out = SpeciesStatus::NonFiniteInput;
      return false;
    }
  }
  if (h < 0 || h > 1 || va <= 0 || km <= 0 || kb <= 0) {
    if (status_out != nullptr) *status_out = SpeciesStatus::InvalidCoefficient;
    return false;
  }
  const double t0 = c - cb*h + cm*h - cm;
  const double t1 = h*km;
  const double t2 = h*kb - kb - t1;
  const double t3 = (1.0 / t2);
  const double t4 = kb*km;
  const double t5 = t3*t4;
  const double t6 = t5*va;
  const double t7 = c*kb;
  const double t8 = cm*t1;
  const double t9 = h*kb;
  const double t10 = cb*t9;
  const double t11 = -t10;
  const double t12 = t11 + t8;
  const double t13 = cb*kb;
  const double t14 = c*km;
  const double t15 = cm*km;
  const double t16 = t14 - t15;
  const double t17 = t4/(t2 * t2);
  const double t18 = (1.0/2.0)*t0*t17;
  const SpeciesState state{
    -t0*t6,
    -t2/(kb*km*(va * va)),
    -t3*(t12 + t7),
    -t3*(t12 + t13 + t16),
    -t18*(cm*kb - cm*t9 + t11 + t7 + 2*t8),
    -t18*(cb*t1 - 2*t10 + 2*t13 + t16 + t8),
    -1.0/2.0*(t0 * t0)*t5,
    -t6,
    t17*va*(-t13 - t14 + t15 + t7)
  };
  const double results[]{state.mu, state.chi, state.matrix_c, state.bubble_c,
                         state.matrix_omega, state.bubble_omega, state.helmholtz,
                         state.mu_c, state.mu_h};
  for (double value : results) {
    if (!ALOUETTE_FG_MATH(isfinite)(value)) {
      if (status_out != nullptr) *status_out = SpeciesStatus::NonFiniteResult;
      return false;
    }
  }
  if (state.chi <= 0 || state.mu_c <= 0) {
    if (status_out != nullptr) *status_out = SpeciesStatus::LostSusceptibility;
    return false;
  }
  out = state;
  if (status_out != nullptr) *status_out = SpeciesStatus::Ok;
  return true;
}

/**
 * \brief Translate a species evaluation failure code into the Host exception.
 * \param status Non-Ok status produced by evaluate_species_core.
 */
[[noreturn]] inline void throw_species_error(SpeciesStatus status) {
  switch (status) {
    case SpeciesStatus::NonFiniteInput:
      throw std::invalid_argument("fission-gas thermodynamics: non-finite input");
    case SpeciesStatus::InvalidCoefficient:
      throw std::invalid_argument(
          "fission-gas thermodynamics: invalid weight or coefficient");
    case SpeciesStatus::NonFiniteResult:
      throw std::overflow_error("fission-gas thermodynamics: non-finite result");
    case SpeciesStatus::LostSusceptibility:
    case SpeciesStatus::Ok:
      throw std::overflow_error(
          "fission-gas thermodynamics: lost positive susceptibility");
  }
  throw std::overflow_error(
      "fission-gas thermodynamics: lost positive susceptibility");
}
}  // namespace detail

/**
 * \brief Recover one species state from its total site fraction.
 * \param h Bubble interpolation weight, in [0,1].
 * \param c Total species site fraction (finite; never silently clipped).
 * \param va Reference atomic volume [m^3].
 * \param km Matrix parabola curvature [J/m^3].
 * \param kb Bubble parabola curvature [J/m^3].
 * \param cm Matrix equilibrium site fraction.
 * \param cb Bubble equilibrium site fraction.
 * \return State satisfying c=(1-h)*matrix_c+h*bubble_c.
 * \throws std::invalid_argument For non-finite inputs or invalid h/va/curvatures.
 * \throws std::overflow_error For a non-finite result.
 * Mathematical parabolas are defined beyond physical site-fraction bounds.
 * Physical admissibility is an application-level decision, not a clipping step.
 */
inline SpeciesState evaluate_species(double h, double c, double va, double km,
                                     double kb, double cm, double cb) {
  SpeciesState state{};
  detail::SpeciesStatus status = detail::SpeciesStatus::Ok;
  if (!detail::evaluate_species_core(h, c, va, km, kb, cm, cb, state, &status))
    detail::throw_species_error(status);
  return state;
}

namespace device {
/**
 * \brief Recover the species state without throwing or mutating output on refusal.
 * \param h Bubble weight in [0,1].
 * \param c Total species site fraction.
 * \param va Reference atomic volume.
 * \param km Matrix curvature.
 * \param kb Bubble curvature.
 * \param cm Matrix equilibrium fraction.
 * \param cb Bubble equilibrium fraction.
 * \param out Recovered state on success.
 * \return Whether inputs and computed quantities are admissible.
 */
ALOUETTE_FG_INLINE bool evaluate_species(
    double h, double c, double va, double km, double kb, double cm, double cb,
    SpeciesState& out) {
  return detail::evaluate_species_core(h, c, va, km, kb, cm, cb, out);
}
}  // namespace device
}  // namespace alouette::fission_gas

#undef ALOUETTE_FG_INLINE
#undef ALOUETTE_FG_MATH
