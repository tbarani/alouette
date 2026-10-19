// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file fission_gas_interpolation.h
 * \brief GENERATED fission-gas switching, barrier and force; do not edit.
 * \author Tommaso Barani
 *
 * The switching weight, the barrier and their partials, and the pointwise
 * force of the fission-gas model. Equations: Kim et al., Materials Theory
 * 6:7 (2022), Eqs. (7) and (8), verified against Aagesen et al. (2019),
 * Comput. Mater. Sci. 161, 35-45, Eqs. (1)-(4) and (23).
 *
 * Two conventions, both fixed by the sources and NOT free choices:
 *
 *   * the BUBBLE is the order parameter at index 0. Kim's `phi_0` is the
 *     void, the 2019 original's `b0` is the bubble, and the plan's `eta_b`
 *     is the same field. The grains follow.
 *   * the switching weight is `h = eta_b^2 / Q` with `Q` the sum of the
 *     squares of ALL the order parameters, the bubble included. The matrix
 *     weight is `1 - h`, identically.
 *
 * The barrier is
 *
 *   B = sum_i m_i (eta_i^4/4 - eta_i^2/2) + sum_{i<j} gamma_ij eta_i^2 eta_j^2 + 1/4
 *
 * with a barrier coefficient PER PHASE and an interaction coefficient per
 * pair. The plan's earlier "m g" folded the pair terms into the
 * multiplication; both sources put the barrier coefficient on the
 * single-term sum only.
 */
#pragma once
#include "fission_gas_thermodynamics.h"
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace alouette::fission_gas {
/**
 * \brief The index of the bubble order parameter.
 */
inline constexpr std::size_t kBubbleIndex = 0;

/**
 * \brief The additive constant of the barrier, Kim's Eq. (7).
 *
 * It is a convention, not physics: it drops out of every barrier derivative
 * and it shifts the barrier as a whole. It is NOT the value that makes the
 * barrier vanish at a pure phase: with a PER-PHASE barrier coefficient the
 * pure-phase barrier is 1/4 - m_i/4, which is not zero and differs from
 * phase to phase. The constant cancels the well minimum only in the
 * shared-coefficient construction, and the per-phase offset it leaves
 * behind is a real energy offset that stage 4 has to carry.
 */
inline constexpr double kBarrierConstant = 0.25;

/**
 * \brief The switching and barrier state at one point.
 *
 * The DERIVATIVES are not in this struct: they are one entry per order
 * parameter, and the model evaluates this kernel once per cell, so the
 * caller owns the buffers. A std::vector member would allocate once per
 * cell, which is a per-cell heap allocation in the innermost loop of the
 * solver.
 */
struct InterpolationState {
  double q; ///< Sum of the squared order parameters.
  double h; ///< Bubble switching weight, in [0,1] by construction.
  double barrier; ///< The barrier B, with the per-phase and per-pair weights.
};

/**
 * \brief The parabolic parameters of ONE species (gas or vacancy).
 */
struct SpeciesParameters {
  double k_matrix; ///< Matrix phase curvature [J/m^3].
  double k_bubble; ///< Bubble phase curvature [J/m^3].
  double c_matrix_eq; ///< Matrix phase equilibrium site fraction.
  double c_bubble_eq; ///< Bubble phase equilibrium site fraction.
};

/**
 * \brief The composite pointwise state: the force and the two densities.
 */
struct CompositeState {
  double q; ///< Sum of the squared order parameters.
  double h; ///< Bubble switching weight.
  double barrier; ///< The barrier B.
  double omega_matrix; ///< Species-summed grand potential of the matrix phase.
  double omega_bubble; ///< Species-summed grand potential of the bubble phase.
  double omega_density; ///< B + (1-h) omega_m + h omega_b.
  double helmholtz_density; ///< B + the species Helmholtz densities.
  SpeciesState gas; ///< The stage-1 state of the gas species.
  SpeciesState vacancy; ///< The stage-1 state of the vacancy species.
};

/**
 * \brief The switching weight, the barrier and their partials.
 *
 * The pointwise algebra of the fission-gas model, with no spatial operator
 * and no time step: this is the local kernel, and the PDE is assembled on
 * top of it.
 *
 * THE DERIVATIVE BUFFERS ARE WRITTEN, NOT ACCUMULATED. The caller's
 * `h_eta` and `dbarrier_deta` receive every entry: the single-term pass
 * ASSIGNS each index and the pair pass adds its two contributions to those
 * assigned values. A caller therefore passes UNINITIALIZED storage safely.
 * (The kernel once accumulated into `dbarrier_deta` and the model passed an
 * uninitialized stack array, so the order-parameter force carried the
 * previous cell's derivative. The stage-2 gate missed it because the gate
 * pre-zeroed its buffers and the stage-3 gates freeze the order parameters.
 * The regression is in the gate: a case that pre-fills the buffers with NaN
 * and requires the correct output.)
 *
 * \param eta The order parameters, the bubble at index 0.
 * \param count The number of order parameters, at least two.
 * \param gamma The interaction table, count x count, row major, symmetric
 *        with a zero diagonal.
 * \param barrier_coeff The barrier coefficient of each phase.
 * \param h_eta Output: the partial derivative dh/deta_k, count entries.
 * \param dbarrier_deta Output: the partial derivative dB/deta_k, count
 *        entries.
 * \return The switching and barrier state.
 * \throws std::invalid_argument For a non-finite input, fewer than two
 *         order parameters, a malformed interaction table, or Q = 0.
 * \throws std::overflow_error For a non-finite result.
 */
inline InterpolationState evaluate_interpolation(
    const double* eta, std::size_t count, const double* gamma,
    const double* barrier_coeff, double* h_eta, double* dbarrier_deta) {
  if (count < 2)
    throw std::invalid_argument(
        "fission-gas interpolation: at least two order parameters are "
        "required (the bubble and one grain)");
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(eta[i]))
      throw std::invalid_argument(
          "fission-gas interpolation: non-finite order parameter");
    if (!std::isfinite(barrier_coeff[i]))
      throw std::invalid_argument(
          "fission-gas interpolation: non-finite barrier coefficient");
  }
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(gamma[i * count + i]))
      throw std::invalid_argument(
          "fission-gas interpolation: non-finite interaction coefficient");
    if (gamma[i * count + i] != 0.0)
      throw std::invalid_argument(
          "fission-gas interpolation: the interaction table must have a zero "
          "diagonal");
    for (std::size_t j = 0; j < i; ++j) {
      if (!std::isfinite(gamma[i * count + j]))
        throw std::invalid_argument(
            "fission-gas interpolation: non-finite interaction coefficient");
      if (gamma[i * count + j] != gamma[j * count + i])
        throw std::invalid_argument(
            "fission-gas interpolation: the interaction table must be "
            "symmetric");
    }
  }
  double q = 0.0;
  for (std::size_t i = 0; i < count; ++i)
    q += eta[i] * eta[i];
  if (q == 0.0)
    throw std::invalid_argument(
        "fission-gas interpolation: Q = 0, every order parameter vanishes "
        "and the switching weight is undefined");
  InterpolationState state;
  state.q = q;
  state.h = (eta[kBubbleIndex]*eta[kBubbleIndex])/q;
  for (std::size_t k = 0; k < count; ++k)
    h_eta[k] = (k == kBubbleIndex) ? ((2*eta[kBubbleIndex]/q)*(-(eta[kBubbleIndex]*eta[kBubbleIndex])/q + 1)) : (((eta[kBubbleIndex]*eta[kBubbleIndex])/q)*(-2*eta[k]/q));
  double barrier = kBarrierConstant;
  for (std::size_t i = 0; i < count; ++i) {
    barrier += barrier_coeff[i]*(0.25*(eta[i]*eta[i]*eta[i]*eta[i]) - 0.5*(eta[i]*eta[i]));
    dbarrier_deta[i] = barrier_coeff[i]*eta[i]*((eta[i]*eta[i]) - 1);
  }
  for (std::size_t i = 0; i < count; ++i) {
    for (std::size_t j = i + 1; j < count; ++j) {
      const double interaction = gamma[i * count + j];
      barrier += (eta[i]*eta[i])*(eta[j]*eta[j])*interaction;
      dbarrier_deta[i] += 2*eta[i]*(eta[j]*eta[j])*interaction;
      dbarrier_deta[j] += 2*(eta[i]*eta[i])*eta[j]*interaction;
    }
  }
  state.barrier = barrier;
  if (!std::isfinite(state.h) || !std::isfinite(state.barrier))
    throw std::overflow_error(
        "fission-gas interpolation: non-finite result");
  for (std::size_t k = 0; k < count; ++k) {
    if (!std::isfinite(h_eta[k]))
      throw std::overflow_error(
          "fission-gas interpolation: non-finite switching derivative");
    if (!std::isfinite(dbarrier_deta[k]))
      throw std::overflow_error(
          "fission-gas interpolation: non-finite barrier derivative");
  }
  return state;
}

/**
 * \brief The pointwise force and the two energy densities.
 *
 * The force is the 2019 original's Eq. (23) reduced to the two
 * thermodynamic phases: the barrier partial plus the switching derivative
 * times the grand-potential gap, with the phase grand potentials taken at
 * FIXED chemical potential.
 *
 * \param eta The order parameters, the bubble at index 0.
 * \param count The number of order parameters, at least two.
 * \param gamma The interaction table, count x count, row major, symmetric
 *        with a zero diagonal.
 * \param barrier_coeff The barrier coefficient of each phase.
 * \param gas The parameters of the gas species.
 * \param vacancy The parameters of the vacancy species.
 * \param c_gas The gas site fraction.
 * \param c_vacancy The vacancy site fraction.
 * \param va The atomic volume [m^3].
 * \param h_eta Output: the partial derivative dh/deta_k, count entries.
 * \param dbarrier_deta Output: the partial derivative dB/deta_k, count
 *        entries.
 * \param eta_force Output: the pointwise force, count entries.
 * \return The composite pointwise state.
 * \throws std::invalid_argument For the reasons of evaluate_interpolation()
 *         and of the stage-1 species kernel.
 * \throws std::overflow_error For a non-finite result.
 */
inline CompositeState evaluate_composite(
    const double* eta, std::size_t count, const double* gamma,
    const double* barrier_coeff, const SpeciesParameters& gas,
    const SpeciesParameters& vacancy, double c_gas, double c_vacancy,
    double va, double* h_eta, double* dbarrier_deta, double* eta_force) {
  const InterpolationState state =
      evaluate_interpolation(eta, count, gamma, barrier_coeff, h_eta,
                             dbarrier_deta);
  const SpeciesState gas_state =
      evaluate_species(state.h, c_gas, va, gas.k_matrix, gas.k_bubble,
                       gas.c_matrix_eq, gas.c_bubble_eq);
  const SpeciesState vacancy_state =
      evaluate_species(state.h, c_vacancy, va, vacancy.k_matrix,
                      vacancy.k_bubble, vacancy.c_matrix_eq,
                      vacancy.c_bubble_eq);
  CompositeState result;
  result.q = state.q;
  result.h = state.h;
  result.barrier = state.barrier;
  result.omega_matrix = gas_state.matrix_omega + vacancy_state.matrix_omega;
  result.omega_bubble = gas_state.bubble_omega + vacancy_state.bubble_omega;
  const double omega_gap = (gas_state.bubble_omega - gas_state.matrix_omega)
                           + (vacancy_state.bubble_omega
                              - vacancy_state.matrix_omega);
  for (std::size_t k = 0; k < count; ++k)
    eta_force[k] = dbarrier_deta[k] + omega_gap*h_eta[k];
  result.omega_density = state.barrier + state.h*result.omega_bubble + result.omega_matrix*(1 - state.h);
  result.helmholtz_density = state.barrier + gas_state.helmholtz + vacancy_state.helmholtz;
  result.gas = gas_state;
  result.vacancy = vacancy_state;
  if (!std::isfinite(result.omega_matrix)
      || !std::isfinite(result.omega_bubble)
      || !std::isfinite(result.omega_density)
      || !std::isfinite(result.helmholtz_density))
    throw std::overflow_error(
        "fission-gas composite: non-finite energy density");
  for (std::size_t k = 0; k < count; ++k)
    if (!std::isfinite(eta_force[k]))
      throw std::overflow_error("fission-gas composite: non-finite force");
  return result;
}
}  // namespace alouette::fission_gas
