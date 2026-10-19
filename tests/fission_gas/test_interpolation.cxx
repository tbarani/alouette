// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_interpolation.cxx
 * \brief The stage-2 gate: exact fixtures, pure phases, pair counting, the
 *        force against the energy it must descend, and the refusals.
 * \author Tommaso Barani
 *
 * EVERY reference in this file is transcribed BY HAND from Kim et al.,
 * Materials Theory 6:7 (2022), Eqs. (7) and (8), as verified against
 * Aagesen et al. (2019), Comput. Mater. Sci. 161, 35-45, Eqs. (1)-(4) and
 * (23). Nothing here is generated from the same SymPy source as the kernel
 * under test: a callable that mirrors a kernel is not a test of the kernel
 * until something compares them, and the two M3 bugs that cost the most were
 * both invisible to the tests built on the implementation.
 *
 * The fixtures are ASYMMETRIC on purpose. At an all-equal order parameter
 * vector, h = 1/P whichever index is the bubble, so a wrong bubble index
 * would be invisible there.
 */
#include "fission_gas_interpolation.h"
#include "fission_gas_thermodynamics.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int checks = 0;
double worst_force_error = 0.0;
double worst_control_gap = 0.0;

void close(double actual, double expected, double tolerance, const char* name) {
  ++checks;
  const double scale = std::max({std::abs(expected), std::abs(actual), 1e-280});
  if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance * scale)
    throw std::runtime_error(std::string(name) + ": mismatch");
}

void require(bool value, const char* name) {
  ++checks;
  if (!value) throw std::runtime_error(name);
}

/// The reference switching weight, transcribed from Kim's Eq. (8).
double reference_h(const std::vector<double>& eta) {
  double q = 0.0;
  for (double value : eta) q += value * value;
  return eta[0] * eta[0] / q;
}

/// The reference switching derivative, transcribed from Kim's Eq. (8).
double reference_h_eta(const std::vector<double>& eta, std::size_t index) {
  double q = 0.0;
  for (double value : eta) q += value * value;
  if (index == 0)
    return 2.0 * eta[0] * (q - eta[0] * eta[0]) / (q * q);
  return -2.0 * eta[0] * eta[0] * eta[index] / (q * q);
}

/// The reference barrier, transcribed from Kim's Eq. (7) as the 2019
/// original writes it: the barrier coefficient multiplies the single-term
/// sum only, and the pair terms carry their own interaction coefficient.
double reference_barrier(const std::vector<double>& eta,
                         const std::vector<double>& gamma,
                         const std::vector<double>& barrier_coeff) {
  const std::size_t count = eta.size();
  double value = 0.25;
  for (std::size_t i = 0; i < count; ++i)
    value += barrier_coeff[i] *
             (std::pow(eta[i], 4) * 0.25 - std::pow(eta[i], 2) * 0.5);
  for (std::size_t i = 0; i < count; ++i)
    for (std::size_t j = i + 1; j < count; ++j)
      value += gamma[i * count + j] * eta[i] * eta[i] * eta[j] * eta[j];
  return value;
}

/// The reference barrier derivative, transcribed from the same equation.
double reference_dbarrier_deta(const std::vector<double>& eta,
                               const std::vector<double>& gamma,
                               const std::vector<double>& barrier_coeff,
                               std::size_t index) {
  const std::size_t count = eta.size();
  double sum = 0.0;
  for (std::size_t j = 0; j < count; ++j) {
    if (j == index) continue;
    sum += gamma[index * count + j] * eta[j] * eta[j];
  }
  return barrier_coeff[index] * (std::pow(eta[index], 3) - eta[index]) +
         2.0 * eta[index] * sum;
}

/// Kim's coefficients, the ones this branch uses.
constexpr double kVa = 4.09e-29;          // m^3, Aagesen et al. (2019)
constexpr double kGasCurvatureMatrix = 2.57e9;   // J/m^3, Kim (2022) Table 1
constexpr double kGasCurvatureBubble = 9.0e10;    // J/m^3
constexpr double kVacancyCurvatureMatrix = 2.57e9;
constexpr double kVacancyCurvatureBubble = 9.0e10;
constexpr double kGasEquilibriumBubble = 0.454;   // site fraction
constexpr double kVacancyEquilibriumBubble = 0.546;
/// The matrix equilibrium fractions are exp(-3 eV / k_B T), that is tiny;
/// zero is the small-concentration stand-in, as in the stage-1 fixture.
constexpr double kMatrixEquilibrium = 0.0;
/// Kim's barrier coefficient m = (6 sigma_GB)/l, with sigma_GB = 1.5 J/m^2
/// and l = 480 nm, and his interaction coefficients.
constexpr double kBarrierCoefficient = 1.875e7;   // J/m^3
constexpr double kGrainInteraction = 1.5;         // gamma_ij, grain-grain
constexpr double kBubbleInteraction = 0.922;      // gamma_0i, bubble-grain

alouette::fission_gas::SpeciesParameters gas_parameters() {
  return {kGasCurvatureMatrix, kGasCurvatureBubble, kMatrixEquilibrium,
          kGasEquilibriumBubble};
}

alouette::fission_gas::SpeciesParameters vacancy_parameters() {
  return {kVacancyCurvatureMatrix, kVacancyCurvatureBubble,
          kMatrixEquilibrium, kVacancyEquilibriumBubble};
}

/// A symmetric interaction table with the given bubble-grain and grain-grain
/// coefficients, built the way the sources build it.
std::vector<double> interaction_table(std::size_t count,
                                      double grain, double bubble) {
  std::vector<double> gamma(count * count, 0.0);
  for (std::size_t i = 0; i < count; ++i)
    for (std::size_t j = i + 1; j < count; ++j) {
      const double value = (i == 0 || j == 0) ? bubble : grain;
      gamma[i * count + j] = value;
      gamma[j * count + i] = value;
    }
  return gamma;
}

/// The pointwise Helmholtz density, assembled INDEPENDENTLY of the kernel:
/// the reference barrier plus the stage-1 species Helmholtz densities.
double reference_energy(const std::vector<double>& eta,
                        const std::vector<double>& gamma,
                        const std::vector<double>& barrier_coeff,
                        double c_gas, double c_vacancy) {
  const double h = reference_h(eta);
  const auto gas = alouette::fission_gas::evaluate_species(
      h, c_gas, kVa, kGasCurvatureMatrix, kGasCurvatureBubble,
      kMatrixEquilibrium, kGasEquilibriumBubble);
  const auto vacancy = alouette::fission_gas::evaluate_species(
      h, c_vacancy, kVa, kVacancyCurvatureMatrix, kVacancyCurvatureBubble,
      kMatrixEquilibrium, kVacancyEquilibriumBubble);
  return reference_barrier(eta, gamma, barrier_coeff) + gas.helmholtz +
         vacancy.helmholtz;
}

}  // namespace

/**
 * \brief The stage-2 gate: the switching weight, the barrier and the force.
 * \return 0 when every check passed, 1 on the first failure.
 */
int main() {
  using alouette::fission_gas::evaluate_composite;
  using alouette::fission_gas::evaluate_interpolation;
  using alouette::fission_gas::evaluate_species;
  try {
    // ---- G1: exact rational fixtures ----------------------------------
    // Fixture A: two phases, eta = (1/2, 1/3), gamma_01 = 3/10, and
    // DISTINCT per-phase barrier coefficients m = (2, 5), so a kernel that
    // used one shared coefficient would fail here.
    //   Q = 13/36, h = 9/13, h_eta = (144/169, -216/169),
    //   B = 1/4 + 2(1/64 - 1/8) + 5(1/324 - 1/18) + (3/10)(1/4)(1/9)
    //     = -2887/12960,
    //   dB/deta_0 = 2(1/8 - 1/2) + 2(1/2)(3/10)(1/9) = -43/60,
    //   dB/deta_1 = 5(1/27 - 1/3) + 2(1/3)(3/10)(1/4) = -773/540.
    {
      const std::vector<double> eta{0.5, 1.0 / 3.0};
      const std::vector<double> gamma{0.0, 0.3, 0.3, 0.0};
      const std::vector<double> coeff{2.0, 5.0};
      const auto state = evaluate_interpolation(eta, gamma, coeff);
      close(state.q, 13.0 / 36.0, 2e-14, "G1.a q");
      close(state.h, 9.0 / 13.0, 2e-14, "G1.a h");
      close(state.h_eta[0], 144.0 / 169.0, 2e-14, "G1.a h_eta_0");
      close(state.h_eta[1], -216.0 / 169.0, 2e-14, "G1.a h_eta_1");
      close(state.barrier, -2887.0 / 12960.0, 2e-14, "G1.a barrier");
      close(state.dbarrier_deta[0], -43.0 / 60.0, 2e-14, "G1.a dB_0");
      close(state.dbarrier_deta[1], -773.0 / 540.0, 2e-14, "G1.a dB_1");
      // The same quantities against the hand-transcribed reference, which is
      // the callable-versus-kernel comparison the plan asks for.
      close(state.h, reference_h(eta), 1e-15, "G1.a h against the reference");
      for (std::size_t k = 0; k < eta.size(); ++k) {
        close(state.h_eta[k], reference_h_eta(eta, k), 1e-15,
              "G1.a h_eta against the reference");
        close(state.dbarrier_deta[k], reference_dbarrier_deta(eta, gamma, coeff,
                                                              k),
              1e-15, "G1.a dB against the reference");
      }
      close(state.barrier, reference_barrier(eta, gamma, coeff), 1e-15,
            "G1.a barrier against the reference");
      std::cout << "GOLD fission_gas.h computed=" << state.h
                << " reference=" << 9.0 / 13.0 << '\n';
    }
    // Fixture B: three phases, eta = (1/2, 1/4, 1/4), gamma = (1/10, 1/5,
    // 1/2), m = (1, 2, 3).
    //   Q = 3/8, h = 2/3, h_eta = (8/9, -8/9, -8/9),
    //   B = -21/5120,
    //   dB/deta = (-57/160, -141/320, -53/80).
    {
      const std::vector<double> eta{0.5, 0.25, 0.25};
      const std::vector<double> gamma{0.0, 0.1, 0.2, 0.1, 0.0, 0.5, 0.2, 0.5,
                                       0.0};
      const std::vector<double> coeff{1.0, 2.0, 3.0};
      const auto state = evaluate_interpolation(eta, gamma, coeff);
      close(state.q, 3.0 / 8.0, 2e-14, "G1.b q");
      close(state.h, 2.0 / 3.0, 2e-14, "G1.b h");
      close(state.h_eta[0], 8.0 / 9.0, 2e-14, "G1.b h_eta_0");
      close(state.h_eta[1], -8.0 / 9.0, 2e-14, "G1.b h_eta_1");
      close(state.h_eta[2], -8.0 / 9.0, 2e-14, "G1.b h_eta_2");
      close(state.barrier, -21.0 / 5120.0, 2e-14, "G1.b barrier");
      close(state.dbarrier_deta[0], -57.0 / 160.0, 2e-14, "G1.b dB_0");
      close(state.dbarrier_deta[1], -141.0 / 320.0, 2e-14, "G1.b dB_1");
      close(state.dbarrier_deta[2], -53.0 / 80.0, 2e-14, "G1.b dB_2");
    }

    // ---- G2: the pure phases -------------------------------------------
    // A single unit order parameter gives Q = 1, h = 1 in the bubble and
    // h = 0 in a grain, no switching derivative, and no barrier derivative.
    // The FORCE vanishes there too, although the grand-potential gap does
    // not: that is what catches a force that drops the h_eta factor.
    {
      const std::vector<double> gamma = interaction_table(2, kGrainInteraction,
                                                          kBubbleInteraction);
      const std::vector<double> coeff{kBarrierCoefficient,
                                      kBarrierCoefficient};
      const auto bubble = evaluate_composite({1.0, 0.0}, gamma, coeff,
                                              gas_parameters(),
                                              vacancy_parameters(), 0.2, 0.3,
                                              kVa);
      close(bubble.h, 1.0, 0.0, "G2 bubble h");
      close(bubble.h_eta[0], 0.0, 0.0, "G2 bubble h_eta_0");
      close(bubble.h_eta[1], 0.0, 0.0, "G2 bubble h_eta_1");
      close(bubble.dbarrier_deta[0], 0.0, 0.0, "G2 bubble dB_0");
      close(bubble.dbarrier_deta[1], 0.0, 0.0, "G2 bubble dB_1");
      close(bubble.eta_force[0], 0.0, 0.0, "G2 bubble force_0");
      close(bubble.eta_force[1], 0.0, 0.0, "G2 bubble force_1");
      const double expected_barrier =
          0.25 + kBarrierCoefficient * (0.25 - 0.5);
      close(bubble.barrier, expected_barrier, 2e-15, "G2 bubble barrier");
      const auto grain = evaluate_composite({0.0, 1.0}, gamma, coeff,
                                            gas_parameters(),
                                            vacancy_parameters(), 0.2, 0.3,
                                            kVa);
      close(grain.h, 0.0, 0.0, "G2 grain h");
      close(grain.eta_force[0], 0.0, 0.0, "G2 grain force_0");
      close(grain.eta_force[1], 0.0, 0.0, "G2 grain force_1");
    }

    // ---- G3: the pair-counting anchor ----------------------------------
    // The pure phases cannot count pairs: a pair needs two nonzero order
    // parameters. At eta = (1,1,1) with three DIFFERENT interaction
    // coefficients, B = 1/10 and dB/deta_0 = 3/5. Double counting the pairs
    // would give B = 7/10 and dB/deta_0 = 6/5.
    {
      const std::vector<double> eta{1.0, 1.0, 1.0};
      const std::vector<double> gamma{0.0, 0.1, 0.2, 0.1, 0.0, 0.3, 0.2, 0.3,
                                       0.0};
      const std::vector<double> coeff{1.0, 1.0, 1.0};
      const auto state = evaluate_interpolation(eta, gamma, coeff);
      close(state.barrier, 0.1, 2e-14, "G3 barrier");
      close(state.dbarrier_deta[0], 0.6, 2e-14, "G3 dB_0");
      close(state.dbarrier_deta[1], 0.8, 2e-14, "G3 dB_1");
      close(state.dbarrier_deta[2], 1.0, 2e-14, "G3 dB_2");
    }

    // ---- G4: homogeneity and finite-difference sweeps ------------------
    // h is homogeneous of degree zero in the order parameters, so the
    // weighted sum of its partials vanishes exactly.
    {
      const std::vector<double> eta{0.5, 0.3, 0.7, -0.2};
      const std::vector<double> gamma = interaction_table(4, kGrainInteraction,
                                                          kBubbleInteraction);
      const std::vector<double> coeff(4, kBarrierCoefficient);
      const auto state = evaluate_interpolation(eta, gamma, coeff);
      double weighted = 0.0;
      double scale = 0.0;
      for (std::size_t k = 0; k < eta.size(); ++k) {
        weighted += eta[k] * state.h_eta[k];
        scale += std::abs(eta[k] * state.h_eta[k]);
      }
      // The identity holds to the cancellation of the sum, not to the last
      // bit: the scale is the sum of the absolute contributions.
      require(std::abs(weighted) <= 1e-14 * scale, "G4 homogeneity");
      // The finite-difference sweep of both derivative families.
      for (std::size_t k = 0; k < eta.size(); ++k) {
        double best_h = 1.0;
        double best_b = 1.0;
        for (double eps : {1e-4, 1e-5, 1e-6}) {
          std::vector<double> plus = eta;
          std::vector<double> minus = eta;
          plus[k] += eps;
          minus[k] -= eps;
          const auto up = evaluate_interpolation(plus, gamma, coeff);
          const auto down = evaluate_interpolation(minus, gamma, coeff);
          const double h_derivative = (up.h - down.h) / (2.0 * eps);
          const double b_derivative =
              (up.barrier - down.barrier) / (2.0 * eps);
          const double h_scale = std::max(std::abs(state.h_eta[k]), 1e-12);
          const double b_scale = std::max(std::abs(state.dbarrier_deta[k]),
                                          1e-12);
          // The difference over the magnitude scale, NOT a ratio against
          // one: the derivatives carry signs, and a signed ratio against
          // one reads a negative derivative as a 100% error.
          best_h = std::min(best_h,
                            std::abs(h_derivative - state.h_eta[k]) / h_scale);
          best_b = std::min(
              best_b, std::abs(b_derivative - state.dbarrier_deta[k]) / b_scale);
        }
        require(best_h < 1e-7, "G4 finite-difference h_eta");
        require(best_b < 1e-7, "G4 finite-difference dB/deta");
      }
    }

    // ---- G5: the force against the energy it must descend --------------
    // The measured thing is a force; the reference is the derivative of the
    // energy it must dissipate, assembled independently above.
    {
      const std::vector<double> eta{0.45, 0.6, 0.35};
      const std::vector<double> gamma = interaction_table(3, kGrainInteraction,
                                                          kBubbleInteraction);
      const std::vector<double> coeff(3, kBarrierCoefficient);
      const double c_gas = 0.12;
      const double c_vacancy = 0.21;
      const auto state = evaluate_composite(eta, gamma, coeff,
                                            gas_parameters(),
                                            vacancy_parameters(), c_gas,
                                            c_vacancy, kVa);
      for (std::size_t k = 0; k < eta.size(); ++k) {
        double best = 1.0;
        for (double eps : {1e-4, 1e-5, 1e-6}) {
          std::vector<double> plus = eta;
          std::vector<double> minus = eta;
          plus[k] += eps;
          minus[k] -= eps;
          const double up = reference_energy(plus, gamma, coeff, c_gas,
                                             c_vacancy);
          const double down = reference_energy(minus, gamma, coeff, c_gas,
                                               c_vacancy);
          const double derivative = (up - down) / (2.0 * eps);
          const double scale = std::max(std::abs(derivative),
                                        std::abs(state.eta_force[k]));
          best = std::min(best, std::abs(derivative - state.eta_force[k]) /
                                   std::max(scale, 1e-280));
        }
        worst_force_error = std::max(worst_force_error, best);
        require(best < 1e-6, "G5 force against the energy derivative");
      }
    }

    // ---- G6: the negative control --------------------------------------
    // The WRONG force is the fixed-c derivative of the composed grand
    // potential, which carries the spurious term -sum_s (c_s/va) mu_h,s.
    // The control quantifies it: the gap must be the predicted one, not
    // merely different.
    {
      const std::vector<double> eta{0.45, 0.6, 0.35};
      const std::vector<double> gamma = interaction_table(3, kGrainInteraction,
                                                          kBubbleInteraction);
      const std::vector<double> coeff(3, kBarrierCoefficient);
      const double c_gas = 0.12;
      const double c_vacancy = 0.21;
      const auto state = evaluate_composite(eta, gamma, coeff,
                                            gas_parameters(),
                                            vacancy_parameters(), c_gas,
                                            c_vacancy, kVa);
      const double spurious = (c_gas * state.gas.mu_h / kVa) +
                              (c_vacancy * state.vacancy.mu_h / kVa);
      for (std::size_t k = 0; k < eta.size(); ++k) {
        const double wrong = state.dbarrier_deta[k] +
                             state.h_eta[k] *
                                 ((state.omega_bubble - state.omega_matrix) -
                                  spurious);
        const double gap = state.eta_force[k] - wrong;
        close(gap, state.h_eta[k] * spurious, 1e-9, "G6 predicted gap");
        worst_control_gap = std::max(worst_control_gap, std::abs(gap));
      }
      require(worst_control_gap > 1e-6,
              "G6 the wrong route must differ from the kernel");
    }

    // ---- G7: the species structure --------------------------------------
    // Each species is evaluated at its OWN chemical potential. A kernel that
    // shared one mu between the species would give a different gap.
    {
      const std::vector<double> eta{0.45, 0.6, 0.35};
      const std::vector<double> gamma = interaction_table(3, kGrainInteraction,
                                                          kBubbleInteraction);
      const std::vector<double> coeff(3, kBarrierCoefficient);
      const double c_gas = 0.12;
      const double c_vacancy = 0.21;
      const auto state = evaluate_composite(eta, gamma, coeff,
                                            gas_parameters(),
                                            vacancy_parameters(), c_gas,
                                            c_vacancy, kVa);
      const auto gas = evaluate_species(state.h, c_gas, kVa,
                                         kGasCurvatureMatrix,
                                         kGasCurvatureBubble,
                                         kMatrixEquilibrium,
                                         kGasEquilibriumBubble);
      const auto vacancy = evaluate_species(state.h, c_vacancy, kVa,
                                            kVacancyCurvatureMatrix,
                                            kVacancyCurvatureBubble,
                                            kMatrixEquilibrium,
                                            kVacancyEquilibriumBubble);
      close(state.omega_matrix, gas.matrix_omega + vacancy.matrix_omega, 1e-12,
            "G7 omega_matrix");
      close(state.omega_bubble, gas.bubble_omega + vacancy.bubble_omega, 1e-12,
            "G7 omega_bubble");
      require(state.gas.mu != state.vacancy.mu,
              "G7 the two species carry their own chemical potential");
      // The swapped wiring, as a positive control on the discrimination.
      const double gap = state.omega_bubble - state.omega_matrix;
      const double swapped = (gas.bubble_omega - gas.matrix_omega) +
                             (vacancy.matrix_omega - vacancy.bubble_omega);
      require(std::abs(gap - swapped) > 1e-9,
              "G7 a swapped species wiring must change the gap");
    }

    // ---- G8: the composite Legendre identity and the mu = 0 canary ------
    {
      const std::vector<double> eta{0.45, 0.6, 0.35};
      const std::vector<double> gamma = interaction_table(3, kGrainInteraction,
                                                          kBubbleInteraction);
      const std::vector<double> coeff(3, kBarrierCoefficient);
      const double c_gas = 0.12;
      const double c_vacancy = 0.21;
      const auto state = evaluate_composite(eta, gamma, coeff,
                                            gas_parameters(),
                                            vacancy_parameters(), c_gas,
                                            c_vacancy, kVa);
      close(state.helmholtz_density - state.omega_density,
            (state.gas.mu * c_gas + state.vacancy.mu * c_vacancy) / kVa, 1e-12,
            "G8 Legendre identity");
      // With no energy offsets, the grand-potential gap vanishes exactly at
      // mu = 0, whatever the switching weight is. That is the canary for
      // the offsets question. The chemical potential is zero when the site
      // fraction is the mixture's equilibrium value, c_eq = (1-h) c_m + h c_b.
      const double h_mix = reference_h(eta);
      const auto zero_mu = evaluate_composite(
          eta, gamma, coeff, gas_parameters(), vacancy_parameters(),
          h_mix * kGasEquilibriumBubble, h_mix * kVacancyEquilibriumBubble,
          kVa);
      close(zero_mu.gas.mu, 0.0, 1e-14, "G8 mu = 0 gas");
      close(zero_mu.vacancy.mu, 0.0, 1e-14, "G8 mu = 0 vacancy");
      close(zero_mu.omega_bubble - zero_mu.omega_matrix, 0.0, 1e-14,
            "G8 mu = 0 gap");
      for (std::size_t k = 0; k < eta.size(); ++k)
        close(zero_mu.eta_force[k], zero_mu.dbarrier_deta[k], 1e-14,
              "G8 mu = 0 force");
    }

    // ---- G9: the refusals ----------------------------------------------
    {
      const std::vector<double> gamma = interaction_table(2, kGrainInteraction,
                                                          kBubbleInteraction);
      const std::vector<double> coeff(2, kBarrierCoefficient);
      bool refused = false;
      try {
        (void)evaluate_interpolation({0.0, 0.0}, gamma, coeff);
      } catch (const std::invalid_argument& error) {
        refused = std::string(error.what()).find("Q = 0") != std::string::npos;
      }
      require(refused, "G9 Q = 0 refused by name");
      // The refusal is EXACTLY zero, not a threshold: order parameters of
      // 1e-150 square to 1e-300, which is still a number, and they are not
      // refused; 1e-200 squares to zero and is.
      const auto tiny = evaluate_interpolation({1e-150, 2e-150}, gamma, coeff);
      require(std::isfinite(tiny.h), "G9 subnormal order parameters allowed");
      refused = false;
      try {
        (void)evaluate_interpolation({1e-200, 2e-200}, gamma, coeff);
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      require(refused, "G9 underflowed Q refused");
      // A non-finite order parameter, a malformed table, a bad size.
      for (int bad = 0; bad < 3; ++bad) {
        bool caught = false;
        try {
          std::vector<double> eta{0.5, 0.5};
          std::vector<double> local = gamma;
          if (bad == 0) eta[1] = std::numeric_limits<double>::quiet_NaN();
          if (bad == 1) local[1] = 0.4;   // asymmetric
          if (bad == 2) local[0] = 0.7;   // nonzero diagonal
          (void)evaluate_interpolation(eta, local, coeff);
        } catch (const std::invalid_argument&) {
          caught = true;
        }
        require(caught, "G9 malformed input refused");
      }
      bool caught = false;
      try {
        (void)evaluate_interpolation({0.5}, gamma, coeff);
      } catch (const std::invalid_argument&) {
        caught = true;
      }
      require(caught, "G9 a single order parameter refused");    }

    std::cout << "GOLD fission_gas.max_force_error=" << worst_force_error
              << " control_gap=" << worst_control_gap << " checks=" << checks
              << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
