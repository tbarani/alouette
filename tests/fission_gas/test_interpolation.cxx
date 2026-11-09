// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_interpolation.cxx
 * \brief The stage-2 check: exact fixtures, pure phases, pair counting, the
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

/// The reference barrier, transcribed from the 2019 original's Eq. (1) as
/// Kim's Eq. (7) reproduces it:
///
///   B = m [ sum_i (eta_i^4/4 - eta_i^2/2)
///           + sum_{i<j} gamma_ij eta_i^2 eta_j^2 + 1/4 ].
///
/// ONE scalar m multiplies the WHOLE bracket, pair terms and 1/4 included.
/// The stage-2 revision that moved the pair terms outside m and gave every
/// phase its own coefficient was a misreading of both papers; the evidence
/// is docs/DESIGN_STAGE4_INTERFACE.md.
double reference_barrier(const std::vector<double>& eta,
                         const std::vector<double>& gamma,
                         double barrier_coeff) {
  const std::size_t count = eta.size();
  double inner = 0.25;
  for (std::size_t i = 0; i < count; ++i)
    inner += std::pow(eta[i], 4) * 0.25 - std::pow(eta[i], 2) * 0.5;
  for (std::size_t i = 0; i < count; ++i)
    for (std::size_t j = i + 1; j < count; ++j)
      inner += gamma[i * count + j] * eta[i] * eta[i] * eta[j] * eta[j];
  return barrier_coeff * inner;
}

/// The reference barrier derivative, from the 2019 Eq. (23) as printed:
/// dB/deta_k = m (eta_k^3 - eta_k + 2 eta_k sum_{j != k} gamma_kj eta_j^2).
double reference_dbarrier_deta(const std::vector<double>& eta,
                               const std::vector<double>& gamma,
                               double barrier_coeff,
                               std::size_t index) {
  const std::size_t count = eta.size();
  double sum = 0.0;
  for (std::size_t j = 0; j < count; ++j) {
    if (j == index) continue;
    sum += gamma[index * count + j] * eta[j] * eta[j];
  }
  return barrier_coeff *
         (std::pow(eta[index], 3) - eta[index] + 2.0 * eta[index] * sum);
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

/// The pointwise Helmholtz density, assembled independently of the STAGE-2
/// kernel: the reference barrier is hand-written here, and the species
/// Helmholtz densities come from the stage-1 kernel, which is checked
/// separately against hand-written parabolas and the Legendre identity.
/// (Re-transcribing the thermodynamics here would be a SECOND copy of it,
/// and two copies are two chances to disagree.)
double reference_energy(const std::vector<double>& eta,
                        const std::vector<double>& gamma,
                        double barrier_coeff,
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

/// The pointwise result with the derivative buffers owned by the caller.
///
/// The generated kernel writes its derivatives into the caller's buffers, so
/// that the model can call it once per cell without a heap allocation in the
/// innermost loop. The test wraps it in vectors and keeps the call sites
/// readable.
struct PointState {
  alouette::fission_gas::InterpolationState state;
  std::vector<double> h_eta;
  std::vector<double> dbarrier_deta;
};

/// The composite pointwise result, with the caller's buffers.
struct CompositePoint {
  alouette::fission_gas::CompositeState state;
  std::vector<double> h_eta;
  std::vector<double> dbarrier_deta;
  std::vector<double> eta_force;
};

PointState evaluate(const std::vector<double>& eta,
                    const std::vector<double>& gamma,
                    double barrier_coeff) {
  PointState out;
  out.h_eta.assign(eta.size(), 0.0);
  out.dbarrier_deta.assign(eta.size(), 0.0);
  out.state = alouette::fission_gas::evaluate_interpolation(
      eta.data(), eta.size(), gamma.data(), barrier_coeff,
      out.h_eta.data(), out.dbarrier_deta.data());
  return out;
}

CompositePoint evaluate(const std::vector<double>& eta,
                        const std::vector<double>& gamma,
                        double barrier_coeff,
                        double c_gas, double c_vacancy) {
  CompositePoint out;
  out.h_eta.assign(eta.size(), 0.0);
  out.dbarrier_deta.assign(eta.size(), 0.0);
  out.eta_force.assign(eta.size(), 0.0);
  out.state = alouette::fission_gas::evaluate_composite(
      eta.data(), eta.size(), gamma.data(), barrier_coeff,
      gas_parameters(), vacancy_parameters(), c_gas, c_vacancy, kVa,
      out.h_eta.data(), out.dbarrier_deta.data(), out.eta_force.data());
  return out;
}

}  // namespace

/**
 * \brief The stage-2 check: the switching weight, the barrier and the force.
 * \return 0 when every check passed, 1 on the first failure.
 */
int main() {
  using alouette::fission_gas::evaluate_composite;
  using alouette::fission_gas::evaluate_interpolation;
  using alouette::fission_gas::evaluate_species;
  try {
    // ---- G1: exact rational fixtures ----------------------------------
    // Fixture A: two phases, eta = (1/2, 1/3), gamma_01 = 3/10, and ONE
    // scalar barrier coefficient m = 2. The pair term carries m too, so a
    // kernel that moved it outside m would fail here.
    //   Q = 13/36, h = 9/13, h_eta = (144/169, -216/169),
    //   B = 2 [ 1/4 + (1/64 - 1/8) + (1/324 - 1/18) + (3/10)(1/4)(1/9) ]
    //     = 2501/12960,
    //   dB/deta_0 = 2 (1/8 - 1/2 + 2(1/2)(3/10)(1/9)) = -41/60,
    //   dB/deta_1 = 2 (1/27 - 1/3 + 2(1/3)(3/10)(1/4)) = -133/270.
    {
      const std::vector<double> eta{0.5, 1.0 / 3.0};
      const std::vector<double> gamma{0.0, 0.3, 0.3, 0.0};
      const double coeff = 2.0;
      const auto point = evaluate(eta, gamma, coeff);
      close(point.state.q, 13.0 / 36.0, 2e-14, "G1.a q");
      close(point.state.h, 9.0 / 13.0, 2e-14, "G1.a h");
      close(point.h_eta[0], 144.0 / 169.0, 2e-14, "G1.a h_eta_0");
      close(point.h_eta[1], -216.0 / 169.0, 2e-14, "G1.a h_eta_1");
      close(point.state.barrier, 2501.0 / 12960.0, 2e-14, "G1.a barrier");
      close(point.dbarrier_deta[0], -41.0 / 60.0, 2e-14, "G1.a dB_0");
      close(point.dbarrier_deta[1], -133.0 / 270.0, 2e-14, "G1.a dB_1");
      // The same quantities against the hand-transcribed reference, which is
      // the callable-versus-kernel comparison the plan asks for.
      close(point.state.h, reference_h(eta), 1e-15,
            "G1.a h against the reference");
      for (std::size_t k = 0; k < eta.size(); ++k) {
        close(point.h_eta[k], reference_h_eta(eta, k), 1e-15,
              "G1.a h_eta against the reference");
        close(point.dbarrier_deta[k],
              reference_dbarrier_deta(eta, gamma, coeff, k), 1e-15,
              "G1.a dB against the reference");
      }
      close(point.state.barrier, reference_barrier(eta, gamma, coeff), 1e-15,
            "G1.a barrier against the reference");
      std::cout << "GOLD fission_gas.h computed=" << point.state.h
                << " reference=" << 9.0 / 13.0 << '\n';
    }
    // Fixture B: three phases, eta = (1/2, 1/4, 1/4), gamma = (1/10, 1/5,
    // 1/2), and the same scalar m = 2.
    //   Q = 3/8, h = 2/3, h_eta = (8/9, -8/9, -8/9),
    //   B = 2 [ 1/4 + (1/64 - 1/8) + 2(1/1024 - 1/32)
    //           + 1/640 + 1/320 + 1/512 ] = 111/640,
    //   dB/deta = 2 (-57/160, -33/160, -31/160); the table is asymmetric
    //   (gamma_01 = 1/10, gamma_02 = 1/5), so the two grains' derivatives
    //   differ.
    {
      const std::vector<double> eta{0.5, 0.25, 0.25};
      const std::vector<double> gamma{0.0, 0.1, 0.2, 0.1, 0.0, 0.5, 0.2, 0.5,
                                       0.0};
      const double coeff = 2.0;
      const auto point = evaluate(eta, gamma, coeff);
      close(point.state.q, 3.0 / 8.0, 2e-14, "G1.b q");
      close(point.state.h, 2.0 / 3.0, 2e-14, "G1.b h");
      close(point.h_eta[0], 8.0 / 9.0, 2e-14, "G1.b h_eta_0");
      close(point.h_eta[1], -8.0 / 9.0, 2e-14, "G1.b h_eta_1");
      close(point.h_eta[2], -8.0 / 9.0, 2e-14, "G1.b h_eta_2");
      close(point.state.barrier, 111.0 / 640.0, 2e-14, "G1.b barrier");
      close(point.dbarrier_deta[0], -57.0 / 80.0, 2e-14, "G1.b dB_0");
      close(point.dbarrier_deta[1], -33.0 / 80.0, 2e-14, "G1.b dB_1");
      close(point.dbarrier_deta[2], -31.0 / 80.0, 2e-14, "G1.b dB_2");
    }

    // ---- G1b: the derivative buffers are WRITTEN, not accumulated -------
    // The kernel once accumulated into dbarrier_deta, and the model passed
    // an UNINITIALIZED stack array, so the order-parameter force carried
    // the previous cell's derivative. This check missed it, because it
    // pre-zeroed its buffers and the stage-3 checks freeze the order
    // parameters. The regression pre-fills them with NaN: a kernel that
    // accumulates produces a non-finite result and refuses, a kernel that
    // writes produces the correct numbers.
    {
      const std::vector<double> eta{0.5, 1.0 / 3.0};
      const std::vector<double> gamma{0.0, 0.3, 0.3, 0.0};
      const double coeff = 2.0;
      const double nan = std::numeric_limits<double>::quiet_NaN();
      std::vector<double> h_eta(2, nan);
      std::vector<double> dbarrier(2, nan);
      const auto state = evaluate_interpolation(eta.data(), eta.size(),
                                                 gamma.data(), coeff,
                                                 h_eta.data(), dbarrier.data());
      close(h_eta[0], 144.0 / 169.0, 2e-14, "G1b h_eta_0 written");
      close(h_eta[1], -216.0 / 169.0, 2e-14, "G1b h_eta_1 written");
      close(dbarrier[0], -41.0 / 60.0, 2e-14, "G1b dB_0 written");
      close(dbarrier[1], -133.0 / 270.0, 2e-14, "G1b dB_1 written");
      close(state.barrier, 2501.0 / 12960.0, 2e-14, "G1b barrier");
      // The COMPOSITE kernel's outputs too. Every other call site in this
      // check goes through helpers that PRE-ZERO their buffers, so an
      // accumulate regression in the composite's force would pass this check
      // and surface only in the stage-3 assembly check, a different binary.
      // The NaN prefill turns it into a same-check failure.
      {
        std::vector<double> h_nan(2, nan);
        std::vector<double> db_nan(2, nan);
        std::vector<double> force_nan(2, nan);
        evaluate_composite(eta.data(), eta.size(), gamma.data(), coeff,
                           gas_parameters(), vacancy_parameters(), 0.2, 0.3,
                           kVa, h_nan.data(), db_nan.data(),
                           force_nan.data());
        std::vector<double> h_zero(2, 0.0);
        std::vector<double> db_zero(2, 0.0);
        std::vector<double> force_zero(2, 0.0);
        evaluate_composite(eta.data(), eta.size(), gamma.data(), coeff,
                           gas_parameters(), vacancy_parameters(), 0.2, 0.3,
                           kVa, h_zero.data(), db_zero.data(),
                           force_zero.data());
        for (std::size_t k = 0; k < 2; ++k) {
          require(std::isfinite(h_nan[k]) && std::isfinite(db_nan[k]) &&
                      std::isfinite(force_nan[k]),
                  "G1b the composite writes its outputs (NaN prefill)");
          require(h_nan[k] == h_zero[k] && db_nan[k] == db_zero[k] &&
                      force_nan[k] == force_zero[k],
                  "G1b the NaN-prefilled composite equals the zeroed one");
        }
      }
    }

    // ---- G2: the pure phases -------------------------------------------
    // A single unit order parameter gives Q = 1, h = 1 in the bubble and
    // h = 0 in a grain, no switching derivative, and no barrier derivative.
    // The FORCE vanishes there too, although the grand-potential gap does
    // not: that is what catches a force that drops the h_eta factor.
    //
    // The BARRIER is zero as well, and that is a SOURCE pin: with the
    // scalar m of Eq. (1), m multiplies the 1/4 too, so the bracket at a
    // pure phase is 1/4 + (1/4 - 1/2) = 0 for EVERY interaction table.
    // The stage-2 revision read m as per-phase and the 1/4 as outside m,
    // which left 1/4 - m_i/4; that is wrong, and these assertions are its
    // replacement.
    {
      const std::vector<double> gamma = interaction_table(2, kGrainInteraction,
                                                          kBubbleInteraction);
      const auto bubble = evaluate(std::vector<double>{1.0, 0.0}, gamma,
                                   kBarrierCoefficient, 0.2, 0.3);
      close(bubble.state.h, 1.0, 0.0, "G2 bubble h");
      close(bubble.h_eta[0], 0.0, 0.0, "G2 bubble h_eta_0");
      close(bubble.h_eta[1], 0.0, 0.0, "G2 bubble h_eta_1");
      close(bubble.dbarrier_deta[0], 0.0, 0.0, "G2 bubble dB_0");
      close(bubble.dbarrier_deta[1], 0.0, 0.0, "G2 bubble dB_1");
      close(bubble.eta_force[0], 0.0, 0.0, "G2 bubble force_0");
      close(bubble.eta_force[1], 0.0, 0.0, "G2 bubble force_1");
      close(bubble.state.barrier, 0.0, 0.0, "G2 bubble barrier is zero");
      const auto grain = evaluate(std::vector<double>{0.0, 1.0}, gamma,
                                  kBarrierCoefficient, 0.2, 0.3);
      close(grain.state.h, 0.0, 0.0, "G2 grain h");
      close(grain.dbarrier_deta[0], 0.0, 0.0, "G2 grain dB_0");
      close(grain.dbarrier_deta[1], 0.0, 0.0, "G2 grain dB_1");
      close(grain.eta_force[0], 0.0, 0.0, "G2 grain force_0");
      close(grain.eta_force[1], 0.0, 0.0, "G2 grain force_1");
      close(grain.state.barrier, 0.0, 0.0, "G2 grain barrier is zero");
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
      const double coeff = 1.0;
      const auto point = evaluate(eta, gamma, coeff);
      close(point.state.barrier, 0.1, 2e-14, "G3 barrier");
      close(point.dbarrier_deta[0], 0.6, 2e-14, "G3 dB_0");
      close(point.dbarrier_deta[1], 0.8, 2e-14, "G3 dB_1");
      close(point.dbarrier_deta[2], 1.0, 2e-14, "G3 dB_2");
    }

    // ---- G4: homogeneity and finite-difference sweeps ------------------
    // h is homogeneous of degree zero in the order parameters, so the
    // weighted sum of its partials vanishes exactly.
    {
      const std::vector<double> eta{0.5, 0.3, 0.7, -0.2};
      const std::vector<double> gamma = interaction_table(4, kGrainInteraction,
                                                          kBubbleInteraction);
      const double coeff = kBarrierCoefficient;
      const auto point = evaluate(eta, gamma, coeff);
      double weighted = 0.0;
      double scale = 0.0;
      for (std::size_t k = 0; k < eta.size(); ++k) {
        weighted += eta[k] * point.h_eta[k];
        scale += std::abs(eta[k] * point.h_eta[k]);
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
          const auto up = evaluate(plus, gamma, coeff);
          const auto down = evaluate(minus, gamma, coeff);
          const double h_derivative =
              (up.state.h - down.state.h) / (2.0 * eps);
          const double b_derivative =
              (up.state.barrier - down.state.barrier) / (2.0 * eps);
          const double h_scale = std::max(std::abs(point.h_eta[k]), 1e-12);
          const double b_scale =
              std::max(std::abs(point.dbarrier_deta[k]), 1e-12);
          // The difference over the magnitude scale, NOT a ratio against
          // one: the derivatives carry signs, and a signed ratio against
          // one reads a negative derivative as a 100% error.
          best_h = std::min(best_h,
                            std::abs(h_derivative - point.h_eta[k]) / h_scale);
          best_b = std::min(
              best_b, std::abs(b_derivative - point.dbarrier_deta[k]) / b_scale);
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
      const double coeff = kBarrierCoefficient;
      const double c_gas = 0.12;
      const double c_vacancy = 0.21;
      const auto point = evaluate(eta, gamma, coeff, c_gas, c_vacancy);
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
                                        std::abs(point.eta_force[k]));
          best = std::min(best, std::abs(derivative - point.eta_force[k]) /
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
      const double coeff = kBarrierCoefficient;
      const double c_gas = 0.12;
      const double c_vacancy = 0.21;
      const auto point = evaluate(eta, gamma, coeff, c_gas, c_vacancy);
      // The spurious term is PREDICTED, not read from the kernel. The
      // kernel's own `mu_h` would make the comparison a tautology: `mu_h`
      // cancels out of both sides, so a wrong `mu_h` would pass this check.
      // The prediction differentiates the chemical potential in h at fixed
      // c -- the DEFINITION of mu_h, but through the mu assembly rather than
      // through the derivative machinery.
      const double eps_h = 1e-6;
      const double h_mix = reference_h(eta);
      const double mu_h_gas =
          (evaluate_species(h_mix + eps_h, c_gas, kVa, kGasCurvatureMatrix,
                            kGasCurvatureBubble, kMatrixEquilibrium,
                            kGasEquilibriumBubble)
               .mu -
           evaluate_species(h_mix - eps_h, c_gas, kVa, kGasCurvatureMatrix,
                            kGasCurvatureBubble, kMatrixEquilibrium,
                            kGasEquilibriumBubble)
               .mu) /
          (2.0 * eps_h);
      const double mu_h_vacancy =
          (evaluate_species(h_mix + eps_h, c_vacancy, kVa,
                            kVacancyCurvatureMatrix,
                            kVacancyCurvatureBubble, kMatrixEquilibrium,
                            kVacancyEquilibriumBubble)
               .mu -
           evaluate_species(h_mix - eps_h, c_vacancy, kVa,
                            kVacancyCurvatureMatrix,
                            kVacancyCurvatureBubble, kMatrixEquilibrium,
                            kVacancyEquilibriumBubble)
               .mu) /
          (2.0 * eps_h);
      const double spurious =
          (c_gas * mu_h_gas + c_vacancy * mu_h_vacancy) / kVa;
      for (std::size_t k = 0; k < eta.size(); ++k) {
        const double wrong = point.dbarrier_deta[k] +
                             point.h_eta[k] *
                                 ((point.state.omega_bubble -
                                   point.state.omega_matrix) -
                                  spurious);
        const double gap = point.eta_force[k] - wrong;
        // The tolerance is the finite-difference accuracy of the
        // PREDICTION, not a slack in the comparison.
        close(gap, point.h_eta[k] * spurious, 1e-6, "G6 predicted gap");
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
      const double coeff = kBarrierCoefficient;
      const double c_gas = 0.12;
      const double c_vacancy = 0.21;
      const auto point = evaluate(eta, gamma, coeff, c_gas, c_vacancy);
      const auto gas = evaluate_species(point.state.h, c_gas, kVa,
                                         kGasCurvatureMatrix,
                                         kGasCurvatureBubble,
                                         kMatrixEquilibrium,
                                         kGasEquilibriumBubble);
      const auto vacancy = evaluate_species(point.state.h, c_vacancy, kVa,
                                            kVacancyCurvatureMatrix,
                                            kVacancyCurvatureBubble,
                                            kMatrixEquilibrium,
                                            kVacancyEquilibriumBubble);
      close(point.state.omega_matrix, gas.matrix_omega + vacancy.matrix_omega, 1e-12,
            "G7 omega_matrix");
      close(point.state.omega_bubble, gas.bubble_omega + vacancy.bubble_omega, 1e-12,
            "G7 omega_bubble");
      require(point.state.gas.mu != point.state.vacancy.mu,
              "G7 the two species carry their own chemical potential");
      // The swapped wiring, as a positive control on the discrimination.
      const double gap = point.state.omega_bubble - point.state.omega_matrix;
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
      const double coeff = kBarrierCoefficient;
      const double c_gas = 0.12;
      const double c_vacancy = 0.21;
      const auto point = evaluate(eta, gamma, coeff, c_gas, c_vacancy);
      close(point.state.helmholtz_density - point.state.omega_density,
            (point.state.gas.mu * c_gas + point.state.vacancy.mu * c_vacancy) / kVa, 1e-12,
            "G8 Legendre identity");
      // With no energy offsets, the grand-potential gap vanishes exactly at
      // mu = 0, whatever the switching weight is. That is the canary for
      // the offsets question. The chemical potential is zero when the site
      // fraction is the mixture's equilibrium value, c_eq = (1-h) c_m + h c_b.
      const double h_mix = reference_h(eta);
      const auto zero_mu =
          evaluate(eta, gamma, coeff, h_mix * kGasEquilibriumBubble,
                   h_mix * kVacancyEquilibriumBubble);
      // The canary is a CANCELLATION, and its tolerance is the
      // cancellation's own condition number: mu = Va (c - c_eq)/H, and the
      // two terms are of order 0.45 while their difference is their
      // roundoff, so the relative accuracy of mu is set by 1/eps times the
      // cancellation, not by eps. An exact-zero assertion would be
      // optimizer-dependent (the same code passes unoptimized and fails at
      // -O3), and a relative tolerance against a zero reference would be
      // decorative.
      const double mu_scale = kVa * std::abs(zero_mu.state.h *
                                            kGasEquilibriumBubble) /
                             (1.0 / kGasCurvatureMatrix);
      require(std::abs(zero_mu.state.gas.mu) <= 1e-7 * mu_scale,
              "G8 mu = 0 gas");
      require(std::abs(zero_mu.state.vacancy.mu) <= 1e-7 * mu_scale,
              "G8 mu = 0 vacancy");
      // With no offsets the grand-potential gap vanishes at mu = 0. Its
      // scale is the magnitude of the TERMS that produce it, evaluated at
      // the chemical potential the kernel actually returned: the gap is
      // linear in mu, so a mu that is not exactly zero (it is the roundoff
      // of a cancellation) shows up in the gap scaled by the omegas' own
      // size. Taking the scale from the omegas themselves would give zero
      // here, since they are zero here.
      const double gap_scale =
          std::abs(zero_mu.state.gas.mu) *
              std::abs(kGasEquilibriumBubble - kMatrixEquilibrium) / kVa +
          std::abs(zero_mu.state.vacancy.mu) *
              std::abs(kVacancyEquilibriumBubble - kMatrixEquilibrium) / kVa;
      // The gap carries NO constant part: with no offsets it is linear in
      // mu, so it must be proportional to the mu the kernel returned.
      // A gap with a constant part (the phase energy offsets the plan
      // ruled out) would show up here as a gap much larger than the mu
      // explains.
      require(std::abs(zero_mu.state.omega_bubble -
                       zero_mu.state.omega_matrix) <=
                  4.0 * std::max(gap_scale, 1e-280),
              "G8 mu = 0 gap");
      // The force equals the barrier derivative at mu = 0, but the state
      // is on the mu = 0 manifold only to the canary's condition number:
      // the residual is h_eta (omega_b - omega_m) at the roundoff-level mu
      // the two lines above allow, and with m multiplying the pair term the
      // old 1e-14 relative bound sits below that arithmetic floor. The
      // bound below is the canary's own accuracy, not a slack: a force that
      // dropped the h_eta factor or used a wrong gap would miss it by many
      // orders.
      for (std::size_t k = 0; k < eta.size(); ++k)
        close(zero_mu.eta_force[k], zero_mu.dbarrier_deta[k], 1e-10,
              "G8 mu = 0 force");
    }

    // ---- G9: the refusals ----------------------------------------------
    {
      const std::vector<double> gamma = interaction_table(2, kGrainInteraction,
                                                          kBubbleInteraction);
      const double coeff = kBarrierCoefficient;
      bool refused = false;
      try {
        (void)evaluate(std::vector<double>{0.0, 0.0}, gamma, coeff);
      } catch (const std::invalid_argument& error) {
        refused = std::string(error.what()).find("Q = 0") != std::string::npos;
      }
      require(refused, "G9 Q = 0 refused by name");
      // The refusal is EXACTLY zero, not a threshold: order parameters of
      // 1e-150 square to 1e-300, which is still a number, and they are not
      // refused; 1e-200 squares to zero and is.
      const auto tiny =
          evaluate(std::vector<double>{1e-150, 2e-150}, gamma, coeff);
      require(std::isfinite(tiny.state.h), "G9 subnormal order parameters allowed");
      refused = false;
      try {
        (void)evaluate(std::vector<double>{1e-200, 2e-200}, gamma, coeff);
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
          (void)evaluate(eta, local, coeff);
        } catch (const std::invalid_argument&) {
          caught = true;
        }
        require(caught, "G9 malformed input refused");
      }
      bool caught = false;
      try {
        (void)evaluate(std::vector<double>{0.5}, gamma, coeff);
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
