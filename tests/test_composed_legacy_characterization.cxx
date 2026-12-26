// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_composed_legacy_characterization.cxx
 * \brief P0 characterization of legacy ComposedModel CH + ReactionSourceTerm
 *        behavior, incompatible symbol refusals, and Device refusal on CPU builds.
 * \author Tommaso Barani
 */

#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/physics/ComposedModel.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "free_energy_registry.h"

#include <cmath>
#include <complex>
#include <cstdio>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>

namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi;

/**
 * \brief Throw a descriptive runtime error when a characterization check fails.
 * \param condition Condition that must hold.
 * \param msg       Diagnostic message appended on failure.
 */
void require(bool condition, const std::string& msg) {
  if (!condition) {
    throw std::runtime_error("test_composed_legacy_characterization failed: " +
                             msg);
  }
}

/**
 * \brief Throw when two scalar values differ by more than `tol`.
 * \param got      Measured value.
 * \param expected Reference value.
 * \param tol      Maximum allowed absolute error.
 * \param msg      Check label.
 */
void requireClose(double got, double expected, double tol,
                  const std::string& msg) {
  const double err = std::fabs(got - expected);
  if (!(err <= tol)) {
    throw std::runtime_error(
        "test_composed_legacy_characterization mismatch in " + msg + ": got " +
        std::to_string(got) + ", expected " + std::to_string(expected) +
        " (err=" + std::to_string(err) + ", tol=" + std::to_string(tol) + ")");
  }
}

/**
 * \brief Arithmetic mean of a 2D real field (`Nz == 1`).
 * \param f Input field.
 * \return Mean value across all cells.
 */
double mean2d(const alouette::Field<double>& f) {
  double sum = 0.0;
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      sum += f.host(i, j, 0);
    }
  }
  return sum / static_cast<double>(nx * ny);
}

/**
 * \brief Return a short label for an FFT representation.
 * \param kind Transform kind.
 * \return `"r2c"` or `"c2c"`.
 */
const char* fftLabel(alouette::FftKind kind) {
  return kind == alouette::FftKind::R2C ? "r2c" : "c2c";
}

/**
 * \brief Characterize uniform CH + constant ReactionSourceTerm under legacy single-P.
 */
void testUniformChPlusReaction() {
  constexpr int kNx = 16;
  constexpr int kNy = 16;
  constexpr double kM = 0.6;
  constexpr double kKappa = 0.15;
  constexpr double kW = 1.0;
  constexpr double kDt = 0.01;
  constexpr double kC0 = 0.4;
  constexpr double kRate = 0.3;

  alouette::ComposedModel comp("legacy_ch_uniform_rx");
  comp.addField("c", /*conserved=*/true, /*stabilization=*/0.0,
                /*gradient_coeff=*/kKappa);
  comp.addTerm(std::make_unique<alouette::CahnHilliardTerm>(
      "c", kM, kKappa, kW, alouette::DoubleWellKind::MinusOneOne));
  comp.addTerm(std::make_unique<alouette::ReactionSourceTerm>("c", "0.3"));
  comp.finalize();

  // Verify local explicitRhs folds the reaction directly into n_c.
  alouette::Field<double> c_probe("c", kNx, kNy, 1);
  alouette::Field<double> n_probe("N", kNx, kNy, 1);
  for (int j = 0; j < kNy; ++j) {
    for (int i = 0; i < kNx; ++i) {
      c_probe.host(i, j, 0) = kC0;
    }
  }
  comp.explicitRhs({std::cref(c_probe)}, {std::ref(n_probe)});
  const double expected_n = kW * kC0 * (kC0 * kC0 - 1.0) + kRate;
  requireClose(n_probe.host(0, 0, 0), expected_n, 1e-14,
               "uniform explicitRhs includes reaction inside n_c");

  alouette::SpectralGrid grid(kNx, kNy, kTwoPi, kTwoPi);
  const double desired_shift = kDt * kRate;

  for (const auto kind : {alouette::FftKind::R2C, alouette::FftKind::C2C}) {
    alouette::StabilizedSemiImplicit solver(grid, comp, kDt, nullptr, kind);
    const auto spec_shape = solver.spectralShape();
    alouette::Field<std::complex<double>> P("P", spec_shape[0], spec_shape[1],
                                            spec_shape[2]);
    comp.nonlinearSymbol(0, solver.grid(), P);

    const double p00 = P.host(0, 0, 0).real();
    const double p10 = P.host(1, 0, 0).real();
    const double kx1 = solver.grid().kx[static_cast<std::size_t>(
        solver.grid().ox0 + 1)];
    const double expected_p10 = -kM * kx1 * kx1;
    requireClose(p00, 0.0, 0.0,
                 std::string("P(0,0,0)==0 (") + fftLabel(kind) + ")");
    requireClose(P.host(0, 0, 0).imag(), 0.0, 0.0,
                 std::string("imag(P(0,0,0))==0 (") + fftLabel(kind) + ")");
    requireClose(p10, expected_p10, 1e-13,
                 std::string("P(1,0,0)==-M*kx^2 (") + fftLabel(kind) + ")");

    for (int j = 0; j < kNy; ++j) {
      for (int i = 0; i < kNx; ++i) {
        solver.field(0).host(i, j, 0) = kC0;
      }
    }
    solver.step();
    const double mean_after = mean2d(solver.field(0));
    const double obs_shift = mean_after - kC0;
    requireClose(obs_shift, 0.0, 1e-14,
                 std::string("legacy uniform mean shift is zero (") +
                     fftLabel(kind) + ")");
    std::printf(
        "[P0 uniform %s] P(0,0)=%.3f P(1,0)=%.6f n_c=%.6f "
        "mean_shift_legacy=%.3e mean_shift_desired_open_ch=%.6f\n",
        fftLabel(kind), p00, p10, n_probe.host(0, 0, 0), obs_shift,
        desired_shift);
  }
}

/**
 * \brief Characterize nonuniform CH + linear reaction under legacy single-P multiplier.
 */
void testNonuniformChPlusLinearReaction() {
  constexpr int kNx = 32;
  constexpr int kNy = 24;
  constexpr double kLx = kTwoPi;
  constexpr double kLy = 2.0 * kTwoPi;
  constexpr int kMx = 2;
  constexpr int kMy = 3;
  constexpr double kKx = static_cast<double>(kMx);
  constexpr double kKy = static_cast<double>(kMy) * (kTwoPi / kLy);
  constexpr double kQ = kKx * kKx + kKy * kKy;  // 6.25

  constexpr double kM = 0.6;
  constexpr double kKappa = 0.15;
  constexpr double kDt = 0.01;
  constexpr double kMean0 = 0.4;
  constexpr double kAmp0 = 0.05;
  constexpr double kR0 = 0.3;
  constexpr double kBeta = -0.2;

  requireClose(kQ, 6.25, 1e-15, "fixture wavenumber q=6.25");

  const double desired_mean = kMean0 + kDt * (kR0 + kBeta * kMean0);
  const double legacy_gain =
      (1.0 - kDt * kM * kQ * kBeta) / (1.0 + kDt * kM * kKappa * kQ * kQ);
  const double desired_gain =
      (1.0 + kDt * kBeta) / (1.0 + kDt * kM * kKappa * kQ * kQ);
  const double amp_legacy_expected = kAmp0 * legacy_gain;
  const double amp_desired_expected = kAmp0 * desired_gain;
  require(std::fabs(amp_legacy_expected - amp_desired_expected) > 1e-4,
          "oracle separates legacy single-P from open-CH");

  alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);

  for (const double w_barrier : {0.0, 1.0}) {
    alouette::ComposedModel comp(
        w_barrier == 0.0 ? "legacy_ch_linear_rx" : "legacy_ch_nonlinear_rx");
    comp.addField("c", /*conserved=*/true, /*stabilization=*/0.0,
                  /*gradient_coeff=*/kKappa);
    comp.addTerm(std::make_unique<alouette::CahnHilliardTerm>(
        "c", kM, kKappa, w_barrier, alouette::DoubleWellKind::MinusOneOne));
    comp.addTerm(
        std::make_unique<alouette::ReactionSourceTerm>("c", "0.3 - 0.2 * c"));
    comp.finalize();

    for (const auto kind : {alouette::FftKind::R2C, alouette::FftKind::C2C}) {
      alouette::StabilizedSemiImplicit solver(grid, comp, kDt, nullptr, kind);
      for (int j = 0; j < kNy; ++j) {
        const double y = j * solver.grid().dy;
        for (int i = 0; i < kNx; ++i) {
          const double x = i * solver.grid().dx;
          solver.field(0).host(i, j, 0) =
              kMean0 + kAmp0 * std::cos(kKx * x + kKy * y);
        }
      }
      solver.step();

      const double m_obs = mean2d(solver.field(0));
      double proj = 0.0;
      for (int j = 0; j < kNy; ++j) {
        const double y = j * solver.grid().dy;
        for (int i = 0; i < kNx; ++i) {
          const double x = i * solver.grid().dx;
          proj += solver.field(0).host(i, j, 0) * std::cos(kKx * x + kKy * y);
        }
      }
      const double a_obs = (2.0 / static_cast<double>(kNx * kNy)) * proj;

      requireClose(m_obs, kMean0, 1e-13,
                   std::string("legacy nonuniform mean unchanged (W=") +
                       std::to_string(w_barrier) + ", " + fftLabel(kind) + ")");

      if (w_barrier == 0.0) {
        requireClose(a_obs, amp_legacy_expected, 1e-13,
                     std::string("legacy linear mode matches -M*q*beta (") +
                         fftLabel(kind) + ")");
        require(std::fabs(a_obs - amp_desired_expected) > 1e-4,
                "legacy linear mode differs from desired open-CH mode");
        std::printf(
            "[P0 nonuniform W=0 %s] m_obs=%.6f m_desired=%.6f "
            "A_obs=%.9f A_legacy=%.9f A_desired=%.9f delta_A=%.6e\n",
            fftLabel(kind), m_obs, desired_mean, a_obs, amp_legacy_expected,
            amp_desired_expected, a_obs - amp_desired_expected);
      } else {
        std::printf(
            "[P0 nonuniform W=1 %s] m_obs=%.6f m_desired=%.6f "
            "mean_err_vs_desired=%.6e A_obs=%.9f\n",
            fftLabel(kind), m_obs, desired_mean, m_obs - desired_mean, a_obs);
      }
    }
  }
}

/**
 * \brief Verify existing ComposedModel::finalize refuses incompatible explicit symbols.
 */
void testIncompatibleExplicitSymbolsRefused() {
  // Case A: GrandPotential (NegK2) + Cahn-Hilliard (NegMK2) on conserved field.
  bool caught_a = false;
  try {
    alouette::ComposedModel bad("conflict_gp_ch");
    bad.addField("phi", /*conserved=*/false, 0.0, 0.02);
    bad.addField("c", /*conserved=*/true, 0.0, 0.1);
    bad.addTerm(std::make_unique<alouette::GrandPotentialTerm>(
        "phi", "c",
        std::vector<alouette::ParabolicPhaseSpec>{{0.8, 0.7, 0.0},
                                                  {1.2, 0.2, 0.3}},
        0.05, alouette::InterpKind::Cubic, 1.0, 0.02, -1.0, 1.0));
    bad.addTerm(
        std::make_unique<alouette::CahnHilliardTerm>("c", 0.5, 0.1, 1.0));
    bad.finalize();
  } catch (const std::invalid_argument& e) {
    const std::string msg = e.what();
    caught_a = msg.find("conflicting nonlinearSymbol") != std::string::npos;
    std::printf("[P0 refusal GP+CH] %s\n", msg.c_str());
  }
  require(caught_a,
          "expected std::invalid_argument with 'conflicting nonlinearSymbol' "
          "for GP+CH on conserved field");

  // Case B: Two Cahn-Hilliard terms with distinct mobilities on one field.
  bool caught_b = false;
  try {
    alouette::ComposedModel bad("conflict_ch_mobility");
    bad.addField("c", /*conserved=*/true, 0.0, 0.1);
    bad.addTerm(
        std::make_unique<alouette::CahnHilliardTerm>("c", 0.5, 0.1, 1.0));
    bad.addTerm(
        std::make_unique<alouette::CahnHilliardTerm>("c", 0.8, 0.1, 1.0));
    bad.finalize();
  } catch (const std::invalid_argument& e) {
    const std::string msg = e.what();
    caught_b = msg.find("conflicting nonlinearSymbol") != std::string::npos;
    std::printf("[P0 refusal CH(M=0.5)+CH(M=0.8)] %s\n", msg.c_str());
  }
  require(caught_b,
          "expected std::invalid_argument with 'conflicting nonlinearSymbol' "
          "for distinct CH mobilities");

  // Case C: Allen-Cahn term on a conserved field is refused by role check.
  bool caught_c = false;
  try {
    alouette::ComposedModel bad("conflict_ac_on_conserved");
    bad.addField("u", /*conserved=*/true, 0.0, 0.1);
    bad.addTerm(std::make_unique<alouette::AllenCahnTerm>("u", 1.0, 0.1, 1.0));
    bad.finalize();
  } catch (const std::invalid_argument& e) {
    const std::string msg = e.what();
    caught_c = msg.find("non-conserved") != std::string::npos;
    std::printf("[P0 refusal AC on conserved] %s\n", msg.c_str());
  }
  require(caught_c,
          "expected std::invalid_argument with 'non-conserved' for AC on "
          "conserved field");
}

/**
 * \brief Characterize ExecutionKind::Device refusal on CPU-only builds.
 */
void testDeviceRefusalCharacterization() {
#ifndef ALOUETTE_HAVE_GPU
  require(!alouette::deviceExecutionCompiled(),
          "CPU-only build must report deviceExecutionCompiled()==false");
  alouette::SpectralGrid grid(16, 16, kTwoPi, kTwoPi);

  alouette::ComposedModel comp("device_refusal_composed");
  comp.addField("c", /*conserved=*/true, 0.0, 0.1);
  comp.addTerm(std::make_unique<alouette::CahnHilliardTerm>(
      "c", 0.6, 0.1, 1.0, alouette::DoubleWellKind::MinusOneOne));
  comp.finalize();

  bool caught_comp = false;
  try {
    alouette::StabilizedSemiImplicit solver(
        grid, comp, 0.01, nullptr, alouette::FftKind::R2C,
        alouette::ExecutionKind::Device);
    (void)solver;
  } catch (const std::invalid_argument& e) {
    caught_comp = true;
    std::printf("[P0 device refusal ComposedModel] %s\n", e.what());
  }
  require(caught_comp,
          "CPU-only build must refuse Device execution for ComposedModel");

  auto gen = alouette::generated::makeModel("spinodal_ch");
  bool caught_gen = false;
  try {
    alouette::StabilizedSemiImplicit solver(
        grid, *gen, 0.01, nullptr, alouette::FftKind::R2C,
        alouette::ExecutionKind::Device);
    (void)solver;
  } catch (const std::invalid_argument& e) {
    caught_gen = true;
    std::printf("[P0 device refusal spinodal_ch] %s\n", e.what());
  }
  require(caught_gen,
          "CPU-only build must refuse Device execution for generated model");
#else
  std::printf("[P0 device refusal] skipped (ALOUETTE_HAVE_GPU is defined)\n");
#endif
}

}  // namespace

/**
 * \brief Entry point for P0 legacy ComposedModel characterization checks.
 * \param argc Argument count forwarded to Runtime::init.
 * \param argv Argument vector forwarded to Runtime::init.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 0;
  try {
    testUniformChPlusReaction();
    testNonuniformChPlusLinearReaction();
    testIncompatibleExplicitSymbolsRefused();
    testDeviceRefusalCharacterization();
    std::printf("PASS: test_composed_legacy_characterization\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
