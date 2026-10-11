// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_ch_spinodal_decomposition.cxx
 * \brief M1 gate 3: early spinodal decomposition of the binary Cahn-Hilliard model
 *         matches the analytic growth-rate dispersion relation
 * \author Tommaso Barani
 *
 * sigma(k) = -M k^2 (f''(phi0) + kappa k^2) to within 2% on the peak
 * wavenumber and the peak rate.
 *
 * Setup: uniform background phi0 (where f'' = 3 phi0^2 - 1) plus a single
 * small Fourier mode; the k-mode evolves as exp(sigma(k) t) in the linear
 * regime. Reference: docs/DEVELOPMENT_PLAN.md §6 M1 gate 3.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_spinodal_ch.h"

#include <cmath>
#include <cstdio>
#include <vector>

#include "gold.h"

namespace {
constexpr int kN = 64;
constexpr double kTwoPi = 6.283185307179586;
constexpr int kMaxMode = 4;
constexpr double kEps = 1e-4;
constexpr double kDt = 1e-4;
constexpr double kT = 0.3;
constexpr double kTol = 0.02;  // 2%

// Project a y-uniform field onto cos(k x) with k = mode * 2*pi/L.
double mode_amplitude(const alouette::Field<double>& f, int N, int mode,
                      double L) {
  double s = 0.0;
  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < N; ++i) {
      const double x = i * (L / static_cast<double>(N));
      s += f.host(i, j) * std::cos(mode * kTwoPi * x / L);
    }
  }
  return 2.0 * s / (static_cast<double>(N) * static_cast<double>(N));
}
}  // namespace

/**
 * \brief Measure the spinodal growth rate for one linearised mode.
 * \param mode The Fourier mode index to seed.
 * \param model The Cahn-Hilliard model under test.
 * \param kappa The gradient coefficient.
 * \param sigma_analytic Output: the analytic growth rate for that mode.
 * \return The measured growth rate.
 */
static double measure_rate(int mode, const alouette::Model& model, double kappa,
                           double& sigma_analytic) {
  alouette::SpectralGrid2D grid(kN, kN, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);
  auto& phi = solver.field(0);
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      const double x = i * grid.dx;
      phi.host(i, j) = kEps * std::cos(mode * x);
    }
  }
  const int steps = static_cast<int>(std::lround(kT / kDt));
  for (int n = 0; n < steps; ++n) {
    solver.step();
  }
  const double A = mode_amplitude(solver.field(0), kN, mode, kTwoPi);
  const double sigma_num = std::log(A / kEps) / kT;
  // phi0 = 0 -> f'' = -1 ; sigma = -k^2 (f'' + kappa k^2).
  const double k2 = static_cast<double>(mode) * static_cast<double>(mode);
  sigma_analytic = -k2 * (-1.0 + kappa * k2);
  return sigma_num;
}

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  alouette::generated::FreeEnergy_spinodal_ch model;
  const double kappa = 0.125;  // matches free_energies/spinodal_ch.json

  std::vector<double> rates(kMaxMode + 1, 0.0);
  int peak_mode = 0;
  double peak_rate = -1e300;
  double worst_rel = 0.0;
  for (int mode = 1; mode <= kMaxMode; ++mode) {
    double ana = 0.0;
    const double num = measure_rate(mode, model, kappa, ana);
    rates[mode] = num;
    if (num > peak_rate) {
      peak_rate = num;
      peak_mode = mode;
    }
    const double rel = std::abs(num - ana) / std::abs(ana);
    worst_rel = std::max(worst_rel, rel);
    std::printf("  mode k=%d: sigma_num=%.6f sigma_ana=%.6f rel=%.3e\n", mode,
                num, ana, rel);
  }

  // Analytic peak: k^2 = 1/(2 kappa) -> k = 2.
  const double k_peak_analytic = std::sqrt(1.0 / (2.0 * kappa));
  const double peak_k_err =
      std::abs(peak_mode - k_peak_analytic) / k_peak_analytic;
  const double sigma_peak_analytic = 1.0 / (4.0 * kappa);
  const double peak_rate_err =
      std::abs(peak_rate - sigma_peak_analytic) / sigma_peak_analytic;

  std::printf("peak: mode=%d (analytic k=%.4f, err=%.3e)\n", peak_mode,
              k_peak_analytic, peak_k_err);
  std::printf("peak rate: num=%.6f ana=%.6f err=%.3e\n", peak_rate,
              sigma_peak_analytic, peak_rate_err);
  std::printf("worst non-peak rel rate err = %.3e (tol %.2f)\n", worst_rel,
              kTol);

  // Gold samples: the two quantities that carry the physics. The references
  // are ANALYTIC (sigma(k) = -M k^2 (f''(phi0) + kappa k^2) with
  // f''(phi0) = -1), so this is a real physical check, not a snapshot.
  int gold_fail = 0;
  gold_fail |= gold::check("spinodal.peak_rate_sigma", peak_rate,
                           sigma_peak_analytic, kTol);
  gold_fail |= gold::check("spinodal.peak_wavenumber_k", peak_mode,
                           k_peak_analytic, kTol);
  gold_fail |= gold::check_abs("spinodal.worst_rate_err", worst_rel, 0.0, kTol);

  if (peak_k_err > kTol) {
    std::fprintf(stderr, "FAIL: peak wavenumber error %.3e > %.3f\n",
                 peak_k_err, kTol);
    return 1;
  }
  if (peak_rate_err > kTol) {
    std::fprintf(stderr, "FAIL: peak rate error %.3e > %.3f\n", peak_rate_err,
                 kTol);
    return 1;
  }
  if (worst_rel > kTol) {
    std::fprintf(stderr, "FAIL: spinodal growth-rate error %.3e > %.3f\n",
                 worst_rel, kTol);
    return 1;
  }
  if (gold_fail != 0) {
    std::fprintf(stderr, "FAIL: a gold sample drifted\n");
    return 1;
  }
  std::printf("PASS: CH spinodal decomposition (peak wavenumber + rate within 2%%)\n");
  return 0;
}

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run();
  alouette::Runtime::finalize();
  return rc;
}
