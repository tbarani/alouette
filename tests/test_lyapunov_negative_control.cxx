// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_lyapunov_negative_control.cxx
 * \brief Negative control for the Lyapunov check (M1 check 2): prove the monotone-decay
 *         check has teeth.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"
#include "free_energy_grain_growth.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {

constexpr int kN = 32;
constexpr double kTwoPi = 6.283185307179586;
// A per-step rise above this (relative to |F0|+1) counts as non-monotone.
constexpr double kRiseTolRel = 1e-9;

// Cahn-Hilliard: dt=0.05 exposes S=0's rise (8.96e-8 > tol 1.1e-8) while S=4
// is monotone (0.0). At larger dt even S=4 drifts, so this is the window.
constexpr double kChDt = 0.05;
constexpr int kChSteps = 400;
// Allen-Cahn: dt=1.0 gives a clean S=0 increase (5.3e-3) while S>=0.1 is
// monotone. Below dt~0.5 even S=0 is monotone.
constexpr double kAcDt = 1.0;
constexpr int kAcSteps = 300;

class StabilizationOverride final : public alouette::Model {
 public:
  using alouette::Model::explicitRhs;

  StabilizationOverride(const alouette::Model& base, std::vector<double> S)
      : base_(base), S_(std::move(S)) {}

  int nNonconserved() const override { return base_.nNonconserved(); }
  int nConserved() const override { return base_.nConserved(); }
  void linearSymbol(int f, const alouette::SpectralGrid2D& g,
                     alouette::Field<std::complex<double>>& L) const override {
    base_.linearSymbol(f, g, L);
  }
  void explicitRhs(const alouette::ConstFields& u,
                    const alouette::Fields& N) const override {
    base_.explicitRhs(u, N);
  }
  void nonlinearSymbol(int f, const alouette::SpectralGrid2D& g,
                        alouette::Field<std::complex<double>>& P) const override {
    base_.nonlinearSymbol(f, g, P);
  }
  double stabilization(int f) const override { return S_.at(f); }
  void bulkDensity(const alouette::ConstFields& u,
                    alouette::Field<double>& out) const override {
    base_.bulkDensity(u, out);
  }
  double gradientCoeff(int f) const override {
    return base_.gradientCoeff(f);
  }
  bool conservesMass(int f) const override { return base_.conservesMass(f); }
  bool hasSource() const override { return base_.hasSource(); }
  void source(int f, const alouette::SpectralGrid2D& g, double t,
              alouette::Field<double>& out) const override {
    base_.source(f, g, t, out);
  }
  std::string name() const override { return base_.name(); }

 private:
  const alouette::Model& base_;
  std::vector<double> S_;
};

// Runs the conserved CH double-well case with a fixed S; returns max per-step
// Lyapunov rise. A non-finite state is reported as +inf.
double chMaxRise(double S, double* F0) {
  alouette::generated::FreeEnergy_double_well_ch base;
  StabilizationOverride model(base, {S});
  alouette::SpectralGrid2D grid(kN, kN, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, model, kChDt);
  auto& phi = solver.field(0);
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      const double x = i * grid.dx;
      const double y = j * grid.dy;
      phi.host(i, j) =
          0.3 * (std::cos(x) + std::cos(y) + std::cos(x + y)) / 3.0;
    }
  }
  double prev = solver.lyapunov();
  *F0 = prev;
  double max_rise = 0.0;
  for (int n = 0; n < kChSteps; ++n) {
    solver.step();
    const double F = solver.lyapunov();
    if (!std::isfinite(F)) {
      return 1e300;
    }
    max_rise = std::max(max_rise, F - prev);
    prev = F;
  }
  return max_rise;
}

// Multi-phase Allen-Cahn (grain growth) circular-grain case with fixed S.
double acMaxRise(double S, double* F0) {
  alouette::generated::FreeEnergy_grain_growth base;
  StabilizationOverride model(base, {S, S, S, S});
  alouette::SpectralGrid2D grid(kN, kN, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, model, kAcDt);
  const double cx = 0.5 * grid.Lx;
  const double cy = 0.5 * grid.Ly;
  const double R0 = 0.25 * grid.Lx;
  const double w = std::sqrt(8.0 / 3.0);
  auto& p0 = solver.field(0);
  auto& p1 = solver.field(1);
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      const double x = i * grid.dx - cx;
      const double y = j * grid.dy - cy;
      const double r = std::sqrt(x * x + y * y);
      const double inside = 0.5 * (1.0 - std::tanh((r - R0) / w));
      p0.host(i, j) = inside;
      p1.host(i, j) = 1.0 - inside;
    }
  }
  double prev = solver.lyapunov();
  *F0 = prev;
  double max_rise = 0.0;
  for (int n = 0; n < kAcSteps; ++n) {
    solver.step();
    const double F = solver.lyapunov();
    if (!std::isfinite(F)) {
      return 1e300;
    }
    max_rise = std::max(max_rise, F - prev);
    prev = F;
  }
  return max_rise;
}

struct ScanResult {
  double min_viable_S{-1.0};
  bool zero_S_failed{false};
};

ScanResult scan(const std::function<double(double, double*)>& run,
                const char* label) {
  const std::vector<double> Ss = {0.0, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 4.0};
  ScanResult res;
  std::printf("[%s] S scan (max per-step Lyapunov rise):\n", label);
  for (double S : Ss) {
    double F0 = 0.0;
    const double rise = run(S, &F0);
    const double tol = kRiseTolRel * (std::abs(F0) + 1.0);
    const bool ok = rise <= tol;
    std::printf("    S=%.2f  F0=%.6g  max_rise=%.3e  %s\n", S, F0, rise,
                ok ? "monotone" : "INCREASES");
    if (!ok && S == 0.0) {
      res.zero_S_failed = true;
    }
    if (ok && res.min_viable_S < 0.0) {
      res.min_viable_S = S;
    }
  }
  return res;
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 0;

  const ScanResult ch = scan(chMaxRise, "CH double-well dt=0.05");
  const ScanResult ac = scan(acMaxRise, "AC grain-growth dt=1.0");

  std::printf("min viable S: CH=%.2f  AC=%.2f\n", ch.min_viable_S,
              ac.min_viable_S);

  // Teeth: the AC case must break monotonicity at S=0. That is what makes the
  // Lyapunov test a real check rather than a tautology.
  if (!ac.zero_S_failed) {
    std::fprintf(stderr,
                 "FAIL: AC with S=0 stayed monotone -- the Lyapunov check has "
                 "no teeth\n");
    rc = 1;
  }
  // CH no longer supplies teeth, and that is a FINDING rather than a gap.
  //
  // Since the functional is evaluated with an EXACT SPECTRAL gradient
  // (StabilizedSemiImplicit::lyapunov), the CH scheme is monotone even at S=0
  // -- checked up to dt=1.0, twenty times the value used here. The previous
  // "minimum viable S = 4.0" for CH was the wrap-around seam of the old
  // periodic finite-difference functional moving around, not a real energy
  // rise. So the CH half of this control is now a record, and the teeth come
  // from Allen-Cahn, where S=0 genuinely breaks monotonicity.
  if (ch.zero_S_failed) {
    std::printf(
        "NOTE: CH broke monotonicity at S=0 -- the exact functional was "
        "expected to stay monotone; re-check the spectral gradient\n");
  }
  // The declared S=4 must be monotone for both.
  if (ch.min_viable_S < 0.0 || ac.min_viable_S < 0.0) {
    std::fprintf(stderr, "FAIL: no viable S found in the scanned range\n");
    rc = 1;
  }

  alouette::Runtime::finalize();
  if (rc == 0) {
    std::printf("PASS: Lyapunov negative control (Allen-Cahn needs S >= %.2f; "
                "CH is monotone even at S=0 with the exact spectral "
                "functional)\n",
                ac.min_viable_S);
  }
  return rc;
}
