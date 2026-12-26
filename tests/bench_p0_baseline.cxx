// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file bench_p0_baseline.cxx
 * \brief P0 Host-only P11 baseline timings, workload counts, and transfers.
 * \author Tommaso Barani
 */

#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/physics/ComposedModel.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "free_energy_registry.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>

namespace {

using Clock = std::chrono::steady_clock;
constexpr double kTwoPi = 2.0 * std::numbers::pi;
constexpr int kTrials = 5;

/**
 * \brief Compute milliseconds elapsed since `t0`.
 * \param t0 Start timestamp.
 * \return Elapsed time in milliseconds.
 */
double elapsedMs(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

/**
 * \brief Seed a deterministic smooth initial state into a solver field.
 * \param solver Target solver.
 * \param field  Field index.
 * \param base   Constant offset.
 * \param amp    Mode amplitude.
 */
void seedField(alouette::StabilizedSemiImplicit& solver, int field,
               double base, double amp) {
  const auto& g = solver.grid();
  auto& f = solver.field(field);
  for (int k = 0; k < f.extent(2); ++k) {
    const double z = kTwoPi * (solver.localZ0() + k) / g.Nz;
    for (int j = 0; j < f.extent(1); ++j) {
      const double y = kTwoPi * (solver.localY0() + j) / g.Ny;
      for (int i = 0; i < f.extent(0); ++i) {
        const double x = kTwoPi * (solver.localX0() + i) / g.Nx;
        f.host(i, j, k) =
            base + amp * (std::sin(2.0 * x - y + z) + 0.5 * std::cos(3.0 * y - z));
      }
    }
  }
}

/**
 * \brief Benchmark one model/grid/FFT configuration across `kTrials` trials.
 * \param label      Display label.
 * \param model      Model to integrate.
 * \param nx         Global x extent.
 * \param ny         Global y extent.
 * \param nz         Global z extent.
 * \param kind       Transform kind (R2C or C2C).
 * \param dt         Time step.
 * \param warm_steps Warmup step count per trial.
 * \param timed_steps Timed step count per trial.
 */
void runCase(const char* label, const alouette::Model& model, int nx, int ny,
             int nz, alouette::FftKind kind, double dt, int warm_steps,
             int timed_steps) {
  const alouette::SpectralGrid grid(nx, ny, nz, static_cast<double>(nx),
                                    static_cast<double>(ny),
                                    static_cast<double>(nz));

  const auto t_ctor = Clock::now();
  alouette::StabilizedSemiImplicit solver(grid, model, dt, nullptr, kind);
  const double ctor_ms = elapsedMs(t_ctor);

  const auto w = solver.workloadReport();
  const auto tx0 = alouette::fieldTransfers();

  // First step cost (cold state after construction).
  for (int f = 0; f < model.nFields(); ++f) {
    seedField(solver, f, f == 0 ? 0.35 : 1.2, 0.03);
  }
  const auto t_first = Clock::now();
  solver.step();
  const double first_ms = elapsedMs(t_first);

  std::array<double, kTrials> step_ms{};
  std::array<double, kTrials> diag_ms{};
  for (int trial = 0; trial < kTrials; ++trial) {
    for (int f = 0; f < model.nFields(); ++f) {
      seedField(solver, f, f == 0 ? 0.35 : 1.2, 0.03);
    }
    solver.setTime(0.0);
    for (int s = 0; s < warm_steps; ++s) {
      solver.step();
    }
    const auto t_run = Clock::now();
    for (int s = 0; s < timed_steps; ++s) {
      solver.step();
    }
    step_ms[static_cast<std::size_t>(trial)] = elapsedMs(t_run) / timed_steps;

    const auto t_diag = Clock::now();
    const double energy = solver.lyapunov();
    const auto d0 = solver.stateDiagnostics(0);
    diag_ms[static_cast<std::size_t>(trial)] = elapsedMs(t_diag);
    if (!d0.finite || !std::isfinite(energy)) {
      throw std::runtime_error(std::string("non-finite state in ") + label);
    }
  }
  const auto tx1 = alouette::fieldTransfers();

  std::sort(step_ms.begin(), step_ms.end());
  std::sort(diag_ms.begin(), diag_ms.end());
  const std::size_t h2d = tx1.host_to_device_bytes - tx0.host_to_device_bytes;
  const std::size_t d2h = tx1.device_to_host_bytes - tx0.device_to_host_bytes;
  std::printf(
      "%-24s %4dx%-4dx%-3d %-3s ctor=%7.3fms first=%7.3fms "
      "step_med=%7.4fms [%7.4f,%7.4f] diag_med=%7.4fms "
      "xforms/step=%zu bytes=%zu h2d=%zu d2h=%zu\n",
      label, nx, ny, nz, kind == alouette::FftKind::R2C ? "r2c" : "c2c",
      ctor_ms, first_ms, step_ms[kTrials / 2], step_ms.front(), step_ms.back(),
      diag_ms[kTrials / 2], w.transformsPerStep(), w.totalBytes(), h2d, d2h);
}

/**
 * \brief Paired alternating benchmark: ThermalPhaseField vs legacy ComposedModel.
 */
void runPairedThermalComparison() {
  const alouette::ThermalPhaseFieldParams tp{2.0, 0.5, 0.4, 1.2, 1.5,
                                             1.8, 0.03, 1.3, 0.2};
  alouette::ThermalPhaseField ref(tp);

  alouette::ComposedModel comp("composed_tpf_bench");
  comp.addField("phi", false, tp.stabilization, tp.kappa);
  comp.addField("H", true, 0.0, 0.0);
  comp.addTerm(std::make_unique<alouette::AllenCahnTerm>(
      "phi", tp.L_phi, tp.kappa, tp.W, alouette::DoubleWellKind::ZeroOne));
  comp.addTerm(std::make_unique<alouette::LatentHeatSourceTerm>(
      "phi", "H", tp.cp, tp.latent, tp.melting, tp.L_phi,
      alouette::InterpKind::Cubic));
  comp.addTerm(std::make_unique<alouette::FluxTransportTerm>(
      "H", "phi", tp.alpha_alpha, tp.alpha_beta, alouette::InterpKind::Cubic,
      tp.cp, tp.latent));
  comp.finalize();

  constexpr int kNx = 64;
  constexpr int kNy = 64;
  constexpr double kDt = 1e-3;
  constexpr int kWarm = 3;
  constexpr int kSteps = 20;
  alouette::SpectralGrid grid(kNx, kNy, 2.0, 2.0);
  alouette::StabilizedSemiImplicit s_ref(grid, ref, kDt, nullptr,
                                         alouette::FftKind::R2C);
  alouette::StabilizedSemiImplicit s_cmp(grid, comp, kDt, nullptr,
                                         alouette::FftKind::R2C);

  const auto run_one = [&](alouette::StabilizedSemiImplicit& s) {
    seedField(s, 0, 0.5, 0.1);
    seedField(s, 1, 1.3, 0.08);
    s.setTime(0.0);
    for (int i = 0; i < kWarm; ++i) s.step();
    const auto t0 = Clock::now();
    for (int i = 0; i < kSteps; ++i) s.step();
    return elapsedMs(t0) / kSteps;
  };

  std::array<double, kTrials> ref_ms{};
  std::array<double, kTrials> cmp_ms{};
  double max_diff = 0.0;
  for (int trial = 0; trial < kTrials; ++trial) {
    if (trial % 2 == 0) {
      ref_ms[static_cast<std::size_t>(trial)] = run_one(s_ref);
      cmp_ms[static_cast<std::size_t>(trial)] = run_one(s_cmp);
    } else {
      cmp_ms[static_cast<std::size_t>(trial)] = run_one(s_cmp);
      ref_ms[static_cast<std::size_t>(trial)] = run_one(s_ref);
    }
    for (int f = 0; f < 2; ++f) {
      for (int j = 0; j < kNy; ++j) {
        for (int i = 0; i < kNx; ++i) {
          max_diff = std::fmax(
              max_diff, std::fabs(s_ref.field(f).host(i, j, 0) -
                                  s_cmp.field(f).host(i, j, 0)));
        }
      }
    }
  }
  if (!(max_diff <= 1e-12)) {
    throw std::runtime_error("paired thermal parity exceeded 1e-12: " +
                             std::to_string(max_diff));
  }
  std::sort(ref_ms.begin(), ref_ms.end());
  std::sort(cmp_ms.begin(), cmp_ms.end());
  const auto wr = s_ref.workloadReport();
  const auto wc = s_cmp.workloadReport();
  std::printf(
      "PAIRED thermal_64x64 r2c: ref_med=%.4fms [%.4f,%.4f] "
      "composed_med=%.4fms [%.4f,%.4f] ratio=%.3f max_diff=%.3e "
      "ref_xforms=%zu comp_xforms=%zu ref_bytes=%zu comp_bytes=%zu\n",
      ref_ms[kTrials / 2], ref_ms.front(), ref_ms.back(), cmp_ms[kTrials / 2],
      cmp_ms.front(), cmp_ms.back(), cmp_ms[kTrials / 2] / ref_ms[kTrials / 2],
      max_diff, wr.transformsPerStep(), wc.transformsPerStep(), wr.totalBytes(),
      wc.totalBytes());
}

}  // namespace

/**
 * \brief Entry point for P0 Host baseline measurements.
 * \param argc Argument count forwarded to Runtime::init.
 * \param argv Argument vector forwarded to Runtime::init.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 0;
  try {
    std::printf(
        "P0 Host-only baseline (%d paired trials, OMP_NUM_THREADS=1)\n",
        kTrials);
    const auto ch = alouette::generated::makeModel("spinodal_ch");
    runCase("spinodal_ch", *ch, 64, 64, 1, alouette::FftKind::R2C, 0.02, 3, 20);
    runCase("spinodal_ch", *ch, 64, 64, 1, alouette::FftKind::C2C, 0.02, 3, 20);
    runCase("spinodal_ch", *ch, 512, 512, 1, alouette::FftKind::R2C, 0.02, 2, 6);
    runCase("spinodal_ch", *ch, 512, 512, 1, alouette::FftKind::C2C, 0.02, 2, 6);
    runCase("spinodal_ch", *ch, 64, 64, 64, alouette::FftKind::R2C, 0.02, 2, 5);

    const alouette::ThermalPhaseFieldParams tp{2.0, 0.5, 0.4, 1.2, 1.5,
                                               1.8, 0.03, 1.3, 0.2};
    alouette::ThermalPhaseField tpf(tp);
    runCase("ThermalPhaseField", tpf, 64, 64, 1, alouette::FftKind::R2C, 1e-3,
            3, 20);
    runCase("ThermalPhaseField", tpf, 512, 512, 1, alouette::FftKind::R2C, 1e-3,
            2, 5);

    runPairedThermalComparison();
    std::printf("PASS: bench_p0_baseline\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
