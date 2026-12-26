// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file bench_p4_phase_field.cxx
 * \brief P4 paired Host-only P11 benchmark comparing assembled AC/CH systems
 *        against generated `spinodal_ch` and 1 vs 10 compatible reactions.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Recipes.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "free_energy_registry.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr double kTwoPi = 2.0 * std::numbers::pi;
constexpr int kTrials = 5;

/**
 * \brief Return elapsed milliseconds since `t0`.
 * \param t0 Start timestamp.
 * \return Elapsed time in milliseconds.
 */
double elapsedMs(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

/**
 * \brief Seed a smooth deterministic field into `solver`.
 * \param solver Solver instance.
 * \param slot   Field slot index.
 * \param base   Constant mean offset.
 * \param amp    Oscillation amplitude.
 */
void seedField(alouette::StabilizedSemiImplicit& solver, int slot, double base,
               double amp) {
  const auto& g = solver.grid();
  auto& f = solver.field(slot);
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
 * \brief Run one standalone benchmark case across `kTrials`.
 * \param label       Display name.
 * \param model       Model to evaluate.
 * \param nx          Global x extent.
 * \param ny          Global y extent.
 * \param nz          Global z extent.
 * \param kind        FFT kind.
 * \param dt          Time step.
 * \param warm_steps  Warmup step count.
 * \param timed_steps Timed step count per trial.
 * \return Median milliseconds per step.
 */
double runCase(const char* label, const alouette::Model& model, int nx, int ny,
               int nz, alouette::FftKind kind, double dt, int warm_steps,
               int timed_steps) {
  alouette::SpectralGrid grid = (nz > 1)
                                    ? alouette::SpectralGrid(nx, ny, nz, 16.0, 16.0, 16.0)
                                    : alouette::SpectralGrid(nx, ny, 16.0, 16.0);
  void* comm = alouette::Runtime::mpiComm();
  const auto t_ctor0 = Clock::now();
  alouette::StabilizedSemiImplicit solver(grid, model, dt, comm, kind);
  const double ctor_ms = elapsedMs(t_ctor0);
  for (int a = 0; a < model.nFields(); ++a) {
    seedField(solver, a, 0.1, 0.2);
  }
  const auto t_first0 = Clock::now();
  solver.step();
  const double first_ms = elapsedMs(t_first0);
  for (int s = 0; s < warm_steps; ++s) {
    solver.step();
  }
  std::array<double, kTrials> trials{};
  for (int tr = 0; tr < kTrials; ++tr) {
    const auto t0 = Clock::now();
    for (int s = 0; s < timed_steps; ++s) {
      solver.step();
    }
    trials[static_cast<std::size_t>(tr)] = elapsedMs(t0) / timed_steps;
  }
  std::sort(trials.begin(), trials.end());
  const auto wl = solver.workloadReport();
  const std::size_t bytes =
      wl.state_real_bytes + wl.state_spectral_bytes + wl.shared_spectral_bytes +
      wl.derivative_bytes + wl.flux_bytes + wl.scheme_history_bytes;
  std::printf(
      "%-28s %3dx%3dx%2d %-3s ctor=%7.3fms first=%7.3fms med=%8.4fms [%8.4f,%8.4f] xforms=%2zu bytes=%zu\n",
      label, nx, ny, nz, kind == alouette::FftKind::R2C ? "r2c" : "c2c",
      ctor_ms, first_ms, trials[kTrials / 2], trials.front(), trials.back(),
      wl.exactTransformsPerStep(), bytes);
  return trials[kTrials / 2];
}

/**
 * \brief Run paired alternating comparison between generated and assembled CH.
 * \param label       Display name.
 * \param gen         Generated `spinodal_ch` model.
 * \param asm_m       Assembled `spinodal_ch` model.
 * \param nx          Global x extent.
 * \param ny          Global y extent.
 * \param nz          Global z extent.
 * \param kind        FFT kind.
 * \param timed_steps Steps per trial.
 */
void runPairedCh(const char* label, const alouette::Model& gen,
                 const alouette::Model& asm_m, int nx, int ny, int nz,
                 alouette::FftKind kind, int timed_steps) {
  alouette::SpectralGrid grid = (nz > 1)
                                    ? alouette::SpectralGrid(nx, ny, nz, 16.0, 16.0, 16.0)
                                    : alouette::SpectralGrid(nx, ny, 16.0, 16.0);
  void* comm = alouette::Runtime::mpiComm();
  alouette::StabilizedSemiImplicit sg(grid, gen, 0.05, comm, kind);
  alouette::StabilizedSemiImplicit sa(grid, asm_m, 0.05, comm, kind);
  seedField(sg, 0, 0.1, 0.2);
  seedField(sa, 0, 0.1, 0.2);
  sg.step();
  sa.step();
  std::array<double, kTrials> tg{};
  std::array<double, kTrials> ta{};
  for (int tr = 0; tr < kTrials; ++tr) {
    if ((tr % 2) == 0) {
      auto t0 = Clock::now();
      for (int s = 0; s < timed_steps; ++s) sg.step();
      tg[static_cast<std::size_t>(tr)] = elapsedMs(t0) / timed_steps;
      t0 = Clock::now();
      for (int s = 0; s < timed_steps; ++s) sa.step();
      ta[static_cast<std::size_t>(tr)] = elapsedMs(t0) / timed_steps;
    } else {
      auto t0 = Clock::now();
      for (int s = 0; s < timed_steps; ++s) sa.step();
      ta[static_cast<std::size_t>(tr)] = elapsedMs(t0) / timed_steps;
      t0 = Clock::now();
      for (int s = 0; s < timed_steps; ++s) sg.step();
      tg[static_cast<std::size_t>(tr)] = elapsedMs(t0) / timed_steps;
    }
  }
  std::sort(tg.begin(), tg.end());
  std::sort(ta.begin(), ta.end());
  const double med_g = tg[kTrials / 2];
  const double med_a = ta[kTrials / 2];
  std::printf("PAIRED %-21s gen=%8.4fms asm=%8.4fms ratio=%.3f\n", label, med_g,
              med_a, med_a / med_g);
}

}  // namespace

/**
 * \brief Entry point for `bench_p4_phase_field`.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on success.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  {
    auto gen_ch = alouette::generated::makeModel("spinodal_ch");
    alouette::EquationSystem ch_sys("spinodal_ch_asm");
    ch_sys.addField("phi", alouette::FieldLayout::Conserved, 2.0, 0.125)
        .addBulkEnergy(alouette::doubleWellSymmetric("f", "phi", 1.0))
        .addEquation(alouette::cahnHilliard("phi", 1.0, 0.125, "f"));
    auto asm_ch = alouette::assembleSpectral(ch_sys);

    alouette::EquationSystem dr1_sys("driven_ch_1");
    dr1_sys.addField("c", alouette::FieldLayout::Conserved, 2.0, 0.125)
        .addInput("T", alouette::FieldLayout::Nonconserved)
        .addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0))
        .addEquation(alouette::cahnHilliard("c", 1.0, 0.125, "f")
                         .add(alouette::reaction("0.1 * (T - c)")));
    auto dr1 = alouette::assembleSpectral(dr1_sys);

    alouette::Equation eq10 = alouette::cahnHilliard("c", 1.0, 0.125, "f");
    for (int i = 0; i < 10; ++i) {
      eq10.add(alouette::reaction("0.01 * (T - c)"));
    }
    alouette::EquationSystem dr10_sys("driven_ch_10");
    dr10_sys.addField("c", alouette::FieldLayout::Conserved, 2.0, 0.125)
        .addInput("T", alouette::FieldLayout::Nonconserved)
        .addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0))
        .addEquation(std::move(eq10));
    auto dr10 = alouette::assembleSpectral(dr10_sys);

    alouette::EquationSystem ac_sys("ac_dw");
    ac_sys.addField("phi", alouette::FieldLayout::Nonconserved, 1.0, 0.1)
        .addBulkEnergy(alouette::doubleWellZeroOne("dw", "phi", 1.0))
        .addEquation(alouette::allenCahn("phi", 1.0, 0.1, "dw"));
    auto ac = alouette::assembleSpectral(ac_sys);

    alouette::EquationSystem bar_sys("ac_barrier_2f");
    bar_sys.addField("eta0", alouette::FieldLayout::Nonconserved, 1.0, 0.1)
        .addField("eta1", alouette::FieldLayout::Nonconserved, 1.0, 0.1)
        .addBulkEnergy(
            alouette::multiPhaseBarrier("B", {"eta0", "eta1"}, 1.0, 1.5))
        .addEquation(alouette::allenCahn("eta0", 1.0, 0.1, "B"))
        .addEquation(alouette::allenCahn("eta1", 1.0, 0.1, "B"));
    auto bar = alouette::assembleSpectral(bar_sys);

    std::printf("=== P4 Host P11 benchmark (OMP_NUM_THREADS=1, h2d=0, d2h=0) ===\n");
    runPairedCh("ch_64x64_r2c", *gen_ch, *asm_ch, 64, 64, 1,
                alouette::FftKind::R2C, 20);
    runPairedCh("ch_64x64_c2c", *gen_ch, *asm_ch, 64, 64, 1,
                alouette::FftKind::C2C, 20);
    runPairedCh("ch_512x512_r2c", *gen_ch, *asm_ch, 512, 512, 1,
                alouette::FftKind::R2C, 3);
    runPairedCh("ch_64x64x64_r2c", *gen_ch, *asm_ch, 64, 64, 64,
                alouette::FftKind::R2C, 3);

    runCase("driven_ch_1rx", *dr1, 64, 64, 1, alouette::FftKind::R2C, 0.02, 2, 20);
    runCase("driven_ch_10rx", *dr10, 64, 64, 1, alouette::FftKind::R2C, 0.02, 2, 20);
    runCase("driven_ch_1rx_512", *dr1, 512, 512, 1, alouette::FftKind::R2C, 0.02, 1, 3);
    runCase("driven_ch_10rx_512", *dr10, 512, 512, 1, alouette::FftKind::R2C, 0.02, 1, 3);
    runCase("ac_dw_64", *ac, 64, 64, 1, alouette::FftKind::R2C, 0.02, 2, 20);
    runCase("ac_barrier_2f_64", *bar, 64, 64, 1, alouette::FftKind::R2C, 0.02, 2, 20);
  }
  alouette::Runtime::finalize();
  return 0;
}
