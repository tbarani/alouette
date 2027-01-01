// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file abm_fieldstate_restart.cxx
 * \brief Example 19: exact assembled ABM FieldState v2 checkpoint and restart.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Recipes.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

#include "support.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <numbers>
#include <string>

namespace {

constexpr int kNx = 16;
constexpr int kNy = 16;
constexpr double kLx = 4.0;
constexpr double kLy = 4.0;
constexpr double kDt = 0.05;
constexpr long kDefaultSteps = 6;
constexpr double kTwoPi = 2.0 * std::numbers::pi;

struct Setup {
  std::shared_ptr<alouette::SpectralModel> model;
  std::unique_ptr<alouette::SpectralEvolutionProblem> problem;
  std::unique_ptr<alouette::FieldState> state;
};

Setup buildAbm(const alouette::SpectralGrid& grid, void* comm) {
  alouette::EquationSystem sys("ex19_abm_eq");
  sys.addField("u", alouette::FieldLayout::Conserved);
  sys.addInput("T", alouette::FieldLayout::Nonconserved);
  sys.addEquation(alouette::reactionDiffusion("u", 0.5, 0.25, "T - u*u"));
  std::shared_ptr<alouette::SpectralModel> model(
      alouette::assembleSpectral(sys));

  auto problem = std::make_unique<alouette::SpectralEvolutionProblem>(
      "abm", grid, alouette::ExecutionKind::Host, comm);
  problem->setModel(model, {"u", "T"});
  alouette::Parameters ip;
  ip.set("dt", kDt);
  ip.set("order", 3);
  ip.set("correctors", 1);
  ip.set("substeps", 2);
  ip.set("fft", "r2c");
  problem->setTimeIntegrator("AdamsBashforthMoulton", ip);

  auto fft = alouette::makeHeffteBackend(alouette::FftKind::R2C, grid.Nx,
                                         grid.Ny, grid.Nz, comm);
  const auto lo = fft->inboxLow();
  const auto hi = fft->inboxHigh();
  auto state = std::make_unique<alouette::FieldState>(
      grid, alouette::ExecutionKind::Host, hi[0] - lo[0] + 1,
      hi[1] - lo[1] + 1, hi[2] - lo[2] + 1, lo[0], lo[1], lo[2]);
  state->addField("u", true);
  state->addField("T", false);
  const auto& g = state->geometry();
  alouette::Field<double> u_ic("u_ic", g.local_nx, g.local_ny, g.local_nz);
  alouette::Field<double> t_ic("t_ic", g.local_nx, g.local_ny, g.local_nz);
  for (int j = 0; j < g.local_ny; ++j) {
    const double y = kTwoPi * (g.oy0 + j) / g.ny;
    for (int i = 0; i < g.local_nx; ++i) {
      const double x = kTwoPi * (g.ox0 + i) / g.nx;
      u_ic.host(i, j, 0) = 0.3 + 0.1 * std::cos(x) * std::sin(y);
      t_ic.host(i, j, 0) = 0.2 + 0.05 * std::sin(x);
    }
  }
  state->current("u").copyFrom(u_ic);
  state->current("T").copyFrom(t_ic);
  state->update();
  problem->initialize(*state);
  return Setup{std::move(model), std::move(problem), std::move(state)};
}

}  // namespace

/**
 * \brief Example 19 entry point.
 * \param argc Argument count forwarded to alouette::Runtime::init.
 * \param argv Argument vector: optional argv[1] = steps, argv[2] = out_dir.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const long steps = (argc > 1) ? std::atol(argv[1]) : kDefaultSteps;
  const std::string out_dir = (argc > 2) ? argv[2] : "out_abm_restart";
  const long split = std::max(0L, steps / 2);
  int rc = 0;

  try {
    void* comm = alouette::Runtime::mpiComm();
    const alouette::SpectralGrid2D grid(kNx, kNy, kLx, kLy);

    auto clean = buildAbm(grid, comm);
    auto part1 = buildAbm(grid, comm);
    double t = 0.0;
    for (long s = 0; s < split; ++s) {
      (void)clean.problem->solve(*clean.state, t, kDt);
      (void)part1.problem->solve(*part1.state, t, kDt);
      t += kDt;
      clean.state->update();
      part1.state->update();
    }

    const std::string ckpt = out_dir + "/abm_state_v2.h5";
    part1.problem->saveStateCheckpoint(ckpt, *part1.state);

    auto resumed = buildAbm(grid, comm);
    resumed.problem->loadStateCheckpoint(ckpt, *resumed.state);
    for (long s = split; s < steps; ++s) {
      (void)clean.problem->solve(*clean.state, t, kDt);
      (void)resumed.problem->solve(*resumed.state, t, kDt);
      t += kDt;
      clean.state->update();
      resumed.state->update();
    }

    double local_max = 0.0;
    const double* pa = resumed.state->current("u").hostData();
    const double* pb = clean.state->current("u").hostData();
    for (std::size_t i = 0; i < resumed.state->current("u").size(); ++i) {
      local_max = std::max(local_max, std::fabs(pa[i] - pb[i]));
    }
    double max_diff = 0.0;
    MPI_Allreduce(&local_max, &max_diff, 1, MPI_DOUBLE, MPI_MAX,
                  reinterpret_cast<MPI_Comm>(comm));

    if (alouette_examples::isRank0()) {
      std::printf(
          "abm_fieldstate_restart: steps=%ld split=%ld t=%.6f max_diff=%.3e\n",
          steps, split, t, max_diff);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "abm_fieldstate_restart: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
