// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file coupling_diagnostics_rollback.cxx
 * \brief Example 18: coupling diagnostics, forced non-convergence rollback,
 *        retry parity, and HDF5 restart.
 * \author Tommaso Barani
 */

#include "alouette/core/Coefficient.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/problems/Coupling.h"
#include "alouette/problems/HomogenizationProblem.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

#include "free_energy_spinodal_ch.h"
#include "support.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>

namespace {

constexpr int kNx = 16;
constexpr int kNy = 16;
constexpr double kLx = 16.0;
constexpr double kLy = 16.0;
constexpr double kDt = 0.025;
constexpr long kDefaultSteps = 4;
constexpr double kRadius = 4.0;
constexpr double kWidth = 1.2;
constexpr double kCond0 = 1.0;
constexpr double kCond1 = 5.0;
constexpr int kGoodMaxIter = 500;
constexpr double kGoodEtaTol = 1e-10;
constexpr double kFailEtaTol = 1e-15;

bool bitEqual(const alouette::Field<double>& a,
              const alouette::Field<double>& b) {
  return a.shape3() == b.shape3() &&
         std::memcmp(a.hostData(), b.hostData(),
                     a.size() * sizeof(double)) == 0;
}

alouette::FieldState makeState(const alouette::SpectralGrid& grid, void* comm) {
  auto fft = alouette::makeHeffteBackend(alouette::FftKind::R2C, grid.Nx,
                                         grid.Ny, grid.Nz, comm);
  const auto lo = fft->inboxLow();
  const auto hi = fft->inboxHigh();
  alouette::FieldState state(grid, alouette::ExecutionKind::Host,
                             hi[0] - lo[0] + 1, hi[1] - lo[1] + 1,
                             hi[2] - lo[2] + 1, lo[0], lo[1], lo[2]);
  state.addField("phi", true);
  state.initializeField(
      "phi",
      alouette::TanhCircleCoefficient(0.5 * grid.Lx, 0.5 * grid.Ly, kRadius,
                                      kWidth, 1.0, -1.0),
      0.0);
  return state;
}

void configureCoupled(alouette::SpectralEvolutionProblem& evo,
                      alouette::HomogenizationProblem& hom,
                      alouette::StaggeredCoupling& coupling,
                      alouette::FieldState& state) {
  auto model = std::make_shared<alouette::generated::FreeEnergy_spinodal_ch>();
  evo.setModel(model, {"phi"});
  evo.setTimeIntegrator("StabilizedSemiImplicit",
                        alouette::Parameters{{"fft", "r2c"}});

  hom.setPhaseField("phi", -1.0, 1.0);
  hom.setScalarMap(
      alouette::homogenization::composite::ScalarMap::HInterpolation, kCond0,
      kCond1);
  hom.setCadence(1);
  hom.setSolverParameters(alouette::Parameters{{"max_iter", kGoodMaxIter},
                                               {"eta_tol", kGoodEtaTol}});

  coupling.addProblem(evo);
  coupling.addProblem(hom);
  coupling.initialize(state);
}

}  // namespace

/**
 * \brief Example 18 entry point.
 * \param argc Argument count forwarded to alouette::Runtime::init.
 * \param argv Argument vector: optional argv[1] = steps, argv[2] = out_dir.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const long steps = (argc > 1) ? std::atol(argv[1]) : kDefaultSteps;
  const std::string out_dir = (argc > 2) ? argv[2] : "out_coupling_diag";
  int rc = 0;

  try {
    void* comm = alouette::Runtime::mpiComm();
    const alouette::SpectralGrid2D grid(kNx, kNy, kLx, kLy);

    // 1. Clean reference run.
    auto clean_state = makeState(grid, comm);
    alouette::SpectralEvolutionProblem clean_evo(
        "ch", grid, alouette::ExecutionKind::Host, comm);
    alouette::HomogenizationProblem clean_hom(
        "thermal_hom", grid, alouette::HomogenizationKind::Thermal,
        alouette::ExecutionKind::Host, comm);
    alouette::StaggeredCoupling clean_coupling(comm);
    configureCoupled(clean_evo, clean_hom, clean_coupling, clean_state);
    for (long s = 0; s < steps; ++s) {
      const auto rep = clean_coupling.execute(clean_state, s * kDt, kDt);
      if (!rep.converged) {
        throw std::runtime_error("clean reference failed unexpectedly");
      }
    }

    // 2. Faulted run: force non-convergence on step 1, inspect diagnostics,
    //    verify rollback, retry, checkpoint, and resume.
    auto run_state = makeState(grid, comm);
    alouette::SpectralEvolutionProblem run_evo(
        "ch", grid, alouette::ExecutionKind::Host, comm);
    alouette::HomogenizationProblem run_hom(
        "thermal_hom", grid, alouette::HomogenizationKind::Thermal,
        alouette::ExecutionKind::Host, comm);
    alouette::StaggeredCoupling run_coupling(comm);
    configureCoupled(run_evo, run_hom, run_coupling, run_state);

    const long first_steps = (steps > 0) ? 1 : 0;
    for (long s = 0; s < first_steps; ++s) {
      (void)run_coupling.execute(run_state, s * kDt, kDt);
    }

    if (steps > 1) {
      run_hom.setSolverParameters(alouette::Parameters{
          {"max_iter", 1}, {"eta_tol", kFailEtaTol}});
      const auto fail_rep = run_coupling.execute(run_state, kDt, kDt);
      if (alouette_examples::isRank0()) {
        std::printf(
            "forced failure: converged=%s iters=%d residual=%.3e "
            "tolerance=%.3e failing_problem=%s\n",
            fail_rep.converged ? "true" : "false", fail_rep.iterations,
            fail_rep.residual, fail_rep.tolerance,
            fail_rep.failing_problem.c_str());
      }

      run_hom.setSolverParameters(alouette::Parameters{
          {"max_iter", kGoodMaxIter}, {"eta_tol", kGoodEtaTol}});
      const auto retry_rep = run_coupling.execute(run_state, kDt, kDt);
      if (alouette_examples::isRank0()) {
        std::printf(
            "retry step 1:   converged=%s iters=%d residual=%.3e "
            "tolerance=%.3e failing_problem='%s'\n",
            retry_rep.converged ? "true" : "false", retry_rep.iterations,
            retry_rep.residual, retry_rep.tolerance,
            retry_rep.failing_problem.c_str());
      }

      // Checkpoint and resume remaining steps.
      const std::string ckpt = out_dir + "/state.h5";
      alouette::saveFieldStateH5(ckpt, run_state, 2 * kDt, kDt,
                                 retry_rep.metrics, comm);

      auto resumed_state = makeState(grid, comm);
      alouette::SpectralEvolutionProblem resumed_evo(
          "ch", grid, alouette::ExecutionKind::Host, comm);
      alouette::HomogenizationProblem resumed_hom(
          "thermal_hom", grid, alouette::HomogenizationKind::Thermal,
          alouette::ExecutionKind::Host, comm);
      alouette::StaggeredCoupling resumed_coupling(comm);
      configureCoupled(resumed_evo, resumed_hom, resumed_coupling,
                       resumed_state);
      (void)alouette::loadFieldStateH5(ckpt, resumed_state, comm);
      resumed_coupling.initialize(resumed_state);

      for (long s = 2; s < steps; ++s) {
        (void)resumed_coupling.execute(resumed_state, s * kDt, kDt);
      }

      const bool match =
          bitEqual(resumed_state.current("phi"), clean_state.current("phi")) &&
          bitEqual(resumed_state.previous("phi"),
                   clean_state.previous("phi"));
      if (alouette_examples::isRank0()) {
        std::printf("resumed matches clean reference bit-identically: %s\n",
                    match ? "yes" : "no");
        if (clean_hom.lastEffectiveTensor().size() >= 5) {
          std::printf("final k_eff (xx, yy) = (%.8g, %.8g)\n",
                      resumed_hom.lastEffectiveTensor()[0],
                      resumed_hom.lastEffectiveTensor()[4]);
        }
      }
      if (!match) {
        throw std::runtime_error("resumed state diverged from clean reference");
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "coupling_diagnostics_rollback: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
