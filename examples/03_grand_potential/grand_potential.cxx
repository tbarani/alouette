// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file grand_potential.cxx
 * \brief Example 03: grand-potential (KKS/Plapp) two-phase model on the
 *        composable FieldState + SpectralEvolutionProblem API, refreshing
 *        the derived chemical potential `mu` before VTI output.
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
#include "alouette/models/Model.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

#include "free_energy_gp_fixture.h"
#include "support.h"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kN = 128;      ///< Cells per axis.
constexpr double kL = 8.0;   ///< Domain [0, 8)^2: 40 interface widths across.
constexpr double kDt = 0.05; ///< Time step.
constexpr long kSnapEvery = 50;  ///< Steps between frames.
constexpr double kPhiMean = 0.5; ///< Barrier top so both phases nucleate.
constexpr double kPhiNoise = 0.05;  ///< Initial perturbation amplitude on phi.
constexpr double kC0 = 0.45;  ///< Mean composition: the middle of the
                              ///< two-phase window [0.20, 0.70], so the
                              ///< equilibrium is an equal alpha/beta mixture
                              ///< and the mean mu settles near mu* = 0.1.
constexpr unsigned kSeedPhi = 31u;  ///< Seed for the phi noise.

/**
 * \brief Refresh the derived chemical potential `mu` in `state`.
 * \param model Grand-potential model providing `"mu"`.
 * \param state FieldState holding `phi`, `c`, and `mu`.
 * \return True if the model populated `mu`.
 */
bool refresh_mu(const alouette::Model& model, alouette::FieldState& state) {
  const alouette::ConstFields us{std::cref(state.current("phi")),
                                 std::cref(state.current("c"))};
  return model.derived_field("mu", us, state.current("mu"));
}

}  // namespace

/**
 * \brief Example 03 entry point.
 * \param argc Argument count; forwarded to alouette::Runtime::init.
 * \param argv Argument vector; argv[1] = output directory, argv[2] = steps.
 * \return 0 on success, 1 if the run threw.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  const std::string out_dir = (argc > 1) ? argv[1] : "out_grand_potential";
  const long steps = (argc > 2) ? std::atol(argv[2]) : 1000;

  int rc = 0;
  try {
    void* comm = alouette::Runtime::mpi_comm();

    // ---- 1. grid and decomposition-matched FieldState ----------------------
    const alouette::SpectralGrid2D grid(kN, kN, kL, kL);
    alouette::FieldState state = alouette_examples::make_periodic_state(
        grid, alouette::ExecutionKind::Host, alouette::FftKind::R2C, comm);
    state.add_field("phi", true);
    state.add_field("c", true);
    // `mu` is derived from (phi, c), so it needs no previous-step history.
    state.add_field("mu", false);

    // ---- 2. initial state --------------------------------------------------
    // phi: 0.5 (the barrier top) plus global-index noise to select the pattern.
    // c: uniform 0.45, inside the two-phase window [0.20, 0.70].
    state.initialize_field(
        "phi", alouette::NoiseCoefficient(kPhiMean, kPhiNoise, kSeedPhi), 0.0);
    state.initialize_field("c", alouette::ConstantCoefficient(kC0), 0.0);

    // ---- 3. model and SpectralEvolutionProblem -----------------------------
    // Only the evolved fields {"phi", "c"} are passed to set_model(); `writes()`
    // therefore excludes the derived field "mu".
    auto model = std::make_shared<alouette::generated::FreeEnergy_gp_fixture>();
    alouette::SpectralEvolutionProblem problem(
        "gp_fixture", grid, alouette::ExecutionKind::Host, comm);
    const std::vector<std::string> evolved_fields = {"phi", "c"};
    problem.set_model(model, evolved_fields);
    if (problem.writes() != evolved_fields) {
      throw std::logic_error(
          "grand_potential: SpectralEvolutionProblem::writes() mismatch");
    }
    problem.set_time_integrator("StabilizedSemiImplicit",
                                alouette::Parameters{{"fft", "r2c"}});

    // ---- 4. post-processing ------------------------------------------------
    // every = 1 because the loop refreshes `mu` and invokes vti_pp on exact
    // snapshot steps.
    alouette::VtiPostProcessing vti_pp(
        out_dir, "grand_potential", {"phi", "c", "mu"}, 1, comm);

    problem.initialize(state);
    (void)refresh_mu(*model, state);

    const double F0 = problem.lyapunov();  // collective
    const double c0 = alouette_examples::global_mean(
        state.current("c"), problem.solver().grid());
    if (alouette_examples::is_rank0()) {
      std::printf("grand_potential: %dx%d, L=%g, dt=%g, steps=%ld\n", kN, kN,
                  kL, kDt, steps);
      std::printf("  F(0) = %.10g   mean c = %.12g\n", F0, c0);
    }

    // ---- 5. explicit user-owned time loop ----------------------------------
    double t = 0.0;
    for (long n = 0; n < steps; ++n) {
      const alouette::SolveReport report = problem.solve(state, t, kDt);
      state.update();
      t += kDt;
      if ((n + 1) % kSnapEvery == 0) {
        const bool have_mu = refresh_mu(*model, state);
        const double mu_mean =
            have_mu ? alouette_examples::global_mean(state.current("mu"),
                                                     problem.solver().grid())
                    : 0.0;
        const double F_now = report.metrics.get_double("lyapunov");
        const double c_now = alouette_examples::global_mean(
            state.current("c"), problem.solver().grid());
        vti_pp.execute(state, t, kDt, report.metrics);  // collective
        if (alouette_examples::is_rank0()) {
          std::printf("  t=%7.3f  F=%.10g  mean c=%.12g  mean mu=%.6g\n", t,
                      F_now, c_now, mu_mean);
        }
      }
    }

    // ---- 6. final report ---------------------------------------------------
    const double F1 = problem.lyapunov();
    const double c1 = alouette_examples::global_mean(
        state.current("c"), problem.solver().grid());
    if (alouette_examples::is_rank0()) {
      std::printf("  F(%ld) = %.10g\n", steps, F1);
      std::printf("  mean c drift = %.3g  (conserved by construction)\n",
                  c1 - c0);
      std::printf(
          "  wrote %s/grand_potential.pvd  (each frame carries phi, c AND mu)\n",
          out_dir.c_str());
      std::printf("  open in ParaView:  paraview %s/grand_potential.pvd\n",
                  out_dir.c_str());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "grand_potential: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
