// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file coupled_thermal.cxx
 * \brief Example 04: coupled thermal / phase-field on the composable
 *        FieldState + SpectralEvolutionProblem API with derived `T` and
 *        `alpha` fields refreshed for VTI output.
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
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

#include "support.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kN = 64;         ///< Cells per axis.
constexpr double kL = 8.0;     ///< Domain [0, 8)^2.
constexpr double kDt = 1e-3;   ///< Time step (thermal diffusion needs a small
                               ///< one; the diffusion part itself is
                               ///< unconditionally stable, the couplings are
                               ///< not -- see docs/DESIGN_MOBILITY_CEILING.md).
constexpr long kSnapEvery = 200;  ///< Steps between frames.
constexpr double kTM = 1.0;       ///< Melting temperature.
constexpr double kSeedRadius = 0.3 * kL;  ///< Radius of the solid seed.

/**
 * \brief Initialize a solid tanh seed for `phi` and consistent enthalpy `H`.
 *
 * `phi` uses `TanhCircleCoefficient` evaluated at global coordinates; `H` is
 * set from the model's own `enthalpy(phi, t0)` (`H = c_p T - S_L h(phi)`) and
 * mirrored into `previous("H")`.
 *
 * \param state        FieldState holding `phi` and `H`.
 * \param grid         Global periodic spectral grid.
 * \param model        ThermalPhaseField model used for `enthalpy()`.
 * \param undercooling Liquid undercooling `T_m - T0`.
 */
void init_solid_seed(alouette::FieldState& state,
                     const alouette::SpectralGrid& grid,
                     const alouette::ThermalPhaseField& model,
                     double undercooling) {
  const double width = std::sqrt(2.0 * model.gradient_coeff(0));
  const double t0 = kTM - undercooling;
  const alouette::TanhCircleCoefficient phi_ic(
      0.5 * grid.Lx, 0.5 * grid.Ly, kSeedRadius, width, 1.0, 0.0);
  state.initialize_field("phi", phi_ic, 0.0);

  const alouette::Field<double>& phi = state.current("phi");
  alouette::Field<double>& H = state.current("H");
  const int nx = phi.extent(0);
  const int ny = phi.extent(1);
  const int nz = phi.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        H.host(i, j, k) = model.enthalpy(phi.host(i, j, k), t0);
      }
    }
  }
  state.previous("H").copy_from(H);
}

/**
 * \brief Refresh the derived `T` and `alpha` fields inside `state`.
 * \param model ThermalPhaseField model recovering `T` and `alpha`.
 * \param state FieldState holding `phi`, `H`, `T`, and `alpha`.
 */
void refresh_derived(const alouette::ThermalPhaseField& model,
                     alouette::FieldState& state) {
  const alouette::ConstFields us{std::cref(state.current("phi")),
                                 std::cref(state.current("H"))};
  model.derived_field("T", us, state.current("T"));
  model.derived_field("alpha", us, state.current("alpha"));
}

}  // namespace

/**
 * \brief Example 04 entry point.
 * \param argc Argument count; forwarded to alouette::Runtime::init.
 * \param argv Argument vector; argv[1] = output directory, argv[2] = steps,
 *             argv[3] = undercooling.
 * \return 0 on success, 1 if the run threw.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  const std::string out_dir = (argc > 1) ? argv[1] : "out_coupled_thermal";
  const long steps = (argc > 2) ? std::atol(argv[2]) : 2000;
  const double undercooling = (argc > 3) ? std::atof(argv[3]) : 0.5;

  int rc = 0;
  try {
    void* comm = alouette::Runtime::mpi_comm();

    // ---- 1. model ----------------------------------------------------------
    alouette::ThermalPhaseFieldParams p;
    p.alpha_alpha = 3.0;  // solid (phi = 1): the high-conductivity phase
    p.alpha_beta = 1.0;   // liquid (phi = 0)
    p.latent = 0.4;       // S_L = L / c_p
    p.melting = kTM;
    p.cp = 1.0;
    p.W = 1.0;            // barrier height
    p.kappa = 1.0;        // gradient coefficient
    p.L_phi = 1.0;        // well below the mobility ceiling (~3)
    p.stabilization = 0.1;
    auto model = std::make_shared<alouette::ThermalPhaseField>(p);

    // ---- 2. grid and decomposition-matched FieldState ----------------------
    const alouette::SpectralGrid2D grid(kN, kN, kL, kL);
    alouette::FieldState state = alouette_examples::make_periodic_state(
        grid, alouette::ExecutionKind::Host, alouette::FftKind::R2C, comm);
    state.add_field("phi", true);
    state.add_field("H", true);
    // T and alpha are derived from (phi, H); they carry no history.
    state.add_field("T", false);
    state.add_field("alpha", false);

    // ---- 3. initial state --------------------------------------------------
    init_solid_seed(state, grid, *model, undercooling);
    refresh_derived(*model, state);

    // ---- 4. SpectralEvolutionProblem ---------------------------------------
    // Only the evolved fields {"phi", "H"} are passed to set_model(); derived
    // fields "T" and "alpha" are never written by solve().
    alouette::SpectralEvolutionProblem problem(
        "coupled_thermal", grid, alouette::ExecutionKind::Host, comm);
    const std::vector<std::string> evolved_fields = {"phi", "H"};
    problem.set_model(model, evolved_fields);
    if (problem.writes() != evolved_fields) {
      throw std::logic_error(
          "coupled_thermal: SpectralEvolutionProblem::writes() mismatch");
    }
    problem.set_time_integrator("StabilizedSemiImplicit",
                                alouette::Parameters{{"fft", "r2c"}});

    // ---- 5. post-processing ------------------------------------------------
    // every = 1 because the loop refreshes T and alpha on exact snapshot steps.
    alouette::VtiPostProcessing vti_pp(
        out_dir, "coupled_thermal", {"phi", "H", "T", "alpha"}, 1, comm);

    problem.initialize(state);

    const double H0 = alouette_examples::global_mean(
        state.current("H"), problem.solver().grid());
    if (alouette_examples::is_rank0()) {
      std::printf("coupled_thermal: %dx%d, L=%g, dt=%g, steps=%ld\n", kN, kN,
                  kL, kDt, steps);
      std::printf("  solid seed r=%.3f in liquid T=%.2f (T_m=%g, S_L=%g)\n",
                  kSeedRadius, kTM - undercooling, kTM, p.latent);
      std::printf("  mean H(0) = %.12g\n", H0);
    }

    // ---- 6. explicit user-owned time loop ----------------------------------
    double t = 0.0;
    for (long n = 0; n < steps; ++n) {
      const alouette::SolveReport report = problem.solve(state, t, kDt);
      state.update();
      t += kDt;
      if ((n + 1) % kSnapEvery == 0) {
        refresh_derived(*model, state);
        double tmin = 0.0;
        double tmax = 0.0;
        alouette_examples::global_min_max(state.current("T"), tmin, tmax);
        const double H_now = alouette_examples::global_mean(
            state.current("H"), problem.solver().grid());
        const double phi_mean = alouette_examples::global_mean(
            state.current("phi"), problem.solver().grid());
        vti_pp.execute(state, t, kDt, report.metrics);  // collective
        if (alouette_examples::is_rank0()) {
          std::printf(
              "  t=%6.3f  mean phi=%.4f  T in [%.4f, %.4f]  mean H=%.12g\n", t,
              phi_mean, tmin, tmax, H_now);
        }
      }
    }

    // ---- 7. final report ---------------------------------------------------
    const double H1 = alouette_examples::global_mean(
        state.current("H"), problem.solver().grid());
    if (alouette_examples::is_rank0()) {
      std::printf("  mean H drift = %.3g  (conserved to roundoff; this is the\n"
                  "                   check for this model -- NOT lyapunov())\n",
                  H1 - H0);
      std::printf(
          "  wrote %s/coupled_thermal.pvd  (each frame carries phi, H, T AND "
          "alpha)\n",
          out_dir.c_str());
      std::printf("  open in ParaView:  paraview %s/coupled_thermal.pvd\n",
                  out_dir.c_str());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "coupled_thermal: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
