// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file grain_growth.cxx
 * \brief Example 02: multi-phase grain growth -- four non-conserved fields on
 *        the composable FieldState + SpectralEvolutionProblem API.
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
#include "alouette/problems/PostProcessing.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

// Generated from free_energies/grain_growth.json: four non-conserved fields.
#include "free_energy_grain_growth.h"
#include "support.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int kN = 128;      ///< Cells per axis.
constexpr double kL = 64.0;  ///< Domain [0, 64)^2.
constexpr double kDt = 0.1;  ///< Time step.
constexpr long kSnapEvery = 30;  ///< Steps between frames.
constexpr int kGrains = 4;       ///< One field per grain (the model's layout).

const std::vector<std::string> kGrainFields = {"phi0", "phi1", "phi2", "phi3"};
const std::vector<std::string> kVtiFields = {"phi0", "phi1", "phi2", "phi3",
                                             "sumsq"};

/**
 * \brief Fill the four grain fields using analytic TanhCircleCoefficient ICs.
 *
 * Each field a is 1 inside grain a and 0 outside, with a tanh interface of
 * width sqrt(2 kappa / W) = sqrt(2) for this model. TanhCircleCoefficient
 * evaluates at global coordinates, so the IC is MPI-decomposition-independent.
 *
 * \param state FieldState holding `phi0..phi3`.
 * \param grid  Global periodic spectral grid.
 */
void init_grains(alouette::FieldState& state,
                 const alouette::SpectralGrid& grid) {
  const double radius = 0.18 * std::min(grid.Lx, grid.Ly);
  const double width = std::sqrt(2.0);
  const std::array<double, kGrains> cx = {0.25 * grid.Lx, 0.75 * grid.Lx,
                                          0.25 * grid.Lx, 0.75 * grid.Lx};
  const std::array<double, kGrains> cy = {0.25 * grid.Ly, 0.25 * grid.Ly,
                                          0.75 * grid.Ly, 0.75 * grid.Ly};
  for (int a = 0; a < kGrains; ++a) {
    const alouette::TanhCircleCoefficient grain_ic(cx[a], cy[a], radius, width,
                                                   1.0, 0.0);
    state.initialize_field(kGrainFields[static_cast<std::size_t>(a)], grain_ic,
                           0.0);
  }
}

/**
 * \brief Refresh the derived `sumsq = sum_a phi_a^2` field inside `state`.
 * \param state FieldState containing `phi0..phi3` and `sumsq`.
 */
void refresh_sumsq(alouette::FieldState& state) {
  alouette::Field<double>& dst = state.current("sumsq");
  const int nx = dst.extent(0);
  const int ny = dst.extent(1);
  const int nz = dst.extent(2);
  const auto views = state.const_views(kGrainFields);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        double sum = 0.0;
        for (const auto& u : views) {
          const double v = u.get().host(i, j, k);
          sum += v * v;
        }
        dst.host(i, j, k) = sum;
      }
    }
  }
}

}  // namespace

/**
 * \brief Example 02 entry point.
 * \param argc Argument count; forwarded to alouette::Runtime::init.
 * \param argv Argument vector; argv[1] = output directory, argv[2] = steps.
 * \return 0 on success, 1 if the run threw.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  const std::string out_dir = (argc > 1) ? argv[1] : "out_grain_growth";
  const long steps = (argc > 2) ? std::atol(argv[2]) : 600;

  int rc = 0;
  try {
    void* comm = alouette::Runtime::mpi_comm();

    // ---- 1. grid and decomposition-matched FieldState ----------------------
    const alouette::SpectralGrid2D grid(kN, kN, kL, kL);
    alouette::FieldState state = alouette_examples::make_periodic_state(
        grid, alouette::ExecutionKind::Host, alouette::FftKind::R2C, comm);
    for (const auto& name : kGrainFields) {
      state.add_field(name, true);
    }
    // Derived indicator stored without history (never stepped by the solver).
    state.add_field("sumsq", false);

    // ---- 2. initial state --------------------------------------------------
    init_grains(state, grid);
    refresh_sumsq(state);

    // ---- 3. model and SpectralEvolutionProblem -----------------------------
    auto model =
        std::make_shared<alouette::generated::FreeEnergy_grain_growth>();
    alouette::SpectralEvolutionProblem problem(
        "grain_growth", grid, alouette::ExecutionKind::Host, comm);
    problem.set_model(model, kGrainFields);
    problem.set_time_integrator("StabilizedSemiImplicit",
                                alouette::Parameters{{"fft", "r2c"}});

    // ---- 4. post-processing ------------------------------------------------
    // every = 1 because the time loop invokes vti_pp on exact snapshot steps
    // after refreshing the derived `sumsq` field.
    alouette::VtiPostProcessing vti_pp(out_dir, "grain_growth", kVtiFields, 1,
                                       comm);

    problem.initialize(state);

    const double F0 = problem.lyapunov();  // collective: every rank
    if (alouette_examples::is_rank0()) {
      std::printf("grain_growth: %dx%d, L=%g, dt=%g, steps=%ld, S=%g\n", kN, kN,
                  kL, kDt, steps, model->stabilization(0));
      std::printf("  F(0) = %.10g  (four grains of radius %.2f)\n", F0,
                  0.18 * kL);
    }

    // ---- 5. explicit user-owned time loop ----------------------------------
    double t = 0.0;
    for (long n = 0; n < steps; ++n) {
      const alouette::SolveReport report = problem.solve(state, t, kDt);
      state.update();
      t += kDt;
      if ((n + 1) % kSnapEvery == 0) {
        refresh_sumsq(state);
        vti_pp.execute(state, t, kDt, report.metrics);  // collective
        const double F_now = report.metrics.get_double("lyapunov");
        if (alouette_examples::is_rank0()) {
          std::printf("  t=%7.3f  F=%.10g\n", t, F_now);
        }
      }
    }

    // ---- 6. final report ---------------------------------------------------
    const double F1 = problem.lyapunov();
    if (alouette_examples::is_rank0()) {
      std::printf("  F(%ld) = %.10g  (%s)\n", steps, F1,
                  F1 < F0 ? "decreased" : "DID NOT DECREASE");
      std::printf("  wrote %s/grain_growth.pvd\n", out_dir.c_str());
      std::printf("  open in ParaView:  paraview %s/grain_growth.pvd\n",
                  out_dir.c_str());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "grain_growth: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
