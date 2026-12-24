// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file composable_multiphysics.cxx
 * \brief Example 19: composable MFEM/MGIS-style multiphysics loop combining
 *        Cahn-Hilliard evolution and periodic thermal homogenization.
 * \author Tommaso Barani
 */

#include "alouette/core/Coefficient.h"
#include "alouette/core/Execution.h"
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

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>

namespace {

constexpr int kNx = 32;
constexpr int kNy = 32;
constexpr double kLx = 32.0;
constexpr double kLy = 32.0;
constexpr double kDt = 0.05;
constexpr long kDefaultSteps = 20;
constexpr int kHomEvery = 5;
constexpr int kVtiEvery = 5;
constexpr double kRadius = 8.0;
constexpr double kWidth = 1.5;
constexpr double kPhi0 = -1.0;
constexpr double kPhi1 = 1.0;
constexpr double kCond0 = 1.0;
constexpr double kCond1 = 10.0;

/**
 * \brief Flatten nested Parameters maps into underscore-joined diagnostic keys.
 * \param prefix Prefix applied to keys in `src`.
 * \param src    Source parameters tree (may contain nested Parameters).
 * \param dst    Destination flat parameters object.
 */
void flatten_metrics(const std::string& prefix,
                     const alouette::Parameters& src,
                     alouette::Parameters& dst) {
  for (const auto& [key, val] : src.entries()) {
    const std::string flat_key = prefix.empty() ? key : (prefix + "_" + key);
    if (const auto* nested = val.try_parameters(); nested != nullptr) {
      flatten_metrics(flat_key, *nested, dst);
    } else {
      dst.set(flat_key, val);
    }
  }
}

}  // namespace

/**
 * \brief Example 19 entry point.
 * \param argc Argument count forwarded to alouette::Runtime::init.
 * \param argv Argument vector: optional argv[1] = out_dir, argv[2] = steps.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  const std::string out_dir = (argc > 1) ? argv[1] : "out_composable";
  const long steps = (argc > 2) ? std::atol(argv[2]) : kDefaultSteps;

  int rc = 0;
  try {
    void* comm = alouette::Runtime::mpi_comm();

    // ---- 1. parameters and global grid -------------------------------------
    const alouette::Parameters run_params{
        {"nx", kNx},       {"ny", kNy},       {"lx", kLx},
        {"ly", kLy},       {"dt", kDt},       {"steps", static_cast<int>(steps)},
        {"prop0", kCond0}, {"prop1", kCond1}, {"radius", kRadius},
        {"width", kWidth}};
    const alouette::SpectralGrid2D grid(
        run_params.get<int>("nx"), run_params.get<int>("ny"),
        run_params.get_double("lx"), run_params.get_double("ly"));

    // Query the exact r2c pencil layout so FieldState matches the solvers.
    const auto fft_layout = alouette::make_heffte_backend(
        alouette::FftKind::R2C, grid.Nx, grid.Ny, grid.Nz, comm);
    const auto lo = fft_layout->inbox_low();
    const auto hi = fft_layout->inbox_high();
    const int local_nx = hi[0] - lo[0] + 1;
    const int local_ny = hi[1] - lo[1] + 1;
    const int local_nz = hi[2] - lo[2] + 1;

    // ---- 2. shared two-state FieldState + analytic initial condition -------
    alouette::FieldState state(grid, alouette::ExecutionKind::Host, local_nx,
                               local_ny, local_nz, lo[0], lo[1], lo[2]);
    state.add_field("phi", true);

    const alouette::TanhCircleCoefficient ic(
        0.5 * grid.Lx, 0.5 * grid.Ly, run_params.get_double("radius"),
        run_params.get_double("width"), kPhi1, kPhi0);
    state.initialize_field("phi", ic, 0.0);

    // ---- 3. composable multiphysics problems -------------------------------
    auto model = std::make_shared<alouette::generated::FreeEnergy_spinodal_ch>();

    alouette::SpectralEvolutionProblem evolution(
        "ch", grid, alouette::ExecutionKind::Host, comm);
    evolution.set_model(model, {"phi"});
    evolution.set_time_integrator("StabilizedSemiImplicit",
                                  alouette::Parameters{{"fft", "r2c"}});

    alouette::HomogenizationProblem homogenization(
        "thermal_hom", grid, alouette::HomogenizationKind::Thermal,
        alouette::ExecutionKind::Host, comm);
    homogenization.set_phase_field("phi", kPhi0, kPhi1);
    homogenization.set_scalar_map(
        alouette::homogenization::composite::ScalarMap::HInterpolation,
        run_params.get_double("prop0"), run_params.get_double("prop1"));
    homogenization.set_cadence(kHomEvery);

    // ---- 4. coupling driver and post-processing ----------------------------
    alouette::StaggeredCoupling coupling(comm);
    coupling.add_problem(evolution);
    coupling.add_problem(homogenization);
    coupling.initialize(state);

    alouette::CsvDiagnosticsPostProcessing csv_pp(
        out_dir + "/diagnostics.csv", {"phi"}, comm, 1);
    alouette::VtiPostProcessing vti_pp(
        out_dir, "composable", {"phi"}, kVtiEvery, comm);

    if (alouette_examples::is_rank0()) {
      std::printf(
          "composable_multiphysics: %dx%d, L=%gx%g, dt=%g, steps=%ld, "
          "out=%s\n",
          grid.Nx, grid.Ny, grid.Lx, grid.Ly, kDt, steps, out_dir.c_str());
    }

    // ---- 5. explicit user-owned time loop ----------------------------------
    double t = 0.0;
    alouette::SolveReport last_report;
    for (long step = 0; step < steps; ++step) {
      last_report = coupling.execute(state, t, kDt);
      t += kDt;

      alouette::Parameters flat_metrics;
      flatten_metrics("", last_report.metrics, flat_metrics);
      csv_pp.execute(state, t, kDt, flat_metrics);
      vti_pp.execute(state, t, kDt, flat_metrics);
      coupling.execute_post_processings(state, t, kDt);
    }

    const double final_lyapunov = evolution.lyapunov();
    const auto& k_eff = homogenization.last_effective_tensor();
    if (alouette_examples::is_rank0()) {
      std::printf("  final t        = %.6f\n", t);
      std::printf("  final lyapunov = %.10g\n", final_lyapunov);
      if (k_eff.size() >= 5) {
        std::printf("  k_eff (xx, yy) = (%.8g, %.8g)\n", k_eff[0], k_eff[4]);
      }
      std::printf("  wrote %s/diagnostics.csv and %s/composable.pvd\n",
                  out_dir.c_str(), out_dir.c_str());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "composable_multiphysics: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
