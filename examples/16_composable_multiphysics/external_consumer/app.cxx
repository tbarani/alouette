// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file app.cxx
 * \brief Out-of-tree consumer loading a Schema v2 Cahn-Hilliard plugin and
 *        verifying runtime parameter overrides without recompilation.
 * \author Tommaso Barani
 */

#include "alouette/core/Coefficient.h"
#include "alouette/core/Execution.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/physics/PhysicsPlugin.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

#include <mpi.h>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

/// \cond
#ifndef ALOUETTE_CUSTOM_CH_PLUGIN
#define ALOUETTE_CUSTOM_CH_PLUGIN ""
#endif
/// \endcond

namespace {

constexpr int kNx = 32;
constexpr int kNy = 32;
constexpr double kLx = 32.0;
constexpr double kLy = 32.0;
constexpr double kDt = 0.05;
constexpr int kSteps = 5;
constexpr double kOverrideKappa = 0.25;
constexpr double kOverrideM = 2.0;
constexpr double kOverrideW = 1.5;
constexpr double kTol = 1e-12;

/**
 * \brief Compute globally integrated mass of a Host field over the domain.
 * \param field Local field slab.
 * \param geom  Geometry metadata supplying cell spacing.
 * \param comm  MPI communicator for global reduction.
 * \return Global volume integral of `field`.
 */
double global_mass(const alouette::Field<double>& field,
                   const alouette::CoefficientGrid& geom, MPI_Comm comm) {
  const double* data = field.host_data();
  double local_sum = 0.0;
  for (std::size_t i = 0; i < field.size(); ++i) {
    local_sum += data[i];
  }
  double total_sum = 0.0;
  MPI_Allreduce(&local_sum, &total_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
  return total_sum * geom.dx() * geom.dy() * geom.dz();
}

}  // namespace

/**
 * \brief Out-of-tree plugin consumer entry point.
 * \param argc Argument count forwarded to alouette::Runtime::init.
 * \param argv Argument vector: optional argv[1] overrides the plugin path.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  int rc = 0;
  try {
    const std::string plugin_path =
        (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0')
            ? std::string(argv[1])
            : std::string(ALOUETTE_CUSTOM_CH_PLUGIN);
    if (plugin_path.empty()) {
      throw std::invalid_argument(
          "provide plugin path via argv[1] or ALOUETTE_CUSTOM_CH_PLUGIN");
    }

    void* comm = alouette::Runtime::mpi_comm();
    const alouette::SpectralGrid2D grid(kNx, kNy, kLx, kLy);
    const auto fft_layout = alouette::make_heffte_backend(
        alouette::FftKind::R2C, grid.Nx, grid.Ny, grid.Nz, comm);
    const auto lo = fft_layout->inbox_low();
    const auto hi = fft_layout->inbox_high();

    alouette::FieldState state(grid, alouette::ExecutionKind::Host,
                               hi[0] - lo[0] + 1, hi[1] - lo[1] + 1,
                               hi[2] - lo[2] + 1, lo[0], lo[1], lo[2]);
    state.add_field("phi", true);
    const alouette::TanhCircleCoefficient ic(0.5 * kLx, 0.5 * kLy, 8.0, 1.5,
                                             1.0, -1.0);
    state.initialize_field("phi", ic, 0.0);

    // Load default plugin parameters first.
    auto default_model = alouette::load_physics(plugin_path, "custom_ch");
    const double default_kappa = default_model->gradient_coeff(0);

    // Reload the exact same .so with runtime parameter overrides.
    const alouette::Parameters overrides{
        {"M", kOverrideM}, {"kappa", kOverrideKappa}, {"W", kOverrideW}};
    std::shared_ptr<alouette::Model> model =
        alouette::load_physics(plugin_path, "custom_ch", overrides);
    if (std::fabs(model->gradient_coeff(0) - kOverrideKappa) > kTol) {
      throw std::runtime_error("runtime kappa override did not take effect");
    }

    alouette::SpectralEvolutionProblem evo(
        "custom_ch_evo", grid, alouette::ExecutionKind::Host, comm);
    evo.set_model(model, {"phi"});
    evo.initialize(state);

    double t = 0.0;
    for (int step = 0; step < kSteps; ++step) {
      (void)evo.solve(state, t, kDt);
      state.update();
      t += kDt;
    }

    const double mass = global_mass(state.current("phi"), state.geometry(),
                                    MPI_COMM_WORLD);
    const double lyap = evo.lyapunov();
    if (rank == 0) {
      std::printf("out_of_tree_app: loaded %s\n", plugin_path.c_str());
      std::printf("  kappa default=%.6g -> override=%.6g (verified)\n",
                  default_kappa, model->gradient_coeff(0));
      std::printf("  final mass     = %.12g\n", mass);
      std::printf("  final lyapunov = %.10g\n", lyap);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "out_of_tree_app: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
