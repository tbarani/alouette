// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryPoreInitialization.cxx
 * \brief Analytic pore initialization and optional fixed-phase heat preparation.
 * \author Tommaso Barani
 */
#include "alouette/time/BoundaryPoreInitialization.h"

#include "alouette/core/Collective.h"
#include "../core/MpiComm.h"
#include "alouette/time/BoundaryPoreSolver.h"
#ifdef ALOUETTE_HAVE_GPU
#include "DeviceBoundaryPore.h"
#endif

#include <cmath>
#include <mpi.h>
#include <stdexcept>
#include <string>

namespace alouette::time {

std::optional<BoundaryPoreInitialHeat> initialize_boundary_pore(
    BoundaryPoreSolver& solver, const BoundaryPoreInitialConditions& initial,
    const BoundaryPoreInitialObserver& observe) {
  const auto& grid = solver.grid();
  const auto& model = solver.model();
  const auto& step = solver.step_params();
  std::string local_error;
  try {
    if (initial.mode != BoundaryPoreInitialization::Analytic)
      throw std::invalid_argument("test5-precalc is unavailable pending the W01 reference fixture");
    if (initial.prepare_heat && step.scheme != BoundaryPoreScheme::JointTest6)
      throw std::invalid_argument("--prepare-heat requires joint-test6");
    if (!(initial.radius > 0.0) || !std::isfinite(initial.radius) ||
        !std::isfinite(initial.center_x) || !std::isfinite(initial.center_y) ||
        !std::isfinite(initial.temperature) || !std::isfinite(initial.gradient))
      throw std::invalid_argument(
          "initial pore geometry and thermal profile must be finite with positive radius");
  } catch (const std::exception& e) {
    local_error = e.what();
  }
  const std::string refusal =
      core::collective_failure(local_error.empty(), local_error, grid.communicator());
  if (!refusal.empty()) {
    throw std::invalid_argument(refusal);
  }
  if (grid.size() > 1) {
    const double local_params[7] = {
        static_cast<double>(initial.mode),
        initial.prepare_heat ? 1.0 : 0.0,
        initial.radius,
        initial.center_x,
        initial.center_y,
        initial.temperature,
        initial.gradient};
    double root_params[7] = {local_params[0], local_params[1], local_params[2],
                             local_params[3], local_params[4], local_params[5],
                             local_params[6]};
    MPI_Bcast(root_params, 7, MPI_DOUBLE, 0,
              core::to_mpi_comm(grid.communicator()));
    bool same = true;
    for (int i = 0; i < 7; ++i) {
      if (local_params[i] != root_params[i]) {
        same = false;
        break;
      }
    }
    const std::string mismatch = core::collective_failure(
        same, "initialize_boundary_pore: initial conditions must match on all ranks",
        grid.communicator());
    if (!mismatch.empty()) {
      throw std::invalid_argument(mismatch);
    }
  }

  Field<double> phi("phi", grid.nx(), grid.local_ny());
  Field<double> temperature("T", grid.nx(), grid.local_ny());
  Field<double> potential("psi", grid.nx(), grid.local_ny());
  const double eps = model.params().thickness;
  const double midpoint = grid.y_origin() + 0.5 * grid.ly();
  core::collective_guard(grid.communicator(), "analytic pore initialization", [&] {
    for (int j = 0; j < grid.local_ny(); ++j) {
      const double y = grid.y_center(grid.local_y0() + j);
      const double t = initial.temperature - initial.gradient * (y - midpoint);
      if (!std::isfinite(t) || t <= 0.0)
        throw std::invalid_argument("analytic temperature must be positive and finite");
      const double psi = model.psi_eq(t);
      for (int i = 0; i < grid.nx(); ++i) {
        const double r = std::hypot(grid.x_center(i) - initial.center_x, y - initial.center_y);
        phi.host(i, j) = 0.5 + 0.5 * std::tanh((r - initial.radius) / eps);
        temperature.host(i, j) = t;
        potential.host(i, j) = psi;
      }
    }
  });
  const auto emit = [&](const char* name, const Field<double>& t) {
    if (observe) observe(name, phi, t, potential);
  };
  emit("analytic_ic", temperature);
  if (!initial.prepare_heat) {
    solver.set_initial_state(phi, temperature, potential);
    return std::nullopt;
  }
#ifdef ALOUETTE_HAVE_GPU
  if (solver.cuda_) {
    BoundaryPoreState seed(grid);
    seed.phi = std::move(phi);
    seed.temperature = std::move(temperature);
    seed.psi = std::move(potential);
    return solver.cuda_->prepare(solver, &seed, observe);
  }
#endif

  // The demonstration retains the analytic temperature as T_b. No phase
  // solve or physical step is performed.
  auto& heat = solver.joint_heat();
  Field<double> conductivity("prepare_k", grid.nx(), grid.local_ny());
  Field<double> zero("prepare_zero", grid.nx(), grid.local_ny());
  for (std::size_t c = 0; c < phi.size(); ++c) {
    conductivity.host_data()[c] = model.conductivity(phi.host_data()[c]);
    zero.host_data()[c] = 0.0;
  }
  heat.set_conductivity(conductivity);
  heat.set_source(zero);
  heat.solve(step.max_iter, step.rtol, step.atol);
  const auto& heated = heat.temperature();
  core::collective_guard(grid.communicator(), "prepared pore temperature", [&] {
    for (std::size_t c = 0; c < heated.size(); ++c) {
      const double t = heated.host_data()[c];
      if (!std::isfinite(t) || t <= 0.0)
        throw std::runtime_error("steady heat temperature must be positive and finite");
    }
  });
  emit("after_steady_heat", heated);
  for (std::size_t c = 0; c < potential.size(); ++c)
    potential.host_data()[c] = model.psi_eq(heated.host_data()[c]);
  emit("after_potential_update", heated);
  const BoundaryPoreInitialHeat report{heat.iterations(), heat.residual(),
                                      heat.boundary_heat_out(0), heat.boundary_heat_out(1)};
  BoundaryPoreState state(grid);
  state.phi = phi;
  state.temperature = heated;
  state.psi = potential;
  state.phi_history = phi;
  state.temperature_history = temperature;
  state.psi_history = potential;
  solver.restore_state(state);
  return report;
}

}  // namespace alouette::time
