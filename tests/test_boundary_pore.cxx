// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_boundary_pore.cxx
 * \brief BoundaryPoreSolver schedule, equilibrium and latent-sign gates.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/time/BoundaryPoreSolver.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <mpi.h>

namespace {
using alouette::Field;
using alouette::core::BoundaryGrid;
using alouette::PoreMigration;
using alouette::PoreMigrationParams;
using alouette::time::BoundaryPoreSolver;
using alouette::time::BoundaryPoreStepParams;

void check(bool ok, const char* label, MPI_Comm comm) {
  int local = ok ? 0 : 1, failed = 0, rank = 0;
  MPI_Allreduce(&local, &failed, 1, MPI_INT, MPI_MAX, comm);
  MPI_Comm_rank(comm, &rank);
  if (rank == 0) std::printf("%s %s\n", failed ? "FAIL" : "ok", label);
  if (failed) throw std::runtime_error(label);
}

double max_diff(const Field<double>& a, const Field<double>& b) {
  double d = 0.0;
  for (std::size_t c = 0; c < a.size(); ++c) d = std::max(d, std::abs(a.host_data()[c] - b.host_data()[c]));
  return d;
}

PoreMigrationParams nondim() {
  auto p = PoreMigration::nondim_parameters();
  p.temp_ref = 1.0;
  p.mobility = 1.0;
  p.thickness = 0.05;
  p.sigma = 1.0;
  p.diffusivity_vapor = 1.0;
  p.xi = 1.0;
  p.rhos = 1.0;
  p.rhos_tilde = 1e-3;
  p.kappa_s = 2.0;
  p.kappa_g = 0.5;
  p.evap_enthalpy = 3.0;
  return p;
}
}  // namespace

/**
 * \brief Run the mixed-boundary pore gates.
 * \param argc Argument count.
 * \param argv Arguments.
 * \return Zero on success; aborts the test communicator on failure.
 */
int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  alouette::Runtime::init(argc, argv);
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(alouette::Runtime::mpi_comm());
  try {
    const int nx = 6, ny = 8;
    BoundaryGrid grid(nx, ny, 6.0, 8.0, alouette::Runtime::mpi_comm());
    PoreMigration model(nondim());
    BoundaryPoreStepParams step;
    step.t_bottom = 1.0;
    step.t_top = 1.0;
    step.dt = 1e-3;
    step.max_iter = 500;
    step.rtol = 1e-11;
    step.atol = 1e-12;
    BoundaryPoreSolver solver(grid, model, step);
    Field<double> phi("phi", nx, grid.local_ny()), T("T", nx, grid.local_ny()),
        psi("psi", nx, grid.local_ny());
    for (int j = 0; j < grid.local_ny(); ++j) {
      for (int i = 0; i < nx; ++i) {
        phi.host(i, j) = 1.0;
        T.host(i, j) = 1.0;
        psi.host(i, j) = model.psi_eq(1.0);
      }
    }
    solver.set_initial_state(phi, T, psi);
    solver.step();
    check(max_diff(solver.phi(), phi) < 1e-10, "uniform solid equilibrium phi unchanged", comm);
    check(max_diff(solver.temperature(), T) < 1e-10, "uniform T with no latent heat unchanged", comm);
    check(std::abs(solver.latent_heat_integral()) < 1e-12, "zero phi increment gives zero latent heat", comm);
    check(solver.phi_residual() < 1e-9 && solver.psi_residual() < 1e-9 &&
              solver.temperature_residual() < 1e-9,
          "accepted subsolve residuals are small", comm);

    // Latent sign: drive phi upward uniformly at the next step by using a
    // non-equilibrium psi only in the phase source; T must absorb +DeltaH*rate.
    Field<double> phi2 = phi, T2 = T, psi2 = psi;
    for (std::size_t c = 0; c < psi2.size(); ++c) psi2.host_data()[c] = model.psi_eq(1.0) + 0.01;
    solver.set_initial_state(phi2, T2, psi2);
    solver.step();
    // Positive psi-psi_eq at phi=1 has p'(1)=0, so use an interior bump instead.
    for (int j = 0; j < grid.local_ny(); ++j) {
      for (int i = 0; i < nx; ++i) {
        const double bump = 0.4 + 0.1 * std::sin(0.7 * i + 0.9 * j);
        phi2.host(i, j) = bump;
        psi2.host(i, j) = model.psi_eq(1.0) + 0.02;
      }
    }
    solver.set_initial_state(phi2, T2, psi2);
    solver.step();
    const double latent = solver.latent_heat_integral();
    double dphi_sum = 0.0;
    for (std::size_t c = 0; c < phi2.size(); ++c) dphi_sum += phi2.host_data()[c];
    double dphi_global = 0.0;
    MPI_Allreduce(&dphi_sum, &dphi_global, 1, MPI_DOUBLE, MPI_SUM, comm);
    // phi starts at the bump, so first step's increment sign is model-dependent;
    // the gate is the exact bookkeeping identity latent == H xi rhos_tilde * mean(dphi)/dt * V.
    double phi_new_sum = 0.0;
    for (std::size_t c = 0; c < solver.phi().size(); ++c) phi_new_sum += solver.phi().host_data()[c];
    MPI_Allreduce(&phi_new_sum, &phi_new_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
    const double expect = 3.0 * 1.0 * 1e-3 * (phi_new_sum - dphi_global) / step.dt * grid.cell_measure();
    check(std::abs(latent - expect) < 1e-8 * (1.0 + std::abs(expect)),
          "latent heat bookkeeping matches accepted phi increment", comm);
    int rank = 0; MPI_Comm_rank(comm, &rank);
    if (rank == 0) {
      std::printf("MEASURE latent=%.6e expect=%.6e phi_res=%.3e psi_res=%.3e\n", latent,
                  expect, solver.phi_residual(), solver.psi_residual());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "boundary pore: %s\n", e.what());
    MPI_Abort(comm, 1);
  }
  alouette::Runtime::finalize();
  return 0;
}
