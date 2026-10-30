// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_fission_gas_three_d.cxx
 * \brief Stage 5, gate `fission_gas.three_d`: the 3D manufactured solution and
 *        the exact 3D planar interface (docs/DESIGN_STAGE5_MULTID.md).
 * \author Tommaso Barani
 *
 * Stage 3 pinned the 2D model only; stage 4's gates are 1D and 2D. This gate
 * is the first to carry a genuine 3D state through the FissionGas model at
 * np = 1, and it pins the two things that can silently break in 3D:
 *
 *   1. the MMS with the mode c = c0 + A cos(kx x) cos(ky y) cos(kz z)
 *      exp(-lambda t), whose manufactured source exercises the y and z
 *      chain-rule terms of the flux (a model that dropped one axis, the F01
 *      class, fails it). The source is built in the mu form and converted to
 *      the c form exactly as the 2D stage-3 gate does (S_c = Va chi S_mu), with
 *      a uniform switching weight. 40 steps at dt and at dt/2, the maximum
 *      error below 5e-3 and the first-order ratio in [1.6, 2.5].
 *   2. the exact gamma = 3/2 planar state on a 3D grid, interfaces along x,
 *      uniform in y and z: the force against kappa eta'' cell by cell, the
 *      functional per interface against (sqrt(2)/3) sqrt(kappa m), and one
 *      step stationary. This pins the 3D dealiasing of the eta force and the
 *      3D gradient assembly of the functional at the one state whose value is
 *      analytic.
 *
 * THE CONFIGURATION. Nondimensional, the stage-3 gate's set: Va = 1, the
 * curvatures 1 and 4, the equilibria 0 and 1/2, D = 1, mobility 1 (frozen to
 * 0 where the gate needs it), kappa = 1, m = 1, the interaction table carrying
 * Kim's 0.922 (bubble-grain) and 1.5 (grain-grain).
 */
#include "alouette/core/Runtime.h"
#include "alouette/models/FissionGas.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

int checks = 0;

constexpr double kTwoPi = 6.283185307179586476925286766559;

void close(double actual, double expected, double tolerance, const char* name) {
  ++checks;
  const double scale = std::max({std::abs(expected), std::abs(actual), 1e-280});
  if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance * scale)
    throw std::runtime_error(std::string(name) + ": mismatch");
}

void require(bool value, const char* name) {
  ++checks;
  if (!value) throw std::runtime_error(name);
}

/// The switching weight of a state, transcribed from Kim's Eq. (8).
double switching_weight(double bubble, double grain) {
  const double q = bubble * bubble + grain * grain;
  return bubble * bubble / q;
}

/// The stage-5 nondimensional parameter set (docs/DESIGN_STAGE5_MULTID.md).
alouette::FissionGasParams stage5_params(std::size_t phases, double mobility) {
  alouette::FissionGasParams params;
  params.phases = phases;
  params.barrier_coeff = 1.0;
  params.kappa = 1.0;
  params.interaction.assign(phases * phases, 0.0);
  for (std::size_t i = 0; i < phases; ++i)
    for (std::size_t j = i + 1; j < phases; ++j) {
      const double value = (i == 0 || j == 0) ? 0.922 : 1.5;
      params.interaction[i * phases + j] = value;
      params.interaction[j * phases + i] = value;
    }
  params.mobility = mobility;
  params.stabilization = 0.0;
  params.atomic_volume = 1.0;
  params.gas = {1.0, 4.0, 0.0, 0.5};
  params.vacancy = {1.0, 4.0, 0.0, 0.5};
  params.diffusivity_gas = 1.0;
  params.diffusivity_vacancy = 1.0;
  params.reference_diffusivity_gas = 1.0;
  params.reference_diffusivity_vacancy = 1.0;
  params.production_gas = 0.0;
  params.production_vacancy = 0.0;
  return params;
}

/// The decreasing logistic kink and its second derivative divided by xi^2.
double kink(double x, double x0, double xi) {
  return 1.0 / (1.0 + std::exp((x - x0) / xi));
}
double kink_second(double x, double x0, double xi) {
  const double s = (x - x0) / xi;
  const double e = std::exp(s);
  if (!std::isfinite(e)) return 0.0;
  return e * (e - 1.0) / ((1.0 + e) * (1.0 + e) * (1.0 + e)) / (xi * xi);
}

/// The exact two-interface profile at the global x, returning eta_1.
double exact_eta1(double x, double x1, double x2, double xi) {
  return kink(x, x1, xi) + (1.0 - kink(x, x2, xi));
}

/// The maximum deviation of field 2 from the prescribed 3D manufactured
/// solution after the run, over the whole local slab.
double mms3d_error(const alouette::FissionGasParams& params,
                   const alouette::SpectralGrid& grid, double dt, int steps,
                   double amplitude, double decay) {
  alouette::FissionGas model(params);
  alouette::StabilizedSemiImplicit solver(grid, model, dt);
  for (int i = 0; i < grid.Nx; ++i) {
    const double x = grid.dx * (grid.ox0 + i);
    for (int j = 0; j < grid.Ny; ++j) {
      const double y = grid.dy * (grid.oy0 + j);
      for (int k = 0; k < grid.Nz; ++k) {
        const double z = grid.dz * (grid.oz0 + k);
        const double prescribed =
            0.2 + amplitude * std::cos(x) * std::cos(y) * std::cos(z);
        solver.field(0).host(i, j, k) = 0.3;
        solver.field(1).host(i, j, k) = 0.7;
        solver.field(2).host(i, j, k) = prescribed;
        solver.field(3).host(i, j, k) = prescribed;
      }
    }
  }
  for (int s = 0; s < steps; ++s) solver.step();
  const double t_end = dt * steps;
  double worst = 0.0;
  for (int i = 0; i < grid.Nx; ++i) {
    const double x = grid.dx * (grid.ox0 + i);
    for (int j = 0; j < grid.Ny; ++j) {
      const double y = grid.dy * (grid.oy0 + j);
      for (int k = 0; k < grid.Nz; ++k) {
        const double z = grid.dz * (grid.oz0 + k);
        const double prescribed =
            0.2 + amplitude * std::cos(x) * std::cos(y) * std::cos(z) *
                      std::exp(-decay * t_end);
        worst = std::max(worst,
                         std::abs(solver.field(2).host(i, j, k) - prescribed));
      }
    }
  }
  return worst;
}

}  // namespace

/**
 * \brief The stage-5 3D gate.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 when every check passed; 1 on the first failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  try {
    // ---- A: the 3D manufactured solution --------------------------------
    // The mode is (1,1,1) on L = (2 pi)^3, so lap of the oscillation is -3
    // times it. The order parameters are frozen (mobility 0) and the
    // switching weight is uniform, so the transport is a constant-
    // coefficient diffusion of D and the mu-form source reduces to
    // S_mu = dmu/dt - D lap mu.
    {
      const alouette::SpectralGrid grid(32, 32, 4, kTwoPi, kTwoPi, kTwoPi);
      const double amplitude = 0.05;
      const double decay = 0.3;
      const double dt = 0.01;
      const int steps = 40;

      alouette::FissionGasParams params = stage5_params(2, 0.0);
      // The manufactured source, in the mu form and converted to the c
      // form exactly as the 2D stage-3 gate does. With the uniform switching
      // weight h = switching_weight(0.3, 0.7):
      //   H = (1-h)/k_m + h/k_b,  c_eq = (1-h) c_ms + h c_bs,
      //   mu = Va (c - c_eq)/H,   chi = H/Va^2,   S_c = Va chi S_mu.
      const double h = switching_weight(0.3, 0.7);
      const double H = (1.0 - h) / 1.0 + h / 4.0;
      const double c_eq = (1.0 - h) * 0.0 + h * 0.5;
      const double chi = H / 1.0;  // Va = 1
      params.manufactured_source =
          [=](int field, double x, double y, double z, double t,
              double& value) -> bool {
            if (field != 2 && field != 3) return false;
            const double osc =
                std::cos(x) * std::cos(y) * std::cos(z) * std::exp(-decay * t);
            const double dc_dt = -amplitude * decay * osc;
            const double lap_c = -3.0 * amplitude * osc;  // k^2 = 1+1+1
            const double dmu_dt = dc_dt / H;               // Va = 1
            const double lap_mu = lap_c / H;
            const double s_mu = dmu_dt - 1.0 * lap_mu;     // D = 1
            value = 1.0 * chi * s_mu;                      // S_c = Va chi S_mu
            (void)c_eq;
            return true;
          };

      const double worst = mms3d_error(params, grid, dt, steps, amplitude, decay);
      require(std::isfinite(worst), "3D MMS error is finite");
      require(worst < 5e-3, "3D MMS reproduced (worst < 5e-3)");
      const double half_error =
          mms3d_error(params, grid, dt * 0.5, 2 * steps, amplitude, decay);
      const double ratio = worst / half_error;
      require(ratio > 1.6 && ratio < 2.5,
              "3D MMS first order: the error must halve when dt halves");
      std::cout << "GOLD fission_gas.mms3d_error computed=" << worst
                << " order_ratio=" << ratio << std::endl;
    }

    // ---- B: the exact 3D planar interface --------------------------------
    // The gamma = 3/2 two-kink state, interfaces along x, on a 3D grid. The
    // transverse cells are uniform, so the 3D transform must reproduce the
    // 1D result exactly; the force, energy and stationarity checks below
    // pin the 3D dealiasing and the 3D gradient assembly.
    {
      // The x resolution matches the 2D stage-4 G1 gate exactly (2048 cells
      // over 40 interface widths, dx = xi/12.8), so its 1e-9 energy and
      // 1e-10 stationarity tolerances carry over. The transverse cells are
      // uniform, which is the point: the 3D transform must reproduce the 1D
      // result exactly.
      const int nx = 2048, ny = 4, nz = 4;
      alouette::FissionGasParams params = stage5_params(3, 1.0);
      params.stabilization = 2.0;
      params.diffusivity_gas = 0.0;
      params.diffusivity_vacancy = 0.0;
      params.reference_diffusivity_gas = 0.0;
      params.reference_diffusivity_vacancy = 0.0;
      const double xi = std::sqrt(params.kappa / (2.0 * params.barrier_coeff));
      const double l = 4.0 * xi;             // the interface width
      const double lx = 40.0 * l;            // 40 widths, two interfaces
      const alouette::SpectralGrid grid(nx, ny, nz, lx, 2.0, 2.0);
      alouette::FissionGas model(params);
      alouette::StabilizedSemiImplicit solver(grid, model, 1.0);
      const double x1 = 0.25 * grid.Lx;
      const double x2 = 0.75 * grid.Lx;
      for (int i = 0; i < nx; ++i) {
        const double x = grid.dx * (grid.ox0 + i);
        const double eta1 = exact_eta1(x, x1, x2, xi);
        for (int j = 0; j < ny; ++j)
          for (int k = 0; k < nz; ++k) {
            solver.field(0).host(i, j, k) = 0.0;  // the bubble field is empty
            solver.field(1).host(i, j, k) = eta1;
            solver.field(2).host(i, j, k) = 1.0 - eta1;
            solver.field(3).host(i, j, k) = 0.0;  // the matrix coexistence
            solver.field(4).host(i, j, k) = 0.0;
          }
      }

      // (a) the force against kappa eta'' cell by cell, over the whole 3D
      // slab. N = -L force with L = 1 for the order parameters.
      {
        std::vector<alouette::Field<double>> probes;
        for (int a = 0; a < 5; ++a)
          probes.emplace_back("probe" + std::to_string(a), nx, ny, nz);
        alouette::ConstFields u;
        for (int a = 0; a < 5; ++a) u.emplace_back(std::cref(solver.field(a)));
        alouette::Fields n_out;
        for (auto& p : probes) n_out.emplace_back(std::ref(p));
        alouette::FieldDerivatives derivatives;
        derivatives.n_fields = 5;
        derivatives.dim = 3;  // the density path uses none of them
        model.explicit_rhs(u, derivatives, n_out);
        double worst_force = 0.0;
        double force_scale = 0.0;
        for (int i = 0; i < nx; ++i) {
          const double x = grid.dx * (grid.ox0 + i);
          const double expected =
              params.kappa *
              (kink_second(x, x1, xi) - kink_second(x, x2, xi));
          for (int j = 0; j < ny; ++j)
            for (int k = 0; k < nz; ++k) {
              const double force = -probes[1].host(i, j, k) / params.mobility;
              worst_force = std::max(worst_force, std::abs(force - expected));
              force_scale = std::max(force_scale, std::abs(expected));
            }
        }
        require(worst_force <= 1e-10 * force_scale,
                "3D the model force against kappa eta''");
      }

      // (b) the energy per interface: lyapunov over (2 interfaces * Ly*Lz).
      {
        const double energy = solver.lyapunov() / (2.0 * grid.Ly * grid.Lz);
        const double expected = std::sqrt(2.0) / 3.0 *
                                std::sqrt(params.kappa * params.barrier_coeff);
        close(energy, expected, 1e-9, "3D sigma_mm per interface");
        std::cout << "GOLD fission_gas.sigma_mm_3d computed=" << energy
                  << " reference=" << expected << std::endl;
      }

      // (c) one step leaves the exact state alone.
      solver.step();
      double worst_step = 0.0;
      for (int i = 0; i < nx; ++i) {
        const double x = grid.dx * (grid.ox0 + i);
        const double eta1 = exact_eta1(x, x1, x2, xi);
        for (int j = 0; j < ny; ++j)
          for (int k = 0; k < nz; ++k) {
            worst_step =
                std::max(worst_step,
                         std::abs(solver.field(1).host(i, j, k) - eta1));
            worst_step =
                std::max(worst_step,
                         std::abs(solver.field(2).host(i, j, k) - (1.0 - eta1)));
          }
      }
      require(worst_step <= 1e-10, "3D one step leaves the exact state alone");
      std::cout << "GOLD fission_gas.interface_step_3d computed=" << worst_step
                << " reference=0" << std::endl;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_fission_gas_three_d: %s\n", e.what());
    alouette::Runtime::finalize();
    return 1;
  }
  std::cout << "PASS: fission_gas.three_d (" << checks << " checks)" << std::endl;
  alouette::Runtime::finalize();
  return 0;
}
