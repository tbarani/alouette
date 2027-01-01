// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_fission_gas.cxx
 * \brief The stage-3 checks: the diffusion rate, the inventory budgets, the
 *        manufactured solution, the reference split and the dissipation.
 * \author Tommaso Barani
 */
#include "alouette/models/FissionGas.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/StabilizedSemiImplicit.h"

// The generated kernels, so the check can compare the MODEL's assembly
// against the kernel it is supposed to be calling.
#include "fission_gas_interpolation.h"
#include "fission_gas_thermodynamics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int checks = 0;

/// The dimensionless parameter set the checks run on.
struct Config {
  double atomic_volume{1.0};
  double curvature_matrix{1.0};
  double curvature_bubble{4.0};
  double equilibrium_matrix{0.0};
  double equilibrium_bubble{0.5};
  double diffusivity{1.0};
  double reference{1.0};
  double mobility{1.0};
  double kappa{1.0};
  double barrier{1.0};
  double production{0.0};
  double stabilization{0.0};
};

/// Kim's interaction coefficients: the bubble-grain and the grain-grain.
constexpr double kBubbleInteraction = 0.922;
constexpr double kGrainInteraction = 1.5;

alouette::FissionGasParams makeParams(const Config& config,
                                        std::size_t phases) {
  alouette::FissionGasParams params;
  params.phases = phases;
  params.barrier_coeff = config.barrier;
  params.kappa = config.kappa;
  params.interaction.assign(phases * phases, 0.0);
  for (std::size_t i = 0; i < phases; ++i) {
    for (std::size_t j = i + 1; j < phases; ++j) {
      const double value = (i == 0 || j == 0) ? kBubbleInteraction
                                              : kGrainInteraction;
      params.interaction[i * phases + j] = value;
      params.interaction[j * phases + i] = value;
    }
  }
  params.mobility = config.mobility;
  params.stabilization = config.stabilization;
  params.atomic_volume = config.atomic_volume;
  params.gas.curvature_matrix = config.curvature_matrix;
  params.gas.curvature_bubble = config.curvature_bubble;
  params.gas.equilibrium_matrix = config.equilibrium_matrix;
  params.gas.equilibrium_bubble = config.equilibrium_bubble;
  params.vacancy = params.gas;
  params.diffusivity_gas = config.diffusivity;
  params.diffusivity_vacancy = config.diffusivity;
  params.reference_diffusivity_gas = config.reference;
  params.reference_diffusivity_vacancy = config.reference;
  params.production_gas = config.production;
  params.production_vacancy = config.production;
  return params;
}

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

/// The amplitude of the x-mode of a field, on the whole grid (np = 1).
double modeAmplitude(const alouette::Field<double>& field,
                      const alouette::SpectralGrid& grid) {
  const int nx = field.extent(0);
  const int ny = field.extent(1);
  const int nz = field.extent(2);
  double sum = 0.0;
  for (int i = 0; i < nx; ++i) {
    const double cosine = std::cos(grid.dx * (grid.ox0 + i));
    for (int j = 0; j < ny; ++j) {
      for (int k = 0; k < nz; ++k) {
        sum += field.host(i, j, k) * cosine;
      }
    }
  }
  return 2.0 * sum / static_cast<double>(nx * ny * nz);
}

/// The integral of a field over the whole grid.
double integral(const alouette::Field<double>& field,
                const alouette::SpectralGrid& grid) {
  const int nx = field.extent(0);
  const int ny = field.extent(1);
  const int nz = field.extent(2);
  double sum = 0.0;
  for (int i = 0; i < nx; ++i) {
    for (int j = 0; j < ny; ++j) {
      for (int k = 0; k < nz; ++k) {
        sum += field.host(i, j, k);
      }
    }
  }
  return sum * grid.dx * grid.dy * grid.dz;
}

/// The switching weight of a state, transcribed from Kim's Eq. (8).
double switchingWeight(double bubble, double grain) {
  const double q = bubble * bubble + grain * grain;
  return bubble * bubble / q;
}

/// The measured decay rate of the gas inventory's x-mode, over a fixed final
/// time. The order parameters are frozen and the switching weight is
/// uniform, so the transport is a constant-coefficient diffusion and the
/// rate has a closed form to converge to.
double measureRate(const Config& config, const alouette::SpectralGrid& grid,
                    double dt) {
  alouette::FissionGas model(makeParams(config, 2));
  alouette::StabilizedSemiImplicit solver(grid, model, dt);
  for (int i = 0; i < grid.Nx; ++i) {
    for (int j = 0; j < grid.Ny; ++j) {
      solver.field(0).host(i, j) = 0.3;
      solver.field(1).host(i, j) = 0.7;
      solver.field(2).host(i, j) =
          0.2 + 0.05 * std::cos(grid.dx * (grid.ox0 + i));
      solver.field(3).host(i, j) =
          0.2 + 0.05 * std::cos(grid.dx * (grid.ox0 + i));
    }
  }
  const double before = modeAmplitude(solver.field(2), grid);
  const int steps = static_cast<int>(std::lround(1.0 / dt));
  for (int s = 0; s < steps; ++s) {
    solver.step();
  }
  const double after = modeAmplitude(solver.field(2), grid);
  return -std::log(after / before) / (dt * steps);
}

/// The error of the manufactured solution after a run: the maximum
/// deviation from the prescribed solution, over the grid.
double mmsError(const alouette::FissionGasParams& params,
                 const alouette::SpectralGrid& grid, double dt, int steps,
                 double amplitude, double k_wave, double decay) {
  alouette::FissionGas model(params);
  alouette::StabilizedSemiImplicit solver(grid, model, dt);
  for (int i = 0; i < grid.Nx; ++i) {
    for (int j = 0; j < grid.Ny; ++j) {
      const double x = grid.dx * (grid.ox0 + i);
      const double prescribed =
          0.2 + amplitude * std::cos(k_wave * x) * std::exp(-decay * 0.0);
      solver.field(0).host(i, j) = 0.3;
      solver.field(1).host(i, j) = 0.7;
      solver.field(2).host(i, j) = prescribed;
      solver.field(3).host(i, j) = prescribed;
    }
  }
  for (int s = 0; s < steps; ++s) {
    solver.step();
  }
  const double t_end = dt * steps;
  double worst = 0.0;
  for (int i = 0; i < grid.Nx; ++i) {
    for (int j = 0; j < grid.Ny; ++j) {
      const double x = grid.dx * (grid.ox0 + i);
      const double prescribed =
          0.2 + amplitude * std::cos(k_wave * x) * std::exp(-decay * t_end);
      worst = std::max(worst, std::abs(solver.field(2).host(i, j) -
                                        prescribed));
    }
  }
  return worst;
}

/// Check full-grid equilibrium with live diffusion, including out-of-band modes.
void checkTransportEquilibrium(const alouette::SpectralGrid& grid) {
  Config config;
  config.mobility = 0.0;
  config.atomic_volume = 0.8;
  constexpr double dt = 0.0005;
  for (const double reference : {0.0, 0.5, 1.0, 2.0}) {
    config.reference = reference;
    auto params = makeParams(config, 2);
    params.vacancy = {2.0, 3.0, 0.03, 0.4};
    params.diffusivity_vacancy = 0.5;
    params.reference_diffusivity_vacancy = reference * params.diffusivity_vacancy;
    const alouette::FissionGas model(params);
    const auto run_case = [&](alouette::StabilizedSemiImplicit& solver) {
      // Uniform mu_g=0 and mu_v=0.02 on the original samples, not on
      // separately projected concentrations and order parameters.
      const auto initial = [&](int i, int j) {
        const double x = grid.dx * (grid.ox0 + i);
        const double y = grid.dy * (grid.oy0 + j);
        const double bubble = 0.5 + 0.2 * std::cos(x) + 0.15 * std::sin(24.0 * y);
        const double grain = 1.0 - bubble;
        const double h = switchingWeight(bubble, grain);
        const auto& v = params.vacancy;
        const double vacancy = (1.0 - h) * v.equilibrium_matrix +
                               h * v.equilibrium_bubble +
                               0.02 / params.atomic_volume *
                                   ((1.0 - h) / v.curvature_matrix + h / v.curvature_bubble);
        return std::array{bubble, grain, h * params.gas.equilibrium_bubble, vacancy};
      };
      for (int i = 0; i < grid.Nx; ++i) {
        for (int j = 0; j < grid.Ny; ++j) {
          const auto values = initial(i, j);
          for (int a = 0; a < 4; ++a) solver.field(a).host(i, j) = values[a];
        }
      }
      for (int step = 0; step < 8; ++step) solver.step();
      double worst = 0.0;
      for (int i = 0; i < grid.Nx; ++i) {
        for (int j = 0; j < grid.Ny; ++j) {
          const auto values = initial(i, j);
          for (int a = 0; a < 4; ++a) {
            const double error = std::abs(solver.field(a).host(i, j) - values[a]);
            if (!std::isfinite(error)) throw std::runtime_error("G10 non-finite equilibrium");
            worst = std::max(worst, error);
          }
        }
      }
      std::cout << "G10 equilibrium reference=" << reference << " worst=" << worst << '\n';
      require(worst < 1e-12, "G10 uniform chemical potentials must not move inventory");

      // A resolved perturbation must relax, without disturbing vacancy equilibrium.
      for (int i = 0; i < grid.Nx; ++i) {
        for (int j = 0; j < grid.Ny; ++j) {
          solver.field(2).host(i, j) += 0.01 * std::cos(grid.dx * (grid.ox0 + i));
        }
      }
      // Discard any ABM history from before the perturbation.
      solver.setDt(0.5 * dt);
      const double before = modeAmplitude(solver.field(2), grid);
      const double total = integral(solver.field(2), grid);
      solver.step();
      require(modeAmplitude(solver.field(2), grid) < before - 1e-7,
              "G10 live gas transport must relax a perturbation");
      close(integral(solver.field(2), grid), total, 1e-12, "G10 gas conservation");
      for (int i = 0; i < grid.Nx; ++i) {
        for (int j = 0; j < grid.Ny; ++j) {
          if (!(std::abs(solver.field(3).host(i, j) - initial(i, j)[3]) < 1e-12)) {
            throw std::runtime_error("G10 gas perturbation disturbed equilibrated vacancies");
          }
        }
      }
    };
    alouette::StabilizedSemiImplicit ssi(grid, model, dt);
    run_case(ssi);
    alouette::AdamsBashforthMoulton abm(grid, model, dt, nullptr, alouette::FftKind::C2C);
    abm.setCorrectorSteps(1);
    run_case(abm);
  }

  // With chi varying only in y and mu proportional to cos(x), the
  // perturbation decays at D=1 on every row. AB1 followed by AM2 gives
  // 1-dt+dt²/2. Reusing the old state in the corrector gives only 1-dt.
  config.reference = 0.0;
  const alouette::FissionGas model(makeParams(config, 2));
  alouette::AdamsBashforthMoulton solver(grid, model, dt);
  solver.setCorrectorOrder(2);
  solver.setCorrectorSteps(1);
  for (int i = 0; i < grid.Nx; ++i) {
    for (int j = 0; j < grid.Ny; ++j) {
      const double h = 0.5 + 0.3 * std::cos(grid.dy * (grid.oy0 + j));
      solver.field(0).host(i, j) = std::sqrt(h);
      solver.field(1).host(i, j) = std::sqrt(1.0 - h);
      solver.field(2).host(i, j) =
          0.5 * h + 0.05 * (1.0 - h + h / 4.0) * std::cos(grid.dx * (grid.ox0 + i));
      solver.field(3).host(i, j) = 0.5 * h;
    }
  }
  solver.step();
  for (int i = 0; i < grid.Nx; ++i) {
    for (int j = 0; j < grid.Ny; ++j) {
      const double h = 0.5 + 0.3 * std::cos(grid.dy * (grid.oy0 + j));
      const double amplitude = 0.05 * (1.0 - h + h / 4.0);
      const double expected = 0.5 * h + amplitude * (1.0 - dt + dt * dt / 2.0) *
                                            std::cos(grid.dx * (grid.ox0 + i));
      close(solver.field(2).host(i, j), expected, 1e-11,
            "G10 chemical potential must follow the ABM stage");
    }
  }
}

}  // namespace

/**
 * \brief The stage-3 checks.
 * \return 0 when every check passed, 1 on the first failure.
 */
int run() {
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  // A 2D grid (the house's convention: Nx by Ny, with Nz = 1). A
  // degenerate one-cell y direction would exercise neither the
  // transverse flux nor the two-dimensional dealiasing.
  const alouette::SpectralGrid grid(64, 64, kTwoPi, kTwoPi);
  const int n_grid = grid.Nx;
  const int m_grid = grid.Ny;
  try {
    // ---- G0: the factory against Kim's Table 1 --------------------------
    // `kimParameters()` is a CALLABLE TOO, and nothing compared it to the
    // table for two stages: it set the barrier, kappa and the interaction
    // table but never the species parabolas, so the vacancy bubble
    // equilibrium was 0.454 instead of 0.546 (a 10% error in the
    // Gibbs-Thomson closure that every check missed because they either set
    // their own species or read the ratio, which is delta_c-insensitive).
    // This pins the factory's whole surface, including the header's claim
    // that a default-constructed FissionGasParams is Kim's Table 1.
    {
      const alouette::FissionGasParams two =
          alouette::FissionGas::kimParameters(2);
      require(two.phases == 3, "G0 phases = grains + 1 (the bubble)");
      close(two.barrier_coeff, 1.875e7, 1e-15, "G0 m = 6 sigma_GB / l");
      close(two.kappa, 5.4e-7, 1e-15, "G0 kappa = (3/4) sigma_GB l");
      // The species: identical curvatures, matrix 0 (the small-concentration
      // stand-in), bubble 0.454 gas / 0.546 vacancy (Kim's Table 1).
      close(two.gas.curvature_matrix, 2.57e9, 1e-15, "G0 k_gm");
      close(two.gas.curvature_bubble, 9.0e10, 1e-15, "G0 k_gb");
      close(two.vacancy.curvature_matrix, 2.57e9, 1e-15, "G0 k_vm");
      close(two.vacancy.curvature_bubble, 9.0e10, 1e-15, "G0 k_vb");
      close(two.gas.equilibrium_matrix, 0.0, 0.0, "G0 c_gm,eq");
      close(two.vacancy.equilibrium_matrix, 0.0, 0.0, "G0 c_vm,eq");
      close(two.gas.equilibrium_bubble, 0.454, 0.0, "G0 c_gb,eq");
      close(two.vacancy.equilibrium_bubble, 0.546, 0.0, "G0 c_vb,eq");
      // The Vac-Xe edge of the Gibbs triangle: exact, and the tooth that
      // catches a swapped or duplicated value.
      require(two.gas.equilibrium_bubble + two.vacancy.equilibrium_bubble ==
                  1.0,
              "G0 c_gb,eq + c_vb,eq == 1 exactly");
      // The default-constructed struct must equal the factory's scalars and
      // species: the header says the defaults ARE Kim's Table 1.
      const alouette::FissionGasParams defaults{};
      close(defaults.barrier_coeff, two.barrier_coeff, 0.0, "G0 default m");
      close(defaults.kappa, two.kappa, 0.0, "G0 default kappa");
      close(defaults.gas.curvature_matrix, two.gas.curvature_matrix, 0.0,
            "G0 default k_gm");
      close(defaults.gas.curvature_bubble, two.gas.curvature_bubble, 0.0,
            "G0 default k_gb");
      close(defaults.gas.equilibrium_bubble, two.gas.equilibrium_bubble, 0.0,
            "G0 default c_gb,eq");
      close(defaults.vacancy.equilibrium_bubble, two.vacancy.equilibrium_bubble,
            0.0, "G0 default c_vb,eq");
      // The interaction table: 0.922 for a bubble-grain pair, 1.5 for a
      // grain-grain pair, zero diagonal, symmetric.
      require(two.interaction.size() == 9, "G0 the table is phases x phases");
      for (std::size_t i = 0; i < 3; ++i) {
        require(two.interaction[i * 3 + i] == 0.0, "G0 the table diagonal");
        for (std::size_t j = i + 1; j < 3; ++j) {
          const double expected = (i == 0 || j == 0) ? 0.922 : 1.5;
          close(two.interaction[i * 3 + j], expected, 0.0,
                "G0 the bubble-grain / grain-grain value");
          require(two.interaction[i * 3 + j] == two.interaction[j * 3 + i],
                  "G0 the table is symmetric");
        }
      }
    }

    // ---- G1: the frozen-order-parameter diffusion rate ------------------
    // The order parameters do not move (L = 0), the switching weight is
    // uniform, and the transport is then a CONSTANT-coefficient diffusion
    // with diffusivity exactly D: Va D chi muC = D, because chi = H/Va^2 and
    // muC = 1/(Va chi). The scheme's own discrete amplification is
    //
    //   rho = [1 - dt (D - D_ref) k^2] / [1 + dt D_ref k^2],
    //
    // and with the default D_ref = D that is the backward-Euler map
    // (1 + dt D k^2)^{-1}. The check pins the DISCRETE amplification, not the
    // continuum's exp(-D k^2 t): the two differ at O(dt), and a finite-dt
    // comparison against the continuum either false-fails or gets loosened
    // into toothlessness.
    {
      Config config;
      config.mobility = 0.0;  // the order parameters are frozen
      config.reference = config.diffusivity;
      alouette::FissionGasParams g1_params = makeParams(config, 2);
      alouette::FissionGas model(g1_params);
      const double dt = 0.05;
      alouette::StabilizedSemiImplicit solver(grid, model, dt);
      const double centre = 0.2;
      const double amplitude = 0.05;
      for (int i = 0; i < n_grid; ++i) {
        for (int j = 0; j < m_grid; ++j) {
          solver.field(0).host(i, j) = 0.3;
          solver.field(1).host(i, j) = 0.7;
          solver.field(2).host(i, j) =
              centre + amplitude * std::cos(grid.dx * (grid.ox0 + i));
          solver.field(3).host(i, j) =
              centre + amplitude * std::cos(grid.dx * (grid.ox0 + i));
        }
      }
      const double before = modeAmplitude(solver.field(2), grid);
      const int steps = 20;
      for (int s = 0; s < steps; ++s) {
        solver.step();
      }
      const double after = modeAmplitude(solver.field(2), grid);
      const double expected =
          std::pow(1.0 + dt * config.diffusivity, -static_cast<double>(steps));
      close(after / before, expected, 1e-11, "G1 discrete amplification");
      // The measured rate against the continuum's, and its CONVERGENCE: the
      // scheme's rate is log(1 + dt D k^2)/dt, which approaches D k^2 from
      // below at O(dt). A single fixed-dt comparison would be either a false
      // failure or a tolerance loosened until it means nothing; the
      // meaningful statement is that the rate converges to D k^2, and that
      // the deviation halves when dt halves.
      const double rate = -std::log(after / before) / (dt * steps);
      const double rate_half = measureRate(config, grid, dt * 0.5);
      require(std::abs(rate_half - config.diffusivity) <
                  std::abs(rate - config.diffusivity),
          "G1 the rate must approach D as dt falls");
      require(std::abs(rate_half - config.diffusivity) < 2e-2,
          "G1 the rate must be close to D at the smaller dt");
      std::cout << "GOLD fission_gas.rate computed=" << rate_half
                << " reference=" << config.diffusivity << std::endl;
    }

    // ---- G2: the inventory budgets --------------------------------------
    // With no production the inventory is conserved to roundoff: the flux
    // divergence's k = 0 symbol vanishes identically, so the transport
    // cannot move the total on any grid. With a production, the change is
    // the production integral, and the switching weight is SPATIALLY
    // VARYING: with a uniform one, a wrongly switched production would pass
    // the budget.
    {
      Config config;
      config.mobility = 0.0;
      config.production = 0.3;
      // A physical atomic volume: every other check runs Va = 1, and the
      // transport's Va cancels identically, so the production is the only
      // place the atomic volume shows.
      config.atomic_volume = 4.09e-29;
      // The production is scaled the way a physical rate would be, so the
      // inventory change stays measurable: the model multiplies it by Va,
      // and a Va of 1e-29 would put the effect below the roundoff of the
      // total. A model that DROPPED the atomic volume would be off by a
      // factor of 1/Va, which this budget would catch.
      config.production = 0.3 / config.atomic_volume;
      alouette::FissionGas model(makeParams(config, 2));
      const double dt = 0.01;
      alouette::StabilizedSemiImplicit solver(grid, model, dt);
      double production_integral = 0.0;
      for (int i = 0; i < n_grid; ++i) {
        for (int j = 0; j < m_grid; ++j) {
          const double x = grid.dx * (grid.ox0 + i);
          const double bubble = 0.5 + 0.3 * std::cos(x);
          const double grain = 1.0 - bubble;
          solver.field(0).host(i, j) = bubble;
          solver.field(1).host(i, j) = grain;
          solver.field(2).host(i, j) = 0.1;
          solver.field(3).host(i, j) = 0.1;
          // The expected production, from the PRESCRIBED order parameters
          // and Kim's Eq. (8) -- not from the model's own switching field.
          production_integral +=
              config.atomic_volume * config.production *
              (1.0 - switchingWeight(bubble, grain)) * grid.dx * grid.dy;
        }
      }
      const double before = integral(solver.field(2), grid);
      const double vacancy_before = integral(solver.field(3), grid);
      const int steps = 10;
      for (int s = 0; s < steps; ++s) {
        solver.step();
      }
      const double after = integral(solver.field(2), grid);
      // The production is a RATE, so the change over the run is the rate
      // integral times the elapsed time.
      close(after - before, dt * steps * production_integral, 1e-9,
            "G2 production budget");
      // The vacancy budget, and the ATOMIC VOLUME: every check above runs
      // Va = 1, and the transport's Va cancels identically through
      // Va chi muC = 1, so the production is the only path where the
      // atomic volume is visible. This case runs Va = 4.09e-29, the
      // physical value.
      const double vacancy_after = integral(solver.field(3), grid);
      close(vacancy_after - vacancy_before, dt * steps * production_integral,
            1e-9, "G2 vacancy production budget");
      // And the same run without a production conserves the total.
      Config quiet = config;
      quiet.production = 0.0;
      alouette::FissionGas quiet_model(makeParams(quiet, 2));
      alouette::StabilizedSemiImplicit quiet_solver(grid, quiet_model, dt);
      for (int i = 0; i < n_grid; ++i) {
        for (int j = 0; j < m_grid; ++j) {
          const double x = grid.dx * (grid.ox0 + i);
          const double bubble = 0.5 + 0.3 * std::cos(x);
          quiet_solver.field(0).host(i, j) = bubble;
          quiet_solver.field(1).host(i, j) = 1.0 - bubble;
          quiet_solver.field(2).host(i, j) =
              0.1 + 0.05 * std::cos(x);
          quiet_solver.field(3).host(i, j) =
              0.1 + 0.05 * std::cos(x);
        }
      }
      const double quiet_before = integral(quiet_solver.field(2), grid);
      const double quiet_vacancy_before = integral(quiet_solver.field(3), grid);
      for (int s = 0; s < steps; ++s) {
        quiet_solver.step();
      }
      const double quiet_after = integral(quiet_solver.field(2), grid);
      // The scale is the TOTAL's magnitude, not the difference's: a
      // relative tolerance against a quantity whose own magnitude is the
      // scale would be an exactness requirement, and the difference of two
      // large numbers carries the roundoff of their sum.
      require(std::abs(quiet_after - quiet_before) <=
                  1e-12 * std::abs(quiet_before),
              "G2 conservation");
      // The same budget for the VACANCY inventory: the design names both,
      // and a test that only checked the gas would let a wiring that
      // swapped the two fields pass. The totals are taken BEFORE and AFTER
      // the run: comparing a field with itself would never fail.
      const double quiet_vacancy_after = integral(quiet_solver.field(3), grid);
      require(std::abs(quiet_vacancy_after - quiet_vacancy_before) <=
                  1e-12 * std::abs(quiet_vacancy_before),
              "G2 vacancy conservation");
    }

    // ---- G3 and G4: the manufactured solution and the dt convergence ----
    // The manufactured source is computed in the MU form (Kim's Eqs.
    // (6b,c), which is the 2019's own form), and handed to the model in
    // the c form. The two forms are the same dynamics under a change of
    // variable, so the check shows the equivalence as well as the solution.
    //
    // The order parameters are frozen, so the mu form's coupling term
    // (sum_i d rho_s/d phi_i d phi_i/dt) vanishes and the source is
    //
    //   S_mu = d mu/dt - (1/chi) div(D chi grad mu),
    //
    // converted to the c form by S_c = Va chi S_mu, because d c/d mu =
    // Va chi at fixed h.
    {
      const double amplitude = 0.05;
      const double k_wave = 2.0;   // the wavenumber of the manufactured mode
      const double decay = 0.3;     // the manufactured decay rate
      const double dt = 0.01;
      const int steps = 40;
      // The prescribed solution: c(x,t) = c0 + A cos(k x) exp(-lambda t).
      auto prescribed = [&](double x, double t) {
        return 0.2 + amplitude * std::cos(k_wave * x) * std::exp(-decay * t);
      };
      // The mu-form source, transcribed by hand from Kim's Eq. (6b).
      // With a uniform switching weight the transport is a constant-
      // coefficient diffusion of D, so the source reduces to
      //   S_mu = d mu/dt - D lap mu.
      Config config;
      config.mobility = 0.0;
      config.reference = config.diffusivity;
      alouette::FissionGasParams mms_params = makeParams(config, 2);
      mms_params.manufactured_source =
          [=](int field, double x, double y, double z, double t,
              double& value) -> bool {
            (void)y;
            (void)z;
            if (field != 2 && field != 3) return false;
            const double cosine = std::cos(k_wave * x);
            const double exponential = std::exp(-decay * t);
            // d mu/dt at fixed c: mu = Va (c - c_eq)/H, and H and c_eq do
            // not depend on t here (the order parameters are frozen), so
            // d mu/dt = Va d c/dt / H.
            const double h = switchingWeight(0.3, 0.7);
            const double H = (1.0 - h) / config.curvature_matrix +
                             h * config.curvature_bubble;
            const double c_eq = (1.0 - h) * config.equilibrium_matrix +
                                h * config.equilibrium_bubble;
            const double dc_dt = -amplitude * decay * cosine * exponential;
            const double d2c_dx2 =
                -amplitude * k_wave * k_wave * cosine * exponential;
            const double mu = config.atomic_volume *
                              (prescribed(x, t) - c_eq) / H;
            const double dmu_dt = config.atomic_volume * dc_dt / H;
            const double d2mu_dx2 = config.atomic_volume * d2c_dx2 / H;
            const double s_mu = dmu_dt - config.diffusivity * d2mu_dx2;
            // The conversion to the c form.
            const double chi = H / (config.atomic_volume * config.atomic_volume);
            value = config.atomic_volume * chi * s_mu;
            (void)mu;
            return true;
          };
      const double worst = mmsError(mms_params, grid, dt, steps, amplitude,
                                     k_wave, decay);
      (void)prescribed;
      // The first-order scheme's error after 40 steps, against the
      // manufactured solution, and the ORDER: the same run at half the dt
      // must halve the error. The comment used to claim that halving while
      // no halving existed, which is the kind of claim this house does not
      // make.
      require(std::isfinite(worst), "G3 manufactured error is finite");
      // The measured error is 1.06e-4; the bound keeps a 5x margin. The
      // old 5e-3 was 47x the measurement -- loose enough to hide a
      // few-percent regression in the source application while the ORDER
      // ratio (scale-invariant) stayed clean.
      require(worst < 5e-4, "G3 manufactured solution reproduced");
      // The order: the same final time at half the dt, so twice the steps.
      const double half_error =
          mmsError(mms_params, grid, dt * 0.5, 2 * steps, amplitude, k_wave,
                     decay);
      const double ratio = worst / half_error;
      require(ratio > 1.6 && ratio < 2.5,
              "G3 the error must halve when dt halves (first order)");
      std::cout << "GOLD fission_gas.mmsError=" << worst
                << " order_ratio=" << ratio << std::endl;
    }

    // ---- G5: the reference split ----------------------------------------
    // The reference diffusivity is a numerical choice, not a physical
    // parameter: the continuum equation does not depend on it at all, and
    // the discrete one must converge to the same answer as dt goes to zero.
    // The check pins the scheme's own discrete amplification for several
    // reference values, and the rate's convergence to D k^2.
    {
      const double k_wave = 1.0;
      for (double reference : {0.25, 0.5, 1.0, 2.0, 4.0}) {
        Config config;
        config.mobility = 0.0;
        config.reference = reference;
        alouette::FissionGas model(makeParams(config, 2));
        const double dt = 0.02;
        alouette::StabilizedSemiImplicit solver(grid, model, dt);
        for (int i = 0; i < n_grid; ++i) {
          for (int j = 0; j < m_grid; ++j) {
            solver.field(0).host(i, j) = 0.3;
            solver.field(1).host(i, j) = 0.7;
            solver.field(2).host(i, j) =
                0.2 + 0.05 * std::cos(k_wave * grid.dx * (grid.ox0 + i));
            solver.field(3).host(i, j) =
                0.2 + 0.05 * std::cos(k_wave * grid.dx * (grid.ox0 + i));
          }
        }
      const double before = modeAmplitude(solver.field(2), grid);
        const int steps = 15;
        for (int s = 0; s < steps; ++s) {
          solver.step();
        }
        const double after = modeAmplitude(solver.field(2), grid);
        const double rho = (1.0 - dt * (config.diffusivity - reference) *
                                    k_wave * k_wave) /
                           (1.0 + dt * reference * k_wave * k_wave);
        const double expected = std::pow(rho, static_cast<double>(steps));
        close(after / before, expected, 1e-11, "G5 discrete amplification");
      }
    }

    // ---- G7: the model's ASSEMBLY against the kernel --------------------
    // The kernel is pinned by the stage-2 check and the model is pinned by
    // the checks above, but NOTHING pinned the model's WIRING of the kernel:
    // a model that fed the kernel the wrong buffers, the wrong sign or the
    // wrong fields would pass every check here, because five of the six
    // freeze the order parameters and the sixth is a one-sided inequality.
    // (The council found exactly that hole: the kernel accumulated into a
    // buffer the model passed uninitialized, and the order-parameter force
    // carried the previous cell's derivative for every run with a
    // non-zero mobility.)
    //
    // The state is deliberately NON-UNIFORM and the interaction table's
    // three entries are all DIFFERENT: a uniform state or a uniform table
    // cannot tell a correct pair wiring from a transposed one, and a
    // uniform state also cannot tell one scalar m from another. The barrier
    // and gradient coefficients are scalars (a single m and kappa, as the
    // sources print them); the teeth are the state and the table.
    {
      Config config;
      config.mobility = 1.0;
      config.stabilization = 0.25;
      alouette::FissionGasParams params = makeParams(config, 3);
      params.barrier_coeff = 2.0;
      params.kappa = 0.9;
      params.interaction = {0.0, 0.11, 0.22, 0.11, 0.0, 0.33, 0.22, 0.33, 0.0};
      alouette::FissionGas model(params);

      const int nx = grid.Nx;
      const int ny = grid.Ny;
      // Three phases means FIVE fields: the order parameters 0..2 and the
      // two inventory fields (the gas, then the vacancy).
      std::vector<alouette::Field<double>> fields;
      for (int a = 0; a < 5; ++a) {
        fields.emplace_back("field" + std::to_string(a), nx, ny);
      }
      for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
          const double x = grid.dx * (grid.ox0 + i);
          const double y = grid.dy * (grid.oy0 + j);
          fields[0].host(i, j) = 0.4 + 0.2 * std::cos(x) + 0.1 * std::sin(y);
          fields[1].host(i, j) = 0.35 - 0.15 * std::cos(x);
          fields[2].host(i, j) = 0.55 - 0.1 * std::sin(y);
          fields[3].host(i, j) = 0.12 + 0.04 * std::cos(x);
          fields[4].host(i, j) = 0.21 - 0.03 * std::sin(y);
        }
      }
      alouette::ConstFields u;
      for (const auto& field : fields) {
        u.emplace_back(std::cref(field));
      }
      std::vector<alouette::Field<double>> densities;
      for (int a = 0; a < 5; ++a) {
        densities.emplace_back("density" + std::to_string(a), nx, ny);
      }
      alouette::Fields n;
      for (auto& density : densities) {
        n.emplace_back(std::ref(density));
      }
      // The derivative-taking overload: the model declares that it needs
      // the gradients, and the density path itself uses none of them.
      alouette::FieldDerivatives derivatives;
      derivatives.n_fields = 5;
      derivatives.dim = 2;
      model.explicitRhs(u, derivatives, n);

      // The model's force against the kernel's, cell by cell.
      double worst = 0.0;
      for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
          const double x = grid.dx * (grid.ox0 + i);
          const double y = grid.dy * (grid.oy0 + j);
          double eta[3] = {fields[0].host(i, j), fields[1].host(i, j),
                           fields[2].host(i, j)};
          double h_eta[3] = {};
          double dbarrier[3] = {};
          double force[3] = {};
          const auto composite = alouette::fission_gas::evaluateComposite(
              eta, 3, params.interaction.data(), params.barrier_coeff,
              alouette::fission_gas::SpeciesParameters{
                  config.curvature_matrix, config.curvature_bubble,
                  config.equilibrium_matrix, config.equilibrium_bubble},
              alouette::fission_gas::SpeciesParameters{
                  config.curvature_matrix, config.curvature_bubble,
                  config.equilibrium_matrix, config.equilibrium_bubble},
              fields[3].host(i, j), fields[4].host(i, j), config.atomic_volume,
              h_eta, dbarrier, force);
          (void)x;
          (void)y;
          const double omega_gap =
              composite.omega_bubble - composite.omega_matrix;
          for (int p = 0; p < 3; ++p) {
            const double expected =
                -config.mobility * (dbarrier[p] + h_eta[p] * omega_gap);
            worst = std::max(worst, std::abs(n[static_cast<std::size_t>(p)]
                                                  .get()
                                                  .host(i, j) -
                                              expected));
          }
        }
      }
      require(worst < 1e-12, "G7 the model's force against the kernel's");

      // The model's Helmholtz density against the kernel's.
      alouette::Field<double> bulk("bulk", nx, ny);
      model.bulkDensity(u, bulk);
      double worst_bulk = 0.0;
      for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
          double eta[3] = {fields[0].host(i, j), fields[1].host(i, j),
                           fields[2].host(i, j)};
          double h_eta[3] = {};
          double dbarrier[3] = {};
          double force[3] = {};
          const auto composite = alouette::fission_gas::evaluateComposite(
              eta, 3, params.interaction.data(), params.barrier_coeff,
              alouette::fission_gas::SpeciesParameters{
                  config.curvature_matrix, config.curvature_bubble,
                  config.equilibrium_matrix, config.equilibrium_bubble},
              alouette::fission_gas::SpeciesParameters{
                  config.curvature_matrix, config.curvature_bubble,
                  config.equilibrium_matrix, config.equilibrium_bubble},
              fields[3].host(i, j), fields[4].host(i, j), config.atomic_volume,
              h_eta, dbarrier, force);
          worst_bulk = std::max(worst_bulk, std::abs(bulk.host(i, j) -
                                                     composite.helmholtz_density));
        }
      }
      require(worst_bulk < 1e-12,
              "G7 the model's density against the kernel's");

      // The symbols: the order parameters' implicit part is -L kappa k^2 with
      // ONE scalar kappa (the stage-4 correction), and the inventory fields'
      // implicit part is -D_ref k^2.
      alouette::Field<std::complex<double>> symbol("symbol", nx, ny);
      for (int a = 0; a < 5; ++a) {
        model.linearSymbol(a, grid, symbol);
        for (int i = 0; i < nx; ++i) {
          for (int j = 0; j < ny; ++j) {
            const double k2 = grid.ksq(i, j, 0);
            double expected = 0.0;
            if (a < 3) {
              expected = -config.mobility * params.kappa * k2;
            } else {
              expected = -config.reference * k2;
            }
            require(std::abs(symbol.host(i, j).real() - expected) <=
                        1e-14 * std::max(1.0, std::abs(expected)),
                    "G7 the linear symbol");
          }
        }
      }
      // The gradient coefficient (one scalar for every order parameter),
      // and zero for the inventory fields: the framework's lyapunov()
      // assembles the functional from them, and a wrong one would silently
      // change the dissipation.
      for (int a = 0; a < 5; ++a) {
        const double expected =
            a < 3 ? params.kappa : 0.0;
        require(model.gradientCoeff(a) == expected, "G7 the gradient coefficient");
      }
      // The stabilization: the order parameters' nonlinear term, and none
      // for the inventory fields (their stiff part is already implicit).
      for (int a = 0; a < 5; ++a) {
        const double expected = a < 3 ? config.stabilization : 0.0;
        require(model.stabilization(a) == expected,
                "G7 the stabilization");
      }

      // ---- G7b: the flux assembly against the kernel ------------------
      // The drag term mu_h * grad h is the branch's least-pinned physics
      // path: every analytic check freezes the order parameters (grad h = 0
      // and the term is dead), the inventory budget is sign-blind by
      // construction (any flux divergence conserves the total), and the
      // stage-4 checks run at D = 0. A sign flip there plausibly passed the
      // whole suite. This compares the model's fluxDensity against the
      // kernel's own quantities on the SAME non-uniform state, cell by
      // cell, with the ANALYTIC gradients of the fixture's profiles -- the
      // pattern the force comparison above uses.
      {
        const int dim = 2;
        std::vector<alouette::Field<double>> grad_fields;
        for (int index = 0; index < 5 * dim; ++index)
          grad_fields.emplace_back("grad" + std::to_string(index), nx, ny);
        for (int a = 0; a < 5; ++a) {
          for (int c = 0; c < dim; ++c) {
            for (int j = 0; j < ny; ++j) {
              const double y = grid.dy * (grid.oy0 + j);
              for (int i = 0; i < nx; ++i) {
                const double x = grid.dx * (grid.ox0 + i);
                double value = 0.0;
                if (a == 0) value = c == 0 ? -0.2 * std::sin(x)
                                          : 0.1 * std::cos(y);
                if (a == 1) value = c == 0 ? 0.15 * std::sin(x) : 0.0;
                if (a == 2) value = c == 0 ? 0.0 : -0.1 * std::cos(y);
                if (a == 3) value = c == 0 ? -0.04 * std::sin(x) : 0.0;
                if (a == 4) value = c == 0 ? 0.0 : -0.03 * std::cos(y);
                grad_fields[static_cast<std::size_t>(a * dim + c)]
                    .host(i, j) = value;
              }
            }
          }
        }
        alouette::FieldDerivatives flux_derivatives;
        flux_derivatives.n_fields = 5;
        flux_derivatives.dim = dim;
        flux_derivatives.grad.reserve(static_cast<std::size_t>(5 * dim));
        for (int index = 0; index < 5 * dim; ++index)
          flux_derivatives.grad.emplace_back(
              std::cref(grad_fields[static_cast<std::size_t>(index)]));
        std::vector<alouette::Field<double>> flux_fields;
        for (int index = 0; index < 5 * dim; ++index)
          flux_fields.emplace_back("flux" + std::to_string(index), nx, ny);
        alouette::Fields j_out;
        for (int index = 0; index < 5 * dim; ++index)
          j_out.emplace_back(
              std::ref(flux_fields[static_cast<std::size_t>(index)]));
        model.fluxDensity(u, flux_derivatives, j_out);
        double worst_flux = 0.0;
        for (int i = 0; i < nx; ++i) {
          for (int j = 0; j < ny; ++j) {
            double eta[3] = {fields[0].host(i, j), fields[1].host(i, j),
                            fields[2].host(i, j)};
            double h_eta[3] = {};
            double dbarrier[3] = {};
            const auto state = alouette::fission_gas::evaluateInterpolation(
                eta, 3, params.interaction.data(), params.barrier_coeff,
                h_eta, dbarrier);
            const auto gas_state = alouette::fission_gas::evaluateSpecies(
                state.h, fields[3].host(i, j), config.atomic_volume,
                config.curvature_matrix, config.curvature_bubble,
                config.equilibrium_matrix, config.equilibrium_bubble);
            const auto vacancy_state =
                alouette::fission_gas::evaluateSpecies(
                    state.h, fields[4].host(i, j), config.atomic_volume,
                    config.curvature_matrix, config.curvature_bubble,
                    config.equilibrium_matrix, config.equilibrium_bubble);
            double grad_h[2] = {0.0, 0.0};
            for (int c = 0; c < dim; ++c) {
              double sum = 0.0;
              for (int p = 0; p < 3; ++p)
                sum += h_eta[p] * grad_fields[static_cast<std::size_t>(
                                            p * dim + c)].host(i, j);
              grad_h[c] = sum;
            }
            for (int which = 0; which < 2; ++which) {
              const auto& species =
                  which == 0 ? gas_state : vacancy_state;
              for (int c = 0; c < dim; ++c) {
                const double grad_c = grad_fields[static_cast<std::size_t>(
                                          (3 + which) * dim + c)]
                                          .host(i, j);
                const double grad_mu =
                    species.muC * grad_c + species.mu_h * grad_h[c];
                // The reference diffusivity is not part of the physical
                // flux: its split is compensated on all modes through the
                // ExactLinearCompensation capability, outside the dealiasing
                // filter.
                const double expected =
                    config.atomic_volume * config.diffusivity *
                    species.chi * grad_mu;
                const double computed =
                    flux_fields[static_cast<std::size_t>((3 + which) * dim +
                                                         c)]
                        .host(i, j);
                worst_flux =
                    std::max(worst_flux, std::abs(expected - computed));
              }
            }
          }
        }
        require(worst_flux < 1e-12,
                "G7b the flux assembly against the kernel (the drag term)");
        std::cout << "GOLD fission_gas.flux_assembly worst=" << worst_flux
                  << std::endl;
      }
    }

    // ---- G8: the guarded_cells refusal path ----------------------------
    // The model's four cell loops refuse per cell through ONE helper that
    // catches inside the Kokkos region and reduces through
    // core::collectiveFailure BEFORE the next collective (the measured F07
    // hang). No other check exercises the refusal: every fixture keeps Q > 0
    // and finite, so the anti-hang wiring has only ever run its happy path,
    // and a regression in it would pass the entire suite and surface in
    // production as a hang. This runs the refusal and checks the message.
    {
      Config config;
      alouette::FissionGas model(makeParams(config, 2));
      alouette::StabilizedSemiImplicit solver(grid, model, 0.01);
      for (int i = 0; i < n_grid; ++i) {
        for (int j = 0; j < m_grid; ++j) {
          solver.field(0).host(i, j) = 0.0;  // Q = 0 everywhere: the refusal
          solver.field(1).host(i, j) = 0.0;
          solver.field(2).host(i, j) = 0.1;
          solver.field(3).host(i, j) = 0.1;
        }
      }
      bool refused = false;
      try {
        solver.step();
      } catch (const std::runtime_error& error) {
        refused = std::string(error.what()).find(
                      "a cell was refused by the pointwise kernel") !=
                  std::string::npos;
      }
      require(refused,
              "G8 the Q = 0 refusal fires through the collective path");
    }

    // ---- G6: the source-free dissipation --------------------------------
    // The CONTINUUM's dissipation has a sign: the order-parameter part is a
    // gradient flow of the Helmholtz (the fixed-mu force and the fixed-c
    // Helmholtz force are EQUAL, the stage-2 identity), and the inventory
    // part is a gradient flow of it with respect to c_s, so
    //
    //   dF/dt = -L sum_k int (dF/d eta_k)^2
    //           - sum_s int D_s chi_s |grad mu_s|^2  <= 0.
    //
    // The DISCRETE functional is not monotone in general, and the check says
    // why rather than pretending otherwise: the reference split's two
    // halves cancel only up to the discretisation's O(dt) error, and the
    // Allen-Cahn part at S = 0 is the house's measured case where the
    // functional can increase (the stabilization is what makes it
    // monotone). The check therefore has two parts: the frozen-order-
    // parameter case, where the inventory is a pure diffusion and the
    // functional MUST decrease at every step, and the coupled case, where
    // the net change over the run must be a decrease.
    {
      const double dt = 0.005;
      // (a) The order parameters frozen, no source: a pure diffusion.
      {
        Config config;
        config.mobility = 0.0;
        config.stabilization = 0.0;
        alouette::FissionGas model(makeParams(config, 2));
        alouette::StabilizedSemiImplicit solver(grid, model, dt);
        for (int i = 0; i < n_grid; ++i) {
          for (int j = 0; j < m_grid; ++j) {
            const double x = grid.dx * (grid.ox0 + i);
            solver.field(0).host(i, j) = 0.5 + 0.2 * std::cos(x);
            solver.field(1).host(i, j) = 0.5 - 0.2 * std::cos(x);
            solver.field(2).host(i, j) = 0.1 + 0.05 * std::cos(x);
            solver.field(3).host(i, j) = 0.1 + 0.05 * std::cos(x);
          }
        }
        double previous = solver.lyapunov();
        const double initial = previous;
        for (int s = 0; s < 20; ++s) {
          solver.step();
          const double current = solver.lyapunov();
          require(current < previous, "G6 the frozen functional must decrease");
          previous = current;
        }
        require(previous < initial, "G6 the frozen functional must decrease");
      }
      // (b) The coupled case: the net change must be a decrease, at a dt
      // at a dt where the discretisation's error is small. An earlier
      // version of this check recorded a "discretisation artefact" here: the
      // functional was not monotone at dt = 5e-3 and the turn-around was
      // blamed on the reference split. That measurement was taken with a
      // DEFECTIVE kernel live -- the generated kernel accumulated into an
      // uninitialised buffer, so the eta force carried the previous cell's
      // derivative -- and the attribution was an artefact of the defect. On
      // the fixed kernel the functional decreases at EVERY step at
      // dt = 5e-3 (6.554 -> 4.877 over twenty steps) and at dt = 5e-4, and
      // the check asserts the per-step decrease rather than a net one.
      {
        Config config;
        config.mobility = 1.0;
        config.stabilization = 0.0;
        alouette::FissionGas model(makeParams(config, 2));
        alouette::StabilizedSemiImplicit solver(grid, model, dt);
        for (int i = 0; i < n_grid; ++i) {
          for (int j = 0; j < m_grid; ++j) {
            const double x = grid.dx * (grid.ox0 + i);
            solver.field(0).host(i, j) = 0.5 + 0.2 * std::cos(x);
            solver.field(1).host(i, j) = 0.5 - 0.2 * std::cos(x);
            solver.field(2).host(i, j) = 0.1 + 0.05 * std::cos(x);
            solver.field(3).host(i, j) = 0.1 + 0.05 * std::cos(x);
          }
        }
        const double initial = solver.lyapunov();
        double previous = initial;
        for (int s = 0; s < 20; ++s) {
          solver.step();
          const double current = solver.lyapunov();
          require(current < previous,
                  "G6 the coupled functional must decrease at every step");
          previous = current;
        }
        const double final_value = previous;
        require(final_value < initial,
                "G6 the coupled functional must decrease over the run");
        std::cout << "GOLD fission_gas.lyapunov computed=" << final_value
                  << " initial=" << initial << std::endl;
      }
    }

    // ---- G9: the reference split cancels on ALL modes --------------------
    // The reference diffusivity is a numerical split, not physics: the
    // implicit -D_ref k^2 symbol and the explicit +D_ref k^2 uhat
    // compensation must cancel on EVERY mode. When the compensation rode the
    // dealiased flux it cancelled only inside the retained band, and the
    // rejected modes decayed by (1 + dt D_ref k^2)^-steps -- the audit's
    // dominant frozen-equilibrium drift. With the physical diffusivity, the
    // mobility and the production at zero, nothing else can move the state,
    // so a heterogeneous state carrying in-band (mode 1), out-of-band (mode
    // 24) and Nyquist (the checkerboard, mode 32) content must stay frozen to
    // roundoff for ANY reference value, independently per species.
    {
      // The fixture's teeth: mode 24 and the Nyquist checkerboard must be
      // representable and OUTSIDE the retained 2/3 band, or the check would
      // pass even with the compensation riding the filtered flux.
      require(grid.Nx / 3 < 24 && 24 <= grid.Nx / 2 && grid.Ny / 3 < 24 &&
                  24 <= grid.Ny / 2,
              "G9 the fixture's mode 24 must be representable and out-of-band");
      const double dt = 0.5;
      const int steps = 8;
      const double tolerance = 1e-12;
      // (reference_gas, reference_vacancy): the control, each species alone,
      // and both at once with unequal values.
      const std::pair<double, double> cases[] = {
          {0.0, 0.0}, {2.0, 0.0}, {0.0, 3.0}, {2.0, 3.0}};
      for (const auto& refs : cases) {
        Config config;
        config.mobility = 0.0;
        config.diffusivity = 0.0;
        config.production = 0.0;
        config.stabilization = 0.0;
        alouette::FissionGasParams params = makeParams(config, 2);
        params.reference_diffusivity_gas = refs.first;
        params.reference_diffusivity_vacancy = refs.second;
        alouette::FissionGas model(params);
        alouette::StabilizedSemiImplicit solver(grid, model, dt);
        std::vector<std::vector<double>> initial(4);
        for (auto& slab : initial) {
          slab.resize(static_cast<std::size_t>(n_grid) * m_grid);
        }
        for (int i = 0; i < n_grid; ++i) {
          for (int j = 0; j < m_grid; ++j) {
            const double x = grid.dx * (grid.ox0 + i);
            const double y = grid.dy * (grid.oy0 + j);
            const double checker = ((i + j) % 2 == 0) ? 1.0 : -1.0;
            const double values[4] = {
                0.5 + 0.2 * std::cos(x),
                0.5 - 0.2 * std::cos(x),
                0.2 + 0.05 * std::cos(x) + 0.03 * std::cos(24.0 * x) +
                    0.02 * checker,
                0.25 + 0.04 * std::sin(y) + 0.03 * std::cos(24.0 * y) +
                    0.02 * checker};
            for (int a = 0; a < 4; ++a) {
              solver.field(a).host(i, j) = values[a];
              initial[a][static_cast<std::size_t>(i) * m_grid + j] = values[a];
            }
          }
        }
        for (int s = 0; s < steps; ++s) {
          solver.step();
        }
        double worst = 0.0;
        double scale = 0.0;
        for (int a = 0; a < 4; ++a) {
          for (int i = 0; i < n_grid; ++i) {
            for (int j = 0; j < m_grid; ++j) {
              const double v = solver.field(a).host(i, j);
              if (!std::isfinite(v)) {
                throw std::runtime_error("G9 non-finite frozen state");
              }
              worst = std::max(worst, std::abs(v -
                  initial[a][static_cast<std::size_t>(i) * m_grid + j]));
              scale = std::max(scale, std::abs(v));
            }
          }
        }
        require(worst <= tolerance * scale,
                "G9 the frozen state must not move under any reference split");
        std::cout << "GOLD fission_gas.frozen_split reference_gas=" << refs.first
                  << " reference_vacancy=" << refs.second << " worst=" << worst
                  << std::endl;
      }
    }

    checkTransportEquilibrium(grid);
    std::cout << "GOLD fission_gas.checks=" << checks << std::endl;
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << std::endl;
    return 1;
  }
}

/**
 * \brief The test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run();
  alouette::Runtime::finalize();
  return rc;
}
