// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file fission_gas.cxx
 * \brief Example 15: the coupled Allen-Cahn / grand-potential fission-gas
 *        model, SI units, bubbles on two periodic grain boundaries.
 * \author Tommaso Barani
 */

#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/models/FissionGas.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "support.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

/// The model parameters: the SLOTH test1 mix (see the file header).
alouette::FissionGasParams parameters(double mobility_factor,
                                      double diffusivity_factor,
                                      double source_factor) {
  alouette::FissionGasParams p;
  p.phases = 3;  // the bubble and two grains
  p.barrier_coeff = 3.0e8;          // 6 sigma_GB / l, l = 30 nm
  p.kappa = 3.375e-8;               // (3/4) sigma_GB l
  p.interaction = {0.0, 0.922, 0.922, 0.922, 0.0, 1.5, 0.922, 1.5, 0.0};
  p.mobility = 1.5625e-11 * mobility_factor;
  p.stabilization = 0.0;            // see the header: the SI rates are slow
  p.atomic_volume = 4.09e-29;       // m^3
  // Kim's thermodynamics at 1200 K (see the header for the temperature mix).
  p.gas = {2.57e9, 9.0e10, 2.507e-13, 0.454};
  p.vacancy = {2.57e9, 9.0e10, 2.507e-13, 0.546};
  p.diffusivity_gas = 1e-19 * diffusivity_factor;
  p.diffusivity_vacancy = 1e-19 * diffusivity_factor;
  // The drag-only split: D_ref = D, the design's default. Leaving this at a
  // different value is a numerical experiment, and a forgotten assignment
  // would silently change the O(dt) trajectory (the factory's default is
  // Kim's 6.4e-21, 64x smaller).
  p.reference_diffusivity_gas = p.diffusivity_gas;
  p.reference_diffusivity_vacancy = p.diffusivity_vacancy;
  p.production_gas = 2.35e18 * source_factor;
  p.production_vacancy = 2.35e19 * source_factor;
  return p;
}

// The pinned geometry (metres).
constexpr double kLx = 1200e-9;
constexpr double kLy = 1120e-9;
constexpr double kGb1 = 300e-9;
constexpr double kGb2 = 900e-9;
constexpr double kSpacing = 224e-9;   // the SLOTH l_GB
constexpr double kRadius = 44e-9;     // the SLOTH initial radius
constexpr double kWidth = 30e-9;      // the SLOTH interface width
constexpr int kBubbles = 5;
constexpr int kNx = 240;              // dx = 5 nm
constexpr int kNy = 224;
constexpr double kDt = 0.5;           // s

/// The nearest periodic image of `value` in a period `period`.
double wrap(double value, double period) {
  return value - period * std::round(value / period);
}

/// The decreasing logistic: 1 well below `x0`, 0 well above it.
double logistic(double x, double x0, double width) {
  return 1.0 / (1.0 + std::exp((x - x0) / width));
}

/// The SLOTH bubble y-centres (the reproducible jitter), in metres.
double bubble_y(int k) {
  const double jitter = 0.18 * std::sin(7.3 * static_cast<double>(k) + 1.1);
  return (static_cast<double>(k) + 0.5 + jitter) * kSpacing;
}

/// The bubble field: the max over the ten bubbles (five on each boundary).
double bubble_field(double x, double y) {
  double eta_b = 0.0;
  for (int k = 0; k < kBubbles; ++k) {
    const double yk = bubble_y(k);
    for (double xgb : {kGb1, kGb2}) {
      const double dx = wrap(x - xgb, kLx);
      const double dy = wrap(y - yk, kLy);
      const double r = std::hypot(dx, dy);
      eta_b = std::max(eta_b,
                       0.5 - 0.5 * std::tanh(2.0 * (r - kRadius) / kWidth));
    }
  }
  return eta_b;
}

/// The grain-1 profile: 1 around x = 0/1200, 0 in (kGb1, kGb2). The two
/// kinks are the same logistic as the SLOTH tanh (the width argument is the
/// decay length, kWidth/4 = 7.5 nm: central slope 1/30 per nm).
double grain_field(double x) {
  return logistic(x, kGb1, kWidth / 4.0) +
         1.0 - logistic(x, kGb2, kWidth / 4.0);
}

}  // namespace

/**
 * \brief The example entry point.
 * \param argc The argument count.
 * \param argv The arguments; see the file header.
 * \return 0 on success, 1 on a runtime failure, 2 on bad usage.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 0;
  try {
    std::string out_dir = "out_fission_gas";
    int steps = 20;
    int snapshot_every = 20;
    double dt = kDt;
    double mobility_factor = 1.0;
    double diffusivity_factor = 1.0;
    double source_factor = 1.0;
    // The positional arguments come first, then the flags; a flag consumes
    // the next token.
    int positional = 0;
    for (int k = 1; k < argc; ++k) {
      const std::string arg = argv[k];
      auto next = [&](const char* name) -> double {
        if (k + 1 >= argc) {
          std::fprintf(stderr, "missing value for %s\n", name);
          alouette::Runtime::finalize();
          std::exit(2);
        }
        const std::string token = argv[++k];
        char* end = nullptr;
        const double value = std::strtod(token.c_str(), &end);
        // A garbage token that std::atof would silently read as 0 would
        // freeze the order parameters or switch the production off, and
        // the run would still look plausible: refuse it instead.
        if (end == token.c_str() || *end != '\0') {
          std::fprintf(stderr, "the value of %s is not a number: %s\n",
                        name, token.c_str());
          alouette::Runtime::finalize();
          std::exit(2);
        }
        return value;
      };
      if (arg == "--mobility-factor") {
        mobility_factor = next("--mobility-factor");
      } else if (arg == "--diffusivity-factor") {
        diffusivity_factor = next("--diffusivity-factor");
      } else if (arg == "--source-factor") {
        source_factor = next("--source-factor");
      } else if (arg == "--dt") {
        dt = next("--dt");
      } else if (arg.rfind("--", 0) == 0) {
        std::fprintf(stderr, "unknown option %s\n", arg.c_str());
        alouette::Runtime::finalize();
        return 2;
      } else if (positional == 0) {
        out_dir = arg;
        ++positional;
      } else if (positional == 1) {
        steps = std::atoi(arg.c_str());
        ++positional;
      } else if (positional == 2) {
        snapshot_every = std::atoi(arg.c_str());
        ++positional;
      } else {
        std::fprintf(stderr, "unexpected extra argument %s\n", arg.c_str());
        alouette::Runtime::finalize();
        return 2;
      }
    }
    if (steps <= 0 || snapshot_every <= 0 || dt <= 0.0) {
      std::fprintf(stderr, "steps, snapshot_every and dt must be positive\n");
      alouette::Runtime::finalize();
      return 2;
    }

    const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
    alouette::FissionGas model(parameters(mobility_factor, diffusivity_factor,
                                          source_factor));
    alouette::StabilizedSemiImplicit solver(grid, model, dt);

    // ---- 4. the initial state, over THIS rank's slab, GLOBAL coordinates
    const int x0 = solver.local_x0();
    const int y0 = solver.local_y0();
    const int lnx = solver.field(0).extent(0);
    const int lny = solver.field(0).extent(1);
    for (int j = 0; j < lny; ++j) {
      const double y = grid.dy * static_cast<double>(y0 + j);
      for (int i = 0; i < lnx; ++i) {
        const double x = grid.dx * static_cast<double>(x0 + i);
        const double eta_b = bubble_field(x, y);
        const double s1 = std::min(1.0, std::max(0.0, grain_field(x)));
        solver.field(0).host(i, j) = eta_b;
        solver.field(1).host(i, j) = (1.0 - eta_b) * s1;
        solver.field(2).host(i, j) = (1.0 - eta_b) * (1.0 - s1);
      }
    }
    // c_s = c_eq(h) at mu = 0, built from the model's OWN switching weight
    // (a hand-rolled eta_b^2/Q is the mirror-kernel pattern this branch has
    // been bitten by twice).
    {
      alouette::ConstFields us;
      for (int a = 0; a < solver.n_fields(); ++a)
        us.emplace_back(std::cref(solver.field(a)));
      alouette::Field<double> h("h", lnx, lny, 1);
      if (!model.derived_field("h", us, h)) {
        throw std::runtime_error("the model does not provide h");
      }
      const auto& gas = model.params().gas;
      const auto& vacancy = model.params().vacancy;
      for (int j = 0; j < lny; ++j) {
        for (int i = 0; i < lnx; ++i) {
          const double weight = h.host(i, j);
          solver.field(3).host(i, j) =
              (1.0 - weight) * gas.equilibrium_matrix +
              weight * gas.equilibrium_bubble;
          solver.field(4).host(i, j) =
              (1.0 - weight) * vacancy.equilibrium_matrix +
              weight * vacancy.equilibrium_bubble;
        }
      }
    }

    // ---- 5. the output: every field and every derived field, one series
    alouette::OutputSeries series(out_dir, "fission_gas",
                                  alouette::output_grid(solver.grid()),
                                  alouette::Runtime::mpi_comm());
    const char* field_names[5] = {"eta_b", "eta_1", "eta_2", "c_g", "c_v"};
    for (int a = 0; a < 5; ++a) series.add(field_names[a], solver.field(a));
    alouette::ConstFields views;
    for (int a = 0; a < solver.n_fields(); ++a)
      views.emplace_back(std::cref(solver.field(a)));
    const char* derived_names[7] = {"h",     "mu_g",  "mu_v", "chi_g",
                                    "chi_v", "rho_g", "rho_v"};
    for (const char* name : derived_names) {
      alouette::Field<double> probe(name, lnx, lny, 1);
      if (model.derived_field(name, views, probe)) {
        series.add_derived(name, model, views);
      }
    }

    if (alouette_examples::is_rank0()) {
      std::printf(
          "fission_gas: %dx%d cells, dx = %.3g nm, dt = %.3g s, %d steps\n",
          kNx, kNy, grid.dx * 1e9, dt, steps);
      std::printf("  parameters: m = %.4g J/m3, kappa = %.4g J/m, "
                  "L = %.4g m3/(J s) (x%.3g), D = %.4g m2/s (x%.3g), "
                  "s_g0 = %.4g /(m3 s) (x%.3g)\n",
                  model.params().barrier_coeff, model.params().kappa,
                  model.params().mobility, mobility_factor,
                  model.params().diffusivity_gas, diffusivity_factor,
                  model.params().production_gas, source_factor);
      std::printf("  bubbles: %d per boundary, %d total (the periodic "
                  "mirror of the SLOTH half-grain: 1200 nm = the full "
                  "grain, so twice its area and twice its count; the areal "
                  "density and the per-bubble matrix supply match)\n",
                  kBubbles, 2 * kBubbles);
      std::printf("  derived arrays: h mu_g mu_v chi_g chi_v rho_g rho_v\n");
    }

    // ---- 6. the time loop ---------------------------------------------
    const double cell_area = grid.dx * grid.dy;  // unit thickness
    // A COMPENSATED (Kahan) sum: the plain sequential sum over ~54k cells
    // leaves a ~1e-13 relative roundoff in the inventory total, which the
    // production budget (whose own total is ~1e-11 of the inventory in this
    // window) would mistake for a scheme residual. Measured: the plain sum
    // read 8e-6 relative; the compensated one reads ~1e-8 (the Python
    // mirror's pairwise sum agrees to its own roundoff). The result is then
    // REDUCED over the full grid (AGENTS.md rule 8: a per-rank sum printed
    // as a global is the classic distributed-diagnostic bug, wrong by a
    // factor of np with nothing complaining). Every call site runs on ALL
    // ranks in lockstep, so the reduction is safe as called.
    auto integral = [&](const alouette::Field<double>& f) {
      double sum = 0.0;
      double compensation = 0.0;
      const int nx = f.extent(0);
      const int ny = f.extent(1);
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double value = f.host(i, j) - compensation;
          const double next = sum + value;
          compensation = (next - sum) - value;
          sum = next;
        }
      }
      double global = 0.0;
      MPI_Allreduce(&sum, &global, 1, MPI_DOUBLE, MPI_SUM,
                    MPI_COMM_WORLD);
      return global * cell_area;
    };
    double produced_gas = 0.0;
    double produced_vacancy = 0.0;
    double initial_gas = integral(solver.field(3));
    double initial_vacancy = integral(solver.field(4));
    // The production budget: the scheme's explicit source is evaluated at
    // the STATE AT THE START of the step, so the accumulation below runs
    // before solver.step(). The flux divergence's k = 0 symbol vanishes
    // identically, so the inventory change is the production integral to
    // roundoff (the same guarantee the stage-3 inventory check uses).
    auto accumulate_production = [&]() {
      alouette::Field<double> h("h", lnx, lny, 1);
      model.derived_field("h", views, h);
      double local_gas = 0.0;
      double local_vacancy = 0.0;
      for (int j = 0; j < lny; ++j) {
        for (int i = 0; i < lnx; ++i) {
          const double matrix = 1.0 - h.host(i, j);
          local_gas += model.params().atomic_volume *
                       model.params().production_gas * matrix;
          local_vacancy += model.params().atomic_volume *
                           model.params().production_vacancy * matrix;
        }
      }
      produced_gas += local_gas * cell_area * dt;
      produced_vacancy += local_vacancy * cell_area * dt;
    };
    auto diagnostics = [&](double time) {
      const double eta_b_integral = integral(solver.field(0));
      // The two boundaries, split at the mid-grain x = 600 nm: a roundoff
      // symmetry canary (the cell is x-mirror symmetric and the model is
      // equivariant under the grain swap), not a physics check.
      double local_left = 0.0;
      double local_right = 0.0;
      for (int j = 0; j < lny; ++j) {
        for (int i = 0; i < lnx; ++i) {
          const int gi = x0 + i;
          if (gi < kNx / 2) {
            local_left += solver.field(0).host(i, j);
          } else {
            local_right += solver.field(0).host(i, j);
          }
        }
      }
      double sums[2] = {0.0, 0.0};
      MPI_Allreduce(&local_left, &sums[0], 1, MPI_DOUBLE, MPI_SUM,
                    MPI_COMM_WORLD);
      MPI_Allreduce(&local_right, &sums[1], 1, MPI_DOUBLE, MPI_SUM,
                    MPI_COMM_WORLD);
      alouette::Field<double> mu_g("mu_g", lnx, lny, 1);
      alouette::Field<double> mu_v("mu_v", lnx, lny, 1);
      model.derived_field("mu_g", views, mu_g);
      model.derived_field("mu_v", views, mu_v);
      double lo_g = 0.0, hi_g = 0.0, lo_v = 0.0, hi_v = 0.0;
      alouette_examples::global_min_max(mu_g, lo_g, hi_g);
      alouette_examples::global_min_max(mu_v, lo_v, hi_v);
      const double mean_gas = alouette_examples::global_mean(solver.field(3),
                                                            solver.grid());
      const double mean_vacancy =
          alouette_examples::global_mean(solver.field(4), solver.grid());
      // The reference's mu columns are VOLUME AVERAGES (test1's
      // mu_g_average / mu_v_average); the min/max are the moving
      // interface's phase-change coupling, a different functional. Both are
      // printed, each labelled.
      const double mean_mu_g =
          alouette_examples::global_mean(mu_g, solver.grid());
      const double mean_mu_v =
          alouette_examples::global_mean(mu_v, solver.grid());
      const double F = solver.lyapunov();
      if (alouette_examples::is_rank0()) {
        std::printf(
            "  t=%8.3g  eta_b=%11.5f nm2  [left=%11.5f right=%11.5f]  "
            "c_g=%.9f c_v=%.9f  mu_g mean=%.3e [%.3e,%.3e] "
            "mu_v mean=%.3e [%.3e,%.3e]  F_Helmholtz=%.6e\n",
            time, eta_b_integral * 1e18, sums[0] * cell_area * 1e18,
            sums[1] * cell_area * 1e18, mean_gas, mean_vacancy, mean_mu_g,
            lo_g, hi_g, mean_mu_v, lo_v, hi_v, F);
      }
    };

    series.write(0.0);
    diagnostics(0.0);
    for (int n = 0; n < steps; ++n) {
      accumulate_production();
      solver.step();
      if ((n + 1) % snapshot_every == 0) series.write(solver.time());
      if ((n + 1) == steps || (n + 1) % snapshot_every == 0) {
        diagnostics(solver.time());
      }
    }

    const double final_gas = integral(solver.field(3));
    const double final_vacancy = integral(solver.field(4));
    // The production was accumulated per rank (every rank over its own
    // slab); reduce once before printing. A per-slab inventory delta is
    // NOT production-only -- the flux crosses slab boundaries -- so without
    // this reduction the budget residual blows up by the flux through the
    // slab faces (measured: 17 at np = 4 against 3e-8 at np = 1).
    double total_produced_gas = 0.0;
    double total_produced_vacancy = 0.0;
    MPI_Allreduce(&produced_gas, &total_produced_gas, 1, MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(&produced_vacancy, &total_produced_vacancy, 1, MPI_DOUBLE,
                  MPI_SUM, MPI_COMM_WORLD);
    if (alouette_examples::is_rank0()) {
      std::printf("  gas inventory    : delta = %.9e, production = %.9e, "
                  "budget residual = %.3e (relative)\n",
                  final_gas - initial_gas, total_produced_gas,
                  std::abs((final_gas - initial_gas) - total_produced_gas) /
                      std::max(std::abs(total_produced_gas), 1e-300));
      std::printf("  vacancy inventory: delta = %.9e, production = %.9e, "
                  "budget residual = %.3e (relative)\n",
                  final_vacancy - initial_vacancy, total_produced_vacancy,
                  std::abs((final_vacancy - initial_vacancy) -
                           total_produced_vacancy) /
                      std::max(std::abs(total_produced_vacancy), 1e-300));
      std::printf("  output           = %s\n",
                  series.collector_path().c_str());
      std::printf("  note: the energy is the model's HELMHOLTZ functional, "
                  "not the SLOTH grand potential; production makes it "
                  "non-monotone.\n");
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "fission_gas: %s\n", error.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
