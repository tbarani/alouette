// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file fission_gas.cxx
 * \brief Example 15: the coupled Allen-Cahn / grand-potential fission-gas
 *        model, SI units, bubbles on two periodic grain boundaries, driven
 *        through FieldState, SpectralEvolutionProblem, and VtiPostProcessing.
 *        Host by default; `--execution cuda` selects the opt-in device path.
 * \author Tommaso Barani
 */

#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/FissionGas.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

#include "support.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

/**
 * \brief Build the SLOTH test1 SI parameter mix for `FissionGas`.
 * \param mobility_factor    Multiplier on `L`.
 * \param diffusivity_factor Multiplier on `D_g` and `D_v`.
 * \param source_factor      Multiplier on `s_g0` and `s_v0`.
 * \return Configured `FissionGasParams`.
 */
alouette::FissionGasParams parameters(double mobility_factor,
                                      double diffusivity_factor,
                                      double source_factor) {
  alouette::FissionGasParams p;
  p.phases = 3;                     // the bubble and two grains
  p.barrier_coeff = 3.0e8;          // 6 sigma_GB / l, l = 30 nm
  p.kappa = 3.375e-8;               // (3/4) sigma_GB l
  p.interaction = {0.0, 0.922, 0.922, 0.922, 0.0, 1.5, 0.922, 1.5, 0.0};
  p.mobility = 1.5625e-11 * mobility_factor;
  p.stabilization = 0.0;            // SI rates are slow
  p.atomic_volume = 4.09e-29;       // m^3
  // Kim's thermodynamics at 1200 K.
  p.gas = {2.57e9, 9.0e10, 2.507e-13, 0.454};
  p.vacancy = {2.57e9, 9.0e10, 2.507e-13, 0.546};
  p.diffusivity_gas = 1e-19 * diffusivity_factor;
  p.diffusivity_vacancy = 1e-19 * diffusivity_factor;
  // Drag-only split: D_ref = D.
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
constexpr double kRadius = 44e-9;     // initial bubble radius
constexpr double kWidth = 30e-9;      // interface width
constexpr int kBubbles = 5;
constexpr int kNx = 240;              // dx = 5 nm
constexpr int kNy = 224;
constexpr double kDt = 0.5;           // s

/// Nearest periodic image of `value` in a period `period`.
double wrap(double value, double period) {
  return value - period * std::round(value / period);
}

/// Decreasing logistic: 1 well below `x0`, 0 well above it.
double logistic(double x, double x0, double width) {
  return 1.0 / (1.0 + std::exp((x - x0) / width));
}

/// Reproducible bubble y-centre, in metres.
double bubble_y(int k) {
  const double jitter = 0.18 * std::sin(7.3 * static_cast<double>(k) + 1.1);
  return (static_cast<double>(k) + 0.5 + jitter) * kSpacing;
}

/// Bubble order parameter: max over the ten bubbles (five per boundary).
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

/// Grain-1 profile: 1 around x = 0/1200 nm, 0 in (kGb1, kGb2).
double grain_field(double x) {
  return logistic(x, kGb1, kWidth / 4.0) +
         1.0 - logistic(x, kGb2, kWidth / 4.0);
}

/// Command-line grammar error: exit 2.
struct UsageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/// Example command-line options.
struct Options {
  std::string out_dir = "out_fission_gas";
  int steps = 40000;
  int snapshot_every = 20;
  double dt = kDt;
  double mobility_factor = 1.0;
  double diffusivity_factor = 1.0;
  double source_factor = 1.0;
  alouette::ExecutionKind execution = alouette::ExecutionKind::Host;
  alouette::CudaTransport transport = alouette::CudaTransport::Staged;
  bool transport_set = false;
  bool cuda_share_device = false;
  bool help = false;
};

/**
 * \brief Parse one full-token finite double, refusing trailing garbage.
 * \param text Token text.
 * \param flag Flag name for diagnostics.
 * \return Parsed double value.
 * \throws UsageError If `text` is not a finite number.
 */
double parse_double(const std::string& text, const char* flag) {
  char* end = nullptr;
  const double value = std::strtod(text.c_str(), &end);
  if (end == text.c_str() || *end != '\0' || !std::isfinite(value)) {
    throw UsageError(std::string("the value of ") + flag +
                     " is not a finite number: " + text);
  }
  return value;
}

/**
 * \brief Parse one full-token integer, refusing trailing garbage.
 * \param text Token text.
 * \param flag Flag name for diagnostics.
 * \return Parsed integer value.
 * \throws UsageError If `text` is not an integer.
 */
int parse_int(const std::string& text, const char* flag) {
  char* end = nullptr;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (end == text.c_str() || *end != '\0') {
    throw UsageError(std::string("the value of ") + flag +
                     " is not an integer: " + text);
  }
  return static_cast<int>(value);
}

/**
 * \brief Print the command-line grammar.
 * \param stream Output stream (`stdout` for `--help`, `stderr` otherwise).
 */
void print_usage(FILE* stream = stderr) {
  std::fprintf(
      stream,
      "usage: fission_gas [out_dir] [steps] [snapshot_every] [options]\n"
      "  --mobility-factor X     multiply L (default 1)\n"
      "  --diffusivity-factor X  multiply D_g and D_v (default 1)\n"
      "  --source-factor X       multiply the production rates (default 1)\n"
      "  --dt X                  time step in seconds (default %.3g)\n"
      "  --execution host|cuda   execution backend (default host; CUDA %s)\n"
      "  --cuda-transport staged|aware  CUDA MPI buffers (default staged)\n"
      "  --cuda-share-device     allow MPI ranks to share a GPU (tests only)\n"
      "  --help                  this text\n",
      kDt, alouette::cuda_execution_compiled() ? "compiled" : "not compiled");
}

/**
 * \brief Parse the command line; positional arguments come first.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return Parsed options.
 * \throws UsageError On unknown flags, invalid values, or illegal combinations.
 */
Options parse_args(int argc, char** argv) {
  Options opt;
  int positional = 0;
  for (int k = 1; k < argc; ++k) {
    const std::string arg = argv[k];
    auto next = [&](const char* name) -> std::string {
      if (k + 1 >= argc) {
        throw UsageError(std::string("missing value for ") + name);
      }
      return argv[++k];
    };
    if (arg == "--mobility-factor") {
      opt.mobility_factor =
          parse_double(next("--mobility-factor"), "--mobility-factor");
    } else if (arg == "--diffusivity-factor") {
      opt.diffusivity_factor =
          parse_double(next("--diffusivity-factor"), "--diffusivity-factor");
    } else if (arg == "--source-factor") {
      opt.source_factor =
          parse_double(next("--source-factor"), "--source-factor");
    } else if (arg == "--dt") {
      opt.dt = parse_double(next("--dt"), "--dt");
    } else if (arg == "--execution") {
      const std::string what = next("--execution");
      if (what == "cuda") {
        if (!alouette::cuda_execution_compiled()) {
          throw UsageError("--execution cuda requires ALOUETTE_WITH_GPU=ON");
        }
        opt.execution = alouette::ExecutionKind::Cuda;
      } else if (what == "host") {
        opt.execution = alouette::ExecutionKind::Host;
      } else {
        throw UsageError("--execution expects host or cuda, got '" + what +
                         "'");
      }
    } else if (arg == "--cuda-transport") {
      const std::string what = next("--cuda-transport");
      if (what == "staged") {
        opt.transport = alouette::CudaTransport::Staged;
      } else if (what == "aware") {
        opt.transport = alouette::CudaTransport::Aware;
      } else {
        throw UsageError("--cuda-transport expects staged or aware, got '" +
                         what + "'");
      }
      opt.transport_set = true;
    } else if (arg == "--cuda-share-device") {
      opt.cuda_share_device = true;
    } else if (arg == "--help" || arg == "-h") {
      opt.help = true;
    } else if (arg.rfind("--", 0) == 0) {
      throw UsageError("unknown option '" + arg + "' (try --help)");
    } else if (positional == 0) {
      opt.out_dir = arg;
      ++positional;
    } else if (positional == 1) {
      opt.steps = parse_int(arg, "steps");
      ++positional;
    } else if (positional == 2) {
      opt.snapshot_every = parse_int(arg, "snapshot_every");
      ++positional;
    } else {
      throw UsageError("unexpected extra argument '" + arg + "'");
    }
  }
  if (opt.execution != alouette::ExecutionKind::Cuda &&
      (opt.cuda_share_device || opt.transport_set ||
       opt.transport != alouette::CudaTransport::Staged)) {
    throw UsageError("CUDA options require --execution cuda");
  }
  if (opt.steps <= 0 || opt.snapshot_every <= 0 || opt.dt <= 0.0) {
    throw UsageError("steps, snapshot_every and dt must be positive");
  }
  return opt;
}

/**
 * \brief Run Example 15 on `FieldState` + `SpectralEvolutionProblem` + `VtiPostProcessing`.
 * \param opt Parsed command-line options.
 * \return 0 on success.
 */
int run(const Options& opt) {
  void* comm = alouette::Runtime::mpi_comm();
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  auto model = std::make_shared<alouette::FissionGas>(parameters(
      opt.mobility_factor, opt.diffusivity_factor, opt.source_factor));

  const std::vector<std::string> evolved_names = {"eta_b", "eta_1", "eta_2",
                                                  "c_g", "c_v"};
  const std::vector<std::string> derived_names = {"h",     "mu_g",  "mu_v",
                                                  "chi_g", "chi_v", "rho_g",
                                                  "rho_v"};
  std::vector<std::string> all_output_names = evolved_names;
  all_output_names.insert(all_output_names.end(), derived_names.begin(),
                          derived_names.end());

  alouette::FieldState state = alouette_examples::make_periodic_state(
      grid, opt.execution, alouette::FftKind::R2C, comm);
  for (const auto& name : evolved_names) {
    state.add_field(name, true);
  }
  for (const auto& name : derived_names) {
    state.add_field(name, false);
  }

  const auto& g = state.geometry();
  const int x0 = g.ox0;
  const int y0 = g.oy0;
  const int lnx = g.local_nx;
  const int lny = g.local_ny;
  const bool device = (opt.execution == alouette::ExecutionKind::Cuda);

  // Build the initial state on Host (directly in state when Host-resident).
  std::vector<alouette::Field<double>> host_state;
  alouette::ConstFields host_views;
  if (device) {
    host_state.reserve(evolved_names.size());
    for (const auto& name : evolved_names) {
      host_state.emplace_back("ic_" + name, lnx, lny, 1,
                              alouette::FieldResidency::Host);
    }
    for (auto& f : host_state) {
      host_views.emplace_back(std::cref(f));
    }
  } else {
    for (const auto& name : evolved_names) {
      host_views.emplace_back(std::cref(state.current(name)));
    }
  }
  auto ic_field = [&](std::size_t idx) -> alouette::Field<double>& {
    return device ? host_state[idx] : state.current(evolved_names[idx]);
  };

  for (int j = 0; j < lny; ++j) {
    const double y = grid.dy * static_cast<double>(y0 + j);
    for (int i = 0; i < lnx; ++i) {
      const double x = grid.dx * static_cast<double>(x0 + i);
      const double eta_b = bubble_field(x, y);
      const double s1 = std::min(1.0, std::max(0.0, grain_field(x)));
      ic_field(0).host(i, j) = eta_b;
      ic_field(1).host(i, j) = (1.0 - eta_b) * s1;
      ic_field(2).host(i, j) = (1.0 - eta_b) * (1.0 - s1);
      ic_field(3).host(i, j) = 0.0;
      ic_field(4).host(i, j) = 0.0;
    }
  }
  // Initialize c_g, c_v to c_eq(h) at mu = 0 using the model's own h.
  {
    alouette::Field<double> h("h", lnx, lny, 1, alouette::FieldResidency::Host);
    if (!model->derived_field("h", host_views, h)) {
      throw std::runtime_error("the model does not provide h");
    }
    const auto& gas = model->params().gas;
    const auto& vacancy = model->params().vacancy;
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        const double weight = h.host(i, j);
        ic_field(3).host(i, j) = (1.0 - weight) * gas.equilibrium_matrix +
                                 weight * gas.equilibrium_bubble;
        ic_field(4).host(i, j) = (1.0 - weight) * vacancy.equilibrium_matrix +
                                 weight * vacancy.equilibrium_bubble;
      }
    }
  }
  if (device) {
    for (std::size_t a = 0; a < evolved_names.size(); ++a) {
      state.current(evolved_names[a]).copy_from(host_state[a]);
    }
  }
  state.update();

  // Set up SpectralEvolutionProblem wrapping FissionGas.
  const std::string transport_name =
      (opt.transport == alouette::CudaTransport::Aware) ? "aware" : "staged";
  alouette::SpectralEvolutionProblem evolution("fission_gas", grid,
                                               opt.execution, comm);
  evolution.set_model(model, evolved_names);
  evolution.set_time_integrator(
      "StabilizedSemiImplicit",
      alouette::Parameters{{"fft", "r2c"},
                           {"transport", transport_name},
                           {"dt", opt.dt}});
  evolution.initialize(state);

  // Set up VtiPostProcessing writing evolved + derived fields.
  alouette::VtiPostProcessing vti_pp(opt.out_dir, "fission_gas",
                                     all_output_names, 1, comm);

  // Reusable Host staging buffers for derived fields and diagnostics.
  std::vector<alouette::Field<double>> staged_state;
  if (device) {
    staged_state.reserve(evolved_names.size());
    for (const auto& name : evolved_names) {
      staged_state.emplace_back("staged_" + name, lnx, lny, 1,
                                alouette::FieldResidency::Host);
    }
  }
  alouette::ConstFields state_views;
  auto refresh_state = [&]() -> const alouette::ConstFields& {
    state_views.clear();
    if (device) {
      for (std::size_t a = 0; a < evolved_names.size(); ++a) {
        staged_state[a].copy_from(state.current(evolved_names[a]));
        state_views.emplace_back(std::cref(staged_state[a]));
      }
    } else {
      for (const auto& name : evolved_names) {
        state_views.emplace_back(std::cref(state.current(name)));
      }
    }
    return state_views;
  };

  auto populate_derived_fields = [&]() {
    const auto& u = refresh_state();
    alouette::Field<double> scratch("derived", lnx, lny, 1,
                                    alouette::FieldResidency::Host);
    for (const auto& name : derived_names) {
      if (!model->derived_field(name, u, scratch)) {
        throw std::runtime_error("the model does not provide '" + name + "'");
      }
      state.current(name).copy_from(scratch);
    }
  };

  if (alouette_examples::is_rank0()) {
    std::printf(
        "fission_gas: %dx%d cells, dx = %.3g nm, dt = %.3g s, %d steps\n",
        kNx, kNy, grid.dx * 1e9, opt.dt, opt.steps);
    std::printf("  execution: %s", device ? "cuda" : "host");
    if (device && opt.transport == alouette::CudaTransport::Aware) {
      std::printf(" (CUDA-aware MPI buffers)");
    }
    std::printf("\n");
    std::printf("  parameters: m = %.4g J/m3, kappa = %.4g J/m, "
                "L = %.4g m3/(J s) (x%.3g), D = %.4g m2/s (x%.3g), "
                "s_g0 = %.4g /(m3 s) (x%.3g)\n",
                model->params().barrier_coeff, model->params().kappa,
                model->params().mobility, opt.mobility_factor,
                model->params().diffusivity_gas, opt.diffusivity_factor,
                model->params().production_gas, opt.source_factor);
    std::printf("  bubbles: %d per boundary, %d total\n", kBubbles,
                2 * kBubbles);
    std::printf("  derived arrays: h mu_g mu_v chi_g chi_v rho_g rho_v\n");
  }

  const double cell_area = grid.dx * grid.dy;
  // Compensated (Kahan) global integral across all ranks.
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
    MPI_Allreduce(&sum, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return global * cell_area;
  };

  double produced_gas = 0.0;
  double produced_vacancy = 0.0;
  double initial_gas = 0.0;
  double initial_vacancy = 0.0;
  {
    const auto& start = refresh_state();
    initial_gas = integral(start[3].get());
    initial_vacancy = integral(start[4].get());
  }

  auto accumulate_production = [&]() {
    const auto& u = refresh_state();
    alouette::Field<double> h("h", lnx, lny, 1, alouette::FieldResidency::Host);
    model->derived_field("h", u, h);
    double local_gas = 0.0;
    double local_vacancy = 0.0;
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        const double matrix = 1.0 - h.host(i, j);
        local_gas += model->params().atomic_volume *
                     model->params().production_gas * matrix;
        local_vacancy += model->params().atomic_volume *
                         model->params().production_vacancy * matrix;
      }
    }
    produced_gas += local_gas * cell_area * opt.dt;
    produced_vacancy += local_vacancy * cell_area * opt.dt;
  };

  auto diagnostics = [&](double time) {
    const auto& u = refresh_state();
    const alouette::Field<double>& eta_b = u[0].get();
    const double eta_b_integral = integral(eta_b);
    double local_left = 0.0;
    double local_right = 0.0;
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        if (x0 + i < kNx / 2) {
          local_left += eta_b.host(i, j);
        } else {
          local_right += eta_b.host(i, j);
        }
      }
    }
    double sums[2] = {0.0, 0.0};
    MPI_Allreduce(&local_left, &sums[0], 1, MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(&local_right, &sums[1], 1, MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
    alouette::Field<double> mu_g("mu_g", lnx, lny, 1,
                                 alouette::FieldResidency::Host);
    alouette::Field<double> mu_v("mu_v", lnx, lny, 1,
                                 alouette::FieldResidency::Host);
    model->derived_field("mu_g", u, mu_g);
    model->derived_field("mu_v", u, mu_v);
    double lo_g = 0.0, hi_g = 0.0, lo_v = 0.0, hi_v = 0.0;
    alouette_examples::global_min_max(mu_g, lo_g, hi_g);
    alouette_examples::global_min_max(mu_v, lo_v, hi_v);
    const double mean_gas = alouette_examples::global_mean(u[3].get(), grid);
    const double mean_vacancy =
        alouette_examples::global_mean(u[4].get(), grid);
    const double mean_mu_g = alouette_examples::global_mean(mu_g, grid);
    const double mean_mu_v = alouette_examples::global_mean(mu_v, grid);
    const double F = evolution.lyapunov();
    if (alouette_examples::is_rank0()) {
      std::printf(
          "  t=%8.3g  eta_b=%11.5f nm2  [left=%11.5f right=%11.5f]  "
          "c_g=%.9f c_v=%.9f  mu_g mean=%.3e [%.3e,%.3e] "
          "mu_v mean=%.3e [%.3e,%.3e]  F_Helmholtz=%.6e\n",
          time, eta_b_integral * 1e18, sums[0] * cell_area * 1e18,
          sums[1] * cell_area * 1e18, mean_gas, mean_vacancy, mean_mu_g, lo_g,
          hi_g, mean_mu_v, lo_v, hi_v, F);
    }
  };

  double t = 0.0;
  populate_derived_fields();
  vti_pp.execute(state, t, opt.dt, alouette::Parameters{});
  diagnostics(t);

  for (int n = 0; n < opt.steps; ++n) {
    accumulate_production();
    evolution.solve(state, t, opt.dt);
    state.update();
    t += opt.dt;
    const bool do_snap = ((n + 1) % opt.snapshot_every == 0);
    if (do_snap) {
      populate_derived_fields();
      vti_pp.execute(state, t, opt.dt, alouette::Parameters{});
    }
    if ((n + 1) == opt.steps || do_snap) {
      diagnostics(t);
    }
  }

  const auto& final_state = refresh_state();
  const double final_gas = integral(final_state[3].get());
  const double final_vacancy = integral(final_state[4].get());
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
    std::printf("  output           = %s/fission_gas.pvd\n",
                opt.out_dir.c_str());
    std::printf("  note: the energy is the model's HELMHOLTZ functional, "
                "not the SLOTH grand potential; production makes it "
                "non-monotone.\n");
  }
  return 0;
}

}  // namespace

/**
 * \brief Example 15 entry point.
 * \param argc Argument count.
 * \param argv Argument vector; see print_usage().
 * \return 0 on success, 1 on a runtime failure, 2 on bad usage.
 */
int main(int argc, char** argv) {
  bool own_mpi = false;
  int rc = 0;
  try {
    const Options opt = parse_args(argc, argv);
    if (opt.help) {
      print_usage(stdout);
    } else {
      if (opt.execution == alouette::ExecutionKind::Cuda) {
        int initialized = 0;
        MPI_Initialized(&initialized);
        if (!initialized) {
          MPI_Init(&argc, &argv);
          own_mpi = true;
        }
        alouette::Runtime::configure_cuda(alouette::Runtime::mpi_comm(),
                                          opt.cuda_share_device);
      }
      alouette::Runtime::init(argc, argv);
      rc = run(opt);
    }
  } catch (const UsageError& error) {
    std::fprintf(stderr, "fission_gas: %s\n", error.what());
    rc = 2;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "fission_gas: %s\n", error.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  if (own_mpi) {
    MPI_Finalize();
  }
  return rc;
}
