// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file fission_gas.cxx
 * \brief Example 15: the coupled Allen-Cahn / grand-potential fission-gas
 *        model, SI units, bubbles on two periodic grain boundaries.
 *        Host by default; `--execution cuda` selects the opt-in device path.
 * \author Tommaso Barani
 */

#include "alouette/core/Execution.h"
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
#include <exception>
#include <stdexcept>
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

/// A command-line grammar error: exit 2, never a partly-configured run.
struct UsageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/// The example's command line.
struct Options {
  std::string out_dir = "out_fission_gas";  ///< Output directory.
  int steps = 40000;                        ///< Time steps.
  int snapshot_every = 20;                  ///< Frames every N steps.
  double dt = kDt;                          ///< Time step [s].
  double mobility_factor = 1.0;             ///< Multiplier on L.
  double diffusivity_factor = 1.0;          ///< Multiplier on D.
  double source_factor = 1.0;               ///< Multiplier on s0.
  alouette::ExecutionKind execution = alouette::ExecutionKind::Host;
  alouette::CudaTransport transport = alouette::CudaTransport::Staged;
  bool transport_set = false;              ///< The user named --cuda-transport.
  bool cuda_share_device = false;           ///< Allow ranks to share a GPU.
  bool help = false;                        ///< Print the grammar and stop.
};

/**
 * \brief Parse one full-token double, refusing trailing garbage.
 * \param text The token.
 * \param flag The flag name, for the message.
 * \return The parsed value.
 * \throws UsageError If the token is not a number.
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
 * \param text The token.
 * \param flag The flag name, for the message.
 * \return The parsed value.
 * \throws UsageError If the token is not an integer.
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
 * \param stream Destination (stdout for --help, stderr for a refusal).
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
 * \brief Parse the command line; the positional arguments come first.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return The parsed options.
 * \throws UsageError On an unknown flag, a missing/malformed value, or a CUDA
 *         option selected without `--execution cuda`.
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
      opt.mobility_factor = parse_double(next("--mobility-factor"),
                                         "--mobility-factor");
    } else if (arg == "--diffusivity-factor") {
      opt.diffusivity_factor = parse_double(next("--diffusivity-factor"),
                                            "--diffusivity-factor");
    } else if (arg == "--source-factor") {
      opt.source_factor = parse_double(next("--source-factor"),
                                       "--source-factor");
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
 * \brief Run the example over a parsed command line.
 * \param opt The parsed options.
 * \return 0 on success.
 */
int run(const Options& opt) {
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  alouette::FissionGas model(parameters(opt.mobility_factor,
                                        opt.diffusivity_factor,
                                        opt.source_factor));
  alouette::StabilizedSemiImplicit solver(
      grid, model, opt.dt, nullptr, alouette::FftKind::R2C, opt.execution,
      opt.transport);
  const bool device = solver.execution() == alouette::ExecutionKind::Cuda;

  // ---- 4. the initial state, over THIS rank's slab, GLOBAL coordinates.
  // On CUDA the solver owns device fields, so every host-side loop below runs
  // on a Host field and the result is uploaded with copy_from(). On Host the
  // same code addresses the solver fields directly, which keeps the default
  // path byte-identical to the pre-CUDA example.
  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const int lnx = solver.field(0).extent(0);
  const int lny = solver.field(0).extent(1);
  std::vector<alouette::Field<double>> host_state;
  alouette::ConstFields host_views;
  if (device) {
    host_state.reserve(static_cast<std::size_t>(solver.n_fields()));
    for (int a = 0; a < solver.n_fields(); ++a) {
      host_state.emplace_back("fission_gas_ic_" + std::to_string(a), lnx, lny,
                              1);
    }
    for (auto& f : host_state) host_views.emplace_back(std::cref(f));
  } else {
    for (int a = 0; a < solver.n_fields(); ++a) {
      host_views.emplace_back(std::cref(solver.field(a)));
    }
  }
  auto field = [&](int a) -> alouette::Field<double>& {
    return device ? host_state[static_cast<std::size_t>(a)] : solver.field(a);
  };
  for (int j = 0; j < lny; ++j) {
    const double y = grid.dy * static_cast<double>(y0 + j);
    for (int i = 0; i < lnx; ++i) {
      const double x = grid.dx * static_cast<double>(x0 + i);
      const double eta_b = bubble_field(x, y);
      const double s1 = std::min(1.0, std::max(0.0, grain_field(x)));
      field(0).host(i, j) = eta_b;
      field(1).host(i, j) = (1.0 - eta_b) * s1;
      field(2).host(i, j) = (1.0 - eta_b) * (1.0 - s1);
    }
  }
  // h is species-independent, but the model's composite evaluates the two
  // species as well. Start their fields at a finite placeholder so the probe
  // never reads uninitialized memory; the loop below overwrites both from h.
  for (int a = 3; a < solver.n_fields(); ++a) {
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) field(a).host(i, j) = 0.0;
    }
  }
  // c_s = c_eq(h) at mu = 0, built from the model's OWN switching weight
  // (a hand-rolled eta_b^2/Q is the mirror-kernel pattern this branch has
  // been bitten by twice). The model call runs on the Host views, which are
  // the staged fields on CUDA.
  {
    alouette::Field<double> h("h", lnx, lny, 1);
    if (!model.derived_field("h", host_views, h)) {
      throw std::runtime_error("the model does not provide h");
    }
    const auto& gas = model.params().gas;
    const auto& vacancy = model.params().vacancy;
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        const double weight = h.host(i, j);
        field(3).host(i, j) = (1.0 - weight) * gas.equilibrium_matrix +
                              weight * gas.equilibrium_bubble;
        field(4).host(i, j) = (1.0 - weight) * vacancy.equilibrium_matrix +
                              weight * vacancy.equilibrium_bubble;
      }
    }
  }
  if (device) {
    for (int a = 0; a < solver.n_fields(); ++a) {
      solver.field(a).copy_from(host_state[static_cast<std::size_t>(a)]);
    }
  }

  // ---- 5. the output: every field and every derived field, one series.
  // OutputSeries stages CUDA fields into its own Host mirrors; on Host the
  // series borrows the solver fields directly.
  alouette::OutputSeries series(opt.out_dir, "fission_gas",
                                alouette::output_grid(solver.grid()),
                                alouette::Runtime::mpi_comm());
  const char* field_names[5] = {"eta_b", "eta_1", "eta_2", "c_g", "c_v"};
  for (int a = 0; a < 5; ++a) series.add(field_names[a], solver.field(a));
  alouette::ConstFields solver_views;
  for (int a = 0; a < solver.n_fields(); ++a)
    solver_views.emplace_back(std::cref(solver.field(a)));
  // Probe derived names on Host fields: a model kernel indexes host storage,
  // and on CUDA the solver fields are device-resident.
  alouette::ConstFields probe_views;
  std::vector<alouette::Field<double>> probe_state;
  if (device) {
    probe_state = solver.stage_host_state();
    for (auto& f : probe_state) probe_views.emplace_back(std::cref(f));
  } else {
    probe_views = solver_views;
  }
  const char* derived_names[7] = {"h",     "mu_g",  "mu_v", "chi_g",
                                  "chi_v", "rho_g", "rho_v"};
  for (const char* name : derived_names) {
    alouette::Field<double> probe(name, lnx, lny, 1);
    if (model.derived_field(name, probe_views, probe)) {
      // The series registers the solver's own fields; on CUDA it refreshes
      // its staged mirrors on every write() before calling the provider.
      series.add_derived(name, model, solver_views);
    }
  }

  // A Host view of the current state for the diagnostics. On CUDA this is
  // the collective stage_host_state() copy; on Host it is just the solver's
  // own fields. The production budget needs h at the start of EVERY step,
  // so this is also the cost of the per-step accounting on CUDA.
  std::vector<alouette::Field<double>> staged_state;
  alouette::ConstFields state_views;
  auto refresh_state = [&]() -> const alouette::ConstFields& {
    state_views.clear();
    if (device) {
      staged_state = solver.stage_host_state();
      for (auto& f : staged_state) state_views.emplace_back(std::cref(f));
    } else {
      for (int a = 0; a < solver.n_fields(); ++a) {
        state_views.emplace_back(std::cref(solver.field(a)));
      }
    }
    return state_views;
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
                model.params().barrier_coeff, model.params().kappa,
                model.params().mobility, opt.mobility_factor,
                model.params().diffusivity_gas, opt.diffusivity_factor,
                model.params().production_gas, opt.source_factor);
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
  double initial_gas = 0.0;
  double initial_vacancy = 0.0;
  {
    const auto& start = refresh_state();
    initial_gas = integral(start[3].get());
    initial_vacancy = integral(start[4].get());
  }
  // The production budget: the scheme's explicit source is evaluated at
  // the STATE AT THE START of the step, so the accumulation below runs
  // before solver.step(). The flux divergence's k = 0 symbol vanishes
  // identically, so the inventory change is the production integral to
  // roundoff (the same guarantee the stage-3 inventory check uses).
  auto accumulate_production = [&]() {
    const auto& u = refresh_state();
    alouette::Field<double> h("h", lnx, lny, 1);
    model.derived_field("h", u, h);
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
    produced_gas += local_gas * cell_area * opt.dt;
    produced_vacancy += local_vacancy * cell_area * opt.dt;
  };
  auto diagnostics = [&](double time) {
    const auto& u = refresh_state();
    const alouette::Field<double>& eta_b = u[0].get();
    const double eta_b_integral = integral(eta_b);
    // The two boundaries, split at the mid-grain x = 600 nm: a roundoff
    // symmetry canary (the cell is x-mirror symmetric and the model is
    // equivariant under the grain swap), not a physics check.
    double local_left = 0.0;
    double local_right = 0.0;
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        const int gi = x0 + i;
        if (gi < kNx / 2) {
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
    alouette::Field<double> mu_g("mu_g", lnx, lny, 1);
    alouette::Field<double> mu_v("mu_v", lnx, lny, 1);
    model.derived_field("mu_g", u, mu_g);
    model.derived_field("mu_v", u, mu_v);
    double lo_g = 0.0, hi_g = 0.0, lo_v = 0.0, hi_v = 0.0;
    alouette_examples::global_min_max(mu_g, lo_g, hi_g);
    alouette_examples::global_min_max(mu_v, lo_v, hi_v);
    const double mean_gas =
        alouette_examples::global_mean(u[3].get(), solver.grid());
    const double mean_vacancy =
        alouette_examples::global_mean(u[4].get(), solver.grid());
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
  for (int n = 0; n < opt.steps; ++n) {
    accumulate_production();
    solver.step();
    if ((n + 1) % opt.snapshot_every == 0) series.write(solver.time());
    if ((n + 1) == opt.steps || (n + 1) % opt.snapshot_every == 0) {
      diagnostics(solver.time());
    }
  }

  const auto& final_state = refresh_state();
  const double final_gas = integral(final_state[3].get());
  const double final_vacancy = integral(final_state[4].get());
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
  return 0;
}

}  // namespace

/**
 * \brief The example entry point.
 * \param argc The argument count.
 * \param argv The arguments; see print_usage().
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
        // CUDA placement is a COLLECTIVE choice made before Kokkos starts.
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
  if (own_mpi) MPI_Finalize();
  return rc;
}
