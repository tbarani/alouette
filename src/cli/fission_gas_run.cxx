// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file fission_gas_run.cxx
 * \brief The `fission_gas_run` CLI command (stage 5,
 *        docs/DESIGN_STAGE5_MULTID.md).
 * \author Tommaso Barani
 */

#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/models/FissionGas.h"
#include "Arguments.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <nlohmann/json.hpp>

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <ios>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

/// g(0.922), the bubble-grain interface factor of the stage-4 reference
/// (tools/fission_gas_interface_reference.py, embedded there with its
/// method). sigma_mb = g(0.922) sqrt(kappa m).
constexpr double kGReference922 = 0.366769983;

/// Refuse an unknown key: the config contract refuses at every level.
void require_known(const nlohmann::json& object, const char* const* keys,
                   std::size_t count, const char* where) {
  for (auto it = object.begin(); it != object.end(); ++it) {
    bool known = false;
    for (std::size_t k = 0; k < count; ++k)
      if (it.key() == keys[k]) known = true;
    if (!known) {
      throw std::invalid_argument(std::string(where) + ": unknown key '" +
                                  it.key() + "'");
    }
  }
}

/// The switching weight h = eta_b^2 / Q at one cell.
double switching_weight(const double* eta, std::size_t count) {
  double q = 0.0;
  for (std::size_t p = 0; p < count; ++p) q += eta[p] * eta[p];
  if (q == 0.0) {
    throw std::runtime_error("the switching weight is undefined at Q = 0");
  }
  return eta[0] * eta[0] / q;
}

/// Build the parameter set: kim_parameters(grains) with the JSON overrides.
alouette::FissionGasParams build_params(const nlohmann::json& spec) {
  const nlohmann::json empty;
  const nlohmann::json& pj =
      spec.contains("params") ? spec.at("params") : empty;
  static const char* kKeys[] = {
      "grains",                      "barrier_coeff",
      "kappa",                       "interaction_bubble",
      "interaction_grain",           "mobility",
      "stabilization",               "atomic_volume",
      "gas_curvature_matrix",        "gas_curvature_bubble",
      "gas_equilibrium_matrix",      "gas_equilibrium_bubble",
      "vacancy_curvature_matrix",    "vacancy_curvature_bubble",
      "vacancy_equilibrium_matrix",  "vacancy_equilibrium_bubble",
      "diffusivity_gas",             "diffusivity_vacancy",
      "reference_diffusivity_gas",   "reference_diffusivity_vacancy",
      "production_gas",              "production_vacancy"};
  require_known(pj, kKeys, sizeof(kKeys) / sizeof(kKeys[0]), "params");

  const std::size_t grains = pj.value("grains", 2);
  alouette::FissionGasParams p = alouette::FissionGas::kim_parameters(grains);
  if (pj.contains("barrier_coeff")) p.barrier_coeff = pj.at("barrier_coeff");
  if (pj.contains("kappa")) p.kappa = pj.at("kappa");
  if (pj.contains("mobility")) p.mobility = pj.at("mobility");
  if (pj.contains("stabilization")) p.stabilization = pj.at("stabilization");
  if (pj.contains("atomic_volume")) p.atomic_volume = pj.at("atomic_volume");
  if (pj.contains("interaction_bubble") || pj.contains("interaction_grain")) {
    const double bubble = pj.value("interaction_bubble", 0.922);
    const double grain = pj.value("interaction_grain", 1.5);
    for (std::size_t i = 0; i < p.phases; ++i)
      for (std::size_t j = i + 1; j < p.phases; ++j) {
        const double value = (i == 0 || j == 0) ? bubble : grain;
        p.interaction[i * p.phases + j] = value;
        p.interaction[j * p.phases + i] = value;
      }
  }
  if (pj.contains("gas_curvature_matrix"))
    p.gas.curvature_matrix = pj.at("gas_curvature_matrix");
  if (pj.contains("gas_curvature_bubble"))
    p.gas.curvature_bubble = pj.at("gas_curvature_bubble");
  if (pj.contains("gas_equilibrium_matrix"))
    p.gas.equilibrium_matrix = pj.at("gas_equilibrium_matrix");
  if (pj.contains("gas_equilibrium_bubble"))
    p.gas.equilibrium_bubble = pj.at("gas_equilibrium_bubble");
  if (pj.contains("vacancy_curvature_matrix"))
    p.vacancy.curvature_matrix = pj.at("vacancy_curvature_matrix");
  if (pj.contains("vacancy_curvature_bubble"))
    p.vacancy.curvature_bubble = pj.at("vacancy_curvature_bubble");
  if (pj.contains("vacancy_equilibrium_matrix"))
    p.vacancy.equilibrium_matrix = pj.at("vacancy_equilibrium_matrix");
  if (pj.contains("vacancy_equilibrium_bubble"))
    p.vacancy.equilibrium_bubble = pj.at("vacancy_equilibrium_bubble");
  if (pj.contains("diffusivity_gas"))
    p.diffusivity_gas = pj.at("diffusivity_gas");
  if (pj.contains("diffusivity_vacancy"))
    p.diffusivity_vacancy = pj.at("diffusivity_vacancy");
  // The reference diffusivities default to FOLLOW D (the drag-only split);
  // an explicit value overrides.
  p.reference_diffusivity_gas =
      pj.value("reference_diffusivity_gas", p.diffusivity_gas);
  p.reference_diffusivity_vacancy =
      pj.value("reference_diffusivity_vacancy", p.diffusivity_vacancy);
  if (pj.contains("production_gas")) p.production_gas = pj.at("production_gas");
  if (pj.contains("production_vacancy"))
    p.production_vacancy = pj.at("production_vacancy");
  return p;
}

/// Lay the initial condition down, looping over the LOCAL slab with the
/// GLOBAL coordinates.
nlohmann::json init_ic(alouette::StabilizedSemiImplicit& solver,
             const nlohmann::json& spec, const alouette::FissionGasParams& p) {
  const nlohmann::json empty;
  const nlohmann::json& ic =
      spec.contains("initial_condition") ? spec.at("initial_condition") : empty;
  static const char* kIcKeys[] = {"kind", "values", "radius"};
  require_known(ic, kIcKeys, sizeof(kIcKeys) / sizeof(kIcKeys[0]),
                "initial_condition");
  const std::string kind = ic.value("kind", "bubble_gb");
  const int n_fields = solver.n_fields();
  const int phases = static_cast<int>(p.phases);
  const alouette::SpectralGrid& g = solver.grid();
  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const int z0 = solver.local_z0();
  const bool device = solver.execution() == alouette::ExecutionKind::Cuda;
  const auto [nx0, ny0, nz0] = solver.field(0).shape3();
  std::unique_ptr<alouette::Field<double>> staging;
  if (device) {
    staging = std::make_unique<alouette::Field<double>>("fg_ic_staging", nx0, ny0, nz0);
  }

  if (kind == "uniform") {
    const auto& values = ic.at("values");
    if (!values.is_array() ||
        values.size() != static_cast<std::size_t>(n_fields)) {
      throw std::invalid_argument(
          "initial_condition: 'values' must be an array of " +
          std::to_string(n_fields) + " numbers");
    }
    for (int a = 0; a < n_fields; ++a) {
      alouette::Field<double>& f = staging ? *staging : solver.field(a);
      const double value = values.at(static_cast<std::size_t>(a));
      for (int k = 0; k < f.extent(2); ++k)
        for (int j = 0; j < f.extent(1); ++j)
          for (int i = 0; i < f.extent(0); ++i) f.host(i, j, k) = value;
      if (staging) solver.field(a).copy_from(*staging);
    }
    return {{"initializer", "uniform_v1"}, {"values", values}};
  }
  if (kind != "bubble_gb") {
    throw std::invalid_argument("initial_condition: unknown kind '" + kind +
                                "' (expected 'uniform' or 'bubble_gb')");
  }

  // bubble_gb: a flat grain boundary at the middle of the last PHYSICAL
  // axis (z in 3D, y in 2D where Nz = 1), two grains, and a bubble of the
  // given radius centred on the boundary. The radius is in units of the
  // interface width l = 4 sqrt(kappa / (2 m)).
  const double radius_units = ic.value("radius", 1.5);
  const double xi = std::sqrt(p.kappa / (2.0 * p.barrier_coeff));
  const double l = 4.0 * xi;
  const double radius = radius_units * l;
  // The Gibbs-Thomson potential of a bubble of that radius:
  //   mu = sigma_mb Va / (R sum_s (c_bs - c_ms)),
  // with sigma_mb = g(0.922) sqrt(kappa m) (the stage-4 closure).
  // This is the 2D one-curvature closure (1/R); a 3D sphere would need 2/R.
  // No 3D dihedral or curvature claim is made here.
  const double sigma_mb = kGReference922 * std::sqrt(p.kappa * p.barrier_coeff);
  const double dc_sum = (p.gas.equilibrium_bubble - p.gas.equilibrium_matrix) +
                        (p.vacancy.equilibrium_bubble -
                         p.vacancy.equilibrium_matrix);
  const double mu = sigma_mb * p.atomic_volume / (radius * dc_sum);

  const bool is3d = g.Nz > 1;
  const double cx = 0.5 * g.Lx;
  const double cy = 0.5 * g.Ly;
  const double cz = 0.5 * g.Lz;
  const double gb_pos = is3d ? cz : cy;

  for (int a = 0; a < n_fields; ++a) {
    alouette::Field<double>& f = staging ? *staging : solver.field(a);
    const int nx = f.extent(0), ny = f.extent(1), nz = f.extent(2);
    for (int k = 0; k < nz; ++k) {
      const double z = g.dz * (z0 + k);
      for (int j = 0; j < ny; ++j) {
        const double y = g.dy * (y0 + j);
        for (int i = 0; i < nx; ++i) {
          const double x = g.dx * (x0 + i);
          const double r =
              is3d ? std::hypot(std::hypot(x - cx, y - cy), z - cz)
                   : std::hypot(x - cx, y - cy);
          const double bubble = 1.0 / (1.0 + std::exp((r - radius) / xi));
          const double normal = is3d ? z : y;
          const double grain = 1.0 / (1.0 + std::exp((normal - gb_pos) / xi));
          double eta[alouette::FissionGas::max_phases] = {};
          eta[0] = bubble;
          if (phases == 2) {
            eta[1] = 1.0 - bubble;
          } else {
            eta[1] = (1.0 - bubble) * grain;
            eta[2] = (1.0 - bubble) * (1.0 - grain);
          }
          if (a < phases) {
            f.host(i, j, k) = eta[static_cast<std::size_t>(a)];
          } else {
            // The species fields at the Gibbs-Thomson state of that radius:
            // c_s = c_eq(h) + mu H_s(h)/Va, H_s = (1-h)/k_ms + h/k_bs.
            const double h = switching_weight(eta, static_cast<std::size_t>(phases));
            const alouette::FissionGasSpecies& s =
                (a == phases) ? p.gas : p.vacancy;
            const double h_s = (1.0 - h) / s.curvature_matrix +
                               h / s.curvature_bubble;
            const double c_eq =
                (1.0 - h) * s.equilibrium_matrix + h * s.equilibrium_bubble;
            f.host(i, j, k) = c_eq + mu * h_s / p.atomic_volume;
          }
        }
      }
    }
    if (staging) solver.field(a).copy_from(*staging);
  }
  return {{"initializer", "bubble_gb_logistic_v1"}, {"radius_width_units", radius_units},
          {"radius", radius}, {"interface_width", l}, {"profile_xi", xi},
          {"center_xyz", {cx, cy, cz}}, {"grain_boundary_axis", is3d ? "z" : "y"},
          {"initial_mu", mu}, {"curvature_convention", "one_over_radius_even_in_3d"}};
}

void usage(FILE* stream = stderr) {
  std::fprintf(stream,
               "usage: alouette fission_gas_run --params <json> [--steps N] "
               "[--dt dt] [--out dir]\n"
               "  optional: --snapshot-every N  --checkpoint <ckpt>\n"
               "            --restart <ckpt>  --checkpoint-every N\n"
               "            --fft c2c|r2c             (transform kind, default r2c)\n"
               "            --execution host|cuda     (default host; CUDA %s)\n"
               "            --cuda-transport staged|aware (CUDA MPI buffers, default staged)\n"
               "            --cuda-share-device       (allow shared GPUs for correctness tests)\n",
               alouette::cuda_execution_compiled() ? "compiled" : "not compiled");
}

}  // namespace

/** \brief Print command help without initializing the runtime. */
void fission_gas_run_help() { usage(stdout); }

/**
 * \brief The fission_gas_run command entry point (owns its Runtime
 *        init/finalize; main.cxx dispatches here before its own init).
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on success, 2 on a usage/config error, 1 on a failed run.
 */
int fission_gas_run_main(int argc, char** argv) {
  int rc = 0;
  alouette::cli::CliRuntime runtime("fission_gas_run");
  try {
    runtime.start_mpi(argc, argv);
    std::string params_json;
    std::string out_dir = "out";
    long steps = 100;
    double dt = 1e-3;
    long snap_every = 0;
    std::string restart_path;
    std::string checkpoint_path;
    long checkpoint_every = 0;
    std::string fft_name = "r2c";
    alouette::cli::ExecutionOptions exec_opts;

    for (int k = 1; k < argc; ++k) {
      const std::string arg = argv[k];
      auto next = [&](const char* name) -> std::string {
        return alouette::cli::next_value(argc, argv, k, name);
      };
      if (k == 1 && arg == "fission_gas_run") {
        // already the command
      } else if (arg == "--params") {
        params_json = next("--params");
      } else if (arg == "--steps") {
        steps = alouette::cli::nonnegative_long(next("--steps"), "--steps");
      } else if (arg == "--dt") {
        dt = alouette::cli::positive_double(next("--dt"), "--dt");
      } else if (arg == "--out") {
        out_dir = next("--out");
      } else if (arg == "--snapshot-every") {
        snap_every = alouette::cli::nonnegative_long(next("--snapshot-every"), "--snapshot-every");
      } else if (arg == "--restart") {
        restart_path = next("--restart");
      } else if (arg == "--checkpoint") {
        checkpoint_path = next("--checkpoint");
      } else if (arg == "--checkpoint-every") {
        checkpoint_every = alouette::cli::nonnegative_long(next("--checkpoint-every"), "--checkpoint-every");
      } else if (arg == "--fft") {
        fft_name = next("--fft");
      } else if (alouette::cli::try_parse_execution_flag(argc, argv, k, exec_opts)) {
        // handled by ExecutionOptions
      } else {
        throw std::invalid_argument("unknown argument '" + arg + "'");
      }
    }
    if (params_json.empty()) {
      throw std::invalid_argument("missing required --params <json>");
    }

    // Transform kind (docs/DESIGN_R2C.md D7/A5): explicit, default r2c. An
    // unknown value is a usage error, refused before any grid or model is
    // built rather than silently falling back to the default.
    alouette::FftKind fft_kind = alouette::FftKind::R2C;
    if (fft_name == "r2c") {
      fft_kind = alouette::FftKind::R2C;
    } else if (fft_name == "c2c") {
      fft_kind = alouette::FftKind::C2C;
    } else {
      throw std::invalid_argument("unknown --fft value '" + fft_name +
                                  "' (expected c2c or r2c)");
    }

    runtime.start(argc, argv, exec_opts);

    std::ifstream in(params_json);
    if (!in) {
      throw std::invalid_argument("cannot open params JSON " + params_json);
    }
    nlohmann::json spec;
    in >> spec;
    static const char* kTopKeys[] = {"grid", "params", "initial_condition",
                                     "output"};
    require_known(spec, kTopKeys, sizeof(kTopKeys) / sizeof(kTopKeys[0]),
                  "the params JSON");
    if (!spec.contains("grid")) {
      throw std::invalid_argument("the params JSON requires a 'grid' block");
    }

    // Grid.
    const nlohmann::json& gj = spec.at("grid");
    static const char* kGridKeys[] = {"Nx", "Ny", "Nz", "Lx", "Ly", "Lz"};
    require_known(gj, kGridKeys, sizeof(kGridKeys) / sizeof(kGridKeys[0]),
                  "grid");
    const int Nx = gj.value("Nx", 64);
    const int Ny = gj.value("Ny", 64);
    const int Nz = gj.value("Nz", 1);
    const double Lx = gj.value("Lx", 12.0);
    const double Ly = gj.value("Ly", 12.0);
    const double Lz = gj.value("Lz", 1.0);
    alouette::SpectralGrid grid(Nx, Ny, Nz, Lx, Ly, Lz);

    const alouette::FissionGas model(build_params(spec));
    const nlohmann::json no_output;
    const nlohmann::json& oj =
        spec.contains("output") ? spec.at("output") : no_output;
    static const char* kOutKeys[] = {"label"};
    require_known(oj, kOutKeys, sizeof(kOutKeys) / sizeof(kOutKeys[0]),
                  "output");
    const std::string label = oj.value("label", "fission_gas");

    alouette::StabilizedSemiImplicit solver(
        grid, model, dt, nullptr, fft_kind, exec_opts.execution,
        exec_opts.cuda_transport);
    const bool device = solver.execution() == alouette::ExecutionKind::Cuda;
    nlohmann::json initialization;
    if (!restart_path.empty()) {
      // The checkpoint supplies the state, so no IC is laid down on top.
      solver.load_checkpoint(restart_path);
      initialization = {{"initializer", "checkpoint"}, {"path", restart_path}};
    } else {
      initialization = init_ic(solver, spec, model.params());
    }

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
      std::printf("alouette fission_gas_run: grid=%dx%dx%d dt=%g steps=%ld\n",
                  Nx, Ny, Nz, dt, steps);
      if (!restart_path.empty()) {
        std::printf("  restarted from  = %s (t=%g)\n", restart_path.c_str(),
                    solver.time());
      }
    }

    // One series, every field and every derived field in one frame.
    alouette::OutputSeries series(out_dir, label,
                                  alouette::output_grid(solver.grid()),
                                  alouette::Runtime::mpi_comm());
    nlohmann::json run_context = {{"command", "fission_gas_run"},
        {"status", "configured"}, {"requested_steps", steps}, {"completed_steps", 0},
        {"initialization", initialization}, {"output_directory", out_dir}, {"label", label},
        {"snapshot_every", snap_every}, {"checkpoint_path", checkpoint_path},
        {"checkpoint_every", checkpoint_every}};
    const std::string manifest_path = out_dir + "/run_manifest.json";
    solver.write_run_manifest(manifest_path, run_context.dump());
    const bool writes_frames = snap_every > 0 && steps >= snap_every;
    if (!device || writes_frames) {
      for (int a = 0; a < static_cast<int>(model.params().phases); ++a) {
        series.add("eta" + std::to_string(a), solver.field(a));
      }
      series.add("c_g", solver.field(static_cast<int>(model.params().phases)));
      series.add("c_v", solver.field(static_cast<int>(model.params().phases) + 1));
      alouette::ConstFields derived_views;
      for (int a = 0; a < solver.n_fields(); ++a) {
        derived_views.push_back(std::cref(solver.field(a)));
      }
      std::vector<alouette::Field<double>> host_state;
      alouette::ConstFields host_views;
      if (device) {
        const auto [nx, ny, nz] = solver.field(0).shape3();
        host_state.reserve(static_cast<std::size_t>(solver.n_fields()));
        host_views.reserve(static_cast<std::size_t>(solver.n_fields()));
        for (int a = 0; a < solver.n_fields(); ++a) {
          host_state.emplace_back("probe_state", nx, ny, nz);
          host_state.back().copy_from(solver.field(a));
          host_views.push_back(std::cref(host_state.back()));
        }
      }
      const alouette::ConstFields& probe_views = device ? host_views : derived_views;
      for (const char* derived :
           {"h", "mu_g", "mu_v", "chi_g", "chi_v", "rho_g", "rho_v"}) {
        const alouette::Field<double>& f0 = solver.field(0);
        alouette::Field<double> probe(derived, f0.extent(0), f0.extent(1),
                                      f0.extent(2));
        // Ask the model first: a name it does not answer to must not become an
        // empty array in every frame.
        if (model.derived_field(derived, probe_views, probe)) {
          series.add_derived(derived, model, derived_views);
        }
      }
    }

    long completed_steps = 0;
    for (long n = 0; n < steps; ++n) {
      solver.step();
      ++completed_steps;
      if (snap_every > 0 && (n + 1) % snap_every == 0) {
        series.write(solver.time());
      }
      if (!checkpoint_path.empty() && checkpoint_every > 0 &&
          (n + 1) % checkpoint_every == 0) {
        solver.save_checkpoint(checkpoint_path);
      }
    }
    if (!checkpoint_path.empty() && checkpoint_every <= 0) {
      solver.save_checkpoint(checkpoint_path);
    }

    // Report. Hexfloat, so the check's restart comparison is exact. Every
    // collective here (lyapunov and the per-field mean reductions) runs on ALL
    // ranks; only the printing is rank-0 guarded (house rule 8).
    const double F = solver.lyapunov();
    std::vector<double> field_means(
        static_cast<std::size_t>(solver.n_fields()), 0.0);
    for (int a = 0; a < solver.n_fields(); ++a) {
      if (device) {
        field_means[static_cast<std::size_t>(a)] =
            solver.state_diagnostics(a).mass / (grid.Lx * grid.Ly * grid.Lz);
      } else {
        double local_sum = 0.0;
        const auto& f = solver.field(a);
        for (int k = 0; k < f.extent(2); ++k)
          for (int j = 0; j < f.extent(1); ++j)
            for (int i = 0; i < f.extent(0); ++i) local_sum += f.host(i, j, k);
        double total = 0.0;
        MPI_Allreduce(&local_sum, &total, 1, MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD);
        field_means[static_cast<std::size_t>(a)] =
            total / (static_cast<double>(Nx) * static_cast<double>(Ny) *
                     static_cast<double>(Nz));
      }
    }
    if (rank == 0) {
      std::printf("time %a\n", solver.time());
      std::printf("F %a\n", F);
      const char* names[] = {"eta", "c_g", "c_v"};
      for (int a = 0; a < solver.n_fields(); ++a) {
        const std::string name =
            a < static_cast<int>(model.params().phases)
                ? std::string(names[0]) + std::to_string(a)
                : names[a - static_cast<int>(model.params().phases) + 1];
        std::printf("mean %s %a\n", name.c_str(),
                    field_means[static_cast<std::size_t>(a)]);
      }
      std::printf("  output          = %s\n", series.collector_path().c_str());
    }
    run_context["status"] = "completed";
    run_context["completed_steps"] = completed_steps;
    solver.write_run_manifest(manifest_path, run_context.dump());
  } catch (const std::invalid_argument& e) {
    // A config/usage error is exit 2, like the rest of the CLI.
    std::fprintf(stderr, "alouette fission_gas_run: %s\n", e.what());
    usage();
    rc = 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "alouette fission_gas_run: %s\n", e.what());
    rc = 1;
  }
  return rc;
}
