// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file main.cxx
 * \brief alouette CLI (M1).
 * \author Tommaso Barani
 */

#include "alouette/core/Field.h"
#include "alouette/core/BuildInfo.h"
#include "Arguments.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"
#include "../core/MpiComm.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/io/vti.h"
#include "alouette/models/Model.h"
#include "alouette/models/PhysicsIdentity.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_registry.h"

#include <nlohmann/json.hpp>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Establish CLI argument agreement before selecting the backend. Runtime
// borrows this MPI instance; help and version bypass both runtimes.
class PhaseFieldRuntime {
 public:
  void start_mpi(int& argc, char**& argv) {
    MPI_Init(&argc, &argv);
    owns_mpi_ = true;
    int ranks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (ranks == 1) return;
    void* comm = alouette::Runtime::mpi_comm();
    try {
      std::string local, root;
      int length = 0;
      alouette::core::collective_guard(comm, "phase_field_run arguments", [&] {
        for (int i = 1; i < argc; ++i) local.append(argv[i]).push_back('\0');
        if (local.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
          throw std::invalid_argument("arguments exceed MPI count limit");
        length = static_cast<int>(local.size());
      });
      MPI_Bcast(&length, 1, MPI_INT, 0, MPI_COMM_WORLD);
      alouette::core::collective_guard(comm, "phase_field_run argument buffer", [&] {
        root = local;
        root.resize(static_cast<std::size_t>(length));
      });
      MPI_Bcast(root.data(), length, MPI_CHAR, 0, MPI_COMM_WORLD);
      alouette::core::collective_guard(comm, "phase_field_run arguments", [&] {
        if (local != root)
          throw std::invalid_argument("ranks must use identical CLI arguments (including --execution)");
      });
    } catch (const std::runtime_error& e) {
      throw std::invalid_argument(e.what());
    }
  }

  void start(int& argc, char**& argv, alouette::ExecutionKind execution, bool share_cuda) {
    if (execution == alouette::ExecutionKind::Cuda) {
      try {
        alouette::Runtime::configure_cuda(alouette::Runtime::mpi_comm(), share_cuda);
      } catch (const std::runtime_error& e) {
        throw std::invalid_argument(e.what());
      }
    }
    alouette::Runtime::init(argc, argv);
    started_ = true;
  }

  ~PhaseFieldRuntime() {
    if (started_) alouette::Runtime::finalize();
    if (owns_mpi_) MPI_Finalize();
  }

 private:
  bool owns_mpi_ = false;
  bool started_ = false;
};

std::unique_ptr<alouette::Model> make_model(const std::string& name) {
  // Generated: see tools/codegen_registry.py. The hand-written version this
  // replaced had drifted out of sync with free_energies/, so five of nine
  // declarations could not be selected from the command line at all.
  return alouette::generated::make_model(name);
}

void usage(FILE* stream = stderr) {
  std::fprintf(stream,
               "usage: alouette phase_field_run --model <json> --steps N "
               "--dt dt --out out/\n"
               "  optional: --snapshot-every N  --seed K\n"
                "            --restart <ckpt>          (continue from a checkpoint)\n"
                "            --restart-allow-timestep-change\n"
                "            --restart-allow-unverified-integration\n"
               "            --checkpoint <ckpt>       (write a checkpoint)\n"
               "            --checkpoint-every N      (write every N steps)\n"
               "            --fft c2c|r2c             (transform kind, default "
               "r2c)\n"
               "            --execution host|cuda     (default host; CUDA %s)\n"
               "            --cuda-transport staged|aware (CUDA MPI buffers, default staged)\n"
               "            --cuda-share-device       (allow shared GPUs for correctness tests)\n"
               "            --snapshot-bulk-energy    (include bulk_energy in frames)\n"
               "            --report                  (print the solver "
               "workload/memory report)\n"
               "            --report-only             (print it and exit "
               "before output)\n"
               "\n"
               "other commands:\n"
               "  alouette fission_gas_run --params <json> [--steps N] [--dt "
               "dt] [--out dir]\n"
               "  alouette pore_migration_run --params <json> [--steps N] "
               "[--dt dt] [--substeps n]\n"
               "                              [--out dir] [--snapshot-every "
               "N]\n"
                "  alouette boundary_pore_run [--nx N] [--ny N] [--lx m] "
                "[--ly m] [--steps N] [--dt s]\n"
                "                              [--out dir] [--snapshot-every "
                 "N] [--checkpoint f] [--restart f]\n",
               alouette::cuda_execution_compiled() ? "compiled" : "not compiled");
}

// Deterministic, decomposition-independent pseudo-random value at the GLOBAL
// index (i, j).
//
// This has to be a function of the global index, not a sequential RNG walk
// over the local slab: with a pencil decomposition each rank owns a different
// slab, so a sequential generator would hand every rank a different sequence
// and the run would change with np.
double noise_at(int i, int j, int k, unsigned seed) {
  unsigned int h = 0x9E3779B9u ^ (seed * 0x85EBCA6Bu);
  h ^= static_cast<unsigned int>(i) * 0x85EBCA6Bu;
  h ^= static_cast<unsigned int>(j) * 0xC2B2AE35u;
  h ^= static_cast<unsigned int>(k) * 0x27D4EB2Fu;
  h *= 0x27D4EB2Fu;
  h ^= h >> 15;
  return -0.1 + 0.2 * (static_cast<double>(h & 0xFFFFFFu) / 16777216.0);
}

// Fill the noise IC.
//
// IMPORTANT: loop over THIS RANK'S LOCAL slab (the solver's own extents) and
// take the physical coordinate from the GLOBAL index. The solver works on a
// copy of the grid, so the grid the caller passed in has no decomposition
// information -- looping to its Nx/Ny would write past the end of the slab.
/// Seed the fields from the declaration's `initial_condition` block.
///
/// Why this exists. The generic noise above fills EVERY field, so a
/// grand-potential run started at c ~ 0 when the physical composition is ~0.75:
/// it ran, converged, and looked plausible while simulating nothing. The
/// initial condition is physics, so it belongs with the physics.
///
/// Schema, per field name:
///   "initial_condition": {
///     "phi": {"kind": "noise",   "mean": 0.5, "amplitude": 0.1},
///     "c":   {"kind": "uniform", "value": 0.75}
///   }
///
/// A field with no entry falls back to the generic noise, so existing
/// declarations behave exactly as before.
///
/// \param s    The solver, already constructed.
/// \param spec The parsed declaration.
/// \param seed Seed for the `noise` kind.
/// \throws std::invalid_argument On an unknown kind or a malformed entry.
/// \return The resolved initializer settings actually applied.
nlohmann::json init_from_spec(alouette::StabilizedSemiImplicit& s,
                    const nlohmann::json& spec, unsigned seed) {
  const nlohmann::json ic = spec.value("initial_condition",
                                       nlohmann::json::object());

  // The declaration fixes the field layout (non-conserved first, then
  // conserved), so the CLI can name the fields it is seeding without the Model
  // interface having to expose per-field names.
  std::vector<std::string> names;
  for (const char* key : {"nonconserved", "conserved"}) {
    if (spec.contains(key)) {
      for (const auto& n : spec.at(key)) {
        names.push_back(n.get<std::string>());
      }
    }
  }
  if (static_cast<int>(names.size()) != s.n_fields()) {
    throw std::invalid_argument(
        "initial_condition: the declaration lists " +
        std::to_string(names.size()) + " field names but the model has " +
        std::to_string(s.n_fields()) + " fields");
  }

  const int x0 = s.local_x0();
  const int y0 = s.local_y0();
  const auto [nx, ny, nz] = s.field(0).shape3();
  nlohmann::json resolved = {{"initializer", "global_index_noise_or_uniform_v1"},
                            {"seed", seed}, {"fields", nlohmann::json::object()}};
  std::unique_ptr<alouette::Field<double>> staging;
  if (s.execution() == alouette::ExecutionKind::Cuda) {
    staging = std::make_unique<alouette::Field<double>>("initial_condition", nx, ny, nz);
  }
  for (int a = 0; a < s.n_fields(); ++a) {
    auto& f = staging ? *staging : s.field(a);

    // Fall back to the generic noise when the declaration says nothing, so
    // existing declarations behave exactly as they did.
    std::string kind = "noise";
    double mean = 0.0;
    double amp = 0.1;
    double value = 0.0;
    if (ic.contains(names[static_cast<std::size_t>(a)])) {
      const nlohmann::json& e = ic.at(names[static_cast<std::size_t>(a)]);
      kind = e.value("kind", "noise");
      mean = e.value("mean", 0.0);
      amp = e.value("amplitude", 0.1);
      value = e.value("value", 0.0);
    }
    if (kind != "noise" && kind != "uniform") {
      throw std::invalid_argument(
          "initial_condition for '" + names[static_cast<std::size_t>(a)] +
          "': unknown kind '" + kind + "' (expected 'noise' or 'uniform')");
    }
    resolved["fields"][names[static_cast<std::size_t>(a)]] = kind == "uniform"
        ? nlohmann::json{{"kind", kind}, {"value", value}}
        : nlohmann::json{{"kind", kind}, {"mean", mean}, {"amplitude", amp}};
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          // noise_at returns [-0.1, 0.1); preserve the historical 2D initializer.
          f.host(i, j, k) = (kind == "uniform") ? value :
              mean + amp * (noise_at(x0+i, y0+j, s.local_z0()+k, seed) / 0.1);
        }
      }
    }
    if (staging) s.field(a).copy_from(*staging);
  }
  return resolved;
}

// Circular-grain initial condition for the multi-phase Allen-Cahn model:
// phase 0 inside radius R0 (tanh profile), phase 1 outside. Same rule: local
// extents, global coordinates.
nlohmann::json init_grain(alouette::StabilizedSemiImplicit& s) {
  const alouette::SpectralGrid& g = s.grid();
  const double cx = 0.5 * g.Lx;
  const double cy = 0.5 * g.Ly;
  const bool three_d = g.Nz > 1;
  const double cz = 0.5 * g.Lz;
  const double R0 = 0.25 * (three_d ? std::min({g.Lx, g.Ly, g.Lz}) : std::min(g.Lx, g.Ly));
  const double w = std::sqrt(2.0);
  const int x0 = s.local_x0();
  const int y0 = s.local_y0();
  const auto [nx, ny, nz] = s.field(0).shape3();
  std::unique_ptr<alouette::Field<double>> host0, host1;
  if (s.execution() == alouette::ExecutionKind::Cuda) {
    host0 = std::make_unique<alouette::Field<double>>("grain_inside", nx, ny, nz);
    host1 = std::make_unique<alouette::Field<double>>("grain_outside", nx, ny, nz);
  }
  auto& p0 = host0 ? *host0 : s.field(0);
  auto& p1 = host1 ? *host1 : s.field(1);
  for (int k = 0; k < nz; ++k) {
    const double z = three_d ? (s.local_z0() + k) * g.dz - cz : 0.0;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = (x0 + i) * g.dx - cx;
        const double y = (y0 + j) * g.dy - cy;
        const double r = three_d ? std::sqrt(x*x + y*y + z*z) : std::sqrt(x*x + y*y);
        const double inside = 0.5 * (1.0 - std::tanh((r - R0) / w));
        p0.host(i, j, k) = inside;
        p1.host(i, j, k) = 1.0 - inside;
      }
    }
  }
  if (host0) {
    s.field(0).copy_from(*host0);
    s.field(1).copy_from(*host1);
  }
  if (three_d) return {{"initializer", "spherical_grain_tanh_v1"},
                      {"center_xyz", {cx, cy, cz}}, {"radius", R0}, {"width", w}};
  return {{"initializer", "circular_grain_tanh_v1"},
          {"center_xy", {cx, cy}}, {"radius", R0}, {"width", w}};
}

}  // namespace

// The fission-gas driver is its own command in its own translation unit
// (cli/fission_gas_run.cxx, docs/DESIGN_STAGE5_MULTID.md): it shares no code
// with phase_field_run, so the M8 cli_reproduction check's bit-for-bit
// comparison of the free-energy driver is not at risk. It owns its own
// Runtime init/finalize, so it is dispatched BEFORE this file's init.
int fission_gas_run_main(int argc, char** argv);
// The pore-migration driver follows the same pattern
// (cli/pore_migration_run.cxx, docs/DESIGN_PORE_MIGRATION.md section 10, M-c).
int pore_migration_run_main(int argc, char** argv);
// The mixed-boundary pore driver (cli/boundary_pore_run.cxx, BC step 8).
int boundary_pore_run_main(int argc, char** argv);
void fission_gas_run_help();
void pore_migration_run_help();
void boundary_pore_run_help();

/**
 * \brief CLI entry point: parse the subcommand and arguments, then run.
 * \param argc Argument count, forwarded to alouette::Runtime::init.
 * \param argv Argument vector, forwarded to alouette::Runtime::init.
 * \return 0 on success; 2 on a usage or configuration error (an unknown
 *         argument, a value flag with no value, or a refused input); 1 on a
 *         failed run. Errors are reported on stderr rather than by throwing
 *         out of main.
 */
int main(int argc, char** argv) {
  const std::string command_name = argc > 1 ? argv[1] : "";
  const bool known_command = command_name == "phase_field_run" ||
      command_name == "fission_gas_run" || command_name == "pore_migration_run" ||
      command_name == "boundary_pore_run";
  if (argc == 1 || (argc == 2 && (command_name == "--help" || command_name == "-h"))) {
    usage(stdout);
    return 0;
  }
  if (argc == 3 && known_command &&
      (std::string(argv[2]) == "--help" || std::string(argv[2]) == "-h")) {
    if (command_name == "fission_gas_run") fission_gas_run_help();
    else if (command_name == "pore_migration_run") pore_migration_run_help();
    else if (command_name == "boundary_pore_run") boundary_pore_run_help();
    else usage(stdout);
    return 0;
  }
  if ((argc == 2 && command_name == "--version") ||
      (argc == 3 && known_command && std::string(argv[2]) == "--version")) {
    const auto info = nlohmann::json::parse(alouette::build_info_json());
    std::printf("alouette %s (revision %s; tracked dirty: %s)\n",
        info.at("project_version").get<std::string>().c_str(),
        info.at("source").at("revision").get<std::string>().c_str(),
        info.at("source").at("tracked_dirty").dump().c_str());
    return 0;
  }
  if (!known_command) {
    std::fprintf(stderr, "unknown or missing command '%s'\n", command_name.c_str());
    usage();
    return 2;
  }
  if (argc > 1 && std::string(argv[1]) == "fission_gas_run") {
    return fission_gas_run_main(argc, argv);
  }
  if (argc > 1 && std::string(argv[1]) == "pore_migration_run") {
    return pore_migration_run_main(argc, argv);
  }
  if (argc > 1 && std::string(argv[1]) == "boundary_pore_run") {
    return boundary_pore_run_main(argc, argv);
  }
  // Internal control-flow marker for --report-only: unwinding destroys the
  // solver (and its Kokkos views) before the finalize below.
  struct ReportOnlyExit {};

  int rc = 0;
  PhaseFieldRuntime runtime;
  try {
    runtime.start_mpi(argc, argv);
    std::string command;
    std::string model_json;
    std::string out_dir = "out";
    long steps = 100;
    double dt = 1e-3;
    long snap_every = 0;
    unsigned seed = 12345u;
    std::string restart_path;
    alouette::CheckpointRestartOptions restart_options;
    std::string checkpoint_path;
    long checkpoint_every = 0;
    std::string fft_name = "r2c";
    std::string execution_name = "host";
    std::string transport_name;
    bool share_cuda = false;
    bool snapshot_bulk_energy = false;
    bool report = false;
    bool report_only = false;

    for (int k = 1; k < argc; ++k) {
      const std::string arg = argv[k];
      auto next = [&](const char* name) -> std::string {
        // A10 (the 2026-11-09 audit): a value flag at the end of argv used
        // to be dropped silently. Throwing reaches the usage-error catch
        // below, which prints the usage text and exits 2.
        return alouette::cli::next_value(argc, argv, k, name);
      };
      if (k == 1 && arg == "phase_field_run") {
        command = arg;
      } else if (arg == "--model") {
        model_json = next("--model");
      } else if (arg == "--steps") {
        steps = alouette::cli::nonnegative_long(next("--steps"), "--steps");
      } else if (arg == "--dt") {
        dt = alouette::cli::positive_double(next("--dt"), "--dt");
      } else if (arg == "--out") {
        out_dir = next("--out");
      } else if (arg == "--snapshot-every") {
        snap_every = alouette::cli::nonnegative_long(next("--snapshot-every"), "--snapshot-every");
      } else if (arg == "--seed") {
        seed = alouette::cli::unsigned_seed(next("--seed"), "--seed");
      } else if (arg == "--restart") {
        restart_path = next("--restart");
      } else if (arg == "--restart-allow-timestep-change") {
        restart_options.allow_timestep_change = true;
      } else if (arg == "--restart-allow-unverified-integration") {
        restart_options.allow_unverified_integration = true;
      } else if (arg == "--checkpoint") {
        checkpoint_path = next("--checkpoint");
      } else if (arg == "--checkpoint-every") {
        checkpoint_every = alouette::cli::nonnegative_long(next("--checkpoint-every"), "--checkpoint-every");
      } else if (arg == "--fft") {
        fft_name = next("--fft");
      } else if (arg == "--execution") {
        execution_name = next("--execution");
      } else if (arg == "--cuda-transport") {
        transport_name = next("--cuda-transport");
      } else if (arg == "--cuda-share-device") {
        share_cuda = true;
      } else if (arg == "--snapshot-bulk-energy") {
        snapshot_bulk_energy = true;
      } else if (arg == "--report") {
        report = true;
      } else if (arg == "--report-only") {
        report_only = true;
      } else {
        // A10 (the 2026-11-09 audit): an unmatched argument used to be
        // skipped, so a typo silently changed the meaning of a run. The
        // fission_gas_run command already refuses unknown arguments; the two
        // front ends now share the contract.
        throw std::invalid_argument("unknown argument '" + arg + "'");
      }
    }

    if (command != "phase_field_run" || model_json.empty()) {
      usage();
      return command.empty() ? 0 : 2;
    }

    if (restart_path.empty() && (restart_options.allow_timestep_change ||
                                 restart_options.allow_unverified_integration)) {
      throw std::invalid_argument("restart permissions require --restart");
    }

    // Transform kind (docs/DESIGN_R2C.md D7/A5): explicit, default r2c. An
    // unknown value is a usage error, refused before any grid or model is
    // built rather than silently falling back to the default.
    alouette::FftKind fft_kind = alouette::FftKind::R2C;
    if (fft_name == "r2c") {
      fft_kind = alouette::FftKind::R2C;
    } else if (fft_name == "c2c") {
      fft_kind = alouette::FftKind::C2C;
    } else if (fft_name != "c2c") {
      std::fprintf(stderr, "unknown --fft value '%s' (expected c2c or r2c)\n",
                   fft_name.c_str());
      return 2;
    }
    auto execution = alouette::ExecutionKind::Host;
    if (execution_name == "cuda") {
      if (!alouette::cuda_execution_compiled())
        throw std::invalid_argument("--execution cuda requires ALOUETTE_WITH_GPU=ON");
      execution = alouette::ExecutionKind::Cuda;
    } else if (execution_name != "host") {
      throw std::invalid_argument("unknown --execution value '" + execution_name + "' (expected host or cuda)");
    }

    auto transport = alouette::CudaTransport::Staged;
    if (transport_name == "aware") transport = alouette::CudaTransport::Aware;
    else if (!transport_name.empty() && transport_name != "staged")
      throw std::invalid_argument("unknown --cuda-transport (expected staged or aware)");
    const bool device = execution == alouette::ExecutionKind::Cuda;
    if (!device && (share_cuda || !transport_name.empty()))
      throw std::invalid_argument("CUDA options require --execution cuda");
    runtime.start(argc, argv, execution, share_cuda);
    std::ifstream in(model_json);
    const auto open_error = alouette::core::collective_failure(
        static_cast<bool>(in), "cannot open model JSON " + model_json, alouette::Runtime::mpi_comm());
    if (!open_error.empty()) throw std::invalid_argument(open_error);
    nlohmann::json spec;
    alouette::core::collective_guard(alouette::Runtime::mpi_comm(), "read model JSON", [&] {
      in >> spec;
    });

    std::string name;
    std::unique_ptr<alouette::Model> model;
    try {
      alouette::core::collective_guard(alouette::Runtime::mpi_comm(),
                                       "phase_field_run physics validation", [&] {
        name = spec.value("name", "");
        model = make_model(name);
        if (!model) throw std::invalid_argument("unknown model name " + name);
        alouette::validate_physics_definition(*model, spec.dump());
      });
    } catch (const std::runtime_error& e) {
      // A usage/configuration refusal stays a usage error (exit 2), even after
      // the coordinated reduction rethrows it as a runtime_error.
      throw std::invalid_argument(e.what());
    }

    // Grid: from the JSON "grid" object, else defaults.
    int Nx = 64, Ny = 64, Nz = 1;
    double Lx = 2.0 * M_PI, Ly = 2.0 * M_PI, Lz = 1.0;
    std::optional<alouette::SpectralGrid> input_grid;
    alouette::core::collective_guard(alouette::Runtime::mpi_comm(), "phase_field_run grid", [&] {
    if (spec.contains("grid")) {
      const auto& g = spec["grid"];
      Nx = g.value("Nx", Nx);
      Ny = g.value("Ny", Ny);
      Nz = g.value("Nz", Nz);
      Lx = g.value("Lx", Lx);
      Ly = g.value("Ly", Ly);
      Lz = g.value("Lz", Lz);
    }
    input_grid.emplace(Nx, Ny, Nz, Lx, Ly, Lz);
    });
    const auto& grid = *input_grid;

    alouette::StabilizedSemiImplicit solver(grid, *model, dt, nullptr, fft_kind, execution, transport);
    const auto transfers_before_io = alouette::field_transfers();
    alouette::CheckpointInfo restart_info;
    nlohmann::json initialization;
    if (!restart_path.empty()) {
      // Continue an existing run: the checkpoint supplies the state, so the
      // initial condition must NOT be laid down on top of it.
      restart_info = solver.load_checkpoint(restart_path, restart_options);
      initialization = {{"initializer", "checkpoint"}, {"path", restart_path}};
    } else {
      alouette::core::collective_guard(solver.mpi_comm(), "phase_field_run initialization", [&] {
        initialization = name == "grain_growth" ? init_grain(solver) : init_from_spec(solver, spec, seed);
      });
    }

    // Source-derived preflight (docs/DESIGN_WORKLOAD_REPORT.md). Every rank
    // computes its own report; the local buffer totals are reduced so rank 0
    // can show the per-rank spread instead of presenting rank 0's slab as the
    // whole job. This is NOT a dry run: the solver has already allocated its
    // buffers, which is exactly what the report describes.
    alouette::SolverWorkload workload;
    unsigned long long local_report_bytes = 0;
    unsigned long long min_report_bytes = 0;
    unsigned long long max_report_bytes = 0;
    unsigned long long sum_report_bytes = 0;
    int report_ranks = 1;
    if (report || report_only) {
      workload = solver.workload_report();
      local_report_bytes =
          static_cast<unsigned long long>(workload.total_bytes());
      MPI_Comm report_comm = alouette::core::to_mpi_comm(solver.mpi_comm());
      MPI_Comm_size(report_comm, &report_ranks);
      MPI_Allreduce(&local_report_bytes, &min_report_bytes, 1,
                    MPI_UNSIGNED_LONG_LONG, MPI_MIN, report_comm);
      MPI_Allreduce(&local_report_bytes, &max_report_bytes, 1,
                    MPI_UNSIGNED_LONG_LONG, MPI_MAX, report_comm);
      MPI_Allreduce(&local_report_bytes, &sum_report_bytes, 1,
                    MPI_UNSIGNED_LONG_LONG, MPI_SUM, report_comm);
    }

    // Rank 0 reports. Everything below is a diagnostic over GLOBAL reductions,
    // so without this guard every rank prints the SAME numbers and the output
    // is duplicated np times -- unusable for anything that parses it, and
    // misleading about what is per-rank and what is not. The collective calls
    // (series.write, save_checkpoint, lyapunov) stay OUTSIDE the guard.
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
      std::printf(
          "alouette phase_field_run: model=%s grid=%dx%d dt=%g steps=%ld\n",
          name.c_str(), Nx, Ny, dt, steps);
      std::printf("  execution       = %s (Nz=%d)\n", execution_name.c_str(), Nz);
      std::printf("  compiled physics = %s\n",
                  alouette::physics_fingerprint(model->physics_definition()).c_str());
      if (!restart_path.empty()) {
        std::printf("  restarted from  = %s (t=%g)\n", restart_path.c_str(),
                    solver.time());
        if (restart_info.timestep_changed) {
          std::printf("  restart override: stored dt=%.17g substeps=%d; "
                      "using dt=%.17g substeps=%d\n", restart_info.integration.dt,
                      restart_info.integration.substeps, solver.dt(), solver.substeps());
        }
        if (restart_info.integration_unverified) {
          std::printf("  WARNING: restart integration settings are unverified "
                      "(explicit legacy override)\n");
        }
      }
      if (report || report_only) {
        std::printf("%s", alouette::format_workload_report(workload).c_str());
        std::printf("  across %d rank(s): local solver buffers min=%llu "
                    "max=%llu sum=%llu bytes\n", report_ranks,
                    min_report_bytes, max_report_bytes, sum_report_bytes);
      }
    }

    if (report_only) {
      // A preflight is not a run: no output directory, no manifest, no step.
      // The solver construction above is the allocation the report describes,
      // so this is deliberately not advertised as allocation-free. Throw to
      // leave the scope: the solver's Kokkos views must be destroyed BEFORE
      // Runtime::finalize(), which the catch below guarantees.
      throw ReportOnlyExit{};
    }

    // ONE series with every field in one frame: that is the whole point of the
    // post-processing API (several labelled arrays per file, one .pvd). An
    // earlier revision created one series per field, which multiplied the file
    // count by n_fields for no benefit.
    alouette::OutputSeries series(out_dir, name,
                                  alouette::output_grid(solver.grid()),
                                  alouette::Runtime::mpi_comm());
    nlohmann::json run_context = {{"command", "phase_field_run"},
        {"status", "configured"}, {"requested_steps", steps}, {"completed_steps", 0},
        {"initialization", initialization}, {"output_directory", out_dir},
        {"snapshot_every", snap_every}, {"snapshot_bulk_energy", snapshot_bulk_energy},
        {"checkpoint_path", checkpoint_path},
        {"checkpoint_every", checkpoint_every}};
    const std::string manifest_path = out_dir + "/run_manifest.json";
    solver.write_run_manifest(manifest_path, run_context.dump());
    const bool writes_frames = snap_every > 0 && steps >= snap_every;
    alouette::core::collective_guard(solver.mpi_comm(), "phase_field_run snapshot fields", [&] {
      if (!device || writes_frames) {
        for (int a = 0; a < solver.n_fields(); ++a) series.add("u" + std::to_string(a), solver.field(a));
      }
    });

    // Derived fields go into the SAME frames. A grand-potential run evolves the
    // COMPOSITION and recovers the chemical potential from it, so `mu` is not a
    // solver field -- without this it is invisible in ParaView, which is the
    // one quantity such a run most needs to look at. The series owns the
    // buffers and refreshes them per frame, so a frame cannot carry a stale mu.
    alouette::ConstFields derived_views;
    for (int a = 0; a < solver.n_fields(); ++a) {
      derived_views.push_back(std::cref(solver.field(a)));
    }
    alouette::core::collective_guard(solver.mpi_comm(), "phase_field_run snapshot bulk", [&] {
      if (snapshot_bulk_energy && writes_frames) {
        series.add_derived("bulk_energy", derived_views, [&model](const auto& fields, auto& out) {
          model->bulk_density(fields, out);
          return true;
        });
      }
    });
    // Derived fields (grand-potential mu) use the staged Host inputs, so they
    // work identically for Host and CUDA frames when frames are scheduled.
    if (!device || writes_frames)
    for (const char* derived : {"mu", "c"}) {
      const auto [nx, ny, nz] = solver.field(0).shape3();
      // Probe on Host storage: a device field cannot enter the Host model probe.
      std::vector<alouette::Field<double>> host_state;
      alouette::ConstFields host_views;
      host_state.reserve(static_cast<std::size_t>(solver.n_fields()));
      host_views.reserve(static_cast<std::size_t>(solver.n_fields()));
      for (int a = 0; a < solver.n_fields(); ++a) {
        host_state.emplace_back("probe_state", nx, ny, nz);
        host_views.push_back(std::cref(host_state.back()));
      }
      alouette::Field<double> probe(derived, nx, ny, nz);
      // Do not register an array the model does not provide.
      if (model->derived_field(derived, host_views, probe)) {
        series.add_derived(derived, *model, derived_views);
        if (rank == 0) {
          std::printf("  frame array     = %s (derived, recomputed per frame)\n", derived);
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
      if (rank == 0) {
        std::printf("  checkpoint      = %s\n", checkpoint_path.c_str());
      }
    }
    if (rank == 0) {
      std::printf("  output          = %s\n", series.collector_path().c_str());
    }

    const double F = solver.lyapunov();  // collective: every rank must call it
    if (rank == 0) {
      std::printf("  final time      = %g\n", solver.time());
      std::printf("  Lyapunov F      = %.12g\n", F);
    }
    for (int a = 0; a < solver.n_fields(); ++a) {
      double mean = 0.0;
      if (device) {
        mean = solver.state_diagnostics(a).mass / (grid.Lx * grid.Ly * grid.Lz);
      } else {
        const auto& f = solver.field(a);
        double local_sum = 0.0;
        for (std::size_t i = 0; i < f.size(); ++i) local_sum += f.data()[i];
        double total = 0.0;
        MPI_Allreduce(&local_sum, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        mean = total / (static_cast<double>(Nx) * Ny * Nz);
      }
      if (rank == 0) {
        std::printf("  field %d mean    = %.12g%s\n", a, mean,
                    model->conserves_mass(a) ? " (conserved)" : "");
      }
    }

    // Derived physical fields. Model::derived_field defaults to "not
    // provided", and which name is provided depends on the model: a
    // grand-potential model carries `mu` (it evolves the composition, so mu is
    // the derived one), while a plain Cahn-Hilliard model carries `c`.
    //
    // This used to hardcode "c" and therefore printed NOTHING for the
    // grand-potential models -- the one quantity a grand-potential run most
    // needs to see, silently absent. Both names are now offered, and the
    // conserved one is labelled as such so a reader can tell them apart.
    if (!device) {
      alouette::ConstFields us;
      for (int a = 0; a < model->n_fields(); ++a) {
        us.push_back(std::cref(solver.field(a)));
      }
      const alouette::Field<double>& f0 = solver.field(0);
      for (const char* derived : {"mu", "c"}) {
        alouette::Field<double> d(derived, f0.extent(0), f0.extent(1),
                                  f0.extent(2));
        if (!model->derived_field(derived, us, d)) {
          continue;
        }
        double local_d = 0.0;
        const int nx = d.extent(0);
        const int ny = d.extent(1);
        const int nz = d.extent(2);
        for (int k = 0; k < nz; ++k) {
          for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
              local_d += d.host(i, j, k);
            }
          }
        }
        double total_d = 0.0;
        MPI_Allreduce(&local_d, &total_d, 1, MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD);
        if (rank == 0) {
          std::printf("  derived %-7s mean = %.12g\n", derived,
                       total_d / (static_cast<double>(Nx) * Ny * Nz));
        }
      }
    }
    run_context["status"] = "completed";
    run_context["completed_steps"] = completed_steps;
    if (device) {
      const auto transfers = alouette::field_transfers();
      const std::array<unsigned long long, 3> local_io = {series.staging_bytes(),
          transfers.host_to_device_bytes - transfers_before_io.host_to_device_bytes,
          transfers.device_to_host_bytes - transfers_before_io.device_to_host_bytes};
      auto global_io = local_io;
      MPI_Allreduce(local_io.data(), global_io.data(), static_cast<int>(local_io.size()),
                    MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
      run_context["field_io"] = {
          {"snapshot_staging_bytes", global_io[0]},
          {"host_to_device_bytes", global_io[1]},
          {"device_to_host_bytes", global_io[2]}};
    }
    solver.write_run_manifest(manifest_path, run_context.dump());
  } catch (const ReportOnlyExit&) {
    // --report-only: the solver and model have been destroyed by unwinding.
    // The finalize below is now safe.
    rc = 0;
  } catch (const std::invalid_argument& e) {
    // A10 (the 2026-11-09 audit): a usage or configuration error is exit 2
    // with the usage text, matching fission_gas_run's contract, rather than
    // the generic failed-run exit 1.
    std::fprintf(stderr, "alouette: %s\n", e.what());
    usage();
    rc = 2;
  } catch (const std::exception& e) {
    // Every failure path in alouette_core reports through exceptions (AGENTS.md
    // rule 7). Without this the CLI aborted with a std::terminate + MPI
    // backtrace, which hides the actual message.
    std::fprintf(stderr, "alouette: %s\n", e.what());
    rc = 1;
  }

  return rc;
}
