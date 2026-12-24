// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file main.cxx
 * \brief alouette CLI (M1).
 * \author Tommaso Barani
 */

#include "Arguments.h"
#include "CliCommon.h"
#include "PeriodicRunner.h"
#include "sim_run.h"
#include "alouette/core/Field.h"
#include "alouette/core/BuildInfo.h"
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
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::unique_ptr<alouette::Model> makeModel(const std::string& name) {
  // Generated: see tools/codegen_registry.py. The hand-written version this
  // replaced had drifted out of sync with free_energies/, so five of nine
  // declarations could not be selected from the command line at all.
  return alouette::generated::makeModel(name);
}

void topLevelUsage(FILE* stream = stderr) {
  std::fprintf(
      stream,
      "usage: alouette <command> [options]\n"
      "\n"
      "commands:\n"
      "  run                 unified multiphysics JSON simulation driver\n"
      "  phase_field_run     periodic phase-field simulation\n"
      "  fission_gas_run     multi-phase fission-gas simulation\n"
      "\n"
      "global options:\n"
      "  --list-physics      list available built-in and registered physics\n"
      "  --describe <name>   print canonical JSON metadata for a physics model\n"
      "  --help, -h          show this message or subcommand help\n"
      "  --version           show build version and source revision\n"
      "\n"
      "run 'alouette <command> --help' for command-specific options.\n");
}

void phaseFieldUsage(FILE* stream = stderr) {
  std::fprintf(stream,
               "usage: alouette phase_field_run --model <json> --steps N "
               "--dt dt --out out/\n"
               "  optional: --snapshot-every N  --seed K\n"
               "            --restart <ckpt>          (continue from a checkpoint)\n"
               "            --restart-allow-timestep-change\n"
               "            --restart-allow-unverified-integration\n"
               "            --checkpoint <ckpt>       (write a checkpoint)\n"
               "            --checkpoint-every N      (write every N steps)\n"
               "            --format ascii|binary|hdf5  (snapshot format, default ascii)\n"
               "            --fft c2c|r2c             (transform kind, default "
               "r2c)\n"
               "            --execution host|device|cuda (default host; GPU %s)\n"
               "            --device-transport staged|aware (GPU MPI buffers, default staged; alias --cuda-transport)\n"
               "            --device-share-device       (allow shared GPUs for correctness tests; alias --cuda-share-device)\n"
               "            --snapshot-bulk-energy    (include bulk_energy in frames)\n"
               "            --report                  (print the solver "
               "workload/memory report)\n"
               "            --report-only             (print it and exit "
               "before output)\n",
               alouette::cudaExecutionCompiled() ? "compiled" : "not compiled");
}

void phaseFieldUsageStderr() { phaseFieldUsage(stderr); }

void phaseFieldRunHelp() { phaseFieldUsage(stdout); }

void printVersion() {
  const auto info = nlohmann::json::parse(alouette::buildInfoJson());
  std::printf("alouette %s (revision %s; tracked dirty: %s)\n",
              info.at("project_version").get<std::string>().c_str(),
              info.at("source").at("revision").get<std::string>().c_str(),
              info.at("source").at("tracked_dirty").dump().c_str());
}

// Deterministic, decomposition-independent pseudo-random value at the GLOBAL
// index (i, j).
//
// This has to be a function of the global index, not a sequential RNG walk
// over the local slab: with a pencil decomposition each rank owns a different
// slab, so a sequential generator would hand every rank a different sequence
// and the run would change with np.
double noiseAt(int i, int j, int k, unsigned seed) {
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
/// Seed the fields from the declaration's `initialCondition` block.
///
/// Why this exists. The generic noise above fills EVERY field, so a
/// grand-potential run started at c ~ 0 when the physical composition is ~0.75:
/// it ran, converged, and looked plausible while simulating nothing. The
/// initial condition is physics, so it belongs with the physics.
///
/// Schema, per field name:
///   "initialCondition": {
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
nlohmann::json initFromSpec(alouette::StabilizedSemiImplicit& s,
                    const nlohmann::json& spec, unsigned seed) {
  const nlohmann::json ic = spec.value("initialCondition",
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
  if (static_cast<int>(names.size()) != s.nFields()) {
    throw std::invalid_argument(
        "initialCondition: the declaration lists " +
        std::to_string(names.size()) + " field names but the model has " +
        std::to_string(s.nFields()) + " fields");
  }

  const int x0 = s.localX0();
  const int y0 = s.localY0();
  const auto [nx, ny, nz] = s.field(0).shape3();
  nlohmann::json resolved = {{"initializer", "global_index_noise_or_uniform_v1"},
                            {"seed", seed}, {"fields", nlohmann::json::object()}};
  std::unique_ptr<alouette::Field<double>> staging;
  if (s.execution() == alouette::ExecutionKind::Cuda) {
    staging = std::make_unique<alouette::Field<double>>("initialCondition", nx, ny, nz);
  }
  for (int a = 0; a < s.nFields(); ++a) {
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
          "initialCondition for '" + names[static_cast<std::size_t>(a)] +
          "': unknown kind '" + kind + "' (expected 'noise' or 'uniform')");
    }
    resolved["fields"][names[static_cast<std::size_t>(a)]] = kind == "uniform"
        ? nlohmann::json{{"kind", kind}, {"value", value}}
        : nlohmann::json{{"kind", kind}, {"mean", mean}, {"amplitude", amp}};
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          // noiseAt returns [-0.1, 0.1); preserve the historical 2D initializer.
          f.host(i, j, k) = (kind == "uniform") ? value :
              mean + amp * (noiseAt(x0+i, y0+j, s.localZ0()+k, seed) / 0.1);
        }
      }
    }
    if (staging) s.field(a).copyFrom(*staging);
  }
  return resolved;
}

// Circular-grain initial condition for the multi-phase Allen-Cahn model:
// phase 0 inside radius R0 (tanh profile), phase 1 outside. Same rule: local
// extents, global coordinates.
nlohmann::json initGrain(alouette::StabilizedSemiImplicit& s) {
  const alouette::SpectralGrid& g = s.grid();
  const double cx = 0.5 * g.Lx;
  const double cy = 0.5 * g.Ly;
  const bool three_d = g.Nz > 1;
  const double cz = 0.5 * g.Lz;
  const double R0 = 0.25 * (three_d ? std::min({g.Lx, g.Ly, g.Lz}) : std::min(g.Lx, g.Ly));
  const double w = std::sqrt(2.0);
  const int x0 = s.localX0();
  const int y0 = s.localY0();
  const auto [nx, ny, nz] = s.field(0).shape3();
  std::unique_ptr<alouette::Field<double>> host0, host1;
  if (s.execution() == alouette::ExecutionKind::Cuda) {
    host0 = std::make_unique<alouette::Field<double>>("grain_inside", nx, ny, nz);
    host1 = std::make_unique<alouette::Field<double>>("grain_outside", nx, ny, nz);
  }
  auto& p0 = host0 ? *host0 : s.field(0);
  auto& p1 = host1 ? *host1 : s.field(1);
  for (int k = 0; k < nz; ++k) {
    const double z = three_d ? (s.localZ0() + k) * g.dz - cz : 0.0;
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
    s.field(0).copyFrom(*host0);
    s.field(1).copyFrom(*host1);
  }
  if (three_d) return {{"initializer", "spherical_grain_tanh_v1"},
                      {"center_xyz", {cx, cy, cz}}, {"radius", R0}, {"width", w}};
  return {{"initializer", "circular_grain_tanh_v1"},
          {"center_xy", {cx, cy}}, {"radius", R0}, {"width", w}};
}

int phaseFieldRunMain(int argc, char** argv) {
  return alouette::cli::runCliDriver(
      "phase_field_run", phaseFieldUsageStderr,
      [&](alouette::cli::CliRuntime& runtime) -> int {
    runtime.startMpi(argc, argv);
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
    std::string format_name = "ascii";
    alouette::cli::ExecutionOptions exec_opts;
    bool snapshot_bulk_energy = false;
    bool report = false;
    bool report_only = false;

    for (int k = 1; k < argc; ++k) {
      const std::string arg = argv[k];
      auto next = [&](const char* name) -> std::string {
        return alouette::cli::nextValue(argc, argv, k, name);
      };
      if (k == 1 && arg == "phase_field_run") {
        command = arg;
      } else if (arg == "--model") {
        model_json = next("--model");
      } else if (arg == "--steps") {
        steps = alouette::cli::nonnegativeLong(next("--steps"), "--steps");
      } else if (arg == "--dt") {
        dt = alouette::cli::positiveDouble(next("--dt"), "--dt");
      } else if (arg == "--out") {
        out_dir = next("--out");
      } else if (arg == "--snapshot-every") {
        snap_every = alouette::cli::nonnegativeLong(next("--snapshot-every"), "--snapshot-every");
      } else if (arg == "--seed") {
        seed = alouette::cli::unsignedSeed(next("--seed"), "--seed");
      } else if (arg == "--restart") {
        restart_path = next("--restart");
      } else if (arg == "--restart-allow-timestep-change") {
        restart_options.allow_timestep_change = true;
      } else if (arg == "--restart-allow-unverified-integration") {
        restart_options.allow_unverified_integration = true;
      } else if (arg == "--checkpoint") {
        checkpoint_path = next("--checkpoint");
      } else if (arg == "--checkpoint-every") {
        checkpoint_every = alouette::cli::nonnegativeLong(next("--checkpoint-every"), "--checkpoint-every");
      } else if (arg == "--format") {
        format_name = next("--format");
      } else if (arg == "--fft") {
        fft_name = next("--fft");
      } else if (alouette::cli::tryParseExecutionFlag(argc, argv, k, exec_opts)) {
        // handled by ExecutionOptions
      } else if (arg == "--snapshot-bulk-energy") {
        snapshot_bulk_energy = true;
      } else if (arg == "--report") {
        report = true;
      } else if (arg == "--report-only") {
        report_only = true;
      } else {
        throw std::invalid_argument("unknown argument '" + arg + "'");
      }
    }

    if (command != "phase_field_run" || model_json.empty()) {
      throw std::invalid_argument("missing required --model <json>");
    }

    if (restart_path.empty() && (restart_options.allow_timestep_change ||
                                 restart_options.allow_unverified_integration)) {
      throw std::invalid_argument("restart permissions require --restart");
    }

    const alouette::OutputFormat output_format =
        alouette::parseOutputFormat(format_name, "--format");
    const alouette::FftKind fft_kind = alouette::cli::parseFftKind(fft_name);
    const auto execution = exec_opts.execution;
    const auto transport = exec_opts.cuda_transport;
    const bool device = execution == alouette::ExecutionKind::Cuda;
    runtime.start(argc, argv, exec_opts);
    const nlohmann::json spec =
        alouette::cli::collectiveReadJson(model_json, alouette::Runtime::mpiComm());

    std::string name;
    std::unique_ptr<alouette::Model> model;
    try {
      alouette::core::collectiveGuard(alouette::Runtime::mpiComm(),
                                       "phase_field_run physics validation", [&] {
        name = spec.value("name", "");
        model = makeModel(name);
        if (!model) throw std::invalid_argument("unknown model name " + name);
        alouette::validatePhysicsDefinition(*model, spec.dump());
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
    try {
      alouette::core::collectiveGuard(alouette::Runtime::mpiComm(), "phase_field_run grid", [&] {
      if (spec.contains("grid")) {
        const auto& g = spec["grid"];
        if (!g.is_object()) {
          throw std::invalid_argument("phase_field_run: 'grid' must be a JSON object");
        }
        for (const auto& [key, val] : g.items()) {
          (void)val;
          if (key != "Nx" && key != "Ny" && key != "Nz" &&
              key != "Lx" && key != "Ly" && key != "Lz") {
            throw std::invalid_argument("phase_field_run: unknown key '" + key + "' in grid");
          }
        }
        Nx = g.value("Nx", Nx);
        Ny = g.value("Ny", Ny);
        Nz = g.value("Nz", Nz);
        Lx = g.value("Lx", Lx);
        Ly = g.value("Ly", Ly);
        Lz = g.value("Lz", Lz);
      }
      input_grid.emplace(Nx, Ny, Nz, Lx, Ly, Lz);
      });
    } catch (const std::runtime_error& e) {
      throw std::invalid_argument(e.what());
    }
    const auto& grid = *input_grid;

    alouette::StabilizedSemiImplicit solver(grid, *model, dt, nullptr, fft_kind, execution, transport);
    const auto transfers_before_io = alouette::fieldTransfers();
    alouette::CheckpointInfo restart_info;
    nlohmann::json initialization;
    if (!restart_path.empty()) {
      // Continue an existing run: the checkpoint supplies the state, so the
      // initial condition must NOT be laid down on top of it.
      restart_info = solver.loadCheckpoint(restart_path, restart_options);
      initialization = {{"initializer", "checkpoint"}, {"path", restart_path}};
    } else {
      alouette::core::collectiveGuard(solver.mpiComm(), "phase_field_run initialization", [&] {
        initialization = name == "grain_growth" ? initGrain(solver) : initFromSpec(solver, spec, seed);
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
      workload = solver.workloadReport();
      local_report_bytes =
          static_cast<unsigned long long>(workload.totalBytes());
      MPI_Comm report_comm = alouette::core::toMpiComm(solver.mpiComm());
      MPI_Comm_size(report_comm, &report_ranks);
      MPI_Allreduce(&local_report_bytes, &min_report_bytes, 1,
                    MPI_UNSIGNED_LONG_LONG, MPI_MIN, report_comm);
      MPI_Allreduce(&local_report_bytes, &max_report_bytes, 1,
                    MPI_UNSIGNED_LONG_LONG, MPI_MAX, report_comm);
      MPI_Allreduce(&local_report_bytes, &sum_report_bytes, 1,
                    MPI_UNSIGNED_LONG_LONG, MPI_SUM, report_comm);
    }

    const MPI_Comm solver_comm = alouette::core::toMpiComm(solver.mpiComm());
    int rank = 0;
    MPI_Comm_rank(solver_comm, &rank);
    if (rank == 0) {
      std::printf(
          "alouette phase_field_run: model=%s grid=%dx%d dt=%g steps=%ld\n",
          name.c_str(), Nx, Ny, dt, steps);
      std::printf("  execution       = %s (Nz=%d)\n", device ? "cuda" : "host", Nz);
      std::printf("  compiled physics = %s\n",
                  alouette::physicsFingerprint(model->physicsDefinition()).c_str());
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
        std::printf("%s", alouette::formatWorkloadReport(workload).c_str());
        std::printf("  across %d rank(s): local solver buffers min=%llu "
                    "max=%llu sum=%llu bytes\n", report_ranks,
                    min_report_bytes, max_report_bytes, sum_report_bytes);
      }
    }

    if (report_only) {
      return 0;
    }

    alouette::OutputSeries series(out_dir, name,
                                  alouette::outputGrid(solver.grid()),
                                  alouette::Runtime::mpiComm(), output_format);
    nlohmann::json run_context = {{"command", "phase_field_run"},
        {"status", "configured"}, {"requested_steps", steps}, {"completed_steps", 0},
        {"initialization", initialization}, {"output_directory", out_dir},
        {"output_format", alouette::outputFormatName(output_format)},
        {"snapshot_every", snap_every}, {"snapshot_bulk_energy", snapshot_bulk_energy},
        {"checkpointPath", checkpoint_path},
        {"checkpoint_every", checkpoint_every}};
    const std::string manifest_path = out_dir + "/runManifest.json";
    solver.writeRunManifest(manifest_path, run_context.dump());
    const bool writes_frames = snap_every > 0 && steps >= snap_every;
    alouette::core::collectiveGuard(solver.mpiComm(), "phase_field_run snapshot fields", [&] {
      if (!device || writes_frames) {
        for (int a = 0; a < solver.nFields(); ++a) series.add("u" + std::to_string(a), solver.field(a));
      }
    });

    const alouette::ConstFields derived_views =
        alouette::cli::solverStateViews(solver);
    alouette::core::collectiveGuard(solver.mpiComm(), "phase_field_run snapshot bulk", [&] {
      if (snapshot_bulk_energy && writes_frames) {
        series.addDerived("bulk_energy", derived_views, [&model](const auto& fields, auto& out) {
          model->bulkDensity(fields, out);
          return true;
        });
      }
    });
    if (!device || writes_frames) {
      constexpr std::array<const char*, 2> kDerivedCandidates = {"mu", "c"};
      const auto registered = alouette::cli::registerDerivedFields(
          series, solver, *model, derived_views, kDerivedCandidates, false);
      if (rank == 0) {
        for (const auto& derived : registered) {
          std::printf("  frame array     = %s (derived, recomputed per frame)\n",
                      derived.c_str());
        }
      }
    }

    const long completed_steps = alouette::cli::runPeriodicLoop(
        solver, series,
        {steps, snap_every, checkpoint_path, checkpoint_every});
    if (!checkpoint_path.empty() && checkpoint_every <= 0 && rank == 0) {
      std::printf("  checkpoint      = %s\n", checkpoint_path.c_str());
    }
    if (rank == 0) {
      std::printf("  output          = %s\n", series.collectorPath().c_str());
    }

    const double F = solver.lyapunov();  // collective: every rank must call it
    if (rank == 0) {
      std::printf("  final time      = %g\n", solver.time());
      std::printf("  Lyapunov F      = %.12g\n", F);
    }
    const auto field_means =
        alouette::cli::computeFieldMeans(solver, solver.nFields());
    for (int a = 0; a < solver.nFields(); ++a) {
      if (rank == 0) {
        std::printf("  field %d mean    = %.12g%s\n", a,
                    field_means[static_cast<std::size_t>(a)],
                    model->conservesMass(a) ? " (conserved)" : "");
      }
    }

    {
      const auto [nx, ny, nz] = solver.field(0).shape3();
      std::vector<alouette::Field<double>> host_state;
      alouette::ConstFields us;
      bool host_copied = false;
      if (device) {
        // Probe with zeroed Host storage first so models without derived
        // fields (e.g. spinodal_ch, grain_growth) incur zero D2H transfers.
        host_state.reserve(static_cast<std::size_t>(model->nFields()));
        us.reserve(static_cast<std::size_t>(model->nFields()));
        for (int a = 0; a < model->nFields(); ++a) {
          host_state.emplace_back("derived_state", nx, ny, nz);
          us.push_back(std::cref(host_state.back()));
        }
      } else {
        us.reserve(static_cast<std::size_t>(model->nFields()));
        for (int a = 0; a < model->nFields(); ++a) {
          us.push_back(std::cref(solver.field(a)));
        }
      }
      for (const char* derived : {"mu", "c"}) {
        alouette::Field<double> d(derived, nx, ny, nz);
        if (!model->derivedField(derived, us, d)) {
          continue;
        }
        if (device && !host_copied) {
          for (int a = 0; a < model->nFields(); ++a) {
            host_state[static_cast<std::size_t>(a)].copyFrom(solver.field(a));
          }
          host_copied = true;
          model->derivedField(derived, us, d);
        }
        double local_d = 0.0;
        for (int k = 0; k < nz; ++k) {
          for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
              local_d += d.host(i, j, k);
            }
          }
        }
        double total_d = 0.0;
        MPI_Allreduce(&local_d, &total_d, 1, MPI_DOUBLE, MPI_SUM, solver_comm);
        if (rank == 0) {
          std::printf("  derived %-7s mean = %.12g\n", derived,
                       total_d / (static_cast<double>(Nx) * Ny * Nz));
        }
      }
    }
    run_context["status"] = "completed";
    run_context["completed_steps"] = completed_steps;
    alouette::cli::recordCudaFieldIo(run_context, solver, series,
                                        transfers_before_io);
    solver.writeRunManifest(manifest_path, run_context.dump());
    return 0;
  });
}

bool isCliRootRank() noexcept {
  for (const char* var :
       {"OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK", "SLURM_PROCID"}) {
    if (const char* v = std::getenv(var);
        v != nullptr && std::string_view(v) != "0") {
      return false;
    }
  }
  return true;
}

constexpr alouette::cli::Subcommand kSubcommands[] = {
    {"run", alouette::cli::simRunMain, alouette::cli::simRunHelp},
    {"phase_field_run", phaseFieldRunMain, phaseFieldRunHelp},
    {"fission_gas_run", alouette::cli::fissionGasRunMain,
     alouette::cli::fissionGasRunHelp},
};

}  // namespace

/**
 * \brief CLI entry point: parse the subcommand and arguments, then dispatch.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on success; 2 on a usage or configuration error; 1 on a failed run.
 */
int main(int argc, char** argv) {
  if (argc == 1 || (argc == 2 && alouette::cli::hasHelpFlag(argc, argv, 1))) {
    if (isCliRootRank()) {
      topLevelUsage(stdout);
    }
    return 0;
  }
  const std::string_view command_name = argc > 1 ? argv[1] : "";
  if (argc == 2 && command_name == "--version") {
    if (isCliRootRank()) {
      printVersion();
    }
    return 0;
  }
  if (command_name == "--list-physics") {
    if (alouette::cli::hasHelpFlag(argc, argv, 2)) {
      if (isCliRootRank()) {
        alouette::cli::listPhysicsHelp();
      }
      return 0;
    }
    return alouette::cli::listPhysicsMain(argc, argv);
  }
  if (command_name == "--describe") {
    if (alouette::cli::hasHelpFlag(argc, argv, 2)) {
      if (isCliRootRank()) {
        alouette::cli::describePhysicsHelp();
      }
      return 0;
    }
    return alouette::cli::describePhysicsMain(argc, argv);
  }
  const auto* sub = alouette::cli::findSubcommand(kSubcommands, command_name);
  if (sub == nullptr) {
    if (isCliRootRank()) {
      std::fprintf(stderr, "unknown or missing command '%s'\n",
                   std::string(command_name).c_str());
      topLevelUsage(stderr);
    }
    return 2;
  }
  if (alouette::cli::hasHelpFlag(argc, argv, 2)) {
    if (isCliRootRank()) {
      sub->print_help();
    }
    return 0;
  }
  if (argc == 3 && std::string_view(argv[2]) == "--version") {
    if (isCliRootRank()) {
      printVersion();
    }
    return 0;
  }
  return sub->run(argc, argv);
}
