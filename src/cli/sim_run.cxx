// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file sim_run.cxx
 * \brief Unified multiphysics CLI driver (`alouette run`).
 * \author Tommaso Barani
 */

#include "cli/sim_run.h"

#include "core/MpiComm.h"
#include "cli/CliCommon.h"
#include "cli/PeriodicRunner.h"
#include "cli/SimRunConfig.h"
#include "cli/SimRunProblems.h"
#include "alouette/core/BuildInfo.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Runtime.h"
#include "alouette/problems/Coupling.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/time/AdamsBashforthMoulton.h"

#include <nlohmann/json.hpp>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette::cli {
namespace {

constexpr int kJsonIndent = 2;

void printSimRunUsage(FILE* stream) {
  std::fprintf(
      stream,
      "usage: alouette run <config.json> [options]\n"
      "   or: alouette run --config <config.json> [options]\n"
      "\n"
      "options:\n"
      "  --config <json>                configuration JSON path\n"
      "  --set <key.path=value>         repeatable dotted JSON override\n"
      "  --steps <N>                    override coupling.steps\n"
      "  --dt <val>                     override coupling.dt\n"
      "  --out <dir>                    override outputs.dir\n"
      "  --restart <file.h5>            restart from HDF5 checkpoint (P5 identity-checked\n"
      "                                 path for model.equationSystem runs)\n"
      "  --jit                          opt in to inline jit_spec compilation\n"
      "  --dry-run                      validate config, print the resolved\n"
      "                                 discovery manifest, exit without stepping or output\n"
      "  --execution host|device|cuda   execution backend (default host; GPU %s)\n"
      "  --device-transport staged|aware (alias --cuda-transport)\n"
      "  --device-share-device          (alias --cuda-share-device)\n"
      "  --help, -h                     show this message\n",
      alouette::deviceExecutionCompiled() ? "compiled" : "not compiled");
}

void printSimRunUsageStderr() { printSimRunUsage(stderr); }

void flattenMetricsInto(const std::string& prefix,
                        const alouette::Parameters& src,
                        alouette::Parameters& dst) {
  for (const auto& [key, val] : src.entries()) {
    const std::string flat_key = prefix.empty() ? key : (prefix + "_" + key);
    if (const auto* nested = val.tryParameters(); nested != nullptr) {
      flattenMetricsInto(flat_key, *nested, dst);
    } else {
      dst.set(flat_key, val);
    }
  }
}

void writeManifestAtomic(const std::string& path,
                         const nlohmann::json& manifest, void* comm) {
  const MPI_Comm mpi_comm = alouette::core::toMpiComm(comm);
  int rank = 0;
  MPI_Comm_rank(mpi_comm, &rank);

  bool ok = true;
  std::string err_msg;
  if (rank == 0) {
    try {
      const std::filesystem::path target(path);
      if (target.has_parent_path()) {
        std::filesystem::create_directories(target.parent_path());
      }
      const std::filesystem::path tmp_path(path + ".tmp");
      {
        std::ofstream out(tmp_path, std::ios::out | std::ios::trunc);
        if (!out.is_open()) {
          throw std::runtime_error("cannot open '" + tmp_path.string() +
                                   "' for writing");
        }
        out << manifest.dump(kJsonIndent) << "\n";
        out.flush();
        if (out.fail()) {
          throw std::runtime_error("failed writing '" + tmp_path.string() +
                                   "'");
        }
      }
      std::filesystem::rename(tmp_path, target);
    } catch (const std::exception& e) {
      ok = false;
      err_msg = std::string("runManifest: ") + e.what();
    }
  }

  const std::string failure =
      alouette::core::collectiveFailure(ok, err_msg, comm);
  if (!failure.empty()) {
    throw std::runtime_error(failure);
  }
}

void printIndentedJson(const nlohmann::json& value, int indent) {
  const std::string text = value.dump(kJsonIndent);
  std::size_t line_start = 0;
  while (line_start < text.size()) {
    const std::size_t line_end = text.find('\n', line_start);
    const std::string line =
        text.substr(line_start, line_end == std::string::npos
                                    ? std::string::npos
                                    : line_end - line_start);
    std::printf("%*s%s\n", indent, "", line.c_str());
    if (line_end == std::string::npos) {
      break;
    }
    line_start = line_end + 1;
  }
}

// P5 state checkpoint writer for one assembled SpectralEvolutionProblem.
class EquationStateCheckpointPostProcessing final
    : public alouette::PostProcessing {
 public:
  EquationStateCheckpointPostProcessing(
      alouette::SpectralEvolutionProblem& problem, std::string path, int every)
      : problem_(problem), path_(std::move(path)), every_(every) {
    if (path_.empty()) {
      throw std::invalid_argument(
          "EquationStateCheckpointPostProcessing: path must not be empty");
    }
    if (every_ < 1) {
      throw std::invalid_argument(
          "EquationStateCheckpointPostProcessing: every must be >= 1");
    }
  }

  std::string name() const override {
    return "EquationStateCheckpointPostProcessing:" + path_;
  }

  void execute(const alouette::FieldState& state, double /*t*/, double /*dt*/,
               const alouette::Parameters& /*metrics*/) override {
    const int step = step_count_++;
    if (step % every_ != 0) {
      return;
    }
    problem_.saveStateCheckpoint(path_, state);
  }

 private:
  alouette::SpectralEvolutionProblem& problem_;
  std::string path_;
  int every_;
  int step_count_{0};
};

void printDryRunReport(
    const detail::SimRunConfig& cfg, const detail::SimRunCliOptions& opts,
    const alouette::FieldState& state,
    const std::vector<std::string>& field_order,
    const detail::BuiltProblems& built,
    const alouette::SpectralEvolutionProblem* assembled_state_problem,
    bool dry_run_built_plans) {
  std::printf("alouette run --dry-run: configuration valid\n");
  std::printf("  name      = %s\n", cfg.run_name.c_str());
  std::printf("  domain    = %s\n", cfg.domain_kind.c_str());
  std::printf("  execution = %s\n",
              opts.exec_opts.execution == alouette::ExecutionKind::Device
                  ? "device"
                  : "host");
  std::printf("  coupling  = %s (dt=%g", cfg.coupling_scheme.c_str(), cfg.dt);
  if (cfg.adaptive) {
    std::printf(", adaptive=true, tEnd=%g, rtol=%g, atol=%g", cfg.t_end,
                cfg.adaptive_opts.rtol, cfg.adaptive_opts.atol);
  } else {
    std::printf(", steps=%ld", cfg.steps);
  }
  if (cfg.coupling_scheme == "picard") {
    std::printf(", maxIters=%d, rtol=%g", cfg.picard_max_iters,
                cfg.picard_rtol);
  }
  std::printf(")\n");
  std::printf("  fields    = %zu\n", field_order.size());
  for (const auto& fn : field_order) {
    std::printf("    - %s (history=%s)\n", fn.c_str(),
                state.hasHistory(fn) ? "true" : "false");
  }
  std::printf("  problems  = %zu\n", built.problem_summaries.size());
  for (const auto& ps : built.problem_summaries) {
    std::printf("    - %s\n", ps.c_str());
  }
  std::printf("  parameters = %zu\n", cfg.run_params.size());
  std::printf("  outputs   = dir=%s (vti=%s, checkpoint=%s, csv=%s)\n",
              cfg.out_dir.c_str(), cfg.output_plan.has_vti ? "yes" : "no",
              cfg.output_plan.has_checkpoint ? "yes" : "no",
              cfg.output_plan.has_csv ? "yes" : "no");
  if (cfg.output_plan.has_vti) {
    std::printf("  vti       = every=%d, initial=%s\n",
                cfg.output_plan.vti_every,
                cfg.output_plan.vti_initial ? "true" : "false");
  }
  if (opts.cli_restart.has_value()) {
    std::printf("  restart   = %s (not loaded under --dry-run%s)\n",
                opts.cli_restart->c_str(),
                assembled_state_problem != nullptr
                    ? "; P5 equationProblemIdentity path validated"
                    : "");
  }
  if (built.has_deferred_jit) {
    std::printf("  jit       = enabled (deferred under --dry-run)\n");
  }
  if (cfg.output_plan.has_checkpoint) {
    std::printf(
        "  checkpoint mode = %s\n",
        assembled_state_problem != nullptr
            ? "equationProblemIdentity (P5 per-problem state checkpoint)"
            : "fieldState (whole-state HDF5)");
  }
  std::printf("  discovery manifest (problems):\n");
  nlohmann::json discovery = built.problem_manifest;
  for (auto& entry : discovery) {
    entry.erase("physicsDefinition");
    if (entry.contains("equationSystem")) {
      if (entry.at("equationSystem").contains("boundaryFvPlan")) {
        entry["capabilities"] =
            entry.at("equationSystem").at("boundaryFvPlan").at("execution");
      } else {
        entry["capabilities"] =
            entry.at("equationSystem").at("plan").at("execution");
      }
      entry["equationSystem"].erase("normalized");
      entry["equationSystem"].erase("plan");
    }
  }
  printIndentedJson(discovery, 4);
  if (dry_run_built_plans) {
    std::printf(
        "  note: --dry-run built domain grids, FieldState storage "
        "and solver/FFT plans for assembled equation-system "
        "problems (to validate solver options); no steps were "
        "executed and no output files were created\n");
  } else {
    std::printf(
        "  note: --dry-run built the domain grids and FieldState "
        "storage listed above; no solver or FFT plans were "
        "constructed, no steps were executed and no output files "
        "were created\n");
  }
}

nlohmann::json buildRunManifest(
    const nlohmann::json& spec, const detail::SimRunConfig& cfg,
    const detail::SimRunCliOptions& opts,
    const std::vector<std::string>& field_order,
    const detail::BuiltProblems& built, long completed_steps, double t,
    const alouette::SolveReport& last_report,
    const std::string& resolved_ckpt_path, const std::string& resolved_csv_path,
    const nlohmann::json& restart_manifest,
    const alouette::SpectralEvolutionProblem* assembled_state_problem,
    const alouette::AdaptiveRunReport* adaptive_report) {
  nlohmann::json coupling_json = {
      {"scheme", cfg.coupling_scheme},
      {"dt", cfg.dt},
      {"requested_steps", cfg.steps},
      {"completed_steps", completed_steps},
      {"maxIters", cfg.picard_max_iters},
      {"rtol", cfg.picard_rtol},
      {"lastReport",
       {{"converged", last_report.converged},
        {"iterations", last_report.iterations},
        {"residual", last_report.residual},
        {"tolerance", last_report.tolerance},
        {"failingProblem", last_report.failing_problem}}}};
  if (adaptive_report != nullptr) {
    coupling_json["adaptive"] = {
        {"enabled", true},
        {"t_start", adaptive_report->t_start},
        {"t_end", adaptive_report->t_end},
        {"accepted_steps", adaptive_report->accepted_steps},
        {"rejected_steps", adaptive_report->rejected_steps},
        {"dt_min_used", adaptive_report->dt_min_used},
        {"dt_max_used", adaptive_report->dt_max_used},
        {"final_dt", adaptive_report->dt_next},
        {"max_error_norm", adaptive_report->max_error_norm},
        {"rtol", cfg.adaptive_opts.rtol},
        {"atol", cfg.adaptive_opts.atol}};
  }
  return {
      {"schemaVersion", 1},
      {"command", "run"},
      {"name", cfg.run_name},
      {"status", "completed"},
      {"config_path", opts.config_path},
      {"execution",
       opts.exec_opts.execution == alouette::ExecutionKind::Device ? "device"
                                                                   : "host"},
      {"domain", spec.at("domain")},
      {"parameters", nlohmann::json::parse(cfg.run_params.toJsonString())},
      {"fields", field_order},
      {"problems", built.problem_manifest},
      {"coupling", std::move(coupling_json)},
      {"final_time", t},
      {"final_metrics",
       nlohmann::json::parse(last_report.metrics.toJsonString())},
      {"outputs",
       {{"dir", cfg.out_dir},
        {"label", cfg.out_label},
        {"vti", cfg.output_plan.has_vti},
        {"vtiInitial", cfg.output_plan.vti_initial},
        {"checkpoint",
         cfg.output_plan.has_checkpoint ? resolved_ckpt_path : ""},
        {"checkpointMode",
         (cfg.output_plan.has_checkpoint || opts.cli_restart.has_value())
             ? (assembled_state_problem != nullptr ? "equationProblemIdentity"
                                                   : "fieldState")
             : "none"},
        {"csv", cfg.output_plan.has_csv ? resolved_csv_path : ""}}},
      {"restart", restart_manifest},
      {"buildInfo", nlohmann::json::parse(alouette::buildInfoJson())}};
}

}  // namespace

void simRunHelp() { printSimRunUsage(stdout); }

int simRunMain(int argc, char** argv) {
  return runCliDriver(
      "run", printSimRunUsageStderr, [&](CliRuntime& runtime) -> int {
        runtime.startMpi(argc, argv);
        const detail::SimRunCliOptions opts =
            detail::parseSimRunCliArgs(argc, argv);

        runtime.start(argc, argv, opts.exec_opts);
        void* comm = alouette::Runtime::mpiComm();
        const MPI_Comm mpi_comm = alouette::core::toMpiComm(comm);
        int rank = 0;
        MPI_Comm_rank(mpi_comm, &rank);

        nlohmann::json spec = collectiveReadJson(opts.config_path, comm);
        detail::SimRunConfig cfg = detail::parseSimRunConfig(spec, opts, comm);

        auto state =
            detail::createFieldState(cfg, opts.exec_opts.execution, comm);
        std::vector<std::string> field_order;
        detail::populateFieldState(spec, cfg, *state, field_order, comm);

        detail::BuiltProblems built =
            detail::buildRunProblems(spec, cfg, opts, *state, comm);
        alouette::SpectralEvolutionProblem* assembled_state_problem =
            detail::validateEquationCheckpointCompatibility(
                built, opts, cfg.output_plan, comm);

        const std::string resolved_ckpt_path =
            cfg.output_plan.ckpt_path.empty() ? (cfg.out_dir + "/checkpoint.h5")
                                              : cfg.output_plan.ckpt_path;
        const std::string resolved_csv_path =
            cfg.output_plan.csv_path.empty() ? (cfg.out_dir + "/diagnostics.csv")
                                             : cfg.output_plan.csv_path;

        std::unique_ptr<alouette::VtiPostProcessing> vti_pp;
        std::unique_ptr<alouette::PostProcessing> ckpt_pp;
        std::unique_ptr<alouette::CsvDiagnosticsPostProcessing> csv_pp;
        if (cfg.output_plan.has_vti) {
          vti_pp = std::make_unique<alouette::VtiPostProcessing>(
              cfg.out_dir, cfg.out_label, cfg.output_plan.vti_fields,
              cfg.output_plan.vti_every, comm);
        }
        if (cfg.output_plan.has_checkpoint) {
          if (assembled_state_problem != nullptr) {
            ckpt_pp = std::make_unique<EquationStateCheckpointPostProcessing>(
                *assembled_state_problem, resolved_ckpt_path,
                cfg.output_plan.ckpt_every);
          } else {
            ckpt_pp = std::make_unique<alouette::CheckpointPostProcessing>(
                resolved_ckpt_path, cfg.output_plan.ckpt_every, comm);
          }
        }
        if (cfg.output_plan.has_csv) {
          csv_pp = std::make_unique<alouette::CsvDiagnosticsPostProcessing>(
              resolved_csv_path, cfg.output_plan.csv_fields, comm,
              cfg.output_plan.csv_every);
        }

        if (opts.dry_run) {
          bool dry_run_built_plans = false;
          try {
            for (const auto& entry : built.spectral_problems) {
              if (entry.first->usesEquationSystem()) {
                entry.first->initialize(*state);
                dry_run_built_plans = true;
              }
            }
            for (alouette::Problem* prob : built.assembled_boundary_problems) {
              prob->initialize(*state);
              dry_run_built_plans = true;
            }
          } catch (const std::runtime_error& e) {
            throw std::invalid_argument(e.what());
          }
          if (rank == 0) {
            printDryRunReport(cfg, opts, *state, field_order, built,
                              assembled_state_problem, dry_run_built_plans);
          }
          return 0;
        }

        std::unique_ptr<alouette::StaggeredCoupling> staggered;
        std::unique_ptr<alouette::PicardCoupling> picard;
        alouette::CouplingBase* coupling = nullptr;
        if (cfg.coupling_scheme == "staggered") {
          staggered = std::make_unique<alouette::StaggeredCoupling>(comm);
          coupling = staggered.get();
        } else {
          picard = std::make_unique<alouette::PicardCoupling>(
              comm, cfg.picard_max_iters, cfg.picard_rtol);
          coupling = picard.get();
        }
        for (auto& prob : built.owned_problems) {
          coupling->addProblem(*prob);
        }

        double t = 0.0;
        nlohmann::json restart_manifest = nullptr;
        if (opts.cli_restart.has_value()) {
          if (assembled_state_problem != nullptr) {
            assembled_state_problem->loadStateCheckpoint(*opts.cli_restart,
                                                         *state);
            const alouette::Parameters& restored =
                assembled_state_problem->lastReport().metrics;
            t = restored.getDoubleOr("time", 0.0);
            const double restored_dt = restored.getDoubleOr("dt", cfg.dt);
            if (dynamic_cast<const alouette::AdamsBashforthMoulton*>(
                    &assembled_state_problem->solver()) != nullptr &&
                std::abs(cfg.dt - restored_dt) >
                    1e-12 * std::max(1.0, std::abs(restored_dt))) {
              throw std::invalid_argument(
                  "alouette run --restart: exact ABM state continuation "
                  "requires coupling.dt to match checkpoint dt");
            }
            restart_manifest = {{"path", *opts.cli_restart},
                                {"time", t},
                                {"dt", restored_dt},
                                {"mode", "equationProblemIdentity"},
                                {"inputs",
                                 "config.fields (P5: external inputs are "
                                 "restored by the caller)"}};
          } else {
            const auto info =
                alouette::loadFieldStateH5(*opts.cli_restart, *state, comm);
            t = info.time;
            restart_manifest = {{"path", *opts.cli_restart},
                                {"time", info.time},
                                {"dt", info.dt}};
          }
        }

        coupling->initialize(*state);
        if (cfg.output_plan.vti_initial && vti_pp) {
          vti_pp->writeInitialFrame(*state, t);
        }

        long completed_steps = 0;
        alouette::SolveReport last_report;
        alouette::AdaptiveRunReport adaptive_report;
        const bool ran_adaptive = cfg.adaptive;
        if (cfg.adaptive) {
          alouette::AdaptiveCoupling adaptive(cfg.adaptive_opts);
          adaptive_report = adaptive.advanceTo(
              *coupling, *state, t, cfg.t_end, cfg.dt,
              [&](const alouette::AdaptiveStepResult& res,
                  const alouette::SolveReport& step_report) {
                last_report = step_report;
                ++completed_steps;
                alouette::Parameters flat_metrics;
                flattenMetricsInto("", last_report.metrics, flat_metrics);
                if (vti_pp) {
                  vti_pp->execute(*state, res.t_new, res.dt_used, flat_metrics);
                }
                if (csv_pp) {
                  csv_pp->execute(*state, res.t_new, res.dt_used, flat_metrics);
                }
                if (ckpt_pp) {
                  ckpt_pp->execute(*state, res.t_new, res.dt_used, flat_metrics);
                }
                coupling->executePostProcessings(*state, res.t_new,
                                                 res.dt_used);
              });
        } else {
          for (long step = 0; step < cfg.steps; ++step) {
            if (staggered) {
              last_report = staggered->execute(*state, t, cfg.dt);
            } else {
              last_report = picard->execute(*state, t, cfg.dt);
            }
            if (!last_report.converged) {
              throw std::runtime_error(
                  "alouette run: " + cfg.coupling_scheme +
                  " coupling failed to converge at step " +
                  std::to_string(step) + " (iterations=" +
                  std::to_string(last_report.iterations) + ", residual=" +
                  std::to_string(last_report.residual) + ", tolerance=" +
                  std::to_string(last_report.tolerance) + ", failing_problem=" +
                  (last_report.failing_problem.empty()
                       ? cfg.coupling_scheme
                       : last_report.failing_problem) +
                  ")");
            }
            t += cfg.dt;
            ++completed_steps;

            alouette::Parameters flat_metrics;
            flattenMetricsInto("", last_report.metrics, flat_metrics);
            if (vti_pp) {
              vti_pp->execute(*state, t, cfg.dt, flat_metrics);
            }
            if (csv_pp) {
              csv_pp->execute(*state, t, cfg.dt, flat_metrics);
            }
            if (ckpt_pp) {
              ckpt_pp->execute(*state, t, cfg.dt, flat_metrics);
            }
            coupling->executePostProcessings(*state, t, cfg.dt);
          }
        }

        const std::string manifest_path = cfg.out_dir + "/runManifest.json";
        const nlohmann::json manifest = buildRunManifest(
            spec, cfg, opts, field_order, built, completed_steps, t,
            last_report, resolved_ckpt_path, resolved_csv_path,
            restart_manifest, assembled_state_problem,
            ran_adaptive ? &adaptive_report : nullptr);
        writeManifestAtomic(manifest_path, manifest, comm);

        if (rank == 0) {
          std::printf(
              "alouette run: name=%s status=completed steps=%ld t=%.17g "
              "manifest=%s\n",
              cfg.run_name.c_str(), completed_steps, t, manifest_path.c_str());
        }
        return 0;
      });
}

}  // namespace alouette::cli
