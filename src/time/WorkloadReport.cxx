// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file WorkloadReport.cxx
 * \brief Deterministic text and JSON rendering of the solver workload report.
 * \author Tommaso Barani
 */
#include "alouette/time/WorkloadReport.h"

#include <nlohmann/json.hpp>

#include <iomanip>
#include <locale>
#include <sstream>

namespace alouette {
namespace {

double mib(std::size_t bytes) {
  return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

}  // namespace

std::size_t SolverWorkload::total_bytes() const {
  return state_real_bytes + state_spectral_bytes + shared_spectral_bytes +
         derivative_bytes + flux_bytes + scheme_history_bytes;
}

std::size_t SolverWorkload::transforms_per_advance() const {
  return state_forward + band_limit_inverse + nonlinear_forward +
         state_inverse + derivative_inverse + flux_forward + source_forward;
}

std::size_t SolverWorkload::transforms_per_step() const {
  const std::size_t inner = static_cast<std::size_t>(substeps > 0 ? substeps : 1);
  const std::size_t correctors =
      static_cast<std::size_t>(corrector_steps > 0 ? corrector_steps : 0) + 1;
  return inner * correctors * transforms_per_advance();
}

std::string format_workload_report(const SolverWorkload& report) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::fixed << std::setprecision(3);
  out << "alouette solver workload report\n";
  out << "  scheme              = " << report.scheme << "\n";
  out << "  execution           = " << report.execution << "\n";
  out << "  fields              = " << report.n_fields
      << " (derivative dim " << report.derivative_dim << ", gradients "
      << (report.needs_gradients ? "yes" : "no") << ", flux fields "
      << report.flux_fields << ")\n";
  out << "  global cells        = " << report.global_cells << "\n";
  out << "  this rank           = " << report.local_real_cells
      << " real cells, " << report.local_spectral_modes
      << " stored spectral modes\n";
  out << "  transforms/advance  = " << report.transforms_per_advance()
      << " (state fwd " << report.state_forward << ", band inv "
      << report.band_limit_inverse << ", nonlinear fwd "
      << report.nonlinear_forward << ", state inv " << report.state_inverse
      << ", derivative inv " << report.derivative_inverse << ", flux fwd "
      << report.flux_forward << ", source fwd " << report.source_forward << ")\n";
  out << "  transforms/step     = " << report.transforms_per_step()
      << " (substeps " << report.substeps << ", corrector iterations "
      << report.corrector_steps << ")\n";
  out << "  solver buffers      = " << report.total_bytes() << " bytes ("
      << mib(report.total_bytes()) << " MiB)\n";
  out << "    state real        = " << report.state_real_bytes << " bytes ("
      << mib(report.state_real_bytes) << " MiB)\n";
  out << "    state spectral    = " << report.state_spectral_bytes << " bytes ("
      << mib(report.state_spectral_bytes) << " MiB)\n";
  out << "    shared spectral   = " << report.shared_spectral_bytes << " bytes ("
      << mib(report.shared_spectral_bytes) << " MiB)\n";
  out << "    derivatives       = " << report.derivative_bytes << " bytes ("
      << mib(report.derivative_bytes) << " MiB)\n";
  out << "    flux              = " << report.flux_bytes << " bytes ("
      << mib(report.flux_bytes) << " MiB)\n";
  out << "    scheme history    = " << report.scheme_history_bytes << " bytes ("
      << mib(report.scheme_history_bytes) << " MiB)\n";
  if (report.execution == "cuda") {
    out << "  CUDA FFT scratch    = " << report.cuda_fft_workspace_bytes << " bytes (separate)\n"
        << "  full state payload  = " << report.state_payload_bytes << " bytes per full-state transfer\n"
        << "  CUDA restart extra  = " << report.cuda_restart_host_staging_bytes
        << " Host + " << report.cuda_restart_candidate_bytes << " device bytes (separate peak payloads)\n";
  }
  out << "  excluded            = heFFTe plans/workspace, MPI buffers, "
         "allocator overhead,\n";
  out << "                        output/checkpoint staging, model-owned "
         "storage\n";
  return out.str();
}

std::string workload_report_json(const SolverWorkload& report) {
  nlohmann::json json;
  json["schema"] = "alouette-solver-workload";
  json["schema_version"] = 1;
  json["scheme"] = report.scheme;
  json["execution"] = report.execution;
  json["fields"] = report.n_fields;
  json["derivative_dim"] = report.derivative_dim;
  json["needs_gradients"] = report.needs_gradients;
  json["flux_fields"] = report.flux_fields;
  json["substeps"] = report.substeps;
  json["corrector_steps"] = report.corrector_steps;
  json["global_cells"] = report.global_cells;
  json["local_real_cells"] = report.local_real_cells;
  json["local_spectral_modes"] = report.local_spectral_modes;
  json["bytes"] = {{"state_real", report.state_real_bytes},
                   {"state_spectral", report.state_spectral_bytes},
                   {"shared_spectral", report.shared_spectral_bytes},
                   {"derivatives", report.derivative_bytes},
                   {"flux", report.flux_bytes},
                   {"scheme_history", report.scheme_history_bytes},
                   {"total", report.total_bytes()}};
  json["separate_payload_bytes"] = {
      {"state", report.state_payload_bytes},
      {"cuda_fft_workspace", report.cuda_fft_workspace_bytes},
      {"cuda_restart_host_staging", report.cuda_restart_host_staging_bytes},
      {"cuda_restart_candidate", report.cuda_restart_candidate_bytes}};
  json["transforms_per_advance"] = {
      {"state_forward", report.state_forward},
      {"band_limit_inverse", report.band_limit_inverse},
      {"nonlinear_forward", report.nonlinear_forward},
      {"state_inverse", report.state_inverse},
      {"derivative_inverse", report.derivative_inverse},
      {"flux_forward", report.flux_forward},
      {"source_forward", report.source_forward},
      {"total", report.transforms_per_advance()}};
  json["transforms_per_step"] = report.transforms_per_step();
  json["excluded"] = {"heffte_plan_and_workspace", "mpi_buffers",
                      "allocator_overhead", "output_and_checkpoint_staging",
                      "model_owned_storage"};
  return json.dump();
}

}  // namespace alouette
