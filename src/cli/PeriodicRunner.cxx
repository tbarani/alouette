// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PeriodicRunner.cxx
 * \brief Shared periodic CLI implementation for FFT selection, JSON reading, and stepping.
 * \author Tommaso Barani
 */
#include "PeriodicRunner.h"
#include "../core/MpiComm.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"

#include <mpi.h>

#include <array>
#include <fstream>
#include <functional>
#include <stdexcept>

namespace alouette::cli {
namespace {

void* resolve_opaque_comm(void* explicit_comm, void* fallback_comm = nullptr) {
  if (explicit_comm != nullptr) {
    return explicit_comm;
  }
  if (fallback_comm != nullptr) {
    return fallback_comm;
  }
  return alouette::Runtime::mpi_comm();
}

}  // namespace

alouette::FftKind parse_fft_kind(const std::string& value) {
  if (value == "r2c") {
    return alouette::FftKind::R2C;
  }
  if (value == "c2c") {
    return alouette::FftKind::C2C;
  }
  throw std::invalid_argument("unknown --fft value '" + value +
                              "' (expected c2c or r2c)");
}

nlohmann::json collective_read_json(const std::string& path, void* comm) {
  void* active_comm = resolve_opaque_comm(comm);
  std::ifstream in(path);
  const std::string open_error = alouette::core::collective_failure(
      static_cast<bool>(in), "cannot open JSON file '" + path + "'", active_comm);
  if (!open_error.empty()) {
    throw std::invalid_argument(open_error);
  }
  nlohmann::json spec;
  try {
    alouette::core::collective_guard(active_comm, "read JSON", [&] {
      in >> spec;
    });
  } catch (const std::runtime_error& e) {
    throw std::invalid_argument(e.what());
  }
  return spec;
}

std::vector<double> compute_field_means(
    const alouette::StabilizedSemiImplicit& solver, int count, void* comm) {
  if (count < 0 || count > solver.n_fields()) {
    throw std::invalid_argument("compute_field_means: invalid field count");
  }
  std::vector<double> means(static_cast<std::size_t>(count), 0.0);
  if (count == 0) {
    return means;
  }
  const alouette::SpectralGrid& grid = solver.grid();
  if (solver.execution() == alouette::ExecutionKind::Cuda) {
    const double volume = grid.Lx * grid.Ly * grid.Lz;
    for (int a = 0; a < count; ++a) {
      means[static_cast<std::size_t>(a)] =
          solver.state_diagnostics(a).mass / volume;
    }
    return means;
  }
  std::vector<double> local_sums(static_cast<std::size_t>(count), 0.0);
  for (int a = 0; a < count; ++a) {
    const auto& f = solver.field(a);
    const double* data = f.host_data();
    const std::size_t size = f.size();
    double sum = 0.0;
    for (std::size_t idx = 0; idx < size; ++idx) {
      sum += data[idx];
    }
    local_sums[static_cast<std::size_t>(a)] = sum;
  }
  std::vector<double> total_sums(static_cast<std::size_t>(count), 0.0);
  const MPI_Comm mpi_comm =
      alouette::core::to_mpi_comm(resolve_opaque_comm(comm, solver.mpi_comm()));
  MPI_Allreduce(local_sums.data(), total_sums.data(), count, MPI_DOUBLE,
                MPI_SUM, mpi_comm);
  const double total_cells = static_cast<double>(grid.Nx) *
                             static_cast<double>(grid.Ny) *
                             static_cast<double>(grid.Nz);
  for (int a = 0; a < count; ++a) {
    means[static_cast<std::size_t>(a)] =
        total_sums[static_cast<std::size_t>(a)] / total_cells;
  }
  return means;
}

void record_cuda_field_io(nlohmann::json& driver_json,
                          const alouette::StabilizedSemiImplicit& solver,
                          const alouette::OutputSeries& series,
                          const alouette::FieldTransfers& transfers_before_io,
                          void* comm) {
  if (solver.execution() != alouette::ExecutionKind::Cuda) {
    return;
  }
  const auto transfers = alouette::field_transfers();
  const std::array<unsigned long long, 3> local_io = {
      series.staging_bytes(),
      transfers.host_to_device_bytes - transfers_before_io.host_to_device_bytes,
      transfers.device_to_host_bytes - transfers_before_io.device_to_host_bytes};
  auto global_io = local_io;
  const MPI_Comm mpi_comm =
      alouette::core::to_mpi_comm(resolve_opaque_comm(comm, solver.mpi_comm()));
  MPI_Allreduce(local_io.data(), global_io.data(),
                static_cast<int>(local_io.size()), MPI_UNSIGNED_LONG_LONG,
                MPI_SUM, mpi_comm);
  driver_json["field_io"] = {
      {"snapshot_staging_bytes", global_io[0]},
      {"host_to_device_bytes", global_io[1]},
      {"device_to_host_bytes", global_io[2]}};
}

alouette::ConstFields solver_state_views(
    const alouette::StabilizedSemiImplicit& solver) {
  alouette::ConstFields views;
  const int n_fields = solver.n_fields();
  views.reserve(static_cast<std::size_t>(n_fields));
  for (int a = 0; a < n_fields; ++a) {
    views.push_back(std::cref(solver.field(a)));
  }
  return views;
}

std::vector<std::string> register_derived_fields(
    alouette::OutputSeries& series,
    const alouette::StabilizedSemiImplicit& solver,
    const alouette::Model& model,
    const alouette::ConstFields& state_views,
    std::span<const char* const> candidates,
    bool copy_state_for_probe) {
  std::vector<std::string> registered;
  if (candidates.empty()) {
    return registered;
  }
  const bool device = solver.execution() == alouette::ExecutionKind::Cuda;
  const auto [nx, ny, nz] = solver.field(0).shape3();
  std::vector<alouette::Field<double>> host_state;
  alouette::ConstFields host_views;
  if (device) {
    const int n_fields = solver.n_fields();
    host_state.reserve(static_cast<std::size_t>(n_fields));
    host_views.reserve(static_cast<std::size_t>(n_fields));
    for (int a = 0; a < n_fields; ++a) {
      host_state.emplace_back("probe_state", nx, ny, nz);
      if (copy_state_for_probe) {
        host_state.back().copy_from(solver.field(a));
      }
      host_views.push_back(std::cref(host_state.back()));
    }
  }
  const alouette::ConstFields& probe_views = device ? host_views : state_views;
  for (const char* derived : candidates) {
    alouette::Field<double> probe(derived, nx, ny, nz);
    if (model.derived_field(derived, probe_views, probe)) {
      series.add_derived(derived, model, state_views);
      registered.emplace_back(derived);
    }
  }
  return registered;
}

long run_periodic_loop(alouette::StabilizedSemiImplicit& solver,
                       alouette::OutputSeries& series,
                       const PeriodicLoopOptions& options) {
  long completed_steps = 0;
  for (long n = 0; n < options.steps; ++n) {
    solver.step();
    ++completed_steps;
    if (options.snapshot_every > 0 && (n + 1) % options.snapshot_every == 0) {
      series.write(solver.time());
    }
    if (!options.checkpoint_path.empty() && options.checkpoint_every > 0 &&
        (n + 1) % options.checkpoint_every == 0) {
      solver.save_checkpoint(options.checkpoint_path);
    }
  }
  if (!options.checkpoint_path.empty() && options.checkpoint_every <= 0) {
    solver.save_checkpoint(options.checkpoint_path);
  }
  return completed_steps;
}

}  // namespace alouette::cli
