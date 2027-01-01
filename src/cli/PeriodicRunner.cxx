// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file PeriodicRunner.cxx
 * \brief Shared periodic CLI implementation for FFT selection, JSON reading, and stepping.
 * \author Tommaso Barani
 */
#include "cli/PeriodicRunner.h"
#include "cli/Arguments.h"
#include "core/MpiComm.h"
#include "core/StrictJson.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"

#include <mpi.h>

#include <array>
#include <fstream>
#include <functional>
#include <stdexcept>

namespace alouette::cli {
namespace {

void* resolveOpaqueComm(void* explicit_comm, void* fallback_comm = nullptr) {
  if (explicit_comm != nullptr) {
    return explicit_comm;
  }
  if (fallback_comm != nullptr) {
    return fallback_comm;
  }
  return alouette::Runtime::mpiComm();
}

}  // namespace

bool tryParsePeriodicFlag(int argc, char** argv, int& index,
                          PeriodicCliOptions& opts) {
  const std::string arg = argv[index];
  auto next = [&](const char* name) -> std::string {
    return nextValue(argc, argv, index, name);
  };
  if (arg == "--steps") {
    opts.steps = nonnegativeLong(next("--steps"), "--steps");
    return true;
  }
  if (arg == "--dt") {
    opts.dt = positiveDouble(next("--dt"), "--dt");
    return true;
  }
  if (arg == "--out") {
    opts.out_dir = next("--out");
    return true;
  }
  if (arg == "--snapshot-every") {
    opts.snap_every = nonnegativeLong(next("--snapshot-every"), "--snapshot-every");
    return true;
  }
  if (arg == "--restart") {
    opts.restart_path = next("--restart");
    return true;
  }
  if (arg == "--checkpoint") {
    opts.checkpoint_path = next("--checkpoint");
    return true;
  }
  if (arg == "--checkpoint-every") {
    opts.checkpoint_every =
        nonnegativeLong(next("--checkpoint-every"), "--checkpoint-every");
    return true;
  }
  if (arg == "--format") {
    opts.format_name = next("--format");
    return true;
  }
  if (arg == "--fft") {
    opts.fft_name = next("--fft");
    return true;
  }
  return false;
}

alouette::FftKind parseFftKind(const std::string& value) {
  if (value == "r2c") {
    return alouette::FftKind::R2C;
  }
  if (value == "c2c") {
    return alouette::FftKind::C2C;
  }
  throw std::invalid_argument("unknown --fft value '" + value +
                              "' (expected c2c or r2c)");
}

nlohmann::json collectiveReadJson(const std::string& path, void* comm) {
  void* active_comm = resolveOpaqueComm(comm);
  std::ifstream in(path);
  const std::string open_error = alouette::core::collectiveFailure(
      static_cast<bool>(in), "cannot open JSON file '" + path + "'", active_comm);
  if (!open_error.empty()) {
    throw std::invalid_argument(open_error);
  }
  nlohmann::json spec;
  try {
    alouette::core::collectiveGuard(active_comm, "read JSON", [&] {
      spec = alouette::detail::parseStrictJson(in);
    });
  } catch (const std::runtime_error& e) {
    throw std::invalid_argument(e.what());
  }
  return spec;
}

std::vector<double> computeFieldMeans(
    const alouette::StabilizedSemiImplicit& solver, int count, void* comm) {
  if (count < 0 || count > solver.nFields()) {
    throw std::invalid_argument("computeFieldMeans: invalid field count");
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
          solver.stateDiagnostics(a).mass / volume;
    }
    return means;
  }
  std::vector<double> local_sums(static_cast<std::size_t>(count), 0.0);
  for (int a = 0; a < count; ++a) {
    const auto& f = solver.field(a);
    const double* data = f.hostData();
    const std::size_t size = f.size();
    double sum = 0.0;
    for (std::size_t idx = 0; idx < size; ++idx) {
      sum += data[idx];
    }
    local_sums[static_cast<std::size_t>(a)] = sum;
  }
  std::vector<double> total_sums(static_cast<std::size_t>(count), 0.0);
  const MPI_Comm mpi_comm =
      alouette::core::toMpiComm(resolveOpaqueComm(comm, solver.mpiComm()));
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

void recordCudaFieldIo(nlohmann::json& driver_json,
                          const alouette::StabilizedSemiImplicit& solver,
                          const alouette::OutputSeries& series,
                          const alouette::FieldTransfers& transfers_before_io,
                          void* comm) {
  if (solver.execution() != alouette::ExecutionKind::Cuda) {
    return;
  }
  const auto transfers = alouette::fieldTransfers();
  const std::array<unsigned long long, 3> local_io = {
      series.stagingBytes(),
      transfers.host_to_device_bytes - transfers_before_io.host_to_device_bytes,
      transfers.device_to_host_bytes - transfers_before_io.device_to_host_bytes};
  auto global_io = local_io;
  const MPI_Comm mpi_comm =
      alouette::core::toMpiComm(resolveOpaqueComm(comm, solver.mpiComm()));
  MPI_Allreduce(local_io.data(), global_io.data(),
                static_cast<int>(local_io.size()), MPI_UNSIGNED_LONG_LONG,
                MPI_SUM, mpi_comm);
  driver_json["field_io"] = {
      {"snapshot_staging_bytes", global_io[0]},
      {"host_to_device_bytes", global_io[1]},
      {"device_to_host_bytes", global_io[2]}};
}

alouette::ConstFields solverStateViews(
    const alouette::StabilizedSemiImplicit& solver) {
  alouette::ConstFields views;
  const int n_fields = solver.nFields();
  views.reserve(static_cast<std::size_t>(n_fields));
  for (int a = 0; a < n_fields; ++a) {
    views.push_back(std::cref(solver.field(a)));
  }
  return views;
}

std::vector<std::string> registerDerivedFields(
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
    const int n_fields = solver.nFields();
    host_state.reserve(static_cast<std::size_t>(n_fields));
    host_views.reserve(static_cast<std::size_t>(n_fields));
    for (int a = 0; a < n_fields; ++a) {
      host_state.emplace_back("probe_state", nx, ny, nz);
      if (copy_state_for_probe) {
        host_state.back().copyFrom(solver.field(a));
      }
      host_views.push_back(std::cref(host_state.back()));
    }
  }
  const alouette::ConstFields& probe_views = device ? host_views : state_views;
  for (const char* derived : candidates) {
    alouette::Field<double> probe(derived, nx, ny, nz);
    if (model.derivedField(derived, probe_views, probe)) {
      series.addDerived(derived, model, state_views);
      registered.emplace_back(derived);
    }
  }
  return registered;
}

long runPeriodicLoop(alouette::StabilizedSemiImplicit& solver,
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
      solver.saveCheckpoint(options.checkpoint_path);
    }
  }
  if (!options.checkpoint_path.empty() && options.checkpoint_every <= 0) {
    solver.saveCheckpoint(options.checkpoint_path);
  }
  return completed_steps;
}

}  // namespace alouette::cli
