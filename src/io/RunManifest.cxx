// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file RunManifest.cxx
 * \brief Collective resolved configuration snapshots and atomic manifest writes.
 * \author Tommaso Barani
 */
#include "alouette/io/RunManifest.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "alouette/core/BuildInfo.h"
#include "alouette/core/Collective.h"
#include "../core/MpiComm.h"
#include "alouette/models/PhysicsIdentity.h"

#include <Kokkos_Core.hpp>
#include <mpi.h>
#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace alouette {
namespace {
using Json = nlohmann::json;

const char* device_backend_name() noexcept {
#if defined(ALOUETTE_GPU_BACKEND_CUDA)
  return "cuda";
#elif defined(ALOUETTE_GPU_BACKEND_HIP)
  return "hip";
#elif defined(ALOUETTE_GPU_BACKEND_SYCL)
  return "sycl";
#else
  return "device";
#endif
}

const char* device_fft_implementation() noexcept {
#if defined(ALOUETTE_GPU_BACKEND_CUDA)
  return "heffte_cufft";
#elif defined(ALOUETTE_GPU_BACKEND_HIP)
  return "heffte_rocfft";
#elif defined(ALOUETTE_GPU_BACKEND_SYCL)
  return "heffte_onemkl";
#else
  return "heffte_device";
#endif
}

Json integration_json(const CheckpointIntegration& data) {
  if (data.version == 0) return nullptr;
  return {{"version", data.version}, {"scheme", data.scheme},
      {"filter", data.filter}, {"dt", data.dt}, {"substeps", data.substeps},
      {"predictor_order", data.predictor_order}, {"corrector_order", data.corrector_order},
      {"corrector_steps", data.corrector_steps}, {"checkpoint_history", data.history}};
}

// Compare full metadata, never a digest, so a global manifest cannot silently
// describe only rank zero when ranks disagree about their configuration/context.
void require_same(const std::string& text, MPI_Comm comm, void* opaque) {
  core::collective_guard(opaque, "run manifest", [&] {
    if (text.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::runtime_error("manifest exceeds MPI count range");
    }
  });
  int length = static_cast<int>(text.size());
  MPI_Bcast(&length, 1, MPI_INT, 0, comm);
  std::string root;
  core::collective_guard(opaque, "run manifest buffer", [&] {
    root = text;
    root.resize(static_cast<std::size_t>(length));
  });
  MPI_Bcast(root.data(), length, MPI_CHAR, 0, comm);
  core::collective_guard(opaque, "run manifest agreement", [&] {
    if (text != root) throw std::runtime_error("run manifest differs between ranks");
  });
}
}  // namespace

std::string build_run_manifest(const StabilizedSemiImplicit& solver,
                               const std::string& driver_json) {
  const bool device = solver.execution() == ExecutionKind::Cuda;
  const char* execution_space = Kokkos::DefaultHostExecutionSpace::name();
  int concurrency = Kokkos::DefaultHostExecutionSpace().concurrency();
#ifdef ALOUETTE_HAVE_GPU
  if (device) {
    execution_space = Kokkos::DefaultExecutionSpace::name();
    concurrency = Kokkos::DefaultExecutionSpace().concurrency();
  }
#endif
  // Sanctioned MPI_Comm/void* boundary; the solver resolves its communicator once.
  void* const opaque_comm = solver.mpi_comm();
  MPI_Comm comm = core::to_mpi_comm(opaque_comm);
  int size = 1;
  MPI_Comm_size(comm, &size);
  Json manifest;
  std::string common;
  core::collective_guard(opaque_comm, "run manifest configuration", [&] {
    const auto driver = Json::parse(driver_json);
    if (!driver.is_object()) throw std::invalid_argument("manifest driver must be a JSON object");
    const auto& model = solver.model();
    const auto& grid = solver.grid();
    const double time = solver.time();
    const auto definition = model.physics_definition();
    const auto metadata = solver.integration_metadata();
    if (!std::isfinite(metadata.dt) || metadata.dt <= 0.0 || !std::isfinite(time)) {
      throw std::invalid_argument("manifest requires finite time and positive finite dt");
    }
    manifest = {{"schema", "alouette-run-manifest"}, {"schema_version", 1},
        {"snapshot_time", time},
        {"physics", {{"model", model.name()}, {"verified", !definition.empty()},
            {"definition", definition.empty() ? Json(nullptr) :
                Json::parse(canonical_physics_definition(definition))},
            {"fingerprint", physics_fingerprint(definition)}}},
        {"grid", {{"shape_xyz", {grid.Nx, grid.Ny, grid.Nz}},
            {"length_xyz", {grid.Lx, grid.Ly, grid.Lz}},
            {"spacing_xyz", {grid.dx, grid.dy, grid.dz}},
            {"boundary", "periodic"}, {"array_order", "zyx_x_fastest"}}},
        {"integration", integration_json(metadata)},
         {"fft", {{"implementation", device ? device_fft_implementation() : "heffte_fftw"},
             {"representation", solver.fft_kind() == FftKind::R2C ? "r2c" : "c2c"},
            {"forward_normalization", "none"}, {"inverse_normalization", "global_cell_count"}}},
        {"build", Json::parse(build_info_json())}, {"driver", driver},
        {"restart", nullptr}, {"state_payload_included", false}};
    if (device)
      manifest["fft"]["mpi_transport"] = size == 1 ? "none" :
          (solver.cuda_transport() == CudaTransport::Aware ? "aware" : "staged");
    if (!solver.restart_path().empty()) {
      const auto& rinfo = solver.restart_info();
      const auto& ropts = solver.restart_options();
      manifest["restart"] = {{"path", solver.restart_path()}, {"restored_time", rinfo.time},
          {"timestep_changed", rinfo.timestep_changed},
          {"history_reset", rinfo.history_reset},
          {"integration_unverified", rinfo.integration_unverified},
          {"stored_integration", integration_json(rinfo.integration)},
          {"permissions", {{"allow_timestep_change", ropts.allow_timestep_change},
              {"allow_history_reset", ropts.allow_history_reset},
              {"allow_unverified_integration", ropts.allow_unverified_integration}}}};
    }
    common = manifest.dump();
  });
  require_same(common, comm, opaque_comm);

  // Per-rank facts remain explicit; do not present rank zero's concurrency as
  // that of every rank. No arbitrary environment variables or hostnames copied.
  constexpr int kUuidBytes = 16;
  constexpr int kDeviceOrdinal = 10;
  constexpr int kLocalRank = 11;
  constexpr int kUuidStart = 12;
  constexpr int kRankValues = kUuidStart + kUuidBytes;
  const auto real_shape = solver.local_shape();
  const auto spec_shape = solver.spectral_shape();
  std::array<int, kRankValues> local = {
      solver.local_x0(), solver.local_y0(), solver.local_z0(),
      real_shape[0], real_shape[1], real_shape[2],
      spec_shape[0], spec_shape[1], spec_shape[2], concurrency};
  std::vector<int> layouts;
  core::collective_guard(opaque_comm, "run manifest layouts", [&] {
    layouts.resize(static_cast<std::size_t>(size) * kRankValues);
    if (device) {
      const auto placement = Runtime::device_placement();
      local[kDeviceOrdinal] = placement.ordinal;
      local[kLocalRank] = placement.local_rank;
      for (int b = 0; b < kUuidBytes; ++b) local[kUuidStart + b] = placement.uuid[b];
    }
  });
  MPI_Allgather(local.data(), kRankValues, MPI_INT, layouts.data(), kRankValues, MPI_INT, comm);
  std::string result;
  core::collective_guard(opaque_comm, "run manifest serialization", [&] {
    char mpi_version[MPI_MAX_LIBRARY_VERSION_STRING];
    int length = 0;
    MPI_Get_library_version(mpi_version, &length);
    Json ranks = Json::array();
    for (int r = 0; r < size; ++r) {
      const int* p = layouts.data() + static_cast<std::size_t>(r) * kRankValues;
      ranks.push_back({{"rank", r}, {"real_origin_xyz", {p[0], p[1], p[2]}},
          {"real_shape_xyz", {p[3], p[4], p[5]}},
          {"spectral_shape_xyz", {p[6], p[7], p[8]}}, {"execution_concurrency", p[9]}});
      if (device) {
        constexpr char hex[] = "0123456789abcdef";
        std::string uuid = "GPU-";
        for (int b = 0; b < kUuidBytes; ++b) {
          if (b == 4 || b == 6 || b == 8 || b == 10) uuid.push_back('-');
          const auto byte = p[kUuidStart + b];
          uuid.push_back(hex[byte >> 4]);
          uuid.push_back(hex[byte & 0xf]);
        }
        ranks.back()["device_ordinal"] = p[kDeviceOrdinal];
        ranks.back()["device_local_rank"] = p[kLocalRank];
        ranks.back()["device_uuid"] = uuid;
#if defined(ALOUETTE_GPU_BACKEND_CUDA)
        ranks.back()["cuda_device_ordinal"] = p[kDeviceOrdinal];
        ranks.back()["cuda_local_rank"] = p[kLocalRank];
        ranks.back()["cuda_uuid"] = uuid;
#endif
        ranks.back()["spectral_origin_xyz"] = {p[0], p[1], p[2]};
      }
    }
    manifest["runtime"] = {{"mpi_size", size},
        {"mpi_library_rank0", std::string(mpi_version, static_cast<std::size_t>(length))},
        {"execution", device ? device_backend_name() : "host"},
        {"field_residency", device ? device_backend_name() : "host"},
        {"execution_space", execution_space}, {"ranks", ranks}};
    result = manifest.dump(2) + "\n";
  });
  // MPI library strings may be rank-local. Return the root's complete report
  // consistently on all ranks, without claiming all libraries were compared.
  int length = 0;
  core::collective_guard(opaque_comm, "run manifest size", [&] {
    if (result.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::runtime_error("manifest exceeds MPI count range");
    }
    length = static_cast<int>(result.size());
  });
  MPI_Bcast(&length, 1, MPI_INT, 0, comm);
  core::collective_guard(opaque_comm, "run manifest result buffer", [&] {
    result.resize(static_cast<std::size_t>(length));
  });
  MPI_Bcast(result.data(), length, MPI_CHAR, 0, comm);
  return result;
}

void write_run_manifest(const StabilizedSemiImplicit& solver,
                        const std::string& path,
                        const std::string& driver_json) {
  const std::string text = build_run_manifest(solver, driver_json);
  // Sanctioned opaque MPI communicator boundary.
  void* const opaque_comm = solver.mpi_comm();
  MPI_Comm comm = core::to_mpi_comm(opaque_comm);
  require_same(path, comm, opaque_comm);
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  core::collective_guard(opaque_comm, "write run manifest", [&] {
    if (path.empty()) throw std::invalid_argument("manifest path is empty");
    if (rank != 0) return;
    const std::filesystem::path destination(path);
    if (!destination.parent_path().empty()) {
      std::filesystem::create_directories(destination.parent_path());
    }
    const std::string temporary = path + ".tmp";
    {
      std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
      out.exceptions(std::ios::failbit | std::ios::badbit);
      out << text;
      out.close();
    }
    std::filesystem::rename(temporary, destination);
  });
}
}  // namespace alouette
