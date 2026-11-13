// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_run_manifest.cxx
 * \brief Resolved manifests, restart records and coordinated output refusals.
 * \author Tommaso Barani
 */
#include "alouette/core/BuildInfo.h"
#include "alouette/core/Runtime.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "free_energy_registry.h"

#include <mpi.h>
#include <nlohmann/json.hpp>

#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using Json = nlohmann::json;
void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}
void refuses(const std::function<void()>& call, const std::string& message) {
  bool failed = false;
  try { call(); }
  catch (const std::exception& error) {
    failed = true;
    require(std::string(error.what()).find(message) != std::string::npos,
            "unexpected error: " + std::string(error.what()));
  }
  require(failed, "missing refusal: " + message);
}

void run(int nz, alouette::FftKind kind) {
  using namespace alouette;
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  auto model = generated::make_model("spinodal_ch");
  SpectralGrid grid(16, 12, nz, 8.0, 6.0, 2.0);
  StabilizedSemiImplicit solver(grid, *model, 0.01, nullptr, kind);
  solver.set_substeps(3);
  solver.set_dealiasing(false);
  solver.set_time(0.25);
  auto& field = solver.field(0);
  for (std::size_t i = 0; i < field.size(); ++i) field.host_data()[i] = 0.2 + i * 0.001;
  const std::vector<double> before(field.host_data(), field.host_data() + field.size());
  const Json report = Json::parse(solver.run_manifest("{\"purpose\":\"test\"}"));
  require(report["schema_version"] == 1 && report["state_payload_included"] == false,
          "schema contract");
  require(report["integration"]["dt"] == 0.01 && report["integration"]["substeps"] == 3 &&
          report["integration"]["filter"] == "none", "resolved integration missing");
  require(report["fft"]["representation"] == (kind == FftKind::R2C ? "r2c" : "c2c"),
          "wrong FFT representation");
  require(report["physics"]["verified"] == true &&
          report["physics"]["definition"]["name"] == "spinodal_ch", "physics missing");
  require(report["runtime"]["mpi_size"] == size &&
          report["runtime"]["ranks"].size() == static_cast<std::size_t>(size),
          "wrong communicator size");
  int total = 0;
  for (const auto& r : report["runtime"]["ranks"]) {
    const auto& shape = r["real_shape_xyz"];
    total += shape[0].get<int>() * shape[1].get<int>() * shape[2].get<int>();
    require(r["execution_concurrency"].get<int>() > 0, "missing per-rank concurrency");
  }
  require(total == 16 * 12 * nz, "layout does not cover grid");
  require(report["restart"].is_null(), "invented restart");
  const std::string path = "manifest_" + std::to_string(size) + "_" + std::to_string(nz) +
                           (kind == FftKind::R2C ? "_r2c.json" : "_c2c.json");
  solver.write_run_manifest(path, "{\"purpose\":\"test\"}");
  if (rank == 0) {
    std::ifstream in(path);
    Json written;
    in >> written;
    require(written == report, "written manifest differs");
  }
  refuses([&] { solver.run_manifest(rank == size - 1 ? "[]" : "{}"); }, "JSON object");
  if (size > 1) {
    refuses([&] { solver.write_run_manifest(path, rank == size - 1 ?
        "{\"different\":true}" : "{}"); }, "differs between ranks");
    refuses([&] { solver.write_run_manifest(rank == size - 1 ? path + "other" : path); },
            "differs between ranks");
    solver.set_dt(rank == size - 1 ? 0.02 : 0.01);
    refuses([&] { solver.run_manifest(); }, "differs between ranks");
    solver.set_dt(0.01);
  }
  // The existing manifest must survive all refused rewrites.
  if (rank == 0) {
    std::ifstream in(path);
    Json written;
    in >> written;
    require(written == report, "refusal replaced previous manifest");
  }
  const std::string blocker = path + ".blocker";
  if (rank == 0) { std::ofstream out(blocker); out << "not a directory"; }
  MPI_Barrier(MPI_COMM_WORLD);
  refuses([&] { solver.write_run_manifest(blocker + "/child.json"); }, "write run manifest");
  require(solver.time() == 0.25 && std::memcmp(field.host_data(), before.data(),
      before.size() * sizeof(double)) == 0, "manifest mutated solver");

  solver.save_checkpoint(path + ".h5");
  solver.set_dt(0.02);
  CheckpointRestartOptions changed;
  changed.allow_timestep_change = true;
  solver.load_checkpoint(path + ".h5", changed);
  auto restarted = Json::parse(solver.run_manifest());
  require(restarted["restart"]["timestep_changed"] == true &&
          restarted["restart"]["stored_integration"]["dt"] == 0.01 &&
          restarted["integration"]["dt"] == 0.02, "restart record confused stored/caller dt");
  refuses([&] { solver.load_checkpoint(path + ".h5"); }, "dt/substeps mismatch");
  require(Json::parse(solver.run_manifest())["restart"] == restarted["restart"],
          "refused restart replaced record");
  AdamsBashforthMoulton abm(grid, *model, 0.01);
  abm.save_checkpoint(path + ".abm.h5");
  CheckpointRestartOptions reset;
  reset.allow_history_reset = true;
  abm.load_checkpoint(path + ".abm.h5", reset);
  require(Json::parse(abm.run_manifest())["restart"]["history_reset"] == true,
          "ABM history reset unrecorded");

  // A host-owned subcommunicator must not report WORLD's size or write on a
  // WORLD-rank-zero predicate. Each independent SELF solver owns its writer.
  StabilizedSemiImplicit isolated(grid, *model, 0.01,
      reinterpret_cast<void*>(MPI_COMM_SELF));  // sanctioned opaque MPI boundary
  const std::string self_path = path + ".self_" + std::to_string(rank);
  isolated.write_run_manifest(self_path);
  const auto self = Json::parse(isolated.run_manifest());
  require(self["runtime"]["mpi_size"] == 1, "manifest used world instead of solver comm");
  std::ifstream self_in(self_path);
  require(self_in.good(), "SELF writer missing on nonzero world rank");
}
}  // namespace

/** \brief Check build query before runtime, then 2D/3D c2c/r2c manifests.
 * \param argc Runtime argument count.
 * \param argv Runtime arguments.
 * \return Zero on success; abort peers on failure.
 */
int main(int argc, char** argv) {
  const auto build = Json::parse(alouette::build_info_json());
  require(build["schema_version"] == 1 && build["binary_digest"].is_null() &&
          build["reproducible_build_certified"] == false, "build provenance overclaims");
  alouette::Runtime::init(argc, argv);
  try {
    for (int nz : {1, 4}) {
      for (auto kind : {alouette::FftKind::C2C, alouette::FftKind::R2C}) run(nz, kind);
    }
    std::cout << "PASS resolved run manifests and build provenance\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  alouette::Runtime::finalize();
}
