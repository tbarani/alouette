// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_checkpoint_integration.cxx
 * \brief Strict numerical restart identity, explicit overrides and ABM reset gates.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/io/Checkpoint.h"
#include "alouette/models/PhysicsIdentity.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "free_energy_registry.h"

#include <hdf5.h>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace {
void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

class H5Handle {
 public:
  H5Handle(hid_t id, herr_t (*close)(hid_t)) : id_(id), close_(close) {
    require(id >= 0, "HDF5 fixture handle failed");
  }
  ~H5Handle() { close_(id_); }
  H5Handle(const H5Handle&) = delete;
  H5Handle& operator=(const H5Handle&) = delete;
  hid_t get() const { return id_; }
 private:
  hid_t id_;
  herr_t (*close_)(hid_t);
};

void mutate(const std::string& path, const std::function<void(hid_t)>& edit) {
  MPI_Barrier(MPI_COMM_WORLD);
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (rank == 0) {
    H5Handle file(H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose);
    edit(file.get());
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

void createTemporaryObstruction(const std::string& temporary, int rank) {
  MPI_Barrier(MPI_COMM_WORLD);
  int created = 0;
  if (rank == 0) {
    std::error_code error;
    created = std::filesystem::create_directory(temporary, error) && !error;
  }
  MPI_Bcast(&created, 1, MPI_INT, 0, MPI_COMM_WORLD);
  MPI_Barrier(MPI_COMM_WORLD);
  require(created, "cannot create checkpoint temporary obstruction");
}

void removeTemporaryObstruction(const std::string& temporary, int rank) {
  MPI_Barrier(MPI_COMM_WORLD);
  int removed = 0;
  if (rank == 0) {
    std::error_code error;
    const bool is_directory = std::filesystem::is_directory(temporary, error);
    removed = is_directory && !error &&
              std::filesystem::remove(temporary, error) && !error;
  }
  MPI_Bcast(&removed, 1, MPI_INT, 0, MPI_COMM_WORLD);
  MPI_Barrier(MPI_COMM_WORLD);
  require(removed, "cannot remove checkpoint temporary obstruction");
}

void integerAttr(hid_t file, const char* name, int value) {
  H5Handle attr(H5Aopen(file, name, H5P_DEFAULT), H5Aclose);
  require(H5Awrite(attr.get(), H5T_NATIVE_INT, &value) >= 0, "write integer fixture");
}

void seed(alouette::StabilizedSemiImplicit& solver, double mean = 0.2) {
  auto& field = solver.field(0);
  for (int k = 0; k < field.extent(2); ++k) {
    for (int j = 0; j < field.extent(1); ++j) {
      for (int i = 0; i < field.extent(0); ++i) {
        field.host(i, j, k) = mean + 0.001 *
            ((i + 3 * (j + solver.localY0()) + k + solver.localZ0()) % 7);
      }
    }
  }
}

std::vector<double> bytes(const alouette::StabilizedSemiImplicit& solver) {
  const auto& field = solver.field(0);
  return {field.hostData(), field.hostData() + field.size()};
}

void equal(const alouette::StabilizedSemiImplicit& solver,
           const std::vector<double>& expected, double time) {
  require(solver.time() == time, "clock changed unexpectedly");
  require(std::memcmp(solver.field(0).hostData(), expected.data(),
                      expected.size() * sizeof(double)) == 0,
          "field bytes changed unexpectedly");
}

void checkAbmContinuation(const alouette::StabilizedSemiImplicit& solver,
                          const std::vector<double>& expected, double time, int nz) {
  double error = solver.time() == time && solver.field(0).size() == expected.size()
                     ? 0.0 : std::numeric_limits<double>::infinity();
  const double* data = solver.field(0).hostData();
  for (std::size_t i = 0; i < expected.size() && std::isfinite(error); ++i) {
    const double delta = std::abs(data[i] - expected[i]);
    error = std::isfinite(delta) ? std::max(error, delta)
                                 : std::numeric_limits<double>::infinity();
  }
  MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (rank == 0) std::cout << "ABM restart Nz=" << nz << " max error=" << error << '\n';
  require(error <= 1e-14, "ABM restart diverged from uninterrupted integration");
}

void refuses(alouette::StabilizedSemiImplicit& solver,
              const std::string& path, const std::string& message,
              const alouette::CheckpointRestartOptions& options = {}) {
  const auto before = bytes(solver);
  const double time = solver.time();
  bool refused = false;
  try {
    solver.loadCheckpoint(path, options);
  } catch (const std::runtime_error& error) {
    refused = true;
    require(std::string(error.what()).find(message) != std::string::npos,
            "unexpected refusal: " + std::string(error.what()));
  }
  require(refused, "restart was not refused: " + message);
  equal(solver, before, time);
}

void run(int nz) {
  using namespace alouette;
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  const std::string path = "integration_" + std::to_string(size) + "_" +
                           std::to_string(nz) + ".h5";
  auto model = generated::makeModel("spinodal_ch");
  SpectralGrid grid(16, 12, nz, 8.0, 6.0, 2.0);
  StabilizedSemiImplicit source(grid, *model, 0.01);
  seed(source);
  source.step();
  source.saveCheckpoint(path);
  // A rank-local invalid write configuration must refuse before opening the
  // temporary file or replacing the last good recovery point.
  auto invalid_write = source.integrationMetadata();
  if (rank == size - 1) invalid_write.substeps = 0;
  bool write_refused = false;
  try {
    writeCheckpoint(path, outputGrid(source.grid()), {{"u0", &source.field(0)}},
        source.time(), model->name(), Runtime::mpiComm(),
        canonicalPhysicsDefinition(model->physicsDefinition()), invalid_write);
  } catch (const std::runtime_error& error) {
    write_refused = true;
    require(std::string(error.what()).find("invalid integration") != std::string::npos,
            "unexpected write refusal");
  }
  require(write_refused, "invalid metadata overwrote checkpoint");
  StabilizedSemiImplicit recovery(grid, *model, 0.01);
  recovery.loadCheckpoint(path);
  equal(recovery, bytes(source), source.time());
  StabilizedSemiImplicit target(grid, *model, 0.02);
  seed(target, 0.3);
  target.step();
  refuses(target, path, "dt/substeps mismatch");
  CheckpointRestartOptions changed;
  changed.allow_timestep_change = true;
  const auto report = target.loadCheckpoint(path, changed);
  require(report.timestep_changed && !report.history_reset &&
          !report.integration_unverified, "wrong override report");
  require(report.integration.version == 1 && report.integration.dt == 0.01 &&
          report.integration.substeps == 1 && target.dt() == 0.02,
          "caller/stored dt were confused");
  equal(target, bytes(source), source.time());
  target.setDt(0.01);
  target.setSubsteps(2);
  refuses(target, path, "dt/substeps mismatch");
  require(target.loadCheckpoint(path, changed).timestep_changed,
          "substep override not recorded");
  require(target.substeps() == 2, "restart overwrote substep setting");

  // Overrides do not authorize changed filters or schemes.
  CheckpointRestartOptions all{true, true, true};
  target.setDealiasing(false);
  refuses(target, path, "scheme/filter/order mismatch", all);
  target.setDealiasing(true);
  target.setSubsteps(1);
  target.setDt(rank == size - 1 ? 0.02 : 0.01);
  refuses(target, path, size > 1 ? "ranks disagree on shared restart metadata"
                                : "dt/substeps mismatch");
  target.setDt(0.01);

  AdamsBashforthMoulton abm(grid, *model, 0.01);
  refuses(abm, path, "scheme/filter/order mismatch", all);
  abm.setPredictorOrder(3);
  abm.setCorrectorOrder(3);
  abm.setCorrectorSteps(1);
  seed(abm);
  for (int n = 0; n < 4; ++n) abm.step();
  // saveCheckpoint is inherited/nonvirtual, so this also checks virtual
  // Phase 3: ABM checkpoints save multistep history (abm_hist_len > 0) so
  // strict restart WITHOUT allow_history_reset restores exact history.
  const StabilizedSemiImplicit& base = abm;
  base.saveCheckpoint(path);
  refuses(target, path, "scheme/filter/order mismatch", all);
  {
    AdamsBashforthMoulton saved_restored(grid, *model, 0.01);
    saved_restored.setPredictorOrder(3);
    saved_restored.setCorrectorOrder(3);
    saved_restored.setCorrectorSteps(1);
    const auto saved_abm_report =
        saved_restored.loadCheckpoint(path, CheckpointRestartOptions{});
    require(!saved_abm_report.history_reset &&
            saved_abm_report.abm_hist_len == 4 &&
            saved_abm_report.integration.predictor_order == 3 &&
            saved_abm_report.integration.corrector_order == 3 &&
            saved_abm_report.integration.corrector_steps == 1 &&
            saved_abm_report.integration.history == "saved",
            "ABM saved-history restart report mismatch");
    AdamsBashforthMoulton abm_cont(grid, *model, 0.01);
    abm_cont.setPredictorOrder(3);
    abm_cont.setCorrectorOrder(3);
    abm_cont.setCorrectorSteps(1);
    seed(abm_cont);
    for (int n = 0; n < 5; ++n) abm_cont.step();
    saved_restored.step();
    if (nz == 1) {
      equal(saved_restored, bytes(abm_cont), abm_cont.time());
      int rank = 0;
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
      if (rank == 0) std::cout << "ABM restart Nz=1 bit-identical\n";
    } else {
      // 3D ABM checkpoints store spectral history in real space (inverse ->
      // forward roundtrip for rank-count portability), matching
      // test_phase3_abm_checkpoint.cxx.
      checkAbmContinuation(saved_restored, bytes(abm_cont), abm_cont.time(), nz);
    }
  }

  AdamsBashforthMoulton loaded(grid, *model, 0.01);
  AdamsBashforthMoulton twin(grid, *model, 0.01);
  for (auto* solver : {&loaded, &twin}) {
    solver->setPredictorOrder(3);
    solver->setCorrectorOrder(3);
    solver->setCorrectorSteps(1);
    seed(*solver, 0.4);
    for (int n = 0; n < 3; ++n) solver->step();
  }

  // Legacy/omitted history (abm_hist_len == 0) still requires allow_history_reset
  // and failed I/O must not disturb live history.
  for (auto* solver : {&loaded, &twin}) {
    solver->setPredictorOrder(3);
    solver->setCorrectorOrder(3);
    solver->setCorrectorSteps(1);
    seed(*solver, 0.4);
    for (int n = 0; n < 3; ++n) solver->step();
  }
  AdamsBashforthMoulton unstepped(grid, *model, 0.01);
  unstepped.setPredictorOrder(3);
  unstepped.setCorrectorOrder(3);
  unstepped.setCorrectorSteps(1);
  unstepped.field(0) = abm.field(0);
  unstepped.setTime(abm.time());
  unstepped.saveCheckpoint(path);
  refuses(loaded, path, "allow_history_reset");
  loaded.step();
  twin.step();
  equal(loaded, bytes(twin), twin.time());  // refusal did not reset live history
  CheckpointRestartOptions reset;
  reset.allow_history_reset = rank != size - 1;
  refuses(loaded, path, size > 1 ? "ranks disagree on shared restart metadata"
                                : "allow_history_reset", reset);
  reset.allow_history_reset = true;
  mutate(path, [](hid_t file) {
    require(H5Ldelete(file, "u0", H5P_DEFAULT) >= 0, "delete dataset fixture");
  });
  refuses(loaded, path, "missing dataset", reset);
  loaded.step();
  twin.step();
  equal(loaded, bytes(twin), twin.time());  // failed I/O did not reset history
  unstepped.saveCheckpoint(path);
  const auto abm_report = loaded.loadCheckpoint(path, reset);
  require(abm_report.history_reset &&
          abm_report.integration.predictor_order == 3 &&
          abm_report.integration.corrector_order == 3 &&
          abm_report.integration.corrector_steps == 1 &&
          abm_report.integration.history == "omitted_reset_required",
          "ABM report lost configuration/history policy");
  // An independent fresh ABM solver seeded with saved fields has no history.
  AdamsBashforthMoulton fresh(grid, *model, 0.01);
  fresh.setPredictorOrder(3);
  fresh.setCorrectorOrder(3);
  fresh.setCorrectorSteps(1);
  fresh.field(0) = abm.field(0);
  fresh.setTime(abm.time());
  loaded.step();
  fresh.step();
  equal(loaded, bytes(fresh), fresh.time());
  loaded.setPredictorOrder(2);
  refuses(loaded, path, "scheme/filter/order mismatch", all);
  loaded.setPredictorOrder(3);
  loaded.setCorrectorOrder(2);
  refuses(loaded, path, "scheme/filter/order mismatch", all);
  loaded.setCorrectorOrder(3);
  loaded.setCorrectorSteps(0);
  refuses(loaded, path, "scheme/filter/order mismatch", all);
  loaded.setCorrectorSteps(1);
  mutate(path, [](hid_t file) { integerAttr(file, "format_version", 3); });
  CheckpointRestartOptions legacy_abm;
  legacy_abm.allow_unverified_integration = true;
  refuses(loaded, path, "allow_history_reset", legacy_abm);
  legacy_abm.allow_history_reset = true;
  const auto legacy_abm_report = loaded.loadCheckpoint(path, legacy_abm);
  require(legacy_abm_report.history_reset && legacy_abm_report.integration_unverified,
          "legacy ABM needs independent history/unverified acknowledgements");

  // Metadata corruption never becomes an overrideable legacy case.
  source.saveCheckpoint(path);
  mutate(path, [](hid_t file) { integerAttr(file, "integration_version", 99); });
  refuses(target, path, "unsupported integration metadata version", all);
  source.saveCheckpoint(path);
  mutate(path, [](hid_t file) { integerAttr(file, "integration_substeps", 0); });
  refuses(target, path, "invalid integration dt/substeps", all);
  source.saveCheckpoint(path);
  mutate(path, [](hid_t file) {
    H5Handle attr(H5Aopen(file, "integration_dt", H5P_DEFAULT), H5Aclose);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    require(H5Awrite(attr.get(), H5T_NATIVE_DOUBLE, &nan) >= 0, "write NaN fixture");
  });
  refuses(target, path, "invalid integration dt/substeps", all);
  source.saveCheckpoint(path);
  mutate(path, [](hid_t file) {
    require(H5Adelete(file, "integration_history") >= 0, "delete history fixture");
  });
  refuses(target, path, "missing attribute integration_history", all);
  source.saveCheckpoint(path);
  mutate(path, [](hid_t file) {
    require(H5Adelete(file, "integration_substeps") >= 0, "delete typed fixture");
    H5Handle space(H5Screate(H5S_SCALAR), H5Sclose);
    H5Handle attr(H5Acreate2(file, "integration_substeps", H5T_NATIVE_DOUBLE,
        space.get(), H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
    const double value = 1.0;
    require(H5Awrite(attr.get(), H5T_NATIVE_DOUBLE, &value) >= 0,
            "write wrong-type fixture");
  });
  refuses(target, path, "integration_substeps", all);

  // Format 3 has physics identity but cannot establish numerical identity.
  source.saveCheckpoint(path);
  mutate(path, [](hid_t file) { integerAttr(file, "format_version", 3); });
  refuses(target, path, "missing integration metadata");
  CheckpointRestartOptions legacy;
  legacy.allow_unverified_integration = true;
  const auto legacy_report = target.loadCheckpoint(path, legacy);
  require(legacy_report.integration_unverified && !legacy_report.timestep_changed,
          "legacy report invented a known timestep");
  mutate(path, [](hid_t file) {
    require(H5Adelete(file, "physicsDefinition") >= 0, "delete physics fixture");
  });
  refuses(target, path, "physicsDefinition", all);

  // A failed replacement must leave the previous recovery point untouched.
  source.saveCheckpoint(path);
  const auto previous_bytes = bytes(source);
  const double previous_time = source.time();
  source.step();
  require(source.time() != previous_time, "replacement fixture did not advance");

  const std::string temporary = path + ".tmp";
  createTemporaryObstruction(temporary, rank);
  bool save_refused = false;
  try {
    source.saveCheckpoint(path);
  } catch (const std::exception& error) {
    save_refused = std::string(error.what()).find("HDF5 failed to create " + temporary) !=
                   std::string::npos;
  }
  removeTemporaryObstruction(temporary, rank);

  const int local_refused = save_refused ? 1 : 0;
  int all_refused = 0;
  MPI_Allreduce(&local_refused, &all_refused, 1, MPI_INT, MPI_LAND,
                MPI_COMM_WORLD);
  require(all_refused, "checkpoint replacement was not refused on every rank");

  StabilizedSemiImplicit recovered(grid, *model, 0.01);
  recovered.loadCheckpoint(path);
  equal(recovered, previous_bytes, previous_time);
}
}  // namespace

/**
 * \brief Run the numerical-restart gates in 2D then 3D.
 * \param argc Runtime argument count.
 * \param argv Runtime arguments.
 * \return Zero on success; abort all peers on test failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  try {
    run(1);
    run(4);
    std::cout << "PASS checkpoint integration identity and explicit restart policies\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  alouette::Runtime::finalize();
}
