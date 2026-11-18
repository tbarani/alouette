// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_physics_identity.cxx
 * \brief Generated physics identity and transactional distributed restart gates.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/io/Checkpoint.h"
#include "alouette/models/PhysicsIdentity.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "free_energy_registry.h"

#include <nlohmann/json.hpp>
#include <hdf5.h>
#include <mpi.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
class H5Handle {
 public:
  H5Handle(hid_t id, herr_t (*close)(hid_t)) : id_(id), close_(close) {
    if (id < 0) throw std::runtime_error("cannot open legacy fixture handle");
  }
  ~H5Handle() { close_(id_); }
  H5Handle(const H5Handle&) = delete;
  H5Handle& operator=(const H5Handle&) = delete;
  hid_t get() const { return id_; }
 private:
  hid_t id_;
  herr_t (*close_)(hid_t);
};

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

template<class F>
void refuses(F&& action, const std::string& message) {
  try {
    action();
  } catch (const std::exception& error) {
    require(std::string(error.what()).find("physics") != std::string::npos,
            "unexpected refusal: " + std::string(error.what()));
    return;
  }
  throw std::runtime_error(message);
}

void declarations() {
  using namespace alouette;
  require(canonical_physics_definition(R"({"x":1,"y":[-0.0,2]})") ==
              canonical_physics_definition(R"({"y":[0,2e0],"x":1.0})"),
          "numeric/key-order canonicalization");
  refuses([] { canonical_physics_definition("[]"); }, "non-object accepted");
  for (const auto& name : generated::model_names()) {
    auto model = generated::make_model(name);
    const auto definition = model->physics_definition();
    require(!definition.empty(), "missing compiled definition: " + name);
    auto spec = nlohmann::json::parse(definition);
    validate_physics_definition(*model, spec.dump());
    const auto fingerprint = physics_fingerprint(spec.dump());
    spec["grid"] = {{"Nx", 16}, {"Ny", 12}};
    spec["initial_condition"] = {{"mean", 0.2}};
    spec["notes"] = "run annotation";
    validate_physics_definition(*model, spec.dump());
    require(fingerprint == physics_fingerprint(spec.dump()), "run identity leaked");
    spec["parameters"]["identity_test_coefficient"] = 7.0;
    refuses([&] { validate_physics_definition(*model, spec.dump()); },
            "parameter mismatch accepted: " + name);
    spec = nlohmann::json::parse(definition);
    spec["source"] = {{"changed_source", "t"}};
    refuses([&] { validate_physics_definition(*model, spec.dump()); },
            "source mismatch accepted");
    spec = nlohmann::json::parse(definition);
    spec["conserved"] = {"different_field"};
    refuses([&] { validate_physics_definition(*model, spec.dump()); },
            "field semantics mismatch accepted");
  }
}

void restart(int nz) {
  using namespace alouette;
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  auto model = generated::make_model("spinodal_ch");
  const std::string definition = canonical_physics_definition(model->physics_definition());
  auto altered = nlohmann::json::parse(definition);
  altered["parameters"]["kappa"] = 123.0;
  const std::string wrong = canonical_physics_definition(altered.dump());
  const std::string path = "identity_" + std::to_string(size) + "_" +
                           std::to_string(nz) + ".h5";
  SpectralGrid grid(16, 12, nz, 8.0, 6.0, 2.0);
  StabilizedSemiImplicit solver(grid, *model, 0.01);
  std::fill_n(solver.field(0).host_data(), solver.field(0).size(), 0.2);
  solver.step();
  solver.save_checkpoint(path);
  StabilizedSemiImplicit restored(grid, *model, 0.01);
  restored.load_checkpoint(path);
  require(solver.time() == restored.time(), "restart clock differs");
  require(std::memcmp(solver.field(0).data(), restored.field(0).data(),
                      solver.field(0).size() * sizeof(double)) == 0,
          "restart bytes differ");
  std::vector<double> before(restored.field(0).data(),
                             restored.field(0).data() + restored.field(0).size());
  const double time_before = restored.time();
  const auto unchanged = [&] {
    require(restored.time() == time_before, "refusal changed clock");
    require(std::memcmp(before.data(), restored.field(0).data(),
                        before.size() * sizeof(double)) == 0,
            "refusal changed field bytes");
  };
  std::vector<Field<double>*> destinations{&restored.field(0)};
  refuses([&] {
    read_checkpoint(path, output_grid(restored.grid()), destinations,
                    model->name(), Runtime::mpi_comm(), rank == size - 1 ? wrong : definition);
  }, "one-rank identity mismatch accepted");
  unchanged();

  const std::vector<NamedField> fields{{"u0", &solver.field(0)}};
  // Same name, shape and clock; only compiled physics differs.
  write_checkpoint(path, output_grid(solver.grid()), fields, solver.time(),
                   model->name(), Runtime::mpi_comm(), wrong);
  refuses([&] { restored.load_checkpoint(path); }, "wrong physics accepted");
  unchanged();
  // Low-level callers can mark a checkpoint unverified. Generated solvers
  // refuse it rather than quietly falling back to the old name-only check.
  write_checkpoint(path, output_grid(solver.grid()), fields, solver.time(),
                   model->name(), Runtime::mpi_comm());
  refuses([&] { restored.load_checkpoint(path); }, "unverified physics accepted");
  unchanged();
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    H5Handle file(H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose);
    H5Handle attr(H5Aopen(file.get(), "format_version", H5P_DEFAULT), H5Aclose);
    const int legacy_version = 2;
    require(H5Awrite(attr.get(), H5T_NATIVE_INT, &legacy_version) >= 0,
            "cannot write legacy version");
    require(H5Adelete(file.get(), "physics_definition") >= 0,
            "cannot remove legacy identity");
  }
  MPI_Barrier(MPI_COMM_WORLD);
  refuses([&] { restored.load_checkpoint(path); }, "legacy physics accepted");
  unchanged();
  // Explicit low-level opt-out still reads old HDF5 files for inspection or
  // migration; the generated solver never makes this unverified choice.
  const auto legacy = read_checkpoint(path, output_grid(restored.grid()),
      destinations, model->name(), Runtime::mpi_comm());
  require(legacy.physics_definition.empty(), "legacy identity invented");
}
}  // namespace

/**
 * \brief Run declaration and restart identity checks, aborting peers on failure.
 * \param argc Argument count forwarded to runtime initialization.
 * \param argv Arguments forwarded to runtime initialization.
 * \return Zero after all checks pass.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  try {
    declarations();
    restart(1);  // 2D first
    restart(4);
    std::cout << "PASS physics identity (declarations, 2D/3D restart, collective refusal)\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  alouette::Runtime::finalize();
}
