// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_handwritten_identity.cxx
 * \brief Runtime coefficient, formulation and affine-map checkpoint identity gates.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/models/FissionGas.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>
#include <nlohmann/json.hpp>

#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {
using namespace alouette;
void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

void seed(StabilizedSemiImplicit& solver, double offset) {
  for (int a = 0; a < solver.nFields(); ++a) {
    auto& f = solver.field(a);
    for (std::size_t i = 0; i < f.size(); ++i) {
      f.hostData()[i] = offset + a + 0.001 * i;
    }
  }
  solver.setTime(offset);
}

std::vector<std::vector<double>> snapshot(const StabilizedSemiImplicit& solver) {
  std::vector<std::vector<double>> result;
  for (int a = 0; a < solver.nFields(); ++a) {
    const auto& f = solver.field(a);
    result.emplace_back(f.hostData(), f.hostData() + f.size());
  }
  return result;
}

void unchanged(const StabilizedSemiImplicit& solver,
               const std::vector<std::vector<double>>& before, double time) {
  require(solver.time() == time, "refusal changed clock");
  for (int a = 0; a < solver.nFields(); ++a) {
    require(std::memcmp(solver.field(a).hostData(), before[a].data(),
        before[a].size() * sizeof(double)) == 0, "field bytes differ");
  }
}

void refuses(StabilizedSemiImplicit& solver, const std::string& path,
             const std::string& message, bool save = false) {
  const auto before = snapshot(solver);
  const double time = solver.time();
  bool failed = false;
  try {
    if (save) solver.saveCheckpoint(path);
    else solver.loadCheckpoint(path);
  } catch (const std::exception& error) {
    failed = true;
    require(std::string(error.what()).find(message) != std::string::npos,
            "unexpected refusal: " + std::string(error.what()));
  }
  require(failed, "missing refusal: " + message);
  unchanged(solver, before, time);
}

void mismatch(const SpectralGrid& grid, const Model& baseline,
              const Model& other, const std::string& path) {
  require(baseline.physicsDefinition() != other.physicsDefinition(),
          "changed coefficient/formulation omitted");
  StabilizedSemiImplicit source(grid, baseline, 0.01);
  seed(source, 0.2);
  source.saveCheckpoint(path);
  StabilizedSemiImplicit target(grid, other, 0.01);
  seed(target, 0.7);
  refuses(target, path, "physics");
}

template<class ModelType, class Params>
void coefficientSweep(const SpectralGrid& grid, const Params& params,
                       const std::vector<double Params::*>& members,
                       const std::string& path) {
  ModelType model(params);
  StabilizedSemiImplicit source(grid, model, 0.01);
  seed(source, 0.2);
  source.saveCheckpoint(path);
  ModelType same(params);
  StabilizedSemiImplicit target(grid, same, 0.01);
  seed(target, 0.7);
  const auto info = target.loadCheckpoint(path, {});
  require(!info.physics_definition.empty(), "handwritten checkpoint lacks identity");
  unchanged(target, snapshot(source), source.time());
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  for (auto member : members) {
    auto changed = params;
    // Last rank only: both a read mismatch and a throwing identity query must
    // coordinate before any subsequent collective.
    if (rank == size - 1) changed.*member = (params.*member) * 1.01 + 0.001;
    ModelType other(changed);
    StabilizedSemiImplicit mismatch(grid, other, 0.01);
    seed(mismatch, 0.7);
    refuses(mismatch, path, "physics");
    if (size > 1) refuses(mismatch, path, "differs between ranks", true);
  }
  // Rejected writes must not replace the last good checkpoint.
  target.loadCheckpoint(path);
  unchanged(target, snapshot(source), source.time());

  // Explicit low-level fixture with verified numerics but missing physics.
  std::vector<NamedField> fields;
  for (int a = 0; a < source.nFields(); ++a) {
    fields.push_back({"u" + std::to_string(a), &source.field(a)});
  }
  writeCheckpoint(path, outputGrid(source.grid()), fields, source.time(),
      model.name(), Runtime::mpiComm(), {}, source.integrationMetadata());
  refuses(target, path, "physics");
}

void run(int nz) {
  SpectralGrid grid(16, 12, nz, 8.0, 6.0, 2.0);
  const auto suffix = std::to_string(nz) + ".h5";
  coefficientSweep<ThermalPhaseField>(grid, ThermalPhaseFieldParams{}, {
      &ThermalPhaseFieldParams::alpha_alpha, &ThermalPhaseFieldParams::alpha_beta,
      &ThermalPhaseFieldParams::latent, &ThermalPhaseFieldParams::melting,
      &ThermalPhaseFieldParams::cp, &ThermalPhaseFieldParams::W,
      &ThermalPhaseFieldParams::kappa, &ThermalPhaseFieldParams::L_phi,
      &ThermalPhaseFieldParams::stabilization}, "thermal_identity_" + suffix);
  auto fg = FissionGas::kimParameters(2);
  coefficientSweep<FissionGas>(grid, fg, {
      &FissionGasParams::barrier_coeff, &FissionGasParams::kappa,
      &FissionGasParams::mobility, &FissionGasParams::stabilization,
      &FissionGasParams::atomic_volume, &FissionGasParams::diffusivity_gas,
      &FissionGasParams::diffusivity_vacancy,
      &FissionGasParams::reference_diffusivity_gas,
      &FissionGasParams::reference_diffusivity_vacancy,
      &FissionGasParams::production_gas, &FissionGasParams::production_vacancy},
      "fission_identity_" + suffix);
  FissionGas baseline(fg);
  for (auto species : {&FissionGasParams::gas, &FissionGasParams::vacancy}) {
    for (auto member : {&FissionGasSpecies::curvature_matrix,
                        &FissionGasSpecies::curvature_bubble,
                        &FissionGasSpecies::equilibrium_matrix,
                        &FissionGasSpecies::equilibrium_bubble}) {
      auto changed = fg;
      (changed.*species).*member += 0.001;
      // Large curvatures need a representable perturbation.
      (changed.*species).*member *= 1.01;
      mismatch(grid, baseline, FissionGas(changed), "species_identity_" + suffix);
    }
  }
  auto changed = fg;
  changed.interaction[1] *= 1.01;
  changed.interaction[fg.phases] = changed.interaction[1];
  mismatch(grid, baseline, FissionGas(changed), "table_identity_" + suffix);
  require(FissionGas(FissionGas::kimParameters(1)).physicsDefinition() !=
          baseline.physicsDefinition(), "phase count omitted");
}

void affine() {
  SpectralGrid grid(16, 12, 8.0, 6.0);
  const std::string path = "affine_identity.h5";
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  // Fixture checkpoint for the refusal checks below; the refusal messages
  // under test are raised while computing the loading model's physics
  // identity, so the fixture content itself is irrelevant.
  {
    FissionGas fixture_model(FissionGas::kimParameters(1));
    StabilizedSemiImplicit fixture(grid, fixture_model, 0.01);
    seed(fixture, 0.2);
    fixture.saveCheckpoint(path);
  }

  auto fg = FissionGas::kimParameters(1);
  if (rank == size - 1) {
    fg.manufactured_source = [](int, double, double, double, double, double&) {
      return false;
    };
  }
  FissionGas callback(fg);
  StabilizedSemiImplicit manufactured(grid, callback, 0.01);
  refuses(manufactured, path, "manufactured_source", true);
  refuses(manufactured, path, "manufactured_source");

  ThermalPhaseFieldParams thermal;
  thermal.W = std::numeric_limits<double>::quiet_NaN();
  bool ctor_refused = false;
  try {
    ThermalPhaseField bad_ctor(thermal);
  } catch (const std::invalid_argument&) {
    ctor_refused = true;
  }
  require(ctor_refused, "ThermalPhaseField accepted non-finite W");

  class BadIdentityThermal : public ThermalPhaseField {
   public:
    BadIdentityThermal(int rank, int size) : rank_(rank), size_(size) {}
    std::string physicsDefinition() const override {
      if (rank_ == size_ - 1) {
        throw std::invalid_argument("non-finite coefficient");
      }
      return ThermalPhaseField::physicsDefinition();
    }

   private:
    int rank_;
    int size_;
  };
  BadIdentityThermal invalid(rank, size);
  StabilizedSemiImplicit invalid_solver(grid, invalid, 0.01);
  refuses(invalid_solver, path, "non-finite coefficient", true);
}

void crossRankCheckpoint(const std::string& mode, const std::string& path) {
  // Cross-decomposition checkpoint restart with a retained handwritten model:
  // the file is written at one rank count and read back at another. Field
  // values are defined by GLOBAL indices, so any rank decomposition produces
  // the same global pattern; a correct restart reproduces it exactly.
  ThermalPhaseField model(ThermalPhaseFieldParams{});
  SpectralGrid grid(16, 12, 8.0, 6.0);
  StabilizedSemiImplicit solver(grid, model, 0.01);
  for (int a = 0; a < solver.nFields(); ++a) {
    auto& f = solver.field(a);
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = 0; i < f.extent(0); ++i) {
        f.host(i, j, 0) = 2.0 + a + 0.001 * (i + 16 * (j + solver.localY0()));
      }
    }
  }
  solver.setTime(0.25);
  if (mode == "write") {
    solver.saveCheckpoint(path);
  } else {
    const auto expected = snapshot(solver);
    seed(solver, 0.7);
    solver.loadCheckpoint(path);
    unchanged(solver, expected, 0.25);
  }
}

}  // namespace

/** \brief Run 2D then 3D identity checks and affine/callback refusals.
 * \param argc Runtime argument count.
 * \param argv Runtime arguments.
 * \return Zero on success; abort all peers on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  try {
    if (argc == 3) {
      crossRankCheckpoint(argv[1], argv[2]);
    } else {
      run(1);
      run(4);
      affine();
    }
    std::cout << "PASS handwritten physics identity\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  alouette::Runtime::finalize();
}
