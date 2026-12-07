// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_handwritten_identity.cxx
 * \brief Runtime coefficient, formulation and affine-map checkpoint identity gates.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/models/FissionGas.h"
#include "alouette/models/PoreMigration.h"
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
  for (int a = 0; a < solver.n_fields(); ++a) {
    auto& f = solver.field(a);
    for (std::size_t i = 0; i < f.size(); ++i) {
      f.host_data()[i] = offset + a + 0.001 * i;
    }
  }
  solver.set_time(offset);
}

std::vector<std::vector<double>> snapshot(const StabilizedSemiImplicit& solver) {
  std::vector<std::vector<double>> result;
  for (int a = 0; a < solver.n_fields(); ++a) {
    const auto& f = solver.field(a);
    result.emplace_back(f.host_data(), f.host_data() + f.size());
  }
  return result;
}

void unchanged(const StabilizedSemiImplicit& solver,
               const std::vector<std::vector<double>>& before, double time) {
  require(solver.time() == time, "refusal changed clock");
  for (int a = 0; a < solver.n_fields(); ++a) {
    require(std::memcmp(solver.field(a).host_data(), before[a].data(),
        before[a].size() * sizeof(double)) == 0, "field bytes differ");
  }
}

void refuses(StabilizedSemiImplicit& solver, const std::string& path,
             const std::string& message, bool save = false) {
  const auto before = snapshot(solver);
  const double time = solver.time();
  bool failed = false;
  try {
    if (save) solver.save_checkpoint(path);
    else solver.load_checkpoint(path);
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
  require(baseline.physics_definition() != other.physics_definition(),
          "changed coefficient/formulation omitted");
  StabilizedSemiImplicit source(grid, baseline, 0.01);
  seed(source, 0.2);
  source.save_checkpoint(path);
  StabilizedSemiImplicit target(grid, other, 0.01);
  seed(target, 0.7);
  refuses(target, path, "physics");
}

template<class ModelType, class Params>
void coefficient_sweep(const SpectralGrid& grid, const Params& params,
                       const std::vector<double Params::*>& members,
                       const std::string& path) {
  ModelType model(params);
  StabilizedSemiImplicit source(grid, model, 0.01);
  seed(source, 0.2);
  source.save_checkpoint(path);
  ModelType same(params);
  StabilizedSemiImplicit target(grid, same, 0.01);
  seed(target, 0.7);
  const auto info = target.load_checkpoint(path, {});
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
  target.load_checkpoint(path);
  unchanged(target, snapshot(source), source.time());

  // Explicit low-level fixture with verified numerics but missing physics.
  std::vector<NamedField> fields;
  for (int a = 0; a < source.n_fields(); ++a) {
    fields.push_back({"u" + std::to_string(a), &source.field(a)});
  }
  write_checkpoint(path, output_grid(source.grid()), fields, source.time(),
      model.name(), Runtime::mpi_comm(), {}, source.integration_metadata());
  refuses(target, path, "physics");
}

void run(int nz) {
  SpectralGrid grid(16, 12, nz, 8.0, 6.0, 2.0);
  const auto suffix = std::to_string(nz) + ".h5";
  coefficient_sweep<ThermalPhaseField>(grid, ThermalPhaseFieldParams{}, {
      &ThermalPhaseFieldParams::alpha_alpha, &ThermalPhaseFieldParams::alpha_beta,
      &ThermalPhaseFieldParams::latent, &ThermalPhaseFieldParams::melting,
      &ThermalPhaseFieldParams::cp, &ThermalPhaseFieldParams::W,
      &ThermalPhaseFieldParams::kappa, &ThermalPhaseFieldParams::L_phi,
      &ThermalPhaseFieldParams::stabilization}, "thermal_identity_" + suffix);
  auto fg = FissionGas::kim_parameters(2);
  coefficient_sweep<FissionGas>(grid, fg, {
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
  require(FissionGas(FissionGas::kim_parameters(1)).physics_definition() !=
          baseline.physics_definition(), "phase count omitted");

  auto pore = PoreMigration::nondim_parameters();
  coefficient_sweep<PoreMigration>(grid, pore, {
      &PoreMigrationParams::gas_constant, &PoreMigrationParams::avogadro,
      &PoreMigrationParams::planck, &PoreMigrationParams::molar_mass_uo2,
      &PoreMigrationParams::thickness, &PoreMigrationParams::sigma,
      &PoreMigrationParams::mobility, &PoreMigrationParams::stabilization,
      &PoreMigrationParams::diffusivity_vapor, &PoreMigrationParams::xi,
      &PoreMigrationParams::curvature_ratio, &PoreMigrationParams::rhos,
      &PoreMigrationParams::rhos_tilde, &PoreMigrationParams::p0,
      &PoreMigrationParams::evap_enthalpy, &PoreMigrationParams::kappa_s,
      &PoreMigrationParams::kappa_g, &PoreMigrationParams::cp_s,
      &PoreMigrationParams::cp_g}, "pore_identity_" + suffix);
  PoreMigration frozen(pore);
  auto periodic = pore;
  periodic.evolve_temperature = true;
  mismatch(grid, frozen, PoreMigration(periodic), "formulation_identity_" + suffix);
  auto profile = pore;
  profile.temp_ref *= 1.1;
  profile.grad_temp *= 1.1;
  require(PoreMigration(profile).physics_definition() == frozen.physics_definition(),
          "initial profile polluted restart identity");
  profile = pore;
  profile.reference_diffusivity_rho = frozen.reference_diffusivity_rho();
  profile.reference_diffusivity_T = frozen.reference_diffusivity_T();
  require(PoreMigration(profile).physics_definition() == frozen.physics_definition(),
          "automatic split not resolved");
  for (auto member : {&PoreMigrationParams::reference_diffusivity_rho,
                      &PoreMigrationParams::reference_diffusivity_T}) {
    auto split = profile;
    split.*member += 0.1;
    mismatch(grid, frozen, PoreMigration(split), "split_identity_" + suffix);
  }
  for (int order : {1, 3}) {
    profile.q_order = order;
    mismatch(grid, frozen, PoreMigration(profile), "q_identity_" + suffix);
  }
}

void affine() {
  auto p = PoreMigration::nondim_parameters();
  p.evolve_temperature = true;
  p.imposed_gradient = 0.1;
  PoreMigration model(p);
  SpectralGrid grid(16, 12, 8.0, 6.0);
  StabilizedSemiImplicit source(grid, model, 0.01);
  PoreGeometryLayout layout{0.0, grid.dy, grid.Ly, source.local_y0(),
                            source.field(0).extent(1)};
  model.set_geometry(layout);
  seed(source, 0.2);
  const std::string path = "affine_identity.h5";
  source.save_checkpoint(path);
  auto changed_gradient = p;
  changed_gradient.imposed_gradient *= 1.1;
  PoreMigration other_gradient(changed_gradient);
  other_gradient.set_geometry(layout);
  mismatch(grid, model, other_gradient, "gradient_identity.h5");
  const auto spec = nlohmann::json::parse(model.physics_definition());
  require(spec["affine_geometry"].size() == 3 &&
          !spec["affine_geometry"].contains("local_y0"), "partition leaked into identity");
  for (auto member : {&PoreGeometryLayout::origin_y, &PoreGeometryLayout::dy,
                      &PoreGeometryLayout::ly}) {
    auto different = layout;
    different.*member += 0.1;
    PoreMigration other(p);
    other.set_geometry(different);
    StabilizedSemiImplicit target(grid, other, 0.01);
    refuses(target, path, "physics");
  }
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  PoreMigration missing(p);
  if (rank != size - 1) missing.set_geometry(layout);
  StabilizedSemiImplicit target(grid, missing, 0.01);
  refuses(target, path, "affine geometry");
  refuses(target, path, "affine geometry", true);
  source.load_checkpoint(path);  // failed write preserved checkpoint

  auto fg = FissionGas::kim_parameters(1);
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
    std::string physics_definition() const override {
      if (rank_ == size_ - 1) {
        throw std::invalid_argument("non-finite coefficient");
      }
      return ThermalPhaseField::physics_definition();
    }

   private:
    int rank_;
    int size_;
  };
  BadIdentityThermal invalid(rank, size);
  StabilizedSemiImplicit invalid_solver(grid, invalid, 0.01);
  refuses(invalid_solver, path, "non-finite coefficient", true);
}

void affine_cross_rank(const std::string& mode, const std::string& path) {
  auto p = PoreMigration::nondim_parameters();
  p.evolve_temperature = true;
  p.imposed_gradient = 0.1;
  PoreMigration model(p);
  SpectralGrid grid(16, 12, 8.0, 6.0);
  StabilizedSemiImplicit solver(grid, model, 0.01);
  model.set_geometry({0.2, grid.dy, grid.Ly, solver.local_y0(),
                      solver.field(0).extent(1)});
  for (int a = 0; a < solver.n_fields(); ++a) {
    auto& f = solver.field(a);
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = 0; i < f.extent(0); ++i) {
        f.host(i, j, 0) = 2.0 + a + 0.001 * (i + 16 * (j + solver.local_y0()));
      }
    }
  }
  solver.set_time(0.25);
  if (mode == "write") {
    solver.save_checkpoint(path);
  } else {
    const auto expected = snapshot(solver);
    seed(solver, 0.7);
    solver.load_checkpoint(path);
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
      affine_cross_rank(argv[1], argv[2]);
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
