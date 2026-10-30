// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_fission_gas_checkpoint.cxx
 * \brief Stage 5, gate `fission_gas.checkpoint` (docs/DESIGN_STAGE5_MULTID.md):
 *        the checkpoint/restart of the FIVE-field hand-written model.
 * \author Tommaso Barani
 *
 * The generic checkpoint is field-count-agnostic and model-name-checked, but
 * nothing had exercised it with a five-field model before this gate. The
 * gate runs np = 1, on the 2D grid and on the rank-invariance 3D grid:
 *
 *   run 10 steps, save A; from the same IC run 20 steps; from the same IC
 *   load the 10-step state and run 10 more. The single-step scheme restarts
 *   exactly, so the restarted run must equal the straight 20-step run BIT
 *   FOR BIT (a memcmp of every field, not a tolerance).
 *
 * The write-np1/read-np>1 direction is the rank-invariance gate's anchor
 * (the anchor is written at np = 1 and loaded at np = 2 and 4 with all five
 * fields); the reverse direction is the same HDF5 hyperslab code with a
 * different count and is gated generically by `checkpoint.*`.
 */
#include "alouette/core/Runtime.h"
#include "alouette/models/FissionGas.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr int kPhases = 3;
constexpr int kFields = kPhases + 2;
constexpr double kDt = 0.01;

int checks = 0;

void require(bool value, const char* name) {
  ++checks;
  if (!value) throw std::runtime_error(name);
}

alouette::FissionGasParams pinned_parameters() {
  alouette::FissionGasParams p;
  p.phases = kPhases;
  p.barrier_coeff = 1.0;
  p.kappa = 1.0;
  p.interaction = {0.0, 0.922, 0.922, 0.922, 0.0, 1.5, 0.922, 1.5, 0.0};
  p.mobility = 1.0;
  p.stabilization = 0.0;
  p.atomic_volume = 1.0;
  p.gas = {1.0, 4.0, 0.0, 0.5};
  p.vacancy = {1.0, 4.0, 0.0, 0.5};
  p.diffusivity_gas = 1.0;
  p.diffusivity_vacancy = 1.0;
  p.reference_diffusivity_gas = 1.0;
  p.reference_diffusivity_vacancy = 1.0;
  p.production_gas = 0.0;
  p.production_vacancy = 0.0;
  return p;
}

/// The deterministic IC, a function of the GLOBAL index.
double initial_value(int field, int i, int j, int k, int nx, int ny, int nz) {
  const double x = kTwoPi * static_cast<double>(i) / static_cast<double>(nx);
  const double y = kTwoPi * static_cast<double>(j) / static_cast<double>(ny);
  const double z = kTwoPi * static_cast<double>(k) / static_cast<double>(nz);
  switch (field) {
    case 0:
      return 0.30 + 0.10 * std::cos(x) * std::sin(y) + 0.03 * std::cos(z);
    case 1:
      return 0.40 + 0.08 * std::cos(y) + 0.04 * std::sin(2.0 * x);
    case 2:
      return 0.35 + 0.06 * std::sin(x + y) + 0.03 * std::sin(z);
    case 3:
      return 0.20 + 0.05 * std::cos(x) * std::cos(y) * std::cos(z);
    default:
      return 0.25 + 0.05 * std::sin(y + z);
  }
}

void init_ic(alouette::StabilizedSemiImplicit& solver, int nx, int ny, int nz) {
  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const int z0 = solver.local_z0();
  for (int a = 0; a < kFields; ++a) {
    alouette::Field<double>& f = solver.field(a);
    for (int k = 0; k < f.extent(2); ++k)
      for (int j = 0; j < f.extent(1); ++j)
        for (int i = 0; i < f.extent(0); ++i)
          f.host(i, j, k) =
              initial_value(a, x0 + i, y0 + j, z0 + k, nx, ny, nz);
  }
}

/// The gate leg on one grid: 10 steps + save, against 20 straight and
/// 10+load+10, bit for bit.
void checkpoint_leg(const alouette::SpectralGrid& grid,
                    const std::filesystem::path& dir, const char* label) {
  const alouette::FissionGas model(pinned_parameters());
  const std::filesystem::path ckpt = dir / (std::string(label) + ".h5");

  alouette::StabilizedSemiImplicit saved(grid, model, kDt);
  init_ic(saved, grid.Nx, grid.Ny, grid.Nz);
  for (int s = 0; s < 10; ++s) saved.step();
  saved.save_checkpoint(ckpt.string());

  alouette::StabilizedSemiImplicit straight(grid, model, kDt);
  init_ic(straight, grid.Nx, grid.Ny, grid.Nz);
  for (int s = 0; s < 20; ++s) straight.step();

  alouette::StabilizedSemiImplicit restarted(grid, model, kDt);
  init_ic(restarted, grid.Nx, grid.Ny, grid.Nz);
  restarted.load_checkpoint(ckpt.string());
  for (int s = 0; s < 10; ++s) restarted.step();

  require(restarted.time() == straight.time(),
          "the restarted clock equals the straight run's");
  for (int a = 0; a < kFields; ++a) {
    const alouette::Field<double>& fa = straight.field(a);
    const alouette::Field<double>& fb = restarted.field(a);
    const std::size_t bytes = static_cast<std::size_t>(fa.extent(0)) *
                              static_cast<std::size_t>(fa.extent(1)) *
                              static_cast<std::size_t>(fa.extent(2)) *
                              sizeof(double);
    require(std::memcmp(fa.host_data(), fb.host_data(), bytes) == 0,
            (std::string(label) + ": field " + std::to_string(a) +
             " must be bit-identical after the restart")
                .c_str());
  }
  // The Lyapunov is a global reduction of the same fields, so it agrees too.
  require(restarted.lyapunov() == straight.lyapunov(),
          "the restarted Lyapunov is bit-identical");
  std::printf("GOLD fission_gas.checkpoint_%s lyapunov=%a\n", label,
              straight.lyapunov());
}

}  // namespace

/**
 * \brief The stage-5 checkpoint gate, np = 1.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 when every check passed; 1 on the first failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  try {
    int size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 1) {
      throw std::runtime_error("fission_gas.checkpoint runs at np = 1");
    }
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "alouette_fg_checkpoint";
    std::filesystem::create_directories(dir);

    const alouette::SpectralGrid grid2d(32, 32, kTwoPi, kTwoPi);
    checkpoint_leg(grid2d, dir, "2d");
    const alouette::SpectralGrid grid3d(32, 32, 4, kTwoPi, kTwoPi, kTwoPi);
    checkpoint_leg(grid3d, dir, "3d");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_fission_gas_checkpoint: %s\n", e.what());
    alouette::Runtime::finalize();
    return 1;
  }
  std::cout << "PASS: fission_gas.checkpoint (" << checks << " checks)"
            << std::endl;
  alouette::Runtime::finalize();
  return 0;
}
