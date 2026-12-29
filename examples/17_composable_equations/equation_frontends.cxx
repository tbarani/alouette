// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file
 * \brief Direct builders for the serial heat and driven frontend comparison.
 * \author Tommaso Barani
 */
#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Runtime.h"
#include "alouette/equations/Recipes.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <iostream>
#include <numbers>
#include <string>

namespace {
/** \brief Solve the two examples and emit all fields in x-fastest order.
 *  \param driven Select the open Cahn-Hilliard equation instead of heat.
 *  \param exec Execution space used by the solver.
 *  \return Canonical definition and five snapshots.
 */
nlohmann::json solve(bool driven, alouette::ExecutionKind exec) {
  using namespace alouette;
  EquationSystem system(driven ? "driven" : "heat");
  if (driven) {
    system.setParameter("rate", 0.02)
        .addField("c", FieldLayout::Conserved, 0.0, 0.15)
        .addInput("T", FieldLayout::Nonconserved)
        .addBulkEnergy(doubleWellSymmetric("f_c", "c", 1.0))
        .addEquation(cahnHilliard("c", 0.6, 0.15, "f_c").add(reaction("rate*(T-c)")));
  } else {
    system.addField("u", FieldLayout::Conserved)
        .addEquation(Equation("u").add(selfDiffusion(0.4)));
  }
  auto model = assembleSpectral(system);
  constexpr int n = 16;
  SpectralGrid grid(n, n, n, n);
  StabilizedSemiImplicit solver(grid, *model, 0.01, Runtime::mpiComm(), FftKind::R2C, exec);
  auto initial = solver.stageHostState();
  const int slot = model->fieldSlot(driven ? "c" : "u");
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      initial[slot].host(i, j) = 0.2 + 0.1 * std::cos(2 * std::numbers::pi * i / n);
      if (driven) {
        initial[model->fieldSlot("T")].host(i, j) = 0.8;
      }
    }
  }
  solver.restoreHostState(initial, 0.0, "", {}, {});
  nlohmann::json result = {{"physics", nlohmann::json::parse(model->physicsDefinition())}};
  result["execution"] = solver.execution() == ExecutionKind::Device ? "device" : "host";
  result["transport"] = solver.cudaTransport() == DeviceTransport::Aware ? "aware" : "staged";
  for (int step = 0; step <= 4; ++step) {
    if (step > 0) {
      solver.step();
    }
    const auto state = solver.stageHostState();
    nlohmann::json frame;
    for (const auto& field : model->resolvedSystem().slotToName()) {
      const auto& values = state[model->fieldSlot(field)];
      for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
          frame[field].push_back(values.host(i, j));
        }
      }
    }
    result["frames"].push_back(frame);
  }
  return result;
}
}  // namespace

/**
 * \brief Run the composable equations example on Host or optional Device mode.
 * \param argc Argument count.
 * \param argv Argument vector; optional single argument selects `"device"`.
 * \return Zero on success.
 */
int main(int argc, char** argv) {
  using namespace alouette;
  ExecutionKind exec = ExecutionKind::Host;
  if (argc == 2) {
    const std::string mode = argv[1];
    if (mode == "device") {
      exec = ExecutionKind::Device;
    } else if (mode != "host") {
      std::cerr << "Usage: equation_frontends [host|device]\n";
      return 1;
    }
  } else if (argc > 2) {
    std::cerr << "Usage: equation_frontends [host|device]\n";
    return 1;
  }

  bool mpi_owned = false;
  bool runtime_up = false;
  int status = 0;
  try {
    if (exec == ExecutionKind::Device) {
      int mpi_init = 0;
      MPI_Initialized(&mpi_init);
      if (mpi_init == 0) {
        MPI_Init(&argc, &argv);
        mpi_owned = true;
      }
      Runtime::configureDevice(Runtime::mpiComm());
    }
    Runtime::init(argc, argv);
    runtime_up = true;

    int ranks = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (ranks != 1) {
      throw std::invalid_argument("Run this comparison on one rank");
    }
    nlohmann::json output;
    output["heat"] = solve(false, exec);
    output["driven"] = solve(true, exec);
    std::cout << output.dump() << '\n';
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    status = 1;
  }
  if (runtime_up) {
    Runtime::finalize();
  }
  if (mpi_owned) {
    int mpi_done = 0;
    MPI_Finalized(&mpi_done);
    if (mpi_done == 0) {
      MPI_Finalize();
    }
  }
  return status;
}
