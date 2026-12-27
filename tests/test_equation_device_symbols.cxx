// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_equation_device_symbols.cxx
 * \brief Compare assembled Host and Device multipliers with independent mode values.
 * \author Tommaso Barani
 */
#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Recipes.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "assembly/SpectralDeviceHooks.h"
#include "time/DeviceStep.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <numbers>
#include <stdexcept>
#include <string>

namespace {
using Spectrum = alouette::Field<std::complex<double>>;

template <class Fn>
void requireRefusal(Fn call) {
  try {
    call();
  } catch (const std::logic_error& error) {
    if (std::string(error.what()).find("multiple density multiplier groups") != std::string::npos) {
      return;
    }
    throw;
  }
  throw std::runtime_error("single-density access accepted multiple groups");
}

void checkAccumulation(const alouette::SpectralGrid& grid,
                       const alouette::detail::DeviceThermodynamics& hooks) {
  using namespace alouette;
  constexpr auto kind = FftKind::C2C;
  FieldFft plan(kind, {grid.Nx, grid.Ny, grid.Nz}, Runtime::mpiComm(), ExecutionKind::Device,
                CudaTransport::Staged);
  auto ops = detail::makeStepOps(ExecutionKind::Device, grid, hooks, kind, std::move(plan));
  Spectrum src("src", grid.Nx, grid.Ny, grid.Nz, FieldResidency::Device);
  Spectrum dst("dst", grid.Nx, grid.Ny, grid.Nz, FieldResidency::Device);
  const auto stage = [](Spectrum& field, std::complex<double> value) {
    auto edit = field.overwriteHost();
    std::fill(edit.values().begin(), edit.values().end(), value);
    edit.commit();
  };
  const auto check = [&](std::complex<double> expected) {
    auto read = dst.readHost();
    for (const auto value : read.values()) {
      if (value != expected) {
        throw std::runtime_error("incorrect staged group accumulation");
      }
    }
  };
  stage(src, {2.0, -1.0});
  stage(dst, {99.0, 99.0});
  const auto before = fieldTransfers();
  ops->accumulateFilteredScaled(src, dst, false, 2.0, 0.0, true);
  ops->fence();
  if (fieldTransfers().host_to_device_bytes - before.host_to_device_bytes !=
      src.size() * sizeof(std::complex<double>)) {
    throw std::runtime_error("overwrite must upload only the edited source");
  }
  check({4.0, -2.0});
  stage(dst, {3.0, 4.0});
  ops->accumulateFilteredScaled(src, dst, false, -1.0, 0.0, false);
  ops->fence();
  check({1.0, 5.0});
  {
    auto lease = dst.editHost();
    try {
      ops->accumulateFilteredScaled(src, dst, false, 1.0, 0.0, true);
      throw std::runtime_error("active staging lease accepted");
    } catch (const std::logic_error& error) {
      if (std::string(error.what()).find("lease") == std::string::npos) {
        throw;
      }
    }
  }
  check({1.0, 5.0});
}

void checkSymbols() {
  using namespace alouette;
  constexpr double length = 2.0 * std::numbers::pi;
  constexpr auto device = FieldResidency::Device;
  SpectralGrid grid(8, 8, length, length);
  EquationSystem sys("symbols");
  sys.addInput("T", FieldLayout::Nonconserved)
      .addField("u", FieldLayout::Nonconserved)
      .addField("v", FieldLayout::Nonconserved)
      .addField("c", FieldLayout::Conserved, 0.0, 0.5)
      .addBulkEnergy(doubleWellSymmetric("f", "c", 1.0))
      .addEquation(heat("u", 0.25))
      .addEquation(reactionDiffusion("v", 0.25, "T-v"))
      .addEquation(cahnHilliard("c", 2.0, 3.0, 0.5, "f"));
  const auto model = assembleSpectral(sys);
  const auto hooks = detail::deviceAssembledSpectral(*model).value();
  checkAccumulation(grid, hooks);
  Field<double> q("q", 3, 1, 1, device);
  Spectrum linear("L", 3, 1, 1, device), multiplier("P", 3, 1, 1, device);
  Spectrum host("host", 3, 1), result("result", 3, 1);
  {
    auto edit = q.overwriteHost();
    for (int i = 0; i < 3; ++i) {
      edit.values()[i] = i * i;
    }
    edit.commit();
  }
  for (const std::string name : {"T", "u", "v", "c"}) {
    const int slot = model->fieldSlot(name);
    model->nonlinearSymbol(slot, grid, host);
    hooks.symbols(hooks.parameters.get(), slot, q, linear, multiplier);
    result.copyFrom(multiplier);
    for (int i = 0; i < 3; ++i) {
      const double expected = name == "c" ? -1.5 * i * i : (name == "v" ? 1.0 : 0.0);
      if (host.host(i, 0) != expected || result.host(i, 0) != expected) {
        throw std::runtime_error("incorrect multiplier for " + name);
      }
    }
  }
  GrandPotentialParams gp{};
  gp.alpha = {0.8, 0.7, 0.0};
  gp.beta = {1.2, 0.2, 0.0};
  gp.mobility = 0.05;
  gp.alpha_mobility = 0.025;
  const auto variable = assembleSpectral(grandPotential(gp));
  const auto flux = detail::deviceAssembledSpectral(*variable).value();
  const int composition = variable->fieldSlot("c");
  variable->nonlinearSymbol(composition, grid, host);
  flux.symbols(flux.parameters.get(), composition, q, linear, multiplier);
  result.copyFrom(multiplier);
  for (int i = 0; i < 3; ++i) {
    if (host.host(i, 0) != 1.0 || result.host(i, 0) != 1.0) {
      throw std::runtime_error("variable GP composition requires P_c=1 without a density group");
    }
  }
  auto driven = assembleSpectral(EquationSystem("driven")
                                     .addField("c", FieldLayout::Conserved, 0.0, 0.5)
                                     .addBulkEnergy(doubleWellSymmetric("f", "c", 1.0))
                                     .addEquation(cahnHilliard("c", 2.0, 3.0, 0.5, "f")
                                                      .add(reaction("0.25"))));
  const auto multi = detail::deviceAssembledSpectral(*driven).value();
  requireRefusal([&] { driven->nonlinearSymbol(0, grid, host); });
  requireRefusal([&] { multi.symbols(multi.parameters.get(), 0, q, linear, multiplier); });
  requireRefusal([&] { driven->explicitRhs({}, {}); });
  requireRefusal([&] { multi.density(multi.parameters.get(), {}, {}); });
  for (const auto kind : {FftKind::R2C, FftKind::C2C}) {
    StabilizedSemiImplicit solver(grid, *driven, 0.01, nullptr, kind, ExecutionKind::Device);
    solver.step();
    const auto state = solver.stageHostState();
    for (std::size_t i = 0; i < state.front().size(); ++i) {
      if (!(std::abs(state.front().data()[i] - 0.00125) < 1e-13)) {
        throw std::runtime_error("driven CH source did not advance the mean");
      }
    }
  }
}
}  // namespace

/**
 * \brief Run the single-rank Device multiplier checks.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return Zero on success.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int status = 0;
  try {
    checkSymbols();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    status = 1;
  }
  alouette::Runtime::finalize();
  return status;
}
