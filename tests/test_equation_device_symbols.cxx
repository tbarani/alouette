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

template <class Exception, class Fn>
void requireThrows(Fn call, const std::string& expected,
                   const std::string& label) {
  try {
    call();
  } catch (const Exception& error) {
    if (expected.empty() ||
        std::string(error.what()).find(expected) != std::string::npos) {
      return;
    }
    throw std::runtime_error(label + ": unexpected error: " + error.what());
  }
  throw std::runtime_error(label + ": expected exception was not thrown");
}

void checkContractsAndDerived(const alouette::SpectralGrid& grid,
                              const alouette::detail::DeviceThermodynamics& non_gp_hooks,
                              const alouette::SpectralModel& gp_model,
                              const alouette::detail::DeviceThermodynamics& gp_hooks,
                              const alouette::detail::DeviceThermodynamics& multi_hooks) {
  using namespace alouette;
  constexpr auto device = FieldResidency::Device;
  if (non_gp_hooks.can_fail_locally) {
    throw std::runtime_error("non-GP model must report can_fail_locally=false");
  }
  if (!gp_hooks.can_fail_locally) {
    throw std::runtime_error("GP model must report can_fail_locally=true");
  }
  if (multi_hooks.can_fail_locally) {
    throw std::runtime_error("multi-group non-GP model must report can_fail_locally=false");
  }

  Field<double> q_dev("q_dev", 3, 1, 1, device);
  Field<double> q_host("q_host", 3, 1, 1);
  Spectrum l_dev("l_dev", 3, 1, 1, device), p_dev("p_dev", 3, 1, 1, device);
  Spectrum l_host("l_host", 3, 1, 1), p_host("p_host", 3, 1, 1);
  const int comp = gp_model.fieldSlot("c");
  const int phi = gp_model.fieldSlot("phi");

  // Symbol aliasing and bad residency.
  requireThrows<std::invalid_argument>(
      [&] { gp_hooks.symbols(gp_hooks.parameters.get(), comp, q_dev, l_dev, l_dev); },
      "alias", "symbol L==P aliasing");
  requireThrows<std::logic_error>(
      [&] { gp_hooks.symbols(gp_hooks.parameters.get(), comp, q_host, l_dev, p_dev); },
      "", "host k2 passed to device symbols");
  requireThrows<std::logic_error>(
      [&] { gp_hooks.symbols(gp_hooks.parameters.get(), comp, q_dev, l_host, p_dev); },
      "", "host L passed to device symbols");
  requireThrows<std::logic_error>(
      [&] { gp_hooks.symbols(gp_hooks.parameters.get(), comp, q_dev, l_dev, p_host); },
      "", "host P passed to device symbols");

  Field<double> phi_host("phi_host", grid.Nx, grid.Ny, grid.Nz);
  Field<double> c_host("c_host", grid.Nx, grid.Ny, grid.Nz);
  Field<double> n0_host("n0_host", grid.Nx, grid.Ny, grid.Nz);
  Field<double> n1_host("n1_host", grid.Nx, grid.Ny, grid.Nz);
  Field<double> out_host("out_host", grid.Nx, grid.Ny, grid.Nz);
  for (int j = 0; j < grid.Ny; ++j) {
    for (int i = 0; i < grid.Nx; ++i) {
      const double x = static_cast<double>(i) / static_cast<double>(grid.Nx);
      const double y = static_cast<double>(j) / static_cast<double>(grid.Ny);
      phi_host.host(i, j) = 0.25 + 0.5 * std::sin(2.0 * std::numbers::pi * x) *
                                       std::sin(2.0 * std::numbers::pi * x);
      c_host.host(i, j) = 0.3 + 0.35 * y;
    }
  }
  Field<double> phi_dev("phi_dev", grid.Nx, grid.Ny, grid.Nz, device);
  Field<double> c_dev("c_dev", grid.Nx, grid.Ny, grid.Nz, device);
  Field<double> n0_dev("n0_dev", grid.Nx, grid.Ny, grid.Nz, device);
  Field<double> n1_dev("n1_dev", grid.Nx, grid.Ny, grid.Nz, device);
  Field<double> out_dev("out_dev", grid.Nx, grid.Ny, grid.Nz, device);
  phi_dev.copyFrom(phi_host);
  c_dev.copyFrom(c_host);

  ConstFields u_host(2, std::cref(phi_host));
  u_host[phi] = std::cref(phi_host);
  u_host[comp] = std::cref(c_host);
  Fields n_host(2, std::ref(n0_host));
  n_host[phi] = std::ref(n0_host);
  n_host[comp] = std::ref(n1_host);

  ConstFields u_dev(2, std::cref(phi_dev));
  u_dev[phi] = std::cref(phi_dev);
  u_dev[comp] = std::cref(c_dev);
  Fields n_dev(2, std::ref(n0_dev));
  n_dev[phi] = std::ref(n0_dev);
  n_dev[comp] = std::ref(n1_dev);

  // Bad residency across hooks and host model methods.
  requireThrows<std::logic_error>(
      [&] { gp_hooks.density(gp_hooks.parameters.get(), u_host, n_dev); },
      "", "host u passed to device density");
  requireThrows<std::logic_error>(
      [&] { gp_hooks.bulk(gp_hooks.parameters.get(), u_host, out_dev); },
      "", "host u passed to device bulk");
  requireThrows<std::logic_error>(
      [&] { gp_hooks.derivedField("mu", u_host, out_dev); },
      "", "host u passed to device derived");
  requireThrows<std::logic_error>(
      [&] { gp_model.explicitRhs(u_dev, n_host); },
      "", "device u passed to host explicitRhs");
  requireThrows<std::logic_error>(
      [&] { gp_model.bulkDensity(u_dev, out_host); },
      "", "device u passed to host bulkDensity");

  // Active staging lease checks on u and out.
  {
    auto lease = phi_dev.readHost();
    requireThrows<std::logic_error>(
        [&] { gp_hooks.density(gp_hooks.parameters.get(), u_dev, n_dev); },
        "lease", "leased input passed to device density");
    requireThrows<std::logic_error>(
        [&] { gp_hooks.bulk(gp_hooks.parameters.get(), u_dev, out_dev); },
        "lease", "leased input passed to device bulk");
    requireThrows<std::logic_error>(
        [&] { gp_hooks.derivedField("mu", u_dev, out_dev); },
        "lease", "leased input passed to device derived");
  }
  {
    auto lease = n0_dev.editHost();
    requireThrows<std::logic_error>(
        [&] { gp_hooks.density(gp_hooks.parameters.get(), u_dev, n_dev); },
        "lease", "leased output passed to device density");
  }
  {
    auto lease = out_dev.editHost();
    requireThrows<std::logic_error>(
        [&] { gp_hooks.bulk(gp_hooks.parameters.get(), u_dev, out_dev); },
        "lease", "leased output passed to device bulk");
    requireThrows<std::logic_error>(
        [&] { gp_hooks.derivedField("mu", u_dev, out_dev); },
        "lease", "leased output passed to device derived");
  }

  // Input/output aliasing checks.
  Fields n_alias = n_dev;
  n_alias[phi] = std::ref(phi_dev);
  requireThrows<std::invalid_argument>(
      [&] { gp_hooks.density(gp_hooks.parameters.get(), u_dev, n_alias); },
      "alias", "density output aliases input");
  requireThrows<std::invalid_argument>(
      [&] { gp_hooks.bulk(gp_hooks.parameters.get(), u_dev, phi_dev); },
      "alias", "bulk output aliases input");
  requireThrows<std::invalid_argument>(
      [&] { gp_hooks.derivedField("mu", u_dev, phi_dev); },
      "alias", "derived output aliases input");

  // Positive Device derivedField("mu") and absent name with zero H2D/D2H transfers.
  if (gp_hooks.derivedField("absent", u_dev, out_dev)) {
    throw std::runtime_error("derivedField must return false for absent name");
  }
  const bool host_ok = gp_model.derivedField("mu", u_host, out_host);
  if (!host_ok) {
    throw std::runtime_error("host GP model must provide derivedField(\"mu\")");
  }
  const auto before = fieldTransfers();
  const bool dev_ok = gp_hooks.derivedField("mu", u_dev, out_dev);
  const auto after = fieldTransfers();
  if (!dev_ok) {
    throw std::runtime_error("device GP hooks must provide derivedField(\"mu\")");
  }
  if (after.host_to_device_calls != before.host_to_device_calls ||
      after.host_to_device_bytes != before.host_to_device_bytes ||
      after.device_to_host_calls != before.device_to_host_calls ||
      after.device_to_host_bytes != before.device_to_host_bytes) {
    throw std::runtime_error("device derivedField must not perform H2D or D2H transfers");
  }
  Field<double> dev_to_host("dev_to_host", grid.Nx, grid.Ny, grid.Nz);
  dev_to_host.copyFrom(out_dev);
  for (std::size_t i = 0; i < out_host.size(); ++i) {
    const double diff = std::abs(dev_to_host.hostData()[i] - out_host.hostData()[i]);
    if (!(diff < 1e-13)) {
      throw std::runtime_error("device derivedField(\"mu\") differs from host value");
    }
  }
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
  checkContractsAndDerived(grid, hooks, *variable, flux, multi);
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
