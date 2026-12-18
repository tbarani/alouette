// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_cuda_thermodynamics.cxx
 * \brief Compare CUDA thermodynamics against independent pointwise formulas.
 * \author Tommaso Barani
 */
#include "DeviceThermodynamics.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/FissionGas.h"
#include "fission_gas_interpolation.h"
#include "fission_gas_thermodynamics.h"
#include "free_energy_gp_fixture.h"
#include "free_energy_m7_unequal.h"
#include "free_energy_registry.h"
#include "test_free_energy_registry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string_view>

namespace alouette::detail {
/// \return The generated companion for the test-only unequal-coefficient fixture.
const CudaThermodynamics* cuda_m7_unequal();
}

namespace alouette::test_generated {
/**
 * \brief Look up device hooks for a test-only generated model.
 * \param model CPU model to match.
 * \return Its CUDA hooks.
 */
detail::CudaThermodynamics cuda_thermodynamics(const Model& model);
}

namespace {
using namespace alouette;
using detail::CudaThermodynamics;
using Complex = std::complex<double>;
using Shape = std::array<int, 3>;
constexpr auto cuda = FieldResidency::Cuda;
constexpr double kTolerance = 2e-13;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
double worst = 0.0;

// The fission-gas device gate's POD packs: one row per pointwise state or
// refusal. They are namespace scope (not function-local) so the Kokkos view
// and lambda spellings stay portable across the CUDA toolchain.
constexpr int kFissionPhases = 3;
constexpr int kFissionWeights = 11;
constexpr int kFissionValid = 3 * kFissionWeights;
constexpr int kFissionRefusals = 6;
constexpr int kFissionRows = kFissionValid + kFissionRefusals;

struct FissionRowInputs {
  double eta[kFissionPhases];
  double gamma[kFissionPhases * kFissionPhases];
  fission_gas::SpeciesParameters gas;
  fission_gas::SpeciesParameters vacancy;
  double barrier;
  double c_gas;
  double c_vacancy;
  double va;
  int count;
  int expect_interpolation;
  int expect_composite;
};

struct FissionRowOutputs {
  int interpolation;
  int composite;
  fission_gas::InterpolationState state;
  fission_gas::CompositeState result;
  double h_interpolation[kFissionPhases];
  double d_interpolation[kFissionPhases];
  double h_composite[kFissionPhases];
  double d_composite[kFissionPhases];
  double force[kFissionPhases];
};

void require(bool ok, std::string_view message) {  if (!ok) throw std::runtime_error(std::string(message));
}

std::unique_ptr<Model> make_any_model(const std::string& name) {
  if (auto model = generated::make_model(name)) return model;
  return test_generated::make_model(name);
}

CudaThermodynamics any_cuda_thermodynamics(const Model& model) {
  try {
    return detail::cuda_thermodynamics(model);
  } catch (const std::invalid_argument&) {
    return test_generated::cuda_thermodynamics(model);
  }
}

std::vector<std::string> all_model_names() {
  auto names = generated::model_names();
  const auto& extra = test_generated::model_names();
  names.insert(names.end(), extra.begin(), extra.end());
  return names;
}

void close(double actual, double expected, std::string_view hook) {
  const auto error = std::abs(actual - expected) / std::max(1.0, std::abs(expected));
  require(error <= kTolerance, hook);
  worst = std::max(worst, error);
}

template <class T>
Field<T> field(const char* name, Shape shape, FieldResidency space = FieldResidency::Host) {
  return {name, shape[0], shape[1], shape[2], space};
}

template <class T>
void prefill(Field<T>& device, Field<T>& host, T value) {
  std::fill_n(host.data(), host.size(), value);
  device.copy_from(host);  // Make the sentinel device-resident before launching.
}

template <class F>
void resident(F run) {
  const auto before = field_transfers();
  run();
  const auto after = field_transfers();
  require(after.host_to_device_calls == before.host_to_device_calls &&
          after.device_to_host_calls == before.device_to_host_calls,
          "CUDA hook copied data through the host");
}

template <class F>
void refuses(F run, std::string_view reason) {
  try {
    run();
  } catch (const std::invalid_argument& error) {
    require(std::string_view(error.what()).find(reason) != std::string_view::npos, error.what());
    return;
  }
  throw std::runtime_error("CUDA thermodynamics accepted invalid input");
}

enum class Case { Spinodal, Grain, Unequal };

double reference(Case test, const std::array<double, 4>& u, std::array<double, 4>& rhs) {
  if (test == Case::Unequal) {
    const auto a = u[0], b = u[1], c = u[2];
    rhs = {-0.25 * (a*a*a + 2*b*c + 2*a*b*b),
           -1.5 * (b + 2*a*c + 2*a*a*b), c*c*c + 2*a*b, 0};
    return a*a*a*a/4 + b*b/2 + c*c*c*c/4 + 2*a*b*c + a*a*b*b;
  }
  const auto count = test == Case::Grain ? 4 : 1;
  double bulk = 0.0;
  for (int i = 0; i < count; ++i) {
    const auto sq = u[i]*u[i];
    bulk += (sq - 1)*(sq - 1)/4;
    double derivative = u[i]*(sq - 1);
    for (int j = 0; j < count; ++j) {
      if (j > i) bulk += sq*u[j]*u[j];
      if (j != i) derivative += 2*u[i]*u[j]*u[j];
    }
    rhs[i] = test == Case::Grain ? -derivative : derivative;
  }
  return bulk;
}

void check_case(Case test, const Model& cpu, const CudaThermodynamics& ops, bool three_d) {
  const Shape shape{7, 5, three_d ? 3 : 1};
  const auto [nx, ny, nz] = shape;
  const int count = test == Case::Unequal ? 3 : (test == Case::Grain ? 4 : 1);
  const int nc = test == Case::Unequal ? 2 : (test == Case::Grain ? 4 : 0);
  const std::array<double, 4> mobility = test == Case::Unequal ?
      std::array{0.25, 1.5, 2.75, 0.0} : std::array{1.0, 1.0, 1.0, 1.0};
  const auto box = SpectralGrid(11, 9, three_d ? 7 : 1, 6.2, 4.5, 2.8, 2, 1, three_d ? 2 : 0);
  require(ops.nonconserved == nc && ops.kappa.size() == static_cast<std::size_t>(count) &&
          ops.stabilization.size() == ops.kappa.size(), "CUDA field metadata");
  std::vector<Field<double>> u, n, host_u, host_n;
  auto scalar = field<double>("scalar", shape, cuda);
  auto scratch = field<double>("scratch", shape);
  auto host_bulk = field<double>("CPU bulk", shape);
  for (int a = 0; a < count; ++a) {
    close(ops.kappa[a], cpu.gradient_coeff(a), "kappa");
    close(ops.stabilization[a], cpu.stabilization(a), "stabilization");
    u.push_back(field<double>("state", shape, cuda));
    n.push_back(field<double>("density", shape, cuda));
    host_u.push_back(field<double>("host state", shape));
    host_n.push_back(field<double>("host density", shape));
    for (std::size_t i = 0; i < host_u[a].size(); ++i) {
      host_u[a].data()[i] = 0.8 * std::sin(0.31 * i + 0.8 * a) + 0.07 * a;
    }
    u[a].copy_from(host_u[a]);
    prefill(n[a], scratch, kNaN);
  }
  ConstFields inputs, host_inputs;
  Fields outputs, host_outputs;
  for (int a = 0; a < count; ++a) {
    inputs.emplace_back(u[a]);
    outputs.emplace_back(n[a]);
    host_inputs.emplace_back(host_u[a]);
    host_outputs.emplace_back(host_n[a]);
  }
  prefill(scalar, scratch, kNaN);
  auto aliases = outputs;
  aliases.back() = u.front();
  resident([&] { refuses([&] { ops.density(ops.parameters.get(), inputs, aliases); }, "input alias"); });
  resident([&] {
    ops.density(ops.parameters.get(), inputs, outputs);
    ops.bulk(ops.parameters.get(), inputs, scalar);
  });
  auto actual_bulk = field<double>("downloaded bulk", shape);
  actual_bulk.copy_from(scalar);
  cpu.explicit_rhs(host_inputs, host_outputs);
  cpu.bulk_density(host_inputs, host_bulk);
  std::vector<Field<double>> actual;
  for (int a = 0; a < count; ++a) {
    actual.push_back(field<double>("downloaded density", shape));
    actual[a].copy_from(n[a]);
  }
  for (std::size_t i = 0; i < scalar.size(); ++i) {
    std::array<double, 4> state{}, expected{};
    for (int a = 0; a < count; ++a) state[a] = host_u[a].data()[i];
    close(actual_bulk.data()[i], reference(test, state, expected), "independent bulk");
    close(actual_bulk.data()[i], host_bulk.data()[i], "CPU bulk");
    for (int a = 0; a < count; ++a) {
      close(actual[a].data()[i], expected[a], "independent explicit density");
      close(actual[a].data()[i], host_n[a].data()[i], "CPU explicit density");
    }
  }

  // Test both spectrum layouts. The device hook consumes squared wavenumbers;
  // construction of resident spectral metadata belongs to G4.
  const SpectralGrid spectral(8, 5, nz, 4.4, 3.5, 2.8);
  for (const int width : {spectral.Nx / 2 + 1, spectral.Nx}) {
    const Shape spec_shape{width, ny, nz};
    auto k2 = field<double>("k squared", spec_shape, cuda);
    auto host_k2 = field<double>("host k squared", spec_shape);
    auto l = field<Complex>("linear", spec_shape, cuda);
    auto p = field<Complex>("nonlinear", spec_shape, cuda);
    auto dl = field<Complex>("downloaded linear", spec_shape);
    auto dp = field<Complex>("downloaded nonlinear", spec_shape);
    auto hl = field<Complex>("CPU linear", spec_shape);
    auto hp = field<Complex>("CPU nonlinear", spec_shape);
    const auto wave = [](int i, int n, double length) {
      return 2 * std::numbers::pi * (i <= n/2 ? i : i-n) / length;
    };
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < width; ++i) {
          const auto x = wave(i, spectral.Nx, spectral.Lx);
          const auto y = wave(j, ny, spectral.Ly);
          const auto z = wave(k, nz, spectral.Lz);
          host_k2.host(i, j, k) = x*x + y*y + z*z;
        }
    k2.copy_from(host_k2);
    for (int a = 0; a < count; ++a) {
      prefill(l, dl, Complex{kNaN, kNaN});
      prefill(p, dp, Complex{kNaN, kNaN});
      resident([&] { ops.symbols(ops.parameters.get(), a, k2, l, p); });
      dl.copy_from(l);
      dp.copy_from(p);
      cpu.linear_symbol(a, spectral, hl);
      cpu.nonlinear_symbol(a, spectral, hp);
      for (std::size_t i = 0; i < k2.size(); ++i) {
        const auto k = host_k2.data()[i];
        const auto linear = -mobility[a] * cpu.gradient_coeff(a) * k;
        close(dl.data()[i].real(), a < nc ? linear : linear*k, "independent linear symbol");
        close(dp.data()[i].real(), a < nc ? 1.0 : -mobility[a]*k, "independent nonlinear symbol");
        close(dl.data()[i].real(), hl.data()[i].real(), "CPU linear symbol");
        close(dp.data()[i].real(), hp.data()[i].real(), "CPU nonlinear symbol");
        require(dl.data()[i].imag() == 0 && dp.data()[i].imag() == 0, "symbol imaginary part");
      }
    }
  }

  require(static_cast<bool>(ops.source) == cpu.has_source(), "source availability");
  if (ops.source) {
    auto bad_box = box;
    bad_box.oz0 = box.Nz;
    resident([&] {
      refuses([&] { ops.source(ops.parameters.get(), 0, bad_box, 0.3, scalar); }, "outside grid");
    });
    for (int a = 0; a < count; ++a) {
      for (double t : {0.3, 1.1}) {
        prefill(scalar, scratch, kNaN);
        resident([&] { ops.source(ops.parameters.get(), a, box, t, scalar); });
        scratch.copy_from(scalar);
        cpu.source(a, box, t, host_bulk);
        for (int k = 0; k < nz; ++k)
          for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
              const auto x = (2 + i)*box.dx;
              const auto y = (1 + j)*box.dy;
              const auto z = ((three_d ? 2 : 0) + k)*box.dz;
              const auto expected = a == 0 ? std::sin(x+2*y-3*z)*std::exp(-t) :
                  a == 2 ? std::cos(z-x) + y*t + std::log(2+x) + std::sqrt(1+y) +
                               std::pow(1+z, 1.5) : 0.0;
              close(scratch.host(i, j, k), expected, "offset source coordinates");
              close(scratch.host(i, j, k), host_bulk.host(i, j, k), "CPU source");
            }
      }
    }
  }
  prefill(scalar, scratch, kNaN);
  require(!ops.derived_field("mu", inputs, scalar) &&
          !cpu.derived_field("mu", host_inputs, scratch), "unexpected derived field");
  scratch.copy_from(scalar);
  require(std::all_of(scratch.data(), scratch.data() + scratch.size(),
                      [](double x) { return std::isnan(x); }), "derived refusal wrote output");
}

void check_builtin_sources(bool three_d) {
  const Shape shape{7, 5, three_d ? 3 : 1};
  const auto box = SpectralGrid(11, 9, three_d ? 7 : 1, 6.2, 4.5, 2.8, 2, 1, three_d ? 2 : 0);
  auto output = field<double>("MMS device", shape, cuda);
  auto readback = field<double>("MMS readback", shape);
  constexpr double t = 0.6;
  for (const std::string_view name : {"mms_ac", "mms_ch"}) {
    const auto model = make_any_model(std::string(name));
    const auto ops = any_cuda_thermodynamics(*model);
    require(ops.source != nullptr, "missing built-in source");
    prefill(output, readback, kNaN);
    resident([&] { ops.source(ops.parameters.get(), 0, box, t, output); });
    readback.copy_from(output);
    for (int k = 0; k < shape[2]; ++k)
      for (int j = 0; j < shape[1]; ++j)
        for (int i = 0; i < shape[0]; ++i) {
          const auto sx = std::sin((2 + i) * box.dx);
          const auto sy = std::sin((1 + j) * box.dy);
          const auto exact = std::exp(-t) * sx * sy;
          // MMS u=e^-t sin(x) sin(y). With M=kappa=1 the AC and CH
          // residual sources reduce to u^3 and u - lap(u^3).
          const auto cube = exact * exact * exact;
          const auto lap_cube = std::exp(-3*t) * sx * sy *
              ((6 - 9*sx*sx)*sy*sy + (6 - 9*sy*sy)*sx*sx);
          close(readback.host(i, j, k), name == "mms_ac" ? cube : exact - lap_cube, name);
        }
  }
}

void check_gp(bool three_d) {
  const auto model = generated::make_model("gp_fixture");
  const auto& gp = dynamic_cast<const generated::FreeEnergy_gp_fixture&>(*model);
  const auto& ops = detail::cuda_thermodynamics(*model);
  const Shape shape{7, 5, three_d ? 3 : 1};
  const auto [nx, ny, nz] = shape;
  std::vector<Field<double>> u, n, host_u, host_n;
  auto bulk_device = field<double>("bulk", shape, cuda);
  auto bulk_host = field<double>("bulk host", shape);
  auto mu_device = field<double>("mu", shape, cuda);
  auto mu_host = field<double>("mu host", shape);
  auto scratch = field<double>("scratch", shape);
  for (int a = 0; a < 2; ++a) {
    u.push_back(field<double>("state", shape, cuda));
    n.push_back(field<double>("density", shape, cuda));
    host_u.push_back(field<double>("host state", shape));
    host_n.push_back(field<double>("host density", shape));
    for (std::size_t i = 0; i < host_u[a].size(); ++i)
      host_u[a].data()[i] = 0.31 * std::sin(0.27 * i + 1.1 * a) + (a ? 0.42 : 0.08);
    u[a].copy_from(host_u[a]);
    prefill(n[a], scratch, kNaN);
  }
  prefill(bulk_device, bulk_host, kNaN);
  prefill(mu_device, mu_host, kNaN);
  ConstFields inputs, host_inputs;
  Fields outputs, host_outputs;
  for (int a = 0; a < 2; ++a) {
    inputs.emplace_back(u[a]);
    outputs.emplace_back(n[a]);
    host_inputs.emplace_back(host_u[a]);
    host_outputs.emplace_back(host_n[a]);
  }
  resident([&] {
    ops.density(ops.parameters.get(), inputs, outputs);
    ops.bulk(ops.parameters.get(), inputs, bulk_device);
    require(ops.derived_field("mu", inputs, mu_device), "GP mu hook missing");
    require(!ops.derived_field("c", inputs, scratch), "unexpected derived name");
  });
  model->explicit_rhs(host_inputs, host_outputs);
  model->bulk_density(host_inputs, bulk_host);
  require(model->derived_field("mu", host_inputs, mu_host), "CPU mu missing");
  auto bulk_read = field<double>("bulk read", shape);
  auto mu_read = field<double>("mu read", shape);
  bulk_read.copy_from(bulk_device);
  mu_read.copy_from(mu_device);
  std::vector<Field<double>> density_read;
  for (int a = 0; a < 2; ++a) {
    density_read.push_back(field<double>("density read", shape));
    density_read.back().copy_from(n[a]);
  }
  for (std::size_t i = 0; i < bulk_read.size(); ++i) {
    close(bulk_read.data()[i], bulk_host.data()[i], "GP Helmholtz bulk");
    close(mu_read.data()[i], mu_host.data()[i], "GP recovered mu");
    close(mu_read.data()[i], gp.chemical_potential(host_u[0].data()[i], host_u[1].data()[i]),
          "independent GP inversion");
    for (int a = 0; a < 2; ++a)
      close(density_read[a].data()[i], host_n[a].data()[i], "GP explicit density");
  }
  const SpectralGrid spectral(8, 5, nz, 4.4, 3.5, 2.8);
  for (const int width : {spectral.Nx / 2 + 1, spectral.Nx}) {
    const Shape spec_shape{width, ny, nz};
    auto k2 = field<double>("k squared", spec_shape, cuda);
    auto host_k2 = field<double>("host k squared", spec_shape);
    auto l = field<Complex>("linear", spec_shape, cuda);
    auto p = field<Complex>("nonlinear", spec_shape, cuda);
    auto dl = field<Complex>("downloaded linear", spec_shape);
    auto dp = field<Complex>("downloaded nonlinear", spec_shape);
    auto hl = field<Complex>("CPU linear", spec_shape);
    auto hp = field<Complex>("CPU nonlinear", spec_shape);
    const auto wave = [](int i, int n, double length) {
      return 2 * std::numbers::pi * (i <= n/2 ? i : i-n) / length;
    };
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < width; ++i) {
          const auto x = wave(i, spectral.Nx, spectral.Lx);
          const auto y = wave(j, ny, spectral.Ly);
          const auto z = wave(k, nz, spectral.Lz);
          host_k2.host(i, j, k) = x*x + y*y + z*z;
        }
    k2.copy_from(host_k2);
    for (int a = 0; a < 2; ++a) {
      prefill(l, dl, Complex{kNaN, kNaN});
      prefill(p, dp, Complex{kNaN, kNaN});
      resident([&] { ops.symbols(ops.parameters.get(), a, k2, l, p); });
      dl.copy_from(l);
      dp.copy_from(p);
      model->linear_symbol(a, spectral, hl);
      model->nonlinear_symbol(a, spectral, hp);
      for (std::size_t i = 0; i < k2.size(); ++i) {
        close(dl.data()[i].real(), hl.data()[i].real(), "GP CPU linear symbol");
        close(dp.data()[i].real(), hp.data()[i].real(), "GP CPU nonlinear symbol");
        require(dl.data()[i].imag() == 0 && dp.data()[i].imag() == 0, "symbol imaginary part");
      }
    }
  }
}

void check_registry() {
  for (const auto& name : all_model_names()) {
    auto model = make_any_model(name);
    // Constant-mobility GP companions are supported; variable mobility still needs
    // the device derivative/flux framework and stays refused.
    const bool supported = true;
    try {
      const auto ops = any_cuda_thermodynamics(*model);
      require(supported, "unsupported model accepted");
      require(static_cast<bool>(ops.source) == model->has_source(), "registry source mismatch");
      if (name == "gp_varmob")
        require(ops.density3 != nullptr && ops.flux != nullptr, "varmob device hooks missing");
    } catch (const std::invalid_argument& error) {
      require(!supported && std::string_view(error.what()).find("unsupported model " + name)
                                 != std::string_view::npos, "unexpected registry refusal");
    }
  }
}
void check_fission_species() {
  using namespace alouette::fission_gas;
  constexpr int weights = 11;
  constexpr int valid = 2 * weights;
  const auto factory = FissionGas::kim_parameters(1);
  const auto gas = factory.gas, vacancy = factory.vacancy;
  const double va = factory.atomic_volume;
  Kokkos::View<SpeciesState*, Kokkos::DefaultExecutionSpace::memory_space> states(
      "fission species", valid + 4);
  Kokkos::View<int*, Kokkos::DefaultExecutionSpace::memory_space> accepted(
      "fission species status", valid + 4);
  Kokkos::parallel_for("fission species parity",
                       Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, valid + 4),
                       KOKKOS_LAMBDA(int row) {
    SpeciesState result{-7,-7,-7,-7,-7,-7,-7,-7,-7};
    const auto species = row < weights ? gas : vacancy;
    const double h = row == valid ? -1.0 : (row % weights) / 10.0;
    const double c = row == valid + 1 ? kNaN : 0.1 + 0.015 * (row % weights);
    const double volume = row == valid + 2 ? 0.0 : row == valid + 3 ? 1e-300 : va;
    accepted(row) = device::evaluate_species(h, c, volume,
        species.curvature_matrix, species.curvature_bubble,
        species.equilibrium_matrix, species.equilibrium_bubble, result);
    states(row) = result;
  });
  const auto got = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, states);
  const auto status = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, accepted);
  const std::array members{&SpeciesState::mu, &SpeciesState::chi, &SpeciesState::matrix_c,
      &SpeciesState::bubble_c, &SpeciesState::matrix_omega, &SpeciesState::bubble_omega,
      &SpeciesState::helmholtz, &SpeciesState::mu_c, &SpeciesState::mu_h};
  double error = 0;
  for (int row = 0; row < valid; ++row) {
    require(status(row) == 1, "valid CUDA fission species refused");
    const auto species = row < weights ? gas : vacancy;
    const auto ref = evaluate_species((row % weights) / 10.0, 0.1 + 0.015 * (row % weights),
        va, species.curvature_matrix, species.curvature_bubble,
        species.equilibrium_matrix, species.equilibrium_bubble);
    for (auto member : members) {
      // In SI, chemical potential is much smaller than 1 and susceptibility
      // much larger; an O(1) absolute floor would make the mu check vacuous.
      const double scale = std::max(std::abs(ref.*member), 1e-30);
      const double delta = std::abs(got(row).*member - ref.*member) / scale;
      require(delta < kTolerance, "CUDA fission species value differs");
      error = std::max(error, delta);
    }
  }
  for (int row = valid; row < valid + 4; ++row) {
    require(status(row) == 0, "invalid CUDA fission species accepted");
    for (auto member : members)
      require(got(row).*member == -7, "refused CUDA fission species changed output");
  }
  std::cout << "PASS CUDA fission species: " << valid << " SI states, 4 refusals, max scaled error="
            << error << '\n';
}
void check_fission_interpolation() {
  using namespace alouette::fission_gas;
  static_assert(device::kDeviceMaxPhases == FissionGas::max_phases,
                "device scratch cap must mirror the model cap");
  const auto two = FissionGas::kim_parameters(1);
  const auto three = FissionGas::kim_parameters(2);
  const auto species = [](const FissionGasSpecies& value) {
    return SpeciesParameters{value.curvature_matrix, value.curvature_bubble,
                             value.equilibrium_matrix,
                             value.equilibrium_bubble};
  };
  const SpeciesParameters gas_two = species(two.gas);
  const SpeciesParameters vacancy_two = species(two.vacancy);
  const SpeciesParameters gas_three = species(three.gas);
  const SpeciesParameters vacancy_three = species(three.vacancy);
  // Case A is O(1) and deliberately UNEQUAL across the three pairs; cases B
  // and C are Kim's SI factory (2 and 3 order parameters), so the device
  // arithmetic is compared at both unit scales.
  const SpeciesParameters gas_o1{1.7, 0.4, 0.02, 0.71};
  const SpeciesParameters vacancy_o1{0.9, 1.3, 0.11, 0.28};
  const auto set_table = [](double* target, const std::vector<double>& table) {
    for (std::size_t i = 0; i < table.size(); ++i) target[i] = table[i];
  };
  std::vector<FissionRowInputs> rows(kFissionRows);
  for (int r = 0; r < kFissionWeights; ++r) {
    FissionRowInputs& row = rows[r];
    row = FissionRowInputs{};
    row.count = 3;
    row.eta[0] = 0.15 + 0.06 * (r % 11);
    row.eta[1] = -0.42 + 0.05 * (r % 7);
    row.eta[2] = 0.63 - 0.04 * (r % 5);
    set_table(row.gamma, {0.0, 0.922, 0.35, 0.922, 0.0, 1.5, 0.35, 1.5, 0.0});
    row.gas = gas_o1;
    row.vacancy = vacancy_o1;
    row.barrier = 2.5;
    row.c_gas = 0.12 + 0.05 * (r % 13);
    row.c_vacancy = 0.22 + 0.03 * (r % 9);
    row.va = 1.15;
    row.expect_interpolation = row.expect_composite = 1;
  }
  for (int r = 0; r < kFissionWeights; ++r) {
    FissionRowInputs& row = rows[kFissionWeights + r];
    row = FissionRowInputs{};
    row.count = 3;
    row.eta[0] = 0.30 + 0.05 * (r % 9);
    row.eta[1] = 0.20 + 0.04 * (r % 7);
    row.eta[2] = -0.15 + 0.03 * (r % 5);
    set_table(row.gamma, three.interaction);
    row.gas = gas_three;
    row.vacancy = vacancy_three;
    row.barrier = three.barrier_coeff;
    row.c_gas = 0.08 + 0.03 * (r % 11);
    row.c_vacancy = 0.10 + 0.04 * (r % 7);
    row.va = three.atomic_volume;
    row.expect_interpolation = row.expect_composite = 1;
  }
  for (int r = 0; r < kFissionWeights; ++r) {
    FissionRowInputs& row = rows[2 * kFissionWeights + r];
    row = FissionRowInputs{};
    row.count = 2;
    row.eta[0] = 0.25 + 0.06 * (r % 11);
    row.eta[1] = 0.55 - 0.05 * (r % 7);
    set_table(row.gamma, two.interaction);
    row.gas = gas_two;
    row.vacancy = vacancy_two;
    row.barrier = two.barrier_coeff;
    row.c_gas = 0.09 + 0.02 * (r % 13);
    row.c_vacancy = 0.14 + 0.03 * (r % 9);
    row.va = two.atomic_volume;
    row.expect_interpolation = row.expect_composite = 1;
  }
  int next = kFissionValid;
  // Q = 0: every order parameter vanishes and h is undefined.
  rows[next] = FissionRowInputs{};
  rows[next].count = 2;
  set_table(rows[next].gamma, two.interaction);
  rows[next].gas = gas_two;
  rows[next].vacancy = vacancy_two;
  rows[next].barrier = two.barrier_coeff;
  rows[next].c_gas = 0.2;
  rows[next].c_vacancy = 0.3;
  rows[next].va = two.atomic_volume;
  ++next;
  // A non-finite order parameter.
  rows[next] = rows[next - 1];
  rows[next].eta[0] = kNaN;
  rows[next].eta[1] = 0.4;
  ++next;
  // A non-finite interaction entry.
  rows[next] = rows[next - 2];
  rows[next].eta[0] = 0.3;
  rows[next].eta[1] = 0.5;
  rows[next].gamma[1] = std::numeric_limits<double>::infinity();
  rows[next].gamma[2] = std::numeric_limits<double>::infinity();
  ++next;
  // Fewer than two order parameters.
  rows[next] = rows[next - 3];
  rows[next].count = 1;
  rows[next].eta[0] = 0.4;
  ++next;
  // One above the device scratch cap: refused BEFORE any dereference.
  rows[next] = rows[next - 4];
  rows[next].count = static_cast<int>(device::kDeviceMaxPhases) + 1;
  rows[next].eta[0] = rows[next].eta[1] = 0.0;
  ++next;
  // The composite-only refusal: a non-finite site fraction passes the
  // interpolation kernel and is refused by the species kernel.
  rows[next] = rows[next - 5];
  rows[next].eta[0] = 0.3;
  rows[next].eta[1] = 0.5;
  rows[next].c_gas = kNaN;
  rows[next].expect_interpolation = 1;
  rows[next].expect_composite = 0;

  Kokkos::View<FissionRowInputs*, Kokkos::DefaultExecutionSpace::memory_space> device_rows(
      "fission row inputs", kFissionRows);
  Kokkos::View<FissionRowInputs*, Kokkos::HostSpace> host_rows(
      "host fission row inputs", kFissionRows);
  for (int r = 0; r < kFissionRows; ++r) host_rows(r) = rows[r];
  Kokkos::deep_copy(device_rows, host_rows);

  const SpeciesState sentinel{-7, -7, -7, -7, -7, -7, -7, -7, -7};
  Kokkos::View<FissionRowOutputs*, Kokkos::DefaultExecutionSpace::memory_space> device_out(
      "fission row outputs", kFissionRows);
  Kokkos::View<FissionRowOutputs*, Kokkos::HostSpace> host_out(
      "host fission row outputs", kFissionRows);
  for (int r = 0; r < kFissionRows; ++r) {
    FissionRowOutputs& out = host_out(r);
    out.interpolation = -1;
    out.composite = -1;
    out.state = InterpolationState{-7, -7, -7};
    out.result =
        CompositeState{-7, -7, -7, -7, -7, -7, -7, sentinel, sentinel};
    for (double& value : out.h_interpolation) value = kNaN;
    for (double& value : out.d_interpolation) value = kNaN;
    for (double& value : out.h_composite) value = kNaN;
    for (double& value : out.d_composite) value = kNaN;
    for (double& value : out.force) value = kNaN;
  }
  Kokkos::deep_copy(device_out, host_out);

  Kokkos::parallel_for(
      "fission interpolation and composite parity",
      Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, kFissionRows),
      KOKKOS_LAMBDA(int row_index) {
        const FissionRowInputs& in = device_rows(row_index);
        FissionRowOutputs out;
        out.interpolation = -1;
        out.composite = -1;
        out.state = InterpolationState{-7, -7, -7};
        const SpeciesState local_sentinel{-7, -7, -7, -7, -7, -7, -7, -7, -7};
        out.result = CompositeState{-7, -7, -7, -7, -7, -7, -7,
                                    local_sentinel, local_sentinel};
        for (double& value : out.h_interpolation) value = kNaN;
        for (double& value : out.d_interpolation) value = kNaN;
        for (double& value : out.h_composite) value = kNaN;
        for (double& value : out.d_composite) value = kNaN;
        for (double& value : out.force) value = kNaN;
        const auto count = static_cast<std::size_t>(in.count);
        out.interpolation =
            device::evaluate_interpolation(in.eta, count, in.gamma, in.barrier,
                                           out.state, out.h_interpolation,
                                           out.d_interpolation)
                ? 1 : 0;
        out.composite =
            device::evaluate_composite(
                in.eta, count, in.gamma, in.barrier, in.gas, in.vacancy,
                in.c_gas, in.c_vacancy, in.va, out.result, out.h_composite,
                out.d_composite, out.force)
                ? 1 : 0;
        device_out(row_index) = out;
      });

  const auto got =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, device_out);
  const std::array members{&SpeciesState::mu, &SpeciesState::chi,
                           &SpeciesState::matrix_c, &SpeciesState::bubble_c,
                           &SpeciesState::matrix_omega,
                           &SpeciesState::bubble_omega,
                           &SpeciesState::helmholtz, &SpeciesState::mu_c,
                           &SpeciesState::mu_h};
  double error = 0.0;
  const auto compare = [&](double actual, double expected,
                           std::string_view hook) {
    const double scale = std::max(std::abs(expected), 1e-300);
    const double delta = std::abs(actual - expected) / scale;
    require(delta <= kTolerance, hook);
    error = std::max(error, delta);
  };
  const auto compare_species = [&](const SpeciesState& actual,
                                   const SpeciesState& expected,
                                   std::string_view hook) {
    for (const auto member : members)
      compare(actual.*member, expected.*member, hook);
  };
  const auto untouched_interpolation = [&](const FissionRowOutputs& out) {
    require(out.state.q == -7 && out.state.h == -7 && out.state.barrier == -7,
            "refused CUDA fission interpolation changed its state");
    for (int k = 0; k < kFissionPhases; ++k)
      require(std::isnan(out.h_interpolation[k]) &&
                  std::isnan(out.d_interpolation[k]),
              "refused CUDA fission interpolation wrote its scratch");
  };
  const auto untouched_composite = [&](const FissionRowOutputs& out) {
    require(out.result.q == -7 && out.result.h == -7 &&
                out.result.barrier == -7 && out.result.omega_matrix == -7 &&
                out.result.omega_bubble == -7 &&
                out.result.omega_density == -7 &&
                out.result.helmholtz_density == -7,
            "refused CUDA fission composite changed its result");
    for (const auto member : members)
      require(out.result.gas.*member == -7 && out.result.vacancy.*member == -7,
              "refused CUDA fission composite changed a species state");
    for (int k = 0; k < kFissionPhases; ++k)
      require(std::isnan(out.h_composite[k]) &&
                  std::isnan(out.d_composite[k]) && std::isnan(out.force[k]),
              "refused CUDA fission composite wrote its scratch");
  };
  for (int row_index = 0; row_index < kFissionRows; ++row_index) {
    const FissionRowInputs& in = rows[row_index];
    const FissionRowOutputs& out = got(row_index);
    require(out.interpolation == in.expect_interpolation,
            "CUDA fission interpolation status");
    require(out.composite == in.expect_composite,
            "CUDA fission composite status");
    if (in.count > static_cast<int>(device::kDeviceMaxPhases)) {
      // The Host kernel has no cap and would read past this fixture, so the
      // bounded-scratch refusal is checked on the device contract alone.
      untouched_interpolation(out);
      untouched_composite(out);
      continue;
    }
    InterpolationState state_ref{-7, -7, -7};
    CompositeState result_ref{-7, -7, -7, -7, -7, -7, -7, sentinel, sentinel};
    double h_ref[kFissionPhases]{kNaN, kNaN, kNaN};
    double d_ref[kFissionPhases]{kNaN, kNaN, kNaN};
    double h_composite_ref[kFissionPhases]{kNaN, kNaN, kNaN};
    double d_composite_ref[kFissionPhases]{kNaN, kNaN, kNaN};
    double force_ref[kFissionPhases]{kNaN, kNaN, kNaN};
    const auto count = static_cast<std::size_t>(in.count);
    bool interpolated = true;
    bool composited = true;
    try {
      state_ref = evaluate_interpolation(in.eta, count, in.gamma, in.barrier,
                                         h_ref, d_ref);
    } catch (const std::exception&) {
      interpolated = false;
    }
    try {
      result_ref = evaluate_composite(
          in.eta, count, in.gamma, in.barrier, in.gas, in.vacancy, in.c_gas,
          in.c_vacancy, in.va, h_composite_ref, d_composite_ref, force_ref);
    } catch (const std::exception&) {
      composited = false;
    }
    require(interpolated == (in.expect_interpolation == 1),
            "fission fixture disagrees with the Host interpolation");
    require(composited == (in.expect_composite == 1),
            "fission fixture disagrees with the Host composite");
    if (interpolated) {
      compare(out.state.q, state_ref.q, "fission q");
      compare(out.state.h, state_ref.h, "fission h");
      compare(out.state.barrier, state_ref.barrier, "fission barrier");
      for (int k = 0; k < in.count; ++k) {
        compare(out.h_interpolation[k], h_ref[k], "fission h_eta");
        compare(out.d_interpolation[k], d_ref[k], "fission dbarrier");
      }
      for (int k = in.count; k < kFissionPhases; ++k)
        require(std::isnan(out.h_interpolation[k]) &&
                    std::isnan(out.d_interpolation[k]),
                "CUDA fission interpolation wrote past count");
    } else {
      untouched_interpolation(out);
    }
    if (composited) {
      compare(out.result.q, result_ref.q, "fission composite q");
      compare(out.result.h, result_ref.h, "fission composite h");
      compare(out.result.barrier, result_ref.barrier,
              "fission composite barrier");
      compare(out.result.omega_matrix, result_ref.omega_matrix,
              "fission composite omega_matrix");
      compare(out.result.omega_bubble, result_ref.omega_bubble,
              "fission composite omega_bubble");
      compare(out.result.omega_density, result_ref.omega_density,
              "fission composite omega_density");
      compare(out.result.helmholtz_density, result_ref.helmholtz_density,
              "fission composite Helmholtz density");
      compare_species(out.result.gas, result_ref.gas, "fission composite gas");
      compare_species(out.result.vacancy, result_ref.vacancy,
                      "fission composite vacancy");
      const double omega_gap =
          (result_ref.gas.bubble_omega - result_ref.gas.matrix_omega) +
          (result_ref.vacancy.bubble_omega -
           result_ref.vacancy.matrix_omega);
      for (int k = 0; k < in.count; ++k) {
        compare(out.h_composite[k], h_composite_ref[k], "fission composite h_eta");
        compare(out.d_composite[k], d_composite_ref[k],
                "fission composite dbarrier");
        // The force is a difference of two large terms at the same point, so
        // its relative check uses the magnitude of the terms, not the result.
        const double terms = std::abs(d_composite_ref[k]) +
                             std::abs(omega_gap * h_composite_ref[k]);
        const double delta =
            std::abs(out.force[k] - force_ref[k]) / std::max(terms, 1e-300);
        require(delta <= kTolerance, "fission composite force");
        error = std::max(error, delta);
      }
      for (int k = in.count; k < kFissionPhases; ++k)
        require(std::isnan(out.h_composite[k]) &&
                    std::isnan(out.d_composite[k]) && std::isnan(out.force[k]),
                "CUDA fission composite wrote past count");
    } else {
      untouched_composite(out);
    }
  }
  std::cout << "PASS CUDA fission kernels: " << kFissionValid
            << " states, " << kFissionRefusals
            << " refusals, max scaled error=" << error << '\n';
}
}  // namespace

/**
 * \brief Run the pointwise gate in two or three dimensions.
 * \param argc Argument count, forwarded to Runtime.
 * \param argv Argument vector; first argument selects the dimension.
 * \return Zero on success.
 */
int main(int argc, char** argv) {
  const bool three_d = argc == 2 && std::string_view(argv[1]) == "3";
  alouette::Runtime::init(argc, argv);
  int status = 0;
  try {
    check_registry();
    auto ch = generated::make_model("spinodal_ch");
    auto ac = generated::make_model("grain_growth");
    const generated::FreeEnergy_m7_unequal mixed;
    check_case(Case::Spinodal, *ch, detail::cuda_thermodynamics(*ch), three_d);
    check_case(Case::Grain, *ac, detail::cuda_thermodynamics(*ac), three_d);
    check_case(Case::Unequal, mixed, *detail::cuda_m7_unequal(), three_d);
    check_gp(three_d);
    check_builtin_sources(three_d);
    if (!three_d) {
      check_fission_species();
      check_fission_interpolation();
    }
    std::cout << "PASS CUDA thermodynamics " << (three_d ? "3D" : "2D")
              << "; max scaled error=" << worst << '\n';
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    status = 1;
  }
  alouette::Runtime::finalize();
  return status;
}
