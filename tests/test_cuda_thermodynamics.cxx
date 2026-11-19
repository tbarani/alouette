// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_cuda_thermodynamics.cxx
 * \brief Compare CUDA thermodynamics against independent pointwise formulas.
 * \author Tommaso Barani
 */
#include "CudaThermodynamics.h"
#include "alouette/core/SpectralGrid.h"
#include "free_energy_gp_fixture.h"
#include "free_energy_m7_unequal.h"
#include "free_energy_registry.h"

#include <algorithm>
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

namespace {
using namespace alouette;
using detail::CudaThermodynamics;
using Complex = std::complex<double>;
using Shape = std::array<int, 3>;
constexpr auto cuda = FieldResidency::Cuda;
constexpr double kTolerance = 2e-13;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
double worst = 0.0;

void require(bool ok, std::string_view message) {
  if (!ok) throw std::runtime_error(std::string(message));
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
    const auto model = generated::make_model(std::string(name));
    const auto& ops = detail::cuda_thermodynamics(*model);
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
  for (const auto& name : generated::model_names()) {
    auto model = generated::make_model(name);
    // Constant-mobility GP companions are supported; variable mobility still needs
    // the device derivative/flux framework and stays refused.
    const bool supported = true;
    try {
      const auto& ops = detail::cuda_thermodynamics(*model);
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
    std::cout << "PASS CUDA thermodynamics " << (three_d ? "3D" : "2D")
              << "; max scaled error=" << worst << '\n';
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    status = 1;
  }
  alouette::Runtime::finalize();
  return status;
}
