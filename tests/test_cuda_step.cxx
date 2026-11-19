// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_cuda_step.cxx
 * \brief Compare one stabilized CUDA stage and its constituent buffers to Host.
 * \author Tommaso Barani
 */
#include "alouette/time/StabilizedSemiImplicit.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/models/ThermalPhaseField.h"
#include "../src/models/CudaThermodynamics.h"
#include "free_energy_registry.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string_view>

namespace {
using namespace alouette;
using Complex = std::complex<double>;
using Shape = std::array<int, 3>;
constexpr double kTolerance = 1e-11;
constexpr double kNegativeControlFloor = 0.05;
constexpr double kDt = 0.017;
constexpr double kStageTime = 0.61;

class Probe final : public StabilizedSemiImplicit {
 public:
  using StabilizedSemiImplicit::StabilizedSemiImplicit;
  void prepare(double t) { forward_state(); compute_nhat(t); }
  void zero_stabilization() { std::fill(S_.begin(), S_.end(), 0.0); }
  const auto& transformed(int a) const { return uhat_[a]; }
  const auto& band(int a) const { return ubl_[a]; }
  const auto& density(int a) const { return nloc_[a]; }
  const auto& explicit_term(int a) const { return nhat_[a]; }
  const auto& linear(int a) const { return Lhat_[a]; }
  const auto& nonlinear(int a) const { return Phat_[a]; }
  const auto& source(int a) const { return src_[a]; }
  std::size_t flux_count() const { return flux_.size(); }
  bool need_derivs() const { return need_derivs_; }
  const auto& flux(int b) const { return flux_[static_cast<std::size_t>(b)]; }
  const auto& gradient(int a, int c) const {
    return grad_[static_cast<std::size_t>(a) * derivs_.dim + c];
  }
};

void require(bool ok, std::string_view what) {
  if (!ok) throw std::runtime_error(std::string(what));
}

struct Errors {
  double uhat{}, band{}, density{}, nhat{}, source{}, output{}, mass{}, energy{};
  double flux{}, grad{}, zero_mode{}, thermal_derived{}, thermal_enthalpy{};
};

template <class T>
double compare(const Field<T>& host, const Field<T>& device, std::string_view label) {
  require(host.shape3() == device.shape3(), "unexpected spectrum/field shape");
  const auto [nx, ny, nz] = host.shape3();
  Field<T> staged("readback", nx, ny, nz);
  staged.copy_from(device);
  double worst = 0;
  for (std::size_t i = 0; i < host.size(); ++i) {
    const auto scale = std::max(1.0, std::abs(host.data()[i]));
    const double error = std::abs(staged.data()[i] - host.data()[i]) / scale;
    require(error < kTolerance, label);
    worst = std::max(worst, error);
  }
  return worst;
}

template <class Fn>
void no_bulk_transfers(Fn action) {
  const auto before = field_transfers();
  action();
  const auto after = field_transfers();
  require(before.host_to_device_bytes == after.host_to_device_bytes &&
          before.device_to_host_bytes == after.device_to_host_bytes,
          "resident CUDA step or diagnostic staged a whole field");
}

struct Mode {
  int axis;
  int harmonic;
  double amplitude;

  double at(const Shape& shape, const Shape& point) const {
    return amplitude * std::cos(2.0 * std::numbers::pi * harmonic *
                                point[axis] / shape[axis]);
  }
};

std::vector<Mode> modes(const Shape& shape) {
  std::vector<Mode> result;
  for (int axis = 0; axis < 3; ++axis) {
    const auto n = shape[axis];
    if (n == 1) continue;
    result.push_back({axis, 1, 0.09});
    result.push_back({axis, n / 3, 0.12});
    result.push_back({axis, n / 3 + 1, 0.13});
    if (n % 2 == 0 && n / 2 != n / 3 + 1) result.push_back({axis, n / 2, 0.04});
  }
  return result;
}

double scaled_error(double a, double b) { return std::abs(a-b) / std::max(1.0, std::abs(b)); }

void check_step(const Shape& shape, FftKind fft, std::string_view name, bool zero_s,
                bool filter, Errors& worst) {
  const auto [nx, ny, nz] = shape;
  const std::array lengths{8.5, 7.4, 5.3};
  // Deliberately bogus incoming slab origins: the actual serial FFT box wins.
  const SpectralGrid grid(nx, ny, nz, lengths[0], lengths[1], lengths[2], 2, 1, 1);
  const bool thermal = name == "thermal";
  std::unique_ptr<Model> model;
  if (thermal) {
    model = std::make_unique<ThermalPhaseField>(ThermalPhaseFieldParams{
        .alpha_alpha = 1.6, .alpha_beta = 0.35, .latent = 0.52, .melting = 1.3,
        .cp = 1.75, .W = 0.91, .kappa = 0.26, .L_phi = 0.73, .stabilization = 0.3});
  } else {
    model = generated::make_model(std::string(name));
  }
  Probe host(grid, *model, kDt, nullptr, fft);
  Probe device(grid, *model, kDt, nullptr, fft, ExecutionKind::Cuda);
  require(host.execution() == ExecutionKind::Host && device.execution() == ExecutionKind::Cuda,
          "execution selection was not explicit");
  require(device.local_x0() == 0 && device.local_y0() == 0 && device.local_z0() == 0,
          "CUDA used unresolved grid origins");
  require(device.transformed(0).extent(0) == (fft == FftKind::R2C ? nx / 2 + 1 : nx),
          "wrong CUDA spectral width");
  host.set_dealiasing(filter);
  device.set_dealiasing(filter);
  host.set_time(kStageTime);
  device.set_time(kStageTime);
  if (zero_s) {
    host.zero_stabilization();
    device.zero_stabilization();
  }

  const auto waves = modes(shape);
  const auto initial = device.state_diagnostics(0);
  require(initial.finite && initial.mass == 0, "CUDA state did not initialize to zero");
  const auto dV = grid.dx * grid.dy * grid.dz;
  const auto volume = lengths[0] * lengths[1] * lengths[2];
  double analytical_energy = 0.0;
  for (int a = 0; a < model->n_fields(); ++a) {
    require(device.field(a).residency() == FieldResidency::Cuda, "state did not reside on CUDA");
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
          double value = 0.27 - 0.06*a;
          for (const auto& wave : waves) value += wave.at(shape, {i,j,k}) / (a+1);
          // A distinct phase/coordinate dependence pins multiphase field packing.
          if (a) value += 0.013*a*std::sin(2*std::numbers::pi*(i+2*j)/nx);
          host.field(a).host(i, j, k) = value;
          if (name == "spinodal_ch") {
            const auto well = value*value - 1;
            analytical_energy += dV * well*well/4;
          }
        }
    device.field(a).copy_from(host.field(a));
  }
  double energy = 0.0;
  no_bulk_transfers([&] { energy = device.lyapunov(); });
  if (name == "spinodal_ch") {
    for (const auto& wave : waves) {
      const auto w = 2*std::numbers::pi*wave.harmonic / lengths[wave.axis];
      const auto avg = wave.harmonic * 2 == shape[wave.axis] ? 1.0 : 0.5;
      analytical_energy += volume*0.125*0.5*w*w*wave.amplitude*wave.amplitude*avg;
    }
    require(scaled_error(energy, analytical_energy) < kTolerance, "analytical Helmholtz/Hermitian weights");
  }
  worst.energy = std::max(worst.energy, scaled_error(energy, host.lyapunov()));
  require(worst.energy < kTolerance, "initial Host/CUDA energy mismatch");

  host.prepare(kStageTime);
  no_bulk_transfers([&] { device.prepare(kStageTime); });
  if (host.flux_count() != 0) {
    for (int a = 0; a < model->n_fields(); ++a)
      for (int c = 0; c < (nz == 1 ? 2 : 3); ++c)
        worst.grad = std::max(worst.grad, compare(host.gradient(a, c), device.gradient(a, c), "gradient"));
    for (std::size_t b = 0; b < host.flux_count(); ++b) {
      worst.flux = std::max(worst.flux, compare(host.flux(static_cast<int>(b)),
                                                 device.flux(static_cast<int>(b)), "flux"));
    }
  }
  // The complete explicit term includes the transformed reference density.
  // Its constant mode is zero up to roundoff, unlike the divergence alone.
  if (name == "gp_varmob") {
    for (int a = 0; a < model->n_fields(); ++a) {
      // Only the fields that opt into the flux hook: an Allen-Cahn force has a
      // nonzero mean by design, so its zero mode is not required to vanish.
      if (!model->has_flux(a)) continue;
      const auto& hat = device.explicit_term(a);
      Field<std::complex<double>> readback("nhat0", hat.extent(0), hat.extent(1), hat.extent(2));
      readback.copy_from(hat);
      const double magnitude = std::abs(readback.host(0, 0, 0));
      require(magnitude < 1e-15, "composition Nhat zero mode");
      worst.zero_mode = std::max(worst.zero_mode, magnitude);
    }
  }
  for (int a = 0; a < model->n_fields(); ++a) {
    compare(host.linear(a), device.linear(a), "linear symbol");
    compare(host.nonlinear(a), device.nonlinear(a), "nonlinear symbol");
    worst.uhat = std::max(worst.uhat, compare(host.transformed(a), device.transformed(a), "uhat"));
    worst.band = std::max(worst.band, compare(host.band(a), device.band(a), "band-limited state"));
    worst.density = std::max(worst.density, compare(host.density(a), device.density(a), "density"));
    worst.nhat = std::max(worst.nhat, compare(host.explicit_term(a), device.explicit_term(a), "Nhat"));
    if (model->has_source()) {
      worst.source = std::max(worst.source, compare(host.source(a), device.source(a), "MMS source"));
    }
  }

  // Independent spectral filter anchor, NOT the Host mask implementation. A
  // deliberately strict cutoff removes exact 1/3 modes and must disagree.
  if (name == "spinodal_ch" && filter) {
    Field<double> readback("filtered", nx, ny, nz);
    readback.copy_from(device.band(0));
    double negative_gap = 0.0;
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
          double expected = 0.27, wrong = 0.27;
          for (const auto& wave : waves) {
            const auto value = wave.at(shape, {i,j,k});
            if (3*wave.harmonic <= shape[wave.axis]) expected += value;
            if (3*wave.harmonic < shape[wave.axis]) wrong += value;
          }
          const auto actual = readback.host(i,j,k);
          require(std::abs(actual - expected) < kTolerance, "independent filtered-state anchor");
          negative_gap = std::max(negative_gap, std::abs(actual - wrong));
        }
    require(negative_gap >= kNegativeControlFloor, "strict filter negative control lacks teeth");
  }

  const auto allocations = Field<double>::total_allocations();
  host.step();
  no_bulk_transfers([&] { device.step(); });
  require(Field<double>::total_allocations() == allocations, "warm step allocated a Field");
  require(device.time() == host.time() && device.time() == kStageTime + kDt,
          "CUDA step clock differs");
  for (int a = 0; a < model->n_fields(); ++a) {
    worst.output = std::max(worst.output, compare(host.field(a), device.field(a), "state after one step"));
    StateDiagnostics diag;
    no_bulk_transfers([&] { diag = device.state_diagnostics(a); });
    const auto ref = host.state_diagnostics(a);
    require(diag.finite && ref.finite, "nonfinite state after finite step");
    worst.mass = std::max(worst.mass, scaled_error(diag.mass, ref.mass));
    require(worst.mass < kTolerance, "mass reduction differs");
    if (name == "spinodal_ch")
      require(scaled_error(diag.mass, 0.27*volume) < kTolerance, "CH mass moved");
  }
  no_bulk_transfers([&] { energy = device.lyapunov(); });
  worst.energy = std::max(worst.energy, scaled_error(energy, host.lyapunov()));
  require(worst.energy < kTolerance, "updated Host/CUDA energy mismatch");

  if (thermal) {
    const double initial_enthalpy = 0.21 * volume;
    for (int step = 1; step < 6; ++step) {
      host.step();
      no_bulk_transfers([&] { device.step(); });
    }
    for (int a = 0; a < model->n_fields(); ++a)
      worst.output = std::max(worst.output, compare(host.field(a), device.field(a),
                                                   "thermal trajectory"));
    StateDiagnostics enthalpy;
    no_bulk_transfers([&] { enthalpy = device.state_diagnostics(1); });
    const double drift = scaled_error(enthalpy.mass, initial_enthalpy);
    require(enthalpy.finite && drift < kTolerance, "thermal enthalpy changed");
    worst.thermal_enthalpy = std::max(worst.thermal_enthalpy, drift);

    const auto hooks = detail::cuda_handwritten(*model);
    require(hooks.has_value(), "missing thermal derived hooks");
    const ConstFields inputs{std::cref(device.field(0)), std::cref(device.field(1))};
    const ConstFields host_inputs{std::cref(host.field(0)), std::cref(host.field(1))};
    Field<double> recovered("thermal-derived-device", nx, ny, nz, FieldResidency::Cuda);
    Field<double> reference("thermal-derived-host", nx, ny, nz);
    for (const auto* label : {"T", "alpha"}) {
      require(model->derived_field(label, host_inputs, reference), "missing Host thermal field");
      no_bulk_transfers([&] {
        require(hooks->derived_field(label, inputs, recovered), "missing CUDA thermal field");
      });
      worst.thermal_derived = std::max(worst.thermal_derived, compare(reference, recovered, label));
    }
  }
}

// Linearize the two PDEs about phi=1/2 and T=Tm. Compare to the discrete
// update, not to the continuum exponential; the implicit denominators differ.
double thermal_mode(FftKind fft, int nz) {
  constexpr double length = 2 * std::numbers::pi;
  constexpr double eps = 2e-6;
  constexpr double hp = 1.5;
  constexpr double tolerance = 1e-10;
  const ThermalPhaseFieldParams p{
      .alpha_alpha = 1.6, .alpha_beta = 0.35, .latent = 0.52, .melting = 1.3,
      .cp = 1.75, .W = 0.0, .kappa = 0.26, .L_phi = 0.73, .stabilization = 0.3};
  const ThermalPhaseField model(p);
  const SpectralGrid grid(12, 9, nz, length, length, length);
  Probe cuda(grid, model, kDt, nullptr, fft, ExecutionKind::Cuda);
  const double H0 = p.cp * p.melting - 0.5 * p.latent;
  const auto cos_mode = [nz](int j, int k) {
    return std::cos(length * (nz == 1 ? j / 9.0 : static_cast<double>(k) / nz));
  };
  double v = eps, h = -eps / 3;
  Field<double> phi("mode_phi", 12, 9, nz), H("mode_H", 12, 9, nz);
  for (int k = 0; k < nz; ++k)
    for (int j = 0; j < 9; ++j)
      for (int i = 0; i < 12; ++i) {
        phi.host(i,j,k) = 0.5 + v * cos_mode(j,k);
        H.host(i,j,k) = H0 + h * cos_mode(j,k);
      }
  cuda.field(0).copy_from(phi);
  cuda.field(1).copy_from(H);
  const double A = 0.5 * (p.alpha_alpha + p.alpha_beta) / p.cp;
  double worst = 0;
  for (int step = 0; step < 20; ++step) {
    // k²=1 for this single harmonic. The H part of the explicit flux
    // cancels the reference subtraction at linear order.
    const double dT = (h + p.latent * hp * v) / p.cp;
    const double next_v = ((1 + kDt * p.stabilization) * v -
        kDt * p.L_phi * p.latent * hp / p.melting * dT) /
        (1 + kDt * (p.stabilization + p.L_phi * p.kappa));
    const double next_h = (h - kDt * A * p.latent * hp * v) / (1 + kDt * A);
    v = next_v;
    h = next_h;
    no_bulk_transfers([&] { cuda.step(); });
    phi.copy_from(cuda.field(0));
    H.copy_from(cuda.field(1));
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < 9; ++j)
        for (int i = 0; i < 12; ++i) {
          const double mode = cos_mode(j,k);
          const double e = std::max(std::abs(phi.host(i,j,k) - (0.5 + v * mode)),
                                    std::abs(H.host(i,j,k) - (H0 + h * mode)));
          require(e < tolerance, "thermal discrete linearized trajectory");
          worst = std::max(worst, e);
        }
  }
  require(std::abs(v - eps) > 100 * tolerance, "thermal linearized fixture barely evolves");
  return worst;
}

// Precompute a manufactured state whose exact c, mu and div(M grad mu)
// contain only harmonics 0..4, all strictly below the 2/3 cutoff.
double gp_operator(FftKind fft, bool three_d) {
  constexpr double period = 2 * std::numbers::pi;
  constexpr int points = 18;
  constexpr double equilibrium_mu = 0.1;
  constexpr double concentration_beta = 0.2;
  constexpr double concentration_gap = 0.5;
  constexpr double mobility = 0.05;
  const Shape shape{points, 9, three_d ? points : 1};
  const auto [nx, ny, nz] = shape;
  const SpectralGrid grid(nx, ny, nz, period, period, period);
  struct Case {
    const char* model;
    double dref;
    bool variable;
    bool equilibrium;
  };
  double worst = 0;
  for (const auto spec : {Case{"gp_fixture", 0.0625, false, true},
                          Case{"gp_fixture", 0.0625, false, false},
                          Case{"gp_fixture_dref", 0.5, false, false},
                          Case{"gp_varmob", 0.0625, true, false}}) {
    const auto model = generated::make_model(spec.model);
    Probe cuda(grid, *model, kDt, nullptr, fft, ExecutionKind::Cuda);
    Field<double> phi("phi", nx, ny, nz), c("c", nx, ny, nz);
    std::array<double, points> values{}, exact_rhs{};
    double rhs_peak = 0;
    for (int i = 0; i < points; ++i) {
      const double x = period * i / points;
      const double v = 0.45 + 0.14 * std::cos(x);
      const double dx_v = -0.14 * std::sin(x);
      const double h = v * v * (3 - 2 * v);
      const double dx_h = 6 * v * (1 - v) * dx_v;
      const double delta_mu = spec.equilibrium ? 0.0 : 0.02 + 0.035 * std::sin(x);
      const double dx_mu = spec.equilibrium ? 0.0 : 0.035 * std::cos(x);
      const double lap_mu = spec.equilibrium ? 0.0 : -0.035 * std::sin(x);
      const double M = mobility * (spec.variable ? 1 - 0.5 * h : 1);
      const double dx_M = spec.variable ? -0.5 * mobility * dx_h : 0;
      values[i] = concentration_beta + concentration_gap * h + (1.2 - 0.4 * h) * delta_mu;
      exact_rhs[i] = M * lap_mu + dx_M * dx_mu;
      rhs_peak = std::max(rhs_peak, std::abs(exact_rhs[i]));
    }
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
          const int sample = three_d ? k : i;
          phi.host(i,j,k) = 0.45 + 0.14 * std::cos(period * sample / points);
          c.host(i,j,k) = values[sample];
        }
    cuda.field(0).copy_from(phi);
    cuda.field(1).copy_from(c);
    if (spec.equilibrium) {
      Field<double> mu("recovered mu", nx, ny, nz, FieldResidency::Cuda);
      const ConstFields state{std::cref(cuda.field(0)), std::cref(cuda.field(1))};
      const auto hooks = detail::cuda_thermodynamics(*model);
      no_bulk_transfers([&] { require(hooks.derived_field("mu", state, mu), "missing GP mu"); });
      phi.copy_from(mu);
      for (std::size_t i = 0; i < phi.size(); ++i)
        require(std::abs(phi.data()[i] - equilibrium_mu) < kTolerance, "GP coexistence mu");
    } else {
      require(rhs_peak > 1e-3, "GP manufactured operator fixture is too weak");
    }
    no_bulk_transfers([&] { cuda.prepare(kStageTime); });
    const auto [sx, sy, sz] = cuda.explicit_term(1).shape3();
    Field<Complex> n("nhat", sx, sy, sz), u("chat", sx, sy, sz), l("Lhat", sx, sy, sz);
    n.copy_from(cuda.explicit_term(1));
    u.copy_from(cuda.transformed(1));
    l.copy_from(cuda.linear(1));
    const double cells = static_cast<double>(nx) * ny * nz;
    for (int k = 0; k < sz; ++k)
      for (int j = 0; j < sy; ++j)
        for (int i = 0; i < sx; ++i) {
          const int mode = three_d ? k : i;
          Complex expected{};
          if (j == 0 && (three_d ? i == 0 : k == 0)) {
            for (int q = 0; q < points; ++q)
              expected += exact_rhs[q] * std::polar(1.0, -period * mode * q / points) /
                          static_cast<double>(points);
            // The below-cut reference terms cancel; the applied L still
            // carries the declared diffusivity (including the 8x fixture).
            if (mode <= 4)
              require(std::abs(l.host(i,j,k) + spec.dref * mode * mode) < kTolerance,
                      "GP reference diffusivity symbol");
          }
          const auto assembled = (l.host(i,j,k) * u.host(i,j,k) + n.host(i,j,k)) / cells;
          const double error = std::abs(assembled - expected);
          require(error < kTolerance, "GP manufactured composition operator");
          worst = std::max(worst, error);
        }
  }
  return worst;
}

template <class Error, class Fn>
void must_refuse(Fn run, std::string_view reason) {
  try {
    run();
  } catch (const Error& error) {
    require(std::string_view(error.what()).find(reason) != std::string_view::npos,
            error.what());
    return;
  }
  throw std::runtime_error("expected refusal");
}

void check_refusals_and_nonfinite() {
  const SpectralGrid grid(12, 9, 6.0, 5.0);
  const PoreMigration unsupported;
  must_refuse<std::invalid_argument>([&] {
    Probe solver(grid, unsupported, kDt, nullptr, FftKind::R2C, ExecutionKind::Cuda);
  }, "unsupported model");
  const auto ch = generated::make_model("spinodal_ch");
  Probe solver(grid, *ch, kDt, nullptr, FftKind::R2C, ExecutionKind::Cuda);
  for (double invalid : {std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity()}) {
    Field<double> bad("nonfinite_input", 12, 9);
    std::fill_n(bad.data(), bad.size(), 1.0);
    bad.data()[bad.size()-2] = invalid;
    solver.field(0).copy_from(bad);
    StateDiagnostics diag;
    no_bulk_transfers([&] { diag = solver.state_diagnostics(0); });
    require(!diag.finite && std::isnan(diag.mass), "nonfinite field escaped device diagnostics");
  }
}
}  // namespace

/**
 * \brief Run the single-step CUDA assembly gate.
 * \param argc Argument count forwarded to Runtime.
 * \param argv First argument selects the dimension.
 * \return Zero on success.
 */
int main(int argc, char** argv) {
  const auto mode = argc == 2 ? std::string_view(argv[1]) : "2";
  Runtime::init(argc, argv);
  int status = 0;
  try {
    const auto nz = mode == "3" ? 6 : 1;
    Errors errors;
    double thermal_linear = 0, grand_potential_operator = 0;
    for (auto fft : {FftKind::R2C, FftKind::C2C}) {
      for (auto shape : {Shape{12,9,nz}, Shape{9,11,nz}}) {
        check_step(shape, fft, "spinodal_ch", true, true, errors);
        check_step(shape, fft, "spinodal_ch", false, true, errors);
      }
      check_step({12,9,nz}, fft, "spinodal_ch", false, false, errors);
      check_step({9,11,nz}, fft, "mms_ac", false, true, errors);
      check_step({12,9,nz}, fft, "grain_growth", false, true, errors);
      check_step({12,9,nz}, fft, "gp_fixture", false, true, errors);
      check_step({12,9,nz}, fft, "gp_varmob", false, true, errors);
      check_step({12,9,nz}, fft, "thermal", false, true, errors);
      thermal_linear = std::max(thermal_linear, thermal_mode(fft, nz));
      grand_potential_operator = std::max(grand_potential_operator, gp_operator(fft, nz > 1));
    }
    if (nz == 1) check_refusals_and_nonfinite();
    std::cout << "PASS CUDA " << mode << "D step, maximum scaled errors:"
              << " uhat=" << errors.uhat << " band=" << errors.band
              << " density=" << errors.density << " nhat=" << errors.nhat
              << " source=" << errors.source << " output=" << errors.output
              << " mass=" << errors.mass << " energy=" << errors.energy
              << " flux=" << errors.flux << " grad=" << errors.grad
              << " zero_mode=" << errors.zero_mode
              << " thermal_derived=" << errors.thermal_derived
              << " thermal_enthalpy=" << errors.thermal_enthalpy
              << " thermal_linear=" << thermal_linear
              << " gp_operator=" << grand_potential_operator << '\n';
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    status = 1;
  }
  Runtime::finalize();
  return status;
}
