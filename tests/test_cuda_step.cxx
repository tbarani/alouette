// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_cuda_step.cxx
 * \brief Compare one stabilized CUDA stage and its constituent buffers to Host.
 * \author Tommaso Barani
 */
#include "alouette/time/StabilizedSemiImplicit.h"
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
  const auto& source(int a) const { return src_[a]; }
};

void require(bool ok, std::string_view what) {
  if (!ok) throw std::runtime_error(std::string(what));
}

struct Errors {
  double uhat{}, band{}, density{}, nhat{}, source{}, output{}, mass{}, energy{};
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
  const auto model = generated::make_model(std::string(name));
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
  for (int a = 0; a < model->n_fields(); ++a) {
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
  const auto gp = generated::make_model("gp_fixture");
  must_refuse<std::invalid_argument>([&] {
    Probe solver(grid, *gp, kDt, nullptr, FftKind::R2C, ExecutionKind::Cuda);
  }, "unsupported model");
  const auto ch = generated::make_model("spinodal_ch");
  Probe solver(grid, *ch, kDt, nullptr, FftKind::R2C, ExecutionKind::Cuda);
  must_refuse<std::logic_error>([&] { solver.save_checkpoint("not_written.h5"); }, "CUDA I/O");
  must_refuse<std::logic_error>([&] { solver.load_checkpoint("not_read.h5"); }, "CUDA I/O");
  must_refuse<std::logic_error>([&] { solver.run_manifest(); }, "CUDA I/O");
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
 * \brief Run the single-step CUDA assembly gate or its two-rank refusal leg.
 * \param argc Argument count forwarded to Runtime.
 * \param argv First argument selects the dimension or MPI refusal.
 * \return Zero on success.
 */
int main(int argc, char** argv) {
  const auto mode = argc == 2 ? std::string_view(argv[1]) : "2";
  Runtime::init(argc, argv);
  int status = 0;
  try {
    if (mode == "--refuse-mpi") {
      const auto ch = generated::make_model("spinodal_ch");
      const SpectralGrid grid(12, 9, 6.0, 5.0);
      must_refuse<std::invalid_argument>([&] {
        Probe solver(grid, *ch, kDt, nullptr, FftKind::R2C, ExecutionKind::Cuda);
      }, "single-rank");
      std::cout << "PASS coordinated scope: single-rank CUDA plan refused\n";
    } else {
      const auto nz = mode == "3" ? 6 : 1;
      Errors errors;
      for (auto fft : {FftKind::R2C, FftKind::C2C}) {
        for (auto shape : {Shape{12,9,nz}, Shape{9,11,nz}}) {
          check_step(shape, fft, "spinodal_ch", true, true, errors);
          check_step(shape, fft, "spinodal_ch", false, true, errors);
        }
        check_step({12,9,nz}, fft, "spinodal_ch", false, false, errors);
        check_step({9,11,nz}, fft, "mms_ac", false, true, errors);
        check_step({12,9,nz}, fft, "grain_growth", false, true, errors);
      }
      if (nz == 1) check_refusals_and_nonfinite();
      std::cout << "PASS CUDA " << mode << "D step, maximum scaled errors:"
                << " uhat=" << errors.uhat << " band=" << errors.band
                << " density=" << errors.density << " nhat=" << errors.nhat
                << " source=" << errors.source << " output=" << errors.output
                << " mass=" << errors.mass << " energy=" << errors.energy << '\n';
    }
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    status = 1;
  }
  Runtime::finalize();
  return status;
}
