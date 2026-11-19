// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file gpu_step_benchmark.cxx
 * \brief Time paired output-free Host and resident CUDA Cahn–Hilliard steps.
 * \author Tommaso Barani
 */
#include "alouette/time/StabilizedSemiImplicit.h"
#include "free_energy_registry.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
using namespace alouette;
using Shape = std::array<int, 3>;
using Clock = std::chrono::steady_clock;
constexpr double kDt = 0.02;
constexpr int kWarm = 3;
constexpr int kSteps = 12;
constexpr int kTrials = 5;
constexpr double kTolerance = 1e-10;

double timed_steps(StabilizedSemiImplicit& solver) {
  const auto start = Clock::now();
  for (int i = 0; i < kSteps; ++i) solver.step();
  const auto elapsed = Clock::now() - start;
  return std::chrono::duration<double, std::milli>(elapsed).count() / kSteps;
}

void run(const Model& model, const Shape& shape, FftKind kind) {
  const auto [nx, ny, nz] = shape;
  const SpectralGrid grid(nx, ny, nz, static_cast<double>(nx),
                          static_cast<double>(ny), static_cast<double>(nz));
  StabilizedSemiImplicit host(grid, model, kDt, nullptr, kind);
  StabilizedSemiImplicit gpu(grid, model, kDt, nullptr, kind, ExecutionKind::Cuda);
  Field<double> initial("initial", nx, ny, nz), result("readback", nx, ny, nz);
  constexpr auto tau = 2.0 * std::numbers::pi;
  for (int k = 0; k < nz; ++k)
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        const auto x = tau * i / nx;
        const auto y = tau * j / ny;
        const auto z = tau * k / nz;
        initial.host(i,j,k) = 0.3 + 0.03 * std::sin(7*x - 3*y + z) +
                               0.02 * std::cos(5*x + 9*y - 2*z);
      }
  const auto measured = [&](StabilizedSemiImplicit& solver) {
    solver.field(0).copy_from(initial);
    solver.set_time(0);
    for (int i = 0; i < kWarm; ++i) solver.step();
    const auto before = field_transfers();
    const auto ms = timed_steps(solver);
    const auto after = field_transfers();
    if (before.host_to_device_bytes != after.host_to_device_bytes ||
        before.device_to_host_bytes != after.device_to_host_bytes) {
      throw std::runtime_error("bulk transfers during timed steps");
    }
    return ms;
  };
  std::array<double, kTrials> cpu{}, cuda{};
  double max_error = 0.0;
  for (int i = 0; i < kTrials; ++i) {
    if (i % 2 == 0) {
      cpu[i] = measured(host);
      cuda[i] = measured(gpu);
    } else {
      cuda[i] = measured(gpu);
      cpu[i] = measured(host);
    }
    result.copy_from(gpu.field(0));
    const auto* reference = host.field(0).data();
    const auto* tested = result.data();
    for (std::size_t j = 0; j < result.size(); ++j) {
      const auto error = std::abs(tested[j] - reference[j]);
      if (!(error < kTolerance)) throw std::runtime_error("timed CUDA result differs from Host");
      max_error = std::max(max_error, error);
    }
  }
  std::sort(cpu.begin(), cpu.end());
  std::sort(cuda.begin(), cuda.end());
  const auto h = cpu[kTrials / 2], d = cuda[kTrials / 2];
  std::cout << nx << 'x' << ny << 'x' << nz << ' '
            << (kind == FftKind::R2C ? "r2c" : "c2c")
            << " host_ms=" << h << " [" << cpu.front() << ',' << cpu.back() << ']'
            << " cuda_ms=" << d << " [" << cuda.front() << ',' << cuda.back() << ']'
            << " speedup=" << h/d << " max_abs_error=" << max_error << '\n';
}
}  // namespace

/**
 * \brief Run all paired CH cases in one single-rank process.
 * \param argc Argument count forwarded to Runtime.
 * \param argv Argument vector forwarded to Runtime.
 * \return Zero on agreement; otherwise no performance claim.
 */
int main(int argc, char** argv) {
  Runtime::init(argc, argv);
  int status = 0;
  try {
    const auto model = generated::make_model("spinodal_ch");
    std::cout << std::setprecision(6) << "CH: " << kTrials << " trials, " << kWarm
              << " warmup and " << kSteps << " timed steps per trial; median [min,max]\n";
    for (const Shape shape : {Shape{256,256,1}, Shape{1024,1024,1}, Shape{128,128,128}}) {
      for (const auto kind : {FftKind::R2C, FftKind::C2C}) run(*model, shape, kind);
    }
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    status = 1;
  }
  Runtime::finalize();
  return status;
}
