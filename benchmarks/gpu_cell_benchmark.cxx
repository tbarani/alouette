// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file gpu_cell_benchmark.cxx
 * \brief Time matched Host and CUDA thermal and elastic cell solves.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace alouette;
using Clock = std::chrono::steady_clock;
namespace thermal = alouette::homogenization::thermal;
namespace elastic = alouette::homogenization::mechanics;

constexpr int kMaxIter = 2500;
constexpr double kTolerance = 1e-8;
constexpr double kReferenceMidpoint = std::numeric_limits<double>::quiet_NaN();
constexpr double kPerturbation = 0.03;
constexpr double kPeriod = 2.0 * std::numbers::pi;

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

void initialize(Field<double>& grad, Field<double>& seed, double load) {
  const int nx = grad.extent(0);
  for (int j = 0; j < nx; ++j)
    for (int i = 0; i < nx; ++i)
      seed.host(i,j) = load + kPerturbation *
          std::sin(kPeriod * i / nx) * std::cos(kPeriod * j / nx);
  grad.copy_from(seed);
}

void run(ExecutionKind backend, bool mechanics, int n, int samples) {
  const auto exec = backend == ExecutionKind::Cuda ? "cuda" : "host";
  const auto physics = mechanics ? "elastic" : "thermal";
  const SpectralGrid grid(n, n, static_cast<double>(n), static_cast<double>(n));
  Field<double> lambda("voxel property", n, n);
  Field<double> mu("shear modulus", n, n);
  Field<double> seed("initial iterate", n, n);
  // Example 12/13's approximately 25% circular inclusion, sampled on
  // voxel centres. No output or checkpointing in this timing.
  const double r = n * std::sqrt(0.25 / std::numbers::pi);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const double x = i + 0.5 - n/2.0, y = j + 0.5 - n/2.0;
      const bool disk = x*x + y*y < r*r;
      lambda.host(i,j) = mechanics ? (disk ? 4.0 : 0.4) : (disk ? 100.0 : 1.0);
      mu.host(i,j) = lambda.host(i,j);
    }
  auto* comm = Runtime::mpi_comm();
  std::puts("backend,problem,n,sample,setup_s,prepare_s,solve_s,iterations,max_eta,response0,response1");
  // One untimed warmup (sample zero), then independent cell constructions.
  for (int sample = 0; sample <= samples; ++sample) {
    auto start = Clock::now();
    double setup = 0.0, prepare = 0.0, solve = 0.0, max_eta = 0.0;
    int iterations = 0;
    std::array<double, 2> response{};
    if (mechanics) {
      elastic::MechanicsCell cell(grid, comm, lambda, mu, elastic::GreenOperatorKind::WillotHEX1,
          kReferenceMidpoint, kReferenceMidpoint, true, FftKind::R2C, backend);
      setup = elapsed(start);
      for (int l = 0; l < 2; ++l) {
        const int component = l == 0 ? 0 : 3; // xx and true xy shear
        std::array<double,elastic::kSymComponents> e{};
        e[component] = 1.0;
        start = Clock::now();
        cell.set_applied_strain(e);
        for (int a = 0; a < elastic::kSymComponents; ++a) initialize(cell.strain(a), seed, e[a]);
        prepare += elapsed(start);
        start = Clock::now();
        if (!cell.solve(kMaxIter,kTolerance)) throw std::runtime_error("elastic load failed to converge");
        solve += elapsed(start);
        iterations += cell.iterations();
        max_eta = std::max(max_eta, cell.residual());
        response[l] = cell.mean_stress(component);
      }
    } else {
      thermal::ThermalCell cell(grid, comm, lambda, thermal::GreenOperatorKind::WillotFD,
          thermal::FaceRule::HarmonicMean, kReferenceMidpoint, true, FftKind::R2C, backend);
      setup = elapsed(start);
      for (int l = 0; l < 2; ++l) {
        std::array<double,3> e{};
        e[l] = 1.0;
        start = Clock::now();
        cell.set_applied_gradient(e);
        for (int a = 0; a < 2; ++a) initialize(cell.gradient(a), seed, e[a]);
        prepare += elapsed(start);
        start = Clock::now();
        if (!cell.solve(kMaxIter,kTolerance)) throw std::runtime_error("thermal load failed to converge");
        solve += elapsed(start);
        iterations += cell.iterations();
        max_eta = std::max(max_eta, cell.residual());
        response[l] = cell.effective(l,l);
      }
    }
    if (sample > 0)
      std::printf("%s,%s,%d,%d,%.9g,%.9g,%.9g,%d,%.9g,%.12g,%.12g\n", exec, physics,
          n, sample, setup, prepare, solve, iterations, max_eta, response[0], response[1]);
  }
}
}  // namespace

/// \brief Run the single-rank, two-load cell timing.
/// \param argc Argument count.
/// \param argv Arguments: host|cuda, thermal|elastic, grid side, number of samples.
/// \return Zero on successful timings, otherwise nonzero.
int main(int argc, char** argv) {
  int rc = 0;
  try {
    if (argc != 5) throw std::invalid_argument("usage: gpu_cell_benchmark host|cuda thermal|elastic N samples");
    const std::string_view exec = argv[1], physics = argv[2];
    if ((exec != "host" && exec != "cuda") || (physics != "thermal" && physics != "elastic"))
      throw std::invalid_argument("unknown backend or cell type");
    const int n = std::stoi(argv[3]), samples = std::stoi(argv[4]);
    if (n < 4 || samples < 1) throw std::invalid_argument("N must be >= 4 and samples >= 1");
    alouette::Runtime::init(argc, argv);
    int ranks = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (ranks != 1) throw std::invalid_argument("benchmark requires one MPI rank");
    run(exec == "cuda" ? ExecutionKind::Cuda : ExecutionKind::Host, physics == "elastic", n, samples);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
