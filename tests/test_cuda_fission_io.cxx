// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_cuda_fission_io.cxx
 * \brief G8: staged FissionGas CUDA frames, restart and the seven derived arrays.
 * \author Tommaso Barani
 */
#include "alouette/core/Execution.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/models/FissionGas.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "../src/models/DeviceThermodynamics.h"

#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace alouette;
constexpr double kDt = 0.011;
constexpr int kSteps = 4;
constexpr int kNx = 16;
constexpr int kNy = 11;
constexpr double kLx = 6.0;
constexpr double kLy = 5.0;
constexpr double kTolerance = 1e-10;
constexpr double kDerivedTolerance = 1e-11;
// Mirrored by tests/python/cuda_fission_io.py, which recomputes rho_g and
// rho_v from the frame's own evolved arrays.
constexpr double kAtomicVolume = 0.5;
constexpr std::array<std::string_view, 7> kDerived{
    "mu_g", "mu_v", "chi_g", "chi_v", "h", "rho_g", "rho_v"};

void require(bool ok, std::string_view what) {
  if (!ok) throw std::runtime_error(std::string(what));
}

// The non-dimensional three-phase fixture from test_cuda_step.cxx: the bubble
// plus two grains, an asymmetric interaction table, transport parameters that
// differ from every default, and an active production rate so the evolved and
// derived arrays move between the two frames. A companion that hardcodes
// Kim's SI set cannot pass it.
FissionGasParams fixture() {
  FissionGasParams p;
  p.phases = 3;
  p.interaction = {0.0, 0.6, 1.1,
                   0.6, 0.0, 2.4,
                   1.1, 2.4, 0.0};
  p.barrier_coeff = 1.9;
  p.kappa = 0.35;
  p.mobility = 0.08;
  p.atomic_volume = kAtomicVolume;
  p.gas = FissionGasSpecies{1.3, 4.1, 0.02, 0.47};
  p.vacancy = FissionGasSpecies{1.7, 3.6, 0.01, 0.53};
  p.diffusivity_gas = 0.21;
  p.diffusivity_vacancy = 0.34;
  p.reference_diffusivity_gas = 0.19;
  p.reference_diffusivity_vacancy = 0.29;
  p.production_gas = 0.05;
  p.production_vacancy = 0.025;
  p.stabilization = 0.15;
  return p;
}

// Positive order parameters and inventories on a global-index sinusoid: Q > 0
// (the switching denominator) and every species inversion stays in its
// positive-susceptibility branch. The z coordinate vanishes in 2D.
void fill(StabilizedSemiImplicit& solver) {
  const auto [nx, ny, nz] = solver.field(0).shape3();
  const SpectralGrid& grid = solver.grid();
  Field<double> host("initial", nx, ny, nz);
  for (int a = 0; a < solver.n_fields(); ++a) {
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
          const int gx = solver.local_x0() + i;
          const int gy = solver.local_y0() + j;
          const int gz = solver.local_z0() + k;
          const double x = 2.0 * std::numbers::pi * gx / grid.Nx;
          const double y = 2.0 * std::numbers::pi * gy / grid.Ny;
          const double z = 2.0 * std::numbers::pi * gz / grid.Nz;
          const double base = a < 3 ? 0.62 - 0.24 * a : 0.31 + 0.07 * (a - 3);
          const double amplitude = a < 3 ? 0.06 : 0.03;
          host.host(i, j, k) = base + amplitude * std::sin((1 + a) * x + z) *
                                          std::cos((2.0 - 0.5 * a) * y);
        }
    solver.field(a).copy_from(host);
  }
}

// Exact-byte restart comparison: the checkpoint has no derived state, so the
// loaded state IS the state and any changed byte is a restart bug.
void identical(const StabilizedSemiImplicit& a, const StabilizedSemiImplicit& b,
               std::string_view what) {
  require(a.time() == b.time(), what);
  const auto [nx, ny, nz] = a.field(0).shape3();
  Field<double> lhs("lhs", nx, ny, nz);
  Field<double> rhs("rhs", nx, ny, nz);
  for (int n = 0; n < a.n_fields(); ++n) {
    require(a.field(n).shape3() == b.field(n).shape3(), what);
    lhs.copy_from(a.field(n));
    rhs.copy_from(b.field(n));
    require(std::memcmp(lhs.data(), rhs.data(), lhs.size() * sizeof(double)) == 0, what);
  }
}

void compare(const StabilizedSemiImplicit& a, const StabilizedSemiImplicit& b,
             double tolerance, std::string_view what) {
  require(a.time() == b.time(), what);
  const auto [nx, ny, nz] = a.field(0).shape3();
  Field<double> lhs("lhs", nx, ny, nz);
  Field<double> rhs("rhs", nx, ny, nz);
  for (int n = 0; n < a.n_fields(); ++n) {
    lhs.copy_from(a.field(n));
    rhs.copy_from(b.field(n));
    for (std::size_t i = 0; i < lhs.size(); ++i) {
      const double scale = std::max(1.0, std::abs(rhs.data()[i]));
      require(std::abs(lhs.data()[i] - rhs.data()[i]) / scale < tolerance, what);
    }
  }
}

// The Host callable on a staged copy of the device state: the same-step
// reference the Python verifier compares each frame's derived arrays against.
std::vector<std::vector<double>> derived_reference(const FissionGas& model,
                                                   const StabilizedSemiImplicit& solver) {
  const auto [nx, ny, nz] = solver.field(0).shape3();
  std::vector<Field<double>> staged;
  staged.reserve(static_cast<std::size_t>(model.n_fields()));
  for (int a = 0; a < model.n_fields(); ++a) {
    staged.emplace_back("staged", nx, ny, nz);
    staged.back().copy_from(solver.field(a));
  }
  ConstFields views;
  for (const auto& field : staged) views.emplace_back(std::cref(field));
  std::vector<std::vector<double>> columns;
  columns.reserve(kDerived.size());
  for (const auto name : kDerived) {
    Field<double> out(std::string(name), nx, ny, nz);
    require(model.derived_field(std::string(name), views, out),
            "missing Host fission-gas derived field");
    columns.emplace_back(out.data(), out.data() + out.size());
  }
  return columns;
}

// The resident hooks on the SAME device state, compared to the Host callable
// before the reference is used for the frame comparison. This is the resident
// leg of the acceptance criterion: the array in the file must be backed by a
// device computation, not only by a Host one.
void compare_resident(const FissionGas& model, const StabilizedSemiImplicit& solver,
                      const std::vector<std::vector<double>>& reference,
                      double& worst) {
  const auto hooks = detail::cuda_handwritten(model);
  require(hooks.has_value(), "missing fission-gas CUDA companion");
  ConstFields inputs;
  for (int a = 0; a < solver.n_fields(); ++a)
    inputs.emplace_back(std::cref(solver.field(a)));
  const auto [nx, ny, nz] = solver.field(0).shape3();
  for (std::size_t n = 0; n < kDerived.size(); ++n) {
    Field<double> device(std::string(kDerived[n]), nx, ny, nz, FieldResidency::Cuda);
    require(hooks->derived_field(std::string(kDerived[n]), inputs, device),
            "missing CUDA fission-gas derived field");
    Field<double> readback("readback", nx, ny, nz);
    readback.copy_from(device);
    const auto& want = reference[n];
    for (std::size_t i = 0; i < readback.size(); ++i) {
      const double scale = std::max(1.0, std::abs(want[i]));
      const double error = std::abs(readback.data()[i] - want[i]) / scale;
      require(error < kDerivedTolerance, "resident fission-gas derived field differs");
      worst = std::max(worst, error);
    }
  }
}

// A self-describing binary sidecar: a text header plus the seven arrays in
// kDerived order, C order (nz, ny, nx), so the Python verifier can compare the
// real VTK frame values against this same-step Host-callable reference.
void write_reference(const std::string& path, double time, int nz,
                     const std::vector<std::vector<double>>& columns) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  require(out.good(), "cannot open the derived reference sidecar");
  out << "ALOUETTE-FISSION-DERIVED 1\n"
      << columns.size() << ' ' << kNx << ' ' << kNy << ' ' << nz << '\n'
      << std::setprecision(17) << time << '\n';
  for (const auto name : kDerived) out << name << ' ';
  out << '\n';
  for (const auto& column : columns)
    out.write(reinterpret_cast<const char*>(column.data()),
              static_cast<std::streamsize>(column.size() * sizeof(double)));
  out.flush();
  require(out.good(), "cannot write the derived reference sidecar");
}

/**
 * \brief One serial FFT kind: frames, seven derived arrays, restart.
 * \param directory Output directory for this kind.
 * \param kind FFT kind under test.
 * \param model The fission-gas model (borrowed for the whole run).
 * \param nz Number of z planes (one in 2D).
 * \return The worst resident-vs-Host derived error.
 */
double run_kind(const std::string& directory, FftKind kind, const FissionGas& model, int nz) {
  const SpectralGrid grid(kNx, kNy, nz, kLx, kLy, nz == 1 ? 1.0 : 4.0);
  StabilizedSemiImplicit device(grid, model, kDt, nullptr, kind, ExecutionKind::Cuda);
  require(device.execution() == ExecutionKind::Cuda, "CUDA execution was not selected");
  require(device.field(0).residency() == FieldResidency::Cuda, "state did not reside on CUDA");
  fill(device);

  ConstFields fields;
  for (int a = 0; a < model.n_fields(); ++a)
    fields.emplace_back(std::cref(device.field(a)));
  OutputSeries out(directory, "fission", output_grid(device.grid()), nullptr);
  for (int a = 0; a < model.n_fields(); ++a)
    out.add("u" + std::to_string(a), device.field(a));
  for (const auto name : kDerived) out.add_derived(std::string(name), model, fields);

  out.write(device.time());
  write_reference(directory + "/derived_f0.bin", device.time(), nz,
                  derived_reference(model, device));
  for (int step = 0; step < kSteps; ++step) device.step();
  out.write(device.time());
  const auto reference = derived_reference(model, device);
  write_reference(directory + "/derived_f1.bin", device.time(), nz, reference);

  double worst = 0.0;
  compare_resident(model, device, reference, worst);
  require(device.time() == kSteps * kDt, "staged CUDA clock");

  const std::string checkpoint = directory + "/fission.h5";
  device.save_checkpoint(checkpoint);
  // The checkpoint must restore EVERY field byte for byte and the clock, on
  // both executions. Host performs the ordinary staged read; CUDA performs the
  // upload path. A shared field layout means the same bytes must come back.
  StabilizedSemiImplicit host(grid, model, kDt, nullptr, kind, ExecutionKind::Host);
  host.load_checkpoint(checkpoint);
  identical(device, host, "Host restart changed fission-gas bytes or the clock");
  StabilizedSemiImplicit cuda_restart(grid, model, kDt, nullptr, kind, ExecutionKind::Cuda);
  cuda_restart.load_checkpoint(checkpoint);
  identical(device, cuda_restart, "CUDA restart changed fission-gas bytes or the clock");

  // A checkpoint is a sufficient state for this scheme: one continuation step
  // from the freshly loaded state equals the original solver's step, exactly
  // on the device and to assembly tolerance against the Host.
  device.step();
  cuda_restart.step();
  identical(device, cuda_restart, "CUDA restart continuation changed the trajectory");
  host.step();
  compare(device, host, kTolerance, "Host restart continuation differs from CUDA");
  return worst;
}
}  // namespace

/**
 * \brief Run the serial staged-I/O fission-gas gate for both FFT kinds.
 * \param argc Argument count.
 * \param argv Output directory and dimension (2 or 3).
 * \return Zero on success.
 */
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const std::string_view dimension(argv[2]);
  if (dimension != "2" && dimension != "3") return 2;
  const int nz = dimension == "2" ? 1 : 5;
  Runtime::init(argc, argv);
  int status = 0;
  try {
    const FissionGas model(fixture());
    double worst = 0.0;
    for (const auto kind : {FftKind::R2C, FftKind::C2C}) {
      const std::string label = kind == FftKind::R2C ? "r2c" : "c2c";
      worst = std::max(worst, run_kind(std::string(argv[1]) + "/" + label, kind, model, nz));
    }
    std::cout << "PASS serial " << dimension << "D FissionGas CUDA staged I/O: r2c+c2c frames carry "
              << model.n_fields() << " evolved fields and " << kDerived.size()
              << " fresh derived fields; Host and CUDA checkpoints byte-exact; "
                 "resident-vs-Host derived error "
              << worst << '\n';
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    status = 1;
  }
  Runtime::finalize();
  return status;
}
