// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_cuda_distributed.cxx
 * \brief G7: distributed CUDA FFT correctness on a shared device.
 * \author Tommaso Barani
 */
#include "alouette/core/Collective.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/CudaFft.h"
#include "alouette/io/Output.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "alouette/models/FissionGas.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/models/PoreMigration.h"
#include "free_energy_registry.h"
#include "../src/models/DeviceThermodynamics.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace alouette;
constexpr double kDt = 0.011;
constexpr int kSteps = 8;
constexpr double kFieldTolerance = 1e-11;
constexpr double kEnergyTolerance = 1e-10;

void require(bool ok, std::string_view what) {
  if (!ok) throw std::runtime_error(std::string(what));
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
  throw std::runtime_error("expected a coordinated refusal containing: " +
                           std::string(reason));
}

// A coordinated refusal must name the FIRST failing rank and the failing
// operation: a local throw that only one rank saw cannot satisfy both, so this
// is what separates a collective guard from a stranded peer.
template <class Fn>
void must_refuse_at(int expected_rank, Fn run, std::string_view label) {
  try {
    run();
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    require(message.find("rank " + std::to_string(expected_rank) + ":") !=
                std::string::npos,
            message);
    require(message.find(std::string(label)) != std::string::npos, message);
    return;
  }
  throw std::runtime_error("expected a coordinated refusal containing: " +
                           std::string(label) + " from rank " +
                           std::to_string(expected_rank));
}

std::string uuid_text(const Runtime::CudaPlacement& p) {
  constexpr char hex[] = "0123456789abcdef";
  std::string out = "GPU-";
  for (std::size_t b = 0; b < p.uuid.size(); ++b) {
    if (b == 4 || b == 6 || b == 8 || b == 10) out.push_back('-');
    out.push_back(hex[p.uuid[b] >> 4]);
    out.push_back(hex[p.uuid[b] & 0xf]);
  }
  return out;
}

// Deterministic global-index initial condition; local slabs must use global
// coordinates or every rank would fill a different part of the same field.
void fill(StabilizedSemiImplicit& solver) {
  const auto [nx, ny, nz] = solver.field(0).shape3();
  Field<double> host("ic", nx, ny, nz);
  const SpectralGrid& g = solver.grid();
  for (int a = 0; a < solver.n_fields(); ++a) {
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
          const int gx = solver.local_x0() + i;
          const int gy = solver.local_y0() + j;
          const int gz = solver.local_z0() + k;
          host.host(i, j, k) = a == 0 ?
               0.21 + 0.08 * std::sin(2.0 * std::numbers::pi * gx / g.Nx) *
                          std::cos(2.0 * std::numbers::pi * gy / g.Ny) +
                      0.05 * std::cos(2.0 * std::numbers::pi * (gx + 2 * gy) / g.Nx) *
                          std::sin(2.0 * std::numbers::pi * gz / g.Nz) :
               1.4 + 0.035 * std::cos(2.0 * std::numbers::pi *
                                      (static_cast<double>(gy) / g.Ny +
                                       static_cast<double>(gz) / g.Nz));
        }
    solver.field(a).copy_from(host);
  }
}

// Reassemble COMPLETE fields on the gather root, not means: a slab offset bug
// can preserve every local mean while placing rows in the wrong place.
std::vector<double> gather_field(StabilizedSemiImplicit& solver, int a, void* comm_opaque,
                                 bool& root_out) {
  const MPI_Comm comm = reinterpret_cast<MPI_Comm>(comm_opaque);
  int rank = 0, np = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &np);
  const SpectralGrid& g = solver.grid();
  const auto [nx, ny, nz] = solver.field(a).shape3();
  Field<double> staged("gather", nx, ny, nz);
  staged.copy_from(solver.field(a));
  const std::array<int, 6> local_header{solver.local_x0(), solver.local_y0(),
                                        solver.local_z0(), nx, ny, nz};
  std::vector<int> headers(static_cast<std::size_t>(np) * 6);
  MPI_Allgather(local_header.data(), 6, MPI_INT, headers.data(), 6, MPI_INT, comm);
  core::collective_guard(comm_opaque, "distributed gather partition", [&] {
    long long cells = 0;
    for (int r = 0; r < np; ++r) {
      const int* h = headers.data() + static_cast<std::size_t>(r) * 6;
      require(h[0] >= 0 && h[1] >= 0 && h[2] >= 0 && h[3] > 0 && h[4] > 0 && h[5] > 0,
              "empty slab in distributed CUDA decomposition");
      require(static_cast<long long>(h[0]) + h[3] <= g.Nx &&
              static_cast<long long>(h[1]) + h[4] <= g.Ny &&
              static_cast<long long>(h[2]) + h[5] <= g.Nz,
              "slab outside global grid");
      cells += static_cast<long long>(h[3]) * h[4] * h[5];
    }
    require(cells == static_cast<long long>(g.Nx) * g.Ny * g.Nz,
            "slabs do not cover the global grid exactly once");
  });
  root_out = rank == 0;
  if (rank != 0) {
    MPI_Send(staged.data(), static_cast<int>(staged.size()), MPI_DOUBLE, 0, 7, comm);
    return {};
  }
  std::vector<double> global(static_cast<std::size_t>(g.Nx) * g.Ny * g.Nz);
  auto place = [&](const double* src, const int* h) {
    for (int k = 0; k < h[5]; ++k)
      for (int j = 0; j < h[4]; ++j)
        for (int i = 0; i < h[3]; ++i)
          global[static_cast<std::size_t>(h[0] + i) +
                 static_cast<std::size_t>(g.Nx) *
                     (static_cast<std::size_t>(h[1] + j) +
                      static_cast<std::size_t>(g.Ny) * (h[2] + k))] =
              src[static_cast<std::size_t>(i) +
                  static_cast<std::size_t>(h[3]) *
                      (static_cast<std::size_t>(j) +
                       static_cast<std::size_t>(h[4]) * k)];
  };
  place(staged.data(), local_header.data());
  std::vector<double> buffer;
  for (int r = 1; r < np; ++r) {
    const int* h = headers.data() + static_cast<std::size_t>(r) * 6;
    buffer.resize(static_cast<std::size_t>(h[3]) * h[4] * h[5]);
    MPI_Recv(buffer.data(), static_cast<int>(buffer.size()), MPI_DOUBLE, r, 7, comm,
             MPI_STATUS_IGNORE);
    place(buffer.data(), h);
  }
  return global;
}

double compare_global(const std::vector<double>& a, const std::vector<double>& b,
                      std::string_view what) {
  require(a.size() == b.size(), "gathered field sizes differ");
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double error = std::abs(a[i] - b[i]) / std::max(1.0, std::abs(b[i]));
    require(std::isfinite(error), what);
    worst = std::max(worst, error);
  }
  require(worst < kFieldTolerance, what);
  return worst;
}

struct RunResult { double field_error = 0.0, energy_error = 0.0; };

RunResult check_case(std::array<int, 3> shape, FftKind kind, CudaTransport transport,
                     void* comm, const Model& model, const std::string& snapshots = {}) {
  const SpectralGrid grid(shape[0], shape[1], shape[2], 7.1, 5.3,
                          shape[2] == 1 ? 1.0 : 4.7);
  const bool thermal = dynamic_cast<const ThermalPhaseField*>(&model) != nullptr;
  // Thermal is checked against the serial Host implementation; the FFT-only
  // distributed legs retain the serial CUDA reference.
  StabilizedSemiImplicit reference(grid, model, kDt, reinterpret_cast<void*>(MPI_COMM_SELF),
                                    kind, thermal ? ExecutionKind::Host : ExecutionKind::Cuda);
  StabilizedSemiImplicit device(grid, model, kDt, comm, kind, ExecutionKind::Cuda, transport);
  // Same decomposition boxes and rank layout as the Host backend: the CUDA plan
  // is built from the identical external pencil routine, not a private layout.
  StabilizedSemiImplicit host(grid, model, kDt, comm, kind, ExecutionKind::Host);
  require(device.local_x0() == host.local_x0() && device.local_y0() == host.local_y0() &&
          device.local_z0() == host.local_z0(),
          "CUDA and Host real origins differ");
  require(device.field(0).shape3() == host.field(0).shape3(),
          "CUDA and Host real shapes differ");
  fill(reference);
  fill(device);
  std::optional<OutputSeries> out;
  if (!snapshots.empty()) {
    out.emplace(snapshots, "thermal", output_grid(device.grid()), comm);
    out->add("phi", device.field(0)).add("H", device.field(1));
    const ConstFields fields{std::cref(device.field(0)), std::cref(device.field(1))};
    out->add_derived("T", model, fields).add_derived("alpha", model, fields);
    out->write(device.time());
  }
  for (int n = 0; n < kSteps; ++n) {
    reference.step();
    device.step();
  }
  RunResult result;
  for (int a = 0; a < device.n_fields(); ++a) {
    bool root = false, reference_root = false;
    const auto got = gather_field(device, a, comm, root);
    const auto want = gather_field(reference, a, reinterpret_cast<void*>(MPI_COMM_SELF),
                                   reference_root);
    core::collective_guard(comm, "distributed field comparison", [&] {
      if (root)
        result.field_error = std::max(result.field_error,
            compare_global(got, want, "distributed CUDA field differs from serial reference"));
    });
  }
  MPI_Bcast(&result.field_error, 1, MPI_DOUBLE, 0, reinterpret_cast<MPI_Comm>(comm));
  const double energy_ref = reference.lyapunov();
  const double energy_error = std::abs(device.lyapunov() - energy_ref) /
                              std::max(1.0, std::abs(energy_ref));
  require(energy_error < kEnergyTolerance, "distributed CUDA Lyapunov differs");
  result.energy_error = energy_error;
  if (out) {
    out->write(device.time());
    const auto path = snapshots + "/thermal.h5";
    device.save_checkpoint(path);
    host.load_checkpoint(path);
    core::collective_guard(comm, "thermal checkpoint readback", [&] {
      require(host.time() == device.time(), "thermal restart clock differs");
      const auto [nx, ny, nz] = device.field(0).shape3();
      Field<double> staged("checkpoint comparison", nx, ny, nz);
      for (int a = 0; a < device.n_fields(); ++a) {
        staged.copy_from(device.field(a));
        require(std::memcmp(host.field(a).data(), staged.data(),
                            staged.size() * sizeof(double)) == 0,
                "thermal CUDA-to-Host restart changed bytes");
      }
    });
  }
  return result;
}

void check_thermal(int np, bool three_d, const std::string& directory) {
  const ThermalPhaseField model(ThermalPhaseFieldParams{
      .alpha_alpha = 1.6, .alpha_beta = 0.35, .latent = 0.52, .melting = 1.3,
      .cp = 1.75, .W = 0.91, .kappa = 0.26, .L_phi = 0.73, .stabilization = 0.3});
  const std::array shape{16, 11, three_d ? np : 1};
  void* comm = Runtime::mpi_comm();
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  for (const auto kind : {FftKind::R2C, FftKind::C2C}) {
    const std::string label = kind == FftKind::R2C ? "r2c" : "c2c";
    const auto staged = check_case(shape, kind, CudaTransport::Staged, comm, model,
                                   directory + "/" + label);
    const auto aware = check_case(shape, kind, CudaTransport::Aware, comm, model);
    if (rank == 0)
      std::cout << "PASS thermal CUDA " << (three_d ? "3D" : "2D") << ' ' << label
                << " np=" << np << " full-field staged=" << staged.field_error
                << " aware=" << aware.field_error << "; bit-exact CUDA-to-Host HDF5\n";
  }
}

// Mirrored by cuda_pore_io.py for an independent frame-by-frame oracle.
constexpr double kPoreOrigin = 0.13;
constexpr double kPoreGradient = 0.05;

void fill_pore(StabilizedSemiImplicit& solver, const PoreMigration& model) {
  const auto [nx, ny, nz] = solver.field(0).shape3();
  const auto& grid = solver.grid();
  const double tau = 2 * std::numbers::pi;
  Field<double> phi("pore phi IC", nx, ny, nz);
  Field<double> temperature("pore T IC", nx, ny, nz);
  Field<double> rho("pore rho IC", nx, ny, nz);
  for (int k = 0; k < nz; ++k)
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        const int gy = solver.local_y0() + j;
        const double x = tau * (solver.local_x0() + i) / grid.Nx;
        const double y = tau * gy / grid.Ny;
        const double z = tau * (solver.local_z0() + k) / grid.Nz;
        const double value = 0.5 + 0.08 * std::cos(x) + 0.05 * std::sin(y + z);
        const double temp = 0.8 + 0.05 * std::cos(y) + 0.03 * std::sin(x + z);
        const double theta = temp - model.params().imposed_gradient *
            (kPoreOrigin + gy * grid.dy - 0.5 * grid.Ly);
        phi.host(i, j, k) = value;
        temperature.host(i, j, k) = temp;
        rho.host(i, j, k) = model.params().evolve_potential
            ? model.psi_eq(theta) + 0.01 * std::sin(x + y + z)
            : model.rho_eq(value, theta) * (1 + 0.01 * std::sin(x + y + z));
      }
  solver.field(0).copy_from(phi);
  solver.field(1).copy_from(temperature);
  solver.field(2).copy_from(rho);
}

double pore_resident_theta(const StabilizedSemiImplicit& device,
                           const PoreMigration& model, const ConstFields& fields) {
  const auto [nx, ny, nz] = device.field(0).shape3();
  Field<double> theta("resident Theta", nx, ny, nz, FieldResidency::Cuda);
  const auto hooks = detail::cuda_handwritten(model);
  require(hooks.has_value(), "missing CUDA pore companion");
  const auto before = field_transfers();
  const bool available = hooks->derived_field("Theta", fields, theta);
  const auto after = field_transfers();
  require(before.device_to_host_bytes == after.device_to_host_bytes &&
              before.host_to_device_bytes == after.host_to_device_bytes,
          "CUDA Theta staged a field");
  const bool affine = model.params().imposed_gradient != 0.0;
  require(available == affine, "CUDA Theta availability differs by mode");
  double worst = 0.0;
  if (affine) {
    const auto recovered = theta.read_host();
    const auto temperature = device.field(1).read_host();
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        const auto q = static_cast<std::size_t>(j * nx + i);
        const double y = kPoreOrigin + (device.local_y0() + j) * device.grid().dy;
        const double want = temperature.values()[q] - kPoreGradient *
            (y - 0.5 * device.grid().Ly);
        const double error = std::abs(recovered.values()[q] - want);
        require(std::isfinite(error) && error < kFieldTolerance,
                "resident Theta disagrees with the global row");
        worst = std::max(worst, error);
      }
  }
  return worst;
}

void check_pore_case(const SpectralGrid& grid, const PoreMigrationParams& p, FftKind fft,
                     CudaTransport transport, const std::string& snapshots) {
  void* comm = Runtime::mpi_comm();
  void* self = reinterpret_cast<void*>(MPI_COMM_SELF);
  const bool affine = p.imposed_gradient != 0.0;
  const bool potential = p.evolve_potential;
  PoreMigration local(p), serial(p);
  local.set_mpi_comm(comm);
  serial.set_mpi_comm(self);
  if (affine)
    serial.set_geometry({kPoreOrigin, grid.dy, grid.Ly, 0, grid.Ny});
  StabilizedSemiImplicit reference(grid, serial, kDt, self, fft);
  // Use the Host backend to obtain the partition before constructing the
  // CUDA companion, which captures the rank-local affine layout by value.
  StabilizedSemiImplicit host(grid, local, kDt, comm, fft);
  if (affine)
    local.set_geometry({kPoreOrigin, grid.dy, grid.Ly, host.local_y0(),
                        host.field(0).extent(1)});
  StabilizedSemiImplicit device(grid, local, kDt, comm, fft, ExecutionKind::Cuda, transport);
  core::collective_guard(comm, "pore partition and residency", [&] {
    require(device.field(0).shape3() == host.field(0).shape3() &&
            device.local_y0() == host.local_y0(), "pore Host and CUDA partitions differ");
    require(!affine || device.field(0).extent(1) < grid.Ny,
            "affine fixture did not split the y rows");
    for (int a = 0; a < device.n_fields(); ++a)
      require(device.field(a).residency() == FieldResidency::Cuda,
              "pore state did not reside on CUDA");
  });
  fill_pore(reference, serial);
  fill_pore(device, local);
  ConstFields fields;
  for (int a = 0; a < device.n_fields(); ++a) fields.emplace_back(std::cref(device.field(a)));
  std::optional<OutputSeries> output;
  if (!snapshots.empty()) {
    output.emplace(snapshots, "pore", output_grid(device.grid()), comm);
    output->add("phi", device.field(0))
        .add("T", device.field(1))
        .add(potential ? "psi" : "rho", device.field(2));
    output->add_derived(potential ? "rho" : "psi", local, fields);
    for (const char* name : {"mu", "rho_eq", "chi", "M_psi"})
      output->add_derived(name, local, fields);
    if (affine) output->add_derived("Theta", local, fields);
    output->write(device.time());
  }
  double theta_error = 0;
  core::collective_guard(comm, "initial resident pore derived field", [&] {
    theta_error = pore_resident_theta(device, local, fields);
  });
  const auto before = field_transfers();
  for (int n = 0; n < kSteps; ++n) {
    device.step();
    reference.step();
  }
  const auto after = field_transfers();
  core::collective_guard(comm, "pore trajectory residency", [&] {
    require(before.device_to_host_bytes == after.device_to_host_bytes &&
                before.host_to_device_bytes == after.host_to_device_bytes,
            "pore stepping staged a field outside the FFT backend");
    theta_error = std::max(theta_error, pore_resident_theta(device, local, fields));
    require(device.time() == reference.time(), "pore reference clock differs");
  });
  double worst = 0.0;
  bool root = false;
  for (int a = 0; a < device.n_fields(); ++a) {
    bool serial_root = false;
    const auto got = gather_field(device, a, comm, root);
    const auto want = gather_field(reference, a, self, serial_root);
    core::collective_guard(comm, "pore full-field comparison", [&] {
      if (root) worst = std::max(worst, compare_global(got, want, "pore trajectory differs"));
    });
  }
  if (output) {
    output->write(device.time());
    const std::string path = snapshots + "/pore.h5";
    device.save_checkpoint(path);
    host.load_checkpoint(path);
    StabilizedSemiImplicit restart(grid, local, kDt, comm, fft, ExecutionKind::Cuda, transport);
    restart.load_checkpoint(path);
    const auto [nx, ny, nz] = device.field(0).shape3();
    Field<double> lhs("restart original", nx, ny, nz), rhs("restart readback", nx, ny, nz);
    auto identical = [&](const StabilizedSemiImplicit& other) {
      core::collective_guard(comm, "pore checkpoint bytes and clock", [&] {
        require(device.time() == other.time(), "pore restart clock differs");
        for (int a = 0; a < device.n_fields(); ++a) {
          lhs.copy_from(device.field(a));
          rhs.copy_from(other.field(a));
          require(std::memcmp(lhs.data(), rhs.data(), lhs.size() * sizeof(double)) == 0,
                  "pore restart changed evolved bytes");
        }
      });
    };
    identical(host);
    identical(restart);
    device.step();
    restart.step();
    identical(restart);
  }
  double global_theta_error = 0.0;
  MPI_Allreduce(&theta_error, &global_theta_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (root)
    std::cout << "PASS distributed pore " << grid.Nz << " z plane(s) "
              << (potential ? "potential "
                            : affine ? "affine "
                                     : p.evolve_temperature ? "transient " : "frozen ")
              << (fft == FftKind::R2C ? "r2c " : "c2c ")
              << (transport == CudaTransport::Staged ? "staged" : "aware")
              << " complete fields=" << worst << " Theta=" << global_theta_error
              << (output ? " bit-exact Host/CUDA restart and CUDA continuation\n" : "\n");
}

void check_pore(int np, bool three_d, const std::string& directory) {
  const SpectralGrid grid(16, 11, three_d ? np : 1, 7.1, 5.3, three_d ? 4.7 : 1.0);
  auto p = PoreMigration::nondim_parameters();
  p.mobility = 0.05;
  p.stabilization = 0.25;
  p.cp_s = 1.3;
  p.q_order = 5;
  for (const std::string mode : {"frozen", "transient", "affine", "potential"}) {
    if (three_d && (mode == "affine" || mode == "potential")) continue;
    p.evolve_temperature = mode == "transient" || mode == "affine";
    p.imposed_gradient = mode == "affine" ? kPoreGradient : 0.0;
    p.evolve_potential = mode == "potential";
    for (auto fft : {FftKind::R2C, FftKind::C2C}) {
      const std::string label = fft == FftKind::R2C ? "r2c" : "c2c";
      check_pore_case(grid, p, fft, CudaTransport::Staged, directory + "/" + mode + "/" + label);
      check_pore_case(grid, p, fft, CudaTransport::Aware, {});
    }
  }
}

void check_distributed(int np, std::array<int, 3> shape, FftKind kind) {
  const auto model = generated::make_model("spinodal_ch");
  RunResult staged, aware;
  void* comm = Runtime::mpi_comm();
  staged = check_case(shape, kind, CudaTransport::Staged, comm, *model);
  aware = check_case(shape, kind, CudaTransport::Aware, comm, *model);
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (rank == 0) {
    std::cout << "PASS distributed CUDA " << shape[0] << 'x' << shape[1] << 'x'
              << shape[2] << ' ' << (kind == FftKind::R2C ? "r2c" : "c2c")
              << " np=" << np
              << " field staged=" << staged.field_error << " aware=" << aware.field_error
              << " energy=" << aware.energy_error << '\n';
  }
}

void check_collective_failures(int np) {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  void* comm = Runtime::mpi_comm();
  const SpectralGrid good(24, 12, 8.0, 6.0);
  const auto ch = generated::make_model("spinodal_ch");
  auto affine = PoreMigration::nondim_parameters();
  affine.evolve_temperature = true;
  affine.imposed_gradient = 0.05;
  PoreMigration missing_layout(affine);
  if (rank != np - 1)
    missing_layout.set_geometry({0.0, good.Ly / good.Ny, good.Ly,
                                 rank * (good.Ny / np), good.Ny / np});
  must_refuse_at(np - 1, [&] {
    StabilizedSemiImplicit s(good, missing_layout, kDt, comm,
                              FftKind::R2C, ExecutionKind::Cuda);
  }, "PoreMigration::set_geometry");
  for (auto fft : {FftKind::R2C, FftKind::C2C}) {
    PoreMigration wrong_extent(affine);
    wrong_extent.set_geometry({0.0, good.Ly / good.Ny, good.Ly,
        rank * (good.Ny / np), good.Ny / np + (rank == np - 1 ? 1 : 0)});
    StabilizedSemiImplicit wrong(good, wrong_extent, kDt, comm, fft, ExecutionKind::Cuda);
    fill(wrong);
    must_refuse_at(np - 1, [&] { wrong.step(); }, "layout.ny");

    const SpectralGrid volume(good.Nx, good.Ny, np, good.Lx, good.Ly, 3.0);
    PoreMigration affine_volume(affine);
    affine_volume.set_geometry({0.0, good.Ly / good.Ny, good.Ly, 0, good.Ny});
    StabilizedSemiImplicit split(volume, affine_volume, kDt, comm, fft, ExecutionKind::Cuda);
    core::collective_guard(comm, "affine 3D refusal fixture", [&] {
      require(split.field(0).extent(2) == 1, "expected one z plane per rank");
    });
    fill(split);
    must_refuse_at(0, [&] { split.step(); }, "3D GLOBAL");

    auto potential = PoreMigration::nondim_parameters();
    potential.evolve_potential = true;
    const PoreMigration potential_volume(potential);
    StabilizedSemiImplicit potential_split(volume, potential_volume, kDt, comm,
                                           fft, ExecutionKind::Cuda);
    core::collective_guard(comm, "potential 3D refusal fixture", [&] {
      require(potential_split.field(0).extent(2) == 1,
              "expected one z plane per rank");
    });
    fill_pore(potential_split, potential_volume);
    must_refuse_at(0, [&] { potential_split.step(); }, "2D");
  }
  {
    auto potential = PoreMigration::nondim_parameters();
    potential.evolve_potential = true;
    const PoreMigration potential_model(potential);
    // Rank-local non-positive T on rank np-1 (unfiltered so the bad cell
    // survives into density3 on that rank alone).
    StabilizedSemiImplicit bad_temp(good, potential_model, kDt, comm,
                                    FftKind::R2C, ExecutionKind::Cuda);
    bad_temp.set_dealiasing(false);
    const auto [nx, ny, nz] = bad_temp.field(0).shape3();
    Field<double> phi("pot_phi", nx, ny, nz), temp("pot_T", nx, ny, nz),
        psi("pot_psi", nx, ny, nz);
    std::fill_n(phi.data(), phi.size(), 0.5);
    std::fill_n(temp.data(), temp.size(), rank == np - 1 ? -0.1 : 0.8);
    std::fill_n(psi.data(), psi.size(), potential_model.psi_eq(0.8));
    bad_temp.field(0).copy_from(phi);
    bad_temp.field(1).copy_from(temp);
    bad_temp.field(2).copy_from(psi);
    must_refuse_at(np - 1, [&] { bad_temp.step(); },
                   "non-positive temperature");

    // Rank-local NaN on rank np-1: lyapunov() evaluates bulk() directly on
    // state without an FFT, so rank np-1 is guaranteed to be the sole failing
    // rank; step() also refuses collectively across all ranks.
    std::fill_n(temp.data(), temp.size(), 0.8);
    if (rank == np - 1) phi.data()[0] = std::numeric_limits<double>::quiet_NaN();
    bad_temp.field(0).copy_from(phi);
    bad_temp.field(1).copy_from(temp);
    must_refuse_at(np - 1, [&] { bad_temp.lyapunov(); },
                   "bulk density refused a cell");
    must_refuse<std::runtime_error>([&] { bad_temp.step(); },
                                    "CUDA nonlinear density");
  }
  must_refuse<std::runtime_error>([&] {
    const ThermalPhaseField thermal(ThermalPhaseFieldParams{
        .latent = rank == np - 1 ? 0.4 : 0.2});
    StabilizedSemiImplicit s(good, thermal, kDt, comm, FftKind::R2C, ExecutionKind::Cuda);
  }, "physics differs between ranks");
  // One rank disagrees on the global grid or transport: coordinated refusal.
  must_refuse<std::runtime_error>([&] {
    const SpectralGrid local = rank == np - 1 ? SpectralGrid(20, 12, 8.0, 6.0) : good;
    StabilizedSemiImplicit s(local, *ch, kDt, comm, FftKind::R2C, ExecutionKind::Cuda);
  }, "disagree");
  must_refuse<std::runtime_error>([&] {
    const auto bad = rank == np - 1 ? static_cast<CudaTransport>(9) : CudaTransport::Staged;
    StabilizedSemiImplicit s(good, *ch, kDt, comm, FftKind::R2C, ExecutionKind::Cuda, bad);
  }, "disagree");
  // A malformed plan shape on one rank must not strand the plan builder.
  must_refuse<std::runtime_error>([&] {
    CudaFft plan(FftKind::R2C, std::array{0, 12, 1}, comm);
  }, "positive");
  // A rank-local zero state makes the fission bulk's switching denominator Q
  // vanish. lyapunov() evaluates the bulk density on the UNFILTERED state, so
  // this is deterministic on the failing rank (unlike a filtered step) and the
  // cuda_guard must coordinate the refusal, naming rank np-1 and the operation,
  // before any FFT collective is entered. The solver is deliberately handed the
  // documented nullptr default (resolve to Runtime::mpi_comm() at construction)
  // rather than an explicit communicator, so the default path itself must still
  // broadcast the failure from the intended rank.
  must_refuse_at(np - 1, [&] {
    const FissionGas fission(FissionGas::kim_parameters(1));
    StabilizedSemiImplicit s(good, fission, kDt, nullptr /* world default */,
                             FftKind::R2C, ExecutionKind::Cuda);
    // The passing ranks need a VALID state, otherwise every rank fails and the
    // first failing rank would be 0 rather than the intended np-1.
    const auto [nx, ny, nz] = s.field(0).shape3();
    Field<double> state("bulk state", nx, ny, nz);
    std::fill_n(state.data(), state.size(), rank == np - 1 ? 0.0 : 0.3);
    for (int a = 0; a < s.n_fields(); ++a) s.field(a).copy_from(state);
    s.lyapunov();
  }, "Helmholtz density refused a cell");
  if (rank == 0) std::cout << "PASS coordinated distributed CUDA refusals np=" << np << '\n';
}

void check_split_communicators(int np) {
  if (np < 2) return;
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  // Even/odd split: two independent subcommunicators run on the same device.
  MPI_Comm sub;
  MPI_Comm_split(MPI_COMM_WORLD, rank % 2, rank, &sub);
  void* opaque = reinterpret_cast<void*>(sub);
  const std::array<int, 3> shape{20, 10, 1};
  const auto model = generated::make_model("spinodal_ch");
  const auto result = check_case(shape, FftKind::R2C, CudaTransport::Staged, opaque, *model);
  int sub_rank = 0;
  MPI_Comm_rank(sub, &sub_rank);
  if (sub_rank == 0)
    std::cout << "PASS split communicator CUDA isolation color=" << rank % 2
              << " field=" << result.field_error << '\n';
  MPI_Comm_free(&sub);
}

}  // namespace

/**
 * \brief Run a distributed CUDA case, failure leg, or split-communicator leg.
 * \param argc Argument count.
 * \param argv Mode, plus output directory for the staged-I/O cases.
 * \return Zero on success.
 */
int main(int argc, char** argv) {
  const std::string_view mode = argc > 1 ? argv[1] : "2d";
  MPI_Init(&argc, &argv);
  int rank = 0, np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);
  int status = 0;
  try {
    // G7 task 1: explicit rank-to-device mapping BEFORE Kokkos initialization,
    // with the shared-GV100 correctness mode selected by the test scheduler.
    const auto placement = Runtime::configure_cuda(Runtime::mpi_comm(), true);
    Runtime::init(argc, argv);
    if (rank == 0)
      std::cout << "CUDA placement rank=0 ordinal=" << placement.ordinal
                << " local_rank=" << placement.local_rank
                << " uuid=" << uuid_text(placement) << '\n';
    if (mode == "2d") {
      for (auto kind : {FftKind::R2C, FftKind::C2C})
        check_distributed(np, {34, 18, 1}, kind);
    } else if (mode == "3d_z") {
      for (auto kind : {FftKind::R2C, FftKind::C2C})
        check_distributed(np, {16, 10, 4}, kind);  // one z plane per rank at np=4
    } else if (mode == "3d_2axis") {
      for (auto kind : {FftKind::R2C, FftKind::C2C})
        check_distributed(np, {12, 6, 2}, kind);    // two-axis y/z split at np=4
    } else if (mode == "failures") {
      check_collective_failures(np);
    } else if (mode == "split") {
      check_split_communicators(np);
    } else if ((mode == "thermal_2d" || mode == "thermal_3d") && argc == 3) {
      check_thermal(np, mode == "thermal_3d", argv[2]);
    } else if ((mode == "pore_2d" || mode == "pore_3d") && argc == 3) {
      check_pore(np, mode == "pore_3d", argv[2]);
    } else {
      throw std::invalid_argument("unknown distributed CUDA test mode or missing output directory");
    }
  } catch (const std::exception& e) {
    std::cerr << "FAIL rank " << rank << ": " << e.what() << '\n';
    status = 1;
  }
  Runtime::finalize();
  MPI_Finalize();
  return status;
}
