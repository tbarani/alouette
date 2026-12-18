// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_cuda_thermal_cell.cxx
 * \brief Qualify the CUDA thermal cell against independent face-flux residuals.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/fft/CudaFft.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <mpi.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace alouette;
using namespace alouette::homogenization::thermal;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void check(int rank, bool three_d, FftKind fft) {
  const std::array n{24, 20, three_d ? 4 : 1};
  const std::array h{0.5, 1.75, 2.0};
  const SpectralGrid grid(n[0], n[1], n[2], n[0]*h[0], n[1]*h[1], n[2]*h[2]);
  void* comm = Runtime::mpi_comm();
  const auto layout = make_heffte_backend(fft, n[0], n[1], n[2], comm);
  const auto lo = layout->inbox_low(), hi = layout->inbox_high();
  const std::array local{hi[0]-lo[0]+1, hi[1]-lo[1]+1, hi[2]-lo[2]+1};
  const auto property = [three_d](int i, int j, int k) {
    if (three_d) return k < 2 ? 1.0 : 1e4;
    return (i - 12)*(i - 12) + (j - 10)*(j - 10) < 49 ? 100.0 : 1.0;
  };
  Field<double> voxels("conductivity", local[0], local[1], local[2]);
  for (int k = 0; k < local[2]; ++k)
    for (int j = 0; j < local[1]; ++j)
      for (int i = 0; i < local[0]; ++i)
        voxels.host(i,j,k) = property(i+lo[0],j+lo[1],k+lo[2]);
  constexpr auto cuda = FieldResidency::Cuda;
  Field<double> device("device conductivity", local[0], local[1], local[2], cuda);
  device.copy_from(voxels);
  ThermalCell gpu(grid, comm, device, GreenOperatorKind::WillotFD,
      FaceRule::HarmonicMean, NAN, true, fft, ExecutionKind::Cuda);
  ThermalCell cpu(grid, comm, voxels, GreenOperatorKind::WillotFD,
      FaceRule::HarmonicMean, NAN, true, fft);
  const int d = gpu.d();
  const int count = n[0]*n[1]*n[2];
  const auto flat = [&](int i, int j, int k) { return (k*n[1]+j)*n[0]+i; };
  constexpr double tol = 2e-10;
  for (int load = 0; load < d; ++load) {
    std::array<double, 3> e{};
    e[load] = 1.0;
    gpu.set_applied_gradient(e);
    cpu.set_applied_gradient(e);
    for (int a = 0; a < d; ++a) {
      auto& x = cpu.gradient(a);
      for (int k = 0; k < local[2]; ++k)
        for (int j = 0; j < local[1]; ++j)
          for (int i = 0; i < local[0]; ++i)
            x.host(i,j,k) = e[a] + 0.003 * (a + 1) *
                std::sin(0.53*(i+lo[0])+0.37*(j+lo[1])+0.91*(k+lo[2]));
      gpu.gradient(a).copy_from(x);
    }
    const auto before = field_transfers();
    require(gpu.solve(4000, tol), "CUDA thermal solve did not converge");
    const auto after = field_transfers();
    require(before.host_to_device_calls == after.host_to_device_calls &&
            before.device_to_host_calls == after.device_to_host_calls,
            "CUDA thermal solve staged a Field");
    require(cpu.solve(4000, tol), "Host thermal reference did not converge");
    std::vector<std::vector<double>> x(d, std::vector<double>(count));
    for (int a = 0; a < d; ++a) {
      auto field = gpu.gradient(a).read_host();
      int p = 0;
      for (int k = 0; k < local[2]; ++k)
        for (int j = 0; j < local[1]; ++j)
          for (int i = 0; i < local[0]; ++i)
            x[a][flat(i+lo[0],j+lo[1],k+lo[2])] = field.values()[p++];
      MPI_Allreduce(MPI_IN_PLACE, x[a].data(), count, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
    const auto flux = [&](std::array<int,3> q, int a) {
      auto next = q;
      next[a] = (next[a] + 1) % n[a];
      const double left = property(q[0],q[1],q[2]);
      const double right = property(next[0],next[1],next[2]);
      return x[a][flat(q[0],q[1],q[2])] / (0.5/left + 0.5/right);
    };
    double norm2 = 0.0;
    std::array<double, 3> mean_x{}, mean_j{};
    for (int k = 0; k < n[2]; ++k)
      for (int j = 0; j < n[1]; ++j)
        for (int i = 0; i < n[0]; ++i) {
          const std::array q{i,j,k};
          double div = 0.0;
          for (int a = 0; a < d; ++a) {
            auto prev = q;
            prev[a] = (prev[a] + n[a] - 1) % n[a];
            const double now = flux(q, a);
            div += (now - flux(prev, a)) / h[a];
            mean_x[a] += x[a][flat(i,j,k)] / count;
            mean_j[a] += now / count;
          }
          norm2 += div*div / count;
        }
    const double eta = std::sqrt(norm2) / std::hypot(mean_j[0], mean_j[1], mean_j[2]);
    require(std::abs(eta - gpu.residual()) < 3e-12 && eta < 1.02 * tol,
            "device monitor disagrees with independent physical divergence");
    for (int a = 0; a < d; ++a) {
      const double scale = std::abs(mean_j[load]);
      const double val = gpu.effective(a, load);
      require(std::abs(mean_x[a]-e[a]) < 2e-12, "mean gradient not pinned");
      require(std::abs(mean_j[a]-val) < 3e-12*scale, "wrong mean current");
      require(std::abs(cpu.effective(a,load)-val) < 1e-9*scale, "Host/CUDA tensor mismatch");
      if (three_d) {
        const double exact = a != load ? 0.0 : a == 2 ? 2.0/(1.0+1e-4) : 5000.5;
        require(std::abs(val-exact) < 1e-8*scale, "incorrect laminate response");
      }
    }
    if (rank == 0) std::printf("thermal %dD load %d %s: %.12g, eta=%.3g (%d Host / %d CUDA iterations)\n",
        d, load, fft == FftKind::R2C ? "r2c" : "c2c", mean_j[load], eta,
        cpu.iterations(), gpu.iterations());
  }
  require(std::abs(gpu.effective(0,1)-gpu.effective(1,0)) < 2e-9,
          "thermal tensor is not symmetric");
  if (!three_d) {
    ThermalCell control(grid, comm, device, GreenOperatorKind::Classical,
        FaceRule::HarmonicMean, NAN, false, fft, ExecutionKind::Cuda);
    const std::array<double,3> load{1,0,0};
    control.set_applied_gradient(load);
    require(!control.solve(350, tol), "classical negative control met discrete tolerance");
    if (rank == 0) std::printf("thermal classical control: eta %.3g after %d steps\n",
                              control.residual(), control.iterations());

    int ranks = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (ranks > 1) {
      Field<double> global("serial conductivity", n[0], n[1], 1);
      for (int j = 0; j < n[1]; ++j)
        for (int i = 0; i < n[0]; ++i) global.host(i,j) = property(i,j,0);
      ThermalCell serial(grid, reinterpret_cast<void*>(MPI_COMM_SELF), global,
          GreenOperatorKind::WillotFD, FaceRule::HarmonicMean, NAN, false, fft, ExecutionKind::Cuda);
      ThermalCell distributed(grid, comm, device, GreenOperatorKind::WillotFD,
          FaceRule::HarmonicMean, NAN, false, fft, ExecutionKind::Cuda);
      constexpr int steps = 7;
      for (auto* cell : {&serial, &distributed}) {
        cell->set_applied_gradient(load);
        require(!cell->solve(steps, 0.0) && cell->iterations() == steps,
                "plain rank comparison did not run its fixed schedule");
      }
      for (int a = 0; a < 2; ++a) {
        auto s = serial.gradient(a).read_host();
        auto p = distributed.gradient(a).read_host();
        for (int j = 0; j < local[1]; ++j)
          for (int i = 0; i < local[0]; ++i)
            require(std::abs(s.values()[flat(i+lo[0],j+lo[1],0)]-p.values()[j*local[0]+i]) < 1e-12,
                    "fixed-schedule thermal iterate depends on rank count");
      }
    }
  }
}
}  // namespace

/// \brief Verify both FFT kinds on the selected 2D or 3D thermal fixture.
/// \param argc Runtime argument count.
/// \param argv Runtime argument vector; the first option selects the dimension.
/// \return Zero when the checks pass.
int main(int argc, char** argv) {
  const bool three_d = argc > 1 && std::string_view(argv[1]) == "3d";
  MPI_Init(&argc, &argv);
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  try {
    Runtime::configure_cuda(Runtime::mpi_comm(), true);
    Runtime::init(argc, argv);
    for (auto kind : {FftKind::R2C, FftKind::C2C}) check(rank, three_d, kind);
    Runtime::finalize();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "rank %d: %s\n", rank, error.what());
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Finalize();
}
