// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_cuda_mechanics_cell.cxx
 * \brief Verify device elastic equilibrium and true-shear laminate response.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"

#include <mpi.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace alouette;
using namespace alouette::homogenization::mechanics;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void check(int rank, bool three_d, FftKind fft) {
  const std::array n{16, 12, three_d ? 4 : 1};
  const std::array h{0.6, 1.3, 2.1};
  const SpectralGrid grid(n[0], n[1], n[2], n[0]*h[0], n[1]*h[1], n[2]*h[2]);
  void* comm = Runtime::mpi_comm();
  auto layout = make_heffte_backend(fft, n[0], n[1], n[2], comm);
  const auto low = layout->inbox_low(), high = layout->inbox_high();
  const std::array local{high[0]-low[0]+1, high[1]-low[1]+1, high[2]-low[2]+1};
  const auto mu = [three_d](int i, int j, int k) {
    if (three_d) return k < 2 ? 1.0 : 20.0;
    return (i-8)*(i-8) + (j-6)*(j-6) < 16 ? 8.0 : 1.0;
  };
  Field<double> lam("lambda", local[0], local[1], local[2]);
  Field<double> shear("mu", local[0], local[1], local[2]);
  for (int k = 0; k < local[2]; ++k)
    for (int j = 0; j < local[1]; ++j)
      for (int i = 0; i < local[0]; ++i) {
        const double m = mu(i+low[0],j+low[1],k+low[2]);
        shear.host(i,j,k) = m;
        lam.host(i,j,k) = 1.5*m;
      }
  // Test input-residency independence: lambda is uploaded, mu is already device-current.
  Field<double> shear_device("mu CUDA", local[0], local[1], local[2], FieldResidency::Cuda);
  shear_device.copy_from(shear);
  MechanicsCell gpu(grid, comm, lam, shear_device, GreenOperatorKind::WillotHEX1,
      NAN, NAN, true, fft, ExecutionKind::Cuda);
  MechanicsCell cpu(grid, comm, lam, shear, GreenOperatorKind::WillotHEX1, NAN, NAN, true, fft);
  bool refused = false;
  try { gpu.solve_newton(2, 1e-10); }
  catch (const std::runtime_error& e) {
    refused = std::string_view(e.what()).find("no applied load") != std::string_view::npos;
  }
  require(refused, "CUDA Newton before load was not explicitly refused");
  {
    const std::array<double, kSymComponents> newton_load{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    gpu.set_applied_strain(newton_load);
    cpu.set_applied_strain(newton_load);
    const auto before_nk = field_transfers();
    require(gpu.solve_newton(20, 1e-10), "CUDA Newton heterogeneous solve did not converge");
    const auto after_nk = field_transfers();
    require(before_nk.host_to_device_calls == after_nk.host_to_device_calls &&
            before_nk.device_to_host_calls == after_nk.device_to_host_calls,
            "CUDA Newton solve staged a Field");
    require(cpu.solve_newton(20, 1e-10), "Host Newton heterogeneous solve did not converge");
    for (int a = 0; a < kSymComponents; ++a) {
      require(std::abs(gpu.mean_stress(a) - cpu.mean_stress(a)) < 1e-9,
              "CUDA vs Host Newton mean stress mismatch");
    }
  }
  constexpr int pair[3][3] = {{0,3,4},{3,1,5},{4,5,2}};
  const int count = n[0]*n[1]*n[2];
  const auto flat = [&](int i, int j, int k) { return (k*n[1]+j)*n[0]+i; };
  constexpr double tol = 1e-10;
  std::array<std::array<double,kSymComponents>,kSymComponents> stiffness{};
  for (int load = 0; load < kSymComponents; ++load) {
    if (!three_d && load == 2) continue;
    std::array<double,kSymComponents> e{};
    e[load] = 1.0;
    gpu.set_applied_strain(e);
    cpu.set_applied_strain(e);
    for (int a = 0; a < kSymComponents; ++a) {
      auto& x = cpu.strain(a);
      for (int k = 0; k < local[2]; ++k)
        for (int j = 0; j < local[1]; ++j)
          for (int i = 0; i < local[0]; ++i)
            x.host(i,j,k) = e[a] + 0.007*(a+1) *
                std::sin(0.63*(i+low[0])+0.41*(j+low[1])+0.77*(k+low[2]));
      gpu.strain(a).copy_from(x);
    }
    const auto before = field_transfers();
    require(gpu.solve(1500, tol), "CUDA mechanics solve did not converge");
    const auto after = field_transfers();
    require(before.host_to_device_calls == after.host_to_device_calls &&
            before.device_to_host_calls == after.device_to_host_calls,
            "CUDA mechanics solve staged a Field");
    require(cpu.solve(1500, tol), "Host mechanics solve did not converge");
    std::array<std::vector<double>,kSymComponents> strain, stress;
    for (int a = 0; a < kSymComponents; ++a) {
      strain[a].resize(count);
      stress[a].resize(count);
      auto f = gpu.strain(a).read_host();
      int p = 0;
      for (int k = 0; k < local[2]; ++k)
        for (int j = 0; j < local[1]; ++j)
          for (int i = 0; i < local[0]; ++i) {
            const double v = f.values()[p++];
            require(std::abs(v-cpu.strain(a).host(i,j,k)) < 1e-8, "local strain mismatch");
            strain[a][flat(i+low[0],j+low[1],k+low[2])] = v;
          }
      MPI_Allreduce(MPI_IN_PLACE, strain[a].data(), count, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
    std::array<double,kSymComponents> mean{};
    for (int k = 0; k < n[2]; ++k)
      for (int j = 0; j < n[1]; ++j)
        for (int i = 0; i < n[0]; ++i) {
          const int p = flat(i,j,k);
          const double m = mu(i,j,k);
          const double trace = strain[0][p] + strain[1][p] + strain[2][p];
          for (int a = 0; a < kSymComponents; ++a) {
            stress[a][p] = 2*m*strain[a][p] + (a<3 ? 1.5*m*trace : 0.0);
            mean[a] += stress[a][p] / count;
          }
        }
    double residual2 = 0.0, mean2 = 0.0;
    for (double s : mean) mean2 += s*s;
    for (int k = 0; k < n[2]; ++k)
      for (int j = 0; j < n[1]; ++j)
        for (int i = 0; i < n[0]; ++i) {
          const std::array q{i,j,k};
          const int p = flat(i,j,k);
          for (int row = 0; row < 3; ++row) {
            double div = 0.0;
            for (int axis = 0; axis < gpu.d(); ++axis) {
              auto prev = q;
              prev[axis] = (prev[axis]+n[axis]-1)%n[axis];
              const auto& s = stress[pair[row][axis]];
              div += (s[p]-s[flat(prev[0],prev[1],prev[2])])/h[axis];
            }
            residual2 += div*div/count;
          }
        }
    const double eta = std::sqrt(residual2/mean2);
    require(eta < 1.02*tol && std::abs(eta-gpu.residual()) < 2e-12,
            "CUDA elastic monitor does not match real-space stress divergence");
    for (int a = 0; a < kSymComponents; ++a) {
      require(std::abs(gpu.mean_strain(a)-e[a]) < 2e-12, "incorrect pinned strain");
      require(std::abs(gpu.mean_stress(a)-mean[a]) < 1e-11*std::abs(mean[load]), "wrong stress");
      stiffness[a][load] = mean[a];
    }
    if (three_d && load >= 3) {
      const double exact = load == 3 ? 21.0 : 4.0/(1.0+1.0/20.0);
      require(std::abs(gpu.mean_stress(load)-exact) < 3e-8, "incorrect true-shear laminate");
    }
    if (rank == 0) std::printf("elastic %dD load %d %s: %.12g eta=%.3g\n",
        gpu.d(), load, fft == FftKind::R2C ? "r2c" : "c2c", mean[load], eta);
  }
  // C* is self-adjoint in the true tensor metric, with weight 2 on shears.
  for (int a = 0; a < kSymComponents; ++a)
    for (int b = 0; b < kSymComponents; ++b) {
      if (!three_d && (a == 2 || b == 2)) continue;
      const double ab = (a < 3 ? 1 : 2) * stiffness[a][b];
      const double ba = (b < 3 ? 1 : 2) * stiffness[b][a];
      require(std::abs(ab-ba) < 1e-8, "effective stiffness lost reciprocity");
    }
  if (!three_d) {
    const std::array<double,kSymComponents> load{1,0,0,0,0,0};
    MechanicsCell control(grid, comm, lam, shear_device, GreenOperatorKind::Continuum,
        NAN, NAN, false, fft, ExecutionKind::Cuda);
    control.set_applied_strain(load);
    require(!control.solve(150, tol), "continuum negative control met discrete tolerance");
    if (rank == 0) std::printf("elastic continuum control: eta %.3g after %d steps\n",
                              control.residual(), control.iterations());
    int ranks = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (ranks > 1) {
      Field<double> l("serial lambda",n[0],n[1]), m("serial mu",n[0],n[1]);
      for (int j = 0; j < n[1]; ++j)
        for (int i = 0; i < n[0]; ++i) {
          m.host(i,j) = mu(i,j,0);
          l.host(i,j) = 1.5*m.host(i,j);
        }
      MechanicsCell serial(grid, reinterpret_cast<void*>(MPI_COMM_SELF), l, m,
          GreenOperatorKind::WillotHEX1, NAN, NAN, false, fft, ExecutionKind::Cuda);
      MechanicsCell distributed(grid, comm, lam, shear_device,
          GreenOperatorKind::WillotHEX1, NAN, NAN, false, fft, ExecutionKind::Cuda);
      constexpr int steps = 7;
      for (auto* cell : {&serial, &distributed}) {
        cell->set_applied_strain(load);
        require(!cell->solve(steps, 0.0) && cell->iterations() == steps,
                "plain elastic rank comparison did not run its fixed schedule");
      }
      for (int a = 0; a < kSymComponents; ++a) {
        auto s = serial.strain(a).read_host();
        auto p = distributed.strain(a).read_host();
        for (int j = 0; j < local[1]; ++j)
          for (int i = 0; i < local[0]; ++i)
            require(std::abs(s.values()[flat(i+low[0],j+low[1],0)]-p.values()[j*local[0]+i]) < 1e-12,
                    "fixed-schedule strain depends on rank count");
      }
    }
  }
}
}  // namespace

/// \brief Verify both FFT kinds on the selected 2D or 3D elastic fixture.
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
