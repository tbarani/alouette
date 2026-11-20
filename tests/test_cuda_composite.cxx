// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_cuda_composite.cxx
 * \brief Verify CUDA spectral normals, scalar maps and laminate mechanics.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/homogenization/composite/LaminateLaw.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"

#include <mpi.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace {
using namespace alouette;
using namespace alouette::homogenization::composite;
using namespace alouette::homogenization::mechanics;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void run(int rank, FftKind fft) {
  constexpr int nx = 16, ny = 12;
  constexpr double lx = 8.0, ly = 12.0;
  constexpr auto cuda = FieldResidency::Cuda;
  constexpr double lo = 0.3, hi = 0.7;
  const SpectralGrid grid(nx, ny, lx, ly);
  void* comm = Runtime::mpi_comm();
  auto layout = make_heffte_backend(fft, nx, ny, 1, comm);
  const auto low = layout->inbox_low(), high = layout->inbox_high();
  const int sx = high[0]-low[0]+1, sy = high[1]-low[1]+1;
  Field<double> phi("phi", sx, sy, 1);
  Field<double> device("device phi", sx, sy, 1, cuda);
  PhaseFieldMap gpu(grid, comm, lo, hi, fft, ExecutionKind::Cuda);
  PhaseFieldMap cpu(grid, comm, lo, hi, fft);
  constexpr double twopi = 2.0 * std::numbers::pi;
  const auto phase = [&](int i, int j) {
    return twopi*((i+low[0])/static_cast<double>(nx) + (j+low[1])/static_cast<double>(ny)) + 0.17;
  };
  for (int j = 0; j < sy; ++j)
    for (int i = 0; i < sx; ++i)
      phi.host(i,j) = 0.5 + 0.24*std::sin(phase(i,j));
  device.copy_from(phi);
  const auto start = field_transfers();
  auto geometry = gpu.compute(device);
  auto ref = cpu.compute(phi);
  require(geometry.band_voxels == ref.band_voxels &&
          geometry.band_voxels > 0 && geometry.band_voxels < nx*ny &&
          geometry.fallback_voxels == 0, "wrong global band/fallback counts");
  const std::array maps{ScalarMap::Threshold, ScalarMap::HInterpolation,
                        ScalarMap::ReussMixture, ScalarMap::VoigtMixture};
  std::vector<Field<double>> property;
  for (auto map : maps) property.push_back(gpu.scalar_property(geometry, map, 2.0, 5.0));
  LaminateLaw law(geometry, 2.0, 1.25, 5.0, 3.0);
  LaminateLaw host_law(ref, 2.0, 1.25, 5.0, 3.0);
  require(law.band_voxels() == geometry.band_voxels, "laminate dropped the band count");
  const auto built = field_transfers();
  require(start.device_to_host_calls == built.device_to_host_calls &&
          start.host_to_device_calls == built.host_to_device_calls, "composite precompute staged a Field");
  auto f = geometry.f2.read_host(), x = geometry.nx.read_host(), y = geometry.ny.read_host();
  auto z = geometry.nz.read_host();
  const double kx = twopi/lx, ky = twopi/ly, norm = std::hypot(kx,ky);
  double max_err = 0.0;
  for (int j = 0; j < sy; ++j)
    for (int i = 0; i < sx; ++i) {
      const int p = j*sx+i;
      const bool band = phi.host(i,j) > lo && phi.host(i,j) < hi;
      const double sign = band ? std::copysign(1.0, std::cos(phase(i,j))) : 0.0;
      const double error = std::abs(x.values()[p]-sign*kx/norm) +
                           std::abs(y.values()[p]-sign*ky/norm);
      require(error < 2e-13 && z.values()[p] == 0.0, "incorrect spectral normal");
      require(std::abs(f.values()[p]-ref.f2.host(i,j)) < 1e-14, "incorrect lever fraction");
      max_err = std::max(max_err, error);
    }
  for (std::size_t m = 0; m < maps.size(); ++m) {
    auto reference = cpu.scalar_property(ref, maps[m], 2.0, 5.0);
    auto actual = property[m].read_host();
    for (std::size_t p = 0; p < reference.size(); ++p)
      require(std::abs(reference.data()[p]-actual.values()[p]) < 2e-14, "incorrect property map");
  }
  require(law.supports_execution(ExecutionKind::Cuda) &&
          !host_law.supports_execution(ExecutionKind::Cuda), "incorrect law capability");
  bool refused = false;
  try {
    MechanicsCell unsupported(grid, comm, host_law, GreenOperatorKind::WillotHEX1,
                              3.5, 2.125, true, fft, ExecutionKind::Cuda);
  } catch (const std::runtime_error&) { refused = true; }
  require(refused, "Host-only constitutive law silently accepted CUDA");
  MechanicsCell elastic(grid, comm, law, GreenOperatorKind::WillotHEX1,
                         3.5, 2.125, true, fft, ExecutionKind::Cuda);
  MechanicsCell elastic_host(grid, comm, host_law, GreenOperatorKind::WillotHEX1,
                              3.5, 2.125, true, fft);
  const std::array<double,6> load{0,0,0,1,0,0};   // tilted, true xy shear
  elastic.set_applied_strain(load);
  elastic_host.set_applied_strain(load);
  require(elastic.solve(400,1e-10) && elastic_host.solve(400,1e-10), "laminate cell did not converge");
  for (int a = 0; a < 6; ++a)
    require(std::abs(elastic.mean_stress(a)-elastic_host.mean_stress(a)) < 2e-9,
            "tilted laminate response disagrees with Host");

  // A sampled Nyquist mode has zero real odd derivative even with transverse
  // variation; along x alone it must leave every band voxel at the fallback.
  for (int j = 0; j < sy; ++j)
    for (int i = 0; i < sx; ++i) phi.host(i,j) = 0.5 + ((i+low[0]) % 2 ? -0.1 : 0.1);
  device.copy_from(phi);
  auto fallback = gpu.compute(device);
  require(fallback.band_voxels == nx*ny && fallback.fallback_voxels == nx*ny,
          "Nyquist derivative injected a spurious normal");
  if (rank == 0) std::printf("composite %s: band=%ld, normal error %.3g, Cxy,xy=%.12g\n",
      fft == FftKind::R2C ? "r2c" : "c2c", geometry.band_voxels, max_err, elastic.mean_stress(3));
}
}  // namespace

/// \brief Verify CUDA geometry and laminate assembly for both FFT kinds.
/// \param argc Runtime argument count.
/// \param argv Runtime argument vector.
/// \return Zero when the checks pass.
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  try {
    Runtime::configure_cuda(Runtime::mpi_comm(), true);
    Runtime::init(argc, argv);
    for (auto kind : {FftKind::R2C, FftKind::C2C}) run(rank, kind);
    Runtime::finalize();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "rank %d: %s\n", rank, error.what());
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Finalize();
}
