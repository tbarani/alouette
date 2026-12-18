// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_phase3_thermal.cxx
 * \brief Verify multi-axis periodic halos and anisotropic conductivity tensor
 *        (Host + CUDA + MPI) in ThermalCell.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <mpi.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using alouette::ExecutionKind;
using alouette::FftKind;
using alouette::Field;
using alouette::FieldResidency;
using alouette::Runtime;
using alouette::SpectralGrid;
using alouette::homogenization::thermal::FaceRule;
using alouette::homogenization::thermal::GreenOperatorKind;
using alouette::homogenization::thermal::ThermalCell;

constexpr double kPi = 3.14159265358979323846;

void require(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

template <typename Fn>
void require_throws(Fn&& fn, const char* msg) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw, msg);
}

double scalar_3d_property(int i, int j, int k, int nx, int ny, int nz) {
  const double dx = static_cast<double>(i) - 0.5 * nx + 0.5;
  const double dy = static_cast<double>(j) - 0.5 * ny + 0.5;
  const double dz = static_cast<double>(k) - 0.5 * nz + 0.5;
  const bool core = (dx * dx + dy * dy + 2.0 * dz * dz) < 7.5;
  return core ? 25.0 : 1.0 + 0.3 * ((i + j + k) % 3);
}

void test_multiaxis_scalar_halos(void* comm, int rank, int np) {
  // Nz = 2 forces a multi-axis (y, z) pencil split whenever np >= 4!
  const int Nx = 8, Ny = 8, Nz = 2;
  const SpectralGrid grid(Nx, Ny, Nz, 8.0, 8.0, 2.0);
  auto backend = alouette::make_heffte_backend(FftKind::R2C, Nx, Ny, Nz, comm);
  const auto lo = backend->inbox_low();
  const auto hi = backend->inbox_high();
  const int lx = hi[0] - lo[0] + 1;
  const int ly = hi[1] - lo[1] + 1;
  const int lz = hi[2] - lo[2] + 1;

  Field<double> local_k("lambda", lx, ly, lz);
  for (int k = 0; k < lz; ++k) {
    for (int j = 0; j < ly; ++j) {
      for (int i = 0; i < lx; ++i) {
        local_k.host(i, j, k) =
            scalar_3d_property(lo[0] + i, lo[1] + j, lo[2] + k, Nx, Ny, Nz);
      }
    }
  }

  ThermalCell dist(grid, comm, local_k, GreenOperatorKind::WillotFD,
                   FaceRule::HarmonicMean, std::numeric_limits<double>::quiet_NaN(),
                   true, FftKind::R2C, ExecutionKind::Host);

  Field<double> global_k("global_lambda", Nx, Ny, Nz);
  for (int k = 0; k < Nz; ++k) {
    for (int j = 0; j < Ny; ++j) {
      for (int i = 0; i < Nx; ++i) {
        global_k.host(i, j, k) = scalar_3d_property(i, j, k, Nx, Ny, Nz);
      }
    }
  }
  ThermalCell serial(grid, reinterpret_cast<void*>(MPI_COMM_SELF), global_k,
                     GreenOperatorKind::WillotFD, FaceRule::HarmonicMean,
                     std::numeric_limits<double>::quiet_NaN(), true,
                     FftKind::R2C, ExecutionKind::Host);

  for (int load = 0; load < 3; ++load) {
    std::array<double, 3> E{};
    E[static_cast<std::size_t>(load)] = 1.0;
    dist.set_applied_gradient(E);
    serial.set_applied_gradient(E);
    require(dist.solve(1000, 1e-12), "multi-axis distributed thermal solve failed");
    require(serial.solve(1000, 1e-12), "serial reference thermal solve failed");
    for (int row = 0; row < 3; ++row) {
      require(std::abs(dist.effective(row, load) - serial.effective(row, load)) < 1e-11,
              "multi-axis halo lambda* differs from serial reference");
    }
  }

#ifdef ALOUETTE_HAVE_GPU
  ThermalCell dist_gpu(grid, comm, local_k, GreenOperatorKind::WillotFD,
                       FaceRule::HarmonicMean, std::numeric_limits<double>::quiet_NaN(),
                       true, FftKind::R2C, ExecutionKind::Cuda);
  for (int load = 0; load < 3; ++load) {
    std::array<double, 3> E{};
    E[static_cast<std::size_t>(load)] = 1.0;
    dist_gpu.set_applied_gradient(E);
    serial.set_applied_gradient(E);
    const auto b = alouette::field_transfers();
    require(dist_gpu.solve(1000, 1e-12), "multi-axis CUDA thermal solve failed");
    const auto a = alouette::field_transfers();
    require(b.host_to_device_calls == a.host_to_device_calls &&
            b.device_to_host_calls == a.device_to_host_calls,
            "multi-axis CUDA thermal solve staged a Field");
    require(serial.solve(1000, 1e-12), "serial reference thermal solve failed");
    for (int row = 0; row < 3; ++row) {
      require(std::abs(dist_gpu.effective(row, load) - serial.effective(row, load)) < 1e-10,
              "multi-axis CUDA halo lambda* differs from serial reference");
    }
  }
#endif
  if (rank == 0) {
    std::printf("  [thermal] multi-axis 3D halo (np=%d, Nz=2): PASS\n", np);
  }
}

void test_anisotropic_2d_crystal_and_laminate(void* comm, int rank, int np) {
  const int Nx = 16, Ny = 16;
  const SpectralGrid grid(Nx, Ny, 1, 16.0, 16.0, 1.0);
  auto backend = alouette::make_heffte_backend(FftKind::R2C, Nx, Ny, 1, comm);
  const auto lo = backend->inbox_low();
  const auto hi = backend->inbox_high();
  const int lx = hi[0] - lo[0] + 1;
  const int ly = hi[1] - lo[1] + 1;

  // 1. Uniform rotated anisotropic crystal: exact lambda* == K.
  const double theta = kPi / 6.0;
  const double c = std::cos(theta), s = std::sin(theta);
  const double k1 = 2.0, k2 = 10.0;
  const double kxx_u = k1 * c * c + k2 * s * s;
  const double kyy_u = k1 * s * s + k2 * c * c;
  const double kxy_u = (k1 - k2) * c * s;

  std::vector<Field<double>> k3;
  k3.emplace_back("kxx", lx, ly, 1);
  k3.emplace_back("kyy", lx, ly, 1);
  k3.emplace_back("kxy", lx, ly, 1);
  for (int j = 0; j < ly; ++j) {
    for (int i = 0; i < lx; ++i) {
      k3[0].host(i, j, 0) = kxx_u;
      k3[1].host(i, j, 0) = kyy_u;
      k3[2].host(i, j, 0) = kxy_u;
    }
  }
  ThermalCell crystal(grid, comm, k3);
  require(std::abs(crystal.lambda0() - 0.5 * (k1 + k2)) < 1e-12,
          "2D anisotropic eigenvalue midpoint mismatch");
  for (int load = 0; load < 2; ++load) {
    std::array<double, 3> E{};
    E[static_cast<std::size_t>(load)] = 1.0;
    crystal.set_applied_gradient(E);
    for (int a = 0; a < 2; ++a) {
      for (int j = 0; j < ly; ++j) {
        for (int i = 0; i < lx; ++i) {
          crystal.gradient(a).host(i, j, 0) +=
              0.05 * (a + 1) * std::sin(0.5 * (lo[0] + i) + 0.7 * (lo[1] + j));
        }
      }
    }
    require(crystal.solve(200, 1e-12), "2D crystal anisotropic solve failed");
  }
  require(std::abs(crystal.effective(0, 0) - kxx_u) < 1e-11, "crystal xx mismatch");
  require(std::abs(crystal.effective(1, 1) - kyy_u) < 1e-11, "crystal yy mismatch");
  require(std::abs(crystal.effective(0, 1) - kxy_u) < 1e-11, "crystal xy mismatch");
  require(std::abs(crystal.effective(1, 0) - kxy_u) < 1e-11, "crystal yx mismatch");

  // Also test 6-component input in 2D.
  std::vector<Field<double>> k6;
  for (int m = 0; m < 6; ++m) k6.emplace_back("k_" + std::to_string(m), lx, ly, 1);
  for (int j = 0; j < ly; ++j) {
    for (int i = 0; i < lx; ++i) {
      k6[0].host(i, j, 0) = kxx_u;
      k6[1].host(i, j, 0) = kyy_u;
      k6[2].host(i, j, 0) = 5.0;
      k6[3].host(i, j, 0) = kxy_u;
      k6[4].host(i, j, 0) = 0.0;
      k6[5].host(i, j, 0) = 0.0;
    }
  }
  ThermalCell crystal6(grid, comm, k6);
  for (int load = 0; load < 2; ++load) {
    std::array<double, 3> E{};
    E[static_cast<std::size_t>(load)] = 1.0;
    crystal6.set_applied_gradient(E);
    require(crystal6.solve(200, 1e-12), "2D 6-comp anisotropic solve failed");
  }
  require(std::abs(crystal6.effective(0, 1) - kxy_u) < 1e-11,
          "2D 6-comp crystal xy mismatch");

  // 2. Heterogeneous 2D x-laminate with off-diagonal conductivities -> exact closed form.
  const double a_xx = 2.0, a_yy = 4.0, a_xy = 0.5;
  const double b_xx = 8.0, b_yy = 12.0, b_xy = -2.0;
  for (int j = 0; j < ly; ++j) {
    for (int i = 0; i < lx; ++i) {
      const bool right = ((lo[0] + i) >= Nx / 2);
      k3[0].host(i, j, 0) = right ? b_xx : a_xx;
      k3[1].host(i, j, 0) = right ? b_yy : a_yy;
      k3[2].host(i, j, 0) = right ? b_xy : a_xy;
    }
  }
  ThermalCell lam2d(grid, comm, k3);
  for (int load = 0; load < 2; ++load) {
    std::array<double, 3> E{};
    E[static_cast<std::size_t>(load)] = 1.0;
    lam2d.set_applied_gradient(E);
    require(lam2d.solve(500, 1e-12), "2D anisotropic laminate failed");
  }
  const double inv_xx_avg = 0.5 * (1.0 / a_xx + 1.0 / b_xx);
  const double ratio_avg = 0.5 * (a_xy / a_xx + b_xy / b_xx);
  const double exact_xx = 1.0 / inv_xx_avg;
  const double exact_xy = exact_xx * ratio_avg;
  const double exact_yy =
      0.5 * ((a_yy - a_xy * a_xy / a_xx) + (b_yy - b_xy * b_xy / b_xx)) +
      exact_xy * ratio_avg;
  require(std::abs(lam2d.effective(0, 0) - exact_xx) < 1e-10, "2D lam exact xx");
  require(std::abs(lam2d.effective(0, 1) - exact_xy) < 1e-10, "2D lam exact xy");
  require(std::abs(lam2d.effective(1, 0) - exact_xy) < 1e-10, "2D lam exact yx");
  require(std::abs(lam2d.effective(1, 1) - exact_yy) < 1e-10, "2D lam exact yy");

  // 3. SPD / validation refusals (including collective rank-1 NaN).
  std::vector<Field<double>> bad2;
  bad2.emplace_back("b0", lx, ly, 1);
  bad2.emplace_back("b1", lx, ly, 1);
  require_throws([&] { ThermalCell c_bad(grid, comm, bad2); },
                 "2-component tensor in 2D did not throw");

  k3[2].host(0, 0, 0) = std::sqrt(k3[0].host(0, 0, 0) * k3[1].host(0, 0, 0)) + 0.1;
  require_throws([&] { ThermalCell c_bad_spd(grid, comm, k3); },
                 "non-SPD 2D tensor did not throw");
  k3[2].host(0, 0, 0) = a_xy;

  if (np >= 2) {
    if (rank == 1) {
      k3[0].host(0, 0, 0) = std::numeric_limits<double>::quiet_NaN();
    }
    require_throws([&] { ThermalCell c_nan(grid, comm, k3); },
                   "rank-1 NaN tensor did not throw collectively");
  }

#ifdef ALOUETTE_HAVE_GPU
  for (int j = 0; j < ly; ++j) {
    for (int i = 0; i < lx; ++i) {
      const bool right = ((lo[0] + i) >= Nx / 2);
      k3[0].host(i, j, 0) = right ? b_xx : a_xx;
      k3[1].host(i, j, 0) = right ? b_yy : a_yy;
      k3[2].host(i, j, 0) = right ? b_xy : a_xy;
    }
  }
  ThermalCell lam2d_gpu(grid, comm, k3, GreenOperatorKind::WillotFD,
                        std::numeric_limits<double>::quiet_NaN(), true,
                        FftKind::R2C, ExecutionKind::Cuda);
  for (int load = 0; load < 2; ++load) {
    std::array<double, 3> E{};
    E[static_cast<std::size_t>(load)] = 1.0;
    lam2d_gpu.set_applied_gradient(E);
    const auto b = alouette::field_transfers();
    require(lam2d_gpu.solve(500, 1e-12), "CUDA 2D anisotropic laminate failed");
    const auto a = alouette::field_transfers();
    require(b.host_to_device_calls == a.host_to_device_calls &&
            b.device_to_host_calls == a.device_to_host_calls,
            "CUDA 2D anisotropic solve staged a Field");
  }
  require(std::abs(lam2d_gpu.effective(0, 0) - exact_xx) < 1e-10, "CUDA 2D lam xx");
  require(std::abs(lam2d_gpu.effective(0, 1) - exact_xy) < 1e-10, "CUDA 2D lam xy");
  require(std::abs(lam2d_gpu.effective(1, 1) - exact_yy) < 1e-10, "CUDA 2D lam yy");
#endif
  if (rank == 0) {
    std::printf("  [thermal] 2D anisotropic crystal + laminate + refusals: PASS\n");
  }
}

void test_anisotropic_3d_laminate(void* comm, int rank) {
  const int Nx = 8, Ny = 8, Nz = 4;
  const SpectralGrid grid(Nx, Ny, Nz, 8.0, 8.0, 4.0);
  auto backend = alouette::make_heffte_backend(FftKind::R2C, Nx, Ny, Nz, comm);
  const auto lo = backend->inbox_low();
  const auto hi = backend->inbox_high();
  const int lx = hi[0] - lo[0] + 1;
  const int ly = hi[1] - lo[1] + 1;
  const int lz = hi[2] - lo[2] + 1;

  // Two anisotropic SPD phases layered along x.
  const double k1[6] = {2.0, 3.0, 4.0, 0.3, -0.2, 0.4};
  const double k2[6] = {6.0, 9.0, 12.0, -0.8, 0.5, -0.6};

  std::vector<Field<double>> k6;
  for (int m = 0; m < 6; ++m) k6.emplace_back("k3d_" + std::to_string(m), lx, ly, lz);
  for (int k = 0; k < lz; ++k) {
    for (int j = 0; j < ly; ++j) {
      for (int i = 0; i < lx; ++i) {
        const bool right = ((lo[0] + i) >= Nx / 2);
        const double* src = right ? k2 : k1;
        for (int m = 0; m < 6; ++m) {
          k6[static_cast<std::size_t>(m)].host(i, j, k) = src[m];
        }
      }
    }
  }

  ThermalCell lam3d(grid, comm, k6);
  for (int load = 0; load < 3; ++load) {
    std::array<double, 3> E{};
    E[static_cast<std::size_t>(load)] = 1.0;
    lam3d.set_applied_gradient(E);
    require(lam3d.solve(500, 1e-12), "3D anisotropic laminate failed");
  }

  // Exact 3D x-laminate closed form.
  const auto mat = [](const double p[6]) {
    return std::array<std::array<double, 3>, 3>{{
        {{p[0], p[3], p[4]}},
        {{p[3], p[1], p[5]}},
        {{p[4], p[5], p[2]}},
    }};
  };
  const auto m1 = mat(k1), m2 = mat(k2);
  const double inv_xx = 0.5 * (1.0 / m1[0][0] + 1.0 / m2[0][0]);
  double exact[3][3]{};
  exact[0][0] = 1.0 / inv_xx;
  for (int b = 1; b < 3; ++b) {
    const double r = 0.5 * (m1[0][b] / m1[0][0] + m2[0][b] / m2[0][0]);
    exact[0][b] = exact[0][0] * r;
    exact[b][0] = exact[0][b];
  }
  for (int a = 1; a < 3; ++a) {
    for (int b = 1; b < 3; ++b) {
      const double ra = 0.5 * (m1[0][a] / m1[0][0] + m2[0][a] / m2[0][0]);
      const double rb = 0.5 * (m1[0][b] / m1[0][0] + m2[0][b] / m2[0][0]);
      exact[a][b] =
          0.5 * ((m1[a][b] - m1[a][0] * m1[0][b] / m1[0][0]) +
                 (m2[a][b] - m2[a][0] * m2[0][b] / m2[0][0])) +
          exact[0][0] * ra * rb;
    }
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      require(std::abs(lam3d.effective(i, j) - exact[i][j]) < 1e-10,
              "3D anisotropic laminate exact mismatch");
    }
  }

  // Verify 3x3 Sylvester refusal (2x2 SPD, 3x3 indefinite).
  k6[4].host(0, 0, 0) = 10.0;
  require_throws([&] { ThermalCell bad3d(grid, comm, k6); },
                 "3x3 non-SPD tensor did not throw");
  k6[4].host(0, 0, 0) = k1[4];

#ifdef ALOUETTE_HAVE_GPU
  ThermalCell lam3d_gpu(grid, comm, k6, GreenOperatorKind::WillotFD,
                        std::numeric_limits<double>::quiet_NaN(), true,
                        FftKind::R2C, ExecutionKind::Cuda);
  for (int load = 0; load < 3; ++load) {
    std::array<double, 3> E{};
    E[static_cast<std::size_t>(load)] = 1.0;
    lam3d_gpu.set_applied_gradient(E);
    require(lam3d_gpu.solve(500, 1e-12), "CUDA 3D anisotropic laminate failed");
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      require(std::abs(lam3d_gpu.effective(i, j) - exact[i][j]) < 1e-10,
              "CUDA 3D anisotropic laminate exact mismatch");
    }
  }
#endif
  if (rank == 0) {
    std::printf("  [thermal] 3D anisotropic laminate: PASS\n");
  }
}

}  // namespace

/**
 * \brief Entry point for phase-3 thermal tests.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);
  try {
#ifdef ALOUETTE_HAVE_GPU
    Runtime::configure_cuda(Runtime::mpi_comm(), true);
#endif
    Runtime::init(argc, argv);
    void* comm = Runtime::mpi_comm();
    test_multiaxis_scalar_halos(comm, rank, np);
    test_anisotropic_2d_crystal_and_laminate(comm, rank, np);
    test_anisotropic_3d_laminate(comm, rank);
    Runtime::finalize();
    if (rank == 0) {
      std::printf("PASS: phase3.thermal (np=%d)\n", np);
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "rank %d: %s\n", rank, error.what());
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Finalize();
  return 0;
}
