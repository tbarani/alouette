// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_phase3_mechanics.cxx
 * \brief Verify arbitrary/stress/mixed macro loads, heterogeneous matrix-free
 *        Newton-Krylov, and CUDA IsotropicLaw tangent on MechanicsCell.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/mechanics/IsotropicLaw.h"
#include "alouette/homogenization/mechanics/LocalLaw.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"

#include <mpi.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using alouette::CudaTransport;
using alouette::ExecutionKind;
using alouette::FftKind;
using alouette::Field;
using alouette::FieldResidency;
using alouette::Runtime;
using alouette::SpectralGrid;
using alouette::homogenization::mechanics::ComponentBC;
using alouette::homogenization::mechanics::GreenOperatorKind;
using alouette::homogenization::mechanics::IsotropicLaw;
using alouette::homogenization::mechanics::kAutoMidpoint;
using alouette::homogenization::mechanics::kStrainComponents;
using alouette::homogenization::mechanics::kSymComponents;
using alouette::homogenization::mechanics::LocalLaw;
using alouette::homogenization::mechanics::MacroLoad;
using alouette::homogenization::mechanics::MechanicsCell;
using alouette::homogenization::mechanics::NewtonOptions;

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

/// Heterogeneous nonlinear law: sigma = (lam(x) + gamma tr(eps)) tr(eps) I + 2 mu(x) eps.
class HeteroNonlinearLaw final : public LocalLaw {
 public:
  HeteroNonlinearLaw(const Field<double>& lam, const Field<double>& mu,
                     double gamma)
      : lam_(lam), mu_(mu), gamma_(gamma) {}

  void stress(const std::vector<Field<double>>& strain,
              std::vector<Field<double>>& sigma) override {
    const int nx = lam_.extent(0);
    const int ny = lam_.extent(1);
    const int nz = lam_.extent(2);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double e0 = strain[0].host(i, j, k);
          const double e1 = strain[1].host(i, j, k);
          const double e2 = strain[2].host(i, j, k);
          if (!std::isfinite(e0) || !std::isfinite(e1) || !std::isfinite(e2)) {
            throw std::runtime_error("HeteroNonlinearLaw: non-finite strain");
          }
          const double tr = e0 + e1 + e2;
          const double l = lam_.host(i, j, k);
          const double m = mu_.host(i, j, k);
          for (int a = 0; a < 3; ++a) {
            sigma[static_cast<std::size_t>(a)].host(i, j, k) =
                l * tr + gamma_ * tr * tr +
                2.0 * m * strain[static_cast<std::size_t>(a)].host(i, j, k);
          }
          for (int a = 3; a < kStrainComponents; ++a) {
            sigma[static_cast<std::size_t>(a)].host(i, j, k) =
                2.0 * m * strain[static_cast<std::size_t>(a)].host(i, j, k);
          }
        }
      }
    }
  }

  bool supports_tangent() const override { return true; }

  void stress_and_tangent(const std::vector<Field<double>>& strain,
                          std::vector<Field<double>>& sigma,
                          std::vector<Field<double>>& tangent) override {
    stress(strain, sigma);
    const int nx = lam_.extent(0);
    const int ny = lam_.extent(1);
    const int nz = lam_.extent(2);
    if (tangent.size() != 36) {
      tangent.clear();
      tangent.reserve(36);
      for (int c = 0; c < 36; ++c) {
        tangent.emplace_back("K_" + std::to_string(c), nx, ny, nz);
      }
    }
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double tr = strain[0].host(i, j, k) +
                            strain[1].host(i, j, k) +
                            strain[2].host(i, j, k);
          const double l = lam_.host(i, j, k);
          const double m = mu_.host(i, j, k);
          const double dtr = l + 2.0 * gamma_ * tr;
          for (int a = 0; a < 6; ++a) {
            for (int b = 0; b < 6; ++b) {
              double v = 0.0;
              if (a < 3 && b < 3) {
                v = (a == b) ? (dtr + 2.0 * m) : dtr;
              } else if (a == b) {
                v = 2.0 * m;
              }
              tangent[static_cast<std::size_t>(a * 6 + b)].host(i, j, k) = v;
            }
          }
        }
      }
    }
  }

 private:
  Field<double> lam_;
  Field<double> mu_;
  double gamma_;
};

void build_laminate_fields(const SpectralGrid& grid, void* comm, FftKind fft,
                           Field<double>& lam, Field<double>& mu) {
  auto backend = alouette::make_heffte_backend(fft, grid.Nx, grid.Ny, grid.Nz, comm);
  const auto lo = backend->inbox_low();
  const auto hi = backend->inbox_high();
  const int nx = hi[0] - lo[0] + 1;
  const int ny = hi[1] - lo[1] + 1;
  const int nz = hi[2] - lo[2] + 1;
  lam = Field<double>("lambda", nx, ny, nz);
  mu = Field<double>("mu", nx, ny, nz);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const int gx = lo[0] + i;
        const bool stiff = (gx >= grid.Nx / 2);
        lam.host(i, j, k) = stiff ? 5.0 : 1.0;
        mu.host(i, j, k) = stiff ? 4.0 : 1.0;
      }
    }
  }
}

void test_arbitrary_strain_and_getters(void* comm) {
  const SpectralGrid grid(8, 8, 1, 8.0, 8.0, 1.0);
  Field<double> lam("lam", 1, 1, 1);
  Field<double> mu("mu", 1, 1, 1);
  build_laminate_fields(grid, comm, FftKind::R2C, lam, mu);

  MechanicsCell cell(grid, comm, lam, mu, GreenOperatorKind::WillotHEX1,
                     kAutoMidpoint, kAutoMidpoint, true);

  // Bounds checking on getters.
  require_throws([&] { (void)static_cast<const MechanicsCell&>(cell).strain(-1); },
                 "const strain(-1) did not throw");
  require_throws([&] { (void)static_cast<const MechanicsCell&>(cell).strain(6); },
                 "const strain(6) did not throw");
  require_throws([&] { (void)cell.stress(-1); }, "stress(-1) did not throw");
  require_throws([&] { (void)cell.stress(6); }, "stress(6) did not throw");

  // 2D E[2] != 0 refusal and non-finite refusal.
  require_throws([&] { cell.set_applied_strain({0.0, 0.0, 0.1, 0.0, 0.0, 0.0}); },
                 "2D E[2] != 0 did not throw");
  require_throws(
      [&] {
        cell.set_applied_strain(
            {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 0.0, 0.0, 0.0});
      },
      "NaN strain did not throw");

  // Compute reference C* from unit loads.
  std::array<std::array<double, kSymComponents>, kSymComponents> cstar{};
  for (int col : {0, 1, 3, 4, 5}) {
    std::array<double, kSymComponents> e{};
    e[static_cast<std::size_t>(col)] = 1.0;
    cell.set_applied_strain(e);
    require(cell.solve(500, 1e-12), "unit load solve failed");
    for (int row = 0; row < kSymComponents; ++row) {
      cstar[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] =
          cell.mean_stress(row);
    }
  }

  // Arbitrary non-unit strain load.
  const std::array<double, kSymComponents> E_arb = {
      0.015, -0.004, 0.0, 0.008, 0.002, -0.003};
  cell.set_applied_strain(E_arb);
  require(cell.solve(500, 1e-12), "arbitrary strain solve failed");
  for (int row = 0; row < kSymComponents; ++row) {
    require(std::abs(cell.mean_strain(row) - E_arb[static_cast<std::size_t>(row)]) < 1e-12,
            "arbitrary strain mean mismatch");
    double expected_sig = 0.0;
    for (int col = 0; col < kSymComponents; ++col) {
      expected_sig += cstar[static_cast<std::size_t>(row)]
                           [static_cast<std::size_t>(col)] *
                      E_arb[static_cast<std::size_t>(col)];
    }
    require(std::abs(cell.mean_stress(row) - expected_sig) < 1e-11,
            "arbitrary strain superposition mismatch");
  }

  // Verify const strain() and stress() getters reflect the converged state.
  const MechanicsCell& ccell = cell;
  const int nx = ccell.strain(0).extent(0);
  const int ny = ccell.strain(0).extent(1);
  const int nz = ccell.strain(0).extent(2);
  double local_sig0 = 0.0;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        local_sig0 += ccell.stress(0).host(i, j, k);
      }
    }
  }
  double global_sig0 = 0.0;
  MPI_Allreduce(&local_sig0, &global_sig0, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  global_sig0 /= static_cast<double>(grid.Nx * grid.Ny * grid.Nz);
  require(std::abs(global_sig0 - cell.mean_stress(0)) < 1e-12,
          "stress(0) field average does not match mean_stress(0)");
}

void test_stress_and_mixed_bcs(void* comm, bool three_d) {
  const SpectralGrid grid(8, 8, three_d ? 4 : 1, 8.0, 8.0, three_d ? 4.0 : 1.0);
  Field<double> lam("lam", 1, 1, 1);
  Field<double> mu("mu", 1, 1, 1);
  build_laminate_fields(grid, comm, FftKind::R2C, lam, mu);

  MechanicsCell fp(grid, comm, lam, mu, GreenOperatorKind::WillotHEX1,
                   kAutoMidpoint, kAutoMidpoint, true);
  MechanicsCell nk(grid, comm, lam, mu, GreenOperatorKind::WillotHEX1,
                   kAutoMidpoint, kAutoMidpoint, false);

  if (!three_d) {
    require_throws([&] { fp.set_applied_stress({1.0, 0.0, 0.5, 0.0, 0.0, 0.0}); },
                   "2D stress zz != 0 did not throw");
  }

  // 1. Pure Stress BC (plane stress Sigma_zz = 0 in 2D; full 3D stress in 3D).
  const std::array<double, kSymComponents> Sigma = {
      8.0, 2.5, three_d ? -1.5 : 0.0, 1.2, -0.4, 0.7};
  fp.set_applied_stress(Sigma);
  nk.set_applied_stress(Sigma);
  require(fp.solve(800, 1e-11), "fixed-point pure stress BC did not converge");
  require(nk.solve_newton(20, 1e-11), "Newton-Krylov pure stress BC did not converge");

  for (int a = 0; a < kSymComponents; ++a) {
    require(std::abs(fp.mean_stress(a) - Sigma[static_cast<std::size_t>(a)]) < 1e-10,
            "fixed-point stress BC target mismatch");
    require(std::abs(nk.mean_stress(a) - Sigma[static_cast<std::size_t>(a)]) < 1e-10,
            "Newton-Krylov stress BC target mismatch");
    require(std::abs(fp.mean_strain(a) - nk.mean_strain(a)) < 1e-9,
            "fixed-point vs NK mean strain mismatch under stress BC");
  }
  if (!three_d) {
    // Under 2D plane stress with tensile Sigma_xx, Sigma_yy and Sigma_zz = 0,
    // Poisson contraction makes <eps_zz> strictly negative.
    require(nk.mean_strain(2) < -0.1,
            "2D plane-stress eps_zz contraction missing");
  }

  // 2. Mixed BC: uniaxial strain eps_xx = 0.02, all other stress components = 0.
  const MacroLoad mixed = MacroLoad::mixed(
      {ComponentBC::Strain, ComponentBC::Stress, ComponentBC::Stress,
       ComponentBC::Stress, ComponentBC::Stress, ComponentBC::Stress},
      {0.02, 0.0, 0.0, 0.0, 0.0, 0.0});
  fp.set_macro_load(mixed);
  nk.set_macro_load(mixed);
  require(fp.solve(800, 1e-11), "fixed-point mixed BC did not converge");
  require(nk.solve_newton(20, 1e-11), "Newton-Krylov mixed BC did not converge");

  require(std::abs(fp.mean_strain(0) - 0.02) < 1e-12, "fp mixed eps_xx mismatch");
  require(std::abs(nk.mean_strain(0) - 0.02) < 1e-12, "nk mixed eps_xx mismatch");
  for (int a = 1; a < kSymComponents; ++a) {
    require(std::abs(fp.mean_stress(a)) < 1e-10, "fp mixed zero-stress mismatch");
    require(std::abs(nk.mean_stress(a)) < 1e-10, "nk mixed zero-stress mismatch");
    require(std::abs(fp.mean_strain(a) - nk.mean_strain(a)) < 1e-9,
            "fp vs nk lateral strain mismatch under mixed BC");
  }
}

void test_heterogeneous_nonlinear_newton(void* comm, bool three_d) {
  const SpectralGrid grid(8, 8, three_d ? 4 : 1, 8.0, 8.0, three_d ? 4.0 : 1.0);
  Field<double> lam("lam", 1, 1, 1);
  Field<double> mu("mu", 1, 1, 1);
  build_laminate_fields(grid, comm, FftKind::R2C, lam, mu);

  HeteroNonlinearLaw law(lam, mu, 0.5);
  MechanicsCell fp(grid, comm, law, GreenOperatorKind::WillotHEX1, 3.0, 2.5, true);
  MechanicsCell nk(grid, comm, law, GreenOperatorKind::WillotHEX1, 3.0, 2.5, false);

  const std::array<double, kSymComponents> E = {
      0.03, -0.01, three_d ? 0.005 : 0.0, 0.01, 0.0, 0.0};
  fp.set_applied_strain(E);
  nk.set_applied_strain(E);

  NewtonOptions opts;
  opts.krylov_rtol = 1e-5;
  opts.krylov_max_iter = 60;
  opts.krylov_restart = 30;
  opts.use_line_search = true;
  opts.armijo_c1 = 1e-4;
  opts.max_backtracks = 8;

  require(fp.solve(500, 1e-11), "nonlinear hetero fixed-point did not converge");
  require(nk.solve_newton(20, 1e-11, opts),
          "nonlinear hetero Newton-Krylov did not converge");
  for (int a = 0; a < kSymComponents; ++a) {
    require(std::abs(fp.mean_stress(a) - nk.mean_stress(a)) < 1e-9,
            "nonlinear hetero FP vs NK mean stress mismatch");
  }
}

#ifdef ALOUETTE_HAVE_GPU
void test_cuda_phase3_mechanics(void* comm, bool three_d) {
  const SpectralGrid grid(8, 8, three_d ? 4 : 1, 8.0, 8.0, three_d ? 4.0 : 1.0);
  Field<double> lam("lam", 1, 1, 1);
  Field<double> mu("mu", 1, 1, 1);
  build_laminate_fields(grid, comm, FftKind::R2C, lam, mu);
  const int nx = lam.extent(0);
  const int ny = lam.extent(1);
  const int nz = lam.extent(2);

  // 1. IsotropicLaw CUDA tangent validation & comparison against Host.
  IsotropicLaw host_law(lam, mu, ExecutionKind::Host);
  IsotropicLaw cuda_law(lam, mu, ExecutionKind::Cuda);
  require(cuda_law.supports_tangent(), "IsotropicLaw CUDA supports_tangent() must be true");

  std::vector<Field<double>> e_host, s_host, k_host;
  std::vector<Field<double>> e_cuda, s_cuda, k_cuda;
  for (int a = 0; a < kSymComponents; ++a) {
    e_host.emplace_back("eh_" + std::to_string(a), nx, ny, nz);
    s_host.emplace_back("sh_" + std::to_string(a), nx, ny, nz);
    e_cuda.emplace_back("ec_" + std::to_string(a), nx, ny, nz, FieldResidency::Cuda);
    s_cuda.emplace_back("sc_" + std::to_string(a), nx, ny, nz, FieldResidency::Cuda);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          e_host.back().host(i, j, k) = 0.01 * (a + 1) + 0.001 * i;
        }
      }
    }
    e_cuda.back().copy_from(e_host.back());
  }
  // Bad shape check before CUDA kernel launch.
  std::vector<Field<double>> bad_tangent;
  for (int c = 0; c < 36; ++c) {
    bad_tangent.emplace_back("bad", nx + 1, ny, nz, FieldResidency::Cuda);
  }
  require_throws([&] { cuda_law.stress_and_tangent(e_cuda, s_cuda, bad_tangent); },
                 "CUDA stress_and_tangent did not refuse bad tangent shape");

  host_law.stress_and_tangent(e_host, s_host, k_host);
  cuda_law.stress_and_tangent(e_cuda, s_cuda, k_cuda);
  for (int c = 0; c < 36; ++c) {
    auto kc = k_cuda[static_cast<std::size_t>(c)].read_host();
    int p = 0;
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          require(std::abs(kc.values()[p++] -
                           k_host[static_cast<std::size_t>(c)].host(i, j, k)) < 1e-13,
                  "CUDA vs Host IsotropicLaw tangent mismatch");
        }
      }
    }
  }

  // 2. CUDA heterogeneous Newton-Krylov & Stress/Mixed BCs with zero staging.
  MechanicsCell gpu_fp(grid, comm, lam, mu, GreenOperatorKind::WillotHEX1,
                       kAutoMidpoint, kAutoMidpoint, true, FftKind::R2C,
                       ExecutionKind::Cuda);
  MechanicsCell gpu_nk(grid, comm, lam, mu, GreenOperatorKind::WillotHEX1,
                       kAutoMidpoint, kAutoMidpoint, false, FftKind::R2C,
                       ExecutionKind::Cuda);
  MechanicsCell cpu_nk(grid, comm, lam, mu, GreenOperatorKind::WillotHEX1,
                       kAutoMidpoint, kAutoMidpoint, false, FftKind::R2C,
                       ExecutionKind::Host);

  const MacroLoad mixed = MacroLoad::mixed(
      {ComponentBC::Strain, ComponentBC::Stress, ComponentBC::Stress,
       ComponentBC::Stress, ComponentBC::Stress, ComponentBC::Stress},
      {0.02, 0.0, 0.0, 0.0, 0.0, 0.0});
  gpu_fp.set_macro_load(mixed);
  gpu_nk.set_macro_load(mixed);
  cpu_nk.set_macro_load(mixed);

  const auto b1 = alouette::field_transfers();
  require(gpu_fp.solve(800, 1e-10), "CUDA mixed BC fixed-point failed");
  require(gpu_nk.solve_newton(20, 1e-10), "CUDA mixed BC Newton-Krylov failed");
  const auto a1 = alouette::field_transfers();
  require(b1.host_to_device_calls == a1.host_to_device_calls &&
          b1.device_to_host_calls == a1.device_to_host_calls,
          "CUDA mixed BC solve staged a Field");

  require(cpu_nk.solve_newton(20, 1e-10), "Host mixed BC Newton-Krylov failed");
  for (int a = 0; a < kSymComponents; ++a) {
    require(std::abs(gpu_fp.mean_strain(a) - cpu_nk.mean_strain(a)) < 1e-9,
            "CUDA FP vs Host NK mean strain mismatch");
    require(std::abs(gpu_nk.mean_strain(a) - cpu_nk.mean_strain(a)) < 1e-9,
            "CUDA NK vs Host NK mean strain mismatch");
    require(std::abs(gpu_nk.mean_stress(a) - cpu_nk.mean_stress(a)) < 1e-9,
            "CUDA NK vs Host NK mean stress mismatch");
  }
}
#endif

}  // namespace

/**
 * \brief Entry point for phase-3 mechanics tests.
 * \param argc Argument count.
 * \param argv Argument vector (`3d` selects 3D tests).
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  const bool three_d = argc > 1 && std::string(argv[1]) == "3d";
  MPI_Init(&argc, &argv);
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  try {
#ifdef ALOUETTE_HAVE_GPU
    Runtime::configure_cuda(Runtime::mpi_comm(), true);
#endif
    Runtime::init(argc, argv);
    void* comm = Runtime::mpi_comm();
    if (!three_d) {
      test_arbitrary_strain_and_getters(comm);
    }
    test_stress_and_mixed_bcs(comm, three_d);
    test_heterogeneous_nonlinear_newton(comm, three_d);
#ifdef ALOUETTE_HAVE_GPU
    test_cuda_phase3_mechanics(comm, three_d);
#endif
    Runtime::finalize();
    if (rank == 0) {
      std::printf("PASS: phase3.mechanics (%s)\n", three_d ? "3D" : "2D");
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "rank %d: %s\n", rank, error.what());
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Finalize();
  return 0;
}
