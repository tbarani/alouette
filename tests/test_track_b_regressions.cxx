// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_track_b_regressions.cxx
 * \brief Regression tests for Track B performance, GPU-aware MPI, and portability fixes.
 * \author Tommaso Barani
 */
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/CudaFft.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/fft/FieldFft.h"
#include "alouette/fft/RealTransform.h"
#include "alouette/io/RunManifest.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/BoundaryPoreSolver.h"
#include "alouette/time/JointPoreOperator.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "free_energy_registry.h"
#include "../src/fft/FieldRealTransform.h"

#ifdef ALOUETTE_HAVE_GPU
#include "../src/core/DevicePhysicalRows.h"
#include "../src/core/ExecSpace.h"
#include "../src/core/FieldAccess.h"
#include "../src/models/DeviceThermodynamics.h"
#include "../src/time/DeviceStep.h"
#include <Kokkos_Core.hpp>
#endif

#include <mpi.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void require(bool ok, const std::string& msg) {
  if (!ok) {
    throw std::runtime_error("test_track_b_regressions: " + msg);
  }
}

#ifdef ALOUETTE_HAVE_GPU
void require_mpi(bool ok, const std::string& msg, MPI_Comm comm) {
  int local = ok ? 0 : 1;
  int failed = 0;
  MPI_Allreduce(&local, &failed, 1, MPI_INT, MPI_MAX, comm);
  if (failed != 0) {
    throw std::runtime_error("test_track_b_regressions (MPI): " + msg);
  }
}

template <class Ex, class Fn>
void require_throws_serial(Fn&& fn, const std::string& msg) {
  bool caught = false;
  try {
    fn();
  } catch (const Ex&) {
    caught = true;
  }
  require(caught, msg);
}
#endif

void test_joint_pore_operator_frozen_psin_caching() {
  using namespace alouette;
  using namespace alouette::time;
  using Vec = core::KrylovVector;

  const core::BoundaryGrid grid(6, 8, 1.0, 1.4, Runtime::mpi_comm());
  auto mp = PoreMigration::nondim_parameters();
  mp.mobility = 0.2;
  mp.sigma = 0.001;
  mp.evap_enthalpy = 0.1;
  mp.curvature_ratio = 7.0;
  const PoreMigration model(mp);

  BoundaryPoreStepParams params;
  params.scheme = BoundaryPoreScheme::JointTest6;
  params.dt = 0.02;
  params.t_bottom = 1.01;
  params.t_top = 0.99;
  params.newton_rtol = 1e-11;
  params.newton_atol = 1e-14;
  params.atol = 1e-14;
  params.rtol = 1e-13;

  BoundaryPoreState state(grid);
  for (int j = 0; j < grid.local_ny(); ++j) {
    for (int i = 0; i < grid.nx(); ++i) {
      const double x = (i + 0.5) / grid.nx();
      const double y = (j + grid.local_y0() + 0.5) / grid.ny();
      state.phi.host(i, j) = 0.45 + 0.15 * std::cos(std::numbers::pi * x) *
                                         std::cos(2.0 * std::numbers::pi * y);
      state.temperature.host(i, j) =
          1.01 - 0.02 * y + 0.003 * std::cos(std::numbers::pi * x) *
                                std::sin(std::numbers::pi * y);
      state.temperature_history.host(i, j) =
          state.temperature.host(i, j) - 0.001 * std::sin(std::numbers::pi * y);
      state.psi.host(i, j) =
          model.psi_eq(state.temperature.host(i, j)) +
          0.02 * std::sin(std::numbers::pi * y);
    }
  }
  state.phi_history = state.phi;
  state.psi_history = state.psi;

  const std::size_t n = state.phi.size();
  Vec u1(2 * n), u2(2 * n), dir(2 * n);
  for (std::size_t c = 0; c < n; ++c) {
    u1[c] = 0.002 * std::cos(0.4 * static_cast<double>(c + 1));
    u1[n + c] = 0.003 * std::sin(0.6 * static_cast<double>(c + 1));
    u2[c] = -0.015 * std::sin(0.3 * static_cast<double>(c + 1));
    u2[n + c] = 0.012 * std::cos(0.5 * static_cast<double>(c + 1));
    dir[c] = std::cos(0.25 * static_cast<double>(c + 1));
    dir[n + c] = std::sin(0.35 * static_cast<double>(c + 1) + 0.2);
  }

  JointPoreOperator op(grid, model, params, state);
  Vec r1_first, j1_first, r2, j2, r1_second, j1_second;
  op.linearize(u1);
  op.residual(u1, r1_first);
  op.jacobian(dir, j1_first);

  op.linearize(u2);
  op.residual(u2, r2);
  op.jacobian(dir, j2);

  op.linearize(u1);
  op.residual(u1, r1_second);
  op.jacobian(dir, j1_second);

  JointPoreOperator fresh(grid, model, params, state);
  Vec r1_fresh, j1_fresh;
  fresh.linearize(u1);
  fresh.residual(u1, r1_fresh);
  fresh.jacobian(dir, j1_fresh);

  require(r1_first.size() == 2 * n && r1_second.size() == 2 * n &&
              j1_first.size() == 2 * n && j1_second.size() == 2 * n,
          "JointPoreOperator residual/jacobian size mismatch");
  for (std::size_t c = 0; c < 2 * n; ++c) {
    require(std::isfinite(r1_first[c]) && std::isfinite(j1_first[c]),
            "JointPoreOperator produced non-finite output");
    require(r1_first[c] == r1_second[c] && r1_second[c] == r1_fresh[c],
            "JointPoreOperator residual changed after repeated linearize()");
    require(j1_first[c] == j1_second[c] && j1_second[c] == j1_fresh[c],
            "JointPoreOperator jacobian changed after repeated linearize()");
  }
}

void run_serial() {
  test_joint_pore_operator_frozen_psin_caching();
  std::cout << "PASS track_b.serial\n";
}

#ifdef ALOUETTE_HAVE_GPU
void test_field_fft_polymorphic_delete() {
  using namespace alouette;
  std::unique_ptr<FieldFft> fft = std::make_unique<CudaFft>(
      FftKind::R2C, std::array<int, 3>{8, 8, 1}, Runtime::mpi_comm());
  require(fft->execution() == ExecutionKind::Device,
          "CudaFft must have ExecutionKind::Device");
  require(fft->residency() == FieldResidency::Device,
          "CudaFft must have FieldResidency::Device");
  const auto rshape = fft->real_shape();
  const auto sshape = fft->spectral_shape();
  Field<double> r("r_poly", rshape[0], rshape[1], rshape[2],
                  FieldResidency::Device);
  Field<std::complex<double>> s("s_poly", sshape[0], sshape[1], sshape[2],
                                FieldResidency::Device);
  {
    auto lease = r.overwrite_host();
    for (std::size_t i = 0; i < r.size(); ++i) {
      lease.values()[i] = 0.25 + 0.01 * static_cast<double>(i);
    }
    lease.commit();
  }
  fft->forward(r, s);
  fft->inverse(s, r);
  {
    auto read = r.read_host();
    require(std::abs(read.values()[0] - 0.25) < 1e-13,
            "CudaFft roundtrip mismatch before polymorphic deletion");
  }
  fft.reset();
}

void test_device_step_copy_and_abm_undealiased() {
  using namespace alouette;
  {
    const SpectralGrid grid(8, 8, 1, 4.0, 4.0, 1.0);
    const auto model = generated::make_model("spinodal_ch");
    require(static_cast<bool>(model), "spinodal_ch model unavailable");
    auto hooks = detail::device_thermodynamics(*model);
    FieldFft plan(FftKind::R2C, {8, 8, 1}, Runtime::mpi_comm(),
                  ExecutionKind::Device);
    detail::DeviceStep step(grid, std::move(hooks), FftKind::R2C,
                            std::move(plan));
    const auto [sx, sy, sz] = step.fft.spectral_shape();
    Field<std::complex<double>> src("spec_src", sx, sy, sz,
                                    FieldResidency::Device);
    Field<std::complex<double>> dst("spec_dst", sx, sy, sz,
                                    FieldResidency::Device);

    std::vector<std::complex<double>> expected(src.size());
    {
      auto lease = src.overwrite_host();
      for (std::size_t i = 0; i < src.size(); ++i) {
        expected[i] = std::complex<double>(1.5 + 0.1 * static_cast<double>(i),
                                           -0.75 + 0.05 * static_cast<double>(i));
        lease.values()[i] = expected[i];
      }
      lease.commit();
    }

    const auto check_matches_expected = [&](const Field<std::complex<double>>& f,
                                            const char* label) {
      auto r = f.read_host();
      for (std::size_t i = 0; i < expected.size(); ++i) {
        require(r.values()[i] == expected[i], label);
      }
    };

    step.copy_spectrum(src, dst);
    check_matches_expected(dst, "DeviceStep::copy_spectrum mismatch");

    step.copy_spectrum(src, src);
    check_matches_expected(src, "DeviceStep::copy_spectrum aliasing mismatch");

    {
      auto lease = dst.overwrite_host();
      std::fill(lease.values().begin(), lease.values().end(),
                std::complex<double>{0.0, 0.0});
      lease.commit();
    }
    step.copy_filtered(src, dst, false);
    check_matches_expected(dst, "DeviceStep::copy_filtered(false) mismatch");

    step.copy_filtered(src, src, false);
    check_matches_expected(
        src, "DeviceStep::copy_filtered(false) aliasing mismatch");
  }

  {
    const SpectralGrid grid(12, 10, 1, 6.0, 5.0, 1.0);
    const auto model = generated::make_model("spinodal_ch");
    AdamsBashforthMoulton host(grid, *model, 0.015, nullptr, FftKind::R2C,
                               ExecutionKind::Host);
    AdamsBashforthMoulton dev(grid, *model, 0.015, nullptr, FftKind::R2C,
                              ExecutionKind::Device);
    for (auto* solver : {&host, &dev}) {
      solver->set_dealiasing(false);
      solver->set_predictor_order(3);
      solver->set_corrector_order(3);
      solver->set_corrector_steps(1);
    }

    const auto [nx, ny, nz] = host.local_shape();
    Field<double> ic("abm_ic", nx, ny, nz);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double x = 2.0 * std::numbers::pi * i / grid.Nx;
          const double y = 2.0 * std::numbers::pi * j / grid.Ny;
          ic.host(i, j, k) = 0.25 + 0.08 * std::cos(x) * std::sin(y) +
                             0.03 * std::cos(5.0 * x + 4.0 * y);
        }
      }
    }
    host.field(0).copy_from(ic);
    dev.field(0).copy_from(ic);

    const auto before = field_transfers();
    for (int s = 0; s < 4; ++s) {
      dev.step();
    }
    const auto after = field_transfers();
    require(after.device_to_host_bytes == before.device_to_host_bytes &&
                after.host_to_device_bytes == before.host_to_device_bytes,
            "Device ABM undealiased multi-step performed host/device transfers");

    for (int s = 0; s < 4; ++s) {
      host.step();
    }
    const auto dev_read = dev.field(0).read_host();
    double max_abs_diff = 0.0;
    for (std::size_t i = 0; i < host.field(0).size(); ++i) {
      const double d =
          std::abs(host.field(0).host_data()[i] - dev_read.values()[i]);
      require(std::isfinite(d), "Device ABM undealiased produced non-finite");
      max_abs_diff = std::max(max_abs_diff, d);
    }
    require(max_abs_diff < 1e-12,
            "Device ABM undealiased disagrees with Host: max_abs_diff=" +
                std::to_string(max_abs_diff));
  }
}

void test_device_physical_rows_serial() {
  using namespace alouette;
  const core::BoundaryGrid grid(8, 6, 1.0, 1.0, Runtime::mpi_comm());
  detail::DevicePhysicalRows rows(grid, /*capacity=*/1);
  const auto nx = static_cast<std::size_t>(grid.nx());
  const auto n = nx * static_cast<std::size_t>(grid.local_ny());
  detail::RealView<detail::DeviceExec> slab("dpr_slab", n);
  detail::RealView<detail::DeviceExec> halo("dpr_halo", 2 * nx);
  Kokkos::deep_copy(slab, 3.5);
  Kokkos::deep_copy(halo, 7.25);

  require_throws_serial<std::logic_error>(
      [&] { rows.exchange({{slab, 0, halo}, {slab, 0, halo}}); },
      "DevicePhysicalRows must refuse count > capacity");

  rows.exchange({{slab, 0, halo}});
  Kokkos::fence();
  auto h_halo = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, halo);
  for (std::size_t i = 0; i < 2 * nx; ++i) {
    require(h_halo(i) == 0.0,
            "DevicePhysicalRows size()==1 must zero both halo rows 0 and 1");
  }
}

void test_field_real_transform_teardown_serial() {
  using namespace alouette;
  const core::BoundaryGrid grid(16, 12, 1.0, 1.0, Runtime::mpi_comm());
  Field<double> rhs("frt_rhs", grid.nx(), grid.local_ny(), 1,
                    FieldResidency::Device);
  Field<double> out("frt_out", grid.nx(), grid.local_ny(), 1,
                    FieldResidency::Device);
  {
    auto lease = rhs.overwrite_host();
    for (std::size_t i = 0; i < rhs.size(); ++i) {
      lease.values()[i] = 1.0 + 0.05 * static_cast<double>(i);
    }
    lease.commit();
  }
  {
    detail::FieldRealTransform xform(grid, fft::RealBasis::CosineII,
                                     fft::RealBasis::CosineII,
                                     ExecutionKind::Device);
    xform.apply_inverse_unchecked(rhs, out, 1.0, 0.25);
  }
  auto read = out.read_host();
  for (double v : read.values()) {
    require(std::isfinite(v),
            "FieldRealTransform apply_inverse_unchecked produced non-finite");
  }
}

void test_run_manifest_device_fields() {
  using namespace alouette;
  const SpectralGrid grid(8, 8, 1, 4.0, 4.0, 1.0);
  const auto model = generated::make_model("spinodal_ch");
  StabilizedSemiImplicit solver(grid, *model, 0.01, Runtime::mpi_comm(),
                                FftKind::R2C, ExecutionKind::Device);
  const auto manifest = nlohmann::json::parse(build_run_manifest(solver));
  const auto& ranks = manifest.at("runtime").at("ranks");
  require(ranks.is_array() && !ranks.empty(),
          "RunManifest missing runtime.ranks array");
  const auto& r0 = ranks.at(0);
  require(r0.contains("device_ordinal") && r0.contains("device_local_rank") &&
              r0.contains("device_uuid"),
          "RunManifest missing device_ordinal/device_local_rank/device_uuid");
  require(r0.at("device_ordinal").is_number_integer() &&
              r0.at("device_local_rank").is_number_integer() &&
              r0.at("device_uuid").is_string(),
          "RunManifest device_* fields have unexpected types");
#if defined(ALOUETTE_GPU_BACKEND_CUDA)
  require(r0.contains("cuda_device_ordinal") &&
              r0.contains("cuda_local_rank") && r0.contains("cuda_uuid"),
          "RunManifest missing cuda_* compatibility fields on CUDA");
  require(r0.at("cuda_device_ordinal") == r0.at("device_ordinal") &&
              r0.at("cuda_local_rank") == r0.at("device_local_rank") &&
              r0.at("cuda_uuid") == r0.at("device_uuid"),
          "RunManifest cuda_* fields disagree with device_* fields");
#endif
}

void run_gpu_serial() {
  test_field_fft_polymorphic_delete();
  test_device_step_copy_and_abm_undealiased();
  test_device_physical_rows_serial();
  test_field_real_transform_teardown_serial();
  test_run_manifest_device_fields();
  std::cout << "PASS track_b.gpu_serial\n";
}

template <class Fn>
auto try_aware_collective(Fn&& make_aware, MPI_Comm comm, const char* label)
    -> decltype(make_aware()) {
  decltype(make_aware()) object;
  bool local_threw = false;
  std::string message;
  try {
    object = make_aware();
  } catch (const std::invalid_argument& e) {
    local_threw = true;
    message = e.what();
  }
  int threw_min = 0;
  int threw_max = 0;
  int local_flag = local_threw ? 1 : 0;
  MPI_Allreduce(&local_flag, &threw_min, 1, MPI_INT, MPI_MIN, comm);
  MPI_Allreduce(&local_flag, &threw_max, 1, MPI_INT, MPI_MAX, comm);
  require_mpi(threw_min == threw_max,
              std::string("ranks disagreed on ") + label + "(Aware) support",
              comm);
  if (local_threw) {
    require_mpi(message.find("GPU-aware MPI") != std::string::npos,
                std::string("unexpected ") + label + "(Aware) refusal message",
                comm);
  }
  return object;
}

void test_device_physical_rows_mpi(MPI_Comm comm, void* opaque_comm) {
  using namespace alouette;
  const core::BoundaryGrid grid(8, 6, 1.0, 1.0, opaque_comm);
  const int nx = grid.nx();
  const int ny = grid.local_ny();
  const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
  detail::RealView<detail::DeviceExec> slab0("mpi_slab0", n);
  detail::RealView<detail::DeviceExec> slab1("mpi_slab1", n);
  {
    auto h0 = Kokkos::create_mirror_view(slab0);
    auto h1 = Kokkos::create_mirror_view(slab1);
    for (int j = 0; j < ny; ++j) {
      const int gj = grid.local_y0() + j;
      for (int i = 0; i < nx; ++i) {
        const std::size_t idx = static_cast<std::size_t>(j) * nx + i;
        h0(idx) = 1.0 + 0.01 * i + 0.1 * gj;
        h1(idx) = -2.0 + 0.03 * i - 0.2 * gj;
      }
    }
    Kokkos::deep_copy(slab0, h0);
    Kokkos::deep_copy(slab1, h1);
  }

  detail::RealView<detail::DeviceExec> halo0_s("halo0_s", 2 * nx);
  detail::RealView<detail::DeviceExec> halo1_s("halo1_s", 2 * nx);
  detail::RealView<detail::DeviceExec> halo_single_s("halo_single_s", 2 * nx);
  detail::DevicePhysicalRows staged(grid, 2, DeviceTransport::Staged);
  staged.exchange({{slab0, 0, halo0_s}, {slab1, 0, halo1_s}});
  staged.exchange({{slab0, 0, halo_single_s}});

  auto aware = try_aware_collective(
      [&] {
        return std::make_unique<detail::DevicePhysicalRows>(
            grid, 2, DeviceTransport::Aware);
      },
      comm, "DevicePhysicalRows");
  if (!aware) return;

  detail::RealView<detail::DeviceExec> halo0_a("halo0_a", 2 * nx);
  detail::RealView<detail::DeviceExec> halo1_a("halo1_a", 2 * nx);
  detail::RealView<detail::DeviceExec> halo_single_a("halo_single_a", 2 * nx);
  Kokkos::deep_copy(halo0_a, 99.0);
  Kokkos::deep_copy(halo1_a, 99.0);
  Kokkos::deep_copy(halo_single_a, 99.0);
  aware->exchange({{slab0, 0, halo0_a}, {slab1, 0, halo1_a}});
  aware->exchange({{slab0, 0, halo_single_a}});
  Kokkos::fence();

  const auto check_equal = [&](const detail::RealView<detail::DeviceExec>& a,
                               const detail::RealView<detail::DeviceExec>& s,
                               const char* label) {
    auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, a);
    auto hs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, s);
    bool same = true;
    for (int i = 0; i < 2 * nx; ++i) {
      if (ha(i) != hs(i)) {
        same = false;
        break;
      }
    }
    require_mpi(same, label, comm);
  };
  check_equal(halo0_a, halo0_s,
              "DevicePhysicalRows Aware vs Staged mismatch on component 0");
  check_equal(halo1_a, halo1_s,
              "DevicePhysicalRows Aware vs Staged mismatch on component 1");
  check_equal(halo_single_a, halo_single_s,
              "DevicePhysicalRows Aware vs Staged mismatch on single component");
}

void test_field_real_transform_mpi(MPI_Comm comm, void* opaque_comm) {
  using namespace alouette;
  const core::BoundaryGrid grid(12, 8, 1.0, 1.0, opaque_comm);
  Field<double> rhs("frt_mpi_rhs", grid.nx(), grid.local_ny(), 1,
                    FieldResidency::Device);
  Field<double> out_staged("frt_mpi_out_s", grid.nx(), grid.local_ny(), 1,
                           FieldResidency::Device);
  {
    auto lease = rhs.overwrite_host();
    for (int j = 0; j < grid.local_ny(); ++j) {
      const int gj = grid.local_y0() + j;
      for (int i = 0; i < grid.nx(); ++i) {
        const std::size_t idx =
            static_cast<std::size_t>(j) * grid.nx() + static_cast<std::size_t>(i);
        lease.values()[idx] =
            1.0 + 0.1 * std::cos(0.3 * i) * std::sin(0.5 * gj);
      }
    }
    lease.commit();
  }

  {
    detail::FieldRealTransform staged(grid, fft::RealBasis::CosineII,
                                      fft::RealBasis::SineII,
                                      ExecutionKind::Device,
                                      DeviceTransport::Staged);
    staged.apply_inverse_unchecked(rhs, out_staged, 1.5, 0.25);
  }

  auto aware = try_aware_collective(
      [&] {
        return std::make_unique<detail::FieldRealTransform>(
            grid, fft::RealBasis::CosineII, fft::RealBasis::SineII,
            ExecutionKind::Device, DeviceTransport::Aware);
      },
      comm, "FieldRealTransform");
  if (!aware) return;

  Field<double> out_aware("frt_mpi_out_a", grid.nx(), grid.local_ny(), 1,
                          FieldResidency::Device);
  aware->apply_inverse_unchecked(rhs, out_aware, 1.5, 0.25);
  aware.reset();

  auto rs = out_staged.read_host();
  auto ra = out_aware.read_host();
  bool exact = true;
  for (std::size_t i = 0; i < out_staged.size(); ++i) {
    if (!std::isfinite(ra.values()[i]) || ra.values()[i] != rs.values()[i]) {
      exact = false;
      break;
    }
  }
  require_mpi(exact, "FieldRealTransform Aware vs Staged mismatch on np=2",
              comm);
}

void test_boundary_pore_solver_mpi(MPI_Comm comm, void* opaque_comm) {
  using namespace alouette;
  using namespace alouette::time;
  const core::BoundaryGrid grid(8, 8, 1.0, 1.4, opaque_comm);
  auto mp = PoreMigration::nondim_parameters();
  mp.mobility = 0.2;
  mp.sigma = 0.001;
  mp.evap_enthalpy = 0.1;
  mp.curvature_ratio = 7.0;
  const PoreMigration model(mp);

  BoundaryPoreStepParams params;
  params.scheme = BoundaryPoreScheme::JointTest6;
  params.dt = 0.02;
  params.t_bottom = 1.01;
  params.t_top = 0.99;
  params.newton_rtol = 1e-11;
  params.newton_atol = 1e-14;
  params.atol = 1e-14;
  params.rtol = 1e-13;

  BoundaryPoreState state(grid);
  for (int j = 0; j < grid.local_ny(); ++j) {
    for (int i = 0; i < grid.nx(); ++i) {
      const double x = (i + 0.5) / grid.nx();
      const double y = (j + grid.local_y0() + 0.5) / grid.ny();
      state.phi.host(i, j) = 0.45 + 0.15 * std::cos(std::numbers::pi * x) *
                                         std::cos(2.0 * std::numbers::pi * y);
      state.temperature.host(i, j) =
          1.01 - 0.02 * y + 0.003 * std::cos(std::numbers::pi * x) *
                                std::sin(std::numbers::pi * y);
      state.temperature_history.host(i, j) =
          state.temperature.host(i, j) - 0.001 * std::sin(std::numbers::pi * y);
      state.psi.host(i, j) =
          model.psi_eq(state.temperature.host(i, j)) +
          0.02 * std::sin(std::numbers::pi * y);
    }
  }
  state.phi_history = state.phi;
  state.psi_history = state.psi;

  BoundaryPoreSolver staged(grid, model, params, ExecutionKind::Device,
                            DeviceTransport::Staged);
  staged.restore_state(state);

  auto aware = try_aware_collective(
      [&] {
        return std::make_unique<BoundaryPoreSolver>(
            grid, model, params, ExecutionKind::Device,
            DeviceTransport::Aware);
      },
      comm, "BoundaryPoreSolver");
  if (!aware) return;

  aware->restore_state(state);
  for (int s = 0; s < 2; ++s) {
    staged.step();
    aware->step();
  }
  require_mpi(staged.time() == aware->time(),
              "BoundaryPoreSolver Aware vs Staged time mismatch", comm);

  const auto check_field = [&](const Field<double>& a, const Field<double>& b,
                               const char* label) {
    auto ra = a.read_host();
    auto rb = b.read_host();
    bool ok = true;
    for (std::size_t i = 0; i < a.size(); ++i) {
      const double diff = std::abs(ra.values()[i] - rb.values()[i]);
      if (!std::isfinite(diff) || diff > 1e-13) {
        ok = false;
        break;
      }
    }
    require_mpi(ok, label, comm);
  };
  check_field(aware->phi(), staged.phi(),
              "BoundaryPoreSolver Aware vs Staged phi mismatch");
  check_field(aware->temperature(), staged.temperature(),
              "BoundaryPoreSolver Aware vs Staged T mismatch");
  check_field(aware->psi(), staged.psi(),
              "BoundaryPoreSolver Aware vs Staged psi mismatch");
}

void run_gpu_mpi(int rank, int np) {
  MPI_Comm comm = MPI_COMM_WORLD;
  require(np == 2, "track_b.gpu_mpi_np2 requires np == 2");
  void* opaque_comm = alouette::Runtime::mpi_comm();

  test_device_physical_rows_mpi(comm, opaque_comm);
  test_field_real_transform_mpi(comm, opaque_comm);
  test_boundary_pore_solver_mpi(comm, opaque_comm);

  if (rank == 0) {
    std::cout << "PASS track_b.gpu_mpi_np2\n";
  }
}
#endif

}  // namespace

/**
 * \brief Entry point for Track B regression tests.
 * \param argc Argument count; `argv[1]` selects `serial`, `gpu_serial`, or `gpu_mpi`.
 * \param argv Argument vector.
 * \return Zero on success, non-zero on failure.
 */
int main(int argc, char** argv) {
  const std::string_view mode = (argc > 1) ? argv[1] : "serial";
  const bool is_gpu_mode = (mode == "gpu_serial" || mode == "gpu_mpi");
  if (is_gpu_mode) {
    MPI_Init(&argc, &argv);
  }
  int rank = 0;
  int status = 0;
  try {
#ifdef ALOUETTE_HAVE_GPU
    if (is_gpu_mode) {
      alouette::Runtime::configure_device(alouette::Runtime::mpi_comm(), true);
    }
#endif
    alouette::Runtime::init(argc, argv);
    int np = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &np);

    if (mode == "serial") {
      run_serial();
    } else if (mode == "gpu_serial") {
#ifdef ALOUETTE_HAVE_GPU
      run_gpu_serial();
#else
      throw std::runtime_error("gpu_serial requires ALOUETTE_WITH_GPU=ON");
#endif
    } else if (mode == "gpu_mpi") {
#ifdef ALOUETTE_HAVE_GPU
      run_gpu_mpi(rank, np);
#else
      throw std::runtime_error("gpu_mpi requires ALOUETTE_WITH_GPU=ON");
#endif
    } else {
      throw std::invalid_argument("unknown mode: " + std::string(mode));
    }
  } catch (const std::exception& e) {
    std::cerr << "FAIL [rank " << rank << "]: " << e.what() << '\n';
    status = 1;
  }
  alouette::Runtime::finalize();
  if (is_gpu_mode) {
    MPI_Finalize();
  }
  return status;
}
