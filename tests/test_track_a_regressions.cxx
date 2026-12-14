// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_track_a_regressions.cxx
 * \brief Regression tests for Track A hardening, rank-agreement, and GPU parity fixes.
 * \author Tommaso Barani
 */
#include "alouette/core/Anderson.h"
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/ConjugateGradient.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/NewtonKrylov.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/fft/RealTransform.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/homogenization/thermal/ThermalCell.h"
#include "alouette/io/Checkpoint.h"
#include "alouette/io/pvd.h"
#include "alouette/models/FissionGas.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/thermal/BoundaryConduction.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/BoundaryPoreInitialization.h"
#include "alouette/time/BoundaryPoreSolver.h"
#include "free_energy_registry.h"
#include "../src/fft/FieldRealTransform.h"

#ifdef ALOUETTE_HAVE_GPU
#include "../src/core/ExecSpace.h"
#include "../src/core/FieldAccess.h"
#include "../src/models/DeviceThermodynamics.h"
#include <Kokkos_Core.hpp>
#endif

#include <hdf5.h>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numbers>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void require(bool ok, const std::string& msg) {
  if (!ok) {
    throw std::runtime_error("test_track_a_regressions: " + msg);
  }
}

void require_mpi(bool ok, const std::string& msg, MPI_Comm comm) {
  int local = ok ? 0 : 1;
  int failed = 0;
  MPI_Allreduce(&local, &failed, 1, MPI_INT, MPI_MAX, comm);
  if (failed != 0) {
    throw std::runtime_error("test_track_a_regressions (MPI): " + msg);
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

template <class Ex, class Fn>
void require_throws_mpi(Fn&& fn, const std::string& msg, MPI_Comm comm) {
  bool caught = false;
  try {
    fn();
  } catch (const Ex&) {
    caught = true;
  }
  require_mpi(caught, msg, comm);
}

void seed_abm_field(alouette::StabilizedSemiImplicit& solver, double offset,
                    double amp) {
  const auto [nx, ny, nz] = solver.local_shape();
  const auto& grid = solver.grid();
  alouette::Field<double> host("ic", nx, ny, nz);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = 2.0 * std::numbers::pi * (grid.ox0 + i) / grid.Nx;
        const double y = 2.0 * std::numbers::pi * (grid.oy0 + j) / grid.Ny;
        host.host(i, j, k) = offset + amp * std::cos(x) * std::sin(y);
      }
    }
  }
  solver.field(0).copy_from(host);
}

void test_anderson_aliased_iterate() {
  using namespace alouette;
  core::Anderson anderson(4, 4, 1, 2, 2, Runtime::mpi_comm(),
                          FieldResidency::Host);
  Field<double> x0("x0", 4, 4, 1);
  Field<double> g0("g0", 4, 4, 1);
  Field<double> g1("g1", 4, 4, 1);
  Field<double> r0("r0", 4, 4, 1);
  Field<double> r1("r1", 4, 4, 1);
  std::fill_n(x0.host_data(), x0.size(), 1.0);
  std::fill_n(g0.host_data(), g0.size(), 1.1);
  std::fill_n(g1.host_data(), g1.size(), 1.2);
  std::fill_n(r0.host_data(), r0.size(), 0.1);
  std::fill_n(r1.host_data(), r1.size(), 0.2);

  std::vector<Field<double>*> iterate{&x0, &x0};
  std::vector<Field<double>*> g{&g0, &g1};
  std::vector<Field<double>*> r{&r0, &r1};
  bool caught_distinct = false;
  try {
    (void)anderson.step(iterate, g, r);
  } catch (const std::invalid_argument& e) {
    caught_distinct =
        std::string(e.what()).find("distinct") != std::string::npos;
  }
  require(caught_distinct,
          "Anderson::step must throw std::invalid_argument for aliased iterate");
}

void test_cg_nan_rnorm_refusal() {
  using namespace alouette::core;
  const std::vector<double> rhs{1.0, 2.0, 3.0, 4.0};
  std::vector<double> x{0.0, 0.0, 0.0, 0.0};
  PcgParams params;
  params.check_initial_residual = false;
  params.zero_initial_guess = false;
  params.max_iter = 10;

  // Case 1: NaN injected into residual via apply(x, ap).
  require_throws_serial<std::runtime_error>(
      [&] {
        (void)preconditioned_cg(
            [](std::span<const double>, std::span<double> out) {
              std::fill(out.begin(), out.end(), 0.0);
              out[0] = std::numeric_limits<double>::quiet_NaN();
            },
            [](std::span<const double>, std::span<double> out) {
              std::fill(out.begin(), out.end(), 1.0);
            },
            rhs, x, alouette::Runtime::mpi_comm(), params);
      },
      "preconditioned_cg must refuse NaN residual with check_initial_residual=false");

  // Case 2: Finite rz0 = 0 while r_norm overflows to +inf.
  require_throws_serial<std::runtime_error>(
      [&] {
        (void)preconditioned_cg(
            [](std::span<const double>, std::span<double> out) {
              std::fill(out.begin(), out.end(), 0.0);
              out[0] = -1e200;
            },
            [](std::span<const double>, std::span<double> out) {
              std::fill(out.begin(), out.end(), 0.0);
            },
            rhs, x, alouette::Runtime::mpi_comm(), params);
      },
      "preconditioned_cg must refuse non-finite r_norm even when rz0 is finite");
}

void test_newton_krylov_atol_zero_refusal() {
  using namespace alouette::core;
  using Vec = std::vector<double>;
  Vec inc{0.0};
  Vec res{0.0}, rhs{0.0}, corr{0.0}, trial{0.0}, trial_res{0.0};
  NewtonKrylovWorkspace<Vec> ws{&res, &rhs, &corr, &trial, &trial_res};
  NewtonKrylovParams params;
  params.atol = 0.0;

  auto noop_vec2 = [](const Vec&, Vec&) {};
  auto noop_vec1 = [](const Vec&) {};
  auto norms = [](const Vec&) -> std::pair<double, double> { return {0.0, 0.0}; };
  auto solve_lin = [](const decltype(noop_vec2)&, const decltype(noop_vec2)&,
                      const Vec&, Vec&) -> int { return 0; };
  auto axpy = [](Vec&, double, const Vec&) {};
  NewtonKrylovCallbacks<decltype(noop_vec2), decltype(noop_vec1),
                        decltype(noop_vec2), decltype(noop_vec2),
                        decltype(norms), decltype(solve_lin), decltype(axpy),
                        decltype(noop_vec2)>
      cb{noop_vec2, noop_vec1, noop_vec2, noop_vec2,
         norms,     solve_lin, axpy,      noop_vec2};

  require_throws_serial<std::invalid_argument>(
      [&] { (void)newton_krylov_solve(params, inc, ws, cb); },
      "newton_krylov_solve must refuse atol == 0.0");
}

void test_pvd_precision_roundtrip() {
  const std::string pvd_path = "/tmp/track_a_pvd_test.pvd";
  std::remove(pvd_path.c_str());
  {
    alouette::PvdWriter writer(pvd_path);
    writer.append(0.6, "frame_0.vti");
    writer.append(1.000000123456789, "frame_1.vti");
    writer.close();
  }
  std::ifstream in(pvd_path);
  require(in.is_open(), "failed to reopen PVD test file");
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string content = ss.str();
  std::remove(pvd_path.c_str());

  require(content.find("timestep=\"0.6\"") != std::string::npos,
          "PVD missing verbatim timestep=\"0.6\"");
  require(content.find("timestep=\"1.000000123456789\"") != std::string::npos,
          "PVD missing verbatim timestep=\"1.000000123456789\"");
}

void test_abm_checkpoint_transactionality() {
  using namespace alouette;
  const std::string ckpt_path = "/tmp/track_a_abm_tx.h5";
  std::remove(ckpt_path.c_str());

  const auto model = generated::make_model("spinodal_ch");
  require(static_cast<bool>(model), "spinodal_ch model unavailable");
  const SpectralGrid grid(16, 12, 1, 8.0, 6.0, 1.0);
  constexpr double kDt = 0.015;

  {
    AdamsBashforthMoulton solver1(grid, *model, kDt, Runtime::mpi_comm(),
                                  FftKind::R2C);
    seed_abm_field(solver1, 0.25, 0.08);
    for (int s = 0; s < 3; ++s) {
      solver1.step();
    }
    solver1.save_checkpoint(ckpt_path);
  }

  AdamsBashforthMoulton solver2(grid, *model, kDt, Runtime::mpi_comm(),
                                FftKind::R2C);
  seed_abm_field(solver2, -0.22, 0.06);
  solver2.step();
  const double expected_time = solver2.time();
  const std::size_t n_cells = solver2.field(0).size();
  std::vector<double> before(n_cells);
  std::memcpy(before.data(), solver2.field(0).host_data(),
              n_cells * sizeof(double));

  {
    const hid_t f = H5Fopen(ckpt_path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    require(f >= 0, "cannot open ABM checkpoint for corruption");
    const hid_t d = H5Dopen2(f, "abm_hist_s0_f0", H5P_DEFAULT);
    require(d >= 0, "missing abm_hist_s0_f0 dataset");
    const hid_t fspace = H5Dget_space(d);
    require(fspace >= 0, "cannot get dataspace for abm_hist_s0_f0");
    const hsize_t start[3] = {0, 0, 0};
    const hsize_t count[3] = {1, 1, 1};
    require(H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, nullptr, count,
                                nullptr) >= 0,
            "select hyperslab failed");
    const hsize_t mdims[1] = {1};
    const hid_t mspace = H5Screate_simple(1, mdims, nullptr);
    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    require(H5Dwrite(d, H5T_NATIVE_DOUBLE, mspace, fspace, H5P_DEFAULT,
                     &nan_val) >= 0,
            "write NaN into abm_hist_s0_f0 failed");
    H5Sclose(mspace);
    H5Sclose(fspace);
    H5Dclose(d);
    H5Fclose(f);
  }

  require_throws_serial<std::runtime_error>(
      [&] { (void)solver2.load_checkpoint(ckpt_path); },
      "load_checkpoint must throw on corrupted ABM history");
  std::remove(ckpt_path.c_str());

  require(solver2.time() == expected_time,
          "failed load_checkpoint mutated solver2.time()");
  require(std::memcmp(before.data(), solver2.field(0).host_data(),
                      n_cells * sizeof(double)) == 0,
          "failed load_checkpoint mutated solver2.field(0)");

  solver2.step();
  require(std::abs(solver2.time() - (expected_time + kDt)) < 1e-15,
          "solver2.step() failed after refused load_checkpoint");
  const double* post = solver2.field(0).host_data();
  for (std::size_t i = 0; i < n_cells; ++i) {
    require(std::isfinite(post[i]),
            "solver2.step() produced non-finite value after refused load");
  }
}

void run_serial() {
  test_anderson_aliased_iterate();
  test_cg_nan_rnorm_refusal();
  test_newton_krylov_atol_zero_refusal();
  test_pvd_precision_roundtrip();
  test_abm_checkpoint_transactionality();
  std::cout << "PASS track_a.serial\n";
}

void run_mpi(int rank, int np) {
  using namespace alouette;
  MPI_Comm comm = MPI_COMM_WORLD;
  require(np == 2, "track_a.mpi_np2 requires np == 2");
  void* opaque_comm = Runtime::mpi_comm();

  // 1. BoundaryConduction rank-disagreement refusal on faces.
  {
    const core::BoundaryGrid grid(8, 8, 1.0, 1.0, opaque_comm);
    thermal::BoundaryData faces;
    faces.y_faces = thermal::FaceKind::Dirichlet;
    faces.bottom = 300.0;
    faces.top = (rank == 0) ? 300.0 : 400.0;
    require_throws_mpi<std::invalid_argument>(
        [&] { thermal::BoundaryConduction bc(grid, faces); },
        "BoundaryConduction must refuse rank-disagreeing faces", comm);
  }

  // 2. BoundaryConduction::solve rank-disagreement refusal on rtol.
  {
    const core::BoundaryGrid grid(8, 8, 1.0, 1.0, opaque_comm);
    thermal::BoundaryData faces;
    faces.y_faces = thermal::FaceKind::Dirichlet;
    faces.bottom = 300.0;
    faces.top = 350.0;
    thermal::BoundaryConduction bc(grid, faces);
    Field<double> k("k", grid.nx(), grid.local_ny());
    Field<double> s("s", grid.nx(), grid.local_ny());
    std::fill_n(k.host_data(), k.size(), 1.0);
    std::fill_n(s.host_data(), s.size(), 0.0);
    bc.set_conductivity(k);
    bc.set_source(s);
    require_throws_mpi<std::invalid_argument>(
        [&] { (void)bc.solve(100, (rank == 0) ? 1e-8 : 1e-6, 1e-12); },
        "BoundaryConduction::solve must refuse rank-disagreeing rtol", comm);
  }

  // 3. BoundaryPoreInitialization rank-disagreement refusal on prepare_heat.
  {
    const core::BoundaryGrid grid(8, 8, 1.0, 1.0, opaque_comm);
    auto mp = PoreMigration::nondim_parameters();
    mp.evap_enthalpy = 0.1;
    PoreMigration model(mp);
    time::BoundaryPoreStepParams sp;
    sp.scheme = time::BoundaryPoreScheme::JointTest6;
    sp.t_bottom = 1.05;
    sp.t_top = 0.95;
    sp.dt = 1e-3;
    time::BoundaryPoreSolver solver(grid, model, sp);
    time::BoundaryPoreInitialConditions ic;
    ic.center_x = 0.5;
    ic.center_y = 0.5;
    ic.radius = 0.2;
    ic.temperature = 1.0;
    ic.gradient = 0.1;
    ic.prepare_heat = (rank == 0);
    require_throws_mpi<std::invalid_argument>(
        [&] { (void)time::initialize_boundary_pore(solver, ic); },
        "initialize_boundary_pore must refuse rank-disagreeing prepare_heat",
        comm);
  }

  // 4. ThermalCell scalar ctor rank-disagreement refusal on lambda_ref.
  {
    const SpectralGrid grid(8, 8, 8.0, 8.0);
    auto backend = make_heffte_backend(FftKind::R2C, 8, 8, 1, opaque_comm);
    const auto low = backend->inbox_low();
    const auto high = backend->inbox_high();
    const int sx = high[0] - low[0] + 1;
    const int sy = high[1] - low[1] + 1;
    Field<double> lambda("lambda", sx, sy, 1);
    std::fill_n(lambda.host_data(), lambda.size(), 1.0);
    require_throws_mpi<std::invalid_argument>(
        [&] {
          homogenization::thermal::ThermalCell cell(
              grid, opaque_comm, lambda,
              homogenization::thermal::GreenOperatorKind::WillotFD,
              homogenization::thermal::FaceRule::HarmonicMean,
              (rank == 0) ? 1.0 : 2.0);
        },
        "ThermalCell must refuse rank-disagreeing lambda_ref", comm);
  }

  // 5. FieldRealTransform rank-disagreement refusal on basis.
  {
    const core::BoundaryGrid grid(8, 8, 1.0, 1.0, opaque_comm);
    const auto bx = (rank == 0) ? fft::RealBasis::CosineII
                                : fft::RealBasis::SineII;
    require_throws_mpi<std::invalid_argument>(
        [&] {
          detail::FieldRealTransform transform(grid, bx,
                                               fft::RealBasis::CosineII);
        },
        "FieldRealTransform must refuse rank-disagreeing basis", comm);
  }

  if (rank == 0) {
    std::cout << "PASS track_a.mpi_np2\n";
  }
}

#ifdef ALOUETTE_HAVE_GPU
void test_field_access_view_device() {
  using namespace alouette;
  Field<double> dev("fa_dev", 4, 4, 1, FieldResidency::Cuda);
  {
    auto lease = dev.overwrite_host();
    for (std::size_t i = 0; i < dev.size(); ++i) {
      lease.values()[i] = static_cast<double>(i) + 1.5;
    }
    require_throws_serial<std::logic_error>(
        [&] {
          (void)detail::FieldAccess::view<detail::DeviceExec>(dev, true);
        },
        "FieldAccess::view<DeviceExec> must throw while host-leased");
    lease.commit();
  }
  const auto view = detail::FieldAccess::view<detail::DeviceExec>(dev, true);
  require(view.size() == dev.size(), "FieldAccess::view<DeviceExec> size mismatch");
  auto host_copy =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, view);
  for (std::size_t i = 0; i < dev.size(); ++i) {
    require(host_copy(i) == static_cast<double>(i) + 1.5,
            "FieldAccess::view<DeviceExec> uploaded data mismatch");
  }

  Field<double> host_only("fa_host", 4, 4, 1, FieldResidency::Host);
  require_throws_serial<std::logic_error>(
      [&] {
        (void)detail::FieldAccess::view<detail::DeviceExec>(host_only, true);
      },
      "FieldAccess::view<DeviceExec> must refuse Host residency");
}

void test_phase_field_map_nyquist_parity() {
  using namespace alouette;
  using namespace alouette::homogenization::composite;
  constexpr int kNx = 16;
  constexpr int kNy = 12;
  const SpectralGrid grid(kNx, kNy, 8.0, 12.0);
  void* comm = Runtime::mpi_comm();

  Field<double> host_phi("host_phi", kNx, kNy, 1);
  Field<double> dev_phi("dev_phi", kNx, kNy, 1, FieldResidency::Cuda);
  constexpr double kTwoPi = 2.0 * std::numbers::pi;
  for (int j = 0; j < kNy; ++j) {
    const double nyquist = ((j % 2) != 0) ? 1.0 : -1.0;
    for (int i = 0; i < kNx; ++i) {
      const double phase =
          kTwoPi * (static_cast<double>(i) / kNx +
                    static_cast<double>(j) / kNy) +
          0.17;
      host_phi.host(i, j) = 0.5 + 0.15 * std::sin(phase) + 0.08 * nyquist;
    }
  }
  dev_phi.copy_from(host_phi);

  PhaseFieldMap host_map(grid, comm, 0.3, 0.7, FftKind::R2C, ExecutionKind::Host);
  PhaseFieldMap dev_map(grid, comm, 0.3, 0.7, FftKind::R2C,
                        ExecutionKind::Device);
  const InterfaceGeometry hgeom = host_map.compute(host_phi);
  const InterfaceGeometry dgeom = dev_map.compute(dev_phi);

  require(dgeom.band_voxels == hgeom.band_voxels,
          "PhaseFieldMap device band_voxels mismatch");
  require(dgeom.fallback_voxels == hgeom.fallback_voxels,
          "PhaseFieldMap device fallback_voxels mismatch");

  const auto check_field = [](const Field<double>& h, const Field<double>& d,
                              const char* label) {
    auto d_host = d.read_host();
    double max_abs_diff = 0.0;
    for (std::size_t idx = 0; idx < h.size(); ++idx) {
      max_abs_diff =
          std::max(max_abs_diff, std::abs(h.host_data()[idx] - d_host.values()[idx]));
    }
    require(max_abs_diff < 1e-13,
            std::string("PhaseFieldMap Host vs Device parity failed on ") +
                label + ": max_abs_diff=" + std::to_string(max_abs_diff));
  };
  check_field(hgeom.f2, dgeom.f2, "f2");
  check_field(hgeom.nx, dgeom.nx, "nx");
  check_field(hgeom.ny, dgeom.ny, "ny");
  check_field(hgeom.nz, dgeom.nz, "nz");
}

void test_device_mark_written_before_throw() {
  using namespace alouette;
  constexpr int kNx = 4;
  constexpr int kNy = 4;
  constexpr FieldResidency kDev = FieldResidency::Cuda;

  // FissionGas device bulk path (clean + failure after mark_written).
  {
    FissionGas fg(FissionGas::kim_parameters(1));
    const auto hooks = detail::device_fission_gas(fg).value();
    Field<double> eta0("eta0", kNx, kNy, 1, kDev);
    Field<double> eta1("eta1", kNx, kNy, 1, kDev);
    Field<double> cg("cg", kNx, kNy, 1, kDev);
    Field<double> cv("cv", kNx, kNy, 1, kDev);
    Field<double> out("fg_out", kNx, kNy, 1, kDev);
    auto fill_dev = [](Field<double>& f, double v) {
      auto l = f.overwrite_host();
      std::fill(l.values().begin(), l.values().end(), v);
      l.commit();
    };
    fill_dev(eta0, 0.2);
    fill_dev(eta1, 0.8);
    fill_dev(cg, 0.1);
    fill_dev(cv, 0.1);
    const ConstFields state{eta0, eta1, cg, cv};
    hooks.bulk(hooks.parameters.get(), state, out);
    {
      auto r = out.read_host();
      for (double v : r.values()) {
        require(std::isfinite(v), "FissionGas device bulk produced non-finite");
      }
    }
    // Poison c_g with NaN and seed host staging on out; mark_written must invalidate staging before throw.
    fill_dev(out, 12345.0);
    {
      auto l = cg.edit_host();
      l.values()[0] = std::numeric_limits<double>::quiet_NaN();
      l.commit();
    }
    require_throws_serial<std::runtime_error>(
        [&] { hooks.bulk(hooks.parameters.get(), state, out); },
        "FissionGas device bulk must throw on NaN");
    auto r = out.read_host();
    require(r.values().size() == out.size(),
            "FissionGas out unreadable after mark_written + throw");
  }

  // PoreMigration device bulk path (clean + failure after mark_written).
  {
    PoreMigration pm(PoreMigration::nondim_parameters());
    const auto hooks = detail::device_pore_migration(pm).value();
    Field<double> phi("phi", kNx, kNy, 1, kDev);
    Field<double> T("T", kNx, kNy, 1, kDev);
    Field<double> rho("rho", kNx, kNy, 1, kDev);
    Field<double> out("pm_out", kNx, kNy, 1, kDev);
    auto fill_dev = [](Field<double>& f, double v) {
      auto l = f.overwrite_host();
      std::fill(l.values().begin(), l.values().end(), v);
      l.commit();
    };
    fill_dev(phi, 0.4);
    fill_dev(T, 1.0);
    fill_dev(rho, 1.0);
    const ConstFields state{phi, T, rho};
    hooks.bulk(hooks.parameters.get(), state, out);
    {
      auto r = out.read_host();
      for (double v : r.values()) {
        require(std::isfinite(v), "PoreMigration device bulk produced non-finite");
      }
    }
    fill_dev(out, 12345.0);
    {
      auto l = phi.edit_host();
      l.values()[0] = std::numeric_limits<double>::quiet_NaN();
      l.commit();
    }
    require_throws_serial<std::runtime_error>(
        [&] { hooks.bulk(hooks.parameters.get(), state, out); },
        "PoreMigration device bulk must throw on NaN");
    auto r = out.read_host();
    require(r.values().size() == out.size(),
            "PoreMigration out unreadable after mark_written + throw");
  }
}

void run_gpu_serial() {
  test_field_access_view_device();
  test_phase_field_map_nyquist_parity();
  test_device_mark_written_before_throw();
  std::cout << "PASS track_a.gpu_serial\n";
}

void run_gpu_mpi(int rank, int np) {
  using namespace alouette;
  using namespace alouette::homogenization::thermal;
  MPI_Comm comm = MPI_COMM_WORLD;
  require(np == 2, "track_a.gpu_mpi_np2 requires np == 2");
  void* opaque_comm = Runtime::mpi_comm();

  constexpr int kNx = 12;
  constexpr int kNy = 10;
  const SpectralGrid grid(kNx, kNy, 6.0, 5.0);
  auto backend = make_heffte_backend(FftKind::R2C, kNx, kNy, 1, opaque_comm);
  const auto low = backend->inbox_low();
  const auto high = backend->inbox_high();
  const int sx = high[0] - low[0] + 1;
  const int sy = high[1] - low[1] + 1;

  Field<double> host_lambda("host_lambda", sx, sy, 1, FieldResidency::Host);
  constexpr double kTwoPi = 2.0 * std::numbers::pi;
  for (int j = 0; j < sy; ++j) {
    for (int i = 0; i < sx; ++i) {
      const double x = kTwoPi * (low[0] + i) / kNx;
      const double y = kTwoPi * (low[1] + j) / kNy;
      host_lambda.host(i, j) = 2.0 + 0.75 * std::sin(x) * std::cos(y);
    }
  }

  Field<double> rank_lambda(
      "rank_lambda", sx, sy, 1,
      (rank == 0) ? FieldResidency::Host : FieldResidency::Cuda);
  rank_lambda.copy_from(host_lambda);

  ThermalCell mixed_device(grid, opaque_comm, rank_lambda,
                           GreenOperatorKind::WillotFD, FaceRule::HarmonicMean,
                           std::numeric_limits<double>::quiet_NaN(), true,
                           FftKind::R2C, ExecutionKind::Device);
  ThermalCell uniform_host(grid, opaque_comm, host_lambda,
                           GreenOperatorKind::WillotFD, FaceRule::HarmonicMean,
                           std::numeric_limits<double>::quiet_NaN(), true,
                           FftKind::R2C, ExecutionKind::Host);

  mixed_device.set_applied_gradient({1.0, 0.0, 0.0});
  uniform_host.set_applied_gradient({1.0, 0.0, 0.0});
  const bool ok_dev = mixed_device.solve(200, 1e-10);
  const bool ok_host = uniform_host.solve(200, 1e-10);
  require_mpi(ok_dev && ok_host,
              "mixed Host/Device ThermalCell failed to converge", comm);

  const double lambda0_diff =
      std::abs(mixed_device.lambda0() - uniform_host.lambda0());
  const double eff_diff =
      std::abs(mixed_device.effective(0, 0) - uniform_host.effective(0, 0));
  require_mpi(lambda0_diff < 1e-13 && eff_diff < 1e-9,
              "mixed Host/Device ThermalCell disagrees with uniform Host", comm);

  if (rank == 0) {
    std::cout << "PASS track_a.gpu_mpi_np2\n";
  }
}
#endif

}  // namespace

/**
 * \brief Entry point for Track A regression tests.
 * \param argc Argument count; `argv[1]` selects `serial`, `mpi`, `gpu_serial`, or `gpu_mpi`.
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
  int np = 1;
  int status = 0;
  try {
#ifdef ALOUETTE_HAVE_GPU
    if (is_gpu_mode) {
      alouette::Runtime::configure_device(alouette::Runtime::mpi_comm(), true);
    }
#endif
    alouette::Runtime::init(argc, argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &np);

    if (mode == "serial") {
      run_serial();
    } else if (mode == "mpi") {
      run_mpi(rank, np);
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
