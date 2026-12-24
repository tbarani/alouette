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
#include "alouette/thermal/BoundaryConduction.h"
#include "alouette/time/AdamsBashforthMoulton.h"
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

void requireMpi(bool ok, const std::string& msg, MPI_Comm comm) {
  int local = ok ? 0 : 1;
  int failed = 0;
  MPI_Allreduce(&local, &failed, 1, MPI_INT, MPI_MAX, comm);
  if (failed != 0) {
    throw std::runtime_error("test_track_a_regressions (MPI): " + msg);
  }
}

template <class Ex, class Fn>
void requireThrowsSerial(Fn&& fn, const std::string& msg) {
  bool caught = false;
  try {
    fn();
  } catch (const Ex&) {
    caught = true;
  }
  require(caught, msg);
}

template <class Ex, class Fn>
void requireThrowsMpi(Fn&& fn, const std::string& msg, MPI_Comm comm) {
  bool caught = false;
  try {
    fn();
  } catch (const Ex&) {
    caught = true;
  }
  requireMpi(caught, msg, comm);
}

void seedAbmField(alouette::StabilizedSemiImplicit& solver, double offset,
                    double amp) {
  const auto [nx, ny, nz] = solver.localShape();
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
  solver.field(0).copyFrom(host);
}

void testAndersonAliasedIterate() {
  using namespace alouette;
  core::Anderson anderson(4, 4, 1, 2, 2, Runtime::mpiComm(),
                          FieldResidency::Host);
  Field<double> x0("x0", 4, 4, 1);
  Field<double> g0("g0", 4, 4, 1);
  Field<double> g1("g1", 4, 4, 1);
  Field<double> r0("r0", 4, 4, 1);
  Field<double> r1("r1", 4, 4, 1);
  std::fill_n(x0.hostData(), x0.size(), 1.0);
  std::fill_n(g0.hostData(), g0.size(), 1.1);
  std::fill_n(g1.hostData(), g1.size(), 1.2);
  std::fill_n(r0.hostData(), r0.size(), 0.1);
  std::fill_n(r1.hostData(), r1.size(), 0.2);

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

void testCgNanRnormRefusal() {
  using namespace alouette::core;
  const std::vector<double> rhs{1.0, 2.0, 3.0, 4.0};
  std::vector<double> x{0.0, 0.0, 0.0, 0.0};
  PcgParams params;
  params.check_initial_residual = false;
  params.zero_initial_guess = false;
  params.max_iter = 10;

  // Case 1: NaN injected into residual via apply(x, ap).
  requireThrowsSerial<std::runtime_error>(
      [&] {
        (void)preconditionedCg(
            [](std::span<const double>, std::span<double> out) {
              std::fill(out.begin(), out.end(), 0.0);
              out[0] = std::numeric_limits<double>::quiet_NaN();
            },
            [](std::span<const double>, std::span<double> out) {
              std::fill(out.begin(), out.end(), 1.0);
            },
            rhs, x, alouette::Runtime::mpiComm(), params);
      },
      "preconditionedCg must refuse NaN residual with check_initial_residual=false");

  // Case 2: Finite rz0 = 0 while r_norm overflows to +inf.
  requireThrowsSerial<std::runtime_error>(
      [&] {
        (void)preconditionedCg(
            [](std::span<const double>, std::span<double> out) {
              std::fill(out.begin(), out.end(), 0.0);
              out[0] = -1e200;
            },
            [](std::span<const double>, std::span<double> out) {
              std::fill(out.begin(), out.end(), 0.0);
            },
            rhs, x, alouette::Runtime::mpiComm(), params);
      },
      "preconditionedCg must refuse non-finite r_norm even when rz0 is finite");
}

void testNewtonKrylovAtolZeroRefusal() {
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

  requireThrowsSerial<std::invalid_argument>(
      [&] { (void)newtonKrylovSolve(params, inc, ws, cb); },
      "newtonKrylovSolve must refuse atol == 0.0");
}

void testPvdPrecisionRoundtrip() {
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

void testAbmCheckpointTransactionality() {
  using namespace alouette;
  const std::string ckpt_path = "/tmp/track_a_abm_tx.h5";
  std::remove(ckpt_path.c_str());

  const auto model = generated::makeModel("spinodal_ch");
  require(static_cast<bool>(model), "spinodal_ch model unavailable");
  const SpectralGrid grid(16, 12, 1, 8.0, 6.0, 1.0);
  constexpr double kDt = 0.015;

  {
    AdamsBashforthMoulton solver1(grid, *model, kDt, Runtime::mpiComm(),
                                  FftKind::R2C);
    seedAbmField(solver1, 0.25, 0.08);
    for (int s = 0; s < 3; ++s) {
      solver1.step();
    }
    solver1.saveCheckpoint(ckpt_path);
  }

  AdamsBashforthMoulton solver2(grid, *model, kDt, Runtime::mpiComm(),
                                FftKind::R2C);
  seedAbmField(solver2, -0.22, 0.06);
  solver2.step();
  const double expected_time = solver2.time();
  const std::size_t n_cells = solver2.field(0).size();
  std::vector<double> before(n_cells);
  std::memcpy(before.data(), solver2.field(0).hostData(),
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

  requireThrowsSerial<std::runtime_error>(
      [&] { (void)solver2.loadCheckpoint(ckpt_path); },
      "loadCheckpoint must throw on corrupted ABM history");
  std::remove(ckpt_path.c_str());

  require(solver2.time() == expected_time,
          "failed loadCheckpoint mutated solver2.time()");
  require(std::memcmp(before.data(), solver2.field(0).hostData(),
                      n_cells * sizeof(double)) == 0,
          "failed loadCheckpoint mutated solver2.field(0)");

  solver2.step();
  require(std::abs(solver2.time() - (expected_time + kDt)) < 1e-15,
          "solver2.step() failed after refused loadCheckpoint");
  const double* post = solver2.field(0).hostData();
  for (std::size_t i = 0; i < n_cells; ++i) {
    require(std::isfinite(post[i]),
            "solver2.step() produced non-finite value after refused load");
  }
}

void runSerial() {
  testAndersonAliasedIterate();
  testCgNanRnormRefusal();
  testNewtonKrylovAtolZeroRefusal();
  testPvdPrecisionRoundtrip();
  testAbmCheckpointTransactionality();
  std::cout << "PASS track_a.serial\n";
}

void runMpi(int rank, int np) {
  using namespace alouette;
  MPI_Comm comm = MPI_COMM_WORLD;
  require(np == 2, "track_a.mpi_np2 requires np == 2");
  void* opaque_comm = Runtime::mpiComm();

  // 1. BoundaryConduction rank-disagreement refusal on faces.
  {
    const core::BoundaryGrid grid(8, 8, 1.0, 1.0, opaque_comm);
    thermal::BoundaryData faces;
    faces.y_faces = thermal::FaceKind::Dirichlet;
    faces.bottom = 300.0;
    faces.top = (rank == 0) ? 300.0 : 400.0;
    requireThrowsMpi<std::invalid_argument>(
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
    Field<double> k("k", grid.nx(), grid.localNy());
    Field<double> s("s", grid.nx(), grid.localNy());
    std::fill_n(k.hostData(), k.size(), 1.0);
    std::fill_n(s.hostData(), s.size(), 0.0);
    bc.setConductivity(k);
    bc.setSource(s);
    requireThrowsMpi<std::invalid_argument>(
        [&] { (void)bc.solve(100, (rank == 0) ? 1e-8 : 1e-6, 1e-12); },
        "BoundaryConduction::solve must refuse rank-disagreeing rtol", comm);
  }

  // 3. ThermalCell scalar ctor rank-disagreement refusal on lambda_ref.
  {
    const SpectralGrid grid(8, 8, 8.0, 8.0);
    auto backend = makeHeffteBackend(FftKind::R2C, 8, 8, 1, opaque_comm);
    const auto low = backend->inboxLow();
    const auto high = backend->inboxHigh();
    const int sx = high[0] - low[0] + 1;
    const int sy = high[1] - low[1] + 1;
    Field<double> lambda("lambda", sx, sy, 1);
    std::fill_n(lambda.hostData(), lambda.size(), 1.0);
    requireThrowsMpi<std::invalid_argument>(
        [&] {
          homogenization::thermal::ThermalCell cell(
              grid, opaque_comm, lambda,
              homogenization::thermal::GreenOperatorKind::WillotFD,
              homogenization::thermal::FaceRule::HarmonicMean,
              (rank == 0) ? 1.0 : 2.0);
        },
        "ThermalCell must refuse rank-disagreeing lambda_ref", comm);
  }

  // 4. FieldRealTransform rank-disagreement refusal on basis.
  {
    const core::BoundaryGrid grid(8, 8, 1.0, 1.0, opaque_comm);
    const auto bx = (rank == 0) ? fft::RealBasis::CosineII
                                : fft::RealBasis::SineII;
    requireThrowsMpi<std::invalid_argument>(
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
void testFieldAccessViewDevice() {
  using namespace alouette;
  Field<double> dev("fa_dev", 4, 4, 1, FieldResidency::Cuda);
  {
    auto lease = dev.overwriteHost();
    for (std::size_t i = 0; i < dev.size(); ++i) {
      lease.values()[i] = static_cast<double>(i) + 1.5;
    }
    requireThrowsSerial<std::logic_error>(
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
  requireThrowsSerial<std::logic_error>(
      [&] {
        (void)detail::FieldAccess::view<detail::DeviceExec>(host_only, true);
      },
      "FieldAccess::view<DeviceExec> must refuse Host residency");
}

void testPhaseFieldMapNyquistParity() {
  using namespace alouette;
  using namespace alouette::homogenization::composite;
  constexpr int kNx = 16;
  constexpr int kNy = 12;
  const SpectralGrid grid(kNx, kNy, 8.0, 12.0);
  void* comm = Runtime::mpiComm();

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
  dev_phi.copyFrom(host_phi);

  PhaseFieldMap host_map(grid, comm, 0.3, 0.7, FftKind::R2C, ExecutionKind::Host);
  PhaseFieldMap dev_map(grid, comm, 0.3, 0.7, FftKind::R2C,
                        ExecutionKind::Device);
  const InterfaceGeometry hgeom = host_map.compute(host_phi);
  const InterfaceGeometry dgeom = dev_map.compute(dev_phi);

  require(dgeom.band_voxels == hgeom.band_voxels,
          "PhaseFieldMap device bandVoxels mismatch");
  require(dgeom.fallback_voxels == hgeom.fallback_voxels,
          "PhaseFieldMap device fallbackVoxels mismatch");

  const auto check_field = [](const Field<double>& h, const Field<double>& d,
                              const char* label) {
    auto d_host = d.readHost();
    double max_abs_diff = 0.0;
    for (std::size_t idx = 0; idx < h.size(); ++idx) {
      max_abs_diff =
          std::max(max_abs_diff, std::abs(h.hostData()[idx] - d_host.values()[idx]));
    }
    require(max_abs_diff < 1e-13,
            std::string("PhaseFieldMap Host vs Device parity failed on ") +
                label + ": max_abs_diff=" + std::to_string(max_abs_diff));
  };
  checkField(hgeom.f2, dgeom.f2, "f2");
  checkField(hgeom.nx, dgeom.nx, "nx");
  checkField(hgeom.ny, dgeom.ny, "ny");
  checkField(hgeom.nz, dgeom.nz, "nz");
}

void testDeviceMarkWrittenBeforeThrow() {
  using namespace alouette;
  constexpr int kNx = 4;
  constexpr int kNy = 4;
  constexpr FieldResidency kDev = FieldResidency::Cuda;

  // FissionGas device bulk path (clean + failure after markWritten).
  {
    FissionGas fg(FissionGas::kimParameters(1));
    const auto hooks = detail::deviceFissionGas(fg).value();
    Field<double> eta0("eta0", kNx, kNy, 1, kDev);
    Field<double> eta1("eta1", kNx, kNy, 1, kDev);
    Field<double> cg("cg", kNx, kNy, 1, kDev);
    Field<double> cv("cv", kNx, kNy, 1, kDev);
    Field<double> out("fg_out", kNx, kNy, 1, kDev);
    auto fill_dev = [](Field<double>& f, double v) {
      auto l = f.overwriteHost();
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
      auto r = out.readHost();
      for (double v : r.values()) {
        require(std::isfinite(v), "FissionGas device bulk produced non-finite");
      }
    }
    // Poison c_g with NaN and seed host staging on out; markWritten must invalidate staging before throw.
    fill_dev(out, 12345.0);
    {
      auto l = cg.editHost();
      l.values()[0] = std::numeric_limits<double>::quiet_NaN();
      l.commit();
    }
    requireThrowsSerial<std::runtime_error>(
        [&] { hooks.bulk(hooks.parameters.get(), state, out); },
        "FissionGas device bulk must throw on NaN");
    auto r = out.readHost();
    require(r.values().size() == out.size(),
            "FissionGas out unreadable after markWritten + throw");
  }

}

void runGpuSerial() {
  testFieldAccessViewDevice();
  testPhaseFieldMapNyquistParity();
  testDeviceMarkWrittenBeforeThrow();
  std::cout << "PASS track_a.gpu_serial\n";
}

void runGpuMpi(int rank, int np) {
  using namespace alouette;
  using namespace alouette::homogenization::thermal;
  MPI_Comm comm = MPI_COMM_WORLD;
  require(np == 2, "track_a.gpu_mpi_np2 requires np == 2");
  void* opaque_comm = Runtime::mpiComm();

  constexpr int kNx = 12;
  constexpr int kNy = 10;
  const SpectralGrid grid(kNx, kNy, 6.0, 5.0);
  auto backend = makeHeffteBackend(FftKind::R2C, kNx, kNy, 1, opaque_comm);
  const auto low = backend->inboxLow();
  const auto high = backend->inboxHigh();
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
  rank_lambda.copyFrom(host_lambda);

  ThermalCell mixed_device(grid, opaque_comm, rank_lambda,
                           GreenOperatorKind::WillotFD, FaceRule::HarmonicMean,
                           std::numeric_limits<double>::quiet_NaN(), true,
                           FftKind::R2C, ExecutionKind::Device);
  ThermalCell uniform_host(grid, opaque_comm, host_lambda,
                           GreenOperatorKind::WillotFD, FaceRule::HarmonicMean,
                           std::numeric_limits<double>::quiet_NaN(), true,
                           FftKind::R2C, ExecutionKind::Host);

  mixed_device.setAppliedGradient({1.0, 0.0, 0.0});
  uniform_host.setAppliedGradient({1.0, 0.0, 0.0});
  const bool ok_dev = mixed_device.solve(200, 1e-10);
  const bool ok_host = uniform_host.solve(200, 1e-10);
  requireMpi(ok_dev && ok_host,
              "mixed Host/Device ThermalCell failed to converge", comm);

  const double lambda0_diff =
      std::abs(mixed_device.lambda0() - uniform_host.lambda0());
  const double eff_diff =
      std::abs(mixed_device.effective(0, 0) - uniform_host.effective(0, 0));
  requireMpi(lambda0_diff < 1e-13 && eff_diff < 1e-9,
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
      alouette::Runtime::configureDevice(alouette::Runtime::mpiComm(), true);
    }
#endif
    alouette::Runtime::init(argc, argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &np);

    if (mode == "serial") {
      runSerial();
    } else if (mode == "mpi") {
      runMpi(rank, np);
    } else if (mode == "gpu_serial") {
#ifdef ALOUETTE_HAVE_GPU
      runGpuSerial();
#else
      throw std::runtime_error("gpu_serial requires ALOUETTE_WITH_GPU=ON");
#endif
    } else if (mode == "gpu_mpi") {
#ifdef ALOUETTE_HAVE_GPU
      runGpuMpi(rank, np);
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
