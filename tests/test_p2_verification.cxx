// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_p2_verification.cxx
 * \brief Consolidated P2 verification suite: nonlinear spectral accuracy
 *        (`--spectral`, optional `--device`) and quantitative thin-interface
 *        convergence (`--thin-interface`).
 * \author Tommaso Barani
 */
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/fft/FieldFft.h"
#include "alouette/fft/SpectralOperators.h"
#include "alouette/models/FissionGas.h"
#include "alouette/models/Model.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/ImexBdf2.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

namespace spectral_suite {

constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;
constexpr double kDt = 1e-5;
constexpr double kMobility = 1.0;
constexpr double kKappa = 1.0;
constexpr double kStabilization = 4.0;
constexpr double kTwoThirdsAliasAnalytic = -2.2480891242443922e-05;

int failures = 0;

void require(bool cond, const char* msg) {
  if (!cond) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", msg);
  }
}

void requireAll(bool cond, const char* msg, MPI_Comm comm) {
  int local = cond ? 1 : 0;
  int global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_LAND, comm);
  if (!global) {
    ++failures;
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) std::fprintf(stderr, "FAIL: %s\n", msg);
  }
}

double exactGalerkinModeAmp(int m, double h) {
  const double k2 = static_cast<double>(m * m);
  const double k4 = k2 * k2;
  const double num = (1.0 + kStabilization * h) + h * (kMobility * k2 * 0.25);
  const double den = 1.0 + h * (kStabilization + kMobility * kKappa * k4);
  return num / den;
}

double measureCosineModeX(const alouette::StabilizedSemiImplicit& solver, int m) {
  const auto& g = solver.grid();
  const auto& u = solver.field(0);
  alouette::Field<double> host("u_host", u.extent(0), u.extent(1), u.extent(2));
  host.copyFrom(u);
  double local_sum = 0.0;
  for (int k = 0; k < host.extent(2); ++k) {
    for (int j = 0; j < host.extent(1); ++j) {
      for (int i = 0; i < host.extent(0); ++i) {
        const double x = static_cast<double>(g.ox0 + i) * g.dx;
        local_sum += host.host(i, j, k) * std::cos(static_cast<double>(m) * x);
      }
    }
  }
  double global_sum = 0.0;
  MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  const double n_tot = static_cast<double>(g.Nx) * g.Ny * g.Nz;
  return 2.0 * global_sum / n_tot;
}

void initCosineX(alouette::StabilizedSemiImplicit& solver, int m) {
  const auto& g = solver.grid();
  auto& u = solver.field(0);
  alouette::Field<double> host("ic", u.extent(0), u.extent(1), u.extent(2));
  for (int k = 0; k < host.extent(2); ++k) {
    for (int j = 0; j < host.extent(1); ++j) {
      for (int i = 0; i < host.extent(0); ++i) {
        const double x = static_cast<double>(g.ox0 + i) * g.dx;
        host.host(i, j, k) = std::cos(static_cast<double>(m) * x);
      }
    }
  }
  u.copyFrom(host);
}

double maxAbsDiffCollective(const alouette::Field<double>& a,
                            const alouette::Field<double>& b,
                            MPI_Comm comm) {
  alouette::Field<double> ha("ha", a.extent(0), a.extent(1), a.extent(2));
  alouette::Field<double> hb("hb", b.extent(0), b.extent(1), b.extent(2));
  ha.copyFrom(a);
  hb.copyFrom(b);
  double local_max = 0.0;
  for (std::size_t idx = 0; idx < ha.size(); ++idx) {
    local_max = std::max(local_max, std::abs(ha.hostData()[idx] - hb.hostData()[idx]));
  }
  double global_max = 0.0;
  MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, comm);
  return global_max;
}

void testCubicDealiasing(alouette::ExecutionKind exec, alouette::FftKind kind,
                         int nz, bool use_imex, const char* tag) {
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  const int n = (nz == 1) ? 24 : 16;
  const int seed_two_thirds = (nz == 1) ? 7 : 5;
  const int alias_two_thirds = (nz == 1) ? 3 : 1;
  const int seed_half_band = (nz == 1) ? 5 : 3;

  alouette::generated::FreeEnergy_double_well_ch model;
  const alouette::SpectralGrid grid(n, n, nz, kTwoPi, kTwoPi, kTwoPi);

  auto makeSolver = [&](alouette::DealiasingPolicy policy)
      -> std::unique_ptr<alouette::StabilizedSemiImplicit> {
    std::unique_ptr<alouette::StabilizedSemiImplicit> s;
    if (use_imex) {
      s = std::make_unique<alouette::ImexBdf2>(grid, model, kDt, nullptr, kind, exec);
    } else {
      s = std::make_unique<alouette::StabilizedSemiImplicit>(
          grid, model, kDt, nullptr, kind, exec);
    }
    s->setDealiasingPolicy(policy);
    return s;
  };

  if (nz == 1 && !use_imex) {
    auto s = makeSolver(alouette::DealiasingPolicy::TwoThirds);
    initCosineX(*s, seed_two_thirds);
    s->step();
    const double a3 = measureCosineModeX(*s, alias_two_thirds);
    const double rel = std::abs(a3 - kTwoThirdsAliasAnalytic) /
                       std::abs(kTwoThirdsAliasAnalytic);
    if (rank == 0) {
      std::printf("[%s] TwoThirds mode-%d = %.12e (rel=%.2e)\n",
                  tag, alias_two_thirds, a3, rel);
    }
    requireAll(rel < 1e-9, "TwoThirds cubic alias mismatch", MPI_COMM_WORLD);
  }

  {
    auto s = makeSolver(alouette::DealiasingPolicy::HalfBand);
    initCosineX(*s, seed_half_band);
    s->step();
    const double a_seed = measureCosineModeX(*s, seed_half_band);
    double max_other = 0.0;
    for (int m = 1; m < n / 2; ++m) {
      if (m == seed_half_band) continue;
      max_other = std::max(max_other, std::abs(measureCosineModeX(*s, m)));
    }
    if (!use_imex) {
      const double exact = exactGalerkinModeAmp(seed_half_band, kDt);
      const double err = std::abs(a_seed - exact);
      if (rank == 0) {
        std::printf("[%s] HalfBand mode-%d err=%.2e max_other=%.2e\n",
                    tag, seed_half_band, err, max_other);
      }
      requireAll(err < 1e-12, "HalfBand seed mode != exact Galerkin", MPI_COMM_WORLD);
    } else if (rank == 0) {
      std::printf("[%s] HalfBand IMEX-BDF2 mode-%d=%.12g max_other=%.2e\n",
                  tag, seed_half_band, a_seed, max_other);
    }
    requireAll(max_other < 1e-13, "HalfBand produced spurious alias mode", MPI_COMM_WORLD);
  }

  {
    auto s = makeSolver(alouette::DealiasingPolicy::Padded);
    initCosineX(*s, seed_two_thirds);
    s->step();
    const double a_seed = measureCosineModeX(*s, seed_two_thirds);
    double max_other = 0.0;
    for (int m = 1; m < n / 2; ++m) {
      if (m == seed_two_thirds) continue;
      max_other = std::max(max_other, std::abs(measureCosineModeX(*s, m)));
    }
    if (!use_imex) {
      const double exact = exactGalerkinModeAmp(seed_two_thirds, kDt);
      const double err = std::abs(a_seed - exact);
      if (rank == 0) {
        std::printf("[%s] Padded mode-%d err=%.2e max_other=%.2e\n",
                    tag, seed_two_thirds, err, max_other);
      }
      requireAll(err < 1e-12, "Padded seed mode != exact Galerkin", MPI_COMM_WORLD);
    } else if (rank == 0) {
      std::printf("[%s] Padded IMEX-BDF2 mode-%d=%.12g max_other=%.2e\n",
                  tag, seed_two_thirds, a_seed, max_other);
    }
    requireAll(max_other < 1e-13, "Padded produced spurious alias mode", MPI_COMM_WORLD);
  }

  if (size > 1 && exec == alouette::ExecutionKind::Host) {
    for (auto policy : {alouette::DealiasingPolicy::HalfBand,
                        alouette::DealiasingPolicy::Padded}) {
      auto dist = makeSolver(policy);
      initCosineX(*dist, seed_half_band);
      dist->step();

      // Documented opaque MPI_Comm <-> void* boundary.
      void* self_comm = reinterpret_cast<void*>(MPI_COMM_SELF);
      std::unique_ptr<alouette::StabilizedSemiImplicit> ref;
      if (use_imex) {
        ref = std::make_unique<alouette::ImexBdf2>(
            grid, model, kDt, self_comm, kind, alouette::ExecutionKind::Host);
      } else {
        ref = std::make_unique<alouette::StabilizedSemiImplicit>(
            grid, model, kDt, self_comm, kind, alouette::ExecutionKind::Host);
      }
      ref->setDealiasingPolicy(policy);
      initCosineX(*ref, seed_half_band);
      ref->step();

      const auto& dg = dist->grid();
      const auto& du = dist->field(0);
      double local_max = 0.0;
      for (int k = 0; k < du.extent(2); ++k) {
        for (int j = 0; j < du.extent(1); ++j) {
          for (int i = 0; i < du.extent(0); ++i) {
            const double d = std::abs(
                du.host(i, j, k) -
                ref->field(0).host(dg.ox0 + i, dg.oy0 + j, dg.oz0 + k));
            local_max = std::max(local_max, d);
          }
        }
      }
      double global_max = 0.0;
      MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      requireAll(global_max < 1e-12, "MPI vs serial parity failed", MPI_COMM_WORLD);
    }
  }
}

void testThermalConservation(alouette::ExecutionKind exec) {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  alouette::ThermalPhaseFieldParams p;
  p.alpha_alpha = 0.2;
  p.alpha_beta = 1.0;
  p.latent = 1.0;
  p.W = 1.0;
  p.kappa = 0.02;
  p.L_phi = 1.0;
  alouette::ThermalPhaseField model(p);
  const alouette::SpectralGrid grid(32, 32, 1, 10.0, 10.0, 1.0);

  for (auto policy : {alouette::DealiasingPolicy::HalfBand,
                      alouette::DealiasingPolicy::Padded}) {
    alouette::StabilizedSemiImplicit solver(
        grid, model, 1e-3, nullptr, alouette::FftKind::R2C, exec);
    solver.setDealiasingPolicy(policy);
    const auto& g = solver.grid();
    alouette::Field<double> hphi("hphi", solver.field(0).extent(0),
                                 solver.field(0).extent(1), 1);
    alouette::Field<double> hH("hH", solver.field(1).extent(0),
                               solver.field(1).extent(1), 1);
    for (int j = 0; j < hphi.extent(1); ++j) {
      for (int i = 0; i < hphi.extent(0); ++i) {
        const double x = static_cast<double>(g.ox0 + i) * g.dx;
        const double y = static_cast<double>(g.oy0 + j) * g.dy;
        const double ph = 0.5 + 0.4 * std::sin(kTwoPi * x / g.Lx) *
                                    std::cos(kTwoPi * y / g.Ly);
        const double T = 0.9 + 0.2 * std::cos(kTwoPi * x / g.Lx);
        hphi.host(i, j) = ph;
        hH.host(i, j) = model.enthalpy(ph, T);
      }
    }
    solver.field(0).copyFrom(hphi);
    solver.field(1).copyFrom(hH);
    const double m0 = solver.stateDiagnostics(1).mass;
    for (int step = 0; step < 10; ++step) solver.step();
    const double m1 = solver.stateDiagnostics(1).mass;
    const double rel = std::abs(m1 - m0) / std::max(1.0, std::abs(m0));
    if (rank == 0) {
      std::printf("[thermal %s] enthalpy drift rel=%.2e\n",
                  alouette::StabilizedSemiImplicit::dealiasingPolicyName(policy).c_str(),
                  rel);
    }
    requireAll(rel < 1e-13, "Thermal enthalpy conservation failed", MPI_COMM_WORLD);
  }
}

void testFissionGasEquilibrium(alouette::ExecutionKind exec) {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  auto params = alouette::FissionGas::kimParameters(1);
  params.mobility = 0.0;
  params.production_gas = 0.0;
  params.production_vacancy = 0.0;
  const alouette::FissionGas model(params);
  const alouette::SpectralGrid grid(64, 64, 1, 640e-9, 640e-9, 1.0);

  for (auto policy : {alouette::DealiasingPolicy::TwoThirds,
                      alouette::DealiasingPolicy::HalfBand,
                      alouette::DealiasingPolicy::Padded}) {
    alouette::StabilizedSemiImplicit solver(
        grid, model, 0.5, nullptr, alouette::FftKind::R2C, exec);
    solver.setDealiasingPolicy(policy);
    const auto& g = solver.grid();
    const int nx = solver.field(0).extent(0);
    const int ny = solver.field(0).extent(1);
    std::vector<alouette::Field<double>> ic;
    for (int a = 0; a < 4; ++a) {
      ic.emplace_back("fg_ic_" + std::to_string(a), nx, ny, 1);
    }
    const double cx = 0.5 * g.Lx;
    const double cy = 0.5 * g.Ly;
    const double R = 120e-9;
    const double W = 30e-9;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = static_cast<double>(g.ox0 + i) * g.dx - cx;
        const double y = static_cast<double>(g.oy0 + j) * g.dy - cy;
        const double r = std::hypot(x, y);
        const double eb = 0.5 * (1.0 - std::tanh((r - R) / W));
        const double eg = 1.0 - eb;
        const double h = (eb * eb) / (eb * eb + eg * eg);
        ic[0].host(i, j) = eb;
        ic[1].host(i, j) = eg;
        ic[2].host(i, j) =
            (1.0 - h) * params.gas.equilibrium_matrix + h * params.gas.equilibrium_bubble;
        ic[3].host(i, j) =
            (1.0 - h) * params.vacancy.equilibrium_matrix +
            h * params.vacancy.equilibrium_bubble;
      }
    }
    for (int a = 0; a < 4; ++a) solver.field(a).copyFrom(ic[static_cast<std::size_t>(a)]);
    alouette::Field<double> c0("c0", nx, ny, 1, solver.field(2).residency());
    c0.copyFrom(solver.field(2));
    for (int step = 0; step < 20; ++step) solver.step();
    const double drift = maxAbsDiffCollective(c0, solver.field(2), MPI_COMM_WORLD);
    if (rank == 0) {
      std::printf("[fission_gas eq %s] max local gas drift = %.3e\n",
                  alouette::StabilizedSemiImplicit::dealiasingPolicyName(policy).c_str(),
                  drift);
    }
    requireAll(drift < 1e-11, "FissionGas equilibrium drift exceeded tolerance",
               MPI_COMM_WORLD);
  }
}

void testSpectralOperatorsHalfBand() {
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 1) return;

  require(!alouette::SpectralOperators::halfBandRejects(0, 1), "halfBandRejects(0,1)");
  require(!alouette::SpectralOperators::halfBandRejects(5, 24), "halfBandRejects(5,24)");
  require(alouette::SpectralOperators::halfBandRejects(6, 24), "halfBandRejects(6,24)");
  require(!alouette::SpectralOperators::halfBandRejects(19, 24), "halfBandRejects(19,24)");
  require(alouette::SpectralOperators::halfBandRejects(18, 24), "halfBandRejects(18,24)");
  require(!alouette::SpectralOperators::halfBandRejects(6, 25), "halfBandRejects(6,25)");
  require(alouette::SpectralOperators::halfBandRejects(7, 25), "halfBandRejects(7,25)");
  require(!alouette::SpectralOperators::halfBandRejects(3, 16), "halfBandRejects(3,16)");
  require(alouette::SpectralOperators::halfBandRejects(4, 16), "halfBandRejects(4,16)");

  // Documented opaque MPI_Comm <-> void* boundary.
  void* self_comm = reinterpret_cast<void*>(MPI_COMM_SELF);
  alouette::FieldFft plan(alouette::FftKind::R2C, {24, 24, 1}, self_comm);
  alouette::SpectralOperators ops(plan, {kTwoPi, kTwoPi, kTwoPi});
  alouette::Field<double> in("in", 24, 24, 1);
  alouette::Field<double> out("out", 24, 24, 1);
  for (int j = 0; j < 24; ++j) {
    for (int i = 0; i < 24; ++i) {
      const double x = kTwoPi * i / 24.0;
      in.host(i, j) = std::cos(5.0 * x) + std::cos(7.0 * x);
    }
  }
  ops.filter(in, out, alouette::SpectralFilter::HalfBand);
  double max_err = 0.0;
  for (int j = 0; j < 24; ++j) {
    for (int i = 0; i < 24; ++i) {
      const double x = kTwoPi * i / 24.0;
      max_err = std::max(max_err, std::abs(out.host(i, j) - std::cos(5.0 * x)));
    }
  }
  require(max_err < 1e-13, "SpectralOperators::filter(HalfBand) failed");
}

void testSpectralDiagnostics(alouette::ExecutionKind exec) {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  alouette::generated::FreeEnergy_double_well_ch model;

  {
    const alouette::SpectralGrid grid(32, 32, 1, kTwoPi, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit solver(
        grid, model, kDt, nullptr, alouette::FftKind::R2C, exec);
    const auto& g = solver.grid();
    alouette::Field<double> hc("hc", solver.field(0).extent(0),
                               solver.field(0).extent(1), 1);
    for (int j = 0; j < hc.extent(1); ++j) {
      for (int i = 0; i < hc.extent(0); ++i) {
        hc.host(i, j) = 2.5;
      }
    }
    solver.field(0).copyFrom(hc);
    const auto dc = solver.spectralDiagnostics(0);
    requireAll(dc.finite && std::abs(dc.total_energy - 6.25) < 1e-12 &&
                   dc.ac_energy < 1e-14 && dc.tail_ratio == 0.0,
               "spectralDiagnostics constant field failed", MPI_COMM_WORLD);

    for (int j = 0; j < hc.extent(1); ++j) {
      for (int i = 0; i < hc.extent(0); ++i) {
        const double x = static_cast<double>(g.ox0 + i) * g.dx;
        hc.host(i, j) = std::cos(3.0 * x);
      }
    }
    solver.field(0).copyFrom(hc);
    const auto dm = solver.spectralDiagnostics(0);
    requireAll(dm.finite && std::abs(dm.ac_energy - 0.5) < 1e-12 &&
                   dm.tail_ratio < 1e-13 && dm.cubic_tail_ratio < 1e-13,
               "spectralDiagnostics cosine mode failed", MPI_COMM_WORLD);
  }

  std::array<double, 3> tails{};
  const std::array<int, 3> ns{32, 64, 128};
  for (std::size_t idx = 0; idx < ns.size(); ++idx) {
    const int n = ns[idx];
    const alouette::SpectralGrid grid(n, n, 1, kTwoPi, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit solver(
        grid, model, kDt, nullptr, alouette::FftKind::R2C, exec);
    const auto& g = solver.grid();
    alouette::Field<double> hf("hf", solver.field(0).extent(0),
                               solver.field(0).extent(1), 1);
    for (int j = 0; j < hf.extent(1); ++j) {
      for (int i = 0; i < hf.extent(0); ++i) {
        const double x = static_cast<double>(g.ox0 + i) * g.dx;
        hf.host(i, j) = 0.5 * (1.0 + std::tanh((x - 1.5) / 0.25)) *
                        0.5 * (1.0 - std::tanh((x - 4.7) / 0.25));
      }
    }
    solver.field(0).copyFrom(hf);
    const auto diag = solver.spectralDiagnostics(0);
    tails[idx] = diag.tail_ratio;
    requireAll(diag.finite, "spectralDiagnostics tanh non-finite", MPI_COMM_WORLD);
  }
  if (rank == 0) {
    std::printf("[diagnostics] tanh tail_ratio N=32/64/128: %.3e -> %.3e -> %.3e\n",
                tails[0], tails[1], tails[2]);
  }
  requireAll(tails[1] < tails[0] && tails[2] < 1e-3 * tails[0],
             "spectralDiagnostics tanh tail did not decay exponentially",
             MPI_COMM_WORLD);
}

void testCheckpointFilterPolicy(alouette::ExecutionKind exec) {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const auto dir = std::filesystem::temp_directory_path() /
                   ("alouette_p2_ckpt_" +
                    std::string(exec == alouette::ExecutionKind::Device ? "gpu" : "host"));
  if (rank == 0) std::filesystem::create_directories(dir);
  MPI_Barrier(MPI_COMM_WORLD);

  alouette::generated::FreeEnergy_double_well_ch model;
  const alouette::SpectralGrid grid(24, 24, 1, kTwoPi, kTwoPi, kTwoPi);

  for (auto policy : {alouette::DealiasingPolicy::HalfBand,
                      alouette::DealiasingPolicy::Padded}) {
    const auto path = (dir / (alouette::StabilizedSemiImplicit::dealiasingPolicyName(policy) +
                              ".h5"))
                          .string();
    alouette::ImexBdf2 writer(grid, model, kDt, nullptr, alouette::FftKind::R2C, exec);
    writer.setDealiasingPolicy(policy);
    initCosineX(writer, 5);
    writer.step();
    writer.step();
    writer.saveCheckpoint(path);

    alouette::ImexBdf2 reader_ok(grid, model, kDt, nullptr, alouette::FftKind::R2C, exec);
    reader_ok.setDealiasingPolicy(policy);
    reader_ok.loadCheckpoint(path);
    const double diff = maxAbsDiffCollective(writer.field(0), reader_ok.field(0),
                                             MPI_COMM_WORLD);
    requireAll(diff < 1e-13, "Checkpoint filter round-trip mismatch", MPI_COMM_WORLD);

    alouette::ImexBdf2 reader_bad(grid, model, kDt, nullptr, alouette::FftKind::R2C, exec);
    reader_bad.setDealiasingPolicy(alouette::DealiasingPolicy::TwoThirds);
    bool threw = false;
    try {
      reader_bad.loadCheckpoint(path);
    } catch (const std::exception&) {
      threw = true;
    }
    requireAll(threw, "Checkpoint filter mismatch did not throw", MPI_COMM_WORLD);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) std::filesystem::remove_all(dir);
}

void testPolicySwitchHistoryAndWorkload(alouette::ExecutionKind exec) {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  alouette::generated::FreeEnergy_double_well_ch model;
  const alouette::SpectralGrid grid(24, 24, 1, kTwoPi, kTwoPi, kTwoPi);

  // IMEX-BDF2: same-policy call preserves history; policy change resets history.
  {
    alouette::ImexBdf2 imex(grid, model, kDt, nullptr, alouette::FftKind::R2C, exec);
    initCosineX(imex, 5);
    imex.step();
    imex.step();
    requireAll(imex.hasHistory() && imex.hasErrorEstimate(),
               "IMEX-BDF2 history not active before policy switch", MPI_COMM_WORLD);
    imex.setDealiasingPolicy(alouette::DealiasingPolicy::TwoThirds);
    requireAll(imex.hasHistory() && imex.hasErrorEstimate(),
               "IMEX-BDF2 same-policy call unexpectedly cleared history",
               MPI_COMM_WORLD);
    imex.setDealiasingPolicy(alouette::DealiasingPolicy::HalfBand);
    requireAll(!imex.hasHistory() && !imex.hasErrorEstimate(),
               "IMEX-BDF2 policy switch did not reset history", MPI_COMM_WORLD);

    alouette::ImexBdf2 fresh(grid, model, kDt, nullptr, alouette::FftKind::R2C, exec);
    fresh.setDealiasingPolicy(alouette::DealiasingPolicy::HalfBand);
    fresh.field(0).copyFrom(imex.field(0));
    imex.step();
    fresh.step();
    const double diff = maxAbsDiffCollective(imex.field(0), fresh.field(0),
                                             MPI_COMM_WORLD);
    requireAll(diff < 1e-13,
               "IMEX-BDF2 post-switch step diverged from fresh solver",
               MPI_COMM_WORLD);
  }

  // ABM: same-policy call preserves history; policy change resets history and
  // workloadReport keeps reporting retained padded storage after switching away.
  {
    alouette::AdamsBashforthMoulton abm(grid, model, kDt, nullptr,
                                        alouette::FftKind::R2C, exec);
    const std::size_t bytes_initial = abm.workloadReport().shared_spectral_bytes;
    initCosineX(abm, 5);
    abm.step();
    abm.step();
    requireAll(abm.integrationMetadata().history == "saved",
               "ABM history not saved before policy switch", MPI_COMM_WORLD);
    abm.setDealiasingPolicy(alouette::DealiasingPolicy::TwoThirds);
    requireAll(abm.integrationMetadata().history == "saved",
               "ABM same-policy call unexpectedly cleared history",
               MPI_COMM_WORLD);

    abm.setDealiasingPolicy(alouette::DealiasingPolicy::Padded);
    const std::size_t bytes_padded = abm.workloadReport().shared_spectral_bytes;
    requireAll(abm.integrationMetadata().history == "omitted_reset_required",
               "ABM policy switch did not reset history", MPI_COMM_WORLD);
    requireAll(bytes_padded > bytes_initial,
               "workloadReport did not include padded context bytes",
               MPI_COMM_WORLD);

    alouette::AdamsBashforthMoulton fresh(grid, model, kDt, nullptr,
                                          alouette::FftKind::R2C, exec);
    fresh.setDealiasingPolicy(alouette::DealiasingPolicy::Padded);
    fresh.field(0).copyFrom(abm.field(0));
    abm.step();
    fresh.step();
    const double diff = maxAbsDiffCollective(abm.field(0), fresh.field(0),
                                             MPI_COMM_WORLD);
    requireAll(diff < 1e-13,
               "ABM post-switch step diverged from fresh solver",
               MPI_COMM_WORLD);

    abm.setDealiasingPolicy(alouette::DealiasingPolicy::TwoThirds);
    const std::size_t bytes_after = abm.workloadReport().shared_spectral_bytes;
    requireAll(bytes_after == bytes_padded,
               "workloadReport stopped reporting retained padded bytes",
               MPI_COMM_WORLD);
  }
  if (rank == 0) {
    std::printf("[policy-switch] history reset + retained padded workload ok\n");
  }
}

int run(alouette::ExecutionKind exec) {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  try {
    if (exec == alouette::ExecutionKind::Host) {
      testSpectralOperatorsHalfBand();
    }
    testCubicDealiasing(exec, alouette::FftKind::R2C, 1, false,
                        exec == alouette::ExecutionKind::Device ? "gpu-r2c-2d-ssi" : "host-r2c-2d-ssi");
    testCubicDealiasing(exec, alouette::FftKind::C2C, 1, false,
                        exec == alouette::ExecutionKind::Device ? "gpu-c2c-2d-ssi" : "host-c2c-2d-ssi");
    testCubicDealiasing(exec, alouette::FftKind::R2C, 1, true,
                        exec == alouette::ExecutionKind::Device ? "gpu-r2c-2d-imex" : "host-r2c-2d-imex");
    testCubicDealiasing(exec, alouette::FftKind::R2C, 16, false,
                        exec == alouette::ExecutionKind::Device ? "gpu-r2c-3d-ssi" : "host-r2c-3d-ssi");
    testThermalConservation(exec);
    testFissionGasEquilibrium(exec);
    testSpectralDiagnostics(exec);
    testCheckpointFilterPolicy(exec);
    testPolicySwitchHistoryAndWorkload(exec);
  } catch (const std::exception& e) {
    ++failures;
    std::fprintf(stderr, "EXCEPTION on rank %d: %s\n", rank, e.what());
  }
  if (rank == 0) {
    if (failures == 0) {
      std::printf("PASS: test_nonlinear_spectral_accuracy (%s)\n",
                  exec == alouette::ExecutionKind::Device ? "device" : "host");
    } else {
      std::fprintf(stderr, "FAIL: test_nonlinear_spectral_accuracy: %d failure(s)\n",
                   failures);
    }
  }
  return failures;
}

}  // namespace spectral_suite

namespace thin_interface_suite {

constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;
constexpr double kSt = 0.5;
constexpr double kLambda = 0.4327515994;
constexpr double kErfcLambda = 0.5405356530;
constexpr double kTm = 1.0;
constexpr double kCp = 1.0;
constexpr double kSL = 1.0;
constexpr double kT0 = kTm - kSt * kSL;

int failures = 0;

void check(const char* name, bool ok) {
  if (!ok) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", name);
  } else {
    std::printf("  OK  %s\n", name);
  }
}

void checkRel(const char* name, double got, double want, double tol) {
  const double rel = (want == 0.0) ? std::abs(got) : std::abs(got - want) / std::abs(want);
  const bool ok = std::isfinite(got) && rel <= tol;
  if (!ok) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s (got=%.12g want=%.12g rel=%.3e tol=%.1e)\n",
                 name, got, want, rel, tol);
  } else {
    std::printf("  OK  %-48s got=%.10g ref=%.10g rel=%.2e\n", name, got, want, rel);
  }
}

double pdist(double x, double c, double L) {
  double d = x - c;
  if (d > 0.5 * L) d -= L;
  if (d < -0.5 * L) d += L;
  return d;
}

double interfacePosition1d(const alouette::Field<double>& phi, int nx, double dx,
                           double lx) {
  const double hi = 0.5 * lx;
  for (int i = 0; i + 1 < nx; ++i) {
    const double x = static_cast<double>(i) * dx;
    if (x < 1.0 || x > hi) continue;
    const double a = phi.host(i, 0);
    const double b = phi.host(i + 1, 0);
    if (a >= 0.5 && b < 0.5) {
      return (static_cast<double>(i) + (a - 0.5) / (a - b)) * dx;
    }
  }
  return -1.0;
}

struct StefanMetrics {
  double s_end{0.0};
  double s_ref{0.0};
  double rel_err{0.0};
  double exponent{0.0};
  double tail_ratio{0.0};
  int band_cells{0};
  double worst_energy_rel{0.0};
};

StefanMetrics runStefan(double alpha_s, double alpha_l, double W, double eps,
                        int nx, double lx, double dt, double t_end, bool use_imex) {
  const double dx = lx / nx;
  const double kappa = 0.5 * W * eps * eps;
  const double s0 = 1.76;
  const double w0 = 16.0;
  const double a0 = lx + s0 - w0;
  const double t0 = (s0 / (2.0 * kLambda)) * (s0 / (2.0 * kLambda));

  alouette::ThermalPhaseFieldParams p;
  p.alpha_alpha = alpha_s;
  p.alpha_beta = alpha_l;
  p.latent = kSL;
  p.melting = kTm;
  p.cp = kCp;
  p.W = W;
  p.kappa = kappa;
  p.interpolation = alouette::ThermalInterpolation::Quintic;
  p.L_phi = alouette::ThermalPhaseField::thinInterfaceMobility(p);
  alouette::ThermalPhaseField model(p);

  const alouette::SpectralGrid grid(nx, 1, lx, 1.0);
  std::unique_ptr<alouette::StabilizedSemiImplicit> solver;
  if (use_imex) {
    solver = std::make_unique<alouette::ImexBdf2>(grid, model, dt);
  } else {
    solver = std::make_unique<alouette::StabilizedSemiImplicit>(grid, model, dt);
  }
  solver->setTime(t0);
  for (int i = 0; i < nx; ++i) {
    const double x = static_cast<double>(i) * dx;
    const double dn = 0.5 * (1.0 - std::tanh(pdist(x, s0, lx) / eps));
    const double up = 0.5 * (1.0 + std::tanh(pdist(x, a0, lx) / eps));
    const double ph = dn * up;
    const double se = 2.0 * std::sqrt(alpha_l * t0);
    const double t1 = std::min(kT0 + (kTm - kT0) * std::erfc(x / se) / kErfcLambda, kTm);
    const double t2 =
        std::min(kT0 + (kTm - kT0) * std::erfc((a0 + s0 - x) / se) / kErfcLambda, kTm);
    const double T = std::max(t1, t2);
    solver->field(0).host(i, 0) = ph;
    solver->field(1).host(i, 0) = model.enthalpy(ph, T);
  }

  const int iL = static_cast<int>(std::lround(1.25 / dx));
  const int iR = static_cast<int>(std::lround(4.75 / dx));
  const int n_out = 20;
  const int total_steps = static_cast<int>(std::lround((t_end - t0) / dt));
  const int every = std::max(1, total_steps / n_out);

  std::vector<double> ts, ss, ah, flux;
  alouette::Field<double> Tfield("T", nx, 1, 1);
  auto ddx4 = [&](int i) {
    auto at = [&](int m) { return Tfield.host(((m % nx) + nx) % nx, 0); };
    return (at(i - 2) - 8.0 * at(i - 1) + 8.0 * at(i + 1) - at(i + 2)) / (12.0 * dx);
  };
  for (int n = 0; n <= total_steps; ++n) {
    if (n % every == 0 || n == total_steps) {
      const double t = solver->time();
      const auto& phi = solver->field(0);
      const auto& H = solver->field(1);
      ts.push_back(t);
      ss.push_back(interfacePosition1d(phi, nx, dx, lx));
      alouette::ConstFields us{std::cref(phi), std::cref(H)};
      model.derivedField("T", us, Tfield);
      double acc = 0.0;
      for (int i = iL; i < iR; ++i) {
        acc += 0.5 * (H.host(i, 0) + H.host(i + 1, 0)) * dx;
      }
      ah.push_back(acc);
      flux.push_back(model.conductivity(phi.host(iR, 0)) * ddx4(iR) -
                     model.conductivity(phi.host(iL, 0)) * ddx4(iL));
    }
    if (n < total_steps) solver->step();
  }

  StefanMetrics m;
  m.s_end = ss.back();
  m.s_ref = 2.0 * kLambda * std::sqrt(alpha_l * ts.back());
  m.rel_err = std::abs(m.s_end - m.s_ref) / m.s_ref;
  double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
  for (std::size_t k = 0; k < ts.size(); ++k) {
    const double x = std::log(ts[k]);
    const double y = std::log(std::max(1e-30, ss[k]));
    sx += x;
    sy += y;
    sxx += x * x;
    sxy += x * y;
  }
  const double dn = static_cast<double>(ts.size());
  m.exponent = (dn * sxy - sx * sy) / (dn * sxx - sx * sx);
  m.tail_ratio = solver->spectralDiagnostics(0).tail_ratio;
  const auto& phi = solver->field(0);
  for (int i = 0; i < nx / 2; ++i) {
    if (phi.host(i, 0) >= 0.1 && phi.host(i, 0) <= 0.9) ++m.band_cells;
  }
  double peak = 0.0;
  for (double f : flux) peak = std::max(peak, std::abs(f));
  for (std::size_t k = 1; k + 1 < ts.size(); ++k) {
    if (ts[k] < t0 + 3.0) continue;
    const double dh = (ah[k + 1] - ah[k - 1]) / (ts[k + 1] - ts[k - 1]);
    m.worst_energy_rel =
        std::max(m.worst_energy_rel, std::abs(dh - flux[k]) / std::max(peak, 1e-12));
  }
  return m;
}

class ShrinkingCircleAc final : public alouette::Model {
 public:
  ShrinkingCircleAc(double M, double kappa, double W, double S)
      : M_(M), kappa_(kappa), W_(W), S_(S) {}
  int nNonconserved() const override { return 1; }
  int nConserved() const override { return 0; }
  void linearSymbol(int, const alouette::SpectralGrid2D& grid,
                    alouette::Field<std::complex<double>>& L) const override {
    for (int j = 0; j < L.extent(1); ++j) {
      for (int i = 0; i < L.extent(0); ++i) {
        L.host(i, j) = std::complex<double>(-M_ * kappa_ * grid.ksq(i, j), 0.0);
      }
    }
  }
  void nonlinearSymbol(int, const alouette::SpectralGrid2D&,
                       alouette::Field<std::complex<double>>& P) const override {
    for (int j = 0; j < P.extent(1); ++j) {
      for (int i = 0; i < P.extent(0); ++i) {
        P.host(i, j) = std::complex<double>(1.0, 0.0);
      }
    }
  }
  double stabilization(int) const override { return S_; }
  void bulkDensity(const alouette::ConstFields& u,
                   alouette::Field<double>& out) const override {
    const auto& p = u[0].get();
    for (std::size_t i = 0; i < out.size(); ++i) {
      const double v = p.hostData()[i];
      out.hostData()[i] = W_ * v * v * (1.0 - v) * (1.0 - v);
    }
  }
  double gradientCoeff(int) const override { return kappa_; }
  bool conservesMass(int) const override { return false; }
  void explicitRhs(const alouette::ConstFields& u,
                   const alouette::Fields& N) const override {
    const auto& p = u[0].get();
    auto& out = N[0].get();
    for (std::size_t i = 0; i < out.size(); ++i) {
      const double v = p.hostData()[i];
      out.hostData()[i] = -M_ * W_ * 2.0 * v * (1.0 - v) * (1.0 - 2.0 * v);
    }
  }
  std::string name() const override { return "shrinking_circle_ac"; }

 private:
  double M_, kappa_, W_, S_;
};

void case1AnalyticConstants() {
  std::printf("CASE 1: analytic thin-interface constants & quintic properties\n");
  checkRel("C_TI(1, cubic) == 19/60",
           alouette::ThermalPhaseField::thinInterfaceConstant(
               1.0, alouette::ThermalInterpolation::Cubic),
           19.0 / 60.0, 1e-12);
  checkRel("C_TI(1, quintic) == 209/840",
           alouette::ThermalPhaseField::thinInterfaceConstant(
               1.0, alouette::ThermalInterpolation::Quintic),
           209.0 / 840.0, 1e-12);
  checkRel("C_TI(0.1, quintic)",
           alouette::ThermalPhaseField::thinInterfaceConstant(
               0.1, alouette::ThermalInterpolation::Quintic),
           0.061952, 1e-4);

  alouette::ThermalPhaseFieldParams p;
  p.alpha_alpha = 0.1;
  p.alpha_beta = 1.0;
  p.latent = 1.0;
  p.W = 2.0;
  p.kappa = 0.04;
  p.interpolation = alouette::ThermalInterpolation::Quintic;
  p.L_phi = alouette::ThermalPhaseField::thinInterfaceMobility(p);
  alouette::ThermalPhaseField model(p);
  check("effectiveKineticCoeff == 0 at L_phi*",
        std::abs(model.effectiveKineticCoeff()) < 1e-12);

  const auto q = alouette::ThermalInterpolation::Quintic;
  check("quintic h(0)=0, h(1)=1",
        alouette::ThermalPhaseField::interpolation(0.0, q) == 0.0 &&
            alouette::ThermalPhaseField::interpolation(1.0, q) == 1.0);
  check("quintic h'(0)=h'(1)=0",
        alouette::ThermalPhaseField::interpolationPrime(0.0, q) == 0.0 &&
            alouette::ThermalPhaseField::interpolationPrime(1.0, q) == 0.0);
  check("quintic h''(0)=h''(1)=0",
        alouette::ThermalPhaseField::interpolationDoublePrime(0.0, q) == 0.0 &&
            alouette::ThermalPhaseField::interpolationDoublePrime(1.0, q) == 0.0);
}

void case2SymmetricStefan() {
  std::printf("CASE 2: sharp-interface symmetric Stefan (quintic + L_phi* + ImexBdf2)\n");
  const auto m = runStefan(1.0, 1.0, 2.0, 0.2, 1600, 64.0, 5e-4, 8.0, true);
  std::printf("  s=%.5f ref=%.5f rel=%.2e p=%.4f band=%d tail=%.2e energy=%.2e\n",
              m.s_end, m.s_ref, m.rel_err, m.exponent, m.band_cells, m.tail_ratio,
              m.worst_energy_rel);
  check("symmetric Stefan front rel error < 5e-3", m.rel_err < 5e-3);
  check("symmetric Stefan exponent |p - 0.5| < 1e-2", std::abs(m.exponent - 0.5) < 1e-2);
  check("symmetric Stefan band width in [10, 13]",
        m.band_cells >= 10 && m.band_cells <= 13);
  check("symmetric Stefan tail_ratio < 1e-3", m.tail_ratio < 1e-3);
  check("symmetric Stefan quasi-steady energy < 1e-2", m.worst_energy_rel < 1e-2);
}

void case3AsymmetricStefanConvergence() {
  std::printf("CASE 3: asymmetric one-phase Stefan epsilon convergence (quintic + L_phi*)\n");
  const auto m2 = runStefan(0.1, 1.0, 2.0, 0.2, 1600, 64.0, 5e-4, 8.0, false);
  const auto m1 = runStefan(0.1, 1.0, 2.0, 0.1, 3200, 64.0, 2.5e-4, 8.0, false);
  std::printf("  eps=0.2: s=%.5f rel=%.2e p=%.4f band=%d tail=%.2e\n",
              m2.s_end, m2.rel_err, m2.exponent, m2.band_cells, m2.tail_ratio);
  std::printf("  eps=0.1: s=%.5f rel=%.2e p=%.4f band=%d tail=%.2e\n",
              m1.s_end, m1.rel_err, m1.exponent, m1.band_cells, m1.tail_ratio);
  check("asymmetric Stefan eps=0.2 rel < 2e-2", m2.rel_err < 2e-2);
  check("asymmetric Stefan eps=0.1 rel < 8e-3", m1.rel_err < 8e-3);
  check("asymmetric Stefan front error shrinks eps 0.2 -> 0.1",
        m1.rel_err < 0.6 * m2.rel_err);
  check("asymmetric Stefan exponent error shrinks eps 0.2 -> 0.1",
        std::abs(m1.exponent - 0.5) < 0.6 * std::abs(m2.exponent - 0.5));
}

void case4ShrinkingCircle() {
  std::printf("CASE 4: 2D Allen-Cahn shrinking circle (dx/W and W/R separately)\n");
  constexpr double M = 1.0;
  constexpr double kappa = 0.01;
  constexpr double R0 = 1.6;
  constexpr double L = kTwoPi;
  constexpr double exact_rate = kTwoPi * M * kappa;

  auto runCircle = [&](int N, double eps, double dt, int steps) {
    const double W = 2.0 * kappa / (eps * eps);
    ShrinkingCircleAc model(M, kappa, W, 0.5 * W);
    const alouette::SpectralGrid grid(N, N, 1, L, L, 1.0);
    alouette::ImexBdf2 solver(grid, model, dt);
    const double cx = 0.5 * L, cy = 0.5 * L;
    for (int j = 0; j < N; ++j) {
      for (int i = 0; i < N; ++i) {
        const double r = std::hypot(i * grid.dx - cx, j * grid.dy - cy);
        solver.field(0).host(i, j) = 0.5 * (1.0 - std::tanh((r - R0) / eps));
      }
    }
    const double tail = solver.spectralDiagnostics(0).tail_ratio;
    for (int n = 0; n < steps / 4; ++n) solver.step();
    const double t0 = solver.time();
    double sum_phi0 = 0.0, sum_h0 = 0.0;
    for (std::size_t idx = 0; idx < solver.field(0).size(); ++idx) {
      const double p = solver.field(0).hostData()[idx];
      sum_phi0 += p;
      sum_h0 += p * p * (3.0 - 2.0 * p);
    }
    const double dA_cell = grid.dx * grid.dy;
    const double a0 = sum_phi0 * dA_cell;
    const double diff_obs = std::abs(sum_phi0 - sum_h0) * dA_cell / a0;
    for (int n = 0; n < steps; ++n) solver.step();
    double sum_phi1 = 0.0;
    for (std::size_t idx = 0; idx < solver.field(0).size(); ++idx) {
      sum_phi1 += solver.field(0).hostData()[idx];
    }
    const double a1 = sum_phi1 * dA_cell;
    const double rate = -(a1 - a0) / (solver.time() - t0);
    const double rel = std::abs(rate - exact_rate) / exact_rate;
    return std::tuple{tail, rel, diff_obs};
  };

  const auto [tail64, rel64, obs64] = runCircle(64, 0.24, 0.02, 40);
  const auto [tail128, rel128, obs128] = runCircle(128, 0.24, 0.02, 40);
  (void)rel64;
  (void)rel128;
  (void)obs64;
  (void)obs128;
  std::printf("  dx/W: tail N=64=%.3e N=128=%.3e\n", tail64, tail128);
  check("dx/W refinement drops tail_ratio > 10x", tail128 < 0.1 * tail64);

  const auto [tc, rel_c, obs_c] = runCircle(64, 0.32, 0.005, 160);
  const auto [tf, rel_f, obs_f] = runCircle(128, 0.16, 0.005, 160);
  (void)tc;
  (void)tf;
  std::printf("  W/R=0.20: rate_rel=%.3e obs_gap=%.3e\n", rel_c, obs_c);
  std::printf("  W/R=0.10: rate_rel=%.3e obs_gap=%.3e\n", rel_f, obs_f);
  check("W/R circle dA/dt matches -2*pi*M*kappa (< 1%)", rel_c < 1e-2 && rel_f < 1e-2);
  check("W/R reduction shrinks |int phi - int h(phi)|/A (~4x)", obs_f < 0.35 * obs_c);
}

void case5FissionGasBubble() {
  std::printf("CASE 5: 2D FissionGas circular bubble (dx/l, l/R, diffuse observables, Gibbs-Thomson)\n");
  constexpr double sigma_bg = 1.5;
  constexpr double R = 100e-9;
  constexpr double L = 640e-9;

  auto runBubble = [&](int N, double width_l) {
    auto p = alouette::FissionGas::kimParameters(1);
    p.interaction = {0.0, 1.5, 1.5, 0.0};
    p.barrier_coeff = 6.0 * sigma_bg / width_l;
    p.kappa = 0.75 * sigma_bg * width_l;
    p.production_gas = 0.0;
    p.production_vacancy = 0.0;
    p.mobility = 1e-10;
    p.diffusivity_gas = 1e-16;
    p.diffusivity_vacancy = 1e-16;
    p.reference_diffusivity_gas = 1e-16;
    p.reference_diffusivity_vacancy = 1e-16;
    p.stabilization = 0.5 * p.mobility * p.barrier_coeff;
    const alouette::FissionGas model(p);
    const alouette::SpectralGrid grid(N, N, 1, L, L, 1.0);
    alouette::StabilizedSemiImplicit solver(grid, model, 2e-2);
    const double cx = 0.5 * L, cy = 0.5 * L;
    const double xi = std::sqrt(p.kappa / (2.0 * p.barrier_coeff));
    for (int j = 0; j < N; ++j) {
      for (int i = 0; i < N; ++i) {
        const double dx_c = i * grid.dx - cx;
        const double dy_c = j * grid.dy - cy;
        // C-infinity radial argument avoids the cone cusp at r = 0 so
        // spectral tail decay reflects interface resolution dx/l directly.
        const double eb =
            1.0 / (1.0 + std::exp((dx_c * dx_c + dy_c * dy_c - R * R) /
                                  (2.0 * R * xi)));
        const double eg = 1.0 - eb;
        const double h = (eb * eb) / (eb * eb + eg * eg);
        solver.field(0).host(i, j) = eb;
        solver.field(1).host(i, j) = eg;
        solver.field(2).host(i, j) =
            (1.0 - h) * p.gas.equilibrium_matrix + h * p.gas.equilibrium_bubble;
        solver.field(3).host(i, j) =
            (1.0 - h) * p.vacancy.equilibrium_matrix +
            h * p.vacancy.equilibrium_bubble;
      }
    }
    const double tail = solver.spectralDiagnostics(0).tail_ratio;
    double sum_eb = 0.0, sum_h = 0.0;
    for (std::size_t idx = 0; idx < solver.field(0).size(); ++idx) {
      const double eb = solver.field(0).hostData()[idx];
      const double eg = solver.field(1).hostData()[idx];
      sum_eb += eb;
      sum_h += (eb * eb) / (eb * eb + eg * eg);
    }
    const double dA = grid.dx * grid.dy;
    const double a_eb = sum_eb * dA;
    const double obs_gap = std::abs(sum_eb - sum_h) * dA / a_eb;
    return std::tuple{tail, obs_gap};
  };

  const auto [tail64, gap64] = runBubble(64, 80e-9);
  const auto [tail128, gap128] = runBubble(128, 80e-9);
  (void)gap64;
  (void)gap128;
  std::printf("  FG dx/l: tail N=64=%.3e N=128=%.3e\n", tail64, tail128);
  check("FG dx/l refinement drops tail_ratio sharply", tail128 < 0.05 * tail64);

  const auto [t80, g80] = runBubble(64, 120e-9);
  const auto [t40, g40] = runBubble(128, 60e-9);
  (void)t80;
  (void)t40;
  std::printf("  FG l/R=1.20: |int eta_b - int h|/A = %.4e\n", g80);
  std::printf("  FG l/R=0.60: |int eta_b - int h|/A = %.4e\n", g40);
  check("FG l/R reduction shrinks diffuse observable gap", g40 < 0.5 * g80);

  auto p = alouette::FissionGas::kimParameters(1);
  const double sigma_check = (std::sqrt(2.0) / 3.0) * std::sqrt(p.kappa * p.barrier_coeff);
  checkRel("FG planar energy matches Kim sigma_GB = 1.5", sigma_check, 1.5, 1e-12);

  // Dynamic Gibbs-Thomson capillary balance check on a single circular bubble:
  // Delta_omega(q) = sum_{s in {g,v}} [(c_b - c_m) q + 0.5*(1/k_b - 1/k_m) q^2] = sigma_bg / R
  // where q = mu_GT / Va. With diffusivity = 0, q = 0 shrinks under curvature
  // while q = q_gt cancels the capillary driving force.
  const double a_q =
      0.5 * ((1.0 / p.gas.curvature_bubble - 1.0 / p.gas.curvature_matrix) +
             (1.0 / p.vacancy.curvature_bubble - 1.0 / p.vacancy.curvature_matrix));
  const double b_q = (p.gas.equilibrium_bubble - p.gas.equilibrium_matrix) +
                     (p.vacancy.equilibrium_bubble - p.vacancy.equilibrium_matrix);
  const double c_q = -(sigma_bg / R);
  const double disc = b_q * b_q - 4.0 * a_q * c_q;
  check("Gibbs-Thomson quadratic discriminant > 0", disc > 0.0);
  const double q_gt = (-b_q + std::sqrt(disc)) / (2.0 * a_q);
  check("Gibbs-Thomson q_gt > 0", q_gt > 0.0);

  auto measureBubbleDeltaArea = [&](double q_val) {
    auto pg = alouette::FissionGas::kimParameters(1);
    const double width_l = 80e-9;
    pg.interaction = {0.0, 1.5, 1.5, 0.0};
    pg.barrier_coeff = 6.0 * sigma_bg / width_l;
    pg.kappa = 0.75 * sigma_bg * width_l;
    pg.production_gas = 0.0;
    pg.production_vacancy = 0.0;
    pg.diffusivity_gas = 0.0;
    pg.diffusivity_vacancy = 0.0;
    pg.reference_diffusivity_gas = 0.0;
    pg.reference_diffusivity_vacancy = 0.0;
    pg.mobility = 1e-10;
    pg.stabilization = 0.5 * pg.mobility * pg.barrier_coeff;
    const alouette::FissionGas model(pg);
    const int N = 128;
    const alouette::SpectralGrid grid(N, N, 1, L, L, 1.0);
    alouette::StabilizedSemiImplicit solver(grid, model, 1.0);
    const double cx = 0.5 * L, cy = 0.5 * L;
    const double xi = std::sqrt(pg.kappa / (2.0 * pg.barrier_coeff));
    const double cg_m = pg.gas.equilibrium_matrix + q_val / pg.gas.curvature_matrix;
    const double cg_b = pg.gas.equilibrium_bubble + q_val / pg.gas.curvature_bubble;
    const double cv_m = pg.vacancy.equilibrium_matrix + q_val / pg.vacancy.curvature_matrix;
    const double cv_b = pg.vacancy.equilibrium_bubble + q_val / pg.vacancy.curvature_bubble;
    for (int j = 0; j < N; ++j) {
      for (int i = 0; i < N; ++i) {
        const double r = std::hypot(i * grid.dx - cx, j * grid.dy - cy);
        const double eb = 1.0 / (1.0 + std::exp((r - R) / xi));
        const double eg = 1.0 - eb;
        const double h = (eb * eb) / (eb * eb + eg * eg);
        solver.field(0).host(i, j) = eb;
        solver.field(1).host(i, j) = eg;
        solver.field(2).host(i, j) = (1.0 - h) * cg_m + h * cg_b;
        solver.field(3).host(i, j) = (1.0 - h) * cv_m + h * cv_b;
      }
    }
    const double dA = grid.dx * grid.dy;
    auto area = [&]() {
      double s = 0.0;
      for (std::size_t idx = 0; idx < solver.field(0).size(); ++idx) {
        s += solver.field(0).hostData()[idx];
      }
      return s * dA;
    };
    const double a0 = area();
    for (int step = 0; step < 10; ++step) solver.step();
    const double a1 = area();
    return a1 - a0;
  };

  const double dA_0 = measureBubbleDeltaArea(0.0);
  const double dA_gt = measureBubbleDeltaArea(q_gt);
  std::printf("  FG Gibbs-Thomson: q_gt=%.6e dA(0)=%.4e dA(q_gt)=%.4e ratio=%.3f\n",
              q_gt, dA_0, dA_gt, std::abs(dA_gt) / std::max(1e-300, std::abs(dA_0)));
  check("FG Gibbs-Thomson bubble shrinks at mu=0", dA_0 < 0.0);
  check("FG Gibbs-Thomson cancels capillary driving force",
        std::abs(dA_gt) < 0.25 * std::abs(dA_0));
}

int run() {
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 1) {
    std::fprintf(stderr, "test_p2_verification --thin-interface is serial (run with np=1)\n");
    return 2;
  }
  try {
    case1AnalyticConstants();
    case2SymmetricStefan();
    case3AsymmetricStefanConvergence();
    case4ShrinkingCircle();
    case5FissionGasBubble();
  } catch (const std::exception& e) {
    ++failures;
    std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
  }
  if (failures == 0) {
    std::printf("PASS: test_thin_interface_convergence\n");
  } else {
    std::fprintf(stderr, "FAIL: test_thin_interface_convergence: %d failure(s)\n",
                 failures);
  }
  return failures;
}

}  // namespace thin_interface_suite

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to Runtime::init; accepts `--spectral`, `--thin-interface`, and `--device`.
 * \param argv Forwarded to Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  bool run_spectral = false;
  bool run_thin = false;
  bool use_device = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--spectral") run_spectral = true;
    else if (arg == "--thin-interface") run_thin = true;
    else if (arg == "--device") use_device = true;
  }
  if (!run_spectral && !run_thin) {
    run_spectral = true;
  }

  alouette::Runtime::init(argc, argv);
  int failures = 0;
  if (run_spectral) {
    const auto exec = use_device ? alouette::ExecutionKind::Device
                                 : alouette::ExecutionKind::Host;
    failures += spectral_suite::run(exec);
  }
  if (run_thin) {
    failures += thin_interface_suite::run();
  }
  alouette::Runtime::finalize();
  return failures == 0 ? 0 : 1;
}
