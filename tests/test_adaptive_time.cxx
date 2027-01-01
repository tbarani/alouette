// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_adaptive_time.cxx
 * \brief Verification suite for AdaptiveTimeController, AdaptiveCoupling,
 *        FieldState v2 adaptive restart, and CLI adaptive execution.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Recipes.h"
#include "alouette/problems/Coupling.h"
#include "alouette/problems/SpectralEvolutionProblem.h"
#include "alouette/time/AdaptiveTimeController.h"
#include "alouette/time/ImexBdf2.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_gp_mms.h"
#include "free_energy_mms_ac.h"
#include "free_energy_mms_ch.h"
#include "free_energy_spinodal_ch.h"

#include <mpi.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi;

void requireAll(bool cond, const std::string& msg, MPI_Comm comm) {
  int local = cond ? 1 : 0;
  int global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_LAND, comm);
  if (global == 0) {
    throw std::runtime_error("test_adaptive_time: " + msg);
  }
}

double mmsSinSin(double x, double y, double t) {
  return std::exp(-t) * std::sin(x) * std::sin(y);
}

void writeField(alouette::Field<double>& f, const std::vector<double>& vals) {
  if (f.residency() == alouette::FieldResidency::Device) {
    auto edit = f.overwriteHost();
    std::copy(vals.begin(), vals.end(), edit.values().begin());
    edit.commit();
  } else {
    std::copy(vals.begin(), vals.end(), f.hostData());
  }
}

std::vector<double> readField(const alouette::Field<double>& f) {
  std::vector<double> vals(f.size(), 0.0);
  if (f.residency() == alouette::FieldResidency::Device) {
    auto lease = f.readHost();
    std::copy(lease.values().begin(), lease.values().end(), vals.begin());
  } else {
    std::copy_n(f.hostData(), f.size(), vals.begin());
  }
  return vals;
}

double globalL2(const alouette::Field<double>& a,
                const std::vector<double>& ref,
                const alouette::SpectralGrid& g, MPI_Comm comm) {
  const auto va = readField(a);
  double sq = 0.0;
  for (std::size_t i = 0; i < va.size(); ++i) {
    const double d = va[i] - ref[i];
    sq += d * d;
  }
  double gsq = 0.0;
  MPI_Allreduce(&sq, &gsq, 1, MPI_DOUBLE, MPI_SUM, comm);
  return std::sqrt(gsq * g.dx * g.dy * g.dz);
}

double globalMaxDiff(const alouette::Field<double>& a,
                     const alouette::Field<double>& b, MPI_Comm comm) {
  const auto va = readField(a);
  const auto vb = readField(b);
  double mx = 0.0;
  for (std::size_t i = 0; i < va.size(); ++i) {
    mx = std::max(mx, std::abs(va[i] - vb[i]));
  }
  double gmx = 0.0;
  MPI_Allreduce(&mx, &gmx, 1, MPI_DOUBLE, MPI_MAX, comm);
  return gmx;
}

void seedSpinodal(alouette::Field<double>& f, const alouette::SpectralGrid& g,
                  bool is_3d = false) {
  std::vector<double> vals(f.size(), 0.0);
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  for (int k = 0; k < nz; ++k) {
    const double z = (g.oz0 + k) * g.dz;
    for (int j = 0; j < ny; ++j) {
      const double y = (g.oy0 + j) * g.dy;
      for (int i = 0; i < nx; ++i) {
        const double x = (g.ox0 + i) * g.dx;
        const double v =
            is_3d ? 0.1 * (std::cos(x) * std::sin(y) + 0.5 * std::cos(2.0 * z))
                  : 0.15 * std::cos(x) * std::sin(y) + 0.05 * std::cos(2.0 * x + y);
        vals[(static_cast<std::size_t>(k) * ny + j) * nx + i] = v;
      }
    }
  }
  writeField(f, vals);
}

void seedSinSin(alouette::Field<double>& f, const alouette::SpectralGrid& g) {
  std::vector<double> vals(f.size(), 0.0);
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      const double x = (g.ox0 + i) * g.dx;
      const double y = (g.oy0 + j) * g.dy;
      vals[static_cast<std::size_t>(j) * f.extent(0) + i] = mmsSinSin(x, y, 0.0);
    }
  }
  writeField(f, vals);
}

std::vector<double> exactSinSin(const alouette::Field<double>& f,
                                const alouette::SpectralGrid& g, double t) {
  std::vector<double> vals(f.size(), 0.0);
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      const double x = (g.ox0 + i) * g.dx;
      const double y = (g.oy0 + j) * g.dy;
      vals[static_cast<std::size_t>(j) * f.extent(0) + i] = mmsSinSin(x, y, t);
    }
  }
  return vals;
}

void testEmbeddedErrorParityAndScaling(MPI_Comm comm, int rank,
                                       alouette::ExecutionKind exec) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::generated::FreeEnergy_spinodal_ch model;

  for (alouette::FftKind kind : {alouette::FftKind::R2C, alouette::FftKind::C2C}) {
    alouette::SpectralGrid grid(16, 16, kTwoPi, kTwoPi);
    alouette::ImexBdf2 imex(grid, model, 0.01, opaque, kind, exec);
    alouette::StabilizedSemiImplicit ssi(grid, model, 0.01, opaque, kind, exec);
    seedSpinodal(imex.field(0), imex.grid());
    seedSpinodal(ssi.field(0), ssi.grid());
    imex.step();
    ssi.step();
    const auto v1 = readField(imex.field(0));
    const auto v2 = readField(ssi.field(0));
    double sq = 0.0;
    for (std::size_t i = 0; i < v1.size(); ++i) {
      const double d = v1[i] - v2[i];
      sq += d * d;
    }
    double gsq = 0.0;
    MPI_Allreduce(&sq, &gsq, 1, MPI_DOUBLE, MPI_SUM, comm);
    const double rms = std::sqrt(gsq / (16.0 * 16.0));
    const double diff = std::abs(imex.lastFieldErrorRms()[0] - rms);
    if (rank == 0) {
      std::cout << "[Error parity " << (kind == alouette::FftKind::R2C ? "R2C" : "C2C")
                << "] diff=" << diff << "\n";
    }
    requireAll(diff <= 1e-13, "Embedded error RMS mismatch vs real-space diff", comm);
  }

  // O(h^2) scaling check on step 0 (ARS222 vs SSI).
  alouette::SpectralGrid grid(16, 16, kTwoPi, kTwoPi);
  alouette::ImexBdf2 e1(grid, model, 0.01, opaque, alouette::FftKind::R2C, exec);
  alouette::ImexBdf2 e2(grid, model, 0.005, opaque, alouette::FftKind::R2C, exec);
  seedSpinodal(e1.field(0), e1.grid());
  seedSpinodal(e2.field(0), e2.grid());
  e1.step();
  e2.step();
  const double ratio = e1.lastFieldErrorRms()[0] / e2.lastFieldErrorRms()[0];
  if (rank == 0) {
    std::cout << "[Error scaling] ratio(h/2)=" << ratio << "\n";
  }
  requireAll(ratio >= 3.6 && ratio <= 4.4,
             "Embedded error estimate should scale as O(h^2)", comm);

  // 3D parity check.
  alouette::SpectralGrid g3(16, 16, 16, kTwoPi, kTwoPi, kTwoPi);
  alouette::ImexBdf2 imex3(g3, model, 0.01, opaque, alouette::FftKind::R2C, exec);
  alouette::StabilizedSemiImplicit ssi3(g3, model, 0.01, opaque, alouette::FftKind::R2C, exec);
  seedSpinodal(imex3.field(0), imex3.grid(), true);
  seedSpinodal(ssi3.field(0), ssi3.grid(), true);
  imex3.step();
  ssi3.step();
  const auto v3a = readField(imex3.field(0));
  const auto v3b = readField(ssi3.field(0));
  double sq3 = 0.0;
  for (std::size_t i = 0; i < v3a.size(); ++i) {
    const double d = v3a[i] - v3b[i];
    sq3 += d * d;
  }
  double gsq3 = 0.0;
  MPI_Allreduce(&sq3, &gsq3, 1, MPI_DOUBLE, MPI_SUM, comm);
  const double rms3 = std::sqrt(gsq3 / (16.0 * 16.0 * 16.0));
  requireAll(std::abs(imex3.lastFieldErrorRms()[0] - rms3) <= 1e-13,
             "3D embedded error RMS mismatch", comm);
}

void testToleranceConvergence(MPI_Comm comm, int rank,
                              alouette::ExecutionKind exec) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::generated::FreeEnergy_mms_ch ch_model;
  constexpr double kT = 0.2;
  const std::vector<double> rtols = {1e-2, 1e-3, 1e-4, 1e-5};
  double prev_err = 1e9;
  for (double rtol : rtols) {
    alouette::SpectralGrid grid(32, 32, kTwoPi, kTwoPi);
    alouette::ImexBdf2 solver(grid, ch_model, 0.005, opaque,
                              alouette::FftKind::R2C, exec);
    seedSinSin(solver.field(0), solver.grid());
    alouette::AdaptiveTimeOptions opts;
    opts.rtol = rtol;
    opts.atol = rtol * 1e-2;
    opts.dt_min = 1e-6;
    opts.dt_max = 0.05;
    alouette::AdaptiveTimeController ctrl(opts);
    const auto rep = ctrl.advanceTo(solver, kT);
    const double err =
        globalL2(solver.field(0), exactSinSin(solver.field(0), solver.grid(), kT),
                 solver.grid(), comm);
    if (rank == 0) {
      std::cout << "[Tol sweep CH rtol=" << rtol << "] steps=" << rep.accepted_steps
                << " rej=" << rep.rejected_steps << " L2=" << err << "\n";
    }
    requireAll(std::abs(solver.time() - kT) <= 1e-14,
               "Adaptive advanceTo did not land cleanly on t_end", comm);
    requireAll(err < prev_err, "Error should decrease monotonically with rtol", comm);
    prev_err = err;
  }
}

void testWorkPrecisionSpinodal(MPI_Comm comm, int rank,
                               alouette::ExecutionKind exec) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::generated::FreeEnergy_spinodal_ch model;
  constexpr double kT = 20.0;
  alouette::SpectralGrid grid(32, 32, kTwoPi, kTwoPi);

  // Fine reference solution.
  alouette::ImexBdf2 ref(grid, model, 0.01, opaque, alouette::FftKind::R2C, exec);
  seedSpinodal(ref.field(0), ref.grid());
  for (int s = 0; s < 2000; ++s) {
    ref.step();
  }
  const auto ref_vals = readField(ref.field(0));

  // Adaptive ImexBdf2.
  alouette::ImexBdf2 adap(grid, model, 0.02, opaque, alouette::FftKind::R2C, exec);
  seedSpinodal(adap.field(0), adap.grid());
  alouette::AdaptiveTimeOptions opts;
  opts.rtol = 5e-3;
  opts.atol = 5e-5;
  opts.dt_min = 1e-4;
  opts.dt_max = 5.0;
  alouette::AdaptiveTimeController ctrl(opts);
  const auto rep = ctrl.advanceTo(adap, kT);
  const double adap_err = globalL2(adap.field(0), ref_vals, adap.grid(), comm);

  // Fixed-step SSI at matched step count.
  const double ssi_dt = kT / static_cast<double>(rep.accepted_steps);
  alouette::StabilizedSemiImplicit ssi(grid, model, ssi_dt, opaque,
                                       alouette::FftKind::R2C, exec);
  seedSpinodal(ssi.field(0), ssi.grid());
  for (long s = 0; s < rep.accepted_steps; ++s) {
    ssi.step();
  }
  const double ssi_err = globalL2(ssi.field(0), ref_vals, ssi.grid(), comm);

  if (rank == 0) {
    std::cout << "[Work-precision spinodal T=20] adaptive ImexBdf2: steps="
              << rep.accepted_steps << " rej=" << rep.rejected_steps
              << " dt=[" << rep.dt_min_used << ", " << rep.dt_max_used
              << "] L2=" << adap_err << " | fixed SSI (same steps): L2="
              << ssi_err << "\n";
  }
  requireAll(rep.dt_max_used > 3.0 * rep.dt_min_used,
             "Adaptive dt should grow significantly during spinodal coarsening",
             comm);
  requireAll(adap_err <= 5e-3,
             "Adaptive spinodal error exceeded 5e-3", comm);
  requireAll(adap_err < ssi_err,
             "Adaptive ImexBdf2 should outperform fixed SSI at same step count",
             comm);
}

void testRejectionRollbackAndFallback(MPI_Comm comm, int rank,
                                      alouette::ExecutionKind exec) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::generated::FreeEnergy_spinodal_ch sp_model;
  alouette::SpectralGrid grid(32, 32, kTwoPi, kTwoPi);

  // Start with oversized dt_init = 5.0; verify rejection & clean recovery.
  alouette::ImexBdf2 bad_start(grid, sp_model, 5.0, opaque,
                               alouette::FftKind::R2C, exec);
  seedSpinodal(bad_start.field(0), bad_start.grid());
  alouette::AdaptiveTimeOptions opts;
  opts.rtol = 1e-2;
  opts.atol = 1e-4;
  opts.dt_min = 1e-5;
  opts.dt_max = 10.0;
  alouette::AdaptiveTimeController ctrl(opts);
  const auto rep = ctrl.advanceTo(bad_start, 0.5);
  if (rank == 0) {
    std::cout << "[Oversized dt=5.0 recovery] steps=" << rep.accepted_steps
              << " rej=" << rep.rejected_steps << " dt_min=" << rep.dt_min_used
              << "\n";
  }
  requireAll(rep.rejected_steps > 0 && std::abs(bad_start.time() - 0.5) <= 1e-14,
             "Controller should reject oversized dt and recover cleanly", comm);

  // Exhaustion throws cleanly without mutating live state.
  alouette::ImexBdf2 stuck(grid, sp_model, 5.0, opaque, alouette::FftKind::R2C, exec);
  seedSpinodal(stuck.field(0), stuck.grid());
  const auto before = readField(stuck.field(0));
  alouette::AdaptiveTimeOptions tight;
  tight.rtol = 1e-12;
  tight.atol = 1e-14;
  tight.dt_min = 1.0;
  tight.dt_max = 5.0;
  tight.max_rejections = 2;
  alouette::AdaptiveTimeController stuck_ctrl(tight);
  bool threw = false;
  try {
    (void)stuck_ctrl.stepAdaptive(stuck);
  } catch (const std::exception&) {
    threw = true;
  }
  requireAll(threw, "AdaptiveTimeController must throw on rejection exhaustion", comm);
  const auto after = readField(stuck.field(0));
  double max_diff = 0.0;
  for (std::size_t i = 0; i < before.size(); ++i) {
    max_diff = std::max(max_diff, std::abs(before[i] - after[i]));
  }
  requireAll(max_diff == 0.0 && stuck.time() == 0.0,
             "Failed adaptive step must leave live state and clock untouched", comm);

  // Fallback step-doubling on base StabilizedSemiImplicit.
  alouette::generated::FreeEnergy_mms_ac ac_model;
  alouette::StabilizedSemiImplicit ssi(grid, ac_model, 0.01, opaque,
                                       alouette::FftKind::R2C, exec);
  seedSinSin(ssi.field(0), ssi.grid());
  alouette::AdaptiveTimeOptions ssi_opts;
  ssi_opts.rtol = 1e-3;
  ssi_opts.atol = 1e-5;
  ssi_opts.dt_min = 1e-5;
  ssi_opts.dt_max = 0.05;
  alouette::AdaptiveTimeController ssi_ctrl(ssi_opts);
  const auto ssi_rep = ssi_ctrl.advanceTo(ssi, 0.1);
  requireAll(ssi_rep.accepted_steps > 0 && std::abs(ssi.time() - 0.1) <= 1e-14,
             "SSI fallback step-doubling adaptive control failed", comm);
}

void testAdaptiveCouplingAndFieldStateRestart(MPI_Comm comm, int rank,
                                              alouette::ExecutionKind exec,
                                              const std::string& cli_path) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::SpectralGrid grid(16, 16, kTwoPi, kTwoPi);
  alouette::EquationSystem system("spinodal_adaptive");
  system.addField("phi", alouette::FieldLayout::Conserved, 0.0, 0.125);
  system.addBulkEnergy(alouette::doubleWellSymmetric("f_phi", "phi", 1.0));
  system.addEquation(alouette::cahnHilliard("phi", 1.0, 0.125, "f_phi"));
  const auto model =
      std::make_shared<alouette::SpectralModel>(alouette::resolve(system));

  auto make_state = [&]() {
    int np = 1;
    MPI_Comm_size(comm, &np);
    alouette::SpectralGrid probe_grid = grid;
    alouette::StabilizedSemiImplicit probe(probe_grid, *model, 0.01, opaque,
                                           alouette::FftKind::R2C, exec);
    const auto& g = probe.grid();
    const auto shape = probe.localShape();
    auto state = std::make_unique<alouette::FieldState>(
        grid, exec, shape[0], shape[1], shape[2], g.ox0, g.oy0, g.oz0);
    state->addField("phi", true);
    seedSpinodal(state->current("phi"), g);
    state->previous("phi").copyFrom(state->current("phi"));
    return std::make_pair(std::move(state), g);
  };

  alouette::AdaptiveTimeOptions opts;
  opts.rtol = 1e-2;
  opts.atol = 1e-4;
  opts.dt_min = 1e-5;
  opts.dt_max = 1.0;

  // StaggeredCoupling + AdaptiveCoupling + mid-run FieldState v2 restart.
  const std::filesystem::path scratch =
      std::filesystem::temp_directory_path() /
      ("alouette_adaptive_coupling_" +
       std::string(exec == alouette::ExecutionKind::Device ? "gpu" : "host"));
  if (rank == 0) std::filesystem::create_directories(scratch);
  MPI_Barrier(comm);
  const std::string ckpt = (scratch / "imex_fs_v2.h5").string();

  auto [cont_state, g] = make_state();
  alouette::SpectralEvolutionProblem cont_prob("ch", grid, exec, opaque);
  cont_prob.setModel(model, {"phi"});
  cont_prob.setTimeIntegrator("ImexBdf2");
  alouette::StaggeredCoupling cont_cpl(opaque);
  cont_cpl.addProblem(cont_prob);
  cont_cpl.initialize(*cont_state);
  double t_cont = 0.0;
  alouette::AdaptiveCoupling cont_adap(opts);
  const auto cont_rep =
      cont_adap.advanceTo(cont_cpl, *cont_state, t_cont, 0.25, 0.02);
  requireAll(cont_rep.accepted_steps >= 2 && std::abs(t_cont - 0.25) <= 1e-14,
             "AdaptiveCoupling staggered run failed", comm);

  // Split at step 2, save FieldState v2 checkpoint, reload into fresh problem.
  auto [p1_state, g1] = make_state();
  alouette::SpectralEvolutionProblem p1_prob("ch", grid, exec, opaque);
  p1_prob.setModel(model, {"phi"});
  p1_prob.setTimeIntegrator("ImexBdf2");
  alouette::StaggeredCoupling p1_cpl(opaque);
  p1_cpl.addProblem(p1_prob);
  p1_cpl.initialize(*p1_state);
  double t_split = 0.0;
  alouette::AdaptiveCoupling p1_adap(opts);
  p1_adap.controller().reset(0.02);
  const auto r1 = p1_adap.stepAdaptive(p1_cpl, *p1_state, t_split);
  const auto r2 = p1_adap.stepAdaptive(p1_cpl, *p1_state, t_split);
  (void)r1;
  (void)r2;
  p1_prob.saveStateCheckpoint(ckpt, *p1_state);

  auto [p2_state, g2] = make_state();
  alouette::SpectralEvolutionProblem p2_prob("ch", grid, exec, opaque);
  p2_prob.setModel(model, {"phi"});
  p2_prob.setTimeIntegrator("ImexBdf2");
  p2_prob.loadStateCheckpoint(ckpt, *p2_state);
  alouette::StaggeredCoupling p2_cpl(opaque);
  p2_cpl.addProblem(p2_prob);
  double t_rest = p2_prob.acceptedTime();
  alouette::AdaptiveCoupling p2_adap(opts);
  // Seed the exact next dt to match the uninterrupted run step-for-step.
  (void)p2_adap.advanceTo(p2_cpl, *p2_state, t_rest, 0.25,
                          p1_adap.controller().currentDt());
  // Compare against continuous run at t_end = 0.25 (tolerance bounded by rtol).
  const double end_diff =
      globalMaxDiff(p2_state->current("phi"), cont_state->current("phi"), comm);
  if (rank == 0) {
    std::cout << "[FieldState v2 adaptive restart] end_diff=" << end_diff << "\n";
  }
  requireAll(end_diff <= 1e-3,
             "FieldState v2 adaptive restart diverged unexpectedly", comm);

  // PicardCoupling + AdaptiveCoupling smoke check.
  auto [pic_state, gp] = make_state();
  alouette::SpectralEvolutionProblem pic_prob("ch", grid, exec, opaque);
  pic_prob.setModel(model, {"phi"});
  pic_prob.setTimeIntegrator("ImexBdf2");
  alouette::PicardCoupling pic_cpl(opaque, 4, 1e-6);
  pic_cpl.addProblem(pic_prob);
  pic_cpl.initialize(*pic_state);
  double t_pic = 0.0;
  alouette::AdaptiveCoupling pic_adap(opts);
  const auto pic_rep =
      pic_adap.advanceTo(pic_cpl, *pic_state, t_pic, 0.1, 0.02);
  requireAll(pic_rep.accepted_steps > 0 && std::abs(t_pic - 0.1) <= 1e-14,
             "AdaptiveCoupling with PicardCoupling failed", comm);

  // CLI `alouette run` adaptive smoke check (np=1 Host only).
  int np = 1;
  MPI_Comm_size(comm, &np);
  if (rank == 0 && np == 1 && exec == alouette::ExecutionKind::Host &&
      !cli_path.empty()) {
    const std::filesystem::path cfg_path = scratch / "adaptive_run.json";
    const std::filesystem::path out_dir = scratch / "cli_out";
    nlohmann::json cfg = {
        {"name", "adaptive_smoke"},
        {"domain", {{"kind", "periodic"}, {"nx", 16}, {"ny", 16}, {"nz", 1}, {"lx", kTwoPi}, {"ly", kTwoPi}}},
        {"fields", {{"phi", {{"history", true}, {"initialCondition", {{"kind", "expr"}, {"formula", "0.1*cos(x)*sin(y)"}}}}}}},
        {"problems", nlohmann::json::array({
            {{"name", "ch"},
             {"kind", "spectral_evolution"},
             {"scheme", "ImexBdf2"},
             {"model", {{"equationSystem", {
                 {"version", 1},
                 {"name", "spinodal_ch_cli"},
                 {"fields", nlohmann::json::array({
                     {{"name", "phi"}, {"role", "evolved"}, {"layout", "conserved"}}
                 })},
                 {"equations", nlohmann::json::array({
                     {{"target", "phi"}, {"timeCoefficient", 1.0}, {"rhs", nlohmann::json::array({
                         {{"kind", "cahn_hilliard"}, {"mobility", 1.0}, {"kappa", 0.125},
                          {"bulkLaw", {{"kind", "symmetric_double_well"}, {"scale", 1.0}}}}
                     })}}
                 })}
             }}}}}
        })},
        {"coupling", {
            {"scheme", "staggered"},
            {"dt", 0.01},
            {"tEnd", 0.1},
            {"adaptive", {{"rtol", 1e-2}, {"atol", 1e-4}, {"dtMin", 1e-5}, {"dtMax", 0.05}}}
        }},
        {"outputs", {{"dir", out_dir.string()}}}
    };
    {
      std::ofstream ofs(cfg_path);
      ofs << cfg.dump(2) << "\n";
    }
    const std::string dry_cmd = cli_path + " run " + cfg_path.string() + " --dry-run > /dev/null 2>&1";
    const int dry_rc = std::system(dry_cmd.c_str());
    if (dry_rc != 0) {
      throw std::runtime_error("CLI adaptive --dry-run failed");
    }
    const std::string run_cmd = cli_path + " run " + cfg_path.string() + " > /dev/null 2>&1";
    const int run_rc = std::system(run_cmd.c_str());
    if (run_rc != 0) {
      throw std::runtime_error("CLI adaptive run failed");
    }
    std::ifstream ifs(out_dir / "runManifest.json");
    const auto manifest = nlohmann::json::parse(ifs);
    if (manifest.at("status") != "completed" ||
        manifest.at("coupling").at("adaptive").at("accepted_steps").get<long>() <= 0 ||
        std::abs(manifest.at("final_time").get<double>() - 0.1) > 1e-14) {
      throw std::runtime_error("CLI adaptive runManifest check failed");
    }
    std::cout << "[CLI adaptive] accepted_steps="
              << manifest.at("coupling").at("adaptive").at("accepted_steps").get<long>()
              << "\n";
  }

  MPI_Barrier(comm);
  if (rank == 0) {
    std::error_code ec;
    std::filesystem::remove_all(scratch, ec);
  }
}

}  // namespace

/**
 * \brief Entry point for the adaptive timestep control verification suite.
 * \param argc Argument count.
 * \param argv Argument vector (`--device` enables CUDA, `--cli <path>` runs CLI smoke).
 * \return 0 on pass, non-zero on failure.
 */
int main(int argc, char** argv) {
  bool use_device = false;
  std::string cli_path;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--device") {
      use_device = true;
    } else if (arg == "--cli" && i + 1 < argc) {
      cli_path = argv[++i];
    }
  }
  alouette::Runtime::init(argc, argv);
  MPI_Comm comm = MPI_COMM_WORLD;
  int rank = 0;
  MPI_Comm_rank(comm, &rank);

  int rc = 0;
  try {
    const auto exec =
        use_device ? alouette::ExecutionKind::Device : alouette::ExecutionKind::Host;
    testEmbeddedErrorParityAndScaling(comm, rank, exec);
    testToleranceConvergence(comm, rank, exec);
    testWorkPrecisionSpinodal(comm, rank, exec);
    testRejectionRollbackAndFallback(comm, rank, exec);
    testAdaptiveCouplingAndFieldStateRestart(comm, rank, exec, cli_path);
    if (rank == 0) {
      std::cout << "PASS test_adaptive_time"
                << (use_device ? " (--device)" : "") << "\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "FAIL rank " << rank << ": " << e.what() << "\n";
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
