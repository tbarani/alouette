// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_p5_restart_completeness.cxx
 * \brief P5.2 tests for FieldState v2 versioning, geometry/finiteness checks,
 *        exact assembled ABM continuation, and HomogenizationProblem stepCount.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Coefficient.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Recipes.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/physics/PhysicsPlugin.h"
#include "alouette/problems/Coupling.h"
#include "alouette/problems/HomogenizationProblem.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

#include <hdf5.h>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_p5_restart_completeness: " + msg);
  }
}

void requireAll(bool cond, MPI_Comm comm, const std::string& msg) {
  int local = cond ? 1 : 0;
  int global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_LAND, comm);
  if (global == 0) {
    throw std::runtime_error("test_p5_restart_completeness: " + msg);
  }
}

bool fieldsBitEqual(const alouette::Field<double>& a,
                    const alouette::Field<double>& b) {
  return a.shape3() == b.shape3() &&
         std::memcmp(a.hostData(), b.hostData(),
                     a.size() * sizeof(double)) == 0;
}

double maxFieldDiff(const alouette::Field<double>& a,
                    const alouette::Field<double>& b, MPI_Comm comm) {
  require(a.shape3() == b.shape3(), "maxFieldDiff shape mismatch");
  double local_max = 0.0;
  const double* pa = a.hostData();
  const double* pb = b.hostData();
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = std::fabs(pa[i] - pb[i]);
    if (!std::isfinite(d)) {
      local_max = std::numeric_limits<double>::infinity();
      break;
    }
    local_max = std::max(local_max, d);
  }
  double global_max = 0.0;
  MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, comm);
  return global_max;
}

alouette::FieldState makePeriodicState(const alouette::SpectralGrid& grid,
                                       void* opaque_comm) {
  auto fft = alouette::makeHeffteBackend(alouette::FftKind::R2C, grid.Nx,
                                         grid.Ny, grid.Nz, opaque_comm);
  const auto lo = fft->inboxLow();
  const auto hi = fft->inboxHigh();
  return alouette::FieldState(grid, alouette::ExecutionKind::Host,
                              hi[0] - lo[0] + 1, hi[1] - lo[1] + 1,
                              hi[2] - lo[2] + 1, lo[0], lo[1], lo[2]);
}

void writeIntAttr(hid_t file, const char* name, int value) {
  if (H5Aexists(file, name) > 0) {
    require(H5Adelete(file, name) >= 0, std::string("H5Adelete ") + name);
  }
  const hid_t space = H5Screate(H5S_SCALAR);
  require(space >= 0, "H5Screate scalar");
  const hid_t attr =
      H5Acreate2(file, name, H5T_NATIVE_INT, space, H5P_DEFAULT, H5P_DEFAULT);
  require(attr >= 0, std::string("H5Acreate2 ") + name);
  require(H5Awrite(attr, H5T_NATIVE_INT, &value) >= 0,
          std::string("H5Awrite ") + name);
  H5Aclose(attr);
  H5Sclose(space);
}

void injectNanIntoDataset(const std::string& path, const char* dset_path) {
  const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
  require(file >= 0, "H5Fopen rdwr for NaN injection: " + path);
  const hid_t dset = H5Dopen2(file, dset_path, H5P_DEFAULT);
  require(dset >= 0, std::string("H5Dopen2 ") + dset_path);
  const hid_t fspace = H5Dget_space(dset);
  const hsize_t start[3] = {0, 0, 0};
  const hsize_t count[3] = {1, 1, 1};
  require(H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, nullptr, count,
                              nullptr) >= 0,
          "H5Sselect_hyperslab");
  const hid_t mspace = H5Screate_simple(3, count, nullptr);
  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  require(H5Dwrite(dset, H5T_NATIVE_DOUBLE, mspace, fspace, H5P_DEFAULT,
                   &nan_val) >= 0,
          "H5Dwrite NaN");
  H5Sclose(mspace);
  H5Sclose(fspace);
  H5Dclose(dset);
  H5Fclose(file);
}

void copyFileRank0(const std::string& src, const std::string& dst, int rank,
                   MPI_Comm comm) {
  if (rank == 0) {
    std::filesystem::copy_file(
        src, dst, std::filesystem::copy_options::overwrite_existing);
  }
  MPI_Barrier(comm);
}

// Test 1: FieldState v2 metadata, centering/origin refusals, format_version
// refusals, NaN finiteness refusal, and v1 backward compatibility.
void testFieldStateV2AndV1Compat(const std::string& tmp_dir, int rank,
                                  MPI_Comm comm, void* opaque_comm) {
  const alouette::SpectralGrid pgrid(8, 8, 2.0, 2.0);
  alouette::FieldState pstate = makePeriodicState(pgrid, opaque_comm);
  pstate.addField("phi", true);
  pstate.addField("c", true);
  pstate.initializeField("phi", alouette::ConstantCoefficient(0.25), 0.0);
  pstate.initializeField("c", alouette::ConstantCoefficient(0.75), 0.0);
  pstate.update();
  pstate.initializeField("phi", alouette::ConstantCoefficient(0.5), 0.1);
  pstate.initializeField("c", alouette::ConstantCoefficient(1.0), 0.1);

  const std::string v2_path = tmp_dir + "/p_v2.h5";
  alouette::saveFieldStateH5(v2_path, pstate, 0.1, 0.05, {}, opaque_comm);

  // Positive v2 check.
  alouette::FieldState loaded = makePeriodicState(pgrid, opaque_comm);
  loaded.addField("phi", true);
  loaded.addField("c", true);
  const auto info =
      alouette::loadFieldStateH5(v2_path, loaded, opaque_comm);
  requireAll(info.format_version == 2 && !info.cell_centered &&
                 info.x_origin == 0.0 && info.y_origin == 0.0 &&
                 info.z_origin == 0.0 && info.abm_hist_len == 0 &&
                 info.abm_hist_fields == 0 &&
                 fieldsBitEqual(loaded.current("phi"), pstate.current("phi")) &&
                 fieldsBitEqual(loaded.previous("c"), pstate.previous("c")),
             comm, "v2 periodic round-trip metadata and fields");

  // Refusal: periodic v2 loaded into cell-centered BoundaryGrid of same dims.
  {
    const alouette::core::BoundaryGrid bgrid(8, 8, 2.0, 2.0, opaque_comm);
    alouette::FieldState bstate(bgrid, alouette::ExecutionKind::Host);
    bstate.addField("phi", true);
    bstate.addField("c", true);
    bstate.initializeField("phi", alouette::ConstantCoefficient(-3.0), 0.0);
    bstate.initializeField("c", alouette::ConstantCoefficient(-4.0), 0.0);
    bstate.update();
    bool refused = false;
    try {
      (void)alouette::loadFieldStateH5(v2_path, bstate, opaque_comm);
    } catch (const std::runtime_error& e) {
      refused = std::string(e.what()).find("cell_centered") != std::string::npos;
    }
    requireAll(refused, comm, "periodic->cell_centered mismatch refused");
  }

  // Refusal: BoundaryGrid origin mismatch (0.5, 0.25) vs (0.0, 0.0).
  {
    const alouette::core::BoundaryGrid b_src(8, 8, 2.0, 2.0, opaque_comm, 0.5,
                                             0.25);
    const alouette::core::BoundaryGrid b_dst(8, 8, 2.0, 2.0, opaque_comm, 0.0,
                                             0.0);
    alouette::FieldState s_src(b_src, alouette::ExecutionKind::Host);
    alouette::FieldState s_dst(b_dst, alouette::ExecutionKind::Host);
    s_src.addField("phi", true);
    s_dst.addField("phi", true);
    s_src.initializeField("phi", alouette::ConstantCoefficient(1.0), 0.0);
    s_dst.initializeField("phi", alouette::ConstantCoefficient(2.0), 0.0);
    const std::string origin_path = tmp_dir + "/b_origin.h5";
    alouette::saveFieldStateH5(origin_path, s_src, 0.0, 0.1, {}, opaque_comm);
    bool refused = false;
    try {
      (void)alouette::loadFieldStateH5(origin_path, s_dst, opaque_comm);
    } catch (const std::runtime_error& e) {
      refused = std::string(e.what()).find("origin") != std::string::npos;
    }
    requireAll(refused, comm, "BoundaryGrid origin mismatch refused");
  }

  // Refusal: format_version 0 and 99 leave destination byte-identical.
  for (int bad_ver : {0, 99}) {
    const std::string bad_path =
        tmp_dir + "/bad_ver_" + std::to_string(bad_ver) + ".h5";
    copyFileRank0(v2_path, bad_path, rank, comm);
    if (rank == 0) {
      const hid_t f = H5Fopen(bad_path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
      require(f >= 0, "open bad_ver");
      writeIntAttr(f, "format_version", bad_ver);
      H5Fclose(f);
    }
    MPI_Barrier(comm);
    alouette::FieldState snap = makePeriodicState(pgrid, opaque_comm);
    snap.addField("phi", true);
    snap.addField("c", true);
    snap.initializeField("phi", alouette::ConstantCoefficient(-9.0), 0.0);
    snap.initializeField("c", alouette::ConstantCoefficient(-8.0), 0.0);
    snap.update();
    alouette::FieldState target = makePeriodicState(pgrid, opaque_comm);
    target.addField("phi", true);
    target.addField("c", true);
    target.current("phi").copyFrom(snap.current("phi"));
    target.previous("phi").copyFrom(snap.previous("phi"));
    target.current("c").copyFrom(snap.current("c"));
    target.previous("c").copyFrom(snap.previous("c"));
    bool refused = false;
    try {
      (void)alouette::loadFieldStateH5(bad_path, target, opaque_comm);
    } catch (const std::runtime_error& e) {
      refused = std::string(e.what()).find("unsupported checkpoint format version") !=
                std::string::npos;
    }
    requireAll(refused &&
                   fieldsBitEqual(target.current("phi"), snap.current("phi")) &&
                   fieldsBitEqual(target.previous("c"), snap.previous("c")),
               comm, "unsupported format_version refused without mutation");
  }

  // Refusal: NaN in late dataset previous/c leaves all fields untouched.
  {
    const std::string nan_path = tmp_dir + "/late_nan.h5";
    copyFileRank0(v2_path, nan_path, rank, comm);
    if (rank == 0) {
      injectNanIntoDataset(nan_path, "previous/c");
    }
    MPI_Barrier(comm);
    alouette::FieldState target = makePeriodicState(pgrid, opaque_comm);
    target.addField("phi", true);
    target.addField("c", true);
    target.initializeField("phi", alouette::ConstantCoefficient(-1.0), 0.0);
    target.initializeField("c", alouette::ConstantCoefficient(-2.0), 0.0);
    target.update();
    alouette::Field<double> orig_phi("orig_phi", target.localShape()[0],
                                     target.localShape()[1],
                                     target.localShape()[2]);
    orig_phi.copyFrom(target.current("phi"));
    bool refused = false;
    try {
      (void)alouette::loadFieldStateH5(nan_path, target, opaque_comm);
    } catch (const std::runtime_error& e) {
      refused = std::string(e.what()).find("non-finite") != std::string::npos;
    }
    requireAll(refused && fieldsBitEqual(target.current("phi"), orig_phi), comm,
               "late NaN refused without mutating earlier fields");
  }

  // Positive v1 backward compatibility: strip v2 attrs and set version=1.
  {
    const std::string v1_path = tmp_dir + "/legacy_v1.h5";
    copyFileRank0(v2_path, v1_path, rank, comm);
    if (rank == 0) {
      const hid_t f = H5Fopen(v1_path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
      require(f >= 0, "open legacy_v1");
      writeIntAttr(f, "format_version", 1);
      for (const char* attr : {"cell_centered", "x_origin", "y_origin",
                               "z_origin", "abm_hist_len", "abm_last_h",
                               "abm_hist_fields"}) {
        if (H5Aexists(f, attr) > 0) {
          require(H5Adelete(f, attr) >= 0, std::string("delete ") + attr);
        }
      }
      H5Fclose(f);
    }
    MPI_Barrier(comm);
    alouette::FieldState v1_target = makePeriodicState(pgrid, opaque_comm);
    v1_target.addField("phi", true);
    v1_target.addField("c", true);
    const auto v1_info =
        alouette::loadFieldStateH5(v1_path, v1_target, opaque_comm);
    requireAll(v1_info.format_version == 1 && v1_info.abm_hist_len == 0 &&
                   fieldsBitEqual(v1_target.current("phi"),
                                  pstate.current("phi")) &&
                   fieldsBitEqual(v1_target.previous("c"),
                                  pstate.previous("c")),
               comm, "v1 backward-compatible load succeeded");
  }
}

struct AbmFixture {
  std::shared_ptr<alouette::SpectralModel> model;
  alouette::SpectralEvolutionProblem problem;
  std::unique_ptr<alouette::FieldState> state;

  AbmFixture(const alouette::SpectralGrid& grid, double dt, int order,
             int correctors, int substeps, std::string rate, void* opaque_comm)
      : model([&]() {
          alouette::EquationSystem sys("p52_abm_eq");
          sys.addField("u", alouette::FieldLayout::Conserved);
          sys.addInput("T", alouette::FieldLayout::Nonconserved);
          sys.addEquation(
              alouette::reactionDiffusion("u", 0.5, 0.25, std::move(rate)));
          return alouette::assembleSpectral(sys);
        }()),
        problem("abm_prob", grid, alouette::ExecutionKind::Host, opaque_comm) {
    problem.setModel(model, {"u", "T"});
    alouette::Parameters ip;
    ip.set("dt", dt);
    ip.set("order", order);
    ip.set("correctors", correctors);
    ip.set("substeps", substeps);
    ip.set("fft", "r2c");
    problem.setTimeIntegrator("AdamsBashforthMoulton", ip);
    state = std::make_unique<alouette::FieldState>(
        makePeriodicState(grid, opaque_comm));
    state->addField("u", true);
    state->addField("T", false);
    const auto& g = state->geometry();
    alouette::Field<double> u_ic("u_ic", g.local_nx, g.local_ny, g.local_nz);
    alouette::Field<double> t_ic("t_ic", g.local_nx, g.local_ny, g.local_nz);
    for (int k = 0; k < g.local_nz; ++k) {
      const double z = kTwoPi * (g.oz0 + k) / g.nz;
      for (int j = 0; j < g.local_ny; ++j) {
        const double y = kTwoPi * (g.oy0 + j) / g.ny;
        for (int i = 0; i < g.local_nx; ++i) {
          const double x = kTwoPi * (g.ox0 + i) / g.nx;
          u_ic.host(i, j, k) = 0.3 + 0.1 * std::cos(x) * std::sin(y) *
                                         (g.nz > 1 ? std::cos(z) : 1.0);
          t_ic.host(i, j, k) = 0.2 + 0.05 * std::sin(x);
        }
      }
    }
    state->current("u").copyFrom(u_ic);
    state->current("T").copyFrom(t_ic);
    state->update();
    problem.initialize(*state);
  }
};

// Test 2: Exact assembled ABM continuation in 2D and 3D (split at step 0 and step 3).
void testAssembledAbmContinuation(bool three_d, const std::string& tmp_dir,
                                  MPI_Comm comm, void* opaque_comm) {
  constexpr double kDt = 0.05;
  const alouette::SpectralGrid grid =
      three_d ? alouette::SpectralGrid(8, 8, 8, 4.0, 4.0, 4.0)
              : alouette::SpectralGrid(16, 16, 4.0, 4.0);
  const std::string tag = three_d ? "3d" : "2d";

  for (int split_step : {0, 3}) {
    AbmFixture clean(grid, kDt, 3, 1, 2, "T - u*u", opaque_comm);
    AbmFixture split(grid, kDt, 3, 1, 2, "T - u*u", opaque_comm);
    double t = 0.0;
    for (int s = 0; s < split_step; ++s) {
      clean.problem.solve(*clean.state, t, kDt);
      split.problem.solve(*split.state, t, kDt);
      t += kDt;
      clean.state->update();
      split.state->update();
    }
    const std::string ckpt =
        tmp_dir + "/abm_" + tag + "_s" + std::to_string(split_step) + ".h5";
    split.problem.saveStateCheckpoint(ckpt, *split.state);

    AbmFixture resumed(grid, kDt, 3, 1, 2, "T - u*u", opaque_comm);
    resumed.problem.loadStateCheckpoint(ckpt, *resumed.state);
    for (int s = split_step; s < 6; ++s) {
      clean.problem.solve(*clean.state, t, kDt);
      resumed.problem.solve(*resumed.state, t, kDt);
      t += kDt;
      clean.state->update();
      resumed.state->update();
    }
    requireAll(maxFieldDiff(resumed.state->current("u"),
                            clean.state->current("u"), comm) <= 1e-12 &&
                   maxFieldDiff(resumed.state->previous("u"),
                                clean.state->previous("u"), comm) <= 1e-12 &&
                   std::fabs(resumed.problem.solver().time() - t) <= 1e-15,
               comm, "ABM " + tag + " split=" + std::to_string(split_step));
  }
}

// Test 3: ABM negative controls with zero mutation (including live history!).
void testAssembledAbmNegativeControls(const std::string& tmp_dir, int rank,
                                      MPI_Comm comm, void* opaque_comm) {
  constexpr double kDt = 0.05;
  const alouette::SpectralGrid grid(12, 12, 4.0, 4.0);
  const std::string ckpt = tmp_dir + "/abm_ref.h5";

  AbmFixture src(grid, kDt, 3, 1, 2, "T - u*u", opaque_comm);
  double ts = 0.0;
  for (int s = 0; s < 3; ++s) {
    src.problem.solve(*src.state, ts, kDt);
    ts += kDt;
    src.state->update();
  }
  src.problem.saveStateCheckpoint(ckpt, *src.state);

  // Legacy (non-assembled) ABM refusal.
  {
    alouette::SpectralEvolutionProblem legacy("leg", grid,
                                              alouette::ExecutionKind::Host,
                                              opaque_comm);
    legacy.setModel(
        std::shared_ptr<alouette::Model>(alouette::makePhysics("spinodal_ch")),
        {"u"});
    alouette::Parameters lp;
    lp.set("dt", kDt);
    lp.set("order", 3);
    legacy.setTimeIntegrator("AdamsBashforthMoulton", lp);
    auto ls = makePeriodicState(grid, opaque_comm);
    ls.addField("u", true);
    ls.initializeField("u", alouette::ConstantCoefficient(0.1), 0.0);
    bool save_threw = false;
    bool load_threw = false;
    try {
      legacy.saveStateCheckpoint(tmp_dir + "/leg.h5", ls);
    } catch (const std::exception& e) {
      save_threw =
          std::string(e.what()).find("legacy models") != std::string::npos;
    }
    try {
      legacy.loadStateCheckpoint(ckpt, ls);
    } catch (const std::exception& e) {
      load_threw =
          std::string(e.what()).find("legacy models") != std::string::npos;
    }
    requireAll(save_threw && load_threw, comm, "legacy ABM refused");
  }

  // Active trial refusal.
  {
    AbmFixture active(grid, kDt, 3, 1, 2, "T - u*u", opaque_comm);
    active.problem.beginTrial(*active.state, kDt);
    bool save_threw = false;
    bool load_threw = false;
    try {
      active.problem.saveStateCheckpoint(tmp_dir + "/trial.h5", *active.state);
    } catch (const std::exception& e) {
      save_threw =
          std::string(e.what()).find("accepted assembled") != std::string::npos;
    }
    try {
      active.problem.loadStateCheckpoint(ckpt, *active.state);
    } catch (const std::exception& e) {
      load_threw =
          std::string(e.what()).find("accepted assembled") != std::string::npos;
    }
    active.problem.revert(*active.state);
    requireAll(save_threw && load_threw, comm, "active trial ABM refused");
  }

  // Helper verifying a rejected load leaves field, clock, AND live ABM history intact.
  auto verifyRefusedKeepsLiveHistory = [&](const std::string& path,
                                           AbmFixture& target,
                                           AbmFixture& twin,
                                           double t_now,
                                           const std::string& label) {
    alouette::Field<double> before("before", target.state->localShape()[0],
                                   target.state->localShape()[1],
                                   target.state->localShape()[2]);
    before.copyFrom(target.state->current("u"));
    bool threw = false;
    try {
      target.problem.loadStateCheckpoint(path, *target.state);
    } catch (const std::exception&) {
      threw = true;
    }
    requireAll(threw && fieldsBitEqual(target.state->current("u"), before) &&
                   target.problem.solver().time() == t_now,
               comm, label + " refused without field/clock mutation");
    target.problem.solve(*target.state, t_now, kDt);
    twin.problem.solve(*twin.state, t_now, kDt);
    requireAll(maxFieldDiff(target.state->current("u"),
                            twin.state->current("u"), comm) <= 1e-14,
               comm, label + " preserved live ABM history");
  };

  // Wrong predictorOrder, correctorSteps, substeps, physics.
  auto makeWarmedPair = [&](int order, int corr, int subs, std::string rate) {
    auto a = std::make_unique<AbmFixture>(grid, kDt, order, corr, subs, rate,
                                          opaque_comm);
    auto b = std::make_unique<AbmFixture>(grid, kDt, order, corr, subs, rate,
                                          opaque_comm);
    double t = 0.0;
    for (int s = 0; s < 2; ++s) {
      a->problem.solve(*a->state, t, kDt);
      b->problem.solve(*b->state, t, kDt);
      t += kDt;
      a->state->update();
      b->state->update();
    }
    return std::make_tuple(std::move(a), std::move(b), t);
  };
  {
    auto [a, b, t] = makeWarmedPair(2, 1, 2, "T - u*u");
    verifyRefusedKeepsLiveHistory(ckpt, *a, *b, t, "wrong predictorOrder");
  }
  {
    auto [a, b, t] = makeWarmedPair(3, 0, 2, "T - u*u");
    verifyRefusedKeepsLiveHistory(ckpt, *a, *b, t, "wrong correctorSteps");
  }
  {
    auto [a, b, t] = makeWarmedPair(3, 1, 1, "T - u*u");
    verifyRefusedKeepsLiveHistory(ckpt, *a, *b, t, "wrong substeps");
  }
  {
    auto [a, b, t] = makeWarmedPair(3, 1, 2, "T - 2*u*u");
    verifyRefusedKeepsLiveHistory(ckpt, *a, *b, t, "wrong physics");
  }

  // Late missing abm_history/s2_f0.
  {
    const std::string miss = tmp_dir + "/abm_miss_s2.h5";
    copyFileRank0(ckpt, miss, rank, comm);
    if (rank == 0) {
      const hid_t f = H5Fopen(miss.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
      require(f >= 0 && H5Ldelete(f, "abm_history/s2_f0", H5P_DEFAULT) >= 0,
              "delete abm_history/s2_f0");
      H5Fclose(f);
    }
    MPI_Barrier(comm);
    auto [a, b, t] = makeWarmedPair(3, 1, 2, "T - u*u");
    verifyRefusedKeepsLiveHistory(miss, *a, *b, t, "missing abm_history/s2_f0");
  }

  // Late NaN inside abm_history/s1_f0.
  {
    const std::string nan_h = tmp_dir + "/abm_nan_s1.h5";
    copyFileRank0(ckpt, nan_h, rank, comm);
    if (rank == 0) {
      injectNanIntoDataset(nan_h, "abm_history/s1_f0");
    }
    MPI_Barrier(comm);
    auto [a, b, t] = makeWarmedPair(3, 1, 2, "T - u*u");
    verifyRefusedKeepsLiveHistory(nan_h, *a, *b, t, "NaN in abm_history/s1_f0");
  }

  // Stripped abm_hist_len = 0 while metadata records abmHistLen = 4.
  {
    const std::string stripped = tmp_dir + "/abm_stripped.h5";
    copyFileRank0(ckpt, stripped, rank, comm);
    if (rank == 0) {
      const hid_t f = H5Fopen(stripped.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
      require(f >= 0, "open stripped");
      writeIntAttr(f, "abm_hist_len", 0);
      writeIntAttr(f, "abm_hist_fields", 0);
      H5Fclose(f);
    }
    MPI_Barrier(comm);
    auto [a, b, t] = makeWarmedPair(3, 1, 2, "T - u*u");
    verifyRefusedKeepsLiveHistory(stripped, *a, *b, t, "stripped abm_hist_len");
  }
}

// Test 4: HomogenizationProblem stepCount() / setStepCount() cadence restore.
void testHomogenizationStepCountRestart(const std::string& tmp_dir,
                                        MPI_Comm comm, void* opaque_comm) {
  constexpr double kDt = 0.025;
  const alouette::SpectralGrid grid(16, 16, 16.0, 16.0);
  const std::string ckpt = tmp_dir + "/hom_cadence.h5";

  auto setup = [&](alouette::FieldState& state,
                   alouette::SpectralEvolutionProblem& evo,
                   alouette::HomogenizationProblem& hom,
                   alouette::StaggeredCoupling& coupling) {
    state.addField("phi", true);
    state.initializeField(
        "phi",
        alouette::TanhCircleCoefficient(8.0, 8.0, 4.0, 1.2, 1.0, -1.0), 0.0);
    evo.setModel(
        std::shared_ptr<alouette::Model>(alouette::makePhysics("spinodal_ch")),
        {"phi"});
    evo.setTimeIntegrator("StabilizedSemiImplicit",
                          alouette::Parameters{{"fft", "r2c"}});
    hom.setPhaseField("phi", -1.0, 1.0);
    hom.setScalarMap(
        alouette::homogenization::composite::ScalarMap::HInterpolation, 1.0,
        4.0);
    hom.setCadence(3);
    coupling.addProblem(evo);
    coupling.addProblem(hom);
    coupling.initialize(state);
  };

  alouette::FieldState clean_state = makePeriodicState(grid, opaque_comm);
  alouette::SpectralEvolutionProblem clean_evo(
      "ch", grid, alouette::ExecutionKind::Host, opaque_comm);
  alouette::HomogenizationProblem clean_hom(
      "hom", grid, alouette::HomogenizationKind::Thermal,
      alouette::ExecutionKind::Host, opaque_comm);
  alouette::StaggeredCoupling clean_c(opaque_comm);
  setup(clean_state, clean_evo, clean_hom, clean_c);
  for (int s = 0; s < 5; ++s) {
    requireAll(clean_c.execute(clean_state, s * kDt, kDt).converged, comm,
               "hom clean step");
  }

  alouette::FieldState run_state = makePeriodicState(grid, opaque_comm);
  alouette::SpectralEvolutionProblem run_evo(
      "ch", grid, alouette::ExecutionKind::Host, opaque_comm);
  alouette::HomogenizationProblem run_hom(
      "hom", grid, alouette::HomogenizationKind::Thermal,
      alouette::ExecutionKind::Host, opaque_comm);
  alouette::StaggeredCoupling run_c(opaque_comm);
  setup(run_state, run_evo, run_hom, run_c);
  for (int s = 0; s < 2; ++s) {
    requireAll(run_c.execute(run_state, s * kDt, kDt).converged, comm,
               "hom warm step");
  }
  requireAll(run_hom.stepCount() == 2, comm, "hom stepCount == 2");
  alouette::Parameters meta;
  meta.set("hom_step_count", run_hom.stepCount());
  alouette::saveFieldStateH5(ckpt, run_state, 2 * kDt, kDt, meta, opaque_comm);

  alouette::FieldState res_state = makePeriodicState(grid, opaque_comm);
  alouette::SpectralEvolutionProblem res_evo(
      "ch", grid, alouette::ExecutionKind::Host, opaque_comm);
  alouette::HomogenizationProblem res_hom(
      "hom", grid, alouette::HomogenizationKind::Thermal,
      alouette::ExecutionKind::Host, opaque_comm);
  alouette::StaggeredCoupling res_c(opaque_comm);
  setup(res_state, res_evo, res_hom, res_c);
  const auto info = alouette::loadFieldStateH5(ckpt, res_state, opaque_comm);
  res_hom.setStepCount(info.metrics.get<int>("hom_step_count"));
  requireAll(res_hom.stepCount() == 2, comm, "restored hom stepCount == 2");

  // Negative controls on setStepCount.
  bool neg_refused = false;
  try {
    res_hom.setStepCount(-1);
  } catch (const std::invalid_argument&) {
    neg_refused = true;
  }
  res_hom.beginTrial(res_state, kDt);
  bool trial_refused = false;
  try {
    res_hom.setStepCount(0);
  } catch (const std::logic_error&) {
    trial_refused = true;
  }
  res_hom.revert(res_state);
  requireAll(neg_refused && trial_refused, comm, "setStepCount refusals");

  for (int s = 2; s < 5; ++s) {
    const auto rep = res_c.execute(res_state, s * kDt, kDt);
    requireAll(rep.converged, comm, "hom resumed step");
    if (s == 3) {
      // Step 3 (0-based) must evaluate under cadence 3.
      requireAll(!res_hom.lastReport().metrics.getOr<bool>("skipped", true),
                 comm, "cadence 3 evaluated at step 3 after restart");
    }
  }
  requireAll(fieldsBitEqual(res_state.current("phi"),
                            clean_state.current("phi")) &&
                 res_hom.lastEffectiveTensor() ==
                     clean_hom.lastEffectiveTensor(),
             comm, "resumed cadence matches clean reference bit-identically");
}

}  // namespace

/**
 * \brief Entry point for the P5.2 restart completeness test suite.
 * \param argc Process argument count.
 * \param argv Process argument vector.
 * \return Exit code 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int exit_code = 0;
  try {
    void* opaque_comm = alouette::Runtime::mpiComm();
    // Sanctioned opaque void* -> MPI_Comm boundary conversion.
    MPI_Comm comm = reinterpret_cast<MPI_Comm>(opaque_comm);
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    const std::string tmp_dir =
        "test_p5_restart_ckpt_np" + std::to_string(size);
    if (rank == 0) {
      std::error_code ec;
      std::filesystem::remove_all(tmp_dir, ec);
      std::filesystem::create_directories(tmp_dir, ec);
    }
    MPI_Barrier(comm);

    testFieldStateV2AndV1Compat(tmp_dir, rank, comm, opaque_comm);
    testAssembledAbmContinuation(/*three_d=*/false, tmp_dir, comm, opaque_comm);
    testAssembledAbmContinuation(/*three_d=*/true, tmp_dir, comm, opaque_comm);
    testAssembledAbmNegativeControls(tmp_dir, rank, comm, opaque_comm);
    testHomogenizationStepCountRestart(tmp_dir, comm, opaque_comm);

    MPI_Barrier(comm);
    if (rank == 0) {
      std::error_code ec;
      std::filesystem::remove_all(tmp_dir, ec);
      std::printf("test_p5_restart_completeness PASSED (np=%d)\n", size);
    }
  } catch (const std::exception& exc) {
    std::fprintf(stderr, "ERROR: %s\n", exc.what());
    exit_code = 1;
  }
  alouette::Runtime::finalize();
  return exit_code;
}
