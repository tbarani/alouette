// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_equation_restart.cxx
 * \brief P3 verification: direct HDF5 checkpoint save/restore and transactional
 *        identity refusals for multi-group assembled SSI and ABM solvers.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Recipes.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <tuple>

namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi;

/**
 * \brief Throw when an assertion fails.
 * \param condition Required condition.
 * \param msg       Diagnostic description.
 */
void require(bool condition, const std::string& msg) {
  if (!condition) {
    throw std::runtime_error("test_equation_restart failed: " + msg);
  }
}

/**
 * \brief Global maximum absolute difference between two distributed fields.
 * \param a    First field.
 * \param b    Second field.
 * \param comm MPI communicator.
 * \return Global maximum `|a - b|`.
 */
double globalMaxDiff(const alouette::Field<double>& a,
                     const alouette::Field<double>& b, MPI_Comm comm) {
  double local = 0.0;
  for (int k = 0; k < a.extent(2); ++k) {
    for (int j = 0; j < a.extent(1); ++j) {
      for (int i = 0; i < a.extent(0); ++i) {
        const double diff = std::fabs(a.host(i, j, k) - b.host(i, j, k));
        local = std::isfinite(diff) ? std::fmax(local, diff)
                                    : std::numeric_limits<double>::infinity();
      }
    }
  }
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, comm);
  return global;
}

/**
 * \brief Build the reference multi-group assembled model.
 * \return Owning `SpectralModel`.
 */
std::unique_ptr<alouette::SpectralModel> makeRefModel() {
  alouette::EquationSystem sys("eq_restart_ref");
  sys.addField("c", alouette::FieldLayout::Conserved);
  sys.addInput("T", alouette::FieldLayout::Nonconserved);
  sys.addEquation(alouette::Equation("c", 1.0)
                      .add(alouette::biharmonic(0.09))
                      .add(alouette::scaledLaplacian(0.6, "0.8*c"))
                      .add(alouette::reaction("0.2*(T - c)")));
  return alouette::assembleSpectral(sys);
}

/**
 * \brief Seed initial fields using global offsets from `solver.grid()`.
 * \param s     Target solver.
 * \param model Assembled model for semantic slot lookup.
 */
void seedFields(alouette::StabilizedSemiImplicit& s,
                const alouette::SpectralModel& model) {
  const int sc = model.fieldSlot("c");
  const int st = model.fieldSlot("T");
  for (int j = 0; j < s.field(sc).extent(1); ++j) {
    const double y = (s.localY0() + j) * s.grid().dy;
    for (int i = 0; i < s.field(sc).extent(0); ++i) {
      const double x = (s.localX0() + i) * s.grid().dx;
      s.field(sc).host(i, j, 0) = 0.4 + 0.05 * std::cos(x + y);
      s.field(st).host(i, j, 0) = 1.2 + 0.1 * std::sin(x);
    }
  }
}

/**
 * \brief Assert `loadCheckpoint` throws and leaves solver fields and clock unchanged.
 * \param solver Solver attempting an incompatible restore.
 * \param path   Checkpoint file path.
 * \param comm   MPI communicator.
 * \param label  Failure case label.
 */
void requireRefusedRestore(alouette::StabilizedSemiImplicit& solver,
                           const std::string& path, MPI_Comm comm,
                           const std::string& label) {
  const auto before = solver.stageHostState();
  const double t_before = solver.time();
  bool threw = false;
  try {
    solver.loadCheckpoint(path);
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw, label + ": expected incompatible restart refusal");
  require(solver.time() == t_before, label + ": clock unchanged on refusal");
  const auto after = solver.stageHostState();
  require(globalMaxDiff(after[0], before[0], comm) == 0.0 &&
              globalMaxDiff(after[1], before[1], comm) == 0.0,
          label + ": fields unchanged on refusal");
}

/**
 * \brief Compare all persisted restart information.
 * \param a First checkpoint record.
 * \param b Second checkpoint record.
 * \return Whether the records match.
 */
bool sameRestartInfo(const alouette::CheckpointInfo& a, const alouette::CheckpointInfo& b) {
  const auto checkpoint = [](const alouette::CheckpointInfo& i) {
    return std::tie(i.nx, i.ny, i.nz, i.lx, i.ly, i.lz, i.n_fields, i.time, i.model, i.field_names,
                    i.physics_definition, i.timestep_changed, i.history_reset,
                    i.integration_unverified, i.abm_hist_len, i.abm_last_h);
  };
  const auto integration = [](const alouette::CheckpointIntegration& i) {
    return std::tie(i.version, i.scheme, i.filter, i.dt, i.substeps, i.predictor_order,
                    i.corrector_order, i.corrector_steps, i.history);
  };
  return checkpoint(a) == checkpoint(b) && integration(a.integration) == integration(b.integration);
}

/**
 * \brief Test maximum GP field capacity and recovery from an invalid local switch.
 * \param grid Periodic two-dimensional mesh.
 * \param exec Host or device execution.
 * \param comm Participating ranks.
 */
void checkGpRecovery(const alouette::SpectralGrid& grid, alouette::ExecutionKind exec,
                     MPI_Comm comm) {
  alouette::MultiOpGrandPotentialParams params{};
  params.mobility = 0.05;
  params.barrier_W = 1.0;
  params.kappa = 0.02;
  constexpr int count = 16;
  for (int a = 0; a < count; ++a) {
    params.phi_fields.push_back("eta" + std::to_string(a));
    params.phases.push_back({1.0, 0.2 + 0.01 * a, 0.0});
  }
  auto model = alouette::assembleSpectral(alouette::grandPotential(params));
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::StabilizedSemiImplicit solver(grid, *model, 0.001, opaque, alouette::FftKind::R2C,
                                         exec, alouette::DeviceTransport::Staged);
  auto state = solver.stageHostState();
  const int nx = state.front().extent(0);
  const int ny = state.front().extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double x = (solver.localX0() + i) * grid.dx;
      const double y = (solver.localY0() + j) * grid.dy;
      // Exactly one global cell is singular, even after the stage filter.
      for (int a = 0; a < count; ++a) {
        state[a].host(i, j) = 0.1 * (2.0 - std::cos(x) - std::cos(y));
      }
      state[count].host(i, j) = 0.5;
    }
  }
  solver.restoreHostState(state, 0.0, "", {}, {});
  for (bool step : {false, true}) {
    std::string message;
    try {
      if (step) {
        solver.step();
      } else {
        (void)solver.lyapunov();
      }
    } catch (const std::exception& e) {
      message = e.what();
    }
    int length = static_cast<int>(message.size());
    MPI_Bcast(&length, 1, MPI_INT, 0, comm);
    std::string expected = message;
    expected.resize(length);
    MPI_Bcast(expected.data(), length, MPI_CHAR, 0, comm);
    int ok = !message.empty() && message == expected && solver.time() == 0.0;
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm);
    require(ok == 1, "invalid GP state must be refused identically on every rank");
  }
  for (int a = 0; a < count; ++a) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        state[a].host(i, j) = 0.25;
      }
    }
  }
  solver.restoreHostState(state, 0.0, "", {}, {});
  alouette::ConstFields inputs;
  for (int a = 0; a <= count; ++a) {
    inputs.push_back(std::cref(solver.field(a)));
  }
  alouette::Field<double> mu("mu", nx, ny, 1, solver.field(0).residency());
  require(model->derivedField("mu", inputs, mu), "maximum GP mu export");
  alouette::Field<double> host_mu("host_mu", nx, ny, 1);
  host_mu.copyFrom(mu);
  // Equal weights: mean equilibrium composition = 0.275, susceptibility = 1.
  int ok = 1;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      ok &= std::abs(host_mu.host(i, j) - 0.225) < 1e-12;
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm);
  require(ok == 1, "maximum GP mu value");
  const double initial = solver.lyapunov();
  solver.step();
  const double final_energy = solver.lyapunov();
  require(std::isfinite(initial) && std::isfinite(final_energy) && final_energy < initial,
          "maximum GP state can advance and evaluate energy after refusal");
}

}  // namespace

/**
 * \brief Entry point for P3 direct checkpoint restart-identity checks.
 * \param argc Argument count forwarded to Runtime::init.
 * \param argv Argument vector forwarded to Runtime::init.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  const bool device = argc == 2 && std::string(argv[1]) == "--device";
  const auto exec = device ? alouette::ExecutionKind::Device : alouette::ExecutionKind::Host;
  if (device) {
    MPI_Init(&argc, &argv);
    // Two ranks may share the same device for this correctness check.
    alouette::Runtime::configureDevice(alouette::Runtime::mpiComm(), true);
  }
  alouette::Runtime::init(argc, argv);
  MPI_Comm world = reinterpret_cast<MPI_Comm>(
      alouette::Runtime::mpiComm());  // MPI_Comm handle as void*
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(world, &rank);
  MPI_Comm_size(world, &np);
  void* opaque = reinterpret_cast<void*>(world);  // MPI_Comm handle as void*

  const std::string prefix = device ? "eq_device_restart_" : "eq_restart_";
  const std::string ckpt_ssi = prefix + "ssi_np" + std::to_string(np) + ".h5";
  const std::string ckpt_abm = prefix + "abm_np" + std::to_string(np) + ".h5";

  int rc = 0;
  try {
    alouette::SpectralGrid grid(16, 16, kTwoPi, kTwoPi);
    checkGpRecovery(grid, exec, world);
    auto ref_model = makeRefModel();
    {
      alouette::GrandPotentialParams gp{};
      gp.alpha = {0.8, 0.7, 0.0};
      gp.beta = {1.2, 0.2, 0.0};
      gp.mobility = 0.05;
      gp.reference_diffusivity = 0.125;
      auto original = alouette::assembleSpectral(alouette::grandPotential(gp));
      alouette::StabilizedSemiImplicit source(grid, *original, 0.01, opaque);
      for (int j = 0; j < source.field(0).extent(1); ++j) {
        for (int i = 0; i < source.field(0).extent(0); ++i) {
          source.field(0).host(i, j) = 0.4;
          source.field(1).host(i, j) = 0.5 + 0.1 * std::cos((source.localX0() + i) * grid.dx);
        }
      }
      source.step();
      source.saveCheckpoint(ckpt_ssi);
      alouette::StabilizedSemiImplicit same(grid, *original, 0.01, opaque,
                                           alouette::FftKind::R2C, exec);
      same.loadCheckpoint(ckpt_ssi);
      require(same.time() == source.time(), "GP identical split restores");
      gp.reference_diffusivity = 0.25;
      auto changed = alouette::assembleSpectral(alouette::grandPotential(gp));
      alouette::StabilizedSemiImplicit other(grid, *changed, 0.01, opaque,
                                            alouette::FftKind::R2C, exec);
      requireRefusedRestore(other, ckpt_ssi, world, "changed GP reference diffusivity");
      gp.reference_diffusivity = 0.125;
      gp.alpha_mobility = gp.mobility;
      auto flux = alouette::assembleSpectral(alouette::grandPotential(gp));
      alouette::StabilizedSemiImplicit flux_solver(grid, *flux, 0.01, opaque,
                                                  alouette::FftKind::R2C, exec);
      requireRefusedRestore(flux_solver, ckpt_ssi, world, "GP diagonal to flux discretization");
      flux_solver.saveCheckpoint(ckpt_ssi);
      gp.alpha_mobility = 0.025;
      auto variable = alouette::assembleSpectral(alouette::grandPotential(gp));
      alouette::StabilizedSemiImplicit different(grid, *variable, 0.01, opaque,
                                                alouette::FftKind::R2C, exec);
      requireRefusedRestore(different, ckpt_ssi, world, "changed GP alpha mobility at fixed split");
    }

    // ---- Same-definition SSI save/restore ----
    alouette::StabilizedSemiImplicit s_ref(grid, *ref_model, 0.01, opaque);
    seedFields(s_ref, *ref_model);
    s_ref.step();
    s_ref.step();
    s_ref.saveCheckpoint(ckpt_ssi);

    alouette::StabilizedSemiImplicit s_rst(grid, *ref_model, 0.01, opaque,
                                          alouette::FftKind::R2C, exec);
    s_rst.loadCheckpoint(ckpt_ssi);
    s_ref.step();
    s_rst.step();
    const auto s_after = s_rst.stageHostState();
    for (int a = 0; a < s_ref.nFields(); ++a) {
      require(globalMaxDiff(s_ref.field(a), s_after[a], world) <= 1e-12,
              "SSI same-definition restore matches uninterrupted trajectory");
    }

    if (device) {
      s_rst.saveCheckpoint(ckpt_ssi);
      alouette::StabilizedSemiImplicit back(grid, *ref_model, 0.01, opaque);
      back.loadCheckpoint(ckpt_ssi);
      s_ref.step();
      back.step();
      require(back.time() == s_ref.time(), "Device to Host SSI clock mismatch");
      for (int a = 0; a < s_ref.nFields(); ++a) {
        require(globalMaxDiff(s_ref.field(a), back.field(a), world) <= 1e-12,
                "Device to Host SSI continuation mismatch");
      }
    }

    // ---- Incompatible model/solver refusals (transactional) ----
    // 1) Altered biharmonic coefficient.
    {
      alouette::EquationSystem sys("eq_restart_ref");
      sys.addField("c", alouette::FieldLayout::Conserved);
      sys.addInput("T", alouette::FieldLayout::Nonconserved);
      sys.addEquation(alouette::Equation("c", 1.0)
                          .add(alouette::biharmonic(0.12))
                          .add(alouette::scaledLaplacian(0.6, "0.8*c"))
                          .add(alouette::reaction("0.2*(T - c)")));
      auto m = alouette::assembleSpectral(sys);
      alouette::StabilizedSemiImplicit s(grid, *m, 0.01, opaque);
      s.setTime(9.0);
      seedFields(s, *m);
      requireRefusedRestore(s, ckpt_ssi, world, "altered biharmonic");
    }

    // 2) Altered reaction expression.
    {
      alouette::EquationSystem sys("eq_restart_ref");
      sys.addField("c", alouette::FieldLayout::Conserved);
      sys.addInput("T", alouette::FieldLayout::Nonconserved);
      sys.addEquation(alouette::Equation("c", 1.0)
                          .add(alouette::biharmonic(0.09))
                          .add(alouette::scaledLaplacian(0.6, "0.8*c"))
                          .add(alouette::reaction("0.25*(T - c)")));
      auto m = alouette::assembleSpectral(sys);
      alouette::StabilizedSemiImplicit s(grid, *m, 0.01, opaque);
      s.setTime(9.0);
      seedFields(s, *m);
      requireRefusedRestore(s, ckpt_ssi, world, "altered reaction");
    }

    // 3) Altered field role (T evolved instead of input).
    {
      alouette::EquationSystem sys("eq_restart_ref");
      sys.addField("c", alouette::FieldLayout::Conserved);
      sys.addField("T", alouette::FieldLayout::Nonconserved);
      sys.addEquation(alouette::Equation("c", 1.0)
                          .add(alouette::biharmonic(0.09))
                          .add(alouette::scaledLaplacian(0.6, "0.8*c"))
                          .add(alouette::reaction("0.2*(T - c)")));
      sys.addEquation(alouette::Equation("T", 1.0));
      auto m = alouette::assembleSpectral(sys);
      alouette::StabilizedSemiImplicit s(grid, *m, 0.01, opaque);
      s.setTime(9.0);
      seedFields(s, *m);
      requireRefusedRestore(s, ckpt_ssi, world, "altered field role");
    }

    // 4) Altered time coefficient C.
    {
      alouette::EquationSystem sys("eq_restart_ref");
      sys.addField("c", alouette::FieldLayout::Conserved);
      sys.addInput("T", alouette::FieldLayout::Nonconserved);
      sys.addEquation(alouette::Equation("c", 2.0)
                          .add(alouette::biharmonic(0.09))
                          .add(alouette::scaledLaplacian(0.6, "0.8*c"))
                          .add(alouette::reaction("0.2*(T - c)")));
      auto m = alouette::assembleSpectral(sys);
      alouette::StabilizedSemiImplicit s(grid, *m, 0.01, opaque);
      s.setTime(9.0);
      seedFields(s, *m);
      requireRefusedRestore(s, ckpt_ssi, world, "altered time coefficient");
    }

    // 5) Altered dt, substeps, and scheme (ABM reading SSI checkpoint).
    {
      alouette::StabilizedSemiImplicit s_dt(grid, *ref_model, 0.02, opaque);
      s_dt.setTime(9.0);
      seedFields(s_dt, *ref_model);
      requireRefusedRestore(s_dt, ckpt_ssi, world, "altered dt");

      alouette::StabilizedSemiImplicit s_sub(grid, *ref_model, 0.01, opaque);
      s_sub.setSubsteps(2);
      s_sub.setTime(9.0);
      seedFields(s_sub, *ref_model);
      requireRefusedRestore(s_sub, ckpt_ssi, world, "altered substeps");

      alouette::AdamsBashforthMoulton abm(grid, *ref_model, 0.01, opaque);
      abm.setTime(9.0);
      seedFields(abm, *ref_model);
      requireRefusedRestore(abm, ckpt_ssi, world, "scheme SSI vs ABM");
    }

    // ---- ABM same-definition save/restore and order mismatch refusal ----
    {
      alouette::AdamsBashforthMoulton a_ref(grid, *ref_model, 0.01, opaque);
      a_ref.setPredictorOrder(2);
      a_ref.setCorrectorOrder(2);
      a_ref.setCorrectorSteps(1);
      seedFields(a_ref, *ref_model);
      a_ref.step();
      a_ref.step();
      a_ref.saveCheckpoint(ckpt_abm);

      alouette::AdamsBashforthMoulton a_rst(grid, *ref_model, 0.01, opaque,
                                            alouette::FftKind::R2C, exec);
      a_rst.setPredictorOrder(2);
      a_rst.setCorrectorOrder(2);
      a_rst.setCorrectorSteps(1);
      a_rst.loadCheckpoint(ckpt_abm);
      a_ref.step();
      a_rst.step();
      const auto a_after = a_rst.stageHostState();
      for (int a = 0; a < a_ref.nFields(); ++a) {
        require(globalMaxDiff(a_ref.field(a), a_after[a], world) <= 1e-12,
                "ABM same-definition restore matches uninterrupted trajectory");
      }

      if (device) {
        a_rst.saveCheckpoint(ckpt_abm);
        alouette::AdamsBashforthMoulton back(grid, *ref_model, 0.01, opaque);
        back.setCorrectorSteps(1);
        back.loadCheckpoint(ckpt_abm);
        for (int step = 0; step < 2; ++step) {
          back.step();
          a_ref.step();
          require(back.time() == a_ref.time(), "Device to Host ABM clock mismatch");
          for (int a = 0; a < a_ref.nFields(); ++a) {
            require(globalMaxDiff(a_ref.field(a), back.field(a), world) <= 1e-12,
                    "Device to Host ABM history mismatch");
          }
        }
      }

      alouette::AdamsBashforthMoulton clean(grid, *ref_model, 0.01, opaque,
                                            alouette::FftKind::R2C, exec);
      alouette::AdamsBashforthMoulton reset(grid, *ref_model, 0.01, opaque,
                                            alouette::FftKind::R2C, exec);
      for (auto* solver : {&a_rst, &clean, &reset}) {
        solver->setCorrectorSteps(1);
        solver->loadCheckpoint(ckpt_abm);
        // Fill both order-2 slots and take a step using the populated history.
        for (int step = 0; step < 3; ++step) {
          solver->step();
        }
      }
      constexpr double continuation_tol = 1e-12;
      const auto restart_info = a_rst.restartInfo();
      const auto restart_path = a_rst.restartPath();
      const auto restart_options = a_rst.restartOptions();
      // Successful staged restore resets ABM history without changing fields or clock.
      const auto reset_fields = reset.stageHostState();
      const auto clean_fields = clean.stageHostState();
      for (std::size_t a = 0; a < reset_fields.size(); ++a) {
        require(globalMaxDiff(reset_fields[a], clean_fields[a], world) <= continuation_tol,
                "reset control must start from the clean fields");
      }
      require(reset.time() == clean.time(), "reset control must start from the clean clock");
      reset.restoreHostState(reset_fields, clean.time(), restart_path, restart_info,
                             restart_options);
      reset.step();
      const auto reset_after = reset.stageHostState();

      for (int failure = 0; failure < 3; ++failure) {
        const auto before = a_rst.stageHostState();
        const double clock = a_rst.time();
        auto staged = a_rst.stageHostState();
        staged.front().host(0, 0, 0) = -42.0;
        double time = clock + 1.0;
        if (rank == np - 1) {
          if (failure == 2) {
            time = std::numeric_limits<double>::infinity();
          } else {
            staged.back().host(0, 0, 0) = failure == 0 ? std::numeric_limits<double>::quiet_NaN()
                                                        : std::numeric_limits<double>::infinity();
          }
        }
        int refused = 0;
        try {
          a_rst.restoreHostState(staged, time, "invalid", {}, {true, true, true});
        } catch (const std::exception& e) {
          refused = std::string(e.what()).find("nonfinite") != std::string::npos;
        }
        int count = 0;
        MPI_Allreduce(&refused, &count, 1, MPI_INT, MPI_SUM, world);
        require(count == np, "all ranks must reject nonfinite restart data");
        const auto after = a_rst.stageHostState();
        for (std::size_t a = 0; a < before.size(); ++a) {
          require(globalMaxDiff(before[a], after[a], world) == 0.0, "restart changed field");
        }
        const auto& options = a_rst.restartOptions();
        const int unchanged =
            a_rst.time() == clock && a_rst.restartPath() == restart_path &&
            sameRestartInfo(a_rst.restartInfo(), restart_info) &&
            options.allow_timestep_change == restart_options.allow_timestep_change &&
            options.allow_history_reset == restart_options.allow_history_reset &&
            options.allow_unverified_integration == restart_options.allow_unverified_integration;
        MPI_Allreduce(&unchanged, &count, 1, MPI_INT, MPI_SUM, world);
        require(count == np, "rejected restart changed clock or provenance");

        clean.step();
        a_rst.step();
        const auto clean_after = clean.stageHostState();
        const auto continued = a_rst.stageHostState();
        if (failure == 0) {
          const int c = ref_model->fieldSlot("c");
          const double reset_diff = globalMaxDiff(reset_after[c], clean_after[c], world);
          require(std::isfinite(reset_diff) && reset_diff > continuation_tol,
                  "ABM continuation comparison must detect discarded history");
        }
        require(a_rst.time() == clean.time(), "ABM clock diverged after refusal");
        for (std::size_t a = 0; a < continued.size(); ++a) {
          require(globalMaxDiff(continued[a], clean_after[a], world) <= continuation_tol,
                  "ABM continuation diverged after refusal " + std::to_string(failure));
        }
      }

      alouette::AdamsBashforthMoulton a_bad_ord(grid, *ref_model, 0.01, opaque);
      a_bad_ord.setPredictorOrder(3);
      a_bad_ord.setCorrectorOrder(2);
      a_bad_ord.setCorrectorSteps(1);
      a_bad_ord.setTime(9.0);
      seedFields(a_bad_ord, *ref_model);
      requireRefusedRestore(a_bad_ord, ckpt_abm, world,
                            "altered ABM predictor order");
    }

    if (rank == 0) {
      std::remove(ckpt_ssi.c_str());
      std::remove(ckpt_abm.c_str());
      std::printf("PASS: test_equation_restart (np=%d)\n", np);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL [rank %d]: %s\n", rank, e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  if (device) {
    MPI_Finalize();
  }
  return rc;
}
