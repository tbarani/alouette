// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_p5_device_fv2d.cxx
 * \brief P5.3 tests for 2D mixed-boundary FV evolution and coupled write refusal.
 * \author Tommaso Barani
 */

#include "../src/thermal/DeviceFVEvolution2D.h"
#include "alouette/assembly/BoundaryFvLowering.h"
#include "alouette/core/BoundaryFaces.h"
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Coefficient.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/ScalarExpr.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Recipes.h"
#include "alouette/problems/BoundaryAssembly.h"
#include "alouette/problems/BoundaryCondition.h"
#include "alouette/problems/BoundaryEvolutionProblem.h"
#include "alouette/problems/Coupling.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/problems/Problem.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void requireAll(bool cond, MPI_Comm comm, const std::string& msg) {
  int local = cond ? 1 : 0;
  int global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_LAND, comm);
  if (global == 0) {
    throw std::runtime_error("test_p5_device_fv2d: " + msg);
  }
}

void requireFvDiagnostics(const alouette::SolveReport& report, double rtol,
                          double atol, MPI_Comm comm,
                          const std::string& label) {
  const double rhs_norm = report.metrics.getDouble("rhsNorm");
  const double expected = atol + rtol * rhs_norm;
  const double scale =
      std::max(std::fabs(expected), std::fabs(report.residual));
  const double roundoff =
      8.0 * std::numeric_limits<double>::epsilon() * scale;
  requireAll(std::isfinite(report.residual) &&
                 report.residual <= report.tolerance + roundoff &&
                 std::fabs(report.tolerance - expected) <= roundoff &&
                 std::fabs(report.metrics.getDouble("tolerance") - expected) <=
                     roundoff &&
                 report.metrics.getDouble("rtol") == rtol &&
                 report.metrics.getDouble("atol") == atol,
             comm, label);
}

double maxFieldDiff(const alouette::Field<double>& a,
                    const alouette::Field<double>& b, MPI_Comm comm) {
  const auto sa = a.shape3();
  const auto sb = b.shape3();
  alouette::Field<double> ha("ha", sa[0], sa[1], sa[2]);
  alouette::Field<double> hb("hb", sb[0], sb[1], sb[2]);
  ha.copyFrom(a);
  hb.copyFrom(b);
  double local_max = 0.0;
  for (std::size_t i = 0; i < ha.size(); ++i) {
    const double d = std::fabs(ha.hostData()[i] - hb.hostData()[i]);
    local_max = std::isfinite(d) ? std::max(local_max, d)
                                 : std::numeric_limits<double>::infinity();
  }
  double global_max = 0.0;
  MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, comm);
  return global_max;
}

double integrateHost(const alouette::Field<double>& f,
                     const alouette::core::BoundaryGrid& g, MPI_Comm comm) {
  const auto sf = f.shape3();
  alouette::Field<double> h("h", sf[0], sf[1], sf[2]);
  h.copyFrom(f);
  double local = 0.0;
  for (std::size_t i = 0; i < h.size(); ++i) {
    local += h.hostData()[i];
  }
  local *= g.cellMeasure();
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, comm);
  return global;
}

void addFaces(alouette::BoundaryEvolutionProblem& prob,
              const alouette::core::BoundaryData& faces) {
  if (faces.x_faces == alouette::core::FaceKind::Dirichlet) {
    prob.addBoundaryCondition(alouette::BoundaryCondition::dirichlet(
        alouette::BoundarySide::XMin, faces.left));
    prob.addBoundaryCondition(alouette::BoundaryCondition::dirichlet(
        alouette::BoundarySide::XMax, faces.right));
  } else {
    prob.addBoundaryCondition(alouette::BoundaryCondition::insulated(
        alouette::BoundarySide::XBoth));
  }
  if (faces.y_faces == alouette::core::FaceKind::Dirichlet) {
    prob.addBoundaryCondition(alouette::BoundaryCondition::dirichlet(
        alouette::BoundarySide::YMin, faces.bottom));
    prob.addBoundaryCondition(alouette::BoundaryCondition::dirichlet(
        alouette::BoundarySide::YMax, faces.top));
  } else {
    prob.addBoundaryCondition(alouette::BoundaryCondition::insulated(
        alouette::BoundarySide::YBoth));
  }
}

class NonfiniteWriteProblem final : public alouette::Problem {
 public:
  NonfiniteWriteProblem(int rank, int fail_rank)
      : rank_(rank), fail_rank_(fail_rank) {}

  void setInject(bool inject) noexcept { inject_ = inject; }

  std::string name() const override { return "nonfinite_write"; }
  std::vector<std::string> reads() const override { return {"u"}; }
  std::vector<std::string> writes() const override { return {"u"}; }

  alouette::SolveReport solve(alouette::FieldState& state, double /*t*/,
                              double /*dt*/) override {
    auto& field = state.current("u");
    if (field.residency() == alouette::FieldResidency::Device) {
      auto edit = field.editHost();
      auto values = edit.values();
      for (double& value : values) {
        value += 1.0;
      }
      if (inject_ && rank_ == fail_rank_ && !values.empty()) {
        values[0] = std::numeric_limits<double>::quiet_NaN();
      }
      edit.commit();
    } else {
      double* data = field.hostData();
      for (std::size_t i = 0; i < field.size(); ++i) {
        data[i] += 1.0;
      }
      if (inject_ && rank_ == fail_rank_ && field.size() > 0) {
        data[0] = std::numeric_limits<double>::quiet_NaN();
      }
    }
    alouette::SolveReport report;
    report.converged = true;
    report.iterations = 1;
    report.residual = 0.0;
    report.tolerance = 0.0;
    last_report_ = report;
    return report;
  }

 private:
  int rank_{0};
  int fail_rank_{0};
  bool inject_{true};
};

void testFaceCombinations(alouette::ExecutionKind exec, MPI_Comm comm,
                          void* opaque_comm) {
  constexpr int kNx = 16;
  constexpr int kNy = 16;
  constexpr double kDt = 0.025;
  constexpr double kMass = 1.5;
  constexpr double kD = 0.4;
  constexpr double kR = 0.75;

  const alouette::core::BoundaryGrid grid(kNx, kNy, 2.0, 1.5, opaque_comm);
  const auto ic =
      std::make_shared<alouette::ExprCoefficient>("0.5 + 0.2 * sin(3.141592653589793 * x / Lx) * cos(3.141592653589793 * y / Ly)");
  const auto src = std::make_shared<alouette::ConstantCoefficient>(kR);

  const std::vector<alouette::core::BoundaryData> combos = {
      {alouette::core::FaceKind::Insulated, alouette::core::FaceKind::Insulated, 0.0, 0.0, 0.0, 0.0},
      {alouette::core::FaceKind::Dirichlet, alouette::core::FaceKind::Insulated, 0.0, 1.0, 0.0, 0.0},
      {alouette::core::FaceKind::Insulated, alouette::core::FaceKind::Dirichlet, 0.0, 0.0, -0.5, 1.2},
      {alouette::core::FaceKind::Dirichlet, alouette::core::FaceKind::Dirichlet, 0.1, 0.9, 0.2, 0.8},
  };

  for (std::size_t c = 0; c < combos.size(); ++c) {
    const auto& faces = combos[c];
    alouette::FieldState host_state(grid, alouette::ExecutionKind::Host);
    host_state.addField("u", true);
    host_state.initializeField("u", *ic, 0.0);
    alouette::BoundaryEvolutionProblem host_p("h_ev", grid, "u",
                                              alouette::ExecutionKind::Host);
    host_p.setDiffusivity(kD);
    host_p.setMassScale(kMass);
    host_p.setReaction(src);
    host_p.setSolverParameters(
        alouette::Parameters{{"rtol", 1e-13}, {"atol", 1e-14}});
    addFaces(host_p, faces);
    host_p.initialize(host_state);

    alouette::FieldState run_state(grid, exec);
    run_state.addField("u", true);
    run_state.initializeField("u", *ic, 0.0);
    alouette::BoundaryEvolutionProblem run_p("r_ev", grid, "u", exec);
    run_p.setDiffusivity(kD);
    run_p.setMassScale(kMass);
    run_p.setReaction(src);
    run_p.setSolverParameters(
        alouette::Parameters{{"rtol", 1e-13}, {"atol", 1e-14}});
    addFaces(run_p, faces);
    run_p.initialize(run_state);

    // Warm step 0, then check zero transfers and balance on step 1.
    requireAll(host_p.solve(host_state, 0.0, kDt).converged &&
                   run_p.solve(run_state, 0.0, kDt).converged,
               comm, "combo step 0 converged");

    const double int_prev = integrateHost(run_state.current("u"), grid, comm);
    const auto xfer_before = alouette::fieldTransfers();
    const alouette::SolveReport host_report =
        host_p.solve(host_state, kDt, kDt);
    const alouette::SolveReport run_report =
        run_p.solve(run_state, kDt, kDt);
    requireAll(host_report.converged && run_report.converged,
               comm, "combo step 1 converged");
    requireFvDiagnostics(host_report, 1e-13, 1e-14, comm,
                         "Host FV absolute residual/tolerance diagnostics");
    requireFvDiagnostics(run_report, 1e-13, 1e-14, comm,
                         "run FV absolute residual/tolerance diagnostics");
    const auto xfer_after = alouette::fieldTransfers();
    if (exec == alouette::ExecutionKind::Device) {
      requireAll(
          xfer_after.host_to_device_calls == xfer_before.host_to_device_calls &&
              xfer_after.device_to_host_calls == xfer_before.device_to_host_calls,
          comm, "warmed Device 2D FV step performs 0 H2D/D2H transfers");
    }

    const double diff =
        maxFieldDiff(run_state.current("u"), host_state.current("u"), comm);
    requireAll(diff <= 1e-11, comm, "combo Host/exec parity");

    const double int_next = integrateHost(run_state.current("u"), grid, comm);
    double flux_sum = 0.0;
    for (int f = 0; f < 4; ++f) {
      flux_sum += run_p.boundaryFluxOut(f, run_state);
    }
    const double int_src = kR * grid.lx() * grid.ly();
    const double bal = (kMass / kDt) * (int_next - int_prev) + flux_sum - int_src;
    requireAll(std::fabs(bal) <= 1e-10, comm,
               "combo " + std::to_string(c) + " discrete flux balance=" +
                   std::to_string(bal));
  }
}

void testVariableAndLaggedDiffusivity(alouette::ExecutionKind exec,
                                      MPI_Comm comm, void* opaque_comm) {
  constexpr int kNx = 16;
  constexpr int kNy = 16;
  constexpr double kDt = 0.02;
  const alouette::core::BoundaryGrid grid(kNx, kNy, 2.0, 2.0, opaque_comm);
  const auto ic = std::make_shared<alouette::ExprCoefficient>(
      "0.5 + 0.3 * sin(3.141592653589793 * x / Lx)");
  const auto var_d =
      std::make_shared<alouette::ExprCoefficient>("1.0 + 0.5 * x + 0.25 * y");
  const auto var_r =
      std::make_shared<alouette::ExprCoefficient>("0.2 + 0.1 * x - 0.05 * y");
  const alouette::core::BoundaryData faces{
      alouette::core::FaceKind::Dirichlet, alouette::core::FaceKind::Dirichlet,
      0.0, 1.0, 0.2, 0.8};

  // Variable Coefficient diffusivity & source.
  {
    alouette::FieldState hs(grid, alouette::ExecutionKind::Host);
    hs.addField("u", true);
    hs.initializeField("u", *ic, 0.0);
    alouette::BoundaryEvolutionProblem hp("hp", grid, "u",
                                          alouette::ExecutionKind::Host);
    hp.setDiffusivity(var_d);
    hp.setReaction(var_r);
    addFaces(hp, faces);
    hp.initialize(hs);

    alouette::FieldState rs(grid, exec);
    rs.addField("u", true);
    rs.initializeField("u", *ic, 0.0);
    alouette::BoundaryEvolutionProblem rp("rp", grid, "u", exec);
    rp.setDiffusivity(var_d);
    rp.setReaction(var_r);
    addFaces(rp, faces);
    rp.initialize(rs);

    for (int s = 0; s < 3; ++s) {
      hp.solve(hs, s * kDt, kDt);
      rp.solve(rs, s * kDt, kDt);
    }
    requireAll(maxFieldDiff(rs.current("u"), hs.current("u"), comm) <= 1e-11,
               comm, "variable coeff diffusivity/source parity");
  }

  // Lagged target-state diffusivity expression D(u) = 1.0 + 0.5 * u.
  {
    const auto expr = alouette::ScalarExpr::compile("1.0 + 0.5 * u", {"u"});
    alouette::FieldState hs(grid, alouette::ExecutionKind::Host);
    hs.addField("u", true);
    hs.initializeField("u", *ic, 0.0);
    alouette::BoundaryEvolutionProblem hp("hp_lag", grid, "u",
                                          alouette::ExecutionKind::Host);
    hp.setDiffusivityExpr(expr);
    addFaces(hp, faces);
    hp.initialize(hs);

    alouette::FieldState rs(grid, exec);
    rs.addField("u", true);
    rs.initializeField("u", *ic, 0.0);
    alouette::BoundaryEvolutionProblem rp("rp_lag", grid, "u", exec);
    rp.setDiffusivityExpr(expr);
    addFaces(rp, faces);
    rp.initialize(rs);

    for (int s = 0; s < 3; ++s) {
      hp.solve(hs, s * kDt, kDt);
      rp.solve(rs, s * kDt, kDt);
    }
    requireAll(maxFieldDiff(rs.current("u"), hs.current("u"), comm) <= 1e-11,
               comm, "lagged ScalarExpr diffusivity parity");
  }
}

void testAssembledLoweringAndRefusals(alouette::ExecutionKind exec,
                                      int rank, int size, MPI_Comm comm,
                                      void* opaque_comm) {
  const alouette::core::BoundaryGrid grid(12, 12, 1.0, 1.0, opaque_comm);
  alouette::EquationSystem sys("p53_heat");
  sys.addField("u", alouette::FieldLayout::Nonconserved);
  alouette::Equation eq("u");
  eq.add(alouette::selfDiffusion(0.5));
  eq.add(alouette::reaction("1.0"));
  sys.addEquation(eq);
  const std::vector<alouette::BoundaryCondition> bcs = {
      alouette::BoundaryCondition::dirichlet(alouette::BoundarySide::XMin, 0.0),
      alouette::BoundaryCondition::dirichlet(alouette::BoundarySide::XMax, 1.0),
      alouette::BoundaryCondition::insulated(alouette::BoundarySide::YBoth),
  };

#ifndef ALOUETTE_HAVE_GPU
  (void)exec;
  (void)rank;
  (void)size;
  (void)bcs;
  {
    const auto plan = alouette::lowerBoundaryFv(alouette::resolve(sys));
    requireAll(!plan.execution.device_supported, comm,
               "CPU-only build reports device_supported=false");
    bool refused = false;
    try {
      alouette::BoundaryEvolutionProblem dev_p("dev", grid, "u",
                                               alouette::ExecutionKind::Device);
      (void)dev_p;
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    requireAll(refused, comm, "CPU-only build refuses Device execution");
  }
#else
  if (exec == alouette::ExecutionKind::Device) {
    const auto plan = alouette::lowerBoundaryFv(alouette::resolve(sys));
    requireAll(plan.execution.device_supported, comm,
               "GPU build reports device_supported=true");

    alouette::BoundaryFvAssemblyOptions opts;
    opts.execution = alouette::ExecutionKind::Device;
    auto dev_prob = alouette::assembleBoundaryFv(sys, grid, bcs, opts);
    alouette::FieldState dev_state(grid, alouette::ExecutionKind::Device);
    dev_state.addField("u", true);
    dev_state.initializeField("u", alouette::ConstantCoefficient(0.2), 0.0);
    dev_prob->initialize(dev_state);
    requireAll(dev_prob->solve(dev_state, 0.0, 0.05).converged, comm,
               "assembled Device boundary_fv solves");

    // Host FieldState refused on Device problem.
    alouette::FieldState host_state(grid, alouette::ExecutionKind::Host);
    host_state.addField("u", true);
    host_state.initializeField("u", alouette::ConstantCoefficient(0.2), 0.0);
    bool host_refused = false;
    try {
      dev_prob->solve(host_state, 0.0, 0.05);
    } catch (const std::invalid_argument&) {
      host_refused = true;
    }
    requireAll(host_refused, comm, "Device problem refuses Host FieldState");

    // Host-only callback refused on Device problem.
    bool fn_refused = false;
    try {
      alouette::BoundaryEvolutionProblem direct("d", grid, "u",
                                                alouette::ExecutionKind::Device);
      direct.setDiffusivityFn([](double u) { return 1.0 + u; });
    } catch (const std::invalid_argument&) {
      fn_refused = true;
    }
    requireAll(fn_refused, comm, "Device problem refuses std::function diffusivity");

    // Negative diffusivity refused collectively.
    bool neg_refused = false;
    try {
      alouette::BoundaryEvolutionProblem direct("d", grid, "u",
                                                alouette::ExecutionKind::Device);
      direct.setDiffusivityExpr(
          alouette::ScalarExpr::compile("-1.0 + 0.0 * u", {"u"}));
      addFaces(direct, {alouette::core::FaceKind::Insulated,
                        alouette::core::FaceKind::Insulated, 0, 0, 0, 0});
      direct.initialize(dev_state);
      direct.solve(dev_state, 0.0, 0.05);
    } catch (const std::runtime_error&) {
      neg_refused = true;
    }
    requireAll(neg_refused, comm, "Device problem refuses negative D(u)");

    // Device FieldState v2 checkpoint round-trip.
    const std::string ckpt =
        "test_p5_dev_fv2d_np" + std::to_string(size) + ".h5";
    alouette::saveFieldStateH5(ckpt, dev_state, 0.05, 0.05, {}, opaque_comm);
    alouette::FieldState dev_reloaded(grid, alouette::ExecutionKind::Device);
    dev_reloaded.addField("u", true);
    const auto info =
        alouette::loadFieldStateH5(ckpt, dev_reloaded, opaque_comm);
    requireAll(info.format_version == 2 && info.cell_centered &&
                   maxFieldDiff(dev_reloaded.current("u"),
                                dev_state.current("u"), comm) == 0.0,
               comm, "Device BoundaryGrid FieldState v2 round-trip");
    MPI_Barrier(comm);
    if (rank == 0) {
      std::filesystem::remove(ckpt);
    }
  }
#endif
}

void testHostPortableEngine(MPI_Comm comm, void* opaque_comm) {
  constexpr int kNx = 12;
  constexpr int kNy = 10;
  constexpr double kDt = 0.05;
  const alouette::core::BoundaryGrid grid(kNx, kNy, 1.2, 1.0, opaque_comm);
  const alouette::core::BoundaryData faces{
      alouette::core::FaceKind::Dirichlet, alouette::core::FaceKind::Dirichlet,
      0.0, 1.0, 0.25, 0.75};

  alouette::detail::FVEvolution2D<alouette::detail::HostExec> engine(grid);
  engine.setDiffusivityConstant(0.3, faces);
  alouette::Field<double> u0("u0", kNx, grid.localNy(), 1);
  alouette::Field<double> u1("u1", kNx, grid.localNy(), 1);
  std::fill_n(u0.hostData(), u0.size(), 0.4);
  const auto rep =
      engine.solveStep(u0, nullptr, 1.0 / kDt, faces, u1, 500, 1e-10, 1e-12);
  requireAll(rep.iterations > 0 && rep.residual <= 1e-12 + 1e-10 * rep.rhs_norm,
             comm, "Host FVEvolution2D engine converges");

  const double m0 = engine.integrateField(u0);
  const double m1 = engine.integrateField(u1);
  double flux = 0.0;
  for (int f = 0; f < 4; ++f) {
    flux += engine.boundaryFluxOut(f, u1, faces);
  }
  requireAll(std::fabs((m1 - m0) / kDt + flux) <= 1e-10, comm,
             "Host FVEvolution2D engine conservation balance");
}

void testStaggeredNonfiniteWrite(alouette::ExecutionKind exec, int rank,
                                 int size, MPI_Comm comm, void* opaque_comm) {
  const alouette::core::BoundaryGrid grid(8, 8, 1.0, 1.0, opaque_comm);
  alouette::FieldState state(grid, exec);
  state.addField("u", true);
  state.initializeField("u", alouette::ConstantCoefficient(3.0), 0.0);

  NonfiniteWriteProblem problem(rank, size - 1);
  problem.setInject(false);
  alouette::StaggeredCoupling coupling(opaque_comm);
  coupling.addProblem(problem);
  coupling.initialize(state);

  const alouette::SolveReport accepted = coupling.execute(state, 0.0, 0.1);
  requireAll(accepted.converged, comm, "custom finite write accepted");
  const auto [nx, ny, nz] = state.localShape();
  alouette::Field<double> snapshot("accepted_u", nx, ny, nz,
                                   state.residency());
  snapshot.copyFrom(state.current("u"));

  problem.setInject(true);
  const alouette::SolveReport rejected = coupling.execute(state, 0.1, 0.1);
  const double rejected_current_diff =
      maxFieldDiff(state.current("u"), snapshot, comm);
  const double rejected_previous_diff =
      maxFieldDiff(state.previous("u"), snapshot, comm);
  requireAll(!rejected.converged && std::isnan(rejected.residual) &&
                 rejected.failing_problem == "nonfinite_write" &&
                 rejected_current_diff == 0.0 && rejected_previous_diff == 0.0,
             comm, "rank-local custom NaN write refused with accepted rollback");

  problem.setInject(false);
  const alouette::SolveReport retry = coupling.execute(state, 0.1, 0.01);
  const double retry_integral = integrateHost(state.current("u"), grid, comm);
  const double retry_history_diff =
      maxFieldDiff(state.current("u"), state.previous("u"), comm);
  requireAll(retry.converged &&
                 std::fabs(retry_integral - 5.0 * grid.lx() * grid.ly()) <=
                     1e-12 &&
                 retry_history_diff == 0.0,
             comm, "custom smaller retry succeeds after nonfinite rollback");
}

}  // namespace

/**
 * \brief Entry point for the P5.3 Device 2D FV evolution test suite.
 * \param argc Process argument count.
 * \param argv Process argument vector (`--device` selects GPU execution).
 * \return Exit code 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  const bool want_device =
      (argc >= 2 && std::string(argv[1]) == "--device");
  if (want_device) {
    MPI_Init(&argc, &argv);
    alouette::Runtime::configureDevice(alouette::Runtime::mpiComm(), true);
  }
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

    const auto exec = want_device ? alouette::ExecutionKind::Device
                                  : alouette::ExecutionKind::Host;
    testHostPortableEngine(comm, opaque_comm);
    testFaceCombinations(exec, comm, opaque_comm);
    testVariableAndLaggedDiffusivity(exec, comm, opaque_comm);
    testAssembledLoweringAndRefusals(exec, rank, size, comm, opaque_comm);
    testStaggeredNonfiniteWrite(exec, rank, size, comm, opaque_comm);

    if (rank == 0) {
      std::printf("test_p5_device_fv2d PASSED (exec=%s, np=%d)\n",
                  want_device ? "device" : "host", size);
    }
  } catch (const std::exception& exc) {
    std::fprintf(stderr, "ERROR: %s\n", exc.what());
    exit_code = 1;
  }
  alouette::Runtime::finalize();
  if (want_device) {
    MPI_Finalize();
  }
  return exit_code;
}
