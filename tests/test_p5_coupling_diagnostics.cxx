// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_p5_coupling_diagnostics.cxx
 * \brief P5.1 tests for coupling diagnostics, refusal controls, rollback, and restart.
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
#include "alouette/models/Model.h"
#include "alouette/problems/BoundaryCondition.h"
#include "alouette/problems/BoundaryEvolutionProblem.h"
#include "alouette/problems/Coupling.h"
#include "alouette/problems/HomogenizationProblem.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/problems/Problem.h"
#include "alouette/problems/SpectralEvolutionProblem.h"
#include "alouette/problems/SteadyConductionProblem.h"
#include "free_energy_registry.h"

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

constexpr double kPi = 3.14159265358979323846;

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_p5_coupling_diagnostics: " + message);
  }
}

void requireAll(bool condition, MPI_Comm comm, const std::string& message) {
  int local = condition ? 1 : 0;
  int global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_LAND, comm);
  if (global == 0) {
    throw std::runtime_error("test_p5_coupling_diagnostics: " + message);
  }
}

void requireClose(double actual, double expected, double tol,
                  const std::string& label) {
  if (!(std::fabs(actual - expected) <= tol)) {
    throw std::runtime_error("test_p5_coupling_diagnostics mismatch in " +
                             label + ": got " + std::to_string(actual) +
                             ", expected " + std::to_string(expected) +
                             " (tol=" + std::to_string(tol) + ")");
  }
}

bool fieldsBitEqual(const alouette::Field<double>& a,
                    const alouette::Field<double>& b) {
  if (a.shape3() != b.shape3()) {
    return false;
  }
  const std::size_t n = a.size();
  if (n == 0) {
    return true;
  }
  return std::memcmp(a.hostData(), b.hostData(), n * sizeof(double)) == 0;
}

double maxFieldDiff(const alouette::Field<double>& a,
                    const alouette::Field<double>& b, MPI_Comm comm) {
  require(a.shape3() == b.shape3(), "maxFieldDiff: shape mismatch");
  const double* pa = a.hostData();
  const double* pb = b.hostData();
  const std::size_t n = a.size();
  double local_max = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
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

alouette::FieldState makeLocalState(const alouette::SpectralGrid& global_grid,
                                    void* opaque_comm) {
  auto fft = alouette::makeHeffteBackend(alouette::FftKind::R2C, global_grid.Nx,
                                         global_grid.Ny, global_grid.Nz,
                                         opaque_comm);
  const auto lo = fft->inboxLow();
  const auto hi = fft->inboxHigh();
  return alouette::FieldState(global_grid, alouette::ExecutionKind::Host,
                              hi[0] - lo[0] + 1, hi[1] - lo[1] + 1,
                              hi[2] - lo[2] + 1, lo[0], lo[1], lo[2]);
}

void initCircleOrSphere(alouette::FieldState& state,
                        const alouette::SpectralGrid& grid, bool three_d) {
  if (three_d) {
    alouette::TanhSphereCoefficient ic(0.5 * grid.Lx, 0.5 * grid.Ly,
                                       0.5 * grid.Lz, 2.5, 1.0, 1.0, -1.0);
    state.initializeField("phi", ic, 0.0);
  } else {
    alouette::TanhCircleCoefficient ic(0.5 * grid.Lx, 0.5 * grid.Ly, 4.0, 1.2,
                                       1.0, -1.0);
    state.initializeField("phi", ic, 0.0);
  }
}

class LinearFixedPointProblem final : public alouette::Problem {
 public:
  LinearFixedPointProblem(std::string name, std::string target,
                          std::string source, double alpha, double bias)
      : name_(std::move(name)),
        target_(std::move(target)),
        source_(std::move(source)),
        alpha_(alpha),
        bias_(bias) {}

  std::string name() const override { return name_; }
  std::vector<std::string> reads() const override { return {source_}; }
  std::vector<std::string> writes() const override { return {target_}; }

  alouette::SolveReport solve(alouette::FieldState& state, double /*t*/,
                              double /*dt*/) override {
    const double* src = state.current(source_).hostData();
    double* dst = state.current(target_).hostData();
    const std::size_t n = state.current(target_).size();
    for (std::size_t i = 0; i < n; ++i) {
      dst[i] = alpha_ * src[i] + bias_;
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
  std::string name_;
  std::string target_;
  std::string source_;
  double alpha_;
  double bias_;
};

class CustomDiagnosticProblem final : public alouette::Problem {
 public:
  enum class Mode { Ok, NonConverge, NanResidual, NanField, ThrowOnRank };

  CustomDiagnosticProblem(std::string name, std::string field, int rank,
                          int fail_rank)
      : name_(std::move(name)),
        field_(std::move(field)),
        rank_(rank),
        fail_rank_(fail_rank) {}

  void setMode(Mode mode, double tol = 1e-8, double res = 0.0) {
    mode_ = mode;
    tol_ = tol;
    res_ = res;
  }

  std::string name() const override { return name_; }
  std::vector<std::string> reads() const override { return {field_}; }
  std::vector<std::string> writes() const override { return {field_}; }

  alouette::SolveReport solve(alouette::FieldState& state, double /*t*/,
                              double /*dt*/) override {
    double* data = state.current(field_).hostData();
    const std::size_t n = state.current(field_).size();
    for (std::size_t i = 0; i < n; ++i) {
      data[i] += 1.0;
    }
    if (mode_ == Mode::NanField && n > 0 && rank_ == fail_rank_) {
      data[0] = std::numeric_limits<double>::quiet_NaN();
    }
    if (mode_ == Mode::ThrowOnRank && rank_ == fail_rank_) {
      throw std::runtime_error("rank-local fault in " + name_);
    }
    alouette::SolveReport report;
    report.iterations = 3;
    report.tolerance = tol_;
    if (mode_ == Mode::NonConverge) {
      report.converged = false;
      report.residual = res_;
      report.failing_problem = name_;
    } else if (mode_ == Mode::NanResidual) {
      report.converged = true;
      report.residual = std::numeric_limits<double>::quiet_NaN();
    } else {
      report.converged = true;
      report.residual = res_;
    }
    last_report_ = report;
    return report;
  }

  // Deliberately omit calling Problem::revert() to verify CouplingTrials
  // restores Problem::lastReport() even for custom subclasses.
  void revert(alouette::FieldState& /*state*/) override { ++revert_count_; }

  int revertCount() const noexcept { return revert_count_; }

 private:
  std::string name_;
  std::string field_;
  int rank_{0};
  int fail_rank_{0};
  Mode mode_{Mode::Ok};
  double tol_{1e-8};
  double res_{0.0};
  int revert_count_{0};
};

class ScalarForcingProblem final : public alouette::Problem {
 public:
  void setValue(double value) { value_ = value; }
  std::string name() const override { return "forcing_driver"; }
  std::vector<std::string> reads() const override { return {}; }
  std::vector<std::string> writes() const override { return {"forcing"}; }

  alouette::SolveReport solve(alouette::FieldState& state, double /*t*/,
                              double /*dt*/) override {
    double* data = state.current("forcing").hostData();
    std::fill_n(data, state.current("forcing").size(), value_);
    alouette::SolveReport report;
    report.converged = true;
    report.iterations = 1;
    report.residual = 0.0;
    last_report_ = report;
    return report;
  }

 private:
  double value_{0.25};
};

// Test 1: Converged analytic Picard reference + 2D/3D Staggered ABM + Hom.
void testConvergedReferences(MPI_Comm comm, void* opaque_comm) {
  constexpr int kNx = 8;
  constexpr int kNy = 8;
  constexpr double kRtol = 1e-10;
  constexpr double kExactX = 8.0 / 3.0;
  constexpr double kExactY = 10.0 / 3.0;

  const alouette::SpectralGrid grid(kNx, kNy, 1.0, 1.0);
  alouette::FieldState state = makeLocalState(grid, opaque_comm);
  state.addField("x", true);
  state.addField("y", true);
  state.initializeField("x", alouette::ConstantCoefficient(0.0), 0.0);
  state.initializeField("y", alouette::ConstantCoefficient(0.0), 0.0);

  LinearFixedPointProblem prob_x("eq_x", "x", "y", 0.5, 1.0);
  LinearFixedPointProblem prob_y("eq_y", "y", "x", 0.5, 2.0);
  alouette::PicardCoupling picard(opaque_comm, 64, kRtol);
  picard.addProblem(prob_x);
  picard.addProblem(prob_y);
  picard.initialize(state);

  const alouette::SolveReport rep = picard.execute(state, 0.0, 1.0);
  requireAll(rep.converged && rep.iterations > 1 && rep.residual < kRtol &&
                 rep.tolerance == kRtol && rep.failing_problem.empty(),
             comm, "converged Picard report contract");
  const auto& last = picard.lastReport();
  requireAll(last.converged == rep.converged &&
                 last.iterations == rep.iterations &&
                 last.residual == rep.residual &&
                 last.tolerance == rep.tolerance &&
                 last.failing_problem.empty(),
             comm, "PicardCoupling::lastReport() matches returned report");

  const double* x = state.current("x").hostData();
  const double* y = state.current("y").hostData();
  for (std::size_t i = 0; i < state.current("x").size(); ++i) {
    requireClose(x[i], kExactX, 1e-9, "Picard analytic x");
    requireClose(y[i], kExactY, 1e-9, "Picard analytic y");
  }
}

// Test 2: Forced iteration limits, rank-local exceptions, and NaN controls.
void testForcedFailuresAndNegativeControls(int rank, int size, MPI_Comm comm,
                                           void* opaque_comm) {
  const int fail_rank = size - 1;
  const alouette::SpectralGrid grid(8, 8, 1.0, 1.0);

  // 2a. Forced Picard max_iters=1 -> throws with full diagnostic metadata.
  {
    alouette::FieldState state = makeLocalState(grid, opaque_comm);
    state.addField("x", true);
    state.addField("y", true);
    state.initializeField("x", alouette::ConstantCoefficient(0.0), 0.0);
    state.initializeField("y", alouette::ConstantCoefficient(0.0), 0.0);

    LinearFixedPointProblem prob_x("eq_x", "x", "y", 0.5, 1.0);
    LinearFixedPointProblem prob_y("eq_y", "y", "x", 0.5, 2.0);
    constexpr double kRtol = 1e-12;
    alouette::PicardCoupling picard(opaque_comm, 1, kRtol);
    picard.addProblem(prob_x);
    picard.addProblem(prob_y);
    picard.initialize(state);

    bool threw = false;
    std::string what;
    try {
      (void)picard.execute(state, 0.0, 1.0);
    } catch (const std::runtime_error& e) {
      threw = true;
      what = e.what();
    }
    requireAll(threw && what.find("failed to converge") != std::string::npos &&
                   what.find("tolerance=") != std::string::npos &&
                   what.find("failing_problem=PicardCoupling") !=
                       std::string::npos,
               comm, "Picard max_iters message diagnostics");
    const auto& last = picard.lastReport();
    requireAll(!last.converged && last.iterations == 1 &&
                   std::isfinite(last.residual) && last.residual >= kRtol &&
                   last.tolerance == kRtol &&
                   last.failing_problem == "PicardCoupling",
               comm, "Picard lastReport on max_iters failure");
    requireAll(fieldsBitEqual(state.current("x"), state.previous("x")) &&
                   fieldsBitEqual(state.current("y"), state.previous("y")),
               comm, "Picard rollback restores x/y after max_iters failure");
  }

  // 2b. Forced subproblem non-convergence, NaN residual, NaN field, and
  //     rank-local throw across StaggeredCoupling and PicardCoupling.
  {
    alouette::FieldState state = makeLocalState(grid, opaque_comm);
    state.addField("u", true);
    state.initializeField("u", alouette::ConstantCoefficient(5.0), 0.0);

    CustomDiagnosticProblem prob("diag_sub", "u", rank, fail_rank);
    alouette::StaggeredCoupling staggered(opaque_comm);
    staggered.addProblem(prob);
    staggered.initialize(state);

    // Baseline accepted step to seed prob.lastReport().
    prob.setMode(CustomDiagnosticProblem::Mode::Ok, 1e-9, 1e-12);
    const alouette::SolveReport ok_rep = staggered.execute(state, 0.0, 0.1);
    requireAll(ok_rep.converged && ok_rep.tolerance == 1e-9 &&
                   ok_rep.failing_problem.empty(),
               comm, "staggered baseline accepted");
    const double accepted_res = prob.lastReport().residual;

    // Non-converging subproblem.
    prob.setMode(CustomDiagnosticProblem::Mode::NonConverge, 1e-15, 0.25);
    const alouette::SolveReport nc_rep = staggered.execute(state, 0.1, 0.1);
    requireAll(!nc_rep.converged && nc_rep.failing_problem == "diag_sub" &&
                   nc_rep.tolerance == 1e-15 && nc_rep.residual == 0.25 &&
                   nc_rep.iterations == 3,
               comm, "staggered non-convergence diagnostic");
    requireAll(!staggered.lastReport().converged &&
                   staggered.lastReport().failing_problem == "diag_sub" &&
                   prob.lastReport().converged &&
                   prob.lastReport().residual == accepted_res &&
                   fieldsBitEqual(state.current("u"), state.previous("u")),
               comm, "staggered restores custom Problem::lastReport() and field");

    // NaN residual negative control (even when subproblem claims converged=true).
    prob.setMode(CustomDiagnosticProblem::Mode::NanResidual, 1e-9, 0.0);
    const alouette::SolveReport nan_rep = staggered.execute(state, 0.1, 0.1);
    requireAll(!nan_rep.converged && std::isnan(nan_rep.residual) &&
                   nan_rep.failing_problem == "diag_sub" &&
                   !staggered.lastReport().converged &&
                   fieldsBitEqual(state.current("u"), state.previous("u")),
               comm, "staggered rejects NaN residual");

    // Rank-local NaN field negative control under StaggeredCoupling.
    prob.setMode(CustomDiagnosticProblem::Mode::NanField, 1e-9, 0.0);
    const alouette::SolveReport nan_field_rep =
        staggered.execute(state, 0.1, 0.1);
    requireAll(!nan_field_rep.converged &&
                   std::isnan(nan_field_rep.residual) &&
                   nan_field_rep.failing_problem == "diag_sub" &&
                   prob.lastReport().converged &&
                   prob.lastReport().residual == accepted_res &&
                   fieldsBitEqual(state.current("u"), state.previous("u")),
               comm, "staggered collectively rejects NaN field and rolls back");

    // Rank-local throw in StaggeredCoupling.
    prob.setMode(CustomDiagnosticProblem::Mode::ThrowOnRank, 1e-9, 0.0);
    bool threw = false;
    try {
      (void)staggered.execute(state, 0.1, 0.1);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    requireAll(threw && !staggered.lastReport().converged &&
                   staggered.lastReport().failing_problem == "diag_sub" &&
                   prob.lastReport().converged &&
                   fieldsBitEqual(state.current("u"), state.previous("u")),
               comm, "staggered rank-local throw diagnostics and rollback");

    // Non-converging subproblem under PicardCoupling names the subproblem.
    alouette::PicardCoupling picard(opaque_comm, 2, 1e-6);
    picard.addProblem(prob);
    prob.setMode(CustomDiagnosticProblem::Mode::NonConverge, 1e-12, 0.5);
    threw = false;
    std::string what;
    try {
      (void)picard.execute(state, 0.1, 0.1);
    } catch (const std::runtime_error& e) {
      threw = true;
      what = e.what();
    }
    requireAll(threw &&
                   picard.lastReport().failing_problem == "diag_sub" &&
                   what.find("failing_problem=diag_sub") != std::string::npos &&
                   picard.lastReport().tolerance == 1e-6,
               comm, "Picard names failing subproblem instead of PicardCoupling");

    // NaN residual negative control under PicardCoupling.
    prob.setMode(CustomDiagnosticProblem::Mode::NanResidual, 1e-9, 0.0);
    threw = false;
    try {
      (void)picard.execute(state, 0.1, 0.1);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    requireAll(threw && !picard.lastReport().converged &&
                   picard.lastReport().failing_problem == "diag_sub" &&
                   fieldsBitEqual(state.current("u"), state.previous("u")),
               comm, "Picard rejects NaN residual");

    // NaN field value negative control under PicardCoupling.
    prob.setMode(CustomDiagnosticProblem::Mode::NanField, 1e-9, 0.0);
    threw = false;
    try {
      (void)picard.execute(state, 0.1, 0.1);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    requireAll(threw && !picard.lastReport().converged &&
                   std::isnan(picard.lastReport().residual) &&
                   fieldsBitEqual(state.current("u"), state.previous("u")),
               comm, "Picard rejects NaN field norm");

    // Rank-local throw on sweep 1 reports iterations == 1.
    prob.setMode(CustomDiagnosticProblem::Mode::ThrowOnRank, 1e-9, 0.0);
    threw = false;
    try {
      (void)picard.execute(state, 0.1, 0.1);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    requireAll(threw && !picard.lastReport().converged &&
                   picard.lastReport().iterations == 1 &&
                   picard.lastReport().failing_problem == "diag_sub" &&
                   fieldsBitEqual(state.current("u"), state.previous("u")),
               comm, "Picard sweep-1 throw reports iterations == 1");
  }
}

void testStaggeredDiagnosticPairing(int rank, int size, MPI_Comm comm,
                                    void* opaque_comm) {
  const alouette::SpectralGrid grid(8, 8, 1.0, 1.0);
  alouette::FieldState state = makeLocalState(grid, opaque_comm);
  state.addField("u", true);
  state.addField("v", true);
  state.initializeField("u", alouette::ConstantCoefficient(0.0), 0.0);
  state.initializeField("v", alouette::ConstantCoefficient(0.0), 0.0);

  CustomDiagnosticProblem first("first", "u", rank, size - 1);
  CustomDiagnosticProblem second("second", "v", rank, size - 1);
  alouette::StaggeredCoupling coupling(opaque_comm);
  coupling.addProblem(first);
  coupling.addProblem(second);
  coupling.initialize(state);

  first.setMode(CustomDiagnosticProblem::Mode::Ok, 0.5, 0.25);
  second.setMode(CustomDiagnosticProblem::Mode::Ok, 2.0, 0.1);
  const alouette::SolveReport accepted = coupling.execute(state, 0.0, 0.1);
  requireAll(accepted.converged && accepted.residual == 0.25 &&
                 accepted.tolerance == 0.5,
             comm, "staggered success keeps residual/tolerance from one problem");

  first.setMode(CustomDiagnosticProblem::Mode::NonConverge, 0.05, 0.1);
  second.setMode(CustomDiagnosticProblem::Mode::Ok, 2.0, 0.5);
  const alouette::SolveReport rejected = coupling.execute(state, 0.1, 0.1);
  requireAll(!rejected.converged && rejected.failing_problem == "first" &&
                 rejected.residual == 0.1 && rejected.tolerance == 0.05 &&
                 fieldsBitEqual(state.current("u"), state.previous("u")) &&
                 fieldsBitEqual(state.current("v"), state.previous("v")),
             comm, "staggered failure keeps residual/tolerance from one problem");
}

// Test 3a: Legacy Spectral ABM + Homogenization cadence 2 rollback & retry.
void testLegacyAbmHomRollbackParity(bool three_d, MPI_Comm comm,
                                    void* opaque_comm) {
  constexpr int kNx2d = 16;
  constexpr int kNy2d = 16;
  constexpr int kNx3d = 8;
  constexpr int kNy3d = 8;
  constexpr int kNz3d = 8;
  constexpr double kDt = 0.025;
  constexpr int kGoodMaxIter = 500;
  constexpr double kGoodEtaTol = 1e-10;
  constexpr double kFailEtaTol = 1e-15;

  const std::string tag = three_d ? "3D" : "2D";
  const alouette::SpectralGrid grid =
      three_d ? alouette::SpectralGrid(kNx3d, kNy3d, kNz3d, 8.0, 8.0, 8.0)
              : alouette::SpectralGrid(kNx2d, kNy2d, 16.0, 16.0);

  auto setup = [&](alouette::FieldState& state,
                   alouette::SpectralEvolutionProblem& evo,
                   alouette::HomogenizationProblem& hom,
                   alouette::StaggeredCoupling& coupling, int* pp_count) {
    state.addField("phi", true);
    initCircleOrSphere(state, grid, three_d);
    std::shared_ptr<alouette::Model> model(
        alouette::generated::makeModel("spinodal_ch"));
    evo.setModel(model, {"phi"});
    alouette::Parameters ip;
    ip.set("order", 3);
    ip.set("correctors", 1);
    ip.set("fft", "r2c");
    evo.setTimeIntegrator("AdamsBashforthMoulton", ip);
    evo.addPostProcessing(std::make_unique<alouette::FunctionPostProcessing>(
        "counter",
        [pp_count](const alouette::FieldState&, double, double,
                   const alouette::Parameters&) { ++(*pp_count); }));

    hom.setPhaseField("phi", -1.0, 1.0);
    hom.setScalarMap(
        alouette::homogenization::composite::ScalarMap::HInterpolation, 1.0,
        5.0);
    hom.setCadence(2);
    alouette::Parameters hp;
    hp.set("max_iter", kGoodMaxIter);
    hp.set("eta_tol", kGoodEtaTol);
    hom.setSolverParameters(hp);

    coupling.addProblem(evo);
    coupling.addProblem(hom);
    coupling.initialize(state);
  };

  // Clean 4-step reference.
  int clean_pp = 0;
  alouette::FieldState clean_state = makeLocalState(grid, opaque_comm);
  alouette::SpectralEvolutionProblem clean_evo(
      "ch", grid, alouette::ExecutionKind::Host, opaque_comm);
  alouette::HomogenizationProblem clean_hom(
      "thermal_hom", grid, alouette::HomogenizationKind::Thermal,
      alouette::ExecutionKind::Host, opaque_comm);
  alouette::StaggeredCoupling clean_coupling(opaque_comm);
  setup(clean_state, clean_evo, clean_hom, clean_coupling, &clean_pp);

  for (int step = 0; step < 4; ++step) {
    const auto rep = clean_coupling.execute(clean_state, step * kDt, kDt);
    requireAll(rep.converged && rep.failing_problem.empty(), comm,
               tag + " clean coupled step converged");
    clean_coupling.executePostProcessings(clean_state, (step + 1) * kDt, kDt);
  }

  // Faulted trajectory: accept steps 0..1, fail step 2, verify rollback, retry 2..3.
  int retry_pp = 0;
  alouette::FieldState retry_state = makeLocalState(grid, opaque_comm);
  alouette::SpectralEvolutionProblem retry_evo(
      "ch", grid, alouette::ExecutionKind::Host, opaque_comm);
  alouette::HomogenizationProblem retry_hom(
      "thermal_hom", grid, alouette::HomogenizationKind::Thermal,
      alouette::ExecutionKind::Host, opaque_comm);
  alouette::StaggeredCoupling retry_coupling(opaque_comm);
  setup(retry_state, retry_evo, retry_hom, retry_coupling, &retry_pp);

  for (int step = 0; step < 2; ++step) {
    const auto rep = retry_coupling.execute(retry_state, step * kDt, kDt);
    requireAll(rep.converged, comm, tag + " retry warm step converged");
    retry_coupling.executePostProcessings(retry_state, (step + 1) * kDt, kDt);
  }

  // Snapshot accepted state after step 1.
  const auto [nx, ny, nz] = retry_state.localShape();
  alouette::Field<double> snap_curr("snap_curr", nx, ny, nz);
  alouette::Field<double> snap_prev("snap_prev", nx, ny, nz);
  snap_curr.copyFrom(retry_state.current("phi"));
  snap_prev.copyFrom(retry_state.previous("phi"));
  const double snap_time = retry_evo.solver().time();
  const double snap_dt = retry_evo.solver().dt();
  const double snap_lyap = retry_evo.lastReport().metrics.getDouble("lyapunov");
  const auto snap_tensor = retry_hom.lastEffectiveTensor();
  const bool snap_skipped =
      retry_hom.lastReport().metrics.getOr<bool>("skipped", false);
  const double snap_kxx =
      retry_hom.lastReport().metrics.getDoubleOr("k_eff_xx", -1.0);

  // Force thermal_hom non-convergence on step 2 (cadence evaluates at step 2).
  alouette::Parameters bad_hp;
  bad_hp.set("max_iter", 1);
  bad_hp.set("eta_tol", kFailEtaTol);
  retry_hom.setSolverParameters(bad_hp);
  const auto fail_rep = retry_coupling.execute(retry_state, 2 * kDt, kDt);
  requireAll(!fail_rep.converged &&
                 fail_rep.failing_problem == "thermal_hom" &&
                 fail_rep.tolerance == kFailEtaTol &&
                 fail_rep.residual > kFailEtaTol && fail_rep.iterations >= 1,
             comm, tag + " forced homogenization failure report");
  requireAll(!retry_coupling.lastReport().converged &&
                 retry_coupling.lastReport().failing_problem == "thermal_hom",
             comm, tag + " coupling.lastReport() matches failure");
  requireAll(fieldsBitEqual(retry_state.current("phi"), snap_curr) &&
                 fieldsBitEqual(retry_state.previous("phi"), snap_prev) &&
                 retry_evo.solver().time() == snap_time &&
                 retry_evo.solver().dt() == snap_dt &&
                 retry_evo.lastReport().metrics.getDouble("lyapunov") ==
                     snap_lyap &&
                 retry_hom.lastEffectiveTensor() == snap_tensor &&
                 retry_hom.lastReport().metrics.getOr<bool>("skipped", false) ==
                     snap_skipped &&
                 retry_hom.lastReport().metrics.getDoubleOr("k_eff_xx", -1.0) ==
                     snap_kxx &&
                 retry_pp == 2,
             comm, tag + " rollback preserves fields, clock, tensor, metrics, pp");

  // Restore parameters and complete steps 2..3.
  alouette::Parameters good_hp;
  good_hp.set("max_iter", kGoodMaxIter);
  good_hp.set("eta_tol", kGoodEtaTol);
  retry_hom.setSolverParameters(good_hp);
  for (int step = 2; step < 4; ++step) {
    const auto rep = retry_coupling.execute(retry_state, step * kDt, kDt);
    requireAll(rep.converged && rep.failing_problem.empty(), comm,
               tag + " post-rollback step converged");
    retry_coupling.executePostProcessings(retry_state, (step + 1) * kDt, kDt);
  }

  requireAll(fieldsBitEqual(retry_state.current("phi"),
                            clean_state.current("phi")) &&
                 fieldsBitEqual(retry_state.previous("phi"),
                                clean_state.previous("phi")) &&
                 retry_evo.solver().time() == clean_evo.solver().time() &&
                 retry_evo.lastReport().metrics.getDouble("lyapunov") ==
                     clean_evo.lastReport().metrics.getDouble("lyapunov") &&
                 retry_hom.lastEffectiveTensor() ==
                     clean_hom.lastEffectiveTensor() &&
                 retry_pp == clean_pp,
             comm, tag + " retry matches clean ABM + Hom reference bit-identically");
}

// Test 3b: Assembled EquationSystem ABM + Picard rollback & retry parity.
void testAssembledAbmPicardRollbackParity(MPI_Comm comm, void* opaque_comm) {
  constexpr double kDt = 0.125;
  constexpr double kTol = 1e-12;
  const alouette::SpectralGrid grid(12, 10, 2.0, 3.0);

  auto make_model = []() {
    alouette::EquationSystem sys("p5_reaction");
    sys.addField("u", alouette::FieldLayout::Conserved);
    sys.addInput("T", alouette::FieldLayout::Nonconserved);
    sys.addEquation(
        alouette::reactionDiffusion("u", 0.5, 0.25, "T - u*u"));
    return alouette::assembleSpectral(sys);
  };

  auto build = [&](std::unique_ptr<alouette::FieldState>& state,
                   std::shared_ptr<alouette::SpectralModel>& model,
                   alouette::SpectralEvolutionProblem& evo,
                   ScalarForcingProblem& forcing) {
    model = make_model();
    evo.setModel(model, {"u", "T"});
    alouette::Parameters ip;
    ip.set("dt", kDt);
    ip.set("order", 3);
    ip.set("correctors", 1);
    evo.setTimeIntegrator("AdamsBashforthMoulton", ip);
    state = std::make_unique<alouette::FieldState>(
        makeLocalState(grid, opaque_comm));
    state->addField("u", true);
    state->addField("forcing", false);
    state->initializeField("u", alouette::ConstantCoefficient(0.4), 0.0);
    state->initializeField("forcing", alouette::ConstantCoefficient(0.25), 0.0);
    state->update();
    evo.setModel(model, {"u", "forcing"});
    forcing.setValue(0.25);
  };

  std::unique_ptr<alouette::FieldState> clean_state;
  std::shared_ptr<alouette::SpectralModel> clean_model;
  alouette::SpectralEvolutionProblem clean_evo(
      "eq_abm", grid, alouette::ExecutionKind::Host, opaque_comm);
  ScalarForcingProblem clean_forcing;
  build(clean_state, clean_model, clean_evo, clean_forcing);
  alouette::PicardCoupling clean_picard(opaque_comm, 6, kTol);
  clean_picard.addProblem(clean_evo);
  clean_picard.addProblem(clean_forcing);
  clean_picard.initialize(*clean_state);

  std::unique_ptr<alouette::FieldState> retry_state;
  std::shared_ptr<alouette::SpectralModel> retry_model;
  alouette::SpectralEvolutionProblem retry_evo(
      "eq_abm", grid, alouette::ExecutionKind::Host, opaque_comm);
  ScalarForcingProblem retry_forcing;
  build(retry_state, retry_model, retry_evo, retry_forcing);
  alouette::PicardCoupling retry_picard(opaque_comm, 6, kTol);
  retry_picard.addProblem(retry_evo);
  retry_picard.addProblem(retry_forcing);
  retry_picard.initialize(*retry_state);

  for (int step = 0; step < 2; ++step) {
    const double val = 0.25 + 0.05 * step;
    clean_forcing.setValue(val);
    retry_forcing.setValue(val);
    requireAll(clean_picard.execute(*clean_state, step * kDt, kDt).converged &&
                   retry_picard.execute(*retry_state, step * kDt, kDt).converged,
               comm, "assembled ABM warm steps");
  }

  // Force Picard failure on step 2 with max_iters=1.
  alouette::PicardCoupling short_picard(opaque_comm, 1, kTol);
  short_picard.addProblem(retry_evo);
  short_picard.addProblem(retry_forcing);
  retry_forcing.setValue(0.6);
  bool threw = false;
  try {
    (void)short_picard.execute(*retry_state, 2 * kDt, kDt);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  requireAll(threw && !short_picard.lastReport().converged &&
                 short_picard.lastReport().failing_problem == "PicardCoupling",
             comm, "assembled ABM forced Picard failure");

  // Retry step 2 and advance step 3.
  for (int step = 2; step < 4; ++step) {
    const double val = 0.25 + 0.05 * step;
    clean_forcing.setValue(val);
    retry_forcing.setValue(val);
    requireAll(clean_picard.execute(*clean_state, step * kDt, kDt).converged &&
                   retry_picard.execute(*retry_state, step * kDt, kDt).converged,
               comm, "assembled ABM retry steps");
  }

  requireAll(maxFieldDiff(retry_state->current("u"), clean_state->current("u"),
                          comm) <= 1e-12 &&
                 maxFieldDiff(retry_state->previous("u"),
                              clean_state->previous("u"), comm) <= 1e-12 &&
                 retry_evo.solver().time() == clean_evo.solver().time(),
             comm, "assembled ABM retry matches clean reference");
}

// Test 3c: 2D BoundaryEvolutionProblem + SteadyConductionProblem Picard rollback.
void testBoundaryFvPicardRollbackParity(MPI_Comm comm, void* opaque_comm) {
  constexpr int kNx = 12;
  constexpr int kNy = 12;
  constexpr double kDt = 0.05;
  constexpr double kRtol = 1e-10;

  const alouette::core::BoundaryGrid bgrid(kNx, kNy, 1.0, 1.0, opaque_comm);

  auto setup = [&](alouette::FieldState& state,
                   alouette::BoundaryEvolutionProblem& b_ev,
                   alouette::SteadyConductionProblem& steady) {
    state.addField("u", true);
    state.addField("T", true);
    state.initializeField("u", alouette::ConstantCoefficient(0.5), 0.0);
    state.initializeField("T", alouette::ConstantCoefficient(300.0), 0.0);

    b_ev.setDiffusivity(0.2);
    b_ev.setMassScale(1.0);
    b_ev.addBoundaryCondition(
        alouette::BoundaryCondition::dirichlet(alouette::BoundarySide::XMin, 0.0));
    b_ev.addBoundaryCondition(
        alouette::BoundaryCondition::dirichlet(alouette::BoundarySide::XMax, 1.0));
    b_ev.addBoundaryCondition(
        alouette::BoundaryCondition::insulated(alouette::BoundarySide::YBoth));

    steady.setConductivityField("u", [](double u) { return 1.0 + u; });
    steady.addBoundaryCondition(alouette::BoundaryCondition::dirichlet(
        alouette::BoundarySide::XMin, 300.0));
    steady.addBoundaryCondition(alouette::BoundaryCondition::dirichlet(
        alouette::BoundarySide::XMax, 400.0));
    steady.addBoundaryCondition(
        alouette::BoundaryCondition::insulated(alouette::BoundarySide::YBoth));
  };

  alouette::FieldState clean_state(bgrid, alouette::ExecutionKind::Host);
  alouette::BoundaryEvolutionProblem clean_ev("b_ev", bgrid, "u");
  alouette::SteadyConductionProblem clean_steady("steady", bgrid, "T");
  setup(clean_state, clean_ev, clean_steady);
  alouette::PicardCoupling clean_picard(opaque_comm, 12, kRtol);
  clean_picard.addProblem(clean_ev);
  clean_picard.addProblem(clean_steady);
  clean_picard.initialize(clean_state);

  alouette::FieldState retry_state(bgrid, alouette::ExecutionKind::Host);
  alouette::BoundaryEvolutionProblem retry_ev("b_ev", bgrid, "u");
  alouette::SteadyConductionProblem retry_steady("steady", bgrid, "T");
  setup(retry_state, retry_ev, retry_steady);
  alouette::PicardCoupling retry_picard(opaque_comm, 12, kRtol);
  retry_picard.addProblem(retry_ev);
  retry_picard.addProblem(retry_steady);
  retry_picard.initialize(retry_state);

  // Accept step 0 on both.
  requireAll(clean_picard.execute(clean_state, 0.0, kDt).converged &&
                 retry_picard.execute(retry_state, 0.0, kDt).converged,
             comm, "boundary FV Picard step 0");

  // Force failure on step 1 via max_iters=1.
  alouette::PicardCoupling short_picard(opaque_comm, 1, kRtol);
  short_picard.addProblem(retry_ev);
  short_picard.addProblem(retry_steady);
  bool threw = false;
  try {
    (void)short_picard.execute(retry_state, kDt, kDt);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  requireAll(threw && !short_picard.lastReport().converged &&
                 short_picard.lastReport().failing_problem == "PicardCoupling" &&
                 fieldsBitEqual(retry_state.current("u"),
                                retry_state.previous("u")) &&
                 fieldsBitEqual(retry_state.current("T"),
                                retry_state.previous("T")),
             comm, "boundary FV Picard rollback restores u and T");

  // Retry step 1.
  requireAll(clean_picard.execute(clean_state, kDt, kDt).converged &&
                 retry_picard.execute(retry_state, kDt, kDt).converged,
             comm, "boundary FV Picard retry step 1");

  requireAll(maxFieldDiff(retry_state.current("u"), clean_state.current("u"),
                          comm) <= 1e-12 &&
                 maxFieldDiff(retry_state.current("T"),
                              clean_state.current("T"), comm) <= 1e-12 &&
                 maxFieldDiff(retry_state.previous("u"),
                              clean_state.previous("u"), comm) <= 1e-12 &&
                 maxFieldDiff(retry_state.previous("T"),
                              clean_state.previous("T"), comm) <= 1e-12,
             comm, "boundary FV Picard retry matches clean reference");
}

void testStaggeredNonfiniteBuiltInRetry(MPI_Comm comm, void* opaque_comm) {
  constexpr int kNx = 32;
  constexpr int kNy = 32;
  constexpr int kSubsteps = 50;
  constexpr double kBadDt = 500.0;
  constexpr double kRetryDt = 0.05;
  const alouette::SpectralGrid grid(kNx, kNy, 32.0, 32.0);

  auto setup = [&](alouette::FieldState& state,
                   alouette::SpectralEvolutionProblem& evo,
                   alouette::StaggeredCoupling& coupling) {
    state.addField("phi", true);
    state.initializeField(
        "phi", alouette::TanhCircleCoefficient(16.0, 16.0, 8.0, 1.2, 1.0, -1.0),
        0.0);
    std::shared_ptr<alouette::Model> model(
        alouette::generated::makeModel("spinodal_ch"));
    evo.setModel(model, {"phi"});
    evo.setTimeIntegrator(
        "StabilizedSemiImplicit",
        alouette::Parameters{{"fft", "r2c"}, {"substeps", kSubsteps}});
    coupling.addProblem(evo);
    coupling.initialize(state);
  };

  alouette::FieldState clean_state = makeLocalState(grid, opaque_comm);
  alouette::SpectralEvolutionProblem clean_evo(
      "ch", grid, alouette::ExecutionKind::Host, opaque_comm);
  alouette::StaggeredCoupling clean_coupling(opaque_comm);
  setup(clean_state, clean_evo, clean_coupling);

  alouette::FieldState retry_state = makeLocalState(grid, opaque_comm);
  alouette::SpectralEvolutionProblem retry_evo(
      "ch", grid, alouette::ExecutionKind::Host, opaque_comm);
  alouette::StaggeredCoupling retry_coupling(opaque_comm);
  setup(retry_state, retry_evo, retry_coupling);

  requireAll(clean_evo.solver().substeps() == kSubsteps &&
                 retry_evo.solver().substeps() == kSubsteps,
             comm, "built-in retry test configures fifty substeps");

  // One outer step performs fifty inner updates of dt=10 from the bounded IC.
  const alouette::SolveReport failed =
      retry_coupling.execute(retry_state, 0.0, kBadDt);
  requireAll(!failed.converged && std::isnan(failed.residual) &&
                 failed.failing_problem == "ch",
             comm, "built-in spectral evolution produces a nonfinite trial");
  requireAll(fieldsBitEqual(retry_state.current("phi"),
                            clean_state.current("phi")) &&
                 fieldsBitEqual(retry_state.previous("phi"),
                                clean_state.previous("phi")) &&
                 retry_evo.solver().time() == clean_evo.solver().time() &&
                 retry_evo.solver().dt() == clean_evo.solver().dt() &&
                 retry_evo.solver().substeps() == clean_evo.solver().substeps(),
             comm, "nonfinite built-in trial preserves bounded initial state");

  const alouette::SolveReport clean_retry =
      clean_coupling.execute(clean_state, 0.0, kRetryDt);
  const alouette::SolveReport retry =
      retry_coupling.execute(retry_state, 0.0, kRetryDt);
  requireAll(clean_retry.converged && retry.converged,
             comm, "smaller retry after built-in nonfinite trial converges");
  requireAll(fieldsBitEqual(retry_state.current("phi"),
                            clean_state.current("phi")) &&
                 fieldsBitEqual(retry_state.previous("phi"),
                                clean_state.previous("phi")) &&
                 retry_evo.solver().time() == clean_evo.solver().time() &&
                 retry_evo.solver().dt() == clean_evo.solver().dt() &&
                 retry_evo.solver().substeps() == clean_evo.solver().substeps(),
             comm, "smaller retry matches fresh clean path bit-identically");
}

// Test 4: HDF5 FieldState restart after rollback-and-retry.
void testRestartAfterRollbackAndRetry(int rank, int size, MPI_Comm comm,
                                      void* opaque_comm) {
  constexpr int kNx = 16;
  constexpr int kNy = 16;
  constexpr double kDt = 0.025;
  const alouette::SpectralGrid grid(kNx, kNy, 16.0, 16.0);
  const std::string tmp_dir =
      "test_p5_coupling_ckpt_np" + std::to_string(size);
  const std::string ckpt_path = tmp_dir + "/state.h5";

  if (rank == 0) {
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
  }
  MPI_Barrier(comm);

  auto setup_ssi = [&](alouette::FieldState& state,
                       alouette::SpectralEvolutionProblem& evo,
                       alouette::HomogenizationProblem& hom,
                       alouette::StaggeredCoupling& coupling) {
    state.addField("phi", true);
    initCircleOrSphere(state, grid, false);
    std::shared_ptr<alouette::Model> model(
        alouette::generated::makeModel("spinodal_ch"));
    evo.setModel(model, {"phi"});
    evo.setTimeIntegrator("StabilizedSemiImplicit",
                          alouette::Parameters{{"fft", "r2c"}});
    hom.setPhaseField("phi", -1.0, 1.0);
    hom.setScalarMap(
        alouette::homogenization::composite::ScalarMap::HInterpolation, 1.0,
        4.0);
    hom.setCadence(1);
    alouette::Parameters hp;
    hp.set("max_iter", 500);
    hp.set("eta_tol", 1e-10);
    hom.setSolverParameters(hp);
    coupling.addProblem(evo);
    coupling.addProblem(hom);
    coupling.initialize(state);
  };

  // Clean 4-step reference.
  alouette::FieldState clean_state = makeLocalState(grid, opaque_comm);
  alouette::SpectralEvolutionProblem clean_evo(
      "ch", grid, alouette::ExecutionKind::Host, opaque_comm);
  alouette::HomogenizationProblem clean_hom(
      "thermal_hom", grid, alouette::HomogenizationKind::Thermal,
      alouette::ExecutionKind::Host, opaque_comm);
  alouette::StaggeredCoupling clean_coupling(opaque_comm);
  setup_ssi(clean_state, clean_evo, clean_hom, clean_coupling);
  for (int step = 0; step < 4; ++step) {
    requireAll(clean_coupling.execute(clean_state, step * kDt, kDt).converged,
               comm, "restart clean step");
  }

  // Fault on step 1, rollback, retry step 1, checkpoint, resume into fresh objects.
  alouette::FieldState run_state = makeLocalState(grid, opaque_comm);
  alouette::SpectralEvolutionProblem run_evo(
      "ch", grid, alouette::ExecutionKind::Host, opaque_comm);
  alouette::HomogenizationProblem run_hom(
      "thermal_hom", grid, alouette::HomogenizationKind::Thermal,
      alouette::ExecutionKind::Host, opaque_comm);
  alouette::StaggeredCoupling run_coupling(opaque_comm);
  setup_ssi(run_state, run_evo, run_hom, run_coupling);

  requireAll(run_coupling.execute(run_state, 0.0, kDt).converged, comm,
             "restart run step 0");

  alouette::Parameters bad_hp;
  bad_hp.set("max_iter", 1);
  bad_hp.set("eta_tol", 1e-15);
  run_hom.setSolverParameters(bad_hp);
  requireAll(!run_coupling.execute(run_state, kDt, kDt).converged, comm,
             "restart forced failure at step 1");

  alouette::Parameters good_hp;
  good_hp.set("max_iter", 500);
  good_hp.set("eta_tol", 1e-10);
  run_hom.setSolverParameters(good_hp);
  const auto retry1 = run_coupling.execute(run_state, kDt, kDt);
  requireAll(retry1.converged, comm, "restart retry step 1");
  alouette::saveFieldStateH5(ckpt_path, run_state, 2 * kDt, kDt, retry1.metrics,
                             opaque_comm);

  alouette::FieldState resumed_state = makeLocalState(grid, opaque_comm);
  alouette::SpectralEvolutionProblem resumed_evo(
      "ch", grid, alouette::ExecutionKind::Host, opaque_comm);
  alouette::HomogenizationProblem resumed_hom(
      "thermal_hom", grid, alouette::HomogenizationKind::Thermal,
      alouette::ExecutionKind::Host, opaque_comm);
  alouette::StaggeredCoupling resumed_coupling(opaque_comm);
  setup_ssi(resumed_state, resumed_evo, resumed_hom, resumed_coupling);
  const auto info =
      alouette::loadFieldStateH5(ckpt_path, resumed_state, opaque_comm);
  requireAll(std::fabs(info.time - 2 * kDt) <= 1e-15 &&
                 std::fabs(info.dt - kDt) <= 1e-15,
             comm, "restart checkpoint clock");
  resumed_coupling.initialize(resumed_state);

  for (int step = 2; step < 4; ++step) {
    requireAll(
        resumed_coupling.execute(resumed_state, step * kDt, kDt).converged,
        comm, "restart resumed step");
  }

  requireAll(fieldsBitEqual(resumed_state.current("phi"),
                            clean_state.current("phi")) &&
                 fieldsBitEqual(resumed_state.previous("phi"),
                                clean_state.previous("phi")) &&
                 resumed_hom.lastEffectiveTensor() ==
                     clean_hom.lastEffectiveTensor(),
             comm, "restarted coupled run matches clean reference bit-identically");

  MPI_Barrier(comm);
  if (rank == 0) {
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
  }
}

}  // namespace

/**
 * \brief Entry point for the P5.1 coupling diagnostics and rollback tests.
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

    testConvergedReferences(comm, opaque_comm);
    testForcedFailuresAndNegativeControls(rank, size, comm, opaque_comm);
    testStaggeredDiagnosticPairing(rank, size, comm, opaque_comm);
    testLegacyAbmHomRollbackParity(/*three_d=*/false, comm, opaque_comm);
    testLegacyAbmHomRollbackParity(/*three_d=*/true, comm, opaque_comm);
    testAssembledAbmPicardRollbackParity(comm, opaque_comm);
    testBoundaryFvPicardRollbackParity(comm, opaque_comm);
    testStaggeredNonfiniteBuiltInRetry(comm, opaque_comm);
    testRestartAfterRollbackAndRetry(rank, size, comm, opaque_comm);

    if (rank == 0) {
      std::printf("test_p5_coupling_diagnostics PASSED (np=%d)\n", size);
    }
  } catch (const std::exception& exc) {
    std::fprintf(stderr, "ERROR: %s\n", exc.what());
    exit_code = 1;
  }
  alouette::Runtime::finalize();
  return exit_code;
}
