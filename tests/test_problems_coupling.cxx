// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_problems_coupling.cxx
 * \brief Wave 3 tests for Problem, Coupling, PostProcessing, and homogenization.
 * \author Tommaso Barani
 */

#include "alouette/core/Coefficient.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/models/Model.h"
#include "alouette/problems/Coupling.h"
#include "alouette/problems/HomogenizationProblem.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/problems/Problem.h"
#include "alouette/problems/SpectralEvolutionProblem.h"
#include "free_energy_registry.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

/**
 * \brief Throw if a test condition is false.
 * \param condition Condition that must hold.
 * \param message   Failure description included in the exception.
 */
void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_problems_coupling failed: " + message);
  }
}

/**
 * \brief Verify two scalar values match within an absolute tolerance.
 * \param actual   Computed value.
 * \param expected Reference value.
 * \param tol      Non-negative absolute tolerance.
 * \param label    Diagnostic label for error reporting.
 */
void requireClose(double actual, double expected, double tol,
                   const std::string& label) {
  if (!(std::fabs(actual - expected) <= tol)) {
    throw std::runtime_error("test_problems_coupling mismatch in " + label +
                             ": got " + std::to_string(actual) +
                             ", expected " + std::to_string(expected) +
                             " (tol=" + std::to_string(tol) + ")");
  }
}

/**
 * \brief Build a local `FieldState` matching the r2c heFFTe pencil layout.
 * \param global_grid Global periodic spectral grid.
 * \param opaque_comm Opaque MPI communicator pointer.
 * \return FieldState sized and offset to match this rank's r2c pencil slab.
 */
alouette::FieldState makeLocalState(const alouette::SpectralGrid& global_grid,
                                      void* opaque_comm) {
  auto fft = alouette::makeHeffteBackend(alouette::FftKind::R2C,
                                           global_grid.Nx, global_grid.Ny,
                                           global_grid.Nz, opaque_comm);
  const auto lo = fft->inboxLow();
  const auto hi = fft->inboxHigh();
  const int lnx = hi[0] - lo[0] + 1;
  const int lny = hi[1] - lo[1] + 1;
  const int lnz = hi[2] - lo[2] + 1;
  return alouette::FieldState(global_grid, alouette::ExecutionKind::Host, lnx,
                              lny, lnz, lo[0], lo[1], lo[2]);
}

/**
 * \brief Compute the globally integrated mass of a real Host field.
 * \param field Local field slab.
 * \param geom  Geometry metadata supplying cell spacing.
 * \param comm  MPI communicator for the global sum.
 * \return Global volume integral of `field`.
 */
double globalMass(const alouette::Field<double>& field,
                   const alouette::CoefficientGrid& geom, MPI_Comm comm) {
  const double* data = field.hostData();
  const std::size_t n = field.size();
  double local_sum = 0.0;
  for (std::size_t idx = 0; idx < n; ++idx) {
    local_sum += data[idx];
  }
  double global_sum = 0.0;
  MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
  return global_sum * geom.dx() * geom.dy() * geom.dz();
}

/**
 * \brief Test exact bit equality between two equal-shaped Host fields.
 * \param a First field.
 * \param b Second field.
 * \return True if shapes match and raw byte contents are identical.
 */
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

/**
 * \brief Check symmetry, bounds, and positive definiteness of a thermal tensor.
 * \param tensor Row-major 3x3 conductivity tensor (9 entries).
 * \param dim    Spatial dimension (2 or 3).
 * \param k_min  Lower phase conductivity bound.
 * \param k_max  Upper phase conductivity bound.
 * \param label  Diagnostic label for error messages.
 */
void checkThermalTensorSpd(const std::vector<double>& tensor, int dim,
                              double k_min, double k_max,
                              const std::string& label) {
  constexpr std::size_t kTensorSize = 9;
  constexpr double kBoundTol = 1e-6;
  constexpr double kSymTol = 1e-5;

  require(tensor.size() == kTensorSize, label + ": expected 9 entries");
  for (int i = 0; i < dim; ++i) {
    for (int j = 0; j < dim; ++j) {
      const double entry = tensor[static_cast<std::size_t>(i * 3 + j)];
      require(std::isfinite(entry), label + ": non-finite tensor entry");
    }
    const double diag = tensor[static_cast<std::size_t>(i * 3 + i)];
    require(diag > 0.0, label + ": diagonal entry must be positive");
    require(diag >= k_min - kBoundTol && diag <= k_max + kBoundTol,
            label + ": diagonal entry outside [k_min, k_max]");
    for (int j = i + 1; j < dim; ++j) {
      const double hij = tensor[static_cast<std::size_t>(i * 3 + j)];
      const double hji = tensor[static_cast<std::size_t>(j * 3 + i)];
      requireClose(hij, hji, kSymTol * k_max, label + " symmetry");
    }
  }

  const double m1 = tensor[0];
  const double m2 = tensor[0] * tensor[4] - tensor[1] * tensor[3];
  require(m1 > 0.0 && m2 > 0.0, label + ": leading 2x2 minor not positive");
  if (dim == 3) {
    const double m3 =
        tensor[0] * (tensor[4] * tensor[8] - tensor[5] * tensor[7]) -
        tensor[1] * (tensor[3] * tensor[8] - tensor[5] * tensor[6]) +
        tensor[2] * (tensor[3] * tensor[7] - tensor[4] * tensor[6]);
    require(m3 > 0.0, label + ": 3x3 determinant not positive");
  }
}

/**
 * \brief Trivial linear fixed-point problem updating `target = 0.5 * source + bias`.
 */
class LinearFixedPointProblem final : public alouette::Problem {
 public:
  /**
   * \brief Construct a coupled linear update problem.
   * \param name   Problem identifier.
   * \param target Field written by this problem.
   * \param source Field read by this problem.
   * \param alpha  Linear coupling multiplier.
   * \param bias   Constant additive term.
   */
  LinearFixedPointProblem(std::string name, std::string target,
                          std::string source, double alpha, double bias)
      : name_(std::move(name)),
        target_(std::move(target)),
        source_(std::move(source)),
        alpha_(alpha),
        bias_(bias) {}

  /// \copydoc alouette::Problem::name
  std::string name() const override { return name_; }

  /// \copydoc alouette::Problem::reads
  std::vector<std::string> reads() const override { return {source_}; }

  /// \copydoc alouette::Problem::writes
  std::vector<std::string> writes() const override { return {target_}; }

  /// \copydoc alouette::Problem::solve
  alouette::SolveReport solve(alouette::FieldState& state, double /*t*/,
                              double /*dt*/) override {
    const double* src = state.current(source_).hostData();
    double* dst = state.current(target_).hostData();
    const std::size_t n = state.current(target_).size();
    for (std::size_t idx = 0; idx < n; ++idx) {
      dst[idx] = alpha_ * src[idx] + bias_;
    }
    alouette::SolveReport report;
    report.converged = true;
    report.iterations = 1;
    report.residual = 0.0;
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

/**
 * \brief Test problem that mutates state and throws on a selected rank and call.
 */
class FaultInjectProblem final : public alouette::Problem {
 public:
  /**
   * \brief Construct a fault-injecting problem for MPI rollback tests.
   * \param name         Problem identifier.
   * \param field        Field mutated during `solve()`.
   * \param rank         Current MPI rank.
   * \param fail_rank    Rank that throws on the failing call.
   * \param fail_on_call 1-based call index on which `fail_rank` throws.
   */
  FaultInjectProblem(std::string name, std::string field, int rank,
                     int fail_rank, int fail_on_call)
      : name_(std::move(name)),
        field_(std::move(field)),
        rank_(rank),
        fail_rank_(fail_rank),
        fail_on_call_(fail_on_call) {}

  /// \copydoc alouette::Problem::name
  std::string name() const override { return name_; }

  /// \copydoc alouette::Problem::reads
  std::vector<std::string> reads() const override { return {field_}; }

  /// \copydoc alouette::Problem::writes
  std::vector<std::string> writes() const override { return {field_}; }

  /// \copydoc alouette::Problem::solve
  alouette::SolveReport solve(alouette::FieldState& state, double /*t*/,
                              double /*dt*/) override {
    ++call_count_;
    double* data = state.current(field_).hostData();
    const std::size_t n = state.current(field_).size();
    const double shift = 10.0 * static_cast<double>(rank_ + 1);
    for (std::size_t idx = 0; idx < n; ++idx) {
      data[idx] += shift;
    }
    if (call_count_ == fail_on_call_ && rank_ == fail_rank_) {
      throw std::runtime_error("injected failure on rank " +
                               std::to_string(rank_));
    }
    alouette::SolveReport report;
    report.converged = true;
    report.iterations = 1;
    report.residual = 0.0;
    last_report_ = report;
    return report;
  }

  /// \copydoc alouette::Problem::revert
  void revert(alouette::FieldState& /*state*/) override { ++revert_count_; }

  /**
   * \brief Number of times `revert()` was invoked on this rank.
   * \return Rollback invocation count.
   */
  int revertCount() const noexcept { return revert_count_; }

 private:
  std::string name_;
  std::string field_;
  int rank_{0};
  int fail_rank_{1};
  int fail_on_call_{2};
  int call_count_{0};
  int revert_count_{0};
};

/**
 * \brief Test user-owned explicit loop with `SpectralEvolutionProblem`.
 * \param three_d     True for 3D (`Nz = 8`), false for 2D (`Nz = 1`).
 * \param comm        MPI communicator for global reductions.
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testExplicitSpectralLoop(bool three_d, MPI_Comm comm,
                                 void* opaque_comm) {
  constexpr int kNx2d = 32;
  constexpr int kNy2d = 32;
  constexpr int kNx3d = 16;
  constexpr int kNy3d = 16;
  constexpr int kNz3d = 8;
  constexpr double kLx = 16.0;
  constexpr double kLy = 16.0;
  constexpr double kLz = 8.0;
  constexpr double kDt = 0.05;
  constexpr int kSteps2d = 8;
  constexpr int kSteps3d = 6;
  constexpr double kMassTol = 1e-10;
  constexpr double kLyapTol = 1e-11;

  const alouette::SpectralGrid grid =
      three_d ? alouette::SpectralGrid(kNx3d, kNy3d, kNz3d, kLx, kLy, kLz)
              : alouette::SpectralGrid(kNx2d, kNy2d, kLx, kLy);
  alouette::FieldState state = makeLocalState(grid, opaque_comm);
  state.addField("phi", /*with_history=*/true);

  const double kx = 2.0 * kPi / kLx;
  const double ky = 2.0 * kPi / kLy;
  const double kz = three_d ? (2.0 * kPi / kLz) : 0.0;
  alouette::SineCoefficient ic(0.0, 0.1, kx, ky, kz);
  state.initializeField("phi", ic, 0.0);

  std::shared_ptr<alouette::Model> model(
      alouette::generated::makeModel("spinodal_ch"));
  require(model != nullptr, "spinodal_ch model must exist");

  alouette::SpectralEvolutionProblem evo(
      three_d ? "spinodal_3d" : "spinodal_2d", grid,
      alouette::ExecutionKind::Host, opaque_comm);
  evo.setModel(model, {"phi"});
  evo.initialize(state);

  const double mass0 = globalMass(state.current("phi"), state.geometry(), comm);
  double prev_lyap = evo.lyapunov();
  require(std::isfinite(prev_lyap), "initial Lyapunov must be finite");
  const double lyap0 = prev_lyap;

  const int n_steps = three_d ? kSteps3d : kSteps2d;
  double t = 0.0;
  for (int step = 0; step < n_steps; ++step) {
    const alouette::SolveReport report = evo.solve(state, t, kDt);
    require(report.converged, "SpectralEvolutionProblem step must converge");
    require(!fieldsBitEqual(state.current("phi"), state.previous("phi")),
            "solve() must update current relative to previous");

    const double lyap = report.metrics.getDouble("lyapunov");
    require(std::isfinite(lyap), "step Lyapunov must be finite");
    require(lyap <= prev_lyap + kLyapTol,
            "Lyapunov must not increase for spinodal_ch");
    prev_lyap = lyap;

    state.update();
    require(fieldsBitEqual(state.current("phi"), state.previous("phi")),
            "FieldState::update() must copy current -> previous bit-identically");

    const double mass = globalMass(state.current("phi"), state.geometry(), comm);
    requireClose(mass, mass0, kMassTol,
                  three_d ? "3D CH mass conservation" : "2D CH mass conservation");
    t += kDt;
  }

  require(prev_lyap < lyap0,
          three_d ? "3D Lyapunov must strictly decrease"
                  : "2D Lyapunov must strictly decrease");
}

/**
 * \brief Test `StaggeredCoupling` combining spectral evolution and thermal homogenization.
 * \param three_d     True for 3D (`Nz = 8`), false for 2D (`Nz = 1`).
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testStaggeredSpectralThermal(bool three_d, void* opaque_comm) {
  constexpr int kNx = 16;
  constexpr int kNy = 16;
  constexpr int kNz3d = 8;
  constexpr double kLx = 16.0;
  constexpr double kLy = 16.0;
  constexpr double kLz = 8.0;
  constexpr double k0 = 1.0;
  constexpr double k1 = 5.0;
  constexpr double kDt = 0.05;
  constexpr int kSteps2d = 3;
  constexpr int kSteps3d = 2;

  const alouette::SpectralGrid grid =
      three_d ? alouette::SpectralGrid(kNx, kNy, kNz3d, kLx, kLy, kLz)
              : alouette::SpectralGrid(kNx, kNy, kLx, kLy);
  alouette::FieldState state = makeLocalState(grid, opaque_comm);
  state.addField("phi", /*with_history=*/true);

  if (three_d) {
    alouette::TanhSphereCoefficient ic(0.5 * kLx, 0.5 * kLy, 0.5 * kLz, 3.0,
                                       1.0, 1.0, -1.0);
    state.initializeField("phi", ic, 0.0);
  } else {
    alouette::TanhCircleCoefficient ic(0.5 * kLx, 0.5 * kLy, 4.0, 1.0, 1.0,
                                       -1.0);
    state.initializeField("phi", ic, 0.0);
  }

  std::shared_ptr<alouette::Model> model(
      alouette::generated::makeModel("spinodal_ch"));
  alouette::SpectralEvolutionProblem evo(
      three_d ? "staggered_ch_3d" : "staggered_ch_2d", grid,
      alouette::ExecutionKind::Host, opaque_comm);
  evo.setModel(model, {"phi"});

  alouette::HomogenizationProblem hom(
      three_d ? "staggered_therm_3d" : "staggered_therm_2d", grid,
      alouette::HomogenizationKind::Thermal, alouette::ExecutionKind::Host,
      opaque_comm);
  hom.setPhaseField("phi", -1.0, 1.0);
  hom.setScalarMap(alouette::homogenization::composite::ScalarMap::HInterpolation,
                     k0, k1);

  alouette::StaggeredCoupling coupling(opaque_comm);
  coupling.addProblem(evo);
  coupling.addProblem(hom);
  coupling.initialize(state);

  const int n_steps = three_d ? kSteps3d : kSteps2d;
  const int dim = three_d ? 3 : 2;
  for (int step = 0; step < n_steps; ++step) {
    const alouette::SolveReport report =
        coupling.execute(state, static_cast<double>(step) * kDt, kDt);
    require(report.converged, "StaggeredCoupling spectral+thermal must converge");
    checkThermalTensorSpd(hom.lastEffectiveTensor(), dim,
                             std::min(k0, k1), std::max(k0, k1),
                             three_d ? "3D thermal k_eff" : "2D thermal k_eff");
  }
}

/**
 * \brief Test 2D elastic homogenization via `HomogenizationProblem`.
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testElasticHomogenization2d(void* opaque_comm) {
  constexpr int kNx = 16;
  constexpr int kNy = 16;
  constexpr double kLx = 1.0;
  constexpr double kLy = 1.0;
  constexpr double kE0 = 100.0;
  constexpr double kNu0 = 0.30;
  constexpr double kE1 = 200.0;
  constexpr double kNu1 = 0.25;
  constexpr std::size_t kElasticSize = 36;

  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  alouette::FieldState state = makeLocalState(grid, opaque_comm);
  state.addField("phi", /*with_history=*/true);

  alouette::TanhCircleCoefficient ic(0.5 * kLx, 0.5 * kLy, 0.25, 0.08, 1.0,
                                     0.0);
  state.initializeField("phi", ic, 0.0);

  alouette::HomogenizationProblem hom(
      "elastic_2d", grid, alouette::HomogenizationKind::Elastic,
      alouette::ExecutionKind::Host, opaque_comm);
  hom.setPhaseField("phi", 0.0, 1.0);
  hom.setElasticIsotropicPhases(kE0, kNu0, kE1, kNu1);
  hom.initialize(state);

  const alouette::SolveReport report = hom.solve(state, 0.0, 1.0);
  require(report.converged, "2D elastic homogenization must converge");

  const auto& c_eff = hom.lastEffectiveTensor();
  require(c_eff.size() == kElasticSize, "elastic C_eff must have 36 entries");
  require(c_eff[0] > 0.0 && std::isfinite(c_eff[0]), "C_eff_00 must be positive");
  require(c_eff[7] > 0.0 && std::isfinite(c_eff[7]), "C_eff_11 must be positive");
  require(c_eff[35] > 0.0 && std::isfinite(c_eff[35]), "C_eff_55 must be positive");

  requireClose(report.metrics.getDouble("C_eff_00"), c_eff[0], 1e-12,
                "metric C_eff_00");
  requireClose(report.metrics.getDouble("C_eff_11"), c_eff[7], 1e-12,
                "metric C_eff_11");
  requireClose(report.metrics.getDouble("C_eff_55"), c_eff[35], 1e-12,
                "metric C_eff_55");
}

/**
 * \brief Fill a Host field slab with one uniform value on every rank.
 * \param state FieldState owning the field.
 * \param name  Field name to overwrite.
 * \param value Uniform value written to every local voxel.
 */
void fillUniform(alouette::FieldState& state, const std::string& name,
                 double value) {
  double* data = state.current(name).hostData();
  const std::size_t n = state.current(name).size();
  for (std::size_t idx = 0; idx < n; ++idx) {
    data[idx] = value;
  }
}

/**
 * \brief Regression: cadence 2 advances once per accepted step across trials.
 *
 * Two solve() calls inside one trial must share a single run/skip decision:
 * with cadence 2 the first trial (accepted step 0) evaluates both solves and
 * the second solve picks up a changed phase field, the next trial (accepted
 * step 1) skips while keeping the accepted tensor, and the following trial
 * (accepted step 2) evaluates again. Uniform phase fields give the analytic
 * anchors k_eff equal to the respective phase conductivity.
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testHomogenizationCadencePerAcceptedStep(void* opaque_comm) {
  constexpr int kNx = 8;
  constexpr int kNy = 8;
  constexpr double kLx = 1.0;
  constexpr double kLy = 1.0;
  constexpr double kProp0 = 2.0;
  constexpr double kProp1 = 7.0;
  constexpr double kDt = 0.125;
  constexpr double kAnchorTol = 2.0e-7;

  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  alouette::FieldState state = makeLocalState(grid, opaque_comm);
  state.addField("phi", /*with_history=*/true);

  alouette::HomogenizationProblem hom(
      "cadence_per_accepted_step", grid, alouette::HomogenizationKind::Thermal,
      alouette::ExecutionKind::Host, opaque_comm);
  hom.setPhaseField("phi", 0.0, 1.0);
  hom.setScalarMap(
      alouette::homogenization::composite::ScalarMap::Threshold, kProp0,
      kProp1);
  hom.setCadence(2);
  alouette::Parameters cell_options;
  cell_options.set("max_iter", 300);
  cell_options.set("eta_tol", 1.0e-11);
  hom.setSolverParameters(cell_options);
  hom.initialize(state);

  // Accepted step 0: cadence runs; both solves of the trial must evaluate.
  fillUniform(state, "phi", 0.0);
  hom.beginTrial(state, kDt);
  const alouette::SolveReport first = hom.solve(state, 0.0, kDt);
  require(first.converged, "cadence trial: first solve must converge");
  require(!first.metrics.getOr<bool>("skipped", true),
          "cadence trial: accepted step 0 must evaluate");
  requireClose(first.metrics.getDouble("k_eff_xx"), kProp0, kAnchorTol,
               "cadence trial: uniform phase-0 k_eff_xx");
  require(hom.trialEffectiveTensor().size() == 9,
          "cadence trial: pending tensor must have 9 entries");
  requireClose(hom.trialEffectiveTensor()[0], kProp0, kAnchorTol,
               "cadence trial: pending tensor after first solve");
  require(hom.lastEffectiveTensor().empty(),
          "cadence trial: accepted tensor published before commit");

  // Changed phase inside the same trial: the second solve shares the run
  // decision and must re-evaluate against the new phase.
  fillUniform(state, "phi", 1.0);
  const alouette::SolveReport second = hom.solve(state, 0.0, kDt);
  require(second.converged, "cadence trial: second solve must converge");
  require(!second.metrics.getOr<bool>("skipped", true),
          "cadence trial: second solve of a running trial must evaluate");
  requireClose(second.metrics.getDouble("k_eff_xx"), kProp1, kAnchorTol,
               "cadence trial: second solve must see the changed phase");
  requireClose(hom.trialEffectiveTensor()[0], kProp1, kAnchorTol,
               "cadence trial: pending tensor after second solve");
  hom.update(state);
  const std::vector<double> accepted = hom.lastEffectiveTensor();
  require(accepted.size() == 9,
          "cadence trial: committed tensor must have 9 entries");
  requireClose(accepted[0], kProp1, kAnchorTol,
               "cadence trial: committed k_eff_xx after first trial");
  requireClose(accepted[4], kProp1, kAnchorTol,
               "cadence trial: committed k_eff_yy after first trial");

  // Accepted step 1: cadence skips; the accepted tensor must survive.
  hom.beginTrial(state, kDt);
  const alouette::SolveReport skipped = hom.solve(state, kDt, kDt);
  require(skipped.converged, "cadence trial: skipped report must converge");
  require(skipped.metrics.getOr<bool>("skipped", false),
          "cadence trial: accepted step 1 must skip");
  require(!skipped.metrics.contains("k_eff_xx"),
          "cadence trial: skipped report must not carry tensor metrics");
  require(hom.trialEffectiveTensor() == accepted,
          "cadence trial: skipped step lost the accepted tensor");
  hom.update(state);
  require(hom.lastEffectiveTensor() == accepted,
          "cadence trial: skipped commit changed the accepted tensor");

  // Accepted step 2: the trial after the skipped step evaluates again.
  fillUniform(state, "phi", 0.0);
  hom.beginTrial(state, kDt);
  const alouette::SolveReport third = hom.solve(state, 2.0 * kDt, kDt);
  require(third.converged, "cadence trial: post-skip solve must converge");
  require(!third.metrics.getOr<bool>("skipped", true),
          "cadence trial: accepted step 2 must evaluate after the skip");
  requireClose(third.metrics.getDouble("k_eff_xx"), kProp0, kAnchorTol,
               "cadence trial: post-skip k_eff_xx");
  requireClose(hom.trialEffectiveTensor()[0], kProp0, kAnchorTol,
               "cadence trial: post-skip pending tensor");
  hom.update(state);
  requireClose(hom.lastEffectiveTensor()[0], kProp0, kAnchorTol,
               "cadence trial: post-skip committed tensor");

  // A coefficient change must supersede a skip without advancing the clock.
  hom.beginTrial(state, 0.0);
  require(hom.solve(state, 3.0 * kDt, 0.0).metrics.getOr<bool>("skipped", false),
          "cadence trial: expected an initial skip");
  hom.setTrialConductivity(kProp1, kProp0);
  require(hom.trialEffectiveTensor().empty(),
          "cadence trial: override exposed the skipped tensor");
  const auto forced = hom.solve(state, 3.0 * kDt, 0.0);
  requireClose(forced.metrics.getDouble("k_eff_xx"), kProp1, kAnchorTol,
               "cadence trial: override did not force evaluation");
  hom.revert(state);
  requireClose(hom.lastEffectiveTensor()[0], kProp0, kAnchorTol,
               "cadence trial: rejected override changed accepted tensor");
}

/**
 * \brief Test `PicardCoupling` on the linear fixed-point system
 *        `x = 0.5*y + 1`, `y = 0.5*x + 2` (exact solution `(8/3, 10/3)`).
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testPicardLinearFixedPoint(void* opaque_comm) {
  constexpr int kNx = 8;
  constexpr int kNy = 8;
  constexpr int kMaxIters = 64;
  constexpr double kRtol = 1e-10;
  constexpr double kExactX = 8.0 / 3.0;
  constexpr double kExactY = 10.0 / 3.0;
  constexpr double kTol = 1e-9;

  const alouette::SpectralGrid grid(kNx, kNy, 1.0, 1.0);
  alouette::FieldState state = makeLocalState(grid, opaque_comm);
  state.addField("x", /*with_history=*/true);
  state.addField("y", /*with_history=*/true);

  alouette::ConstantCoefficient zero(0.0);
  state.initializeField("x", zero, 0.0);
  state.initializeField("y", zero, 0.0);

  LinearFixedPointProblem prob_x("eq_x", "x", "y", 0.5, 1.0);
  LinearFixedPointProblem prob_y("eq_y", "y", "x", 0.5, 2.0);

  alouette::PicardCoupling picard(opaque_comm, kMaxIters, kRtol);
  picard.addProblem(prob_x);
  picard.addProblem(prob_y);
  picard.initialize(state);

  const alouette::SolveReport report = picard.execute(state, 0.0, 1.0);
  require(report.converged, "PicardCoupling linear fixed point must converge");
  require(report.iterations > 1, "PicardCoupling must iterate more than once");
  require(report.residual < kRtol, "PicardCoupling residual must meet rtol");

  const double* x_data = state.current("x").hostData();
  const double* y_data = state.current("y").hostData();
  const std::size_t n = state.current("x").size();
  for (std::size_t idx = 0; idx < n; ++idx) {
    requireClose(x_data[idx], kExactX, kTol, "Picard fixed-point x");
    requireClose(y_data[idx], kExactY, kTol, "Picard fixed-point y");
  }
  require(fieldsBitEqual(state.current("x"), state.previous("x")),
          "PicardCoupling must commit x history on convergence");
  require(fieldsBitEqual(state.current("y"), state.previous("y")),
          "PicardCoupling must commit y history on convergence");
}

/**
 * \brief Test VTI, CSV, and HDF5 checkpoint post-processing plus state round-trip.
 * \param rank        Current MPI rank.
 * \param size        Total MPI rank count.
 * \param comm        MPI communicator.
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testPostProcessingAndCheckpoint(int rank, int size, MPI_Comm comm,
                                         void* opaque_comm) {
  constexpr int kNx = 16;
  constexpr int kNy = 16;
  constexpr double kTime = 0.25;
  constexpr double kDt = 0.05;
  constexpr double kMetricEnergy = -0.123456;
  constexpr int kMetricIter = 4;

  const std::string out_dir =
      "test_problems_coupling_out_np" + std::to_string(size);
  const std::string vti_dir = out_dir + "/vti";
  const std::string csv_path = out_dir + "/diag.csv";
  const std::string ckpt_path = out_dir + "/state.h5";

  if (rank == 0) {
    std::error_code ec;
    std::filesystem::remove_all(out_dir, ec);
  }
  MPI_Barrier(comm);

  const alouette::SpectralGrid grid(kNx, kNy, 2.0, 2.0);
  alouette::FieldState state = makeLocalState(grid, opaque_comm);
  state.addField("phi", /*with_history=*/true);
  state.addField("c", /*with_history=*/true);

  alouette::SineCoefficient phi_prev(0.1, 0.2, kPi, kPi);
  alouette::SineCoefficient phi_curr(0.2, 0.3, kPi, kPi);
  alouette::RampCoefficient c_prev(0.5, 0.1, 0.0);
  alouette::RampCoefficient c_curr(0.6, 0.2, -0.05);

  state.project("phi", phi_prev, 0.0);
  state.project("c", c_prev, 0.0);
  state.update();
  state.project("phi", phi_curr, kTime);
  state.project("c", c_curr, kTime);

  alouette::Parameters metrics;
  metrics.set("lyapunov", kMetricEnergy);
  metrics.set("iter", kMetricIter);

  alouette::VtiPostProcessing vti_pp(vti_dir, "snap", {"phi", "c"}, 1,
                                     opaque_comm);
  alouette::CsvDiagnosticsPostProcessing csv_pp(csv_path, {"phi", "c"},
                                                opaque_comm, 1);
  alouette::CheckpointPostProcessing ckpt_pp(ckpt_path, 1, opaque_comm);

  vti_pp.execute(state, kTime, kDt, metrics);
  csv_pp.execute(state, kTime, kDt, metrics);
  ckpt_pp.execute(state, kTime, kDt, metrics);
  MPI_Barrier(comm);

  if (rank == 0) {
    require(std::filesystem::exists(vti_dir + "/snap.pvd"),
            "VtiPostProcessing must write .pvd collector");
    bool found_frame = false;
    for (const auto& entry : std::filesystem::directory_iterator(vti_dir)) {
      const std::string ext = entry.path().extension().string();
      if (ext == ".vti" || ext == ".pvti") {
        found_frame = true;
      }
    }
    require(found_frame, "VtiPostProcessing must write .vti/.pvti frame");

    std::ifstream csv(csv_path);
    require(csv.is_open(), "CsvDiagnosticsPostProcessing must create CSV");
    std::string header;
    std::string row;
    std::getline(csv, header);
    std::getline(csv, row);
    require(header.find("phi_mass,phi_min,phi_max") != std::string::npos,
            "CSV header must include phi diagnostics");
    require(header.find("c_mass,c_min,c_max") != std::string::npos,
            "CSV header must include c diagnostics");
    require(header.find("lyapunov") != std::string::npos,
            "CSV header must include metric key 'lyapunov'");
    require(!row.empty(), "CSV must contain a diagnostic data row");
  }

  alouette::FieldState restored = makeLocalState(grid, opaque_comm);
  restored.addField("phi", /*with_history=*/true);
  restored.addField("c", /*with_history=*/true);

  // Only rank zero has a bad path. All ranks must reject it before entering
  // parallel HDF5, and the same communicator must remain usable for a retry.
  int rejected = 0;
  try {
    (void)alouette::loadFieldStateH5(rank == 0 ? "" : ckpt_path, restored,
                                    opaque_comm);
  } catch (const std::invalid_argument& error) {
    rejected = std::string(error.what()).find("path must not be empty") !=
               std::string::npos;
  }
  int all_rejected = 0;
  MPI_Allreduce(&rejected, &all_rejected, 1, MPI_INT, MPI_MIN, comm);
  require(all_rejected == 1, "empty checkpoint path must fail on every rank");

  // Keep the element count unchanged so even an unchecked writer cannot
  // overread. Only rank zero has the wrong shape.
  const auto check_shape = [&](alouette::Field<double>& slot, const std::string& label) {
    const auto shape = slot.shape3();
    alouette::Field<double> replacement("reshaped", 1, shape[0] * shape[1]);
    if (rank == 0) std::swap(slot, replacement);
    const auto invalid_path = out_dir + "/invalid_shape.h5";
    rejected = 0;
    try {
      alouette::saveFieldStateH5(invalid_path, restored, kTime, kDt, metrics,
                                 opaque_comm);
    } catch (const std::runtime_error& error) {
      rejected = std::string(error.what()).find("shape mismatch " + label) !=
                 std::string::npos;
    }
    if (rank == 0) std::swap(slot, replacement);
    MPI_Allreduce(&rejected, &all_rejected, 1, MPI_INT, MPI_MIN, comm);
    require(all_rejected == 1, "reshaped field must fail on every rank");
    require(!std::filesystem::exists(invalid_path) &&
                !std::filesystem::exists(invalid_path + ".tmp"),
            "shape refusal must precede checkpoint creation");
  };
  check_shape(restored.previous("c"), "previous/c");
  check_shape(restored.current("phi"), "current/phi");

  if (size > 1) {
    const auto disputed = out_dir + "/disputed.h5";
    const auto require_mismatch = [&](const auto& operation) {
      int refused = 0;
      try {
        operation();
      } catch (const std::invalid_argument& error) {
        refused = std::string(error.what()).find("mismatch with rank 0") !=
                  std::string::npos;
      }
      MPI_Allreduce(&refused, &all_rejected, 1, MPI_INT, MPI_MIN, comm);
      require(all_rejected == 1, "checkpoint disagreement must fail on all ranks");
    };
    require_mismatch([&] {
      alouette::saveFieldStateH5(disputed, state, rank == 0 ? kTime : kTime + kDt,
                                 kDt, metrics, opaque_comm);
    });
    auto inconsistent = makeLocalState(grid, opaque_comm);
    inconsistent.addField("phi", rank == 0);
    require_mismatch([&] {
      alouette::saveFieldStateH5(disputed, inconsistent, kTime, kDt, metrics,
                                 opaque_comm);
    });
    require(!std::filesystem::exists(disputed) &&
                !std::filesystem::exists(disputed + ".tmp"),
            "metadata refusal must precede checkpoint creation");
    require_mismatch([&] {
      (void)alouette::loadFieldStateH5(rank == 0 ? ckpt_path : disputed, restored,
                                       opaque_comm);
    });
  }

  // The last history target is read-only on one rank. No earlier field may
  // change, even on ranks where every destination is writable.
  auto& last = restored.previous("c");
  auto writable = std::move(last);
  auto binding = writable.binding();
  if (rank == 0) binding.access = alouette::FieldAccessMode::ReadOnly;
  last = alouette::Field<double>::borrow(binding);
  auto& first = restored.current("phi");
  std::fill_n(first.data(), first.size(), -17.0);
  rejected = 0;
  try {
    (void)alouette::loadFieldStateH5(ckpt_path, restored, opaque_comm);
  } catch (const std::exception& error) {
    rejected = std::string(error.what()).find("read-only") != std::string::npos;
  }
  const int intact =
      rejected && std::all_of(first.data(), first.data() + first.size(),
                              [](double x) { return x == -17.0; });
  MPI_Allreduce(&intact, &all_rejected, 1, MPI_INT, MPI_MIN, comm);
  require(all_rejected == 1, "read-only restore must fail without partial updates");
  last = std::move(writable);

  const alouette::FieldStateCheckpointInfo info =
      alouette::loadFieldStateH5(ckpt_path, restored, opaque_comm);

  requireClose(info.time, kTime, 1e-15, "checkpoint time");
  requireClose(info.dt, kDt, 1e-15, "checkpoint dt");
  requireClose(info.metrics.getDouble("lyapunov"), kMetricEnergy, 1e-15,
                "checkpoint metric lyapunov");
  require(info.metrics.get<int>("iter") == kMetricIter,
          "checkpoint metric iter");
  require(fieldsBitEqual(restored.current("phi"), state.current("phi")),
          "checkpoint current phi must round-trip bit-identically");
  require(fieldsBitEqual(restored.previous("phi"), state.previous("phi")),
          "checkpoint previous phi must round-trip bit-identically");
  require(fieldsBitEqual(restored.current("c"), state.current("c")),
          "checkpoint current c must round-trip bit-identically");
  require(fieldsBitEqual(restored.previous("c"), state.previous("c")),
          "checkpoint previous c must round-trip bit-identically");

#ifdef ALOUETTE_HAVE_GPU
  const auto& g = state.geometry();
  alouette::FieldState device(grid, alouette::ExecutionKind::Device, g.local_nx,
                              g.local_ny, g.local_nz, g.ox0, g.oy0, g.oz0);
  device.addField("phi", true);
  device.addField("c", true);
  auto scratch = state.current("phi");
  std::fill_n(scratch.data(), scratch.size(), -17.0);
  device.current("phi").copyFrom(scratch);
  device.previous("c").copyFrom(scratch);
  {
    // Only rank zero leases a checkpoint source. Peers must stop before
    // collective dataset creation, and the original file must remain usable.
    const auto attempt_save = [&] {
      try {
        alouette::saveFieldStateH5(ckpt_path, device, kTime, kDt, metrics,
                                   opaque_comm);
      } catch (const std::runtime_error& error) {
        return std::string(error.what()).find("lease") != std::string::npos;
      }
      return false;
    };
    if (rank == 0) {
      const auto lease = device.previous("c").readHost();
      rejected = attempt_save();
    } else {
      rejected = attempt_save();
    }
    MPI_Allreduce(&rejected, &all_rejected, 1, MPI_INT, MPI_MIN, comm);
    require(all_rejected == 1, "leased checkpoint source must fail on every rank");
  }
  {
    const auto lease = device.previous("c").readHost();
    rejected = 0;
    try {
      (void)alouette::loadFieldStateH5(ckpt_path, device, opaque_comm);
    } catch (const std::exception& error) {
      rejected = std::string(error.what()).find("lease") != std::string::npos;
    }
    auto actual = scratch;
    actual.copyFrom(device.current("phi"));
    require(rejected && fieldsBitEqual(actual, scratch),
            "active device lease must prevent partial restore");
  }
  (void)alouette::loadFieldStateH5(ckpt_path, device, opaque_comm);
  for (const auto& name : state.fieldNames()) {
    scratch.copyFrom(device.current(name));
    require(fieldsBitEqual(scratch, state.current(name)), "device current retry");
    scratch.copyFrom(device.previous(name));
    require(fieldsBitEqual(scratch, state.previous(name)), "device history retry");
  }
#endif

  MPI_Barrier(comm);
  if (rank == 0) {
    std::error_code ec;
    std::filesystem::remove_all(out_dir, ec);
  }
}

/**
 * \brief Verify the Host-only MGIS guard rejects non-Host execution.
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testMgisHostOnlyGuard(void* opaque_comm) {
  const alouette::SpectralGrid grid(8, 8, 1.0, 1.0);

  alouette::HomogenizationProblem host_hom(
      "mgis_guard_host", grid, alouette::HomogenizationKind::Elastic,
      alouette::ExecutionKind::Host, opaque_comm);
  host_hom.setMgisHostOnlyGuard(true);

  alouette::HomogenizationProblem dev_hom(
      "mgis_guard_device", grid, alouette::HomogenizationKind::Elastic,
      alouette::ExecutionKind::Device, opaque_comm);
  bool threw = false;
  try {
    dev_hom.setMgisHostOnlyGuard(true);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "setMgisHostOnlyGuard(true) must throw for Device");
}

/**
 * \brief Verify collective transactional rollback under staggered and Picard coupling.
 * \param rank        Current MPI rank.
 * \param size        Total MPI rank count.
 * \param comm        MPI communicator.
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testMpiTransactionalRollback(int rank, int size, MPI_Comm comm,
                                     void* opaque_comm) {
  if (size < 2) {
    return;
  }
  const alouette::SpectralGrid grid(8, 8, 1.0, 1.0);

  // Case 1: StaggeredCoupling rollback on step 2 (rank 1 throws).
  {
    alouette::FieldState state = makeLocalState(grid, opaque_comm);
    state.addField("phi", /*with_history=*/true);
    alouette::ConstantCoefficient init_val(1.0);
    state.initializeField("phi", init_val, 0.0);

    FaultInjectProblem prob("staggered_fault", "phi", rank, /*fail_rank=*/1,
                            /*fail_on_call=*/2);
    alouette::StaggeredCoupling coupling(opaque_comm);
    coupling.addProblem(prob);
    coupling.initialize(state);

    const alouette::SolveReport step1 = coupling.execute(state, 0.0, 0.1);
    require(step1.converged, "staggered rollback step 1 must succeed");
    require(prob.revertCount() == 0,
            "staggered revertCount must be 0 after step 1");

    bool caught = false;
    try {
      (void)coupling.execute(state, 0.1, 0.1);
    } catch (const std::runtime_error&) {
      caught = true;
    }
    int local_caught = caught ? 1 : 0;
    int all_caught = 0;
    MPI_Allreduce(&local_caught, &all_caught, 1, MPI_INT, MPI_LAND, comm);
    require(all_caught == 1,
            "all ranks must catch std::runtime_error on staggered failure");
    require(prob.revertCount() == 1,
            "problem.revert() must run on every rank after staggered failure");
    require(fieldsBitEqual(state.current("phi"), state.previous("phi")),
            "staggered rollback must restore current == previous bit-identically");
  }

  // Case 2: PicardCoupling rollback on step 2 (rank 1 throws).
  {
    alouette::FieldState state = makeLocalState(grid, opaque_comm);
    state.addField("phi", /*with_history=*/true);
    alouette::ConstantCoefficient init_val(2.0);
    state.initializeField("phi", init_val, 0.0);

    FaultInjectProblem prob("picard_fault", "phi", rank, /*fail_rank=*/1,
                            /*fail_on_call=*/2);
    alouette::PicardCoupling picard(opaque_comm, /*max_iters=*/5,
                                    /*rtol=*/1e-12);
    picard.addProblem(prob);
    picard.initialize(state);

    // Step 1 converges after 1 sweep? No, first sweep changes phi by shift != 0,
    // so set max_iters=5 and let a separate problem run without throwing on step 1.
    // To guarantee step 1 commits before step 2 throws, inject on call 2 with a
    // clean step 1 via a dedicated loose tolerance.
    alouette::PicardCoupling picard_step1(opaque_comm, /*max_iters=*/1,
                                          /*rtol=*/1e6);
    picard_step1.addProblem(prob);
    const alouette::SolveReport step1 = picard_step1.execute(state, 0.0, 0.1);
    require(step1.converged, "picard rollback step 1 must succeed");
    require(prob.revertCount() == 0,
            "picard revertCount must be 0 after step 1");

    bool caught = false;
    try {
      (void)picard.execute(state, 0.1, 0.1);
    } catch (const std::runtime_error&) {
      caught = true;
    }
    int local_caught = caught ? 1 : 0;
    int all_caught = 0;
    MPI_Allreduce(&local_caught, &all_caught, 1, MPI_INT, MPI_LAND, comm);
    require(all_caught == 1,
            "all ranks must catch std::runtime_error on picard failure");
    require(prob.revertCount() == 1,
            "problem.revert() must run on every rank after picard failure");
    require(fieldsBitEqual(state.current("phi"), state.previous("phi")),
            "picard rollback must restore current == previous bit-identically");
  }
}

}  // namespace

/**
 * \brief Entry point for the Wave 3 problems/coupling test suite.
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

    testExplicitSpectralLoop(/*three_d=*/false, comm, opaque_comm);
    testExplicitSpectralLoop(/*three_d=*/true, comm, opaque_comm);
    testStaggeredSpectralThermal(/*three_d=*/false, opaque_comm);
    testStaggeredSpectralThermal(/*three_d=*/true, opaque_comm);
    testElasticHomogenization2d(opaque_comm);
    testHomogenizationCadencePerAcceptedStep(opaque_comm);
    testPicardLinearFixedPoint(opaque_comm);
    testPostProcessingAndCheckpoint(rank, size, comm, opaque_comm);
    testMgisHostOnlyGuard(opaque_comm);
    testMpiTransactionalRollback(rank, size, comm, opaque_comm);

    if (rank == 0) {
      std::printf("test_problems_coupling PASSED (np=%d)\n", size);
    }
  } catch (const std::exception& exc) {
    std::fprintf(stderr, "ERROR: %s\n", exc.what());
    exit_code = 1;
  }
  alouette::Runtime::finalize();
  return exit_code;
}
