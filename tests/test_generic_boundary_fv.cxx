// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_generic_boundary_fv.cxx
 * \brief Wave 3 tests for SteadyConductionProblem, BoundaryEvolutionProblem,
 *        and staggered FV coupling on shared BoundaryGrid and FieldState.
 * \author Tommaso Barani
 */

#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Coefficient.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Runtime.h"
#include "alouette/problems/BoundaryCondition.h"
#include "alouette/problems/BoundaryEvolutionProblem.h"
#include "alouette/problems/Coupling.h"
#include "alouette/problems/SteadyConductionProblem.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

constexpr double kPi = 3.14159265358979323846;

/**
 * \brief Throw if a test condition is false.
 * \param condition Condition that must hold.
 * \param message   Failure description included in the exception.
 */
void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_generic_boundary_fv failed: " + message);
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
    throw std::runtime_error("test_generic_boundary_fv mismatch in " + label +
                             ": got " + std::to_string(actual) +
                             ", expected " + std::to_string(expected) +
                             " (tol=" + std::to_string(tol) + ")");
  }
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
 * \brief Compute the global L2 norm of a field on a `BoundaryGrid`.
 * \param field Local field slab in row layout.
 * \param grid  Shared boundary grid providing cell measure and communicator.
 * \return Globally reduced discrete L2 norm.
 */
double globalL2(const alouette::Field<double>& field,
                 const alouette::core::BoundaryGrid& grid) {
  const double* data = field.hostData();
  const std::size_t n = field.size();
  double local_sq = 0.0;
  for (std::size_t idx = 0; idx < n; ++idx) {
    local_sq += data[idx] * data[idx];
  }
  // Sanctioned opaque void* -> MPI_Comm boundary conversion.
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(grid.communicator());
  double global_sq = 0.0;
  MPI_Allreduce(&local_sq, &global_sq, 1, MPI_DOUBLE, MPI_SUM, comm);
  return std::sqrt(global_sq * grid.cellMeasure());
}

/**
 * \brief Verify linear analytical profile and heat balance for constant `k`.
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testSteadyConductionLinear(void* opaque_comm) {
  constexpr int kNx = 16;
  constexpr int kNy = 16;
  constexpr double kLx = 2.0;
  constexpr double kLy = 4.0;
  constexpr double kCond = 3.5;
  constexpr double kTBottom = 100.0;
  constexpr double kTTop = 200.0;
  constexpr double kProfileTol = 1e-10;
  constexpr double kBalanceTol = 1e-10;

  alouette::core::BoundaryGrid grid(kNx, kNy, kLx, kLy, opaque_comm);
  alouette::FieldState state(grid, alouette::ExecutionKind::Host);
  state.addField("T", /*with_history=*/true);

  alouette::SteadyConductionProblem cond("steady_linear", grid, "T");
  cond.setConductivity(std::make_shared<alouette::ConstantCoefficient>(kCond));
  cond.addBoundaryCondition(
      alouette::BoundaryCondition::insulated(alouette::BoundarySide::XBoth));
  cond.addBoundaryCondition(alouette::BoundaryCondition::dirichlet(
      alouette::BoundarySide::YMin, kTBottom));
  cond.addBoundaryCondition(alouette::BoundaryCondition::dirichlet(
      alouette::BoundarySide::YMax, kTTop));

  alouette::Parameters solver_params;
  solver_params.set("rtol", 1e-13);
  solver_params.set("atol", 1e-14);
  solver_params.set("max_iter", 500);
  cond.setSolverParameters(solver_params);
  cond.initialize(state);

  const alouette::SolveReport report = cond.solve(state, 0.0, 0.0);
  require(report.converged, "steady linear conduction must converge");

  const auto& temp = state.current("T");
  const int lny = grid.localNy();
  const int y0 = grid.localY0();
  for (int j = 0; j < lny; ++j) {
    const double y = grid.yCenter(y0 + j);
    const double exact = kTBottom + (kTTop - kTBottom) * (y / kLy);
    for (int i = 0; i < kNx; ++i) {
      requireClose(temp.host(i, j), exact, kProfileTol,
                    "linear temperature profile");
    }
  }

  const double expected_flux = kCond * ((kTTop - kTBottom) / kLy) * kLx;
  const double balance_err = report.metrics.getDouble("balance_error");
  requireClose(balance_err, 0.0, kBalanceTol, "steady linear balance_error");
  requireClose(report.metrics.getDouble("heat_out_top"), -expected_flux,
                kBalanceTol, "steady linear heat_out_top");
  requireClose(report.metrics.getDouble("heat_out_bottom"), expected_flux,
                kBalanceTol, "steady linear heat_out_bottom");
}

/**
 * \brief Verify field-mapped conductivity and non-zero volumetric heat source.
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testSteadyConductionMappedSource(void* opaque_comm) {
  constexpr int kNx = 16;
  constexpr int kNy = 16;
  constexpr double kLx = 1.0;
  constexpr double kLy = 2.0;
  constexpr double kSource = 10.0;
  constexpr double kTWall = 50.0;
  constexpr double kBalanceTol = 1e-8;

  alouette::core::BoundaryGrid grid(kNx, kNy, kLx, kLy, opaque_comm);
  alouette::FieldState state(grid, alouette::ExecutionKind::Host);
  state.addField("phi", /*with_history=*/true);
  state.addField("T", /*with_history=*/true);

  alouette::RampCoefficient phi_ic(0.25, 0.0, 0.5 / kLy);
  state.initializeField("phi", phi_ic, 0.0);

  alouette::SteadyConductionProblem cond("steady_mapped", grid, "T");
  cond.setConductivityField(
      "phi", [](double phi) { return 1.0 + 3.0 * phi; });
  cond.setSource(std::make_shared<alouette::ConstantCoefficient>(kSource));
  cond.addBoundaryCondition(
      alouette::BoundaryCondition::insulated(alouette::BoundarySide::XBoth));
  cond.addBoundaryCondition(alouette::BoundaryCondition::dirichlet(
      alouette::BoundarySide::YBoth, kTWall));

  alouette::Parameters solver_params;
  solver_params.set("rtol", 1e-12);
  solver_params.set("atol", 1e-13);
  cond.setSolverParameters(solver_params);
  cond.initialize(state);

  const alouette::SolveReport report = cond.solve(state, 0.0, 0.0);
  require(report.converged, "mapped steady conduction must converge");

  const double expected_src_integral = kSource * kLx * kLy;
  requireClose(report.metrics.getDouble("sourceIntegral"),
                expected_src_integral, 1e-12, "sourceIntegral");
  requireClose(report.metrics.getDouble("balance_error"), 0.0, kBalanceTol,
                "mapped steady balance_error");

  const auto& temp = state.current("T");
  const int lny = grid.localNy();
  for (int j = 0; j < lny; ++j) {
    for (int i = 0; i < kNx; ++i) {
      const double val = temp.host(i, j);
      require(std::isfinite(val), "mapped steady T must be finite");
      require(val > kTWall,
              "positive volumetric source must raise T strictly above wall");
    }
  }
}

/**
 * \brief Verify a rank-local failure in the device solve path is refused
 *        uniformly on every rank before the first device collective.
 *
 * The conductivity map and the Dirichlet boundary coefficient are user
 * callbacks evaluated rank-locally. The device path coordinates a failure on
 * ANY rank through core::collectiveGuard, so every rank must throw the same
 * std::runtime_error naming the failing rank instead of stranding peers
 * inside the solver's collectives. Only meaningful when the device path is
 * compiled in; the np=2 MPI variant is the actual regression (a rank-local
 * unwind or a hang fails it).
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testSteadyConductionRankLocalRefusal(void* opaque_comm) {
  // Sanctioned opaque void* -> MPI_Comm boundary conversion.
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(opaque_comm);
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  if (!alouette::deviceExecutionCompiled()) {
    if (rank == 0) {
      std::printf("testSteadyConductionRankLocalRefusal skipped: "
                  "device path not compiled in this build\n");
    }
    return;
  }
  const int fail_rank = size - 1;

  // Solve and check the coordinated refusal. Every verdict is reduced before
  // it is acted on, so broken coordination fails uniformly on all ranks
  // instead of deadlocking the survivors.
  const auto expectUniformRefusal = [&](alouette::SteadyConductionProblem& cond,
                                        alouette::FieldState& state,
                                        const std::string& injected,
                                        const char* label) {
    bool threw = false;
    std::string message;
    try {
      cond.solve(state, 0.0, 0.0);
    } catch (const std::exception& error) {
      threw = true;
      message = error.what();
    }

    const std::string prefix = "rank " + std::to_string(fail_rank) + ": ";
    const int local_ok = (threw && message.compare(0, prefix.size(), prefix) == 0 &&
                          message.find(injected) != std::string::npos)
                             ? 1
                             : 0;
    int ok_min = 0;
    MPI_Allreduce(&local_ok, &ok_min, 1, MPI_INT, MPI_MIN, comm);
    require(ok_min == 1,
            std::string(label) +
                ": rank-local failure must throw the coordinated refusal "
                "on every rank");

    // Byte-identical messages across ranks: length and FNV-1a hash agree.
    const unsigned long long length =
        static_cast<unsigned long long>(message.size());
    unsigned long long hash = 1469598103934665603ULL;
    for (const char ch : message) {
      hash ^= static_cast<unsigned char>(ch);
      hash *= 1099511628211ULL;
    }
    unsigned long long lo = 0;
    unsigned long long hi = 0;
    MPI_Allreduce(&length, &lo, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm);
    MPI_Allreduce(&length, &hi, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);
    require(lo == hi,
            std::string(label) + ": refusal lengths differ across ranks");
    MPI_Allreduce(&hash, &lo, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm);
    MPI_Allreduce(&hash, &hi, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);
    require(lo == hi,
            std::string(label) + ": refusal messages differ across ranks");
  };

  constexpr int kNx = 8;
  constexpr int kNy = 8;
  alouette::core::BoundaryGrid grid(kNx, kNy, 1.0, 2.0, opaque_comm);

  // Case 1: the conductivity map throws on one rank inside the guarded device
  // setup, before the solver's first collective.
  {
    alouette::FieldState state(grid, alouette::ExecutionKind::Host);
    state.addField("phi", /*with_history=*/true);
    state.addField("T", /*with_history=*/true);
    state.initializeField("phi", alouette::ConstantCoefficient(0.25), 0.0);

    alouette::SteadyConductionProblem cond("steady_rank_local_map", grid, "T",
                                           alouette::ExecutionKind::Device);
    cond.setConductivityField("phi", [rank, fail_rank](double phi) {
      if (rank == fail_rank) {
        throw std::runtime_error(
            "injected rank-local conductivity map failure");
      }
      return 1.0 + phi;
    });
    cond.addBoundaryCondition(
        alouette::BoundaryCondition::insulated(alouette::BoundarySide::XBoth));
    cond.addBoundaryCondition(alouette::BoundaryCondition::dirichlet(
        alouette::BoundarySide::YBoth, 50.0));

    expectUniformRefusal(cond, state,
                         "injected rank-local conductivity map failure",
                         "device setup conductivity map");
  }

  // Case 2: the Dirichlet boundary coefficient throws on one rank inside the
  // guarded prologue (buildBoundaryData), before any device work.
  {
    alouette::FieldState state(grid, alouette::ExecutionKind::Host);
    state.addField("T", /*with_history=*/true);

    alouette::SteadyConductionProblem cond("steady_rank_local_bc", grid, "T",
                                           alouette::ExecutionKind::Device);
    cond.setConductivity(
        std::make_shared<alouette::ConstantCoefficient>(3.5));
    cond.addBoundaryCondition(
        alouette::BoundaryCondition::insulated(alouette::BoundarySide::XBoth));
    cond.addBoundaryCondition(alouette::BoundaryCondition::dirichlet(
        alouette::BoundarySide::YMin,
        std::make_shared<alouette::FunctionCoefficient>(
            [rank, fail_rank](double, double, double, double) {
              if (rank == fail_rank) {
                throw std::runtime_error(
                    "injected rank-local boundary coefficient failure");
              }
              return 100.0;
            })));
    cond.addBoundaryCondition(alouette::BoundaryCondition::dirichlet(
        alouette::BoundarySide::YMax, 200.0));

    expectUniformRefusal(cond, state,
                         "injected rank-local boundary coefficient failure",
                         "device prologue boundary coefficient");
  }
}

/**
 * \brief Verify exponential modal decay of `BoundaryEvolutionProblem` (constant `D`).
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testBoundaryEvolutionDecay(void* opaque_comm) {
  constexpr int kNx = 8;
  constexpr int kNy = 32;
  constexpr double kLx = 1.0;
  constexpr double kLy = 2.0;
  constexpr double kDiff = 0.25;
  constexpr double kDt = 0.02;
  constexpr int kSteps = 10;
  constexpr double kDiscreteTol = 1e-9;
  constexpr double kAnalyticRelTol = 0.05;

  alouette::core::BoundaryGrid grid(kNx, kNy, kLx, kLy, opaque_comm);
  alouette::FieldState state(grid, alouette::ExecutionKind::Host);
  state.addField("u", /*with_history=*/true);

  alouette::SineCoefficient ic(0.0, 1.0, 0.0, kPi / kLy);
  state.initializeField("u", ic, 0.0);

  alouette::BoundaryEvolutionProblem evo("diff_decay", grid, "u");
  evo.setDiffusivity(kDiff);
  evo.addBoundaryCondition(
      alouette::BoundaryCondition::insulated(alouette::BoundarySide::XBoth));
  evo.addBoundaryCondition(alouette::BoundaryCondition::dirichlet(
      alouette::BoundarySide::YBoth, 0.0));

  alouette::Parameters solver_params;
  solver_params.set("rtol", 1e-12);
  solver_params.set("atol", 1e-14);
  evo.setSolverParameters(solver_params);
  evo.initialize(state);

  double t = 0.0;
  for (int step = 0; step < kSteps; ++step) {
    const alouette::SolveReport report = evo.solve(state, t, kDt);
    require(report.converged, "BoundaryEvolutionProblem decay step must converge");
    state.update();
    t += kDt;
  }

  // Exact cell-centred Dirichlet FV eigenvalue for mode sin(pi * (j + 0.5) / Ny).
  const double hy = grid.hy();
  const double sin_half = std::sin(kPi / (2.0 * static_cast<double>(kNy)));
  const double lambda_h = (4.0 / (hy * hy)) * sin_half * sin_half;
  const double discrete_factor =
      std::pow(1.0 / (1.0 + kDt * kDiff * lambda_h), kSteps);

  const double lambda_c = (kPi * kPi) / (kLy * kLy);
  const double analytic_factor = std::exp(-kDiff * lambda_c * t);

  const auto& u = state.current("u");
  const int lny = grid.localNy();
  const int y0 = grid.localY0();
  for (int j = 0; j < lny; ++j) {
    const double y = grid.yCenter(y0 + j);
    const double u0 = std::sin(kPi * y / kLy);
    const double expected_discrete = u0 * discrete_factor;
    const double expected_analytic = u0 * analytic_factor;
    for (int i = 0; i < kNx; ++i) {
      const double got = u.host(i, j);
      requireClose(got, expected_discrete, kDiscreteTol,
                    "discrete backward-Euler modal decay");
      requireClose(got, expected_analytic, kAnalyticRelTol,
                    "analytic exponential modal decay");
    }
  }
}

/**
 * \brief Verify `BoundaryEvolutionProblem` with state-dependent diffusivity `D(u)`.
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testBoundaryEvolutionNonlinearDiff(void* opaque_comm) {
  constexpr int kNx = 8;
  constexpr int kNy = 16;
  constexpr double kLx = 1.0;
  constexpr double kLy = 1.0;
  constexpr double kDt = 0.02;
  constexpr int kSteps = 8;

  alouette::core::BoundaryGrid grid(kNx, kNy, kLx, kLy, opaque_comm);
  alouette::FieldState state(grid, alouette::ExecutionKind::Host);
  state.addField("u", /*with_history=*/true);

  alouette::SineCoefficient ic(0.0, 1.0, 0.0, kPi / kLy);
  state.initializeField("u", ic, 0.0);

  alouette::BoundaryEvolutionProblem evo("diff_nonlinear", grid, "u");
  evo.setDiffusivityFn([](double u) {
    return 0.2 + 0.5 * std::clamp(u, 0.0, 1.0);
  });
  evo.addBoundaryCondition(
      alouette::BoundaryCondition::insulated(alouette::BoundarySide::XBoth));
  evo.addBoundaryCondition(alouette::BoundaryCondition::dirichlet(
      alouette::BoundarySide::YBoth, 0.0));
  evo.initialize(state);

  double prev_norm = globalL2(state.current("u"), grid);
  double t = 0.0;
  for (int step = 0; step < kSteps; ++step) {
    const alouette::SolveReport report = evo.solve(state, t, kDt);
    require(report.converged, "nonlinear diffusivity step must converge");
    const double norm = globalL2(state.current("u"), grid);
    require(std::isfinite(norm), "nonlinear diffusivity norm must be finite");
    require(norm < prev_norm, "nonlinear diffusivity L2 norm must decrease");
    prev_norm = norm;

    const auto& u = state.current("u");
    for (int j = 0; j < grid.localNy(); ++j) {
      for (int i = 0; i < kNx; ++i) {
        const double val = u.host(i, j);
        require(val >= 0.0 && val <= 1.0,
                "nonlinear diffusivity must respect discrete maximum principle");
      }
    }
    state.update();
    t += kDt;
  }
}

/**
 * \brief Verify staggered coupling of `BoundaryEvolutionProblem` (`phi`) and
 *        `SteadyConductionProblem` (`T` via `k(phi)`) on a shared `BoundaryGrid`.
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testStaggeredBoundaryCoupling(void* opaque_comm) {
  constexpr int kNx = 12;
  constexpr int kNy = 16;
  constexpr double kLx = 1.0;
  constexpr double kLy = 2.0;
  constexpr double kTBottom = 100.0;
  constexpr double kTTop = 300.0;
  constexpr double kDt = 0.05;
  constexpr int kSteps = 6;
  constexpr double kBalanceTol = 1e-8;

  alouette::core::BoundaryGrid grid(kNx, kNy, kLx, kLy, opaque_comm);
  alouette::FieldState state(grid, alouette::ExecutionKind::Host);
  state.addField("phi", /*with_history=*/true);
  state.addField("T", /*with_history=*/true);

  alouette::FunctionCoefficient phi_ic(
      [=](double /*x*/, double y, double /*z*/) {
        return std::sin(kPi * y / kLy);
      });
  state.initializeField("phi", phi_ic, 0.0);
  alouette::ConstantCoefficient t_init(0.5 * (kTBottom + kTTop));
  state.initializeField("T", t_init, 0.0);

  alouette::BoundaryEvolutionProblem phi_prob("evolve_phi", grid, "phi");
  phi_prob.setDiffusivity(0.5);
  phi_prob.addBoundaryCondition(
      alouette::BoundaryCondition::insulated(alouette::BoundarySide::XBoth));
  phi_prob.addBoundaryCondition(alouette::BoundaryCondition::dirichlet(
      alouette::BoundarySide::YMin, 0.0));
  phi_prob.addBoundaryCondition(alouette::BoundaryCondition::dirichlet(
      alouette::BoundarySide::YMax, 1.0));

  alouette::SteadyConductionProblem t_prob("steady_T", grid, "T");
  t_prob.setConductivityField("phi", [](double phi) {
    return 1.0 + 4.0 * std::clamp(phi, 0.0, 1.0);
  });
  t_prob.addBoundaryCondition(
      alouette::BoundaryCondition::insulated(alouette::BoundarySide::XBoth));
  t_prob.addBoundaryCondition(alouette::BoundaryCondition::dirichlet(
      alouette::BoundarySide::YMin, kTBottom));
  t_prob.addBoundaryCondition(alouette::BoundaryCondition::dirichlet(
      alouette::BoundarySide::YMax, kTTop));

  alouette::StaggeredCoupling coupling(opaque_comm);
  coupling.addProblem(phi_prob);
  coupling.addProblem(t_prob);
  coupling.initialize(state);

  double t = 0.0;
  for (int step = 0; step < kSteps; ++step) {
    const alouette::SolveReport report = coupling.execute(state, t, kDt);
    require(report.converged, "staggered boundary coupling must converge");
    require(fieldsBitEqual(state.current("phi"), state.previous("phi")),
            "staggered coupling must promote phi history via state.update()");
    require(fieldsBitEqual(state.current("T"), state.previous("T")),
            "staggered coupling must promote T history via state.update()");

    const double bal =
        report.metrics.sub("steady_T").getDouble("balance_error");
    requireClose(bal, 0.0, kBalanceTol, "coupled steady_T balance_error");

    const auto& temp = state.current("T");
    for (int j = 0; j < grid.localNy(); ++j) {
      for (int i = 0; i < kNx; ++i) {
        const double val = temp.host(i, j);
        require(std::isfinite(val), "coupled T must be finite");
        require(val >= kTBottom && val <= kTTop,
                "coupled T must stay bounded in [T_bottom, T_top]");
      }
    }
    t += kDt;
  }
}

}  // namespace

/**
 * \brief Entry point for the generic 2D mixed-boundary FV test suite.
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

    testSteadyConductionLinear(opaque_comm);
    testSteadyConductionMappedSource(opaque_comm);
    testSteadyConductionRankLocalRefusal(opaque_comm);
    testBoundaryEvolutionDecay(opaque_comm);
    testBoundaryEvolutionNonlinearDiff(opaque_comm);
    testStaggeredBoundaryCoupling(opaque_comm);

    if (rank == 0) {
      std::printf("test_generic_boundary_fv PASSED (np=%d)\n", size);
    }
  } catch (const std::exception& exc) {
    std::fprintf(stderr, "ERROR: %s\n", exc.what());
    exit_code = 1;
  }
  alouette::Runtime::finalize();
  return exit_code;
}
