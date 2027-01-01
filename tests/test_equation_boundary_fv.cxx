// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_equation_boundary_fv.cxx
 * \brief P9 contract, oracle, refinement, and refusal tests for lowering
 *        `EquationSystem`/`ResolvedSystem` onto 2D mixed-boundary FV.
 * \author Tommaso Barani
 */

#include "alouette/assembly/BoundaryFvLowering.h"
#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/BoundaryFaces.h"
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Coefficient.h"
#include "alouette/core/Execution.h"
#include "alouette/core/FVOperator2D.h"
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Recipes.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/problems/BoundaryAssembly.h"
#include "alouette/problems/BoundaryCondition.h"
#include "alouette/problems/BoundaryEvolutionProblem.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

/**
 * \brief Throw if a test condition does not hold.
 * \param condition Condition expected to be true.
 * \param message   Failure description.
 */
void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_equation_boundary_fv failed: " + message);
  }
}

/**
 * \brief Verify two scalars agree within an absolute tolerance.
 * \param actual   Computed scalar.
 * \param expected Reference scalar.
 * \param tol      Non-negative absolute tolerance.
 * \param label    Diagnostic label.
 */
void requireClose(double actual, double expected, double tol,
                  const std::string& label) {
  if (!(std::fabs(actual - expected) <= tol)) {
    throw std::runtime_error("test_equation_boundary_fv mismatch in " + label +
                             ": got " + std::to_string(actual) +
                             ", expected " + std::to_string(expected) +
                             " (diff=" + std::to_string(std::fabs(actual - expected)) +
                             ", tol=" + std::to_string(tol) + ")");
  }
}

/**
 * \brief Verify a callable throws `std::invalid_argument`.
 * \param fn    Callable expected to throw.
 * \param label Diagnostic label.
 */
void expectInvalidArg(const std::function<void()>& fn, const std::string& label) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return;
  } catch (const std::exception& exc) {
    throw std::runtime_error(
        "test_equation_boundary_fv expected std::invalid_argument for '" +
        label + "', got other exception: " + exc.what());
  }
  throw std::runtime_error(
      "test_equation_boundary_fv expected std::invalid_argument for '" + label +
      "', but nothing was thrown");
}

/**
 * \brief Compute the globally reduced integral of a field over a `BoundaryGrid`.
 * \param field Local field slab in row layout.
 * \param grid  Shared distributed boundary grid.
 * \return Globally integrated scalar value.
 */
double globalIntegral(const alouette::Field<double>& field,
                      const alouette::core::BoundaryGrid& grid) {
  const double* data = field.hostData();
  const std::size_t n = field.size();
  double local_sum = 0.0;
  for (std::size_t idx = 0; idx < n; ++idx) {
    local_sum += data[idx];
  }
  // Sanctioned opaque void* -> MPI_Comm boundary conversion.
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(grid.communicator());
  double global_sum = 0.0;
  MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
  return global_sum * grid.cellMeasure();
}

/**
 * \brief Compute the global maximum absolute difference across ranks.
 * \param local_max Rank-local maximum error.
 * \param opaque_comm Opaque MPI communicator pointer.
 * \return Globally reduced maximum error.
 */
double globalMax(double local_max, void* opaque_comm) {
  // Sanctioned opaque void* -> MPI_Comm boundary conversion.
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(opaque_comm);
  double result = 0.0;
  MPI_Allreduce(&local_max, &result, 1, MPI_DOUBLE, MPI_MAX, comm);
  return result;
}

/**
 * \brief Build standard tight PCG parameters for analytic/discrete oracle checks.
 * \param max_iter Maximum iteration count.
 * \return Configured `Parameters` object.
 */
alouette::Parameters tightPcgParams(int max_iter = 1000) {
  alouette::Parameters p;
  p.set("max_iter", max_iter);
  p.set("rtol", 1e-13);
  p.set("atol", 1e-14);
  return p;
}

/**
 * \brief Test un-normalized lowering, parameter/derived folding, snapshot
 *        independence, plan summaries, and published capability table.
 */
void testLoweringSnapshotAndMetadata() {
  constexpr double kC = 2.5;
  constexpr double kD = 0.4;
  constexpr double kQ = 3.0;

  // 1. Elementary builder.
  alouette::EquationSystem elem("elem_heat_src");
  elem.addField("u", alouette::FieldLayout::Nonconserved);
  elem.addEquation(alouette::Equation("u", kC)
                       .add(alouette::selfDiffusion(kD))
                       .add(alouette::reaction("3.0")));
  const alouette::BoundaryFvPlan p_elem = alouette::lowerBoundaryFv(elem);

  requireClose(p_elem.mass_scale, kC, 0.0, "elem mass_scale");
  require(p_elem.diffusivity_kind ==
              alouette::BoundaryFvDiffusivityKind::Constant,
          "elem diffusivity_kind must be Constant");
  requireClose(p_elem.constant_diffusivity, kD, 0.0,
               "elem constant_diffusivity");
  require(p_elem.has_reaction, "elem has_reaction must be true");
  requireClose(p_elem.constant_reaction, kQ, 0.0, "elem constant_reaction");
  require(p_elem.reaction_coefficient != nullptr,
          "elem reaction_coefficient must be non-null");
  requireClose(p_elem.reaction_coefficient->evalPoint(0.0, 0.0, 0.0, 1.0, 1.0,
                                                      1.0, 0.0),
               kQ, 0.0, "elem reaction_coefficient eval");
  require(p_elem.execution.host_supported, "host_supported must be true");
#ifdef ALOUETTE_HAVE_GPU
  require(p_elem.execution.device_supported,
          "device_supported must be true for constant diffusivity on GPU builds");
  require(p_elem.execution.canRunOn(alouette::ExecutionKind::Host),
          "canRunOn(Host) must be true");
  require(p_elem.execution.canRunOn(alouette::ExecutionKind::Device),
          "canRunOn(Device) must be true for constant diffusivity on GPU builds");
  require(p_elem.execution.refusalReason(alouette::ExecutionKind::Host).empty(),
          "Host refusal reason must be empty");
  require(p_elem.execution.refusalReason(alouette::ExecutionKind::Device).empty(),
          "Device refusal reason must be empty on GPU builds");
#else
  require(!p_elem.execution.device_supported, "device_supported must be false");
  require(p_elem.execution.canRunOn(alouette::ExecutionKind::Host),
          "canRunOn(Host) must be true");
  require(!p_elem.execution.canRunOn(alouette::ExecutionKind::Device),
          "canRunOn(Device) must be false");
  require(p_elem.execution.refusalReason(alouette::ExecutionKind::Host).empty(),
          "Host refusal reason must be empty");
  require(!p_elem.execution.refusalReason(alouette::ExecutionKind::Device).empty(),
          "Device refusal reason must be non-empty");
#endif

  // 2. Recipe builder: heat(...) + reaction(...).
  alouette::EquationSystem recipe("recipe_heat_src");
  recipe.addField("u", alouette::FieldLayout::Conserved);
  recipe.addEquation(alouette::heat("u", kC, kD).add(alouette::reaction("3.0")));
  const alouette::ResolvedSystem res_recipe = alouette::resolve(recipe);
  const alouette::BoundaryFvPlan p_recipe_from_sys =
      alouette::lowerBoundaryFv(recipe);
  const alouette::BoundaryFvPlan p_recipe_from_res =
      alouette::lowerBoundaryFv(res_recipe);
  require(p_recipe_from_sys.planJson() == p_recipe_from_res.planJson(),
          "EquationSystem and ResolvedSystem overloads must produce identical planJson");
  requireClose(p_recipe_from_res.mass_scale, kC, 0.0, "recipe mass_scale");
  requireClose(p_recipe_from_res.constant_diffusivity, kD, 0.0,
               "recipe constant_diffusivity");
  requireClose(p_recipe_from_res.constant_reaction, kQ, 0.0,
               "recipe constant_reaction");

  // 3. Parameter refs, multiple selfDiffusion, constant transport, signed
  //    reactions, and constant derived values.
  alouette::EquationSystem combo("combo_heat_src");
  combo.setParameter("C_val", kC);
  combo.setParameter("D_a", 0.15);
  combo.setParameter("D_b", 0.10);
  combo.setParameter("D_t", 0.15);
  combo.setParameter("Q_pos", 5.0);
  combo.setParameter("Q_neg", 2.0);
  combo.addField("u", alouette::FieldLayout::Nonconserved);
  combo.addDerived("d_const", "D_t + 0.0");
  combo.addDerived("q_const", "Q_pos");
  combo.addEquation(
      alouette::Equation("u", alouette::ScalarRef::parameter("C_val"))
          .add(alouette::selfDiffusion(alouette::ScalarRef::parameter("D_a")))
          .add(alouette::selfDiffusion(alouette::ScalarRef::parameter("D_b")))
          .add(alouette::transport("u", "d_const"))
          .add(alouette::reaction("q_const"))
          .add(-alouette::reaction("Q_neg")));
  const alouette::BoundaryFvPlan p_combo = alouette::lowerBoundaryFv(combo);
  requireClose(p_combo.mass_scale, kC, 1e-15, "combo mass_scale");
  requireClose(p_combo.constant_diffusivity, kD, 1e-15,
               "combo constant_diffusivity");
  require(p_combo.has_reaction, "combo has_reaction must be true");
  requireClose(p_combo.constant_reaction, kQ, 1e-15, "combo constant_reaction");

  // 4. Snapshot independence: mutating builder after lowering must not affect plan.
  const std::string summary_before = p_combo.planSummary();
  const std::string json_before = p_combo.planJson();
  const std::string fp_before = p_combo.fingerprint;
  combo.setParameter("Q_pos", 99.0);
  combo.addField("v", alouette::FieldLayout::Conserved);
  combo.addEquation(alouette::Equation("v").add(alouette::selfDiffusion(1.0)));
  require(p_combo.planSummary() == summary_before,
          "planSummary must be independent of subsequent builder mutation");
  require(p_combo.planJson() == json_before,
          "planJson must be independent of subsequent builder mutation");
  require(p_combo.fingerprint == fp_before,
          "fingerprint must be independent of subsequent builder mutation");
  requireClose(p_combo.reaction_coefficient->evalPoint(0.0, 0.0, 0.0, 1.0, 1.0,
                                                       1.0, 0.0),
               kQ, 1e-15, "reaction_coefficient must stay immutable");

  // 5. Plan summary/JSON fields and capability table.
  require(summary_before.find("boundary_fv(") != std::string::npos &&
              summary_before.find("massScale=2.5") != std::string::npos &&
              summary_before.find("execution=host") != std::string::npos,
          "planSummary missing expected fields: " + summary_before);
  require(json_before.find("\"formulation\":\"boundary_fv_plan_v1\"") !=
                  std::string::npos &&
              json_before.find("\"massScale\":2.5") != std::string::npos &&
              json_before.find("\"constantDiffusivity\":0.4") !=
                  std::string::npos &&
              json_before.find("\"constantReaction\":3.0") !=
                  std::string::npos &&
              json_before.find("\"hostSupported\":true") != std::string::npos &&
#ifdef ALOUETTE_HAVE_GPU
              json_before.find("\"deviceSupported\":true") !=
                  std::string::npos,
#else
              json_before.find("\"deviceSupported\":false") !=
                  std::string::npos,
#endif
          "planJson missing expected fields: " + json_before);

  const auto table = alouette::boundaryFvCapabilityTable();
  require(!table.empty(), "boundaryFvCapabilityTable must be non-empty");
  bool saw_supported = false;
  bool saw_refused = false;
  bool saw_host_only = false;
  bool saw_out_of_scope = false;
  for (const auto& row : table) {
    require(!row.feature.empty() && !row.status.empty() && !row.lowering.empty(),
            "capability table rows must be populated");
    if (row.status == "supported") saw_supported = true;
    if (row.status == "refused") saw_refused = true;
    if (row.status == "host-only") saw_host_only = true;
    if (row.status == "out-of-scope") saw_out_of_scope = true;
  }
  require(saw_supported && saw_refused && saw_host_only && saw_out_of_scope,
          "capability table missing expected status categories");

  const std::string table_json = alouette::boundaryFvCapabilityTableJson();
  require(table_json.front() == '[' && table_json.back() == ']',
          "capability table JSON must be an array");
  require(table_json.find("SLOTH") != std::string::npos &&
              table_json.find("FE") != std::string::npos,
          "capability table JSON must document FE/SLOTH out-of-scope contract");
}

/**
 * \brief Verify insulated-domain constant-production integral conservation and
 *        exact discrete backward-Euler cosine eigenmode oracle for `C != 1`.
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testInsulatedConstantProductionBalance(void* opaque_comm) {
  constexpr int kNx = 16;
  constexpr int kNy = 12;
  constexpr double kLx = 2.0;
  constexpr double kLy = 1.5;
  constexpr double kC = 2.5;
  constexpr double kD = 0.4;
  constexpr double kDt = 0.05;
  constexpr int kSteps = 8;
  constexpr double kMean0 = 1.2;
  constexpr double kAmp0 = 0.7;
  constexpr double kTol = 1e-10;

  for (const double q_val : {3.0, -1.75}) {
    alouette::EquationSystem sys("insulated_prod");
    sys.addField("u", alouette::FieldLayout::Nonconserved);
    sys.addEquation(alouette::heat("u", kC, kD)
                        .add(alouette::reaction(std::to_string(q_val))));

    alouette::core::BoundaryGrid grid(kNx, kNy, kLx, kLy, opaque_comm);
    const std::vector<alouette::BoundaryCondition> bcs{
        alouette::BoundaryCondition::insulated(alouette::BoundarySide::All)};

    alouette::BoundaryFvAssemblyOptions opts;
    opts.solver_params = tightPcgParams();
    auto prob = alouette::assembleBoundaryFv(sys, grid, bcs, opts);
    require(prob->requiresHostResidency(),
            "assembled boundary_fv problem must enforce strict Host residency");

    alouette::FieldState state(grid, alouette::ExecutionKind::Host);
    state.addField("u", /*with_history=*/true);
    alouette::FunctionCoefficient ic([=](double x, double y, double /*z*/) {
      return kMean0 + kAmp0 * std::cos(kPi * x / kLx) * std::cos(kPi * y / kLy);
    });
    state.initializeField("u", ic, 0.0);

    const double integral_0 = globalIntegral(state.current("u"), grid);
    prob->initialize(state);

    double t = 0.0;
    for (int s = 0; s < kSteps; ++s) {
      const alouette::SolveReport rep = prob->solve(state, t, kDt);
      require(rep.converged, "insulated production step must converge");
      state.update();
      t += kDt;
    }

    const double integral_t = globalIntegral(state.current("u"), grid);
    const double lhs = kC * (integral_t - integral_0);
    const double rhs = q_val * kLx * kLy * t;
    requireClose(lhs, rhs, kTol, "insulated global integral balance");

    const double hx = grid.hx();
    const double hy = grid.hy();
    const double sx = std::sin(kPi / (2.0 * static_cast<double>(kNx)));
    const double sy = std::sin(kPi / (2.0 * static_cast<double>(kNy)));
    const double lambda_h =
        (4.0 / (hx * hx)) * sx * sx + (4.0 / (hy * hy)) * sy * sy;
    const double decay =
        std::pow(1.0 / (1.0 + (kDt * kD / kC) * lambda_h), kSteps);
    const double expected_mean = kMean0 + (q_val / kC) * t;

    const auto& u = state.current("u");
    double local_max_err = 0.0;
    for (int j = 0; j < grid.localNy(); ++j) {
      const double y = grid.yCenter(grid.localY0() + j);
      for (int i = 0; i < kNx; ++i) {
        const double x = grid.xCenter(i);
        const double exact =
            expected_mean +
            kAmp0 * decay * std::cos(kPi * x / kLx) * std::cos(kPi * y / kLy);
        local_max_err = std::max(local_max_err, std::fabs(u.host(i, j) - exact));
      }
    }
    const double max_err = globalMax(local_max_err, opaque_comm);
    requireClose(max_err, 0.0, kTol,
                 "insulated backward-Euler cosine eigenmode oracle");

    if (grid.rank() == 0 && q_val > 0.0) {
      std::printf(
          "GOLD eq.boundary_subset insulated_prod: C=%.2f D=%.2f Q=%.2f T=%.2f "
          "mean=%.12f balance_err=%.3e oracle_err=%.3e\n",
          kC, kD, q_val, t, expected_mean, std::fabs(lhs - rhs), max_err);
    }
  }
}

/**
 * \brief Verify Dirichlet analytic profiles (`Q = 0` exact linear, `Q != 0`
 *        `O(h^2)` steady convergence + boundary flux balance, and transient
 *        sine-mode decay) with `C != 1`.
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testDirichletAnalyticProfiles(void* opaque_comm) {
  constexpr double kLx = 1.0;
  constexpr double kLy = 1.0;
  constexpr double kTol = 1e-10;

  // 3a. Q = 0 exact linear profile with C = 2.5, D = 0.4.
  {
    constexpr int kNx = 8;
    constexpr int kNy = 16;
    constexpr double kC = 2.5;
    constexpr double kD = 0.4;
    constexpr double kTBot = 10.0;
    constexpr double kTTop = 30.0;
    constexpr double kDt = 0.1;

    alouette::EquationSystem sys("dirichlet_linear");
    sys.addField("u", alouette::FieldLayout::Nonconserved);
    sys.addEquation(alouette::Equation("u", kC).add(alouette::selfDiffusion(kD)));

    alouette::core::BoundaryGrid grid(kNx, kNy, kLx, kLy, opaque_comm);
    const std::vector<alouette::BoundaryCondition> bcs{
        alouette::BoundaryCondition::insulated(alouette::BoundarySide::XBoth),
        alouette::BoundaryCondition::dirichlet(alouette::BoundarySide::YMin, kTBot),
        alouette::BoundaryCondition::dirichlet(alouette::BoundarySide::YMax, kTTop)};

    alouette::BoundaryFvAssemblyOptions opts;
    opts.solver_params = tightPcgParams();
    auto prob = alouette::assembleBoundaryFv(sys, grid, bcs, opts);

    alouette::FieldState state(grid, alouette::ExecutionKind::Host);
    state.addField("u", /*with_history=*/true);
    alouette::FunctionCoefficient linear_ic([=](double /*x*/, double y, double /*z*/) {
      return kTBot + (kTTop - kTBot) * (y / kLy);
    });
    state.initializeField("u", linear_ic, 0.0);
    prob->initialize(state);

    double t = 0.0;
    for (int s = 0; s < 4; ++s) {
      const alouette::SolveReport rep = prob->solve(state, t, kDt);
      require(rep.converged, "Dirichlet Q=0 step must converge");
      state.update();
      t += kDt;
    }

    const auto& u = state.current("u");
    double local_max_err = 0.0;
    for (int j = 0; j < grid.localNy(); ++j) {
      const double y = grid.yCenter(grid.localY0() + j);
      const double exact = kTBot + (kTTop - kTBot) * (y / kLy);
      for (int i = 0; i < kNx; ++i) {
        local_max_err = std::max(local_max_err, std::fabs(u.host(i, j) - exact));
      }
    }
    requireClose(globalMax(local_max_err, opaque_comm), 0.0, kTol,
                 "Dirichlet Q=0 linear profile");

    alouette::core::BoundaryData bdata;
    bdata.x_faces = alouette::core::FaceKind::Insulated;
    bdata.y_faces = alouette::core::FaceKind::Dirichlet;
    bdata.bottom = kTBot;
    bdata.top = kTTop;
    alouette::core::FVOperator2D op(grid, bdata);
    alouette::Field<double> k_field("k", kNx, grid.localNy(), 1,
                                    alouette::FieldResidency::Host);
    for (std::size_t idx = 0; idx < k_field.size(); ++idx) {
      k_field.hostData()[idx] = kD;
    }
    op.setConductivity(k_field);
    const double f_bot = op.boundaryFluxOut(0, u);
    const double f_top = op.boundaryFluxOut(1, u);
    const double f_left = op.boundaryFluxOut(2, u);
    const double f_right = op.boundaryFluxOut(3, u);
    const double expected_flux = kD * ((kTTop - kTBot) / kLy) * kLx;
    requireClose(f_bot, expected_flux, kTol, "Dirichlet Q=0 bottom flux");
    requireClose(f_top, -expected_flux, kTol, "Dirichlet Q=0 top flux");
    requireClose(f_left, 0.0, kTol, "Dirichlet Q=0 left flux");
    requireClose(f_right, 0.0, kTol, "Dirichlet Q=0 right flux");
    requireClose(f_bot + f_top + f_left + f_right, 0.0, kTol,
                 "Dirichlet Q=0 total flux balance");
  }

  // 3b. Q != 0 steady limit: O(h^2) convergence + exact boundary flux balance.
  {
    constexpr int kNx = 4;
    constexpr double kC = 0.01;
    constexpr double kD = 0.8;
    constexpr double kQ = 2.0;
    constexpr double kTBot = 1.0;
    constexpr double kTTop = 2.5;
    constexpr double kDt = 1.0;
    constexpr int kSteps = 6;

    std::vector<double> errors;
    for (const int ny : {16, 32, 64}) {
      alouette::EquationSystem sys("dirichlet_source");
      sys.addField("u", alouette::FieldLayout::Nonconserved);
      sys.addEquation(
          alouette::heat("u", kC, kD).add(alouette::reaction("2.0")));

      alouette::core::BoundaryGrid grid(kNx, ny, kLx, kLy, opaque_comm);
      const std::vector<alouette::BoundaryCondition> bcs{
          alouette::BoundaryCondition::insulated(alouette::BoundarySide::XBoth),
          alouette::BoundaryCondition::dirichlet(alouette::BoundarySide::YMin, kTBot),
          alouette::BoundaryCondition::dirichlet(alouette::BoundarySide::YMax, kTTop)};

      alouette::BoundaryFvAssemblyOptions opts;
      opts.solver_params = tightPcgParams(2000);
      auto prob = alouette::assembleBoundaryFv(sys, grid, bcs, opts);

      alouette::FieldState state(grid, alouette::ExecutionKind::Host);
      state.addField("u", /*with_history=*/true);
      state.initializeField("u", alouette::ConstantCoefficient(0.0), 0.0);
      prob->initialize(state);

      double t = 0.0;
      for (int s = 0; s < kSteps; ++s) {
        const alouette::SolveReport rep = prob->solve(state, t, kDt);
        require(rep.converged, "Dirichlet Q!=0 steady-limit step must converge");
        state.update();
        t += kDt;
      }

      const auto& u = state.current("u");
      double local_max_err = 0.0;
      for (int j = 0; j < grid.localNy(); ++j) {
        const double y = grid.yCenter(grid.localY0() + j);
        const double exact = kTBot + (kTTop - kTBot) * (y / kLy) +
                             (kQ / (2.0 * kD)) * y * (kLy - y);
        for (int i = 0; i < kNx; ++i) {
          local_max_err =
              std::max(local_max_err, std::fabs(u.host(i, j) - exact));
        }
      }
      errors.push_back(globalMax(local_max_err, opaque_comm));

      alouette::core::BoundaryData bdata;
      bdata.x_faces = alouette::core::FaceKind::Insulated;
      bdata.y_faces = alouette::core::FaceKind::Dirichlet;
      bdata.bottom = kTBot;
      bdata.top = kTTop;
      alouette::core::FVOperator2D op(grid, bdata);
      alouette::Field<double> k_field("k", kNx, grid.localNy(), 1,
                                      alouette::FieldResidency::Host);
      for (std::size_t idx = 0; idx < k_field.size(); ++idx) {
        k_field.hostData()[idx] = kD;
      }
      op.setConductivity(k_field);
      const double total_flux_out =
          op.boundaryFluxOut(0, u) + op.boundaryFluxOut(1, u) +
          op.boundaryFluxOut(2, u) + op.boundaryFluxOut(3, u);
      requireClose(total_flux_out, kQ * kLx * kLy, 1e-9,
                   "Dirichlet Q!=0 boundary flux balance (Ny=" +
                       std::to_string(ny) + ")");
    }

    const double r1 = errors[0] / errors[1];
    const double r2 = errors[1] / errors[2];
    require(r1 >= 3.5 && r2 >= 3.5,
            "Dirichlet Q!=0 expected O(h^2) ratio >= 3.5, got r1=" +
                std::to_string(r1) + ", r2=" + std::to_string(r2));
  }

  // 3c. Transient Dirichlet sine mode decay with C = 2.5.
  {
    constexpr int kNx = 8;
    constexpr int kNy = 24;
    constexpr double kC = 2.5;
    constexpr double kD = 0.4;
    constexpr double kDt = 0.04;
    constexpr int kSteps = 8;

    alouette::EquationSystem sys("dirichlet_sine_decay");
    sys.addField("u", alouette::FieldLayout::Nonconserved);
    sys.addEquation(alouette::Equation("u", kC).add(alouette::selfDiffusion(kD)));

    alouette::core::BoundaryGrid grid(kNx, kNy, kLx, kLy, opaque_comm);
    const std::vector<alouette::BoundaryCondition> bcs{
        alouette::BoundaryCondition::insulated(alouette::BoundarySide::XBoth),
        alouette::BoundaryCondition::dirichlet(alouette::BoundarySide::YBoth, 0.0)};

    alouette::BoundaryFvAssemblyOptions opts;
    opts.solver_params = tightPcgParams();
    auto prob = alouette::assembleBoundaryFv(sys, grid, bcs, opts);

    alouette::FieldState state(grid, alouette::ExecutionKind::Host);
    state.addField("u", /*with_history=*/true);
    alouette::SineCoefficient ic(0.0, 1.0, 0.0, kPi / kLy);
    state.initializeField("u", ic, 0.0);
    prob->initialize(state);

    double t = 0.0;
    for (int s = 0; s < kSteps; ++s) {
      const alouette::SolveReport rep = prob->solve(state, t, kDt);
      require(rep.converged, "Dirichlet sine decay step must converge");
      state.update();
      t += kDt;
    }

    const double hy = grid.hy();
    const double sy = std::sin(kPi / (2.0 * static_cast<double>(kNy)));
    const double lambda_h = (4.0 / (hy * hy)) * sy * sy;
    const double factor =
        std::pow(1.0 / (1.0 + (kDt * kD / kC) * lambda_h), kSteps);

    const auto& u = state.current("u");
    double local_max_err = 0.0;
    for (int j = 0; j < grid.localNy(); ++j) {
      const double y = grid.yCenter(grid.localY0() + j);
      const double exact = std::sin(kPi * y / kLy) * factor;
      for (int i = 0; i < kNx; ++i) {
        local_max_err = std::max(local_max_err, std::fabs(u.host(i, j) - exact));
      }
    }
    requireClose(globalMax(local_max_err, opaque_comm), 0.0, kTol,
                 "Dirichlet transient sine decay discrete oracle");
  }
}

/**
 * \brief Verify Spectral FFT and 2D FV on the SAME `ResolvedSystem` each match
 *        their own discrete oracle and converge together under `(N, dt)`
 *        refinement toward common smooth analytic solutions.
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testCommonSmoothSpectralVsFv(void* opaque_comm) {
  constexpr double kLx = 2.0;
  constexpr double kLy = 2.0;
  constexpr double kC = 2.0;
  constexpr double kD = 0.3;
  constexpr double kTFinal = 0.16;
  constexpr double kKx = 2.0 * kPi / kLx;
  constexpr double kKy = 2.0 * kPi / kLy;
  constexpr double kK2 = kKx * kKx + kKy * kKy;
  constexpr double kDiscreteTol = 1e-9;

  // Case A: all-insulated + periodic compatible, Q = 0.5.
  {
    constexpr double kQ = 0.5;
    alouette::EquationSystem sys("common_case_a");
    sys.addField("u", alouette::FieldLayout::Nonconserved);
    sys.addEquation(alouette::heat("u", kC, kD).add(alouette::reaction("0.5")));
    const alouette::ResolvedSystem resolved = alouette::resolve(sys);
    auto spectral_model = alouette::assembleSpectral(resolved);

    std::vector<double> sp_errs;
    std::vector<double> fv_errs;
    const std::vector<int> resolutions{16, 32, 64};
    const std::vector<int> step_counts{4, 16, 64};

    for (std::size_t r = 0; r < resolutions.size(); ++r) {
      const int n = resolutions[r];
      const int steps = step_counts[r];
      const double dt = kTFinal / static_cast<double>(steps);

      // Spectral FFT path.
      alouette::SpectralGrid sgrid(n, n, kLx, kLy);
      alouette::StabilizedSemiImplicit solver(sgrid, *spectral_model, dt,
                                              opaque_comm,
                                              alouette::FftKind::R2C);
      const auto [lnx, lny, lnz] = solver.localShape();
      const int ox0 = solver.localX0();
      const int oy0 = solver.localY0();
      auto& uf = solver.field(0);
      for (int j = 0; j < lny; ++j) {
        const double y = static_cast<double>(oy0 + j) * sgrid.dy;
        for (int i = 0; i < lnx; ++i) {
          const double x = static_cast<double>(ox0 + i) * sgrid.dx;
          uf.host(i, j, 0) = 1.0 + 0.5 * std::cos(kKx * x) * std::cos(kKy * y);
        }
      }
      (void)lnz;
      for (int s = 0; s < steps; ++s) {
        solver.step();
      }
      const double sp_factor =
          std::pow(1.0 / (1.0 + dt * (kD / kC) * kK2), steps);
      const double exact_factor = std::exp(-(kD / kC) * kK2 * kTFinal);
      const double mean_t = 1.0 + (kQ / kC) * kTFinal;
      double sp_disc_max = 0.0;
      double sp_anal_max = 0.0;
      for (int j = 0; j < lny; ++j) {
        const double y = static_cast<double>(oy0 + j) * sgrid.dy;
        for (int i = 0; i < lnx; ++i) {
          const double x = static_cast<double>(ox0 + i) * sgrid.dx;
          const double mode = 0.5 * std::cos(kKx * x) * std::cos(kKy * y);
          const double val = uf.host(i, j, 0);
          sp_disc_max =
              std::max(sp_disc_max, std::fabs(val - (mean_t + mode * sp_factor)));
          sp_anal_max = std::max(sp_anal_max,
                                 std::fabs(val - (mean_t + mode * exact_factor)));
        }
      }
      requireClose(globalMax(sp_disc_max, opaque_comm), 0.0, kDiscreteTol,
                   "Case A spectral discrete oracle (N=" + std::to_string(n) +
                       ")");
      sp_errs.push_back(globalMax(sp_anal_max, opaque_comm));

      // 2D FV path.
      alouette::core::BoundaryGrid bgrid(n, n, kLx, kLy, opaque_comm);
      const std::vector<alouette::BoundaryCondition> bcs{
          alouette::BoundaryCondition::insulated(alouette::BoundarySide::All)};
      alouette::BoundaryFvAssemblyOptions opts;
      opts.solver_params = tightPcgParams(2000);
      auto prob = alouette::assembleBoundaryFv(resolved, bgrid, bcs, opts);

      alouette::FieldState state(bgrid, alouette::ExecutionKind::Host);
      state.addField("u", /*with_history=*/true);
      alouette::FunctionCoefficient ic([=](double x, double y, double /*z*/) {
        return 1.0 + 0.5 * std::cos(kKx * x) * std::cos(kKy * y);
      });
      state.initializeField("u", ic, 0.0);
      prob->initialize(state);

      double t = 0.0;
      for (int s = 0; s < steps; ++s) {
        const alouette::SolveReport rep = prob->solve(state, t, dt);
        require(rep.converged, "Case A FV step must converge");
        state.update();
        t += dt;
      }

      const double hx = bgrid.hx();
      const double hy = bgrid.hy();
      const double sx = std::sin(kPi / static_cast<double>(n));
      const double sy = std::sin(kPi / static_cast<double>(n));
      const double lambda_fv =
          (4.0 / (hx * hx)) * sx * sx + (4.0 / (hy * hy)) * sy * sy;
      const double fv_factor =
          std::pow(1.0 / (1.0 + dt * (kD / kC) * lambda_fv), steps);

      const auto& u = state.current("u");
      double fv_disc_max = 0.0;
      double fv_anal_max = 0.0;
      for (int j = 0; j < bgrid.localNy(); ++j) {
        const double y = bgrid.yCenter(bgrid.localY0() + j);
        for (int i = 0; i < n; ++i) {
          const double x = bgrid.xCenter(i);
          const double mode = 0.5 * std::cos(kKx * x) * std::cos(kKy * y);
          const double val = u.host(i, j);
          fv_disc_max =
              std::max(fv_disc_max, std::fabs(val - (mean_t + mode * fv_factor)));
          fv_anal_max = std::max(fv_anal_max,
                                 std::fabs(val - (mean_t + mode * exact_factor)));
        }
      }
      requireClose(globalMax(fv_disc_max, opaque_comm), 0.0, kDiscreteTol,
                   "Case A FV discrete oracle (N=" + std::to_string(n) + ")");
      fv_errs.push_back(globalMax(fv_anal_max, opaque_comm));
    }

    require(sp_errs[0] / sp_errs[1] >= 3.5 && sp_errs[1] / sp_errs[2] >= 3.5,
            "Case A spectral refinement ratio < 3.5: r1=" +
                std::to_string(sp_errs[0] / sp_errs[1]) +
                ", r2=" + std::to_string(sp_errs[1] / sp_errs[2]));
    require(fv_errs[0] / fv_errs[1] >= 3.5 && fv_errs[1] / fv_errs[2] >= 3.5,
            "Case A FV refinement ratio < 3.5: r1=" +
                std::to_string(fv_errs[0] / fv_errs[1]) +
                ", r2=" + std::to_string(fv_errs[1] / fv_errs[2]));
  }

  // Case B: insulated-X, Dirichlet-0-Y + periodic compatible, Q = 0.
  {
    alouette::EquationSystem sys("common_case_b");
    sys.addField("u", alouette::FieldLayout::Nonconserved);
    sys.addEquation(alouette::heat("u", kC, kD));
    const alouette::ResolvedSystem resolved = alouette::resolve(sys);
    auto spectral_model = alouette::assembleSpectral(resolved);

    std::vector<double> sp_errs;
    std::vector<double> fv_errs;
    const std::vector<int> resolutions{16, 32, 64};
    const std::vector<int> step_counts{4, 16, 64};

    for (std::size_t r = 0; r < resolutions.size(); ++r) {
      const int n = resolutions[r];
      const int steps = step_counts[r];
      const double dt = kTFinal / static_cast<double>(steps);

      // Spectral FFT path.
      alouette::SpectralGrid sgrid(n, n, kLx, kLy);
      alouette::StabilizedSemiImplicit solver(sgrid, *spectral_model, dt,
                                              opaque_comm,
                                              alouette::FftKind::R2C);
      const auto [lnx, lny, lnz] = solver.localShape();
      const int ox0 = solver.localX0();
      const int oy0 = solver.localY0();
      auto& uf = solver.field(0);
      for (int j = 0; j < lny; ++j) {
        const double y = static_cast<double>(oy0 + j) * sgrid.dy;
        for (int i = 0; i < lnx; ++i) {
          const double x = static_cast<double>(ox0 + i) * sgrid.dx;
          uf.host(i, j, 0) = std::cos(kKx * x) * std::sin(kKy * y);
        }
      }
      (void)lnz;
      for (int s = 0; s < steps; ++s) {
        solver.step();
      }
      const double sp_factor =
          std::pow(1.0 / (1.0 + dt * (kD / kC) * kK2), steps);
      const double exact_factor = std::exp(-(kD / kC) * kK2 * kTFinal);
      double sp_disc_max = 0.0;
      double sp_anal_max = 0.0;
      for (int j = 0; j < lny; ++j) {
        const double y = static_cast<double>(oy0 + j) * sgrid.dy;
        for (int i = 0; i < lnx; ++i) {
          const double x = static_cast<double>(ox0 + i) * sgrid.dx;
          const double mode = std::cos(kKx * x) * std::sin(kKy * y);
          const double val = uf.host(i, j, 0);
          sp_disc_max = std::max(sp_disc_max, std::fabs(val - mode * sp_factor));
          sp_anal_max =
              std::max(sp_anal_max, std::fabs(val - mode * exact_factor));
        }
      }
      requireClose(globalMax(sp_disc_max, opaque_comm), 0.0, kDiscreteTol,
                   "Case B spectral discrete oracle (N=" + std::to_string(n) +
                       ")");
      sp_errs.push_back(globalMax(sp_anal_max, opaque_comm));

      // 2D FV path.
      alouette::core::BoundaryGrid bgrid(n, n, kLx, kLy, opaque_comm);
      const std::vector<alouette::BoundaryCondition> bcs{
          alouette::BoundaryCondition::insulated(alouette::BoundarySide::XBoth),
          alouette::BoundaryCondition::dirichlet(alouette::BoundarySide::YBoth,
                                                 0.0)};
      alouette::BoundaryFvAssemblyOptions opts;
      opts.solver_params = tightPcgParams(2000);
      auto prob = alouette::assembleBoundaryFv(resolved, bgrid, bcs, opts);

      alouette::FieldState state(bgrid, alouette::ExecutionKind::Host);
      state.addField("u", /*with_history=*/true);
      alouette::FunctionCoefficient ic([=](double x, double y, double /*z*/) {
        return std::cos(kKx * x) * std::sin(kKy * y);
      });
      state.initializeField("u", ic, 0.0);
      prob->initialize(state);

      double t = 0.0;
      for (int s = 0; s < steps; ++s) {
        const alouette::SolveReport rep = prob->solve(state, t, dt);
        require(rep.converged, "Case B FV step must converge");
        state.update();
        t += dt;
      }

      const double hx = bgrid.hx();
      const double hy = bgrid.hy();
      const double sx = std::sin(kPi / static_cast<double>(n));
      const double sy = std::sin(kPi / static_cast<double>(n));
      const double lambda_fv =
          (4.0 / (hx * hx)) * sx * sx + (4.0 / (hy * hy)) * sy * sy;
      const double fv_factor =
          std::pow(1.0 / (1.0 + dt * (kD / kC) * lambda_fv), steps);

      const auto& u = state.current("u");
      double fv_disc_max = 0.0;
      double fv_anal_max = 0.0;
      for (int j = 0; j < bgrid.localNy(); ++j) {
        const double y = bgrid.yCenter(bgrid.localY0() + j);
        for (int i = 0; i < n; ++i) {
          const double x = bgrid.xCenter(i);
          const double mode = std::cos(kKx * x) * std::sin(kKy * y);
          const double val = u.host(i, j);
          fv_disc_max = std::max(fv_disc_max, std::fabs(val - mode * fv_factor));
          fv_anal_max =
              std::max(fv_anal_max, std::fabs(val - mode * exact_factor));
        }
      }
      requireClose(globalMax(fv_disc_max, opaque_comm), 0.0, kDiscreteTol,
                   "Case B FV discrete oracle (N=" + std::to_string(n) + ")");
      fv_errs.push_back(globalMax(fv_anal_max, opaque_comm));
    }

    require(sp_errs[0] / sp_errs[1] >= 3.5 && sp_errs[1] / sp_errs[2] >= 3.5,
            "Case B spectral refinement ratio < 3.5: r1=" +
                std::to_string(sp_errs[0] / sp_errs[1]) +
                ", r2=" + std::to_string(sp_errs[1] / sp_errs[2]));
    require(fv_errs[0] / fv_errs[1] >= 3.5 && fv_errs[1] / fv_errs[2] >= 3.5,
            "Case B FV refinement ratio < 3.5: r1=" +
                std::to_string(fv_errs[0] / fv_errs[1]) +
                ", r2=" + std::to_string(fv_errs[1] / fv_errs[2]));
  }
}

/**
 * \brief Verify lagged state-dependent `D(u)` via `ConservativeTransport` and
 *        derived expression matches a hand-configured `BoundaryEvolutionProblem`
 *        to machine precision, including harmonic interior faces and collective
 *        negative-diffusivity refusal.
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testLaggedStateDiffusivityAndHarmonicFaces(void* opaque_comm) {
  constexpr int kNx = 8;
  constexpr int kNy = 16;
  constexpr double kLx = 1.0;
  constexpr double kLy = 1.0;
  constexpr double kC = 1.5;
  constexpr double kDt = 0.02;
  constexpr int kSteps = 6;
  constexpr double kTol = 1e-14;

  alouette::EquationSystem sys("lagged_diff");
  sys.addField("u", alouette::FieldLayout::Nonconserved);
  sys.addDerived("u_c", "clamp(u, 0, 1)");
  sys.addEquation(alouette::Equation("u", kC)
                      .add(alouette::selfDiffusion(0.2))
                      .add(alouette::transport("u", "0.5 * u_c")));

  const alouette::BoundaryFvPlan plan = alouette::lowerBoundaryFv(sys);
  require(plan.diffusivity_kind ==
              alouette::BoundaryFvDiffusivityKind::LaggedTargetState,
          "expected LaggedTargetState diffusivity kind");
  requireClose(plan.constant_diffusivity, 0.2, 0.0,
               "lagged constant addend must stay 0.2");

  alouette::core::BoundaryGrid grid(kNx, kNy, kLx, kLy, opaque_comm);
  const std::vector<alouette::BoundaryCondition> bcs{
      alouette::BoundaryCondition::insulated(alouette::BoundarySide::XBoth),
      alouette::BoundaryCondition::dirichlet(alouette::BoundarySide::YBoth, 0.0)};

  alouette::BoundaryFvAssemblyOptions opts;
  opts.solver_params = tightPcgParams();
  auto assembled = alouette::assembleBoundaryFv(sys, grid, bcs, opts);

  alouette::BoundaryEvolutionProblem hand("hand_lagged", grid, "u");
  hand.setMassScale(kC);
  hand.setDiffusivityFn([](double u) {
    return 0.2 + 0.5 * std::clamp(u, 0.0, 1.0);
  });
  for (const auto& bc : bcs) {
    hand.addBoundaryCondition(bc);
  }
  hand.setSolverParameters(tightPcgParams());

  // Check both a smooth sine IC and a two-layer piecewise-constant IC that
  // exercises harmonic interior faces across the jump (0.2 vs 0.7).
  const std::vector<alouette::FunctionCoefficient> ics{
      alouette::FunctionCoefficient([=](double /*x*/, double y, double /*z*/) {
        return std::sin(kPi * y / kLy);
      }),
      alouette::FunctionCoefficient([=](double /*x*/, double y, double /*z*/) {
        return (y < 0.5 * kLy) ? 0.0 : 1.0;
      })};

  for (std::size_t idx = 0; idx < ics.size(); ++idx) {
    alouette::FieldState s_asm(grid, alouette::ExecutionKind::Host);
    alouette::FieldState s_hand(grid, alouette::ExecutionKind::Host);
    s_asm.addField("u", /*with_history=*/true);
    s_hand.addField("u", /*with_history=*/true);
    s_asm.initializeField("u", ics[idx], 0.0);
    s_hand.initializeField("u", ics[idx], 0.0);
    assembled->initialize(s_asm);
    hand.initialize(s_hand);

    double t = 0.0;
    for (int s = 0; s < kSteps; ++s) {
      const auto r1 = assembled->solve(s_asm, t, kDt);
      const auto r2 = hand.solve(s_hand, t, kDt);
      require(r1.converged && r2.converged, "lagged D(u) step must converge");
      s_asm.update();
      s_hand.update();
      t += kDt;

      const auto& ua = s_asm.current("u");
      const auto& uh = s_hand.current("u");
      double local_diff = 0.0;
      for (std::size_t c = 0; c < ua.size(); ++c) {
        local_diff = std::max(local_diff,
                              std::fabs(ua.hostData()[c] - uh.hostData()[c]));
      }
      requireClose(globalMax(local_diff, opaque_comm), 0.0, kTol,
                   "assembled vs hand lagged D(u) parity (ic=" +
                       std::to_string(idx) + ", step=" + std::to_string(s) +
                       ")");
    }
  }

  // Runtime collective refusal when D(u) evaluates negative.
  {
    alouette::EquationSystem neg_sys("neg_lagged_diff");
    neg_sys.addField("u", alouette::FieldLayout::Nonconserved);
    neg_sys.addEquation(alouette::Equation("u", 1.0)
                            .add(alouette::selfDiffusion(0.1))
                            .add(alouette::transport("u", "-0.5 * u")));
    auto neg_prob = alouette::assembleBoundaryFv(neg_sys, grid, bcs, opts);
    alouette::FieldState bad_state(grid, alouette::ExecutionKind::Host);
    bad_state.addField("u", /*with_history=*/true);
    bad_state.initializeField("u", alouette::ConstantCoefficient(1.0), 0.0);
    neg_prob->initialize(bad_state);

    bool threw = false;
    try {
      (void)neg_prob->solve(bad_state, 0.0, kDt);
    } catch (const std::invalid_argument&) {
      threw = true;
    } catch (const std::runtime_error&) {
      threw = true;
    }
    require(threw,
            "negative runtime D(u) must throw std::invalid_argument or std::runtime_error");
  }
}

/**
 * \brief Verify all P9 negative controls throw `std::invalid_argument`.
 * \param opaque_comm Opaque MPI communicator pointer.
 */
void testNegativeControls(void* opaque_comm) {
  alouette::core::BoundaryGrid grid(4, 4, 1.0, 1.0, opaque_comm);
  const std::vector<alouette::BoundaryCondition> good_bcs{
      alouette::BoundaryCondition::insulated(alouette::BoundarySide::All)};

  // 1. Two evolved fields.
  {
    alouette::EquationSystem sys("two_evolved");
    sys.addField("u", alouette::FieldLayout::Nonconserved);
    sys.addField("v", alouette::FieldLayout::Nonconserved);
    sys.addEquation(alouette::heat("u", 1.0));
    sys.addEquation(alouette::heat("v", 1.0));
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "2 evolved fields");
  }

  // 2. Frozen input field (unreferenced and referenced).
  {
    alouette::EquationSystem sys("input_unref");
    sys.addField("u", alouette::FieldLayout::Nonconserved);
    sys.addInput("T", alouette::FieldLayout::Nonconserved);
    sys.addEquation(alouette::heat("u", 1.0));
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "unreferenced frozen input field");
  }
  {
    alouette::EquationSystem sys("input_ref");
    sys.addField("u", alouette::FieldLayout::Nonconserved);
    sys.addInput("T", alouette::FieldLayout::Nonconserved);
    sys.addEquation(alouette::Equation("u").add(
        alouette::transport("u", "1.0 + 0.1 * T")));
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "referenced frozen input field");
  }

  // 3. State-dependent LocalReaction (direct & via derived).
  {
    alouette::EquationSystem sys("state_rxn_direct");
    sys.addField("u", alouette::FieldLayout::Nonconserved);
    sys.addEquation(alouette::heat("u", 1.0).add(alouette::reaction("u")));
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "state-dependent local reaction (direct)");
  }
  {
    alouette::EquationSystem sys("state_rxn_derived");
    sys.addField("u", alouette::FieldLayout::Nonconserved);
    sys.addDerived("d", "2.0 * u");
    sys.addEquation(alouette::heat("u", 1.0).add(alouette::reaction("d")));
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "state-dependent local reaction (via derived)");
  }

  // 4. biharmonic / cahnHilliard / bulkDerivative / allenCahn /
  //    scaledLaplacian / scaledLaplacianBulkDerivative.
  {
    alouette::EquationSystem sys("biharmonic");
    sys.addField("u", alouette::FieldLayout::Conserved);
    sys.addEquation(alouette::Equation("u").add(alouette::biharmonic(0.1)));
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); }, "biharmonic");
  }
  {
    alouette::EquationSystem sys("ch");
    sys.addField("c", alouette::FieldLayout::Conserved, 0.0, 0.1);
    sys.addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0));
    sys.addEquation(alouette::cahnHilliard("c", 1.0, 0.1, "f"));
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "cahnHilliard");
  }
  {
    alouette::EquationSystem sys("bulk_deriv");
    sys.addField("phi", alouette::FieldLayout::Nonconserved);
    sys.addBulkEnergy(alouette::doubleWellZeroOne("w", "phi", 1.0));
    sys.addEquation(alouette::Equation("phi").add(
        -alouette::bulkDerivative(1.0, "w", "phi")));
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "bulkDerivative");
  }
  {
    alouette::EquationSystem sys("ac");
    sys.addField("phi", alouette::FieldLayout::Nonconserved, 0.0, 0.05);
    sys.addBulkEnergy(alouette::doubleWellZeroOne("w", "phi", 1.0));
    sys.addEquation(alouette::allenCahn("phi", 1.0, 0.05, "w"));
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); }, "allenCahn");
  }
  {
    alouette::EquationSystem sys("scaled_lap");
    sys.addField("u", alouette::FieldLayout::Conserved);
    sys.addEquation(
        alouette::Equation("u").add(alouette::scaledLaplacian(1.0, "u")));
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "scaledLaplacian");
  }
  {
    alouette::EquationSystem sys("scaled_lap_bulk");
    sys.addField("c", alouette::FieldLayout::Conserved);
    sys.addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0));
    sys.addEquation(alouette::Equation("c").add(
        alouette::scaledLaplacianBulkDerivative(1.0, "f", "c")));
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "scaledLaplacianBulkDerivative");
  }

  // 5. grandPotential and thermalPhaseField.
  {
    alouette::GrandPotentialParams gp;
    gp.alpha = alouette::GrandPotentialPhase{1.0, 0.2, 0.0};
    gp.beta = alouette::GrandPotentialPhase{2.0, 0.8, 0.0};
    gp.mobility = 1.0;
    gp.phi_mobility = 1.0;
    gp.barrier_W = 1.0;
    gp.kappa = 0.05;
    auto sys = alouette::grandPotential(gp);
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "grandPotential");
  }
  {
    alouette::ThermalPhaseFieldParams tp;
    auto sys = alouette::thermalPhaseField(tp, 0.0);
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "thermalPhaseField");
  }

  // 6. Nonzero stabilization / gradient_coeff / transport reference /
  //    energyPolicy / bulk law.
  {
    alouette::EquationSystem sys("stab");
    sys.addField("u", alouette::FieldLayout::Nonconserved, 0.5, 0.0);
    sys.addEquation(alouette::heat("u", 1.0));
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "nonzero stabilization");
  }
  {
    alouette::EquationSystem sys("grad_coeff");
    sys.addField("u", alouette::FieldLayout::Nonconserved, 0.0, 0.1);
    sys.addEquation(alouette::heat("u", 1.0));
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "nonzero gradient_coeff");
  }
  {
    alouette::EquationSystem sys("transport_ref");
    sys.addField("u", alouette::FieldLayout::Nonconserved);
    sys.addEquation(alouette::Equation("u").add(
        alouette::transport("u", "0.2 + 0.1 * u", 0.5)));
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "nonzero transport reference");
  }
  {
    alouette::EquationSystem sys("energy_policy");
    sys.addField("u", alouette::FieldLayout::Nonconserved);
    sys.addEquation(alouette::heat("u", 1.0));
    sys.setEnergyPolicy(alouette::EnergyPolicy::Diagnostic);
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "non-None energyPolicy");
  }
  {
    alouette::EquationSystem sys("bulk_law_present");
    sys.addField("u", alouette::FieldLayout::Nonconserved);
    sys.addBulkEnergy(alouette::doubleWellZeroOne("w", "u", 1.0));
    sys.addEquation(alouette::heat("u", 1.0));
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "declared bulk energy law");
  }

  // 7. Negative transport sign/constant and negative self-diffusion sign.
  {
    alouette::EquationSystem sys("neg_transport_sign");
    sys.addField("u", alouette::FieldLayout::Nonconserved);
    sys.addEquation(
        alouette::Equation("u").add(-alouette::transport("u", "0.1")));
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "negative transport sign");
  }
  {
    alouette::EquationSystem sys("neg_transport_const");
    sys.addField("u", alouette::FieldLayout::Nonconserved);
    sys.addEquation(
        alouette::Equation("u").add(alouette::transport("u", "-0.1")));
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "negative transport constant");
  }
  {
    alouette::EquationSystem sys("neg_self_diff_sign");
    sys.addField("u", alouette::FieldLayout::Nonconserved);
    sys.addEquation(
        alouette::Equation("u").add(-alouette::selfDiffusion(0.1)));
    expectInvalidArg([&] { (void)alouette::lowerBoundaryFv(sys); },
                     "negative selfDiffusion sign");
  }

  // Valid system for assembly-level refusals.
  alouette::EquationSystem valid("valid_heat");
  valid.addField("u", alouette::FieldLayout::Nonconserved);
  valid.addEquation(alouette::heat("u", 1.0));

  // 8. Periodic spectral keys in solver_params.
  for (const std::string key :
       {"fft", "scheme", "substeps", "dealiasing", "transport", "order"}) {
    alouette::BoundaryFvAssemblyOptions opts;
    if (key == "substeps" || key == "order") {
      opts.solver_params.set(key, 2);
    } else if (key == "dealiasing") {
      opts.solver_params.set(key, true);
    } else {
      opts.solver_params.set(key, std::string("r2c"));
    }
    expectInvalidArg(
        [&] { (void)alouette::assembleBoundaryFv(valid, grid, good_bcs, opts); },
        "periodic solver_params key '" + key + "'");
  }

  // 9. A face has one value, not a profile sampled at its midpoint.
  using Bc = alouette::BoundaryCondition;
  using Side = alouette::BoundarySide;
  const auto insulated_y = Bc::insulated(Side::YBoth);
  const auto ramp = std::make_shared<alouette::RampCoefficient>(0.0, 0.0, 1.0);
  expectInvalidArg(
      [&] {
        (void)alouette::assembleBoundaryFv(
            valid, grid, {Bc::dirichlet(Side::XBoth, ramp), insulated_y});
      },
      "spatial Dirichlet profile along vertical faces");
  expectInvalidArg(
      [&] {
        (void)alouette::assembleBoundaryFv(
            valid, grid, {Bc::insulated(Side::All), Bc::dirichlet(Side::XBoth, 1.0)});
      },
      "overlapping all-face and axis declarations");

  // Empty, incomplete, and mismatched BCs.
  expectInvalidArg(
      [&] { (void)alouette::assembleBoundaryFv(valid, grid, {}); },
      "empty BCs");
  expectInvalidArg(
      [&] {
        (void)alouette::assembleBoundaryFv(
            valid, grid,
            {alouette::BoundaryCondition::insulated(
                alouette::BoundarySide::XBoth)});
      },
      "incomplete BCs (missing y axis)");
  expectInvalidArg(
      [&] {
        (void)alouette::assembleBoundaryFv(
            valid, grid,
            {alouette::BoundaryCondition::insulated(
                 alouette::BoundarySide::XMin),
             alouette::BoundaryCondition::insulated(
                 alouette::BoundarySide::YBoth)});
      },
      "incomplete BCs (missing XMax face)");
  expectInvalidArg(
      [&] {
        (void)alouette::assembleBoundaryFv(
            valid, grid,
            {alouette::BoundaryCondition::insulated(
                 alouette::BoundarySide::XMin),
             alouette::BoundaryCondition::dirichlet(
                 alouette::BoundarySide::XMax, 0.0),
             alouette::BoundaryCondition::insulated(
                 alouette::BoundarySide::YBoth)});
      },
      "mismatched BC kinds on x axis");
  expectInvalidArg(
      [&] {
        (void)alouette::assembleBoundaryFv(
            valid, grid,
            {alouette::BoundaryCondition::insulated(
                 alouette::BoundarySide::XBoth),
             alouette::BoundaryCondition::insulated(
                 alouette::BoundarySide::YMin),
             alouette::BoundaryCondition::dirichlet(
                 alouette::BoundarySide::YMax, 0.0)});
      },
      "mismatched BC kinds on y axis");

  // 10. ExecutionKind::Device contract (refused on CPU-only builds, resident on GPU).
  {
    alouette::BoundaryFvAssemblyOptions opts;
    opts.execution = alouette::ExecutionKind::Device;
#ifdef ALOUETTE_HAVE_GPU
    auto dev_prob = alouette::assembleBoundaryFv(valid, grid, good_bcs, opts);
    require(dev_prob->execution() == alouette::ExecutionKind::Device &&
                !dev_prob->requiresHostResidency(),
            "GPU assembleBoundaryFv(Device) must return Device problem");
#else
    expectInvalidArg(
        [&] { (void)alouette::assembleBoundaryFv(valid, grid, good_bcs, opts); },
        "ExecutionKind::Device refusal");
#endif
  }

  // 11. Device-resident FieldState refusal under strict Host residency.
#ifdef ALOUETTE_HAVE_GPU
  if (alouette::Runtime::deviceCount() > 0) {
    auto prob = alouette::assembleBoundaryFv(valid, grid, good_bcs);
    alouette::FieldState dev_state(grid, alouette::ExecutionKind::Device);
    dev_state.addField("u", /*with_history=*/true);
    bool init_ok = false;
    try {
      prob->initialize(dev_state);
    } catch (const std::invalid_argument& exc) {
      const std::string msg = exc.what();
      init_ok = msg.find("Host-resident") != std::string::npos ||
                msg.find("staging") != std::string::npos;
    }
    require(init_ok,
            "Device-resident FieldState initialize() must refuse without staging");

    bool solve_ok = false;
    try {
      (void)prob->solve(dev_state, 0.0, 0.01);
    } catch (const std::invalid_argument& exc) {
      const std::string msg = exc.what();
      solve_ok = msg.find("Host-resident") != std::string::npos ||
                 msg.find("staging") != std::string::npos;
    }
    require(solve_ok,
            "Device-resident FieldState solve() must refuse without staging");
  }
#endif
}

}  // namespace

/**
 * \brief Entry point for the P9 2D mixed-boundary FV equation subset test suite.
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

    testLoweringSnapshotAndMetadata();
    testInsulatedConstantProductionBalance(opaque_comm);
    testDirichletAnalyticProfiles(opaque_comm);
    testCommonSmoothSpectralVsFv(opaque_comm);
    testLaggedStateDiffusivityAndHarmonicFaces(opaque_comm);
    testNegativeControls(opaque_comm);

    if (rank == 0) {
      std::printf("test_equation_boundary_fv PASSED (np=%d)\n", size);
    }
  } catch (const std::exception& exc) {
    std::fprintf(stderr, "ERROR: %s\n", exc.what());
    exit_code = 1;
  }
  alouette::Runtime::finalize();
  return exit_code;
}
