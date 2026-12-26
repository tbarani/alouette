// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_equation_resolution.cxx
 * \brief P1 unit and MPI checks for equation descriptors, resolver, canonical
 *        identity, capacity limits, POD kernel packs, and collective agreement.
 * \author Tommaso Barani
 */

#include "alouette/core/Runtime.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/models/PhysicsIdentity.h"
#include "equations/KernelDescriptors.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

/**
 * \brief Throw when a test assertion fails.
 * \param condition Required condition.
 * \param msg       Diagnostic description.
 */
void require(bool condition, const std::string& msg) {
  if (!condition) {
    throw std::runtime_error("test_equation_resolution failed: " + msg);
  }
}

/**
 * \brief Throw when two floating-point values differ by more than `tol`.
 * \param got      Measured value.
 * \param expected Expected value.
 * \param tol      Maximum allowed absolute error.
 * \param msg      Check description.
 */
void requireClose(double got, double expected, double tol,
                  const std::string& msg) {
  const double err = std::fabs(got - expected);
  if (!(err <= tol)) {
    throw std::runtime_error("test_equation_resolution mismatch in " + msg +
                             ": got " + std::to_string(got) + ", expected " +
                             std::to_string(expected));
  }
}

/**
 * \brief Expect `resolve(sys)` to throw `std::invalid_argument` containing `substr`.
 * \param sys    Invalid equation system builder.
 * \param substr Required error-path substring inside `what()`.
 * \param label  Test label.
 */
void requireResolveThrows(const alouette::EquationSystem& sys,
                          const std::string& substr, const std::string& label) {
  bool caught = false;
  try {
    (void)alouette::resolve(sys);
  } catch (const std::invalid_argument& e) {
    const std::string msg = e.what();
    if (msg.find(substr) != std::string::npos) {
      caught = true;
    } else {
      throw std::runtime_error(label + ": expected substring '" + substr +
                               "', got '" + msg + "'");
    }
  }
  require(caught, label + ": expected std::invalid_argument containing '" +
                      substr + "'");
}

/**
 * \brief Test-only recipe helper tagging contributions with an origin string.
 * \param target Target field name.
 * \param C      Time coefficient reference.
 * \param D      Diffusivity reference.
 * \param q_expr Optional source/reaction expression (empty to omit).
 * \return Configured `Equation`.
 */
alouette::Equation makeTestHeatEquation(const std::string& target,
                                        alouette::ScalarRef C,
                                        alouette::ScalarRef D,
                                        const std::string& q_expr = {}) {
  alouette::Equation eq(target, std::move(C));
  eq.add(alouette::selfDiffusion(std::move(D)).withOrigin("recipe:test_heat"));
  if (!q_expr.empty()) {
    eq.add(alouette::reaction(q_expr).withOrigin("recipe:test_heat"));
  }
  return eq;
}

/**
 * \brief Verify canonical layout ordering, name/slot maps, and snapshot immutability.
 */
void testCanonicalLayoutAndImmutability() {
  alouette::EquationSystem sys("layout_test");
  sys.addField("c", alouette::FieldLayout::Conserved, 0.0, 0.15);
  sys.addField("phi", alouette::FieldLayout::Nonconserved, 0.1, 0.02);
  sys.addInput("T", alouette::FieldLayout::Nonconserved);
  sys.setParameter("a", 0.5);
  sys.addEquation(
      alouette::Equation("c").add(alouette::selfDiffusion(0.6)).add(
          alouette::reaction("a*(T-c)")));
  sys.addEquation(alouette::Equation("phi").add(alouette::selfDiffusion(0.2)));

  const alouette::ResolvedSystem r1 = alouette::resolve(sys);
  const alouette::ResolvedSystem r_copy = r1;
  const std::string def_before = r1.physicsDefinition();
  const std::string sum_before = r1.planSummary();

  // Mutate builder after resolution; resolved snapshots must remain invariant.
  sys.setParameter("a", 99.0);
  sys.addField("extra", alouette::FieldLayout::Conserved);

  require(r1.nFields() == 3, "nFields == 3");
  require(r1.nNonconserved() == 2 && r1.nConserved() == 1,
          "partition counts 2 nonconserved, 1 conserved");
  require(r1.nEvolved() == 2 && r1.nInputs() == 1,
          "role counts 2 evolved, 1 input");
  require(r1.fieldSlot("phi") == 0 && r1.fieldSlot("T") == 1 &&
              r1.fieldSlot("c") == 2,
          "canonical slots phi=0, T=1, c=2");
  require(r1.fieldName(0) == "phi" && r1.fieldName(1) == "T" &&
              r1.fieldName(2) == "c",
          "slotToName inverse");
  require(r1.field("T").isFrozen(), "input T is frozen");
  require(!r1.field("c").isFrozen() && !r1.field("phi").isFrozen(),
          "evolved fields not frozen");
  require(r1.readFields() ==
              std::vector<std::string>({"phi", "T", "c"}),
          "readFields in canonical order");
  require(r1.writeFields() == std::vector<std::string>({"phi", "c"}),
          "writeFields exclude frozen input T");
  require(r1.physicsDefinition() == def_before &&
              r_copy.physicsDefinition() == def_before,
          "resolved snapshot invariant after builder mutation");
  require(r1.planSummary() == sum_before, "planSummary invariant");
}

/**
 * \brief Verify recipe-expanded origins and parameter refs match hand assembly.
 */
void testRecipeExpansionEqualsHandAssembly() {
  alouette::EquationSystem sys_recipe("heat_demo");
  sys_recipe.addField("T", alouette::FieldLayout::Conserved);
  sys_recipe.setParameter("C", 2.5);
  sys_recipe.setParameter("D", 0.7);
  sys_recipe.addEquation(makeTestHeatEquation(
      "T", alouette::ScalarRef::parameter("C"),
      alouette::ScalarRef::parameter("D"), "0.3"));

  alouette::EquationSystem sys_hand("heat_demo");
  sys_hand.addField("T", alouette::FieldLayout::Conserved);
  sys_hand.addEquation(alouette::Equation("T", 2.5)
                           .add(alouette::selfDiffusion(0.7))
                           .add(alouette::reaction("0.3")));

  const auto r_recipe = alouette::resolve(sys_recipe);
  const auto r_hand = alouette::resolve(sys_hand);
  require(r_recipe.equivalentPhysics(r_hand) && r_recipe == r_hand,
          "recipe expansion equals hand assembly");
  require(r_recipe.physicsDefinition() == r_hand.physicsDefinition(),
          "canonical physics definition identical");
  require(r_recipe.fingerprint() == r_hand.fingerprint(),
          "fingerprint identical");
  require(r_recipe.equations()[0].rhs[0].origin == "recipe:test_heat" &&
              r_hand.equations()[0].rhs[0].origin.empty(),
          "origin preserved for diagnostics only");
  requireClose(r_recipe.equations()[0].linear_coeff_k2, -0.7 / 2.5, 1e-15,
               "normalized linear_coeff_k2");
  requireClose(r_recipe.equations()[0].rhs[1].normalized_coefficient,
               1.0 / 2.5, 1e-15, "normalized reaction scale");
}

/**
 * \brief Verify RHS ordering, balance classification, energy policy, and identity helpers.
 */
void testOrderingBalanceAndEnergy() {
  alouette::EquationSystem a("ord");
  a.addField("u");
  a.addEquation(alouette::Equation("u")
                    .add(alouette::reaction("0.1"))
                    .add(alouette::reaction("0.2*u")));
  alouette::EquationSystem b("ord");
  b.addField("u");
  b.addEquation(alouette::Equation("u")
                    .add(alouette::reaction("0.2*u"))
                    .add(alouette::reaction("0.1")));
  const auto ra = alouette::resolve(a);
  const auto rb = alouette::resolve(b);
  require(!ra.equivalentPhysics(rb) && ra != rb,
          "RHS ordering is part of physics identity");

  // Balance resolution rules.
  alouette::EquationSystem closed_ok("bal");
  closed_ok.addField("c", alouette::FieldLayout::Conserved);
  closed_ok.addEquation(
      alouette::Equation("c").add(alouette::selfDiffusion(0.5)));
  require(alouette::resolve(closed_ok).equations()[0].balance ==
              alouette::BalanceClass::Closed,
          "pure diffusion resolves to Closed");
  require(ra.equations()[0].balance == alouette::BalanceClass::Driven,
          "reaction resolves to Driven");

  alouette::EquationSystem driven_pure("bal");
  driven_pure.addField("c", alouette::FieldLayout::Conserved);
  driven_pure.addEquation(alouette::Equation("c")
                              .setBalance(alouette::BalanceClass::Driven)
                              .add(alouette::selfDiffusion(0.5)));
  require(alouette::resolve(driven_pure).equations()[0].balance ==
              alouette::BalanceClass::Driven,
          "explicit Driven preserved on pure diffusion");

  alouette::EquationSystem closed_bad("bal");
  closed_bad.addField("c", alouette::FieldLayout::Conserved);
  closed_bad.addEquation(alouette::Equation("c")
                             .setBalance(alouette::BalanceClass::Closed)
                             .add(alouette::selfDiffusion(0.5))
                             .add(alouette::reaction("0.1")));
  requireResolveThrows(closed_bad, "equations[0].rhs[1]",
                       "explicit Closed rejects reaction");

  // Energy policy.
  require(!ra.hasEnergy() && ra.energyPolicy() == alouette::EnergyPolicy::None,
          "default EnergyPolicy is None");
  a.setEnergyPolicy(alouette::EnergyPolicy::Diagnostic);
  requireResolveThrows(a, "requires a bulk energy law",
                       "explicit Diagnostic without bulk energy");
  a.setEnergyPolicy(alouette::EnergyPolicy::Dissipation);
  requireResolveThrows(a, "requires a bulk energy law",
                       "explicit Dissipation without bulk energy");
  a.setEnergyPolicy(alouette::EnergyPolicy::None);
  require(alouette::resolve(a) == ra, "explicit and automatic None have identical physics");

  // PhysicsIdentity compatibility.
  require(alouette::canonicalPhysicsDefinition(ra.physicsDefinition()) ==
              ra.physicsDefinition(),
          "physicsDefinition is already canonical");
  require(alouette::physicsFingerprint(ra.physicsDefinition()) ==
              ra.fingerprint(),
          "fingerprint matches PhysicsIdentity");
}

/**
 * \brief Verify structured error paths and capacity refusals.
 */
void testValidationErrorPathsAndCapacity() {
  {
    alouette::EquationSystem s("");
    s.addField("u").addEquation(alouette::Equation("u"));
    requireResolveThrows(s, "system.name", "empty system name");
  }
  {
    alouette::EquationSystem s("bad_id");
    s.addField("1bad").addEquation(alouette::Equation("1bad"));
    requireResolveThrows(s, "fields[0].name", "malformed field identifier");
  }
  {
    alouette::EquationSystem s("builtin_id");
    s.addField("sin").addEquation(alouette::Equation("sin"));
    requireResolveThrows(s, "fields[0].name", "builtin field name");
  }
  {
    alouette::EquationSystem s("dup_field");
    s.addField("u").addField("u").addEquation(alouette::Equation("u"));
    requireResolveThrows(s, "fields[1].name", "duplicate field name");
  }
  {
    alouette::EquationSystem s("shadow");
    s.addField("c").setParameter("c", 1.0).addEquation(alouette::Equation("c"));
    requireResolveThrows(s, "parameters['c']", "parameter shadows field");
  }
  {
    alouette::EquationSystem s("nonfinite_param");
    s.addField("c")
        .setParameter("k", std::numeric_limits<double>::quiet_NaN())
        .addEquation(alouette::Equation("c"));
    requireResolveThrows(s, "parameters['k']", "non-finite parameter");
  }
  {
    alouette::EquationSystem s("inputs_only");
    s.addInput("T");
    requireResolveThrows(s, "fields", "no evolved fields");
  }
  {
    alouette::EquationSystem s("missing_eq");
    s.addField("u");
    requireResolveThrows(s, "fields[0].name", "missing equation");
  }
  {
    alouette::EquationSystem s("eq_for_input");
    s.addField("u").addInput("T").addEquation(alouette::Equation("T"));
    requireResolveThrows(s, "equations[0].target", "equation for input");
  }
  {
    alouette::EquationSystem s("dup_eq");
    s.addField("u")
        .addEquation(alouette::Equation("u"))
        .addEquation(alouette::Equation("u"));
    requireResolveThrows(s, "equations[1].target", "duplicate equation");
  }
  {
    alouette::EquationSystem s("unknown_target");
    s.addField("u").addEquation(alouette::Equation("nope"));
    requireResolveThrows(s, "equations[0].target", "unknown target");
  }
  {
    alouette::EquationSystem s("bad_C");
    s.addField("u").addEquation(alouette::Equation("u", 0.0));
    requireResolveThrows(s, "equations[0].timeCoefficient", "zero C");
  }
  {
    alouette::EquationSystem s("nan_C");
    s.addField("u").addEquation(
        alouette::Equation("u", std::numeric_limits<double>::quiet_NaN()));
    requireResolveThrows(s, "equations[0].timeCoefficient", "NaN C");
  }
  {
    alouette::EquationSystem s("missing_param_D");
    s.addField("u").addEquation(alouette::Equation("u").add(
        alouette::selfDiffusion(alouette::ScalarRef::parameter("missing"))));
    requireResolveThrows(s, "equations[0].rhs[0].coefficient",
                         "missing param in D");
  }
  {
    alouette::EquationSystem s("neg_D");
    s.addField("u").addEquation(
        alouette::Equation("u").add(alouette::selfDiffusion(-0.1)));
    requireResolveThrows(s, "equations[0].rhs[0].coefficient",
                         "negative diffusivity");
  }
  {
    alouette::EquationSystem s("negated_D");
    s.addField("u").addEquation(
        alouette::Equation("u").add(-alouette::selfDiffusion(0.1)));
    requireResolveThrows(s, "equations[0].rhs[0].coefficient",
                         "negated selfDiffusion");
  }
  {
    alouette::EquationSystem s("empty_expr");
    s.addField("u").addEquation(
        alouette::Equation("u").add(alouette::reaction("")));
    requireResolveThrows(s, "equations[0].rhs[0].expr", "empty expr");
  }
  {
    alouette::EquationSystem s("bad_syntax");
    s.addField("u").addEquation(
        alouette::Equation("u").add(alouette::reaction("1 + * 2")));
    requireResolveThrows(s, "equations[0].rhs[0].expr", "syntax error");
  }
  {
    alouette::EquationSystem s("unknown_var");
    s.addField("u").addEquation(
        alouette::Equation("u").add(alouette::reaction("u + nope")));
    requireResolveThrows(s, "equations[0].rhs[0].deps", "unknown var");
  }
  {
    alouette::EquationSystem s("dup_dep");
    s.addField("u").addEquation(
        alouette::Equation("u").add(alouette::reaction("u", {"u", "u"})));
    requireResolveThrows(s, "equations[0].rhs[0].deps[1]", "duplicate dep");
  }
  // Capacity refusals.
  {
    alouette::EquationSystem s("too_many_fields");
    for (int i = 0; i <= alouette::kMaxEquationFields; ++i) {
      const std::string name = "f" + std::to_string(i);
      s.addField(name).addEquation(alouette::Equation(name));
    }
    requireResolveThrows(s, "fields", "exceeds kMaxEquationFields");
  }
  {
    alouette::EquationSystem s("too_many_vars");
    s.addField("f0");
    std::string expr = "f0";
    for (int i = 1; i <= alouette::kMaxEquationExprVars; ++i) {
      const std::string p = "p" + std::to_string(i);
      s.setParameter(p, 1.0);
      expr += "+" + p;
    }
    s.addEquation(alouette::Equation("f0").add(alouette::reaction(expr)));
    requireResolveThrows(s, "equations[0].rhs[0].deps",
                         "exceeds kMaxEquationExprVars");
  }
  {
    alouette::EquationSystem s("too_many_rx");
    s.addField("u");
    alouette::Equation eq("u");
    for (int i = 0; i <= alouette::kMaxEquationReactionsPerTarget; ++i) {
      eq.add(alouette::reaction("0.1"));
    }
    s.addEquation(eq);
    requireResolveThrows(s, "equations[0].rhs[16]",
                         "exceeds kMaxEquationReactionsPerTarget");
  }
}

/**
 * \brief Verify lowered POD packs, capability report, and portable launcher.
 */
void testKernelPacksAndExecutionCapabilities() {
  alouette::EquationSystem sys("pack_test");
  sys.addField("c", alouette::FieldLayout::Conserved);
  sys.addInput("T", alouette::FieldLayout::Nonconserved);
  sys.setParameter("rate", 0.02);
  sys.addEquation(alouette::Equation("c", 2.5)
                      .add(alouette::selfDiffusion(0.5))
                      .add(alouette::reaction("rate*(T-c)"))
                      .add(-alouette::reaction("0.1*c")));

  const auto resolved = alouette::resolve(sys);
  const auto& caps = resolved.executionCapabilities();
  require(caps.host_supported && caps.device_portable,
          "capabilities report Host + portable Device");
  require(caps.canRunOn(alouette::ExecutionKind::Host), "canRunOn(Host)");
  require(caps.canRunOn(alouette::ExecutionKind::Device) ==
              alouette::deviceExecutionCompiled(),
          "canRunOn(Device) matches compile flag");
  if (!alouette::deviceExecutionCompiled()) {
    require(!caps.refusalReason(alouette::ExecutionKind::Device).empty(),
            "non-empty Device refusal reason on CPU build");
  }

  const auto& data = alouette::detail::resolvedData(resolved);
  require(data.reaction_groups.size() == 1, "one reaction group for c");
  const auto& grp = data.reaction_groups[0];
  require(grp.target_slot == resolved.fieldSlot("c") && grp.n_terms == 2,
          "group target slot and term count");

  constexpr std::size_t kCells = 32;
  std::array<double, kCells> t_buf{};
  std::array<double, kCells> c_buf{};
  std::array<double, kCells> out_buf{};
  for (std::size_t i = 0; i < kCells; ++i) {
    t_buf[i] = 1.0 + 0.05 * static_cast<double>(i);
    c_buf[i] = 0.2 + 0.02 * static_cast<double>(i);
    out_buf[i] = 0.0;
  }

  alouette::detail::ConstFieldPack u{};
  u.n_fields = 2;
  u.ptrs[resolved.fieldSlot("T")] = t_buf.data();
  u.ptrs[resolved.fieldSlot("c")] = c_buf.data();
  alouette::detail::evalReactionGroup(grp, u, out_buf.data(), kCells,
                                      alouette::ExecutionKind::Host);
  for (std::size_t i = 0; i < kCells; ++i) {
    const double expected = (0.02 * (t_buf[i] - c_buf[i]) - 0.1 * c_buf[i]) / 2.5;
    requireClose(out_buf[i], expected, 1e-15, "evalReactionGroup Host");
  }

  if (!alouette::deviceExecutionCompiled()) {
    bool threw = false;
    try {
      alouette::detail::evalReactionGroup(grp, u, out_buf.data(), kCells,
                                          alouette::ExecutionKind::Device);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "evalReactionGroup(Device) throws on CPU-only build");
  }
}

/**
 * \brief Measure deterministic repeated resolution cost (P11 P1 baseline).
 */
void testResolutionDeterminismAndCost() {
  alouette::EquationSystem sys("perf_p1");
  sys.addField("c", alouette::FieldLayout::Conserved);
  sys.addInput("T", alouette::FieldLayout::Nonconserved);
  sys.setParameter("rate", 0.02);
  sys.addEquation(alouette::Equation("c", 1.0)
                      .add(alouette::selfDiffusion(0.6))
                      .add(alouette::reaction("rate*(T-c)")));

  const std::string ref_def = alouette::resolve(sys).physicsDefinition();
  constexpr int kReps = 200;
  std::vector<double> us;
  us.reserve(kReps);
  for (int i = 0; i < kReps; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto r = alouette::resolve(sys);
    const auto dt = std::chrono::steady_clock::now() - t0;
    us.push_back(std::chrono::duration<double, std::micro>(dt).count());
    require(r.physicsDefinition() == ref_def, "deterministic resolve output");
  }
  std::sort(us.begin(), us.end());
  std::printf("[P1 resolve cost] n=%d median=%.2fus min=%.2fus max=%.2fus\n",
              kReps, us[kReps / 2], us.front(), us.back());
}

/**
 * \brief Verify collective agreement and coordinated refusal on mismatched params.
 * \param world_comm MPI communicator covering participating ranks.
 * \param rank       Caller rank in `world_comm`.
 * \param np         Size of `world_comm`.
 */
void testCollectiveAgreement(MPI_Comm world_comm, int rank, int np) {
  void* opaque_world =
      reinterpret_cast<void*>(world_comm);  // MPI_Comm handle as void*

  alouette::EquationSystem sys("collective_eq");
  sys.addField("c", alouette::FieldLayout::Conserved);
  sys.setParameter("D", 0.7);
  sys.addEquation(alouette::Equation("c").add(
      alouette::selfDiffusion(alouette::ScalarRef::parameter("D"))));

  const auto ok_res = alouette::resolve(sys);
  alouette::verifyCollectiveAgreement(ok_res, opaque_world);

  if (np > 1) {
    if (rank == 1) {
      sys.setParameter("D", 0.8);
    }
    const auto local_res = alouette::resolve(sys);
    bool threw = false;
    try {
      alouette::verifyCollectiveAgreement(local_res, opaque_world);
    } catch (const std::invalid_argument& e) {
      threw = true;
      std::printf("[P1 collective refusal rank %d] %s\n", rank, e.what());
    }
    require(threw, "mismatched parameter must throw on all ranks");
  }
}

}  // namespace

/**
 * \brief Entry point for P1 equation resolution tests.
 * \param argc Argument count forwarded to Runtime::init.
 * \param argv Argument vector forwarded to Runtime::init.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rank = 0;
  int np = 1;
  MPI_Comm world =
      reinterpret_cast<MPI_Comm>(alouette::Runtime::mpiComm());  // MPI_Comm handle as void*
  MPI_Comm_rank(world, &rank);
  MPI_Comm_size(world, &np);

  int rc = 0;
  try {
    if (rank == 0) {
      testCanonicalLayoutAndImmutability();
      testRecipeExpansionEqualsHandAssembly();
      testOrderingBalanceAndEnergy();
      testValidationErrorPathsAndCapacity();
      testKernelPacksAndExecutionCapabilities();
      testResolutionDeterminismAndCost();
    }
    testCollectiveAgreement(world, rank, np);
    if (rank == 0) {
      std::printf("PASS: test_equation_resolution (np=%d)\n", np);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL [rank %d]: %s\n", rank, e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
