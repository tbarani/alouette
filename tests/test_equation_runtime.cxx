// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_equation_runtime.cxx
 * \brief P8a checks for the runtime equation JSON converter, normalizer, and
 *        execution-plan reporter: direct canonical equality, round trip, and
 *        negative syntax.
 * \author Tommaso Barani
 */

#include "alouette/core/Runtime.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Recipes.h"
#include "alouette/equations/Runtime.h"

#include <mpi.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& msg) {
  if (!condition) {
    throw std::runtime_error("test_equation_runtime failed: " + msg);
  }
}

void requireClose(double got, double expected, double tol, const std::string& msg) {
  const double err = std::fabs(got - expected);
  if (!(err <= tol)) {
    throw std::runtime_error("test_equation_runtime mismatch in " + msg + ": got " +
                             std::to_string(got) + ", expected " +
                             std::to_string(expected));
  }
}

/// Expect fn() to throw std::invalid_argument containing substr.
template <typename Fn>
void requireThrowsInvalid(Fn&& fn, const std::string& substr, const std::string& label) {
  bool caught = false;
  try {
    fn();
  } catch (const std::invalid_argument& e) {
    const std::string msg = e.what();
    if (msg.find(substr) != std::string::npos) {
      caught = true;
    } else {
      throw std::runtime_error(label + ": expected substring '" + substr + "', got '" +
                               msg + "'");
    }
  }
  require(caught, label + ": expected std::invalid_argument containing '" + substr + "'");
}

/// Driven equation-system fragment for runtime conversion tests.
const char* kDrivenFragment = R"json({
  "version": 1,
  "name": "driven",
  "parameters": {"rate": 0.02},
  "fields": [
    {"name": "c", "role": "evolved", "layout": "conserved"},
    {"name": "T", "role": "input", "layout": "nonconserved"}
  ],
  "equations": [{
    "target": "c",
    "timeCoefficient": 1.0,
    "rhs": [
      {"kind": "cahn_hilliard", "mobility": 0.6, "kappa": 0.15,
       "bulkLaw": {"kind": "symmetric_double_well", "scale": 1.0}},
      {"kind": "reaction", "expr": "rate*(T-c)"}
    ]
  }]
})json";

/// Heat expressed as timeCoefficient (capacity) plus self_diffusion (conductivity).
const char* kHeatFragment = R"json({
  "version": 1,
  "name": "heat",
  "fields": [{"name": "u", "role": "evolved", "layout": "conserved"}],
  "equations": [{"target": "u", "rhs": [{"kind": "self_diffusion", "coefficient": 0.4}]}]
})json";

/// Exercises derived values, transport, parameter refs, top-level and inline
/// laws, both recipes, sign, and every elementary term kind.
const char* kRichFragment = R"json({
  "version": 1,
  "name": "rich",
  "parameters": {"D": 0.3, "L": 0.7, "W": 2.0, "A": 0.5},
  "energyPolicy": "diagnostic",
  "fields": [
    {"name": "phi", "role": "evolved", "layout": "nonconserved", "stabilization": 0.1},
    {"name": "c", "role": "evolved", "layout": "conserved"},
    {"name": "T", "role": "input", "layout": "nonconserved"}
  ],
  "derived": {"kappa_eff": {"expr": "W*(1+T)"}},
  "bulkLaws": [
    {"id": "w_phi", "kind": "symmetric_double_well", "field": "phi", "scale": "W"},
    {"id": "barrier", "kind": "multi_phase_barrier", "fields": ["phi", "c"],
     "scale": 1.0, "gamma": 1.5}
  ],
  "equations": [
    {"target": "phi",
     "rhs": [
       {"kind": "allen_cahn", "mobility": "L", "kappa": 0.05, "bulkLaw": "w_phi"},
       {"kind": "reaction", "expr": "kappa_eff*(T-phi)",
        "deps": ["kappa_eff", "T", "phi"]}
     ]},
    {"target": "c",
     "timeCoefficient": 2.0,
     "balance": "driven",
     "rhs": [
       {"kind": "self_diffusion", "coefficient": "D"},
       {"kind": "transport", "input": "c", "expr": "A*(1+T)", "reference": 0.1},
       {"kind": "scaled_laplacian", "coefficient": 0.2, "expr": "c*T"},
       {"kind": "bulk_derivative", "coefficient": 1.0, "bulkLaw": "barrier",
        "varField": "c", "sign": -1},
       {"kind": "scaled_laplacian_bulk_derivative", "coefficient": 0.4,
        "bulkLaw": {"kind": "double_well_zero_one", "scale": 0.5}, "varField": "c"}
     ]}
  ]
})json";

nlohmann::json baseDoc() {
  return nlohmann::json::parse(kHeatFragment);
}

void expectFromJson(const std::string& doc, const std::string& substr,
                    const std::string& label) {
  requireThrowsInvalid([&] { (void)alouette::equationSystemFromJson(doc); }, substr, label);
}

void expectNormalize(const std::string& doc, const std::string& substr,
                     const std::string& label) {
  requireThrowsInvalid([&] { (void)alouette::normalizeEquationJson(doc); }, substr, label);
}

/// The driven fragment must resolve canonically equal to the direct builder.
void testDrivenFragmentMatchesDirectBuilder() {
  const alouette::EquationSystem converted =
      alouette::equationSystemFromJson(kDrivenFragment);
  require(converted.bulkEnergies().size() == 1, "driven: one inline bulk law");
  require(converted.bulkEnergies()[0].id() == "f_c",
          "driven: inline law receives the generated id f_c");

  alouette::EquationSystem direct("driven");
  direct.setParameter("rate", 0.02)
      .addField("c", alouette::FieldLayout::Conserved, 0.0, 0.15)
      .addInput("T", alouette::FieldLayout::Nonconserved)
      .addBulkEnergy(alouette::doubleWellSymmetric("f_c", "c", 1.0))
      .addEquation(alouette::cahnHilliard("c", 0.6, 0.15, "f_c")
                       .add(alouette::reaction("rate*(T-c)")));

  const alouette::ResolvedSystem lhs = alouette::resolve(converted);
  const alouette::ResolvedSystem rhs = alouette::resolve(direct);
  require(lhs.equivalentPhysics(rhs), "driven: JSON conversion equals direct builder");
  require(lhs.physicsDefinition() == rhs.physicsDefinition(),
          "driven: canonical definitions are byte-identical");
  require(lhs.fingerprint() == rhs.fingerprint(), "driven: fingerprints match");

  // Canonical slots follow layout, not JSON order: input T precedes conserved c.
  require(lhs.fieldSlot("T") == 0 && lhs.fieldSlot("c") == 1, "driven: canonical slots");
  requireClose(lhs.field("c").gradient_coeff, 0.15, 1e-15, "driven: gradient energy");
  require(lhs.energyPolicy() == alouette::EnergyPolicy::Diagnostic,
          "driven: auto energy policy derives diagnostic");
  const alouette::ResolvedEquation& eq = lhs.equations()[0];
  require(eq.balance == alouette::BalanceClass::Driven, "driven: balance resolves driven");
  require(eq.rhs.size() == 3, "driven: recipe expands to two contributions plus reaction");
  require(eq.rhs[0].kind == alouette::ContributionKind::DissipativeBiharmonic,
          "driven: recipe biharmonic");
  require(eq.rhs[1].kind == alouette::ContributionKind::ScaledLaplacianBulkDerivative,
          "driven: recipe bulk derivative");
  require(eq.rhs[2].kind == alouette::ContributionKind::LocalReaction,
          "driven: reaction term");
  requireClose(eq.linear_coeff_k4, -0.09, 1e-15, "driven: k4 split");
  requireClose(eq.linear_coeff_k2, 0.0, 1e-15, "driven: k2 split");
  require(eq.density_groups.size() == 2, "driven: two density groups");
}

/// Heat via self_diffusion must equal the direct builder.
void testHeatFragmentMatchesDirectBuilder() {
  const alouette::ResolvedSystem lhs =
      alouette::resolve(alouette::equationSystemFromJson(kHeatFragment));
  alouette::EquationSystem direct("heat");
  direct.addField("u", alouette::FieldLayout::Conserved)
      .addEquation(alouette::Equation("u").add(alouette::selfDiffusion(0.4)));
  const alouette::ResolvedSystem rhs = alouette::resolve(direct);
  require(lhs.equivalentPhysics(rhs), "heat: JSON conversion equals direct builder");
  require(lhs.energyPolicy() == alouette::EnergyPolicy::None,
          "heat: no bulk law means no energy functional");
  const alouette::ResolvedEquation& eq = lhs.equations()[0];
  require(eq.balance == alouette::BalanceClass::Closed, "heat: closed balance");
  requireClose(eq.linear_coeff_k2, -0.4, 1e-15, "heat: k2 split");
}

/// normalize is idempotent and semantics-preserving on every fragment.
void testNormalizeRoundTrip() {
    nlohmann::json with_policy = nlohmann::json::parse(kDrivenFragment);
    with_policy["energyPolicy"] = "none";
    const std::vector<std::string> cases = {kDrivenFragment, kHeatFragment, kRichFragment,
                                            with_policy.dump()};
    for (const auto& fragment : cases) {
      const std::string once = alouette::normalizeEquationJson(fragment);
      const std::string twice = alouette::normalizeEquationJson(once);
      require(once == twice, "normalize is idempotent");
      const alouette::ResolvedSystem original =
          alouette::resolve(alouette::equationSystemFromJson(fragment));
      const alouette::ResolvedSystem normalized =
          alouette::resolve(alouette::equationSystemFromJson(once));
      require(original.equivalentPhysics(normalized),
              "normalize round trip preserves canonical physics");
      const nlohmann::json doc = nlohmann::json::parse(once);
      require(doc.at("version") == 1, "normalized document keeps version 1");
    }

    // Absent energyPolicy stays absent (auto-derivation differs from explicit none).
    const std::string driven_norm = alouette::normalizeEquationJson(kDrivenFragment);
    require(driven_norm.find("energyPolicy") == std::string::npos,
            "absent energyPolicy stays absent in normalized form");
    const std::string policy_norm = alouette::normalizeEquationJson(with_policy.dump());
    require(policy_norm.find("\"energyPolicy\":\"none\"") != std::string::npos,
            "explicit energyPolicy survives normalization");
    const alouette::ResolvedSystem auto_policy =
        alouette::resolve(alouette::equationSystemFromJson(kDrivenFragment));
    const alouette::ResolvedSystem none_policy =
        alouette::resolve(alouette::equationSystemFromJson(with_policy.dump()));
    require(auto_policy.energyPolicy() == alouette::EnergyPolicy::Diagnostic,
            "auto policy derives diagnostic");
    require(none_policy.energyPolicy() == alouette::EnergyPolicy::None,
            "explicit none stays none");
    require(!auto_policy.equivalentPhysics(none_policy),
            "explicit none differs canonically from auto");

    // Parameter references survive normalization as strings.
    nlohmann::json ref_doc = baseDoc();
    ref_doc["parameters"] = {{"D", 0.25}};
    ref_doc["equations"][0]["rhs"][0]["coefficient"] = "D";
    const std::string ref_norm = alouette::normalizeEquationJson(ref_doc.dump());
    require(ref_norm.find("\"D\"") != std::string::npos,
            "parameter reference preserved as string");
    const alouette::ResolvedSystem ref_resolved =
        alouette::resolve(alouette::equationSystemFromJson(ref_norm));
    requireClose(ref_resolved.equations()[0].rhs[0].coefficient, 0.25, 1e-15,
                 "parameter reference resolves to its value");
}

/// The plan report describes the resolved system, not the user input.
void testPlanReport() {
  const alouette::ResolvedSystem driven =
      alouette::resolve(alouette::equationSystemFromJson(kDrivenFragment));
  const nlohmann::json plan = nlohmann::json::parse(alouette::equationPlanJson(driven));
  require(plan.at("formulation") == "equation_plan_v1", "plan formulation tag");
  require(plan.at("name") == "driven", "plan name");
  require(plan.at("fingerprint") == driven.fingerprint(), "plan fingerprint");
  require(plan.at("energyPolicy") == "diagnostic", "plan energy policy");
  require(plan.at("partitions").at("fields") == 2, "plan field count");
  require(plan.at("partitions").at("nonconserved") == 1, "plan nonconserved count");
  require(plan.at("partitions").at("conserved") == 1, "plan conserved count");
  require(plan.at("partitions").at("evolved") == 1, "plan evolved count");
  require(plan.at("partitions").at("inputs") == 1, "plan input count");
  const auto& fields = plan.at("fields");
  require(fields.size() == 2, "plan fields array");
  require(fields[0].at("name") == "T" && fields[0].at("slot") == 0 &&
              fields[0].at("role") == "input",
          "plan slot 0 is the input T");
  require(fields[1].at("name") == "c" && fields[1].at("slot") == 1,
          "plan slot 1 is c");
  requireClose(fields[1].at("gradientCoeff").get<double>(), 0.15, 1e-15,
               "plan gradient coefficient");
  requireClose(plan.at("parameters").at("rate").get<double>(), 0.02, 1e-15,
               "plan parameters");
  require(plan.at("writeFields") == nlohmann::json::array({"c"}), "plan write fields");
  const auto& equations = plan.at("equations");
  require(equations.size() == 1, "plan equation count");
  require(equations[0].at("target") == "c" && equations[0].at("targetSlot") == 1,
          "plan equation target");
  require(equations[0].at("balance") == "driven", "plan balance");
  requireClose(equations[0].at("linearCoeffK4").get<double>(), -0.09, 1e-15,
               "plan k4 split");
  require(equations[0].at("rhs").size() == 3, "plan rhs count");
  require(equations[0].at("rhs")[0].at("kind") == "dissipative_biharmonic",
          "plan canonical kind names");
  require(equations[0].at("densityGroups").size() == 2, "plan density groups");
  require(plan.at("execution").at("hostSupported") == true, "plan host capability");
  require(plan.find("physicsDefinition") == plan.end(),
          "plan does not repeat the canonical physics definition");
  require(plan.at("bulkEnergies").size() == 1 &&
              plan.at("bulkEnergies")[0].at("id") == "f_c",
          "plan bulk law id");

  // Rich plan: transport flags, derived deps, inline law registration order.
  const alouette::ResolvedSystem rich =
      alouette::resolve(alouette::equationSystemFromJson(kRichFragment));
  const nlohmann::json rich_plan =
      nlohmann::json::parse(alouette::equationPlanJson(rich));
  require(rich_plan.at("partitions").at("nonconserved") == 2 &&
              rich_plan.at("partitions").at("conserved") == 1,
          "rich plan partitions");
  require(rich_plan.at("fields")[2].at("name") == "c" &&
              rich_plan.at("fields")[2].at("hasFlux") == true &&
              rich_plan.at("fields")[2].at("needsGradient") == true,
          "rich plan transport flags on c");
  require(rich_plan.at("equations")[0].at("target") == "phi" &&
              rich_plan.at("equations")[1].at("target") == "c",
          "rich plan canonical equation order");
  const auto& c_rhs = rich_plan.at("equations")[1].at("rhs");
  require(c_rhs.size() == 5, "rich plan c rhs count");
  require(c_rhs[1].at("kind") == "conservative_transport" &&
              c_rhs[1].at("transportInput") == "c",
          "rich plan transport contribution");
  requireClose(c_rhs[1].at("reference").get<double>(), 0.1, 1e-15,
               "rich plan transport reference");
  requireClose(c_rhs[1].at("normalizedReference").get<double>(), 0.05, 1e-15,
               "rich plan normalized reference");
  require(c_rhs[4].at("bulkLawId") == "f_c", "rich plan inline law id");
  const auto derived_deps =
      rich_plan.at("equations")[0].at("rhs")[2].at("derivedDeps").get<std::vector<std::string>>();
  require(std::find(derived_deps.begin(), derived_deps.end(), "kappa_eff") !=
              derived_deps.end(),
          "rich plan derived dependency");
  require(rich_plan.at("bulkEnergies").size() == 3 &&
              rich_plan.at("bulkEnergies")[0].at("id") == "w_phi" &&
              rich_plan.at("bulkEnergies")[1].at("id") == "barrier" &&
              rich_plan.at("bulkEnergies")[2].at("id") == "f_c",
          "rich plan law registration order");
  requireClose(rich_plan.at("equations")[1].at("linearCoeffK2").get<double>(), -0.2,
               1e-15, "rich plan c k2 split");
}

/// Positive syntax: dedupe, explicit inline ids, derived plus transport.
void testPositiveSyntax() {
  // Identical inline laws dedupe to one registered law.
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"] = nlohmann::json::array(
        {{{"kind", "bulk_derivative"},
          {"coefficient", 1.0},
          {"bulkLaw", {{"kind", "symmetric_double_well"}, {"scale", 1.0}}},
          {"varField", "u"}},
         {{"kind", "scaled_laplacian_bulk_derivative"},
          {"coefficient", 0.5},
          {"bulkLaw", {{"kind", "symmetric_double_well"}, {"scale", 1.0}}},
          {"varField", "u"}}});
    const alouette::EquationSystem sys = alouette::equationSystemFromJson(doc.dump());
    require(sys.bulkEnergies().size() == 1, "identical inline laws dedupe to one law");
    require(sys.bulkEnergies()[0].id() == "f_u", "deduped inline law id is f_u");
    const alouette::ResolvedSystem resolved = alouette::resolve(sys);
    require(resolved.bulkEnergies().size() == 1, "deduped law resolves once");
    doc["parameters"] = {{"left", 1.0}, {"right", 1.0}};
    auto& rhs = doc["equations"][0]["rhs"];
    rhs[0]["bulkLaw"]["scale"] = "left";
    rhs[1]["bulkLaw"]["scale"] = "right";
    expectFromJson(doc.dump(), "collides", "independent parameters require separate law ids");
    rhs[1]["bulkLaw"]["id"] = "other_law";
    const auto normalized = nlohmann::json::parse(alouette::normalizeEquationJson(doc.dump()));
    require(normalized["equations"][0]["rhs"][1]["bulkLaw"]["scale"] == "right",
            "equal defaults preserve distinct parameter references");
  }
  // Explicit inline law id overrides the generated one.
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0] = {{"kind", "bulk_derivative"},
                                     {"coefficient", 1.0},
                                     {"bulkLaw", {{"id", "my_law"},
                                                  {"kind", "symmetric_double_well"},
                                                  {"scale", 1.0}}},
                                     {"varField", "u"}};
    const alouette::EquationSystem sys = alouette::equationSystemFromJson(doc.dump());
    require(sys.bulkEnergies().size() == 1 && sys.bulkEnergies()[0].id() == "my_law",
            "explicit inline law id honored");
  }
  // Inline single-field law without field defaults to varField.
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0] = {{"kind", "bulk_derivative"},
                                     {"coefficient", 1.0},
                                     {"bulkLaw", {{"kind", "double_well_zero_one"}}},
                                     {"varField", "u"}};
    const alouette::EquationSystem sys = alouette::equationSystemFromJson(doc.dump());
    require(sys.bulkEnergies().size() == 1 && sys.bulkEnergies()[0].id() == "f_u",
            "inline law field defaults to varField");
  }
}

/// Negative syntax: every rejection carries a structured path substring.
void testNegativeSyntax() {
  expectFromJson("{not json", "invalid JSON", "malformed JSON");
  expectFromJson("[1,2]", "expected a JSON object", "non-object document");
  expectFromJson("{\"version\": 1, \"version\": 2}", "duplicate key 'version'",
                 "duplicate object key");
  expectFromJson("{}", "required key 'version'", "missing version");
  expectFromJson("{\"version\": \"1\"}", "must be the integer 1", "string version");
  expectFromJson("{\"version\": 1.0}", "must be the integer 1", "floating version");
  {
    nlohmann::json doc = baseDoc();
    doc["version"] = 2;
    expectFromJson(doc.dump(), "unsupported version", "version 2 rejected");
    expectNormalize(doc.dump(), "unsupported version", "normalize rejects version 2");
  }
  {
    nlohmann::json doc = baseDoc();
    doc.erase("version");
    expectFromJson(doc.dump(), "required key 'version'", "missing version key");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["typo"] = 1;
    expectFromJson(doc.dump(), "unknown key 'typo'", "unknown top-level key");
    expectNormalize(doc.dump(), "unknown key 'typo'", "normalize rejects unknown key");
  }
  expectFromJson(
      "{\"kind\": \"spectral_evolution\", \"name\": \"x\", \"model\": {}}",
      "unknown key 'kind'", "outer problem fragment rejected (inner object only)");
  {
    nlohmann::json doc = baseDoc();
    doc["fields"][0]["role"] = "frozen";
    expectFromJson(doc.dump(), "unknown role", "bad role");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["fields"][0]["layout"] = "sideways";
    expectFromJson(doc.dump(), "unknown layout", "bad layout");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["fields"].push_back(doc["fields"][0]);
    expectFromJson(doc.dump(), "duplicate field name", "duplicate field");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["fields"][0]["name"] = "1u";
    expectFromJson(doc.dump(), "invalid identifier", "malformed identifier");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["fields"][0]["name"] = "sin";
    expectFromJson(doc.dump(), "ScalarExpr built-in", "built-in identifier");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["fields"][0]["stabilization"] = "S";
    expectFromJson(doc.dump(), "must be a number", "string stabilization");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["fields"].push_back({{"name", "T"}, {"role", "input"}, {"stabilization", 0.5}});
    expectFromJson(doc.dump(), "input field must have zero stabilization",
                   "input stabilization");
  }
  {
    nlohmann::json doc = baseDoc();
    for (int i = 0; i < alouette::kMaxEquationFields; ++i) {
      doc["fields"].push_back({{"name", "f" + std::to_string(i)}, {"role", "input"}});
    }
    expectFromJson(doc.dump(), "exceeds maximum field capacity", "field capacity");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["parameters"] = {{"u", 1.0}};
    expectFromJson(doc.dump(), "shadows field", "parameter shadowing field");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["target"] = "missing";
    expectFromJson(doc.dump(), "unknown field 'missing'", "unknown target");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["fields"].push_back({{"name", "T"}, {"role", "input"}});
    doc["equations"][0]["target"] = "T";
    expectFromJson(doc.dump(), "input field", "equation on input field");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"].push_back(doc["equations"][0]);
    expectFromJson(doc.dump(), "duplicate equation", "duplicate equation target");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["fields"].push_back({{"name", "v"}, {"role", "evolved"}});
    expectFromJson(doc.dump(), "missing equation", "evolved field without equation");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0]["kind"] = "flux";
    expectFromJson(doc.dump(), "unknown kind 'flux'", "unknown term kind");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0]["kind"] = "heat";
    expectFromJson(doc.dump(), "does not exist in v1", "gated heat kind");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0]["kind"] = "grand_potential_phase";
    expectFromJson(doc.dump(), "not exposed", "gated GP term kind");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0]["kind"] = "local_reaction";
    expectFromJson(doc.dump(), "the runtime name is 'reaction'", "renamed kind hint");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0].erase("coefficient");
    expectFromJson(doc.dump(), "required key 'coefficient'", "missing coefficient");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0]["coefficient"] = "D";
    expectFromJson(doc.dump(), "unknown parameter 'D'", "unknown parameter ref");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["parameters"] = {{"D", 0.5}};
    doc["equations"][0]["rhs"][0]["coefficient"] = "u";
    expectFromJson(doc.dump(), "field-dependent", "field name as coefficient");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0]["coefficient"] = true;
    expectFromJson(doc.dump(), "must be a number or a parameter name string",
                   "boolean coefficient");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0]["sign"] = 2;
    expectFromJson(doc.dump(), "must be 1 or -1", "bad sign");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0]["bogus"] = 1;
    expectFromJson(doc.dump(), "unknown key 'bogus'", "unknown term key");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"] = nlohmann::json::array();
    expectFromJson(doc.dump(), "must not be empty", "empty rhs");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0].erase("rhs");
    expectFromJson(doc.dump(), "required key 'rhs'", "missing rhs");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["balance"] = "unspecified";
    expectFromJson(doc.dump(), "unknown balance", "bad balance");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["energyPolicy"] = "bogus";
    expectFromJson(doc.dump(), "unknown energy policy", "bad energy policy");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0] = {{"kind", "reaction"}};
    expectFromJson(doc.dump(), "required key 'expr'", "reaction missing expr");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0] = {{"kind", "reaction"}, {"expr", ""}};
    expectFromJson(doc.dump(), "must not be empty", "empty reaction expr");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0] = {{"kind", "reaction"},
                                     {"expr", "u"},
                                     {"deps", {"u", "u"}}};
    expectFromJson(doc.dump(), "duplicate dependency", "duplicate deps");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0] = {{"kind", "reaction"},
                                     {"expr", "u"},
                                     {"deps", {"nope"}}};
    expectFromJson(doc.dump(), "unknown dependency 'nope'", "unknown dep");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0] = {{"kind", "transport"},
                                     {"input", "nope"},
                                     {"expr", "1.0"}};
    expectFromJson(doc.dump(), "unknown field 'nope'", "transport unknown input");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["derived"] = {{"k", {{"expr", "u*2"}}}};
    doc["equations"][0]["rhs"][0] = {{"kind", "transport"},
                                     {"input", "k"},
                                     {"expr", "1.0"}};
    expectFromJson(doc.dump(), "gradient of derived slot", "transport derived input");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0] = {{"kind", "transport"},
                                     {"input", "u"},
                                     {"expr", "1.0"},
                                     {"reference", "R"}};
    expectFromJson(doc.dump(), "must be a number", "transport string reference");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0] = {{"kind", "transport"},
                                     {"input", "u"},
                                     {"expr", "1.0"},
                                     {"reference", -0.5}};
    expectFromJson(doc.dump(), "must be non-negative", "negative reference");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0] = {{"kind", "cahn_hilliard"},
                                     {"mobility", 0.6},
                                     {"kappa", 0.15},
                                     {"bulkLaw", "w"},
                                     {"sign", 1}};
    expectFromJson(doc.dump(), "unknown key 'sign'", "recipe sign key rejected");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["bulkLaws"] = nlohmann::json::array(
        {{{"kind", "symmetric_double_well"}, {"field", "u"}}});
    expectFromJson(doc.dump(), "required key 'id'", "top-level law missing id");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["bulkLaws"] = nlohmann::json::array(
        {{{"id", "w"}, {"kind", "grand_potential_parabolic"}, {"field", "u"}}});
    expectFromJson(doc.dump(), "not exposed", "gated GP law kind");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["bulkLaws"] = nlohmann::json::array(
        {{{"id", "w"}, {"kind", "double_well_symmetric"}, {"field", "u"}}});
    expectFromJson(doc.dump(), "the runtime name is 'symmetric_double_well'",
                   "renamed law kind hint");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["bulkLaws"] =
        nlohmann::json::array({{{"id", "w"}, {"kind", "multi_phase_barrier"}}});
    expectFromJson(doc.dump(), "required key 'fields'", "barrier missing fields");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["bulkLaws"] = nlohmann::json::array(
        {{{"id", "w"}, {"kind", "symmetric_double_well"}, {"field", "nope"}}});
    expectFromJson(doc.dump(), "unknown field 'nope'", "law unknown field");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["bulkLaws"] = nlohmann::json::array(
        {{{"id", "w"}, {"kind", "symmetric_double_well"}, {"field", "u"}},
         {{"id", "w"}, {"kind", "symmetric_double_well"}, {"field", "u"}}});
    expectFromJson(doc.dump(), "duplicate bulk law id", "duplicate law id");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0] = {{"kind", "bulk_derivative"},
                                     {"coefficient", 1.0},
                                     {"bulkLaw", "w"},
                                     {"varField", "u"}};
    expectFromJson(doc.dump(), "unknown bulk law 'w'", "unknown law ref");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"] = nlohmann::json::array(
        {{{"kind", "bulk_derivative"},
          {"coefficient", 1.0},
          {"bulkLaw", {{"kind", "symmetric_double_well"}, {"scale", 1.0}}},
          {"varField", "u"}},
         {{"kind", "bulk_derivative"},
          {"coefficient", 1.0},
          {"bulkLaw", {{"kind", "symmetric_double_well"}, {"scale", 2.0}}},
          {"varField", "u"}}});
    expectFromJson(doc.dump(), "collides", "inline law id collision");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["fields"].push_back({{"name", "T"}, {"role", "input"}});
    doc["equations"][0]["rhs"][0] = {{"kind", "bulk_derivative"},
                                     {"coefficient", 1.0},
                                     {"bulkLaw", {{"kind", "symmetric_double_well"},
                                                  {"field", "T"}}},
                                     {"varField", "u"}};
    expectFromJson(doc.dump(), "does not belong to bulk law", "varField outside law");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"][0] = {{"kind", "bulk_derivative"},
                                     {"coefficient", 1.0},
                                     {"bulkLaw", {{"kind", "symmetric_double_well"}}},
                                     {"varField", "missing"}};
    expectFromJson(doc.dump(), "varField", "unknown varField with inline law omitting field");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["fields"].push_back({{"name", "T"}, {"role", "input"}});
    doc["equations"][0]["rhs"][0] = {{"kind", "cahn_hilliard"},
                                     {"mobility", 0.6},
                                     {"kappa", 0.15},
                                     {"bulkLaw", {{"kind", "symmetric_double_well"},
                                                  {"field", "T"}}}};
    expectFromJson(doc.dump(), "bulkLaw", "cahn_hilliard target outside bulk law");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["derived"] = {{"u", {{"expr", "1.0"}}}};
    expectFromJson(doc.dump(), "shadows", "derived shadowing field");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["derived"] = {{"k", {{"kind", "grand_potential_chemical_potential"}}}};
    expectFromJson(doc.dump(), "unknown key 'kind'", "law-backed derived gated");
  }
}

/// Elementary self_diffusion / biharmonic kappa must not declare gradient energy.
void testElementaryKappaDoesNotDeclareGradientEnergy() {
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["rhs"] = nlohmann::json::array(
        {{{"kind", "self_diffusion"}, {"coefficient", 0.4}, {"kappa", 0.1}},
         {{"kind", "biharmonic"}, {"coefficient", 0.2}, {"kappa", 0.3}}});
    const alouette::ResolvedSystem lhs =
        alouette::resolve(alouette::equationSystemFromJson(doc.dump()));
    alouette::EquationSystem direct("heat");
    direct.addField("u", alouette::FieldLayout::Conserved)
        .addEquation(alouette::Equation("u")
                         .add(alouette::selfDiffusion(0.4, 0.1))
                         .add(alouette::biharmonic(0.2, 0.3)));
    const alouette::ResolvedSystem rhs = alouette::resolve(direct);
    require(lhs.physicsDefinition() == rhs.physicsDefinition(),
            "elementary kappa matches direct builder byte-for-byte");
    requireClose(lhs.field("u").gradient_coeff, 0.0, 1e-15,
                 "elementary kappa does not implicitly set gradientCoeff");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["fields"][0]["gradientCoeff"] = 0.25;
    doc["equations"][0]["rhs"] = nlohmann::json::array(
        {{{"kind", "self_diffusion"}, {"coefficient", 0.4}, {"kappa", 0.25}},
         {{"kind", "biharmonic"}, {"coefficient", 0.2}, {"kappa", 0.25}}});
    const alouette::ResolvedSystem lhs =
        alouette::resolve(alouette::equationSystemFromJson(doc.dump()));
    alouette::EquationSystem direct("heat");
    direct.addField("u", alouette::FieldLayout::Conserved, 0.0, 0.25)
        .addEquation(alouette::Equation("u")
                         .add(alouette::selfDiffusion(0.4, 0.25))
                         .add(alouette::biharmonic(0.2, 0.25)));
    const alouette::ResolvedSystem rhs = alouette::resolve(direct);
    require(lhs.physicsDefinition() == rhs.physicsDefinition(),
            "matching elementary kappa equals direct builder byte-for-byte");
    requireClose(lhs.field("u").gradient_coeff, 0.25, 1e-15,
                 "matching elementary kappa preserves explicit field gradientCoeff");
  }
  {
    nlohmann::json doc = baseDoc();
    doc["fields"][0]["gradientCoeff"] = 0.25;
    doc["equations"][0]["rhs"] = nlohmann::json::array(
        {{{"kind", "self_diffusion"}, {"coefficient", 0.4}, {"kappa", 0.1}}});
    const alouette::EquationSystem sys =
        alouette::equationSystemFromJson(doc.dump());
    requireThrowsInvalid([&] { (void)alouette::resolve(sys); },
                         "conflicts with resolved gradient energy",
                         "mismatched elementary kappa rejected by resolve");
  }
}

/// The converter accepts; resolve() refuses with expanded-index paths.
void testResolveValidationSplit() {
  {
    nlohmann::json doc = baseDoc();
    doc["equations"][0]["balance"] = "closed";
    doc["equations"][0]["rhs"].push_back({{"kind", "reaction"}, {"expr", "u"}});
    const alouette::EquationSystem sys = alouette::equationSystemFromJson(doc.dump());
    requireThrowsInvalid([&] { (void)alouette::resolve(sys); },
                         "incompatible with explicit closed balance",
                         "closed balance plus reaction refused by resolve");
  }
  {
    nlohmann::json doc = nlohmann::json::parse(kDrivenFragment);
    doc["fields"][0]["gradientCoeff"] = 0.2;
    const alouette::EquationSystem sys = alouette::equationSystemFromJson(doc.dump());
    requireThrowsInvalid([&] { (void)alouette::resolve(sys); },
                         "conflicts with addField gradientCoeff",
                         "kappa conflict refused by resolve");
  }
}

/// Verify index expansion macros ("for", "{a..b}", "sum(...)") and refusals,
/// including the unified kMaxMacroIndex bound limit, overflow-safe extremes
/// (INT64_MAX, unsigned beyond INT64_MAX), and nested sum(...) rejection.
void testIndexExpansions() {
  // 1. 30-grain multi_phase_barrier via "for" and "{0..29}".
  {
    const std::string macro_json = R"json({
      "version": 1,
      "name": "grains_30",
      "energyPolicy": "dissipation",
      "parameters": {"L": 5.0, "kappa": 0.1, "scale": 1.0, "gamma": 2.0},
      "fields": [
        {"for": {"i": [0, 29]}, "name": "phi_{i}", "layout": "nonconserved",
         "stabilization": 25.0, "gradientCoeff": 0.1}
      ],
      "bulkLaws": [
        {"id": "B", "kind": "multi_phase_barrier", "fields": ["phi_{0..29}"],
         "scale": "scale", "gamma": "gamma"}
      ],
      "equations": [
        {"for": {"i": [0, 29]}, "target": "phi_{i}",
         "rhs": [{"kind": "allen_cahn", "mobility": "L", "kappa": "kappa", "bulkLaw": "B"}]}
      ]
    })json";

    alouette::EquationSystem direct("grains_30");
    direct.setEnergyPolicy(alouette::EnergyPolicy::Dissipation)
        .setParameter("L", 5.0)
        .setParameter("kappa", 0.1)
        .setParameter("scale", 1.0)
        .setParameter("gamma", 2.0);
    std::vector<std::string> names;
    for (int i = 0; i < 30; ++i) {
      const std::string name = "phi_" + std::to_string(i);
      names.push_back(name);
      direct.addField(name, alouette::FieldLayout::Nonconserved, 25.0, 0.1);
    }
    direct.addBulkEnergy(alouette::multiPhaseBarrier(
        "B", names, alouette::ScalarRef::parameter("scale"),
        alouette::ScalarRef::parameter("gamma")));
    for (const auto& name : names) {
      direct.addEquation(alouette::allenCahn(
          name, alouette::ScalarRef::parameter("L"),
          alouette::ScalarRef::parameter("kappa"), "B"));
    }

    const alouette::ResolvedSystem lhs =
        alouette::resolve(alouette::equationSystemFromJson(macro_json));
    const alouette::ResolvedSystem rhs = alouette::resolve(direct);
    require(lhs == rhs, "30-grain macro JSON must equal direct builder");
    const std::string norm1 = alouette::normalizeEquationJson(macro_json);
    const std::string norm2 = alouette::normalizeEquationJson(norm1);
    require(norm1 == norm2, "normalizeEquationJson must be idempotent after macro expansion");
  }

  // 2. Derived slots must coexist with a full field pack, including its last field.
  {
    const std::string sum_json = R"json({
      "version": 1,
      "name": "sum_test",
      "energyPolicy": "none",
      "fields": [
        {"for": {"i": [1, 64]}, "name": "eta_{i}", "layout": "nonconserved"}
      ],
      "derived": {
        "S2": {"expr": "sum(i=61..64: eta_{i}*eta_{i})"},
        "H": {"expr": "sum(i=61..64: h5(eta_{i}))"}
      },
      "equations": [
        {"for": {"i": [1, 64]}, "target": "eta_{i}",
         "rhs": [{"kind": "reaction", "expr": "eta_{i}*(S2 - H)"}]}
      ]
    })json";
    const alouette::ResolvedSystem sys =
        alouette::resolve(alouette::equationSystemFromJson(sum_json));
    require(sys.nFields() == 64, "sum_test expanded 64 fields");
    require(sys.equations().size() == 64, "sum_test expanded 64 equations");
  }

  // 3. Negative cases.
  auto bad_for = [](const std::string& for_obj, const char* needle, const char* label) {
    const std::string text = std::string("{\"version\":1,\"name\":\"bad\",\"fields\":[{\"for\":") +
                             for_obj +
                             ",\"name\":\"u_{i}\"}],\"equations\":[{\"target\":\"u_0\",\"rhs\":[{\"kind\":\"self_diffusion\",\"coefficient\":1}]}]}";
    requireThrowsInvalid([&] { (void)alouette::equationSystemFromJson(text); }, needle, label);
  };
  bad_for("{\"i\":[3,1]}", "range start exceeds end", "for start > end");
  bad_for("{\"i\":[-1,1]}", "non-negative", "for negative bound");
  bad_for("{\"i\":[0.5,1]}", "2-element integer array", "for non-integer bound");
  bad_for("{\"i\":[0,1],\"j\":[0,1]}", "exactly one index variable", "for multi-key");
  bad_for("{\"i\":[0,100]}", "exceeds maximum field capacity", "for oversized range");

  requireThrowsInvalid(
      [&] {
        (void)alouette::equationSystemFromJson(R"json({
          "version":1,"name":"bad_range",
          "fields":[{"for":{"i":[0,2]},"name":"p_{i}"}],
          "bulkLaws":[{"id":"B","kind":"multi_phase_barrier","fields":["p_{2..0}"]}],
          "equations":[{"for":{"i":[0,2]},"target":"p_{i}","rhs":[{"kind":"self_diffusion","coefficient":1}]}]
        })json");
      },
      "range start exceeds end", "bulkLaws range start > end");

  requireThrowsInvalid(
      [&] {
        (void)alouette::equationSystemFromJson(R"json({
          "version":1,"name":"bad_range_tok",
          "fields":[{"for":{"i":[0,2]},"name":"p_{i}"}],
          "bulkLaws":[{"id":"B","kind":"multi_phase_barrier","fields":["p_{a..b}"]}],
          "equations":[{"for":{"i":[0,2]},"target":"p_{i}","rhs":[{"kind":"self_diffusion","coefficient":1}]}]
        })json");
      },
      "non-negative integers", "bulkLaws non-numeric range");

  auto bad_sum = [](const char* expr, const char* needle, const char* label) {
    const std::string text = std::string(R"json({"version":1,"name":"bad_sum","fields":[{"name":"u"}],"derived":{"s":{"expr":")json") +
                             expr + R"json("}},"equations":[{"target":"u","rhs":[{"kind":"reaction","expr":"s"}]}]})json";
    requireThrowsInvalid([&] { (void)alouette::equationSystemFromJson(text); }, needle, label);
  };
  bad_sum("sum(i=1..2: u", "unbalanced parentheses", "sum unbalanced parens");
  bad_sum("sum(i=3..1: u)", "range start exceeds end", "sum start > end");
  bad_sum("sum(i=1..2 u)", "requires ':'", "sum missing colon");
  bad_sum("sum(i=1..2:   )", "must not be empty", "sum empty body");

  // 4. Unified index limit (kMaxMacroIndex): every macro form rejects bounds
  // above the cap, INT64_MAX, and unsigned values beyond INT64_MAX, and
  // nested sum(...) macros are refused explicitly.
  bad_for("{\"i\":[0,1000001]}", "maximum index value", "for bound above cap");
  bad_for("{\"i\":[0,9223372036854775807]}", "maximum index value",
          "for INT64_MAX bound");
  bad_for("{\"i\":[9223372036854775807,9223372036854775807]}", "maximum index value",
          "for singleton at INT64_MAX");
  bad_for("{\"i\":[0,9223372036854775808]}", "maximum index value",
          "for unsigned beyond INT64_MAX");
  bad_for("{\"i\":[0,18446744073709551615]}", "maximum index value",
          "for UINT64_MAX bound");
  bad_sum("sum(i=0..1000001: u)", "maximum index value", "sum bound above cap");
  bad_sum("sum(i=0..9223372036854775807: u)", "maximum index value",
          "sum INT64_MAX bound");
  bad_sum("sum(i=1..2: sum(j=1..2: u))", "nested sum", "sum nested macro");
  bad_sum("sum(i=1..2: (sum(j=1..2: u)))", "nested sum", "sum nested in parens");

  requireThrowsInvalid(
      [&] {
        (void)alouette::equationSystemFromJson(R"json({
          "version":1,"name":"bad_range_cap",
          "fields":[{"for":{"i":[0,2]},"name":"p_{i}"}],
          "bulkLaws":[{"id":"B","kind":"multi_phase_barrier","fields":["p_{0..1000001}"]}],
          "equations":[{"for":{"i":[0,2]},"target":"p_{i}","rhs":[{"kind":"self_diffusion","coefficient":1}]}]
        })json");
      },
      "maximum index value", "bulkLaws range bound above cap");

  // 5. Bounds exactly at kMaxMacroIndex still expand in every macro form, and
  // sequential (non-nested) sum(...) macros in one expression remain valid.
  {
    const std::string text = R"json({
      "version":1,"name":"cap_for",
      "fields":[{"for":{"i":[1000000,1000000]},"name":"u_{i}","role":"evolved","layout":"conserved"}],
      "equations":[{"target":"u_1000000","rhs":[{"kind":"self_diffusion","coefficient":1}]}]
    })json";
    require(alouette::normalizeEquationJson(text).find("u_1000000") != std::string::npos,
            "for bound at kMaxMacroIndex expands");
  }
  {
    const std::string text = R"json({
      "version":1,"name":"cap_sum","energyPolicy":"none",
      "fields":[{"for":{"i":[1000000,1000000]},"name":"eta_{i}","layout":"nonconserved"}],
      "derived":{"S2":{"expr":"sum(i=1000000..1000000: eta_{i}*eta_{i})"}},
      "equations":[{"target":"eta_1000000","rhs":[{"kind":"reaction","expr":"eta_1000000*S2"}]}]
    })json";
    const std::string norm = alouette::normalizeEquationJson(text);
    require(norm.find("eta_1000000*eta_1000000") != std::string::npos,
            "sum bound at kMaxMacroIndex expands");
    require(norm.find("sum(") == std::string::npos,
            "sum macro fully expanded at kMaxMacroIndex");
  }
  {
    const std::string text = R"json({
      "version": 1,
      "name": "cap_range",
      "energyPolicy": "dissipation",
      "parameters": {"L": 5.0, "kappa": 0.1, "scale": 1.0, "gamma": 2.0},
      "fields": [
        {"for": {"i": [999999, 1000000]}, "name": "phi_{i}", "layout": "nonconserved",
         "stabilization": 25.0, "gradientCoeff": 0.1}
      ],
      "bulkLaws": [
        {"id": "B", "kind": "multi_phase_barrier", "fields": ["phi_{999999..1000000}"],
         "scale": "scale", "gamma": "gamma"}
      ],
      "equations": [
        {"for": {"i": [999999, 1000000]}, "target": "phi_{i}",
         "rhs": [{"kind": "allen_cahn", "mobility": "L", "kappa": "kappa", "bulkLaw": "B"}]}
      ]
    })json";
    require(alouette::normalizeEquationJson(text).find("phi_1000000") != std::string::npos,
            "range shorthand bound at kMaxMacroIndex expands");
  }
  {
    const std::string text = R"json({
      "version":1,"name":"seq_sum",
      "fields":[{"name":"eta","role":"evolved","layout":"nonconserved"}],
      "derived":{"S2":{"expr":"sum(i=1..2: eta) + sum(j=1..2: eta)"}},
      "equations":[{"target":"eta","rhs":[{"kind":"reaction","expr":"eta*S2"}]}]
    })json";
    require(alouette::normalizeEquationJson(text).find("sum(") == std::string::npos,
            "sequential sum macros both expand");
  }
}

}  // namespace

/**
 * \brief Entry point for P8a runtime equation JSON tests.
 * \param argc Argument count forwarded to Runtime::init.
 * \param argv Argument vector forwarded to Runtime::init.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rank = 0;
  MPI_Comm world =
      reinterpret_cast<MPI_Comm>(alouette::Runtime::mpiComm());  // MPI_Comm handle as void*
  MPI_Comm_rank(world, &rank);

  int rc = 0;
  try {
    if (rank == 0) {
      testDrivenFragmentMatchesDirectBuilder();
      testHeatFragmentMatchesDirectBuilder();
      testNormalizeRoundTrip();
      testPlanReport();
      testPositiveSyntax();
      testNegativeSyntax();
      testElementaryKappaDoesNotDeclareGradientEnergy();
      testResolveValidationSplit();
      testIndexExpansions();
      std::printf("PASS: test_equation_runtime\n");
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL [rank %d]: %s\n", rank, e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
