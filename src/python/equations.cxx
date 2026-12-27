// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file equations.cxx
 * \brief The P8c composable-equation bindings: value types, builders, recipe
 *        factories, the resolver, the JSON runtime converter and the owning
 *        spectral assembly (docs/DESIGN_COMPOSABLE_EQUATIONS.md, section P8c).
 * \author Tommaso Barani
 */
#include "alouette/assembly/BoundaryFvLowering.h"
#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Recipes.h"
#include "alouette/equations/Runtime.h"
#include "alouette/models/ThermalPhaseField.h"

#include "bindings.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <string>
#include <vector>

namespace py = pybind11;

namespace alouette {
namespace python {

namespace {

/**
 * \brief Map a Python execution string to ExecutionKind.
 * \param text Requested execution ("host", "device" or "cuda").
 * \param caller Entry point named in the refusal message.
 * \return The matching ExecutionKind.
 * \throws std::invalid_argument On any other string.
 */
ExecutionKind parseExecution(const std::string& text, const char* caller) {
  if (text == "host") {
    return ExecutionKind::Host;
  }
  if (text == "device" || text == "cuda") {
    return ExecutionKind::Device;
  }
  throw std::invalid_argument(std::string(caller) + ": unknown execution '" +
                              text + "' (expected 'host' or 'device')");
}

}  // namespace

/**
 * \brief Register the P8c composable-equation surface with pybind11.
 *
 * Binds the value types and builders (ScalarRef, Contribution, Equation,
 * BulkEnergyLaw, EquationSystem), the resolved metadata (ResolvedSystem and
 * its field/equation reports), the recipe factories (heat, cahnHilliard,
 * grandPotential, ...), the resolver (resolve, verifyCollectiveAgreement),
 * the P8a JSON runtime converter (equationSystemFromJson,
 * normalizeEquationJson, equationPlanJson) and the owning assembly
 * (assembleSpectral -> SpectralModel). No second parser and no per-cell
 * callback system is exposed: every call routes through the same C++ entry
 * points the CLI uses.
 *
 * Must run AFTER bindModel: SpectralModel derives from Model, and the legacy
 * Solver and SpectralEvolutionProblem.setModel accept it through that
 * registered base. None of the bound types holds MPI, Kokkos or FFT state, so
 * none is counted by the live-object counter and none requires init(); only
 * verifyCollectiveAgreement touches the communicator and calls requireInit()
 * first.
 *
 * \param m The pybind11 module to register the classes and functions on.
 */
void bindEquations(py::module_& m) {
  // ---- enums --------------------------------------------------------------
  py::enum_<FieldLayout>(m, "FieldLayout",
                         "Canonical spectral/storage partition of a field.")
      .value("Nonconserved", FieldLayout::Nonconserved)
      .value("Conserved", FieldLayout::Conserved);
  py::enum_<FieldRole>(m, "FieldRole",
                       "Role of a declared field within a stage.")
      .value("Evolved", FieldRole::Evolved)
      .value("Input", FieldRole::Input);
  py::enum_<BalanceClass>(m, "BalanceClass",
                          "Balance classification of an evolved equation.")
      .value("Auto", BalanceClass::Auto)
      .value("Closed", BalanceClass::Closed)
      .value("Driven", BalanceClass::Driven)
      .value("Unspecified", BalanceClass::Unspecified);
  py::enum_<EnergyPolicy>(m, "EnergyPolicy",
                          "Energy/Lyapunov functional declaration policy.")
      .value("None", EnergyPolicy::None)
      .value("Diagnostic", EnergyPolicy::Diagnostic)
      .value("Dissipation", EnergyPolicy::Dissipation);
  py::enum_<BulkEnergyKind>(m, "BulkEnergyKind",
                            "Verified bulk free-energy law families.")
      .value("DoubleWellZeroOne", BulkEnergyKind::DoubleWellZeroOne)
      .value("DoubleWellSymmetric", BulkEnergyKind::DoubleWellSymmetric)
      .value("MultiPhaseBarrier", BulkEnergyKind::MultiPhaseBarrier)
      .value("GrandPotentialParabolic", BulkEnergyKind::GrandPotentialParabolic);
  py::enum_<GrandPotentialInterpolation>(
      m, "GrandPotentialInterpolation",
      "Interpolation for parabolic grand-potential laws.")
      .value("Cubic", GrandPotentialInterpolation::Cubic)
      .value("Quintic", GrandPotentialInterpolation::Quintic)
      .value("MultiPhaseSwitch", GrandPotentialInterpolation::MultiPhaseSwitch);
  py::enum_<ContributionKind>(m, "ContributionKind",
                              "Elementary RHS contribution kinds.")
      .value("SelfDiffusion", ContributionKind::SelfDiffusion)
      .value("LocalReaction", ContributionKind::LocalReaction)
      .value("DissipativeBiharmonic", ContributionKind::DissipativeBiharmonic)
      .value("ScaledLaplacian", ContributionKind::ScaledLaplacian)
      .value("BulkDerivative", ContributionKind::BulkDerivative)
      .value("ScaledLaplacianBulkDerivative",
             ContributionKind::ScaledLaplacianBulkDerivative)
      .value("ConservativeTransport", ContributionKind::ConservativeTransport)
      .value("GrandPotentialPhase", ContributionKind::GrandPotentialPhase)
      .value("GrandPotentialComposition",
             ContributionKind::GrandPotentialComposition)
      .value("GrandPotentialVariableComposition",
             ContributionKind::GrandPotentialVariableComposition);
  py::enum_<DerivedLawKind>(m, "DerivedLawKind",
                            "Law-backed pointwise derived value kinds.")
      .value("GrandPotentialChemicalPotential",
             DerivedLawKind::GrandPotentialChemicalPotential)
      .value("GrandPotentialSwitchDenominator",
             DerivedLawKind::GrandPotentialSwitchDenominator)
      .value("GrandPotentialWeightedOmega",
             DerivedLawKind::GrandPotentialWeightedOmega);
  py::enum_<MultiplierKind>(m, "MultiplierKind",
                            "Spectral multiplier kind of a density group.")
      .value("Identity", MultiplierKind::Identity)
      .value("ScaledLaplacian", MultiplierKind::ScaledLaplacian);

  // ---- ScalarRef ----------------------------------------------------------
  py::class_<ScalarRef>(m, "ScalarRef",
                        "Numeric coefficient: a literal double or a reference "
                        "to a named EquationSystem parameter.")
      .def(py::init<>())
      .def(py::init([](py::int_ value) {
             if (py::isinstance<py::bool_>(value)) {
               throw py::type_error("ScalarRef: bool is not a numeric scalar");
             }
             return ScalarRef(value.cast<double>());
           }),
           py::arg("value"))
      .def(py::init<double>(), py::arg("value"))
      .def_static("parameter", &ScalarRef::parameter, py::arg("param_name"),
                  "Reference a named system parameter instead of a literal.")
      .def("isParameter", &ScalarRef::isParameter)
      .def("literalValue", &ScalarRef::literalValue)
      .def("parameterName", &ScalarRef::parameterName);
  py::implicitly_convertible<double, ScalarRef>();
  py::implicitly_convertible<py::int_, ScalarRef>();

  // ---- GrandPotentialPhase -------------------------------------------------
  py::class_<GrandPotentialPhase>(
      m, "GrandPotentialPhase",
      "One parabolic GP phase: f_a(c) = (c - c_eq)^2 / (2*chi) + mu_eq*c + offset.")
      .def(py::init<double, double, double>(), py::arg("chi") = 1.0,
           py::arg("c_eq") = 0.0, py::arg("offset") = 0.0)
      .def_readwrite("chi", &GrandPotentialPhase::chi)
      .def_readwrite("c_eq", &GrandPotentialPhase::c_eq)
      .def_readwrite("offset", &GrandPotentialPhase::offset);

  // ---- BulkEnergyLaw and its factories --------------------------------------
  py::class_<BulkEnergyLaw>(
      m, "BulkEnergyLaw",
      "Verified bulk free-energy law descriptor; build with doubleWellZeroOne, "
      "doubleWellSymmetric, multiPhaseBarrier or grandPotentialParabolic and "
      "register with EquationSystem.addBulkEnergy.")
      .def(py::init<>())
      .def("id", &BulkEnergyLaw::id)
      .def("kind", &BulkEnergyLaw::kind)
      .def("version", &BulkEnergyLaw::version)
      .def("fields", &BulkEnergyLaw::fields)
      .def("scale", &BulkEnergyLaw::scale)
      .def("interaction", &BulkEnergyLaw::interaction)
      .def("grandPotentialPhases", &BulkEnergyLaw::grandPotentialPhases)
      .def("grandPotentialInterpolation",
           &BulkEnergyLaw::grandPotentialInterpolation)
      .def("grandPotentialMuEq", &BulkEnergyLaw::grandPotentialMuEq);

  m.def("doubleWellZeroOne", &alouette::doubleWellZeroOne, py::arg("id"),
        py::arg("field"), py::arg("barrier_height") = ScalarRef(1.0),
        "Declare f(u) = W * u^2 * (1 - u)^2 (double_well_zero_one_v1).");
  m.def("doubleWellSymmetric", &alouette::doubleWellSymmetric, py::arg("id"),
        py::arg("field"), py::arg("scale") = ScalarRef(1.0),
        "Declare f(u) = scale * (u^2 - 1)^2 / 4 (spinodal_ch convention).");
  m.def("multiPhaseBarrier", &alouette::multiPhaseBarrier, py::arg("id"),
        py::arg("fields"), py::arg("scale") = ScalarRef(1.0),
        py::arg("gamma") = ScalarRef(1.5),
        "Declare the multi-phase Moelans barrier B(eta).");
  m.def("grandPotentialParabolic",
        static_cast<BulkEnergyLaw (*)(std::string, std::string, std::string,
                                      std::vector<GrandPotentialPhase>,
                                      GrandPotentialInterpolation, double,
                                      ScalarRef)>(
            &alouette::grandPotentialParabolic),
        py::arg("id"), py::arg("phi_field"), py::arg("comp_field"),
        py::arg("phases"), py::arg("interpolation"), py::arg("mu_eq") = 0.0,
        py::arg("barrier_height") = ScalarRef(1.0),
        "Declare a two-phase one-OP parabolic grand-potential law.");
  m.def("grandPotentialParabolic",
        static_cast<BulkEnergyLaw (*)(std::string, std::vector<std::string>,
                                      std::string,
                                      std::vector<GrandPotentialPhase>,
                                      GrandPotentialInterpolation, double,
                                      ScalarRef)>(
            &alouette::grandPotentialParabolic),
        py::arg("id"), py::arg("phi_fields"), py::arg("comp_field"),
        py::arg("phases"), py::arg("interpolation"), py::arg("mu_eq") = 0.0,
        py::arg("barrier_height") = ScalarRef(1.0),
        "Declare a multi-OP parabolic grand-potential law (MultiPhaseSwitch).");

  // ---- Contribution and its factories ----------------------------------------
  py::class_<Contribution>(
      m, "Contribution",
      "One signed RHS contribution; build with the module-level factories "
      "(selfDiffusion, reaction, transport, biharmonic, ...).")
      .def(py::init<>())
      .def("kind", &Contribution::kind)
      .def("sign", &Contribution::sign)
      .def("diffusivity", &Contribution::diffusivity)
      .def("coefficient", &Contribution::coefficient)
      .def("transportInput", &Contribution::transportInput)
      .def("hasFactor", &Contribution::hasFactor)
      .def("factor", &Contribution::factor)
      .def("bulkLawId", &Contribution::bulkLawId)
      .def("varField", &Contribution::varField)
      .def("derivedName", &Contribution::derivedName)
      .def("alphaMobility", &Contribution::alphaMobility)
      .def("expr", &Contribution::expr)
      .def("deps", &Contribution::deps)
      .def("origin", &Contribution::origin)
      .def("withOrigin", &Contribution::withOrigin, py::arg("origin"),
           "Return a copy carrying a diagnostic origin label (excluded from "
           "physics identity).")
      .def("__neg__", [](const Contribution& c) { return -c; },
           "Negate the sign (unary minus).");

  m.def("selfDiffusion",
        static_cast<Contribution (*)(ScalarRef)>(&alouette::selfDiffusion),
        py::arg("diffusivity"), "Create +D * lap(u).");
  m.def("selfDiffusion",
        static_cast<Contribution (*)(ScalarRef, ScalarRef)>(
            &alouette::selfDiffusion),
        py::arg("mobility"), py::arg("kappa"),
        "Create +(mobility * kappa) * lap(u).");
  m.def("reaction", &alouette::reaction, py::arg("expr"),
        py::arg("deps") = std::vector<std::string>{},
        "Create a local pointwise reaction/source +r(u, params).");
  m.def("transport", &alouette::transport, py::arg("input"),
        py::arg("coefficient_expr"), py::arg("reference") = 0.0,
        "Create a conservative transport term +div(A grad input).");
  m.def("biharmonic",
        static_cast<Contribution (*)(ScalarRef)>(&alouette::biharmonic),
        py::arg("coeff"), "Create -b * lap^2(u).");
  m.def("biharmonic",
        static_cast<Contribution (*)(ScalarRef, ScalarRef)>(
            &alouette::biharmonic),
        py::arg("mobility"), py::arg("kappa"),
        "Create -(mobility * kappa) * lap^2(u).");
  m.def("scaledLaplacian", &alouette::scaledLaplacian, py::arg("scale"),
        py::arg("expr"), py::arg("deps") = std::vector<std::string>{},
        "Create +a * lap(g(u, params)).");
  m.def("bulkDerivative", &alouette::bulkDerivative, py::arg("scale"),
        py::arg("bulk_law_id"), py::arg("var_field"),
        "Create +scale * df/d(var_field).");
  m.def("scaledLaplacianBulkDerivative",
        &alouette::scaledLaplacianBulkDerivative, py::arg("scale"),
        py::arg("bulk_law_id"), py::arg("var_field"),
        "Create +scale * lap(df/d(var_field)).");
  m.def("grandPotentialPhase", &alouette::grandPotentialPhase, py::arg("scale"),
        py::arg("bulk_law_id"), py::arg("mu_derived"),
        "Create the two-phase GP order-parameter driving density.");
  m.def("grandPotentialComposition", &alouette::grandPotentialComposition,
        py::arg("mobility"), py::arg("reference"), py::arg("bulk_law_id"),
        py::arg("mu_derived"),
        "Create the compensated constant-mobility GP composition density.");
  m.def("grandPotentialVariableComposition",
        &alouette::grandPotentialVariableComposition,
        py::arg("alpha_mobility"), py::arg("beta_mobility"),
        py::arg("reference"), py::arg("bulk_law_id"), py::arg("mu_derived"),
        "Create the two-phase variable-mobility GP composition transport.");

  // ---- Equation --------------------------------------------------------------
  py::class_<Equation>(m, "Equation",
                       "One evolved target equation C * dt(u) = sum(RHS).")
      .def(py::init<std::string, ScalarRef>(), py::arg("target"),
           py::arg("time_coefficient") = ScalarRef(1.0))
      .def("setTimeCoefficient", &Equation::setTimeCoefficient,
           py::arg("time_coefficient"),
           py::return_value_policy::reference_internal)
      .def("setBalance", &Equation::setBalance, py::arg("balance"),
           py::return_value_policy::reference_internal)
      .def("add",
           static_cast<Equation& (Equation::*)(Contribution)>(&Equation::add),
           py::arg("contribution"),
           py::return_value_policy::reference_internal)
      .def("add",
           static_cast<Equation& (Equation::*)(
               const std::vector<Contribution>&)>(&Equation::add),
           py::arg("contributions"),
           py::return_value_policy::reference_internal)
      .def("target", &Equation::target)
      .def("timeCoefficient", &Equation::timeCoefficient)
      .def("balance", &Equation::balance)
      .def("rhs", &Equation::rhs);

  // ---- builder-side declarations ------------------------------------------------
  py::class_<FieldDecl>(
      m, "FieldDecl",
      "Raw field or input declaration stored on an EquationSystem.")
      .def_readonly("name", &FieldDecl::name)
      .def_readonly("layout", &FieldDecl::layout)
      .def_readonly("role", &FieldDecl::role)
      .def_readonly("stabilization", &FieldDecl::stabilization)
      .def_readonly("gradient_coeff", &FieldDecl::gradient_coeff);
  py::class_<GradientEnergyDecl>(
      m, "GradientEnergyDecl",
      "Explicit gradient-energy declaration for one evolved field.")
      .def_readonly("field", &GradientEnergyDecl::field)
      .def_readonly("kappa", &GradientEnergyDecl::kappa);
  py::class_<DerivedLawDecl>(
      m, "DerivedLawDecl",
      "Declaration of a law-backed pointwise derived value.")
      .def_readonly("name", &DerivedLawDecl::name)
      .def_readonly("bulk_law_id", &DerivedLawDecl::bulk_law_id)
      .def_readonly("kind", &DerivedLawDecl::kind)
      .def_readonly("dependencies", &DerivedLawDecl::dependencies);

  // ---- EquationSystem (mutable builder) -------------------------------------------
  py::class_<EquationSystem>(
      m, "EquationSystem",
      "Mutable builder for a simultaneous system of equations. Pass it to "
      "alouette.resolve or alouette.assembleSpectral; fluent methods return "
      "the same builder for chaining.")
      .def(py::init<std::string>(), py::arg("name"))
      .def("addField", &EquationSystem::addField, py::arg("name"),
           py::arg("layout") = FieldLayout::Nonconserved,
           py::arg("stabilization") = 0.0, py::arg("gradient_coeff") = 0.0,
           py::return_value_policy::reference_internal)
      .def("addInput", &EquationSystem::addInput, py::arg("name"),
           py::arg("layout") = FieldLayout::Nonconserved,
           py::return_value_policy::reference_internal)
      .def("addDerived", &EquationSystem::addDerived, py::arg("name"),
           py::arg("expr"), py::return_value_policy::reference_internal)
      .def("addDerivedLaw", &EquationSystem::addDerivedLaw, py::arg("name"),
           py::arg("bulk_law_id"), py::arg("kind"),
           py::arg("dependencies") = std::vector<std::string>{},
           py::return_value_policy::reference_internal)
      .def("setParameter", &EquationSystem::setParameter, py::arg("name"),
           py::arg("value"), py::return_value_policy::reference_internal)
      .def("addEquation", &EquationSystem::addEquation, py::arg("equation"),
           py::return_value_policy::reference_internal)
      .def("addBulkEnergy", &EquationSystem::addBulkEnergy, py::arg("law"),
           py::return_value_policy::reference_internal)
      .def("setGradientEnergy", &EquationSystem::setGradientEnergy,
           py::arg("field"), py::arg("kappa"),
           py::return_value_policy::reference_internal)
      .def("setEnergyPolicy", &EquationSystem::setEnergyPolicy,
           py::arg("policy"), py::return_value_policy::reference_internal)
      .def("name", &EquationSystem::name)
      .def("fields", &EquationSystem::fields)
      .def("parameters", &EquationSystem::parameters)
      .def("equations", &EquationSystem::equations)
      .def("bulkEnergies", &EquationSystem::bulkEnergies)
      .def("gradientEnergies", &EquationSystem::gradientEnergies)
      .def("derivedDefinitions", &EquationSystem::derivedDefinitions)
      .def("derivedLaws", &EquationSystem::derivedLaws)
      .def("energyPolicy", &EquationSystem::energyPolicy)
      .def("hasExplicitEnergyPolicy", &EquationSystem::hasExplicitEnergyPolicy);

  // ---- resolved metadata ------------------------------------------------------------
  py::class_<ResolvedField>(
      m, "ResolvedField",
      "Resolved immutable metadata for one field or input slot.")
      .def_readonly("name", &ResolvedField::name)
      .def_readonly("slot", &ResolvedField::slot)
      .def_readonly("layout", &ResolvedField::layout)
      .def_readonly("role", &ResolvedField::role)
      .def_readonly("stabilization", &ResolvedField::stabilization)
      .def_readonly("gradient_coeff", &ResolvedField::gradient_coeff)
      .def_readonly("needs_gradient", &ResolvedField::needs_gradient)
      .def_readonly("needs_laplacian", &ResolvedField::needs_laplacian)
      .def_readonly("has_flux", &ResolvedField::has_flux)
      .def("isFrozen", &ResolvedField::isFrozen);
  py::class_<ResolvedContribution>(
      m, "ResolvedContribution",
      "Resolved immutable metadata for one ordered RHS contribution.")
      .def_readonly("kind", &ResolvedContribution::kind)
      .def_readonly("sign", &ResolvedContribution::sign)
      .def_readonly("coefficient", &ResolvedContribution::coefficient)
      .def_readonly("normalized_coefficient",
                    &ResolvedContribution::normalized_coefficient)
      .def_readonly("expr", &ResolvedContribution::expr)
      .def_readonly("bulk_law_id", &ResolvedContribution::bulk_law_id)
      .def_readonly("bulk_law_version", &ResolvedContribution::bulk_law_version)
      .def_readonly("var_field", &ResolvedContribution::var_field)
      .def_readonly("transport_input", &ResolvedContribution::transport_input)
      .def_readonly("normalized_reference",
                    &ResolvedContribution::normalized_reference)
      .def_readonly("reference", &ResolvedContribution::reference)
      .def_readonly("alpha_mobility", &ResolvedContribution::alpha_mobility)
      .def_readonly("field_deps", &ResolvedContribution::field_deps)
      .def_readonly("field_dep_slots", &ResolvedContribution::field_dep_slots)
      .def_readonly("derived_deps", &ResolvedContribution::derived_deps)
      .def_readonly("param_deps", &ResolvedContribution::param_deps)
      .def_readonly("origin", &ResolvedContribution::origin);
  py::class_<DensityGroupInfo>(
      m, "DensityGroupInfo",
      "Metadata describing one density multiplier group on a target.")
      .def_readonly("target_slot", &DensityGroupInfo::target_slot)
      .def_readonly("multiplier_kind", &DensityGroupInfo::multiplier_kind)
      .def_readonly("const_factor", &DensityGroupInfo::const_factor)
      .def_readonly("k2_factor", &DensityGroupInfo::k2_factor)
      .def_readonly("rhs_indices", &DensityGroupInfo::rhs_indices);
  py::class_<ResolvedEquation>(
      m, "ResolvedEquation",
      "Resolved immutable representation of one target equation.")
      .def_readonly("target", &ResolvedEquation::target)
      .def_readonly("target_slot", &ResolvedEquation::target_slot)
      .def_readonly("time_coefficient", &ResolvedEquation::time_coefficient)
      .def_readonly("balance", &ResolvedEquation::balance)
      .def_readonly("linear_coeff_k2", &ResolvedEquation::linear_coeff_k2)
      .def_readonly("linear_coeff_k4", &ResolvedEquation::linear_coeff_k4)
      .def_readonly("rhs", &ResolvedEquation::rhs)
      .def_readonly("density_groups", &ResolvedEquation::density_groups);
  py::class_<ResolvedBulkEnergy>(
      m, "ResolvedBulkEnergy",
      "Resolved immutable metadata for one verified bulk free-energy law.")
      .def_readonly("id", &ResolvedBulkEnergy::id)
      .def_readonly("kind", &ResolvedBulkEnergy::kind)
      .def_readonly("version", &ResolvedBulkEnergy::version)
      .def_readonly("fields", &ResolvedBulkEnergy::fields)
      .def_readonly("field_slots", &ResolvedBulkEnergy::field_slots)
      .def_readonly("scale", &ResolvedBulkEnergy::scale)
      .def_readonly("interaction", &ResolvedBulkEnergy::interaction)
      .def_readonly("gp_phases", &ResolvedBulkEnergy::gp_phases)
      .def_readonly("gp_interpolation", &ResolvedBulkEnergy::gp_interpolation)
      .def_readonly("gp_mu_eq", &ResolvedBulkEnergy::gp_mu_eq);
  py::class_<ExecutionCapabilityReport>(
      m, "ExecutionCapabilityReport",
      "Execution-backend capability summary for a resolved system.")
      .def_readonly("host_supported", &ExecutionCapabilityReport::host_supported)
      .def_readonly("device_portable",
                    &ExecutionCapabilityReport::device_portable)
      .def_readonly("device_compiled",
                    &ExecutionCapabilityReport::device_compiled)
      .def_readonly("device_refusal_reason",
                    &ExecutionCapabilityReport::device_refusal_reason)
      .def("canRunOn",
           [](const ExecutionCapabilityReport& self, const std::string& exec) {
             return self.canRunOn(
                 parseExecution(exec, "ExecutionCapabilityReport.canRunOn"));
           },
           py::arg("exec"),
           "True when the system can execute on 'host' or 'device' here.")
      .def("refusalReason",
           [](const ExecutionCapabilityReport& self, const std::string& exec) {
             return self.refusalReason(parseExecution(
                 exec, "ExecutionCapabilityReport.refusalReason"));
           },
           py::arg("exec"),
           "Refusal reason for 'host'/'device'; empty when supported.");

  // ---- ResolvedSystem (immutable snapshot) ----------------------------------------------
  py::class_<ResolvedSystem>(
      m, "ResolvedSystem",
      "Immutable value-semantic snapshot produced by alouette.resolve(). "
      "Copies share the payload; later edits or destruction of the originating "
      "EquationSystem builder never affect it. Not constructible directly.")
      .def("name", &ResolvedSystem::name)
      .def("nFields", &ResolvedSystem::nFields)
      .def("nNonconserved", &ResolvedSystem::nNonconserved)
      .def("nConserved", &ResolvedSystem::nConserved)
      .def("nEvolved", &ResolvedSystem::nEvolved)
      .def("nInputs", &ResolvedSystem::nInputs)
      .def("fields", &ResolvedSystem::fields)
      .def("field",
           static_cast<const ResolvedField& (ResolvedSystem::*)(int) const>(
               &ResolvedSystem::field),
           py::arg("slot"), py::return_value_policy::copy)
      .def("field",
           static_cast<const ResolvedField& (ResolvedSystem::*)(
               const std::string&) const>(&ResolvedSystem::field),
           py::arg("name"), py::return_value_policy::copy)
      .def("fieldSlot", &ResolvedSystem::fieldSlot, py::arg("name"),
           "Canonical slot index for a semantic field name; ValueError if unknown.")
      .def("fieldName", &ResolvedSystem::fieldName, py::arg("slot"))
      .def("nameToSlot", &ResolvedSystem::nameToSlot)
      .def("slotToName", &ResolvedSystem::slotToName)
      .def("parameters", &ResolvedSystem::parameters)
      .def("equations", &ResolvedSystem::equations)
      .def("equationForSlot", &ResolvedSystem::equationForSlot, py::arg("slot"),
           py::return_value_policy::copy)
      .def("readFields", &ResolvedSystem::readFields)
      .def("writeFields", &ResolvedSystem::writeFields)
      .def("bulkEnergies", &ResolvedSystem::bulkEnergies)
      .def("energyPolicy", &ResolvedSystem::energyPolicy)
      .def("hasEnergy", &ResolvedSystem::hasEnergy)
      .def("executionCapabilities", &ResolvedSystem::executionCapabilities,
           py::return_value_policy::copy)
      .def("physicsDefinition", &ResolvedSystem::physicsDefinition,
           "Canonical equation_system_v1 JSON physics definition.")
      .def("fingerprint", &ResolvedSystem::fingerprint)
      .def("planSummary", &ResolvedSystem::planSummary)
      .def("equivalentPhysics", &ResolvedSystem::equivalentPhysics,
           py::arg("other"))
      .def("__eq__",
           [](const ResolvedSystem& self, const ResolvedSystem& other) {
             return self.equivalentPhysics(other);
           })
      .def("__ne__",
           [](const ResolvedSystem& self, const ResolvedSystem& other) {
             return !self.equivalentPhysics(other);
           });

  // ---- resolver ----------------------------------------------------------------------
  m.def("resolve", &alouette::resolve, py::arg("system"),
        "Validate, normalize and lower an EquationSystem into an immutable "
        "ResolvedSystem. Purely local: no MPI collectives, no FFT planning, no "
        "disk I/O, no init() required. Raises ValueError with a structured path "
        "(e.g. equations[1].rhs[2].coefficient) on validation errors.");
  m.def("verifyCollectiveAgreement",
        [](const ResolvedSystem& resolved, py::object comm) {
          requireInit("verifyCollectiveAgreement");
          void* opaque = extractMpiComm(comm, "verifyCollectiveAgreement");
          py::gil_scoped_release release;
          alouette::verifyCollectiveAgreement(resolved, opaque);
        },
        py::arg("resolved"), py::arg("comm") = py::none(),
        "COLLECTIVE over comm (None = world): verify all ranks hold identical "
        "resolved physics definitions. Every rank must call it; on mismatch all "
        "ranks raise ValueError before any subsequent collective. Requires a "
        "live runtime (alouette.init()).");

  // ---- SpectralModel (owning assembly) -----------------------------------------------------
  py::class_<SpectralModel, Model>(
      m, "SpectralModel",
      "Owning Model-compatible adapter assembled from a ResolvedSystem by "
      "alouette.assembleSpectral(). Immutable: no solver scratch, MPI handles "
      "or Kokkos objects, so it is safe to build before alouette.init() and is "
      "not counted by finalize(). Acceptable wherever a Model is expected "
      "(Solver, SpectralEvolutionProblem.setModel, OutputSeries).")
      .def(py::init<ResolvedSystem>(), py::arg("resolved"))
      .def("fieldSlot", &SpectralModel::fieldSlot, py::arg("name"),
           "Canonical slot index for a semantic field name; ValueError if unknown.")
      .def("fieldName", &SpectralModel::fieldName, py::arg("field"))
      .def("resolvedSystem", &SpectralModel::resolvedSystem,
           py::return_value_policy::reference_internal,
           "The immutable ResolvedSystem backing this adapter (keeps the model alive).")
      .def("planSummary", &SpectralModel::planSummary)
      .def("energyPolicy", &SpectralModel::energyPolicy)
      .def("hasEnergy", &SpectralModel::hasEnergy)
      .def("hasMultiGroupDensity", &SpectralModel::hasMultiGroupDensity)
      .def("densityGroupCount", &SpectralModel::densityGroupCount)
      .def("conservesMass", &SpectralModel::conservesMass, py::arg("field"))
      .def("stabilization", &SpectralModel::stabilization, py::arg("field"))
      .def("gradientCoeff", &SpectralModel::gradientCoeff, py::arg("field"))
      .def("hasFlux", &SpectralModel::hasFlux, py::arg("field"))
      .def("needsGradients", &SpectralModel::needsGradients)
      .def("physicsDefinition",
           [](const SpectralModel& self) { return self.physicsDefinition(); },
           "Canonical equation_system_v1 JSON physics definition, verbatim.");

  m.def("assembleSpectral",
        [](const EquationSystem& system) {
          return alouette::assembleSpectral(system);
        },
        py::arg("system"),
        "Resolve and assemble an owning SpectralModel from an EquationSystem "
        "builder. Raises ValueError propagated from resolve() on invalid input.");
  m.def("assembleSpectral",
        [](const ResolvedSystem& resolved) {
          return alouette::assembleSpectral(resolved);
        },
        py::arg("resolved"),
        "Assemble an owning SpectralModel from an immutable ResolvedSystem.");

  // ---- P8a JSON runtime converter (alouette/equations/Runtime.h) --------------------
  m.def("equationSystemFromJson",
        [](const std::string& text) {
          return alouette::equationSystemFromJson(text);
        },
        py::arg("json_text"),
        "Parse the inner 'equationSystem' JSON dump of the P8a runtime equation "
        "description into an EquationSystem builder. Strict: unknown keys and "
        "unsupported versions raise ValueError. Purely local; no init() required.");
  m.def("normalizeEquationJson",
        [](const std::string& text) {
          return alouette::normalizeEquationJson(text);
        },
        py::arg("json_text"),
        "Return the normalized, round-trippable form of an inner equationSystem "
        "JSON dump. Idempotent: normalize(normalize(x)) == normalize(x), and "
        "equationSystemFromJson(normalize(x)) resolves to the same physics.");
  m.def("equationPlanJson",
        [](const ResolvedSystem& resolved) {
          return alouette::equationPlanJson(resolved);
        },
        py::arg("resolved"),
        "Execution-plan report JSON for a resolved system: distinct from the "
        "user input and from the normalized definition.");

  // ---- recipe factories ----------------------------------------------------------------
  py::class_<GrandPotentialParams>(
      m, "GrandPotentialParams",
      "Parameters for the two-phase one-OP grandPotential() recipe.")
      .def(py::init<>())
      .def_readwrite("alpha", &GrandPotentialParams::alpha)
      .def_readwrite("beta", &GrandPotentialParams::beta)
      .def_readwrite("mu_eq", &GrandPotentialParams::mu_eq)
      .def_readwrite("mobility", &GrandPotentialParams::mobility)
      .def_readwrite("phi_mobility", &GrandPotentialParams::phi_mobility)
      .def_readwrite("barrier_W", &GrandPotentialParams::barrier_W)
      .def_readwrite("kappa", &GrandPotentialParams::kappa)
      .def_readwrite("stabilization", &GrandPotentialParams::stabilization)
      .def_readwrite("reference_diffusivity",
                     &GrandPotentialParams::reference_diffusivity)
      .def_readwrite("interpolation", &GrandPotentialParams::interpolation)
      .def_readwrite("alpha_mobility", &GrandPotentialParams::alpha_mobility);
  py::class_<MultiOpGrandPotentialParams>(
      m, "MultiOpGrandPotentialParams",
      "Parameters for the multi-OP constant-mobility grandPotential() recipe.")
      .def(py::init<>())
      .def_readwrite("phi_fields", &MultiOpGrandPotentialParams::phi_fields)
      .def_readwrite("comp_field", &MultiOpGrandPotentialParams::comp_field)
      .def_readwrite("phases", &MultiOpGrandPotentialParams::phases)
      .def_readwrite("mu_eq", &MultiOpGrandPotentialParams::mu_eq)
      .def_readwrite("mobility", &MultiOpGrandPotentialParams::mobility)
      .def_readwrite("phi_mobility", &MultiOpGrandPotentialParams::phi_mobility)
      .def_readwrite("barrier_W", &MultiOpGrandPotentialParams::barrier_W)
      .def_readwrite("kappa", &MultiOpGrandPotentialParams::kappa)
      .def_readwrite("stabilization",
                     &MultiOpGrandPotentialParams::stabilization)
      .def_readwrite("reference_diffusivity",
                     &MultiOpGrandPotentialParams::reference_diffusivity)
      .def_readwrite("interpolation",
                     &MultiOpGrandPotentialParams::interpolation);
  py::class_<ThermalPhaseFieldParams>(
      m, "ThermalPhaseFieldParams",
      "Parameters of the coupled thermal / phase-field model and recipe.")
      .def(py::init<>())
      .def_readwrite("alpha_alpha", &ThermalPhaseFieldParams::alpha_alpha)
      .def_readwrite("alpha_beta", &ThermalPhaseFieldParams::alpha_beta)
      .def_readwrite("latent", &ThermalPhaseFieldParams::latent)
      .def_readwrite("melting", &ThermalPhaseFieldParams::melting)
      .def_readwrite("cp", &ThermalPhaseFieldParams::cp)
      .def_readwrite("W", &ThermalPhaseFieldParams::W)
      .def_readwrite("kappa", &ThermalPhaseFieldParams::kappa)
      .def_readwrite("L_phi", &ThermalPhaseFieldParams::L_phi)
      .def_readwrite("stabilization", &ThermalPhaseFieldParams::stabilization);

  m.def("heat",
        static_cast<Equation (*)(std::string, ScalarRef, ScalarRef)>(
            &alouette::heat),
        py::arg("target"), py::arg("capacity"), py::arg("conductivity"),
        "Build C * dt(T) = div(lambda * grad(T)).");
  m.def("heat",
        static_cast<Equation (*)(std::string, ScalarRef)>(&alouette::heat),
        py::arg("target"), py::arg("conductivity"),
        "Build dt(T) = div(lambda * grad(T)) (unit capacity).");
  m.def("reactionDiffusion",
        static_cast<Equation (*)(std::string, ScalarRef, ScalarRef, std::string,
                                 std::vector<std::string>)>(
            &alouette::reactionDiffusion),
        py::arg("target"), py::arg("time_coefficient"), py::arg("diffusivity"),
        py::arg("reaction_expr"), py::arg("deps") = std::vector<std::string>{},
        "Build C * dt(u) = D * lap(u) + r(u, params).");
  m.def("reactionDiffusion",
        static_cast<Equation (*)(std::string, ScalarRef, std::string,
                                 std::vector<std::string>)>(
            &alouette::reactionDiffusion),
        py::arg("target"), py::arg("diffusivity"), py::arg("reaction_expr"),
        py::arg("deps") = std::vector<std::string>{},
        "Build dt(u) = D * lap(u) + r(u, params) (unit time coefficient).");
  m.def("allenCahn",
        static_cast<Equation (*)(std::string, ScalarRef, ScalarRef, ScalarRef,
                                 std::string)>(&alouette::allenCahn),
        py::arg("target"), py::arg("time_coefficient"), py::arg("mobility"),
        py::arg("kappa"), py::arg("bulk_law_id"),
        "Build the closed Allen-Cahn recipe "
        "C * dt(phi) = L*kappa*lap(phi) - L*df/dphi.");
  m.def("allenCahn",
        static_cast<Equation (*)(std::string, ScalarRef, ScalarRef, std::string)>(
            &alouette::allenCahn),
        py::arg("target"), py::arg("mobility"), py::arg("kappa"),
        py::arg("bulk_law_id"),
        "Build the closed Allen-Cahn recipe (unit time coefficient).");
  m.def("cahnHilliard",
        static_cast<Equation (*)(std::string, ScalarRef, ScalarRef, ScalarRef,
                                 std::string)>(&alouette::cahnHilliard),
        py::arg("target"), py::arg("time_coefficient"), py::arg("mobility"),
        py::arg("kappa"), py::arg("bulk_law_id"),
        "Build the constant-mobility Cahn-Hilliard recipe "
        "C * dt(c) = -M*kappa*lap^2(c) + M*lap(df/dc).");
  m.def("cahnHilliard",
        static_cast<Equation (*)(std::string, ScalarRef, ScalarRef, std::string)>(
            &alouette::cahnHilliard),
        py::arg("target"), py::arg("mobility"), py::arg("kappa"),
        py::arg("bulk_law_id"),
        "Build the constant-mobility Cahn-Hilliard recipe (unit time coefficient).");
  m.def("grandPotential",
        static_cast<EquationSystem (*)(const GrandPotentialParams&)>(
            &alouette::grandPotential),
        py::arg("params"),
        "Build the two-phase one-OP grand-potential EquationSystem.");
  m.def("grandPotential",
        static_cast<EquationSystem (*)(const MultiOpGrandPotentialParams&)>(
            &alouette::grandPotential),
        py::arg("params"),
        "Build the multi-OP constant-mobility grand-potential EquationSystem.");
  m.def("thermalPhaseField", &alouette::thermalPhaseField, py::arg("params"),
        py::arg("Q") = 0.0,
        "Build the coupled thermal / phase-field EquationSystem (phi, H) with "
        "an optional uniform volumetric source Q on H.");

  // ---- P9 2D mixed-boundary FV lowering (BoundaryFvLowering.h) ------------
  py::enum_<BoundaryFvDiffusivityKind>(
      m, "BoundaryFvDiffusivityKind",
      "Diffusivity evaluation mode lowered for the 2D mixed-boundary FV path.")
      .value("Constant", BoundaryFvDiffusivityKind::Constant)
      .value("LaggedTargetState", BoundaryFvDiffusivityKind::LaggedTargetState);

  py::class_<BoundaryFvExecutionCapabilities>(
      m, "BoundaryFvExecutionCapabilities",
      "Execution-backend capabilities and transfer-boundary report for 2D FV.")
      .def_readonly("host_supported",
                    &BoundaryFvExecutionCapabilities::host_supported)
      .def_readonly("device_supported",
                    &BoundaryFvExecutionCapabilities::device_supported)
      .def_readonly("transfer_boundary",
                    &BoundaryFvExecutionCapabilities::transfer_boundary)
      .def_readonly("device_refusal_reason",
                    &BoundaryFvExecutionCapabilities::device_refusal_reason)
      .def("canRunOn",
           [](const BoundaryFvExecutionCapabilities& self,
              const std::string& exec) {
             return self.canRunOn(parseExecution(
                 exec, "BoundaryFvExecutionCapabilities.canRunOn"));
           },
           py::arg("exec"),
           "True when the 2D FV plan can execute on 'host' or 'device'.")
      .def("refusalReason",
           [](const BoundaryFvExecutionCapabilities& self,
              const std::string& exec) {
             return self.refusalReason(parseExecution(
                 exec, "BoundaryFvExecutionCapabilities.refusalReason"));
           },
           py::arg("exec"),
           "Refusal reason for 'host'/'device'; empty when supported.");

  py::class_<BoundaryFvPlan>(
      m, "BoundaryFvPlan",
      "Self-contained un-normalized plan metadata for the 2D mixed-boundary "
      "FV subset (P9).")
      .def_readonly("system_name", &BoundaryFvPlan::system_name)
      .def_readonly("target_field", &BoundaryFvPlan::target_field)
      .def_readonly("mass_scale", &BoundaryFvPlan::mass_scale)
      .def_readonly("diffusivity_kind", &BoundaryFvPlan::diffusivity_kind)
      .def_readonly("constant_diffusivity",
                    &BoundaryFvPlan::constant_diffusivity)
      .def_readonly("has_reaction", &BoundaryFvPlan::has_reaction)
      .def_readonly("constant_reaction", &BoundaryFvPlan::constant_reaction)
      .def_readonly("execution", &BoundaryFvPlan::execution)
      .def_readonly("physics_definition", &BoundaryFvPlan::physics_definition)
      .def_readonly("fingerprint", &BoundaryFvPlan::fingerprint)
      .def("planSummary", &BoundaryFvPlan::planSummary,
           "Deterministic human-readable summary of this 2D FV plan.")
      .def("planJson", &BoundaryFvPlan::planJson,
           "Compact sorted-key JSON execution-plan report "
           "(boundary_fv_plan_v1).");

  py::class_<BoundaryFvCapabilityEntry>(
      m, "BoundaryFvCapabilityEntry",
      "One row of the published 2D mixed-boundary FV capability table.")
      .def_readonly("feature", &BoundaryFvCapabilityEntry::feature)
      .def_readonly("status", &BoundaryFvCapabilityEntry::status)
      .def_readonly("lowering", &BoundaryFvCapabilityEntry::lowering);

  m.def("lowerBoundaryFv",
        static_cast<BoundaryFvPlan (*)(const ResolvedSystem&)>(
            &alouette::lowerBoundaryFv),
        py::arg("resolved"),
        "Validate and lower an immutable ResolvedSystem to the 2D "
        "mixed-boundary FV subset without spectral normalization. Purely "
        "local; no init() required.");
  m.def("lowerBoundaryFv",
        static_cast<BoundaryFvPlan (*)(const EquationSystem&)>(
            &alouette::lowerBoundaryFv),
        py::arg("system"),
        "Resolve and lower an EquationSystem builder to the 2D mixed-boundary "
        "FV subset without spectral normalization. Purely local; no init() "
        "required.");
  m.def("boundaryFvCapabilityTable", &alouette::boundaryFvCapabilityTable,
        "Published capability table rows for the P9 2D mixed-boundary FV "
        "lowering.");
  m.def("boundaryFvCapabilityTableJson",
        &alouette::boundaryFvCapabilityTableJson,
        "Published capability table for the P9 2D mixed-boundary FV lowering "
        "as compact sorted-key JSON.");
}

}  // namespace python
}  // namespace alouette
