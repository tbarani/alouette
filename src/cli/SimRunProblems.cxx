// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file SimRunProblems.cxx
 * \brief Per-kind problem construction and checkpoint compatibility for `alouette run`.
 * \author Tommaso Barani
 */

#include "cli/SimRunProblems.h"

#include "cli/PeriodicRunner.h"
#include "alouette/assembly/BoundaryFvLowering.h"
#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Collective.h"
#include "alouette/equations/Runtime.h"
#include "alouette/models/Model.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/physics/PhysicsPlugin.h"
#include "alouette/problems/BoundaryAssembly.h"
#include "alouette/problems/BoundaryEvolutionProblem.h"
#include "alouette/problems/HomogenizationProblem.h"
#include "alouette/problems/SteadyConductionProblem.h"

#include <cctype>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <unordered_set>

namespace alouette::cli::detail {
namespace {

struct ParsedModelResult {
  std::shared_ptr<alouette::Model> model;
  std::string summary;
  bool deferred_jit = false;
  bool assembled_equation_system = false;
  std::string normalized_equation_json{};
  std::string equation_plan_json{};
};

ParsedModelResult buildSpectralModel(const nlohmann::json& problem_json,
                                     bool allow_jit, bool dry_run, void* comm,
                                     const std::string& where) {
  if (!problem_json.contains("model")) {
    throw std::invalid_argument(where + ".model is required");
  }
  const nlohmann::json& model_spec = problem_json.at("model");
  alouette::Parameters overrides;
  if (problem_json.contains("model_params")) {
    overrides = jsonToParameters(problem_json.at("model_params"),
                                 where + ".model_params");
  }

  std::string model_name;
  std::string plugin_path;
  const nlohmann::json* jit_spec_ptr = nullptr;

  if (model_spec.is_string()) {
    model_name = requireNonemptyString(model_spec, where + ".model");
    if (model_name == "plugin") {
      if (!problem_json.contains("path")) {
        throw std::invalid_argument(
            where + ".path is required when model is 'plugin'");
      }
      plugin_path =
          requireNonemptyString(problem_json.at("path"), where + ".path");
    } else if (model_name == "jit_spec") {
      if (!problem_json.contains("jit_spec")) {
        throw std::invalid_argument(
            where + ".jit_spec is required when model is 'jit_spec'");
      }
      jit_spec_ptr = &problem_json.at("jit_spec");
    }
  } else if (model_spec.is_object()) {
    if (model_spec.contains("equationSystem")) {
      requireKnownKeys(model_spec, {"equationSystem"}, where + ".model");
      if (problem_json.contains("model_params")) {
        throw std::invalid_argument(
            where + ": model_params is not allowed with model.equationSystem; "
                    "declare parameters inside the equationSystem document and "
                    "override them with --set");
      }
      if (problem_json.contains("path") || problem_json.contains("jit_spec")) {
        throw std::invalid_argument(
            where + ": problem-level path/jit_spec are not allowed with "
                    "model.equationSystem (exclusive model forms)");
      }
      const nlohmann::json& equation_json = model_spec.at("equationSystem");
      requireObject(equation_json, where + ".model.equationSystem");
      const std::string document = equation_json.dump();
      alouette::EquationSystem system =
          alouette::equationSystemFromJson(document);
      // Rank agreement is verified outside collectiveGuard by buildRunProblems.
      alouette::ResolvedSystem resolved = alouette::resolve(system);
      ParsedModelResult result;
      result.assembled_equation_system = true;
      result.normalized_equation_json =
          alouette::normalizeEquationJson(document);
      result.equation_plan_json = alouette::equationPlanJson(resolved);
      result.model =
          std::make_shared<alouette::SpectralModel>(std::move(resolved));
      result.summary = "equationSystem:" + result.model->name();
      return result;
    }
    if (model_spec.contains("jit_spec")) {
      requireKnownKeys(model_spec, {"jit_spec", "parameters"},
                       where + ".model");
      jit_spec_ptr = &model_spec.at("jit_spec");
      if (model_spec.contains("parameters")) {
        overrides.merge(jsonToParameters(model_spec.at("parameters"),
                                         where + ".model.parameters"));
      }
    } else if (model_spec.contains("plugin") || model_spec.contains("path")) {
      requireKnownKeys(model_spec, {"plugin", "path", "name", "parameters"},
                       where + ".model");
      const char* key = model_spec.contains("plugin") ? "plugin" : "path";
      plugin_path = requireNonemptyString(
          model_spec.at(key), where + ".model." + std::string(key));
      if (model_spec.contains("name")) {
        model_name = requireNonemptyString(model_spec.at("name"),
                                           where + ".model.name");
      }
      if (model_spec.contains("parameters")) {
        overrides.merge(jsonToParameters(model_spec.at("parameters"),
                                         where + ".model.parameters"));
      }
    } else if (model_spec.contains("name")) {
      requireKnownKeys(model_spec, {"name", "parameters"}, where + ".model");
      model_name = requireNonemptyString(model_spec.at("name"),
                                         where + ".model.name");
      if (model_spec.contains("parameters")) {
        overrides.merge(jsonToParameters(model_spec.at("parameters"),
                                         where + ".model.parameters"));
      }
    } else {
      throw std::invalid_argument(
          where + ".model object must specify 'equationSystem', 'name', "
                  "'plugin'/'path', or 'jit_spec'");
    }
  } else {
    throw std::invalid_argument(where + ".model must be a string or object");
  }

  if (jit_spec_ptr != nullptr) {
    requireObject(*jit_spec_ptr, where + ".model.jit_spec");
    if (!allow_jit) {
      throw std::invalid_argument(
          where + ": inline jit_spec requires explicit --jit flag");
    }
    if (dry_run) {
      return {nullptr, "jit_spec (deferred under --dry-run)", true};
    }
    auto model =
        alouette::compilePhysics(jit_spec_ptr->dump(), overrides, comm);
    const std::string label = model->name();
    return {std::move(model), "jit_spec:" + label, false};
  }

  if (!plugin_path.empty()) {
    auto model = alouette::loadPhysics(plugin_path, model_name, overrides);
    const std::string label = model->name();
    return {std::move(model), "plugin:" + label, false};
  }

  if (model_name == "thermal_phase_field") {
    alouette::ThermalPhaseFieldParams tp;
    if (problem_json.contains("model_params")) {
      tp = parseThermalPfParams(problem_json.at("model_params"),
                                where + ".model_params");
    }
    auto model = std::make_shared<alouette::ThermalPhaseField>(tp);
    return {std::move(model), "thermal_phase_field", false};
  }

  auto model = alouette::makePhysics(model_name, overrides);
  return {std::move(model), model_name, false};
}

void rejectParameterCollisions(const alouette::Parameters& run_params,
                               const alouette::ResolvedSystem& resolved,
                               const std::string& pwhere) {
  for (const auto& name : run_params.keys()) {
    if (resolved.parameters().count(name) != 0) {
      throw std::invalid_argument(
          pwhere + ": equationSystem parameter '" + name +
          "' collides with a top-level config parameter "
          "(duplicate source of truth)");
    }
  }
}

void buildSpectralEvolutionProblem(const nlohmann::json& pj,
                                   const std::string& pname,
                                   const std::string& pwhere,
                                   const SimRunConfig& cfg,
                                   const SimRunCliOptions& opts,
                                   const alouette::FieldState& state,
                                   void* comm, BuiltProblems& built) {
  requireKnownKeys(pj,
                   {"kind", "name", "model", "model_params", "path", "jit_spec",
                    "fields", "scheme", "integratorParams", "solver_params"},
                   pwhere);
  if (cfg.domain_kind != "periodic") {
    throw std::invalid_argument(
        pwhere + ": spectral_evolution requires domain.kind == 'periodic'");
  }
  const auto& exec_opts = opts.exec_opts;
  const auto parsed_model =
      buildSpectralModel(pj, opts.allow_jit, opts.dry_run, comm, pwhere);
  auto prob = std::make_unique<alouette::SpectralEvolutionProblem>(
      pname, *cfg.spectral_grid, exec_opts.execution, comm);

  std::string scheme = "StabilizedSemiImplicit";
  if (pj.contains("scheme")) {
    scheme = requireNonemptyString(pj.at("scheme"), pwhere + ".scheme");
  }
  alouette::Parameters int_params;
  if (pj.contains("integratorParams")) {
    int_params = jsonToParameters(pj.at("integratorParams"),
                                  pwhere + ".integratorParams");
  }
  const char* execution_name =
      exec_opts.execution == alouette::ExecutionKind::Device ? "device"
                                                             : "host";
  std::optional<std::string> transport;
  if (exec_opts.cuda_transport_set) {
    transport = exec_opts.cuda_transport == alouette::DeviceTransport::Aware
                    ? "aware"
                    : "staged";
  }
  for (const char* key : {"integratorParams", "solver_params"}) {
    if (!pj.contains(key)) {
      continue;
    }
    const auto& options = pj.at(key);
    if (parsed_model.assembled_equation_system) {
      requireKnownKeys(options,
                       {"fft", "transport", "substeps", "dealiasing",
                        "dealiasingPolicy", "maxStepRatio", "order",
                        "predictorOrder", "correctorOrder", "correctors",
                        "correctorSteps"},
                       pwhere + "." + key);
    }
    if (options.contains("fft") &&
        parseFftKind(
            requireNonemptyString(options.at("fft"), pwhere + ".fft")) !=
            cfg.periodic_fft) {
      throw std::invalid_argument(pwhere + ": conflicting FFT settings");
    }
    if (options.contains("transport")) {
      std::string value =
          requireNonemptyString(options.at("transport"), pwhere + ".transport");
      if (value == "Staged" || value == "Aware") {
        value[0] = static_cast<char>(std::tolower(value[0]));
      }
      if ((value != "staged" && value != "aware") ||
          (transport && *transport != value)) {
        throw std::invalid_argument(pwhere +
                                    ": invalid or conflicting transport");
      }
      transport = value;
    }
  }
  const auto transport_name = transport.value_or("staged");
  if (transport_name == "aware" &&
      exec_opts.execution != alouette::ExecutionKind::Device) {
    throw std::invalid_argument(
        pwhere +
        ": transport 'aware' requires device execution (host requested)");
  }
  if (exec_opts.cuda_transport_set && !int_params.contains("transport") &&
      !(pj.contains("solver_params") &&
        pj.at("solver_params").contains("transport"))) {
    int_params.set("transport", transport_name);
  }
  prob->setTimeIntegrator(scheme, int_params);
  if (pj.contains("solver_params")) {
    prob->setSolverParameters(
        jsonToParameters(pj.at("solver_params"), pwhere + ".solver_params"));
  }

  const alouette::SpectralModel* assembled_model = nullptr;
  if (parsed_model.assembled_equation_system) {
    assembled_model =
        dynamic_cast<const alouette::SpectralModel*>(parsed_model.model.get());
    if (assembled_model == nullptr) {
      throw std::invalid_argument(
          pwhere +
          ": internal error: equationSystem model is not a SpectralModel");
    }
    const auto& capabilities =
        assembled_model->resolvedSystem().executionCapabilities();
    if (!capabilities.canRunOn(exec_opts.execution)) {
      throw std::invalid_argument(
          pwhere + ": requested execution '" + execution_name +
          "' is refused for model.equationSystem: " +
          capabilities.refusalReason(exec_opts.execution));
    }
    rejectParameterCollisions(cfg.run_params, assembled_model->resolvedSystem(),
                              pwhere);
    if (scheme == "StabilizedSemiImplicit" || scheme == "ImexBdf2") {
      for (const char* key : {"integratorParams", "solver_params"}) {
        if (!pj.contains(key) || !pj.at(key).is_object()) {
          continue;
        }
        for (const char* abm_key : {"order", "predictorOrder", "correctorOrder",
                                    "correctors", "correctorSteps"}) {
          if (pj.at(key).contains(abm_key)) {
            throw std::invalid_argument(
                pwhere + ": scheme " + scheme + " does not support '" +
                std::string(abm_key) + "' in " + std::string(key) +
                " (AdamsBashforthMoulton setting)");
          }
        }
      }
    }
    built.assembled_resolved.push_back(assembled_model->resolvedSystem());
  }

  std::vector<std::string> pfields;
  if (pj.contains("fields")) {
    if (assembled_model != nullptr) {
      const nlohmann::json& map_json = pj.at("fields");
      if (!map_json.is_object()) {
        throw std::invalid_argument(
            pwhere +
            ".fields must be an object mapping model field names to config "
            "field names when model.equationSystem is used (positional arrays "
            "are refused for this form)");
      }
      std::unordered_set<std::string> model_names;
      for (int a = 0; a < assembled_model->nFields(); ++a) {
        model_names.insert(assembled_model->fieldName(a));
      }
      for (auto it = map_json.begin(); it != map_json.end(); ++it) {
        if (model_names.count(it.key()) == 0) {
          throw std::invalid_argument(pwhere +
                                      ".fields: unknown model field '" +
                                      it.key() + "'");
        }
      }
      std::unordered_set<std::string> bound_names;
      for (int a = 0; a < assembled_model->nFields(); ++a) {
        const std::string model_name = assembled_model->fieldName(a);
        if (!map_json.contains(model_name)) {
          throw std::invalid_argument(
              pwhere + ".fields: missing mapping for model field '" +
              model_name + "'");
        }
        const std::string bound = requireNonemptyString(
            map_json.at(model_name), pwhere + ".fields." + model_name);
        if (!bound_names.insert(bound).second) {
          throw std::invalid_argument(pwhere +
                                      ".fields: duplicate config field '" +
                                      bound + "'");
        }
        pfields.push_back(bound);
      }
    } else {
      pfields = requireStringArray(pj.at("fields"), pwhere + ".fields", false);
    }
  }

  nlohmann::json field_mapping = nlohmann::json::array();
  if (parsed_model.deferred_jit) {
    built.has_deferred_jit = true;
    for (const auto& fn : pfields) {
      if (!state.hasField(fn)) {
        throw std::invalid_argument(pwhere + ".fields: unknown field '" + fn +
                                    "'");
      }
    }
  } else {
    prob->setModel(parsed_model.model, pfields);
    for (const auto& fn : prob->reads()) {
      if (!state.hasField(fn)) {
        throw std::invalid_argument(pwhere + ": model field '" + fn +
                                    "' is not declared in config.fields");
      }
    }
    if (assembled_model != nullptr) {
      const std::vector<std::string> bound = prob->reads();
      for (int a = 0; a < assembled_model->nFields(); ++a) {
        const auto caps = assembled_model->fieldCapabilities(a);
        field_mapping.push_back(
            {{"slot", a},
             {"model", assembled_model->fieldName(a)},
             {"field", bound[static_cast<std::size_t>(a)]},
             {"role", caps.frozen ? "input" : "evolved"},
             {"layout", a < assembled_model->nNonconserved() ? "nonconserved"
                                                             : "conserved"},
             {"needsGradient", caps.needs_gradient},
             {"needsLaplacian", caps.needs_laplacian},
             {"hasFlux", caps.has_flux}});
      }
    }
  }

  built.problem_summaries.push_back(pname + " (spectral_evolution, model=" +
                                    parsed_model.summary +
                                    ", scheme=" + scheme + ")");
  const char* fft_name =
      cfg.periodic_fft == alouette::FftKind::R2C ? "r2c" : "c2c";
  nlohmann::json problem_entry = {{"name", pname},
                                  {"kind", "spectral_evolution"},
                                  {"model", parsed_model.summary},
                                  {"scheme", scheme},
                                  {"fft", fft_name},
                                  {"execution", execution_name},
                                  {"transport", transport_name}};
  if (assembled_model != nullptr) {
    const auto& resolved = assembled_model->resolvedSystem();
    problem_entry["physicsDefinition"] =
        nlohmann::json::parse(resolved.physicsDefinition());
    problem_entry["fingerprint"] = resolved.fingerprint();
    problem_entry["equationSystem"] = {
        {"normalized",
         nlohmann::json::parse(parsed_model.normalized_equation_json)},
        {"plan", nlohmann::json::parse(parsed_model.equation_plan_json)},
        {"parameters", resolved.parameters()},
        {"densityGroups", assembled_model->densityGroupCount()},
        {"mapping", field_mapping}};
  }
  built.problem_manifest.push_back(std::move(problem_entry));
  built.spectral_problems.emplace_back(prob.get(), scheme);
  built.owned_problems.push_back(std::move(prob));
}

void buildBoundaryEvolutionEquationProblem(const nlohmann::json& pj,
                                           const std::string& pname,
                                           const std::string& pwhere,
                                           const SimRunConfig& cfg,
                                           const SimRunCliOptions& opts,
                                           const alouette::FieldState& state,
                                           BuiltProblems& built) {
  requireKnownKeys(pj,
                   {"kind", "name", "model", "fields", "bcs", "solver_params"},
                   pwhere);
  if (cfg.domain_kind != "boundary_2d") {
    throw std::invalid_argument(
        pwhere + ": boundary_evolution requires domain.kind == 'boundary_2d'");
  }
  const nlohmann::json& model_spec = pj.at("model");
  requireKnownKeys(model_spec, {"equationSystem"}, pwhere + ".model");
  if (!model_spec.contains("equationSystem")) {
    throw std::invalid_argument(
        pwhere +
        ".model must contain 'equationSystem' for boundary_evolution");
  }
  const nlohmann::json& equation_json = model_spec.at("equationSystem");
  requireObject(equation_json, pwhere + ".model.equationSystem");
  const std::string document = equation_json.dump();
  alouette::EquationSystem system = alouette::equationSystemFromJson(document);
  const std::string normalized_equation_json =
      alouette::normalizeEquationJson(document);
  alouette::ResolvedSystem resolved = alouette::resolve(system);
  const std::string equation_plan_json = alouette::equationPlanJson(resolved);
  const alouette::BoundaryFvPlan plan = alouette::lowerBoundaryFv(resolved);

  rejectParameterCollisions(cfg.run_params, resolved, pwhere);
  const auto& exec_opts = opts.exec_opts;
  if (!plan.execution.canRunOn(exec_opts.execution)) {
    throw std::invalid_argument(
        pwhere + ": requested execution 'device' is refused for "
                 "model.equationSystem on boundary_evolution: " +
        plan.execution.refusalReason(exec_opts.execution));
  }
  if (exec_opts.cuda_transport_set &&
      exec_opts.cuda_transport == alouette::DeviceTransport::Aware &&
      exec_opts.execution != alouette::ExecutionKind::Device) {
    throw std::invalid_argument(
        pwhere + ": transport 'aware' requires device execution");
  }
  if (!pj.contains("bcs")) {
    throw std::invalid_argument(
        pwhere +
        ".bcs is required for boundary_evolution with model.equationSystem");
  }
  std::vector<alouette::BoundaryCondition> bcs;
  parseBoundaryConditions(pj.at("bcs"), cfg.run_params, pwhere + ".bcs", bcs);

  std::string bound_field = plan.target_field;
  if (pj.contains("fields")) {
    const nlohmann::json& map_json = pj.at("fields");
    if (!map_json.is_object()) {
      throw std::invalid_argument(
          pwhere +
          ".fields must be an object mapping model field names to config "
          "field names when model.equationSystem is used (positional arrays "
          "are refused for this form)");
    }
    for (auto it = map_json.begin(); it != map_json.end(); ++it) {
      if (it.key() != plan.target_field) {
        throw std::invalid_argument(pwhere + ".fields: unknown model field '" +
                                    it.key() + "'");
      }
    }
    if (!map_json.contains(plan.target_field)) {
      throw std::invalid_argument(
          pwhere + ".fields: missing mapping for model field '" +
          plan.target_field + "'");
    }
    bound_field = requireNonemptyString(map_json.at(plan.target_field),
                                        pwhere + ".fields." + plan.target_field);
  }
  if (!state.hasField(bound_field)) {
    throw std::invalid_argument(pwhere + ": model field '" + bound_field +
                                "' is not declared in config.fields");
  }

  alouette::BoundaryFvAssemblyOptions fv_opts;
  fv_opts.problem_name = pname;
  fv_opts.target_field_override = bound_field;
  fv_opts.execution = exec_opts.execution;
  if (pj.contains("solver_params")) {
    fv_opts.solver_params =
        jsonToParameters(pj.at("solver_params"), pwhere + ".solver_params");
  }
  auto prob =
      alouette::assembleBoundaryFv(resolved, *cfg.boundary_grid, bcs, fv_opts);

  built.assembled_resolved.push_back(resolved);
  built.assembled_boundary_problems.push_back(prob.get());

  const std::string model_summary = "equationSystem:" + resolved.name();
  built.problem_summaries.push_back(
      pname + " (boundary_evolution, model=" + model_summary +
      ", field=" + bound_field + ")");
  const char* layout_name =
      resolved.field(0).layout == alouette::FieldLayout::Conserved
          ? "conserved"
          : "nonconserved";
  nlohmann::json field_mapping = nlohmann::json::array();
  field_mapping.push_back({{"slot", 0},
                           {"model", plan.target_field},
                           {"field", bound_field},
                           {"role", "evolved"},
                           {"layout", layout_name}});
  const char* execution_name =
      exec_opts.execution == alouette::ExecutionKind::Device ? "device"
                                                             : "host";
  nlohmann::json problem_entry = {
      {"name", pname},
      {"kind", "boundary_evolution"},
      {"model", model_summary},
      {"field", bound_field},
      {"execution", execution_name},
      {"transferBoundary", plan.execution.transfer_boundary},
      {"physicsDefinition",
       nlohmann::json::parse(resolved.physicsDefinition())},
      {"fingerprint", resolved.fingerprint()},
      {"equationSystem",
       {{"normalized", nlohmann::json::parse(normalized_equation_json)},
        {"plan", nlohmann::json::parse(equation_plan_json)},
        {"boundaryFvPlan", nlohmann::json::parse(plan.planJson())},
        {"parameters", resolved.parameters()},
        {"mapping", field_mapping}}}};
  built.problem_manifest.push_back(std::move(problem_entry));
  built.owned_problems.push_back(std::move(prob));
}

void buildBoundaryEvolutionDirectProblem(const nlohmann::json& pj,
                                         const std::string& pname,
                                         const std::string& pwhere,
                                         const SimRunConfig& cfg,
                                         const SimRunCliOptions& opts,
                                         const alouette::FieldState& state,
                                         BuiltProblems& built) {
  requireKnownKeys(pj,
                   {"kind", "name", "field", "diffusivity", "mass_scale",
                    "reaction", "bcs", "solver_params"},
                   pwhere);
  if (cfg.domain_kind != "boundary_2d") {
    throw std::invalid_argument(
        pwhere + ": boundary_evolution requires domain.kind == 'boundary_2d'");
  }
  const std::string field_name =
      requireNonemptyString(pj.at("field"), pwhere + ".field");
  if (!state.hasField(field_name)) {
    throw std::invalid_argument(pwhere + ".field: unknown field '" +
                                field_name + "'");
  }
  auto prob = std::make_unique<alouette::BoundaryEvolutionProblem>(
      pname, *cfg.boundary_grid, field_name, opts.exec_opts.execution);
  if (!pj.contains("diffusivity")) {
    throw std::invalid_argument(pwhere + ".diffusivity is required");
  }
  const auto& diff_json = pj.at("diffusivity");
  if (diff_json.is_number()) {
    prob->setDiffusivity(
        requireNonnegativeJsonNumber(diff_json, pwhere + ".diffusivity"));
  } else {
    prob->setDiffusivity(parseScalarCoefficient(diff_json, cfg.run_params,
                                                pwhere + ".diffusivity"));
  }
  if (pj.contains("mass_scale")) {
    prob->setMassScale(
        requirePositiveJsonNumber(pj.at("mass_scale"), pwhere + ".mass_scale"));
  }
  if (pj.contains("reaction")) {
    prob->setReaction(parseScalarCoefficient(pj.at("reaction"), cfg.run_params,
                                             pwhere + ".reaction"));
  }
  if (pj.contains("bcs")) {
    std::vector<alouette::BoundaryCondition> bcs;
    parseBoundaryConditions(pj.at("bcs"), cfg.run_params, pwhere + ".bcs", bcs);
    for (const auto& bc : bcs) {
      prob->addBoundaryCondition(bc);
    }
  }
  if (pj.contains("solver_params")) {
    prob->setSolverParameters(
        jsonToParameters(pj.at("solver_params"), pwhere + ".solver_params"));
  }
  built.problem_summaries.push_back(pname + " (boundary_evolution, field=" +
                                    field_name + ")");
  built.problem_manifest.push_back(
      {{"name", pname}, {"kind", "boundary_evolution"}, {"field", field_name}});
  built.owned_problems.push_back(std::move(prob));
}

void buildSteadyConductionProblem(const nlohmann::json& pj,
                                   const std::string& pname,
                                   const std::string& pwhere,
                                   const SimRunConfig& cfg,
                                   const SimRunCliOptions& opts,
                                   const alouette::FieldState& state,
                                   BuiltProblems& built) {
  requireKnownKeys(
      pj,
      {"kind", "name", "field", "conductivity", "source", "bcs", "solver_params"},
      pwhere);
  if (cfg.domain_kind != "boundary_2d") {
    throw std::invalid_argument(
        pwhere + ": steady_conduction requires domain.kind == 'boundary_2d'");
  }
  const std::string field_name =
      pj.contains("field")
          ? requireNonemptyString(pj.at("field"), pwhere + ".field")
          : "T";
  if (!state.hasField(field_name)) {
    throw std::invalid_argument(pwhere + ".field: unknown field '" +
                                field_name + "'");
  }
  auto prob = std::make_unique<alouette::SteadyConductionProblem>(
      pname, *cfg.boundary_grid, field_name, opts.exec_opts.execution);
  if (!pj.contains("conductivity")) {
    throw std::invalid_argument(pwhere + ".conductivity is required");
  }
  const auto& k_json = pj.at("conductivity");
  if (k_json.is_object() && k_json.contains("field")) {
    requireKnownKeys(k_json, {"field", "expr", "formula"},
                     pwhere + ".conductivity");
    const std::string k_field = requireNonemptyString(
        k_json.at("field"), pwhere + ".conductivity.field");
    if (!state.hasField(k_field)) {
      throw std::invalid_argument(pwhere +
                                  ".conductivity.field: unknown field '" +
                                  k_field + "'");
    }
    if (k_json.contains("expr") || k_json.contains("formula")) {
      const char* ekey = k_json.contains("expr") ? "expr" : "formula";
      const std::string formula = requireNonemptyString(
          k_json.at(ekey), pwhere + ".conductivity." + std::string(ekey));
      prob->setConductivityField(
          k_field, makeFieldExprMap(k_field, formula, cfg.run_params,
                                    pwhere + ".conductivity"));
    } else {
      prob->setConductivityField(k_field);
    }
  } else {
    prob->setConductivity(parseScalarCoefficient(k_json, cfg.run_params,
                                                 pwhere + ".conductivity"));
  }
  if (pj.contains("source")) {
    const auto& s_json = pj.at("source");
    if (s_json.is_object() && s_json.contains("field")) {
      requireKnownKeys(s_json, {"field"}, pwhere + ".source");
      const std::string s_field =
          requireNonemptyString(s_json.at("field"), pwhere + ".source.field");
      if (!state.hasField(s_field)) {
        throw std::invalid_argument(pwhere + ".source.field: unknown field '" +
                                    s_field + "'");
      }
      prob->setSourceField(s_field);
    } else {
      prob->setSource(
          parseScalarCoefficient(s_json, cfg.run_params, pwhere + ".source"));
    }
  }
  if (pj.contains("bcs")) {
    std::vector<alouette::BoundaryCondition> bcs;
    parseBoundaryConditions(pj.at("bcs"), cfg.run_params, pwhere + ".bcs", bcs);
    for (const auto& bc : bcs) {
      prob->addBoundaryCondition(bc);
    }
  }
  if (pj.contains("solver_params")) {
    prob->setSolverParameters(
        jsonToParameters(pj.at("solver_params"), pwhere + ".solver_params"));
  }
  built.problem_summaries.push_back(pname + " (steady_conduction, field=" +
                                    field_name + ")");
  built.problem_manifest.push_back(
      {{"name", pname}, {"kind", "steady_conduction"}, {"field", field_name}});
  built.owned_problems.push_back(std::move(prob));
}

void buildHomogenizationProblem(const nlohmann::json& pj,
                                const std::string& pname,
                                const std::string& pwhere,
                                const SimRunConfig& cfg,
                                const SimRunCliOptions& opts,
                                const alouette::FieldState& state, void* comm,
                                BuiltProblems& built) {
  requireKnownKeys(pj,
                   {"kind", "name", "homogenizationKind", "phaseField", "phi0",
                    "phi1", "scalarMap", "elastic", "cadence", "solver_params"},
                   pwhere);
  if (cfg.domain_kind != "periodic") {
    throw std::invalid_argument(
        pwhere + ": homogenization requires domain.kind == 'periodic'");
  }
  const std::string hkind_str = requireNonemptyString(
      pj.at("homogenizationKind"), pwhere + ".homogenizationKind");
  alouette::HomogenizationKind hkind = alouette::HomogenizationKind::Thermal;
  if (hkind_str == "thermal") {
    hkind = alouette::HomogenizationKind::Thermal;
  } else if (hkind_str == "elastic") {
    hkind = alouette::HomogenizationKind::Elastic;
  } else {
    throw std::invalid_argument(pwhere + ".homogenizationKind: unknown kind '" +
                                hkind_str +
                                "' (expected 'thermal' or 'elastic')");
  }
  const std::string phi_field =
      requireNonemptyString(pj.at("phaseField"), pwhere + ".phaseField");
  if (!state.hasField(phi_field)) {
    throw std::invalid_argument(pwhere + ".phaseField: unknown field '" +
                                phi_field + "'");
  }
  const double phi0 = pj.contains("phi0")
                          ? requireFiniteJsonNumber(pj.at("phi0"),
                                                    pwhere + ".phi0")
                          : 0.0;
  const double phi1 = pj.contains("phi1")
                          ? requireFiniteJsonNumber(pj.at("phi1"),
                                                    pwhere + ".phi1")
                          : 1.0;
  auto prob = std::make_unique<alouette::HomogenizationProblem>(
      pname, *cfg.spectral_grid, hkind, opts.exec_opts.execution, comm);
  prob->setPhaseField(phi_field, phi0, phi1);

  if (hkind == alouette::HomogenizationKind::Thermal) {
    if (!pj.contains("scalarMap")) {
      throw std::invalid_argument(
          pwhere + ".scalarMap is required for thermal homogenization");
    }
    const auto& sm = pj.at("scalarMap");
    requireKnownKeys(sm, {"kind", "rule", "prop0", "prop1"},
                     pwhere + ".scalarMap");
    const char* rkey = sm.contains("kind") ? "kind" : "rule";
    if (!sm.contains(rkey)) {
      throw std::invalid_argument(pwhere +
                                  ".scalarMap.kind (or .rule) is required");
    }
    const auto rule = parseScalarMapKind(
        requireNonemptyString(sm.at(rkey),
                              pwhere + ".scalarMap." + std::string(rkey)),
        pwhere + ".scalarMap");
    const double prop0 = requirePositiveJsonNumber(
        sm.at("prop0"), pwhere + ".scalarMap.prop0");
    const double prop1 = requirePositiveJsonNumber(
        sm.at("prop1"), pwhere + ".scalarMap.prop1");
    prob->setScalarMap(rule, prop0, prop1);
  } else {
    if (!pj.contains("elastic")) {
      throw std::invalid_argument(
          pwhere + ".elastic is required for elastic homogenization");
    }
    const auto& el = pj.at("elastic");
    requireKnownKeys(el, {"E0", "nu0", "E1", "nu1"}, pwhere + ".elastic");
    const double E0 =
        requirePositiveJsonNumber(el.at("E0"), pwhere + ".elastic.E0");
    const double nu0 =
        requireFiniteJsonNumber(el.at("nu0"), pwhere + ".elastic.nu0");
    const double E1 =
        requirePositiveJsonNumber(el.at("E1"), pwhere + ".elastic.E1");
    const double nu1 =
        requireFiniteJsonNumber(el.at("nu1"), pwhere + ".elastic.nu1");
    prob->setElasticIsotropicPhases(E0, nu0, E1, nu1);
  }
  if (pj.contains("cadence")) {
    prob->setCadence(
        requirePositiveJsonInt(pj.at("cadence"), pwhere + ".cadence"));
  }
  if (pj.contains("solver_params")) {
    prob->setSolverParameters(
        jsonToParameters(pj.at("solver_params"), pwhere + ".solver_params"));
  }
  built.problem_summaries.push_back(pname + " (homogenization, " + hkind_str +
                                    ", phaseField=" + phi_field + ")");
  built.problem_manifest.push_back({{"name", pname},
                                    {"kind", "homogenization"},
                                    {"homogenizationKind", hkind_str},
                                    {"phaseField", phi_field}});
  built.owned_problems.push_back(std::move(prob));
}

}  // namespace

BuiltProblems buildRunProblems(const nlohmann::json& spec,
                               const SimRunConfig& cfg,
                               const SimRunCliOptions& opts,
                               const alouette::FieldState& state, void* comm) {
  BuiltProblems built;
  try {
    alouette::core::collectiveGuard(comm, "run problems", [&] {
      const auto& problems_json = spec.at("problems");
      std::unordered_set<std::string> used_names;

      for (std::size_t idx = 0; idx < problems_json.size(); ++idx) {
        const auto& pj = problems_json[idx];
        const std::string pwhere = "problems[" + std::to_string(idx) + "]";
        requireObject(pj, pwhere);
        const std::string pkind =
            requireNonemptyString(pj.at("kind"), pwhere + ".kind");
        const std::string pname =
            pj.contains("name")
                ? requireNonemptyString(pj.at("name"), pwhere + ".name")
                : (pkind + "_" + std::to_string(idx));
        if (!used_names.insert(pname).second) {
          throw std::invalid_argument(pwhere + ": duplicate problem name '" +
                                      pname + "'");
        }

        if (pkind == "spectral_evolution") {
          buildSpectralEvolutionProblem(pj, pname, pwhere, cfg, opts, state,
                                        comm, built);
        } else if (pkind == "boundary_evolution") {
          if (pj.contains("model")) {
            buildBoundaryEvolutionEquationProblem(pj, pname, pwhere, cfg, opts,
                                                  state, built);
          } else {
            buildBoundaryEvolutionDirectProblem(pj, pname, pwhere, cfg, opts,
                                                state, built);
          }
        } else if (pkind == "steady_conduction") {
          buildSteadyConductionProblem(pj, pname, pwhere, cfg, opts, state,
                                       built);
        } else if (pkind == "homogenization") {
          buildHomogenizationProblem(pj, pname, pwhere, cfg, opts, state, comm,
                                     built);
        } else {
          throw std::invalid_argument(
              pwhere + ".kind: unknown problem kind '" + pkind +
              "' (expected spectral_evolution, boundary_evolution, "
              "steady_conduction, or homogenization)");
        }
      }
    });
  } catch (const std::runtime_error& e) {
    throw std::invalid_argument(e.what());
  }

  // Collective check must execute outside collectiveGuard.
  for (const auto& resolved : built.assembled_resolved) {
    alouette::verifyCollectiveAgreement(resolved, comm);
  }
  return built;
}

alouette::SpectralEvolutionProblem* validateEquationCheckpointCompatibility(
    const BuiltProblems& built, const SimRunCliOptions& opts,
    const OutputPlan& output_plan, void* comm) {
  alouette::SpectralEvolutionProblem* assembled_state_problem = nullptr;
  try {
    alouette::core::collectiveGuard(comm, "run checkpoint compatibility", [&] {
      std::vector<alouette::SpectralEvolutionProblem*> assembled;
      for (const auto& entry : built.spectral_problems) {
        if (entry.first->usesEquationSystem()) {
          assembled.push_back(entry.first);
        }
      }
      if (assembled.empty() ||
          (!opts.cli_restart.has_value() && !output_plan.has_checkpoint)) {
        return;
      }
      if (built.spectral_problems.size() != 1) {
        throw std::invalid_argument(
            "checkpoint/--restart with an assembled equation-system "
            "model requires exactly one spectral_evolution problem; " +
            std::to_string(built.spectral_problems.size()) +
            " spectral problems share this FieldState");
      }
      const auto& spectral = built.spectral_problems.front();
      if (spectral.second != "StabilizedSemiImplicit" &&
          spectral.second != "AdamsBashforthMoulton" &&
          spectral.second != "ImexBdf2") {
        throw std::invalid_argument(
            "checkpoint/--restart with an assembled equation-system "
            "model requires scheme StabilizedSemiImplicit, "
            "AdamsBashforthMoulton, or ImexBdf2; scheme '" +
            spectral.second + "' has no supported state continuation");
      }
      for (const auto& prob : built.owned_problems) {
        if (prob.get() != spectral.first && !prob->writes().empty()) {
          throw std::invalid_argument(
              "checkpoint/--restart with an assembled equation-system "
              "model refuses additional field writers: problem '" +
              prob->name() + "' writes to the shared FieldState");
        }
      }
      assembled_state_problem = spectral.first;
    });
  } catch (const std::runtime_error& e) {
    throw std::invalid_argument(e.what());
  }
  return assembled_state_problem;
}

}  // namespace alouette::cli::detail
