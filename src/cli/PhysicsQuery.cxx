// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file PhysicsQuery.cxx
 * \brief CLI physics discovery commands (`--list-physics` and `--describe`).
 * \author Tommaso Barani
 */

#include "cli/sim_run.h"

#include "cli/CliCommon.h"
#include "alouette/assembly/BoundaryFvLowering.h"
#include "alouette/models/FissionGas.h"
#include "alouette/models/Model.h"
#include "alouette/models/PhysicsIdentity.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/physics/PhysicsPlugin.h"

#include "free_energy_registry.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace alouette::cli {
namespace {

constexpr int kJsonIndent = 2;

void printListPhysicsUsage(FILE* stream) {
  std::fprintf(stream,
               "usage: alouette --list-physics\n"
               "  lists built-in, generated, and registered physics models.\n");
}

void printListPhysicsUsageStderr() { printListPhysicsUsage(stderr); }

void printDescribePhysicsUsage(FILE* stream) {
  std::fprintf(stream,
               "usage: alouette --describe <physics-name>\n"
               "  prints canonical JSON metadata for the named physics model.\n");
}

void printDescribePhysicsUsageStderr() {
  printDescribePhysicsUsage(stderr);
}

nlohmann::json describeModelObject(const alouette::Model& model,
                                   const std::string& kind) {
  nlohmann::json fields = nlohmann::json::array();
  nlohmann::json nonconserved = nlohmann::json::array();
  nlohmann::json conserved = nlohmann::json::array();
  for (int i = 0; i < model.nFields(); ++i) {
    const std::string fname = model.fieldName(i);
    const auto caps = model.fieldCapabilities(i);
    fields.push_back({{"index", i},
                      {"name", fname},
                      {"conserved", model.conservesMass(i)},
                      {"gradientCoeff", model.gradientCoeff(i)},
                      {"stabilization", model.stabilization(i)},
                      {"hasFlux", caps.has_flux},
                      {"needs_gradient", caps.needs_gradient},
                      {"needs_laplacian", caps.needs_laplacian}});
    if (i < model.nNonconserved()) {
      nonconserved.push_back(fname);
    } else {
      conserved.push_back(fname);
    }
  }
  nlohmann::json out = {{"name", model.name()},
                        {"kind", kind},
                        {"nFields", model.nFields()},
                        {"nNonconserved", model.nNonconserved()},
                        {"nConserved", model.nConserved()},
                        {"nonconserved", nonconserved},
                        {"conserved", conserved},
                        {"needsGradients", model.needsGradients()},
                        {"fields", fields}};
  const std::string def = model.physicsDefinition();
  if (!def.empty()) {
    out["physicsDefinition"] = nlohmann::json::parse(def);
    out["fingerprint"] = alouette::physicsFingerprint(def);
  }
  return out;
}

std::vector<std::string> sortedRegistryPhysicsNames() {
  std::set<std::string> unique;
  for (const auto& name : alouette::registeredPhysicsNames()) {
    unique.insert(name);
  }
  for (const auto& name : alouette::generated::modelNames()) {
    unique.insert(name);
  }
  return {unique.begin(), unique.end()};
}

}  // namespace

void listPhysicsHelp() { printListPhysicsUsage(stdout); }

void describePhysicsHelp() { printDescribePhysicsUsage(stdout); }

int listPhysicsMain(int argc, char** argv) {
  return runCliDriver("list-physics", printListPhysicsUsageStderr, [&] {
    for (int i = 2; i < argc; ++i) {
      throw std::invalid_argument("unknown argument '" + std::string(argv[i]) +
                                  "'");
    }
    if (cliMpiRank() != 0) {
      return;
    }
    const auto registry = sortedRegistryPhysicsNames();
    std::printf("Built-in / generated / registered physics:\n");
    for (const auto& name : registry) {
      std::printf("  %s\n", name.c_str());
    }
    std::printf("Built-in specialized models:\n");
    std::printf("  thermal_phase_field\n");
    std::printf("  fission_gas\n");
    std::printf("Composable assembly:\n");
    std::printf("  composed\n");
  });
}

int describePhysicsMain(int argc, char** argv) {
  return runCliDriver("describe", printDescribePhysicsUsageStderr, [&] {
    if (argc < 3 || std::string_view(argv[2]).empty()) {
      throw std::invalid_argument("missing required <physics-name>");
    }
    if (argc > 3) {
      throw std::invalid_argument("unexpected argument '" +
                                  std::string(argv[3]) + "'");
    }
    const std::string target = argv[2];
    nlohmann::json desc;

    if (target == "thermal_phase_field") {
      const alouette::ThermalPhaseFieldParams defaults;
      const alouette::ThermalPhaseField model(defaults);
      desc = describeModelObject(model, "builtin");
      desc["name"] = "thermal_phase_field";
      desc["derived"] = {"T", "alpha"};
      desc["default_parameters"] = {
          {"alphaAlpha", defaults.alpha_alpha},
          {"alphaBeta", defaults.alpha_beta},
          {"latent", defaults.latent},
          {"melting", defaults.melting},
          {"cp", defaults.cp},
          {"W", defaults.W},
          {"kappa", defaults.kappa},
          {"L_phi", defaults.L_phi},
          {"stabilization", defaults.stabilization}};
    } else if (target == "fission_gas") {
      const auto defaults = alouette::FissionGas::kimParameters(2);
      const alouette::FissionGas model(defaults);
      desc = describeModelObject(model, "builtin");
      desc["name"] = "fission_gas";
      desc["default_parameters"] = {
          {"grains", 2},
          {"barrierCoeff", defaults.barrier_coeff},
          {"kappa", defaults.kappa},
          {"mobility", defaults.mobility},
          {"stabilization", defaults.stabilization},
          {"atomicVolume", defaults.atomic_volume},
          {"diffusivity_gas", defaults.diffusivity_gas},
          {"diffusivity_vacancy", defaults.diffusivity_vacancy}};
    } else if (target == "composed") {
      desc = {
          {"name", "composed"},
          {"kind", "composable"},
          {"description",
           "Runtime equation description (model.equationSystem) resolved "
           "into an assembled SpectralModel"},
          {"construction",
           "problems[i].model.equationSystem: versioned runtime equation "
           "document, exclusive with the string, name, plugin/path and "
           "jit_spec model forms"},
          {"syntax",
           nlohmann::json::parse(R"json({
  "version": 1,
  "name": "heat",
  "fields": [{"name": "u", "role": "evolved", "layout": "conserved"}],
  "equations": [{"target": "u", "rhs": [{"kind": "self_diffusion", "coefficient": 0.4}]}]
})json")},
          {"fieldBinding",
           "model field names bind by name to config.fields; renames "
           "require an explicit problems[i].fields object mapping model "
           "names to config field names (positional arrays are refused "
           "for this model form)"},
          {"supportedRhsKinds",
           {"self_diffusion", "biharmonic", "reaction", "transport",
            "scaled_laplacian", "bulk_derivative",
            "scaled_laplacian_bulk_derivative", "cahn_hilliard",
            "allen_cahn"}},
          {"supportedBulkLawKinds",
           {"double_well_zero_one", "symmetric_double_well",
            "multi_phase_barrier"}},
          {"unsupportedCombinations",
           {"model.equationSystem combined with problem-level "
            "model_params (parameters live inside the document; override "
            "with --set)",
            "gated v1 kinds 'heat', 'reaction_diffusion', "
            "'thermal_phase_field', 'grand_potential*', and bulk law "
            "'grand_potential_parabolic' (assemble via C++/Python recipes)",
            "positional problems[i].fields arrays for model.equationSystem "
            "(use an explicit model-name -> config-field-name object)",
            "model.equationSystem in steady_conduction or homogenization "
            "problems (boundary_evolution supports only the 2D "
            "mixed-boundary FV subset; periodic-on-FV and 3D-on-FV remain "
            "refused; device-on-FV is refused except for constant-diffusivity "
            "lowering with ALOUETTE_WITH_GPU=ON)",
            "outputs.checkpoint or --restart with an assembled "
            "equation-system model when the spectral_evolution problem "
            "count is not exactly one, another problem writes to the "
            "shared FieldState, or the scheme is not "
            "StabilizedSemiImplicit, AdamsBashforthMoulton, or ImexBdf2",
            "device execution when the resolved system's execution "
            "capabilities refuse it"}},
          {"boundaryFv",
           [&] {
             const alouette::BoundaryFvExecutionCapabilities fv_exec{};
             return nlohmann::json{
                 {"supportedSubset",
                  "C * dt(u) = div(D grad u) + Q (single scalar target, "
                  "C > 0, constant D >= 0 or lagged D(u^n) >= 0, constant "
                  "Q, explicit BCs on all four faces)"},
                 {"execution",
                  {{"hostSupported", fv_exec.host_supported},
                   {"deviceSupported", fv_exec.device_supported},
                   {"transferBoundary", fv_exec.transfer_boundary}}},
                 {"capabilityTable",
                  nlohmann::json::parse(
                      alouette::boundaryFvCapabilityTableJson())},
                 {"scopeNote",
                  "Alouette is not a finite-element solver; SLOTH should "
                  "not route FE problems through this 2D FV backend."}};
           }()}};
    } else {
      auto model = alouette::makePhysics(target);
      desc = describeModelObject(*model, "registry");
    }

    if (cliMpiRank() == 0) {
      std::printf("%s\n", desc.dump(kJsonIndent).c_str());
    }
  });
}

}  // namespace alouette::cli
