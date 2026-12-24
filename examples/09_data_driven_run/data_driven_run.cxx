// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file data_driven_run.cxx
 * \brief Example 09: run ANY declared model from its JSON via the composable
 *        API (`make_physics`, `FieldState`, `SpectralEvolutionProblem`,
 *        `VtiPostProcessing`).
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
#include "alouette/models/Model.h"
#include "alouette/physics/PhysicsPlugin.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

#include "support.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kDefaultNx = 64;
constexpr int kDefaultNy = 64;
constexpr double kDefaultLength = 2.0 * std::numbers::pi;
constexpr long kDefaultSteps = 500;
constexpr double kDefaultDt = 0.05;
constexpr double kDefaultMean = 0.0;
constexpr double kDefaultAmplitude = 0.1;
constexpr double kDefaultValue = 0.0;
constexpr unsigned kDefaultSeed = 12345u;
constexpr long kTargetSnapshots = 20;

/**
 * \brief Print the command line usage to stderr.
 */
void usage() {
  std::fprintf(stderr,
               "usage: data_driven_run <model.json> [steps] [dt]\n"
               "  the grid comes from the spec's \"grid\" object (default "
               "64x64, 2*pi x 2*pi)\n"
               "  the initial condition comes from the spec's "
               "\"initial_condition\" block,\n"
               "  else from generic noise around 0\n");
}

/**
 * \brief Collect the declaration's ordered field names.
 * \param spec    Parsed JSON model specification.
 * \param n_model Field count reported by the instantiated `Model`.
 * \return Ordered vector of field names (`nonconserved` then `conserved`).
 * \throws std::invalid_argument If the field count does not match `n_model`.
 */
std::vector<std::string> spec_field_names(const nlohmann::json& spec,
                                          int n_model) {
  std::vector<std::string> names;
  for (const char* key : {"nonconserved", "conserved"}) {
    if (spec.contains(key)) {
      for (const auto& entry : spec.at(key)) {
        names.push_back(entry.get<std::string>());
      }
    }
  }
  if (static_cast<int>(names.size()) != n_model) {
    throw std::invalid_argument(
        "initial_condition: the declaration lists " +
        std::to_string(names.size()) + " field names but the model has " +
        std::to_string(n_model) + " fields");
  }
  return names;
}

/**
 * \brief Register and seed fields in `state` from the spec's
 *        `initial_condition` block using composable `Coefficient` objects.
 *
 * Schema, per field name:
 * \verbatim
 *   "initial_condition": {
 *     "phi": {"kind": "noise",   "mean": 0.5, "amplitude": 0.05},
 *     "c":   {"kind": "uniform", "value": 0.75}
 *   }
 * \endverbatim
 * A field with no entry falls back to deterministic noise around 0.
 *
 * \param state State storage receiving the named fields.
 * \param names Ordered field names matching the model layout.
 * \param spec  Parsed JSON model specification.
 * \param seed  Deterministic hash seed for the `noise` kind.
 * \throws std::invalid_argument On an unknown initial-condition kind.
 */
void init_from_spec(alouette::FieldState& state,
                    const std::vector<std::string>& names,
                    const nlohmann::json& spec, unsigned seed) {
  const nlohmann::json ic =
      spec.value("initial_condition", nlohmann::json::object());

  for (const std::string& fname : names) {
    state.add_field(fname, true);
    std::string kind = "noise";
    double mean = kDefaultMean;
    double amplitude = kDefaultAmplitude;
    double value = kDefaultValue;
    if (ic.contains(fname)) {
      const nlohmann::json& entry = ic.at(fname);
      kind = entry.value("kind", "noise");
      mean = entry.value("mean", kDefaultMean);
      amplitude = entry.value("amplitude", kDefaultAmplitude);
      value = entry.value("value", kDefaultValue);
    }
    if (kind == "uniform") {
      const alouette::ConstantCoefficient coeff(value);
      state.initialize_field(fname, coeff, 0.0);
    } else if (kind == "noise") {
      const alouette::NoiseCoefficient coeff(mean, amplitude, seed);
      state.initialize_field(fname, coeff, 0.0);
    } else {
      throw std::invalid_argument("initial_condition for '" + fname +
                                  "': unknown kind '" + kind +
                                  "' (expected 'noise' or 'uniform')");
    }
  }
}

}  // namespace

/**
 * \brief Example 09 entry point.
 * \param argc Argument count; forwarded to `alouette::Runtime::init`.
 * \param argv Argument vector; `argv[1]` = model JSON, `argv[2]` = steps,
 *             `argv[3]` = dt.
 * \return 0 on success, 2 on a usage or unknown-model error, 1 if the run threw.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  if (argc < 2) {
    usage();
    alouette::Runtime::finalize();
    return 2;
  }
  const std::string model_json = argv[1];
  const long steps = (argc > 2) ? std::atol(argv[2]) : kDefaultSteps;
  const double dt = (argc > 3) ? std::atof(argv[3]) : kDefaultDt;

  int rc = 0;
  try {
    void* comm = alouette::Runtime::mpi_comm();

    std::ifstream in(model_json);
    if (!in) {
      std::fprintf(stderr, "cannot open model JSON %s\n", model_json.c_str());
      alouette::Runtime::finalize();
      return 2;
    }
    nlohmann::json spec;
    in >> spec;

    // ---- 1. model: resolved by NAME through the physics registry ----------
    const std::string name = spec.value("name", "");
    std::shared_ptr<alouette::Model> model;
    try {
      model = alouette::make_physics(name);
    } catch (const std::invalid_argument&) {
      std::fprintf(stderr, "unknown model name '%s'; available:", name.c_str());
      for (const std::string& n : alouette::registered_physics_names()) {
        std::fprintf(stderr, " %s", n.c_str());
      }
      std::fprintf(stderr, "\n");
      alouette::Runtime::finalize();
      return 2;
    }

    // ---- 2. parameters and grid: from the spec's "grid" object ------------
    int nx = kDefaultNx;
    int ny = kDefaultNy;
    double lx = kDefaultLength;
    double ly = kDefaultLength;
    if (spec.contains("grid")) {
      const auto& g = spec["grid"];
      nx = g.value("Nx", nx);
      ny = g.value("Ny", ny);
      lx = g.value("Lx", lx);
      ly = g.value("Ly", ly);
    }
    const alouette::Parameters run_params{{"fft", "r2c"},
                                          {"dt", dt},
                                          {"nx", nx},
                                          {"ny", ny},
                                          {"lx", lx},
                                          {"ly", ly}};
    const alouette::SpectralGrid2D grid(
        run_params.get<int>("nx"), run_params.get<int>("ny"),
        run_params.get_double("lx"), run_params.get_double("ly"));

    // ---- 3. FieldState matched to heFFTe's r2c pencil layout --------------
    alouette::FieldState state = alouette_examples::make_periodic_state(
        grid, alouette::ExecutionKind::Host, alouette::FftKind::R2C, comm);
    const std::vector<std::string> field_names =
        spec_field_names(spec, model->n_fields());
    init_from_spec(state, field_names, spec, kDefaultSeed);

    // ---- 4. evolution problem ---------------------------------------------
    alouette::SpectralEvolutionProblem problem(
        name, grid, alouette::ExecutionKind::Host, comm);
    problem.set_model(model, field_names);
    problem.set_time_integrator("StabilizedSemiImplicit",
                                alouette::Parameters{{"fft", "r2c"},
                                                     {"dt", dt}});
    problem.initialize(state);

    // ---- 5. post-processing (VTI/PVTI snapshots of FieldState fields) -----
    const std::string out_dir = "out_" + name;
    alouette::VtiPostProcessing vti(out_dir, name, field_names, 1, comm);

    // Report which derived diagnostics the model answers to.
    const auto us = state.const_views(field_names);
    const auto local_shape = state.local_shape();
    for (const char* derived : {"mu", "c", "T", "alpha"}) {
      alouette::Field<double> probe(derived, local_shape[0], local_shape[1],
                                    local_shape[2]);
      if (model->derived_field(derived, us, probe)) {
        if (alouette_examples::is_rank0()) {
          std::printf("  model provides derived field '%s'\n", derived);
        }
      }
    }

    const long snap_every =
        (steps > kTargetSnapshots) ? steps / kTargetSnapshots : 1;
    const double F0 = problem.lyapunov();  // collective
    if (alouette_examples::is_rank0()) {
      std::printf("data_driven_run: model=%s grid=%dx%d dt=%g steps=%ld\n",
                  name.c_str(), nx, ny, dt, steps);
      std::printf("  F(0) = %.10g\n", F0);
    }

    // ---- 6. explicit time loop --------------------------------------------
    double t = 0.0;
    long frames = 0;
    for (long n = 0; n < steps; ++n) {
      const alouette::SolveReport report = problem.solve(state, t, dt);
      t += dt;
      if ((n + 1) % snap_every == 0) {
        vti.execute(state, t, dt, report.metrics);  // collective
        ++frames;
      }
    }

    // ---- 7. final report --------------------------------------------------
    const double F1 = problem.lyapunov();  // collective
    const std::string pvd = out_dir + "/" + name + ".pvd";
    if (alouette_examples::is_rank0()) {
      std::printf("  F(%ld) = %.10g\n", steps, F1);
      std::printf("  wrote %ld frames + %s\n", frames, pvd.c_str());
      std::printf("  open in ParaView:  paraview %s\n", pvd.c_str());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "data_driven_run: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
