// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file data_driven_run.cxx
 * \brief Example 09: run ANY declared model from its JSON -- the registry, the
 *        spec-driven grid, and the spec-driven initial condition.
 * \author Tommaso Barani
 *
 * WHAT THIS SHOWS
 * ---------------
 * The pattern that makes "adding a free energy is only adding a JSON" pay off:
 * a driver that is configured entirely by the declaration file, exactly as the
 * shipped CLI (src/cli/main.cxx) is. It resolves the model through the
 * GENERATED registry, takes the grid from the spec's `grid` object, and seeds
 * the fields from the spec's `initial_condition` block. Nothing about a
 * particular model is compiled in.
 *
 *   ./build/examples/data_driven_run <model.json> [steps] [dt]
 *
 * Copy this file as the starting point for your own driver: it is the same
 * skeleton as examples 01-08, with steps 1, 2 and 4 made data-driven.
 *
 * THE INITIAL CONDITION IS PHYSICS, SO IT LIVES WITH THE PHYSICS. The generic
 * fallback (noise around 0) is only safe when zero is a sensible start. For a
 * grand-potential model whose physical composition is 0.75, starting at 0
 * runs, converges and simulates NOTHING -- which is why the declaration can
 * carry an `initial_condition` block (see free_energies/kks_two_phase.json)
 * and why this example honours it.
 *
 * RUN IT
 * ------
 *   # from the repository root:
 *   ./build/examples/data_driven_run free_energies/kks_two_phase.json 500
 *   ./build/examples/data_driven_run free_energies/spinodal_ch.json 500 0.05
 *   paraview out_kks_two_phase/kks_two_phase.pvd
 *
 * The first declares its initial condition (phi noise + c = 0.75 uniform); the
 * second has none, so the generic noise fallback applies.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

// The generated registry: make_model(name) -> the Model subclass, and
// model_names() for the error message. Regenerated from free_energies/*.json
// at build time, so a new declaration is selectable because it EXISTS.
#include "free_energy_registry.h"
#include "support.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {

/**
 * \brief Print the command line.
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
 * \brief Seed the fields from the declaration's `initial_condition` block.
 *
 * Schema, per field name:
 *
 *   "initial_condition": {
 *     "phi": {"kind": "noise",   "mean": 0.5, "amplitude": 0.05},
 *     "c":   {"kind": "uniform", "value": 0.75}
 *   }
 *
 * The field NAMES come from the declaration's nonconserved/conserved arrays,
 * in that order, which is the model's fixed field layout. A field with no
 * entry falls back to noise around 0.
 *
 * \param s    The solver, already constructed.
 * \param spec The parsed declaration.
 * \param seed Seed for the `noise` kind.
 * \throws std::invalid_argument On an unknown kind, or when the declaration's
 *         field names do not match the model's field count.
 */
void init_from_spec(alouette::StabilizedSemiImplicit& s,
                    const nlohmann::json& spec, unsigned seed) {
  const nlohmann::json ic =
      spec.value("initial_condition", nlohmann::json::object());

  std::vector<std::string> names;
  for (const char* key : {"nonconserved", "conserved"}) {
    if (spec.contains(key)) {
      for (const auto& n : spec.at(key)) {
        names.push_back(n.get<std::string>());
      }
    }
  }
  if (static_cast<int>(names.size()) != s.n_fields()) {
    throw std::invalid_argument(
        "initial_condition: the declaration lists " +
        std::to_string(names.size()) + " field names but the model has " +
        std::to_string(s.n_fields()) + " fields");
  }

  const int x0 = s.local_x0();
  const int y0 = s.local_y0();
  for (int a = 0; a < s.n_fields(); ++a) {
    const std::string& fname = names[static_cast<std::size_t>(a)];
    std::string kind = "noise";
    double mean = 0.0;
    double amplitude = 0.1;
    double value = 0.0;
    if (ic.contains(fname)) {
      const nlohmann::json& e = ic.at(fname);
      kind = e.value("kind", "noise");
      mean = e.value("mean", 0.0);
      amplitude = e.value("amplitude", 0.1);
      value = e.value("value", 0.0);
    }
    if (kind != "noise" && kind != "uniform") {
      throw std::invalid_argument("initial_condition for '" + fname +
                                  "': unknown kind '" + kind +
                                  "' (expected 'noise' or 'uniform')");
    }
    alouette::Field<double>& f = s.field(a);
    if (kind == "uniform") {
      alouette_examples::fill_noise(f, x0, y0, value, 0.0, seed);
    } else {
      alouette_examples::fill_noise(f, x0, y0, mean, amplitude, seed);
    }
  }
}

}  // namespace

/**
 * \brief Example 09 entry point.
 * \param argc Argument count; forwarded to alouette::Runtime::init.
 * \param argv Argument vector; argv[1] = model JSON, argv[2] = steps,
 *             argv[3] = dt.
 * \return 0 on success, 2 on a usage error, 1 if the run threw.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  if (argc < 2) {
    usage();
    alouette::Runtime::finalize();
    return 2;
  }
  const std::string model_json = argv[1];
  const long steps = (argc > 2) ? std::atol(argv[2]) : 500;
  const double dt = (argc > 3) ? std::atof(argv[3]) : 0.05;

  int rc = 0;
  try {
    std::ifstream in(model_json);
    if (!in) {
      std::fprintf(stderr, "cannot open model JSON %s\n", model_json.c_str());
      alouette::Runtime::finalize();
      return 2;
    }
    nlohmann::json spec;
    in >> spec;

    // ---- 1. model: resolved by NAME through the generated registry --------
    const std::string name = spec.value("name", "");
    std::unique_ptr<alouette::Model> model = alouette::generated::make_model(name);
    if (!model) {
      std::fprintf(stderr, "unknown model name '%s'; available:", name.c_str());
      for (const std::string& n : alouette::generated::model_names()) {
        std::fprintf(stderr, " %s", n.c_str());
      }
      std::fprintf(stderr, "\n");
      alouette::Runtime::finalize();
      return 2;
    }

    // ---- 2. grid: from the spec's "grid" object, else defaults ------------
    int nx = 64;
    int ny = 64;
    double lx = 2.0 * M_PI;
    double ly = 2.0 * M_PI;
    if (spec.contains("grid")) {
      const auto& g = spec["grid"];
      nx = g.value("Nx", nx);
      ny = g.value("Ny", ny);
      lx = g.value("Lx", lx);
      ly = g.value("Ly", ly);
    }
    alouette::SpectralGrid2D grid(nx, ny, lx, ly);

    // ---- 3. solver --------------------------------------------------------
    alouette::StabilizedSemiImplicit solver(grid, *model, dt);

    // ---- 4. initial state: from the spec, else generic noise --------------
    init_from_spec(solver, spec, 12345u);

    // ---- 5. output --------------------------------------------------------
    const std::string out_dir = "out_" + name;
    alouette::OutputSeries out(out_dir, name,
                               alouette::output_grid(solver.grid()),
                               alouette::Runtime::mpi_comm());
    for (int a = 0; a < solver.n_fields(); ++a) {
      out.add("u" + std::to_string(a), solver.field(a));
    }

    // Probe the derived names the model might answer to, and register the ones
    // it does. A name the model does not provide is skipped HERE, so it never
    // becomes an empty array in every frame.
    alouette::ConstFields us;
    for (int a = 0; a < solver.n_fields(); ++a) {
      us.push_back(std::cref(solver.field(a)));
    }
    for (const char* derived : {"mu", "c", "T", "alpha"}) {
      alouette::Field<double> probe(derived, solver.field(0).extent(0),
                                    solver.field(0).extent(1),
                                    solver.field(0).extent(2));
      if (model->derived_field(derived, us, probe)) {
        out.add_derived(derived, *model, us);
        if (alouette_examples::is_rank0()) {
          std::printf("  frame array %-5s = derived (recomputed per frame)\n",
                      derived);
        }
      }
    }

    const long snap_every = (steps > 20) ? steps / 20 : 1;
    const double F0 = solver.lyapunov();  // collective
    if (alouette_examples::is_rank0()) {
      std::printf("data_driven_run: model=%s grid=%dx%d dt=%g steps=%ld\n",
                  name.c_str(), nx, ny, dt, steps);
      std::printf("  F(0) = %.10g\n", F0);
    }

    // ---- 6. time loop -----------------------------------------------------
    for (long n = 0; n < steps; ++n) {
      solver.step();
      if ((n + 1) % snap_every == 0) {
        out.write(solver.time());  // collective
      }
    }

    // ---- 7. final report --------------------------------------------------
    const double F1 = solver.lyapunov();
    if (alouette_examples::is_rank0()) {
      std::printf("  F(%ld) = %.10g\n", steps, F1);
      std::printf("  wrote %d frames + %s\n", out.frame_count(),
                  out.collector_path().c_str());
      std::printf("  open in ParaView:  paraview %s\n",
                  out.collector_path().c_str());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "data_driven_run: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
