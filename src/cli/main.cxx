// alouette CLI (M1).
//
//   alouette phase_field_run --model <json> --steps N --dt dt --out out/
//
// Reads the free-energy JSON (for the model name and optional grid), builds
// the matching generated Model, integrates it with the stabilized
// semi-implicit scheme, prints diagnostics, and writes ParaView .vti
// snapshots of every field.

#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/pvd.h"
#include "alouette/io/vti.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"
#include "free_energy_grain_growth.h"
#include "free_energy_mms_ac.h"
#include "free_energy_spinodal_ch.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

std::unique_ptr<alouette::Model> make_model(const std::string& name) {
  using namespace alouette::generated;  // NOLINT(.cxx only)
  if (name == "double_well_ch") {
    return std::make_unique<FreeEnergy_double_well_ch>();
  }
  if (name == "spinodal_ch") {
    return std::make_unique<FreeEnergy_spinodal_ch>();
  }
  if (name == "grain_growth") {
    return std::make_unique<FreeEnergy_grain_growth>();
  }
  if (name == "mms_ac") {
    return std::make_unique<FreeEnergy_mms_ac>();
  }
  return nullptr;
}

void usage() {
  std::fprintf(stderr,
               "usage: alouette phase_field_run --model <json> --steps N "
               "--dt dt --out out/\n"
               "  optional: --snapshot-every N  --seed K\n");
}

// Circular-grain initial condition for the multi-phase Allen-Cahn model:
// phase 0 inside radius R0 (tanh profile), phase 1 outside.
void init_grain(alouette::StabilizedSemiImplicit& s,
                const alouette::SpectralGrid2D& grid) {
  const double cx = 0.5 * grid.Lx;
  const double cy = 0.5 * grid.Ly;
  const double R0 = 0.25 * std::min(grid.Lx, grid.Ly);
  const double w = std::sqrt(2.0);
  auto& p0 = s.field(0);
  auto& p1 = s.field(1);
  for (int j = 0; j < grid.Ny; ++j) {
    for (int i = 0; i < grid.Nx; ++i) {
      const double x = i * grid.dx - cx;
      const double y = j * grid.dy - cy;
      const double r = std::sqrt(x * x + y * y);
      const double inside = 0.5 * (1.0 - std::tanh((r - R0) / w));
      p0.host(i, j) = inside;
      p1.host(i, j) = 1.0 - inside;
    }
  }
}

void init_noise(alouette::StabilizedSemiImplicit& s,
                const alouette::SpectralGrid2D& grid, unsigned seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> dist(-0.1, 0.1);
  for (int a = 0; a < s.n_fields(); ++a) {
    auto& f = s.field(a);
    for (int j = 0; j < grid.Ny; ++j) {
      for (int i = 0; i < grid.Nx; ++i) {
        f.host(i, j) = dist(rng);
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  int rc = 0;
  {
    std::string command;
    std::string model_json;
    std::string out_dir = "out";
    long steps = 100;
    double dt = 1e-3;
    long snap_every = 0;
    unsigned seed = 12345u;

    for (int k = 1; k < argc; ++k) {
      const std::string arg = argv[k];
      auto next = [&](const char* name) -> std::string {
        if (k + 1 >= argc) {
          std::fprintf(stderr, "missing value for %s\n", name);
          std::exit(2);
        }
        return argv[++k];
      };
      if (arg == "phase_field_run") {
        command = arg;
      } else if (arg == "--model") {
        model_json = next("--model");
      } else if (arg == "--steps") {
        steps = std::atol(next("--steps").c_str());
      } else if (arg == "--dt") {
        dt = std::atof(next("--dt").c_str());
      } else if (arg == "--out") {
        out_dir = next("--out");
      } else if (arg == "--snapshot-every") {
        snap_every = std::atol(next("--snapshot-every").c_str());
      } else if (arg == "--seed") {
        seed = static_cast<unsigned>(std::atol(next("--seed").c_str()));
      }
    }

    if (command != "phase_field_run" || model_json.empty()) {
      usage();
      alouette::Runtime::finalize();
      return command.empty() ? 0 : 2;
    }

    std::ifstream in(model_json);
    if (!in) {
      std::fprintf(stderr, "cannot open model JSON %s\n", model_json.c_str());
      alouette::Runtime::finalize();
      return 2;
    }
    nlohmann::json spec;
    in >> spec;

    const std::string name = spec.value("name", "");
    auto model = make_model(name);
    if (!model) {
      std::fprintf(stderr, "unknown model name %s\n", name.c_str());
      alouette::Runtime::finalize();
      return 2;
    }

    // Grid: from the JSON "grid" object, else defaults.
    int Nx = 64, Ny = 64;
    double Lx = 2.0 * M_PI, Ly = 2.0 * M_PI;
    if (spec.contains("grid")) {
      const auto& g = spec["grid"];
      Nx = g.value("Nx", Nx);
      Ny = g.value("Ny", Ny);
      Lx = g.value("Lx", Lx);
      Ly = g.value("Ly", Ly);
    }
    alouette::SpectralGrid2D grid(Nx, Ny, Lx, Ly);

    alouette::StabilizedSemiImplicit solver(grid, *model, dt);
    if (name == "grain_growth") {
      init_grain(solver, grid);
    } else {
      init_noise(solver, grid, seed);
    }

    std::filesystem::create_directories(out_dir);
    std::printf("alouette phase_field_run: model=%s grid=%dx%d dt=%g steps=%ld\n",
                name.c_str(), Nx, Ny, dt, steps);

    // ParaView time series: <out>/<name>_f<a>.pvd referencing the .vti frames.
    // ParaView opens the .pvd and offers a time scrubber. PvdWriter is
    // move-only (it owns an ofstream), so it must be emplace_back'd.
    std::vector<alouette::PvdWriter> pvd;
    pvd.reserve(static_cast<std::size_t>(solver.n_fields()));
    for (int a = 0; a < solver.n_fields(); ++a) {
      pvd.emplace_back(out_dir + "/" + name + "_f" + std::to_string(a) + ".pvd");
    }

    for (long n = 0; n < steps; ++n) {
      solver.step();
      if (snap_every > 0 && (n + 1) % snap_every == 0) {
        for (int a = 0; a < solver.n_fields(); ++a) {
          const std::string fname =
              name + "_f" + std::to_string(a) + "_" + std::to_string(n + 1) +
              ".vti";
          alouette::write_vti_2d(out_dir + "/" + fname,
                                 "u" + std::to_string(a), solver.field(a), 0.0,
                                 0.0, grid.dx, grid.dy);
          pvd[a].append(solver.time(), fname);
        }
      }
    }
    for (auto& p : pvd) {
      p.close();
    }
    std::printf("  output          = %s/%s_f*.pvd\n", out_dir.c_str(),
                name.c_str());

    std::printf("  final time      = %g\n", solver.time());
    std::printf("  Lyapunov F      = %.12g\n", solver.lyapunov());
    for (int a = 0; a < solver.n_fields(); ++a) {
      double mean = 0.0;
      const auto& f = solver.field(a);
      for (int j = 0; j < Ny; ++j) {
        for (int i = 0; i < Nx; ++i) {
          mean += f.host(i, j);
        }
      }
      mean /= static_cast<double>(Nx) * static_cast<double>(Ny);
      std::printf("  field %d mean    = %.12g%s\n", a, mean,
                  model->conserves_mass(a) ? " (conserved)" : "");
    }
  }

  alouette::Runtime::finalize();
  return rc;
}
