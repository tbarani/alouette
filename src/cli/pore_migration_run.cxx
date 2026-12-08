// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file pore_migration_run.cxx
 * \brief The `pore_migration_run` CLI command (the M-c front end,
 *        docs/DESIGN_PORE_MIGRATION.md section 10).
 * \author Tommaso Barani
 */

#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/models/PoreMigration.h"
#include "Arguments.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <nlohmann/json.hpp>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

/// pi as a named constant: M_PI is not defined under strict -std=c++20.
constexpr double kPi = 3.141592653589793238462643383279502884;

/// The SI box of the SLOTH reference run (section 6: lx = ly = 1e-4 m).
constexpr double kDefaultBoxLength = 1.0e-4;
/// The design's 320 x 640 PRODUCTION grid (section 6: eps/dx = 3.2 at
/// eps = 1e-6 m, eps/dy = 6.4). The square 320 x 320 smoke grid is a JSON
/// override away and has a SHORTER explicit window (its eps/dy drops to 3.2):
/// measured, it is clean at 35 steps and divergent at 40 at `dt = 1e-12`,
/// while this grid survives 40 with the 3.3x margin the default step needs.
constexpr int kDefaultNx = 320;
constexpr int kDefaultNy = 640;
/**
 * \brief The default pore radius as a fraction of the shorter box side.
 *
 * Section 5 item 3's geometry: a centred pore with `2R = L/2`, which leaves
 * one pore radius of solid collar between the pore and its periodic image.
 */
constexpr double kDefaultRadiusFraction = 0.25;
/**
 * \brief The largest admissible pore diameter as a fraction of the shorter
 *        box side.
 *
 * The collar rule of section 5 item 3: `2R <= L/2`. A longer diameter puts the
 * pore's periodic image inside the collar, and every diagnostic that reads a
 * finite-size effect would then measure the lattice, not the physics.
 */
constexpr double kMaxDiameterFraction = 0.5;
/// A relative slack on the collar bound, so the design's boundary case
/// (`2R` exactly `L/2`) is legal despite the rounding in `lx`'s JSON value.
constexpr double kGeometrySlack = 1.0e-12;

/**
 * \brief The default step, substep count and length of the SI demonstration.
 *
 * `dt = 1e-12 s` with four substeps is the pin the SI drivers share with
 * `scripts/check_pore_migration_cli.sh` and `examples/16_pore_migration`.
 * SLOTH's reference run integrates this case with an implicit Newton solve at
 * `dt = 1e-9 s`; this scheme treats the `phi`-`rho` coupling explicitly, and
 * its refusal is a fixed TIME, not a step bound. Measured post-fix-9 at
 * 320 x 640 (`eps/dx = 3.2`): the initial profile's discretisation transient
 * grows to a refusal at ~`1.3e-10 s` regardless of `dt` (`1.25e-10` at
 * `5e-12`, `1.26e-10` at `3e-12`, `1.37e-10` at `1e-12`) and of the substep
 * count (`1e-11` with 32 substeps still refuses), so a smaller step only
 * packs more steps into the same window. The transient survives with
 * `grad_temp = 0` and the window survives when `eps` is raised to `2e-6`
 * (`eps/dx = 6.4`) on the same grid, which is why the design records it as a
 * resolution limit (section 11 item 9) rather than a time-step one.
 *
 * 40 steps at `1e-12` span `4e-11 s`: 3.3x inside the ~`1.3e-10 s` refusal of
 * this 320 x 640 grid (measured clean at 40 steps) and 22x inside the
 * 64 x 128 CLI gate's measured `9e-10 s`.
 */
constexpr double kDefaultDt = 1.0e-12;
constexpr int kDefaultSubsteps = 4;
constexpr long kDefaultSteps = 40;
constexpr long kDefaultSnapshotEvery = 0;
constexpr const char* kDefaultOutDir = "out";
constexpr const char* kDefaultLabel = "pore_migration";

/// The tanh profile's steepness: `phi = (1/2)(1 + tanh(2 (r - R)/eps))` is the
/// exact equilibrium interface of the ported `(lambda, omega)` pair (D-4), so
/// the initial state is a relaxed interface and not a square well.
constexpr double kProfileSteepness = 2.0;

/// Refuse an unknown key: the config contract refuses at every level.
void require_known(const nlohmann::json& object, const char* const* keys,
                   std::size_t count, const char* where) {
  for (auto it = object.begin(); it != object.end(); ++it) {
    bool known = false;
    for (std::size_t k = 0; k < count; ++k)
      if (it.key() == keys[k]) known = true;
    if (!known) {
      throw std::invalid_argument(std::string(where) + ": unknown key '" +
                                  it.key() + "'");
    }
  }
}

/// The resolved run configuration: the flat params JSON, CLI flags applied.
struct RunConfig {
  int nx{kDefaultNx};
  int ny{kDefaultNy};
  double lx{kDefaultBoxLength};
  double ly{kDefaultBoxLength};
  double radius{kDefaultRadiusFraction * kDefaultBoxLength};
  double center_x{0.5 * kDefaultBoxLength};
  double center_y{0.5 * kDefaultBoxLength};
  alouette::PoreMigrationParams params{
      alouette::PoreMigration::sloth_parameters()};
  /// The frozen initial temperature profile (JSON key `t_profile`): the
  /// single sine of M-c (default, the IC every pinned driver carries) or the
  /// periodic ramp of the `pore_migration.loading` gate. Its value is always
  /// the PERIODIC part of field 1: in the affine mode (a non-zero
  /// `imposed_gradient`) the physical temperature is
  /// `Theta = T_periodic - imposed_gradient (y - ly/2)`, i.e. the profile is
  /// superposed on the held gradient.
  alouette::PoreMigration::TemperatureProfile t_profile{
      alouette::PoreMigration::TemperatureProfile::Sine};
  long steps{kDefaultSteps};
  double dt{kDefaultDt};
  int substeps{kDefaultSubsteps};
  long snapshot_every{kDefaultSnapshotEvery};
  std::string out{kDefaultOutDir};
};

/// Read the flat params JSON: sloth_parameters()'s defaults, overridden key by
/// key.
RunConfig read_config(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::invalid_argument("cannot open the params JSON '" + path + "'");
  }
  nlohmann::json spec;
  in >> spec;
  if (!spec.is_object()) {
    throw std::invalid_argument("the params JSON must be a JSON object");
  }
  static const char* kKeys[] = {
      "nx",                "ny",             "lx",
      "ly",                "radius",         "center_x",
      "center_y",          "thickness",      "sigma",
      "mobility",          "rhos",           "rhos_tilde",
      "diffusivity_vapor", "xi",             "curvature_ratio",
      "p0",                "evap_enthalpy",  "temp_ref",
      "grad_temp",         "kappa_s",        "kappa_g",
      "cp_s",              "cp_g",           "evolve_temperature",
      "imposed_gradient",  "reference_diffusivity_T",
      "t_profile",         "steps",          "dt",
      "substeps",          "snapshot_every", "out"};
  require_known(spec, kKeys, sizeof(kKeys) / sizeof(kKeys[0]),
                "the params JSON");

  RunConfig c;
  if (spec.contains("nx")) c.nx = spec.at("nx").get<int>();
  if (spec.contains("ny")) c.ny = spec.at("ny").get<int>();
  if (spec.contains("lx")) c.lx = spec.at("lx").get<double>();
  if (spec.contains("ly")) c.ly = spec.at("ly").get<double>();
  // The geometry defaults FOLLOW the box, so these three are resolved after
  // lx and ly: a 2e-5 x 4e-5 box gets a 5e-6 pore without extra keys.
  if (spec.contains("radius")) {
    c.radius = spec.at("radius").get<double>();
  } else {
    c.radius = kDefaultRadiusFraction * std::min(c.lx, c.ly);
  }
  c.center_x = spec.contains("center_x") ? spec.at("center_x").get<double>()
                                         : 0.5 * c.lx;
  c.center_y = spec.contains("center_y") ? spec.at("center_y").get<double>()
                                         : 0.5 * c.ly;

  // The model parameters (the PoreMigrationParams names of the header).
  alouette::PoreMigrationParams& p = c.params;
  const auto take = [&spec](const char* key, double& target) {
    if (spec.contains(key)) target = spec.at(key).get<double>();
  };
  take("thickness", p.thickness);
  take("sigma", p.sigma);
  take("mobility", p.mobility);
  take("rhos", p.rhos);
  take("rhos_tilde", p.rhos_tilde);
  take("diffusivity_vapor", p.diffusivity_vapor);
  take("xi", p.xi);
  take("curvature_ratio", p.curvature_ratio);
  take("p0", p.p0);
  take("evap_enthalpy", p.evap_enthalpy);
  take("temp_ref", p.temp_ref);
  take("grad_temp", p.grad_temp);
  take("kappa_s", p.kappa_s);
  take("kappa_g", p.kappa_g);
  take("cp_s", p.cp_s);
  take("cp_g", p.cp_g);
  take("imposed_gradient", p.imposed_gradient);
  take("reference_diffusivity_T", p.reference_diffusivity_T);
  if (spec.contains("evolve_temperature")) {
    p.evolve_temperature = spec.at("evolve_temperature").get<bool>();
  }

  // The frozen initial temperature profile: the M-c single sine (the default,
  // byte-identical to every driver that predates the key) or the periodic
  // ramp of docs/DESIGN_PORE_MIGRATION.md section 5 item 2. An unknown value
  // is a config error (exit 2), like an unknown key: a profile the run cannot
  // mean must not fall back to one it can.
  //
  // The value is the PERIODIC part of field 1 in every mode. With a non-zero
  // `imposed_gradient` (the affine mode) the physical temperature is
  // `Theta = T_periodic - imposed_gradient (y - ly/2)`, so the chosen profile
  // is SUPERPOSED on the held gradient: a sine IC still leaves the monotone
  // ramp through the box, and `rho` is laid on `rho_eq(phi, Theta)` so
  // `psi == psi_eq(Theta)` at t = 0 (the `IC departure` report line).
  if (spec.contains("t_profile")) {
    const std::string profile = spec.at("t_profile").get<std::string>();
    if (profile == "sine") {
      c.t_profile = alouette::PoreMigration::TemperatureProfile::Sine;
    } else if (profile == "ramp") {
      c.t_profile = alouette::PoreMigration::TemperatureProfile::Ramp;
    } else {
      throw std::invalid_argument(
          "the params JSON: unknown t_profile value '" + profile +
          "' (expected sine or ramp)");
    }
  }

  // The run keys.
  if (spec.contains("steps")) c.steps = spec.at("steps").get<long>();
  if (spec.contains("dt")) c.dt = spec.at("dt").get<double>();
  if (spec.contains("substeps")) c.substeps = spec.at("substeps").get<int>();
  if (spec.contains("snapshot_every")) {
    c.snapshot_every = spec.at("snapshot_every").get<long>();
  }
  if (spec.contains("out")) c.out = spec.at("out").get<std::string>();
  return c;
}

/// Refuse a configuration the run cannot mean, before any grid is built.
void validate(const RunConfig& c) {
  if (c.nx < 2 || c.ny < 2) {
    throw std::invalid_argument("nx and ny must be at least 2");
  }
  if (!(c.lx > 0.0) || !std::isfinite(c.lx) || !(c.ly > 0.0) ||
      !std::isfinite(c.ly)) {
    throw std::invalid_argument("lx and ly must be positive and finite");
  }
  const double shortest = std::min(c.lx, c.ly);
  if (!(c.radius > 0.0) || !std::isfinite(c.radius) ||
      2.0 * c.radius >
          kMaxDiameterFraction * shortest * (1.0 + kGeometrySlack)) {
    throw std::invalid_argument(
        "radius must be positive with 2 radius <= min(lx, ly)/2 (the collar "
        "rule of docs/DESIGN_PORE_MIGRATION.md section 5)");
  }
  if (!std::isfinite(c.center_x) || !std::isfinite(c.center_y)) {
    throw std::invalid_argument("center_x and center_y must be finite");
  }
  // The pore must sit INSIDE the box with one radius of solid collar between
  // it and each face (which is also the periodic image across that face).
  // The default centred pore with 2R = min(lx, ly)/2 is the tight legal case
  // (slack on the comparison absorbs the rounding of a JSON box length).
  // Anything further out would wrap: the run would compute a pore split
  // across the seam, and every diagnostic would silently measure the wrong
  // object.
  const double collar = 2.0 * c.radius;
  const double slack_x = kGeometrySlack * c.lx;
  const double slack_y = kGeometrySlack * c.ly;
  if (c.center_x < collar - slack_x || c.center_x > c.lx - collar + slack_x) {
    std::ostringstream message;
    message << "center_x = " << c.center_x
            << " m leaves less than one radius of collar between the pore and "
               "the periodic boundary: need 2 radius <= center_x <= lx - 2 "
               "radius (radius = "
            << c.radius << " m, lx = " << c.lx << " m)";
    throw std::invalid_argument(message.str());
  }
  if (c.center_y < collar - slack_y || c.center_y > c.ly - collar + slack_y) {
    std::ostringstream message;
    message << "center_y = " << c.center_y
            << " m leaves less than one radius of collar between the pore and "
               "the periodic boundary: need 2 radius <= center_y <= ly - 2 "
               "radius (radius = "
            << c.radius << " m, ly = " << c.ly << " m)";
    throw std::invalid_argument(message.str());
  }
  // The ramp profile's linear segment is built at `Ly/2` (the model's
  // `initial_temperature` has no centre argument, by design: the advertised
  // loading is the reference's, across a box-centred pore). An off-centre pore
  // would see the collar's turnaround instead, so the pair is refused rather
  // than silently computing a different loading than the one the profile
  // promises. The sine carries its slope at any centre (it is a single global
  // mode), so `t_profile = "sine"` remains available off-centre.
  if (c.t_profile == alouette::PoreMigration::TemperatureProfile::Ramp &&
      c.center_y != 0.5 * c.ly) {
    std::ostringstream message;
    message << "t_profile = \"ramp\" requires center_y = ly/2 = "
            << 0.5 * c.ly << " m, got center_y = " << c.center_y
            << " m: the ramp profile is centred at Ly/2 (its linear segment "
               "and its collar blend are built there), so an off-centre pore "
               "would see the collar turnaround rather than the advertised "
               "2 R grad_temp loading across the pore; use t_profile "
               "\"sine\" for an off-centre pore";
    throw std::invalid_argument(message.str());
  }
  if (c.steps < 0) {
    throw std::invalid_argument("steps must be non-negative");
  }
  if (!(c.dt > 0.0) || !std::isfinite(c.dt)) {
    throw std::invalid_argument("dt must be positive and finite");
  }
  if (c.substeps < 1) {
    throw std::invalid_argument("substeps must be at least 1");
  }
  if (c.snapshot_every < 0) {
    throw std::invalid_argument("snapshot_every must be non-negative");
  }
}

/// Lay the initial state down over the LOCAL slabs, with GLOBAL coordinates.
///
/// The position is the NODE coordinate `((x0 + i) dx, (y0 + j) dy)`: the
/// GLOBAL index times the spacing, with no half-cell offset. That is the
/// convention the centroid diagnostic below and `examples/16_pore_migration`
/// use; the box's centred pore sits exactly on a node for an even `nx`/`ny`,
/// so the discretised initial pore is exactly symmetric.
///
/// `phi` is the relaxed tanh profile (1 in the solid, 0 in the pore), `T` is
/// the frozen periodic profile the model's `initial_temperature` builds --
/// the single sine `T0(y) = T_ref - (dT/2) sin(2 pi (y - Ly/2)/Ly)` with
/// `dT = gradT Ly/pi` by default (so that `dT0/dy = -gradT` at the pore
/// centre and the IC of every pinned driver is byte-identical), or the
/// periodic ramp when the JSON asks for `"t_profile": "ramp"` -- and
/// `rho = rho_eq(phi, Theta)`, which makes `psi = psi_eq` pointwise to
/// roundoff and starts the run at the reference's state rather than a
/// transient.
///
/// FIELD 1 IS THE PERIODIC TEMPERATURE, `t_profile` INCLUDED. In the affine
/// mode (`evolve_temperature` and a non-zero `imposed_gradient`) the physical
/// temperature is `Theta = T_periodic - imposed_gradient (y - Ly/2)`, so the
/// sine/ramp is the PERIODIC PERTURBATION SUPERPOSED ON THE HELD GRADIENT: a
/// sine IC still leaves a monotone `-imposed_gradient` through the box, it
/// does not cancel it. `rho` is laid on `rho_eq(phi, Theta)` for exactly that
/// reason -- on `rho_eq(phi, T_periodic)` the recovered `psi` would be
/// `psi_eq` at the WRONG temperature, a mistake the `rho` frame cannot show
/// (the `IC departure` line below reports it at frame zero, and
/// `pore_migration.cli` pins it).
///
/// Both profiles are built about `Ly/2` (the model's helper has no centre
/// argument), so `validate()` refuses the ramp with an off-centre `center_y`
/// instead of delivering the collar's turnaround across the pore.
void init_state(alouette::StabilizedSemiImplicit& solver,
                const alouette::PoreMigration& model, const RunConfig& c) {
  const alouette::SpectralGrid& g = solver.grid();
  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const bool device = solver.execution() == alouette::ExecutionKind::Cuda;
  const auto [nx, ny, nz] = solver.field(0).shape3();
  std::unique_ptr<alouette::Field<double>> host_phi, host_t, host_rho;
  if (device) {
    host_phi = std::make_unique<alouette::Field<double>>("pore_init_phi", nx, ny, nz);
    host_t = std::make_unique<alouette::Field<double>>("pore_init_T", nx, ny, nz);
    host_rho = std::make_unique<alouette::Field<double>>("pore_init_rho", nx, ny, nz);
  }
  alouette::Field<double>& phi = host_phi ? *host_phi : solver.field(0);
  alouette::Field<double>& temperature = host_t ? *host_t : solver.field(1);
  alouette::Field<double>& rho = host_rho ? *host_rho : solver.field(2);
  const double eps = model.params().thickness;
  const double gradient = model.params().imposed_gradient;
  for (int j = 0; j < phi.extent(1); ++j) {
    const double y = g.dy * static_cast<double>(y0 + j);
    const double t0 = alouette::PoreMigration::initial_temperature(
        y, g.Ly, c.radius, model.params(), c.t_profile);
    for (int i = 0; i < phi.extent(0); ++i) {
      const double x = g.dx * static_cast<double>(x0 + i);
      const double r = std::hypot(x - c.center_x, y - c.center_y);
      const double profile =
          0.5 * (1.0 + std::tanh(kProfileSteepness * (r - c.radius) / eps));
      phi.host(i, j) = profile;
      temperature.host(i, j) = t0;
      // The temperature the MODEL will use: Theta in the affine mode (the
      // same formula the model forms from the layout the caller set), the
      // field itself otherwise. A frozen/E = 0 run is unchanged.
      const double theta = t0 - gradient * (y - 0.5 * g.Ly);
      rho.host(i, j) = model.rho_eq(profile, theta);
    }
  }
  if (device) {
    solver.field(0).copy_from(*host_phi);
    solver.field(1).copy_from(*host_t);
    solver.field(2).copy_from(*host_rho);
  }
}

/// The global sum of a per-rank contribution (house rule 8: a collective, so
/// every rank must call it).
double global_sum(double local) {
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return total;
}

/// The global MAXIMUM of a per-rank contribution (house rule 8: a collective).
/// \param local This rank's value.
/// \return The maximum over all ranks.
double global_max(double local) {
  double worst = 0.0;
  MPI_Allreduce(&local, &worst, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return worst;
}

/// The initial state's constitutive consistency, reported for frame zero.
///
/// `init_state` lays `rho` on `rho_eq(phi, Theta)`, so the model's own
/// inversion must return `psi_eq(Theta)` pointwise to roundoff. The departure
/// is a directly measurable tripwire for the ONE mistake the frames cannot
/// show: a `rho` laid down on the wrong temperature (the `rho` array looks
/// perfectly plausible either way, while every recovered `psi` is offset).
/// COLLECTIVE (one `MPI_Allreduce`); the caller prints the value.
///
/// \param solver The solver, with its initial state already laid down.
/// \param model The model (its params carry the held gradient).
/// \return The global maximum of `|psi - psi_eq|` over the initial state.
double initial_departure(const alouette::StabilizedSemiImplicit& solver,
                         const alouette::PoreMigration& model) {
  const alouette::SpectralGrid& g = solver.grid();
  const int y0 = solver.local_y0();
  const alouette::Field<double>& phi = solver.field(0);
  const alouette::Field<double>& temperature = solver.field(1);
  const alouette::Field<double>& rho = solver.field(2);
  const int nx = phi.extent(0);
  const int ny = phi.extent(1);
  const double gradient = model.params().imposed_gradient;
  double local = 0.0;
  alouette::cli::with_host_values(phi, [&](std::span<const double> phi_vals) {
    alouette::cli::with_host_values(temperature, [&](std::span<const double> temp_vals) {
      alouette::cli::with_host_values(rho, [&](std::span<const double> rho_vals) {
        for (int j = 0; j < ny; ++j) {
          const double y = g.dy * static_cast<double>(y0 + j);
          for (int i = 0; i < nx; ++i) {
            const std::size_t idx =
                static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
                static_cast<std::size_t>(i);
            const double ph = phi_vals[idx];
            const double t_val = temp_vals[idx];
            const double r_val = rho_vals[idx];
            const double theta = t_val - gradient * (y - 0.5 * g.Ly);
            const double psi = model.psi_of(ph, r_val, theta);
            local = std::max(local, std::abs(psi - model.psi_eq(theta)));
          }
        }
      });
    });
  });
  return global_max(local);
}


void usage(FILE* stream = stderr) {
  std::fprintf(
      stream,
      "usage: alouette pore_migration_run --params <json> [--steps N] "
      "[--dt dt] [--substeps n]\n"
      "                                   [--out dir] [--snapshot-every N]\n"
      "  optional: --fft c2c|r2c             (transform kind, default r2c)\n"
      "            --execution host|cuda     (default host; CUDA %s)\n"
      "            --cuda-transport staged|aware (CUDA MPI buffers, default staged)\n"
      "            --cuda-share-device       (allow shared GPUs for correctness tests)\n",
      alouette::cuda_execution_compiled() ? "compiled" : "not compiled");
}

}  // namespace

/** \brief Print command help without initializing the runtime. */
void pore_migration_run_help() { usage(stdout); }

/**
 * \brief The pore_migration_run command entry point (owns its Runtime
 *        init/finalize; main.cxx dispatches here before its own init).
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on success, 2 on a usage or configuration error, 1 on a failed
 *         run.
 */
int pore_migration_run_main(int argc, char** argv) {
  int rc = 0;
  alouette::cli::CliRuntime runtime("pore_migration_run");
  try {
    runtime.start_mpi(argc, argv);
    std::string params_json;
    std::optional<long> steps;
    std::optional<double> dt;
    std::optional<int> substeps;
    std::optional<std::string> out_dir;
    std::optional<long> snap_every;
    std::string fft_name = "r2c";
    alouette::cli::ExecutionOptions exec_opts;

    for (int k = 1; k < argc; ++k) {
      const std::string arg = argv[k];
      auto next = [&](const char* name) -> std::string {
        return alouette::cli::next_value(argc, argv, k, name);
      };
      if (k == 1 && arg == "pore_migration_run") {
        // already the command
      } else if (arg == "--params") {
        params_json = next("--params");
      } else if (arg == "--steps") {
        steps = alouette::cli::nonnegative_long(next("--steps"), "--steps");
      } else if (arg == "--dt") {
        dt = alouette::cli::positive_double(next("--dt"), "--dt");
      } else if (arg == "--substeps") {
        substeps = alouette::cli::positive_int(next("--substeps"), "--substeps");
      } else if (arg == "--out") {
        out_dir = next("--out");
      } else if (arg == "--snapshot-every") {
        snap_every = alouette::cli::nonnegative_long(next("--snapshot-every"), "--snapshot-every");
      } else if (arg == "--fft") {
        fft_name = next("--fft");
      } else if (alouette::cli::try_parse_execution_flag(argc, argv, k, exec_opts)) {
        // handled by ExecutionOptions
      } else {
        throw std::invalid_argument("unknown argument '" + arg + "'");
      }
    }
    if (params_json.empty()) {
      throw std::invalid_argument("missing required --params <json>");
    }

    // Transform kind (docs/DESIGN_R2C.md D7/A5): explicit, default r2c. An
    // unknown value is refused before any grid or model is built.
    alouette::FftKind fft_kind = alouette::FftKind::R2C;
    if (fft_name == "c2c") {
      fft_kind = alouette::FftKind::C2C;
    } else if (fft_name != "r2c") {
      throw std::invalid_argument("unknown --fft value '" + fft_name +
                                  "' (expected c2c or r2c)");
    }

    runtime.start(argc, argv, exec_opts);

    RunConfig cfg = read_config(params_json);
    // The command line overrides the JSON's run keys.
    if (steps) cfg.steps = *steps;
    if (dt) cfg.dt = *dt;
    if (substeps) cfg.substeps = *substeps;
    if (out_dir) cfg.out = *out_dir;
    if (snap_every) cfg.snapshot_every = *snap_every;
    validate(cfg);

    // 2D by construction: Nz = 1, so the two-argument Field::host(i, j) is the
    // legal form the port's M-c scope names (docs/DESIGN_PORE_MIGRATION.md 11
    // item 4). A 3D run is M-d's, with its own design paragraph.
    alouette::SpectralGrid grid(cfg.nx, cfg.ny, 1, cfg.lx, cfg.ly, 1.0);
    alouette::PoreMigration model(cfg.params);
    alouette::StabilizedSemiImplicit solver(grid, model, cfg.dt, nullptr,
                                            fft_kind, exec_opts.execution,
                                            exec_opts.cuda_transport);
    const bool device = solver.execution() == alouette::ExecutionKind::Cuda;
    solver.set_substeps(cfg.substeps);
    // The affine (held-gradient) mode: a live imposed_gradient needs the
    // caller-owned geometry, because the physical temperature
    // Theta = T_periodic - imposed_gradient (y - Ly/2) cannot be formed from
    // the periodic field alone. The CLI owns the model, so it hands over its
    // own layout HERE, before the first step; each rank supplies its own
    // global y origin, so every rank evaluates the same physical coordinate.
    const bool affine_mode =
        cfg.params.evolve_temperature && cfg.params.imposed_gradient != 0.0;
    if (affine_mode) {
      alouette::PoreGeometryLayout geometry;
      geometry.origin_y = 0.0;
      geometry.dy = grid.dy;
      geometry.ly = grid.Ly;
      geometry.local_y0 = solver.local_y0();
      geometry.ny = solver.field(0).extent(1);
      model.set_geometry(geometry);
    }
    init_state(solver, model, cfg);

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    // Frame zero's constitutive consistency: every rank takes part (the
    // reduction is a collective), only rank 0 prints.
    const double departure = initial_departure(solver, model);
    if (rank == 0) {
      std::printf("alouette pore_migration_run: grid=%dx%d dt=%g steps=%ld "
                  "substeps=%d\n",
                  cfg.nx, cfg.ny, cfg.dt, cfg.steps, cfg.substeps);
      std::printf("  box             = %g x %g m\n", cfg.lx, cfg.ly);
      std::printf("  pore            = R=%g m at (%g, %g) m\n", cfg.radius,
                  cfg.center_x, cfg.center_y);
      std::printf("  interface       = eps=%g m, eps/dy=%.2f, eps/dx=%.2f\n",
                  model.params().thickness, model.params().thickness / grid.dy,
                  model.params().thickness / grid.dx);
      if (cfg.t_profile ==
          alouette::PoreMigration::TemperatureProfile::Sine) {
        std::printf(
            "  T profile       = %g K - (%g K) sin(2 pi (y - Ly/2)/Ly)\n",
            model.params().temp_ref,
            0.5 * model.params().grad_temp * cfg.ly / kPi);
      } else {
        std::printf(
            "  T profile       = ramp: %g K - %g K/m (y - Ly/2) across the "
            "pore\n                    pole-to-pole %.12g K over "
            "[Ly/2 - R, Ly/2 + R]\n",
            model.params().temp_ref, model.params().grad_temp,
            2.0 * cfg.radius * model.params().grad_temp);
      }
      if (affine_mode) {
        std::printf(
            "  held gradient   = E = (0, -%g, 0); Theta = T_periodic - %g "
            "(y - Ly/2)\n                    (affine mode: the T profile "
            "above is the PERIODIC part superposed on the\n                   "
            " held gradient; live thermodynamics at Theta)\n",
            model.params().imposed_gradient, model.params().imposed_gradient);
      }
      std::printf("  IC departure    = %.17g (max |psi - psi_eq| over the "
                  "initial state)\n",
                  departure);
    }

    // One series, every field and every derived field in one frame. The
    // derived keys are the model's (`psi`, `mu`, `rho_eq`, `chi`, `M_psi`);
    // `T` is already the real field 1, so it is not repeated as a derived one.
    // The views outlive the series: add_derived BORROWS them (Output.h).
    alouette::ConstFields derived_views;
    for (int a = 0; a < solver.n_fields(); ++a) {
      derived_views.push_back(std::cref(solver.field(a)));
    }
    alouette::OutputSeries series(cfg.out, kDefaultLabel,
                                  alouette::output_grid(solver.grid()),
                                  alouette::Runtime::mpi_comm());
    nlohmann::json run_context = {{"command", "pore_migration_run"},
        {"status", "configured"}, {"requested_steps", cfg.steps}, {"completed_steps", 0},
        {"output_directory", cfg.out}, {"snapshot_every", cfg.snapshot_every},
        {"initialization", {{"initializer", "pore_tanh_rho_equilibrium_v1"},
            {"radius", cfg.radius}, {"center_xy", {cfg.center_x, cfg.center_y}},
            {"profile_steepness", kProfileSteepness},
            {"temperature_profile", cfg.t_profile ==
                alouette::PoreMigration::TemperatureProfile::Sine ? "sine_v1" : "ramp_v1"},
            {"temp_ref", cfg.params.temp_ref}, {"grad_temp", cfg.params.grad_temp}}}};
    const std::string manifest_path = cfg.out + "/run_manifest.json";
    solver.write_run_manifest(manifest_path, run_context.dump());
    const bool writes_frames = cfg.snapshot_every > 0 && cfg.steps >= cfg.snapshot_every;
    if (!device || writes_frames) {
      series.add("phi", solver.field(0));
      series.add("T", solver.field(1));
      series.add("rho", solver.field(2));
      std::vector<alouette::Field<double>> host_state;
      alouette::ConstFields host_views;
      if (device) {
        const auto [nx, ny, nz] = solver.field(0).shape3();
        host_state.reserve(static_cast<std::size_t>(solver.n_fields()));
        host_views.reserve(static_cast<std::size_t>(solver.n_fields()));
        for (int a = 0; a < solver.n_fields(); ++a) {
          host_state.emplace_back("probe_state", nx, ny, nz);
          host_state.back().copy_from(solver.field(a));
          host_views.push_back(std::cref(host_state.back()));
        }
      }
      const alouette::ConstFields& probe_views = device ? host_views : derived_views;
      for (const char* derived : {"psi", "mu", "rho_eq", "chi", "M_psi", "Theta"}) {
        const alouette::Field<double>& f0 = solver.field(0);
        alouette::Field<double> probe(derived, f0.extent(0), f0.extent(1),
                                      f0.extent(2));
        // Ask the model first: a name it does not answer to must not become an
        // empty array in every frame.
        if (model.derived_field(derived, probe_views, probe)) {
          series.add_derived(derived, model, derived_views);
        }
      }
    }

    long completed_steps = 0;
    for (long n = 0; n < cfg.steps; ++n) {
      solver.step();
      ++completed_steps;
      if (cfg.snapshot_every > 0 && (n + 1) % cfg.snapshot_every == 0) {
        series.write(solver.time());
      }
    }

    // Report. Every collective here (lyapunov and the per-field means) runs on
    // ALL ranks; only the printing is rank-0 guarded (house rule 8).
    const double interface_energy = solver.lyapunov();
    // phi, T, rho, in the model's fixed field layout.
    std::vector<double> means(static_cast<std::size_t>(solver.n_fields()), 0.0);
    for (int a = 0; a < solver.n_fields(); ++a) {
      if (device) {
        means[a] = solver.state_diagnostics(a).mass / (cfg.lx * cfg.ly);
      } else {
        double local_sum = 0.0;
        const alouette::Field<double>& f = solver.field(a);
        for (int j = 0; j < f.extent(1); ++j)
          for (int i = 0; i < f.extent(0); ++i) local_sum += f.host(i, j);
        means[a] = global_sum(local_sum) /
                   (static_cast<double>(cfg.nx) * static_cast<double>(cfg.ny));
      }
    }

    // The pore's centroid, weight w = 1 - phi (the gas fraction). NODE
    // coordinates, `(x0 + i) dx` and `(y0 + j) dy`: the SAME convention
    // init_state lays the pore down with (and the example's pore_centroid).
    // The seam node of each periodic axis (global index 0) is weighted at
    // `L/2`, the composite-trapezoidal rule: weighting it at 0 alone biases
    // that axis's first moment by `-(L/2) w(0)`, which is the example's
    // measured 1.055e-6 relative drift. On the symmetric initial state the
    // rule returns the geometric centre exactly.
    double local_w = 0.0;
    double local_wx = 0.0;
    double local_wy = 0.0;
    {
      const alouette::Field<double>& phi = solver.field(0);
      const alouette::SpectralGrid& g = solver.grid();
      const int x0 = solver.local_x0();
      const int y0 = solver.local_y0();
      const int nx = phi.extent(0);
      const int ny = phi.extent(1);
      alouette::cli::with_host_values(phi, [&](std::span<const double> phi_vals) {
        for (int j = 0; j < ny; ++j) {
          const int gj = y0 + j;
          const double y =
              (gj == 0) ? 0.5 * g.Ly : static_cast<double>(gj) * g.dy;
          for (int i = 0; i < nx; ++i) {
            const int gi = x0 + i;
            const double x =
                (gi == 0) ? 0.5 * g.Lx : static_cast<double>(gi) * g.dx;
            const double phi_val =
                phi_vals[static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
                         static_cast<std::size_t>(i)];
            const double w = 1.0 - phi_val;
            local_w += w;
            local_wx += w * x;
            local_wy += w * y;
          }
        }
      });
    }
    const double pore_weight = global_sum(local_w);
    const double pore_x = global_sum(local_wx);
    const double pore_y = global_sum(local_wy);

    if (rank == 0) {
      std::printf("  t final        = %.12g s\n", solver.time());
      std::printf("  mean phi       = %.12g\n", means[0]);
      std::printf("  mean T         = %.12g K\n", means[1]);
      std::printf("  mean rho       = %.12g mol/m^3\n", means[2]);
      if (pore_weight > 0.0) {
        std::printf("  pore centroid  = (%.12g, %.12g) m\n",
                    pore_x / pore_weight, pore_y / pore_weight);
        std::printf("  pore fraction  = %.12g\n",
                    pore_weight / (static_cast<double>(cfg.nx) *
                                   static_cast<double>(cfg.ny)));
      } else {
        std::printf("  pore centroid  = undefined (an empty pore)\n");
      }
      std::printf("  F interface    = %.12g J/m (2D, per unit thickness)\n",
                  interface_energy);
      std::printf("  output         = %s\n", series.collector_path().c_str());
    }
    run_context["status"] = "completed";
    run_context["completed_steps"] = completed_steps;
    solver.write_run_manifest(manifest_path, run_context.dump());
  } catch (const std::invalid_argument& e) {
    // A config/usage error is exit 2, like the rest of the CLI, with the
    // usage text (main.cxx's own invalid_argument catch does the same).
    std::fprintf(stderr, "alouette pore_migration_run: %s\n", e.what());
    usage();
    rc = 2;
  } catch (const nlohmann::json::exception& e) {
    // A malformed value in the params JSON is the user's config, not a failed
    // run: the same exit 2 as an unknown key.
    std::fprintf(stderr, "alouette pore_migration_run: %s\n", e.what());
    rc = 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "alouette pore_migration_run: %s\n", e.what());
    rc = 1;
  }
  return rc;
}
