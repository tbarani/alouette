// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file boundary_pore_run.cxx
 * \brief The `boundary_pore_run` CLI command for the mixed-boundary pore path.
 * \author Tommaso Barani
 */

#include "Arguments.h"
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"
#include "../core/MpiComm.h"
#include "alouette/io/BoundaryPoreIO.h"
#include "alouette/io/Output.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/time/BoundaryPoreInitialization.h"
#include "alouette/time/BoundaryPoreSolver.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <nlohmann/json.hpp>

#include <mpi.h>

namespace {

using alouette::core::BoundaryGrid;
using alouette::load_boundary_pore_checkpoint;
using alouette::save_boundary_pore_checkpoint;
using alouette::Field;
using alouette::PoreMigration;
using alouette::PoreMigrationParams;
using alouette::OutputSeries;
using alouette::output_grid;
using alouette::time::BoundaryPoreInitialization;
using alouette::time::BoundaryPoreInitialConditions;
using alouette::time::BoundaryPoreSolver;
using alouette::time::BoundaryPoreStepParams;

constexpr double kPi = 3.141592653589793238462643383279502884;

struct Config {
  int nx = 40;
  int ny = 80;
  double lx = 2.0e-5;
  double ly = 4.0e-5;
  double x0 = 0.0;
  double y0 = 0.0;
  double radius = 1.0e-5;
  // Centre the small demonstration pore so it does not intersect a reservoir.
  // The larger test5 candidate explicitly selects centre_y/Ly = 5/6.
  double center_y_frac = 0.5;
  // 1.0 is the reference's right-wall half-pore symmetry reduction; a value
  // below 1 places a FULL pore inside the box (used for the doubled-x check).
  double center_x_frac = 1.0;
  double temp = 2000.0;
  double gradt = 1.0e5;
  long steps = 2;
  double dt = 1.0e-9;
  long snapshot_every = 1;
  std::string out = "out_boundary_pore";
  std::string checkpoint;
  long checkpoint_every = 0;
  std::string restart;
  int max_iter = 2000;
  double rtol = 1e-12;
  double atol = 1e-12;
  double stabilization = 0.0;
  alouette::time::PotentialTheta potential_theta =
      alouette::time::PotentialTheta::Lagged;
  PoreMigrationParams params = PoreMigration::sloth_parameters();
  alouette::time::BoundaryPoreStepParams joint;
  bool prepare_heat = false;
  BoundaryPoreInitialization initialization = BoundaryPoreInitialization::Analytic;
  bool initialization_frames = false;
  bool mobility_set = false;
  bool density_set = false;
  bool profile = false;
  alouette::cli::ExecutionOptions exec;
};

long parse_long(const std::string& text, const char* flag) {
  errno = 0;
  char* end = nullptr;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (text.empty() || end == text.c_str() || *end != '\0' || errno == ERANGE) {
    throw std::invalid_argument(std::string(flag) +
                                ": expected an integer, got '" + text + "'");
  }
  return value;
}

int parse_int(const std::string& text, const char* flag) {
  const long v = parse_long(text, flag);
  if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(std::string(flag) + ": outside the int range");
  }
  return static_cast<int>(v);
}

double parse_double(const std::string& text, const char* flag) {
  errno = 0;
  char* end = nullptr;
  const double value = std::strtod(text.c_str(), &end);
  if (text.empty() || end == text.c_str() || *end != '\0' || errno == ERANGE) {
    throw std::invalid_argument(std::string(flag) +
                                ": expected a number, got '" + text + "'");
  }
  return value;
}

/// Global pore observables by volume-weighted reductions (no field gather).
struct PoreStats {
  double centroid_y = 0.0;  ///< y centroid of the diffuse pore weight.
  double area = 0.0;        ///< cells with phi < 0.5, times the cell measure.
  double weight = 0.0;      ///< total diffuse pore weight sum max(0.5-phi,0).
};

PoreStats pore_stats(const BoundaryGrid& g, const Field<double>& phi, MPI_Comm comm) {
  double sy = 0.0, sw = 0.0, area = 0.0;
  const int nx = g.nx();
  const int ny = g.local_ny();
  alouette::cli::with_host_values(phi, [&](std::span<const double> phi_vals) {
    for (int j = 0; j < ny; ++j) {
      const double yy = g.y_center(g.local_y0() + j);
      for (int i = 0; i < nx; ++i) {
        const double v =
            phi_vals[static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
                     static_cast<std::size_t>(i)];
        const double w = std::max(0.5 - v, 0.0);
        sy += yy * w;
        sw += w;
        if (v < 0.5) area += g.cell_measure();
      }
    }
  });
  double total[3] = {sy, sw, area};
  MPI_Allreduce(MPI_IN_PLACE, total, 3, MPI_DOUBLE, MPI_SUM, comm);
  PoreStats s;
  s.centroid_y = total[1] > 0.0 ? total[0] / total[1] : 0.0;
  s.weight = total[1];
  s.area = total[2];
  return s;
}

PoreStats solver_pore_stats(const BoundaryPoreSolver& solver, MPI_Comm comm) {
  if (solver.execution() == alouette::ExecutionKind::Cuda) {
    const std::array<double, 4> moments = solver.pore_moments();
    PoreStats s;
    s.weight = moments[0];
    s.centroid_y = moments[0] > 0.0 ? moments[2] / moments[0] : 0.0;
    s.area = moments[3];
    return s;
  }
  return pore_stats(solver.grid(), solver.phi(), comm);
}

nlohmann::json initialize_or_restart(const Config& c, BoundaryPoreSolver& solver,
                                    MPI_Comm comm) {
  const auto& grid = solver.grid();
  nlohmann::json stages = nlohmann::json::array();
  nlohmann::json heat = nullptr;
  nlohmann::json geometry = nullptr;
  if (!c.restart.empty()) {
    load_boundary_pore_checkpoint(solver, c.restart, grid.communicator());
  } else {
    const BoundaryPoreInitialConditions initial{
        c.initialization, c.x0 + c.center_x_frac * c.lx,
        c.y0 + c.center_y_frac * c.ly, c.radius, c.temp, c.gradt, c.prepare_heat};
    geometry = {{"center_x", initial.center_x}, {"center_y", initial.center_y},
                {"radius", initial.radius}, {"thickness", c.params.thickness},
                {"midpoint_temperature", initial.temperature}, {"gradient", initial.gradient}};
    const auto observe = [&](const char* name, const Field<double>& phi,
                             const Field<double>& T, const Field<double>& psi) {
      nlohmann::json stage = {{"name", name}};
      if (c.initialization_frames) {
        const auto stats = pore_stats(grid, phi, comm);
        double departure = 0.0;
        alouette::cli::with_host_values(psi, [&](std::span<const double> psi_vals) {
          alouette::cli::with_host_values(T, [&](std::span<const double> T_vals) {
            for (std::size_t i = 0; i < psi.size(); ++i)
              departure = std::max(departure, std::abs(psi_vals[i] -
                                  solver.model().psi_eq(T_vals[i])));
          });
        });
        MPI_Allreduce(MPI_IN_PLACE, &departure, 1, MPI_DOUBLE, MPI_MAX, comm);
        stage.update({{"thresholded_area", stats.area},
                      {"diffuse_centroid_y", stats.centroid_y},
                      {"max_psi_departure", departure}});
        OutputSeries out(c.out, name, output_grid(grid), grid.communicator());
        out.add("phi", phi).add("T", T).add("psi", psi);
        out.write(0.0);
      }
      stages.push_back(std::move(stage));
    };
    const auto prepared = initialize_boundary_pore(solver, initial, observe);
    if (prepared)
      heat = {{"iterations", prepared->iterations}, {"residual", prepared->residual},
              {"bottom_flux", prepared->bottom_flux}, {"top_flux", prepared->top_flux},
              {"max_iter", c.max_iter}, {"rtol", c.rtol}, {"atol", c.atol}};
  }
  return {{"mode", !c.restart.empty() ? "restart" : c.prepare_heat ? "analytic+steady-heat" : "analytic"},
          {"checkpoint", c.restart}, {"time", solver.time()}, {"phase_iterations", 0},
          {"geometry", geometry}, {"stages", stages}, {"steady_heat", heat}};
}

/// Difference of two cumulative profiles, for one-step reporting.
alouette::time::BoundaryPoreProfile profile_delta(
    const alouette::time::BoundaryPoreProfile& after,
    const alouette::time::BoundaryPoreProfile& before) {
  alouette::time::BoundaryPoreProfile d;
  d.steps = after.steps - before.steps;
  d.step_total = after.step_total - before.step_total;
  d.entry = after.entry - before.entry;
  d.initial_residual = after.initial_residual - before.initial_residual;
  d.linearize = after.linearize - before.linearize;
  d.krylov = after.krylov - before.krylov;
  d.line_search = after.line_search - before.line_search;
  d.heat = after.heat - before.heat;
  d.reconstruction = after.reconstruction - before.reconstruction;
  d.budgets = after.budgets - before.budgets;
  d.commit = after.commit - before.commit;
  d.newton_iterations = after.newton_iterations - before.newton_iterations;
  d.krylov_iterations = after.krylov_iterations - before.krylov_iterations;
  d.residual_evaluations = after.residual_evaluations - before.residual_evaluations;
  d.jacobian_actions = after.jacobian_actions - before.jacobian_actions;
  d.preconditioner_applications =
      after.preconditioner_applications - before.preconditioner_applications;
  d.schur_iterations = after.schur_iterations - before.schur_iterations;
  d.schur_cap_hits = after.schur_cap_hits - before.schur_cap_hits;
  d.heat_iterations = after.heat_iterations - before.heat_iterations;
  d.heat_setup_count = after.heat_setup_count - before.heat_setup_count;
  d.line_search_evaluations =
      after.line_search_evaluations - before.line_search_evaluations;
  d.halo_exchanges = after.halo_exchanges - before.halo_exchanges;
  d.fgmres_restarts = after.fgmres_restarts - before.fgmres_restarts;
  d.fgmres_true_residual_checks =
      after.fgmres_true_residual_checks - before.fgmres_true_residual_checks;
  return d;
}

void usage(FILE* stream = stderr) {
  std::fprintf(stream,
               "usage: alouette boundary_pore_run [--nx N] [--ny N] [--lx m] "
               "[--ly m] [--x0 m] [--y0 m]\n"
               "          [--radius m] [--center-y-frac f] [--center-x-frac f] [--temp K] "
               "[--gradt K/m] [--steps N] [--dt s]\n"
               "          [--snapshot-every N] [--out dir] [--checkpoint f] "
               "[--checkpoint-every N] [--restart f]\n"
               "          [--max-iter N] [--rtol r] [--atol a] [--mobility m] "
               "[--thickness m] [--stabilization 1/s] "
                "[--potential-theta lagged|trial]\n"
                 "          [--scheme lagged-v1|joint-test6] [--rhos-tilde mol/m3] [--prepare-heat 0|1]\n"
                 "          [--initialization analytic|test5-precalc] [--initialization-frames 0|1]\n"
                "          [--newton-max-iter N] [--newton-rtol r] [--newton-atol a]\n"
                "          [--krylov-max-iter N] [--krylov-restart N] [--krylov-rtol r]\n"
                "          [--fgmres-cgs2 0|1]                    (P8 opt-in; default 0)\n"
                "          [--line-search-max-backtracks N] [--profile 0|1]\n"
                "          [--schur-max-iter N] [--schur-rtol r]   (P9 opt-in; defaults 100, 1e-2)\n"
                "          [--schur-pc jacobi|spectral]           (P9 opt-in; default jacobi)\n"
                "          [--execution host|cuda]                (default host; CUDA %s, requires joint-test6)\n"
                "          [--cuda-transport staged|aware]        (CUDA MPI buffers, default staged)\n"
                "          [--cuda-share-device]                  (allow shared GPUs for correctness tests)\n",
               alouette::cuda_execution_compiled() ? "compiled" : "not compiled");
}

Config parse(int argc, char** argv) {
  Config c;
  auto next = [&](int& k, const char* name) -> std::string {
    if (k + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + name);
    return argv[++k];
  };
  for (int k = 2; k < argc; ++k) {
    const std::string arg = argv[k];
    if (arg == "--nx") c.nx = parse_int(next(k, "--nx"), "--nx");
    else if (arg == "--ny") c.ny = parse_int(next(k, "--ny"), "--ny");
    else if (arg == "--lx") c.lx = parse_double(next(k, "--lx"), "--lx");
    else if (arg == "--ly") c.ly = parse_double(next(k, "--ly"), "--ly");
    else if (arg == "--x0") c.x0 = parse_double(next(k, "--x0"), "--x0");
    else if (arg == "--y0") c.y0 = parse_double(next(k, "--y0"), "--y0");
    else if (arg == "--radius") c.radius = parse_double(next(k, "--radius"), "--radius");
    else if (arg == "--center-y-frac") c.center_y_frac = parse_double(next(k, "--center-y-frac"), "--center-y-frac");
    else if (arg == "--center-x-frac") c.center_x_frac = parse_double(next(k, "--center-x-frac"), "--center-x-frac");
    else if (arg == "--temp") c.temp = parse_double(next(k, "--temp"), "--temp");
    else if (arg == "--gradt") c.gradt = parse_double(next(k, "--gradt"), "--gradt");
    else if (arg == "--steps") c.steps = parse_long(next(k, "--steps"), "--steps");
    else if (arg == "--dt") c.dt = parse_double(next(k, "--dt"), "--dt");
    else if (arg == "--snapshot-every") c.snapshot_every = parse_long(next(k, "--snapshot-every"), "--snapshot-every");
    else if (arg == "--out") c.out = next(k, "--out");
    else if (arg == "--checkpoint") c.checkpoint = next(k, "--checkpoint");
    else if (arg == "--checkpoint-every") c.checkpoint_every = parse_long(next(k, "--checkpoint-every"), "--checkpoint-every");
    else if (arg == "--restart") c.restart = next(k, "--restart");
    else if (arg == "--max-iter") c.max_iter = parse_int(next(k, "--max-iter"), "--max-iter");
    else if (arg == "--rtol") c.rtol = parse_double(next(k, "--rtol"), "--rtol");
    else if (arg == "--atol") c.atol = parse_double(next(k, "--atol"), "--atol");
    else if (arg == "--stabilization") c.stabilization = parse_double(next(k, "--stabilization"), "--stabilization");
    else if (arg == "--potential-theta") {
      const std::string v = next(k, "--potential-theta");
      if (v == "lagged") c.potential_theta = alouette::time::PotentialTheta::Lagged;
      else if (v == "trial") c.potential_theta = alouette::time::PotentialTheta::Trial;
      else throw std::invalid_argument("--potential-theta: expected 'lagged' or 'trial', got '" + v + "'");
    }
    else if (arg == "--scheme") {
      const auto v=next(k,"--scheme");
      if (v=="joint-test6") c.joint.scheme=alouette::time::BoundaryPoreScheme::JointTest6;
      else if (v=="lagged-v1") c.joint.scheme=alouette::time::BoundaryPoreScheme::LaggedV1;
      else throw std::invalid_argument("--scheme: expected lagged-v1 or joint-test6");
    }
    else if (arg == "--rhos-tilde") { c.params.rhos_tilde=parse_double(next(k,"--rhos-tilde"),"--rhos-tilde");c.density_set=true; }
    else if (arg == "--initialization") {
      const auto v = next(k, "--initialization");
      if (v == "analytic") c.initialization = BoundaryPoreInitialization::Analytic;
      else if (v == "test5-precalc") c.initialization = BoundaryPoreInitialization::Test5Precalc;
      else throw std::invalid_argument("--initialization: expected analytic or test5-precalc");
    }
    else if (arg == "--initialization-frames") {
      const auto v = next(k, "--initialization-frames");
      if (v != "0" && v != "1") throw std::invalid_argument("--initialization-frames: expected 0 or 1");
      c.initialization_frames = v == "1";
    }
    else if (arg == "--prepare-heat") {
      const auto v=next(k,"--prepare-heat");
      if (v!="0" && v!="1") throw std::invalid_argument("--prepare-heat: expected 0 or 1");
      c.prepare_heat=v=="1";
    }
    else if (arg == "--profile") {
      const auto v=next(k,"--profile");
      if (v!="0" && v!="1") throw std::invalid_argument("--profile: expected 0 or 1");
      c.profile=v=="1";
    }
    else if (arg == "--newton-max-iter") c.joint.newton_max_iter=parse_int(next(k,"--newton-max-iter"),"--newton-max-iter");
    else if (arg == "--newton-rtol") c.joint.newton_rtol=parse_double(next(k,"--newton-rtol"),"--newton-rtol");
    else if (arg == "--newton-atol") c.joint.newton_atol=parse_double(next(k,"--newton-atol"),"--newton-atol");
    else if (arg == "--krylov-max-iter") c.joint.krylov_max_iter=parse_int(next(k,"--krylov-max-iter"),"--krylov-max-iter");
    else if (arg == "--krylov-restart") c.joint.krylov_restart=parse_int(next(k,"--krylov-restart"),"--krylov-restart");
    else if (arg == "--krylov-rtol") c.joint.krylov_rtol=parse_double(next(k,"--krylov-rtol"),"--krylov-rtol");
    else if (arg == "--fgmres-cgs2") {
      const auto v=next(k,"--fgmres-cgs2");
      if (v!="0" && v!="1") throw std::invalid_argument("--fgmres-cgs2: expected 0 or 1");
      c.joint.fgmres_cgs2=(v=="1");
    }
    else if (arg == "--line-search-max-backtracks") c.joint.line_search_max_backtracks=parse_int(next(k,"--line-search-max-backtracks"),"--line-search-max-backtracks");
    else if (arg == "--schur-max-iter") c.joint.schur_max_iter=parse_int(next(k,"--schur-max-iter"),"--schur-max-iter");
    else if (arg == "--schur-rtol") c.joint.schur_rtol=parse_double(next(k,"--schur-rtol"),"--schur-rtol");
    else if (arg == "--schur-pc") {
      const auto v=next(k,"--schur-pc");
      if (v=="jacobi") c.joint.schur_pc=alouette::time::SchurPreconditioner::Jacobi;
      else if (v=="spectral") c.joint.schur_pc=alouette::time::SchurPreconditioner::Spectral;
      else throw std::invalid_argument("--schur-pc: expected jacobi or spectral, got '" + v + "'");
    }
    else if (arg == "--mobility") { c.params.mobility = parse_double(next(k, "--mobility"), "--mobility");c.mobility_set=true; }
    else if (arg == "--thickness") c.params.thickness = parse_double(next(k, "--thickness"), "--thickness");
    else if (alouette::cli::try_parse_execution_flag(argc, argv, k, c.exec)) {}
    else throw std::invalid_argument("unknown argument '" + arg + "'");
  }
  alouette::cli::validate_execution_options(c.exec);
  if (c.exec.execution == alouette::ExecutionKind::Cuda) {
    if (c.joint.scheme != alouette::time::BoundaryPoreScheme::JointTest6)
      throw std::invalid_argument("--execution cuda requires --scheme joint-test6");
    if (c.exec.cuda_transport != alouette::CudaTransport::Staged)
      throw std::invalid_argument("boundary_pore_run does not support --cuda-transport aware (use staged)");
  }
  if (c.nx < 1 || c.ny < 1) throw std::invalid_argument("nx and ny must be positive");
  if (!(c.lx > 0.0) || !(c.ly > 0.0) || !std::isfinite(c.lx) || !std::isfinite(c.ly))
    throw std::invalid_argument("lx and ly must be positive and finite");
  if (!(c.radius > 0.0) || !std::isfinite(c.radius)) throw std::invalid_argument("radius must be positive and finite");
  if (!std::isfinite(c.center_y_frac) || c.center_y_frac <= 0.0 || c.center_y_frac >= 1.0)
    throw std::invalid_argument("center-y-frac must be finite and strictly between 0 and 1");
  if (!std::isfinite(c.center_x_frac) || c.center_x_frac <= 0.0 || c.center_x_frac > 1.0)
    throw std::invalid_argument("center-x-frac must be finite, > 0 and <= 1");
  const double x_clear = (c.center_x_frac == 1.0)
                             ? c.lx
                             : c.lx * std::min(c.center_x_frac, 1.0 - c.center_x_frac);
  if (c.radius >= x_clear ||
      c.radius >= c.ly * std::min(c.center_y_frac, 1.0 - c.center_y_frac))
    throw std::invalid_argument("pore must fit between the side walls and the temperature reservoirs");
  if (!(c.dt > 0.0) || !std::isfinite(c.dt)) throw std::invalid_argument("dt must be positive and finite");
  if (c.steps < 0 || c.snapshot_every < 0 || c.checkpoint_every < 0)
    throw std::invalid_argument("steps/snapshot-every/checkpoint-every must be non-negative");
  if (c.max_iter < 1 || !(c.rtol >= 0.0) || !(c.atol > 0.0) ||
      !std::isfinite(c.stabilization) || c.stabilization < 0.0)
    throw std::invalid_argument("max-iter >= 1, rtol >= 0, atol > 0, stabilization >= 0 required");
  if (c.initialization == BoundaryPoreInitialization::Test5Precalc)
    throw std::invalid_argument("test5-precalc is unavailable pending the W01 reference fixture");
  if (!(c.temp > 0.0) || !std::isfinite(c.temp) || !std::isfinite(c.gradt))
    throw std::invalid_argument("temp must be positive and gradt finite");
  if (c.joint.scheme==alouette::time::BoundaryPoreScheme::JointTest6) {
    if (!c.density_set) c.params.rhos_tilde=c.params.rhos;
    if (!c.mobility_set) {
      const PoreMigration base(c.params);
      c.params.mobility=c.params.diffusivity_vapor/1.5/(c.params.thickness*c.params.thickness)/
          base.a_vap(c.params.temp_ref)/c.params.rhos/c.params.rhos_tilde;
    }
  } else if (c.prepare_heat) throw std::invalid_argument("--prepare-heat requires joint-test6");
  return c;
}

}  // namespace

/** \brief Print command help without initializing the runtime. */
void boundary_pore_run_help() { usage(stdout); }

/**
 * \brief The `boundary_pore_run` command entry point (owns its Runtime).
 * \param argc Argument count.
 * \param argv Arguments; argv[1] is the command name.
 * \return 0 on success, 2 on usage/config error, 1 on a failed run.
 */
int boundary_pore_run_main(int argc, char** argv) {
  int rc = 0;
  alouette::cli::CliRuntime runtime("boundary_pore_run");
  auto current_rank = [] {
    int mpi_up = 0, mpi_done = 0, rank = 0;
    MPI_Initialized(&mpi_up);
    MPI_Finalized(&mpi_done);
    if (mpi_up && !mpi_done) MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    return rank;
  };
  try {
    runtime.start_mpi(argc, argv);
    const Config c = parse(argc, argv);
    runtime.start(argc, argv, c.exec);
    MPI_Comm comm = alouette::core::to_mpi_comm(alouette::Runtime::mpi_comm());
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    BoundaryGrid grid(c.nx, c.ny, c.lx, c.ly, alouette::Runtime::mpi_comm(), c.x0, c.y0);
    PoreMigration model(c.params);
    BoundaryPoreStepParams sp=c.joint;
    // New test5 loading convention: midpoint-referenced ends.
    sp.t_bottom = c.temp + c.gradt * c.ly / 2.0;
    sp.t_top = c.temp - c.gradt * c.ly / 2.0;
    sp.dt = c.dt;
    sp.max_iter = c.max_iter;
    sp.rtol = c.rtol;
    sp.atol = c.atol;
    sp.stabilization = c.stabilization;
    sp.potential_theta = c.potential_theta;
    BoundaryPoreSolver solver(grid, model, sp, c.exec.execution);

    const auto initial_report = initialize_or_restart(c, solver, comm);

    OutputSeries out(c.out, "pore_bc", output_grid(grid), alouette::Runtime::mpi_comm());
    out.add("phi", solver.phi()).add("T", solver.temperature())
        .add("psi", solver.psi()).add("rho", solver.rho());
    out.write(solver.time());
    alouette::core::collective_guard(grid.communicator(), "boundary pore initialization report", [&] {
      if (rank != 0) return;
      const auto path = c.out + "/initialization.json";
      std::ofstream file(path);
      file << initial_report.dump(2) << '\n';
      file.close();
      if (!file) throw std::runtime_error("cannot write " + path);
    });
    if (sp.scheme==alouette::time::BoundaryPoreScheme::JointTest6) {
      bool ok=true;
      if (rank==0) {
        nlohmann::json manifest={
          {"scheme","joint-test6-v1"},{"scope","alouette-only; no reference run or physical validation"},
          {"execution", c.exec.execution == alouette::ExecutionKind::Cuda ? "cuda" : "host"},
          {"nx",c.nx},{"ny",c.ny},{"lx",c.lx},{"ly",c.ly},{"radius",c.radius},
          {"center_y_frac",c.center_y_frac},{"center_x_frac",c.center_x_frac},{"dt",c.dt},{"steps",c.steps},
          {"rhos",c.params.rhos},{"rhos_tilde",c.params.rhos_tilde},{"mobility",c.params.mobility},
          {"thickness",c.params.thickness},{"t_bottom",sp.t_bottom},{"t_top",sp.t_top},
           {"prepare_heat",c.prepare_heat},{"restart",c.restart},
           {"fgmres_cgs2",sp.fgmres_cgs2},
          {"fingerprint",alouette::boundary_pore_checkpoint_identity(solver)}};
        manifest["arguments"]=nlohmann::json::array();
        for (int a=0;a<argc;++a) manifest["arguments"].push_back(argv[a]);
        int size=0;MPI_Comm_size(comm,&size);manifest["mpi_ranks"]=size;
        const auto* omp=std::getenv("OMP_NUM_THREADS");
        manifest["OMP_NUM_THREADS"]=omp?omp:"unset";
        std::ofstream file(c.out+"/run_manifest.json");file<<manifest.dump(2)<<'\n';file.close();ok=bool(file);
        std::printf("joint-test6 rhos_tilde=%.17g mobility=%.17g ranks=%d OMP_NUM_THREADS=%s\n",
                     c.params.rhos_tilde,c.params.mobility,size,omp?omp:"unset");
      }
      const auto why=alouette::core::collective_failure(ok,"cannot write run_manifest.json",grid.communicator());
      if (!why.empty()) throw std::runtime_error(why);
    }
    const PoreStats initial = solver_pore_stats(solver, comm);
    std::ofstream csv;
    if (rank == 0) {
      csv.open(c.out + "/diagnostics.csv", std::ios::out | std::ios::trunc);
      csv << std::setprecision(std::numeric_limits<double>::max_digits10);
      csv << "time,centroid_y,displacement_y,pore_area,pore_weight,phi_res,T_res,psi_res,latent_heat,heat_balance,potential_budget\n";
    }
    const auto check_csv = [&] {
      const std::string refusal = alouette::core::collective_failure(
          rank != 0 || static_cast<bool>(csv),
          "cannot write " + c.out + "/diagnostics.csv", alouette::Runtime::mpi_comm());
      if (!refusal.empty()) throw std::runtime_error(refusal);
    };
    check_csv();
    for (long k = 0; k < c.steps; ++k) {
      const auto profile_before = solver.profile();
      const double start=MPI_Wtime();
      solver.step();
      double elapsed=MPI_Wtime()-start,wall=0;
      MPI_Allreduce(&elapsed,&wall,1,MPI_DOUBLE,MPI_MAX,comm);
      if (c.snapshot_every > 0 && (k + 1) % c.snapshot_every == 0) out.write(solver.time());
      if (!c.checkpoint.empty() && c.checkpoint_every > 0 && (k + 1) % c.checkpoint_every == 0)
        save_boundary_pore_checkpoint(solver, c.checkpoint, alouette::Runtime::mpi_comm());
      const PoreStats st = solver_pore_stats(solver, comm);
      if (rank == 0) {
        std::printf("boundary_pore t=%.6e phi_res=%.3e T_res=%.3e psi_res=%.3e latent=%.6e heatbal=%.3e potbudget=%.3e centroid_y=%.9e disp_y=%.6e area=%.6e\n",
                    solver.time(), solver.phi_residual(), solver.temperature_residual(),
                    solver.psi_residual(), solver.latent_heat_integral(),
                    solver.thermal_balance_error(), solver.potential_reservoir_budget(),
                    st.centroid_y, st.centroid_y - initial.centroid_y, st.area);
        if (sp.scheme==alouette::time::BoundaryPoreScheme::JointTest6)
          std::printf("joint Newton=%d FGMRES=%d step_wall=%.6f\n",
                      solver.newton_iterations(),solver.krylov_iterations(),wall);
        if (c.profile && sp.scheme==alouette::time::BoundaryPoreScheme::JointTest6) {
          const auto d = profile_delta(solver.profile(), profile_before);
          std::printf(
              "profile step=%.6f entry=%.6f init=%.6f lin=%.6f krylov=%.6f "
              "line=%.6f heat=%.6f rho=%.6f budget=%.6f commit=%.6f "
              "newton=%zu krylov_it=%zu residual=%zu jac=%zu precond=%zu "
              "schur=%zu schur_cap=%zu heat_it=%zu heat_setup=%zu "
              "line_evals=%zu halos=%zu restarts=%zu true_res=%zu\n",
              d.step_total, d.entry, d.initial_residual, d.linearize, d.krylov,
              d.line_search, d.heat, d.reconstruction, d.budgets, d.commit,
              d.newton_iterations, d.krylov_iterations, d.residual_evaluations,
              d.jacobian_actions, d.preconditioner_applications, d.schur_iterations,
              d.schur_cap_hits, d.heat_iterations, d.heat_setup_count,
              d.line_search_evaluations, d.halo_exchanges, d.fgmres_restarts,
              d.fgmres_true_residual_checks);
        }
        std::fflush(stdout);
        if (csv) {
          csv << solver.time() << ',' << st.centroid_y << ','
              << st.centroid_y - initial.centroid_y << ',' << st.area << ','
              << st.weight << ',' << solver.phi_residual() << ','
              << solver.temperature_residual() << ',' << solver.psi_residual()
              << ',' << solver.latent_heat_integral() << ','
              << solver.thermal_balance_error() << ','
              << solver.potential_reservoir_budget() << '\n';
        }
      }
    }
    if (rank == 0) csv.flush();
    check_csv();
    if (c.snapshot_every == 0 && c.steps > 0) out.write(solver.time());
    if (!c.checkpoint.empty()) save_boundary_pore_checkpoint(solver, c.checkpoint, alouette::Runtime::mpi_comm());
    if (c.profile && sp.scheme==alouette::time::BoundaryPoreScheme::JointTest6 && rank == 0) {
      const auto& p = solver.profile();
      const double steps = static_cast<double>(p.steps);
      const double inv = steps > 0.0 ? 1.0 / steps : 0.0;
      std::printf(
          "profile_total steps=%zu avg_step=%.6f entry=%.6f init=%.6f lin=%.6f "
          "krylov=%.6f line=%.6f heat=%.6f rho=%.6f budget=%.6f commit=%.6f "
          "newton=%zu krylov_it=%zu residual=%zu jac=%zu precond=%zu "
          "schur=%zu schur_cap=%zu heat_it=%zu heat_setup=%zu "
          "line_evals=%zu halos=%zu restarts=%zu true_res=%zu\n",
          p.steps, p.step_total * inv, p.entry * inv, p.initial_residual * inv,
          p.linearize * inv, p.krylov * inv, p.line_search * inv, p.heat * inv,
          p.reconstruction * inv, p.budgets * inv, p.commit * inv,
          p.newton_iterations, p.krylov_iterations, p.residual_evaluations,
          p.jacobian_actions, p.preconditioner_applications, p.schur_iterations,
          p.schur_cap_hits, p.heat_iterations, p.heat_setup_count,
          p.line_search_evaluations, p.halo_exchanges, p.fgmres_restarts,
          p.fgmres_true_residual_checks);
    }
    if (rank == 0) {
      std::printf("alouette boundary_pore_run: grid=%dx%d out=%s t=%.6e steps=%ld\n",
                  c.nx, c.ny, c.out.c_str(), solver.time(), c.steps);
    }
  } catch (const std::invalid_argument& e) {
    if (current_rank() == 0) { std::fprintf(stderr, "alouette boundary_pore_run: %s\n", e.what()); usage(); }
    rc = 2;
  } catch (const std::exception& e) {
    if (current_rank() == 0) std::fprintf(stderr, "alouette boundary_pore_run: %s\n", e.what());
    rc = 1;
  }
  return rc;
}
