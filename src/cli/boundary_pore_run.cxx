// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file boundary_pore_run.cxx
 * \brief The `boundary_pore_run` CLI command for the mixed-boundary pore path.
 * \author Tommaso Barani
 */

#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Runtime.h"
#include "alouette/io/BoundaryPoreIO.h"
#include "alouette/io/Output.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/time/BoundaryPoreSolver.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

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
  double center_y_frac = 5.0 / 6.0;  // test5 geometry: centre_y = 250/300 Ly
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
  PoreMigrationParams params = PoreMigration::sloth_parameters();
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

PoreStats pore_stats(const BoundaryPoreSolver& solver, MPI_Comm comm) {
  const BoundaryGrid& g = solver.grid();
  double sy = 0.0, sw = 0.0, area = 0.0;
  const Field<double>& phi = solver.phi();
  for (int j = 0; j < g.local_ny(); ++j) {
    const double yy = g.y_center(g.local_y0() + j);
    for (int i = 0; i < g.nx(); ++i) {
      const double v = phi.host(i, j);
      const double w = std::max(0.5 - v, 0.0);
      sy += yy * w;
      sw += w;
      if (v < 0.5) area += g.cell_measure();
    }
  }
  double total[3] = {sy, sw, area};
  MPI_Allreduce(MPI_IN_PLACE, total, 3, MPI_DOUBLE, MPI_SUM, comm);
  PoreStats s;
  s.centroid_y = total[1] > 0.0 ? total[0] / total[1] : 0.0;
  s.weight = total[1];
  s.area = total[2];
  return s;
}

void usage() {
  std::fprintf(stderr,
               "usage: alouette boundary_pore_run [--nx N] [--ny N] [--lx m] "
               "[--ly m] [--x0 m] [--y0 m]\n"
               "          [--radius m] [--center-y-frac f] [--temp K] "
               "[--gradt K/m] [--steps N] [--dt s]\n"
               "          [--snapshot-every N] [--out dir] [--checkpoint f] "
               "[--checkpoint-every N] [--restart f]\n"
               "          [--max-iter N] [--rtol r] [--atol a] [--mobility m] "
               "[--thickness m]\n");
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
    else if (arg == "--mobility") c.params.mobility = parse_double(next(k, "--mobility"), "--mobility");
    else if (arg == "--thickness") c.params.thickness = parse_double(next(k, "--thickness"), "--thickness");
    else throw std::invalid_argument("unknown argument '" + arg + "'");
  }
  if (c.nx < 1 || c.ny < 1) throw std::invalid_argument("nx and ny must be positive");
  if (!(c.lx > 0.0) || !(c.ly > 0.0) || !std::isfinite(c.lx) || !std::isfinite(c.ly))
    throw std::invalid_argument("lx and ly must be positive and finite");
  if (!(c.radius > 0.0) || !std::isfinite(c.radius)) throw std::invalid_argument("radius must be positive and finite");
  if (!(c.dt > 0.0) || !std::isfinite(c.dt)) throw std::invalid_argument("dt must be positive and finite");
  if (c.steps < 0 || c.snapshot_every < 0 || c.checkpoint_every < 0)
    throw std::invalid_argument("steps/snapshot-every/checkpoint-every must be non-negative");
  if (c.max_iter < 1 || !(c.rtol >= 0.0) || !(c.atol > 0.0) ||
      !std::isfinite(c.stabilization) || c.stabilization < 0.0)
    throw std::invalid_argument("max-iter >= 1, rtol >= 0, atol > 0, stabilization >= 0 required");
  if (!(c.temp > 0.0) || !std::isfinite(c.temp) || !std::isfinite(c.gradt))
    throw std::invalid_argument("temp must be positive and gradt finite");
  return c;
}

}  // namespace

/**
 * \brief The `boundary_pore_run` command entry point (owns its Runtime).
 * \param argc Argument count.
 * \param argv Arguments; argv[1] is the command name.
 * \return 0 on success, 2 on usage/config error, 1 on a failed run.
 */
int boundary_pore_run_main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(alouette::Runtime::mpi_comm());
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  int rc = 0;
  try {
    const Config c = parse(argc, argv);
    BoundaryGrid grid(c.nx, c.ny, c.lx, c.ly, alouette::Runtime::mpi_comm(), c.x0, c.y0);
    PoreMigration model(c.params);
    BoundaryPoreStepParams sp;
    // New test5 loading convention: midpoint-referenced ends.
    sp.t_bottom = c.temp + c.gradt * c.ly / 2.0;
    sp.t_top = c.temp - c.gradt * c.ly / 2.0;
    sp.dt = c.dt;
    sp.max_iter = c.max_iter;
    sp.rtol = c.rtol;
    sp.atol = c.atol;
    sp.stabilization = c.stabilization;
    BoundaryPoreSolver solver(grid, model, sp);

    if (!c.restart.empty()) {
      load_boundary_pore_checkpoint(solver, c.restart, alouette::Runtime::mpi_comm());
    } else {
      const double cx = c.x0 + c.lx;  // half-pore on the reflecting right wall
      const double cy = c.y0 + c.center_y_frac * c.ly;
      const double eps = c.params.thickness;
      Field<double> phi("phi", c.nx, grid.local_ny()), T("T", c.nx, grid.local_ny()),
          psi("psi", c.nx, grid.local_ny());
      for (int j = 0; j < grid.local_ny(); ++j) {
        const int gj = grid.local_y0() + j;
        const double yy = grid.y_center(gj);
        const double tlin = c.temp - c.gradt * (yy - (c.y0 + 0.5 * c.ly));
        for (int i = 0; i < c.nx; ++i) {
          const double xx = grid.x_center(i);
          const double r = std::hypot(xx - cx, yy - cy);
          phi.host(i, j) = 0.5 + 0.5 * std::tanh((r - c.radius) / eps);
          T.host(i, j) = tlin;
          psi.host(i, j) = model.psi_eq(tlin);
        }
      }
      solver.set_initial_state(phi, T, psi);
    }

    OutputSeries out(c.out, "pore_bc", output_grid(grid), alouette::Runtime::mpi_comm());
    out.add("phi", solver.phi()).add("T", solver.temperature())
        .add("psi", solver.psi()).add("rho", solver.rho());
    out.write(solver.time());
    PoreStats initial = pore_stats(solver, comm);
    std::ofstream csv;
    if (rank == 0) {
      csv.open(c.out + "/diagnostics.csv", std::ios::out | std::ios::trunc);
      csv << "time,centroid_y,displacement_y,pore_area,pore_weight,phi_res,T_res,psi_res,latent_heat,heat_balance,potential_budget\n";
    }
    for (long k = 0; k < c.steps; ++k) {
      solver.step();
      if (c.snapshot_every > 0 && (k + 1) % c.snapshot_every == 0) out.write(solver.time());
      if (!c.checkpoint.empty() && c.checkpoint_every > 0 && (k + 1) % c.checkpoint_every == 0)
        save_boundary_pore_checkpoint(solver, c.checkpoint, alouette::Runtime::mpi_comm());
      const PoreStats st = pore_stats(solver, comm);
      if (rank == 0) {
        std::printf("boundary_pore t=%.6e phi_res=%.3e T_res=%.3e psi_res=%.3e latent=%.6e heatbal=%.3e potbudget=%.3e centroid_y=%.9e disp_y=%.6e area=%.6e\n",
                    solver.time(), solver.phi_residual(), solver.temperature_residual(),
                    solver.psi_residual(), solver.latent_heat_integral(),
                    solver.thermal_balance_error(), solver.potential_reservoir_budget(),
                    st.centroid_y, st.centroid_y - initial.centroid_y, st.area);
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
    if (c.snapshot_every == 0 && c.steps > 0) out.write(solver.time());
    if (!c.checkpoint.empty()) save_boundary_pore_checkpoint(solver, c.checkpoint, alouette::Runtime::mpi_comm());
    if (rank == 0) {
      std::printf("alouette boundary_pore_run: grid=%dx%d out=%s t=%.6e steps=%ld\n",
                  c.nx, c.ny, c.out.c_str(), solver.time(), c.steps);
    }
  } catch (const std::invalid_argument& e) {
    if (rank == 0) { std::fprintf(stderr, "alouette boundary_pore_run: %s\n", e.what()); usage(); }
    rc = 2;
  } catch (const std::exception& e) {
    if (rank == 0) std::fprintf(stderr, "alouette boundary_pore_run: %s\n", e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
