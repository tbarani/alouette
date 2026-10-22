// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_communicator_isolation.cxx
 * \brief S0 gate: a solver built on MPI_COMM_SELF is isolated from every other
 *        rank, under a deliberately ASYMMETRIC workload.
 * \author Tommaso Barani
 *
 * WHY THIS GATE EXISTS. The SLOTH coupling runs one serial micro cell per
 * macro rank (docs/DESIGN_SLOTH_COUPLING.md sections 2.2 and 3.9), so the
 * micro solver takes its own communicator. Before the S0 plumb the phase-field
 * solver hardwired Runtime::mpi_comm() -- MPI_COMM_WORLD -- for its FFT
 * backend, its lyapunov reductions and both checkpoint paths.
 *
 * THE ASYMMETRY IS THE TEETH. Rank 0 owns THREE micro solvers on a 64^2 grid
 * and advances them 3000, 3000 and 1500 steps; rank 1 owns ONE solver on a
 * 48^2 grid and advances it 1800 steps, calling lyapunov() a different number
 * of times. A world-communicator solver cannot survive this: the 2-rank
 * heFFTe plan decomposes each cell over both ranks (the local slab is then
 * N x N/2, which assertion 1 below rejects), and each solver's reductions
 * interleave with the other rank's differently sized cells -- a mismatched
 * collective, the measured F07 hang class, or silently corrupted data. With
 * per-solver MPI_COMM_SELF every cell is one rank: the slab IS the cell and
 * every reduction is rank-local. Against pre-plumb code this gate therefore
 * deadlocks or fails; it cannot pass by symmetry.
 *
 * THE REFERENCE IS ANALYTIC, NOT A SECOND RUN OF THE SAME SOLVER. Each case
 * seeds ONE small-amplitude Fourier mode on a uniform background and the
 * measured growth is compared against the linear-theory rate
 *
 *   sigma(k) = -M k^2 (f''(phi0) + kappa k^2),   f''(0) = -1, M = 1,
 *
 * with L = 2*pi so the mode index m IS k: sigma = m^2 (1 - kappa m^2). That
 * is the same dispersion relation and the same 2% tolerance shape as
 * tests/test_ch_spinodal_decomposition.cxx (the peak, m = 2, is sigma = 2 --
 * the "spinodal.peak_rate_sigma ... reference=2" sample in AGENTS.md).
 *
 * The final block also round-trips a checkpoint on a SELF-comm solver:
 * save, perturb every field, load, and require the fields back byte for byte
 * and the clock restored. Both the write and the read are collectives over
 * the solver's own communicator, so this exercises the checkpoint half of the
 * plumb on a communicator that is not the world.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_spinodal_ch.h"

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gold.h"

namespace {

constexpr int kN0 = 64;    ///< Rank 0's cell (the m1 gate's resolution).
constexpr int kN1 = 48;    ///< Rank 1's cell: a DIFFERENT size on purpose.
constexpr double kPi = 3.14159265358979323846;
/// The cell period. L = 2*pi makes the seeded mode index equal the wavenumber.
constexpr double kL = 2.0 * kPi;
constexpr double kEps = 1e-4;    ///< Small amplitude: the linear regime.
constexpr double kDt = 1e-4;     ///< The m1 gate's step.
constexpr double kKappa = 0.125; ///< free_energies/spinodal_ch.json.
/// The m1 gate's tolerance on a measured growth rate (2%).
constexpr double kRateTol = 0.02;
/// Rank 0: three solvers, three (mode, steps) pairs -- different lengths.
constexpr int kModes0[3] = {1, 2, 2};
constexpr int kSteps0[3] = {3000, 3000, 1500};
/// Rank 1: one solver, a different grid, a different step count.
constexpr int kMode1 = 2;
constexpr int kSteps1 = 1800;
/// Rank 1 calls lyapunov() every kLyapunovEvery steps (rank 0 only at the end):
/// the two ranks' collective call COUNTS differ as well as their cells.
constexpr int kLyapunovEvery1 = 600;
/// The perturbation applied between save and load; it must be visible.
constexpr double kPerturbation = 0.5;

int world_rank() {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  return rank;
}

int world_size() {
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  return size;
}

void require(bool value, const char* what) {
  if (!value) {
    throw std::runtime_error(what);
  }
}

/// sigma(k) = -M k^2 (f'' + kappa k^2) at phi0 = 0 (f'' = -1), M = 1.
double analytic_rate(int mode) {
  const double k2 = static_cast<double>(mode) * static_cast<double>(mode);
  return k2 * (1.0 - kKappa * k2);
}

/**
 * \brief The amplitude of the x-mode of a y-uniform field on the WHOLE cell.
 *
 * Valid here because a SELF-communicator solver holds the entire cell (the
 * assertion in run_case pins that). Same projection as the m1 gate.
 *
 * \param f    The field (local slab == whole cell).
 * \param n    Cell extent along both axes.
 * \param mode Mode index to project onto.
 * \return The cosine coefficient of that mode.
 */
double mode_amplitude(const alouette::Field<double>& f, int n, int mode) {
  double sum = 0.0;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      const double x = static_cast<double>(i) * (kL / static_cast<double>(n));
      sum += f.host(i, j) * std::cos(mode * 2.0 * kPi * x / kL);
    }
  }
  return 2.0 * sum / (static_cast<double>(n) * static_cast<double>(n));
}

/**
 * \brief Seed one mode in a SELF-comm solver, advance it, and measure sigma.
 *
 * \param model          The Cahn-Hilliard model (outlives the solver).
 * \param grid           The cell, copied by the solver.
 * \param self_comm      MPI_COMM_SELF as the house's opaque `void*`.
 * \param mode           Mode index to seed and measure.
 * \param steps          Number of step() calls.
 * \param lyapunov_every Call lyapunov() every this many steps; 0 means only at
 *                       the end. The count differs per rank on purpose.
 * \return The solver (owned by the caller), with `sigma` written by reference.
 */
std::unique_ptr<alouette::StabilizedSemiImplicit> run_case(
    const alouette::Model& model, const alouette::SpectralGrid2D& grid,
    void* self_comm, int rank, int mode, int steps, int lyapunov_every,
    double& sigma) {
  const int n = grid.Nx;
  auto solver =
      std::make_unique<alouette::StabilizedSemiImplicit>(grid, model, kDt,
                                                         self_comm);

  // THE PLUMB'S FIRST ASSERTION. A SELF-communicator solver must NOT decompose
  // the cell: it holds all n x n cells and one z-plane. With the historical
  // world communicator a 2-rank run would hand this rank n x n/2 here, so the
  // gate fails loudly instead of relying on a later hang.
  alouette::Field<double>& phi = solver->field(0);
  require(phi.extent(0) == n && phi.extent(1) == n && phi.extent(2) == 1,
          "a MPI_COMM_SELF solver was handed a decomposed slab");
  require(solver->local_x0() == 0 && solver->local_y0() == 0,
          "a MPI_COMM_SELF solver has a non-zero pencil origin");

  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      const double x = static_cast<double>(i) * grid.dx;
      phi.host(i, j) = kEps * std::cos(static_cast<double>(mode) * x);
    }
  }

  for (int step = 0; step < steps; ++step) {
    solver->step();
    if (lyapunov_every > 0 && (step + 1) % lyapunov_every == 0) {
      const double f = solver->lyapunov();
      std::printf("  rank %d: lyapunov t=%.4f F=%.12g\n", rank, solver->time(),
                  f);
    }
  }

  const double amplitude = mode_amplitude(phi, n, mode);
  require(amplitude > 0.0, "the seeded mode decayed to a non-positive value");
  sigma = std::log(amplitude / kEps) / (static_cast<double>(steps) * kDt);
  return solver;
}

/// Byte-exact copy of one field's (whole-cell) storage.
std::vector<double> slab_copy(const alouette::Field<double>& f) {
  const std::size_t cells = static_cast<std::size_t>(f.extent(0)) *
                            static_cast<std::size_t>(f.extent(1)) *
                            static_cast<std::size_t>(f.extent(2));
  std::vector<double> slab(cells);
  if (cells > 0) {
    std::memcpy(slab.data(), f.host_data(), cells * sizeof(double));
  }
  return slab;
}

/**
 * \brief save -> perturb -> load on a SELF-comm solver; fields and clock back.
 *
 * The write and the read are collectives over the solver's communicator, so
 * this is the checkpoint half of the plumb on a non-world communicator. The
 * file name carries the world rank: each rank's SELF handle writes its own
 * file, and a shared name would let them clobber each other -- which is
 * itself part of what "isolated" means.
 *
 * \param solver The solver to round-trip (already advanced).
 * \param path   Per-rank checkpoint path.
 * \return 0 when the reload is byte-exact and the clock is restored.
 */
int checkpoint_round_trip(alouette::StabilizedSemiImplicit& solver,
                          const std::string& path) {
  const int nf = solver.n_fields();
  std::vector<std::vector<double>> saved;
  saved.reserve(static_cast<std::size_t>(nf));
  for (int a = 0; a < nf; ++a) {
    saved.push_back(slab_copy(solver.field(a)));
  }
  const double saved_time = solver.time();
  solver.save_checkpoint(path);

  // Perturb every cell of every field; the load must undo ALL of it.
  long long perturbed = 0;
  for (int a = 0; a < nf; ++a) {
    alouette::Field<double>& f = solver.field(a);
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = 0; i < f.extent(0); ++i) {
        f.host(i, j) += kPerturbation;
      }
    }
    const std::vector<double> now = slab_copy(f);
    for (std::size_t c = 0; c < now.size(); ++c) {
      if (now[c] != saved[static_cast<std::size_t>(a)][c]) {
        ++perturbed;
      }
    }
  }
  require(perturbed > 0, "the perturbation before the reload was not visible");

  solver.load_checkpoint(path);

  long long differing = 0;
  for (int a = 0; a < nf; ++a) {
    const std::vector<double> now = slab_copy(solver.field(a));
    require(now.size() == saved[static_cast<std::size_t>(a)].size(),
            "the reloaded slab changed shape");
    for (std::size_t c = 0; c < now.size(); ++c) {
      if (now[c] != saved[static_cast<std::size_t>(a)][c]) {
        ++differing;
      }
    }
  }
  const bool clock_ok = (solver.time() == saved_time);

  int rc = 0;
  rc |= gold::check_abs("comm_isolation.checkpoint_bytes", 
                        static_cast<double>(differing), 0.0, 0.0);
  rc |= gold::check_abs("comm_isolation.checkpoint_time",
                        solver.time(), saved_time, 0.0);
  if (differing != 0 || !clock_ok) {
    std::fprintf(stderr,
                 "FAIL: the SELF-comm checkpoint round trip changed %lld bytes "
                 "(clock restored: %s)\n",
                 differing, clock_ok ? "yes" : "no");
    rc |= 1;
  }
  return rc;
}

/// One rank's asymmetric workload. Throws only through `require`.
int run_rank(int rank, void* self_comm, const alouette::Model& model) {
  int rc = 0;
  if (rank == 0) {
    alouette::SpectralGrid2D grid(kN0, kN0, kL, kL);
    std::vector<std::unique_ptr<alouette::StabilizedSemiImplicit>> solvers;
    std::vector<double> rates;
    for (int which = 0; which < 3; ++which) {
      double sigma = 0.0;
      solvers.push_back(run_case(model, grid, self_comm, rank, kModes0[which],
                                 kSteps0[which], 0, sigma));
      rates.push_back(sigma);
    }
    // One lyapunov per solver, AFTER the evolution: three calls in total.
    for (auto& s : solvers) {
      const double f = s->lyapunov();
      std::printf("  rank 0: lyapunov t=%.4f F=%.12g\n", s->time(), f);
    }
    for (int which = 0; which < 3; ++which) {
      const double analytic = analytic_rate(kModes0[which]);
      const double rel = std::abs(rates[which] - analytic) / std::abs(analytic);
      const std::string name =
          "comm_isolation.rank0_case" + std::to_string(which) + "_sigma";
      rc |= gold::check(name.c_str(), rates[which], analytic, kRateTol);
      if (rel > kRateTol) {
        std::fprintf(stderr,
                     "FAIL: rank 0 case %d (mode %d): sigma %.12g vs analytic "
                     "%.12g (rel %.3e)\n",
                     which, kModes0[which], rates[which], analytic, rel);
        rc |= 1;
      }
    }
  } else {
    alouette::SpectralGrid2D grid(kN1, kN1, kL, kL);
    double sigma = 0.0;
    auto solver = run_case(model, grid, self_comm, rank, kMode1, kSteps1,
                           kLyapunovEvery1, sigma);
    // A fourth call, so even the end-of-run point differs from rank 0's.
    const double f = solver->lyapunov();
    std::printf("  rank 1: lyapunov t=%.4f F=%.12g\n", solver->time(), f);

    const double analytic = analytic_rate(kMode1);
    const double rel = std::abs(sigma - analytic) / std::abs(analytic);
    rc |= gold::check("comm_isolation.rank1_sigma", sigma, analytic, kRateTol);
    if (rel > kRateTol) {
      std::fprintf(stderr,
                   "FAIL: rank 1 (mode %d): sigma %.12g vs analytic %.12g "
                   "(rel %.3e)\n",
                   kMode1, sigma, analytic, rel);
      rc |= 1;
    }

    const std::string path =
        "comm_isolation_r" + std::to_string(rank) + ".h5";
    rc |= checkpoint_round_trip(*solver, path);
    std::printf("  rank 1: checkpoint round trip on MPI_COMM_SELF -> %s\n",
                path.c_str());
  }
  return rc;
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any rank's checks failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  int local_rc = 0;
  if (world_size() != 2) {
    if (world_rank() == 0) {
      std::fprintf(stderr,
                   "FAIL: this gate needs exactly 2 ranks (got %d); the "
                   "asymmetry is the point\n",
                   world_size());
    }
    local_rc = 1;
  } else {
    // The model's parameter set is the spinodal JSON's; it is only READ here,
    // so one instance can serve every solver on this rank.
    alouette::generated::FreeEnergy_spinodal_ch model;
    // The documented MPI_Comm <-> void* boundary (the ThermalCell/FftBackend
    // convention): this is the one sanctioned reinterpret_cast in the test.
    void* self_comm = reinterpret_cast<void*>(MPI_COMM_SELF);

    try {
      local_rc = run_rank(world_rank(), self_comm, model);
    } catch (const std::exception& e) {
      // Do NOT let an assertion failure skip the world reduction: the peer
      // must reach it too, or a clean FAIL becomes a hang.
      std::fprintf(stderr, "FAIL: rank %d: %s\n", world_rank(), e.what());
      local_rc = 1;
    }
  }

  int rc = 0;
  MPI_Allreduce(&local_rc, &rc, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (world_rank() == 0) {
    if (rc == 0) {
      std::printf(
          "PASS: communicator isolation (3+1 asymmetric SELF-comm solvers, "
          "analytic growth rates within 2%%, SELF-comm checkpoint byte-exact)\n");
    } else {
      std::fprintf(stderr, "FAIL: communicator isolation\n");
    }
  }

  alouette::Runtime::finalize();
  return rc;
}
