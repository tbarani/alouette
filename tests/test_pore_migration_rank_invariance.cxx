// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_pore_migration_rank_invariance.cxx
 * \brief The pore-migration rank-invariance trio: `pore_migration.rank_invariance_{1,2,4}`.
 * \author Tommaso Barani
 */
#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

// ---------------------------------------------------------------------------
// The M-b/M-c rank invariance, on a small MIGRATION problem (not a relaxation
// one), so the flux hook -- the only term in the model that is not pointwise --
// is exercised under every decomposition. The pinned problem is deliberately
// tiny (64^2, 20 steps) and fully non-dimensional; what it pins is that the
// decomposition changes nothing, so its state need not be physical.
//
// The fixture follows the fission_gas.rank_invariance pattern exactly: the np=1
// entry writes an HDF5 checkpoint (the GLOBAL fields, reassembled from slabs,
// which is the point: a file written on one rank must restart on another) plus
// a hexfloat Lyapunov line; the np=2/4 entries evolve the same problem, LOAD the
// anchor into a second solver on their own decomposition and memcmp the local
// slabs. The Lyapunov is the one non-bit comparison: it is an MPI_Allreduce, so
// its summation order changes with np, and it is checked at 1e-12 relative.
// ---------------------------------------------------------------------------
namespace {

/// Grid points along x (and y: the box is square).
constexpr int kN = 64;
/// Steps of the pinned problem.
constexpr int kSteps = 20;
/// Time step. `thickness = 0.5` puts omega at 24, so the explicit bound is
/// 2/(M 2 omega) = 4.2e-2: 1e-3 has two orders of margin.
constexpr double kDt = 1.0e-3;
constexpr double kTwoPi = 6.283185307179586476925286766559;
/// Interface width: eps/dx = 5.1 at 64^2, the design note's resolution floor.
constexpr double kThickness = 0.5;
/// Pore radius: the collar to the periodic image is Lx/2 - R = 1.64.
constexpr double kRadius = 1.5;
/// Half the imposed temperature contrast.
constexpr double kDeltaT = 0.1;
/// Number of fields (phi, T, rho).
constexpr int kFields = 3;

/**
 * \brief The pinned parameter set: the non-dimensional set, widened.
 *
 * `thickness` is the only change from `PoreMigration::nondim_parameters()`; it
 * is set so the interface resolves at 64^2. Repeating the set here (rather than
 * mutating the factory's return) means a change to the factory cannot silently
 * move the anchor.
 *
 * \return The parameters.
 */
alouette::PoreMigrationParams pinned_parameters() {
  alouette::PoreMigrationParams p = alouette::PoreMigration::nondim_parameters();
  p.thickness = kThickness;
  return p;
}

/**
 * \brief The deterministic initial condition, from the GLOBAL index.
 *
 * Never the local index: with a pencil decomposition each rank owns a different
 * slab, so a local-index formula would change the run with np -- the M2 lesson
 * that produces a self-consistent-looking wrong answer.
 *
 * \param model The model (for the constitutive callable).
 * \param phi The order parameter slab to fill.
 * \param temp The temperature slab to fill.
 * \param rho The concentration slab to fill.
 * \param grid The solver's authoritative grid (global origin and spacings).
 */
void init_ic(const alouette::PoreMigration& model, alouette::Field<double>& phi,
             alouette::Field<double>& temp, alouette::Field<double>& rho,
             const alouette::SpectralGrid& grid) {
  const double cx = 0.5 * grid.Lx;
  const double cy = 0.5 * grid.Ly;
  for (int j = 0; j < phi.extent(1); ++j) {
    const double y = static_cast<double>(grid.oy0 + j) * grid.dy;
    const double t0 =
        model.params().temp_ref -
        0.5 * kDeltaT * std::sin(kTwoPi * (y - 0.5 * grid.Ly) / grid.Ly);
    for (int i = 0; i < phi.extent(0); ++i) {
      const double x = static_cast<double>(grid.ox0 + i) * grid.dx;
      const double r = std::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy));
      const double profile =
          0.5 + 0.5 * std::tanh(2.0 * (r - kRadius) / kThickness);
      phi.host(i, j) = profile;
      temp.host(i, j) = t0;
      rho.host(i, j) = model.rho_eq(profile, t0);
    }
  }
}

/**
 * \brief Lay the pinned IC on a solver and evolve it.
 * \param solver The solver.
 * \param model The model (for `rho_eq`).
 */
void evolve(alouette::StabilizedSemiImplicit& solver,
            const alouette::PoreMigration& model) {
  init_ic(model, solver.field(0), solver.field(1), solver.field(2),
          solver.grid());
  for (int s = 0; s < kSteps; ++s) {
    solver.step();
  }
}

}  // namespace

/**
 * \brief The rank-invariance check entry point.
 * \param argc Argument count: `<dir>` and optionally `--anchor`.
 * \param argv `argv[1]` is the anchor directory, `argv[2]` optionally
 *             `--anchor`.
 * \return 0 when every check passed; 1 on a failure; 2 on a usage error.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  try {
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 2) {
      std::fprintf(
          stderr,
          "usage: test_pore_migration_rank_invariance <dir> [--anchor]\n");
      alouette::Runtime::finalize();
      return 2;
    }
    const std::filesystem::path dir(argv[1]);
    const bool anchor = argc >= 3 && std::string(argv[2]) == "--anchor";

    const alouette::PoreMigration model(pinned_parameters());
    const alouette::SpectralGrid grid(kN, kN, kTwoPi, kTwoPi);

    if (anchor) {
      if (size != 1) {
        throw std::runtime_error("the anchor is written at np = 1 only");
      }
      std::filesystem::create_directories(dir);
      alouette::StabilizedSemiImplicit solver(grid, model, kDt);
      evolve(solver, model);
      solver.save_checkpoint((dir / "anchor.h5").string());
      std::ofstream txt(dir / "anchor.txt");
      txt << "F " << std::hexfloat << solver.lyapunov() << std::endl;
      if (!txt) {
        throw std::runtime_error("cannot write anchor.txt");
      }
      std::printf("anchor written: %s (np=1, %d steps)\n",
                  (dir / "anchor.h5").string().c_str(), kSteps);
    } else {
      // The comparison entry. Evolve the pinned problem, then load the np=1
      // anchor into a second solver with the same model and grid; the load is
      // the gather, and the two solvers share this rank's decomposition, so
      // their local slabs compare with a memcmp.
      //
      // EVERY validation below runs through `core::collective_failure`
      // (AGENTS.md rule 9): a per-rank mismatch must not unwind THIS rank while
      // its peers walk into the next collective (`lyapunov()` is one), which was
      // the negative path's hang before this change. The failure flags reduce,
      // the FIRST failing rank's message is broadcast, and every rank throws the
      // byte-identical exception.
      void* const comm = alouette::Runtime::mpi_comm();
      alouette::StabilizedSemiImplicit evolved(grid, model, kDt);
      evolve(evolved, model);

      // Under r2c x is never split, so this rank's slab must span the whole
      // axis 0. A decomposition that split x would still "work" and would
      // silently not exercise the layout the rest of the suite assumes.
      {
        std::string message;
        for (int a = 0; a < kFields; ++a) {
          const int lx = evolved.field(a).extent(0);
          if (lx != kN) {
            message = "field " + std::to_string(a) +
                      " has local x extent " + std::to_string(lx) +
                      " at np=" + std::to_string(size) +
                      " (the x axis must never be split)";
            break;
          }
        }
        const std::string failure = alouette::core::collective_failure(
            message.empty(), message, comm);
        if (!failure.empty()) {
          throw std::runtime_error(failure);
        }
      }

      alouette::StabilizedSemiImplicit from_anchor(grid, model, kDt);
      from_anchor.load_checkpoint((dir / "anchor.h5").string());

      for (int a = 0; a < kFields; ++a) {
        const alouette::Field<double>& fa = evolved.field(a);
        const alouette::Field<double>& fb = from_anchor.field(a);
        const std::size_t bytes = static_cast<std::size_t>(fa.extent(0)) *
                                  static_cast<std::size_t>(fa.extent(1)) *
                                  static_cast<std::size_t>(fa.extent(2)) *
                                  sizeof(double);
        const bool local_ok =
            std::memcmp(fa.host_data(), fb.host_data(), bytes) == 0;
        const std::string message =
            local_ok ? std::string()
                     : "field " + std::to_string(a) +
                           " differs from the np=1 anchor (np=" +
                           std::to_string(size) + ")";
        const std::string failure =
            alouette::core::collective_failure(local_ok, message, comm);
        if (!failure.empty()) {
          throw std::runtime_error(failure);
        }
      }

      // The one non-bit comparison: lyapunov() is an MPI_Allreduce whose
      // summation order changes with np. It must be reached by EVERY rank (it
      // is a collective), so the anchor file is read on every rank and the
      // comparison's verdict is reduced like the memcmp's.
      double anchor_f = 0.0;
      alouette::core::collective_guard(
          comm, "the anchor report", [&] {
            std::ifstream txt(dir / "anchor.txt");
            std::string label;
            std::string token;
            txt >> label >> token;
            if (label != "F") {
              throw std::runtime_error("malformed anchor.txt");
            }
            // strtod parses C99 hexfloats; stream extraction of %a is not
            // portable.
            anchor_f = std::strtod(token.c_str(), nullptr);
            if (!std::isfinite(anchor_f)) {
              throw std::runtime_error("anchor.txt carries a non-finite F");
            }
          });
      const double f = evolved.lyapunov();
      const double scale = std::max(std::abs(anchor_f), 1e-280);
      const bool same =
          std::isfinite(f) && std::abs(f - anchor_f) <= 1e-12 * scale;
      const std::string message =
          same ? std::string()
               : "lyapunov differs from the anchor beyond 1e-12 relative (np=" +
                     std::to_string(size) + ")";
      const std::string failure =
          alouette::core::collective_failure(same, message, comm);
      if (!failure.empty()) {
        throw std::runtime_error(failure);
      }
      std::printf("GOLD pore_migration.rank_lyapunov np=%d computed=%a "
                  "anchor=%a\n",
                  size, f, anchor_f);
      std::printf("PASS: pore_migration.rank_invariance_%d (fields bit-exact "
                  "against the anchor)\n",
                  size);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_pore_migration_rank_invariance: %s\n", e.what());
    alouette::Runtime::finalize();
    return 1;
  }
  alouette::Runtime::finalize();
  return 0;
}
