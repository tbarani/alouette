// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file parallel_output.cxx
 * \brief Example 07: running under mpirun -- decomposition-safe initial
 *        conditions, collective calls, and the .pvti mosaic.
 * \author Tommaso Barani
 *
 * WHAT THIS SHOWS
 * ---------------
 * The same seven steps as example 01, with the three rules that only bite
 * under mpirun:
 *
 *   1. THE INITIAL CONDITION IS A FUNCTION OF THE GLOBAL CELL INDEX. Each rank
 *      owns a different slab, so a local-index-only coordinate gives every
 *      rank the same wave and the run silently changes with np. Here the IC is
 *      an analytic wave evaluated at (x0 + i) * dx -- run np = 1 and np = 4 and
 *      the final F must agree.
 *
 *   2. EVERY COLLECTIVE CALL IS CALLED BY EVERY RANK. lyapunov(), write() and
 *      save_checkpoint() reduce or communicate across ranks; calling one
 *      inside `if (rank == 0)` deadlocks. In this file the collectives are
 *      called first and the printf is guarded afterwards -- that is the shape
 *      to copy.
 *
 *   3. THE WRITER PICKS .vti vs .pvti BY ITSELF. One rank -> one .vti per
 *      frame; more ranks -> a .pvti mosaic plus per-rank piece files. Nothing
 *      in this file branches on np for that.
 *
 * RUN IT
 * ------
 *   # serial reference
 *   ./build/examples/parallel_output out_parallel_np1 600
 *   # the same run on 4 ranks (OMP_NUM_THREADS=1: see below)
 *   OMP_NUM_THREADS=1 mpirun -np 4 ./build/examples/parallel_output out_parallel_np4 600
 *
 *   # check the output with the REAL VTK reader, not a text scan:
 *   ./scripts/verify_vti.sh out_parallel_np4
 *
 * The final F must be identical across np (to roundoff). If it is not, the
 * first suspect is the initial condition, not the FFT.
 *
 * RANK CEILING: in 2D the decomposition needs np <= min(Nx, Ny) = 128 here.
 * Beyond that the backend refuses (docs/HEFFTE_LIMITATION.md), and a run with
 * a TWO-axis decomposition cannot be written to .pvti yet (the writer throws
 * rather than emitting a mosaic with a hole).
 *
 * OMP_NUM_THREADS=1 is not optional on a small box: Kokkos' OpenMP backend
 * otherwise runs `nproc` threads in EVERY rank, so -np 4 puts 32 threads on 8
 * cores and the run thrashes instead of scaling.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_spinodal_ch.h"
#include "support.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

namespace {

constexpr int kN = 128;      ///< Cells per axis.
constexpr double kL = 64.0;  ///< Domain [0, 64)^2.
constexpr double kDt = 0.05; ///< Time step.
constexpr long kSnapEvery = 30;  ///< Steps between frames.

/// The IC: a deterministic two-mode wave, no noise, so np = 1 and np = 4 start
/// from bit-identical states. Both modes are inside the spinodal band of the
/// declared model (k < sqrt(1/(2 kappa)) = 2 for kappa = 0.125).
constexpr double kA1 = 0.25;
constexpr double kA2 = 0.25;

}  // namespace

/**
 * \brief Fill the initial condition from GLOBAL coordinates.
 *
 * This is the rank-safety lesson in five lines: the loops run over the LOCAL
 * extents, while the wave is evaluated at the GLOBAL position (x0 + i) * dx.
 * Drop the offsets and the run becomes np-dependent without any error message.
 *
 * \param s The solver, already constructed.
 */
void init_wave(alouette::StabilizedSemiImplicit& s) {
  const alouette::SpectralGrid& g = s.grid();
  const int x0 = s.local_x0();
  const int y0 = s.local_y0();
  alouette::Field<double>& f = s.field(0);
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double x = (x0 + i) * g.dx;
      const double y = (y0 + j) * g.dy;
      f.host(i, j) = kA1 * std::cos(2.0 * M_PI * x / g.Lx) *
                         std::cos(2.0 * M_PI * y / g.Ly) +
                     kA2 * std::cos(4.0 * M_PI * x / g.Lx) *
                         std::cos(4.0 * M_PI * y / g.Ly);
    }
  }
}

/**
 * \brief Example 07 entry point.
 * \param argc Argument count; forwarded to alouette::Runtime::init.
 * \param argv Argument vector; argv[1] = output directory, argv[2] = steps.
 * \return 0 on success, 1 if the run threw.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  const std::string out_dir = (argc > 1) ? argv[1] : "out_parallel";
  const long steps = (argc > 2) ? std::atol(argv[2]) : 600;

  int rc = 0;
  try {
    // ---- 1. model ----------------------------------------------------------
    alouette::generated::FreeEnergy_spinodal_ch model;

    // ---- 2. grid -----------------------------------------------------------
    alouette::SpectralGrid2D grid(kN, kN, kL, kL);

    // ---- 3. solver ---------------------------------------------------------
    alouette::StabilizedSemiImplicit solver(grid, model, kDt);

    // Every rank reports its own slab once. This is the ONE place where
    // per-rank output is the point: it makes the decomposition visible.
    {
      int rank = 0;
      int np = 1;
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
      MPI_Comm_size(MPI_COMM_WORLD, &np);
      const alouette::Field<double>& f = solver.field(0);
      std::printf(
          "  rank %d/%d: slab = [%d..%d] x [%d..%d] (local %dx%d)\n", rank,
          np, solver.local_x0(), solver.local_x0() + f.extent(0) - 1,
          solver.local_y0(), solver.local_y0() + f.extent(1) - 1, f.extent(0),
          f.extent(1));
    }

    // ---- 4. initial state --------------------------------------------------
    init_wave(solver);

    // ---- 5. output ---------------------------------------------------------
    alouette::OutputSeries out(out_dir, "parallel",
                               alouette::output_grid(solver.grid()),
                               alouette::Runtime::mpi_comm());
    out.add("phi", solver.field(0));

    const double F0 = solver.lyapunov();  // collective
    if (alouette_examples::is_rank0()) {
      std::printf("parallel_output: %dx%d, L=%g, dt=%g, steps=%ld\n", kN, kN,
                  kL, kDt, steps);
      std::printf("  F(0) = %.12g\n", F0);
    }

    // ---- 6. time loop ------------------------------------------------------
    for (long n = 0; n < steps; ++n) {
      solver.step();
      if ((n + 1) % kSnapEvery == 0) {
        out.write(solver.time());  // collective: EVERY rank calls it
      }
    }

    // ---- 7. final report ---------------------------------------------------
    const double F1 = solver.lyapunov();  // collective
    const double mean = alouette_examples::global_mean(solver.field(0),
                                                       solver.grid());
    if (alouette_examples::is_rank0()) {
      std::printf("  F(%ld) = %.12g  (compare across np: must agree)\n", steps,
                  F1);
      std::printf("  mean phi = %.12g  (conserved)\n", mean);
      std::printf("  wrote %d frames + %s\n", out.frame_count(),
                  out.collector_path().c_str());
      std::printf("  verify with:  ./scripts/verify_vti.sh %s\n",
                  out_dir.c_str());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "parallel_output: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
