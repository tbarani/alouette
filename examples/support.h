// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file support.h
 * \brief Shared helpers for the examples: decomposition-safe noise, global
 *        reductions, rank-0 printing.
 * \author Tommaso Barani
 *
 * WHY THIS FILE EXISTS. Three things in a phase-field driver are easy to get
 * wrong in a way that produces PLAUSIBLE output rather than a crash, and every
 * example would otherwise repeat the same subtle code:
 *
 *   1. An initial condition must be a function of the GLOBAL cell index.
 *      Under a pencil decomposition each rank owns a different slab, so an IC
 *      built from local indices hands every rank the same field and the run
 *      silently changes with np. `noise_at` and `fill_noise` below are
 *      functions of the global index for exactly that reason.
 *
 *   2. Every diagnostic that sums or maximises over the grid must be a GLOBAL
 *      reduction. A per-rank sum is a wrong number that looks like a right
 *      one. `global_mean` and `global_max_abs` reduce with MPI_Allreduce over
 *      the whole grid.
 *
 *   3. Anything printed once must be printed by one rank, or the output is
 *      duplicated np times. `is_rank0` is the guard.
 *
 * This header is NOT part of the alouette library (it lives outside
 * include/alouette/) and a real application is expected to write its own
 * version: what matters is the pattern, and each helper documents the trap it
 * exists to avoid. All helpers are inline, so the examples stay single-file
 * apart from this include.
 *
 * The examples run on MPI_COMM_WORLD, which is exactly what
 * `alouette::Runtime::mpi_comm()` returns; a driver that runs the solver on a
 * sub-communicator would thread that communicator through instead.
 */
#pragma once

#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace alouette_examples {

/**
 * \brief Deterministic pseudo-random value in [-1, 1) at a GLOBAL 2D index.
 *
 * A hash of the index, not a sequential generator: a generator walked over the
 * local slab would produce a different sequence on every rank, so the IC -- and
 * therefore the whole run -- would depend on np. This is the same pattern the
 * CLI uses (`noise_at` in src/cli/main.cxx).
 *
 * \param i    Global index along the fast axis.
 * \param j    Global index along the middle axis.
 * \param seed Seed, so two fields or two runs can differ.
 * \return A value in [-1, 1), identical on every rank for the same index.
 */
inline double noise_at(int i, int j, unsigned seed) {
  unsigned int h = 0x9E3779B9u ^ (seed * 0x85EBCA6Bu);
  h ^= static_cast<unsigned int>(i) * 0x85EBCA6Bu;
  h ^= static_cast<unsigned int>(j) * 0xC2B2AE35u;
  h *= 0x27D4EB2Fu;
  h ^= h >> 15;
  return -1.0 + 2.0 * (static_cast<double>(h & 0xFFFFFFu) / 16777216.0);
}

/**
 * \brief Deterministic pseudo-random value in [-1, 1) at a GLOBAL 3D index.
 * \param i    Global index along the fast axis.
 * \param j    Global index along the middle axis.
 * \param k    Global index along the slow axis.
 * \param seed Seed, so two fields or two runs can differ.
 * \return A value in [-1, 1), identical on every rank for the same index.
 */
inline double noise_at(int i, int j, int k, unsigned seed) {
  unsigned int h = 0x9E3779B9u ^ (seed * 0x85EBCA6Bu);
  h ^= static_cast<unsigned int>(i) * 0x85EBCA6Bu;
  h ^= static_cast<unsigned int>(j) * 0xC2B2AE35u;
  h ^= static_cast<unsigned int>(k) * 0x9E3779B1u;
  h *= 0x27D4EB2Fu;
  h ^= h >> 15;
  return -1.0 + 2.0 * (static_cast<double>(h & 0xFFFFFFu) / 16777216.0);
}

/**
 * \brief Fill a 2D field with `mean + amplitude * noise` over THIS rank's slab.
 *
 * The loops run over the field's LOCAL extents (the solver's own slab) while
 * the noise is evaluated at the GLOBAL index, which is the whole point: the
 * result is independent of the decomposition.
 *
 * \param f         The field to fill; must be 2D (Nz == 1), so `host(i, j)` is
 *                  valid rather than throwing.
 * \param x0        Global index of this rank's local i = 0
 *                  (`solver.local_x0()`).
 * \param y0        Global index of this rank's local j = 0
 *                  (`solver.local_y0()`).
 * \param mean      Mean of the field.
 * \param amplitude Amplitude of the noise around `mean`.
 * \param seed      Seed for the hash; pass a different one per field.
 */
inline void fill_noise(alouette::Field<double>& f, int x0, int y0, double mean,
                       double amplitude, unsigned seed) {
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      f.host(i, j) = mean + amplitude * noise_at(x0 + i, y0 + j, seed);
    }
  }
}

/**
 * \brief Fill a 3D field with `mean + amplitude * noise` over THIS rank's slab.
 *
 * The 3D counterpart of fill_noise(): local extents, global coordinates,
 * including the slow axis.
 *
 * \param f         The field to fill; 3D (Nz > 1) or a single plane.
 * \param x0        Global index of this rank's local i = 0.
 * \param y0        Global index of this rank's local j = 0.
 * \param z0        Global index of this rank's local k = 0.
 * \param mean      Mean of the field.
 * \param amplitude Amplitude of the noise around `mean`.
 * \param seed      Seed for the hash; pass a different one per field.
 */
inline void fill_noise_3d(alouette::Field<double>& f, int x0, int y0, int z0,
                          double mean, double amplitude, unsigned seed) {
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        f.host(i, j, k) =
            mean + amplitude * noise_at(x0 + i, y0 + j, z0 + k, seed);
      }
    }
  }
}

/**
 * \brief Mean of a field over the WHOLE grid.
 *
 * The local sum runs over this rank's slab, then one MPI_Allreduce makes it
 * global, and the division uses the GLOBAL cell count from the grid. Dividing
 * a global sum by a LOCAL count (or skipping the reduction) is the classic
 * distributed-diagnostic bug: the number is wrong and nothing complains.
 *
 * COLLECTIVE: every rank must call it.
 *
 * \param f The field, this rank's slab.
 * \param g The GLOBAL grid (the solver's grid()).
 * \return The mean over all Nx*Ny*Nz cells, identical on every rank.
 */
inline double global_mean(const alouette::Field<double>& f,
                          const alouette::SpectralGrid& g) {
  double local = 0.0;
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        local += f.host(i, j, k);
      }
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  const double cells = static_cast<double>(g.Nx) * static_cast<double>(g.Ny) *
                       static_cast<double>(g.Nz);
  return total / cells;
}

/**
 * \brief Largest absolute value of a field over the WHOLE grid.
 *
 * A useful "how far has the pattern developed" diagnostic: for a double well
 * it grows from the noise amplitude towards 1 as the phases separate.
 *
 * COLLECTIVE: every rank must call it.
 *
 * \param f The field, this rank's slab.
 * \return max |f| over all cells, identical on every rank.
 */
inline double global_max_abs(const alouette::Field<double>& f) {
  double local = 0.0;
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        local = std::max(local, std::abs(f.host(i, j, k)));
      }
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return total;
}

/**
 * \brief Smallest and largest value of a field over the WHOLE grid.
 *
 * The thermal example needs both ends of the temperature range; two local
 * extremes, two reductions, one call.
 *
 * COLLECTIVE: every rank must call it.
 *
 * \param f  The field, this rank's slab.
 * \param lo Output: the global minimum, valid on every rank.
 * \param hi Output: the global maximum, valid on every rank.
 */
inline void global_min_max(const alouette::Field<double>& f, double& lo,
                           double& hi) {
  double lmin = std::numeric_limits<double>::infinity();
  double lmax = -std::numeric_limits<double>::infinity();
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double v = f.host(i, j, k);
        lmin = std::min(lmin, v);
        lmax = std::max(lmax, v);
      }
    }
  }
  double gmin = 0.0;
  double gmax = 0.0;
  MPI_Allreduce(&lmin, &gmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&lmax, &gmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  lo = gmin;
  hi = gmax;
}

/**
 * \brief Whether this process is rank 0 of MPI_COMM_WORLD.
 *
 * Guard every `printf` that reports a GLOBAL quantity with this, or the same
 * numbers appear np times. Collective calls (write, lyapunov, checkpoint) must
 * stay OUTSIDE the guard: every rank has to call them.
 *
 * \return True on rank 0.
 */
inline bool is_rank0() {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  return rank == 0;
}

/**
 * \brief Create a periodic `FieldState` matched to heFFTe's pencil slab.
 *
 * Queries `make_heffte_backend` for the exact local extents and global origin
 * used by `SpectralEvolutionProblem` and `HomogenizationProblem`, so multi-rank
 * runs agree automatically without hard-coding decomposition logic in examples.
 *
 * \param grid      Global periodic spectral grid.
 * \param execution Target execution space (`Host` by default).
 * \param fft       Transform kind (`R2C` by default, or `C2C`).
 * \param mpi_comm  Optional opaque communicator (`nullptr` uses `Runtime::mpi_comm()`).
 * \return Decomposition-matched `alouette::FieldState`.
 */
inline alouette::FieldState make_periodic_state(
    const alouette::SpectralGrid& grid,
    alouette::ExecutionKind execution = alouette::ExecutionKind::Host,
    alouette::FftKind fft = alouette::FftKind::R2C, void* mpi_comm = nullptr) {
  void* comm = (mpi_comm != nullptr) ? mpi_comm : alouette::Runtime::mpi_comm();
  const auto backend =
      alouette::make_heffte_backend(fft, grid.Nx, grid.Ny, grid.Nz, comm);
  const auto lo = backend->inbox_low();
  const auto hi = backend->inbox_high();
  return alouette::FieldState(grid, execution, hi[0] - lo[0] + 1,
                              hi[1] - lo[1] + 1, hi[2] - lo[2] + 1, lo[0],
                              lo[1], lo[2]);
}

}  // namespace alouette_examples
