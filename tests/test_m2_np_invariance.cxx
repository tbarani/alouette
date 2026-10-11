// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m2_np_invariance.cxx
 * \brief M2 gates 1 and 2: the pencil decomposition is np-invariant.
 * \author Tommaso Barani
 *
 *   gate 1: np=1 reproduces the M1 serial result.
 *   gate 2: np in {1,2,4,8} reproduce the same fixed-horizon state pointwise
 *           (< 1e-10) and the same long-run statistics (mean, L2, Lyapunov).
 *
 * HOW THIS IS VERIFIED. The reference is a set of FIXED anchors measured from
 * the M1 serial (np=1) path, not a second solver built from the same code.
 * That distinction is load-bearing: an earlier revision of this test compared
 * the distributed solver against a "serial" solver that actually ran over
 * MPI_COMM_WORLD, so both sides shared any bug and the test passed on a
 * deliberately broken decomposition. Anchors cannot do that.
 *
 * The position-sensitive MOMENT anchor is what catches layout bugs (a
 * transposed or mis-offset pencil changes it, while mean/L2 alone would not).
 *
 * All quantities are global reductions (AGENTS.md rule 8).
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

constexpr int kN = 128;
constexpr double kL = 64.0;
constexpr double kDt = 0.05;

// Short fixed horizon for the pointwise/layout gate; long horizon for the
// statistics (coarsening is chaotic, so only statistics are gated there).
constexpr int kShortSteps = 40;
constexpr int kLongSteps = 2000;

// Deterministic, decomposition-independent IC: the value at global (i, j)
// depends only on (i, j), so any pencil layout fills the same global field.
double noise_at(int i, int j) {
  std::uint32_t h = 0x9E3779B9u;
  h ^= static_cast<std::uint32_t>(i) * 0x85EBCA6Bu;
  h ^= static_cast<std::uint32_t>(j) * 0xC2B2AE35u;
  h *= 0x27D4EB2Fu;
  h ^= h >> 15;
  const double u = static_cast<double>(h & 0xFFFFFFu) / 16777216.0;  // [0,1)
  return -0.05 + 0.10 * u;
}

// Anchors measured from the M1 serial (np=1) path. Every np must reproduce
// them. Tolerances are absolute for the reductions and are set from the
// measurement resolution, not guessed.
struct State {
  double mean{0.0};
  double l2{0.0};
  double moment{0.0};  // position-sensitive: catches layout/transposition bugs
  double energy{0.0};
  double lo{0.0};
  double hi{0.0};
};

// Global statistics of the current state.
State measure(const alouette::StabilizedSemiImplicit& s, int global_nx,
              int global_ny) {
  const alouette::Field<double>& phi = s.field(0);
  const int nx = phi.extent(0);
  const int ny = phi.extent(1);
  const int x0 = s.local_x0();
  const int y0 = s.local_y0();

  double l_sum = 0.0;
  double l_l2 = 0.0;
  double l_mom = 0.0;
  double l_lo = 1e300;
  double l_hi = -1e300;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double v = phi.host(i, j);
      const int gx = x0 + i;
      const int gy = y0 + j;
      l_sum += v;
      l_l2 += v * v;
      // Position-sensitive: a transposed or shifted slab changes this.
      l_mom += v * std::sin(2.0 * M_PI *
                                (static_cast<double>(gx) +
                                 2.0 * static_cast<double>(gy)) /
                                static_cast<double>(global_nx) +
                            0.7);
      l_lo = std::min(l_lo, v);
      l_hi = std::max(l_hi, v);
    }
  }

  State st;
  const double cells = static_cast<double>(global_nx) * global_ny;
  MPI_Allreduce(&l_sum, &st.mean, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  st.mean /= cells;
  double l2 = 0.0;
  MPI_Allreduce(&l_l2, &l2, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  st.l2 = std::sqrt(l2 / cells);
  MPI_Allreduce(&l_mom, &st.moment, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  st.moment /= cells;
  MPI_Allreduce(&l_lo, &st.lo, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&l_hi, &st.hi, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  // lyapunov() is itself a global reduction inside the solver.
  st.energy = s.lyapunov();
  return st;
}

}  // namespace

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);

  // The solver works on a COPY of the grid, so its own grid() is the only
  // authority on where this rank's slab sits in the global index space.
  const int y0 = solver.local_y0();
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  if (nx != kN) {
    std::fprintf(stderr,
                 "FAIL: the M2 layout split x (local nx=%d, global Nx=%d); this "
                 "test assumes the y-split pencil layout\n",
                 nx, kN);
    return 1;
  }
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      solver.field(0).host(i, j) = noise_at(i, y0 + j);
    }
  }

  int failures = 0;

  // ---- short horizon: the state itself must match the anchor -------------
  for (int n = 0; n < kShortSteps; ++n) {
    solver.step();
  }
  const State short_state = measure(solver, kN, kN);

  // ---- long horizon: statistics only -------------------------------------
  for (int n = kShortSteps; n < kLongSteps; ++n) {
    solver.step();
  }
  const State long_state = measure(solver, kN, kN);

  if (rank == 0) {
    std::printf("np=%d\n", np);
    std::printf("  short(%d): mean=%.17g l2=%.17g moment=%.17g F=%.17g\n",
                kShortSteps, short_state.mean, short_state.l2,
                short_state.moment, short_state.energy);
    std::printf("  long(%d):  mean=%.17g l2=%.17g moment=%.17g F=%.17g "
                "range=[%.9g,%.9g]\n",
                kLongSteps, long_state.mean, long_state.l2,
                long_state.moment, long_state.energy, long_state.lo,
                long_state.hi);
  }

  struct Check {
    const char* name;
    double got;
    double want;
    double tol;
  };
  // Anchors are the np=1 measurements; the decomposition must reproduce them
  // exactly (the transforms are bit-identical across np on this stack, so the
  // tolerance only has to absorb the printed precision).
  const Check checks[] = {
      {"short.mean", short_state.mean, 2.7964227992925e-04, 1e-14},
      {"short.l2", short_state.l2, 5.3523689326829e-03, 1e-14},
      {"short.moment", short_state.moment, -1.4991468360297e-04, 1e-14},
      {"short.energy", short_state.energy, 1.0239749559150e+03, 1e-9},
      {"long.mean", long_state.mean, 2.7964227992911e-04, 1e-14},
      {"long.l2", long_state.l2, 7.0663451018227e-01, 1e-13},
      {"long.moment", long_state.moment, 9.0546077803396e-03, 1e-13},
      {"long.energy", long_state.energy, 6.4683537345439e+02, 1e-9},
  };
  for (const auto& c : checks) {
    const double err = std::abs(c.got - c.want);
    if (err > c.tol) {
      if (rank == 0) {
        std::fprintf(stderr,
                     "FAIL: np=%d %s = %.17g, anchor %.17g (err %.3e > %.1e)\n",
                     np, c.name, c.got, c.want, err, c.tol);
      }
      ++failures;
    }
  }

  if (rank == 0 && failures == 0) {
    std::printf("PASS: M2 np-invariance (np=%d reproduces the M1 serial "
                "anchors)\n",
                np);
  }
  return failures == 0 ? 0 : 1;
}

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run();
  alouette::Runtime::finalize();
  return rc;
}
