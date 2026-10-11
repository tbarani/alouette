// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m2_multiaxis.cxx
 * \brief M2 (amended): the two-axis decomposition, i.e. the 3D rank ceiling lifted.
 * \author Tommaso Barani
 *
 * WHAT CHANGED AND WHY. The backend used to split exactly one axis -- y for 2D,
 * z for 3D -- and refused any np larger than that axis' extent, because the
 * alternative was an EMPTY pencil and heFFTe segfaults on one. That guard was
 * mistaken about the real constraint. heFFTe's pencils algorithm reshapes the
 * data before each of the three 1-D transforms so that every rank holds whole
 * lines along the current axis, so a reshape to axis a must distribute the other
 * two axes among np ranks:
 *
 *     np <= min(Ny*Nz, Nx*Nz, Nx*Ny)
 *
 * (measured; see the commit message for the probe matrix). For 3D this is far
 * weaker than np <= Nz, and it is reachable by splitting a SECOND axis when z is
 * too short. Measured on 64x64x4: np <= 4 before, np <= 256 now.
 *
 * For 2D (Nz == 1) the same expression reduces to min(Nx, Ny), i.e. exactly the
 * old guard -- a single plane offers only Ny lines to distribute, so there is no
 * 2D gain and none is possible. This test is therefore 3D-only.
 *
 * HOW THIS IS VERIFIED. As in test_m2_np_invariance: the reference is a set of
 * FIXED anchors measured from the np=1 (serial) path, not a second solver built
 * from the same code -- otherwise both sides would share any layout bug. The
 * position-sensitive MOMENT is what actually catches a transposed or mis-offset
 * slab; mean and L2 alone would not.
 *
 * The grid is deliberately THIN IN Z (Nz=4) so that np=16 is impossible for the
 * single-axis split and must go through the two-axis fallback. The test asserts
 * that it did, so it cannot silently stop exercising the new path.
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

namespace {

constexpr int kNx = 32;
constexpr int kNy = 32;
constexpr int kNz = 4;  // thin: forces the two-axis split once np > kNz
constexpr double kLx = 16.0;
constexpr double kLy = 16.0;
constexpr double kLz = 2.0;
constexpr double kDt = 0.05;
constexpr int kSteps = 40;

// Deterministic, decomposition-independent IC: the value at global (i, j, k)
// depends only on the global index, so any layout fills the same field.
double noise_at(int i, int j, int k) {
  std::uint32_t h = 0x9E3779B9u;
  h ^= static_cast<std::uint32_t>(i) * 0x85EBCA6Bu;
  h ^= static_cast<std::uint32_t>(j) * 0xC2B2AE35u;
  h ^= static_cast<std::uint32_t>(k) * 0x165667B1u;
  h *= 0x27D4EB2Fu;
  h ^= h >> 15;
  const double u = static_cast<double>(h & 0xFFFFFFu) / 16777216.0;  // [0,1)
  return -0.05 + 0.10 * u;
}

struct State {
  double mean{0.0};
  double l2{0.0};
  double moment{0.0};  // position-sensitive: catches layout/transposition bugs
  double energy{0.0};
};

State measure(const alouette::StabilizedSemiImplicit& s) {
  const alouette::Field<double>& phi = s.field(0);
  const int nx = phi.extent(0);
  const int ny = phi.extent(1);
  const int nz = phi.extent(2);
  const int x0 = s.local_x0();
  const int y0 = s.local_y0();
  const int z0 = s.local_z0();

  double l_sum = 0.0;
  double l_l2 = 0.0;
  double l_mom = 0.0;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double v = phi.host(i, j, k);
        const int gx = x0 + i;
        const int gy = y0 + j;
        const int gz = z0 + k;
        l_sum += v;
        l_l2 += v * v;
        // Depends on all three GLOBAL indices, so a slab placed at the wrong
        // offset or transposed between axes changes it.
        l_mom += v * std::sin(2.0 * M_PI *
                                  (static_cast<double>(gx) +
                                   2.0 * static_cast<double>(gy) +
                                   3.0 * static_cast<double>(gz)) /
                                  static_cast<double>(kNx) +
                              0.7);
      }
    }
  }

  State st;
  const double cells =
      static_cast<double>(kNx) * static_cast<double>(kNy) * kNz;
  MPI_Allreduce(&l_sum, &st.mean, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  st.mean /= cells;
  double l2 = 0.0;
  MPI_Allreduce(&l_l2, &l2, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  st.l2 = std::sqrt(l2 / cells);
  MPI_Allreduce(&l_mom, &st.moment, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  st.moment /= cells;
  st.energy = s.lyapunov();  // itself a global reduction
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

  const int max_ranks = std::min({kNy * kNz, kNx * kNz, kNx * kNy});
  if (np > max_ranks) {
    if (rank == 0) {
      std::printf("SKIP: np=%d exceeds the line-count bound %d for this grid\n",
                  np, max_ranks);
    }
    return 0;
  }

  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid grid(kNx, kNy, kNz, kLx, kLy, kLz);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);

  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const int z0 = solver.local_z0();
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  const int nz = solver.field(0).extent(2);
  if (rank == 0) {
    std::printf("np=%d  local extents = (%d, %d, %d)  offset = (%d, %d, %d)\n",
                np, nx, ny, nz, x0, y0, z0);
  }

  // For np > kNz the single-axis z-split cannot work (one rank per z-plane is
  // impossible), so the backend must have split a second axis. Assert it did --
  // otherwise this test would pass while exercising nothing new.
  if (np > kNz) {
    if (ny == kNy && nz == kNz) {
      if (rank == 0) {
        std::fprintf(stderr,
                     "FAIL: np=%d > Nz=%d but the slab still spans all of y and "
                     "z, so the TWO-AXIS path was not exercised\n",
                     np, kNz);
      }
      return 1;
    }
    if (nz != 1 && nz != kNz) {
      if (rank == 0) {
        std::fprintf(stderr, "FAIL: unexpected z extent %d\n", nz);
      }
      return 1;
    }
  }

  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        solver.field(0).host(i, j, k) = noise_at(x0 + i, y0 + j, z0 + k);
      }
    }
  }

  for (int n = 0; n < kSteps; ++n) {
    solver.step();
  }
  const State st = measure(solver);

  if (rank == 0) {
    std::printf("  mean=%.17g l2=%.17g moment=%.17g F=%.17g\n", st.mean, st.l2,
                st.moment, st.energy);
  }

  struct Check {
    const char* name;
    double got;
    double want;
    double tol;
  };
  // Anchors measured from the np=1 serial path on this exact grid and IC. The
  // decomposition must reproduce them; the tolerance absorbs printed precision
  // only.
  const Check checks[] = {
      {"mean", st.mean, -0.00072279813757631913, 1e-14},
      {"l2", st.l2, 0.0028940111172311685, 1e-14},
      {"moment", st.moment, -3.2948377664637905e-06, 1e-14},
      {"energy", st.energy, 127.99896797346962, 1e-9},
  };
  int failures = 0;
  for (const auto& c : checks) {
    const double err = std::abs(c.got - c.want);
    if (err > c.tol) {
      if (rank == 0) {
        std::fprintf(stderr, "FAIL: np=%d %s = %.17g, anchor %.17g\n", np, c.name,
                     c.got, c.want);
      }
      ++failures;
    }
  }

  if (rank == 0 && failures == 0) {
    std::printf("PASS: M2 two-axis decomposition (np=%d reproduces the serial "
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
