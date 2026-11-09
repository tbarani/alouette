// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_r2c_solver.cxx
 * \brief Lane B r2c gates (docs/DESIGN_R2C.md section 6): the SOLVER through
 *        the Hermitian half spectrum.
 * \author Tommaso Barani
 *
 * One binary, five gates selected by argv[1]:
 *
 *   * `equivalence`  (r2c.solver_equivalence): a CH spinodal run on 64x64 with
 *     a Nyquist-bearing initial condition, integrated twice from the same IC --
 *     FftKind::C2C and FftKind::R2C -- and compared. The final field and
 *     lyapunov() must agree to 1e-10, and so must the INITIAL lyapunov: the
 *     alternating mode decays under Cahn-Hilliard, so the weight rule of the
 *     half spectrum (docs/DESIGN_R2C.md A4) is pinned where the Nyquist energy
 *     actually lives, not only after it has decayed away.
 *   * `np`           (m2.r2c_np_invariance_{1,2,4}): the r2c solver over the
 *     world communicator against an in-process MPI_COMM_SELF reference on the
 *     same grid and IC. It also runs the c2c-vs-r2c short cross-backend check
 *     at np=1.
 *   * `three_d`      (m2.r2c_three_d_{1,4}): the same comparison on a 3D grid.
 *   * `multiaxis`    (m2.r2c_multiaxis_np8): a thin-z 3D grid at np=8, which
 *     forces the make_procgrid2d fallback, plus a per-rank OUTBOX shape assert
 *     through an independently constructed r2c backend.
 *   * `checkpoint`   (r2c.checkpoint): save/load round trip of the r2c solver,
 *     bit-identical by memcmp.
 *
 * WHY THE REFERENCE IS MPI_COMM_SELF. test_m2_np_invariance records the trap:
 * comparing a distributed solver against a "serial" solver that actually ran
 * over MPI_COMM_WORLD lets both sides share any decomposition bug. A solver
 * constructed over MPI_COMM_SELF is a genuinely different decomposition (one
 * rank, its own communicator), so the comparison has teeth. Both sides use
 * FftKind::R2C; the c2c-vs-r2c comparison is the separate cross-backend leg.
 *
 * TOLERANCES. The transforms are bit-exact across np on this stack (pinned by
 * m8.rank_invariance and the fission-gas rank gates), but this lane cannot
 * measure an anchor before the gates exist, so the within-r2c field bounds are
 * 1e-12 -- a decomposition/layout bug is O(initial condition), orders of
 * magnitude above it, while the measured roundoff is far below. Cross-backend
 * differences are roundoff in the transform (lane A's fft.r2c_vs_c2c), stated
 * by the design as 1e-10 after a short run. lyapunov() is a single
 * MPI_Allreduce whose summation order changes with np (the one documented
 * non-bit comparison), hence 1e-10.
 *
 * All reductions are global (AGENTS.md rule 8); the IC is a function of the
 * GLOBAL index, so every layout and every np fills the same physical field.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

// ---- 2D configuration (equivalence / np / checkpoint) --------------------
constexpr int kTwoDNx = 64;
constexpr int kTwoDNy = 64;
constexpr double kTwoDLx = 32.0;
constexpr double kTwoDLy = 32.0;

// ---- 3D configuration (three_d) ------------------------------------------
constexpr int kThreeNx = 32;
constexpr int kThreeNy = 24;
constexpr int kThreeNz = 8;
constexpr double kThreeLx = 16.0;
constexpr double kThreeLy = 12.0;
constexpr double kThreeLz = 4.0;

// ---- thin-z configuration (multiaxis) ------------------------------------
constexpr int kThinNx = 64;
constexpr int kThinNy = 64;
constexpr int kThinNz = 4;
constexpr double kThinLx = 32.0;
constexpr double kThinLy = 32.0;
constexpr double kThinLz = 8.0;

constexpr double kDt = 0.05;
constexpr int kEquivalenceSteps = 50;
constexpr int kNpSteps = 30;
constexpr int kShortCrossBackendSteps = 20;
constexpr int kThreeDSteps = 20;
constexpr int kThinSteps = 20;
constexpr int kCheckpointSteps = 5;

/// Nyquist-bearing component: cos(pi * Nx * x / Lx) sampled on the grid is
/// (-1)^gx, i.e. exactly the self-conjugate mode kx = pi*Nx/Lx that the r2c
/// half spectrum stores once (docs/DESIGN_R2C.md fact 6). 0.05 on it makes a
/// weight-2-on-the-Nyquist bug visible by many orders of magnitude.
constexpr double kNyquistAmplitude = 0.05;
/// Deterministic noise amplitude: seeds the spinodal structure so the
/// nonlinear term, the dealiasing and the y-splitting all carry signal.
constexpr double kNoiseAmplitude = 0.04;

// Bounds (see the file header for the rationale of each).
constexpr double kCrossBackendTol = 1e-10;  ///< c2c vs r2c after a short run.
constexpr double kAcrossNpTol = 1e-12;      ///< r2c across decompositions.
constexpr double kLyapunovTol = 1e-10;      ///< one Allreduce, order varies.
constexpr double kThinTol = 1e-10;          ///< the design's np>1 3D bound.

// Deterministic, decomposition-independent pseudo-random value at the GLOBAL
// index, in [-1, 1). The same hash as the M2/M8 gates.
double noise_at(int i, int j, int k) {
  std::uint32_t h = 0x9E3779B9u;
  h ^= static_cast<std::uint32_t>(i) * 0x85EBCA6Bu;
  h ^= static_cast<std::uint32_t>(j) * 0xC2B2AE35u;
  h ^= static_cast<std::uint32_t>(k) * 0x165667B1u;
  h *= 0x27D4EB2Fu;
  h ^= h >> 15;
  return 2.0 * (static_cast<double>(h & 0xFFFFFFu) / 16777216.0) - 1.0;
}

// The x-Nyquist mode: 0.05 at (-1)^gx.
double nyquist_x(int gx) {
  return (gx % 2 == 0) ? kNyquistAmplitude : -kNyquistAmplitude;
}

double ic_2d(int gx, int gy, int gz) {
  (void)gz;  // 2D: fill_field always hands all three global indices
  return nyquist_x(gx) + kNoiseAmplitude * noise_at(gx, gy, 0);
}

double ic_3d(int gx, int gy, int gz) {
  return nyquist_x(gx) + kNoiseAmplitude * noise_at(gx, gy, gz);
}

// Fill field 0 from a callable taking the GLOBAL index. The solver works on a
// COPY of the grid, so its own offsets are the only authority on the layout.
template <typename Fn>
void fill_field(alouette::StabilizedSemiImplicit& s, Fn value) {
  alouette::Field<double>& f = s.field(0);
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  const int x0 = s.local_x0();
  const int y0 = s.local_y0();
  const int z0 = s.local_z0();
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        f.host(i, j, k) = value(x0 + i, y0 + j, z0 + k);
      }
    }
  }
}

// Global maximum of a per-rank value.
double global_max(double local) {
  double g = 0.0;
  MPI_Allreduce(&local, &g, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return g;
}

// Max |a - b| when both solvers have the SAME decomposition (same comm and
// grid), i.e. their local slabs line up index for index.
double max_diff_same_layout(const alouette::StabilizedSemiImplicit& a,
                            const alouette::StabilizedSemiImplicit& b) {
  const alouette::Field<double>& fa = a.field(0);
  const alouette::Field<double>& fb = b.field(0);
  const int nx = fa.extent(0);
  const int ny = fa.extent(1);
  const int nz = fa.extent(2);
  double local = 0.0;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        local = std::max(local, std::abs(fa.host(i, j, k) - fb.host(i, j, k)));
      }
    }
  }
  return global_max(local);
}

// Max |dist - ref| where `ref` ran on MPI_COMM_SELF (its field is the full
// global grid) and `dist` owns a slab at (local_x0, local_y0, local_z0).
double max_diff_against_serial(
    const alouette::StabilizedSemiImplicit& dist,
    const alouette::StabilizedSemiImplicit& ref) {
  const alouette::Field<double>& fd = dist.field(0);
  const alouette::Field<double>& fr = ref.field(0);
  const int nx = fd.extent(0);
  const int ny = fd.extent(1);
  const int nz = fd.extent(2);
  const int x0 = dist.local_x0();
  const int y0 = dist.local_y0();
  const int z0 = dist.local_z0();
  double local = 0.0;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        local = std::max(
            local,
            std::abs(fd.host(i, j, k) - fr.host(x0 + i, y0 + j, z0 + k)));
      }
    }
  }
  return global_max(local);
}

// A named absolute check; prints both numbers and counts a failure.
int check(int rank, const char* what, double got, double want, double tol) {
  const double err = std::abs(got - want);
  if (rank == 0) {
    std::printf("  %-28s computed=%.17g reference=%.17g err=%.3e tol=%.1e "
                "%s\n",
                what, got, want, err, tol, err <= tol ? "ok" : "FAIL");
  }
  return err <= tol ? 0 : 1;
}

// MPI_COMM_SELF as the house's opaque `void*`.
void* self_comm() { return reinterpret_cast<void*>(MPI_COMM_SELF); }

// ---- gate: r2c.solver_equivalence ----------------------------------------
int run_equivalence() {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid grid(kTwoDNx, kTwoDNy, kTwoDLx, kTwoDLy);
  alouette::StabilizedSemiImplicit c2c(grid, model, kDt, nullptr,
                                       alouette::FftKind::C2C);
  alouette::StabilizedSemiImplicit r2c(grid, model, kDt, nullptr,
                                       alouette::FftKind::R2C);
  fill_field(c2c, ic_2d);
  fill_field(r2c, ic_2d);

  // The A4 pin: the Nyquist energy is present in the IC and decays under CH,
  // so the initial functional is where a wrong half-spectrum weight shows.
  const double f_initial_c2c = c2c.lyapunov();
  const double f_initial_r2c = r2c.lyapunov();

  for (int n = 0; n < kEquivalenceSteps; ++n) {
    c2c.step();
    r2c.step();
  }
  const double f_final_c2c = c2c.lyapunov();
  const double f_final_r2c = r2c.lyapunov();

  int failures = 0;
  failures += check(rank, "initial lyapunov", f_initial_r2c, f_initial_c2c,
                    kCrossBackendTol);
  failures += check(rank, "final lyapunov", f_final_r2c, f_final_c2c,
                    kCrossBackendTol);
  failures += check(rank, "final field max|diff|",
                    max_diff_same_layout(c2c, r2c), 0.0, kCrossBackendTol);
  if (rank == 0 && failures == 0) {
    std::printf("PASS: r2c.solver_equivalence (c2c and r2c agree after %d "
                "steps)\n",
                kEquivalenceSteps);
  }
  return failures;
}

// ---- gate: m2.r2c_np_invariance_{1,2,4} ----------------------------------
int run_np_invariance() {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid grid(kTwoDNx, kTwoDNy, kTwoDLx, kTwoDLy);

  // Reference FIRST, on its own communicator: one rank, full grid.
  alouette::StabilizedSemiImplicit ref(grid, model, kDt, self_comm(),
                                       alouette::FftKind::R2C);
  fill_field(ref, ic_2d);
  for (int n = 0; n < kNpSteps; ++n) {
    ref.step();
  }
  const double f_ref = ref.lyapunov();

  // The distributed r2c solver over the world communicator.
  alouette::StabilizedSemiImplicit dist(grid, model, kDt, nullptr,
                                        alouette::FftKind::R2C);
  fill_field(dist, ic_2d);
  for (int n = 0; n < kNpSteps; ++n) {
    dist.step();
  }
  const double f_dist = dist.lyapunov();

  int failures = 0;
  failures += check(rank, "field vs np=1", max_diff_against_serial(dist, ref),
                    0.0, kAcrossNpTol);
  failures += check(rank, "lyapunov vs np=1", f_dist, f_ref, kLyapunovTol);

  // Cross-backend leg, at np=1 only: both solvers over the SAME (one-rank)
  // world communicator, so their slabs line up and any difference is the
  // transform kind's.
  if (np == 1) {
    alouette::StabilizedSemiImplicit c2c(grid, model, kDt, nullptr,
                                         alouette::FftKind::C2C);
    alouette::StabilizedSemiImplicit r2c(grid, model, kDt, nullptr,
                                         alouette::FftKind::R2C);
    fill_field(c2c, ic_2d);
    fill_field(r2c, ic_2d);
    for (int n = 0; n < kShortCrossBackendSteps; ++n) {
      c2c.step();
      r2c.step();
    }
    failures += check(rank, "c2c-vs-r2c field",
                      max_diff_same_layout(c2c, r2c), 0.0,
                      kCrossBackendTol);
    failures += check(rank, "c2c-vs-r2c lyapunov", r2c.lyapunov(),
                      c2c.lyapunov(), kCrossBackendTol);
  }

  if (rank == 0 && failures == 0) {
    std::printf("PASS: m2.r2c_np_invariance (np=%d reproduces the np=1 r2c "
                "state)\n",
                np);
  }
  return failures;
}

// ---- gate: m2.r2c_three_d_{1,4} ------------------------------------------
int run_three_d() {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid grid(kThreeNx, kThreeNy, kThreeNz, kThreeLx, kThreeLy,
                              kThreeLz);

  alouette::StabilizedSemiImplicit ref(grid, model, kDt, self_comm(),
                                       alouette::FftKind::R2C);
  fill_field(ref, ic_3d);
  for (int n = 0; n < kThreeDSteps; ++n) {
    ref.step();
  }
  const double f_ref = ref.lyapunov();

  alouette::StabilizedSemiImplicit dist(grid, model, kDt, nullptr,
                                        alouette::FftKind::R2C);
  fill_field(dist, ic_3d);
  const int local_nx = dist.field(0).extent(0);
  const int local_ny = dist.field(0).extent(1);
  const int local_nz = dist.field(0).extent(2);
  if (rank == 0) {
    std::printf("np=%d  3D local extents = (%d, %d, %d)  offset = (%d, %d, "
                "%d)\n",
                np, local_nx, local_ny, local_nz, dist.local_x0(),
                dist.local_y0(), dist.local_z0());
  }
  for (int n = 0; n < kThreeDSteps; ++n) {
    dist.step();
  }
  const double f_dist = dist.lyapunov();

  int failures = 0;
  failures += check(rank, "3D field vs np=1", max_diff_against_serial(dist, ref),
                    0.0, kAcrossNpTol);
  failures += check(rank, "3D lyapunov vs np=1", f_dist, f_ref, kLyapunovTol);
  if (rank == 0 && failures == 0) {
    std::printf("PASS: m2.r2c_three_d (np=%d reproduces the np=1 r2c state)\n",
                np);
  }
  return failures;
}

// ---- gate: m2.r2c_multiaxis_np8 ------------------------------------------
int run_multiaxis() {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  // np <= Nz would be reachable with the single-axis z-split, which is not
  // what this gate exists for. The registered entry launches np=8 > Nz=4.
  if (np <= kThinNz) {
    if (rank == 0) {
      std::printf("SKIP: np=%d <= Nz=%d, the two-axis fallback is not "
                  "exercised (the gate is registered at np=8)\n",
                  np, kThinNz);
    }
    return 0;
  }

  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid grid(kThinNx, kThinNy, kThinNz, kThinLx, kThinLy,
                              kThinLz);
  alouette::StabilizedSemiImplicit dist(grid, model, kDt, nullptr,
                                        alouette::FftKind::R2C);
  const int local_nx = dist.field(0).extent(0);
  const int local_ny = dist.field(0).extent(1);
  const int local_nz = dist.field(0).extent(2);

  // Per-rank OUTBOX shape, checked through an independently constructed r2c
  // backend on the same communicator (the decomposition is deterministic), so
  // this asserts what the solver sized its spectral buffers from, not merely
  // that the run survived.
  int failures = 0;
  {
    std::unique_ptr<alouette::FftBackend> probe = alouette::make_heffte_backend(
        alouette::FftKind::R2C, kThinNx, kThinNy, kThinNz,
        alouette::Runtime::mpi_comm());
    const std::array<int, 3> low = probe->outbox_low();
    const std::array<int, 3> high = probe->outbox_high();
    const int snx = high[0] - low[0] + 1;
    const int sny = high[1] - low[1] + 1;
    const int snz = high[2] - low[2] + 1;
    const bool shape_ok = (probe->half_axis() == 0) && low[0] == 0 &&
                          high[0] == kThinNx / 2 && snx == kThinNx / 2 + 1 &&
                          sny == local_ny && snz == local_nz &&
                          probe->size_outbox() == snx * sny * snz &&
                          probe->size_outbox() > 0;
    if (!shape_ok) {
      std::fprintf(stderr,
                   "FAIL: rank %d outbox shape: low=(%d,%d,%d) high=(%d,%d,%d)"
                   " size=%d local real extents=(%d,%d,%d)\n",
                   rank, low[0], low[1], low[2], high[0], high[1], high[2],
                   probe->size_outbox(), local_nx, local_ny, local_nz);
      ++failures;
    }
  }

  // The fallback really was exercised: np > Nz and the slab no longer spans
  // both y and z.
  if (local_ny == kThinNy && local_nz == kThinNz) {
    if (rank == 0) {
      std::fprintf(stderr,
                   "FAIL: np=%d > Nz=%d but the slab still spans all of y and "
                   "z, so the TWO-AXIS path was not exercised\n",
                   np, kThinNz);
    }
    ++failures;
  }

  fill_field(dist, ic_3d);
  for (int n = 0; n < kThinSteps; ++n) {
    dist.step();
  }
  const double f_dist = dist.lyapunov();

  alouette::StabilizedSemiImplicit ref(grid, model, kDt, self_comm(),
                                       alouette::FftKind::R2C);
  fill_field(ref, ic_3d);
  for (int n = 0; n < kThinSteps; ++n) {
    ref.step();
  }
  const double f_ref = ref.lyapunov();

  failures += check(rank, "thin-z field vs np=1",
                    max_diff_against_serial(dist, ref), 0.0, kThinTol);
  failures += check(rank, "thin-z lyapunov vs np=1", f_dist, f_ref,
                    kLyapunovTol);

  // Finite fields on every rank: a silently broken two-axis pencil can leave
  // NaNs behind while the global comparison is skipped by an early return.
  const alouette::Field<double>& f = dist.field(0);
  double local_nonfinite = 0.0;
  for (int k = 0; k < local_nz; ++k) {
    for (int j = 0; j < local_ny; ++j) {
      for (int i = 0; i < local_nx; ++i) {
        if (!std::isfinite(f.host(i, j, k))) {
          local_nonfinite += 1.0;
        }
      }
    }
  }
  const double nonfinite = global_max(local_nonfinite);
  if (nonfinite != 0.0) {
    if (rank == 0) {
      std::fprintf(stderr, "FAIL: %g non-finite cells in the thin-z run\n",
                   nonfinite);
    }
    ++failures;
  }

  if (rank == 0 && failures == 0) {
    std::printf("PASS: m2.r2c_multiaxis_np8 (np=%d, two-axis r2c, per-rank "
                "outbox asserted)\n",
                np);
  }
  return failures;
}

// ---- gate: r2c.checkpoint ------------------------------------------------
int run_checkpoint() {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  const char* const path = "r2c_checkpoint.h5";
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid grid(kTwoDNx, kTwoDNy, kTwoDLx, kTwoDLy);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt, nullptr,
                                          alouette::FftKind::R2C);
  fill_field(solver, ic_2d);
  for (int n = 0; n < kCheckpointSteps; ++n) {
    solver.step();
  }
  solver.save_checkpoint(path);
  const double saved_time = solver.time();

  // Snapshot the local slab, run on, then restore: the round trip must be
  // BIT-identical, not merely close (the M2 checkpoint criterion).
  const alouette::Field<double>& f = solver.field(0);
  const std::size_t count = static_cast<std::size_t>(f.extent(0)) *
                            static_cast<std::size_t>(f.extent(1)) *
                            static_cast<std::size_t>(f.extent(2));
  std::vector<double> snapshot(count);
  std::memcpy(snapshot.data(), f.host_data(), count * sizeof(double));

  for (int n = 0; n < 3; ++n) {
    solver.step();
  }
  solver.load_checkpoint(path);

  const alouette::Field<double>& g = solver.field(0);
  const bool bytes_equal =
      std::memcmp(snapshot.data(), g.host_data(), count * sizeof(double)) == 0;
  const bool time_equal = (solver.time() == saved_time);

  int failures = 0;
  if (!bytes_equal) {
    if (rank == 0) {
      std::fprintf(stderr,
                   "FAIL: r2c checkpoint round trip changed the local slab "
                   "(%zu doubles)\n",
                   count);
    }
    ++failures;
  }
  if (!time_equal) {
    if (rank == 0) {
      std::fprintf(stderr, "FAIL: r2c checkpoint round trip changed the clock "
                   "(%.17g != %.17g)\n",
                   solver.time(), saved_time);
    }
    ++failures;
  }

  // The checkpoint is finished with; remove it after every rank is done with
  // the file (load_checkpoint is collective).
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    std::remove(path);
  }

  if (rank == 0 && failures == 0) {
    std::printf("PASS: r2c.checkpoint (save/load bit-identical)\n");
  }
  return failures;
}

void usage() {
  std::fprintf(stderr,
               "usage: test_r2c_solver <equivalence|np|three_d|multiaxis|"
               "checkpoint>\n");
}

}  // namespace

/**
 * \brief Test entry point: dispatch on argv[1].
 * \param argc Argument count; argv[1] selects the gate.
 * \param argv Argument vector, forwarded to alouette::Runtime::init.
 * \return 0 on success (or a documented skip), non-zero on a failed check or
 *         a usage error.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 2;
  if (argc >= 2) {
    const std::string mode = argv[1];
    if (mode == "equivalence") {
      rc = run_equivalence();
    } else if (mode == "np") {
      rc = run_np_invariance();
    } else if (mode == "three_d") {
      rc = run_three_d();
    } else if (mode == "multiaxis") {
      rc = run_multiaxis();
    } else if (mode == "checkpoint") {
      rc = run_checkpoint();
    } else {
      int rank = 0;
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
      if (rank == 0) {
        std::fprintf(stderr, "unknown mode '%s'\n", mode.c_str());
        usage();
      }
    }
  } else {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
      usage();
    }
  }
  alouette::Runtime::finalize();
  return rc;
}
