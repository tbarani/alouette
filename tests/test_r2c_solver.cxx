// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_r2c_solver.cxx
 * \brief Lane B r2c checks (docs/DESIGN_R2C.md section 6): the SOLVER through
 *        the Hermitian half spectrum.
 * \author Tommaso Barani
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
#include <limits>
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
// index, in [-1, 1). The same hash as the M2/M8 checks.
double noiseAt(int i, int j, int k) {
  std::uint32_t h = 0x9E3779B9u;
  h ^= static_cast<std::uint32_t>(i) * 0x85EBCA6Bu;
  h ^= static_cast<std::uint32_t>(j) * 0xC2B2AE35u;
  h ^= static_cast<std::uint32_t>(k) * 0x165667B1u;
  h *= 0x27D4EB2Fu;
  h ^= h >> 15;
  return 2.0 * (static_cast<double>(h & 0xFFFFFFu) / 16777216.0) - 1.0;
}

// The x-Nyquist mode: 0.05 at (-1)^gx.
double nyquistX(int gx) {
  return (gx % 2 == 0) ? kNyquistAmplitude : -kNyquistAmplitude;
}

double ic2d(int gx, int gy, int gz) {
  (void)gz;  // 2D: fillField always hands all three global indices
  return nyquistX(gx) + kNoiseAmplitude * noiseAt(gx, gy, 0);
}

double ic3d(int gx, int gy, int gz) {
  return nyquistX(gx) + kNoiseAmplitude * noiseAt(gx, gy, gz);
}

// Fill field 0 from a callable taking the GLOBAL index. The solver works on a
// COPY of the grid, so its own offsets are the only authority on the layout.
template <typename Fn>
void fillField(alouette::StabilizedSemiImplicit& s, Fn value) {
  alouette::Field<double>& f = s.field(0);
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  const int x0 = s.localX0();
  const int y0 = s.localY0();
  const int z0 = s.localZ0();
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        f.host(i, j, k) = value(x0 + i, y0 + j, z0 + k);
      }
    }
  }
}

// Global maximum of a per-rank value.
double globalMax(double local) {
  double g = 0.0;
  MPI_Allreduce(&local, &g, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return g;
}

// Neither std::max nor MPI_MAX reliably propagates a NaN discrepancy.
double absoluteError(double a, double b) {
  const double error = std::abs(a - b);
  return std::isfinite(error) ? error : std::numeric_limits<double>::infinity();
}

// Max |a - b| when both solvers have the SAME decomposition (same comm and
// grid), i.e. their local slabs line up index for index.
double maxDiffSameLayout(const alouette::StabilizedSemiImplicit& a,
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
        local = std::max(local, absoluteError(fa.host(i, j, k), fb.host(i, j, k)));
      }
    }
  }
  return globalMax(local);
}

// Max |dist - ref| where `ref` ran on MPI_COMM_SELF (its field is the full
// global grid) and `dist` owns a slab at (local_x0, local_y0, local_z0).
double maxDiffAgainstSerial(
    const alouette::StabilizedSemiImplicit& dist,
    const alouette::StabilizedSemiImplicit& ref) {
  const alouette::Field<double>& fd = dist.field(0);
  const alouette::Field<double>& fr = ref.field(0);
  const int nx = fd.extent(0);
  const int ny = fd.extent(1);
  const int nz = fd.extent(2);
  const int x0 = dist.localX0();
  const int y0 = dist.localY0();
  const int z0 = dist.localZ0();
  double local = 0.0;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        local = std::max(
            local,
            absoluteError(fd.host(i, j, k), fr.host(x0 + i, y0 + j, z0 + k)));
      }
    }
  }
  return globalMax(local);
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
void* selfComm() { return reinterpret_cast<void*>(MPI_COMM_SELF); }

// ---- check: r2c.solver_equivalence ----------------------------------------
int runEquivalence() {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid grid(kTwoDNx, kTwoDNy, kTwoDLx, kTwoDLy);
  alouette::StabilizedSemiImplicit c2c(grid, model, kDt, nullptr,
                                       alouette::FftKind::C2C);
  alouette::StabilizedSemiImplicit r2c(grid, model, kDt, nullptr,
                                       alouette::FftKind::R2C);
  fillField(c2c, ic2d);
  fillField(r2c, ic2d);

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
                    maxDiffSameLayout(c2c, r2c), 0.0, kCrossBackendTol);
  if (rank == 0 && failures == 0) {
    std::printf("PASS: r2c.solver_equivalence (c2c and r2c agree after %d "
                "steps)\n",
                kEquivalenceSteps);
  }
  return failures;
}

// ---- check: m2.r2c_np_invariance_{1,2,4} ----------------------------------
int runNpInvariance(int nx, int ny,
                    alouette::FftKind kind = alouette::FftKind::R2C) {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid grid(nx, ny, kTwoDLx, kTwoDLy);

  // Reference FIRST, on its own communicator: one rank, full grid.
  alouette::StabilizedSemiImplicit ref(grid, model, kDt, selfComm(), kind);
  fillField(ref, ic2d);
  for (int n = 0; n < kNpSteps; ++n) {
    ref.step();
  }
  const double f_ref = ref.lyapunov();

  // The distributed solver over the world communicator.
  alouette::StabilizedSemiImplicit dist(grid, model, kDt, nullptr, kind);
  fillField(dist, ic2d);
  for (int n = 0; n < kNpSteps; ++n) {
    dist.step();
  }
  const double f_dist = dist.lyapunov();

  const char* kind_label = (kind == alouette::FftKind::R2C) ? "r2c" : "c2c";
  int failures = 0;
  failures += check(rank, "field vs np=1", maxDiffAgainstSerial(dist, ref),
                    0.0, kAcrossNpTol);
  failures += check(rank, "lyapunov vs np=1", f_dist, f_ref, kLyapunovTol);

  // Cross-backend leg, at np=1 only: both solvers over the SAME (one-rank)
  // world communicator, so their slabs line up and any difference is the
  // transform kind's.
  if (np == 1 && kind == alouette::FftKind::R2C) {
    alouette::StabilizedSemiImplicit c2c(grid, model, kDt, nullptr,
                                         alouette::FftKind::C2C);
    alouette::StabilizedSemiImplicit r2c(grid, model, kDt, nullptr,
                                         alouette::FftKind::R2C);
    fillField(c2c, ic2d);
    fillField(r2c, ic2d);
    for (int n = 0; n < kShortCrossBackendSteps; ++n) {
      c2c.step();
      r2c.step();
    }
    failures += check(rank, "c2c-vs-r2c field",
                      maxDiffSameLayout(c2c, r2c), 0.0,
                      kCrossBackendTol);
    failures += check(rank, "c2c-vs-r2c lyapunov", r2c.lyapunov(),
                      c2c.lyapunov(), kCrossBackendTol);
  }

  if (rank == 0 && failures == 0) {
    std::printf("PASS: m2.r2c_np_invariance (np=%d %dx%d %s reproduces the "
                "np=1 state)\n",
                np, nx, ny, kind_label);
  }
  return failures;
}

// ---- check: m2.r2c_three_d_{1,4} ------------------------------------------
int runThreeD(int nx = kThreeNx, int ny = kThreeNy, int nz = kThreeNz,
              alouette::FftKind kind = alouette::FftKind::R2C) {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid grid(nx, ny, nz, kThreeLx, kThreeLy, kThreeLz);

  alouette::StabilizedSemiImplicit ref(grid, model, kDt, selfComm(), kind);
  fillField(ref, ic3d);
  for (int n = 0; n < kThreeDSteps; ++n) {
    ref.step();
  }
  const double f_ref = ref.lyapunov();

  alouette::StabilizedSemiImplicit dist(grid, model, kDt, nullptr, kind);
  fillField(dist, ic3d);
  const int local_nx = dist.field(0).extent(0);
  const int local_ny = dist.field(0).extent(1);
  const int local_nz = dist.field(0).extent(2);
  const char* kind_label = (kind == alouette::FftKind::R2C) ? "r2c" : "c2c";
  if (rank == 0) {
    std::printf("np=%d  3D %dx%dx%d %s local extents = (%d, %d, %d)  "
                "offset = (%d, %d, %d)\n",
                np, nx, ny, nz, kind_label, local_nx, local_ny, local_nz,
                dist.localX0(), dist.localY0(), dist.localZ0());
  }
  for (int n = 0; n < kThreeDSteps; ++n) {
    dist.step();
  }
  const double f_dist = dist.lyapunov();

  int failures = 0;
  failures += check(rank, "3D field vs np=1", maxDiffAgainstSerial(dist, ref),
                    0.0, kAcrossNpTol);
  failures += check(rank, "3D lyapunov vs np=1", f_dist, f_ref, kLyapunovTol);
  if (rank == 0 && failures == 0) {
    std::printf("PASS: m2.r2c_three_d (np=%d %dx%dx%d %s reproduces the np=1 "
                "state)\n",
                np, nx, ny, nz, kind_label);
  }
  return failures;
}

// ---- check: m2.r2c_multiaxis_np8 ------------------------------------------
int runMultiaxis() {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  // np <= Nz would be reachable with the single-axis z-split, which is not
  // what this check exists for. The registered entry launches np=8 > Nz=4.
  if (np <= kThinNz) {
    if (rank == 0) {
      std::printf("SKIP: np=%d <= Nz=%d, the two-axis fallback is not "
                  "exercised (the check is registered at np=8)\n",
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
    std::unique_ptr<alouette::FftBackend> probe = alouette::makeHeffteBackend(
        alouette::FftKind::R2C, kThinNx, kThinNy, kThinNz,
        alouette::Runtime::mpiComm());
    const std::array<int, 3> low = probe->outboxLow();
    const std::array<int, 3> high = probe->outboxHigh();
    const int snx = high[0] - low[0] + 1;
    const int sny = high[1] - low[1] + 1;
    const int snz = high[2] - low[2] + 1;
    const bool shape_ok = (probe->halfAxis() == 0) && low[0] == 0 &&
                          high[0] == kThinNx / 2 && snx == kThinNx / 2 + 1 &&
                          sny == local_ny && snz == local_nz &&
                          probe->sizeOutbox() == snx * sny * snz &&
                          probe->sizeOutbox() > 0;
    if (!shape_ok) {
      std::fprintf(stderr,
                   "FAIL: rank %d outbox shape: low=(%d,%d,%d) high=(%d,%d,%d)"
                   " size=%d local real extents=(%d,%d,%d)\n",
                   rank, low[0], low[1], low[2], high[0], high[1], high[2],
                   probe->sizeOutbox(), local_nx, local_ny, local_nz);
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

  fillField(dist, ic3d);
  for (int n = 0; n < kThinSteps; ++n) {
    dist.step();
  }
  const double f_dist = dist.lyapunov();

  alouette::StabilizedSemiImplicit ref(grid, model, kDt, selfComm(),
                                       alouette::FftKind::R2C);
  fillField(ref, ic3d);
  for (int n = 0; n < kThinSteps; ++n) {
    ref.step();
  }
  const double f_ref = ref.lyapunov();

  failures += check(rank, "thin-z field vs np=1",
                    maxDiffAgainstSerial(dist, ref), 0.0, kThinTol);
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
  const double nonfinite = globalMax(local_nonfinite);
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

// ---- check: r2c.checkpoint ------------------------------------------------
int runCheckpoint() {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  const char* const path = "r2c_checkpoint.h5";
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid grid(kTwoDNx, kTwoDNy, kTwoDLx, kTwoDLy);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt, nullptr,
                                          alouette::FftKind::R2C);
  fillField(solver, ic2d);
  for (int n = 0; n < kCheckpointSteps; ++n) {
    solver.step();
  }
  solver.saveCheckpoint(path);
  const double saved_time = solver.time();

  // Snapshot the local slab, run on, then restore: the round trip must be
  // BIT-identical, not merely close (the M2 checkpoint criterion).
  const alouette::Field<double>& f = solver.field(0);
  const std::size_t count = static_cast<std::size_t>(f.extent(0)) *
                            static_cast<std::size_t>(f.extent(1)) *
                            static_cast<std::size_t>(f.extent(2));
  std::vector<double> snapshot(count);
  std::memcpy(snapshot.data(), f.hostData(), count * sizeof(double));

  for (int n = 0; n < 3; ++n) {
    solver.step();
  }
  solver.loadCheckpoint(path);

  const alouette::Field<double>& g = solver.field(0);
  const bool bytes_equal =
      std::memcmp(snapshot.data(), g.hostData(), count * sizeof(double)) == 0;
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
  // the file (loadCheckpoint is collective).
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
 * \param argc Argument count; argv[1] selects the check.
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
      rc = runEquivalence();
    } else if (mode == "np") {
      rc = runNpInvariance(kTwoDNx, kTwoDNy);
      // Uneven real and spectral pencils exercise strided y transforms
      // independently of the square, even-sized benchmark configuration.
      rc += runNpInvariance(65, 47);
      rc += runNpInvariance(65, 47, alouette::FftKind::C2C);
    } else if (mode == "three_d") {
      rc = runThreeD();
      // Exercise both transform kinds on uneven 3D pencils.
      rc += runThreeD(33, 25, 19);
      rc += runThreeD(33, 25, 19, alouette::FftKind::C2C);
    } else if (mode == "multiaxis") {
      rc = runMultiaxis();
    } else if (mode == "checkpoint") {
      rc = runCheckpoint();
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
