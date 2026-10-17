// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m4_three_d.cxx
 * \brief M4 gate `m4.three_d`: the 3D analogues of the 2D references -- the
 *        z-aligned laminate against the exact voxel-weighted harmonic and
 *        arithmetic means, and a 25% sphere inclusion against the d = 3
 *        Hashin-Shtrikman bounds, SPMD-safe at any np.
 * \author Tommaso Barani
 *
 * Fixtures (docs/DESIGN_M4_HOMOGENIZATION.md section 6, the `m4.three_d` row):
 * `Nx = Ny = Nz = 64`, `Lx = Ly = Lz = 64` (h = 1). The gate is registered at
 * np = 1 and np = 2.
 *
 * 1. LAMINATE ALIGNED ALONG Z. Voxels with `kz < 32` carry lam1 = 1, the rest
 *    lam2 = 100. The z axis is the single-axis 3D decomposition axis, so an
 *    np = 2 run puts the laminate interface ON the slab boundary and
 *    genuinely exercises the construction-time halo exchange (D9): rank 0's
 *    top z-face is the bond between kz = 31 and kz = 32, and that bond exists
 *    only through the ghost slice. The series load {0,0,1} must reproduce the
 *    voxel-weighted harmonic mean `Ntot / sum(1 / lambda_voxel)` and the
 *    parallel load {1,0,0} the arithmetic mean -- BOTH recomputed in this
 *    test over all 64^3 voxels through global reductions (house rule 8: never
 *    a per-rank sum), with the phase fractions COUNTED from the array rather
 *    than assumed 50/50. Why these are exact is the 2D exemplar's argument
 *    (tests/test_m4_laminate_2d.cxx, design note section 3(b)): the harmonic
 *    face rule makes the series bond network the exact composition, and the
 *    parallel current paths are independent conductances.
 *
 * 2. SPHERE INCLUSION. Radius `64 cbrt(3 / (16 pi))`, i.e. `(4/3) pi R^3 =
 *    0.25 * 64^3` before the voxels are cut, centred at (32,32,32); lam2 =
 *    100 inside, lam1 = 1 outside. Loads {1,0,0} and {0,0,1}. The engineering
 *    answer is bracketed by the d = 3 Hashin-Shtrikman bounds (design note
 *    section 3(e)) evaluated with the MEASURED voxel fraction, and the
 *    evaluator carries the note's unit asserts: at d = 1 both bounds collapse
 *    to the harmonic mean, and as d grows they tend to the arithmetic mean.
 *    Passing d = 3 explicitly is what excludes the trap the note names -- the
 *    bounds widen with d, so 2D formulas on a 3D fixture would be a
 *    comparison-framing defect.
 *
 * SPMD AND THE SLAB CONVENTION. The conductivity field handed to the
 * ThermalCell constructor must be THIS RANK'S SLAB (the constructor validates
 * the shape and throws naming both). For the house single-axis 3D z-split,
 * rank r owns global z in `[r * Nz / np, (r + 1) * Nz / np)`: the test
 * derives that range from the MPI rank and size -- the documented house
 * convention -- and checks that the ranges tile the axis exactly once. Every
 * collective call is made by all ranks; the GOLD lines print from every rank
 * and must agree line for line. Caveat, stated because the fixtures are
 * symmetric: the constructor validates the slab SHAPE, not which half of the
 * axis a rank holds, and both fixtures are invariant under
 * `z -> Nz - 1 - z`, so an offset swap would not show in these numbers; the
 * convention is the one heFFTe's split_world realises for this split.
 *
 * The laminate also carries the k = 0 bookkeeping in its SPMD-correct form:
 * after a solve the GLOBAL mean of `eps_i` must equal `E_i` to roundoff. The
 * 2D exemplar measures a local sum, which equals E only at np = 1; here the
 * reduction is global (house rule 8).
 *
 * Solve controls: the laminate mirrors the 2D exemplar (eta_tol = 1e-10,
 * max_iter = 2000); the sphere uses the budget pre-registered for this gate
 * (eta_tol = 1e-8, max_iter = 20000 -- a cap, not an expected count). Every
 * laminate solve starts from a NOISY iterate, because the parallel laminate's
 * exact solution is `eps = E` and a clean start would pass that half
 * vacuously (design note section 6).
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <mpi.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <string>

#include "gold.h"

namespace {

/// Cells along x (a cubic 64^3 grid).
constexpr int kNx = 64;
/// Cells along y.
constexpr int kNy = 64;
/// Cells along z; the single-axis 3D decomposition splits THIS axis.
constexpr int kNz = 64;
/// Domain length along x (h = 1: kLx / kNx = 1).
constexpr double kLx = 64.0;
/// Domain length along y (h = 1: kLy / kNy = 1).
constexpr double kLy = 64.0;
/// Domain length along z (h = 1: kLz / kNz = 1).
constexpr double kLz = 64.0;

/// Conductivity of the low phase (the laminate's first layer, the matrix).
constexpr double kLam1 = 1.0;
/// Conductivity of the high phase (the laminate's second layer, the sphere).
constexpr double kLam2 = 100.0;

/// The laminate interface: voxels with GLOBAL kz below this carry kLam1.
constexpr int kLaminateSplitK = kNz / 2;

/// Convergence tolerance on the monitor eta for the laminate solves
/// (mirrors the 2D exemplar's pre-registered control).
constexpr double kLamEtaTol = 1e-10;
/// Outer-iteration budget per laminate solve (mirrors the 2D exemplar).
constexpr int kLamMaxIter = 2000;
/// Convergence tolerance on eta for the sphere solves (pre-registered).
constexpr double kDiskEtaTol = 1e-8;
/// Outer-iteration budget per sphere solve (pre-registered; a cap, not an
/// expected count -- the 25% sphere at contrast 100 converges well inside it).
constexpr int kDiskMaxIter = 20000;

/// Relative GOLD margin for lambda* (pre-registered): the laminate's discrete
/// answer is exact, so only the solve tolerance and the mean-current
/// summation order remain.
constexpr double kRelTol = 1e-8;
/// Bound on |global mean(eps_i) - E_i|. The k = 0 bookkeeping is exact in
/// exact arithmetic; the floor is THIS TEST's own summation roundoff over
/// 64^3 doubles. The running sum reaches ~1e5, so each addition rounds at an
/// ~1.5e-11 ulp and the mean lands ~2e-12 off at np = 2 -- the same order as
/// the 2D exemplar's 1e-12 over a 64x smaller grid, which is why the 3D gate
/// cannot reuse that tolerance. 1e-10 sits an order of magnitude above the
/// documented floor, while a k = 0 bookkeeping defect shifts the mean by O(1).
constexpr double kMeanGradientTol = 1e-10;
/// Relative margin for the reference cross-check (summed vs counted means).
/// The two forms are the same number in exact arithmetic; the gap measured
/// for this grid is ~9e-12 (the 1/100 accumulation into a large partial sum
/// at np = 1), so the cross-check sits above that floor. A miscounted
/// fraction -- e.g. assuming 50/50 when the array says otherwise -- would
/// show up as an O(1) difference.
constexpr double kReferenceCrossTol = 1e-10;

/// Amplitude of the deterministic noisy initial condition (design note
/// section 6): large enough that a clean start cannot be mistaken for a
/// converged solve.
constexpr double kNoiseAmplitude = 0.3;
/// 2 pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kTwoPi = 6.283185307179586;
/// pi; a local constant for the same reason.
constexpr double kPi = 3.141592653589793;

/// The sphere centre, in index units on all three axes (32 = kNx / 2).
constexpr double kDiskCenter = 32.0;
/// Sphere radius: `64 cbrt(3 / (16 pi))`, i.e. `(4/3) pi R^3 = 0.25 * 64^3`
/// exactly, so the CONTINUUM sphere encloses 25% of the box. The VOXEL
/// fraction measured from the array is what enters the bounds; the two differ
/// by the staircase cut, which is why the fixture measures it.
const double kDiskRadius =
    static_cast<double>(kNz) * std::cbrt(0.25 * 3.0 / (4.0 * kPi));

}  // namespace

/**
 * \brief A single boolean gate: print on failure, count it in the caller.
 *
 * Every numeric check in this test goes through gold::check / gold::check_abs
 * (computed AND reference printed) or check_bound below; this helper carries
 * only the conditions that have no reference value, e.g. "the solve
 * converged".
 *
 * \param ok   The condition under test.
 * \param what Human-readable description of the condition.
 * \return 0 if the check passed, 1 otherwise, so callers can sum failures.
 */
static int check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    return 1;
  }
  return 0;
}

/**
 * \brief The global z-range rank `rank` owns under the house single-axis 3D
 *        z-split.
 *
 * For a kNz-long axis over np ranks the range is `[z0, z0 + nz)` with
 * `z0 = r * (kNz / np) + min(r, kNz % np)` and
 * `nz = kNz / np + (r < kNz % np ? 1 : 0)` -- the remainder cells stay on the
 * lowest ranks, which is the splitter heFFTe's split_world uses for this
 * single-axis split. For the registered np in {1, 2}, kNz = 64 divides
 * exactly, so this reduces to `[r * Nz / np, (r + 1) * Nz / np)`.
 *
 * \param rank This process's MPI rank.
 * \param np   The communicator size.
 * \param z0   OUT: global index of this rank's first z plane.
 * \param nz   OUT: number of z planes this rank owns.
 */
static void slab_z_range(int rank, int np, int& z0, int& nz) {
  const int base = kNz / np;
  const int rem = kNz % np;
  nz = base + ((rank < rem) ? 1 : 0);
  z0 = rank * base + ((rank < rem) ? rank : rem);
}

/**
 * \brief Fill this rank's slab of the z-aligned laminate.
 *
 * Voxels with GLOBAL `kz < kLaminateSplitK` carry kLam1, the rest kLam2. The
 * x and y axes are whole on every rank (the decomposition splits z only), so
 * the local i and j here ARE the global ones.
 *
 * \param lambda The local slab of the conductivity field.
 * \param z0     Global z index of the slab's local k = 0.
 */
static void fill_lambda_laminate(alouette::Field<double>& lambda, int z0) {
  for (int k = 0; k < lambda.extent(2); ++k) {
    for (int j = 0; j < lambda.extent(1); ++j) {
      for (int i = 0; i < lambda.extent(0); ++i) {
        lambda.host(i, j, k) = ((z0 + k) < kLaminateSplitK) ? kLam1 : kLam2;
      }
    }
  }
}

/**
 * \brief Fill this rank's slab of the sphere-inclusion fixture.
 *
 * A voxel is inside when its centre `(i, j, z0 + k)` lies within kDiskRadius
 * of (32, 32, 32), all in index units (h = 1). The distance is the plain one:
 * the minimum-image wrap of a 64-long axis is `64 - |d| >= 32 >= |d|` here
 * (R ~ 25 < 32), so it never turns an outside voxel into an inside one.
 * R^2 is not an integer, so `<` versus `<=` cannot matter either.
 *
 * \param lambda The local slab of the conductivity field.
 * \param z0     Global z index of the slab's local k = 0.
 */
static void fill_lambda_sphere(alouette::Field<double>& lambda, int z0) {
  const double r2 = kDiskRadius * kDiskRadius;
  for (int k = 0; k < lambda.extent(2); ++k) {
    const double dz = static_cast<double>(z0 + k) - kDiskCenter;
    for (int j = 0; j < lambda.extent(1); ++j) {
      const double dy = static_cast<double>(j) - kDiskCenter;
      for (int i = 0; i < lambda.extent(0); ++i) {
        const double dx = static_cast<double>(i) - kDiskCenter;
        lambda.host(i, j, k) =
            (dx * dx + dy * dy + dz * dz < r2) ? kLam2 : kLam1;
      }
    }
  }
}

/**
 * \brief Voxel-weighted harmonic mean over the WHOLE grid.
 *
 * `Ntot / sum(1 / lambda_voxel)`: each rank sums its slab serially and the
 * partial sums travel in one MPI_Allreduce (house rule 8). The union of the
 * ranks' slabs is all kNx*kNy*kNz voxels, so this is the reference
 * recomputed over the full array rather than assumed.
 *
 * \param lambda The local slab of the conductivity field.
 * \return The global voxel-weighted harmonic mean.
 */
static double global_harmonic_mean(const alouette::Field<double>& lambda) {
  double local = 0.0;
  for (int k = 0; k < lambda.extent(2); ++k) {
    for (int j = 0; j < lambda.extent(1); ++j) {
      for (int i = 0; i < lambda.extent(0); ++i) {
        local += 1.0 / lambda.host(i, j, k);
      }
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  const double ntot = static_cast<double>(kNx) * static_cast<double>(kNy) *
                      static_cast<double>(kNz);
  return ntot / total;
}

/**
 * \brief Voxel-weighted arithmetic mean over the WHOLE grid.
 *
 * `sum(lambda_voxel) / Ntot`, same global-reduction discipline as
 * global_harmonic_mean. This is the exact discrete answer for a load parallel
 * to the laminate's layers: the current paths along the layers are
 * independent conductances.
 *
 * \param lambda The local slab of the conductivity field.
 * \return The global voxel-weighted arithmetic mean.
 */
static double global_arithmetic_mean(const alouette::Field<double>& lambda) {
  double local = 0.0;
  for (int k = 0; k < lambda.extent(2); ++k) {
    for (int j = 0; j < lambda.extent(1); ++j) {
      for (int i = 0; i < lambda.extent(0); ++i) {
        local += lambda.host(i, j, k);
      }
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  const double ntot = static_cast<double>(kNx) * static_cast<double>(kNy) *
                      static_cast<double>(kNz);
  return total / ntot;
}

/**
 * \brief The two phase fractions COUNTED from the array (never assumed).
 *
 * A voxel counts as the low phase when its value is below the midpoint of the
 * two declared conductivities, the high phase otherwise; the counts travel in
 * global reductions, so this is the fraction of the whole grid. Counting from
 * the array is what keeps the reference honest if a fixture ever stops being
 * a 50/50 split.
 *
 * \param lambda The local slab of the conductivity field.
 * \param lam_lo The declared low-phase conductivity.
 * \param lam_hi The declared high-phase conductivity.
 * \return `{f_lo, f_hi}`, the global volume fractions.
 */
static std::array<double, 2> global_phase_fractions(
    const alouette::Field<double>& lambda, double lam_lo, double lam_hi) {
  const double mid = 0.5 * (lam_lo + lam_hi);
  double local_lo = 0.0;
  double local_hi = 0.0;
  for (int k = 0; k < lambda.extent(2); ++k) {
    for (int j = 0; j < lambda.extent(1); ++j) {
      for (int i = 0; i < lambda.extent(0); ++i) {
        if (lambda.host(i, j, k) < mid) {
          local_lo += 1.0;
        } else {
          local_hi += 1.0;
        }
      }
    }
  }
  double glo = 0.0;
  double ghi = 0.0;
  MPI_Allreduce(&local_lo, &glo, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&local_hi, &ghi, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  const double ntot = static_cast<double>(kNx) * static_cast<double>(kNy) *
                      static_cast<double>(kNz);
  return std::array<double, 2>{glo / ntot, ghi / ntot};
}

/**
 * \brief The GLOBAL arithmetic mean of a field, by MPI_Allreduce.
 *
 * The SPMD-correct form of the 2D exemplar's local mean: at np > 1 a single
 * slab's mean is not the grid mean, so the reduction must be global (house
 * rule 8). Used for the k = 0 bookkeeping of the iterate.
 *
 * \param f The field (a local slab).
 * \return The mean over the full kNx*kNy*kNz grid.
 */
static double global_mean_of(const alouette::Field<double>& f) {
  double local = 0.0;
  for (int k = 0; k < f.extent(2); ++k) {
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = 0; i < f.extent(0); ++i) {
        local += f.host(i, j, k);
      }
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  const double ntot = static_cast<double>(kNx) * static_cast<double>(kNy) *
                      static_cast<double>(kNz);
  return total / ntot;
}

/**
 * \brief Add the deterministic noise to every axis' iterate (3D extension of
 *        the 2D exemplar's helper).
 *
 * `gradient(a).host(i,j,k) += A sin(2 pi i / Nx) cos(2 pi j / Ny)
 * cos(2 pi kz / Nz)` with A = kNoiseAmplitude and `kz = z0 + k` the GLOBAL z
 * index. The phase factors are the GLOBAL grid's, so at np > 1 the composed
 * field stays one periodic mode across slab boundaries; the product form has
 * zero mean, so it moves the iterate OFF the answer without confounding the
 * k = 0 bookkeeping measured separately. Call AFTER set_applied_gradient,
 * which resets the iterate to eps = E.
 *
 * \param cell The solver; its non-const gradient(axis) views are perturbed.
 * \param z0   Global z index of the slab's local k = 0 (noise phase).
 */
static void perturb_iterate(alouette::homogenization::thermal::ThermalCell& cell, int z0) {
  for (int a = 0; a < cell.d(); ++a) {
    alouette::Field<double>& eps = cell.gradient(a);
    for (int k = 0; k < eps.extent(2); ++k) {
      for (int j = 0; j < eps.extent(1); ++j) {
        for (int i = 0; i < eps.extent(0); ++i) {
          eps.host(i, j, k) +=
              kNoiseAmplitude *
              std::sin(kTwoPi * static_cast<double>(i) /
                       static_cast<double>(kNx)) *
              std::cos(kTwoPi * static_cast<double>(j) /
                       static_cast<double>(kNy)) *
              std::cos(kTwoPi * static_cast<double>(z0 + k) /
                       static_cast<double>(kNz));
        }
      }
    }
  }
}

/**
 * \brief Apply a unit load, optionally perturb the iterate, solve to tolerance.
 *
 * Order matters: set_applied_gradient resets eps to E and clears the Anderson
 * history, so the noise must follow it. The noisy start is what forces the
 * iteration to FIND the solution -- a clean start on the parallel laminate
 * sits on eps = E and that half of the gate would pass vacuously (design note
 * section 6).
 *
 * \param cell     The solver (constructed; the load column is written in place).
 * \param E        The applied unit load.
 * \param label    Case label for the printed line and failure messages.
 * \param rank     This process's MPI rank (only rank 0 prints the line).
 * \param z0       Global z index of the slab's local k = 0 (noise phase).
 * \param max_iter Outer-iteration budget.
 * \param eta_tol  Convergence tolerance on the monitor eta.
 * \param noisy    True to start from the perturbed iterate.
 * \return Number of failed checks (0 on a converged solve that iterated).
 */
static int load_solve(alouette::homogenization::thermal::ThermalCell& cell,
                      const std::array<double, 3>& E, const char* label,
                      int rank, int z0, int max_iter, double eta_tol,
                      bool noisy) {
  cell.set_applied_gradient(E);
  if (noisy) {
    perturb_iterate(cell, z0);
  }
  const bool converged = cell.solve(max_iter, eta_tol);
  if (rank == 0) {
    std::printf("   %-24s iterations=%-6d eta=%.3e converged=%s\n", label,
                cell.iterations(), cell.residual(), converged ? "yes" : "no");
  }
  int fails = 0;
  fails += check(converged, (std::string(label) +
                             ": solve() must converge within the budget")
                                .c_str());
  fails += check(cell.iterations() >= 1,
                 (std::string(label) +
                  ": the solve must run at least one iteration")
                     .c_str());
  return fails;
}

/**
 * \brief The Hashin-Shtrikman bounds in dimension d (design note section 3(e)).
 *
 * For lam_lo < lam_hi and a fraction f_hi of the high-conductivity phase:
 * \verbatim
 * lambda_HS- = lam_lo + f_hi / ( 1/(lam_hi - lam_lo) + (1 - f_hi)/(d lam_lo) )
 * lambda_HS+ = lam_hi + (1 - f_hi) / ( 1/(lam_lo - lam_hi) + f_hi/(d lam_hi) )
 * \endverbatim
 * The caller supplies d, and that is the point: the bounds widen with the
 * dimension, so running a 3D fixture against the 2D formulas would admit
 * values the 3D problem cannot produce (the note's named trap).
 *
 * \param lam_lo Conductivity of the low phase (lam_lo < lam_hi).
 * \param lam_hi Conductivity of the high phase.
 * \param f_hi   Volume fraction of the high phase (measured, not assumed).
 * \param d      The dimension (1, 2, 3, ...).
 * \param lower  OUT: lambda_HS-.
 * \param upper  OUT: lambda_HS+.
 */
static void hs_bounds(double lam_lo, double lam_hi, double f_hi, double d,
                      double& lower, double& upper) {
  const double f_lo = 1.0 - f_hi;
  lower = lam_lo + f_hi / (1.0 / (lam_hi - lam_lo) + f_lo / (d * lam_lo));
  upper = lam_hi + f_lo / (1.0 / (lam_lo - lam_hi) + f_hi / (d * lam_hi));
}

/**
 * \brief A two-sided Hashin-Shtrikman check in the gold-print style.
 *
 * gold.h has check_le for "computed <= limit" but no "computed >= bound", and
 * an HS gate needs both sides at once; this helper prints the computed value,
 * the interval and BOTH margins (the gate is registered to print them).
 *
 * \param name     Label printed in the GOLD line.
 * \param computed The value under test.
 * \param lo_bound Inclusive lower bound.
 * \param hi_bound Inclusive upper bound.
 * \return 0 if the value lies inside the interval, 1 otherwise.
 */
static int check_bound(const char* name, double computed, double lo_bound,
                       double hi_bound) {
  const bool ok = (computed >= lo_bound) && (computed <= hi_bound);
  std::printf(
      "  GOLD %-32s computed=%-19.12g in [%.12g, %.12g] margin_lower=%-9.2e "
      "margin_upper=%-9.2e %s\n",
      name, computed, lo_bound, hi_bound, computed - lo_bound,
      hi_bound - computed, ok ? "ok" : "MISMATCH");
  return ok ? 0 : 1;
}

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  int failures = 0;

  // ---- the slab convention ------------------------------------------------
  // Rank r owns global z in [r * Nz / np, (r + 1) * Nz / np) for this
  // single-axis z-split; the ranges must tile the axis exactly once. The
  // ThermalCell constructor independently validates the SHAPE against the
  // backend's inbox, so a wrong convention is a loud throw and not a wrong
  // answer.
  int z0 = 0;
  int nz_local = 0;
  slab_z_range(rank, np, z0, nz_local);
  int nz_sum = 0;
  MPI_Allreduce(&nz_local, &nz_sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  failures += check(nz_sum == kNz,
                    "the slab z-ranges must tile the global axis exactly once");
  std::printf("   np=%d: rank %d owns global z in [%d, %d)\n", np, rank, z0,
              z0 + nz_local);

  const alouette::SpectralGrid grid(kNx, kNy, kNz, kLx, kLy, kLz);

  // ---------------- fixture 1: z-aligned laminate --------------------------
  {
    alouette::Field<double> lambda("lambda_lam3d", kNx, kNy, nz_local);
    fill_lambda_laminate(lambda, z0);

    // References recomputed in-test over all 64^3 voxels (global reductions),
    // with the fractions COUNTED from the array.
    const double ref_harmonic = global_harmonic_mean(lambda);
    const double ref_arithmetic = global_arithmetic_mean(lambda);
    const std::array<double, 2> frac =
        global_phase_fractions(lambda, kLam1, kLam2);
    const double ref_harmonic_counts =
        1.0 / (frac[0] / kLam1 + frac[1] / kLam2);
    const double ref_arithmetic_counts =
        frac[0] * kLam1 + frac[1] * kLam2;

    if (rank == 0) {
      std::printf("\n-- 3D laminate along z: kz < %d -> lam1=%g, kz >= %d -> "
                  "lam2=%g (h = 1, np = %d)\n",
                  kLaminateSplitK, kLam1, kLaminateSplitK, kLam2, np);
      std::printf("   voxel fractions counted from the array: f1=%.17g "
                  "f2=%.17g\n",
                  frac[0], frac[1]);
      std::printf("   references from all 64^3 voxels: harmonic=%.17g "
                  "arithmetic=%.17g\n",
                  ref_harmonic, ref_arithmetic);
    }
    // The counted-fraction form IS the definition of the weighted means; the
    // check pins that the two independent evaluations agree.
    failures += gold::check("lam3d.ref_harmonic_counts", ref_harmonic_counts,
                            ref_harmonic, kReferenceCrossTol);
    failures += gold::check("lam3d.ref_arithmetic_counts",
                            ref_arithmetic_counts, ref_arithmetic,
                            kReferenceCrossTol);

    alouette::homogenization::thermal::ThermalCell cell(grid, alouette::Runtime::mpi_comm(),
                                        lambda);
    failures += check(cell.d() == 3,
                      "a 64^3 grid must produce the 3D cell problem (d == 3)");

    // SERIES: layers normal to z, load along z -> the harmonic mean. The
    // noisy start matters most here: the iteration must settle onto a
    // NON-uniform solution.
    failures += load_solve(cell, {0.0, 0.0, 1.0}, "lam3d series (e_z)", rank,
                           z0, kLamMaxIter, kLamEtaTol, true);
    failures += gold::check("lam3d.series_lamzz", cell.effective(2, 2),
                            ref_harmonic, kRelTol);

    // k = 0 bookkeeping (the m4.mean_gradient gate in miniature), in its
    // SPMD-correct form: the GLOBAL mean of eps_i equals E_i to roundoff.
    // E = e_z here, so the three references are 0, 0 and 1.
    const double mean_x = global_mean_of(cell.gradient(0));
    const double mean_y = global_mean_of(cell.gradient(1));
    const double mean_z = global_mean_of(cell.gradient(2));
    if (rank == 0) {
      std::printf("   mean-gradient bookkeeping (global, E = e_z): "
                  "<eps_0>=%.17g <eps_1>=%.17g <eps_2>=%.17g\n",
                  mean_x, mean_y, mean_z);
    }
    failures += gold::check_abs("lam3d.mean_eps_x", mean_x, 0.0,
                                kMeanGradientTol);
    failures += gold::check_abs("lam3d.mean_eps_y", mean_y, 0.0,
                                kMeanGradientTol);
    failures += gold::check_abs("lam3d.mean_eps_z", mean_z, 1.0,
                                kMeanGradientTol);

    // PARALLEL: layers tangent to the load, load along x -> arithmetic mean.
    // The exact solution here is eps = E, so the noisy start is the whole
    // point of the fixture.
    failures += load_solve(cell, {1.0, 0.0, 0.0}, "lam3d parallel (e_x)", rank,
                           z0, kLamMaxIter, kLamEtaTol, true);
    failures += gold::check("lam3d.parallel_lamxx", cell.effective(0, 0),
                            ref_arithmetic, kRelTol);
  }

  // ---------------- fixture 2: 25% sphere inclusion ------------------------
  {
    // The bound evaluator's unit asserts (design note section 3(e)): at d = 1
    // BOTH bounds collapse to the harmonic mean; as d grows they tend to the
    // arithmetic mean (d = 1e12 leaves a remainder of order 1/d ~ 1e-9, so
    // that side uses an absolute 1e-6). Exercise them on the same materials
    // the fixture uses.
    {
      const double f_hi_self = 0.25;
      const double f_lo_self = 1.0 - f_hi_self;
      const double mix_harmonic =
          1.0 / (f_lo_self / kLam1 + f_hi_self / kLam2);
      const double mix_arithmetic = f_lo_self * kLam1 + f_hi_self * kLam2;
      double lo = 0.0;
      double hi = 0.0;
      hs_bounds(kLam1, kLam2, f_hi_self, 1.0, lo, hi);
      failures += gold::check("hs_selfcheck.d1_lower", lo, mix_harmonic, 1e-12);
      failures += gold::check("hs_selfcheck.d1_upper", hi, mix_harmonic, 1e-12);
      hs_bounds(kLam1, kLam2, f_hi_self, 1e12, lo, hi);
      failures +=
          gold::check_abs("hs_selfcheck.dinf_lower", lo, mix_arithmetic, 1e-6);
      failures +=
          gold::check_abs("hs_selfcheck.dinf_upper", hi, mix_arithmetic, 1e-6);
    }

    alouette::Field<double> lambda("lambda_sphere3d", kNx, kNy, nz_local);
    fill_lambda_sphere(lambda, z0);

    // The MEASURED voxel fraction drives the bounds; it differs from the
    // continuum 0.25 by the staircase cut.
    const std::array<double, 2> frac =
        global_phase_fractions(lambda, kLam1, kLam2);
    const double f_hi = frac[1];
    double hs_lo = 0.0;
    double hs_hi = 0.0;
    hs_bounds(kLam1, kLam2, f_hi, 3.0, hs_lo, hs_hi);

    if (rank == 0) {
      std::printf("\n-- 3D sphere: R=%.15g centred at (%g,%g,%g), lam2=%g "
                  "inside, lam1=%g outside (np = %d)\n",
                  kDiskRadius, kDiskCenter, kDiskCenter, kDiskCenter, kLam2,
                  kLam1, np);
      std::printf("   measured voxel fraction f_inside=%.17g; d = 3 HS bounds "
                  "[%.17g, %.17g]\n",
                  f_hi, hs_lo, hs_hi);
    }
    gold::record("disk3d.f_inside", f_hi);
    gold::record("disk3d.hs_lower", hs_lo);
    gold::record("disk3d.hs_upper", hs_hi);

    alouette::homogenization::thermal::ThermalCell cell(grid, alouette::Runtime::mpi_comm(),
                                        lambda);
    failures += check(cell.d() == 3,
                      "a 64^3 grid must produce the 3D cell problem (d == 3)");

    // Load e_x: the diagonal entry lambda*_xx is the one the bounds bracket.
    // A clean start is right here: the sphere's solution is NOT eps = E, so
    // there is nothing vacuous to protect against.
    failures += load_solve(cell, {1.0, 0.0, 0.0}, "disk3d load e_x", rank, z0,
                           kDiskMaxIter, kDiskEtaTol, false);
    failures += check_bound("disk3d.hs_xx", cell.effective(0, 0), hs_lo,
                            hs_hi);
    // Column 0's off-diagonals are fresh from this solve; for an isotropic
    // (cubic) sphere they are zero. Recorded, not gated.
    gold::record("disk3d.lam_yx", cell.effective(1, 0));
    gold::record("disk3d.lam_zx", cell.effective(2, 0));

    // Load e_z: the same physical quantity on the decomposition axis, and the
    // load that pairs with the z-split's halo. lambda*_zz must sit in the
    // same interval, and (cubic symmetry of the voxelised sphere) equal
    // lambda*_xx to the solve tolerance; the gap is recorded as evidence.
    const double lam_xx = cell.effective(0, 0);
    failures += load_solve(cell, {0.0, 0.0, 1.0}, "disk3d load e_z", rank, z0,
                           kDiskMaxIter, kDiskEtaTol, false);
    failures += check_bound("disk3d.hs_zz", cell.effective(2, 2), hs_lo,
                            hs_hi);
    gold::record("disk3d.lam_xz", cell.effective(0, 2));
    gold::record("disk3d.lam_yz", cell.effective(1, 2));
    if (rank == 0) {
      std::printf("   isotropy gap lam_xx - lam_zz = %.6e (recorded)\n",
                  lam_xx - cell.effective(2, 2));
    }
    gold::record("disk3d.lamxx_minus_lamzz", lam_xx - cell.effective(2, 2));
  }

  int total = 0;
  // MAX, not SUM: every rank evaluates the same checks, so summing would
  // multiply one failure by np.
  MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (rank == 0) {
    if (total != 0) {
      std::fprintf(stderr, "FAIL: m4.three_d: %d check(s) failed\n", total);
    } else {
      std::printf("\nPASS: m4.three_d (3D laminate series/parallel exact, 3D "
                  "sphere inside the d = 3 HS bounds)\n");
    }
  }
  return total == 0 ? 0 : 1;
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
