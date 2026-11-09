// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_r2c_cells.cxx
 * \brief Lane C r2c cell gates: the M4 scalar cell, the M6 composite
 *        precompute and the residual monitor through the Hermitian half
 *        spectrum.
 * \author Tommaso Barani
 *
 * docs/DESIGN_R2C.md section 6 registers the cell-side gates for the r2c
 * landing, and section 11 (A3/A5/A7) fixes the mechanics they check. One
 * binary, four argv modes (the `test_m6_rule` pattern), so one target serves
 * the four ctest entries:
 *
 *   - `m4.r2c_laminate` (mode `laminate`, serial). The voxel-aligned
 *     laminate fixtures of `m4.laminate_2d` solved through `FftKind::R2C`.
 *     The r2c effective conductivity reproduces the c2c solve to 1e-10 (the
 *     note's registered anchor) AND the exact discrete harmonic/arithmetic
 *     references to the exemplar's 1e-8: the second comparison is what makes
 *     the first one a cross-check rather than a shared-bug detector -- a
 *     defect that moved both backends in the same direction still fails
 *     against the exact bond-network answer.
 *   - `r2c.residual_parity` (mode `residual`, serial). The same cell state
 *     stepped through both backends with Anderson OFF and a FIXED iteration
 *     count. `ThermalCell::residual()` is the Willot eta_1 monitor assembled
 *     from `thermal::GreenOperator::residual_norm2_local`, whose Hermitian
 *     weights (weight 1 at `kx = 0` and `kx = Nx/2` for even `Nx`, 2
 *     elsewhere) are the object under test. The five-layer fixture's
 *     polarisation has no `kx = 0` energy (a divergence vanishes there), so
 *     a missing or doubled weight moves the monitor by O(1); the fixed count
 *     removes the convergence tolerance from the comparison, because both
 *     runs report the monitor of the SAME iteration.
 *   - `m4.r2c_mean_gradient_np4` (mode `mean_gradient`, mpi at np = 4). The
 *     `m4.mean_gradient` analogue through r2c at np greater than 1: the disk
 *     inclusion, both unit loads, the converged global mean of the iterate
 *     against E to 1e-12. This is the k = 0 injection pin -- the driver
 *     receives the backend's `outbox_low()` (A3), and at np greater than 1 a
 *     wrong global corner would pollute a NON-DC mode. The means are global
 *     reductions (house rule 8), unlike the serial exemplar's direct sum.
 *   - `m6.r2c_normal` (mode `normal`, serial). `PhaseFieldMap` through
 *     `FftKind::R2C` on the `m6.normal_spectral` fixtures. The lever
 *     fraction and the band are real-space functions of `phi` and must be
 *     BITWISE equal between backends; the spectral normal must agree to
 *     1e-12, and on the analytic single/two-mode fields the r2c normal is
 *     additionally anchored against the continuum normal, so the parity
 *     comparison cannot pass by two matching mistakes.
 *
 * Every fixture is copied from the gate it mirrors (`test_m4_laminate_2d`,
 * `test_m4_mean_gradient`, `test_m6_rule`) rather than shared: a gate owns
 * its fixture, and the tolerances here are pre-registered independently of
 * the c2c ones. The m6 fixtures come from `tests/reference/m6_reference.h`,
 * the same reference header the c2c normal gate consumes.
 */
#include "alouette/core/CellSupport.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "gold.h"
#include "m6_reference.h"

namespace {

using alouette::Field;
using alouette::SpectralGrid;
using alouette::homogenization::composite::InterfaceGeometry;
using alouette::homogenization::composite::PhaseFieldMap;
using alouette::homogenization::thermal::FaceRule;
using alouette::homogenization::thermal::GreenOperatorKind;
using alouette::homogenization::thermal::ThermalCell;

// ---- the shared grid and constants --------------------------------------

/// Cells along x; the laminate layers are voxel-aligned along this axis and
/// the m6 fixtures are built on the same square box.
constexpr int kNx = 64;
/// Cells along y.
constexpr int kNy = 64;
/// Domain length along x (`h = 1` with `kNx = 64`).
constexpr double kLx = 64.0;
/// Domain length along y (`h = 1` with `kNy = 64`).
constexpr double kLy = 64.0;
/// 2 pi; a local constant because strict C++20 has no `M_PI`.
constexpr double kTwoPi = 6.283185307179586;
/// pi; the disk fixture's radius uses it.
constexpr double kPi = 3.14159265358979323846;

// ---- the laminate mode ---------------------------------------------------

/// Convergence tolerance on the monitor eta: the `m4.laminate_2d` control,
/// reused so the r2c solve stops at the same accuracy its c2c sibling pins.
constexpr double kEtaTol = 1e-10;
/// Outer-iteration budget per solve (the exemplar's pre-registration).
constexpr int kMaxIter = 2000;
/// Relative pin on the exact discrete laminate references: the exemplar's
/// `kRelTol` (the discrete answer is exact; only the solve and the mean-current
/// summation remain).
constexpr double kExactRelTol = 1e-8;
/// Relative pin on `lambda*(r2c)` against `lambda*(c2c)`: docs/DESIGN_R2C.md
/// section 6's registered cross-backend anchor for the cell solvers.
constexpr double kCrossBackendRelTol = 1e-10;

/// Amplitude of the deterministic noisy initial condition (design note
/// section 6): large enough that a clean start cannot be mistaken for a
/// converged solve.
constexpr double kNoiseAmplitude = 0.3;

/// Two-layer laminate: voxels with `i` below this get the first layer.
constexpr int kTwoLayerSplit = kNx / 2;
/// Conductivity of the first (low) layer in every laminate fixture.
constexpr double kLam1 = 1.0;
/// The tested second-layer conductivities: the exemplar's contrasts 10 and
/// 10^3.
constexpr int kTwoLayerCount = 2;
constexpr double kTwoLayerLam2[kTwoLayerCount] = {10.0, 1000.0};

/// Five-layer laminate, voxel-aligned widths (sum: 64 = kNx) and lambdas.
constexpr int kFiveLayerCount = 5;
constexpr int kFiveLayerWidths[kFiveLayerCount] = {8, 16, 8, 16, 16};
constexpr double kFiveLayerLambdas[kFiveLayerCount] = {1.0, 10.0, 1.0, 1000.0,
                                                       1.0};
static_assert(kFiveLayerWidths[0] + kFiveLayerWidths[1] +
                      kFiveLayerWidths[2] + kFiveLayerWidths[3] +
                      kFiveLayerWidths[4] ==
                  kNx,
              "the five-layer widths must tile the whole x extent exactly");

// ---- the residual-parity mode -------------------------------------------

/// The fixed iteration count of the parity run: enough applications of the
/// operator that the iterate is non-uniform (the monitor then sees `kx != 0`
/// content), small enough that no roundoff can accumulate between the two
/// backends.
constexpr int kResidualIterations = 3;
/// Relative pin on `eta(r2c)` against `eta(c2c)`. The two monitors describe
/// states that agree to transform roundoff, so only the transform arithmetic
/// remains: the pin is three decades above the expected ~1e-15.
constexpr double kResidualParityTol = 1e-12;
/// Absolute pin on the per-component iterate difference after the fixed
/// count. The two states differ only by the transform's arithmetic; the
/// contrast-1000 fixture can amplify that roundoff through the operator, so
/// the pin sits one decade above the monitor's and still rejects any real
/// bookkeeping difference (which is O(1) or O(1e-3), never O(1e-11)).
constexpr double kResidualFieldTol = 1e-11;

// ---- the mean-gradient mode ---------------------------------------------

/// Convergence tolerance on the monitor eta: the `m4.mean_gradient` control.
constexpr double kMeanEtaTol = 1e-8;
/// Outer-iteration budget per solve (the `m4.mean_gradient` control).
constexpr int kMeanMaxIter = 20000;
/// Bound on `|mean(eps_i) - E_i|`: the k = 0 injection is exact by
/// construction, so only the global reduction's summation order remains (the
/// c2c gate measured 3.44e-15).
constexpr double kMeanGradientTol = 1e-12;

/// The disk's area fraction (Willot's 25% fixture, copied from
/// `test_m4_mean_gradient`).
constexpr double kDiskAreaFraction = 0.25;
/// The disk's SQUARED radius, `r^2 = 64^2 f / pi` (the exemplar's form).
constexpr double kDiskRadiusSquared = kLx * kLy * kDiskAreaFraction / kPi;
/// The disk centre in index space (`h = 1`, so the index is the coordinate).
constexpr double kDiskCentre = 32.0;
/// Conductivity of the matrix.
constexpr double kDiskMatrix = 1.0;
/// Conductivity of the inclusion (contrast 100, the exemplar's fixture).
constexpr double kDiskInclusion = 100.0;

// ---- the normal mode -----------------------------------------------------

/// Pin on the c2c-vs-r2c normal agreement: docs/DESIGN_R2C.md section 6's
/// registered "spectral normal bit-comparable" anchor (the transforms differ
/// at roundoff, so this is the tightest honest pin).
constexpr double kNormalParityTol = 1e-12;
/// The analytic-normal pin of `m6.normal_spectral` (`kModeWorstTol` there):
/// the single-mode field is a Fourier mode and the spectral derivative is
/// exact, so only roundoff remains. Measured 3.68e-14 (single) and 3.14e-13
/// (two modes) on the c2c backend; the pin matches the c2c gate's.
constexpr double kNormalAnalyticTol = 2e-12;

/**
 * \brief One boolean gate: print on failure and count it in the caller.
 *
 * Numeric comparisons go through `gold::check*` (computed AND reference
 * printed); this helper carries only the conditions with no reference value,
 * e.g. "the solve converged" or an exact count equality.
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
 * \brief Build a `ThermalCell` on the given transform kind with the gates'
 *        fixed operator controls.
 *
 * WillotFD (the derived operator), the harmonic face rule (the exact
 * laminate limit), the midpoint reference (`lambda_ref` NaN, Willot eq. 12)
 * and Anderson selected by the caller -- the fixture decides, never the
 * defaults' drift.
 *
 * \param grid          The spectral grid.
 * \param comm          The MPI communicator (opaque void*).
 * \param lambda        The voxel conductivity field.
 * \param kind          Which FFT the backend implements.
 * \param use_anderson  Whether to mix with AA(5).
 * \return The constructed cell (guaranteed elision: no move is required).
 */
static ThermalCell make_cell(const SpectralGrid& grid, void* comm,
                             const Field<double>& lambda,
                             alouette::FftKind kind, bool use_anderson) {
  return ThermalCell(grid, comm, lambda, GreenOperatorKind::WillotFD,
                     FaceRule::HarmonicMean,
                     std::numeric_limits<double>::quiet_NaN(), use_anderson,
                     kind);
}

/**
 * \brief Fill a two-layer laminate: `i` below `kTwoLayerSplit` gets `lam1`.
 * \param f    The voxel conductivity field (2D, kNx x kNy).
 * \param lam1 Conductivity of the first layer.
 * \param lam2 Conductivity of the second layer.
 */
static void fill_two_layer(Field<double>& f, double lam1, double lam2) {
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      f.host(i, j) = (i < kTwoLayerSplit) ? lam1 : lam2;
    }
  }
}

/**
 * \brief Fill the five-layer laminate from the width/lambda tables.
 * \param f The voxel conductivity field (2D, kNx x kNy).
 */
static void fill_five_layer(Field<double>& f) {
  int x0 = 0;
  for (int layer = 0; layer < kFiveLayerCount; ++layer) {
    const int x1 = x0 + kFiveLayerWidths[layer];
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = x0; i < x1; ++i) {
        f.host(i, j) = kFiveLayerLambdas[layer];
      }
    }
    // ADVANCE THE LAYER ORIGIN (the exemplar's line; `test_m4_mean_gradient`
    // records the divergence its omission caused).
    x0 = x1;
  }
}

/**
 * \brief Fill THIS RANK'S slab with the disk fixture in GLOBAL index space.
 *
 * The cell constructor validates `lambda_voxels` against the backend's inbox,
 * so at np greater than 1 the fixture must be one local slab per rank,
 * positioned by the slab's GLOBAL origin. The origin comes from the backend
 * (the only authority on the decomposition), never from a re-derived rank
 * arithmetic.
 *
 * \param f           The local slab (extents from `FftBackend::inbox_*`).
 * \param low         The slab's GLOBAL low corner.
 * \param lam_inside  Conductivity of the disk.
 * \param lam_outside Conductivity of the matrix.
 */
static void fill_disk_local(Field<double>& f, const std::array<int, 3>& low,
                            double lam_inside, double lam_outside) {
  for (int j = 0; j < f.extent(1); ++j) {
    const double dj = static_cast<double>(low[1] + j) - kDiskCentre;
    for (int i = 0; i < f.extent(0); ++i) {
      const double di = static_cast<double>(low[0] + i) - kDiskCentre;
      f.host(i, j) = (di * di + dj * dj <= kDiskRadiusSquared) ? lam_inside
                                                               : lam_outside;
    }
  }
}

/**
 * \brief Voxel-weighted harmonic mean `N / Sum(1 / lambda_voxel)`, recomputed
 *        independently from the fixture array (the exact series reference).
 *
 * SERIAL ONLY: the sum runs over this rank's slab, so at np greater than 1 it
 * is not the global reference. The laminate mode is registered serial for
 * exactly this reason (the exemplar's convention).
 *
 * \param lambda The voxel conductivity field.
 * \return `N / Sum(1 / lambda_voxel)` over the field's cells.
 */
static double harmonic_mean(const Field<double>& lambda) {
  double inv_sum = 0.0;
  for (int j = 0; j < lambda.extent(1); ++j) {
    for (int i = 0; i < lambda.extent(0); ++i) {
      inv_sum += 1.0 / lambda.host(i, j);
    }
  }
  const double n = static_cast<double>(lambda.extent(0)) *
                   static_cast<double>(lambda.extent(1));
  return n / inv_sum;
}

/**
 * \brief Voxel-weighted arithmetic mean `Sum(lambda_voxel) / N`, recomputed
 *        independently from the fixture array (the exact parallel reference).
 *
 * SERIAL ONLY, for the same reason as `harmonic_mean`.
 *
 * \param lambda The voxel conductivity field.
 * \return `Sum(lambda_voxel) / N` over the field's cells.
 */
static double arithmetic_mean(const Field<double>& lambda) {
  double sum = 0.0;
  for (int j = 0; j < lambda.extent(1); ++j) {
    for (int i = 0; i < lambda.extent(0); ++i) {
      sum += lambda.host(i, j);
    }
  }
  const double n = static_cast<double>(lambda.extent(0)) *
                   static_cast<double>(lambda.extent(1));
  return sum / n;
}

/**
 * \brief Add the design note's deterministic noise to every axis' iterate.
 *
 * `gradient(a).host(i,j) += A sin(2 pi i / Nx) cos(2 pi j / Ny)` with
 * A = `kNoiseAmplitude`. Zero mean and periodic, so it moves the iterate OFF
 * the answer without confounding the k = 0 bookkeeping. Call AFTER
 * `set_applied_gradient`, which resets the iterate to eps = E.
 *
 * At np greater than 1 the index is the LOCAL slab index: the noise only has
 * to move the iterate off the answer, and the mean is re-pinned afterwards.
 *
 * \param cell The solver; its non-const `gradient(axis)` views are perturbed.
 */
static void perturb_iterate(ThermalCell& cell) {
  for (int a = 0; a < cell.d(); ++a) {
    Field<double>& eps = cell.gradient(a);
    for (int j = 0; j < eps.extent(1); ++j) {
      for (int i = 0; i < eps.extent(0); ++i) {
        eps.host(i, j) +=
            kNoiseAmplitude *
            std::sin(kTwoPi * static_cast<double>(i) /
                     static_cast<double>(kNx)) *
            std::cos(kTwoPi * static_cast<double>(j) /
                     static_cast<double>(kNy));
      }
    }
  }
}

/**
 * \brief Apply a unit load, perturb the iterate, and solve.
 *
 * Order matters: `set_applied_gradient` resets eps to E and clears the
 * Anderson history, so the noise must follow it.
 *
 * \param cell     The solver (constructed; the load column is written).
 * \param E        The applied unit load.
 * \param label    Case label for the printed line and failure messages.
 * \param max_iter Maximum outer iterations.
 * \param eta_tol  Convergence tolerance on the monitor eta.
 * \return Number of failed checks (0 on a converged solve that iterated).
 */
static int load_solve_noisy(ThermalCell& cell,
                            const std::array<double, 3>& E, const char* label,
                            int max_iter, double eta_tol) {
  cell.set_applied_gradient(E);
  perturb_iterate(cell);
  const bool converged = cell.solve(max_iter, eta_tol);
  std::printf("   %-24s iterations=%-6d eta=%.3e converged=%s\n", label,
              cell.iterations(), cell.residual(), converged ? "yes" : "no");
  int fails = 0;
  fails += check(converged, (std::string(label) +
                             ": solve() must converge from the noisy iterate")
                                .c_str());
  fails += check(cell.iterations() >= 1,
                 (std::string(label) +
                  ": the noisy start must force at least one iteration")
                     .c_str());
  return fails;
}

// ---------------------------------------------------------------------------
// Mode `laminate`: m4.r2c_laminate
// ---------------------------------------------------------------------------

/**
 * \brief Solve one load on both backends and compare the effective entry.
 *
 * Three statements per load: the r2c solve converged on the same fixture,
 * its `lambda*_{jj}` reproduces the c2c solve (the registered cross-backend
 * anchor), and it reproduces the exact discrete bond-network reference (the
 * independent answer the c2c gate itself pins).
 *
 * \param c2c   The c2c cell (load column written in place).
 * \param r2c   The r2c cell (load column written in place).
 * \param E     The applied unit load.
 * \param row   The loaded axis (the row and column of the compared entry).
 * \param tag   Fixture tag for the GOLD sample names.
 * \param load  Load label (`series` or `parallel`).
 * \param exact The exact discrete reference for this load.
 * \return The number of failed checks.
 */
static int compare_load(ThermalCell& c2c, ThermalCell& r2c,
                        const std::array<double, 3>& E, int row,
                        const char* tag, const char* load, double exact) {
  int failures = 0;
  const std::string base = std::string(tag) + "." + load;
  failures += load_solve_noisy(c2c, E, (base + " c2c").c_str(), kMaxIter,
                               kEtaTol);
  failures += load_solve_noisy(r2c, E, (base + " r2c").c_str(), kMaxIter,
                               kEtaTol);
  const double c2c_value = c2c.effective(row, row);
  const double r2c_value = r2c.effective(row, row);
  std::printf("   %-24s lambda*_%d%d c2c=%.17g r2c=%.17g exact=%.17g\n",
              base.c_str(), row, row, c2c_value, r2c_value, exact);
  failures += gold::check((base + ".r2c_vs_c2c").c_str(), r2c_value, c2c_value,
                          kCrossBackendRelTol);
  failures += gold::check((base + ".r2c_exact").c_str(), r2c_value, exact,
                          kExactRelTol);
  return failures;
}

/**
 * \brief Run the two-load comparison on one voxel-conductivity fixture.
 *
 * \param grid          The spectral grid.
 * \param lambda        The voxel conductivity field (the fixture).
 * \param tag           Fixture tag for the GOLD sample names.
 * \param ref_series    The exact harmonic reference (load along x).
 * \param ref_parallel  The exact arithmetic reference (load along y).
 * \return The number of failed checks.
 */
static int run_laminate_case(const SpectralGrid& grid,
                             const Field<double>& lambda, const char* tag,
                             double ref_series, double ref_parallel) {
  void* comm = alouette::Runtime::mpi_comm();
  ThermalCell c2c = make_cell(grid, comm, lambda, alouette::FftKind::C2C,
                              true);
  ThermalCell r2c = make_cell(grid, comm, lambda, alouette::FftKind::R2C,
                              true);
  int failures = 0;
  // SERIES: layers normal to x, load along x -> the harmonic mean.
  failures += compare_load(c2c, r2c, {1.0, 0.0, 0.0}, 0, tag, "series",
                           ref_series);
  // PARALLEL: layers tangent to the load, load along y -> the arithmetic
  // mean. The noisy start is what forces the iteration to FIND eps = E
  // rather than sit on it (the exemplar's reasoning).
  failures += compare_load(c2c, r2c, {0.0, 1.0, 0.0}, 1, tag, "parallel",
                           ref_parallel);
  return failures;
}

/**
 * \brief Mode `laminate`: the exemplar's three fixtures through both
 *        backends.
 * \return The number of failed checks.
 */
static int run_laminate() {
  int failures = 0;
  const SpectralGrid grid(kNx, kNy, kLx, kLy);
  std::printf("-- m4.r2c_laminate: the m4.laminate_2d fixtures through the "
              "Hermitian half spectrum (np = 1)\n");

  for (int c = 0; c < kTwoLayerCount; ++c) {
    const double lam2 = kTwoLayerLam2[c];
    Field<double> lambda("lambda_2layer", kNx, kNy);
    fill_two_layer(lambda, kLam1, lam2);
    const double exact_series = harmonic_mean(lambda);
    const double exact_parallel = arithmetic_mean(lambda);
    char tag[32];
    std::snprintf(tag, sizeof(tag), "lam2x%g", lam2);
    std::printf("-- two-layer 50/50, lam1=%g lam2=%g: exact series=%.17g "
                "parallel=%.17g\n",
                kLam1, lam2, exact_series, exact_parallel);
    failures += run_laminate_case(grid, lambda, tag, exact_series,
                                  exact_parallel);
  }

  {
    Field<double> lambda("lambda_5layer", kNx, kNy);
    fill_five_layer(lambda);
    const double exact_series = harmonic_mean(lambda);
    const double exact_parallel = arithmetic_mean(lambda);
    std::printf("-- five-layer widths (8,16,8,16,16), lambdas "
                "(1,10,1,1000,1): exact series=%.17g parallel=%.17g\n",
                exact_series, exact_parallel);
    failures += run_laminate_case(grid, lambda, "lam5", exact_series,
                                  exact_parallel);
  }
  return failures;
}

// ---------------------------------------------------------------------------
// Mode `residual`: r2c.residual_parity
// ---------------------------------------------------------------------------

/**
 * \brief Mode `residual`: the monitor's Hermitian weighting, pinned directly.
 *
 * Both cells run the PLAIN scheme (Anderson off: its least-squares mixing is
 * an independent source of roundoff difference) for a FIXED iteration count.
 * A tolerance stop is deliberately avoided: it would let the two runs report
 * the monitor of DIFFERENT iterates, and the agreement of two different
 * iterates would be a tolerance statement, not a weighting statement. With
 * `eta_tol = 0` the loop runs exactly `kResidualIterations` steps unless the
 * monitor is exactly zero, which the assertions below exclude.
 *
 * The five-layer fixture is used because its polarisation is a function of x
 * that is NOT symmetric under the layer-width swap, so the stored half
 * spectrum carries energy in every `kx` class; and because a divergence's
 * `k = 0` component vanishes, the monitor's energy lives entirely at
 * `kx != 0`, where the weight-2 rule applies. An implementation that omitted
 * the weights (or doubled the Nyquist column) therefore moves eta by O(1).
 *
 * \return The number of failed checks.
 */
static int run_residual() {
  int failures = 0;
  const SpectralGrid grid(kNx, kNy, kLx, kLy);
  Field<double> lambda("lambda_5layer", kNx, kNy);
  fill_five_layer(lambda);
  void* comm = alouette::Runtime::mpi_comm();
  ThermalCell c2c = make_cell(grid, comm, lambda, alouette::FftKind::C2C,
                              false);
  ThermalCell r2c = make_cell(grid, comm, lambda, alouette::FftKind::R2C,
                              false);
  const std::array<double, 3> E = {1.0, 0.0, 0.0};
  c2c.set_applied_gradient(E);
  r2c.set_applied_gradient(E);
  const bool converged_c2c = c2c.solve(kResidualIterations, 0.0);
  const bool converged_r2c = r2c.solve(kResidualIterations, 0.0);
  std::printf("-- r2c.residual_parity: five-layer fixture, plain scheme, %d "
              "fixed iterations\n",
              kResidualIterations);
  std::printf("   c2c: eta=%.17g iterations=%d converged=%s\n",
              c2c.residual(), c2c.iterations(), converged_c2c ? "yes" : "no");
  std::printf("   r2c: eta=%.17g iterations=%d converged=%s\n",
              r2c.residual(), r2c.iterations(), converged_r2c ? "yes" : "no");
  failures += check(c2c.iterations() == kResidualIterations,
                    "the c2c parity run stopped before the fixed count");
  failures += check(r2c.iterations() == kResidualIterations,
                    "the r2c parity run stopped before the fixed count");
  failures += gold::check("residual_parity.eta", r2c.residual(),
                          c2c.residual(), kResidualParityTol);

  // The iterate itself must agree too: the monitor weights act on the
  // spectrum of the same state, so a state difference would mask or mimic a
  // weighting difference.
  double worst = 0.0;
  for (int a = 0; a < c2c.d(); ++a) {
    const Field<double>& x = c2c.gradient(a);
    const Field<double>& y = r2c.gradient(a);
    for (int j = 0; j < x.extent(1); ++j) {
      for (int i = 0; i < x.extent(0); ++i) {
        worst = std::max(worst, std::abs(x.host(i, j) - y.host(i, j)));
      }
    }
  }
  std::printf("   worst per-component iterate difference: %.3e\n", worst);
  failures += gold::check_le("residual_parity.iterate", worst,
                             kResidualFieldTol);
  return failures;
}

// ---------------------------------------------------------------------------
// Mode `mean_gradient`: m4.r2c_mean_gradient_np4
// ---------------------------------------------------------------------------

/**
 * \brief Mode `mean_gradient`: `<eps> = E` through the r2c backend.
 *
 * The disk fixture and both unit loads (the `m4.mean_gradient` fixtures) on
 * the r2c cell. Two things make this the distributed gate the note registers:
 * the fixture is built as ONE LOCAL SLAB PER RANK from the GLOBAL origin the
 * backend reports (a probe backend of the SAME kind -- A5 -- supplies the
 * inbox, then dies before the cell's plan exists), and the means are GLOBAL
 * reductions. A wrong global corner in the DC injection would write the load
 * into a non-DC mode on the ranks that do not own mode (0,0,0), breaking
 * exactly this mean while leaving every local field plausible.
 *
 * Anderson is on (the default): at convergence the iterate is the last MIXED
 * one, whose mean equals E only if the mixing weights satisfy the affine
 * constraint, so the gate also carries the AA bookkeeping of the serial
 * exemplar.
 *
 * \return The number of failed checks.
 */
static int run_mean_gradient() {
  int failures = 0;
  const SpectralGrid grid(kNx, kNy, kLx, kLy);
  void* comm = alouette::Runtime::mpi_comm();

  // The probe backend of the SAME kind as the cell (A5): its inbox is the
  // only authority on this rank's real slab. It is destroyed before the
  // cell's plan is built so only one plan is alive at a time.
  std::unique_ptr<alouette::FftBackend> probe = alouette::make_heffte_backend(
      alouette::FftKind::R2C, kNx, kNy, 1, comm);
  const std::array<int, 3> low = probe->inbox_low();
  const std::array<int, 3> high = probe->inbox_high();
  probe.reset();
  Field<double> lambda("lambda_disk", high[0] - low[0] + 1,
                       high[1] - low[1] + 1, high[2] - low[2] + 1);
  fill_disk_local(lambda, low, kDiskInclusion, kDiskMatrix);
  std::printf("   local real slab: %d x %d x %d at global (%d, %d, %d)\n",
              lambda.extent(0), lambda.extent(1), lambda.extent(2), low[0],
              low[1], low[2]);

  ThermalCell cell = make_cell(grid, comm, lambda, alouette::FftKind::R2C,
                               true);
  const double ntot = static_cast<double>(kNx) * static_cast<double>(kNy);
  std::printf("-- m4.r2c_mean_gradient_np4: disk inclusion (contrast %g), "
              "r2c backend\n",
              kDiskInclusion / kDiskMatrix);

  const std::array<double, 3> e_x = {1.0, 0.0, 0.0};
  const std::array<double, 3> e_y = {0.0, 1.0, 0.0};
  const std::array<std::array<double, 3>, 2> loads = {e_x, e_y};
  const char* labels[2] = {"disk E=e_x", "disk E=e_y"};
  const char* tag[2] = {"disk_ex", "disk_ey"};
  const int loaded[2] = {0, 1};

  for (int l = 0; l < 2; ++l) {
    failures += load_solve_noisy(cell, loads[static_cast<std::size_t>(l)],
                                 labels[l], kMeanMaxIter, kMeanEtaTol);
    for (int a = 0; a < 2; ++a) {
      const double mean = alouette::core::cell::global_mean(cell.gradient(a),
                                                            comm, ntot);
      const double reference = (a == loaded[l]) ? 1.0 : 0.0;
      const std::string name = std::string(tag[l]) + ".mean_eps_" +
                               (a == 0 ? "x" : "y");
      std::printf("   %-12s <eps_%d> = %.17g  (E_%d = %.17g)\n", labels[l], a,
                  mean, a, reference);
      failures += gold::check_abs(name.c_str(), mean, reference,
                                  kMeanGradientTol);
    }
  }
  return failures;
}

// ---------------------------------------------------------------------------
// Mode `normal`: m6.r2c_normal
// ---------------------------------------------------------------------------

/**
 * \brief Compare two interface geometries field by field.
 *
 * The lever fraction is a real-space function of `phi`, so between backends
 * it must be BITWISE equal; the normals differ only by the transform's
 * roundoff and are pinned; the counted monitors (band, fallback) are global
 * reductions of real-space predicates and must be equal exactly.
 *
 * \param c2c  The c2c precompute result.
 * \param r2c  The r2c precompute result.
 * \param tag  GOLD sample prefix.
 * \return The number of failed checks.
 */
static int compare_geometries(const InterfaceGeometry& c2c,
                              const InterfaceGeometry& r2c, const char* tag) {
  int failures = 0;
  double worst = 0.0;
  long f2_mismatch = 0;
  long band_mismatch = 0;
  for (int j = 0; j < c2c.f2.extent(1); ++j) {
    for (int i = 0; i < c2c.f2.extent(0); ++i) {
      const double fa = c2c.f2.host(i, j);
      const double fb = r2c.f2.host(i, j);
      if (fa != fb) {
        ++f2_mismatch;
      }
      const bool band_a = fa > 0.0 && fa < 1.0;
      const bool band_b = fb > 0.0 && fb < 1.0;
      if (band_a != band_b) {
        ++band_mismatch;
      }
      worst = std::max(worst, std::abs(c2c.nx.host(i, j) - r2c.nx.host(i, j)));
      worst = std::max(worst, std::abs(c2c.ny.host(i, j) - r2c.ny.host(i, j)));
      worst = std::max(worst, std::abs(c2c.nz.host(i, j) - r2c.nz.host(i, j)));
    }
  }
  std::printf("   %-16s c2c-vs-r2c normal worst %.3e, f2 mismatches %ld, "
              "band mismatches %ld\n",
              tag, worst, f2_mismatch, band_mismatch);
  failures += gold::check_le((std::string(tag) + ".normal_c2c_worst").c_str(),
                             worst, kNormalParityTol);
  failures += gold::check_abs((std::string(tag) + ".f2_mismatches").c_str(),
                              static_cast<double>(f2_mismatch), 0.0, 0.5);
  failures += gold::check_abs(
      (std::string(tag) + ".band_mismatches").c_str(),
      static_cast<double>(band_mismatch), 0.0, 0.5);
  failures += check(c2c.band_voxels == r2c.band_voxels,
                    (std::string(tag) +
                     ": the band counts differ between backends")
                        .c_str());
  failures += check(c2c.fallback_voxels == r2c.fallback_voxels,
                    (std::string(tag) +
                     ": the fallback counts differ between backends")
                        .c_str());
  return failures;
}

/**
 * \brief Compare a geometry's normal against the analytic gradient of the
 *        `m6.normal_spectral` single/two-mode fixtures.
 *
 * The analytic gradient is `a1 k1 cos(theta1)` plus an optional second mode
 * `a2 k2 cos(theta2)` (`a2 = 0` gives the single mode): the fixture's own
 * closed form, not a filter chosen after measuring. Voxels whose analytic
 * gradient is below the production floor take the fallback semantics (zero
 * normal, nearest well's fraction) and are asserted that way; the fallback
 * count must equal the stationary count.
 *
 * \param geometry The r2c precompute result.
 * \param phi      The fixture field.
 * \param tag      GOLD sample prefix.
 * \param kx1      x wavenumber of the first mode.
 * \param ky1      y wavenumber of the first mode.
 * \param a1       Amplitude of the first mode.
 * \param kx2      x wavenumber of the second mode (0 for the single mode).
 * \param ky2      y wavenumber of the second mode (0 for the single mode).
 * \param a2       Amplitude of the second mode (0 for the single mode).
 * \param h        The cell pitch.
 * \param wells    The coexistence pair (the fallback's nearest-well split).
 * \return The number of failed checks.
 */
static int check_analytic_normal(const InterfaceGeometry& geometry,
                                 const Field<double>& phi, const char* tag,
                                 double kx1, double ky1, double a1, double kx2,
                                 double ky2, double a2, double h,
                                 const m6ref::KnownWells& wells) {
  int failures = 0;
  double worst = 0.0;
  long stationary = 0;
  long fallback_mismatch = 0;
  long nz_nonzero = 0;
  const double wells_midpoint = wells.midpoint();
  for (int j = 0; j < phi.extent(1); ++j) {
    for (int i = 0; i < phi.extent(0); ++i) {
      const double x = (static_cast<double>(i) + 0.5) * h;
      const double y = (static_cast<double>(j) + 0.5) * h;
      const double cos1 = std::cos(kx1 * x + ky1 * y);
      const double cos2 = std::cos(kx2 * x - ky2 * y);
      const double gx = a1 * kx1 * cos1 + a2 * kx2 * cos2;
      const double gy = a1 * ky1 * cos1 - a2 * ky2 * cos2;
      const double magnitude = std::hypot(gx, gy);
      if (geometry.nz.host(i, j) != 0.0) {
        ++nz_nonzero;
      }
      if (magnitude <= m6ref::kGradFloor) {
        ++stationary;
        const double expected = (phi.host(i, j) > wells_midpoint) ? 1.0 : 0.0;
        if (geometry.nx.host(i, j) != 0.0 ||
            geometry.ny.host(i, j) != 0.0 ||
            geometry.f2.host(i, j) != expected) {
          ++fallback_mismatch;
        }
        continue;
      }
      worst = std::max(worst, std::abs(geometry.nx.host(i, j) - gx / magnitude));
      worst = std::max(worst, std::abs(geometry.ny.host(i, j) - gy / magnitude));
    }
  }
  std::printf("   %-16s r2c-vs-analytic worst %.3e, stationary %ld, "
              "fallbacks %ld, nz!=0 %ld\n",
              tag, worst, stationary, geometry.fallback_voxels, nz_nonzero);
  failures += gold::check_le((std::string(tag) + ".analytic_worst").c_str(),
                             worst, kNormalAnalyticTol);
  failures += check(geometry.fallback_voxels == stationary,
                    (std::string(tag) +
                     ": the r2c fallback set is not the stationary set")
                        .c_str());
  failures += check(fallback_mismatch == 0,
                    (std::string(tag) +
                     ": an r2c fallback voxel has a non-zero normal or the "
                     "wrong nearest well")
                        .c_str());
  failures += check(nz_nonzero == 0,
                    (std::string(tag) + ": a 2D normal has a non-zero nz")
                        .c_str());
  return failures;
}

/**
 * \brief The physical wave number of a spectral image index.
 * \param grid  The spectral grid.
 * \param image The integer image index (`0 .. Nx-1`).
 * \return The wave number, with the upper half mapped to negative
 *         frequencies (the house convention).
 */
static double wave_number(const SpectralGrid& grid, int image) {
  return kTwoPi / grid.Lx *
         static_cast<double>((image <= grid.Nx / 2) ? image
                                                    : image - grid.Nx);
}

/**
 * \brief Mode `normal`: the m6 fixtures through both backends.
 *
 * Fixtures, mirroring `m6.normal_spectral`: the single-mode and two-mode
 * analytic fields (strong anchors: the sampled field IS a Fourier mode, so
 * the spectral normal is exact to roundoff) and the default tilted tanh (a
 * 1-2 voxel interface, where the continuum normal is aliasing-dominated --
 * `m6.normal_spectral`'s first finding -- so only the backend parity and the
 * counted monitors are gated there).
 *
 * \return The number of failed checks.
 */
static int run_normal() {
  int failures = 0;
  const SpectralGrid grid(kNx, kNy, kLx, kLy);
  void* comm = alouette::Runtime::mpi_comm();
  const m6ref::KnownWells wells{};
  PhaseFieldMap map_c2c(grid, comm, wells.c1, wells.c2,
                        alouette::FftKind::C2C);
  PhaseFieldMap map_r2c(grid, comm, wells.c1, wells.c2,
                        alouette::FftKind::R2C);
  const double h = grid.Lx / static_cast<double>(grid.Nx);
  std::printf("-- m6.r2c_normal: the m6.normal_spectral fixtures through "
              "the Hermitian half spectrum (np = 1)\n");

  // ---- the single mode: one stationary line pair, excluded and asserted ----
  {
    const int image_x = 3;
    const int image_y = 1;
    const double kx = wave_number(grid, image_x);
    const double ky = wave_number(grid, image_y);
    const double amplitude = 0.15;
    Field<double> phi("phi", kNx, kNy);
    for (int j = 0; j < grid.Ny; ++j) {
      for (int i = 0; i < grid.Nx; ++i) {
        const double x = (static_cast<double>(i) + 0.5) * h;
        const double y = (static_cast<double>(j) + 0.5) * h;
        phi.host(i, j) = 0.5 + amplitude * std::sin(kx * x + ky * y);
      }
    }
    const InterfaceGeometry geometry_c2c = map_c2c.compute(phi);
    const InterfaceGeometry geometry_r2c = map_r2c.compute(phi);
    failures += compare_geometries(geometry_c2c, geometry_r2c, "single_mode");
    failures += check_analytic_normal(geometry_r2c, phi, "single_mode", kx, ky,
                                      amplitude, 0.0, 0.0, 0.0, h, wells);
  }

  // ---- the two modes: no stationary voxel on the 64-grid -------------------
  {
    const double kx1 = wave_number(grid, 3);
    const double ky1 = wave_number(grid, 1);
    const double kx2 = wave_number(grid, 1);
    const double ky2 = wave_number(grid, 2);
    const double a1 = 0.06;
    const double a2 = 0.05;
    Field<double> phi("phi", kNx, kNy);
    for (int j = 0; j < grid.Ny; ++j) {
      for (int i = 0; i < grid.Nx; ++i) {
        const double x = (static_cast<double>(i) + 0.5) * h;
        const double y = (static_cast<double>(j) + 0.5) * h;
        phi.host(i, j) = 0.5 + a1 * std::sin(kx1 * x + ky1 * y) +
                         a2 * std::sin(kx2 * x - ky2 * y);
      }
    }
    const InterfaceGeometry geometry_c2c = map_c2c.compute(phi);
    const InterfaceGeometry geometry_r2c = map_r2c.compute(phi);
    failures += compare_geometries(geometry_c2c, geometry_r2c, "two_modes");
    failures += check_analytic_normal(geometry_r2c, phi, "two_modes", kx1, ky1,
                                      a1, kx2, ky2, a2, h, wells);
    failures += check(geometry_r2c.fallback_voxels == 0,
                      "the two-mode fixture took an r2c fallback (it has no "
                      "stationary voxel)");
  }

  // ---- the default tilted tanh: parity and the counted monitors only -------
  {
    const m6ref::TanhFixture tanh = m6ref::make_tilted_tanh();
    Field<double> phi("phi", kNx, kNy);
    m6ref::fill_phi(phi, tanh.field);
    const InterfaceGeometry geometry_c2c = map_c2c.compute(phi);
    const InterfaceGeometry geometry_r2c = map_r2c.compute(phi);
    failures += compare_geometries(geometry_c2c, geometry_r2c, "tanh_default");
    failures += check(geometry_r2c.band_voxels == tanh.band_count,
                      "the r2c tanh band disagrees with the m6ref fixture");
  }
  return failures;
}

/**
 * \brief Dispatch one mode.
 * \param mode The argv mode (`laminate`, `residual`, `mean_gradient`,
 *             `normal`).
 * \return The number of failed checks, or 2 on an unknown mode.
 */
static int run_mode(const std::string& mode) {
  if (mode == "laminate") {
    return run_laminate();
  }
  if (mode == "residual") {
    return run_residual();
  }
  if (mode == "mean_gradient") {
    return run_mean_gradient();
  }
  if (mode == "normal") {
    return run_normal();
  }
  return 2;
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to `alouette::Runtime::init`; `argv[1]` selects the
 *             mode.
 * \param argv `argv[1]` is one of `laminate`, `residual`, `mean_gradient`,
 *             `normal`.
 * \return 0 on success, 1 on a failed check, 2 on a usage error.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: %s <laminate|residual|mean_gradient|normal>\n",
                 argc > 0 ? argv[0] : "test_r2c_cells");
    alouette::Runtime::finalize();
    return 2;
  }
  const std::string mode = argv[1];
  int failures = 2;
  try {
    failures = run_mode(mode);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s: %s\n", mode.c_str(), error.what());
    failures = 1;
  }
  if (failures == 2) {
    std::fprintf(stderr,
                 "unknown mode '%s' (expected "
                 "laminate|residual|mean_gradient|normal)\n",
                 mode.c_str());
    alouette::Runtime::finalize();
    return 2;
  }
  if (failures != 0) {
    std::fprintf(stderr, "FAIL: r2c.%s: %d check(s) failed\n", mode.c_str(),
                 failures);
    alouette::Runtime::finalize();
    return 1;
  }
  std::printf("\nPASS: r2c.%s (cells through the Hermitian half spectrum)\n",
              mode.c_str());
  alouette::Runtime::finalize();
  return 0;
}
