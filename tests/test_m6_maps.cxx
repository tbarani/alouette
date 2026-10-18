// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m6_maps.cxx
 * \brief M6 gate `m6.scalar_maps`: the four scalar composite-voxel maps
 *        measured against the exact 1D reduction, in the TWO legs of
 *        docs/DESIGN_M6_PIPELINE.md section 6 (R10).
 * \author Tommaso Barani
 *
 * THE CONTRACT. The gate answers `docs/DESIGN_M6_PIPELINE.md` section 6's
 * `m6.scalar_maps` row, which is deliberately TWO legs because one alone proves
 * nothing:
 *
 * - **Leg (a), the SHARP VOXEL-ALIGNED LAMINATE** (the M4 D2 anchor). The
 *   phase field is pure at every voxel (the interface lies exactly on the
 *   voxel boundary), so the strict band `c1 < phi < c2` is EMPTY and the lever
 *   fraction is exactly 0 or 1 everywhere. All four maps must then degenerate
 *   to the same property field, and the M4 face network must reproduce the
 *   exact discrete series/parallel answers (the harmonic and arithmetic means
 *   of the voxel array -- the exactness `m4.laminate_2d` pins). This leg
 *   catches a map that disagrees at the pure-voxel closure, which no
 *   interface-resolved fixture can see.
 *
 * - **Leg (b), the PERIODIC TILTED LAMINATE** (the `m6_reference.h` fixture):
 *   `phi = c1 + (c2 - c1) f(t)` with the one-sided pinned profile
 *   `f(t) = 0.3 + 0.12 cos 2 pi t` on a rational-tilt stack `t =
 *   frac((p(i+1/2) + q(j+1/2))/n)` with `p + q` odd and `gcd(p, q, n) = 1`.
 *   That construction makes the volume mean of any function of `t` EXACTLY
 *   the `n`-point midpoint rule, so `m6ref::one_d_responses` at `points = n`
 *   is the fixture's exact reference -- the periodic quadrature, not an
 *   approximation of it. The band is resolved at three resolutions
 *   (`n = 32, 64, 128`).
 *
 * THE TWO DIRECTIONS. The scalar cell problem's effective tensor is filled
 * column-wise (`ThermalCell::effective(i, j)` writes ONE column per unit
 * axis load, `solve()` called per load, the M4 API). The v1 cell accepts UNIT
 * AXIS LOADS only, so the responses along the fixture's layer normal
 * `n = (1, 2, 0)/sqrt(5)` and along the layers
 * `t = (-2, 1, 0)/sqrt(5)` are the quadratic forms `n . lambda* . n` and
 * `t . lambda* . t` -- exactly the response to a unit applied gradient along
 * those directions, evaluated through the same tensor the axis loads filled.
 * The `lambda*_xy` vs `lambda*_yx` asymmetry is recorded per solve: the
 * fixture is symmetric about the layers, so the discrete tensor must be
 * symmetric up to the solve tolerance.
 *
 * THE DERIVED ORDER (the note's R10), and why the profile is ONE-SIDED. On
 * the pinned profile the exact 1D responses give, against the sharp
 * laminate's normal `1/<1/lam>` and tangential `<lam>`:
 *
 * \verbatim
 *   series (load along n):  Reuss 0.000 %   threshold 27.0 %   h 64.7 %   Voigt 158.3 %
 *   parallel (load along t): Voigt 0.000 %   h 29.0 %          Reuss 62.6 % threshold 73.0 %
 * \endverbatim
 *
 * The Reuss map's series response IS the sharp normal (the harmonic mean is
 * linear in the fraction) and the Voigt map's parallel response IS the sharp
 * arithmetic -- both are EXACT identities, asserted here at roundoff on the
 * 1D reduction. The h-interpolation lies BETWEEN the mixtures in both
 * directions (the quintic re-weights the fraction) and the threshold is
 * biased in both. **The load-direction dependence is the point**: the best
 * series map (Reuss) is 62.6 % wrong in parallel, the best parallel map
 * (Voigt) is 158.3 % wrong in series, so no single map dominates both
 * directions on this fixture. The numbers above are pinned as
 * `kReussParallelErr` etc., derived from the reference builder's own pinned
 * response values (`check_m6_reference_math` asserts those first).
 *
 * THE PROFILE CHOICE IS LOAD-BEARING. A SYMMETRIC profile (`mean = 0.5`)
 * makes the threshold map EXACT on the series response (the staircase's own
 * mean is `1/2`), which would make "the threshold is biased" vacuous; that
 * degeneracy is documented and measured in `m6_reference.h`. This gate uses
 * the pinned ONE-SIDED profile (`mean = 0.3`, `first = 0.12`, `f` in
 * `[0.18, 0.42]`), so the threshold sees only phase 1 and both its errors are
 * real.
 *
 * THE DISCRETISATION FLOOR, MEASURED AND PINNED. The 1D reduction is exact;
 * the CELL solve is not, because a tilted interface is not voxel-aligned. The
 * GOLD lines compare each cell value against the 1D reference at the SAME
 * resolution (`points = n`, the fixture's own quadrature), so the printed
 * relative deviation is the cell's discretisation error and nothing else.
 * MEASURED (worst over the three non-trivial maps, this box, np = 1):
 *
 * \verbatim
 *   n = 32:  series 8.2e-7   parallel 2.3e-3
 *   n = 64:  series 5.1e-8   parallel 5.7e-4
 *   n = 128: series 3.2e-9   parallel 1.4e-4
 * \endverbatim
 *
 * (the observed ladder is ~16x per doubling in the series direction and ~4x
 * in the parallel one). The pins `kCellSeriesFloor` / `kCellParallelFloor`
 * are those measurements with a ~12x margin, and the ladder is additionally
 * asserted strictly decreasing for the three non-constant maps. This floor
 * is three to five orders BELOW the smallest map bias (27 %), so the order
 * assertions are not confounded by it.
 *
 * THE SOLVES START NOISY. `set_applied_gradient` resets the iterate to
 * `eps = E`; the parallel laminate's exact solution IS `eps = E`, so a clean
 * start would sit on the answer and that half of leg (a) would pass
 * vacuously (the `m4.laminate_2d` precedent). The deterministic zero-mean
 * periodic noise is written AFTER the reset, so every solve must FIND the
 * solution.
 *
 * WHAT IS NOT HERE. The spinodal ranking is `m6.pipeline_endtoend` /
 * `m6.composite_vs_threshold`'s job; this gate is the CONTROLLED fixture that
 * derives the prior, never a pre-assertion on a morphology. The elastic
 * composite is `m6.elastic_composite`.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "gold.h"
#include "m6_reference.h"

namespace {

using alouette::Field;
using alouette::SpectralGrid;
using alouette::homogenization::composite::InterfaceGeometry;
using alouette::homogenization::composite::PhaseFieldMap;
using alouette::homogenization::composite::ScalarMap;
using alouette::homogenization::thermal::ThermalCell;

/// The coexistence pair of both legs: the `m6ref` KnownWells defaults (the
/// BM1 pair, 0.3/0.7), named here so the gate's fixture and the reference
/// builder cannot drift apart.
const m6ref::KnownWells kWells{};

// ---- leg (a): the sharp voxel-aligned laminate ---------------------------

/// The leg-(a) box side (`64 x 64`, 2D, `h = 1`): the M4 gate's geometry.
constexpr int kLegAN = 64;
/// The leg-(a) phase-1 conductivity (the m6ref PhasePair's scalar mate).
constexpr double kLegALam1 = 0.4;
/// The leg-(a) phase-2 conductivity (contrast 10, the m6 fixture class).
constexpr double kLegALam2 = 4.0;
/// The relative pin for the leg-(a) D2 anchors. The discrete answer is exact
/// for a voxel-aligned laminate, so only the solve tolerance remains; the
/// MEASURED deviation is 3.1e-12 (series) and 3.5e-14 (parallel).
constexpr double kLegARelTol = 1e-9;

// ---- the shared solve controls ------------------------------------------

/// The outer-iteration budget of every solve (the `m4.laminate_2d` pin; the
/// measured maxima here are 21).
constexpr int kMaxIter = 2000;
/// The convergence monitor tolerance of every solve.
constexpr double kEtaTol = 1e-10;
/// The amplitude of the deterministic noisy start (`m4.laminate_2d`'s value).
constexpr double kNoiseAmplitude = 0.3;
/// 2 pi; a local constant because strict C++20 has no M_PI.
constexpr double kTwoPi = 6.283185307179586476925286766559;

// ---- leg (b): the periodic tilted laminate ------------------------------

/// The leg-(b) phase-1 conductivity: the reference builder's pinned pair.
constexpr double kLegBLam1 = 1.0;
/// The leg-(b) phase-2 conductivity (contrast 10, the builder's pinned pair).
constexpr double kLegBLam2 = 10.0;
/// The three band resolutions (the fixture's `n x n` box at each).
constexpr int kResolutions[3] = {32, 64, 128};
/// The tilted-laminate x tilt numerator (the fixture's pinned `p`).
constexpr int kTiltP = 1;
/// The tilted-laminate y tilt numerator (the fixture's pinned `q`; `p + q`
/// is odd, which is what makes the midpoint sampling uniform).
constexpr int kTiltQ = 2;
/// The reference-vs-continuum quadrature pin: the `n`-point midpoint rule and
/// the 4096-point one agree to roundoff on the pinned analytic profile
/// (MEASURED worst 6.3e-15 relative), so the gate's per-resolution reference
/// IS the continuum 1D value as well as the fixture's exact quadrature.
constexpr double kQuadratureRelTol = 1e-12;
/// The absolute pin on `|lambda*_xy - lambda*_yx|`. The fixture's layers are
/// symmetric, so the discrete tensor is symmetric up to the solve tolerance;
/// MEASURED worst 8.2e-12 (the h map at n = 128).
constexpr double kSymmetryTol = 1e-10;
/// The per-resolution CELL-vs-1D series floors: the MEASURED worst over the
/// three non-constant maps (`8.2e-7`, `5.1e-8`, `3.2e-9`) with a ~12x margin.
constexpr double kCellSeriesFloor[3] = {1.0e-5, 1.0e-6, 1.0e-7};
/// The per-resolution CELL-vs-1D parallel floors: the MEASURED worst
/// (`2.3e-3`, `5.7e-4`, `1.4e-4`) with a ~13x margin.
constexpr double kCellParallelFloor[3] = {3.0e-2, 8.0e-3, 2.0e-3};

// ---- the R10 pinned error fractions -------------------------------------
// Derived from the reference builder's own pinned response values
// (`check_m6_reference_math` asserts them at kRoundoffRel) against the sharp
// laminate's normal 1/0.73 and tangential 3.7. These are FIXTURE constants:
// a change is a change of the derived order and must be explained.

/// The Reuss map's parallel (tangential) relative error.
constexpr double kReussParallelErr = 0.6256472099490324;
/// The Voigt map's series (normal) relative error.
constexpr double kVoigtSeriesErr = 1.5833750095563;
/// The h-interpolation's series relative error.
constexpr double kHSeriesErr = 0.6473366504249146;
/// The h-interpolation's parallel relative error.
constexpr double kHParallelErr = 0.29004947027027567;
/// The threshold map's series relative error (exactly 27/100: `1` vs `1/0.73`).
constexpr double kThresholdSeriesErr = 0.27;
/// The threshold map's parallel relative error (exactly `2.7/3.7`).
constexpr double kThresholdParallelErr = 0.7297297297297297;
/// The pin for the exact identities and the R10 error fractions.
constexpr double kIdentityRelTol = 1e-12;

/// The map-index order used by every per-map array in this test.
enum MapIndex { kThreshold = 0, kH = 1, kReuss = 2, kVoigt = 3, kMapCount = 4 };

/// The four production maps, in the `MapIndex` order.
const ScalarMap kMaps[kMapCount] = {ScalarMap::Threshold,
                                    ScalarMap::HInterpolation,
                                    ScalarMap::ReussMixture,
                                    ScalarMap::VoigtMixture};

/**
 * \brief One boolean gate: print on failure, count it in the caller.
 *
 * Numeric checks go through `gold::check` / `gold::check_abs` (computed AND
 * reference printed); this helper carries only the conditions that have no
 * reference value (a convergence flag, a strict inequality, a bit-exact
 * equality).
 *
 * \param ok   The condition under test.
 * \param what Human-readable description of the condition.
 * \return 0 if the check passed, 1 otherwise, so callers can sum failures.
 */
int check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    return 1;
  }
  return 0;
}

/**
 * \brief The production name of a scalar map, for GOLD labels and messages.
 * \param map The map.
 * \return Its stable label.
 */
const char* map_name(ScalarMap map) {
  switch (map) {
    case ScalarMap::Threshold:
      return "threshold";
    case ScalarMap::HInterpolation:
      return "h-interp";
    case ScalarMap::ReussMixture:
      return "reuss";
    case ScalarMap::VoigtMixture:
      return "voigt";
  }
  return "unknown";
}

/**
 * \brief The reference builder's independent transcription of a map's rule.
 * \param map The production map.
 * \return The matching `m6ref::ScalarRule` (the reference does not mirror the
 *         production enum).
 */
m6ref::ScalarRule rule_of(ScalarMap map) {
  switch (map) {
    case ScalarMap::Threshold:
      return m6ref::ScalarRule::Threshold;
    case ScalarMap::HInterpolation:
      return m6ref::ScalarRule::HInterpolation;
    case ScalarMap::ReussMixture:
      return m6ref::ScalarRule::ReussMixture;
    case ScalarMap::VoigtMixture:
      return m6ref::ScalarRule::VoigtMixture;
  }
  return m6ref::ScalarRule::Threshold;
}

/**
 * \brief The relative difference `|a - b| / |b|`, the R10 error measure.
 * \param computed The computed value.
 * \param reference The reference value.
 * \return The relative error (the reference is floored at 1e-300).
 */
double relative_error(double computed, double reference) {
  return std::abs(computed - reference) /
         std::max(std::abs(reference), 1e-300);
}

/**
 * \brief Fill the leg-(a) phase field: pure at every voxel.
 *
 * `phi(i < N/2) = c1`, `phi(i >= N/2) = c2`: the interface between the two
 * 32-voxel layers lies exactly ON the voxel boundary, so the strict band
 * `c1 < phi < c2` is empty and the lever fraction is exactly 0 or 1.
 *
 * \param phi The phase field (2D, `kLegAN x kLegAN`).
 */
void fill_sharp_laminate_phase(Field<double>& phi) {
  for (int j = 0; j < phi.extent(1); ++j) {
    for (int i = 0; i < phi.extent(0); ++i) {
      phi.host(i, j) =
          (i < phi.extent(0) / 2) ? kWells.c1 : kWells.c2;
    }
  }
}

/**
 * \brief The voxel-weighted harmonic mean `N / Sum(1/lambda_voxel)`.
 *
 * The exact discrete answer for a SERIES (layer-normal) load once the face
 * conductances are harmonic means (design note M4 section 3(b)); recomputed
 * IN THIS TEST from the property array, independently of the solver, exactly
 * as `m4.laminate_2d` does.
 *
 * \param lambda The voxel property field (one value per cell).
 * \return `N / Sum(1/lambda_voxel)`.
 */
double harmonic_mean(const Field<double>& lambda) {
  double inv_sum = 0.0;
  double count = 0.0;
  for (int k = 0; k < lambda.extent(2); ++k) {
    for (int j = 0; j < lambda.extent(1); ++j) {
      for (int i = 0; i < lambda.extent(0); ++i) {
        inv_sum += 1.0 / lambda.host(i, j, k);
        count += 1.0;
      }
    }
  }
  return count / inv_sum;
}

/**
 * \brief The voxel-weighted arithmetic mean `Sum(lambda_voxel) / N`.
 *
 * The exact discrete answer for a PARALLEL (layer-tangential) load, recomputed
 * independently from the property array (`m4.laminate_2d`'s discipline).
 *
 * \param lambda The voxel property field (one value per cell).
 * \return `Sum(lambda_voxel) / N`.
 */
double arithmetic_mean(const Field<double>& lambda) {
  double sum = 0.0;
  double count = 0.0;
  for (int k = 0; k < lambda.extent(2); ++k) {
    for (int j = 0; j < lambda.extent(1); ++j) {
      for (int i = 0; i < lambda.extent(0); ++i) {
        sum += lambda.host(i, j, k);
        count += 1.0;
      }
    }
  }
  return sum / count;
}

/**
 * \brief Add the deterministic periodic noise to every axis' iterate.
 *
 * `gradient(a).host(i,j) += A sin(2 pi i / n) cos(2 pi j / n)` with
 * `A = kNoiseAmplitude`: zero mean and periodic, so it moves the iterate OFF
 * the answer without changing the problem. Call AFTER
 * `set_applied_gradient`, which resets the iterate to `eps = E`.
 *
 * \param cell The solver; its non-const `gradient(axis)` views are perturbed.
 * \param n    The box side (the noise's period, in voxels).
 */
void perturb_iterate(ThermalCell& cell, int n) {
  for (int a = 0; a < cell.d(); ++a) {
    Field<double>& eps = cell.gradient(a);
    for (int j = 0; j < eps.extent(1); ++j) {
      for (int i = 0; i < eps.extent(0); ++i) {
        eps.host(i, j) +=
            kNoiseAmplitude *
            std::sin(kTwoPi * static_cast<double>(i) / static_cast<double>(n)) *
            std::cos(kTwoPi * static_cast<double>(j) / static_cast<double>(n));
      }
    }
  }
}

/**
 * \brief Apply one unit load from the noisy start and solve to tolerance.
 * \param cell       The solver.
 * \param ex         The x-component of the applied unit load.
 * \param ey         The y-component of the applied unit load.
 * \param n          The box side (the noise's period).
 * \param iterations OUT: the outer iterations the solve ran.
 * \return Whether the monitor reached `kEtaTol` within `kMaxIter`.
 */
bool solve_load(ThermalCell& cell, double ex, double ey, int n,
                int& iterations) {
  cell.set_applied_gradient({ex, ey, 0.0});
  perturb_iterate(cell, n);
  const bool converged = cell.solve(kMaxIter, kEtaTol);
  iterations = cell.iterations();
  return converged;
}

/// The tilted-laminate fixture's directional responses, filled from the
/// column-wise effective tensor of the two unit axis loads.
struct DirectionalResponse {
  /// `n . lambda* . n`, the series response along the layer normal.
  double series = 0.0;
  /// `t . lambda* . t`, the parallel response along the layers.
  double parallel = 0.0;
  /// Whether the `E = e_x` solve converged.
  bool converged_x = false;
  /// Whether the `E = e_y` solve converged.
  bool converged_y = false;
  /// The outer iterations of the `E = e_x` solve.
  int iterations_x = 0;
  /// The outer iterations of the `E = e_y` solve.
  int iterations_y = 0;
  /// `|lambda*_xy - lambda*_yx|`, the discrete tensor's asymmetry.
  double asymmetry = 0.0;
};

/**
 * \brief Solve both unit loads and reduce the effective tensor along the
 *        tilted-laminate fixture's normal and tangential directions.
 *
 * The fixture's layer normal is `n = (1, 2, 0)/sqrt(5)` and its tangential
 * direction `t = (-2, 1, 0)/sqrt(5)` (the pinned tilt `(p, q) = (1, 2)`).
 * The v1 cell accepts ONLY unit axis loads, so the two columns are filled by
 * two solves and the directional responses are the quadratic forms
 * `d . lambda* . d` -- which is what "apply a unit gradient along `d`" means
 * for the linear effective tensor.
 *
 * \param cell The solver (constructed on the mapped property field).
 * \param n    The box side (the noisy start's period).
 * \return The two responses and the solve record.
 */
DirectionalResponse solve_directional(ThermalCell& cell, int n) {
  DirectionalResponse out;
  out.converged_x = solve_load(cell, 1.0, 0.0, n, out.iterations_x);
  const double l00 = cell.effective(0, 0);
  const double l10 = cell.effective(1, 0);
  out.converged_y = solve_load(cell, 0.0, 1.0, n, out.iterations_y);
  const double l01 = cell.effective(0, 1);
  const double l11 = cell.effective(1, 1);
  out.asymmetry = std::abs(l01 - l10);
  const double l01_sym = 0.5 * (l01 + l10);
  const double s5 = std::sqrt(5.0);
  const double nx = 1.0 / s5;
  const double ny = 2.0 / s5;
  const double tx = -2.0 / s5;
  const double ty = 1.0 / s5;
  out.series = nx * nx * l00 + 2.0 * nx * ny * l01_sym + ny * ny * l11;
  out.parallel = tx * tx * l00 + 2.0 * tx * ty * l01_sym + ty * ty * l11;
  return out;
}

/**
 * \brief Leg (a): the sharp voxel-aligned laminate, all four maps degenerate.
 *
 * Builds the pure-phase field (empty band), the four property fields, and the
 * four cell solves in each direction; checks the maps' bit-exact degeneracy,
 * the M4 D2 anchors (the voxel harmonic/arithmetic means and the analytic
 * `m6ref::sharp_scalar_laminate` values) and the maps' agreement.
 *
 * \param comm The MPI communicator (opaque, from `Runtime::mpi_comm()`).
 * \return The number of failed checks.
 */
int run_leg_a(void* comm) {
  int failures = 0;
  std::printf("\n== leg (a): the sharp voxel-aligned laminate (band empty) "
              "==\n");
  const SpectralGrid grid(kLegAN, kLegAN, static_cast<double>(kLegAN),
                          static_cast<double>(kLegAN));
  Field<double> phi("phi_sharp_laminate", kLegAN, kLegAN);
  fill_sharp_laminate_phase(phi);

  PhaseFieldMap map(grid, comm, kWells.c1, kWells.c2);
  const InterfaceGeometry geometry = map.compute(phi);
  std::printf("   band voxels = %ld, fallback voxels = %ld\n",
              geometry.band_voxels, geometry.fallback_voxels);
  failures += check(geometry.band_voxels == 0,
                    "leg (a): a pure-phase field must have an EMPTY band");
  failures += check(geometry.fallback_voxels == 0,
                    "leg (a): a pure-phase field must take no fallback");

  const Field<double> reference_property =
      map.scalar_property(geometry, kMaps[kThreshold], kLegALam1, kLegALam2);
  const m6ref::SharpScalarLaminate sharp =
      m6ref::sharp_scalar_laminate(kLegALam1, kLegALam2, 0.5);
  std::printf("   analytic D2 anchors: normal = %.17g, tangential = %.17g\n",
              sharp.normal, sharp.tangential);

  double effective_normal[kMapCount] = {0.0};
  double effective_tangential[kMapCount] = {0.0};
  for (int m = 0; m < kMapCount; ++m) {
    const Field<double> property =
        map.scalar_property(geometry, kMaps[m], kLegALam1, kLegALam2);
    double property_gap = 0.0;
    for (int j = 0; j < kLegAN; ++j) {
      for (int i = 0; i < kLegAN; ++i) {
        property_gap =
            std::max(property_gap,
                     std::abs(property.host(i, j) -
                              reference_property.host(i, j)));
      }
    }
    failures += check(
        property_gap == 0.0,
        (std::string("leg (a): the ") + map_name(kMaps[m]) +
         " property field is not bit-identical to the threshold map's")
            .c_str());

    ThermalCell cell(grid, comm, property);
    int iterations = 0;
    const bool ok_x = solve_load(cell, 1.0, 0.0, kLegAN, iterations);
    const double lambda_00 = cell.effective(0, 0);
    const int iter_x = iterations;
    const bool ok_y = solve_load(cell, 0.0, 1.0, kLegAN, iterations);
    const double lambda_11 = cell.effective(1, 1);
    const int iter_y = iterations;
    std::printf(
        "   %-9s solve: series converged=%d (%d it), parallel converged=%d "
        "(%d it)\n",
        map_name(kMaps[m]), static_cast<int>(ok_x), iter_x,
        static_cast<int>(ok_y), iter_y);
    failures += check(ok_x && ok_y,
                      (std::string("leg (a): the ") + map_name(kMaps[m]) +
                       " solves must converge from the noisy start")
                          .c_str());
    failures += check(iter_x >= 1 && iter_y >= 1,
                      "leg (a): the noisy start must force an iteration");

    char name[96];
    std::snprintf(name, sizeof(name), "legA.%s.series", map_name(kMaps[m]));
    failures += gold::check(name, lambda_00, harmonic_mean(property),
                            kLegARelTol);
    std::snprintf(name, sizeof(name), "legA.%s.series_anchor",
                  map_name(kMaps[m]));
    failures += gold::check(name, lambda_00, sharp.normal, kLegARelTol);
    std::snprintf(name, sizeof(name), "legA.%s.parallel",
                  map_name(kMaps[m]));
    failures += gold::check(name, lambda_11, arithmetic_mean(property),
                            kLegARelTol);
    std::snprintf(name, sizeof(name), "legA.%s.parallel_anchor",
                  map_name(kMaps[m]));
    failures += gold::check(name, lambda_11, sharp.tangential, kLegARelTol);
    effective_normal[m] = lambda_00;
    effective_tangential[m] = lambda_11;
  }

  // The degeneracy, stated as it is: the four maps' SOLVES agree BITWISE,
  // because their property fields do. A roundoff tolerance here would hide a
  // map that takes a different pure-voxel branch.
  double normal_gap = 0.0;
  double tangential_gap = 0.0;
  for (int m = 1; m < kMapCount; ++m) {
    normal_gap =
        std::max(normal_gap,
                 std::abs(effective_normal[m] - effective_normal[0]));
    tangential_gap = std::max(
        tangential_gap,
        std::abs(effective_tangential[m] - effective_tangential[0]));
  }
  std::printf("   four-map degeneracy: |d series| = %.3e, |d parallel| = "
              "%.3e\n",
              normal_gap, tangential_gap);
  failures += check(normal_gap == 0.0 && tangential_gap == 0.0,
                    "leg (a): the four maps must degenerate to the SAME "
                    "effective response, bitwise");
  return failures;
}

/**
 * \brief The R10 derived order on the pinned fixture's exact 1D reduction.
 *
 * Evaluates the four maps through `m6ref::one_d_responses` at
 * `kQuadraturePoints` and asserts: the two exact identities (Reuss series =
 * sharp normal, Voigt parallel = sharp arithmetic), the h map between the
 * mixtures in BOTH directions, the six pinned error fractions, the
 * direction-dependent order, and that NO single map is best in both
 * directions.
 *
 * \return The number of failed checks.
 */
int run_r10_order() {
  int failures = 0;
  std::printf("\n== the R10 derived order on the exact 1D reduction ==\n");
  const m6ref::FractionProfile profile = m6ref::pinned_fraction_profile();
  const m6ref::SharpScalarLaminate sharp =
      m6ref::sharp_scalar_laminate(kLegBLam1, kLegBLam2, profile.mean);
  m6ref::OneDResponses responses[kMapCount];
  double series_error[kMapCount] = {0.0};
  double parallel_error[kMapCount] = {0.0};
  for (int m = 0; m < kMapCount; ++m) {
    responses[m] = m6ref::one_d_responses(rule_of(kMaps[m]), profile,
                                          kLegBLam1, kLegBLam2,
                                          m6ref::kQuadraturePoints);
    series_error[m] = relative_error(responses[m].series, sharp.normal);
    parallel_error[m] =
        relative_error(responses[m].parallel, sharp.tangential);
  }
  std::printf("   sharp laminate: normal = %.17g, tangential = %.17g\n",
              sharp.normal, sharp.tangential);
  for (int m = 0; m < kMapCount; ++m) {
    std::printf("   %-9s 1D responses: series = %.17g, parallel = %.17g\n",
                map_name(kMaps[m]), responses[m].series,
                responses[m].parallel);
  }

  // The two EXACT identities of the 1D reduction: the harmonic series of a
  // Reuss-mapped band telescopes to the sharp normal, and the arithmetic
  // parallel of a Voigt-mapped band to the sharp tangential (both are linear
  // in the fraction, so the profile's re-weighting cannot move them).
  failures += gold::check("r10.reuss_series_identity", responses[kReuss].series,
                          sharp.normal, kIdentityRelTol);
  failures += gold::check("r10.voigt_parallel_identity",
                          responses[kVoigt].parallel, sharp.tangential,
                          kIdentityRelTol);
  failures += gold::check_abs(
      "r10.reuss_series_error", series_error[kReuss], 0.0, kIdentityRelTol);
  failures += gold::check_abs(
      "r10.voigt_parallel_error", parallel_error[kVoigt], 0.0,
      kIdentityRelTol);

  // The pinned error fractions: the builder's own measured numbers, re-pinned
  // here because the gate owns its margins (a change of the derived order is
  // a finding, not a drift).
  failures += gold::check("r10.reuss_parallel_error",
                          parallel_error[kReuss], kReussParallelErr,
                          kIdentityRelTol);
  failures += gold::check("r10.voigt_series_error", series_error[kVoigt],
                          kVoigtSeriesErr, kIdentityRelTol);
  failures += gold::check("r10.h_series_error", series_error[kH],
                          kHSeriesErr, kIdentityRelTol);
  failures += gold::check("r10.h_parallel_error", parallel_error[kH],
                          kHParallelErr, kIdentityRelTol);
  failures += gold::check("r10.threshold_series_error",
                          series_error[kThreshold], kThresholdSeriesErr,
                          kIdentityRelTol);
  failures += gold::check("r10.threshold_parallel_error",
                          parallel_error[kThreshold], kThresholdParallelErr,
                          kIdentityRelTol);

  // The h map lies BETWEEN the mixtures in both directions: a genuine
  // ordering of the responses, not merely of the errors.
  const bool h_between_series =
      responses[kReuss].series < responses[kH].series &&
      responses[kH].series < responses[kVoigt].series;
  const bool h_between_parallel =
      responses[kReuss].parallel < responses[kH].parallel &&
      responses[kH].parallel < responses[kVoigt].parallel;
  std::printf("   series   : reuss %.17g < h %.17g < voigt %.17g : %s\n",
              responses[kReuss].series, responses[kH].series,
              responses[kVoigt].series,
              h_between_series ? "ok" : "FAIL");
  std::printf("   parallel : reuss %.17g < h %.17g < voigt %.17g : %s\n",
              responses[kReuss].parallel, responses[kH].parallel,
              responses[kVoigt].parallel,
              h_between_parallel ? "ok" : "FAIL");
  failures += check(h_between_series,
                    "R10: the h map is not between the mixtures (series)");
  failures += check(h_between_parallel,
                    "R10: the h map is not between the mixtures (parallel)");

  // The derived direction-dependent order.
  const bool series_order =
      series_error[kReuss] < series_error[kThreshold] &&
      series_error[kThreshold] < series_error[kH] &&
      series_error[kH] < series_error[kVoigt];
  const bool parallel_order =
      parallel_error[kVoigt] < parallel_error[kH] &&
      parallel_error[kH] < parallel_error[kReuss] &&
      parallel_error[kReuss] < parallel_error[kThreshold];
  std::printf("   series errors  : reuss %.4f%% < threshold %.4f%% < h "
              "%.4f%% < voigt %.4f%% : %s\n",
              100.0 * series_error[kReuss], 100.0 * series_error[kThreshold],
              100.0 * series_error[kH], 100.0 * series_error[kVoigt],
              series_order ? "ok" : "FAIL");
  std::printf("   parallel errors: voigt %.4f%% < h %.4f%% < reuss %.4f%% < "
              "threshold %.4f%% : %s\n",
              100.0 * parallel_error[kVoigt], 100.0 * parallel_error[kH],
              100.0 * parallel_error[kReuss],
              100.0 * parallel_error[kThreshold],
              parallel_order ? "ok" : "FAIL");
  failures += check(series_order, "R10: the series error order does not hold");
  failures += check(parallel_order,
                    "R10: the parallel error order does not hold");

  // The load-direction dependence: the series-best map (Reuss) is badly
  // biased in parallel and the parallel-best map (Voigt) is badly biased in
  // series, so NO single map dominates both directions on this fixture.
  failures += check(series_error[kReuss] < series_error[kVoigt] &&
                        parallel_error[kVoigt] < parallel_error[kReuss],
                    "R10: the load-direction dependence disappeared (one map "
                    "now dominates both directions)");
  failures += check(series_error[kReuss] < 1e-9 &&
                        parallel_error[kVoigt] < 1e-9 &&
                        parallel_error[kReuss] > 0.5 &&
                        series_error[kVoigt] > 1.5,
                    "R10: the exact identities no longer sit at the extreme "
                    "of the direction-dependent spread");
  return failures;
}

/**
 * \brief Leg (b): the periodic tilted laminate at three resolutions.
 *
 * For each resolution and each map: builds the fixture and its phase field,
 * runs the composite precompute (the band must be the whole box), solves both
 * unit loads from a noisy start, and compares the directional responses with
 * the exact 1D reduction at the fixture's own quadrature. Also confirms the
 * R10 order on the CELL values at every resolution and asserts the
 * discretisation ladder strictly decreases.
 *
 * \param comm The MPI communicator (opaque, from `Runtime::mpi_comm()`).
 * \return The number of failed checks.
 */
int run_leg_b(void* comm) {
  int failures = 0;
  std::printf("\n== leg (b): the periodic tilted laminate (p, q) = (%d, %d) "
              "==\n",
              kTiltP, kTiltQ);
  const m6ref::FractionProfile profile = m6ref::pinned_fraction_profile();
  const m6ref::SharpScalarLaminate sharp =
      m6ref::sharp_scalar_laminate(kLegBLam1, kLegBLam2, profile.mean);
  double previous_series_floor[kMapCount] = {-1.0, -1.0, -1.0, -1.0};
  double previous_parallel_floor[kMapCount] = {-1.0, -1.0, -1.0, -1.0};

  for (int r = 0; r < 3; ++r) {
    const int n = kResolutions[r];
    m6ref::TiltedLaminateSpec spec;
    spec.n = n;
    spec.p = kTiltP;
    spec.q = kTiltQ;
    spec.profile = profile;
    const m6ref::TiltedLaminateFixture fixture =
        m6ref::make_tilted_laminate(spec);
    const long long box =
        static_cast<long long>(n) * static_cast<long long>(n);
    failures += check(fixture.band_count == box && fixture.count1 == 0 &&
                          fixture.count2 == 0,
                      "leg (b): the tilted laminate must be ALL band");

    const SpectralGrid grid(n, n, static_cast<double>(n),
                            static_cast<double>(n));
    Field<double> phi("phi_tilted_laminate", n, n);
    m6ref::fill_phi(phi, fixture.field);
    PhaseFieldMap map(grid, comm, kWells.c1, kWells.c2);
    const InterfaceGeometry geometry = map.compute(phi);
    failures += check(geometry.band_voxels == box,
                      "leg (b): the precompute's band must cover the box");
    failures += check(geometry.fallback_voxels == 0,
                      "leg (b): the smooth fixture must take no fallback");
    double fraction_sum = 0.0;
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        fraction_sum += geometry.f2.host(i, j);
      }
    }
    const double mean_fraction = fraction_sum / static_cast<double>(box);
    std::printf("\n   n = %d: band = %ld, mean fraction = %.17g\n", n,
                geometry.band_voxels, mean_fraction);
    failures += gold::check((std::string("n") + std::to_string(n) +
                             ".mean_fraction")
                                .c_str(),
                            mean_fraction, profile.mean, kQuadratureRelTol);

    DirectionalResponse response[kMapCount];
    double series_error[kMapCount] = {0.0};
    double parallel_error[kMapCount] = {0.0};
    for (int m = 0; m < kMapCount; ++m) {
      const Field<double> property =
          map.scalar_property(geometry, kMaps[m], kLegBLam1, kLegBLam2);

      // The fixture's exact reference: the midpoint rule at ITS OWN point
      // count IS the volume quadrature (m6_reference.h, tilt_coordinate), so
      // this comparison carries no quadrature error at all; the 4096-point
      // value confirms the same number is the continuum 1D reduction.
      const m6ref::OneDResponses reference = m6ref::one_d_responses(
          rule_of(kMaps[m]), profile, kLegBLam1, kLegBLam2, n);
      const m6ref::OneDResponses continuum = m6ref::one_d_responses(
          rule_of(kMaps[m]), profile, kLegBLam1, kLegBLam2,
          m6ref::kQuadraturePoints);
      char name[96];
      std::snprintf(name, sizeof(name), "n%d.%s.quadrature_series", n,
                    map_name(kMaps[m]));
      failures += gold::check(name, reference.series, continuum.series,
                              kQuadratureRelTol);
      std::snprintf(name, sizeof(name), "n%d.%s.quadrature_parallel", n,
                    map_name(kMaps[m]));
      failures += gold::check(name, reference.parallel, continuum.parallel,
                              kQuadratureRelTol);

      ThermalCell cell(grid, comm, property);
      response[m] = solve_directional(cell, n);
      failures += check(response[m].converged_x &&
                            response[m].converged_y,
                        (std::string("leg (b): the ") + map_name(kMaps[m]) +
                         " solves must converge from the noisy start")
                            .c_str());
      failures += check(response[m].iterations_x >= 1 &&
                            response[m].iterations_y >= 1,
                        "leg (b): the noisy start must force an iteration");
      failures += gold::check_abs(
          (std::string("n") + std::to_string(n) + "." +
           map_name(kMaps[m]) + ".symmetry")
              .c_str(),
          response[m].asymmetry, 0.0, kSymmetryTol);

      // The cell value against the exact 1D reduction at the SAME resolution:
      // the printed rel IS the cell's discretisation error.
      std::snprintf(name, sizeof(name), "n%d.%s.series", n,
                    map_name(kMaps[m]));
      failures += gold::check(name, response[m].series, reference.series,
                              kCellSeriesFloor[r]);
      std::snprintf(name, sizeof(name), "n%d.%s.parallel", n,
                    map_name(kMaps[m]));
      failures += gold::check(name, response[m].parallel, reference.parallel,
                              kCellParallelFloor[r]);

      series_error[m] = relative_error(response[m].series, sharp.normal);
      parallel_error[m] =
          relative_error(response[m].parallel, sharp.tangential);
      // The two DIFFERENT errors the gate needs, kept apart deliberately: the
      // error against the SHARP laminate is the map's bias (the R10 order),
      // while the error against the 1D reference at the same resolution is
      // the CELL's discretisation floor (the ladder).
      const double series_floor =
          relative_error(response[m].series, reference.series);
      const double parallel_floor =
          relative_error(response[m].parallel, reference.parallel);
      std::printf(
          "     %-9s it=(%d, %d) series=%.12g (err vs sharp %.3e) "
          "parallel=%.12g (err vs sharp %.3e)\n",
          map_name(kMaps[m]), response[m].iterations_x,
          response[m].iterations_y, response[m].series, series_error[m],
          response[m].parallel, parallel_error[m]);

      // The discretisation ladder: strictly decreasing for the three maps
      // whose property field varies in space (the threshold map is the
      // constant phase-1 field here, so its error is roundoff at every n and
      // there is nothing to decrease).
      if (m != kThreshold) {
        if (r > 0) {
          failures += check(series_floor < previous_series_floor[m],
                            "leg (b): the series discretisation error did not "
                            "decrease with resolution");
          failures += check(
              parallel_floor < previous_parallel_floor[m],
              "leg (b): the parallel discretisation error did not decrease "
              "with resolution");
          std::printf("     %-9s ladder: series x%.2f, parallel x%.2f per "
                      "doubling\n",
                      map_name(kMaps[m]),
                      previous_series_floor[m] / series_floor,
                      previous_parallel_floor[m] / parallel_floor);
        }
        previous_series_floor[m] = series_floor;
        previous_parallel_floor[m] = parallel_floor;
      }
    }

    // The R10 order CONFIRMED on the cell values (not only on the exact 1D
    // reduction): the discretisation floor is far below every map bias, so
    // the same order must be visible through the solves.
    const bool cell_series_order =
        series_error[kReuss] < series_error[kThreshold] &&
        series_error[kThreshold] < series_error[kH] &&
        series_error[kH] < series_error[kVoigt];
    const bool cell_parallel_order =
        parallel_error[kVoigt] < parallel_error[kH] &&
        parallel_error[kH] < parallel_error[kReuss] &&
        parallel_error[kReuss] < parallel_error[kThreshold];
    std::printf("   n = %d cell series errors:  reuss %.4f%% < threshold "
                "%.4f%% < h %.4f%% < voigt %.4f%% : %s\n",
                n, 100.0 * series_error[kReuss],
                100.0 * series_error[kThreshold], 100.0 * series_error[kH],
                100.0 * series_error[kVoigt],
                cell_series_order ? "ok" : "FAIL");
    std::printf("   n = %d cell parallel errors: voigt %.4f%% < h %.4f%% < "
                "reuss %.4f%% < threshold %.4f%% : %s\n",
                n, 100.0 * parallel_error[kVoigt],
                100.0 * parallel_error[kH], 100.0 * parallel_error[kReuss],
                100.0 * parallel_error[kThreshold],
                cell_parallel_order ? "ok" : "FAIL");
    failures += check(cell_series_order,
                      "leg (b): the R10 series order does not hold on the "
                      "cell values");
    failures += check(cell_parallel_order,
                      "leg (b): the R10 parallel order does not hold on the "
                      "cell values");
  }
  return failures;
}

/**
 * \brief Test body: the reference self-check, then the two legs.
 * \return 0 on success, non-zero if any check failed.
 */
int run() {
  int failures = 0;
  const m6ref::M6CheckReport report = m6ref::check_m6_reference_math();
  std::printf("m6ref self-check: %d comparisons, worst relative deviation "
              "%.3e\n",
              report.checks, report.worst_rel);
  failures += check(report.checks > 0,
                    "the reference self-check ran no comparisons");
  failures += check(report.worst_rel <= m6ref::kRoundoffRel,
                    "the reference self-check is not roundoff-clean");

  void* const comm = alouette::Runtime::mpi_comm();
  failures += run_leg_a(comm);
  failures += run_r10_order();
  failures += run_leg_b(comm);

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m6.scalar_maps: %d check(s) failed\n",
                 failures);
    return EXIT_FAILURE;
  }
  std::printf("\nPASS: m6.scalar_maps (leg (a) degenerate exact; leg (b) the "
              "four maps vs the exact 1D reduction, R10 order confirmed)\n");
  return EXIT_SUCCESS;
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to `alouette::Runtime::init`.
 * \param argv Forwarded to `alouette::Runtime::init`.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run();
  alouette::Runtime::finalize();
  return rc;
}
