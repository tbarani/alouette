// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m6_rule.cxx
 * \brief The M6 rule gates: `m6.laminate_rule` (the laminate composite-voxel
 *        stiffness against the two independent reference forms) and
 *        `m6.normal_spectral` (the spectral interface normal, the lever-rule
 *        band and the counted sub-floor fallback).
 * \author Tommaso Barani
 *
 * One binary, two argv modes, the house pattern: `laminate` is the ctest entry
 * `m6.laminate_rule`, `normal` is `m6.normal_spectral`
 * (docs/DESIGN_M6_PIPELINE.md section 6, rows `m6.laminate_rule` and
 * `m6.normal_spectral`). The reference math and every fixture live in
 * `tests/reference/m6_reference.h`; this file is the GATE, so it measures the
 * production classes, never a mirror of them.
 *
 * THE LAW-VS-REFERENCE COMPARISON ROUTE (the decision this file records).
 * `LaminateLaw` assembles one 6x6 `C*` per voxel, and the reference builders
 * `m6ref::laminate_direct` / `m6ref::laminate_lambda` return the same object
 * as a 6x6. Three routes were possible; the one used is:
 *
 * - build a ONE-VOXEL `InterfaceGeometry` (f2, the unit normal, `band_voxels`
 *   = 1) per (phase pair, fraction, normal), so the law takes its BAND branch
 *   exactly once and the geometry is the only input;
 * - construct a fresh `LaminateLaw` and call `stress_and_tangent()` with a
 *   FIXED, non-axis strain `{0.37, -0.21, 0.13, 0.06, -0.04, 0.09}` (true
 *   shears), which exercises the public seam the cell solvers use;
 * - compare the returned `tangent[a*6+b]` ENTRY-WISE with the reference
 *   STORED matrices, scaled by the reference's own maximum absolute ROW sum
 *   (the scale of `C* eps`), and additionally assert `sigma == C* eps` from
 *   the SAME call, which pins the tangent as the constitutive matrix and not
 *   merely a matrix that happens to look right.
 *
 * The alternative route -- call the law's private assembly -- does not exist
 * (by design), and comparing only `stress()` at one strain would let a
 * transposed `C*` pass whenever the strain is symmetric between the affected
 * slots. The row-normalised entry-wise comparison is the strictest route the
 * public API admits, and it is the same functional the reference builders
 * produce (both return STORED, true-shear matrices; there is no weighting to
 * get wrong). The identical-phases pair additionally pins `C*` against the
 * isotropic stiffness the law claims to reproduce exactly.
 *
 * THE NORMAL MODE'S EVIDENCE HIERARCHY, stated because the fixture names
 * alone would mislead. The spectral derivative is EXACT for the field as
 * given, but the field as given is a set of samples, and the normal's
 * agreement with a CONTINUUM analytic normal is limited by the profile's
 * spectral content:
 *
 * - the STRONG anchors are the single-mode and two-mode analytic fields,
 *   where the sampled field is a Fourier mode and the spectral normal is
 *   exact to roundoff at every band voxel (measured worst 3.7e-14 and
 *   3.1e-13), plus the independent naive-DFT transform, which recomputes the
 *   same convention without the FFT backend (measured ~1e-13) and catches the
 *   M2-class offset/normalisation mistakes;
 * - the m6ref tanh and circle fixtures are then compared at RESOLVED widths,
 *   where the measured truncation is below the pins (`tanh` width 1.0 in `t`
 *   units = 64 voxels: 5.5e-8; width 0.5 = 32 voxels: 8.0e-5; the circle at
 *   width 2.0 voxels: 2.2e-4 over the geometric core);
 * - the fixtures' DEFAULT widths are 1-2 voxel interfaces, and their analytic
 *   normal error is O(1): measured componentwise over the strict band, tanh
 *   1.818 (vector norm 1.999) and circle 1.9997 (vector norm 2.000). That is
 *   NOT a defect in the implementation: the 2D spectral derivative of a
 *   sampled 1-voxel step is dominated by the aliased harmonics, and no
 *   spectral normal can recover the continuum direction there. Note the
 *   circle's analytic CORE reads only 0.118 at width 0.5, so the O(1) figure
 *   is the band's (it is aliasing at the ring, not merely the 32 zeroed
 *   fallbacks: the non-fallback band reads the same 1.9997). Those cases are
 *   RECORDED (band worst, band count, `nz == 0`, fallback count), never gated
 *   on the analytic normal, and this is the gate's first FINDING.
 *
 * THE GEOMETRIC CORE. Both fixtures' analytic gradient magnitude peaks on an
 * interface and falls to zero at the profile's extrema; a normal is a
 * direction and is ill-conditioned where the gradient is tiny. The analytic
 * comparisons therefore restrict to the core `sech^2 >= 1/2` of each profile
 * (the gradient within a factor two of the profile's local maximum), stated
 * per fixture in the loop comments. The restriction is analytic (from the
 * fixture's own formula), not a filter on the measured magnitude, so it
 * cannot hide a wrong normal in a region the gate chose after seeing the
 * result.
 *
 * THE SECOND FINDING: the m6ref circle's `band_count` at a RESOLVED width is
 * the whole box, because `phi` reaches a well EXACTLY only once `tanh`
 * underflows, and at width 2 that happens far outside the ring; the band
 * predicate is the design's strict well interval, which is correct for the
 * fraction rule but is NOT a geometric interface width. The normal comparison
 * is consequently restricted by the analytic core, not by `is_band`.
 *
 * THE THIRD FINDING: the design note writes the lever rule as
 * `(phi - 0.3)/0.4`, but the coexistence pair's SPAN is `0.7 - 0.3`, which is
 * one ulp below the literal `0.4`; the two expressions differ by 1-2 ulps on
 * 29 of the ramp's 32 band columns (measured 1856 of the 2048 band voxels).
 * Production divides by the span, and the reference builder's
 * `lever_fraction` does the same, so the gate pins the SPAN form bitwise and
 * RECORDS the literal form's disagreement (it cannot be pinned bitwise
 * without being false).
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/composite/LaminateLaw.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gold.h"
#include "m6_reference.h"

namespace {

using alouette::Field;
using alouette::SpectralGrid;
using alouette::homogenization::composite::InterfaceGeometry;
using alouette::homogenization::composite::LaminateLaw;
using alouette::homogenization::composite::PhaseFieldMap;
using alouette::homogenization::composite::ScalarMap;

// ---- the shared grid and constants --------------------------------------

/// The lateral extent of every fixture (the m6ref default 64x64 box).
constexpr int kN = 64;
/// The physical domain length: `L = N` so `h = 1` and the m6ref fixtures'
/// voxel-unit coordinates are the physical ones, exactly.
constexpr double kL = 64.0;
/// 2 pi; a local constant because strict C++20 has no `M_PI`.
constexpr double kTwoPi = 6.283185307179586476925286766559;

// ---- the laminate sweep -------------------------------------------------

/// The three phase pairs: the finite-contrast gate pair, a pair whose two
/// phases differ in BOTH Lame coefficients in opposite directions, and a
/// high-contrast pair. Each pair is elliptic and finite-contrast (the
/// reference self-check classifies the first as `finite`).
const m6ref::PhasePair kPairs[3] = {{0.4, 0.6, 4.0, 6.0},
                                    {0.75, 0.5, 7.5, 5.0},
                                    {1.0, 0.3, 10.0, 3.0}};
/// The fraction sweep, INCLUDING the two pure endpoints: `f = 0` and `f = 1`
/// pin the law's pure-phase branch against the phases' exact isotropic
/// stiffness, while the interior fractions exercise the 3x3 assembly.
constexpr double kFractions[7] = {0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0};
/// The normal sweep: an axis, two in-plane directions, the cell diagonal
/// `(1,1,1)`, a generic out-of-plane direction and a near-axis one. R12's
/// point is that a 2D-only sweep can pass with a 3D-indexing bug, so the
/// out-of-plane directions are load-bearing, not decoration.
const m6ref::Normal3 kNormals[5] = {{1.0, 0.0, 0.0},
                                    {0.6, 0.8, 0.0},
                                    {1.0, 1.0, 1.0},
                                    {0.2, 0.4, 0.9},
                                    {0.02, 0.0, 0.9998}};

/// The fixed true-shear strain of the tangent route: six DISTINCT, non-zero
/// values so every row/column of `C*` contributes to `sigma` and a transposed
/// or mis-weighted entry cannot cancel.
constexpr double kProbeStrain[6] = {0.37, -0.21, 0.13, 0.06, -0.04, 0.09};

/// The row-normalised tolerance of the two reference comparisons. MEASURED
/// worst: direct 1.474e-16, lambda 1.658e-15; the pin is ~600x above the
/// worst, i.e. roundoff with a wide margin for a different compiler's
/// summation order.
constexpr double kSweepRelTol = 1e-12;
/// The absolute pin on `sigma - C* eps` from the same call. MEASURED exactly
/// 0 (the stress is the same contraction, in the same order, of the same
/// entries); the pin leaves a few ulps for a reassociated build.
constexpr double kSigmaAbsTol = 1e-15;
/// The absolute pin on the aligned Backus anchor. MEASURED 2.220e-16.
constexpr double kBackusAbsTol = 1e-12;
/// The relative pin on the identical-phases identity (`C*` must equal the
/// isotropic stiffness) and on the two pure-phase branches. MEASURED exactly
/// 0 for both (the jump vanishes, and `f = 0`/`f = 1` take a branch that
/// returns the phase's own tensor); the pin is a reassociation margin.
constexpr double kIdentityRelTol = 1e-12;
/// The sign-trap floor: the reference header's own `kSignTrapFloor` (the
/// wrong projector's disagreement with the direct rule must EXCEED it on
/// every normal). MEASURED smallest gap 0.891991, i.e. 89x the floor.
constexpr double kSignTrapFloor = m6ref::kSignTrapFloor;
/// The idempotence pin on the CORRECT (minus) projector. MEASURED 2.220e-16.
constexpr double kProjectorTol = 1e-12;

// ---- the normal mode ----------------------------------------------------

/// The single-mode / two-mode analytic-normal pin. MEASURED worst 3.680e-14
/// (single mode, the whole band) and 3.142e-13 (two modes); the pin is a
/// roundoff pin with a ~6x margin on the larger one.
constexpr double kModeWorstTol = 2e-12;
/// The naive-DFT cross-check pin (the independent transform of the same
/// samples). MEASURED ~1e-13 over the band; the pin leaves two decades.
constexpr double kDftRelTol = 1e-11;
/// The floors of the sub-floor fallback (the production `kGradFloor`, stated
/// here only to describe the fixtures' stationary sets; the gate compares
/// against the analytic gradient of the SAME field).
constexpr double kGradFloor = 1e-10;

/// The resolved-tanh pins. MEASURED worst/rms over the analytic core:
/// width 0.5 (32 voxels): 8.039e-5 / 5.329e-5; width 1.0 (64 voxels):
/// 5.506e-8 / 2.860e-8. The pins are ~12x and ~18x above the measurements.
constexpr double kTanhHalfWorst = 1e-3;
constexpr double kTanhHalfRms = 5e-4;
constexpr double kTanhFullWorst = 1e-6;
constexpr double kTanhFullRms = 5e-7;
/// The resolved-circle pins (width 2.0 VOXELS, a 2-voxel interface).
/// MEASURED worst 2.179e-4 and rms 1.010e-4 over the analytic core; the pins
/// are ~9x and ~10x above.
constexpr double kCircleWorst = 2e-3;
constexpr double kCircleRms = 1e-3;
/// The ramp's pinned counts (the m6ref builder's own measured bookkeeping:
/// 32 band columns x 64 rows, and the pure well counts).
constexpr long kRampBand = 2048;
/// The ramp's fraction pin is BITWISE: the production lever rule and
/// `m6ref::lever_fraction` are the same expression, so any mismatch is a
/// defect, not a tolerance.
constexpr long kScalarMapMismatches = 0;

/**
 * \brief One boolean gate: print on failure, count it in the caller.
 *
 * Numeric comparisons go through `gold::check*` (computed AND reference
 * printed); this helper carries the conditions that have no reference value
 * (a refusal, a bit-exact equality, a count).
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
 * \brief A one-voxel interface geometry (`f2`, the unit normal, band = 1).
 *
 * The lambda route: the law's band branch runs exactly once, on the geometry
 * under test, and nothing else can influence the assembled `C*`.
 *
 * \param f2 The phase-2 lever fraction.
 * \param n  The normal (not necessarily unit; the law renormalises above its
 *           floor, which is part of what the guards exercise).
 * \return The one-voxel geometry.
 */
InterfaceGeometry one_voxel(double f2, const m6ref::Normal3& n) {
  InterfaceGeometry geometry{Field<double>("f2", 1, 1),
                             Field<double>("nx", 1, 1),
                             Field<double>("ny", 1, 1),
                             Field<double>("nz", 1, 1), 1, 0};
  geometry.f2.host(0, 0) = f2;
  geometry.nx.host(0, 0) = n[0];
  geometry.ny.host(0, 0) = n[1];
  geometry.nz.host(0, 0) = n[2];
  return geometry;
}

/**
 * \brief Assemble one `C*` through the public seam and read it back.
 *
 * The route (file header): a fresh law, `stress_and_tangent` at the fixed
 * true-shear strain, the tangent entries in row-major order, plus the
 * `sigma == C* eps` residual of the SAME call accumulated into `sigma_worst`.
 *
 * \param pair        The phase pair.
 * \param f2          The phase-2 fraction.
 * \param n           The interface normal.
 * \param out         OUT: the 36 tangent entries, `out[a*6 + b]`.
 * \param sigma_worst IN/OUT: the running worst `|sigma - C* eps|`.
 */
void law_tangent(const m6ref::PhasePair& pair, double f2,
                 const m6ref::Normal3& n, double out[36],
                 double& sigma_worst) {
  const InterfaceGeometry geometry = one_voxel(f2, n);
  LaminateLaw law(geometry, pair.lambda1, pair.mu1, pair.lambda2, pair.mu2);
  std::vector<Field<double>> strain;
  std::vector<Field<double>> sigma;
  std::vector<Field<double>> tangent;
  strain.reserve(6);
  sigma.reserve(6);
  for (int a = 0; a < 6; ++a) {
    strain.emplace_back("eps_" + std::to_string(a), 1, 1);
    strain[static_cast<std::size_t>(a)].host(0, 0) =
        kProbeStrain[static_cast<std::size_t>(a)];
    sigma.emplace_back("sig_" + std::to_string(a), 1, 1);
  }
  law.stress_and_tangent(strain, sigma, tangent);
  for (int a = 0; a < 6; ++a) {
    for (int b = 0; b < 6; ++b) {
      out[a * 6 + b] =
          tangent[static_cast<std::size_t>(a * 6 + b)].host(0, 0);
    }
  }
  for (int a = 0; a < 6; ++a) {
    double contract = 0.0;
    for (int b = 0; b < 6; ++b) {
      contract += out[a * 6 + b] * kProbeStrain[static_cast<std::size_t>(b)];
    }
    sigma_worst =
        std::max(sigma_worst,
                 std::abs(contract - sigma[static_cast<std::size_t>(a)].host(
                                          0, 0)));
  }
}

/**
 * \brief The maximum absolute row sum of a stored stiffness.
 *
 * The scale of `C* eps` for a unit-bounded strain, and therefore the natural
 * denominator of the entry-wise comparison (a pure relative bound would be
 * ill-posed on the structural zeros).
 *
 * \param c The stored 6x6.
 * \return `max_a sum_b |c_ab|`.
 */
double row_scale(const m6ref::Stiffness6& c) {
  double scale = 0.0;
  for (int a = 0; a < 6; ++a) {
    double row = 0.0;
    for (int b = 0; b < 6; ++b) {
      row += std::abs(c.at(a, b));
    }
    scale = std::max(scale, row);
  }
  return scale;
}

/**
 * \brief Run one refusal and require `std::invalid_argument`.
 *
 * The guards are construction bugs (a non-elliptic phase, a fraction outside
 * `[0, 1]`, a band voxel with no direction), and the house rule is a loud
 * named refusal rather than a clamp, so the gate pins the TYPE and prints
 * which guard fired.
 *
 * \param what The guard's description.
 * \param body The call that must throw.
 * \return 0 if it threw `std::invalid_argument`, 1 otherwise.
 */
template <typename Fn>
int expect_invalid(const char* what, Fn&& body) {
  try {
    body();
  } catch (const std::invalid_argument&) {
    std::printf("  guard %-44s refused (std::invalid_argument)\n", what);
    return 0;
  } catch (const std::exception& other) {
    std::fprintf(stderr, "FAIL: guard %s threw the wrong type: %s\n", what,
                 other.what());
    return 1;
  }
  std::fprintf(stderr, "FAIL: guard %s did not refuse\n", what);
  return 1;
}

/**
 * \brief The production name of a scalar map.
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
 * \brief The production name of the contrast record's rule selection.
 * \param rule The selection.
 * \return Its stable label.
 */
const char* rule_name(m6ref::RuleSelection rule) {
  switch (rule) {
    case m6ref::RuleSelection::Laminate:
      return "laminate";
    case m6ref::RuleSelection::Voigt:
      return "voigt";
    case m6ref::RuleSelection::Reuss:
      return "reuss";
  }
  return "unknown";
}

// ---------------------------------------------------------------------------
// Mode `laminate`: m6.laminate_rule
// ---------------------------------------------------------------------------

/**
 * \brief The sweep: the law's `C*` against both reference forms.
 *
 * One law per (pair, fraction, normal); the two reference builders produce
 * the same tensor by independent algebra (the direct jump solve and the
 * lambda-regularised Mandel form), so their agreement with the law is three
 * independent statements, and the reference self-check has already pinned
 * the two forms to each other.
 *
 * \return The number of failed checks.
 */
int run_laminate_sweep() {
  int failures = 0;
  double worst_direct = 0.0;
  double worst_lambda = 0.0;
  double worst_abs = 0.0;
  double sigma_worst = 0.0;
  long comparisons = 0;
  for (const m6ref::PhasePair& pair : kPairs) {
    const m6ref::Stiffness6 c1 =
        m6ref::isotropic_stiffness(pair.lambda1, pair.mu1);
    const m6ref::Stiffness6 c2 =
        m6ref::isotropic_stiffness(pair.lambda2, pair.mu2);
    const double lambda =
        m6ref::lambda_reference(pair.lambda1, pair.mu1, pair.lambda2,
                                pair.mu2);
    for (const double f2 : kFractions) {
      for (const m6ref::Normal3& raw : kNormals) {
        const m6ref::Normal3 n = m6ref::unit_normal(raw);
        double tangent[36];
        law_tangent(pair, f2, n, tangent, sigma_worst);
        const m6ref::Stiffness6 direct =
            m6ref::laminate_direct(c1, c2, f2, n);
        const m6ref::Stiffness6 regularised =
            m6ref::laminate_lambda(c1, c2, f2, n, lambda);
        const double scale = row_scale(direct);
        for (int a = 0; a < 6; ++a) {
          for (int b = 0; b < 6; ++b) {
            const double value = tangent[a * 6 + b];
            const double reference = direct.at(a, b);
            worst_direct =
                std::max(worst_direct, std::abs(value - reference) / scale);
            worst_abs = std::max(worst_abs, std::abs(value - reference));
            worst_lambda = std::max(
                worst_lambda, std::abs(value - regularised.at(a, b)) / scale);
            ++comparisons;
          }
        }
      }
    }
  }
  std::printf("\n-- the sweep: %d pairs x %d fractions x %d normals "
              "(%ld component comparisons)\n",
              static_cast<int>(sizeof(kPairs) / sizeof(kPairs[0])),
              static_cast<int>(sizeof(kFractions) / sizeof(kFractions[0])),
              static_cast<int>(sizeof(kNormals) / sizeof(kNormals[0])),
              comparisons);
  failures += gold::check_le("laminate.direct_worst_rel", worst_direct,
                             kSweepRelTol);
  failures += gold::check_le("laminate.lambda_worst_rel", worst_lambda,
                             kSweepRelTol);
  failures += gold::check_le("laminate.direct_worst_abs", worst_abs,
                             1e-13);
  failures += gold::check_le("laminate.sigma_minus_cstar_eps",
                             sigma_worst, kSigmaAbsTol);
  return failures;
}

/**
 * \brief The aligned Backus anchor, the sign trap and the identical phases.
 *
 * The Backus closed form is the exact answer for `n` along a Cartesian axis
 * (the series/parallel decoupling), so it is an INDEPENDENT anchor of the
 * whole rule, not another transcription of it. The sign trap is the design
 * note's `+NNNN` variant: the plus-sign projector is not idempotent and its
 * tensor must disagree with the direct rule by more than the reference's own
 * floor on EVERY normal -- the gate asserts the disagreement exists, which is
 * what makes a future "simplification" of the sign fail loudly.
 *
 * \return The number of failed checks.
 */
int run_laminate_anchors() {
  int failures = 0;
  double sigma_unused = 0.0;

  // The aligned Backus anchor at the sweep pair's f2 = 0.25.
  {
    const m6ref::Normal3 e1 = {1.0, 0.0, 0.0};
    double tangent[36];
    law_tangent(kPairs[0], 0.25, e1, tangent, sigma_unused);
    const m6ref::Stiffness6 backus =
        m6ref::backus_x1(0.4, 0.6, 4.0, 6.0, 0.25);
    double worst = 0.0;
    for (int a = 0; a < 6; ++a) {
      for (int b = 0; b < 6; ++b) {
        worst = std::max(worst, std::abs(tangent[a * 6 + b] -
                                         backus.at(a, b)));
      }
    }
    failures +=
        gold::check_le("laminate.backus_max_abs", worst, kBackusAbsTol);
  }

  // The identical phases: the jump vanishes, so C* must BE the isotropic
  // stiffness of the single phase.
  {
    const m6ref::PhasePair same = {0.4, 0.6, 0.4, 0.6};
    const m6ref::Normal3 n = {0.2, 0.4, 0.9};
    double tangent[36];
    law_tangent(same, 0.37, n, tangent, sigma_unused);
    const m6ref::Stiffness6 isotropic =
        m6ref::isotropic_stiffness(same.lambda1, same.mu1);
    const double scale = row_scale(isotropic);
    double worst = 0.0;
    for (int a = 0; a < 6; ++a) {
      for (int b = 0; b < 6; ++b) {
        worst = std::max(worst, std::abs(tangent[a * 6 + b] -
                                         isotropic.at(a, b)) /
                                    scale);
      }
    }
    failures +=
        gold::check_le("laminate.identical_phases_rel", worst,
                       kIdentityRelTol);
  }

  // The pure-phase branches: f = 0 and f = 1 must return the phase's own
  // stiffness, exactly (the branch is what a fallback voxel reaches).
  {
    const m6ref::Normal3 n = {0.6, 0.8, 0.0};
    const m6ref::Stiffness6 c1 =
        m6ref::isotropic_stiffness(kPairs[0].lambda1, kPairs[0].mu1);
    const m6ref::Stiffness6 c2 =
        m6ref::isotropic_stiffness(kPairs[0].lambda2, kPairs[0].mu2);
    const m6ref::Stiffness6* const phases[2] = {&c1, &c2};
    const double fractions[2] = {0.0, 1.0};
    double worst = 0.0;
    for (int which = 0; which < 2; ++which) {
      double tangent[36];
      law_tangent(kPairs[0], fractions[which], n, tangent, sigma_unused);
      const double scale = row_scale(*phases[which]);
      for (int a = 0; a < 6; ++a) {
        for (int b = 0; b < 6; ++b) {
          worst = std::max(worst, std::abs(tangent[a * 6 + b] -
                                           phases[which]->at(a, b)) /
                                      scale);
        }
      }
    }
    failures +=
        gold::check_le("laminate.pure_branch_rel", worst, kIdentityRelTol);
  }

  // The sign trap.
  {
    const m6ref::PhasePair pair = kPairs[0];
    const m6ref::Stiffness6 c1 =
        m6ref::isotropic_stiffness(pair.lambda1, pair.mu1);
    const m6ref::Stiffness6 c2 =
        m6ref::isotropic_stiffness(pair.lambda2, pair.mu2);
    const double lambda =
        m6ref::lambda_reference(pair.lambda1, pair.mu1, pair.lambda2,
                                pair.mu2);
    double smallest = std::numeric_limits<double>::max();
    double worst_minus_idempotence = 0.0;
    double largest_plus_defect = 0.0;
    for (const m6ref::Normal3& raw : kNormals) {
      const m6ref::Normal3 n = m6ref::unit_normal(raw);
      const m6ref::Stiffness6 right =
          m6ref::laminate_direct(c1, c2, 0.25, n);
      const m6ref::Stiffness6 wrong = m6ref::laminate_lambda(
          c1, c2, 0.25, n, lambda, m6ref::LaminateForm::Plus);
      double gap = 0.0;
      for (int a = 0; a < 6; ++a) {
        for (int b = 0; b < 6; ++b) {
          gap = std::max(gap, std::abs(right.at(a, b) - wrong.at(a, b)));
        }
      }
      std::printf("  sign trap n=(%.4f, %.4f, %.4f): gap %.9g\n", n[0], n[1],
                  n[2], gap);
      smallest = std::min(smallest, gap);
      const m6ref::Matrix6 minus = m6ref::detail::projector_mandel(n, -1.0);
      const m6ref::Matrix6 plus = m6ref::detail::projector_mandel(n, 1.0);
      worst_minus_idempotence =
          std::max(worst_minus_idempotence,
                   m6ref::detail::max_abs_diff(
                       m6ref::detail::matmul(minus, minus), minus));
      largest_plus_defect =
          std::max(largest_plus_defect,
                   m6ref::detail::max_abs_diff(
                       m6ref::detail::matmul(plus, plus), plus));
    }
    std::printf("  sign trap: smallest gap %.9g (floor %.1e), "
                "max |P-^2 - P-| %.3e, max |P+^2 - P+| %.3e\n",
                smallest, kSignTrapFloor, worst_minus_idempotence,
                largest_plus_defect);
    failures += check(smallest > kSignTrapFloor,
                      "the plus-sign trap does not disagree with the direct "
                      "rule on every normal");
    failures += gold::check_le("laminate.projector_minus_idempotence",
                               worst_minus_idempotence, kProjectorTol);
    gold::record("laminate.projector_plus_defect", largest_plus_defect);
  }
  return failures;
}

/**
 * \brief The contrast record and the construction guards.
 *
 * The record is the design note section 3.5's degeneracy table: it classifies
 * a pair and NAMES the rule selection the literature makes, and nothing in
 * the production path switches on it. The gate prints every record and
 * asserts the classification, then proves the finite-contrast law is still
 * built and its diagnostic agrees with the reference ratio -- the "recorded,
 * never applied" contract.
 *
 * \return The number of failed checks.
 */
int run_contrast_and_guards() {
  int failures = 0;
  const auto show = [](const char* what, const m6ref::ContrastRecord& r) {
    std::printf("  contrast %-24s ratio=%-12.6g class=%-9s rule=%s\n", what,
                r.ratio, r.label, rule_name(r.rule));
  };
  const m6ref::ContrastRecord elastic =
      m6ref::classify_phase_pair(0.4, 0.6, 4.0, 6.0);
  const m6ref::ContrastRecord finite = m6ref::classify_scalar_pair(2.0, 4.0);
  const m6ref::ContrastRecord edge_high =
      m6ref::classify_scalar_pair(1.0, 1e4);
  const m6ref::ContrastRecord edge_low =
      m6ref::classify_scalar_pair(1.0, 1e-4);
  const m6ref::ContrastRecord void_like =
      m6ref::classify_scalar_pair(1.0, 1e-6);
  const m6ref::ContrastRecord rigid = m6ref::classify_scalar_pair(1.0, 1e6);
  show("elastic (0.4,0.6)/(4,6)", elastic);
  show("scalar (2,4)", finite);
  show("scalar edge (1,1e4)", edge_high);
  show("scalar edge (1,1e-4)", edge_low);
  show("scalar void (1,1e-6)", void_like);
  show("scalar rigid (1,1e6)", rigid);
  failures += check(elastic.classification == m6ref::ContrastClass::Finite &&
                        elastic.rule == m6ref::RuleSelection::Laminate,
                    "the elastic gate pair is not classified finite/laminate");
  failures += check(void_like.classification == m6ref::ContrastClass::VoidLike &&
                        void_like.rule == m6ref::RuleSelection::Voigt,
                    "the void-like pair is not classified void/voigt");
  failures += check(rigid.classification == m6ref::ContrastClass::RigidLike &&
                        rigid.rule == m6ref::RuleSelection::Reuss,
                    "the rigid-like pair is not classified rigid/reuss");
  failures += check(edge_high.classification == m6ref::ContrastClass::Finite &&
                        edge_low.classification == m6ref::ContrastClass::Finite,
                    "the 1e4 edges are not classified finite");

  // The diagnostic, not a switch: the law still builds the finite pair and
  // its stiffness ratio is the reference ratio (16/1.6 = 10).
  {
    const m6ref::Normal3 e1 = {1.0, 0.0, 0.0};
    const InterfaceGeometry geometry = one_voxel(0.5, e1);
    const LaminateLaw law(geometry, 0.4, 0.6, 4.0, 6.0);
    failures += gold::check("laminate.stiffness_ratio", law.stiffness_ratio(),
                            10.0, 1e-12);
    failures += check(law.band_voxels() == 1,
                      "the one-voxel law does not report band_voxels == 1");
  }

  const m6ref::Normal3 e1 = {1.0, 0.0, 0.0};
  failures += expect_invalid("non-elliptic phase 1 (3 lam + 2 mu < 0)", [&] {
    const LaminateLaw law(one_voxel(0.5, e1), -10.0, 1.0, 4.0, 6.0);
    static_cast<void>(law);
  });
  failures += expect_invalid("zero shear modulus", [&] {
    const LaminateLaw law(one_voxel(0.5, e1), 0.4, 0.0, 4.0, 6.0);
    static_cast<void>(law);
  });
  failures += expect_invalid("non-finite Lame coefficient", [&] {
    const LaminateLaw law(one_voxel(0.5, e1), 0.4, 0.6, 4.0,
                          std::numeric_limits<double>::quiet_NaN());
    static_cast<void>(law);
  });
  failures += expect_invalid("fraction outside [0, 1]", [&] {
    const LaminateLaw law(one_voxel(1.5, e1), 0.4, 0.6, 4.0, 6.0);
    static_cast<void>(law);
  });
  failures += expect_invalid("zero normal at a band voxel", [&] {
    const LaminateLaw law(one_voxel(0.5, m6ref::Normal3{0.0, 0.0, 0.0}), 0.4,
                          0.6, 4.0, 6.0);
    static_cast<void>(law);
  });
  failures += expect_invalid("non-finite normal component", [&] {
    const LaminateLaw law(
        one_voxel(0.5, m6ref::Normal3{
                          std::numeric_limits<double>::infinity(), 0.0, 0.0}),
        0.4, 0.6, 4.0, 6.0);
    static_cast<void>(law);
  });
  return failures;
}

/**
 * \brief The four scalar maps against `m6ref::scalar_rule_value` on the ramp.
 *
 * The maps are the composite's scalar face (D3). Their reference is the
 * builder's own evaluation of the SAME rule at the SAME lever fraction, and
 * the comparison is BITWISE because both sides are the same arithmetic:
 * a mismatch means one side changed a formula, not that a tolerance is
 * slightly tight. The pure voxels are included (the maps must return the
 * exact phase property there) and the band's fractions are the production
 * lever rule, already pinned bitwise by the normal mode.
 *
 * \param grid The spectral grid.
 * \param comm The MPI communicator.
 * \return The number of failed checks.
 */
int run_scalar_maps(const SpectralGrid& grid, void* comm) {
  int failures = 0;
  const m6ref::RampFixture ramp = m6ref::make_known_wells_ramp();
  Field<double> phi("phi", grid.Nx, grid.Ny);
  m6ref::fill_phi(phi, ramp.field);
  PhaseFieldMap map(grid, comm, ramp.wells.c1, ramp.wells.c2);
  const InterfaceGeometry geometry = map.compute(phi);
  const double lambda1 = 1.0;
  const double lambda2 = 10.0;
  const ScalarMap maps[4] = {ScalarMap::Threshold, ScalarMap::HInterpolation,
                             ScalarMap::ReussMixture, ScalarMap::VoigtMixture};
  const m6ref::ScalarRule rules[4] = {
      m6ref::ScalarRule::Threshold, m6ref::ScalarRule::HInterpolation,
      m6ref::ScalarRule::ReussMixture, m6ref::ScalarRule::VoigtMixture};
  std::printf("\n-- the four scalar maps vs m6ref on the known-wells ramp\n");
  for (int m = 0; m < 4; ++m) {
    const Field<double> values =
        map.scalar_property(geometry, maps[m], lambda1, lambda2);
    double worst = 0.0;
    long mismatches = 0;
    for (int j = 0; j < values.extent(1); ++j) {
      for (int i = 0; i < values.extent(0); ++i) {
        const double fraction = geometry.f2.host(i, j);
        const double reference =
            m6ref::scalar_rule_value(rules[m], fraction, lambda1, lambda2);
        if (values.host(i, j) != reference) {
          ++mismatches;
          worst = std::max(worst, std::abs(values.host(i, j) - reference));
        }
      }
    }
    const std::string name =
        std::string("scalar.") + map_name(maps[m]) + "_mismatches";
    std::printf("  map %-10s bitwise mismatches %ld (worst abs %.3e)\n",
                map_name(maps[m]), mismatches, worst);
    failures += gold::check_abs(name.c_str(), static_cast<double>(mismatches),
                                static_cast<double>(kScalarMapMismatches),
                                0.5);
  }
  return failures;
}

/**
 * \brief Mode `laminate`: the reference self-check first, then the three legs.
 * \param grid The spectral grid.
 * \param comm The MPI communicator.
 * \return The number of failed checks.
 */
int run_laminate(const SpectralGrid& grid, void* comm) {
  int failures = 0;
  const m6ref::M6CheckReport report = m6ref::check_m6_reference_math();
  std::printf("m6ref self-check: %d comparisons, worst relative deviation "
              "%.3e\n",
              report.checks, report.worst_rel);
  failures += check(report.checks > 0,
                    "the reference self-check ran no comparisons");
  failures += gold::check_le("m6ref.self_worst_rel", report.worst_rel,
                             m6ref::kRoundoffRel);
  failures += run_laminate_sweep();
  failures += run_laminate_anchors();
  failures += run_contrast_and_guards();
  failures += run_scalar_maps(grid, comm);
  return failures;
}

// ---------------------------------------------------------------------------
// Mode `normal`: m6.normal_spectral
// ---------------------------------------------------------------------------

/**
 * \brief The R1 pin: the known-wells ramp's band and lever fraction.
 *
 * The band is the STRICT `(0.3, 0.7)` voxel set, the fraction is the lever
 * rule, and both are pinned against the reference builder's own count and
 * `lever_fraction` -- the latter BITWISE. The ramp is not periodic along x
 * (the reference header says so), so it carries no normal reference: this leg
 * is band and fraction only.
 *
 * \param map  The production precompute (constructed once by the caller).
 * \param ramp The reference fixture.
 * \param phi  The ramp's field.
 * \return The number of failed checks.
 */
int run_ramp(PhaseFieldMap& map, const m6ref::RampFixture& ramp,
             const Field<double>& phi) {
  int failures = 0;
  const InterfaceGeometry geometry = map.compute(phi);
  std::printf("\n-- the known-wells ramp (R1)\n");
  std::printf("  ramp band=%lld count1=%lld count2=%lld; production band=%ld "
              "fallback=%ld\n",
              ramp.band_count, ramp.count1, ramp.count2,
              geometry.band_voxels, geometry.fallback_voxels);
  failures += gold::check_abs(
      "normal.ramp_band", static_cast<double>(geometry.band_voxels),
      static_cast<double>(kRampBand), 0.5);
  failures += check(geometry.band_voxels == ramp.band_count,
                    "the production band count disagrees with the fixture");
  failures += check(geometry.fallback_voxels == 0,
                    "the ramp has a fallback voxel (it must have none)");

  long band_mismatch = 0;
  long fraction_mismatch = 0;
  long literal_0p4_mismatch = 0;
  for (int j = 0; j < phi.extent(1); ++j) {
    for (int i = 0; i < phi.extent(0); ++i) {
      const double value = phi.host(i, j);
      const bool in_band = m6ref::is_band(value, ramp.wells);
      const double fraction = geometry.f2.host(i, j);
      if (in_band != (fraction > 0.0 && fraction < 1.0)) {
        ++band_mismatch;
      }
      if (in_band) {
        if (fraction != m6ref::lever_fraction(value, ramp.wells)) {
          ++fraction_mismatch;
        }
        // The design note's literal `(phi - 0.3)/0.4`: the span `0.7 - 0.3`
        // is one ulp below `0.4`, so this counts the divergence and the gate
        // RECORDS it rather than pinning a false bitwise identity.
        if (fraction != (value - ramp.wells.c1) / 0.4) {
          ++literal_0p4_mismatch;
        }
      } else if (fraction != ((value >= ramp.wells.c2) ? 1.0 : 0.0)) {
        ++fraction_mismatch;
      }
    }
  }
  std::printf("  band mismatches %ld, fraction mismatches %ld; the literal "
              "`/0.4` form differs on %ld band voxels (finding, recorded)\n",
              band_mismatch, fraction_mismatch, literal_0p4_mismatch);
  failures += gold::check_abs("normal.ramp_band_mismatches",
                              static_cast<double>(band_mismatch), 0.0, 0.5);
  failures += gold::check_abs("normal.ramp_fraction_mismatches",
                              static_cast<double>(fraction_mismatch), 0.0,
                              0.5);
  gold::record("normal.ramp_literal_0p4_mismatches",
               static_cast<double>(literal_0p4_mismatch));

  // The swept pin: the fraction at a fixed set of band voxels, printed with
  // full precision so a change is visible, and checked bitwise.
  std::printf("  swept (i, phi, f2):");
  long swept_mismatch = 0;
  for (const int i : {16, 20, 24, 32, 40, 44, 47}) {
    const double value = phi.host(i, 0);
    std::printf(" (%d, %.17g, %.17g)", i, value, geometry.f2.host(i, 0));
    if (!m6ref::is_band(value, ramp.wells) ||
        geometry.f2.host(i, 0) !=
            m6ref::lever_fraction(value, ramp.wells)) {
      ++swept_mismatch;
    }
  }
  std::printf("\n");
  failures += check(swept_mismatch == 0,
                    "the swept ramp fractions are not the reference lever "
                    "rule bitwise");
  return failures;
}

/**
 * \brief The analytic normals of the single-mode and two-mode fields.
 *
 * A pure Fourier mode's spectral derivative is exact at every voxel, so this
 * is the mode's STRONG anchor: the sampled field is `0.5 + A sin(k.x)`, the
 * analytic normal is `sign(cos) k/|k|` wherever `cos != 0`, and the only
 * excluded voxels are the exact stationary lines, whose analytic gradient is
 * below the production floor and which are asserted to take the fallback
 * semantics (a zero normal and the nearest well's fraction). The two-mode
 * field has no stationary voxel on the 64-grid, so it compares all 4096.
 *
 * \param map   The production precompute.
 * \param grid  The spectral grid.
 * \param wells The coexistence pair (the tie rule's midpoint).
 * \return The number of failed checks.
 */
int run_analytic_modes(PhaseFieldMap& map, const SpectralGrid& grid,
                       const m6ref::KnownWells& wells) {
  int failures = 0;
  const double h = grid.Lx / grid.Nx;
  const auto wave_number = [&](int image) {
    return kTwoPi / grid.Lx *
           static_cast<double>((image <= grid.Nx / 2) ? image
                                                      : image - grid.Nx);
  };
  long fallback_mismatch = 0;
  std::printf("\n-- the analytic normals: single and two Fourier modes\n");

  // The single mode: one stationary line pair, excluded and asserted.
  {
    const int image_x = 3;
    const int image_y = 1;
    const double kx = wave_number(image_x);
    const double ky = wave_number(image_y);
    const double amplitude = 0.15;
    Field<double> phi("phi", grid.Nx, grid.Ny);
    for (int j = 0; j < grid.Ny; ++j) {
      for (int i = 0; i < grid.Nx; ++i) {
        const double x = (i + 0.5) * h;
        const double y = (j + 0.5) * h;
        phi.host(i, j) = 0.5 + amplitude * std::sin(kx * x + ky * y);
      }
    }
    const InterfaceGeometry geometry = map.compute(phi);
    const double magnitude = std::hypot(kx, ky);
    double worst = 0.0;
    long stationary = 0;
    long compared = 0;
    long nz_nonzero = 0;
    for (int j = 0; j < grid.Ny; ++j) {
      for (int i = 0; i < grid.Nx; ++i) {
        const double x = (i + 0.5) * h;
        const double y = (j + 0.5) * h;
        const double cosine = std::cos(kx * x + ky * y);
        const double analytic_x = -amplitude * kx * cosine;
        const double analytic_y = -amplitude * ky * cosine;
        if (std::hypot(analytic_x, analytic_y) <= kGradFloor) {
          ++stationary;
          // The fallback semantics at a sub-floor voxel: zero normal, the
          // nearest well's exact fraction.
          const double value = phi.host(i, j);
          const double expected = (value > wells.midpoint()) ? 1.0 : 0.0;
          if (geometry.nx.host(i, j) != 0.0 ||
              geometry.ny.host(i, j) != 0.0 ||
              geometry.f2.host(i, j) != expected) {
            ++fallback_mismatch;
          }
          continue;
        }
        ++compared;
        const double sign = (cosine > 0.0) ? 1.0 : -1.0;
        const double expected_x = sign * kx / magnitude;
        const double expected_y = sign * ky / magnitude;
        worst = std::max(worst, std::abs(geometry.nx.host(i, j) -
                                         expected_x));
        worst = std::max(worst, std::abs(geometry.ny.host(i, j) -
                                         expected_y));
        if (geometry.nz.host(i, j) != 0.0) {
          ++nz_nonzero;
        }
      }
    }
    std::printf("  single mode (kx=3, ky=1, A=0.15): worst %.3e over %ld; "
                "stationary %ld, fallbacks %ld\n",
                worst, compared, stationary, geometry.fallback_voxels);
    failures += gold::check_le("normal.single_mode_worst", worst,
                               kModeWorstTol);
    failures += check(geometry.fallback_voxels == stationary,
                      "the single mode's fallback set is not its stationary "
                      "set");
    failures += check(fallback_mismatch == 0,
                      "a single-mode fallback voxel has a non-zero normal or "
                      "the wrong nearest well");
    failures += check(nz_nonzero == 0, "the single mode has a non-zero nz");
  }

  // The two modes: no stationary voxel, so every voxel is compared.
  {
    const int image_x1 = 3;
    const int image_y1 = 1;
    const int image_x2 = 1;
    const int image_y2 = 2;
    const double kx1 = wave_number(image_x1);
    const double ky1 = wave_number(image_y1);
    const double kx2 = wave_number(image_x2);
    const double ky2 = wave_number(image_y2);
    const double a1 = 0.06;
    const double a2 = 0.05;
    Field<double> phi("phi", grid.Nx, grid.Ny);
    for (int j = 0; j < grid.Ny; ++j) {
      for (int i = 0; i < grid.Nx; ++i) {
        const double x = (i + 0.5) * h;
        const double y = (j + 0.5) * h;
        phi.host(i, j) = 0.5 + a1 * std::sin(kx1 * x + ky1 * y) +
                         a2 * std::sin(kx2 * x - ky2 * y);
      }
    }
    const InterfaceGeometry geometry = map.compute(phi);
    double worst = 0.0;
    long stationary = 0;
    long nz_nonzero = 0;
    for (int j = 0; j < grid.Ny; ++j) {
      for (int i = 0; i < grid.Nx; ++i) {
        const double x = (i + 0.5) * h;
        const double y = (j + 0.5) * h;
        const double cos1 = std::cos(kx1 * x + ky1 * y);
        const double cos2 = std::cos(kx2 * x - ky2 * y);
        const double gx = a1 * kx1 * cos1 + a2 * kx2 * cos2;
        const double gy = a1 * ky1 * cos1 - a2 * ky2 * cos2;
        const double magnitude = std::hypot(gx, gy);
        if (magnitude <= kGradFloor) {
          ++stationary;
          continue;
        }
        worst = std::max(worst,
                         std::abs(geometry.nx.host(i, j) - gx / magnitude));
        worst = std::max(worst,
                         std::abs(geometry.ny.host(i, j) - gy / magnitude));
        if (geometry.nz.host(i, j) != 0.0) {
          ++nz_nonzero;
        }
      }
    }
    std::printf("  two modes: worst %.3e over %d; stationary %ld, "
                "fallbacks %ld\n",
                worst, grid.Nx * grid.Ny, stationary,
                geometry.fallback_voxels);
    failures += gold::check_le("normal.two_modes_worst", worst,
                               kModeWorstTol);
    failures += check(stationary == 0,
                      "the two-mode field has a sub-floor voxel (the fixture "
                      "was chosen to have none)");
    failures += check(geometry.fallback_voxels == 0,
                      "the two-mode field took a fallback");
    failures += check(nz_nonzero == 0, "the two-mode field has a non-zero nz");
  }
  return failures;
}

/**
 * \brief The independent transform: a naive DFT of the same samples.
 *
 * The FFT backend is the object under test, so the cross-check recomputes the
 * gradient with a direct (separable) DFT at the physical wave numbers and the
 * cell-centred coordinates. It shares the CONVENTION (which is the point:
 * the M2 offset/normalisation failure class is a convention bug) but not the
 * backend's plans or its transposes, and it evaluates every band voxel. On
 * the default tilted tanh -- a 2-voxel interface, where the normal itself is
 * aliasing-dominated -- the two agree at roundoff because they compute the
 * SAME truncated spectral derivative; the analytic-leg accuracy is a separate
 * question and is measured separately.
 *
 * \param map  The production precompute.
 * \param grid The spectral grid.
 * \param tanh The default tilted-tanh fixture.
 * \param phi  The fixture's field.
 * \return The number of failed checks.
 */
int run_dft_cross_check(PhaseFieldMap& map, const SpectralGrid& grid,
                        const m6ref::TanhFixture& tanh,
                        const Field<double>& phi) {
  int failures = 0;
  const int n = grid.Nx;
  const double h = grid.Lx / n;
  const auto wave_number = [&](int image) {
    return kTwoPi / grid.Lx *
           static_cast<double>((image <= n / 2) ? image : image - n);
  };
  using complex = std::complex<double>;
  // The forward transform, separable: `a[q][r] = sum_ij phi_ij e^{-i(kx x + ky y)}`.
  std::vector<complex> ex(static_cast<std::size_t>(n) * n);
  std::vector<complex> ey(static_cast<std::size_t>(n) * n);
  std::vector<complex> sx(static_cast<std::size_t>(n) * n);
  std::vector<complex> a(static_cast<std::size_t>(n) * n);
  for (int q = 0; q < n; ++q) {
    const double kx = wave_number(q);
    for (int i = 0; i < n; ++i) {
      ex[static_cast<std::size_t>(q * n + i)] =
          std::exp(complex(0.0, -kx * (i + 0.5) * h));
    }
  }
  for (int r = 0; r < n; ++r) {
    const double ky = wave_number(r);
    for (int j = 0; j < n; ++j) {
      ey[static_cast<std::size_t>(r * n + j)] =
          std::exp(complex(0.0, -ky * (j + 0.5) * h));
    }
  }
  for (int q = 0; q < n; ++q) {
    for (int j = 0; j < n; ++j) {
      complex acc(0.0, 0.0);
      for (int i = 0; i < n; ++i) {
        acc += phi.host(i, j) * ex[static_cast<std::size_t>(q * n + i)];
      }
      sx[static_cast<std::size_t>(q * n + j)] = acc;
    }
  }
  for (int q = 0; q < n; ++q) {
    for (int r = 0; r < n; ++r) {
      complex acc(0.0, 0.0);
      for (int j = 0; j < n; ++j) {
        acc += sx[static_cast<std::size_t>(q * n + j)] *
               ey[static_cast<std::size_t>(r * n + j)];
      }
      a[static_cast<std::size_t>(q * n + r)] = acc;
    }
  }
  // The derivative sums, factorised over `r` first for each `(q, j)`.
  std::vector<complex> sum_x(static_cast<std::size_t>(n) * n);
  std::vector<complex> sum_y(static_cast<std::size_t>(n) * n);
  for (int q = 0; q < n; ++q) {
    for (int j = 0; j < n; ++j) {
      complex acc_x(0.0, 0.0);
      complex acc_y(0.0, 0.0);
      for (int r = 0; r < n; ++r) {
        const double ky = wave_number(r);
        const complex value =
            a[static_cast<std::size_t>(q * n + r)] *
            std::conj(ey[static_cast<std::size_t>(r * n + j)]);
        acc_x += value;
        acc_y += value * complex(0.0, ky);
      }
      sum_x[static_cast<std::size_t>(q * n + j)] = acc_x;
      sum_y[static_cast<std::size_t>(q * n + j)] = acc_y;
    }
  }
  const InterfaceGeometry geometry = map.compute(phi);
  double worst = 0.0;
  long compared = 0;
  const double inverse = 1.0 / (static_cast<double>(n) * n);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      if (!m6ref::is_band(phi.host(i, j), tanh.wells)) continue;
      complex gx(0.0, 0.0);
      complex gy(0.0, 0.0);
      for (int q = 0; q < n; ++q) {
        const double kx = wave_number(q);
        const complex phase_x = std::conj(ex[static_cast<std::size_t>(
            q * n + i)]);
        gx += complex(0.0, kx) * phase_x *
              sum_x[static_cast<std::size_t>(q * n + j)];
        gy += phase_x * sum_y[static_cast<std::size_t>(q * n + j)];
      }
      const double dft_x = gx.real() * inverse;
      const double dft_y = gy.real() * inverse;
      const double magnitude = std::hypot(dft_x, dft_y);
      if (magnitude == 0.0) continue;
      ++compared;
      worst = std::max(worst, std::abs(geometry.nx.host(i, j) -
                                       dft_x / magnitude));
      worst = std::max(worst, std::abs(geometry.ny.host(i, j) -
                                       dft_y / magnitude));
    }
  }
  std::printf("\n-- the independent naive-DFT transform (default tanh)\n");
  std::printf("  compared %ld band voxels; worst %.3e\n", compared, worst);
  failures += gold::check_le("normal.dft_worst", worst, kDftRelTol);
  return failures;
}

/**
 * \brief The resolved and default closed-form fixtures vs their analytic
 *        normals.
 *
 * Two families, three widths each: the tilted tanh (widths in `t` units, so
 * `width * n` voxels across the transition) and the circle (widths in voxel
 * units). For each the fixture's own band count is pinned against production
 * (the strict well predicate, which the reference builder computes
 * independently), the `nz == 0` property is checked bitwise, and the
 * analytic normal is compared over the GEOMETRIC CORE (`sech^2 >= 1/2`, the
 * gradient within a factor two of the profile's local maximum). The resolved
 * widths carry the accuracy pins. Every fixture also records the componentwise
 * worst over the WHOLE strict band; that is the set that exposes finding 1,
 * because at the default widths the analytic core is empty (tanh) or a few
 * dozen voxels (circle) while the band is aliasing-dominated.
 *
 * A band-worst is printed for every fixture and recorded; only the resolved
 * widths gate on the core. The band set includes a fixture's sub-floor
 * fallback voxels, whose zeroed normal is itself an O(1) direction error, but
 * on the default circle the non-fallback band measures the same 1.9997, so
 * the finding does not rest on the zeros.
 *
 * \param map  The production precompute.
 * \param grid The spectral grid.
 * \return The number of failed checks.
 */
int run_closed_form_fixtures(PhaseFieldMap& map,
                             const SpectralGrid& grid) {
  int failures = 0;
  std::printf("\n-- the m6ref tanh and circle fixtures vs the analytic "
              "normal\n");
  const int tilts[2][2] = {{1, 2}, {2, 1}};
  for (const double width : {0.03, 0.5, 1.0}) {
    for (const auto& tilt : tilts) {
      m6ref::TanhSpec spec;
      spec.n = grid.Nx;
      spec.p = tilt[0];
      spec.q = tilt[1];
      spec.width = width;
      const m6ref::TanhFixture tanh = m6ref::make_tilted_tanh(spec);
      Field<double> phi("phi", grid.Nx, grid.Ny);
      m6ref::fill_phi(phi, tanh.field);
      const InterfaceGeometry geometry = map.compute(phi);
      double worst = 0.0;
      double rms = 0.0;
      long core = 0;
      long nz_nonzero = 0;
      double band_worst = 0.0;
      double active_worst = 0.0;
      long band_compared = 0;
      long active_compared = 0;
      for (int j = 0; j < grid.Ny; ++j) {
        for (int i = 0; i < grid.Nx; ++i) {
          if (geometry.nz.host(i, j) != 0.0) {
            ++nz_nonzero;
          }
          const m6ref::Normal3 normal = tanh.analytic_normal(i, j);
          const bool defined = normal[0] != 0.0 || normal[1] != 0.0;
          if (defined &&
              m6ref::is_band(phi.host(i, j), tanh.wells)) {
            const double bx =
                std::abs(geometry.nx.host(i, j) - normal[0]);
            const double by =
                std::abs(geometry.ny.host(i, j) - normal[1]);
            const double deviation = std::max(bx, by);
            band_worst = std::max(band_worst, deviation);
            ++band_compared;
            if (geometry.nx.host(i, j) != 0.0 ||
                geometry.ny.host(i, j) != 0.0) {
              active_worst = std::max(active_worst, deviation);
              ++active_compared;
            }
          }
          const double t = m6ref::tilt_coordinate(tilt[0], tilt[1], i, j,
                                                  tanh.n);
          const double argument = std::sin(kTwoPi * t) / width;
          const double sech2 =
              1.0 / std::pow(std::cosh(argument), 2.0);
          if (sech2 < 0.5 || !defined) continue;
          const double ex = std::abs(geometry.nx.host(i, j) - normal[0]);
          const double ey = std::abs(geometry.ny.host(i, j) - normal[1]);
          worst = std::max(worst, std::max(ex, ey));
          rms += ex * ex + ey * ey;
          ++core;
        }
      }
      const std::string label = "tanh_w" + std::to_string(width) + "_p" +
                                std::to_string(tilt[0]) + "q" +
                                std::to_string(tilt[1]);
      std::printf("  %-16s band %lld (prod %ld, fb %ld), band-worst %.3e "
                  "over %ld (non-fallback %.3e over %ld), core %ld",
                  label.c_str(), tanh.band_count, geometry.band_voxels,
                  geometry.fallback_voxels, band_worst, band_compared,
                  active_worst, active_compared, core);
      if (core > 0) {
        std::printf(", core-worst %.3e, core-rms %.3e\n", worst,
                    std::sqrt(rms / static_cast<double>(core)));
      } else {
        std::printf(", core-worst n/a (empty core)\n");
      }
      failures += check(geometry.band_voxels == tanh.band_count,
                        "the tanh's production band disagrees with the "
                        "fixture");
      failures += check(nz_nonzero == 0, "a tanh fixture has a non-zero nz");
      failures += check(band_compared == tanh.band_count,
                        "a tanh band voxel has no analytic normal");
      gold::record((label + "_band_worst").c_str(), band_worst);
      gold::record((label + "_band_active_worst").c_str(), active_worst);
      if (width == 0.03) {
        // A 1.9-voxel interface: recorded, not gated (finding 1).
        gold::record((label + "_core").c_str(), static_cast<double>(core));
      } else if (width == 0.5) {
        failures += gold::check_le((label + "_worst").c_str(), worst,
                                   kTanhHalfWorst);
        failures += gold::check_le(
            (label + "_rms").c_str(),
            core > 0 ? std::sqrt(rms / static_cast<double>(core)) : 0.0,
            kTanhHalfRms);
        failures += check(core > 0, "the tanh half-width core is empty");
      } else {
        failures += gold::check_le((label + "_worst").c_str(), worst,
                                   kTanhFullWorst);
        failures += gold::check_le(
            (label + "_rms").c_str(),
            core > 0 ? std::sqrt(rms / static_cast<double>(core)) : 0.0,
            kTanhFullRms);
        failures += check(core > 0, "the tanh full-width core is empty");
      }
    }
  }

  for (const double width : {0.5, 1.0, 2.0}) {
    m6ref::CircleSpec spec;
    spec.n = grid.Nx;
    spec.width = width;
    const m6ref::CircleFixture circle = m6ref::make_circle(spec);
    Field<double> phi("phi", grid.Nx, grid.Ny);
    m6ref::fill_phi(phi, circle.field);
    const InterfaceGeometry geometry = map.compute(phi);
    double worst = 0.0;
    double rms = 0.0;
    long core = 0;
    long nz_nonzero = 0;
    long core_fallback = 0;
    double band_worst = 0.0;
    double active_worst = 0.0;
    long band_compared = 0;
    long active_compared = 0;
    for (int j = 0; j < grid.Ny; ++j) {
      for (int i = 0; i < grid.Nx; ++i) {
        if (geometry.nz.host(i, j) != 0.0) {
          ++nz_nonzero;
        }
        const m6ref::Normal3 normal = circle.analytic_normal(i, j);
        const bool defined = normal[0] != 0.0 || normal[1] != 0.0;
        if (defined && m6ref::is_band(phi.host(i, j), circle.wells)) {
          const double bx = std::abs(geometry.nx.host(i, j) - normal[0]);
          const double by = std::abs(geometry.ny.host(i, j) - normal[1]);
          const double deviation = std::max(bx, by);
          band_worst = std::max(band_worst, deviation);
          ++band_compared;
          if (geometry.nx.host(i, j) != 0.0 ||
              geometry.ny.host(i, j) != 0.0) {
            active_worst = std::max(active_worst, deviation);
            ++active_compared;
          }
        }
        const double x = static_cast<double>(i) + 0.5 - circle.cx;
        const double y = static_cast<double>(j) + 0.5 - circle.cy;
        const double r = std::sqrt(x * x + y * y);
        const double argument = (r - circle.r0) / width;
        const double sech2 = 1.0 / std::pow(std::cosh(argument), 2.0);
        if (sech2 < 0.5 || !defined) continue;
        ++core;
        if (geometry.nx.host(i, j) == 0.0 &&
            geometry.ny.host(i, j) == 0.0) {
          ++core_fallback;
        }
        const double ex = std::abs(geometry.nx.host(i, j) - normal[0]);
        const double ey = std::abs(geometry.ny.host(i, j) - normal[1]);
        worst = std::max(worst, std::max(ex, ey));
        rms += ex * ex + ey * ey;
      }
    }
    const std::string label = "circle_w" + std::to_string(width);
    std::printf("  %-16s band %lld (prod %ld, fb %ld), band-worst %.3e "
                "over %ld (non-fallback %.3e over %ld), core %ld",
                label.c_str(), circle.band_count, geometry.band_voxels,
                geometry.fallback_voxels, band_worst, band_compared,
                active_worst, active_compared, core);
    if (core > 0) {
      std::printf(", core-worst %.3e, core-rms %.3e\n", worst,
                  std::sqrt(rms / static_cast<double>(core)));
    } else {
      std::printf(", core-worst n/a (empty core)\n");
    }
    failures += check(geometry.band_voxels == circle.band_count,
                      "the circle's production band disagrees with the "
                      "fixture");
    failures += check(nz_nonzero == 0, "a circle fixture has a non-zero nz");
    failures += check(core_fallback == 0,
                      "a circle core voxel took the sub-floor fallback");
    failures += check(band_compared == circle.band_count,
                      "a circle band voxel has no analytic normal");
    gold::record((label + "_band_worst").c_str(), band_worst);
    gold::record((label + "_band_active_worst").c_str(), active_worst);
    if (width == 2.0) {
      failures += gold::check_le((label + "_worst").c_str(), worst,
                                 kCircleWorst);
      failures += gold::check_le(
          (label + "_rms").c_str(),
          core > 0 ? std::sqrt(rms / static_cast<double>(core)) : 0.0,
          kCircleRms);
      failures += check(core > 0, "the circle core is empty");
    } else {
      // A 0.5-1 voxel ring: recorded, not gated (finding 2).
      gold::record((label + "_core_worst").c_str(), worst);
      gold::record((label + "_core_rms").c_str(),
                   core > 0 ? std::sqrt(rms / static_cast<double>(core))
                            : 0.0);
      gold::record((label + "_core").c_str(), static_cast<double>(core));
    }
  }
  return failures;
}

/**
 * \brief The sub-floor fallback teeth: count, nearest well, the tie, zeros.
 *
 * Four fixtures, each pinning one thing the fallback can get wrong:
 *
 * - the band-limited cosine crest has EXACTLY ONE band voxel whose gradient
 *   is below the floor (the crest), at both nearest-well branches: the count,
 *   the nearest well's exact fraction, and the zeroed normal are all asserted;
 * - the m6ref flat Gaussian plant pins the TIE (amplitude 0.5 makes the crest
 *   exactly the midpoint, which must resolve to phase 1) and the two branches;
 *   its measured fallback count is not one -- the Gaussian's tail stays
 *   strictly inside the wells, and its gradient is sub-floor out to where the
 *   profile underflows, so the count is RECORDED, not pinned to one (finding
 *   3);
 * - a uniform field at the exact midpoint is the degenerate case: every voxel
 *   is a band voxel, every gradient is exactly zero, so every voxel falls
 *   back and ties to phase 1;
 * - the clean default tanh has no fallback at all.
 *
 * \param map  The production precompute.
 * \param grid The spectral grid.
 * \return The number of failed checks.
 */
int run_fallback_teeth(PhaseFieldMap& map, const SpectralGrid& grid) {
  int failures = 0;
  std::printf("\n-- the sub-floor fallback teeth\n");
  const m6ref::KnownWells wells{};

  // The band-limited cosine crest: one planted sub-floor band voxel.
  for (const double peak : {0.55, 0.45}) {
    Field<double> phi("phi", grid.Nx, grid.Ny);
    const int i0 = 16;
    const int j0 = 16;
    const double x0 = (i0 + 0.5) * (kTwoPi / grid.Nx);
    const double y0 = (j0 + 0.5) * (kTwoPi / grid.Ny);
    for (int j = 0; j < grid.Ny; ++j) {
      for (int i = 0; i < grid.Nx; ++i) {
        const double x = (i + 0.5) * (kTwoPi / grid.Nx);
        const double y = (j + 0.5) * (kTwoPi / grid.Ny);
        phi.host(i, j) =
            peak - 0.13 * ((1.0 - std::cos(x - x0)) +
                           (1.0 - std::cos(y - y0)));
      }
    }
    const InterfaceGeometry geometry = map.compute(phi);
    const double crest = phi.host(i0, j0);
    const double expected = (crest > wells.midpoint()) ? 1.0 : 0.0;
    long nz_nonzero = 0;
    for (int j = 0; j < grid.Ny; ++j) {
      for (int i = 0; i < grid.Nx; ++i) {
        if (geometry.nz.host(i, j) != 0.0) ++nz_nonzero;
      }
    }
    std::printf("  cosine crest peak %.2f: band %ld, fallback %ld, crest "
                "phi %.17g, f2 %.17g, n=(%.3e, %.3e)\n",
                peak, geometry.band_voxels, geometry.fallback_voxels, crest,
                geometry.f2.host(i0, j0), geometry.nx.host(i0, j0),
                geometry.ny.host(i0, j0));
    failures += gold::check_abs("normal.cosine_fallbacks",
                                static_cast<double>(geometry.fallback_voxels),
                                1.0, 0.5);
    failures += check(geometry.f2.host(i0, j0) == expected,
                      "the cosine crest's nearest well is wrong");
    failures += check(geometry.nx.host(i0, j0) == 0.0 &&
                          geometry.ny.host(i0, j0) == 0.0 &&
                          geometry.nz.host(i0, j0) == 0.0,
                      "the cosine crest's normal is not exactly zero");
    failures += check(nz_nonzero == 0, "the cosine fixture has a non-zero nz");
  }

  // The m6ref flat Gaussian plant: the tie and the two branches.
  for (const double amplitude : {0.4, 0.5, 0.6}) {
    m6ref::FlatPlantSpec spec;
    spec.n = grid.Nx;
    spec.i0 = 32;
    spec.j0 = 32;
    spec.amplitude = amplitude;
    const m6ref::FlatBandPlant plant = m6ref::make_flat_band_plant(spec);
    Field<double> phi("phi", grid.Nx, grid.Ny);
    m6ref::fill_phi(phi, plant.field);
    const InterfaceGeometry geometry = map.compute(phi);
    const double crest_f2 = geometry.f2.host(32, 32);
    const double crest_nx = geometry.nx.host(32, 32);
    const double crest_ny = geometry.ny.host(32, 32);
    const double crest_nz = geometry.nz.host(32, 32);
    const double expected = (plant.crest_phase == 2) ? 1.0 : 0.0;
    std::printf("  plant amp %.2f: crest phi %.17g (mid %.17g), phase %d, "
                "band %lld (prod %ld), fallback %ld\n",
                amplitude, plant.crest_phi, plant.wells.midpoint(),
                plant.crest_phase, plant.band_count, geometry.band_voxels,
                geometry.fallback_voxels);
    failures += check(geometry.band_voxels == plant.band_count,
                      "the plant's production band disagrees with the "
                      "fixture");
    failures += check(crest_f2 == expected,
                      "the plant crest does not take its nearest well");
    failures += check(crest_nx == 0.0 && crest_ny == 0.0 && crest_nz == 0.0,
                      "the plant crest's normal is not exactly zero");
    failures += check(geometry.fallback_voxels >= 1,
                      "the plant crest was not counted as a fallback");
    gold::record("normal.plant_fallbacks",
                 static_cast<double>(geometry.fallback_voxels));
    if (amplitude == 0.5) {
      failures += check(plant.crest_phi == plant.wells.midpoint(),
                        "the plant's amplitude-0.5 crest is not the exact "
                        "midpoint");
      failures += check(expected == 0.0,
                        "the exact-midpoint tie did not resolve to phase 1");
    }
  }

  // The uniform midpoint: every voxel is a tie, every gradient is zero.
  {
    Field<double> phi("phi", grid.Nx, grid.Ny);
    for (int j = 0; j < grid.Ny; ++j) {
      for (int i = 0; i < grid.Nx; ++i) {
        phi.host(i, j) = 0.5;
      }
    }
    const InterfaceGeometry geometry = map.compute(phi);
    long non_tie = 0;
    long nz_nonzero = 0;
    for (int j = 0; j < grid.Ny; ++j) {
      for (int i = 0; i < grid.Nx; ++i) {
        if (geometry.f2.host(i, j) != 0.0 ||
            geometry.nx.host(i, j) != 0.0 ||
            geometry.ny.host(i, j) != 0.0) {
          ++non_tie;
        }
        if (geometry.nz.host(i, j) != 0.0) ++nz_nonzero;
      }
    }
    std::printf("  uniform 0.5: band %ld, fallback %ld, non-tie voxels %ld\n",
                geometry.band_voxels, geometry.fallback_voxels, non_tie);
    failures += gold::check(
        "normal.uniform_band", static_cast<double>(geometry.band_voxels),
        static_cast<double>(grid.Nx) * grid.Ny, 0.0);
    failures += check(geometry.fallback_voxels ==
                          static_cast<long>(grid.Nx) * grid.Ny,
                      "the uniform midpoint field did not fall back "
                      "everywhere");
    failures += check(non_tie == 0,
                      "a uniform-midpoint voxel is not the phase-1 tie");
    failures += check(nz_nonzero == 0, "the uniform field has a non-zero nz");
  }

  // The clean default tanh: no fallback at all.
  {
    const m6ref::TanhFixture tanh = m6ref::make_tilted_tanh();
    Field<double> phi("phi", grid.Nx, grid.Ny);
    m6ref::fill_phi(phi, tanh.field);
    const InterfaceGeometry geometry = map.compute(phi);
    std::printf("  clean default tanh: fallback %ld\n",
                geometry.fallback_voxels);
    failures += check(geometry.fallback_voxels == 0,
                      "the clean tanh has a fallback voxel");
  }
  return failures;
}

/**
 * \brief Mode `normal`: the R1 pin, the analytic anchors and the teeth.
 * \param grid The spectral grid.
 * \param comm The MPI communicator.
 * \return The number of failed checks.
 */
int run_normal(const SpectralGrid& grid, void* comm) {
  int failures = 0;
  const m6ref::M6CheckReport report = m6ref::check_m6_reference_math();
  std::printf("m6ref self-check: %d comparisons, worst relative deviation "
              "%.3e\n",
              report.checks, report.worst_rel);
  failures += check(report.checks > 0,
                    "the reference self-check ran no comparisons");
  failures += gold::check_le("m6ref.self_worst_rel", report.worst_rel,
                             m6ref::kRoundoffRel);
  const m6ref::KnownWells wells{};
  PhaseFieldMap map(grid, comm, wells.c1, wells.c2);
  const m6ref::RampFixture ramp = m6ref::make_known_wells_ramp();
  Field<double> ramp_phi("ramp_phi", grid.Nx, grid.Ny);
  m6ref::fill_phi(ramp_phi, ramp.field);
  failures += run_ramp(map, ramp, ramp_phi);
  failures += run_analytic_modes(map, grid, wells);
  const m6ref::TanhFixture tanh = m6ref::make_tilted_tanh();
  Field<double> tanh_phi("tanh_phi", grid.Nx, grid.Ny);
  m6ref::fill_phi(tanh_phi, tanh.field);
  failures += run_dft_cross_check(map, grid, tanh, tanh_phi);
  failures += run_closed_form_fixtures(map, grid);
  failures += run_fallback_teeth(map, grid);
  return failures;
}

/**
 * \brief Run one mode, converting a thrown reference refusal into a failure.
 * \param mode The argv mode (`laminate` or `normal`).
 * \param grid The spectral grid.
 * \param comm The MPI communicator.
 * \return The number of failed checks, or 2 on an unknown mode.
 */
int run_mode(const std::string& mode, const SpectralGrid& grid, void* comm) {
  try {
    if (mode == "laminate") {
      return run_laminate(grid, comm);
    }
    if (mode == "normal") {
      return run_normal(grid, comm);
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: after the reference self-check: %s\n",
                 error.what());
    return 1;
  }
  return 2;
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to `alouette::Runtime::init`.
 * \param argv `argv[1]` selects the mode (`laminate` or `normal`).
 * \return 0 on success, 1 on a failed check, 2 on a usage error.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <laminate|normal>\n",
                 argc > 0 ? argv[0] : "test_m6_rule");
    alouette::Runtime::finalize();
    return 2;
  }
  const std::string mode = argv[1];
  const SpectralGrid grid(kN, kN, kL, kL);
  const int failures = run_mode(mode, grid, alouette::Runtime::mpi_comm());
  if (failures == 2) {
    std::fprintf(stderr, "unknown mode '%s' (expected laminate|normal)\n",
                 mode.c_str());
    alouette::Runtime::finalize();
    return 2;
  }
  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m6.%s: %d check(s) failed\n",
                 mode == "laminate" ? "laminate_rule" : "normal_spectral",
                 failures);
    alouette::Runtime::finalize();
    return 1;
  }
  std::printf("\nPASS: m6.%s\n",
              mode == "laminate" ? "laminate_rule" : "normal_spectral");
  alouette::Runtime::finalize();
  return 0;
}
