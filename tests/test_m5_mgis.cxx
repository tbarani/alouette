// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m5_mgis.cxx
 * \brief The M5 end-to-end MFront/MGIS gates: `m5.mgis_elastic` -- the
 *        MechanicsCell solved TWICE per fixture (the built-in Lame fields vs
 *        a `materials::MgisLaw` over per-voxel YoungModulus/PoissonRatio
 *        converted IN-TEST from the same Lame pair), C* compared
 *        componentwise -- and `m5.mgis_conductivity` -- the `MgisProperty`
 *        evaluator feeding M4's `ThermalCell`: the per-phase table on the m4
 *        laminate anchors, the graded-temperature field, and the STRICT
 *        bounds refusals.
 * \author Tommaso Barani
 *
 * ONE binary, TWO modes (`argv[1]`), the ctest entries wired in
 * `tests/CMakeLists.txt` under `ALOUETTE_WITH_MGIS=ON`. The four behaviour
 * library paths arrive as absolute argv after the mode (D11's runtime
 * discovery: `<mode> <Elasticity> <Norton> <J2> <ThermalConductivity>`);
 * each mode consumes what it needs.
 *
 * MODE `elastic`. Two fixtures -- the 2D DISK at 64^2 (radius
 * `N sqrt(0.25/pi)` at the centre, the m5.monitor_equilibrium fixture shape,
 * on the `m5ref::kWillotPhases` contrast-10 pair) and the 3D SPHERE at 32^3
 * (`r = N cbrt(3 phi / (4 pi))`, phi = 0.02, the eshelby-gate sizing
 * precedent). Each is solved twice through the SAME driver, same WillotHEX1
 * operator, same AA(5) accelerator, same deterministic noisy start
 * (`m5ref::sweep_stiffness`), same load set:
 *
 *  - cell A: the built-in constructor from the Lame fields (its C0 is the
 *    derived midpoint of the extremes, read back and asserted against the
 *    in-test midpoint);
 *  - cell B: a `MgisLaw` wrapping the Elasticity behaviour, with per-voxel
 *    `YoungModulus = mu (3 lambda + 2 mu)/(lambda + mu)` and
 *    `PoissonRatio = lambda / (2 (lambda + mu))` converted in-test, and C0
 *    PASSED AS cell A's own `lambda0()`/`mu0()` -- so the reference media
 *    are identical by construction and the only difference left is the
 *    constitutive evaluation path. Temperature is the adapter default
 *    (293.15); the Elasticity behaviour is rate-independent, so dt has no
 *    effect (the adapter gate pins the Norton dt scaling separately).
 *
 * The comparison is componentwise over every solved column, against the
 * BUILT-IN cell (the computed-vs-reference bookkeeping rule: the reference
 * is derived from the same driver). Entries above `kStructuralFraction x
 * max |C*_builtin|` are structural and get a RELATIVE gold check; the rest
 * are structural zeros and get an ABSOLUTE one (a pure relative bound near
 * zero is ill-posed -- the `m5.laminate_exact` precedent). Both tolerances
 * are pinned from the measured run (recorded in the numbers below).
 *
 * WHY THIS IS NOT CIRCULAR, stated because it looks it: the built-in
 * `IsotropicLaw` and MFront's Elasticity implement the SAME continuum law,
 * and both cells share the driver, the operator, the accelerator, the load
 * protocol and the noise. What the gate covers is exactly the seam that can
 * silently disagree: the Lame-to-(E, nu) conversion, the adapter's per-voxel
 * property placement (a property field transposed or broadcast would shift
 * the LOCAL stiffness and move C*), the Tridimensional component convention,
 * and the borrowed-buffer repack under a real solve. A transposed absorption
 * of the property fields would survive the adapter gate's uniform checks in
 * (a) only if every voxel were identical -- here they are not.
 *
 * MODE `conductivity`. Three stories, all through
 * `alouette::materials::evaluate_property` on the `Alouette_ThermalConductivity`
 * MaterialLaw (`k = 0.4 + 0.072 (T - 300)` on the declared [250, 350] K
 * bounds):
 *
 *  1. the TABLE case: the T field is 300 K for `i < 32` and 350 K after, so
 *     the evaluated k field is (0.4, 4.0) -- the m4 two-phase contrast-10
 *     laminate SCALED by 0.4. Every voxel is compared against the direct
 *     formula (identical to roundoff, the measured worst is printed), and
 *     the field is then handed to M4's `ThermalCell`: the series and
 *     parallel noisy-iterate solves must land on the `m4.laminate_2d`
 *     anchors -- the harmonic and arithmetic means recomputed from the
 *     voxel array, 1e-8 relative, the same 50/50 split at i = 32;
 *  2. the T0-VARYING case: a non-uniform T linear in x, strictly inside the
 *     declared bounds (`T_i = 300 + 50 (i + 0.5)/N in (300, 350)` -- kept
 *     positive so k stays physical), compared against the direct formula at
 *     every voxel;
 *  3. the REFUSALS, each named, caught and printed: T = 400 out of bounds
 *     (the STRICT policy, status -1 with the property's own upper-bound
 *     message), an undeclared input key, an empty argument map, an unknown
 *     property name, and a missing library.
 *
 * A NOTE ON VOLUME: the elastic mode's cell B re-evaluates the behaviour on
 * every fixed-point iteration (the seam's design -- the state is restarted
 * from s0 each call), so the sweeps are the wall-time driver. MEASURED on
 * the scratch runs (np = 1, this box): elastic 34.1 s, conductivity 0.22 s
 * -- 17.6x and >2700x headroom under the wired 600 s timeouts.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"
#include "alouette/homogenization/thermal/ThermalCell.h"
#include "alouette/materials/MgisLaw.h"
#include "alouette/materials/MgisProperty.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "gold.h"
#include "m5_fixtures.h"

namespace {

namespace mech = alouette::homogenization::mechanics;
namespace thermal = alouette::homogenization::thermal;

// ---------------------------------------------------------------------------
// Shared fixture constants (h = 1, np = 1; the fixtures are local-slab)
// ---------------------------------------------------------------------------

/// Cells along x of the 2D fixtures (the m4/m5 64^2 convention).
constexpr int kNx2 = 64;
/// Cells along y of the 2D fixtures.
constexpr int kNy2 = 64;
/// Domain length along x (h = 1 with kNx2 = 64).
constexpr double kLx2 = static_cast<double>(kNx2);
/// Domain length along y (h = 1 with kNy2 = 64).
constexpr double kLy2 = static_cast<double>(kNy2);

/// Cells per axis of the 3D sphere fixture (the eshelby-gate precedent size).
constexpr int kN3 = 32;
/// Domain length per axis of the 3D fixture (h = 1).
constexpr double kL3 = static_cast<double>(kN3);

/// Convergence tolerance on the monitor eta (pre-registered, the m4/m5 value).
constexpr double kEtaTol = 1e-10;
/// Outer-iteration budget per solve (pre-registered, the m4/m5 value).
constexpr int kMaxIter = 2000;

/// pi, from the shared 2 pi (strict -std=c++20 has no M_PI).
constexpr double kPi = 0.5 * m5ref::kTwoPi;

/// Nominal disk area fraction of the 2D elastic fixture (the
/// m5.monitor_equilibrium disk: radius `N sqrt(0.25/pi)` at the centre).
constexpr double kDiskAreaFraction = 0.25;

/// Nominal sphere volume fraction of the 3D elastic fixture (the
/// m5.eshelby dilute sizing precedent, phi = 0.02).
constexpr double kSpherePhi = 0.02;

/// The pseudo-time step handed to the MgisLaw (rate-independent behaviour:
/// the value is free; 1.0 keeps it visibly a step, not a physical scale).
constexpr double kMgisTimeStep = 1.0;

/// Absolute floor on the derived-reference C0 read-backs (the midpoint of
/// the extremes is computed the same way in-test; only summation roundoff
/// remains).
constexpr double kC0Floor = 1e-12;

/// The structural-vs-zero classification of a C* entry: `|C*_builtin| <=
/// kStructuralFraction x max|C*_builtin|` marks a structural zero. MEASURED
/// on the scratch runs: the largest structural-zero magnitude is ~2.2e-13
/// (C25 of the disk, i.e. ~1.3e-13 of the matrix scale 1.72) and the
/// smallest physical coupling entry is ~1.3e-3 (C41 of the disk, ~7.5e-4
/// relative), so 1e-6 sits ~7 orders above every zero and ~3 orders below
/// every physical entry: nothing physical can be misclassified and no zero
/// can be promoted.
constexpr double kStructuralFraction = 1e-6;

/// Relative gold margin on the structural C* entries. MEASURED worst on the
/// scratch runs: 4.694e-14 (disk2d C42, the overall worst); the sphere's is
/// 1.370e-14. The margin 1e-8 is ~5.3 orders above the measurement (the two
/// cells share the driver, so only the constitutive path's roundoff
/// remains) and well below the smallest physical coupling (~7.5e-4), so it
/// cannot hide a meaningful disagreement.
constexpr double kElasticRelTol = 1e-8;

/// Absolute floor on the structural zeros of the C*-comparison. MEASURED
/// worst residue on the scratch runs: 1.943e-19 (disk2d; the sphere's is
/// exactly 0.0) -- the corners of the roundoff floor. 1e-9 is ~9.7 orders
/// above it and ~3 orders below the smallest physical coupling, so a
/// dropped or transposed term cannot hide (a pure relative bound near zero
/// is ill-posed -- the `m5.laminate_exact` precedent).
constexpr double kElasticZeroFloor = 1e-9;

// ---------------------------------------------------------------------------
// The conductivity-mode constants
// ---------------------------------------------------------------------------

/// The m4 two-layer split: voxels with `i < kTwoLayerSplit` are phase 1.
constexpr int kTwoLayerSplit = kNx2 / 2;

/// The per-phase TABLE temperatures: the MaterialLaw evaluates to k = 0.4 at
/// T = 300 K and to 4.0 at T = 350 K (the m4 contrast-10 pair scaled by 0.4;
/// 350 K is exactly the declared upper bound -- inclusive, measured).
constexpr double kTableT1 = 300.0;
/// The second table temperature (see above).
constexpr double kTableT2 = 350.0;

/// The MaterialLaw's offset: `k = 0.4 + 0.072 (T - 300)`.
constexpr double kLawBase = 0.4;
/// The MaterialLaw's slope (the direct formula the property is compared
/// against, evaluated with the same expression order).
constexpr double kLawSlope = 0.072;

/// The graded-temperature profile: `T_i = 300 + 50 (i + 0.5)/N`, i.e.
/// strictly inside (300, 350) -- inside the declared [250, 350] bounds with
/// margin on both ends, and positive throughout so k stays physical.
constexpr double kGradedTBase = 300.0;
/// The graded profile's span (see above).
constexpr double kGradedTSpan = 50.0;

/// The out-of-bounds fixture's temperature (outside the declared [250:350]).
constexpr double kOutOfBoundsT = 400.0;

/// Relative+absolute margin on the property-vs-direct-formula comparison.
/// MEASURED on the scratch runs: exactly 0.000e+00 at every voxel of BOTH
/// fields (4096 table + 4096 graded) -- MFront and this translation unit
/// evaluate the same expression to the last bit. Pre-registered at 1e-14 so
/// the gate still fires if a future compiler/optimisation inserts a last-ulp
/// difference (the margin is at the roundoff floor, ~14 orders below any
/// real disagreement).
constexpr double kPropertyTol = 1e-14;

/// The m4 `m4.laminate_2d` relative margin on the anchors (pre-registered,
/// the m4 row's own tolerance). MEASURED on the scratch runs: series
/// 3.06e-12, parallel 3.63e-14 -- the noisy solve lands on the recomputed
/// anchors; the margin has ~3.5 orders of headroom over the series
/// measurement and stays 4 orders below any physical misplacement.
constexpr double kM4RelTol = 1e-8;

/// The component names, TFEL order (for the printed lines).
constexpr const char* kComponentNames[mech::kStrainComponents] = {
    "xx", "yy", "zz", "xy", "xz", "yz"};

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/**
 * \brief A single boolean gate: print on failure, count it in the caller.
 *
 * Every numeric check goes through gold::check / gold::check_abs /
 * gold::check_le (computed AND reference printed); this helper carries only
 * the conditions that have no reference value, e.g. "the solve converged".
 *
 * \param ok   The condition under test.
 * \param what Human-readable description of the condition.
 * \return 0 if the check passed, 1 otherwise, so callers can sum failures.
 */
int check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    return 1;
  }
  return 0;
}

/**
 * \brief Run a body that MUST throw, print the refusal, and gate its message.
 *
 * \param what          The refusal's name (printed).
 * \param needle        A substring the message MUST carry (the measured
 *                      message text of MgisLaw/MgisProperty).
 * \param body          The call expected to throw.
 * \param second_needle An optional second required substring ("" = none),
 *                      for refusals whose message must name two things.
 * \return 0 if the body threw a std::exception whose what() carries both
 *         needles; 1 otherwise.
 */
template <typename F>
int expect_refusal(const std::string& what, const std::string& needle, F&& body,
                   const std::string& second_needle = "") {
  try {
    body();
  } catch (const std::exception& error) {
    const std::string message = error.what();
    const bool named = message.find(needle) != std::string::npos &&
                       (second_needle.empty() ||
                        message.find(second_needle) != std::string::npos);
    std::printf("  REFUSAL %-52s %s\n", what.c_str(), named ? "PASS" : "FAIL");
    std::printf("          %s\n", message.c_str());
    if (!named) {
      std::fprintf(stderr, "FAIL: refusal '%s' message lacks '%s'%s\n",
                   what.c_str(), needle.c_str(),
                   second_needle.empty() ? "" : " (or the second needle)");
    }
    return named ? 0 : 1;
  }
  std::printf("  REFUSAL %-52s FAIL (no throw)\n", what.c_str());
  std::fprintf(stderr, "FAIL: refusal '%s' did not throw\n", what.c_str());
  return 1;
}

/**
 * \brief The micro-to-macro Young's modulus of an isotropic pair.
 * `E = mu (3 lambda + 2 mu) / (lambda + mu)`.
 * \param lambda The first Lame coefficient.
 * \param mu     The shear modulus.
 * \return Young's modulus.
 */
double young_of_lame(double lambda, double mu) {
  return mu * (3.0 * lambda + 2.0 * mu) / (lambda + mu);
}

/**
 * \brief The micro-to-macro Poisson ratio of an isotropic pair.
 * `nu = lambda / (2 (lambda + mu))`.
 * \param lambda The first Lame coefficient.
 * \param mu     The shear modulus.
 * \return Poisson's ratio.
 */
double nu_of_lame(double lambda, double mu) {
  return lambda / (2.0 * (lambda + mu));
}

// ---------------------------------------------------------------------------
// The elastic mode
// ---------------------------------------------------------------------------

/**
 * \brief One elastic fixture: the built-in cell and the MgisLaw cell, both
 *        swept, both matrices compared componentwise.
 *
 * \param grid            The spectral grid (its extents fix the slab).
 * \param tag             The gold-name prefix ("disk2d", "sphere3d").
 * \param lambda          The per-voxel first Lame coefficient (borrowed).
 * \param mu              The per-voxel shear modulus (borrowed).
 * \param elasticity_lib  The Elasticity behaviour library path (argv).
 * \param overall_worst_rel  IN/OUT: running worst structural relative miss.
 * \param overall_worst_zero IN/OUT: running worst structural-zero residue.
 * \return Number of failed checks (0 when the fixture is green).
 */
int run_elastic_fixture(const alouette::SpectralGrid& grid, const char* tag,
                        const alouette::Field<double>& lambda,
                        const alouette::Field<double>& mu,
                        const std::string& elasticity_lib,
                        double* overall_worst_rel,
                        double* overall_worst_zero) {
  int failures = 0;
  const int nx = lambda.extent(0);
  const int ny = lambda.extent(1);
  const int nz = lambda.extent(2);

  // The extremes of the two arrays, scanned here rather than assumed: the
  // built-in cell's derived C0 is the midpoint of THESE numbers (note D4).
  double lam_lo = lambda.host(0, 0, 0);
  double lam_hi = lam_lo;
  double mu_lo = mu.host(0, 0, 0);
  double mu_hi = mu_lo;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        lam_lo = std::min(lam_lo, lambda.host(i, j, k));
        lam_hi = std::max(lam_hi, lambda.host(i, j, k));
        mu_lo = std::min(mu_lo, mu.host(i, j, k));
        mu_hi = std::max(mu_hi, mu.host(i, j, k));
      }
    }
  }
  const double expected_lambda0 = 0.5 * (lam_lo + lam_hi);
  const double expected_mu0 = 0.5 * (mu_lo + mu_hi);

  std::printf("\n-- %s: %dx%dx%d, phases (%g, %g)/(%g, %g)\n", tag, nx, ny, nz,
              lam_lo, mu_lo, lam_hi, mu_hi);

  alouette::homogenization::mechanics::MechanicsCell builtin(
      grid, alouette::Runtime::mpi_comm(), lambda, mu);
  std::printf("   derived reference C0 (built-in): lambda0=%.17g mu0=%.17g\n",
              builtin.lambda0(), builtin.mu0());
  failures += gold::check_abs((std::string("el_") + tag + ".lambda0").c_str(),
                              builtin.lambda0(), expected_lambda0, kC0Floor);
  failures += gold::check_abs((std::string("el_") + tag + ".mu0").c_str(),
                              builtin.mu0(), expected_mu0, kC0Floor);

  // The per-voxel (E, nu) of the MgisLaw cell: converted IN-TEST from the
  // same Lame fields, so the constitutive data are the same pair.
  alouette::Field<double> young("YoungModulus", nx, ny, nz);
  alouette::Field<double> nu("PoissonRatio", nx, ny, nz);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        young.host(i, j, k) = young_of_lame(lambda.host(i, j, k), mu.host(i, j, k));
        nu.host(i, j, k) = nu_of_lame(lambda.host(i, j, k), mu.host(i, j, k));
      }
    }
  }
  std::map<std::string, alouette::Field<double>> properties;
  properties.emplace("YoungModulus", young);
  properties.emplace("PoissonRatio", nu);

  // Tridimensional: a 2D cell run is generalized plane strain, so the
  // behaviour integrates the 6-component world and the CELL pins eps_zz = 0
  // (the adapter gate documents MGIS's own PlaneStrain alternative).
  // Temperature is the adapter default (293.15); dt is free (elastic).
  alouette::materials::MgisLaw law(
      nx, ny, nz, elasticity_lib, "Elasticity",
      alouette::materials::MgisHypothesis::Tridimensional, kMgisTimeStep,
      properties);
  alouette::homogenization::mechanics::MechanicsCell mgis(
      grid, alouette::Runtime::mpi_comm(), law,
      alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1,
      builtin.lambda0(), builtin.mu0(), true);
  failures += check(mgis.lambda0() == builtin.lambda0() &&
                        mgis.mu0() == builtin.mu0(),
                    (std::string(tag) +
                     ": the two cells must share one reference medium (C0 "
                     "passed from the built-in cell)")
                        .c_str());

  // The same protocol on both: same controls, same noisy start, same loads.
  const m5ref::LoadControls controls{kMaxIter, kEtaTol};
  const m5ref::SweepResult sweep_builtin = m5ref::sweep_stiffness(builtin, controls);
  const m5ref::SweepResult sweep_mgis = m5ref::sweep_stiffness(mgis, controls);

  for (std::size_t l = 0; l < sweep_builtin.loads.size(); ++l) {
    const m5ref::LoadEvidence& eb = sweep_builtin.loads[l];
    const m5ref::LoadEvidence& em = sweep_mgis.loads[l];
    std::printf("   load %-2s builtin: it=%-5d eta=%.3e | mgis: it=%-5d "
                "eta=%.3e\n",
                kComponentNames[eb.component], eb.iterations, eb.eta,
                em.iterations, em.eta);
    failures += check(eb.converged && em.converged,
                      (std::string(tag) + ": the " +
                       kComponentNames[eb.component] +
                       " load must converge in BOTH solvers")
                          .c_str());
    failures += check(eb.iterations >= 1 && em.iterations >= 1,
                      (std::string(tag) +
                       ": the noisy start must force at least one iteration "
                       "in both solvers")
                          .c_str());
  }

  // The componentwise comparison, against the BUILT-IN matrix (the reference
  // is derived from the same driver: same operator, same noise, same loads).
  double max_abs = 0.0;
  for (const m5ref::LoadEvidence& ev : sweep_builtin.loads) {
    for (int ij = 0; ij < mech::kStrainComponents; ++ij) {
      max_abs = std::max(max_abs,
                         std::abs(sweep_builtin.stiffness.at(ij, ev.component)));
    }
  }
  double worst_rel = 0.0;
  double worst_zero = 0.0;
  for (const m5ref::LoadEvidence& ev : sweep_builtin.loads) {
    const int kl = ev.component;
    for (int ij = 0; ij < mech::kStrainComponents; ++ij) {
      char name[64];
      std::snprintf(name, sizeof(name), "el_%s.C%d%d", tag, ij + 1, kl + 1);
      const double reference = sweep_builtin.stiffness.at(ij, kl);
      const double computed = sweep_mgis.stiffness.at(ij, kl);
      if (std::abs(reference) > kStructuralFraction * max_abs) {
        failures += gold::check(name, computed, reference, kElasticRelTol);
        worst_rel = std::max(
            worst_rel, std::abs(computed - reference) / std::abs(reference));
      } else {
        failures +=
            gold::check_abs(name, computed, reference, kElasticZeroFloor);
        worst_zero = std::max(worst_zero, std::abs(computed - reference));
      }
    }
  }
  std::printf("   SUMMARY %s: worst structural rel=%.3e, worst structural "
              "zero=%.3e\n",
              tag, worst_rel, worst_zero);
  gold::record((std::string("el_") + tag + ".worst_rel").c_str(), worst_rel);
  gold::record((std::string("el_") + tag + ".worst_zero").c_str(), worst_zero);
  *overall_worst_rel = std::max(*overall_worst_rel, worst_rel);
  *overall_worst_zero = std::max(*overall_worst_zero, worst_zero);
  return failures;
}

/**
 * \brief Mode `elastic`: the 2D disk and the 3D sphere, each solved by the
 *        built-in and the MgisLaw cell.
 *
 * THE PINS (measured on the scratch runs of this gate; the pre-registered
 * margins above are keys, the numbers here are the record -- the M4 section
 * 8 discipline):
 *  - structural relative tolerance 1e-8 against the measured worst 4.694e-14
 *    (disk2d; sphere3d 1.370e-14 -- see the SUMMARY lines this mode prints);
 *    the two solvers share the driver, so only the constitutive path's
 *    roundoff remains;
 *  - structural-zero absolute floor 1e-9 against the measured worst residue
 *    1.943e-19 (disk2d; sphere3d exactly 0.0).
 * Both margins sit orders below the smallest physical coupling entry
 * (~7.5e-4 relative, the disk's C41), so neither can hide a real
 * disagreement.
 *
 * \param elasticity_lib The Elasticity behaviour library path (argv).
 * \return 0 on success, non-zero if any check failed.
 */
int run_elastic(const std::string& elasticity_lib) {
  int failures = 0;
  double overall_worst_rel = 0.0;
  double overall_worst_zero = 0.0;

  const double lam1 = m5ref::kWillotPhases[0].lambda;
  const double mu1 = m5ref::kWillotPhases[0].mu;
  const double lam2 = m5ref::kWillotPhases[1].lambda;
  const double mu2 = m5ref::kWillotPhases[1].mu;

  // Fixture 1: the 2D disk at 64^2 (the m5.monitor_equilibrium shape).
  {
    const alouette::SpectralGrid grid(kNx2, kNy2, kLx2, kLy2);
    const double radius = static_cast<double>(kNx2) * std::sqrt(kDiskAreaFraction / kPi);
    const double centre = 0.5 * static_cast<double>(kNx2);
    alouette::Field<double> lambda("lambda_disk", kNx2, kNy2);
    alouette::Field<double> mu("mu_disk", kNx2, kNy2);
    const m5ref::VoxelFractions frac = m5ref::fill_disk(
        lambda, mu, lam1, mu1, lam2, mu2, centre, centre, radius);
    std::printf("\n-- disk fixture: radius %.6g at (%.1f, %.1f), measured "
                "f2=%.17g\n",
                radius, centre, centre, frac.f2);
    failures += run_elastic_fixture(grid, "disk2d", lambda, mu, elasticity_lib,
                                    &overall_worst_rel, &overall_worst_zero);
  }

  // Fixture 2: the 3D sphere at 32^3 (the eshelby-gate dilute sizing).
  {
    const alouette::SpectralGrid grid(kN3, kN3, kN3, kL3, kL3, kL3);
    const double radius =
        static_cast<double>(kN3) * std::cbrt(3.0 * kSpherePhi / (4.0 * kPi));
    const double centre = 0.5 * static_cast<double>(kN3);
    alouette::Field<double> lambda("lambda_sphere", kN3, kN3, kN3);
    alouette::Field<double> mu("mu_sphere", kN3, kN3, kN3);
    const m5ref::VoxelFractions frac = m5ref::fill_sphere(
        lambda, mu, lam1, mu1, lam2, mu2, centre, centre, centre, radius);
    std::printf("\n-- sphere fixture: radius %.6g at (%.1f, %.1f, %.1f), "
                "measured f2=%.17g\n",
                radius, centre, centre, centre, frac.f2);
    failures += run_elastic_fixture(grid, "sphere3d", lambda, mu,
                                    elasticity_lib, &overall_worst_rel,
                                    &overall_worst_zero);
  }

  std::printf("\n== m5.mgis_elastic: overall worst structural rel=%.3e "
              "(tol %.1e), overall worst structural zero=%.3e (floor %.1e)\n",
              overall_worst_rel, kElasticRelTol, overall_worst_zero,
              kElasticZeroFloor);
  gold::record("el.overall_worst_rel", overall_worst_rel);
  gold::record("el.overall_worst_zero", overall_worst_zero);

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m5.mgis_elastic: %d check(s) failed\n",
                 failures);
    return 1;
  }
  std::printf("PASS: m5.mgis_elastic (the built-in and the MgisLaw cell agree "
              "componentwise on the disk and the sphere)\n");
  return 0;
}

// ---------------------------------------------------------------------------
// The conductivity mode
// ---------------------------------------------------------------------------

/**
 * \brief The MaterialLaw evaluated directly, in the same expression order as
 *        the generated code: `k = 0.4 + 0.072 (T - 300)`.
 * \param T The temperature.
 * \return The conductivity the property must produce.
 */
double direct_k(double T) { return kLawBase + kLawSlope * (T - kGradedTBase); }

/**
 * \brief Voxel-weighted harmonic mean `N / Sum(1 / k_voxel)`, recomputed
 *        independently from the fixture array (the m4.laminate_2d rule: the
 *        exact discrete answer for the series load with harmonic faces).
 * \param f The 2D voxel field.
 * \return `N / Sum(1 / k_voxel)`.
 */
double harmonic_mean_2d(const alouette::Field<double>& f) {
  double inv_sum = 0.0;
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      inv_sum += 1.0 / f.host(i, j);
    }
  }
  const double n = static_cast<double>(f.extent(0)) *
                   static_cast<double>(f.extent(1));
  return n / inv_sum;
}

/**
 * \brief Voxel-weighted arithmetic mean `Sum(k_voxel) / N`, recomputed from
 *        the array (the exact answer for the parallel load).
 * \param f The 2D voxel field.
 * \return `Sum(k_voxel) / N`.
 */
double arithmetic_mean_2d(const alouette::Field<double>& f) {
  double sum = 0.0;
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      sum += f.host(i, j);
    }
  }
  const double n = static_cast<double>(f.extent(0)) *
                   static_cast<double>(f.extent(1));
  return sum / n;
}

/**
 * \brief Add the m4 deterministic noise to every axis' iterate (the
 *        m4.laminate_2d perturber, transcribed): periodic and exactly
 *        zero-mean, so the solve must FIND the answer.
 * \param cell The solver; its non-const gradient(axis) views are perturbed.
 */
void perturb_thermal_iterate(alouette::homogenization::thermal::ThermalCell& cell) {
  for (int a = 0; a < cell.d(); ++a) {
    alouette::Field<double>& eps = cell.gradient(a);
    const int ny = eps.extent(1);
    const int nx = eps.extent(0);
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        eps.host(i, j) +=
            m5ref::kNoiseAmplitude *
            std::sin(m5ref::kTwoPi * static_cast<double>(i) /
                     static_cast<double>(nx)) *
            std::cos(m5ref::kTwoPi * static_cast<double>(j) /
                     static_cast<double>(ny));
      }
    }
  }
}

/**
 * \brief One noisy-iterate series or parallel solve on the cell, gated.
 *
 * \param cell    The solver (constructed; the load column is written in
 *                place).
 * \param E       The applied unit load.
 * \param label   The case label for printing and failure messages.
 * \param out     OUT: the effective entry the load measures (0,0 for the
 *                series case, 1,1 for the parallel one).
 * \return Number of failed checks (0 on a converged solve that iterated).
 */
int solve_anchor(thermal::ThermalCell& cell, const std::array<double, 3>& E,
                 const std::string& label, double* out) {
  cell.set_applied_gradient(E);
  perturb_thermal_iterate(cell);
  const bool converged = cell.solve(kMaxIter, kEtaTol);
  std::printf("   %-34s iterations=%-5d eta=%.3e converged=%s\n",
              label.c_str(), cell.iterations(), cell.residual(),
              converged ? "yes" : "no");
  int failures = 0;
  failures += check(converged,
                    label + ": the solve must converge from the noisy iterate");
  failures += check(cell.iterations() >= 1,
                    label + ": the noisy start must force at least one "
                            "iteration");
  *out = (E[1] != 0.0) ? cell.effective(1, 1) : cell.effective(0, 0);
  return failures;
}

/**
 * \brief Mode `conductivity`: the property table + the M4 anchors, the
 *        graded-temperature field, and the STRICT-policy refusals.
 * \param conductivity_lib The ThermalConductivity library path (argv).
 * \return 0 on success, non-zero if any check failed.
 */
int run_conductivity(const std::string& conductivity_lib) {
  int failures = 0;
  const alouette::SpectralGrid grid(kNx2, kNy2, kLx2, kLy2);
  const std::string property = "Alouette_ThermalConductivity";

  // ---- story 1: the per-phase table through the property ----------------
  std::printf("\n=== (1) the per-phase table: k(T) at 300/350 K ===\n");
  alouette::Field<double> table_temperature("Temperature", kNx2, kNy2);
  for (int j = 0; j < kNy2; ++j) {
    for (int i = 0; i < kNx2; ++i) {
      table_temperature.host(i, j) = (i < kTwoLayerSplit) ? kTableT1 : kTableT2;
    }
  }
  std::map<std::string, alouette::Field<double>> table_args;
  table_args.emplace("Temperature", table_temperature);
  alouette::Field<double> lambda_table = alouette::materials::evaluate_property(
      conductivity_lib, property, table_args);

  double worst_table = 0.0;
  for (int j = 0; j < kNy2; ++j) {
    for (int i = 0; i < kNx2; ++i) {
      const double expected = direct_k(table_temperature.host(i, j));
      const double value = lambda_table.host(i, j);
      worst_table = std::max(
          worst_table, std::abs(value - expected) / std::abs(expected));
    }
  }
  std::printf("   table: k(0,0)=%.17g k(63,0)=%.17g, worst |dv|/k=%.3e over "
              "all %d voxels\n",
              lambda_table.host(0, 0), lambda_table.host(kNx2 - 1, 0),
              worst_table, kNx2 * kNy2);
  failures +=
      gold::check_le("conductivity.table_offby", worst_table, kPropertyTol);
  failures += gold::check_abs("conductivity.table_k300",
                              lambda_table.host(0, 0), direct_k(kTableT1),
                              kPropertyTol);
  failures += gold::check_abs("conductivity.table_k350",
                              lambda_table.host(kNx2 - 1, 0), direct_k(kTableT2),
                              kPropertyTol);

  // The evaluated field IS the m4 laminate (0.4 / 4.0, 50/50 at i = 32):
  // the noisy solves must land on the m4.laminate_2d anchors, recomputed
  // from the voxel array (the same-bookkeeping rule).
  const double ref_series = harmonic_mean_2d(lambda_table);
  const double ref_parallel = arithmetic_mean_2d(lambda_table);
  std::printf("   m4 anchors from the evaluated array: harmonic=%.17g "
              "arithmetic=%.17g\n",
              ref_series, ref_parallel);
  thermal::ThermalCell cell(grid, alouette::Runtime::mpi_comm(), lambda_table);
  double series = 0.0;
  double parallel = 0.0;
  failures += solve_anchor(cell, {1.0, 0.0, 0.0},
                           "table series (E = e_x)", &series);
  failures += gold::check("conductivity.table_series", series, ref_series,
                          kM4RelTol);
  failures += solve_anchor(cell, {0.0, 1.0, 0.0},
                           "table parallel (E = e_y)", &parallel);
  failures += gold::check("conductivity.table_parallel", parallel, ref_parallel,
                          kM4RelTol);

  // ---- story 2: the graded-temperature field -----------------------------
  std::printf("\n=== (2) the graded T field (linear in x, strictly inside "
              "[250, 350]) ===\n");
  alouette::Field<double> graded_temperature("Temperature", kNx2, kNy2);
  for (int j = 0; j < kNy2; ++j) {
    for (int i = 0; i < kNx2; ++i) {
      graded_temperature.host(i, j) =
          kGradedTBase +
          kGradedTSpan *
              ((static_cast<double>(i) + 0.5) / static_cast<double>(kNx2));
    }
  }
  std::printf("   T profile: T(0,0)=%.17g T(63,0)=%.17g (declared bounds "
              "[250, 350])\n",
              graded_temperature.host(0, 0), graded_temperature.host(kNx2 - 1, 0));
  std::map<std::string, alouette::Field<double>> graded_args;
  graded_args.emplace("Temperature", graded_temperature);
  alouette::Field<double> lambda_graded = alouette::materials::evaluate_property(
      conductivity_lib, property, graded_args);

  double worst_graded = 0.0;
  for (int j = 0; j < kNy2; ++j) {
    for (int i = 0; i < kNx2; ++i) {
      const double expected = direct_k(graded_temperature.host(i, j));
      const double value = lambda_graded.host(i, j);
      worst_graded = std::max(
          worst_graded, std::abs(value - expected) / std::abs(expected));
    }
  }
  std::printf("   graded: k(0,0)=%.17g k(63,0)=%.17g, worst |dv|/k=%.3e\n",
              lambda_graded.host(0, 0), lambda_graded.host(kNx2 - 1, 0),
              worst_graded);
  failures +=
      gold::check_le("conductivity.graded_offby", worst_graded, kPropertyTol);

  // ---- story 3: the refusals ---------------------------------------------
  std::printf("\n=== (3) the MgisProperty refusals ===\n");
  alouette::Field<double> hot("Temperature", kNx2, kNy2);
  for (int j = 0; j < kNy2; ++j) {
    for (int i = 0; i < kNx2; ++i) {
      hot.host(i, j) = kOutOfBoundsT;
    }
  }
  std::map<std::string, alouette::Field<double>> hot_args;
  hot_args.emplace("Temperature", hot);
  failures += expect_refusal(
      "out-of-bounds T = 400 (STRICT, status -1)",
      "with status -1 (bounds status -1, argument #1)", [&]() {
        static_cast<void>(alouette::materials::evaluate_property(
            conductivity_lib, property, hot_args));
      },
      "T is over its upper bound");

  alouette::Field<double> bogus("Bogus", kNx2, kNy2);
  std::map<std::string, alouette::Field<double>> unknown;
  unknown.emplace("Bogus", bogus);
  failures += expect_refusal(
      "undeclared input key", "declares no input named 'Bogus'", [&]() {
        static_cast<void>(alouette::materials::evaluate_property(
            conductivity_lib, property, unknown));
      });

  const std::map<std::string, alouette::Field<double>> empty;
  failures += expect_refusal(
      "empty argument map", "no argument fields were given", [&]() {
        static_cast<void>(alouette::materials::evaluate_property(
            conductivity_lib, property, empty));
      });

  failures += expect_refusal(
      "unknown property name", "can't load material property 'NoSuchProperty'",
      [&]() {
        static_cast<void>(alouette::materials::evaluate_property(
            conductivity_lib, "NoSuchProperty", table_args));
      });

  // Derived from a path that exists (appending a suffix cannot name an
  // existing file -- the adapter gate's rule for its missing-library case).
  const std::string missing_lib = conductivity_lib + ".no_such_library";
  failures += expect_refusal("missing library", "could not be loaded", [&]() {
    static_cast<void>(alouette::materials::evaluate_property(
        missing_lib, property, table_args));
  });

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m5.mgis_conductivity: %d check(s) failed\n",
                 failures);
    return 1;
  }
  std::printf("PASS: m5.mgis_conductivity (the property table on the m4 "
              "anchors, the graded field, the STRICT refusals)\n");
  return 0;
}

}  // namespace

/**
 * \brief Test entry point: dispatch on `argv[1]`.
 * \param argc Forwarded to alouette::Runtime::init; must be >= 6 (mode plus
 *             the four library paths).
 * \param argv The behaviour-library paths after the mode, in order:
 *             Elasticity, Norton, J2, ThermalConductivity (the
 *             tests/CMakeLists.txt contract); each mode consumes what it
 *             needs.
 * \return 0 on success, 1 on a failed check, 2 on a usage error.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  if (argc < 6) {
    std::fprintf(stderr,
                 "usage: %s <elastic|conductivity> <Elasticity> <Norton> "
                 "<J2> <ThermalConductivity>\n",
                 argv[0]);
    alouette::Runtime::finalize();
    return 2;
  }
  const std::string mode = argv[1];
  const std::string elasticity_lib = argv[2];
  const std::string conductivity_lib = argv[5];
  int rc = 2;
  if (mode == "elastic") {
    rc = run_elastic(elasticity_lib);
  } else if (mode == "conductivity") {
    rc = run_conductivity(conductivity_lib);
  } else {
    std::fprintf(stderr, "usage: %s <elastic|conductivity> <Elasticity> "
                         "<Norton> <J2> <ThermalConductivity>\n",
                 argv[0]);
  }
  alouette::Runtime::finalize();
  return rc;
}
