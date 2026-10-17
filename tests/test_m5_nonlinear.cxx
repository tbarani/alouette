// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m5_nonlinear.cxx
 * \brief The M5 nonlinear gates: `m5.nonlinear_laminate` (the Norton creep
 *        relaxation through the plain fixed point, against an in-test ODE),
 *        `m5.newton_quadratic` (D13's Newton driver: the quadratic slope, the
 *        linear one-step exactness, the measurable refusals) and
 *        `m5.j2_uniaxial` (the MGIS J2 brick against the closed-form uniaxial
 *        curve).
 * \author Tommaso Barani
 *
 * ONE binary, THREE modes, selected by `argv[1]` -- the three ctest entries
 * wired in `tests/CMakeLists.txt`. Every mode receives the built behaviour
 * library paths as absolute argv (D11's runtime-discovery pin), in the fixed
 * order `<mode> <Elasticity> <Norton> <J2> <ThermalConductivity>`; each mode
 * consumes what it needs (the Newton mode consumes NONE of them: its laws are
 * test-local on purpose, see below). The gate-table rows this file implements
 * are `m5.nonlinear_laminate`, `m5.newton_quadratic` and `m5.j2_uniaxial`
 * (docs/DESIGN_M5_ELASTICITY.md section 6).
 *
 * MODE `laminate`. The design's fixture is a two-layer Norton laminate under
 * the series (x1) unit load, with the transient compared against an in-test
 * ODE integration of the 1D system and the steady series rate analytic
 * (`f_1 A_1 sigma^n + f_2 A_2 sigma^n` at the measured late-time stress;
 * section 6, "stated, not analytic" applies to the transient). THREE MEASURED
 * PREMISES OF THAT FIXTURE ARE NOT EXPRESSIBLE THROUGH THE SHIPPED ADAPTER,
 * and each is recorded here rather than papered over (the runtime probes are
 * in the report; nothing below re-derives them):
 *
 * - **The Norton brick declares NO material properties** (`behaviour().mps`
 *   is empty): every parameter of the brick's form (`epsilon`, `YoungModulus`,
 *   `PoissonRatio`, `RelativeValueForTheEquivalentStressLowerBoundDefinition`,
 *   `K`, `E` (the exponent), `A`, `theta`, ...) became a PARAMETER of the
 *   generated brick, i.e. a value of the process-global TFEL
 *   `ParametersInitializer` -- not a per-point material property. Per-voxel
 *   Norton overrides therefore throw in `MgisLaw` ("declares no material
 *   property ..."), and per-phase `A` contrast is structurally impossible
 *   without per-phase managers (the recorded v2 extension, section 7/D1).
 * - **Parameters are PROCESS-GLOBAL**: `mgis::behaviour::setParameter` writes
 *   through `LibrariesManager` to the library's `<Behaviour>_setParameter`
 *   (verified in MGIS's `Behaviour.cxx`/`LibrariesManager.cxx`). Two `A`
 *   values for two phases cannot coexist in one process.
 * - **`set_applied_strain` is unit-load-only** (`core::cell::unit_load_index`):
 *   a strain RAMP is not expressible, so the held-strain relaxation is the only
 *   realizable history. The design row's "steady rate" is read accordingly: at
 *   the measured late-time equivalent stress, the rate must equal the analytic
 *   flow (the rate-balance gold line below).
 *
 * With the two phases forced to share `A`, the series rate degenerates to
 * `A sigma^n` -- the coefficients `f_1, f_2` still come from the RASTERISED
 * two-layer geometry (the MEASURED fractions discipline, `m5_fixtures.h`;
 * 32+32 voxels of a 64-wide grid) and enter the reference in the design's
 * f-weighted form, so lifting the F2 blocker only changes the two `A` values.
 *
 * `A` is overridden globally (the public `setParameter` API) to put the
 * relaxation time `tau_0 = 1/(3 mu A d_0^{n-1})` at exactly 0.25: the compiled
 * default `A` makes the creep instantaneous at this unit load (measured rate
 * ~4e24). The reference is DERIVED FROM THE BRICK'S OWN BOOKKEEPING (the
 * house rule): its flow is `vp = A (seq/K)^n` with the associated normal
 * `3 dev(s)/(2 seq)`, so for the held-strain triaxial state
 * `sigma = kappa I + diag(2/3, -1/3, -1/3) d`, `seq = d`, incompressible creep
 * gives `d' = -3 mu A (d/K)^n`, whose separable solution is the closed form
 * below. The in-test RK4 integrates the SAME ODE independently (STATED
 * numerical, not analytic) and gates the reference against the closed form.
 *
 * THE THETA = 0.5 START-UP, and the elastic pre-load. The generated brick
 * integrates with `sig = lambda tr(eel + theta deel) I + 2 mu (eel + theta
 * deel)`, and its measured default is `theta = 0.5` (a midpoint rule). On the
 * FIRST pseudo-step the committed state is zero stress, so the midpoint stress
 * is HALF the elastic predictor: the first increment comes out at `2^{-n}` of
 * the continuum one (measured `A mu^n dt` to 0.1 %, i.e. 4.333e-4 against the
 * 0.12742 a full-stress first step would give) and the whole trajectory
 * inherits a ~4.5e-2 relative offset that only decays slowly. The mode
 * therefore PRE-LOADS ELASTATICALLY: one solve with `dt = 1e-12`, committed
 * before the creep loop, puts the law's `s0` exactly on the ODE's initial
 * state (`p = 8.7e-15`, `sigma_11` matching `kappa + 2 mu` to roundoff) and
 * removes a start-up artifact that is a property of the SCHEME, not of the
 * physics being gated. Measured effect: worst trajectory deviation drops from
 * 4.499e-2 to 1.393e-3.
 *
 * MFEM-MGIS / literature cross-validation of this mode was NOT run and is
 * recorded `untested` (design section 9): the reference is the in-test ODE
 * pair above, nothing else.
 *
 * MODE `newton`. The D13 driver's v1 scope, quoted: "The v1 Newton is the
 * HOMOGENEOUS driver: the law's tangent must be constant over the slab ...
 * `m5.newton_quadratic` therefore runs a TEST-LOCAL nonlinear law with the
 * analytic tangent frozen at the reference state (a spatially-constant K with
 * a genuinely nonlinear stress) ... measured 2.36 and 1.94 from amplitude-0.3
 * noise (against the >= 1.9 criterion), with the linear one-step exactness at
 * 1.5e-16 beside it" (design D13 v1 implementability record). The three legs:
 * (i) the multi-step residual slopes of a cubic-in-trace law with the
 * reference-state tangent, gated at the PRE-REGISTERED >= 1.9 over the last
 * iterations above the roundoff floor; (ii) the linear one-step exactness with
 * the built-in `IsotropicLaw` on an off-midpoint reference (`K - C0 != 0`, so
 * the D13 sign bites); (iii) the three refusals -- no tangent (a law with only
 * `stress()` overridden, i.e. the DEFAULT `LocalLaw` tangent policy), a
 * two-region heterogeneous `IsotropicLaw`, and a strain-dependent tangent --
 * each caught and printed, never silently accepted. The converged `C*` of
 * both laws is printed gold-style.
 *
 * MODE `j2`. The MGIS `J2` brick at its compiled defaults (`E = 20000`,
 * `nu = 0.3`, `s0 = 200`, `H = 20000/9`), driven along a monotone uniaxial
 * strain path with the exact closed-form lateral strain
 * (`eyy = -nu sigma/E - p/2`, `p = eps - sigma/E`), every accepted step
 * GOLD-compared against the closed-form elasto-plastic curve
 * (`sigma = (s0 + H eps)/(1 + H/E)` past yield), plus the properties: `p == 0`
 * before yield, monotone stress and `p`, and lateral stresses zero to a
 * roundoff-relative pin (1e-12 of the stress scale; measured 5.05e-14 worst). The
 * strain is driven as the FULL tensor (`eps_xx = eps`, `eps_yy = eps_zz =
 * eyy`), exactly the `mgis.adapter_contract` item (f) protocol, so the two
 * gates compare the same functional.
 *
 * DETERMINISM: the fixtures are deterministic (no randomness, no clock), the
 * tolerances below were pinned from measurement with the margins quoted beside
 * them, and the modes run at np = 1 (the SPMD/rank-invariance discipline is
 * `m5.rank_invariance_*` and `mgis.adapter_contract`'s territory). A failing
 * gate is a finding to report, never to loosen.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/mechanics/IsotropicLaw.h"
#include "alouette/homogenization/mechanics/LocalLaw.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"
#include "alouette/materials/MgisLaw.h"

#include "MGIS/Behaviour/Behaviour.hxx"
#include "MGIS/Behaviour/Variable.hxx"

#include "gold.h"
#include "m5_fixtures.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using alouette::Field;
using alouette::Runtime;
using alouette::SpectralGrid;
using alouette::homogenization::mechanics::GreenOperatorKind;
using alouette::homogenization::mechanics::IsotropicLaw;
using alouette::homogenization::mechanics::kSymComponents;
using alouette::homogenization::mechanics::LocalLaw;
using alouette::homogenization::mechanics::MechanicsCell;
namespace mats = alouette::materials;

// ---------------------------------------------------------------------------
// The measured compiled defaults (the behaviours built by the M5 D11 target;
// the values were probed at runtime, never read off the .mfront sources)
// ---------------------------------------------------------------------------

/// The Norton brick's compiled `YoungModulus` default.
constexpr double kNortonYoung = 150.0e9;
/// The Norton brick's compiled `PoissonRatio` default.
constexpr double kNortonNu = 0.3;
/// The Norton brick's compiled exponent (`E` in its parameter list) -- n.
constexpr double kNortonN = 8.2;
/// The Norton brick's compiled stress normalisation `K`.
constexpr double kNortonK = 1.0;

/// The chosen relaxation time of the laminate fixture:
/// `tau_0 = 1/(3 mu A d_0^{n-1})`, with `d_0 = 2 mu` the elastic equivalent
/// stress of the unit load. `A` is derived from it so the fixture is described
/// by a physical time rather than a magic flow constant.
constexpr double kTau0 = 0.25;

/// The pseudo-time step of the laminate creep loop.
constexpr double kLaminateDt = 0.05;
/// The number of creep steps (t_end = 20, ~5.5 relaxation durations).
constexpr int kLaminateSteps = 400;
/// The elastic pre-load step (dt -> 0: elastic-only to 1e-12 of the flow).
constexpr double kPreloadDt = 1e-12;

/// The RK4 sub-steps per pseudo-step in the closed-form cross-check. RK4
/// exists to verify the reference FORMULA independently, so it must be
/// integrated accurately: at the loop's own `dt = 0.05` the first step is
/// stiff (`d` drops 12 % in one `dt`) and RK4's truncation error reaches
/// 1.56e-3 relative -- measured, and the reason the sub-stepping exists.
/// 500 sub-steps bring the cross-check to the evaluation roundoff (measured
/// 1.47e-14, pinned at 1e-12 with the gold line quoting it).
constexpr int kRk4Substeps = 500;

/// The house solve pins (the `m5.laminate_exact` values).
constexpr double kEtaTol = 1e-10;
/// The house iteration budget (the `m5.laminate_exact` value).
constexpr int kMaxIter = 2000;

/// The J2 brick's compiled defaults (measured by `mgis.adapter_contract`).
constexpr double kJ2E = 20000.0;
/// The J2 compiled Poisson ratio.
constexpr double kJ2Nu = 0.3;
/// The J2 compiled initial yield stress.
constexpr double kJ2S0 = 200.0;
/// The J2 compiled linear hardening modulus (`20000/9`, the round value).
constexpr double kJ2H = 20000.0 / 9.0;
/// The J2 lateral-stress roundoff pin, RELATIVE to the stress scale
/// `max(|sigma_xx|, s0)`. The uniaxial-stress path's transverse stresses
/// vanish only to roundoff, and the return mapping's Newton solve accumulates
/// it with the committed steps: measured `|sigma_yy|` rises from 6.9e-15 at
/// the elastic steps to 1.21e-11 (plastic) at `eps = 0.030`, i.e. 5.05e-14 of
/// the stress scale. A fixed absolute floor cannot express a quantity whose
/// roundoff scales with the load, so the pin is 1e-12 of that scale -- margin
/// ~20x at the last step, ~3e-4 relative at the first elastic one.
constexpr double kJ2LateralRoundoff = 1e-12;
/// A rate-independent behaviour ignores the pseudo-time step; 1.0 is the
/// adapter gate's own choice and is kept so the two runs are the same run.
constexpr double kJ2Dt = 1.0;
/// The temperature every behaviour is integrated at (the house value).
constexpr double kTemperature = 293.15;

/// The monotone uniaxial strain path (the `mgis.adapter_contract` item (f)
/// schedule): two elastic steps, the yield-onset step `eps = s0/E` exactly,
/// then five plastic steps.
constexpr std::array<double, 8> kJ2Strains = {0.004, 0.008, 0.010, 0.012,
                                              0.016, 0.020, 0.025, 0.030};

/// The `m5.newton_quadratic` pre-registered residual-slope criterion (the
/// design gate table): the Newton residual's slope must be at least this over
/// the last iterations.
constexpr double kSlopeFloor = 1.9;
/// The residual sequence's roundoff floor: slopes involving a residual below
/// this are excluded from the slope gate (the D13 record's own exclusion).
constexpr double kRoundoffFloor = 1e-13;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// The shear modulus of the Norton fixture.
double norton_mu() { return kNortonYoung / (2.0 * (1.0 + kNortonNu)); }

/// The first Lame coefficient of the Norton fixture.
double norton_lambda() {
  return kNortonYoung * kNortonNu /
         ((1.0 + kNortonNu) * (1.0 - 2.0 * kNortonNu));
}

/// The bulk modulus of the Norton fixture.
double norton_kappa() {
  return kNortonYoung / (3.0 * (1.0 - 2.0 * kNortonNu));
}

/// The elastic equivalent stress `d_0` right after the unit load: for
/// `sigma = kappa I + diag(2/3, -1/3, -1/3) d` with `d = 2 mu`, the von Mises
/// stress IS `d` (stated, so the initial condition of the ODE is not a magic
/// number).
double norton_d0() { return 2.0 * norton_mu(); }

/**
 * \brief The design's series-rate functional, kept in its f-weighted form
 *        (section 6): `f_1 A_1 sigma^n + f_2 A_2 sigma^n`.
 *
 * With per-phase managers (v2) the two `A` values differ; today the F2
 * finding forces `A_1 == A_2` and the sum is `A sigma^n` -- the FORM is the
 * point, so the blocker's removal only has to change one argument.
 *
 * \param f1 The measured volume fraction of phase 1.
 * \param a1 The Norton flow constant of phase 1.
 * \param f2 The measured volume fraction of phase 2.
 * \param a2 The Norton flow constant of phase 2.
 * \param sigma The equivalent stress (positive part; a vanishing stress has a
 *        vanishing rate).
 * \return The f-weighted equivalent creep rate.
 */
double series_rate(double f1, double a1, double f2, double a2, double sigma) {
  const double x = std::max(sigma, 0.0) / kNortonK;
  const double flow = std::pow(x, kNortonN);
  return f1 * a1 * flow + f2 * a2 * flow;
}

/**
 * \brief The closed-form solution of the held-strain homogeneous reduction
 *        `d' = -3 mu A (d/K)^n`, `d(0) = d_0 = 2 mu`.
 *
 * Derived, not asserted: the brick's flow is `vp = A (seq/K)^n` along the
 * associated normal `3 dev(s)/(2 seq)`; for this state `seq == d` and the
 * incompressible creep increment satisfies `d' = -3 mu vp`, whose separable
 * solution is below with `tau_0 = 1/(3 mu A d_0^{n-1})`.
 *
 * \param t The pseudo-time.
 * \param f1 Measured phase-1 fraction (see series_rate).
 * \param a1 Phase-1 flow constant.
 * \param f2 Measured phase-2 fraction.
 * \param a2 Phase-2 flow constant.
 * \return The equivalent stress d(t).
 */
double closed_form_d(double t, double f1, double a1, double f2, double a2) {
  // (f1 a1 + f2 a2) * d0^{n-1} = 1/(3 mu tau0) by the construction of A.
  const double bracket =
      1.0 + (kNortonN - 1.0) * 3.0 * norton_mu() *
                (f1 * a1 + f2 * a2) * std::pow(norton_d0(), kNortonN - 1.0) * t;
  return norton_d0() * std::pow(bracket, -1.0 / (kNortonN - 1.0));
}

/**
 * \brief RK4 integration of the SAME ODE (`d' = -3 mu * series_rate(d)`).
 *
 * STATED numerical, not analytic: it exists so the closed form's evaluation
 * is cross-checked by an independent integration scheme. Each pseudo-step of
 * `dt` is integrated with kRk4Substeps RK4 sub-steps, putting the scheme's
 * own truncation error below the evaluation roundoff, so the comparison
 * verifies the FORMULA (a wrong exponent, `tau_0` or `d_0` would show at
 * O(1), far above the pin). Measured worst |rk4 - closed_form|: 1.56e-3 at
 * one RK4 step per `dt`; 1.47e-14 with kRk4Substeps = 500, which is the
 * value the gold line pins (at 1e-12).
 *
 * \param steps The number of steps (one sample per step, plus the start).
 * \param dt The step. Sub-stepped internally by kRk4Substeps.
 * \param f1 Measured phase-1 fraction.
 * \param a1 Phase-1 flow constant.
 * \param f2 Measured phase-2 fraction.
 * \param a2 Phase-2 flow constant.
 * \return steps + 1 samples, index n at t = n dt.
 */
std::vector<double> rk4_d(int steps, double dt, double f1, double a1, double f2,
                          double a2) {
  const auto rhs = [&](double d) {
    return -3.0 * norton_mu() * series_rate(f1, a1, f2, a2, d);
  };
  std::vector<double> out;
  out.reserve(static_cast<std::size_t>(steps) + 1);
  double d = norton_d0();
  out.push_back(d);
  const double h = dt / static_cast<double>(kRk4Substeps);
  for (int n = 0; n < steps; ++n) {
    for (int s = 0; s < kRk4Substeps; ++s) {
      const double k1 = rhs(d);
      const double k2 = rhs(d + 0.5 * h * k1);
      const double k3 = rhs(d + 0.5 * h * k2);
      const double k4 = rhs(d + h * k3);
      d += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    out.push_back(d);
  }
  return out;
}

/**
 * \brief Read one scalar internal state variable at one integration point.
 *
 * The adapter owns the manager; this reads its `s1` span through the public
 * `manager()` accessor (the cosine of the `mgis.adapter_contract` ISV reads).
 *
 * \param law The adapter.
 * \param name The ISV name (must exist in the behaviour).
 * \param point The integration point (voxel, storage order).
 * \return The ISV value.
 */
double scalar_isv(const mats::MgisLaw& law, const std::string& name,
                  std::size_t point) {
  const auto& s1 = law.manager().s1;
  const auto offset = mgis::behaviour::getVariableOffset(
      law.behaviour().isvs, name, law.behaviour().hypothesis);
  return static_cast<double>(
      s1.internal_state_variables[point * s1.internal_state_variables_stride +
                                  offset]);
}

/// The shape of a field, as a 3-array (the `m5_fixtures.h` helper's twin).
template <typename T>
std::array<int, 3> shape_of(const Field<T>& f) {
  return {f.extent(0), f.extent(1), f.extent(2)};
}

/**
 * \brief Require that `body` throws, printing the refusal; a MISSING refusal
 *        is the failure.
 *
 * \param what The label of the refusal being exercised.
 * \param body The callable expected to refuse.
 * \return 0 on a caught refusal, 1 when nothing was thrown.
 */
template <typename F>
int expect_refusal(const char* what, F&& body) {
  try {
    body();
  } catch (const std::exception& e) {
    std::printf("  REFUSED %-38s %s\n", what, e.what());
    return 0;
  }
  std::printf("  MISSING REFUSAL %-30s (the driver accepted it)\n", what);
  return 1;
}

// ---------------------------------------------------------------------------
// The `newton` mode's test-local laws
// ---------------------------------------------------------------------------

/**
 * \brief The cubic-in-trace law of the D13 quadratic-convergence fixture:
 *        `sigma = lambda tr(e) I + 2 mu e + gamma (tr e)^2 I`.
 *
 * Its exact tangent is `C + 2 gamma tr(e)` on the normal 3x3 block. With
 * `local_state == false` the tangent is evaluated at the stored REFERENCE
 * strain (the fixture's uniform solution E), i.e. constant over the slab by
 * construction -- exactly what the v1 driver's scope accepts; with
 * `local_state == true` it is evaluated at each voxel's own strain, which is
 * the refusal fixture (D13 v1 implementability record: a spatially varying K
 * is the v2 Newton-Krylov territory).
 */
class TraceLaw final : public LocalLaw {
 public:
  /**
   * \brief Construct the law.
   * \param lambda The first Lame coefficient.
   * \param mu The shear modulus.
   * \param gamma The trace-nonlinearity coefficient.
   * \param e_ref The reference strain whose trace freezes the tangent.
   * \param local_state true to evaluate the tangent at each voxel's own
   *        strain (the refusal fixture), false for the reference state.
   */
  TraceLaw(double lambda, double mu, double gamma,
           std::array<double, kSymComponents> e_ref, bool local_state)
      : lambda_(lambda),
        mu_(mu),
        gamma_(gamma),
        e_ref_(e_ref),
        local_state_(local_state) {}

  /**
   * \brief Evaluate the stress over the local slab.
   * \param strain The six per-voxel strain components (read-only).
   * \param sigma OUT: the six per-voxel stress components (overwritten).
   */
  void stress(const std::vector<Field<double>>& strain,
              std::vector<Field<double>>& sigma) override {
    const auto s = shape_of(strain[0]);
    for (int k = 0; k < s[2]; ++k) {
      for (int j = 0; j < s[1]; ++j) {
        for (int i = 0; i < s[0]; ++i) {
          const double tr = strain[0].host(i, j, k) + strain[1].host(i, j, k) +
                            strain[2].host(i, j, k);
          for (int a = 0; a < 3; ++a) {
            sigma[static_cast<std::size_t>(a)].host(i, j, k) =
                lambda_ * tr +
                2.0 * mu_ * strain[static_cast<std::size_t>(a)].host(i, j, k) +
                gamma_ * tr * tr;
          }
          for (int a = 3; a < 6; ++a) {
            sigma[static_cast<std::size_t>(a)].host(i, j, k) =
                2.0 * mu_ * strain[static_cast<std::size_t>(a)].host(i, j, k);
          }
        }
      }
    }
  }

  /// The law carries the analytic tangent (the D13 seam's second half).
  /// \return Always true.
  bool supports_tangent() const override { return true; }

  /**
   * \brief The stress AND the consistent tangent (36 row-major fields).
   * \param strain The six per-voxel strain components (read-only).
   * \param sigma OUT: the six per-voxel stress components (overwritten).
   * \param tangent OUT: the 36 per-voxel tangent fields, `K[a*6+b]`.
   */
  void stress_and_tangent(const std::vector<Field<double>>& strain,
                          std::vector<Field<double>>& sigma,
                          std::vector<Field<double>>& tangent) override {
    stress(strain, sigma);
    const auto s = shape_of(strain[0]);
    if (tangent.size() != 36) {
      tangent.clear();
      tangent.reserve(36);
      for (int c = 0; c < 36; ++c) {
        tangent.emplace_back("K_" + std::to_string(c), s[0], s[1], s[2]);
      }
    }
    const double tr_ref = e_ref_[0] + e_ref_[1] + e_ref_[2];
    for (int a = 0; a < 6; ++a) {
      for (int b = 0; b < 6; ++b) {
        Field<double>& t = tangent[static_cast<std::size_t>(a * 6 + b)];
        for (int k = 0; k < s[2]; ++k) {
          for (int j = 0; j < s[1]; ++j) {
            for (int i = 0; i < s[0]; ++i) {
              double tr = tr_ref;
              if (local_state_) {
                tr = strain[0].host(i, j, k) + strain[1].host(i, j, k) +
                     strain[2].host(i, j, k);
              }
              double v = 0.0;
              if (a < 3 && b < 3) {
                v = (a == b) ? lambda_ + 2.0 * mu_ + 2.0 * gamma_ * tr
                             : lambda_ + 2.0 * gamma_ * tr;
              } else if (a >= 3 && a == b) {
                v = 2.0 * mu_;
              }
              t.host(i, j, k) = v;
            }
          }
        }
      }
    }
  }

 private:
  /// The first Lame coefficient.
  double lambda_;
  /// The shear modulus.
  double mu_;
  /// The trace-nonlinearity coefficient.
  double gamma_;
  /// The reference strain whose trace freezes the tangent.
  std::array<double, kSymComponents> e_ref_;
  /// Evaluate the tangent at each voxel's own strain (the refusal fixture).
  bool local_state_;
};

/**
 * \brief A law with `stress()` only: the DEFAULT `LocalLaw` tangent policy
 *        (`supports_tangent()` false, `stress_and_tangent()` the base-class
 *        throw) -- the D13 driver must refuse it loudly.
 */
class NoTangentLaw final : public LocalLaw {
 public:
  /**
   * \brief Evaluate a simple isotropic stress (the tangent is what is being
   *        refused, not the stress).
   * \param strain The six per-voxel strain components (read-only).
   * \param sigma OUT: the six per-voxel stress components (overwritten).
   */
  void stress(const std::vector<Field<double>>& strain,
              std::vector<Field<double>>& sigma) override {
    const auto s = shape_of(strain[0]);
    for (int k = 0; k < s[2]; ++k) {
      for (int j = 0; j < s[1]; ++j) {
        for (int i = 0; i < s[0]; ++i) {
          const double tr = strain[0].host(i, j, k) + strain[1].host(i, j, k) +
                            strain[2].host(i, j, k);
          for (int a = 0; a < 3; ++a) {
            sigma[static_cast<std::size_t>(a)].host(i, j, k) =
                2.0 * tr +
                2.0 * strain[static_cast<std::size_t>(a)].host(i, j, k);
          }
          for (int a = 3; a < 6; ++a) {
            sigma[static_cast<std::size_t>(a)].host(i, j, k) =
                2.0 * strain[static_cast<std::size_t>(a)].host(i, j, k);
          }
        }
      }
    }
  }
};

// ---------------------------------------------------------------------------
// MODE laminate
// ---------------------------------------------------------------------------

/**
 * \brief The Norton creep-relaxation gate (see the file header for the
 *        measured premise deviations F1/F2/F3, the theta = 0.5 discovery, and
 *        the elastic pre-load).
 *
 * \param norton_lib The built Norton behaviour library path.
 * \return The number of failed checks.
 */
int run_laminate(const std::string& norton_lib) {
  const int nx = 64, ny = 64, nz = 1;
  const SpectralGrid grid(nx, ny, nz, static_cast<double>(nx),
                          static_cast<double>(ny), 1.0);
  const double mu = norton_mu();
  const double lambda = norton_lambda();
  const double kappa = norton_kappa();
  const double d0 = norton_d0();
  const double a_flow = 1.0 / (3.0 * mu * kTau0 * std::pow(d0, kNortonN - 1.0));

  // The two-layer geometry: 32+32 voxels along x1, every y. The rasterizer
  // COUNTS what it wrote (the measured-fraction discipline); with F1/F2 the
  // two phases are mechanically identical, so the fields' values are equal on
  // purpose -- the fraction is what the series-rate formula consumes.
  Field<double> lam_layers("lambda_layers", nx, ny, nz);
  Field<double> mu_layers("mu_layers", nx, ny, nz);
  const m5ref::VoxelFractions frac = m5ref::fill_layers_x1(
      lam_layers, mu_layers, lambda, mu, lambda, mu, nx / 2);
  std::printf("[laminate] grid %dx%dx%d, two-layer x1 laminate, measured "
              "f1=%.12f f2=%.12f (counts %lld/%lld)\n",
              nx, ny, nz, frac.f1, frac.f2, frac.count1, frac.count2);
  std::printf("[laminate] mu=%.12e lambda=%.12e kappa=%.12e d0=%.12e "
              "n=%.4g K=%.4g A=%.12e tau0=%.4g dt=%g steps=%d\n",
              mu, lambda, kappa, d0, kNortonN, kNortonK, a_flow, kTau0,
              kLaminateDt, kLaminateSteps);

  int failures = 0;
  {
    // The scoped MGIS lifetime: every MGIS object must be destroyed BEFORE
    // Runtime::finalize() (a live Kokkos-backed manager outliving finalize
    // aborts at exit, measured). This block is the discipline, not a style.
    mats::MgisLaw law(nx, ny, nz, norton_lib, "Norton",
                      mats::MgisHypothesis::Tridimensional, kLaminateDt, {},
                      kTemperature);
    mgis::behaviour::setParameter(law.behaviour(), "A", a_flow);

    MechanicsCell cell(grid, Runtime::mpi_comm(), law,
                       GreenOperatorKind::WillotHEX1, lambda, mu, false);
    const std::array<double, kSymComponents> E = {1.0, 0.0, 0.0,
                                                  0.0, 0.0, 0.0};
    cell.set_applied_strain(E);

    // THE ELASTIC PRE-LOAD (the theta = 0.5 start-up, file header): one
    // solve at dt -> 0 commits the exact elastic state as the law's s0.
    law.set_time_step(kPreloadDt);
    const bool pre_conv = cell.solve(kMaxIter, kEtaTol);
    const double s11_pre = cell.mean_stress(0);
    const double s22_pre = cell.mean_stress(1);
    law.commit();
    const double p_pre =
        scalar_isv(law, "EquivalentViscoplasticStrain", 0);
    std::printf("[laminate] pre-load: conv=%d it=%d eta=%.3e s11=%.12e "
                "(exact %.12e) s22=%.12e (exact %.12e) p=%.3e\n",
                pre_conv ? 1 : 0, cell.iterations(), cell.residual(), s11_pre,
                kappa + (2.0 / 3.0) * d0, s22_pre, kappa - d0 / 3.0, p_pre);
    failures += pre_conv ? 0 : 1;
    failures += gold::check("laminate.preload_s11", s11_pre,
                            kappa + (2.0 / 3.0) * d0, 1e-12);
    failures +=
        gold::check("laminate.preload_s22", s22_pre, kappa - d0 / 3.0, 1e-12);
    failures += gold::check_abs("laminate.preload_p", p_pre, 0.0, 1e-12);
    law.set_time_step(kLaminateDt);

    // The creep loop: solve (PLAIN fixed point), read, COMMIT -- the commit
    // sits between pseudo-steps and never inside a solve (the restart
    // discipline, MgisLaw's contract).
    const std::vector<double> rk4 =
        rk4_d(kLaminateSteps, kLaminateDt, frac.f1, a_flow, frac.f2, a_flow);
    double worst_rel = 0.0;
    double worst_rel_t = 0.0;
    double worst_rk4 = 0.0;
    double s11_prev = s11_pre;
    bool monotone = true;
    double p_prev = p_pre;
    double rate_last = 0.0;
    double s11_end = 0.0;
    for (int step = 1; step <= kLaminateSteps; ++step) {
      const bool conv = cell.solve(kMaxIter, kEtaTol);
      if (!conv) {
        std::printf("  [laminate] step %d did NOT converge (eta=%.3e)\n", step,
                    cell.residual());
        ++failures;
        break;
      }
      const double s11 = cell.mean_stress(0);
      const double s22 = cell.mean_stress(1);
      const double p = scalar_isv(law, "EquivalentViscoplasticStrain", 0);
      const double t = kLaminateDt * static_cast<double>(step);
      const double d_cf =
          closed_form_d(t, frac.f1, a_flow, frac.f2, a_flow);
      const double s11_cf = kappa + (2.0 / 3.0) * d_cf;
      const double rel = std::abs(s11 - s11_cf) / s11_cf;
      const double rel_rk4 =
          std::abs(rk4[static_cast<std::size_t>(step)] - d_cf) / d_cf;
      if (rel > worst_rel) {
        worst_rel = rel;
        worst_rel_t = t;
      }
      worst_rk4 = std::max(worst_rk4, rel_rk4);
      monotone = monotone && (s11 < s11_prev);
      // The late-time rate balance: the measured creep rate of the last
      // pseudo-step against the analytic flow at the late-time stress
      // sigma_ss = d_end (the fixture's own bookkeeping).
      const double d_end = s11 - s22;
      const double flow_end =
          series_rate(frac.f1, a_flow, frac.f2, a_flow, d_end);
      rate_last = std::abs((p - p_prev) / kLaminateDt - flow_end) / flow_end;
      std::printf("  [laminate] t=%7.4g s11=%.10e (cf %.10e) s22=%.10e "
                  "p=%.8e dpdt=%.8e flow_end=%.8e rel=%.2e\n",
                  t, s11, s11_cf, s22, p, (p - p_prev) / kLaminateDt, flow_end,
                  rel);
      s11_prev = s11;
      p_prev = p;
      s11_end = s11;
      law.commit();
    }

    const double d_cf_end =
        closed_form_d(kLaminateDt * kLaminateSteps, frac.f1, a_flow, frac.f2,
                      a_flow);
    std::printf("[laminate] worst trajectory rel=%.3e at t=%g ; "
                "worst |rk4-closed_form|=%.3e ; rate balance (last step)="
                "%.3e\n",
                worst_rel, worst_rel_t, worst_rk4, rate_last);

    failures += gold::check("laminate.s11_t_end", s11_end,
                            kappa + (2.0 / 3.0) * d_cf_end, 1e-4);
    failures += gold::check_le("laminate.traj_worst_rel", worst_rel, 5e-3);
    failures += gold::check_le("laminate.rate_last_balance", rate_last, 5e-3);
    // The sub-stepped RK4 (kRk4Substeps) makes this a FORMULA check; the pin
    // is set from the measured roundoff of the two evaluations.
    failures +=
        gold::check_le("laminate.rk4_vs_closed_form", worst_rk4, 1e-12);
    failures += monotone ? 0 : 1;
    std::printf("  %s laminate.sigma11_strictly_decreasing\n",
                monotone ? "PASS" : "FAIL");
    std::printf("NOTE m5.nonlinear_laminate: MFEM-MGIS / literature "
                "cross-validation NOT run (recorded untested, section 9)\n");
  }
  return failures;
}

// ---------------------------------------------------------------------------
// MODE newton
// ---------------------------------------------------------------------------

/**
 * \brief The D13 Newton-driver gate: the quadratic slope, the linear one-step
 *        exactness, the three refusals (see the file header).
 *
 * \return The number of failed checks.
 */
int run_newton() {
  const int nx = 8, ny = 4, nz = 1;
  const SpectralGrid grid(nx, ny, nz, static_cast<double>(nx),
                          static_cast<double>(ny), static_cast<double>(nz));
  const std::array<double, kSymComponents> E = {1.0, 0.0, 0.0,
                                                0.0, 0.0, 0.0};
  int failures = 0;

  // --- (a) the linear one-step exactness with the built-in IsotropicLaw ----
  // lambda = 2, mu = 1 on the whole slab, reference (1.5, 0.5): K - C0 != 0,
  // so the D13 sign structure bites. C* = C: sigma_xx = lambda + 2 mu, the
  // lateral entries lambda.
  std::printf("[newton] (a) IsotropicLaw lambda=2 mu=1 refs=(1.5,0.5) E=xx "
              "noise=%g\n", m5ref::kNoiseAmplitude);
  {
    Field<double> lam("lam", nx, ny, nz);
    Field<double> mu("mu", nx, ny, nz);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          lam.host(i, j, k) = 2.0;
          mu.host(i, j, k) = 1.0;
        }
      }
    }
    MechanicsCell cell(grid, Runtime::mpi_comm(), lam, mu,
                       GreenOperatorKind::WillotHEX1, 1.5, 0.5, false);
    cell.set_applied_strain(E);
    m5ref::perturb_iterate(cell, m5ref::kNoiseAmplitude);
    double eta[3] = {0.0, 0.0, 0.0};
    for (int n = 0; n < 3; ++n) {
      const bool conv = cell.solve_newton(1, 0.0);
      eta[n] = cell.residual();
      std::printf("  [newton] one step %d: conv=%d eta=%.6e it=%d\n", n,
                  conv ? 1 : 0, eta[n], cell.iterations());
    }
    // The one-step exactness: from the noisy start the Newton step lands on
    // the exact solution, so the first ratio is a roundoff ratio (measured
    // 1.5e-16). The second step's ETA is at the double-precision floor and its
    // ratio is not a contraction factor -- gated in ABSOLUTE terms instead
    // (a ratio of two roundoff numbers is meaningless; measured 2.9e-17).
    failures += gold::check_le("newton.linear_one_step_factor", eta[1] / eta[0],
                               1e-12);
    failures +=
        gold::check_le("newton.linear_eta_second_step", eta[2], 1e-12);

    cell.set_applied_strain(E);
    m5ref::perturb_iterate(cell, m5ref::kNoiseAmplitude);
    const bool conv = cell.solve_newton(10, 1e-12);
    std::printf("  [newton] solve_newton(10,1e-12): conv=%d it=%d eta=%.6e\n",
                conv ? 1 : 0, cell.iterations(), cell.residual());
    failures += conv ? 0 : 1;
    failures += gold::check("newton.linear_Cstar_xx", cell.mean_stress(0), 4.0,
                            1e-12);
    failures += gold::check("newton.linear_Cstar_yy", cell.mean_stress(1), 2.0,
                            1e-12);
    failures +=
        gold::check_abs("newton.linear_Cstar_xy", cell.mean_stress(3), 0.0,
                        1e-12);
    double worst_mean_strain = 0.0;
    for (int a = 0; a < kSymComponents; ++a) {
      worst_mean_strain =
          std::max(worst_mean_strain, std::abs(cell.mean_strain(a) - E[a]));
    }
    failures += gold::check_le("newton.linear_mean_strain_vs_E",
                               worst_mean_strain, 1e-12);
  }

  // --- (b) the quadratic convergence with the reference-state tangent -----
  const double gamma = 0.25;
  std::printf("[newton] (b) TraceLaw lambda=2 mu=1 gamma=%g refs=(2,1) E=xx "
              "noise=%g\n", gamma, m5ref::kNoiseAmplitude);
  {
    TraceLaw law(2.0, 1.0, gamma, E, false);
    MechanicsCell cell(grid, Runtime::mpi_comm(), law,
                       GreenOperatorKind::WillotHEX1, 2.0, 1.0, false);
    cell.set_applied_strain(E);
    m5ref::perturb_iterate(cell, m5ref::kNoiseAmplitude);
    constexpr int kSingleSteps = 7;
    double r[kSingleSteps + 1] = {0.0};
    for (int n = 0; n < kSingleSteps + 1; ++n) {
      cell.solve_newton(1, 0.0);
      r[n] = cell.residual();
    }
    std::printf("  [newton] residuals:");
    for (int n = 0; n < kSingleSteps + 1; ++n) {
      std::printf(" %.6e", r[n]);
    }
    std::printf("\n");
    double min_slope = std::numeric_limits<double>::infinity();
    for (int n = 2; n < kSingleSteps + 1; ++n) {
      const double lr = std::log(r[n - 1] / r[n - 2]);
      double p = 0.0;
      if (lr != 0.0) {
        p = std::log(r[n] / r[n - 1]) / lr;
      }
      const bool above_floor =
          r[n] >= kRoundoffFloor && r[n - 1] >= kRoundoffFloor;
      if (above_floor) {
        min_slope = std::min(min_slope, p);
      }
      std::printf("  [newton] slope n=%d r=%.3e p=%.4f%s\n", n, r[n], p,
                  above_floor ? "" : "  (roundoff floor, not gated)");
    }
    std::printf("  [newton] slope gate: min over the above-floor slopes = "
                "%.4f (pre-registered >= %.2f)\n", min_slope, kSlopeFloor);
    failures += gold::check_le("newton.quadratic_slope_margin",
                               kSlopeFloor - min_slope, 0.0);

    cell.set_applied_strain(E);
    m5ref::perturb_iterate(cell, m5ref::kNoiseAmplitude);
    const bool conv = cell.solve_newton(10, 1e-12);
    const double sx = 2.0 + 2.0 * 1.0 + gamma;  // sigma_xx at eps = E
    const double sy = 2.0 + gamma;              // sigma_yy = sigma_zz
    std::printf("  [newton] solve_newton(10,1e-12): conv=%d it=%d eta=%.6e\n",
                conv ? 1 : 0, cell.iterations(), cell.residual());
    failures += conv ? 0 : 1;
    failures += gold::check("newton.quadratic_sigma_xx", cell.mean_stress(0),
                            sx, 1e-12);
    failures += gold::check("newton.quadratic_sigma_yy", cell.mean_stress(1),
                            sy, 1e-12);
  }

  // --- (c) the refusals ---------------------------------------------------
  std::printf("[newton] (c) refusals\n");
  {
    NoTangentLaw no_tan;
    MechanicsCell c1(grid, Runtime::mpi_comm(), no_tan,
                     GreenOperatorKind::WillotHEX1, 2.0, 1.0, false);
    c1.set_applied_strain(E);
    m5ref::perturb_iterate(c1, m5ref::kNoiseAmplitude);
    failures += expect_refusal("no-tangent law (default LocalLaw)",
                               [&] { c1.solve_newton(1, 0.0); });
  }
  {
    Field<double> lam2("lam2", nx, ny, nz);
    Field<double> mu2("mu2", nx, ny, nz);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const bool second = (i >= nx / 2);
          lam2.host(i, j, k) = second ? 4.0 : 2.0;
          mu2.host(i, j, k) = second ? 2.0 : 1.0;
        }
      }
    }
    MechanicsCell c2(grid, Runtime::mpi_comm(), lam2, mu2,
                     GreenOperatorKind::WillotHEX1,
                     alouette::homogenization::mechanics::kAutoMidpoint,
                     alouette::homogenization::mechanics::kAutoMidpoint, false);
    c2.set_applied_strain(E);
    m5ref::perturb_iterate(c2, m5ref::kNoiseAmplitude);
    failures += expect_refusal("two-region heterogeneous IsotropicLaw",
                               [&] { c2.solve_newton(1, 0.0); });
  }
  {
    TraceLaw local_law(2.0, 1.0, gamma, E, true);
    MechanicsCell c3(grid, Runtime::mpi_comm(), local_law,
                     GreenOperatorKind::WillotHEX1, 2.0, 1.0, false);
    c3.set_applied_strain(E);
    m5ref::perturb_iterate(c3, m5ref::kNoiseAmplitude);
    failures += expect_refusal("strain-dependent tangent",
                               [&] { c3.solve_newton(1, 0.0); });
  }
  return failures;
}

// ---------------------------------------------------------------------------
// MODE j2
// ---------------------------------------------------------------------------

/**
 * \brief The J2 uniaxial gate: the monotone strain path, every accepted step
 *        against the closed-form elasto-plastic curve (see the file header).
 *
 * \param j2_lib The built J2 behaviour library path.
 * \return The number of failed checks.
 */
int run_j2(const std::string& j2_lib) {
  const int nx = 2, ny = 2, nz = 2;  // uniform: any point count, one value
  mats::MgisLaw law(nx, ny, nz, j2_lib, "J2",
                    mats::MgisHypothesis::Tridimensional, kJ2Dt, {},
                    kTemperature);
  std::printf("[j2] defaults E=%g nu=%g s0=%g H=%.12g ; %zu integration "
              "points\n", kJ2E, kJ2Nu, kJ2S0, kJ2H,
              static_cast<std::size_t>(nx * ny * nz));

  const auto make_components = [nx, ny, nz](const std::string& prefix) {
    std::vector<Field<double>> components;
    components.reserve(kSymComponents);
    for (int c = 0; c < kSymComponents; ++c) {
      components.emplace_back(prefix + std::to_string(c), nx, ny, nz);
    }
    return components;
  };

  int failures = 0;
  bool saw_elastic = false;
  bool saw_plastic = false;
  bool monotone_sigma = true;
  bool monotone_p = true;
  double previous_sigma = -1.0;
  double previous_p = -1.0;
  for (const double eps : kJ2Strains) {
    const double elastic = kJ2E * eps;
    double s_expected = 0.0, p_expected = 0.0, eyy_expected = 0.0;
    if (elastic <= kJ2S0) {
      s_expected = elastic;
      p_expected = 0.0;
      eyy_expected = -kJ2Nu * eps;
    } else {
      s_expected = (kJ2S0 + kJ2H * eps) / (1.0 + kJ2H / kJ2E);
      p_expected = eps - s_expected / kJ2E;
      eyy_expected = -kJ2Nu * s_expected / kJ2E - 0.5 * p_expected;
    }
    std::vector<Field<double>> strain = make_components("strain");
    for (auto& f : strain) {
      for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
          for (int i = 0; i < nx; ++i) {
            f.host(i, j, k) = 0.0;
          }
        }
      }
    }
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          strain[0].host(i, j, k) = eps;
          strain[1].host(i, j, k) = eyy_expected;
          strain[2].host(i, j, k) = eyy_expected;
        }
      }
    }
    std::vector<Field<double>> sigma = make_components("sigma");
    law.stress(strain, sigma);
    const double s_comp = sigma[0].host(0, 0, 0);
    const double sy_comp = sigma[1].host(0, 0, 0);
    const double sz_comp = sigma[2].host(0, 0, 0);
    const double p_comp = scalar_isv(law, "EquivalentPlasticStrain", 0);

    const std::string tag = "j2.e" + std::to_string(eps);
    failures += gold::check((tag + ".sigma_xx").c_str(), s_comp, s_expected,
                            1e-12);
    if (p_expected > 0.0) {
      failures +=
          gold::check((tag + ".p").c_str(), p_comp, p_expected, 1e-12);
    } else {
      failures +=
          gold::check_abs((tag + ".p").c_str(), p_comp, 0.0, 1e-12);
    }
    const double lateral_tol =
        kJ2LateralRoundoff * std::max(s_expected, kJ2S0);
    failures += gold::check_abs((tag + ".sigma_yy").c_str(), sy_comp, 0.0,
                                lateral_tol);
    failures += gold::check_abs((tag + ".sigma_zz").c_str(), sz_comp, 0.0,
                                lateral_tol);
    monotone_sigma = monotone_sigma && (s_comp > previous_sigma);
    monotone_p = monotone_p && (p_comp >= previous_p - 1e-15);
    if (s_comp < kJ2S0) {
      saw_elastic = true;
    }
    if (p_comp > 1e-6) {
      saw_plastic = true;
    }
    previous_sigma = s_comp;
    previous_p = p_comp;
    law.commit();
  }
  std::printf("  %s j2.stress_and_p_monotone ; %s elastic steps seen ; "
              "%s plastic steps seen\n",
              (monotone_sigma && monotone_p) ? "PASS" : "FAIL",
              saw_elastic ? "PASS" : "FAIL", saw_plastic ? "PASS" : "FAIL");
  failures += (monotone_sigma && monotone_p) ? 0 : 1;
  failures += saw_elastic ? 0 : 1;
  failures += saw_plastic ? 0 : 1;
  return failures;
}

}  // namespace

/**
 * \brief Dispatch the mode named by `argv[1]` (see the file header).
 * \param argc The argument count.
 * \param argv The arguments: `<mode> <Elasticity> <Norton> <J2> <Thermal>`.
 * \return 0 on success, 1 on a failed check, 2 on a usage error.
 */
int main(int argc, char** argv) {
  Runtime::init(argc, argv);
  if (argc < 6) {
    std::fprintf(stderr,
                 "usage: %s <laminate|newton|j2> <Elasticity lib> "
                 "<Norton lib> <J2 lib> <ThermalConductivity lib>\n",
                 argv[0]);
    Runtime::finalize();
    return 2;
  }
  const std::string mode = argv[1];
  const std::string elasticity_lib = argv[2];
  const std::string norton_lib = argv[3];
  const std::string j2_lib = argv[4];
  const std::string conductivity_lib = argv[5];
  // The argv contract is fixed for all three entries; each mode consumes what
  // it needs (the Newton mode's laws are test-local on purpose).
  static_cast<void>(elasticity_lib);
  static_cast<void>(conductivity_lib);

  int failures = 0;
  if (mode == "laminate") {
    failures = run_laminate(norton_lib);
  } else if (mode == "newton") {
    failures = run_newton();
  } else if (mode == "j2") {
    failures = run_j2(j2_lib);
  } else {
    std::fprintf(stderr,
                 "unknown mode '%s' (expected laminate|newton|j2)\n",
                 mode.c_str());
    failures = 2;
  }
  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m5.nonlinear_%s: %d check(s) failed\n",
                 mode.c_str(), failures);
    Runtime::finalize();
    return 1;
  }
  std::printf("PASS: m5.nonlinear_%s\n", mode.c_str());
  Runtime::finalize();
  return 0;
}
