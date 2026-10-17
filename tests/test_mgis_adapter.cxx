// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_mgis_adapter.cxx
 * \brief The M5 adapter-contract gate `mgis.adapter_contract`: the
 *        MFront/MGIS adapter (`materials::MgisLaw`, `materials::MgisProperty`)
 *        pinned against the checked-in behaviours -- the measured
 *        conventions, the borrowed-buffer facts, the s0/s1 discipline and
 *        every refusal, each named.
 * \author Tommaso Barani
 *
 * ONE binary, one gate; the four behaviour-library paths arrive as absolute
 * argv (D11's runtime discovery: `<Elasticity> <Norton> <J2>
 * <ThermalConductivity>`), wired in `tests/CMakeLists.txt` under
 * `ALOUETTE_WITH_MGIS=ON`. The section order follows
 * docs/DESIGN_M5_ELASTICITY.md section 6 (`mgis.adapter_contract`) and the
 * adapter smoke test it transcribes: the 2026-10-16 scratch run measured
 * every fact pinned below against tfel 5.2.0-dev (git ff0959ece) / MGIS
 * master, and this gate is that measurement's permanent cover.
 *
 * WHAT THE SLAB IS. A NON-CUBIC 4x3x2 = 24-point slab, deliberately: the
 * manager's spans are point-major in the Field's own x-fastest (k, j, i)
 * order, and with extent 3 != 2 != 4 a permuted traversal lands on a
 * different value, so the point-for-point repack check and the per-voxel
 * material fields have teeth (a phase split alone is blind to the j/k
 * order). The material property fields vary in ALL THREE indices
 * (`young = 150e9 + 1e9 i + 1e8 j + 1e7 k`, `nu = 0.25 + 0.02 i + 0.002 j +
 * 0.0002 k`), and the strain components carry a small per-voxel ramp on top
 * of their uniform base, for the same reason.
 *
 * THE PINNED CONVENTIONS (section (a)/(b), the two-phase fixture):
 *  - one manager, 1:1: `manager.n == 24` IS the slab size; the integration
 *    points ARE the voxels;
 *  - the Tridimensional strides are 6/6/36 (measured); `gradients.size() ==
 *    n*6`, `thermodynamic_forces.size() == n*6`, `K.size() == n*36`;
 *  - the spans are BORROWED storage: `gradients.data()`, `forces.data()` and
 *    `K.data()` are stable across calls (no reallocation, no copy between
 *    the repack and the integration), and `manager.s1.gradients` equals the
 *    strain Fields point-for-point;
 *  - `K` is LAZY: `manager.K.size() == 0` until the first
 *    consistent-tangent call allocates it (measured; the constructor's
 *    `update()` zeroes the tangent state without allocating the span);
 *  - the stress round trip matches hand `lambda, mu` on every voxel
 *    (worst relative deviation measured 1.4e-16 at 4x4x4 and
 *    `< 1e-15` here -- the pin `kRoundTripTol` keeps 100x headroom);
 *  - `sigma_xy = 2 mu eps_xy` on BOTH phases (TRUE tensor shear, never
 *    doubled) and `K[0] = lam + 2 mu`, `K[1] = lam`, `K[21] = 2 mu` on
 *    EVERY voxel;
 *  - `Temperature` is an external state variable the adapter must SET: the
 *    manager's `s1.external_state_variables["Temperature"]` holds exactly
 *    the configured value (measured: the scalar `FieldHolder`).
 *
 * SECTION (c)/(d)/(e) -- the RESTART DISCIPLINE. Every `stress()` call
 * integrates FROM s0 (within one cell solve the iterates are candidate
 * strains for the same step, so state must not accumulate): an A-B-A strain
 * sequence reproduces the stress and the internal state BITWISE.
 * `commit()` -- `mgis::behaviour::update`, whose VERIFIED direction s0 <- s1
 * contradicts the upstream header comment (an upstream documentation defect,
 * design note section 3(g)-v) -- advances the state strictly: the
 * equivalent viscoplastic strain grows and the stress relaxes only AFTER a
 * commit. The Norton creep increment scales with dt (ratio measured
 * 1.999696053 for dt -> 2 dt; the gate pins |ratio - 2| < 0.1, i.e. 5 %).
 *
 * SECTION (f) -- the hypothesis map, and one FINDING. Through the public
 * `MgisHypothesis` enum only Tridimensional and PlaneStrain are reachable,
 * and both load successfully on all three checked-in BEHAVIOUR libraries
 * (measured). The hypothesis-specific MGIS load failure -- a library that
 * does not export the symbol for a hypothesis, here `J2_PlaneStress` -- is
 * therefore NOT reachable through the adapter with the checked-in
 * libraries; the direct `mgis::behaviour::load(J2, PlaneStress)` probe
 * below pins the failure class itself (MGIS's own message, which
 * `load_behaviour_or_throw` wraps with both paths named). Reported as a
 * finding: the design row's "unsupported hypothesis refused" is covered by
 * the missing-library/missing-behaviour refusals below plus this direct
 * probe, not by a public-enum case.
 *
 * SECTIONS (g)/(h) -- the REFUSALS, each named, caught and printed: a
 * missing library, a missing behaviour, a MaterialLaw library passed as a
 * behaviour, an unknown material-property name, a property field whose
 * extents are not the slab's, a non-physical time step (constructor and
 * `set_time_step`), a non-finite strain, and the Elasticity boundary: the
 * behaviour declares YoungModulus/PoissonRatio WITHOUT defaults, so an
 * EMPTY property map constructs fine and the FIRST INTEGRATION throws
 * ("no variable named 'YoungModulus' declared") -- a documented upstream
 * boundary (MFront does not check at load), recorded rather than hidden.
 * Tridimensional/PlaneStrain are the Wald. The MgisProperty side adds the
 * STRICT out-of-bounds policy and the per-call status check the design row
 * assigns to this gate (a T outside the declared [250:350] is refused with
 * status -1 and the property's own bounds message; an undeclared input key
 * and an empty map are refused by name).
 *
 * SECTION (i) -- PlaneStrain, the 4-component world. Strides 4/4/16, order
 * (xx, yy, zz, xy); `eps_zz` is FREE inside MGIS (the law integrates
 * whatever it is handed -- `sigma_zz` responds through the trace AND through
 * 2 mu eps_zz; pinning `eps_zz = 0` is the CELL's generalized-plane-strain
 * job, design note section 2), the K block maps onto the (0..3)x(0..3)
 * corner and everything touching the anti-plane axes is zero, and a
 * NON-ZERO anti-plane strain (xz/yz) is refused loudly: MGIS's PlaneStrain
 * hypothesis cannot express those components -- a permanent hypothesis
 * limitation (design note section 9), not a bug.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/materials/MgisLaw.h"
#include "alouette/materials/MgisProperty.h"

#include "MGIS/Behaviour/Behaviour.hxx"
#include "MGIS/Behaviour/Variable.hxx"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "gold.h"

namespace {

namespace mech = alouette::homogenization::mechanics;

/// Cells along x of the adapter slab (the fast axis).
constexpr int kNx = 4;
/// Cells along y (3 != 2 != 4: a permuted repack is observable).
constexpr int kNy = 3;
/// Cells along z (the slow axis).
constexpr int kNz = 2;
/// The manager's integration points == the slab's voxels (1:1).
constexpr std::size_t kPoints = static_cast<std::size_t>(kNx) *
                                static_cast<std::size_t>(kNy) *
                                static_cast<std::size_t>(kNz);
/// The TFEL component count under Tridimensional.
constexpr std::size_t kComponents = 6;
/// The tangent's component count (6x6).
constexpr std::size_t kTangentComponents = 36;

/// The temperature the adapter writes on every voxel.
constexpr double kTemperature = 293.15;

/// Relative margin on the elastic round trip and the K anchors. Measured
/// worst 1.476e-16 on the 4x4x4 smoke slab; pinned at 1e-12 (>= 1000x
/// headroom) so the check catches a convention error (O(1) at worst,
/// O(1e-4..1e-2) for a plausible index slip) and nothing else.
constexpr double kRoundTripTol = 1e-12;

/// Relative margin on the PlaneStrain anchors (same argument as above).
constexpr double kPlaneStrainTol = 1e-12;

/// Absolute floor on the Temperature external-state-variable readback (the
/// scalar is stored as the exact value handed in; measured bitwise).
constexpr double kTemperatureFloor = 1e-12;

/// Tolerance on the Norton creep dt-scaling ratio |p(2 dt)/p(dt) - 2|.
/// Measured 1.999696053 on the smoke run (a 1.5e-4 relative miss);
/// pre-registered at 0.1 (5 %) -- the creep law is nonlinear in dt, so the
/// pin refuses a missing dt entirely (ratio 1) while leaving the power-law
/// curvature room.
constexpr double kDtRatioTol = 0.1;

/// The per-voxel Young's modulus of the adapter fixture (varies in i, j, k;
/// the repack order has teeth).
double young_of(int i, int j, int k) {
  return 150e9 + 1.0e9 * static_cast<double>(i) +
         1.0e8 * static_cast<double>(j) + 1.0e7 * static_cast<double>(k);
}

/// The per-voxel Poisson's ratio of the adapter fixture (0.25 .. 0.3142:
/// physical for an isotropic phase).
double nu_of(int i, int j, int k) {
  return 0.25 + 0.02 * static_cast<double>(i) +
         0.002 * static_cast<double>(j) + 0.0002 * static_cast<double>(k);
}

/// The first Lame coefficient from (E, nu) -- the closed form the adapter's
/// round trip is compared against.
double lame_lambda(double young, double nu) {
  return young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
}

/// The shear modulus from (E, nu).
double lame_mu(double young, double nu) {
  return young / (2.0 * (1.0 + nu));
}

/// The strain component c at voxel (i, j, k): a uniform base (eps_xx =
/// 1e-3, eps_xy = 5e-4) plus a small per-voxel ramp varying in ALL THREE
/// indices, so a permuted point-major repack lands on a different value.
double strain_of(int c, int i, int j, int k) {
  const double base = (c == 0) ? 1.0e-3 : ((c == 3) ? 5.0e-4 : 0.0);
  const double ramp = static_cast<double>(i) + 10.0 * static_cast<double>(j) +
                      100.0 * static_cast<double>(k);
  return base + 1.0e-6 * ramp * static_cast<double>(c + 1);
}

/// Build the six per-component Fields of a slab fixture.
/// \param prefix The fields' name prefix.
/// \param fill   A functor `double(int c, int i, int j, int k)`.
/// \return The six fields (x-fastest storage, the Field contract).
template <typename F>
std::vector<alouette::Field<double>> make_components(const std::string& prefix,
                                                     F&& fill) {
  std::vector<alouette::Field<double>> components;
  components.reserve(kComponents);
  for (std::size_t c = 0; c < kComponents; ++c) {
    components.emplace_back(prefix + std::to_string(c), kNx, kNy, kNz);
    for (int k = 0; k < kNz; ++k) {
      for (int j = 0; j < kNy; ++j) {
        for (int i = 0; i < kNx; ++i) {
          components[c].host(i, j, k) =
              fill(static_cast<int>(c), i, j, k);
        }
      }
    }
  }
  return components;
}

/// The per-voxel material property map of the adapter fixture.
/// \return The map keyed by the MGIS names of the Elasticity behaviour.
std::map<std::string, alouette::Field<double>> varying_elastic_properties() {
  alouette::Field<double> young("YoungModulus", kNx, kNy, kNz);
  alouette::Field<double> nu("PoissonRatio", kNx, kNy, kNz);
  for (int k = 0; k < kNz; ++k) {
    for (int j = 0; j < kNy; ++j) {
      for (int i = 0; i < kNx; ++i) {
        young.host(i, j, k) = young_of(i, j, k);
        nu.host(i, j, k) = nu_of(i, j, k);
      }
    }
  }
  std::map<std::string, alouette::Field<double>> properties;
  properties.emplace("YoungModulus", young);
  properties.emplace("PoissonRatio", nu);
  return properties;
}

/// The uniform property map of the PlaneStrain/hypothesis fixtures.
/// \return The map with E = 150 GPa, nu = 0.3 on every voxel.
std::map<std::string, alouette::Field<double>> uniform_elastic_properties() {
  alouette::Field<double> young("YoungModulus", kNx, kNy, kNz);
  alouette::Field<double> nu("PoissonRatio", kNx, kNy, kNz);
  for (int k = 0; k < kNz; ++k) {
    for (int j = 0; j < kNy; ++j) {
      for (int i = 0; i < kNx; ++i) {
        young.host(i, j, k) = 150e9;
        nu.host(i, j, k) = 0.3;
      }
    }
  }
  std::map<std::string, alouette::Field<double>> properties;
  properties.emplace("YoungModulus", young);
  properties.emplace("PoissonRatio", nu);
  return properties;
}

/// The manager's internal-state-variable value `name` at point `point`
/// (Norton/J2 gates: the equivalent viscoplastic/plastic strain).
/// \param law   The adapter (its manager is read).
/// \param name  The ISV's MGIS name.
/// \param point The integration point (voxel, x-fastest order).
/// \return The scalar value.
double scalar_isv(const alouette::materials::MgisLaw& law,
                  const std::string& name, std::size_t point) {
  const auto& s1 = law.manager().s1;
  const auto offset = mgis::behaviour::getVariableOffset(
      law.behaviour().isvs, name, law.behaviour().hypothesis);
  return static_cast<double>(
      s1.internal_state_variables[point * s1.internal_state_variables_stride +
                                  offset]);
}

/// The manager's `Temperature` external-state-variable value (the adapter
/// writes it at construction; this reads it back through the manager's own
/// FieldHolder -- the variant's scalar alternative, measured).
/// \param law The adapter (its manager is read).
/// \return The temperature value stored on the manager's s1 state.
double temperature_esv(const alouette::materials::MgisLaw& law) {
  using State = mgis::behaviour::MaterialStateManager;
  const auto& holder =
      law.manager().s1.external_state_variables.at("Temperature");
  if (const auto* mutable_holder = std::get_if<State::MutableFieldHolder>(
          &holder)) {
    if (const auto* scalar = std::get_if<mgis::real>(&mutable_holder->value)) {
      return static_cast<double>(*scalar);
    }
    if (const auto* span =
            std::get_if<std::span<mgis::real>>(&mutable_holder->value)) {
      return span->empty() ? std::numeric_limits<double>::quiet_NaN()
                           : static_cast<double>((*span)[0]);
    }
    if (const auto* values =
            std::get_if<std::vector<mgis::real>>(&mutable_holder->value)) {
      return values->empty() ? std::numeric_limits<double>::quiet_NaN()
                             : static_cast<double>((*values)[0]);
    }
  }
  if (const auto* span = std::get_if<std::span<const mgis::real>>(&holder)) {
    return span->empty() ? std::numeric_limits<double>::quiet_NaN()
                         : static_cast<double>((*span)[0]);
  }
  return std::numeric_limits<double>::quiet_NaN();
}

/// A single boolean gate: print on failure, count it in the caller.
///
/// Every numeric check goes through gold::check / gold::check_abs (computed
/// AND reference printed); this helper carries only the conditions that have
/// no reference value, e.g. "the pointer is stable".
///
/// \param ok   The condition under test.
/// \param what Human-readable description of the condition.
/// \return 0 if the check passed, 1 otherwise, so callers can sum failures.
int check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    return 1;
  }
  return 0;
}

/// Run a body that MUST throw, print the refusal, and gate its message.
///
/// \param what   The refusal's name (printed).
/// \param needle A substring the message MUST carry (the measured message
///               text of MgisLaw/MgisProperty).
/// \param body   The call expected to throw.
/// \return 0 if the body threw a std::exception whose what() carries
///         `needle`; 1 otherwise.
template <typename F>
int expect_refusal(const std::string& what, const std::string& needle,
                   F&& body) {
  try {
    body();
  } catch (const std::exception& error) {
    const std::string message = error.what();
    const bool named = message.find(needle) != std::string::npos;
    std::printf("  REFUSAL %-52s %s\n", what.c_str(),
                named ? "PASS" : "FAIL");
    std::printf("          %s\n", message.c_str());
    if (!named) {
      std::fprintf(stderr, "FAIL: refusal '%s' message lacks '%s'\n",
                   what.c_str(), needle.c_str());
    }
    return named ? 0 : 1;
  }
  std::printf("  REFUSAL %-52s FAIL (no throw)\n", what.c_str());
  std::fprintf(stderr, "FAIL: refusal '%s' did not throw\n", what.c_str());
  return 1;
}

// ---------------------------------------------------------------------------
// (a) the 1:1 manager, the conventions, the temperature path
// ---------------------------------------------------------------------------

/**
 * \brief Section (a): manager identity, the repack, the measured
 *        conventions and the Temperature external state variable.
 *
 * \param elasticity_lib The Elasticity behaviour library path (argv).
 * \return Number of failed checks (0 when the section is green).
 */
int run_manager_and_conventions(const std::string& elasticity_lib) {
  int failures = 0;
  std::printf("\n=== (a) the 1:1 manager, the repack, the conventions ===\n");

  alouette::materials::MgisLaw law(kNx, kNy, kNz, elasticity_lib, "Elasticity",
                                   alouette::materials::MgisHypothesis::Tridimensional,
                                   1.0, varying_elastic_properties(),
                                   kTemperature);
  const auto& manager = law.manager();
  failures += check(manager.n == kPoints,
                    "(a) manager.n == 24: one manager, 1:1, IPs are voxels");
  failures += check(manager.s1.gradients_stride == 6,
                    "(a) gradients_stride == 6 (Tridimensional)");
  failures += check(manager.s1.thermodynamic_forces_stride == 6,
                    "(a) thermodynamic_forces_stride == 6");
  failures += check(manager.K_stride == 36, "(a) K_stride == 36");
  failures += check(law.supports_tangent(),
                    "(a) supports_tangent() == true (MGIS provides K)");
  failures += gold::check_abs("adapter.temperature_esv", temperature_esv(law),
                              kTemperature, kTemperatureFloor);

  auto strain = make_components("strain", strain_of);
  auto sigma = make_components(
      "sigma", [](int, int, int, int) { return 0.0; });
  law.stress(strain, sigma);

  // The repack IN: the manager's point-major span equals the strain Fields
  // point-for-point in the x-fastest order (the ONLY layout translation).
  bool repack_identical = true;
  for (int k = 0; k < kNz; ++k) {
    for (int j = 0; j < kNy; ++j) {
      for (int i = 0; i < kNx; ++i) {
        const std::size_t point =
            static_cast<std::size_t>(i) +
            static_cast<std::size_t>(kNx) *
                (static_cast<std::size_t>(j) +
                 static_cast<std::size_t>(kNy) * static_cast<std::size_t>(k));
        for (std::size_t c = 0; c < kComponents; ++c) {
          repack_identical &= (manager.s1.gradients[point * 6 + c] ==
                               strain[c].host(i, j, k));
        }
      }
    }
  }
  failures += check(repack_identical,
                    "(a) manager gradients == strain fields point-for-point "
                    "(x-fastest)");

  // The round trip OUT: sigma = lam tr(eps) I + 2 mu eps on every voxel.
  double worst_sigma = 0.0;
  for (int k = 0; k < kNz; ++k) {
    for (int j = 0; j < kNy; ++j) {
      for (int i = 0; i < kNx; ++i) {
        const double lam = lame_lambda(young_of(i, j, k), nu_of(i, j, k));
        const double mu = lame_mu(young_of(i, j, k), nu_of(i, j, k));
        double trace = 0.0;
        for (std::size_t c = 0; c < 3; ++c) {
          trace += strain[c].host(i, j, k);
        }
        for (std::size_t c = 0; c < kComponents; ++c) {
          // sigma = lam tr(eps) I + 2 mu eps: the hydrostatic part touches
          // only the three normals; eps_xy is the TRUE tensor shear, so the
          // shear block is exactly 2 mu eps (no factor 2 missing, no lam).
          const double hydrostatic = (c < 3) ? lam * trace : 0.0;
          const double expected =
              hydrostatic + 2.0 * mu * strain[c].host(i, j, k);
          const double value = sigma[c].host(i, j, k);
          const double scale = std::max(1.0, std::abs(expected));
          worst_sigma =
              std::max(worst_sigma, std::abs(value - expected) / scale);
        }
      }
    }
  }
  failures += check(worst_sigma <= kRoundTripTol,
                    "(a) sigma == lam tr(eps) I + 2 mu eps on all 24 voxels");
  std::printf("      worst sigma relative deviation = %.3e\n", worst_sigma);

  // The TRUE tensor shear on two voxels with DIFFERENT material states: the
  // per-voxel ramp makes eps_xy differ, and the anchor is recomputed from
  // the same bookkeeping (lam/mu of the same voxel, the field's own eps_xy).
  failures += gold::check(
      "adapter.sigma_xy_v000", sigma[3].host(0, 0, 0),
      2.0 * lame_mu(young_of(0, 0, 0), nu_of(0, 0, 0)) * strain[3].host(0, 0, 0),
      kRoundTripTol);
  failures += gold::check(
      "adapter.sigma_xy_v321", sigma[3].host(3, 2, 1),
      2.0 * lame_mu(young_of(3, 2, 1), nu_of(3, 2, 1)) * strain[3].host(3, 2, 1),
      kRoundTripTol);
  std::printf("      sigma_xy = 2 mu eps_xy (TRUE tensor shear): "
              "voxel(0,0,0) %.12e, voxel(3,2,1) %.12e\n",
              sigma[3].host(0, 0, 0), sigma[3].host(3, 2, 1));

  // The span sizes: n * 6 / n * 6, and K LAZY (empty until the first
  // consistent-tangent call -- the plain path never allocates it).
  failures += check(static_cast<std::size_t>(manager.s1.gradients.size()) ==
                        kPoints * 6,
                    "(a) gradients span covers n * 6");
  failures += check(
      static_cast<std::size_t>(manager.s1.thermodynamic_forces.size()) ==
          kPoints * 6,
      "(a) forces span covers n * 6");
  failures += check(manager.K.size() == 0,
                    "(b) K is LAZY: empty span before the first "
                    "consistent-tangent call");

  // The pointer-identity borrow proof: the spans are stable storage.
  const double* const gradients_after = manager.s1.gradients.data();
  const double* const forces_after = manager.s1.thermodynamic_forces.data();
  auto strain2 = make_components("strain2", strain_of);
  auto sigma2 = make_components(
      "sigma2", [](int, int, int, int) { return 0.0; });
  law.stress(strain2, sigma2);
  failures += check(manager.s1.gradients.data() == gradients_after,
                    "(b) gradients.data() stable across calls (no realloc)");
  failures += check(manager.s1.thermodynamic_forces.data() == forces_after,
                    "(b) thermodynamic_forces.data() stable across calls");

  auto sigma_t = make_components(
      "sigma_t", [](int, int, int, int) { return 0.0; });
  std::vector<alouette::Field<double>> tangent;  // EMPTY: the callee rebuilds
  law.stress_and_tangent(strain, sigma_t, tangent);
  failures += check(tangent.size() == kTangentComponents,
                    "(b) tangent rebuilt from empty to 36 fields");
  failures += check(manager.K.size() == kPoints * kTangentComponents,
                    "(b) K span covers n * 36 after the tangent call");
  const double* const k_after_first = manager.K.data();
  law.stress_and_tangent(strain, sigma_t, tangent);
  failures += check(manager.K.data() == k_after_first,
                    "(b) K.data() stable across tangent calls");

  // The consistent-tangent call reproduces the plain call bitwise.
  bool stress_identical = true;
  for (std::size_t c = 0; c < kComponents; ++c) {
    for (int k = 0; k < kNz; ++k) {
      for (int j = 0; j < kNy; ++j) {
        for (int i = 0; i < kNx; ++i) {
          stress_identical &=
              (sigma_t[c].host(i, j, k) == sigma[c].host(i, j, k));
        }
      }
    }
  }
  failures += check(stress_identical,
                    "(b) the tangent call reproduces the plain stress bitwise");

  // The K anchors on every voxel: K[0] = lam + 2 mu, K[1] = lam,
  // K[21] = 2 mu (the measured sigma_a = K_ab eps_b convention).
  double worst_k = 0.0;
  for (int k = 0; k < kNz; ++k) {
    for (int j = 0; j < kNy; ++j) {
      for (int i = 0; i < kNx; ++i) {
        const double lam = lame_lambda(young_of(i, j, k), nu_of(i, j, k));
        const double mu = lame_mu(young_of(i, j, k), nu_of(i, j, k));
        const double expected[3] = {lam + 2.0 * mu, lam, 2.0 * mu};
        const double value[3] = {tangent[0].host(i, j, k),
                                 tangent[1].host(i, j, k),
                                 tangent[21].host(i, j, k)};
        for (int c = 0; c < 3; ++c) {
          const double scale = std::max(1.0, std::abs(expected[c]));
          worst_k = std::max(worst_k, std::abs(value[c] - expected[c]) / scale);
        }
      }
    }
  }
  failures += check(
      worst_k <= kRoundTripTol,
      "(b) K[0]=lam+2mu, K[1]=lam, K[21]=2mu on ALL 24 voxels");
  std::printf("      worst K relative deviation = %.3e\n", worst_k);
  failures += gold::check("adapter.K0_v000", tangent[0].host(0, 0, 0),
                          lame_lambda(young_of(0, 0, 0), nu_of(0, 0, 0)) +
                              2.0 * lame_mu(young_of(0, 0, 0), nu_of(0, 0, 0)),
                          kRoundTripTol);
  failures += gold::check("adapter.K21_v321", tangent[21].host(3, 2, 1),
                          2.0 * lame_mu(young_of(3, 2, 1), nu_of(3, 2, 1)),
                          kRoundTripTol);

  // The pre-sized tangent vector is accepted and refilled.
  law.stress_and_tangent(strain, sigma_t, tangent);
  failures += check(tangent.size() == kTangentComponents,
                    "(b) pre-sized 36-field tangent accepted");
  return failures;
}

// ---------------------------------------------------------------------------
// (c)-(e) the restart discipline on Norton
// ---------------------------------------------------------------------------

/**
 * \brief Section (c): the A-B-A strain sequence is bitwise self-consistent
 *        (every call integrates FROM s0; no state accumulates).
 *
 * \param norton_lib The Norton behaviour library path (argv).
 * \return Number of failed checks (0 when the section is green).
 */
int run_s0_discipline(const std::string& norton_lib) {
  int failures = 0;
  std::printf("\n=== (c) s0/s1 discipline (Norton) ===\n");
  const double eps_a = 6.7e-5;
  const double eps_b = 1.34e-4;  // 2 eps_a: a visibly different stress
  alouette::materials::MgisLaw law(kNx, kNy, kNz, norton_lib, "Norton",
                                   alouette::materials::MgisHypothesis::Tridimensional,
                                   1.0e3, {}, kTemperature);
  auto uniform_xx = [](double value) {
    return [value](int c, int, int, int) {
      return (c == 0) ? value : 0.0;
    };
  };
  auto strain_a = make_components("strain_a", uniform_xx(eps_a));
  auto strain_b = make_components("strain_b", uniform_xx(eps_b));
  auto s_a1 = make_components("s_a1", [](int, int, int, int) { return 0.0; });
  law.stress(strain_a, s_a1);
  const double p_a1 = scalar_isv(law, "EquivalentViscoplasticStrain", 0);
  auto s_b = make_components("s_b", [](int, int, int, int) { return 0.0; });
  law.stress(strain_b, s_b);
  auto s_a2 = make_components("s_a2", [](int, int, int, int) { return 0.0; });
  law.stress(strain_a, s_a2);
  const double p_a2 = scalar_isv(law, "EquivalentViscoplasticStrain", 0);
  std::printf("      A1: sigma_xx=%.12e p=%.12e | B: sigma_xx=%.12e | "
              "A2: sigma_xx=%.12e p=%.12e\n",
              s_a1[0].host(0, 0, 0), p_a1, s_b[0].host(0, 0, 0),
              s_a2[0].host(0, 0, 0), p_a2);
  failures += check(s_a1[0].host(0, 0, 0) == s_a2[0].host(0, 0, 0),
                    "(c) strain A after strain B reproduces sigma BITWISE");
  failures += check(p_a1 == p_a2,
                    "(c) internal state after the A-B-A sequence BITWISE");
  failures += check(s_b[0].host(0, 0, 0) > s_a1[0].host(0, 0, 0),
                    "(c) strain B gives a different stress (teeth)");
  return failures;
}

/**
 * \brief Section (d): `commit()` advances the state (s0 <- s1, the verified
 *        direction -- the upstream header comment claims the opposite and
 *        is the recorded documentation defect).
 *
 * \param norton_lib The Norton behaviour library path (argv).
 * \return Number of failed checks (0 when the section is green).
 */
int run_commit(const std::string& norton_lib) {
  int failures = 0;
  std::printf("\n=== (d) commit() advances the state (Norton, dt=1e3) ===\n");
  const double eps = 6.7e-5;
  alouette::materials::MgisLaw law(kNx, kNy, kNz, norton_lib, "Norton",
                                   alouette::materials::MgisHypothesis::Tridimensional,
                                   1.0e3, {}, kTemperature);
  auto strain = make_components("strain", [eps](int c, int, int, int) {
    return (c == 0) ? eps : 0.0;
  });
  auto sigma1 = make_components("sigma1",
                                [](int, int, int, int) { return 0.0; });
  law.stress(strain, sigma1);
  const double p1 = scalar_isv(law, "EquivalentViscoplasticStrain", 0);
  auto sigma2 = make_components("sigma2",
                                [](int, int, int, int) { return 0.0; });
  law.stress(strain, sigma2);
  const double p2 = scalar_isv(law, "EquivalentViscoplasticStrain", 0);
  failures += check(sigma1[0].host(0, 0, 0) == sigma2[0].host(0, 0, 0) &&
                        p1 == p2,
                    "(d) two calls WITHOUT commit() are bitwise identical");
  law.commit();
  auto sigma3 = make_components("sigma3",
                                [](int, int, int, int) { return 0.0; });
  law.stress(strain, sigma3);
  const double p3 = scalar_isv(law, "EquivalentViscoplasticStrain", 0);
  std::printf("      before commit: sigma_xx=%.12e p=%.12e | after commit: "
              "sigma_xx=%.12e p=%.12e\n",
              sigma2[0].host(0, 0, 0), p2, sigma3[0].host(0, 0, 0), p3);
  failures += check(p3 > p2,
                    "(d) commit() + stress() advances p STRICTLY "
                    "(the verified s0 <- s1 direction)");
  failures += check(sigma3[0].host(0, 0, 0) < sigma2[0].host(0, 0, 0),
                    "(d) commit() + stress() relaxes sigma_xx STRICTLY");
  return failures;
}

/**
 * \brief Section (e): the Norton creep increment scales with dt.
 *
 * \param norton_lib The Norton behaviour library path (argv).
 * \return Number of failed checks (0 when the section is green).
 */
int run_dt_scaling(const std::string& norton_lib) {
  int failures = 0;
  std::printf("\n=== (e) Norton creep scaling with dt ===\n");
  const double eps = 6.7e-5;
  const auto creep = [&](double dt) {
    alouette::materials::MgisLaw law(
        kNx, kNy, kNz, norton_lib, "Norton",
        alouette::materials::MgisHypothesis::Tridimensional, dt, {},
        kTemperature);
    auto strain = make_components("strain", [eps](int c, int, int, int) {
      return (c == 0) ? eps : 0.0;
    });
    auto sigma = make_components("sigma",
                                 [](int, int, int, int) { return 0.0; });
    law.stress(strain, sigma);
    return std::pair<double, double>(
        scalar_isv(law, "EquivalentViscoplasticStrain", 0),
        sigma[0].host(0, 0, 0));
  };
  const auto [p1, s1] = creep(1.0e3);
  const auto [p2, s2] = creep(2.0e3);
  const double ratio = p2 / p1;
  std::printf("      dt=1e3: p=%.12e sigma_xx=%.12e | dt=2e3: p=%.12e "
              "sigma_xx=%.12e | ratio=%.9f\n",
              p1, s1, p2, s2, ratio);
  failures += gold::check_le("adapter.dt_ratio_offby", std::abs(ratio - 2.0),
                             kDtRatioTol);
  failures += check(s2 < s1, "(e) larger dt relaxes the stress further");
  return failures;
}

// ---------------------------------------------------------------------------
// (f) the hypothesis map
// ---------------------------------------------------------------------------

/**
 * \brief Section (f): both public hypotheses load on the checked-in
 *        behaviour libraries; the hypothesis-specific MGIS load failure is
 *        pinned DIRECTLY against MGIS and recorded as unreachable through
 *        `MgisHypothesis` with these libraries.
 *
 * \param elasticity_lib The Elasticity behaviour library path (argv).
 * \param j2_lib         The J2 behaviour library path (argv).
 * \return Number of failed checks (0 when the section is green).
 */
int run_hypothesis_map(const std::string& elasticity_lib,
                       const std::string& j2_lib) {
  int failures = 0;
  std::printf("\n=== (f) the hypothesis map ===\n");

  // Both public hypotheses load on Elasticity (Tridimensional is exercised
  // by sections (a)-(e); this pins PlaneStrain's LOAD here too) and on J2
  // (whose .mfront declares no @ModellingHypotheses, so its default set is
  // the measured one).
  alouette::materials::MgisLaw plane_strain_elastic(
      kNx, kNy, kNz, elasticity_lib, "Elasticity",
      alouette::materials::MgisHypothesis::PlaneStrain, 1.0,
      uniform_elastic_properties(), kTemperature);
  failures += check(plane_strain_elastic.manager().n == kPoints,
                    "(f) Elasticity loads under PlaneStrain (4-component "
                    "world; strides pinned in (i))");
  alouette::materials::MgisLaw plane_strain_j2(
      kNx, kNy, kNz, j2_lib, "J2", alouette::materials::MgisHypothesis::PlaneStrain,
      1.0, {}, kTemperature);
  failures += check(plane_strain_j2.manager().n == kPoints &&
                        plane_strain_j2.manager().s1.gradients_stride == 4,
                    "(f) J2 loads under PlaneStrain (its default hypothesis "
                    "set includes it)");

  // The hypothesis-specific MGIS failure, demonstrated directly: J2's
  // library exports no `J2_PlaneStress` symbol (nm-verified), so a
  // PlaneStress load fails in MGIS with its own message -- the class
  // `load_behaviour_or_throw` wraps with both paths named.
  const int probe = expect_refusal(
      "mgis::behaviour::load(J2, PlaneStress)", "for hypothesis 'PlaneStress'",
      [&]() {
        static_cast<void>(mgis::behaviour::load(
            j2_lib, "J2", mgis::behaviour::Hypothesis::PLANESTRESS));
      });
  failures += probe;
  std::printf(
      "      FINDING: MgisHypothesis maps only Tridimensional and\n"
      "      PlaneStrain, and every checked-in behaviour library exports\n"
      "      both, so the hypothesis-specific load failure above is NOT\n"
      "      reachable through the adapter enum with these libraries; it is\n"
      "      pinned here at the MGIS level instead, and the adapter's\n"
      "      mapping of MGIS load failures is covered by the\n"
      "      missing-library / missing-behaviour refusals in (g).\n");
  return failures;
}

// ---------------------------------------------------------------------------
// (g) the refusal list
// ---------------------------------------------------------------------------

/**
 * \brief Section (g): every MgisLaw refusal, named, caught and printed.
 *
 * \param elasticity_lib     The Elasticity behaviour library path (argv).
 * \param norton_lib         The Norton behaviour library path (argv).
 * \param conductivity_lib   The ThermalConductivity library path (argv).
 * \return Number of failed checks (0 when the section is green).
 */
int run_refusals(const std::string& elasticity_lib,
                 const std::string& norton_lib,
                 const std::string& conductivity_lib) {
  int failures = 0;
  std::printf("\n=== (g) MgisLaw refusals ===\n");
  // Derived from a path that DOES exist, so the refusal is about the missing
  // file and not about a mis-typed directory: appending a suffix to a real
  // library path cannot name an existing file. (A hard-coded /tmp scratch
  // path would rot the moment the scratch directory is cleaned.)
  const std::string missing_lib = elasticity_lib + ".no_such_library";

  failures += expect_refusal(
      "missing library", "could not be loaded", [&]() {
        alouette::materials::MgisLaw law(
            kNx, kNy, kNz, missing_lib, "Elasticity",
            alouette::materials::MgisHypothesis::Tridimensional, 1.0, {},
            kTemperature);
      });
  failures += expect_refusal(
      "missing behaviour name", "NoSuchBehaviour", [&]() {
        alouette::materials::MgisLaw law(
            kNx, kNy, kNz, elasticity_lib, "NoSuchBehaviour",
            alouette::materials::MgisHypothesis::Tridimensional, 1.0, {},
            kTemperature);
      });
  failures += expect_refusal(
      "MaterialLaw library passed as a behaviour",
      "Alouette_ThermalConductivity", [&]() {
        alouette::materials::MgisLaw law(
            kNx, kNy, kNz, conductivity_lib, "Alouette_ThermalConductivity",
            alouette::materials::MgisHypothesis::Tridimensional, 1.0, {},
            kTemperature);
      });
  failures += expect_refusal(
      "unknown material-property name", "declares no material property 'Bogus'",
      [&]() {
        alouette::Field<double> bogus("Bogus", kNx, kNy, kNz);
        std::map<std::string, alouette::Field<double>> properties;
        properties.emplace("Bogus", bogus);
        alouette::materials::MgisLaw law(
            kNx, kNy, kNz, elasticity_lib, "Elasticity",
            alouette::materials::MgisHypothesis::Tridimensional, 1.0, properties,
            kTemperature);
      });
  failures += expect_refusal(
      "property extent mismatch", "has extents (5, 3, 2), expected (4, 3, 2)",
      [&]() {
        alouette::Field<double> young("YoungModulus", kNx + 1, kNy, kNz);
        std::map<std::string, alouette::Field<double>> properties;
        properties.emplace("YoungModulus", young);
        alouette::materials::MgisLaw law(
            kNx, kNy, kNz, elasticity_lib, "Elasticity",
            alouette::materials::MgisHypothesis::Tridimensional, 1.0, properties,
            kTemperature);
      });
  failures += expect_refusal(
      "non-positive time step (constructor, dt = 0)",
      "non-physical time step", [&]() {
        alouette::materials::MgisLaw law(
            kNx, kNy, kNz, norton_lib, "Norton",
            alouette::materials::MgisHypothesis::Tridimensional, 0.0, {},
            kTemperature);
      });
  failures += expect_refusal(
      "non-finite time step (constructor, dt = NaN)",
      "non-physical time step", [&]() {
        alouette::materials::MgisLaw law(
            kNx, kNy, kNz, norton_lib, "Norton",
            alouette::materials::MgisHypothesis::Tridimensional,
            std::numeric_limits<double>::quiet_NaN(), {}, kTemperature);
      });
  failures += expect_refusal(
      "non-positive time step (set_time_step)",
      "MgisLaw::set_time_step: non-physical time step", [&]() {
        alouette::materials::MgisLaw law(
            kNx, kNy, kNz, norton_lib, "Norton",
            alouette::materials::MgisHypothesis::Tridimensional, 1.0, {},
            kTemperature);
        law.set_time_step(0.0);
      });
  failures += expect_refusal(
      "non-finite strain", "non-finite strain component 3", [&]() {
        alouette::materials::MgisLaw law(
            kNx, kNy, kNz, elasticity_lib, "Elasticity",
            alouette::materials::MgisHypothesis::Tridimensional, 1.0,
            uniform_elastic_properties(), kTemperature);
        auto strain = make_components(
            "strain", [](int, int, int, int) { return 0.0; });
        auto sigma = make_components(
            "sigma", [](int, int, int, int) { return 0.0; });
        strain[3].host(2, 1, 1) = std::numeric_limits<double>::quiet_NaN();
        law.stress(strain, sigma);
      });

  // The Elasticity boundary: no default material properties, so an EMPTY
  // map constructs and the FIRST integration throws (documented upstream:
  // MFront does not validate the material properties at load).
  std::printf("\n-- the Elasticity no-defaults boundary\n");
  try {
    alouette::materials::MgisLaw law(
        kNx, kNy, kNz, elasticity_lib, "Elasticity",
        alouette::materials::MgisHypothesis::Tridimensional, 1.0, {},
        kTemperature);
    std::printf("      constructor with an EMPTY property map: OK "
                "(documented: no load-time check)\n");
    auto strain =
        make_components("strain", [](int, int, int, int) { return 0.0; });
    auto sigma = make_components(
        "sigma", [](int, int, int, int) { return 0.0; });
    law.stress(strain, sigma);
    failures += check(false,
                      "(g) the Elasticity first integrate with an empty map "
                      "MUST throw (upstream boundary)");
  } catch (const std::exception& error) {
    const std::string message = error.what();
    const bool named =
        message.find("no variable named 'YoungModulus' declared") !=
        std::string::npos;
    std::printf("      first integrate THREW: %s\n", message.c_str());
    failures += check(named,
                      "(g) the Elasticity first integrate refuses with the "
                      "YoungModulus message (upstream boundary)");
  }
  return failures;
}

// ---------------------------------------------------------------------------
// (h) the MgisProperty STRICT policy (the design row's adapter coverage)
// ---------------------------------------------------------------------------

/**
 * \brief Section (h): the STRICT out-of-bounds policy and the per-call
 *        status check on MgisProperty (the design row assigns them to this
 *        gate; `m5.mgis_conductivity` exercises the same policy inside its
 *        matrix story).
 *
 * \param conductivity_lib The ThermalConductivity library path (argv).
 * \return Number of failed checks (0 when the section is green).
 */
int run_property_policy(const std::string& conductivity_lib) {
  int failures = 0;
  std::printf("\n=== (h) MgisProperty: STRICT policy + status ===\n");
  alouette::Field<double> temperature("Temperature", kNx, kNy, kNz);
  for (int k = 0; k < kNz; ++k) {
    for (int j = 0; j < kNy; ++j) {
      for (int i = 0; i < kNx; ++i) {
        temperature.host(i, j, k) = 400.0;  // outside the declared [250:350]
      }
    }
  }
  std::map<std::string, alouette::Field<double>> args;
  args.emplace("Temperature", temperature);
  failures += expect_refusal(
      "out-of-bounds argument (STRICT, status -1)",
      "upper bound", [&]() {
        static_cast<void>(alouette::materials::evaluate_property(
            conductivity_lib, "Alouette_ThermalConductivity", args));
      });

  alouette::Field<double> bogus("Bogus", kNx, kNy, kNz);
  std::map<std::string, alouette::Field<double>> unknown;
  unknown.emplace("Bogus", bogus);
  failures += expect_refusal(
      "undeclared input key", "declares no input named 'Bogus'", [&]() {
        static_cast<void>(alouette::materials::evaluate_property(
            conductivity_lib, "Alouette_ThermalConductivity", unknown));
      });
  const std::map<std::string, alouette::Field<double>> empty;
  failures += expect_refusal(
      "empty argument map", "no argument fields were given", [&]() {
        static_cast<void>(alouette::materials::evaluate_property(
            conductivity_lib, "Alouette_ThermalConductivity", empty));
      });
  return failures;
}

// ---------------------------------------------------------------------------
// (i) PlaneStrain: the 4-component world
// ---------------------------------------------------------------------------

/**
 * \brief Section (i): the PlaneStrain hypothesis -- strides 4/4/16, the
 *        (xx, yy, zz, xy) order, `eps_zz` FREE (it enters both the trace and
 *        its own 2 mu eps_zz: MGIS integrates what it is handed, pinning
 *        eps_zz = 0 is the CELL's job), the 4x4 K block on the (0..3) corner
 *        with the anti-plane rows/columns at zero, and the loud anti-plane
 *        refusal.
 *
 * \param elasticity_lib The Elasticity behaviour library path (argv).
 * \return Number of failed checks (0 when the section is green).
 */
int run_plane_strain(const std::string& elasticity_lib) {
  int failures = 0;
  std::printf("\n=== (i) PlaneStrain: the 4-component world ===\n");
  const double young = 150e9;
  const double nu = 0.3;
  const double lam = lame_lambda(young, nu);
  const double mu = lame_mu(young, nu);

  alouette::materials::MgisLaw law(
      kNx, kNy, kNz, elasticity_lib, "Elasticity",
      alouette::materials::MgisHypothesis::PlaneStrain, 1.0,
      uniform_elastic_properties(), kTemperature);
  const auto& manager = law.manager();
  failures += check(manager.s1.gradients_stride == 4,
                    "(i) PlaneStrain gradients_stride == 4");
  failures += check(manager.s1.thermodynamic_forces_stride == 4,
                    "(i) PlaneStrain thermodynamic_forces_stride == 4");
  failures += check(manager.K_stride == 16, "(i) PlaneStrain K_stride == 16");
  failures += check(static_cast<std::size_t>(manager.s1.gradients.size()) ==
                        kPoints * 4,
                    "(i) PlaneStrain gradients span covers n * 4");
  failures += check(
      static_cast<std::size_t>(manager.s1.thermodynamic_forces.size()) ==
          kPoints * 4,
      "(i) PlaneStrain forces span covers n * 4");

  // The strain: eps_xx = 1e-3, eps_zz = 4e-4 (NON-ZERO -- the freedom under
  // test), eps_xy = 5e-4, eps_yy = 0, plus the usual three-index ramp so the
  // 4-component point-major repack has teeth.
  auto ps_strain = [](int c, int i, int j, int k) {
    if (c >= 4) {
      return 0.0;  // the anti-plane components MUST stay zero (refused otherwise)
    }
    const double base = (c == 0) ? 1.0e-3
                        : (c == 2) ? 4.0e-4
                        : (c == 3) ? 5.0e-4
                                   : 0.0;
    const double ramp =
        static_cast<double>(i) + 10.0 * static_cast<double>(j) +
        100.0 * static_cast<double>(k);
    return base + 1.0e-6 * ramp * static_cast<double>(c + 1);
  };
  auto strain = make_components("strain", ps_strain);
  auto sigma = make_components("sigma", [](int, int, int, int) { return 0.0; });
  law.stress(strain, sigma);
  failures += check(manager.K.size() == 0,
                    "(i) K stays LAZY under PlaneStrain (empty span after the "
                    "plain call)");

  // The point-major repack of the 4-component world, point-for-point.
  bool repack_identical = true;
  for (int k = 0; k < kNz; ++k) {
    for (int j = 0; j < kNy; ++j) {
      for (int i = 0; i < kNx; ++i) {
        const std::size_t point =
            static_cast<std::size_t>(i) +
            static_cast<std::size_t>(kNx) *
                (static_cast<std::size_t>(j) +
                 static_cast<std::size_t>(kNy) * static_cast<std::size_t>(k));
        for (std::size_t c = 0; c < 4; ++c) {
          repack_identical &= (manager.s1.gradients[point * 4 + c] ==
                               strain[c].host(i, j, k));
        }
      }
    }
  }
  failures += check(repack_identical,
                    "(i) PlaneStrain gradients == strain fields "
                    "point-for-point (x-fastest, 4 components)");

  // The closed form from the SAME bookkeeping: tr(eps) INCLUDES eps_zz, and
  // sigma_zz gets its own 2 mu eps_zz -- if MGIS pinned or dropped eps_zz,
  // sigma_zz misses by O(1) here. The anti-plane outputs must be EXACTLY 0
  // (the hypothesis produces no datum for them; written zero on purpose).
  double worst = 0.0;
  bool antiplane_zero = true;
  for (int k = 0; k < kNz; ++k) {
    for (int j = 0; j < kNy; ++j) {
      for (int i = 0; i < kNx; ++i) {
        const double trace = ps_strain(0, i, j, k) + ps_strain(1, i, j, k) +
                             ps_strain(2, i, j, k);
        for (std::size_t c = 0; c < 4; ++c) {
          // Same bookkeeping as (a): lam tr(eps) touches only the normals
          // (c < 3); the shear is exactly 2 mu eps_xy.
          const double hydrostatic = (c < 3) ? lam * trace : 0.0;
          const double expected =
              hydrostatic + 2.0 * mu * ps_strain(static_cast<int>(c), i, j, k);
          const double value = sigma[c].host(i, j, k);
          worst = std::max(
              worst,
              std::abs(value - expected) / std::max(1.0, std::abs(expected)));
        }
        antiplane_zero &= (sigma[4].host(i, j, k) == 0.0 &&
                           sigma[5].host(i, j, k) == 0.0);
      }
    }
  }
  failures += check(worst <= kPlaneStrainTol,
                    "(i) PlaneStrain sigma == lam tr(eps) I + 2 mu eps on "
                    "all 24 voxels (eps_zz in the trace AND in 2 mu eps_zz)");
  failures += check(antiplane_zero,
                    "(i) the anti-plane outputs (xz, yz) are EXACTLY zero");
  std::printf("      worst PlaneStrain sigma relative deviation = %.3e\n",
              worst);
  failures += gold::check(
      "adapter.ps_sigma_zz_free", sigma[2].host(3, 2, 1),
      lam * (ps_strain(0, 3, 2, 1) + ps_strain(1, 3, 2, 1) +
             ps_strain(2, 3, 2, 1)) +
          2.0 * mu * ps_strain(2, 3, 2, 1),
      kPlaneStrainTol);
  failures += gold::check(
      "adapter.ps_sigma_xy", sigma[3].host(3, 2, 1),
      2.0 * mu * ps_strain(3, 3, 2, 1), kPlaneStrainTol);

  // The tangent path: the 4x4 K block on the (0..3)x(0..3) corner, the
  // anti-plane rows/columns EXACTLY zero, K[0] = K[14] = lam + 2 mu,
  // K[1] = lam, K[21] = 2 mu (indices in the 6x6 output world; K[14] is
  // (a=2, b=2) = (zz, zz)).
  auto sigma_t = make_components("sigma_t",
                                 [](int, int, int, int) { return 0.0; });
  std::vector<alouette::Field<double>> tangent;  // EMPTY: the callee rebuilds
  law.stress_and_tangent(strain, sigma_t, tangent);
  failures += check(tangent.size() == kTangentComponents,
                    "(i) PlaneStrain tangent rebuilt from empty to 36 fields");
  failures += check(manager.K.size() == kPoints * 16,
                    "(i) K span covers n * 16 after the PlaneStrain tangent "
                    "call (not n * 36)");
  const double anchors[3] = {lam + 2.0 * mu, lam, 2.0 * mu};
  const int anchor_indices[3] = {0, 1, 21};
  const int zz_index = 14;
  double worst_k = 0.0;
  bool antiplane_k_zero = true;
  for (int k = 0; k < kNz; ++k) {
    for (int j = 0; j < kNy; ++j) {
      for (int i = 0; i < kNx; ++i) {
        for (int c = 0; c < 3; ++c) {
          const double value = tangent[anchor_indices[c]].host(i, j, k);
          worst_k = std::max(worst_k, std::abs(value - anchors[c]) /
                                          std::max(1.0, std::abs(anchors[c])));
        }
        worst_k = std::max(
            worst_k,
            std::abs(tangent[zz_index].host(i, j, k) - (lam + 2.0 * mu)) /
                std::max(1.0, lam + 2.0 * mu));
        // (a, b) = (0, 4), (0, 5), (3, 5), (4, 0), (5, 5): every slot that
        // touches an anti-plane axis is zero, bitwise.
        antiplane_k_zero &= (tangent[4].host(i, j, k) == 0.0 &&
                             tangent[5].host(i, j, k) == 0.0 &&
                             tangent[23].host(i, j, k) == 0.0 &&
                             tangent[24].host(i, j, k) == 0.0 &&
                             tangent[35].host(i, j, k) == 0.0);
      }
    }
  }
  failures += check(worst_k <= kPlaneStrainTol,
                    "(i) PlaneStrain K[0]=K[14]=lam+2mu, K[1]=lam, K[21]=2mu "
                    "on all 24 voxels");
  failures += check(antiplane_k_zero,
                    "(i) every K entry touching the anti-plane axes is "
                    "EXACTLY zero");
  std::printf("      worst PlaneStrain K relative deviation = %.3e\n",
              worst_k);
  failures += gold::check("adapter.ps_K14_zz", tangent[zz_index].host(3, 2, 1),
                          lam + 2.0 * mu, kPlaneStrainTol);

  // The loud anti-plane refusals: xz and yz, each at its own voxel, each
  // caught and its message pinned. MGIS's PlaneStrain hypothesis has no slot
  // for them (permanent limitation, design note section 9).
  failures += expect_refusal(
      "non-zero anti-plane xz", "cannot express the anti-plane components",
      [&]() {
        auto bad = make_components("bad", ps_strain);
        bad[4].host(1, 2, 1) = 1.0e-6;
        auto out = make_components("out", [](int, int, int, int) {
          return 0.0;
        });
        law.stress(bad, out);
      });
  failures += expect_refusal(
      "non-zero anti-plane yz", "non-zero anti-plane strain", [&]() {
        auto bad = make_components("bad", ps_strain);
        bad[5].host(2, 0, 0) = 1.0e-6;
        auto out = make_components("out", [](int, int, int, int) {
          return 0.0;
        });
        law.stress(bad, out);
      });
  return failures;
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init; must be >= 5 (the four
 *             library paths).
 * \param argv The behaviour-library paths, in order: Elasticity, Norton,
 *             J2, ThermalConductivity (the tests/CMakeLists.txt contract).
 * \return 0 on success, 1 on a failed check, 2 on a usage error.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  if (argc < 5) {
    std::fprintf(stderr,
                 "usage: %s <Elasticity> <Norton> <J2> <ThermalConductivity>\n",
                 argv[0]);
    alouette::Runtime::finalize();
    return 2;
  }
  const std::string elasticity_lib = argv[1];
  const std::string norton_lib = argv[2];
  const std::string j2_lib = argv[3];
  const std::string conductivity_lib = argv[4];
  std::printf("sizeof(mgis::real) = %zu\n", sizeof(mgis::real));

  int failures = 0;
  failures += run_manager_and_conventions(elasticity_lib);
  failures += run_s0_discipline(norton_lib);
  failures += run_commit(norton_lib);
  failures += run_dt_scaling(norton_lib);
  failures += run_hypothesis_map(elasticity_lib, j2_lib);
  failures += run_refusals(elasticity_lib, norton_lib, conductivity_lib);
  failures += run_property_policy(conductivity_lib);
  failures += run_plane_strain(elasticity_lib);

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: mgis.adapter_contract: %d check(s) failed\n",
                 failures);
    alouette::Runtime::finalize();
    return 1;
  }
  std::printf("\nPASS: mgis.adapter_contract (the 1:1 manager, the measured "
              "conventions, the restart discipline, PlaneStrain, the "
              "refusals)\n");
  alouette::Runtime::finalize();
  return 0;
}
