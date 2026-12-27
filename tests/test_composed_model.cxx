// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_composed_model.cxx
 * \brief Wave 2 checks for MaterialLaw, ComposedModel, FieldCapabilities, and recipes.
 * \author Tommaso Barani
 */

#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/PhysicsIdentity.h"
#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/equations/Recipes.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/physics/ComposedModel.h"
#include "alouette/physics/MaterialLaw.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "free_energy_gp_fixture.h"
#include "free_energy_gp_fixture_dref.h"
#include "free_energy_registry.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string& msg) {
  if (!condition) {
    throw std::runtime_error("test_composed_model failed: " + msg);
  }
}

void requireClose(double a, double b, double tol, const std::string& msg) {
  if (!(std::fabs(a - b) <= tol)) {
    throw std::runtime_error("test_composed_model mismatch in " + msg +
                             ": got " + std::to_string(a) + ", expected " +
                             std::to_string(b));
  }
}

void testMaterialLaw() {
  alouette::MoelansCubic h3;
  requireClose(h3.eval(0.5), 0.5, 1e-15, "h3(0.5)");
  requireClose(h3.deriv(0.0), 0.0, 1e-15, "h3'(0)");
  requireClose(h3.deriv(1.0), 0.0, 1e-15, "h3'(1)");

  alouette::MoelansQuintic h5;
  requireClose(h5.eval(0.5), 0.5, 1e-15, "h5(0.5)");
  requireClose(h5.deriv(0.5), 1.875, 1e-15, "h5'(0.5)");

  alouette::DoubleWell dw{2.0};
  requireClose(dw.eval(0.5), 2.0 * 0.0625, 1e-15, "DoubleWell(0.5)");
  requireClose(dw.deriv(0.5), 0.0, 1e-15, "DoubleWell'(0.5)");

  alouette::ParabolicPhase ph{0.3, 0.5, 0.1};
  const double mu = 0.2;
  requireClose(ph.cOfMu(mu), 0.3 + 0.5 * 0.2, 1e-15, "ParabolicPhase cOfMu");
  requireClose(ph.omegaOfMu(mu), 0.1 - 0.3 * 0.2 - 0.5 * 0.5 * 0.04, 1e-15,
                "ParabolicPhase omegaOfMu");

  alouette::Field<double> phi("phi", 8, 4, 1);
  alouette::Field<double> out("out", 8, 4, 1);
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 8; ++i) {
      phi.host(i, j) = static_cast<double>(i) / 7.0;
    }
  }
  alouette::InterpolatedProperty prop;
  prop.rule = alouette::MixtureRule::MoelansCubic;
  prop.val_a = 0.5;
  prop.val_b = 2.5;
  alouette::evaluateProperty(alouette::PropertyLaw(prop), phi, out);
  requireClose(out.host(0, 0), 0.5, 1e-15, "InterpolatedProperty at 0");
  requireClose(out.host(7, 0), 2.5, 1e-15, "InterpolatedProperty at 1");
}

void testThermalPhaseFieldParity(bool three_d) {
  const alouette::ThermalPhaseFieldParams tp{2.0, 0.5, 0.4, 1.2, 1.5,
                                             1.8, 0.03, 1.3, 0.2};
  alouette::ThermalPhaseField ref(tp);

  alouette::ComposedModel comp("composed_tpf");
  comp.addField("phi", false, tp.stabilization, tp.kappa);
  comp.addField("H", true, 0.0, 0.0);
  comp.addTerm(std::make_unique<alouette::AllenCahnTerm>(
      "phi", tp.L_phi, tp.kappa, tp.W, alouette::DoubleWellKind::ZeroOne));
  comp.addTerm(std::make_unique<alouette::LatentHeatSourceTerm>(
      "phi", "H", tp.cp, tp.latent, tp.melting, tp.L_phi,
      alouette::InterpKind::Cubic));
  comp.addTerm(std::make_unique<alouette::FluxTransportTerm>(
      "H", "phi", tp.alpha_alpha, tp.alpha_beta, alouette::InterpKind::Cubic,
      tp.cp, tp.latent));
  comp.finalize();

  require(comp.fieldName(0) == "phi" && comp.fieldName(1) == "H",
          "semantic field names");
  require(!alouette::physicsFingerprint(comp.physicsDefinition()).empty(),
          "canonical physics definition");

  const int nx = 16;
  const int ny = 16;
  const int nz = three_d ? 4 : 1;
  alouette::SpectralGrid grid =
      three_d ? alouette::SpectralGrid(nx, ny, nz, 2.0, 2.0, 1.0)
              : alouette::SpectralGrid(nx, ny, 2.0, 2.0);
  const double dt = 1e-3;
  alouette::StabilizedSemiImplicit s_ref(grid, ref, dt);
  alouette::StabilizedSemiImplicit s_cmp(grid, comp, dt);
  auto recipe = alouette::assembleSpectral(alouette::thermalPhaseField(tp));
  require(recipe->conservesMass(1), "source-free enthalpy is conserved");
  alouette::StabilizedSemiImplicit assembled(grid, *recipe, dt);

  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = i * grid.dx;
        const double y = j * grid.dy;
        const double z = three_d ? k * grid.dz : 0.0;
        const double p0 = 0.5 + 0.25 * std::sin(M_PI * x) * std::cos(M_PI * y) +
                          0.05 * std::cos(2.0 * M_PI * z);
        const double h0 = 1.3 + 0.2 * std::cos(M_PI * x) * std::sin(M_PI * y);
        s_ref.field(0).host(i, j, k) = p0;
        s_ref.field(1).host(i, j, k) = h0;
        s_cmp.field(0).host(i, j, k) = p0;
        s_cmp.field(1).host(i, j, k) = h0;
        assembled.field(0).host(i, j, k) = p0;
        assembled.field(1).host(i, j, k) = h0;
      }
    }
  }
  for (int n = 0; n < 5; ++n) {
    s_ref.step();
    s_cmp.step();
    assembled.step();
  }
  alouette::Field<double> temperature("temperature", nx, ny, nz);
  const alouette::ConstFields state{std::cref(assembled.field(0)), std::cref(assembled.field(1))};
  require(recipe->derivedField("T", state, temperature), "thermal recipe reports T");
  double sum = 0.0;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double phi = s_ref.field(0).host(i, j, k);
        const double enthalpy = s_ref.field(1).host(i, j, k);
        requireClose(assembled.field(0).host(i, j, k), phi, 1e-12, "recipe phi");
        requireClose(assembled.field(1).host(i, j, k), enthalpy, 1e-12, "recipe H");
        sum += assembled.field(1).host(i, j, k);
        const double h = phi * phi * (3.0 - 2.0 * phi);
        requireClose(temperature.host(i, j, k), (enthalpy + tp.latent * h) / tp.cp,
                     1e-12, "full-state temperature and latent sign");
        requireClose(s_cmp.field(0).host(i, j, k),
                      s_ref.field(0).host(i, j, k), 1e-12,
                      three_d ? "3D phi parity" : "2D phi parity");
        requireClose(s_cmp.field(1).host(i, j, k),
                      s_ref.field(1).host(i, j, k), 1e-12,
                      three_d ? "3D H parity" : "2D H parity");
      }
    }
  }
  requireClose(sum / (nx * ny * nz), 1.3, 1e-13, "source-free enthalpy balance");
}

/// \brief Check both pure phases against the SSI Fourier amplification and signed heating.
void testThermalRecipeSource() {
  const alouette::ThermalPhaseFieldParams tp{2.0, 0.5, 0.4, 1.2, 1.5,
                                             1.8, 0.03, 1.3, 0.2};
  constexpr double dt = 0.01;
  constexpr int n = 16;
  alouette::SpectralGrid grid(n, n, 2.0 * M_PI, 2.0 * M_PI);
  for (const double phase : {0.0, 1.0}) {
    const double source = phase == 0.0 ? -0.3 : 0.3;
    auto model = alouette::assembleSpectral(alouette::thermalPhaseField(tp, source));
    require(!model->conservesMass(1), "signed source drives enthalpy");
    alouette::StabilizedSemiImplicit solver(grid, *model, dt);
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        solver.field(0).host(i, j) = phase;
        solver.field(1).host(i, j) = 1.0 + 0.2 * std::cos(2 * i * grid.dx);
      }
    }
    solver.step();
    const double alpha = phase == 0.0 ? tp.alpha_beta : tp.alpha_alpha;
    const double split = 0.5 * (tp.alpha_alpha + tp.alpha_beta) / tp.cp;
    const double gain = 1.0 - 4.0 * dt * alpha / tp.cp / (1.0 + 4.0 * dt * split);
    double sum = 0.0;
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        requireClose(solver.field(0).host(i, j), phase, 1e-13, "pure phase invariant");
        const double expected = 1.0 + dt * source + 0.2 * gain * std::cos(2 * i * grid.dx);
        requireClose(solver.field(1).host(i, j), expected, 1e-12, "pure phase diffusion");
        sum += solver.field(1).host(i, j);
      }
    }
    requireClose(sum / (n * n), 1.0 + dt * source, 1e-13, "signed enthalpy balance");
  }
}

void testGrandPotentialUnequalChi441() {
  // 441-state non-uniform (phi, c) check with unequal susceptibilities.
  const double chi_a = 0.8;
  const double chi_b = 1.2;
  const double ca = 0.7;
  const double cb = 0.2;
  alouette::ComposedModel gp("composed_gp_unequal");
  gp.addField("phi", false, 0.0, 0.02);
  gp.addField("c", true, 0.0, 0.0);
  gp.addTerm(std::make_unique<alouette::GrandPotentialTerm>(
      "phi", "c",
      std::vector<alouette::ParabolicPhaseSpec>{{chi_a, ca, 0.0},
                                                {chi_b, cb, 0.3}},
      0.05, alouette::InterpKind::Cubic, 1.0, 0.02, -1.0, 1.0));
  gp.finalize();

  const int nx = 21;
  const int ny = 21;
  alouette::Field<double> phi("phi", nx, ny, 1);
  alouette::Field<double> c("c", nx, ny, 1);
  alouette::Field<double> mu("mu", nx, ny, 1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      phi.host(i, j) = static_cast<double>(i) / 20.0;
      c.host(i, j) = 0.1 + 0.8 * static_cast<double>(j) / 20.0;
    }
  }
  const alouette::ConstFields u{std::cref(phi), std::cref(c)};
  require(gp.derivedField("mu", u, mu), "derived mu");
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double ph = phi.host(i, j);
      const double h = ph * ph * (3.0 - 2.0 * ph);
      const double expected_mu =
          (c.host(i, j) - (h * ca + (1.0 - h) * cb)) /
          (h * chi_a + (1.0 - h) * chi_b);
      requireClose(mu.host(i, j), expected_mu, 1e-13, "441-state mu");
    }
  }
}

void testGrandPotentialRecipeKernelAndTransport() {
  alouette::GrandPotentialParams params{};
  params.alpha = {0.8, 0.7, 0.0};
  params.beta = {1.2, 0.2, 0.0};
  params.mu_eq = 0.1;
  params.mobility = 0.05;
  params.phi_mobility = 1.0;
  params.barrier_W = 1.0;
  params.kappa = 0.02;
  params.reference_diffusivity = -1.0;
  params.interpolation = alouette::GrandPotentialInterpolation::Cubic;
  constexpr double d_ref = 0.0625;

  auto model = alouette::assembleSpectral(alouette::grandPotential(params));
  alouette::generated::FreeEnergy_gp_fixture reference;
  alouette::generated::FreeEnergy_gp_fixture_dref override_reference;
  require(model->nFields() == 2 && model->fieldName(0) == "phi" &&
              model->fieldName(1) == "c",
          "GP recipe field layout");
  require(!model->conservesMass(0) && model->conservesMass(1),
          "GP phase is nonconserved and composition is closed");
  const auto& equations = model->resolvedSystem().equations();
  require(equations.size() == 2 && equations[1].density_groups.size() == 1,
          "GP resolved equation and density group counts");
  requireClose(equations[1].linear_coeff_k2, -d_ref, 1e-15,
               "GP constant-M implicit reference split");
  requireClose(equations[1].density_groups[0].k2_factor, -1.0, 1e-15,
               "GP constant-M nonlinear multiplier");

  auto explicit_params = params;
  explicit_params.reference_diffusivity = d_ref;
  auto explicit_model =
      alouette::assembleSpectral(alouette::grandPotential(explicit_params));
  requireClose(explicit_model->resolvedSystem().equations()[1].linear_coeff_k2,
               equations[1].linear_coeff_k2, 1e-15,
               "explicit reference override matches automatic reference");
  constexpr double override_d_ref = 0.5;
  auto override_params = params;
  override_params.reference_diffusivity = override_d_ref;
  auto override_model =
      alouette::assembleSpectral(alouette::grandPotential(override_params));
  requireClose(override_model->resolvedSystem().equations()[1].linear_coeff_k2,
               -override_d_ref, 1e-15, "different explicit reference override");

  // Independently vary phi and c over 441 states with unequal susceptibilities.
  // Comparing both executed RHS densities prevents a correct mu accessor from
  // hiding a wrong kernel. Recovering mu from n_c checks the executed split.
  constexpr int nx = 21;
  constexpr int ny = 21;
  alouette::Field<double> phi("phi", nx, ny, 1);
  alouette::Field<double> c("c", nx, ny, 1);
  alouette::Field<double> n_phi("n_phi", nx, ny, 1);
  alouette::Field<double> n_c("n_c", nx, ny, 1);
  alouette::Field<double> ref_phi("ref_phi", nx, ny, 1);
  alouette::Field<double> ref_c("ref_c", nx, ny, 1);
  alouette::Field<double> mu("mu", nx, ny, 1);
  alouette::Field<double> ref_mu("ref_mu", nx, ny, 1);
  alouette::Field<double> override_n_phi("override_n_phi", nx, ny, 1);
  alouette::Field<double> override_n_c("override_n_c", nx, ny, 1);
  alouette::Field<double> override_ref_n_phi("override_ref_n_phi", nx, ny, 1);
  alouette::Field<double> override_ref_n_c("override_ref_n_c", nx, ny, 1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      phi.host(i, j) = static_cast<double>(i) / 20.0;
      c.host(i, j) = 0.1 + 0.8 * static_cast<double>(j) / 20.0;
    }
  }
  const alouette::ConstFields u{std::cref(phi), std::cref(c)};
  alouette::Fields assembled_rhs{std::ref(n_phi), std::ref(n_c)};
  alouette::Fields reference_rhs{std::ref(ref_phi), std::ref(ref_c)};
  model->explicitRhs(u, assembled_rhs);
  reference.explicitRhs(u, reference_rhs);
  alouette::Fields override_rhs{std::ref(override_n_phi), std::ref(override_n_c)};
  alouette::Fields override_reference_rhs{
      std::ref(override_ref_n_phi), std::ref(override_ref_n_c)};
  override_model->explicitRhs(u, override_rhs);
  override_reference.explicitRhs(u, override_reference_rhs);
  require(model->derivedField("mu", u, mu), "GP recipe exports mu");
  require(reference.derivedField("mu", u, ref_mu),
          "generated GP reference exports mu");
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double p = phi.host(i, j);
      const double composition = c.host(i, j);
      const double expected_mu = reference.chemicalPotential(p, composition);
      const double kernel_mu =
          (n_c.host(i, j) + d_ref * composition) / params.mobility;
      requireClose(n_phi.host(i, j), ref_phi.host(i, j), 1e-12,
                   "441-state executed GP phase kernel");
      requireClose(n_c.host(i, j), ref_c.host(i, j), 1e-12,
                   "441-state executed GP composition kernel");
      requireClose(override_n_phi.host(i, j), override_ref_n_phi.host(i, j),
                   1e-12, "441-state explicit reference override phase kernel");
      requireClose(override_n_c.host(i, j), override_ref_n_c.host(i, j),
                   1e-12, "441-state explicit reference override composition kernel");
      const double override_kernel_mu =
          (override_n_c.host(i, j) + override_d_ref * composition) /
          params.mobility;
      requireClose(override_kernel_mu, expected_mu, 1e-12,
                   "441-state explicit reference override recovered mu");
      requireClose(kernel_mu, expected_mu, 1e-12,
                   "441-state mu recovered from executed composition density");
      requireClose(mu.host(i, j), expected_mu, 1e-12,
                   "441-state law-backed mu export");
      requireClose(ref_mu.host(i, j), expected_mu, 1e-12,
                   "generated mu export oracle");
    }
  }

  // Exercise the actual grouped SSI transport path against the independent
  // generated model, not only direct pointwise density calls.
  constexpr int n = 16;
  constexpr double dt = 1e-3;
  alouette::SpectralGrid grid(n, n, 2.0 * M_PI, 2.0 * M_PI);
  alouette::StabilizedSemiImplicit assembled(grid, *model, dt);
  alouette::StabilizedSemiImplicit generated(grid, reference, dt);
  alouette::StabilizedSemiImplicit overridden(grid, *override_model, dt);
  alouette::StabilizedSemiImplicit generated_override(grid, override_reference, dt);
  alouette::Field<double> initial_c("initial_c", n, n, 1);
  double mean_before = 0.0;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      const double x = (static_cast<double>(i) + 0.5) * grid.dx;
      const double y = (static_cast<double>(j) + 0.5) * grid.dy;
      const double p = 0.5 + 0.2 * std::sin(x) * std::cos(y);
      const double composition =
          0.45 + 0.1 * std::cos(x) + 0.05 * std::sin(y);
      assembled.field(0).host(i, j) = p;
      generated.field(0).host(i, j) = p;
      assembled.field(1).host(i, j) = composition;
      generated.field(1).host(i, j) = composition;
      overridden.field(0).host(i, j) = p;
      overridden.field(1).host(i, j) = composition;
      generated_override.field(0).host(i, j) = p;
      generated_override.field(1).host(i, j) = composition;
      initial_c.host(i, j) = composition;
      mean_before += composition;
    }
  }
  mean_before /= static_cast<double>(n * n);
  assembled.step();
  generated.step();
  overridden.step();
  generated_override.step();
  assembled.step();
  generated.step();
  overridden.step();
  generated_override.step();
  double mean_after = 0.0;
  double max_composition_change = 0.0;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      requireClose(assembled.field(0).host(i, j),
                   generated.field(0).host(i, j), 1e-11,
                   "two-step generated GP phase parity");
      requireClose(assembled.field(1).host(i, j),
                   generated.field(1).host(i, j), 1e-11,
                   "two-step generated GP transport parity");
      requireClose(overridden.field(0).host(i, j),
                   generated_override.field(0).host(i, j), 1e-11,
                   "explicit reference override phase parity");
      requireClose(overridden.field(1).host(i, j),
                   generated_override.field(1).host(i, j), 1e-11,
                   "explicit reference override transport parity");
      mean_after += assembled.field(1).host(i, j);
      max_composition_change =
          std::max(max_composition_change,
                   std::fabs(assembled.field(1).host(i, j) -
                             initial_c.host(i, j)));
    }
  }
  mean_after /= static_cast<double>(n * n);
  require(max_composition_change > 1e-10,
          "GP transport step actually changes composition");
  requireClose(mean_after, mean_before, 1e-12,
               "GP transport conserves composition mean");

  for (const double bad_chi : {0.0, -0.8}) {
    auto bad = params;
    bad.alpha.chi = bad_chi;
    bool rejected = false;
    try {
      auto invalid = alouette::assembleSpectral(alouette::grandPotential(bad));
      (void)invalid;
    } catch (const std::invalid_argument& error) {
      rejected = std::string(error.what()).find("chi") != std::string::npos;
    }
    require(rejected, "invalid GP susceptibility is rejected");
  }
}

void testGrandPotentialDuplicateCompositionRefusal() {
  alouette::GrandPotentialParams params{};
  params.alpha = {0.8, 0.7, 0.0};
  params.beta = {1.2, 0.2, 0.0};
  params.mobility = 0.05;
  params.barrier_W = 1.0;
  params.kappa = 0.02;
  params.reference_diffusivity = 0.0625;

  alouette::EquationSystem system("duplicate_gp_composition");
  system.addField("phi", alouette::FieldLayout::Nonconserved,
                  params.stabilization, params.kappa);
  system.addField("c", alouette::FieldLayout::Conserved);
  system.addBulkEnergy(alouette::grandPotentialParabolic(
      "gp", "phi", "c", {params.alpha, params.beta}, params.interpolation,
      params.mu_eq, alouette::ScalarRef(params.barrier_W)));
  system.addDerivedLaw("mu", "gp",
                       alouette::DerivedLawKind::GrandPotentialChemicalPotential);
  system.addEquation(alouette::Equation("phi")
                         .add(alouette::selfDiffusion(params.phi_mobility,
                                                     params.kappa))
                         .add((-alouette::grandPotentialPhase(
                             params.phi_mobility, "gp", "mu"))));
  system.addEquation(alouette::Equation("c")
                         .add(alouette::selfDiffusion(params.reference_diffusivity))
                         .add(alouette::grandPotentialComposition(
                             params.mobility, params.reference_diffusivity,
                             "gp", "mu"))
                         .add(alouette::grandPotentialComposition(
                             params.mobility, params.reference_diffusivity,
                             "gp", "mu")));

  bool rejected = false;
  try {
    (void)alouette::resolve(system);
  } catch (const std::invalid_argument& error) {
    rejected = std::string(error.what()).find(
                   "duplicate GP composition term for target 'c'") !=
               std::string::npos;
  }
  require(rejected, "duplicate GP composition terms are rejected per target");
}

void testGrandPotentialEnergyAndQuintic() {
  alouette::GrandPotentialParams params{};
  params.alpha = {0.8, 0.7, 0.17};
  params.beta = {1.2, 0.2, -0.08};
  params.mu_eq = 0.23;
  params.mobility = 0.05;
  params.phi_mobility = 1.3;
  params.barrier_W = 0.7;
  params.kappa = 0.02;
  params.reference_diffusivity = -1.0;
  const double d_ref =
      params.mobility / std::min(params.alpha.chi, params.beta.chi);
  constexpr int n_states = 5;
  constexpr double states[n_states][2] = {
      {0.0, 0.1}, {0.17, 0.83}, {0.5, 0.4}, {0.82, 0.72}, {1.0, 0.3}};

  for (const auto interpolation :
       {alouette::GrandPotentialInterpolation::Cubic,
        alouette::GrandPotentialInterpolation::Quintic}) {
    params.interpolation = interpolation;
    auto model = alouette::assembleSpectral(alouette::grandPotential(params));
    require(model->hasEnergy(), "GP diagnostic Helmholtz energy is available");
    alouette::Field<double> phi("phi", n_states, 1, 1);
    alouette::Field<double> c("c", n_states, 1, 1);
    alouette::Field<double> n_phi("n_phi", n_states, 1, 1);
    alouette::Field<double> n_c("n_c", n_states, 1, 1);
    alouette::Field<double> mu("mu", n_states, 1, 1);
    alouette::Field<double> energy("energy", n_states, 1, 1);
    for (int i = 0; i < n_states; ++i) {
      phi.host(i, 0) = states[i][0];
      c.host(i, 0) = states[i][1];
    }
    const alouette::ConstFields u{std::cref(phi), std::cref(c)};
    alouette::Fields rhs{std::ref(n_phi), std::ref(n_c)};
    model->explicitRhs(u, rhs);
    require(model->derivedField("mu", u, mu), "GP energy fixture exports mu");
    model->bulkDensity(u, energy);

    const bool quintic =
        interpolation == alouette::GrandPotentialInterpolation::Quintic;
    const std::string label = quintic ? "quintic" : "cubic";
    for (int i = 0; i < n_states; ++i) {
      const double p = states[i][0];
      const double composition = states[i][1];
      const double h = quintic
          ? p * p * p * (10.0 - 15.0 * p + 6.0 * p * p)
          : p * p * (3.0 - 2.0 * p);
      const double dh = quintic
          ? 30.0 * p * p * (1.0 - p) * (1.0 - p)
          : 6.0 * p * (1.0 - p);
      const double c_eq = h * params.alpha.c_eq +
                          (1.0 - h) * params.beta.c_eq;
      const double chi =
          h * params.alpha.chi + (1.0 - h) * params.beta.chi;
      const double expected_mu =
          params.mu_eq + (composition - c_eq) / chi;
      const double c_alpha =
          params.alpha.c_eq + params.alpha.chi * (expected_mu - params.mu_eq);
      const double c_beta =
          params.beta.c_eq + params.beta.chi * (expected_mu - params.mu_eq);
      const double dc_alpha = c_alpha - params.alpha.c_eq;
      const double dc_beta = c_beta - params.beta.c_eq;
      const double f_alpha = dc_alpha * dc_alpha / (2.0 * params.alpha.chi) +
                             params.mu_eq * c_alpha + params.alpha.offset;
      const double f_beta = dc_beta * dc_beta / (2.0 * params.beta.chi) +
                            params.mu_eq * c_beta + params.beta.offset;
      const double omega_alpha = f_alpha - expected_mu * c_alpha;
      const double omega_beta = f_beta - expected_mu * c_beta;
      const double g = p * p * (1.0 - p) * (1.0 - p);
      const double g_prime = 2.0 * p * (1.0 - p) * (1.0 - 2.0 * p);
      const double expected_phase =
          -params.phi_mobility *
          (params.barrier_W * g_prime + dh * (omega_alpha - omega_beta));
      const double expected_composition =
          params.mobility * expected_mu - d_ref * composition;
      const double expected_energy = params.barrier_W * g +
                                     h * f_alpha + (1.0 - h) * f_beta;
      requireClose(mu.host(i, 0), expected_mu, 1e-12,
                   label + " independent GP chemical potential");
      requireClose(n_phi.host(i, 0), expected_phase, 1e-12,
                   label + " independent GP phase density");
      requireClose(n_c.host(i, 0), expected_composition, 1e-12,
                   label + " independent GP composition density");
      requireClose(energy.host(i, 0), expected_energy, 1e-12,
                   label + " independent Helmholtz energy with offsets and mu_eq");
      if (i == 2) {
        // A uniform state makes the full functional an independent volume
        // integral of the same analytic bulk density, with zero gradient term.
        constexpr int energy_n = 2;
        alouette::SpectralGrid energy_grid(energy_n, energy_n,
                                           2.0 * M_PI, 2.0 * M_PI);
        alouette::StabilizedSemiImplicit energy_solver(energy_grid, *model, 1e-3);
        for (int j = 0; j < energy_n; ++j) {
          for (int ii = 0; ii < energy_n; ++ii) {
            energy_solver.field(0).host(ii, j) = p;
            energy_solver.field(1).host(ii, j) = composition;
          }
        }
        const double volume =
            energy_grid.Lx * energy_grid.Ly * energy_grid.Lz;
        requireClose(energy_solver.lyapunov(), expected_energy * volume, 1e-12,
                     label + " independent full Helmholtz functional");
      }
    }
  }
}

void testSelectiveAllocationAndFrozenField() {
  alouette::ComposedModel comp("selective_frozen");
  comp.addField("phi", false, 0.0, 0.02, /*frozen=*/true);
  comp.addField("H", true, 0.0, 0.0, /*frozen=*/false);
  comp.addTerm(std::make_unique<alouette::FluxTransportTerm>(
      "H", "phi", 2.0, 0.5, alouette::InterpKind::Cubic, 1.0, 0.0));
  comp.finalize();

  alouette::SpectralGrid grid(16, 16, 1.0, 1.0);
  alouette::StabilizedSemiImplicit solver(grid, comp, 1e-3);
  const auto report = solver.workloadReport();
  const std::size_t real = 16 * 16;
  // Only H allocates flux slabs (dim=2).
  require(report.flux_bytes == 2 * real * sizeof(double),
          "selective flux allocation bytes");

  for (int j = 0; j < 16; ++j) {
    for (int i = 0; i < 16; ++i) {
      solver.field(0).host(i, j) = 0.5 + 0.3 * std::sin(2.0 * M_PI * i / 16.0);
      solver.field(1).host(i, j) = 1.0 + 0.2 * std::cos(2.0 * M_PI * j / 16.0);
    }
  }
  const double frozen_before = solver.field(0).host(4, 3);
  const double h_before = solver.field(1).host(0, 0);
  solver.step();
  requireClose(solver.field(0).host(4, 3), frozen_before, 0.0,
                "frozen field unchanged");
  require(std::fabs(solver.field(1).host(0, 0) - h_before) > 1e-9,
          "evolving H updates");
}

}  // namespace

/**
 * \brief Entry point for Wave 2 composed-model and equation-recipe checks.
 * \param argc Argument count forwarded to Runtime::init.
 * \param argv Argument vector forwarded to Runtime::init.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 0;
  try {
    testMaterialLaw();
    testThermalPhaseFieldParity(false);
    testThermalRecipeSource();
    testThermalPhaseFieldParity(true);
    testGrandPotentialUnequalChi441();
    testGrandPotentialRecipeKernelAndTransport();
    testGrandPotentialDuplicateCompositionRefusal();
    testGrandPotentialEnergyAndQuintic();
    testSelectiveAllocationAndFrozenField();
    std::printf("PASS: test_composed_model\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
