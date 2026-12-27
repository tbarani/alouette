// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_composed_model.cxx
 * \brief Wave 2 checks for MaterialLaw, ComposedModel, and FieldCapabilities.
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
#include "free_energy_registry.h"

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
 * \brief Entry point for Wave 2 ComposedModel and MaterialLaw checks.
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
    testSelectiveAllocationAndFrozenField();
    std::printf("PASS: test_composed_model\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
