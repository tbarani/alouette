// SPDX-License-Identifier: GPL-3.0-or-later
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

void require_close(double a, double b, double tol, const std::string& msg) {
  if (!(std::fabs(a - b) <= tol)) {
    throw std::runtime_error("test_composed_model mismatch in " + msg +
                             ": got " + std::to_string(a) + ", expected " +
                             std::to_string(b));
  }
}

void test_material_law() {
  alouette::MoelansCubic h3;
  require_close(h3.eval(0.5), 0.5, 1e-15, "h3(0.5)");
  require_close(h3.deriv(0.0), 0.0, 1e-15, "h3'(0)");
  require_close(h3.deriv(1.0), 0.0, 1e-15, "h3'(1)");

  alouette::MoelansQuintic h5;
  require_close(h5.eval(0.5), 0.5, 1e-15, "h5(0.5)");
  require_close(h5.deriv(0.5), 1.875, 1e-15, "h5'(0.5)");

  alouette::DoubleWell dw{2.0};
  require_close(dw.eval(0.5), 2.0 * 0.0625, 1e-15, "DoubleWell(0.5)");
  require_close(dw.deriv(0.5), 0.0, 1e-15, "DoubleWell'(0.5)");

  alouette::ParabolicPhase ph{0.3, 0.5, 0.1};
  const double mu = 0.2;
  require_close(ph.c_of_mu(mu), 0.3 + 0.5 * 0.2, 1e-15, "ParabolicPhase c_of_mu");
  require_close(ph.omega_of_mu(mu), 0.1 - 0.3 * 0.2 - 0.5 * 0.5 * 0.04, 1e-15,
                "ParabolicPhase omega_of_mu");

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
  alouette::evaluate_property(alouette::PropertyLaw(prop), phi, out);
  require_close(out.host(0, 0), 0.5, 1e-15, "InterpolatedProperty at 0");
  require_close(out.host(7, 0), 2.5, 1e-15, "InterpolatedProperty at 1");
}

void test_thermal_phase_field_parity(bool three_d) {
  const alouette::ThermalPhaseFieldParams tp{2.0, 0.5, 0.4, 1.2, 1.5,
                                             1.8, 0.03, 1.3, 0.2};
  alouette::ThermalPhaseField ref(tp);

  alouette::ComposedModel comp("composed_tpf");
  comp.add_field("phi", false, tp.stabilization, tp.kappa);
  comp.add_field("H", true, 0.0, 0.0);
  comp.add_term(std::make_unique<alouette::AllenCahnTerm>(
      "phi", tp.L_phi, tp.kappa, tp.W, alouette::DoubleWellKind::ZeroOne));
  comp.add_term(std::make_unique<alouette::LatentHeatSourceTerm>(
      "phi", "H", tp.cp, tp.latent, tp.melting, tp.L_phi,
      alouette::InterpKind::Cubic));
  comp.add_term(std::make_unique<alouette::FluxTransportTerm>(
      "H", "phi", tp.alpha_alpha, tp.alpha_beta, alouette::InterpKind::Cubic,
      tp.cp, tp.latent));
  comp.finalize();

  require(comp.field_name(0) == "phi" && comp.field_name(1) == "H",
          "semantic field names");
  require(!alouette::physics_fingerprint(comp.physics_definition()).empty(),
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
      }
    }
  }
  for (int n = 0; n < 5; ++n) {
    s_ref.step();
    s_cmp.step();
  }
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        require_close(s_cmp.field(0).host(i, j, k),
                      s_ref.field(0).host(i, j, k), 1e-12,
                      three_d ? "3D phi parity" : "2D phi parity");
        require_close(s_cmp.field(1).host(i, j, k),
                      s_ref.field(1).host(i, j, k), 1e-12,
                      three_d ? "3D H parity" : "2D H parity");
      }
    }
  }
}

void test_grand_potential_unequal_chi_441() {
  // 441-state non-uniform (phi, c) check with unequal susceptibilities.
  const double chi_a = 0.8;
  const double chi_b = 1.2;
  const double ca = 0.7;
  const double cb = 0.2;
  alouette::ComposedModel gp("composed_gp_unequal");
  gp.add_field("phi", false, 0.0, 0.02);
  gp.add_field("c", true, 0.0, 0.0);
  gp.add_term(std::make_unique<alouette::GrandPotentialTerm>(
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
  require(gp.derived_field("mu", u, mu), "derived mu");
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double ph = phi.host(i, j);
      const double h = ph * ph * (3.0 - 2.0 * ph);
      const double expected_mu =
          (c.host(i, j) - (h * ca + (1.0 - h) * cb)) /
          (h * chi_a + (1.0 - h) * chi_b);
      require_close(mu.host(i, j), expected_mu, 1e-13, "441-state mu");
    }
  }
}

void test_selective_allocation_and_frozen_field() {
  alouette::ComposedModel comp("selective_frozen");
  comp.add_field("phi", false, 0.0, 0.02, /*frozen=*/true);
  comp.add_field("H", true, 0.0, 0.0, /*frozen=*/false);
  comp.add_term(std::make_unique<alouette::FluxTransportTerm>(
      "H", "phi", 2.0, 0.5, alouette::InterpKind::Cubic, 1.0, 0.0));
  comp.finalize();

  alouette::SpectralGrid grid(16, 16, 1.0, 1.0);
  alouette::StabilizedSemiImplicit solver(grid, comp, 1e-3);
  const auto report = solver.workload_report();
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
  require_close(solver.field(0).host(4, 3), frozen_before, 0.0,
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
    test_material_law();
    test_thermal_phase_field_parity(false);
    test_thermal_phase_field_parity(true);
    test_grand_potential_unequal_chi_441();
    test_selective_allocation_and_frozen_field();
    std::printf("PASS: test_composed_model\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
