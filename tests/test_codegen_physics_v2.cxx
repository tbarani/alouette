// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_codegen_physics_v2.cxx
 * \brief Wave 1 checks for Schema v2 codegen_physics.py outputs.
 * \author Tommaso Barani
 */

#include "alouette/core/Field.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/PhysicsIdentity.h"
#include "alouette/models/ThermalPhaseField.h"
#include "physics_fission_gas.h"
#include "physics_generic_jacobian.h"
#include "physics_thermal_phase_field.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string& msg) {
  if (!condition) {
    throw std::runtime_error("test_codegen_physics_v2 failed: " + msg);
  }
}

void require_close(double a, double b, double tol, const std::string& msg) {
  if (!(std::fabs(a - b) <= tol)) {
    throw std::runtime_error("test_codegen_physics_v2 mismatch in " + msg +
                             ": got " + std::to_string(a) + ", expected " +
                             std::to_string(b));
  }
}

void test_thermal_phase_field_v2() {
  alouette::Parameters p{
      {"alpha_alpha", 2.0}, {"alpha_beta", 0.5}, {"S_L", 0.4},
      {"T_m", 1.2},         {"cp", 1.5},         {"W", 1.8},
      {"kappa", 0.03},      {"L_phi", 1.3},      {"S", 0.2},
  };
  alouette::generated::Physics_thermal_phase_field gen(p);
  alouette::ThermalPhaseField ref({2.0, 0.5, 0.4, 1.2, 1.5, 1.8, 0.03, 1.3, 0.2});

  require(gen.n_nonconserved() == 1 && gen.n_conserved() == 1, "layout");
  require(gen.needs_gradients(), "needs_gradients");
  require(gen.has_flux(1) && !gen.has_flux(0), "has_flux");
  require_close(gen.gradient_coeff(0), 0.03, 1e-15, "runtime kappa");
  require_close(gen.stabilization(0), 0.2, 1e-15, "runtime S");

  alouette::Parameters p2 = p;
  p2.set("W", 3.6);
  alouette::generated::Physics_thermal_phase_field gen2(p2);
  const std::string fp1 = alouette::physics_fingerprint(gen.physics_definition());
  const std::string fp2 = alouette::physics_fingerprint(gen2.physics_definition());
  require(!fp1.empty() && !fp2.empty() && fp1 != fp2,
          "runtime parameter updates physics_fingerprint");

  alouette::Field<double> phi("phi", 8, 4, 1);
  alouette::Field<double> H("H", 8, 4, 1);
  alouette::Field<double> out_g("out_g", 8, 4, 1);
  alouette::Field<double> out_r("out_r", 8, 4, 1);
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 8; ++i) {
      const double ph = 0.1 + 0.1 * i;
      const double hval = 1.0 + 0.05 * j - 0.1 * ph;
      phi.host(i, j) = ph;
      H.host(i, j) = hval;
    }
  }
  const alouette::ConstFields u{std::cref(phi), std::cref(H)};
  gen.bulk_density(u, out_g);
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 8; ++i) {
      const double ph = phi.host(i, j);
      const double temp = ref.temperature(H.host(i, j), ph);
      require_close(out_g.host(i, j), ref.free_energy(ph, temp), 1e-13,
                    "bulk_density matches full Helmholtz");
    }
  }
  require(gen.derived_field("T", u, out_g), "derived T");
  require(ref.derived_field("T", u, out_r), "ref derived T");
  require_close(out_g.host(3, 2), out_r.host(3, 2), 1e-13, "T match");
  require(gen.derived_field("alpha", u, out_g), "derived alpha");
  require(ref.derived_field("alpha", u, out_r), "ref derived alpha");
  require_close(out_g.host(3, 2), out_r.host(3, 2), 1e-13, "alpha match");

  alouette::Field<double> gx0("gx0", 8, 4, 1), gy0("gy0", 8, 4, 1);
  alouette::Field<double> gx1("gx1", 8, 4, 1), gy1("gy1", 8, 4, 1);
  alouette::Field<double> l0("l0", 8, 4, 1), l1("l1", 8, 4, 1);
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 8; ++i) {
      gx0.host(i, j) = 0.2 * (i + 1);
      gy0.host(i, j) = -0.1 * (j + 1);
      gx1.host(i, j) = 0.3 * (j + 1);
      gy1.host(i, j) = 0.15 * (i + 1);
      l0.host(i, j) = -0.4 + 0.05 * i;
      l1.host(i, j) = 0.25 - 0.03 * j;
    }
  }
  alouette::FieldDerivatives derivs;
  derivs.n_fields = 2;
  derivs.dim = 2;
  derivs.grad = {std::cref(gx0), std::cref(gy0), std::cref(gx1), std::cref(gy1)};
  derivs.lap = {std::cref(l0), std::cref(l1)};

  alouette::Field<double> rg0("rg0", 8, 4, 1), rg1("rg1", 8, 4, 1);
  alouette::Field<double> rr0("rr0", 8, 4, 1), rr1("rr1", 8, 4, 1);
  alouette::Fields rhs_g{std::ref(rg0), std::ref(rg1)};
  alouette::Fields rhs_r{std::ref(rr0), std::ref(rr1)};
  gen.explicit_rhs(u, derivs, rhs_g);
  ref.explicit_rhs(u, derivs, rhs_r);
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 8; ++i) {
      require_close(rg0.host(i, j), rr0.host(i, j), 1e-12, "explicit_rhs phi");
      require_close(rg1.host(i, j), rr1.host(i, j), 1e-12, "explicit_rhs H");
    }
  }

  alouette::Field<double> jg0("jg0", 8, 4, 1), jg1("jg1", 8, 4, 1);
  alouette::Field<double> jg2("jg2", 8, 4, 1), jg3("jg3", 8, 4, 1);
  alouette::Field<double> jr0("jr0", 8, 4, 1), jr1("jr1", 8, 4, 1);
  alouette::Field<double> jr2("jr2", 8, 4, 1), jr3("jr3", 8, 4, 1);
  alouette::Fields flux_g{std::ref(jg0), std::ref(jg1), std::ref(jg2), std::ref(jg3)};
  alouette::Fields flux_r{std::ref(jr0), std::ref(jr1), std::ref(jr2), std::ref(jr3)};
  gen.flux_density(u, derivs, flux_g);
  ref.flux_density(u, derivs, flux_r);
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 8; ++i) {
      require_close(jg2.host(i, j), jr2.host(i, j), 1e-12, "flux H_x");
      require_close(jg3.host(i, j), jr3.host(i, j), 1e-12, "flux H_y");
    }
  }
}

void test_fission_gas_n3_v2() {
  alouette::generated::Physics_fission_gas fg;
  require(fg.n_nonconserved() == 3, "N=3 order parameters");
  require(fg.n_conserved() == 1, "1 conserved composition");
  require(fg.needs_gradients(), "variable mobility needs_gradients");

  alouette::Field<double> e0("e0", 4, 4, 1);
  alouette::Field<double> e1("e1", 4, 4, 1);
  alouette::Field<double> e2("e2", 4, 4, 1);
  alouette::Field<double> c("c", 4, 4, 1);
  alouette::Field<double> mu("mu", 4, 4, 1);
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 4; ++i) {
      e0.host(i, j) = 0.6;
      e1.host(i, j) = 0.3;
      e2.host(i, j) = 0.1;
      c.host(i, j) = 0.35;
    }
  }
  const alouette::ConstFields u{std::cref(e0), std::cref(e1), std::cref(e2),
                                std::cref(c)};
  require(fg.derived_field("mu_per_defect", u, mu), "derived mu_per_defect");
  require(std::isfinite(mu.host(0, 0)), "mu finite");
  require(fg.derived_field("h", u, mu), "derived h");
  const double expected_h = (0.6 * 0.6) / (0.6 * 0.6 + 0.3 * 0.3 + 0.1 * 0.1);
  require_close(mu.host(0, 0), expected_h, 1e-13, "N=3 switching h");
}

void test_generic_jacobian_v2() {
  namespace j = alouette::generated::generic_jacobian;
  const auto q = j::evaluate_law(0.5, 0.2, j::Params{2.0, 4.0});
  require_close(q.mob, 2.5, 1e-14, "mob");
  require_close(q.mob_phi, 2.0, 1e-14, "mob_phi");
  require_close(q.source, 0.8, 1e-14, "source");
  require_close(q.source_phi, 0.0, 1e-14, "source_phi");
  require_close(q.source_u, -1.0, 1e-14, "source_u");
  require_close(j::harmonic(2.0, 6.0), 3.0, 1e-14, "harmonic(2,6)");
  require_close(j::harmonic_direction(2.0, 6.0, 1.0, 0.0), 9.0 / 8.0, 1e-14,
                "harmonic_direction");
}

}  // namespace

/**
 * \brief Entry point for Wave 1 Schema v2 codegen checks.
 * \param argc Argument count forwarded to Runtime::init.
 * \param argv Argument vector forwarded to Runtime::init.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 0;
  try {
    test_thermal_phase_field_v2();
    test_fission_gas_n3_v2();
    test_generic_jacobian_v2();
    std::printf("PASS: test_codegen_physics_v2\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
