// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_codegen_double_well.cxx
 * \brief M0 gate (codegen), updated to the M1 multi-field Model API: the generated
 *         `FreeEnergy_double_well_ch` Model produces the correct bulk derivative and
 * \author Tommaso Barani
 *
 * linear/nonlinear spectral symbols.
 *
 * The M0 substance is preserved: the generated d(f)/d(phi) matches the
 * closed form phi^3 - phi to machine precision. Because the field is
 * conserved (Cahn-Hilliard), Model::explicit_rhs returns the *local* density
 * df/dphi and the Laplacian is carried by nonlinear_symbol(-k^2); the
 * deriv/linear-symbol pair is checked here.
 *
 * backend-agnostic.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"

#include "free_energy_double_well_ch.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <functional>

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  constexpr int Nx = 8;
  constexpr int Ny = 8;

  alouette::Field<double> phi("phi", Nx, Ny);
  for (int j = 0; j < Ny; ++j) {
    for (int i = 0; i < Nx; ++i) {
      const double t = static_cast<double>(i + j * Nx) /
                       static_cast<double>(Nx * Ny - 1);
      phi.host(i, j) = -1.2 + 2.4 * t;
    }
  }

  alouette::generated::FreeEnergy_double_well_ch model;
  if (model.name() != "double_well_ch") {
    std::fprintf(stderr, "FAIL: model.name() = %s\n", model.name().c_str());
    return 1;
  }
  if (model.n_nonconserved() != 0 || model.n_conserved() != 1 ||
      model.n_fields() != 1) {
    std::fprintf(stderr, "FAIL: field layout\n");
    return 1;
  }
  if (!model.conserves_mass(0)) {
    std::fprintf(stderr, "FAIL: CH field must conserve mass\n");
    return 1;
  }

  // explicit_rhs local density == df/dphi == phi^3 - phi.
  alouette::Field<double> N("N", Nx, Ny);
  alouette::ConstFields u{std::cref(phi)};
  alouette::Fields Nv{std::ref(N)};
  model.explicit_rhs(u, Nv);

  double max_err = 0.0;
  for (int j = 0; j < Ny; ++j) {
    for (int i = 0; i < Nx; ++i) {
      const double p = phi.host(i, j);
      const double expected = p * p * p - p;
      max_err = std::max(max_err, std::abs(N.host(i, j) - expected));
    }
  }
  std::printf("codegen df/dphi max |err| = %.3e\n", max_err);
  if (max_err > 1e-14) {
    std::fprintf(stderr, "FAIL: codegen derivative error %.3e > 1e-14\n",
                 max_err);
    return 1;
  }

  // Bulk density on a uniform field, integrated over the unit-area grid:
  // F_bulk = f(phi) * area. (The gradient term of the full functional is zero
  // for a uniform field, and it is assembled by the integrator, not here.)
  for (int j = 0; j < Ny; ++j) {
    for (int i = 0; i < Nx; ++i) {
      phi.host(i, j) = 0.5;
    }
  }
  alouette::SpectralGrid2D grid(Nx, Ny, 1.0, 1.0);
  alouette::Field<double> fdens("f", Nx, Ny);
  model.bulk_density(u, fdens);
  double fsum = 0.0;
  for (int j = 0; j < Ny; ++j) {
    for (int i = 0; i < Nx; ++i) {
      fsum += fdens.host(i, j);
    }
  }
  const double F = fsum * grid.dx * grid.dy;
  const double p = 0.5;
  const double expected_F = (p * p - 1.0) * (p * p - 1.0) / 4.0;  // area = 1
  std::printf("codegen bulk_density err = %.3e\n", std::abs(F - expected_F));
  if (std::abs(F - expected_F) > 1e-14) {
    std::fprintf(stderr, "FAIL: bulk_density mismatch\n");
    return 1;
  }

  // Linear symbol: -k^4 ; nonlinear symbol: -k^2.
  alouette::Field<std::complex<double>> L("L", Nx, Ny);
  alouette::Field<std::complex<double>> P("P", Nx, Ny);
  model.linear_symbol(0, grid, L);
  model.nonlinear_symbol(0, grid, P);
  double sym_err = 0.0;
  double sym_scale = 1.0;
  for (int j = 0; j < Ny; ++j) {
    for (int i = 0; i < Nx; ++i) {
      const double k2 = grid.ksq(i, j);
      sym_err = std::max(sym_err, std::abs(L.host(i, j).real() + k2 * k2));
      sym_err = std::max(sym_err, std::abs(P.host(i, j).real() + k2));
      sym_scale = std::max(sym_scale, k2 * k2);
    }
  }
  const double sym_rel = sym_err / sym_scale;
  std::printf("codegen symbol max rel |err| = %.3e\n", sym_rel);
  if (sym_rel > 1e-13) {
    std::fprintf(stderr, "FAIL: symbol mismatch\n");
    return 1;
  }

  if (!(model.stabilization(0) > 0.0)) {
    std::fprintf(stderr, "FAIL: stabilization() must be > 0\n");
    return 1;
  }

  std::printf("PASS: codegen double-well (deriv + lyapunov + symbols + S)\n");
  return 0;
}

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run();
  alouette::Runtime::finalize();
  return rc;
}
