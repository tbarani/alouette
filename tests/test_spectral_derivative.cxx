// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_spectral_derivative.cxx
 * \brief M0 gate: spectral ∂x of sin(x) matches the analytic cos(x) to machine
 *         precision. The function is periodic on [0, 2π), so the test is exact.
 * \author Tommaso Barani
 *
 * backend-agnostic: everything goes through alouette::Runtime / alouette::Field.
 *
 * The test body lives in run(): all Field allocations are destroyed when it
 * returns, before Runtime::finalize().
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  constexpr int Nx = 128;
  constexpr int Ny = 128;
  constexpr double L = 2.0 * M_PI;  // so kx[1] = 1, conveniently
  constexpr double tol = 1e-10;

  alouette::Field<double> phi("phi", Nx, Ny);
  for (int j = 0; j < Ny; ++j) {
    for (int i = 0; i < Nx; ++i) {
      const double x = (static_cast<double>(i) / Nx) * L;
      phi.host(i, j) = std::sin(x);
    }
  }

  alouette::Field<std::complex<double>> in_cplx("in_cplx", Nx, Ny);
  alouette::Field<std::complex<double>> phi_hat("phi_hat", Nx, Ny);
  for (int j = 0; j < Ny; ++j) {
    for (int i = 0; i < Nx; ++i) {
      in_cplx.host(i, j) = std::complex<double>(phi.host(i, j), 0.0);
    }
  }

  auto fft = alouette::make_heffte_backend_2d_c2c(Nx, Ny,
                                                  alouette::Runtime::mpi_comm());
  fft->forward(in_cplx.data(), phi_hat.data());

  alouette::SpectralGrid2D grid(Nx, Ny, L, L);
  grid.apply_dx(phi_hat);

  alouette::Field<double> dx_phi("dx_phi", Nx, Ny);
  fft->inverse(phi_hat.data(), dx_phi.data());

  double max_err = 0.0;
  for (int j = 0; j < Ny; ++j) {
    for (int i = 0; i < Nx; ++i) {
      const double x = (static_cast<double>(i) / Nx) * L;
      const double expected = std::cos(x);
      max_err = std::max(max_err, std::abs(dx_phi.host(i, j) - expected));
    }
  }
  std::printf("spectral d/dx max |err| = %.3e\n", max_err);
  if (max_err > tol) {
    std::fprintf(stderr, "FAIL: spectral derivative error %.3e > %.3e\n",
                 max_err, tol);
    return 1;
  }

  std::printf("PASS: spectral derivative (tol %.3e)\n", tol);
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
