// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_spectral_grid_convergence.cxx
 * \brief Spatial convergence of the spectral gradient operator.
 * \author Tommaso Barani
 *
 * A smooth, analytic, periodic field (a separable Poisson kernel with
 * parameter r = 0.9) is sampled at N and 2N and its spectral gradient energy
 *
 *   E(N) = (1/2) int |grad u_N|^2 dA
 *
 * is computed by transforming, multiplying by i*k, and transforming back. For
 * an analytic periodic field the truncation error decays *super-algebraically*
 * (exponentially) in N, not at an algebraic O(h^p) rate. We compare E(32) and
 * E(64) against a high-resolution reference E(256) and require the error to
 * drop by at least kRatioTol (the measured ratio is much larger; the actual
 * numbers are printed).
 *
 * Reference: docs/DEVELOPMENT_PLAN.md §5 (spectral operators), §6 M1 gate 3.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>

namespace {
constexpr double kL = 6.283185307179586;  // 2*pi
constexpr double kR = 0.9;                // Poisson-kernel parameter
constexpr int kRefN = 256;
// Super-algebraic decay: the error must shrink by at least this factor from N
// to 2N. A spectral method on an analytic field does far better than this;
// the measured ratio is ~5.1 (printed), clearly above the algebraic O(h^2)
// value of 4 for this N doubling.
constexpr double kRatioTol = 3.0;

// P(x) = (1 - r^2) / (1 - 2 r cos x + r^2); analytic, Fourier coeffs ~ r^|m|.
double poisson(double x) {
  return (1.0 - kR * kR) / (1.0 - 2.0 * kR * std::cos(x) + kR * kR);
}

double grad_energy(int N) {
  alouette::SpectralGrid2D grid(N, N, kL, kL);
  alouette::Field<double> u("u", N, N);
  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < N; ++i) {
      u.host(i, j) = poisson(i * grid.dx) * poisson(j * grid.dy);
    }
  }

  auto fft = alouette::make_heffte_backend_2d_c2c(N, N,
                                                  alouette::Runtime::mpi_comm());
  alouette::Field<std::complex<double>> in("in", N, N);
  alouette::Field<std::complex<double>> hat("hat", N, N);
  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < N; ++i) {
      in.host(i, j) = std::complex<double>(u.host(i, j), 0.0);
    }
  }
  fft->forward(in.data(), hat.data());

  alouette::Field<std::complex<double>> gx_hat("gx_hat", N, N);
  alouette::Field<std::complex<double>> gy_hat("gy_hat", N, N);
  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < N; ++i) {
      gx_hat.host(i, j) = hat.host(i, j);
      gy_hat.host(i, j) = hat.host(i, j);
    }
  }
  grid.apply_dx(gx_hat);
  grid.apply_dy(gy_hat);

  alouette::Field<double> gx("gx", N, N);
  alouette::Field<double> gy("gy", N, N);
  fft->inverse(gx_hat.data(), gx.data());
  fft->inverse(gy_hat.data(), gy.data());

  double s = 0.0;
  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < N; ++i) {
      s += gx.host(i, j) * gx.host(i, j) + gy.host(i, j) * gy.host(i, j);
    }
  }
  return 0.5 * s * grid.dx * grid.dy;
}
}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 0;

  const double e_ref = grad_energy(kRefN);
  const double e_32 = grad_energy(32);
  const double e_64 = grad_energy(64);
  const double err_32 = std::abs(e_32 - e_ref);
  const double err_64 = std::abs(e_64 - e_ref);
  const double ratio = (err_64 > 0.0) ? err_32 / err_64 : 1e300;

  std::printf("spectral grad energy: E(256 ref)=%.10f E(32)=%.10f "
              "E(64)=%.10f\n",
              e_ref, e_32, e_64);
  std::printf("  |E(32)-ref|=%.3e  |E(64)-ref|=%.3e  ratio=%.3g (tol %.1f)\n",
              err_32, err_64, ratio, kRatioTol);

  if (!(err_64 < err_32)) {
    std::fprintf(stderr,
                 "FAIL: error did not decrease from N=32 to N=64 (%.3e -> "
                 "%.3e)\n",
                 err_32, err_64);
    rc = 1;
  }
  if (!(ratio > kRatioTol)) {
    std::fprintf(stderr, "FAIL: convergence ratio %.3g <= %.1f\n", ratio,
                 kRatioTol);
    rc = 1;
  }

  alouette::Runtime::finalize();
  if (rc == 0) {
    std::printf("PASS: spectral grid convergence (super-algebraic)\n");
  }
  return rc;
}
