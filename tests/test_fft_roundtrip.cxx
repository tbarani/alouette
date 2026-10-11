// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_fft_roundtrip.cxx
 * \brief M0 gate: round-trip identity < 1e-13 and Parseval's identity < 1e-13.
 * \author Tommaso Barani
 *
 * backend-agnostic: everything goes through alouette::Runtime / alouette::Field.
 * Single-rank; ctest runs this without mpirun.
 *
 * The test body lives in run(): all Field allocations are destroyed when it
 * returns, before Runtime::finalize().
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/fft/FftBackend.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  constexpr int Nx = 64;
  constexpr int Ny = 64;
  constexpr double tol = 1e-13;

  alouette::Field<double> phi("phi", Nx, Ny);

  // Deterministic pseudo-random fill (host loop: no threading surprises).
  std::mt19937_64 rng(0xC0FFEEULL);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  for (int j = 0; j < Ny; ++j) {
    for (int i = 0; i < Nx; ++i) {
      phi.host(i, j) = dist(rng);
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
  assert(fft->size_inbox() == Nx * Ny);
  assert(fft->size_outbox() == Nx * Ny);

  // Forward: real (embedded complex) -> spectral.
  fft->forward(in_cplx.data(), phi_hat.data());

  // Inverse: spectral -> real, with 1/N applied.
  alouette::Field<double> phi_back("phi_back", Nx, Ny);
  fft->inverse(phi_hat.data(), phi_back.data());

  double max_err = 0.0;
  for (int j = 0; j < Ny; ++j) {
    for (int i = 0; i < Nx; ++i) {
      max_err = std::max(max_err,
                         std::abs(phi_back.host(i, j) - phi.host(i, j)));
    }
  }
  std::printf("round-trip max |err| = %.3e\n", max_err);
  if (max_err > tol) {
    std::fprintf(stderr, "FAIL: round-trip error %.3e > %.3e\n", max_err, tol);
    return 1;
  }

  // Parseval: sum |phi|^2 == (1/N) sum |phi_hat|^2.
  double sum_real2 = 0.0;
  for (int j = 0; j < Ny; ++j) {
    for (int i = 0; i < Nx; ++i) {
      sum_real2 += phi.host(i, j) * phi.host(i, j);
    }
  }
  double sum_hat2 = 0.0;
  for (int j = 0; j < Ny; ++j) {
    for (int i = 0; i < Nx; ++i) {
      const std::complex<double> v = phi_hat.host(i, j);
      sum_hat2 += v.real() * v.real() + v.imag() * v.imag();
    }
  }
  const double norm_hat2 = sum_hat2 / static_cast<double>(Nx * Ny);
  const double parseval_err =
      std::abs(sum_real2 - norm_hat2) / std::max(sum_real2, 1e-30);
  std::printf("Parseval rel err = %.3e\n", parseval_err);
  if (parseval_err > tol) {
    std::fprintf(stderr, "FAIL: Parseval error %.3e > %.3e\n", parseval_err,
                 tol);
    return 1;
  }

  std::printf("PASS: round-trip + Parseval (tol %.3e)\n", tol);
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
