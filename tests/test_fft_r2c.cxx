// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_fft_r2c.cxx
 * \brief Lane A gates for the Hermitian r2c half spectrum (docs/DESIGN_R2C.md):
 *        round trip, weighted Parseval, the Nyquist negative control, the
 *        c2c-vs-r2c agreement, the spectral derivative, odd Nx, and the
 *        distributed shape/Parseval invariants.
 * \author Tommaso Barani
 *
 * Run modes (argv[1]):
 *   * `roundtrip`   -- fft.r2c_roundtrip, np=1: 2D 64x64 and 3D 16x12x10,
 *                      round trip and weighted Parseval.
 *   * `nyquist`     -- fft.r2c_nyquist_control, np=1: the NEGATIVE control.
 *                      Doubling the Nyquist column must break Parseval by a
 *                      measurable amount, so the weight rule is load-bearing.
 *   * `vs_c2c`      -- fft.r2c_vs_c2c, np=1: the stored half spectrum equals
 *                      the truncated c2c spectrum, and both inverses agree.
 *   * `derivative`  -- fft.r2c_derivative, np=1: d/dx of sin(x) through the
 *                      r2c backend matches cos(x) to discretisation error.
 *   * `odd`         -- r2c.odd_nx_roundtrip, np=1: Nx=63 stores (Nx+1)/2=32
 *                      modes, no Nyquist column; round trip + weighted
 *                      Parseval.
 *   * `distributed` -- fft.r2c_np2 / fft.r2c_np4: per-rank outbox shape
 *                      (`Nx/2+1` on x, `outbox_low == inbox_low`, x low 0),
 *                      distributed round trip and distributed weighted
 *                      Parseval, on 2D 64x64 and 3D 32x12x4.
 *   * `input_preserved` -- fft.r2c_input_preserved, np=1: `forward` must not
 *                      modify the caller's real input. The r2c line grid
 *                      (Nx=2048, Ny=Nz=1) is the measured regression shape:
 *                      heFFTe's FFTW r2c executor rewrote all 2048 input
 *                      elements there, which the older gates could not see
 *                      because they compared against the array the transform
 *                      had already modified and none used Ny == Nz == 1. A
 *                      64x64 r2c case and the c2c line case guard the rest.
 *
 * The Parseval convention is the c2c one (pinned by fft.roundtrip): the
 * forward transform is unnormalised, the inverse carries the global
 * 1/(Nx*Ny*Nz), so `N * sum |x|^2 == sum_k w(k) |hat_k|^2` with weight 1 on
 * the self-conjugate set (kx = 0 and, for even Nx, kx = Nx/2) and weight 2
 * everywhere else. Never double the Nyquist column.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>

namespace {

// Round trip: measured at machine epsilon for both FFTW plans; the gate leaves
// an order of magnitude of headroom for the plan's summation order.
constexpr double kRoundTripTol = 1e-13;
// Weighted Parseval, same convention as fft.roundtrip (1e-13 there; the r2c
// half sum has strictly fewer terms, so the same headroom is ample).
constexpr double kParsevalTol = 1e-12;
// r2c stored spectrum vs the truncated c2c spectrum: measured ~1e-14
// (docs/DESIGN_R2C.md fact 7), gated at 1e-12.
constexpr double kSpectrumTol = 1e-12;
// Inverse round trips of the same real field through both backends.
constexpr double kBackendAgreementTol = 1e-13;
// Analytic periodic derivative, mirroring test_spectral_derivative.cxx.
constexpr double kDerivativeTol = 1e-10;
// The negative control must be detected: doubling the Nyquist column has to
// move the Parseval sum by far more than the correctness tolerance.
constexpr double kNyquistDetectTol = 1e-6;

constexpr double kTwoPi = 6.283185307179586476925286766559;

// Deterministic pseudo-random fill of this rank's slab.
void fill_random(alouette::Field<double>& f, unsigned long long seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        f.host(i, j, k) = dist(rng);
      }
    }
  }
}

// A smooth periodic real field sampled at GLOBAL indices, so a distributed
// fill is the same analytical field on every rank.
void fill_wave(alouette::Field<double>& f, const std::array<int, 3>& low,
               int Nx, int Ny, int Nz) {
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = kTwoPi * static_cast<double>(low[0] + i) / Nx;
        const double y = kTwoPi * static_cast<double>(low[1] + j) / Ny;
        const double z = kTwoPi * static_cast<double>(low[2] + k) / Nz;
        f.host(i, j, k) = 0.3 * std::sin(x) * std::cos(y) * std::sin(z) -
                          0.2 * std::cos(2.0 * x) + 0.1;
      }
    }
  }
}

// The Hermitian weight of a stored mode at global kx.
double hermite_weight(int gx, int Nx, bool double_nyquist) {
  const bool even = (Nx % 2 == 0);
  const int nyquist = Nx / 2;
  if (gx == 0) {
    return 1.0;
  }
  if (even && gx == nyquist) {
    return double_nyquist ? 2.0 : 1.0;
  }
  return 2.0;
}

// The stored-spectrum sum on this rank, weighted per the rule above.
double weighted_sum_local(const alouette::Field<std::complex<double>>& hat,
                          const alouette::FftBackend& fft, int Nx,
                          bool double_nyquist) {
  const std::array<int, 3> low = fft.outbox_low();
  const int nx = hat.extent(0);
  const int ny = hat.extent(1);
  const int nz = hat.extent(2);
  double sum = 0.0;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double w = hermite_weight(low[0] + i, Nx, double_nyquist);
        sum += w * std::norm(hat.host(i, j, k));
      }
    }
  }
  return sum;
}

// Global weighted sum (house rule 8: one MPI_Allreduce, never a per-rank sum).
double weighted_sum(const alouette::Field<std::complex<double>>& hat,
                    const alouette::FftBackend& fft, int Nx,
                    bool double_nyquist) {
  const double local = weighted_sum_local(hat, fft, Nx, double_nyquist);
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  return total;
}

double real_energy_local(const alouette::Field<double>& f) {
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  double sum = 0.0;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double v = f.host(i, j, k);
        sum += v * v;
      }
    }
  }
  return sum;
}

double real_energy(const alouette::Field<double>& f) {
  const double local = real_energy_local(f);
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  return total;
}

// Max |a - b| over this rank, then a global max. Both fields are this rank's
// local slab, so a mismatch on any rank fails everywhere.
double max_abs_diff(const alouette::Field<double>& a,
                    const alouette::Field<double>& b) {
  double local = 0.0;
  const int nx = a.extent(0);
  const int ny = a.extent(1);
  const int nz = a.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        local = std::max(local, std::abs(a.host(i, j, k) - b.host(i, j, k)));
      }
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_MAX,
                MPI_COMM_WORLD);
  return total;
}

double max_abs(const alouette::Field<double>& f) {
  double local = 0.0;
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        local = std::max(local, std::abs(f.host(i, j, k)));
      }
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_MAX,
                MPI_COMM_WORLD);
  return total;
}

int report(int rank, const char* gate, bool ok, const char* detail) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s: %s\n", gate, detail);
  } else if (rank == 0) {
    std::printf("  %-58s ok\n", detail);
  }
  return ok ? 0 : 1;
}

// One round-trip + weighted-Parseval leg over the r2c backend.
int roundtrip_case(int Nx, int Ny, int Nz, bool random_fill, int rank,
                   const char* label) {
  auto fft = alouette::make_heffte_backend_r2c(Nx, Ny, Nz,
                                               alouette::Runtime::mpi_comm());
  int failures = 0;
  const std::array<int, 3> in_low = fft->inbox_low();
  const std::array<int, 3> in_high = fft->inbox_high();
  const int nx = in_high[0] - in_low[0] + 1;
  const int ny = in_high[1] - in_low[1] + 1;
  const int nz = in_high[2] - in_low[2] + 1;

  const std::array<int, 3> out_high = fft->outbox_high();
  const int sx = out_high[0] - fft->outbox_low()[0] + 1;
  const int sy = out_high[1] - fft->outbox_low()[1] + 1;
  const int sz = out_high[2] - fft->outbox_low()[2] + 1;

  alouette::Field<double> in("in", nx, ny, nz);
  if (random_fill) {
    fill_random(in, 0xC0FFEEULL);
  } else {
    fill_wave(in, in_low, Nx, Ny, Nz);
  }
  alouette::Field<std::complex<double>> hat("hat", sx, sy, sz);
  alouette::Field<double> back("back", nx, ny, nz);

  fft->forward(in.data(), hat.data());
  fft->inverse(hat.data(), back.data());

  const double scale = std::max(max_abs(in), 1.0);
  const double err = max_abs_diff(in, back) / scale;
  std::printf("%s: round-trip rel err = %.3e\n", label, err);
  failures += report(rank, "r2c roundtrip", err <= kRoundTripTol,
                     "round trip at machine epsilon");

  const double ntot = static_cast<double>(Nx) * Ny * Nz;
  const double exact = ntot * real_energy(in);
  const double weighted = weighted_sum(hat, *fft, Nx, false);
  const double parseval_err =
      std::abs(weighted - exact) / std::max(exact, 1e-300);
  std::printf("%s: weighted Parseval rel err = %.3e\n", label, parseval_err);
  failures += report(rank, "r2c parseval", parseval_err <= kParsevalTol,
                     "weighted Parseval (Hermitian weights)");

  // The stored half must be strictly smaller than the real box.
  failures += report(rank, "r2c outbox", sx == Nx / 2 + 1,
                     "stored x extent is Nx/2+1");
  return failures;
}

// fft.r2c_roundtrip (np=1): 2D and a small 3D case, random real input.
int run_roundtrip(int rank) {
  int failures = 0;
  failures += roundtrip_case(64, 64, 1, true, rank, "2D 64x64");
  failures += roundtrip_case(16, 12, 10, true, rank, "3D 16x12x10");

  // np=1 only: the total outbox count is the global one.
  int np = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &np);
  if (np == 1) {
    auto fft = alouette::make_heffte_backend_r2c(64, 64, 1,
                                                 alouette::Runtime::mpi_comm());
    const bool ok = fft->size_outbox() == (64 / 2 + 1) * 64;
    failures += report(rank, "r2c outbox size", ok,
                       "size_outbox == (Nx/2+1)*Ny*Nz");
  }
  return failures;
}

// fft.r2c_nyquist_control (np=1): the negative control.
int run_nyquist_control(int rank) {
  constexpr int Nx = 64;
  constexpr int Ny = 64;
  auto fft = alouette::make_heffte_backend_r2c(Nx, Ny, 1,
                                               alouette::Runtime::mpi_comm());
  alouette::Field<double> in("in", Nx, Ny, 1);
  fill_random(in, 0xDEADBEEFULL);
  alouette::Field<std::complex<double>> hat("hat", Nx / 2 + 1, Ny, 1);
  fft->forward(in.data(), hat.data());

  const double exact = static_cast<double>(Nx) * Ny * real_energy(in);
  const double good = weighted_sum(hat, *fft, Nx, false);
  const double doubled = weighted_sum(hat, *fft, Nx, true);
  const double good_err = std::abs(good - exact) / std::max(exact, 1e-300);
  const double doubled_err =
      std::abs(doubled - exact) / std::max(exact, 1e-300);

  std::printf(
      "Nyquist control: correct rel err = %.3e, doubled rel err = %.3e\n",
      good_err, doubled_err);
  int failures = 0;
  failures += report(rank, "nyquist control", good_err <= kParsevalTol,
                     "the correct weighting passes");
  failures += report(rank, "nyquist control", doubled_err > kNyquistDetectTol,
                     "doubling the Nyquist column is detected");
  return failures;
}

// fft.r2c_vs_c2c (np=1): stored spectrum vs truncated c2c spectrum.
int run_vs_c2c(int rank) {
  constexpr int Nx = 32;
  constexpr int Ny = 16;
  constexpr int Nz = 8;
  auto c2c = alouette::make_heffte_backend_c2c(Nx, Ny, Nz,
                                               alouette::Runtime::mpi_comm());
  auto r2c = alouette::make_heffte_backend_r2c(Nx, Ny, Nz,
                                               alouette::Runtime::mpi_comm());
  alouette::Field<double> in("in", Nx, Ny, Nz);
  fill_random(in, 0x5EEDULL);

  alouette::Field<std::complex<double>> full("full", Nx, Ny, Nz);
  alouette::Field<std::complex<double>> half("half", Nx / 2 + 1, Ny, Nz);
  c2c->forward(in.data(), full.data());
  r2c->forward(in.data(), half.data());

  double diff = 0.0;
  double magnitude = 0.0;
  for (int k = 0; k < Nz; ++k) {
    for (int j = 0; j < Ny; ++j) {
      for (int i = 0; i <= Nx / 2; ++i) {
        diff = std::max(diff, std::abs(half.host(i, j, k) -
                                       full.host(i, j, k)));
        magnitude = std::max(magnitude, std::abs(full.host(i, j, k)));
      }
    }
  }
  std::printf("r2c vs c2c: max diff = %.3e (scale %.3e)\n", diff, magnitude);
  int failures = 0;
  failures += report(rank, "r2c vs c2c",
                     diff <= kSpectrumTol * std::max(magnitude, 1.0),
                     "stored half == truncated c2c spectrum");

  alouette::Field<double> back_c2c("back_c2c", Nx, Ny, Nz);
  alouette::Field<double> back_r2c("back_r2c", Nx, Ny, Nz);
  c2c->inverse(full.data(), back_c2c.data());
  r2c->inverse(half.data(), back_r2c.data());
  const double rt = max_abs_diff(back_c2c, back_r2c);
  std::printf("r2c vs c2c: inverse round trips differ by %.3e\n", rt);
  failures += report(rank, "r2c vs c2c", rt <= kBackendAgreementTol,
                     "inverse round trips agree");
  return failures;
}

// fft.r2c_derivative (np=1): d/dx sin(x) = cos(x), analytically periodic.
int run_derivative(int rank) {
  constexpr int Nx = 128;
  constexpr int Ny = 128;
  auto fft = alouette::make_heffte_backend_2d_r2c(Nx, Ny,
                                                  alouette::Runtime::mpi_comm());
  alouette::Field<double> phi("phi", Nx, Ny);
  for (int j = 0; j < Ny; ++j) {
    for (int i = 0; i < Nx; ++i) {
      const double x = (static_cast<double>(i) / Nx) * kTwoPi;
      phi.host(i, j) = std::sin(x);
    }
  }
  alouette::Field<std::complex<double>> hat("hat", Nx / 2 + 1, Ny, 1);
  fft->forward(phi.data(), hat.data());

  alouette::SpectralGrid2D grid(Nx, Ny, kTwoPi, kTwoPi);
  grid.apply_dx(hat);

  alouette::Field<double> dx("dx", Nx, Ny, 1);
  fft->inverse(hat.data(), dx.data());

  double max_err = 0.0;
  for (int j = 0; j < Ny; ++j) {
    for (int i = 0; i < Nx; ++i) {
      const double x = (static_cast<double>(i) / Nx) * kTwoPi;
      max_err = std::max(max_err, std::abs(dx.host(i, j) - std::cos(x)));
    }
  }
  std::printf("r2c spectral d/dx max |err| = %.3e\n", max_err);
  return report(rank, "r2c derivative", max_err <= kDerivativeTol,
                "spectral d/dx through the r2c backend");
}

// r2c.odd_nx_roundtrip (np=1): Nx = 63 stores (Nx+1)/2 = 32 modes, no Nyquist.
int run_odd(int rank) {
  constexpr int Nx = 63;
  constexpr int Ny = 32;
  auto fft = alouette::make_heffte_backend_2d_r2c(Nx, Ny,
                                                  alouette::Runtime::mpi_comm());
  const int sx = fft->outbox_high()[0] - fft->outbox_low()[0] + 1;
  int failures = report(rank, "r2c odd nx", sx == (Nx + 1) / 2,
                        "odd Nx stores (Nx+1)/2 modes");

  alouette::Field<double> in("in", Nx, Ny);
  fill_random(in, 0x0DDULL);
  alouette::Field<std::complex<double>> hat("hat", sx, Ny, 1);
  alouette::Field<double> back("back", Nx, Ny);
  fft->forward(in.data(), hat.data());
  fft->inverse(hat.data(), back.data());

  const double err = max_abs_diff(in, back) / std::max(max_abs(in), 1.0);
  std::printf("odd Nx: round-trip rel err = %.3e\n", err);
  failures += report(rank, "r2c odd nx", err <= kRoundTripTol,
                     "odd-Nx round trip at machine epsilon");

  const double exact = static_cast<double>(Nx) * Ny * real_energy(in);
  const double good = weighted_sum(hat, *fft, Nx, false);
  const double parseval_err =
      std::abs(good - exact) / std::max(exact, 1e-300);
  std::printf("odd Nx: weighted Parseval rel err = %.3e\n", parseval_err);
  failures += report(rank, "r2c odd nx", parseval_err <= kParsevalTol,
                     "odd-Nx weighted Parseval (weight 1 only at kx=0)");

  // The Nyquist flag is inert for odd Nx: no stored mode can match Nx/2.
  const double doubled = weighted_sum(hat, *fft, Nx, true);
  failures += report(rank, "r2c odd nx", std::abs(doubled - good) == 0.0,
                     "no Nyquist column exists for odd Nx");
  return failures;
}

// fft.r2c_np2 / fft.r2c_np4: distributed shape, round trip and Parseval.
int run_distributed(int rank) {
  int failures = 0;
  constexpr int Nx2 = 64;
  constexpr int Ny2 = 64;
  constexpr int Nx3 = 32;
  constexpr int Ny3 = 12;
  constexpr int Nz3 = 4;

  auto fft2 = alouette::make_heffte_backend_2d_r2c(
      Nx2, Ny2, alouette::Runtime::mpi_comm());
  auto fft3 = alouette::make_heffte_backend_r2c(
      Nx3, Ny3, Nz3, alouette::Runtime::mpi_comm());

  struct Case {
    alouette::FftBackend* fft;
    int Nx;
    int Ny;
    int Nz;
    const char* label;
  };
  const Case cases[2] = {{fft2.get(), Nx2, Ny2, 1, "2D 64x64"},
                         {fft3.get(), Nx3, Ny3, Nz3, "3D 32x12x4"}};

  for (const Case& c : cases) {
    const std::array<int, 3> in_low = c.fft->inbox_low();
    const std::array<int, 3> in_high = c.fft->inbox_high();
    const std::array<int, 3> out_low = c.fft->outbox_low();
    const std::array<int, 3> out_high = c.fft->outbox_high();
    const int nx = in_high[0] - in_low[0] + 1;
    const int ny = in_high[1] - in_low[1] + 1;
    const int nz = in_high[2] - in_low[2] + 1;
    const int sx = out_high[0] - out_low[0] + 1;
    const int sy = out_high[1] - out_low[1] + 1;
    const int sz = out_high[2] - out_low[2] + 1;

    const bool shape_ok = sx == c.Nx / 2 + 1 && out_low == in_low &&
                          out_low[0] == 0 && out_low[1] == in_low[1] &&
                          out_low[2] == in_low[2];
    if (rank == 0) {
      std::printf("%s rank shape: in (%d,%d,%d) out (%d,%d,%d) low x=%d\n",
                  c.label, nx, ny, nz, sx, sy, sz, out_low[0]);
    }
    failures += report(rank, "r2c distributed", shape_ok,
                       "per-rank outbox shape and low corner");

    alouette::Field<double> in("in", nx, ny, nz);
    fill_wave(in, in_low, c.Nx, c.Ny, c.Nz);
    alouette::Field<std::complex<double>> hat("hat", sx, sy, sz);
    alouette::Field<double> back("back", nx, ny, nz);
    c.fft->forward(in.data(), hat.data());
    c.fft->inverse(hat.data(), back.data());

    const double err = max_abs_diff(in, back) / std::max(max_abs(in), 1.0);
    std::printf("%s distributed round-trip rel err = %.3e\n", c.label, err);
    failures += report(rank, "r2c distributed", err <= kRoundTripTol,
                       "distributed round trip at machine epsilon");

    const double ntot =
        static_cast<double>(c.Nx) * c.Ny * c.Nz;
    const double exact = ntot * real_energy(in);
    const double weighted = weighted_sum(hat, *c.fft, c.Nx, false);
    const double parseval_err =
        std::abs(weighted - exact) / std::max(exact, 1e-300);
    std::printf("%s distributed weighted Parseval rel err = %.3e\n", c.label,
                parseval_err);
    failures += report(rank, "r2c distributed",
                       parseval_err <= kParsevalTol,
                       "distributed weighted Parseval");
  }
  return failures;
}

// fft.r2c_input_preserved (np=1): `forward` must not modify the caller's real
// input.
//
// WHY THIS GATE EXISTS. heFFTe's FFTW r2c executor writes into the real input
// buffer heFFTe hands it whenever no reshape stage intervenes -- exactly the
// single-pencil line case (np == 1, Ny == Nz == 1). Measured 2026-11-09 on a
// 2048x1x1 plan: all 2048 input elements were rewritten on every forward call,
// while the transform itself stayed exact. The older r2c gates could not see
// it: they compared the round trip against the array the transform had already
// rewritten, and none of them used a Ny == Nz == 1 grid. That contract
// violation is what made a solver reading live state after a forward (the
// fission-gas interface gate, an exactly stationary two-kink profile on a
// 2048x1x1 line) diverge. The backend now copies the reals into an internal
// scratch, so this gate is the durable pin: the caller's bytes must survive,
// AND the transform must be the transform of the ORIGINAL input (a clobbered
// input would make the round trip agree with the wrong reference).
//
// The c2c backend is checked on the same line grid as a guard: it has never
// clobbered its input (it embeds the reals into a complex scratch anyway), and
// this pins both kinds against the same contract.

// Number of doubles whose BYTES changed between `got` and `want`. memcmp, not
// `!=`: the contract is that forward reads its input, so even a signed zero
// must survive.
std::size_t count_changed_doubles(const double* got, const double* want,
                                  std::size_t count) {
  std::size_t changed = 0;
  for (std::size_t n = 0; n < count; ++n) {
    if (std::memcmp(got + n, want + n, sizeof(double)) != 0) {
      ++changed;
    }
  }
  return changed;
}

// One backend/grid leg of the input-preservation gate.
int input_preserved_case(alouette::FftKind kind, int Nx, int Ny, int Nz,
                         int rank, const char* label) {
  auto fft = alouette::make_heffte_backend(kind, Nx, Ny, Nz,
                                           alouette::Runtime::mpi_comm());
  const std::array<int, 3> in_low = fft->inbox_low();
  const std::array<int, 3> in_high = fft->inbox_high();
  const int nx = in_high[0] - in_low[0] + 1;
  const int ny = in_high[1] - in_low[1] + 1;
  const int nz = in_high[2] - in_low[2] + 1;
  const std::array<int, 3> out_low = fft->outbox_low();
  const std::array<int, 3> out_high = fft->outbox_high();
  const int sx = out_high[0] - out_low[0] + 1;
  const int sy = out_high[1] - out_low[1] + 1;
  const int sz = out_high[2] - out_low[2] + 1;

  alouette::Field<double> in("in", nx, ny, nz);
  fill_random(in, 0x9A11CEULL);
  // The reference copy, taken BEFORE the transform. Comparing against `in`
  // after the call is exactly the blind spot that hid the bug.
  alouette::Field<double> saved("saved", nx, ny, nz);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        saved.host(i, j, k) = in.host(i, j, k);
      }
    }
  }

  alouette::Field<std::complex<double>> hat("hat", sx, sy, sz);
  fft->forward(in.data(), hat.data());

  const std::size_t count = static_cast<std::size_t>(nx) * ny * nz;
  std::size_t changed_local = count_changed_doubles(in.data(), saved.data(), count);
  // The contract is per rank, so a change on ANY rank fails the gate: reduce
  // the worst count (house rule 8, one global reduction).
  unsigned long long changed_l = static_cast<unsigned long long>(changed_local);
  unsigned long long changed_g = 0;
  MPI_Allreduce(&changed_l, &changed_g, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                MPI_COMM_WORLD);

  char detail[160];
  std::snprintf(detail, sizeof(detail),
                "%s: %llu of %zu real input doubles changed by forward", label,
                changed_g, count);
  int failures = report(rank, "r2c input preserved", changed_g == 0, detail);

  // The transform must be the transform of the ORIGINAL input: invert and
  // compare against the pre-forward copy. With a clobbered input this leg
  // fails too, independently of the byte check above.
  alouette::Field<double> back("back", nx, ny, nz);
  fft->inverse(hat.data(), back.data());
  const double err = max_abs_diff(saved, back) / std::max(max_abs(saved), 1.0);
  std::snprintf(detail, sizeof(detail),
                "%s: round trip against the ORIGINAL input rel err = %.3e",
                label, err);
  failures += report(rank, "r2c input preserved", err <= kRoundTripTol, detail);
  return failures;
}

// fft.r2c_input_preserved: the line grid is the regression shape (Nx=2048,
// Ny=Nz=1, np=1); 64x64 is the ordinary 2D case; the c2c line case guards the
// other kind.
int run_input_preserved(int rank) {
  int failures = 0;
  failures += input_preserved_case(alouette::FftKind::R2C, 2048, 1, 1, rank,
                                   "r2c line 2048x1x1");
  failures += input_preserved_case(alouette::FftKind::R2C, 64, 64, 1, rank,
                                   "r2c 2D 64x64");
  failures += input_preserved_case(alouette::FftKind::C2C, 2048, 1, 1, rank,
                                   "c2c line 2048x1x1");
  return failures;
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init; argv[1] selects the mode.
 * \param argv Forwarded to alouette::Runtime::init; argv[1] selects the mode.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  int np = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  const std::string mode = (argc > 1) ? argv[1] : "roundtrip";
  if (rank == 0) {
    std::printf("r2c gate `%s` (np=%d)\n", mode.c_str(), np);
  }

  int failures = 0;
  if (mode == "roundtrip") {
    failures = run_roundtrip(rank);
  } else if (mode == "nyquist") {
    failures = run_nyquist_control(rank);
  } else if (mode == "vs_c2c") {
    failures = run_vs_c2c(rank);
  } else if (mode == "derivative") {
    failures = run_derivative(rank);
  } else if (mode == "odd") {
    failures = run_odd(rank);
  } else if (mode == "distributed") {
    failures = run_distributed(rank);
  } else if (mode == "input_preserved") {
    failures = run_input_preserved(rank);
  } else {
    if (rank == 0) {
      std::fprintf(stderr, "FAIL: unknown mode `%s`\n", mode.c_str());
    }
    failures = 1;
  }

  int total = 0;
  MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0 && total == 0) {
    std::printf("PASS: %s\n", mode.c_str());
  }
  alouette::Runtime::finalize();
  return total == 0 ? 0 : 1;
}
