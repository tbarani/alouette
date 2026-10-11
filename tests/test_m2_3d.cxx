// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m2_3d.cxx
 * \brief M2 3D: the solver runs in 3D, and the 3D path is np-invariant.
 * \author Tommaso Barani
 *
 * The whole stack is dimension-agnostic: Field and SpectralGrid are 3D with
 * Nz = 1 as the 2D case, heFFTe's fft3d handles both, and the codegen emits
 * dimension-agnostic models. This test exercises the 3D branch:
 *
 *   1. 3D c2c FFT round-trip and Parseval;
 *   2. 3D Cahn-Hilliard conserves mass (a global reduction);
 *   3. np in {1,2,4} reproduce fixed np=1 anchors (mean, L2, Lyapunov).
 *
 * As in test_m2_np_invariance, the reference is FIXED anchors measured from the
 * np=1 path, not a second solver built from the same code -- a bug shared by
 * both would otherwise go undetected.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

constexpr int kN = 32;  // kN^3 grid
constexpr double kL = 16.0;
constexpr double kDt = 0.02;
constexpr int kSteps = 200;

// Deterministic, decomposition-independent IC.
double noise_at(int i, int j, int k) {
  std::uint32_t h = 0x9E3779B9u;
  h ^= static_cast<std::uint32_t>(i) * 0x85EBCA6Bu;
  h ^= static_cast<std::uint32_t>(j) * 0xC2B2AE35u;
  h ^= static_cast<std::uint32_t>(k) * 0x27D4EB2Fu;
  h *= 0x165667B1u;
  h ^= h >> 15;
  return -0.05 + 0.10 * (static_cast<double>(h & 0xFFFFFFu) / 16777216.0);
}

struct State {
  double mean{0.0};
  double l2{0.0};
  double moment{0.0};
  double energy{0.0};
};

State measure(const alouette::StabilizedSemiImplicit& s) {
  const alouette::Field<double>& phi = s.field(0);
  const int nx = phi.extent(0);
  const int ny = phi.extent(1);
  const int nz = phi.extent(2);
  const int x0 = s.local_x0();
  const int y0 = s.local_y0();
  const int z0 = s.local_z0();

  double l_sum = 0.0;
  double l_l2 = 0.0;
  double l_mom = 0.0;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double v = phi.host(i, j, k);
        l_sum += v;
        l_l2 += v * v;
        // Position-sensitive: catches a transposed or shifted slab.
        l_mom += v * std::sin(2.0 * M_PI *
                                  (static_cast<double>(x0 + i) +
                                   2.0 * static_cast<double>(y0 + j) +
                                   3.0 * static_cast<double>(z0 + k)) /
                                  static_cast<double>(kN) +
                              0.7);
      }
    }
  }
  State st;
  const double cells = static_cast<double>(kN) * kN * kN;
  MPI_Allreduce(&l_sum, &st.mean, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  st.mean /= cells;
  double l2 = 0.0;
  MPI_Allreduce(&l_l2, &l2, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  st.l2 = std::sqrt(l2 / cells);
  MPI_Allreduce(&l_mom, &st.moment, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  st.moment /= cells;
  st.energy = s.lyapunov();
  return st;
}

// 3D c2c round-trip and Parseval, straight through the backend.
int check_fft(int rank) {
  const int nx = kN, ny = kN, nz = kN;
  auto fft = alouette::make_heffte_backend_c2c(nx, ny, nz,
                                               alouette::Runtime::mpi_comm());
  const int lx = fft->inbox_high()[0] - fft->inbox_low()[0] + 1;
  const int ly = fft->inbox_high()[1] - fft->inbox_low()[1] + 1;
  const int lz = fft->inbox_high()[2] - fft->inbox_low()[2] + 1;
  const int x0 = fft->inbox_low()[0];
  const int y0 = fft->inbox_low()[1];
  const int z0 = fft->inbox_low()[2];

  alouette::Field<std::complex<double>> in("in", lx, ly, lz);
  alouette::Field<std::complex<double>> spec("spec", lx, ly, lz);
  for (int k = 0; k < lz; ++k) {
    for (int j = 0; j < ly; ++j) {
      for (int i = 0; i < lx; ++i) {
        const double x = 2.0 * M_PI * (x0 + i) / nx;
        const double y = 2.0 * M_PI * (y0 + j) / ny;
        const double z = 2.0 * M_PI * (z0 + k) / nz;
        in.host(i, j, k) =
            std::complex<double>(0.3 * std::sin(x) * std::cos(y) * std::sin(z) -
                                     0.2,
                                 0.0);
      }
    }
  }
  fft->forward(in.data(), spec.data());
  alouette::Field<double> back("back", lx, ly, lz);
  fft->inverse(spec.data(), back.data());

  double lerr = 0.0;
  double lu2 = 0.0;
  double lU2 = 0.0;
  for (int k = 0; k < lz; ++k) {
    for (int j = 0; j < ly; ++j) {
      for (int i = 0; i < lx; ++i) {
        lerr = std::max(lerr,
                        std::abs(back.host(i, j, k) - in.host(i, j, k).real()));
        lu2 += std::norm(in.host(i, j, k));
        lU2 += std::norm(spec.host(i, j, k));
      }
    }
  }
  double err = 0.0;
  double u2 = 0.0;
  double U2 = 0.0;
  MPI_Allreduce(&lerr, &err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(&lu2, &u2, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&lU2, &U2, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  const double ratio = U2 / (static_cast<double>(nx) * ny * nz * u2);
  if (rank == 0) {
    std::printf("3D FFT: roundtrip max err=%.3e  Parseval ratio=%.15g\n", err,
                ratio);
  }
  int bad = 0;
  if (err > 1e-12) ++bad;
  if (std::abs(ratio - 1.0) > 1e-12) ++bad;
  return bad;
}

}  // namespace

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  int failures = check_fft(rank);

  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid grid(kN, kN, kN, kL, kL, kL);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);

  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const int z0 = solver.local_z0();
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  const int nz = solver.field(0).extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        solver.field(0).host(i, j, k) = noise_at(x0 + i, y0 + j, z0 + k);
      }
    }
  }

  const State s0 = measure(solver);
  for (int n = 0; n < kSteps; ++n) {
    solver.step();
  }
  const State s1 = measure(solver);

  if (rank == 0) {
    std::printf("3D CH np=%d\n", np);
    std::printf("  start: mean=%.17g l2=%.17g F=%.17g\n", s0.mean, s0.l2,
                s0.energy);
    std::printf("  end:   mean=%.17g l2=%.17g moment=%.17g F=%.17g\n", s1.mean,
                s1.l2, s1.moment, s1.energy);
  }

  // Mass conservation: a global reduction, and the point of Cahn-Hilliard.
  if (std::abs(s1.mean - s0.mean) > 1e-12) {
    if (rank == 0) {
      std::fprintf(stderr, "FAIL: 3D CH mean drifted by %.3e\n",
                   std::abs(s1.mean - s0.mean));
    }
    ++failures;
  }
  // The functional must decay.
  if (!(s1.energy < s0.energy)) {
    if (rank == 0) {
      std::fprintf(stderr, "FAIL: 3D CH Lyapunov did not decrease\n");
    }
    ++failures;
  }

  // np-invariance against fixed np=1 anchors.
  struct Check {
    const char* name;
    double got;
    double want;
    double tol;
  };
  const Check checks[] = {
      {"mean", s1.mean, -2.0341352192190221e-04, 1e-14},
      {"l2", s1.l2, 2.5070819882313834e-03, 1e-12},
      {"moment", s1.moment, -9.5397019139950198e-09, 1e-12},
      {"energy", s1.energy, 1.0239953174168e+03, 1e-8},
  };
  for (const auto& c : checks) {
    const double err = std::abs(c.got - c.want);
    if (err > c.tol) {
      if (rank == 0) {
        std::fprintf(stderr,
                     "FAIL: np=%d 3D %s = %.17g, anchor %.17g (err %.3e)\n", np,
                     c.name, c.got, c.want, err);
      }
      ++failures;
    }
  }

  int total = 0;
  MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0 && total == 0) {
    std::printf("PASS: 3D CH (np=%d, mass conserved, F decayed, anchors "
                "reproduced)\n",
                np);
  }
  return total == 0 ? 0 : 1;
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
