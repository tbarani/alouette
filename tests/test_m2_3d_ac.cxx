// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m2_3d_ac.cxx
 * \brief M2 3D Allen-Cahn: a spherical grain shrinks by curvature.
 * \author Tommaso Barani
 *
 * The 3D analogue of tests/test_ac_grain_shrinkage.cxx. For a non-conserved
 * order parameter the interface velocity is v = -M*kappa*K, where K is the
 * total (mean) curvature. For a sphere K = 2/R, so
 *
 *     dR/dt = -2*M*kappa/R   =>   R^2(t) = R0^2 - 4*M*kappa*t
 *
 * i.e. the 3D slope is TWICE the 2D circle slope (-2*M*kappa). That factor of
 * two is the whole point of this test: it distinguishes genuine 3D curvature
 * from a 2D solver with a third index bolted on.
 *
 * Resolution note: the interface width is W = sqrt(8*kappa/3) and the 3D grid
 * has to be small enough to run, so R0/W is lower here than in the 2D gate and
 * the slope tolerance is correspondingly looser. The measured value is printed.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_grain_growth.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "gold.h"
#include <vector>

namespace {

constexpr int kN = 48;
constexpr double kL = 16.0;
constexpr double kR0 = 4.0;
constexpr double kW = 1.632993161855452;  // sqrt(8 kappa / 3), kappa = 1
constexpr double kDt = 0.01;
// R^2 slope for a sphere: -4 M kappa (M = kappa = 1).
constexpr double kExpectedSlope = -4.0;
// The grid here is coarser than the 2D gate's (R0/W ~ 2.5 vs ~3.7), so the
// discretisation error on the slope is larger.
constexpr double kSlopeTol = 0.15;

// Volume-equivalent radius of the phi0 > 1/2 region.
double grain_radius(const alouette::Field<double>& f, const alouette::SpectralGrid& g,
                    double& volume_out) {
  double lv = 0.0;
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        if (f.host(i, j, k) > 0.5) {
          lv += g.dx * g.dy * g.dz;
        }
      }
    }
  }
  double v = 0.0;
  MPI_Allreduce(&lv, &v, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  volume_out = v;
  return std::cbrt(3.0 * v / (4.0 * M_PI));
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

  alouette::generated::FreeEnergy_grain_growth model;
  alouette::SpectralGrid grid(kN, kN, kN, kL, kL, kL);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);

  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const int z0 = solver.local_z0();
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  const int nz = solver.field(0).extent(2);
  const double cx = 0.5 * kL, cy = 0.5 * kL, cz = 0.5 * kL;

  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = (x0 + i) * grid.dx - cx;
        const double y = (y0 + j) * grid.dy - cy;
        const double z = (z0 + k) * grid.dz - cz;
        const double r = std::sqrt(x * x + y * y + z * z);
        const double inside = 0.5 * (1.0 - std::tanh((r - kR0) / kW));
        solver.field(0).host(i, j, k) = inside;
        solver.field(1).host(i, j, k) = 1.0 - inside;
        solver.field(2).host(i, j, k) = 0.0;
        solver.field(3).host(i, j, k) = 0.0;
      }
    }
  }

  const double F0 = solver.lyapunov();

  std::vector<double> ts;
  std::vector<double> r2s;
  double min_F = F0;
  bool monotone = true;
  double prev_F = F0;

  const int steps = 250;
  const int record_every = 10;
  for (int n = 0; n <= steps; ++n) {
    if (n % record_every == 0) {
      double vol = 0.0;
      const double R = grain_radius(solver.field(0), solver.grid(), vol);
      ts.push_back(solver.time());
      r2s.push_back(R * R);
    }
    solver.step();
    const double F = solver.lyapunov();
    if (F > prev_F + 1e-9) monotone = false;
    prev_F = F;
    min_F = std::min(min_F, F);
  }

  // Least-squares slope of R^2 vs t over a window away from the initial
  // transient and before the sphere gets too small to resolve.
  double st = 0.0, sr = 0.0, stt = 0.0, str = 0.0;
  int cnt = 0;
  for (std::size_t m = 0; m < ts.size(); ++m) {
    if (ts[m] < 0.5 || ts[m] > 2.0) continue;
    st += ts[m];
    sr += r2s[m];
    stt += ts[m] * ts[m];
    str += ts[m] * r2s[m];
    ++cnt;
  }
  int failures = 0;
  if (cnt < 4) {
    if (rank == 0) std::fprintf(stderr, "FAIL: too few samples for the fit\n");
    return 1;
  }
  const double denom = static_cast<double>(cnt) * stt - st * st;
  const double slope = (static_cast<double>(cnt) * str - st * sr) / denom;
  const double rel = std::abs(slope - kExpectedSlope) /
                     std::abs(kExpectedSlope);

  if (rank == 0) {
    std::printf("3D AC sphere np=%d: R0=%.2f slope=%.5f expected=%.5f rel=%.3e\n",
                np, kR0, slope, kExpectedSlope, rel);
    std::printf("  R(0)=%.4f R(end)=%.4f  F: %.10g -> %.10g (monotone=%s)\n",
                std::sqrt(r2s.front()), std::sqrt(r2s.back()), F0, min_F,
                monotone ? "yes" : "NO");
  }

  // Gold sample: the measured R^2 slope against the ANALYTIC -4 M kappa for a
  // sphere (twice the 2D circle value, which is what makes this a 3D check).
  int gold_fail = 0;
  gold_fail |= gold::check("ac_3d_sphere.r2_slope", slope, kExpectedSlope,
                           kSlopeTol);

  if (!std::isfinite(slope) || rel > kSlopeTol) {
    if (rank == 0) {
      std::fprintf(stderr,
                   "FAIL: 3D R^2 slope %.5f is off -4 M kappa by %.3e > %.2f\n",
                   slope, rel, kSlopeTol);
    }
    ++failures;
  }
  // The sphere must actually shrink.
  if (r2s.back() >= r2s.front()) {
    if (rank == 0) std::fprintf(stderr, "FAIL: the sphere did not shrink\n");
    ++failures;
  }
  // Allen-Cahn in a closed system: the declared Lyapunov is non-increasing.
  if (!monotone) {
    if (rank == 0) {
      std::fprintf(stderr, "FAIL: 3D AC Lyapunov is not non-increasing\n");
    }
    ++failures;
  }
  if (gold_fail != 0) {
    if (rank == 0) {
      std::fprintf(stderr, "FAIL: a gold sample drifted\n");
    }
    ++failures;
  }

  int total = 0;
  MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0 && total == 0) {
    std::printf("PASS: 3D AC sphere shrinkage (np=%d, slope %.4f vs %.1f)\n", np,
                slope, kExpectedSlope);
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
