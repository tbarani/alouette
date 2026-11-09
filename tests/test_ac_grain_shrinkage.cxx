// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_ac_grain_shrinkage.cxx
 * \brief M1 check 4: multi-phase Allen-Cahn (Fan-Chen, 4 order parameters).
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_grain_growth.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "gold.h"
#include <vector>

namespace {
constexpr int kN = 192;
constexpr double kL = 24.0;
constexpr double kR0 = 6.0;
constexpr double kW = 1.632993161855452;  // sqrt(8 kappa / 3), kappa = 1
constexpr double kDt = 0.002;
constexpr double kSlopeTol = 0.05;  // 5% on the R^2 slope -2 M kappa
constexpr double kFlatDriftTol = 0.05;

double grain_radius(const alouette::Field<double>& f,
                    const alouette::SpectralGrid2D& g) {
  long count = 0;
  for (int j = 0; j < g.Ny; ++j) {
    for (int i = 0; i < g.Nx; ++i) {
      if (f.host(i, j) > 0.5) {
        ++count;
      }
    }
  }
  return std::sqrt(static_cast<double>(count) * g.dx * g.dy / M_PI);
}

// x-position where a y-uniform field crosses 0.5 (scanning +x).
double interface_x(const alouette::Field<double>& f,
                   const alouette::SpectralGrid2D& g) {
  for (int i = 0; i + 1 < g.Nx; ++i) {
    const double a = f.host(i, 0) - 0.5;
    const double b = f.host(i + 1, 0) - 0.5;
    if (a == 0.0) {
      return i * g.dx;
    }
    if (a * b < 0.0) {
      return (static_cast<double>(i) + a / (a - b)) * g.dx;
    }
  }
  return -1.0;
}

int shrinkage_case() {
  alouette::generated::FreeEnergy_grain_growth model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);
  const double cx = 0.5 * grid.Lx;
  const double cy = 0.5 * grid.Ly;
  auto& p0 = solver.field(0);
  auto& p1 = solver.field(1);
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      const double x = i * grid.dx - cx;
      const double y = j * grid.dy - cy;
      const double r = std::sqrt(x * x + y * y);
      const double inside = 0.5 * (1.0 - std::tanh((r - kR0) / kW));
      p0.host(i, j) = inside;
      p1.host(i, j) = 1.0 - inside;
    }
  }

  std::vector<double> ts, r2s;
  const int steps = static_cast<int>(std::lround(6.0 / kDt));
  const int record_every = 20;
  for (int n = 0; n <= steps; ++n) {
    if (n % record_every == 0) {
      const double R = grain_radius(p0, grid);
      ts.push_back(solver.time());
      r2s.push_back(R * R);
    }
    solver.step();
  }

  double st = 0.0, sr = 0.0, stt = 0.0, str = 0.0;
  int cnt = 0;
  for (std::size_t m = 0; m < ts.size(); ++m) {
    if (ts[m] < 1.0 || ts[m] > 5.0) {
      continue;
    }
    st += ts[m];
    sr += r2s[m];
    stt += ts[m] * ts[m];
    str += ts[m] * r2s[m];
    ++cnt;
  }
  const double denom = static_cast<double>(cnt) * stt - st * st;
  const double slope = (static_cast<double>(cnt) * str - st * sr) / denom;
  const double expected = -2.0;  // -2 M kappa, M = kappa = 1
  const double rel = std::abs(slope - expected) / std::abs(expected);

  std::printf("grain shrink: R0=%.2f slope=%.5f expected=%.5f rel=%.3e\n", kR0,
              slope, expected, rel);

  // Gold sample: the measured R^2 slope against the ANALYTIC -2 M kappa. This
  // is the curvature-driven-shrinkage law itself, so the reference is a
  // physical result rather than a snapshot.
  const int gold_fail = gold::check("ac_shrink.r2_slope", slope, expected,
                                    kSlopeTol);

  if (!std::isfinite(slope) || rel > kSlopeTol) {
    std::fprintf(stderr, "FAIL: R^2 slope %.5f off by %.3e > %.3f\n", slope,
                 rel, kSlopeTol);
    return 1;
  }
  if (gold_fail != 0) {
    std::fprintf(stderr, "FAIL: a gold sample drifted\n");
    return 1;
  }
  return 0;
}

int flat_interface_case() {
  alouette::generated::FreeEnergy_grain_growth model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);
  const double x0 = 0.25 * kL;
  auto& p0 = solver.field(0);
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      p0.host(i, j) = std::tanh((i * grid.dx - x0) / std::sqrt(2.0));
    }
  }
  const double x1 = interface_x(p0, grid);
  const int steps = static_cast<int>(std::lround(2.0 / kDt));
  for (int n = 0; n < steps; ++n) {
    solver.step();
  }
  const double x2 = interface_x(p0, grid);

  double max_rows = 0.0;
  for (int i = 0; i < kN; ++i) {
    double lo = p0.host(i, 0);
    double hi = lo;
    for (int j = 1; j < kN; ++j) {
      const double v = p0.host(i, j);
      lo = std::min(lo, v);
      hi = std::max(hi, v);
    }
    max_rows = std::max(max_rows, hi - lo);
  }

  std::printf("flat interface: x1=%.5f x2=%.5f drift=%.3e flatness=%.3e\n", x1,
              x2, std::abs(x2 - x1), max_rows);
  if (std::abs(x2 - x1) > kFlatDriftTol) {
    std::fprintf(stderr, "FAIL: flat interface drifted %.3e > %.3f\n",
                 std::abs(x2 - x1), kFlatDriftTol);
    return 1;
  }
  if (max_rows > 1e-10) {
    std::fprintf(stderr, "FAIL: flat interface not flat (%.3e)\n", max_rows);
    return 1;
  }
  return 0;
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
  rc |= shrinkage_case();
  rc |= flat_interface_case();
  alouette::Runtime::finalize();
  if (rc == 0) {
    std::printf("PASS: multi-OP AC grain shrinkage + flat interface\n");
  }
  return rc;
}
