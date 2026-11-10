// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
//
// Review-addendum scratch driver (NOT tracked): a genuinely exact equilibrium
// seed for the M4 ThermalCell. A uniform lambda field with the applied unit
// gradient E is the exact discrete solution (uniform flux, zero divergence), so
// the monitor eta is zero at the seed. Baseline 8903118 accepts it at the seed
// (one monitored iteration, it = 0); the candidate performs the intentional
// A01 first projection and exits one iteration later.
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <array>
#include <cstdio>

int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 1;
  {
    constexpr int kN = 32;
    const double length = static_cast<double>(kN);
    alouette::SpectralGrid grid(kN, kN, length, length);
    alouette::Field<double> lambda("lambda", kN, kN);
    for (int j = 0; j < kN; ++j) {
      for (int i = 0; i < kN; ++i) {
        lambda.host(i, j) = 2.0;
      }
    }
    alouette::homogenization::thermal::ThermalCell cell(
        grid, alouette::Runtime::mpi_comm(), lambda,
        alouette::homogenization::thermal::GreenOperatorKind::WillotFD,
        alouette::homogenization::thermal::FaceRule::HarmonicMean, 2.0, false);
    cell.set_applied_gradient(std::array<double, 3>{1.0, 0.0, 0.0});
    const bool converged = cell.solve(50, 1e-12);
    std::printf(
        "converged=%d iterations=%d residual=%.17g effective_xx=%.17g\n",
        converged ? 1 : 0, cell.iterations(), cell.residual(),
        cell.effective(0, 0));
    rc = converged ? 0 : 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
