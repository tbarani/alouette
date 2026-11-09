// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_dealiasing_alias_pin.cxx
 * \brief A08 (the 2026-11-09 audit): pin the 2/3 filter's ACTUAL scope on a
 *        cubic nonlinearity. One step of cos(7x) on N = 24 with
 *        `double_well_ch`; the mode-3 amplitude is an alias, not roundoff.
 * \author Tommaso Barani
 *
 * WHAT THIS PINS. `StabilizedSemiImplicit::apply_dealias` zeroes every stored
 * mode with 3|m| > N (Orszag's 2/3 rule). That rule is EXACT for a quadratic
 * product: two retained modes reach at most 2N/3, and the alias of that sits
 * at N/3, outside the retained band. It is NOT exact Galerkin truncation for
 * a cubic nonlinearity: three retained modes reach N, and the sample-level
 * alias folds straight back into the retained band. Concretely, on N = 24
 * with u(x, 0) = cos(7x) (mode 7 is retained, 3*7 = 21 <= 24), the cubic term
 * carries (1/4) cos(21x), and cos(21x) SAMPLES as cos(3x) on this grid
 * (21 = -3 mod 24 and cosine is even). Mode 3 is retained, so the mask has
 * nothing to remove: the amplitude below is a real discrete solution
 * component that no continuum term produces. The Cahn-Hilliard nonlinearity
 * of every quartic double well in this repository is cubic, and the
 * multi-order-parameter pair terms are cubic too, so this is the common case.
 *
 * THE ANALYTIC VALUE. The model is `double_well_ch` (M = 1, kappa = 1,
 * S = 4). For a conserved field the explicit term is Nhat = P(k) FT(u^3 - u)
 * with P(k) = -M k^2, and the linear symbol is L(k) = -M kappa k^4. One
 * stabilized semi-implicit step at mode k = 3, from uhat_3 = 0, is
 *
 *   uhat_3^{n+1} = [ h * Nhat_3 ] / [ 1 + h (S - L(3)) ]
 *                = [ h * (-M k^2) * (1/4) * (N^2 / 2) ]
 *                  / [ 1 + h (S + M kappa k^4) ] .
 *
 * The 1/4 is the cos(21x) coefficient of cos^3(7x); the N^2/2 is the
 * unnormalised forward transform of a unit cosine on N x N points. The
 * amplitude A3 = 2 uhat_3 / N^2 therefore has the closed form
 *
 *   A3 = - (1/4) k^2 h / [ 1 + h (S + M kappa k^4) ]
 *      = - (1/4) * 9 * 1e-5 / (1 + 1e-5 * 85)
 *      = -2.2480891242443922e-05 .
 *
 * The recorded value from this build differs from that closed form in the
 * last few bits (measured -2.2480891242706614e-05 in the audit), which is the
 * FFT roundoff. The tolerance below is a relative 1e-9, five orders above the
 * measured 1.2e-11 relative gap. A NONZERO floor of 1e-6 (the amplitude is
 * 2.2e-5, the roundoff floor is ~1e-12) is asserted separately so that a
 * future filter change that removes the alias fails LOUDLY, and the
 * `gold::record` line makes any change visible in the log even when it stays
 * inside the tolerance.
 *
 * THE FILTER IS NOT MOVED HERE. ALOUETTE-MONO-1 and the PFHub gold samples
 * are pinned at 3|m| > N. This check exists to make the filter's behaviour an
 * observable quantity, not to change it.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <complex>
#include <cmath>
#include <cstdio>
#include <memory>

#include "gold.h"

namespace {

/// The grid is 24 x 24: mode 7 is retained (3*7 <= 24) and mode 21 aliases to
/// mode 3 (21 - 24 = -3).
constexpr int kN = 24;
/// The domain is one period: k = mode index here.
constexpr double kTwoPi = 6.283185307179586476925286766559;
/// One small step, the audit's measured fixture.
constexpr double kDt = 1e-5;
/// The initial mode, retained by the 2/3 cut.
constexpr int kSeedMode = 7;
/// The alias mode the cubic term folds onto.
constexpr int kAliasMode = 3;

/// `double_well_ch`'s coefficients, restated so the closed form is readable.
constexpr double kMobility = 1.0;
constexpr double kKappa = 1.0;
constexpr double kStabilization = 4.0;

/// The closed form derived in the file header.
constexpr double kAnalyticAmplitude = -2.2480891242443922e-05;
/// Relative tolerance: the measured FFT roundoff is ~1.2e-11 relative.
constexpr double kRelTol = 1e-9;
/// The alias must be a real signal, far above the ~1e-12 roundoff floor.
constexpr double kNonzeroFloor = 1e-6;

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to `Runtime::init`.
 * \param argv Forwarded to `Runtime::init`.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int failures = 0;
  {
    alouette::generated::FreeEnergy_double_well_ch model;
    const alouette::SpectralGrid2D grid(kN, kN, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit solver(grid, model, kDt);

    alouette::Field<double>& phi = solver.field(0);
    for (int j = 0; j < phi.extent(1); ++j) {
      for (int i = 0; i < phi.extent(0); ++i) {
        const double x = static_cast<double>(i) * grid.dx;
        phi.host(i, j) = std::cos(static_cast<double>(kSeedMode) * x);
      }
    }

    const double e0 = solver.lyapunov();
    solver.step();
    const double e1 = solver.lyapunov();
    std::printf("one step: F0=%.12g F1=%.12g\n", e0, e1);

    // Read the mode-3 amplitude from the SPECTRAL coefficients: forward
    // transform the returned field with the same FFT conventions the solver
    // uses (the forward transform is unnormalised, so a unit cosine on N x N
    // points has coefficient N^2/2).
    alouette::Field<std::complex<double>> phi_hat("phi_hat", kN, kN);
    const std::unique_ptr<alouette::FftBackend> fft =
        alouette::make_heffte_backend_2d_c2c(kN, kN,
                                             alouette::Runtime::mpi_comm());
    fft->forward(solver.field(0).data(), phi_hat.data());
    const std::complex<double> coefficient = phi_hat.host(kAliasMode, 0);
    const double amplitude =
        2.0 * coefficient.real() / (static_cast<double>(kN) * kN);
    std::printf("mode %d coefficient = (%.17g, %.3e), amplitude = %.17g\n",
                kAliasMode, coefficient.real(), coefficient.imag(), amplitude);

    // The pinned number: printed on EVERY run, so a filter change is a visible
    // event even if it lands inside the tolerance.
    gold::record("dealias_alias.mode3_amplitude", amplitude);
    failures += gold::check("dealias_alias.mode3_vs_analytic", amplitude,
                            kAnalyticAmplitude, kRelTol);
    if (!(std::abs(amplitude) > kNonzeroFloor)) {
      std::fprintf(stderr,
                   "FAIL: mode %d is %.3e, at or below the %.1e nonzero floor: "
                   "the cubic alias was removed, so the filter no longer has "
                   "the pinned scope (ALOUETTE-MONO-1 and the PFHub gold "
                   "samples were recorded with it)\n",
                   kAliasMode, amplitude, kNonzeroFloor);
      failures += 1;
    } else {
      std::printf("  mode %d is %.3e, above the %.1e roundoff floor\n",
                  kAliasMode, amplitude, kNonzeroFloor);
    }
  }

  alouette::Runtime::finalize();
  if (failures != 0) {
    std::fprintf(stderr, "FAIL: test_dealiasing_alias_pin: %d check(s)\n",
                 failures);
  } else {
    std::printf("PASS: the 2/3 filter's cubic alias is pinned "
                "(mode 3 = -2.248089e-05, analytic -2.248089e-05)\n");
  }
  return failures == 0 ? 0 : 1;
}
