// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_pore_migration_relax.cxx
 * \brief The pore-migration model (milestone M-b): the coupled mass bookkeeping
 *        (G3), the equilibrium and no-drift control plus the interface energy
 *        (G4), and the constitutive linearisation of the coupled pair.
 * \author Tommaso Barani
 *
 * One binary, `argv[1]` selects `conservation`, `equilibrium` or
 * `linearisation` (default: all three). The design authority is
 * `docs/DESIGN_PORE_MIGRATION.md` (sections 7, 9 and 10); the M-a model and its
 * gates are `tests/test_pore_migration.cxx`.
 *
 * THREE THINGS THE CHECKS ARE BUILT AROUND. The numbers were measured on a
 * faithful transcription of the scheme while the gate was designed, and the
 * GOLD lines re-measure them on every run:
 *
 * 1. THE EXPLICIT DOUBLE-WELL CURVATURE BOUNDS dt. The `phi` equation treats
 *    `-M W'(phi)` explicitly, so the mode amplification near a well bottom is
 *    `1 - dt M W''`, and `max W'' = 2 omega = 480` in the non-dimensional set.
 *    Stability needs `dt < 2/(M*2 omega) = 4.2e-3`. The G3/G4 sketches' `dt =
 *    0.02` is five times over that bound and blows up on every grid tried
 *    (measured: NaN inside the 100-step window at 64^2 through 320^2, from a
 *    tanh profile). The legs below use `dt = 1e-3` (the coupled relaxation) and
 *    `1e-4`/`5e-5` (the interfaces), which were measured stable with margin. No
 *    stabilization `S` is added: `S` weakens the linear damping and cannot help
 *    (DESIGN note section 7).
 *
 * 2. THE G3 COUPLED LEG USES A SMOOTH, BAND-LIMITED STATE, NOT A PORE. The
 *    solver evaluates the model on the DEALIASED copy of the state (`ubl`); at
 *    the non-dimensional `thickness = 0.05` an interface is under-resolved on
 *    any affordable grid (eps/dx = 0.51 at 64^2, 2.0 at 256^2), so the 2/3
 *    filter changes phi by up to 9.6e-2 (measured at 128^2). The two-parabola
 *    inversion amplifies that by 1/chi, and chi -> 1/a_s = 1e-4 near phi = 1:
 *    the dealiased state is then off its own equilibrium by |psi - psi_eq| ~
 *    659 (measured at 128^2), with a spurious flux |J| ~ 3.7. The coupled
 *    explicit system with an interface is then stable only for small dt, and
 *    the window NARROWS as the grid refines (measured: a 128^2 laminate blows
 *    up inside 200 steps at dt = 2e-5; a 256^2 pore survives dt = 2e-4 for 100
 *    steps but not 5e-4), while rho leaves its physical range on the way. The
 *    bookkeeping identity needs a state the model sees unchanged, so
 *    G3's coupled leg uses a smooth phi wave in the gas well and a smooth rho
 *    modulation: every mode is far below the 2/3 cut, `ubl` equals the state to
 *    roundoff, and the identity holds to the roundoff of the two accumulations
 *    (measured 1.5e-12 relative to the accumulated source). The interface is
 *    G4's object, and the dealiasing/constitutive interaction is recorded as an
 *    OPEN finding in DESIGN section 11 -- it matters for M-c.
 *
 * 3. THE UNIFORM STATE AT phi = 1/2 IS A STATIONARY POINT BUT NOT A STABLE ONE.
 *    `W'(1/2) = 0` exactly, so the state does not move (G4 leg i pins that), but
 *    `W''(1/2) = -omega`, so the linearisation has one POSITIVE eigenvalue,
 *    measured `+239.98` (the phi row's `+M omega = +240`, shifted by the rho
 *    row's coupling; the barrier top, pinned as the positive
 *    control). THE GAS-WELL LEG HAS TWO OBJECTS, because fix-9 gave them
 *    different owners. The design's section 7 constitutive point
 *    (`rho = rho_eq`, `psi = psi_eq`) carries the phi self-relaxation at fixed
 *    rho, `dN_phi/dphi = -M W'' - a c`, measured -220.74: the well's
 *    relaxation is restoring. The COUPLED EQUILIBRIUM (`N_phi = 0`) is a
 *    different state: the corrected source is slaved at k = 0, so its 2x2 has
 *    det = 0 structurally and the nonzero eigenvalue is the trace, measured
 *    +393.60 (fix-10; +402.07 with fix-9's incomplete coefficient) -- the
 *    well's stationary point needs
 *    `psi - psi_eq = W'/(p' rho_s T) = 142.2` at the port's `rho_s`-vs-
 *    `rho_s_tilde` split, where the `p''(psi - psi_eq)` term dominates
 *    `-M W''` and the uniform state is a saddle. The gate pins the former as
 *    the restoring sign and records the latter, so neither number can turn
 *    into a pair-stability claim (DESIGN section 11).
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "gold.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace {

int failures = 0;

constexpr double kTwoPi = 6.283185307179586;
/// Floor for a relative denominator, so a zero reference cannot divide by zero.
constexpr double kTiny = 1e-300;
/// Central-difference step of the linearisation's Jacobian.
constexpr double kFdStep = 1e-6;
/// Absolute floor of an FD-vs-analytic Jacobian entry's tolerance.
constexpr double kFdAbsTol = 1e-7;
/// Per-unit-magnitude part of that tolerance (see `fd_tolerance`).
constexpr double kFdRelTol = 1e-9;

/// A boolean check in the same PASS/FAIL shape as the numeric ones.
void check_true(const char* what, bool ok) {
  std::printf("  %-68s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

/**
 * \brief Neumaier-compensated accumulator.
 *
 * The G3/G4 pins are at 1e-14 and 1e-12 RELATIVE, and a naive sequential sum
 * of 102400 slab values carries a worst-case relative error of
 * `n eps / 2 ~ 1e-11` (the partial sums grow monotonically). That is the same
 * order as the checks, so the accumulator is compensated: the drift the checks
 * measure is then the solver's, not the test's arithmetic.
 */
struct KahanSum {
  double sum{0.0};         ///< Running sum.
  double correction{0.0};  ///< Accumulated lost low-order bits.
  /**
   * \brief Add one value.
   * \param value The value to add.
   */
  void add(double value) {
    const double t = sum + value;
    if (std::abs(sum) >= std::abs(value)) {
      correction += (sum - t) + value;
    } else {
      correction += (value - t) + sum;
    }
    sum = t;
  }
  /**
   * \brief The compensated total.
   * \return `sum + correction`.
   */
  double value() const { return sum + correction; }
};

/**
 * \brief Global sum of a per-rank contribution.
 *
 * The house rule for distributed reductions: every inner product and norm is
 * an `MPI_Allreduce` over the whole grid, never a per-rank sum.
 *
 * \param local This rank's contribution.
 * \return The sum over every rank.
 */
double global_sum(double local) {
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return global;
}

/**
 * \brief Global mean of a field, over the global grid.
 * \param f The field, in this rank's local slab.
 * \param grid The solver's authoritative grid (global extents).
 * \return The cell average over the whole grid.
 */
double global_mean(const alouette::Field<double>& f,
                   const alouette::SpectralGrid& grid) {
  KahanSum local;
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      local.add(f.host(i, j));
    }
  }
  const double cells = static_cast<double>(grid.Nx) *
                       static_cast<double>(grid.Ny) *
                       static_cast<double>(grid.Nz);
  return global_sum(local.value()) / cells;
}

/**
 * \brief Global maximum of |f|.
 * \param f The field, in this rank's local slab.
 * \return The maximum absolute value over the whole grid.
 */
double global_max_abs(const alouette::Field<double>& f) {
  double local = 0.0;
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      local = std::max(local, std::abs(f.host(i, j)));
    }
  }
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return global;
}

/**
 * \brief Global maximum of |f - reference|.
 * \param f The field, in this rank's local slab.
 * \param reference The uniform value the field should hold.
 * \return The maximum deviation over the whole grid.
 */
double global_max_deviation(const alouette::Field<double>& f,
                            double reference) {
  double local = 0.0;
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      local = std::max(local, std::abs(f.host(i, j) - reference));
    }
  }
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return global;
}

/**
 * \brief Spectral first derivatives and Laplacians of a 2D field set.
 *
 * Derived from the SAME spectrum the solver shows its model
 * (`StabilizedSemiImplicit::compute_derivs`): `lap = IFFT(-k^2 uhat)`,
 * `grad_c = IFFT(i k_c uhat)`, with the wavenumbers read at the GLOBAL index
 * (`grid.kx_at`/`grid.ky_at` carry the pencil offset, the M2 lesson).
 *
 * G3's coupled leg needs this because the corrected source (fix-9) is
 * `(rho_phi - b) (N_phi + M lambda lap phi)`: the `mean(lap phi)` is zero but
 * the mean of `source_coeff * lap phi` is NOT, so a zero derivative view
 * measures a different functional than the solver integrates.
 *
 * \param grid The solver's authoritative grid (global extents and offsets).
 * \param fft The backend.
 * \param u The fields, in this rank's local slab.
 * \param grad Output: `n_fields * dim` slabs, `a * dim + c`.
 * \param lap Output: one slab per field.
 */
void spectral_derivatives(const alouette::SpectralGrid& grid,
                          alouette::FftBackend& fft,
                          const std::vector<alouette::Field<double>>& u,
                          std::vector<alouette::Field<double>>& grad,
                          std::vector<alouette::Field<double>>& lap) {
  constexpr int kDim = 2;
  const int nx = u[0].extent(0);
  const int ny = u[0].extent(1);
  const int nz = u[0].extent(2);
  alouette::Field<std::complex<double>> uhat("uhat", nx, ny, nz);
  alouette::Field<std::complex<double>> work("work", nx, ny, nz);
  for (std::size_t a = 0; a < u.size(); ++a) {
    fft.forward(u[a].data(), uhat.data());
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double k2 = grid.ksq(i, j, k);
          work.host(i, j, k) =
              std::complex<double>(-k2, 0.0) * uhat.host(i, j, k);
        }
      }
    }
    fft.inverse(work.data(), lap[a].data());
    for (int c = 0; c < kDim; ++c) {
      for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
          for (int i = 0; i < nx; ++i) {
            const double kc = (c == 0) ? grid.kx_at(i) : grid.ky_at(j);
            work.host(i, j, k) =
                std::complex<double>(0.0, kc) * uhat.host(i, j, k);
          }
        }
      }
      fft.inverse(work.data(),
                  grad[a * static_cast<std::size_t>(kDim) +
                       static_cast<std::size_t>(c)].data());
    }
  }
}

/**
 * \brief Centroid of the pore fraction `1 - phi` along y.
 *
 * The position is the NODE coordinate `y_j = (oy0 + j) * dy`, not the cell
 * centre. The periodic seam node `gj == 0` is weighted at `Ly/2` (half of
 * `y = 0`, half of `y = Ly`: composite trapezoidal rule on `[0, Ly]`);
 * weighting it at `y = 0` alone biases the first moment by `-(Ly/2) w(0)`,
 * an unpaired-endpoint artifact that exactly accounted for the apparent
 * 1.055e-6 relative "drift" of the first run (oracle-reviewed 2026-11-10).
 * That matters: the flat laminate used by G4 is symmetric about
 * `Ly/2` NODE-wise, so the equilibrium centroid is exactly `Ly/2`, whereas a
 * cell-centre coordinate would put it at `Ly/2 - dy/2` and the offset check
 * would measure the convention instead of the physics.
 *
 * \param phi The order parameter, in this rank's local slab.
 * \param grid The solver's authoritative grid (global extents and dy).
 * \return `sum y (1 - phi) / sum (1 - phi)` over the whole grid.
 */
double strip_centroid(const alouette::Field<double>& phi,
                      const alouette::SpectralGrid& grid) {
  KahanSum local_w;
  KahanSum local_yw;
  for (int j = 0; j < phi.extent(1); ++j) {
    const int gj = grid.oy0 + j;
    // Trapezoidal seam: gj == 0 stands for half of y = 0 and half of y = Ly.
    const double y = (gj == 0) ? (0.5 * grid.Ly)
                               : (static_cast<double>(gj) * grid.dy);
    for (int i = 0; i < phi.extent(0); ++i) {
      const double w = 1.0 - phi.host(i, j);
      local_w.add(w);
      local_yw.add(y * w);
    }
  }
  const double w = global_sum(local_w.value());
  const double yw = global_sum(local_yw.value());
  return yw / w;
}

/**
 * \brief The flat periodic laminate used by G4.
 *
 * `phi(y) = 1 + (1/2) [ tanh(2 (y - 3 Ly/4)/eps) - tanh(2 (y - Ly/4)/eps) ]`:
 * solid (`phi = 1`) at `y = 0` and `y = Ly`, a pore strip of width `Ly/2`
 * centred at `Ly/2`, and two flat interfaces at `Ly/4` and `3 Ly/4`. Each
 * interface is the EXACT equilibrium profile of the ported `(lambda, omega)`
 * pair (D-4: `phi = (1/2)(1 -+ tanh(2 (y-y0)/eps))` solves
 * `lambda phi'' = W'(phi)` with `lambda = 3 sigma eps/2`, `omega = 12 sigma/eps`),
 * and the two are 60 eps apart, so they do not interact. The profile is
 * symmetric about `Ly/2`, so the pore strip's centroid is `Ly/2` node-wise.
 *
 * \param phi Output: the order parameter, this rank's local slab.
 * \param grid The solver's authoritative grid.
 * \param thickness The interface width `eps`.
 */
void fill_laminate(alouette::Field<double>& phi,
                   const alouette::SpectralGrid& grid, double thickness) {
  const double ly = grid.Ly;
  for (int j = 0; j < phi.extent(1); ++j) {
    const double y = static_cast<double>(grid.oy0 + j) * grid.dy;
    const double profile =
        1.0 + 0.5 * (std::tanh(2.0 * (y - 0.75 * ly) / thickness) -
                     std::tanh(2.0 * (y - 0.25 * ly) / thickness));
    for (int i = 0; i < phi.extent(0); ++i) {
      phi.host(i, j) = profile;
    }
  }
}

/**
 * \brief The analytic y-derivative of `fill_laminate`'s profile.
 *
 * `d phi/dy = (1/eps) [ sech^2(2 (y - 3 Ly/4)/eps) -
 *                       sech^2(2 (y - Ly/4)/eps) ]`, differentiated by hand so
 * the G4 flux leg can evaluate the model's chain rule on derivatives that
 * satisfy `rho = rho_eq(phi)` and `psi = psi_eq` EXACTLY. A spectral derivative
 * of the sampled tanh would not: the sampled profile is not band-limited, and
 * its spectral derivative differs from the analytic one by the aliasing of the
 * unresolved tail, which is a different (and much larger) object than the
 * constitutive identity this leg pins.
 *
 * \param y The position along the gradient direction.
 * \param grid The solver's authoritative grid.
 * \param thickness The interface width `eps`.
 * \return `d phi/dy` at `y`.
 */
double laminate_slope(double y, const alouette::SpectralGrid& grid,
                      double thickness) {
  const double ly = grid.Ly;
  const double a = 2.0 * (y - 0.75 * ly) / thickness;
  const double b = 2.0 * (y - 0.25 * ly) / thickness;
  const double cha = 1.0 / std::cosh(a);
  const double chb = 1.0 / std::cosh(b);
  return (cha * cha - chb * chb) / thickness;
}

// ---------------------------------------------------------------------------
// G3: the coupled mass bookkeeping
// ---------------------------------------------------------------------------
void gate_conservation() {
  std::printf("CASE pore_migration.conservation\n");

  // ---- Leg A: the structural k = 0 pin ------------------------------------
  //
  // `phi` is frozen (`mobility = 0`) and the reference half of the transport is
  // DISABLED (`reference_diffusivity_rho = 0`), so the model's density is
  // identically zero and the ONLY term left in the concentration equation is
  // the flux divergence, whose k = 0 symbol is `sum_c i k_c FT(J_c)` = exactly
  // zero at k = 0 on every grid (the structural conservation of
  // docs/DESIGN_THERMAL_FLUX_TRANSPORT.md). Isolating it that way removes the
  // density path's own FFT roundoff from the measurement: the total is
  // bit-frozen, and the check would see any leak. A smooth `cos(2x) sin(3y)`
  // modulation gives the flux something to transport, and 100 steps accumulate
  // whatever leak exists instead of hiding it in one step. `dt = 1e-3` (not the
  // 0.02 of the M-b sketch) because with `D_ref = 0` the flux is fully
  // explicit: `dt D_eff k_max^2` is 22 at 0.02, over the Euler bound.
  {
    alouette::PoreMigrationParams params =
        alouette::PoreMigration::nondim_parameters();
    params.mobility = 0.0;
    params.reference_diffusivity_rho = 0.0;
    const alouette::PoreMigration model(params);
    constexpr int N = 64;
    constexpr double kDt = 1e-3;
    constexpr int kSteps = 100;
    const alouette::SpectralGrid grid(N, N, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit solver(grid, model, kDt);

    for (int j = 0; j < solver.field(0).extent(1); ++j) {
      const double y = static_cast<double>(solver.local_y0() + j) * grid.dy;
      for (int i = 0; i < solver.field(0).extent(0); ++i) {
        const double x = static_cast<double>(solver.local_x0() + i) * grid.dx;
        const double phi = 0.3;
        solver.field(0).host(i, j) = phi;
        solver.field(1).host(i, j) = 1.0;
        solver.field(2).host(i, j) =
            model.rho_eq(phi, 1.0) +
            0.05 * std::cos(2.0 * x) * std::sin(3.0 * y);
      }
    }
    const double mean0 = global_mean(solver.field(2), solver.grid());
    for (int n = 0; n < kSteps; ++n) {
      solver.step();
    }
    const double mean1 = global_mean(solver.field(2), solver.grid());
    const double drift = mean1 - mean0;
    gold::record("pore_migration.conservation.frozen_phi_mean", mean0);
    gold::record("pore_migration.conservation.frozen_phi_drift", drift);
    failures += gold::check_le(
        "pore_migration.conservation.k0_relative",
        std::abs(drift) / std::max(std::abs(mean0), kTiny), 1e-14);
  }

  // ---- Leg B: the coupled bookkeeping identity ----------------------------
  //
  // The scheme's k = 0 update is `mean(rho)^{n+1} = mean(rho)^n +
  // dt * mean(N_rho^n)` with `S = L = 0` there, and the flux divergence's k = 0
  // is exactly zero, so the accumulated model density must account for the
  // total mass change EXACTLY. The test evaluates the model's own density
  // (`explicit_rhs`) on the live state with the model's OWN derivative view:
  // after fix-9 the source is `(rho_phi - b) (N_phi + M lambda lap phi)`, and
  // while `mean(lap phi)` is zero, `mean(source_coeff * lap phi)` is NOT. A
  // zero derivative view would therefore measure a different functional than
  // the solver integrates (measured: 2.2e-5 relative, the whole discrepancy).
  // So the Laplacians (and, for completeness, the gradients the flux hook
  // would read) are computed spectrally from the same state, exactly as
  // `StabilizedSemiImplicit::compute_derivs` does it. The state is band-limited
  // (see the header), so the solver's 2/3-dealiased copy IS the state and the
  // two evaluations agree to roundoff.
  //
  // `d_rho * (phi^{n+1} - phi^n)` is accumulated alongside: DESIGN note section
  // 9's second half, the latent source against the scheme's own increment
  // (D-2's lagged rate makes the two agree to O(dt)).
  {
    const alouette::PoreMigration model(
        alouette::PoreMigration::nondim_parameters());
    constexpr int N = 64;
    constexpr double kDt = 1e-3;
    constexpr int kSteps = 100;
    const alouette::SpectralGrid grid(N, N, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit solver(grid, model, kDt);

    const int nx = solver.field(0).extent(0);
    const int ny = solver.field(0).extent(1);
    for (int j = 0; j < ny; ++j) {
      const double y = static_cast<double>(solver.local_y0() + j) * grid.dy;
      for (int i = 0; i < nx; ++i) {
        const double x = static_cast<double>(solver.local_x0() + i) * grid.dx;
        // The wave sits INSIDE the gas well: W'(0.2) = 46 pushes it toward
        // phi = 0 without crossing the barrier, so no interface ever forms and
        // the state stays band-limited.
        const double phi = 0.2 + 0.05 * std::cos(x) * std::cos(y);
        solver.field(0).host(i, j) = phi;
        solver.field(1).host(i, j) = 1.0;
        solver.field(2).host(i, j) =
            model.rho_eq(phi, 1.0) +
            0.1 * std::cos(2.0 * x) * std::sin(3.0 * y);
      }
    }

    alouette::Field<double> n0("N_phi", nx, ny);
    alouette::Field<double> n1("N_T", nx, ny);
    alouette::Field<double> n2("N_rho", nx, ny);
    alouette::Fields ns{std::ref(n0), std::ref(n1), std::ref(n2)};
    std::vector<alouette::Field<double>> grad;
    std::vector<alouette::Field<double>> lap;
    for (int a = 0; a < 3; ++a) {
      for (int c = 0; c < 2; ++c) {
        grad.emplace_back("grad", nx, ny);
      }
      lap.emplace_back("lap", nx, ny);
    }
    alouette::FieldDerivatives derivs;
    derivs.n_fields = 3;
    derivs.dim = 2;
    for (alouette::Field<double>& f : grad) {
      derivs.grad.push_back(std::cref(f));
    }
    for (alouette::Field<double>& f : lap) {
      derivs.lap.push_back(std::cref(f));
    }
    // Copies of the live state, so `us` is bound once and the loop refills it:
    // the model must be shown the state the solver is about to step from.
    std::vector<alouette::Field<double>> u;
    for (int a = 0; a < 3; ++a) {
      u.emplace_back("u", nx, ny);
    }
    const alouette::ConstFields us{
        std::cref(u[0]), std::cref(u[1]), std::cref(u[2])};
    // The SOLVER's grid (its offsets are the decomposition's), and a c2c
    // backend of the same box: the symbols are the same as the r2c default's.
    const alouette::SpectralGrid& live_grid = solver.grid();
    std::unique_ptr<alouette::FftBackend> fft =
        alouette::make_heffte_backend_2d_c2c(live_grid.Nx, live_grid.Ny,
                                             alouette::Runtime::mpi_comm());
    alouette::Field<double> phi_old("phi_old", nx, ny);
    alouette::Field<double> rho_old("rho_old", nx, ny);

    const double latent_scale =
        model.params().xi * model.params().rhos_tilde;
    const double mean0 = global_mean(solver.field(2), solver.grid());
    double acc = 0.0;
    double delta = 0.0;
    for (int n = 0; n < kSteps; ++n) {
      for (int a = 0; a < 3; ++a) {
        for (int j = 0; j < ny; ++j) {
          for (int i = 0; i < nx; ++i) {
            u[a].host(i, j) = solver.field(a).host(i, j);
          }
        }
      }
      spectral_derivatives(live_grid, *fft, u, grad, lap);
      model.explicit_rhs(us, derivs, ns);
      acc += kDt * global_mean(n2, solver.grid());
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          phi_old.host(i, j) = solver.field(0).host(i, j);
          rho_old.host(i, j) = solver.field(2).host(i, j);
        }
      }
      solver.step();
      KahanSum local;
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          // The source coefficient (fix-9, corrected after ora-6): the FULL
          // constitutive derivative rho_phi = drho_eq_dphi + C_phi(psi-psi_eq)
          // minus b = p' xi rhos_tilde, integrated against the step's d phi.
          // The `C_phi (psi - psi_eq)` half is load-bearing here: rho leaves
          // `rho_eq(phi_old, T)` (the initial modulation), so a coefficient
          // built from `rho_eq_phi` alone would mis-weight the increment.
          const double src_coeff =
              model.rho_phi(phi_old.host(i, j), rho_old.host(i, j), 1.0) -
              model.interpolation_prime(phi_old.host(i, j)) * latent_scale;
          local.add(src_coeff *
                    (solver.field(0).host(i, j) - phi_old.host(i, j)));
        }
      }
      delta += global_sum(local.value()) /
               static_cast<double>(grid.Nx) / static_cast<double>(grid.Ny);
    }
    const double mean1 = global_mean(solver.field(2), solver.grid());
    const double drift = mean1 - mean0;
    gold::record("pore_migration.conservation.coupled_drift", drift);
    gold::record("pore_migration.conservation.coupled_source_integral", acc);
    gold::record("pore_migration.conservation.source_vs_delta_phi", delta);
    failures += gold::check_le(
        "pore_migration.conservation.bookkeeping_relative",
        std::abs(drift - acc) / std::max(std::abs(acc), kTiny), 1e-10);
    failures += gold::check_le(
        "pore_migration.conservation.source_vs_delta_phi_relative",
        std::abs(acc - delta) / std::max(std::abs(acc), kTiny), 1e-2);
  }
  std::printf("\n");
}

// ---------------------------------------------------------------------------
// G4: equilibrium, no drift, and the interface energy
// ---------------------------------------------------------------------------
void gate_equilibrium() {
  std::printf("CASE pore_migration.equilibrium\n");

  // ---- Leg (i): a uniform state with psi = psi_eq does not move -----------
  //
  // `W'(1/2) = 0` exactly and `rho = rho_eq(1/2, 1)` makes `psi - psi_eq = 0`,
  // so every density is identically zero and the update is the identity. The
  // check is really "nothing in the pipeline perturbs a state that should be
  // frozen": a non-zero k = 0 contribution from the flux or the density would
  // move it. NOTE: this is a stationary UNSTABLE point (W''(1/2) = -omega); the
  // state is bit-frozen only because the densities are exactly zero, which is
  // why the linearisation gate uses a well bottom for its stability pin.
  {
    const alouette::PoreMigration model(
        alouette::PoreMigration::nondim_parameters());
    constexpr int N = 32;
    constexpr double kDt = 0.02;
    constexpr int kSteps = 100;
    const double phi0 = 0.5;
    const double rho0 = model.rho_eq(phi0, 1.0);
    check_true("W'(1/2) is exactly zero (the state is stationary)",
               model.double_well_prime(phi0) == 0.0);
    const alouette::SpectralGrid grid(N, N, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit solver(grid, model, kDt);
    for (int j = 0; j < solver.field(0).extent(1); ++j) {
      for (int i = 0; i < solver.field(0).extent(0); ++i) {
        solver.field(0).host(i, j) = phi0;
        solver.field(1).host(i, j) = 1.0;
        solver.field(2).host(i, j) = rho0;
      }
    }
    for (int n = 0; n < kSteps; ++n) {
      solver.step();
    }
    failures += gold::check_le("pore_migration.equilibrium.uniform_phi_drift",
                               global_max_deviation(solver.field(0), phi0),
                               1e-12);
    failures += gold::check_le("pore_migration.equilibrium.uniform_rho_drift",
                               global_max_deviation(solver.field(2), rho0),
                               1e-12);
    failures += gold::check_le("pore_migration.equilibrium.uniform_T_drift",
                               global_max_deviation(solver.field(1), 1.0),
                               1e-12);
  }

  // ---- Leg (ii): a flat laminate does not drift ---------------------------
  //
  // No gradient in T, no curvature, a symmetric profile: translation
  // invariance says the strip's centroid cannot move, and the symmetry about
  // `Ly/2` says it sits there. The flux is checked on the INITIAL state with
  // analytic derivatives: `rho = rho_eq(phi)` makes `psi = psi_eq` uniformly,
  // so `J = M_psi grad psi` must vanish through the implicit-function identity
  // `dpsi_drho dphi(rho_eq) + dpsi_dphi = 0` -- the chain-rule consistency of
  // the three partials, which is what M-a's G1 could not see (its state had
  // all three gradients live, so it never exercised the cancellation).
  const alouette::PoreMigrationParams params =
      alouette::PoreMigration::nondim_parameters();
  const alouette::PoreMigration model(params);
  constexpr int kN = 320;
  constexpr double kDtDrift = 1e-4;
  constexpr int kDriftSteps = 200;
  {
    const alouette::SpectralGrid grid(kN, kN, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit solver(grid, model, kDtDrift);
    fill_laminate(solver.field(0), grid, params.thickness);
    for (int j = 0; j < solver.field(0).extent(1); ++j) {
      for (int i = 0; i < solver.field(0).extent(0); ++i) {
        solver.field(1).host(i, j) = 1.0;
        solver.field(2).host(i, j) =
            model.rho_eq(solver.field(0).host(i, j), 1.0);
      }
    }

    // ---- the flux at psi = psi_eq, with analytic derivatives --------------
    const int nx = solver.field(0).extent(0);
    const int ny = solver.field(0).extent(1);
    std::vector<alouette::Field<double>> grad;
    std::vector<alouette::Field<double>> lap;
    for (int a = 0; a < 3; ++a) {
      for (int c = 0; c < 2; ++c) {
        grad.emplace_back("grad", nx, ny);
      }
      lap.emplace_back("lap", nx, ny);
    }
    for (int j = 0; j < ny; ++j) {
      const double y = static_cast<double>(solver.local_y0() + j) * grid.dy;
      const double slope = laminate_slope(y, grid, params.thickness);
      for (int i = 0; i < nx; ++i) {
        for (alouette::Field<double>& f : grad) {
          f.host(i, j) = 0.0;
        }
        for (alouette::Field<double>& f : lap) {
          f.host(i, j) = 0.0;
        }
        const double phi = solver.field(0).host(i, j);
        const double t = solver.field(1).host(i, j);
        // d rho_eq/d phi = p'(phi) (rhos_tilde - rho_vap_eq), the model's own
        // callables (G0 pins them against the source transcription).
        const double drho_eq_dphi =
            model.interpolation_prime(phi) *
            (params.rhos_tilde - model.rho_vap_eq(t));
        grad[1].host(i, j) = slope;
        grad[5].host(i, j) = drho_eq_dphi * slope;
      }
    }
    alouette::FieldDerivatives derivs;
    derivs.n_fields = 3;
    derivs.dim = 2;
    for (alouette::Field<double>& f : grad) {
      derivs.grad.push_back(std::cref(f));
    }
    for (alouette::Field<double>& f : lap) {
      derivs.lap.push_back(std::cref(f));
    }
    std::vector<alouette::Field<double>> flux;
    for (int a = 0; a < 3; ++a) {
      for (int c = 0; c < 2; ++c) {
        flux.emplace_back("J", nx, ny);
      }
    }
    alouette::Fields js;
    for (alouette::Field<double>& f : flux) {
      js.push_back(std::ref(f));
    }
    const alouette::ConstFields us{std::cref(solver.field(0)),
                                   std::cref(solver.field(1)),
                                   std::cref(solver.field(2))};
    model.flux_density(us, derivs, js);
    const double max_flux =
        std::max(global_max_abs(flux[4]), global_max_abs(flux[5]));
    gold::record("pore_migration.equilibrium.flux_at_psi_eq_recorded",
                 max_flux);
    failures += gold::check_le("pore_migration.equilibrium.flux_at_psi_eq",
                               max_flux, 1e-13);

    // ---- the centroid ------------------------------------------------------
    // No T gradient, no curvature, a profile symmetric about Ly/2 node-wise:
    // translation invariance says the strip's centroid cannot move, and the
    // symmetry says it sits at Ly/2. With the trapezoidal seam fix in
    // strip_centroid the drift is pure roundoff, so the pin is tight. (The
    // apparent 1.055e-6 relative shift of the first run was the unpaired seam
    // node's quadrature artifact, not settling; oracle-reviewed 2026-11-10.)
    const double centroid0 = strip_centroid(solver.field(0), solver.grid());
    for (int n = 0; n < kDriftSteps; ++n) {
      solver.step();
    }
    const double centroid1 = strip_centroid(solver.field(0), solver.grid());
    gold::record("pore_migration.equilibrium.centroid_start", centroid0);
    gold::record("pore_migration.equilibrium.centroid_end", centroid1);
    failures += gold::check_le(
        "pore_migration.equilibrium.centroid_drift_relative",
        std::abs(centroid1 - centroid0) / grid.Ly, 1e-13);
    failures += gold::check_le(
        "pore_migration.equilibrium.centroid_offset_relative",
        std::abs(centroid1 - 0.5 * grid.Ly) / grid.Ly, 1e-13);
  }

  // ---- Leg (iii): the interface energy on two grids -----------------------
  //
  // D-4: with `W = omega phi^2 (1-phi)^2` (no 1/4) and the gradient energy
  // `(lambda/2)|grad phi|^2`, `lambda = 3 sigma eps/2` and `omega = 12 sigma/eps`
  // give an equilibrium tanh of width parameter eps and an interface energy of
  // exactly `sigma` per unit area. Two flat interfaces of length `Lx` therefore
  // carry `F = 2 sigma Lx`; the two factor-2 slips of D-4 (the house's 1/4 well
  // gives sigma/2; doubling lambda gives 2 sigma) are the expected failure
  // modes. Both grids are recorded because DESIGN section 6 measured that the
  // 2/3 cut sits inside the tanh's spectral tail: any spread between them is
  // the discretisation, not the pair.
  constexpr double kDtEnergy = 5e-5;
  constexpr int kEnergySteps = 300;
  double energy[2] = {0.0, 0.0};
  const int sizes[2] = {320, 448};
  for (int g = 0; g < 2; ++g) {
    const int n = sizes[g];
    const alouette::SpectralGrid grid(n, n, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit solver(grid, model, kDtEnergy);
    fill_laminate(solver.field(0), grid, params.thickness);
    for (int j = 0; j < solver.field(0).extent(1); ++j) {
      for (int i = 0; i < solver.field(0).extent(0); ++i) {
        solver.field(1).host(i, j) = 1.0;
        solver.field(2).host(i, j) =
            model.rho_eq(solver.field(0).host(i, j), 1.0);
      }
    }
    for (int s = 0; s < kEnergySteps; ++s) {
      solver.step();
    }
    energy[g] = solver.lyapunov();
    const double reference = 2.0 * params.sigma * grid.Lx;
    // The 2/3 dealias cut sits inside the tanh's spectral tail (§6), so the
    // energy converges from above as the grid refines: 2% at 320 (measured
    // 3.8e-3), tightened to 2e-3 at 448 (measured 2.1e-4), and the refinement
    // trend itself is asserted below, not just recorded.
    const double tol = (n >= 448) ? 2e-3 : 2e-2;
    char name[96];
    std::snprintf(name, sizeof(name),
                  "pore_migration.equilibrium.interface_energy_%d", n);
    failures += gold::check(name, energy[g], reference, tol);
    std::snprintf(name, sizeof(name),
                  "pore_migration.equilibrium.interface_energy_%d_recorded", n);
    gold::record(name, energy[g]);
  }
  const double reference = 2.0 * params.sigma * kTwoPi;
  failures += gold::check_le(
      "pore_migration.equilibrium.interface_energy_448_improves_on_320",
      std::abs(energy[1] - reference), std::abs(energy[0] - reference));
  gold::record("pore_migration.equilibrium.interface_energy_spread",
               std::abs(energy[0] - energy[1]) / reference);
  std::printf("\n");
}

// ---------------------------------------------------------------------------
// The linearisation of the coupled pair at a uniform state
// ---------------------------------------------------------------------------

/**
 * \brief A 2x2 Jacobian of `(N_phi, N_rho)` with respect to `(phi, rho)`.
 */
struct Matrix2 {
  double j00{0.0};  ///< d N_phi / d phi.
  double j01{0.0};  ///< d N_phi / d rho.
  double j10{0.0};  ///< d N_rho / d phi.
  double j11{0.0};  ///< d N_rho / d rho.
};

/**
 * \brief Eigenvalues of a real 2x2, from its invariants.
 */
struct Eigen2 {
  double l1{0.0};            ///< First root.
  double l2{0.0};            ///< Second root (the conjugate when complex).
  double re_max{0.0};        ///< The real part closest to +infinity.
  bool complex_pair{false};  ///< True when the discriminant is negative.
};

/**
 * \brief The eigenvalues of a 2x2, via `tr`, `det` and the discriminant.
 *
 * For a complex pair both roots share the real part `tr/2`; the criterion for
 * stability is `Re(lambda) > 0` unstable, never `|lambda| > 1` (the
 * `test_thermal_phase_field` lesson).
 *
 * \param m The matrix.
 * \return Its eigenvalues.
 */
Eigen2 eigenvalues(const Matrix2& m) {
  const double tr = m.j00 + m.j11;
  const double det = m.j00 * m.j11 - m.j01 * m.j10;
  const double disc = tr * tr - 4.0 * det;
  Eigen2 e;
  if (disc >= 0.0) {
    const double s = std::sqrt(disc);
    e.l1 = 0.5 * (tr + s);
    e.l2 = 0.5 * (tr - s);
    e.re_max = std::max(e.l1, e.l2);
  } else {
    e.complex_pair = true;
    e.l1 = 0.5 * tr;
    e.l2 = 0.5 * tr;
    e.re_max = 0.5 * tr;
  }
  return e;
}

/**
 * \brief The Jacobian by central differences of the model's OWN `explicit_rhs`.
 *
 * The state is uniform, so the perturbation `phi +- h` is uniform too: the
 * Laplacian of a uniform field is zero, which is why the derivative view is
 * filled with zeros. (The model reads `d.laplacian(2)`; a zero slab is the
 * correct value at a uniform state, not an omission.) `h = 1e-6` is the
 * documented step: the truncation error is `O(h^2)` and the roundoff
 * `O(eps |N|/h)`; the truncation scales with the ENTRY's own third derivative,
 * so `j10` (~5e3 at the coupled point) carries ~1e-6 where `j00` carries
 * ~1e-9. `fd_tolerance` below carries that into the checks rather than
 * pretending one absolute bound fits every entry.
 *
 * \param model The model.
 * \param phi0 The uniform order parameter.
 * \param rho0 The uniform concentration.
 * \param temperature The uniform temperature (positive).
 * \return The numerical Jacobian at `(phi0, rho0, temperature)`.
 */
Matrix2 fd_jacobian(const alouette::PoreMigration& model, double phi0,
                    double rho0, double temperature) {
  constexpr int kCells = 4;  // the state is uniform: any extent works
  alouette::Field<double> phi("phi", kCells, kCells);
  alouette::Field<double> temp("T", kCells, kCells);
  alouette::Field<double> rho("rho", kCells, kCells);
  std::vector<alouette::Field<double>> grad;
  std::vector<alouette::Field<double>> lap;
  for (int a = 0; a < 3; ++a) {
    for (int c = 0; c < 2; ++c) {
      grad.emplace_back("zero_grad", kCells, kCells);
    }
    lap.emplace_back("zero_lap", kCells, kCells);
  }
  alouette::FieldDerivatives derivs;
  derivs.n_fields = 3;
  derivs.dim = 2;
  for (alouette::Field<double>& f : grad) {
    derivs.grad.push_back(std::cref(f));
  }
  for (alouette::Field<double>& f : lap) {
    derivs.lap.push_back(std::cref(f));
  }
  alouette::Field<double> n0("N_phi", kCells, kCells);
  alouette::Field<double> n1("N_T", kCells, kCells);
  alouette::Field<double> n2("N_rho", kCells, kCells);
  alouette::Fields ns{std::ref(n0), std::ref(n1), std::ref(n2)};
  const alouette::ConstFields us{std::cref(phi), std::cref(temp),
                                 std::cref(rho)};
  const auto evaluate = [&](double ph, double rh, double& rate_phi,
                            double& rate_rho) {
    for (int j = 0; j < kCells; ++j) {
      for (int i = 0; i < kCells; ++i) {
        phi.host(i, j) = ph;
        temp.host(i, j) = temperature;
        rho.host(i, j) = rh;
      }
    }
    model.explicit_rhs(us, derivs, ns);
    rate_phi = n0.host(0, 0);
    rate_rho = n2.host(0, 0);
  };
  Matrix2 m;
  double a_phi = 0.0;
  double a_rho = 0.0;
  double b_phi = 0.0;
  double b_rho = 0.0;
  evaluate(phi0 + kFdStep, rho0, a_phi, a_rho);
  evaluate(phi0 - kFdStep, rho0, b_phi, b_rho);
  m.j00 = (a_phi - b_phi) / (2.0 * kFdStep);
  m.j10 = (a_rho - b_rho) / (2.0 * kFdStep);
  evaluate(phi0, rho0 + kFdStep, a_phi, a_rho);
  evaluate(phi0, rho0 - kFdStep, b_phi, b_rho);
  m.j01 = (a_phi - b_phi) / (2.0 * kFdStep);
  m.j11 = (a_rho - b_rho) / (2.0 * kFdStep);
  return m;
}

/**
 * \brief The absolute tolerance of an FD-vs-analytic Jacobian entry.
 *
 * The central difference's truncation is `h^2 N'''/6`, and `N'''` scales with
 * the entry's own magnitude: at the coupled equilibrium `j00` ~ 4e2 carries
 * ~2e-9 while `j10` ~ 5e3 carries ~1e-6. A single absolute bound tight enough
 * for the former is below the latter's floor, so each entry gets its own.
 *
 * \param analytic The analytic entry the FD value is compared against.
 * \return `kFdAbsTol + kFdRelTol |analytic|`.
 */
double fd_tolerance(double analytic) {
  return kFdAbsTol + kFdRelTol * std::abs(analytic);
}

/**
 * \brief The Jacobian from closed forms, built from the model's callables.
 *
 * With `psi - psi_eq = (rho - rho_eq)/(T chi)` and the density
 * `N_phi = -M W' + M p' rho_s T (psi - psi_eq)`,
 * `N_rho = -D_ref lap(rho) + (rho_phi - b) N_phi_full` with
 * `b = p' xi rho_s_tilde`, the FULL `rho_phi = d rho/d phi|_psi =
 * rho_eq_phi + C_phi (psi - psi_eq)` and, at a uniform state
 * (lap = 0), `N_phi_full = N_phi`:
 *
 * \verbatim
 *   dN_phi/dphi = M [ -W'' + p'' rho_s T (psi-psi_eq) + p' rho_s T dpsi/dphi ]
 *   dN_phi/drho = M p' rho_s T dpsi/drho
 *   dN_rho/dphi = (d rho_phi/dphi - p'' xi rho_s_tilde) N_phi
 *                 + (rho_phi - p' xi rho_s_tilde) dN_phi/dphi
 *   dN_rho/drho = (d rho_phi/drho) N_phi
 *                 + (rho_phi - p' xi rho_s_tilde) dN_phi/drho
 * \endverbatim
 *
 * The two `d rho_phi` partials are central differences of the model's OWN
 * `rho_phi` callable (`h = kFdStep = 1e-6`), not hand-derived closed forms:
 * `rho_phi` is the coefficient the kernel uses, so differentiating it here
 * checks the kernel's assembly without restating its algebra a second time.
 * The callable itself is pinned against the source transcription in
 * `pore_migration.constitutive` (G0) and against the kernel in
 * `pore_migration.kernel_vs_callable` (G2), so a finite difference of it is a
 * defensible reference. The `- p'' xi rho_s_tilde` half of `dsrc_dphi` is
 * subtracted explicitly because `b` is not part of the callable.
 *
 * `W'' = 2 omega (1 - 6 phi + 6 phi^2)` is the hand derivative of the model's
 * `double_well_prime` (G0 pins `W` and `W'` against the source transcription,
 * so this is a transcription of the derivative of a checked function).
 *
 * \param model The model.
 * \param phi0 The uniform order parameter.
 * \param rho0 The uniform concentration.
 * \param temperature The uniform temperature (positive).
 * \return The analytic Jacobian at `(phi0, rho0, temperature)`.
 */
Matrix2 analytic_jacobian(const alouette::PoreMigration& model, double phi0,
                          double rho0, double temperature) {
  const alouette::PoreMigrationParams& p = model.params();
  const double mobility = p.mobility;
  const double p1 = model.interpolation_prime(phi0);
  const double p2 = model.interpolation_double_prime(phi0);
  const double w2 = 2.0 * model.omega() *
                    (1.0 - 6.0 * phi0 + 6.0 * phi0 * phi0);
  const double chi = model.susceptibility(phi0, temperature);
  const double psi_minus_eq =
      (rho0 - model.rho_eq(phi0, temperature)) / (temperature * chi);
  const double dpsi_dphi = model.dpsi_dphi(phi0, rho0, temperature);
  const double dpsi_drho = model.dpsi_drho(phi0, temperature);
  const double n_phi = -mobility * model.double_well_prime(phi0) +
                       mobility * p1 * p.rhos * temperature * psi_minus_eq;
  const double latent_scale = p.xi * p.rhos_tilde;
  // The source coefficient (fix-9, corrected after ora-6): src = rho_phi - b,
  // with b = p' xi rhos_tilde and the FULL constitutive derivative
  // rho_phi = drho_eq_dphi + C_phi (psi - psi_eq) from the model's callable.
  const double h = kFdStep;
  const double src_coeff =
      model.rho_phi(phi0, rho0, temperature) - p1 * latent_scale;
  const double dsrc_dphi =
      (model.rho_phi(phi0 + h, rho0, temperature) -
       model.rho_phi(phi0 - h, rho0, temperature)) /
          (2.0 * h) -
      p2 * latent_scale;
  const double dsrc_drho = (model.rho_phi(phi0, rho0 + h, temperature) -
                            model.rho_phi(phi0, rho0 - h, temperature)) /
                           (2.0 * h);
  Matrix2 m;
  m.j00 = mobility * (-w2 + p2 * p.rhos * temperature * psi_minus_eq +
                      p1 * p.rhos * temperature * dpsi_dphi);
  m.j01 = mobility * p1 * p.rhos * temperature * dpsi_drho;
  // N_rho = src(phi,rho) N_phi(phi,rho) at a uniform state, so BOTH partials
  // of src enter (src depends on rho through psi).
  m.j10 = dsrc_dphi * n_phi + src_coeff * m.j00;
  m.j11 = dsrc_drho * n_phi + src_coeff * m.j01;
  return m;
}

// ---------------------------------------------------------------------------
// The linearisation gate
// ---------------------------------------------------------------------------
void gate_linearisation() {
  std::printf("CASE pore_migration.linearisation\n");
  const alouette::PoreMigration model(
      alouette::PoreMigration::nondim_parameters());
  constexpr double kTemperature = 1.0;
  constexpr double kDelta = 0.01;

  // ---- the gas well: the constitutive point and the coupled equilibrium ---
  //
  // TWO OBJECTS, because fix-9 gave them different owners.
  //
  // (i) THE CONSTITUTIVE POINT: `phi0 = 0.1`, `rho = rho_eq(phi0, T)`, i.e.
  //     `psi = psi_eq`. This is where DESIGN section 7 writes its
  //     linearisation, and the quantity it means by "the gas well is
  //     restoring" is the `phi` self-relaxation at FIXED rho:
  //     `dN_phi/dphi = -M W'' - a c` (a = M p' rho_s/chi, c = rho_phi), which
  //     at the well bottom is dominated by `-M W'' = -220.8`. Measured here
  //     `-2.2074e2 < 0`: the well's relaxation is restoring. This state is NOT
  //     an equilibrium (`N_phi = -M W' = -34.56`), so no pair-stability claim
  //     is made about it.
  //
  // (ii) THE COUPLED EQUILIBRIUM: `N_phi = 0` needs
  //     `psi - psi_eq = W'/(p' rho_s T)`, i.e.
  //     `rho0 = rho_eq + T chi W'/(p' rho_s T)` (the T cancels). At that state
  //     the corrected source is slaved at k = 0
  //     (`d_t rho = (rho_phi - b) d_t phi`), so the 2x2 is
  //     `[[j00, j01], [src j00, src j01]]`: det = 0 STRUCTURALLY. The nonzero
  //     eigenvalue is the trace, and MEASURED it is `+3.9359984e2` (fix-10; the
  //     fix-9 value was `+4.0206957e2`, which carried the old `rho_eq_phi`
  //     coefficient in `j11`): the
  //     uniform state is a SADDLE, not a stable point. The `p''(psi - psi_eq)`
  //     term in `dN_phi/dphi` (`4.32 * 142.2 = 614`) beats `-M W''` (-220.8)
  //     at an equilibrium this far from `rho_eq`. That is a property of the
  //     port's two concentration scales: `rho_s = 1` drives the phase change
  //     while `rho_s_tilde = 1e-3` sets the law's slope, so the well's
  //     stationary point needs `psi - psi_eq = 142.2`. The solver confirms it
  //     independently (a uniform perturbation at this state grows at the trace
  //     rate). The pair-stability sign therefore CANNOT be pinned at the
  //     coupled equilibrium; the gate pins the design's restoring object
  //     at (i) and records (ii) so the design's phrase cannot be read as a
  //     pair-stability claim.
  //
  // The tolerances are matched to what each quantity is: the invariants are
  // exact in the parameters, the finite-difference entries carry `fd_tolerance`
  // (1e-7 + 1e-9 |entry|, the truncation scaling with the entry's own third
  // derivative). The documented values are RE-DERIVED after fix-10's full
  // source coefficient, replacing fix-9's (the pre-fix-9 documented values were
  // `-4.5078e-4` and `-2.2062e2` for the eigenvalues, `-2.2062e2` for the trace
  // and `9.9451e-2` for the determinant; those belonged to the pre-fix source,
  // whose rho row was proportional to the N_phi row at ANY state, and they
  // never matched the committed binary).
  {
    const double phi0 = 0.1;
    // (i) the law point, psi = psi_eq.
    const double rho_law = model.rho_eq(phi0, kTemperature);
    const Matrix2 fd_law = fd_jacobian(model, phi0, rho_law, kTemperature);
    const Matrix2 an_law = analytic_jacobian(model, phi0, rho_law,
                                             kTemperature);
    gold::record("pore_migration.linearisation.J00_law_fd", fd_law.j00);
    failures += gold::check_abs(
        "pore_migration.linearisation.J00_law_fd_vs_analytic", fd_law.j00,
        an_law.j00, fd_tolerance(an_law.j00));
    failures += gold::check_le(
        "pore_migration.linearisation.phi_self_relaxation_near_gas_well",
        fd_law.j00, -1e-5);
    const Eigen2 e_law = eigenvalues(fd_law);
    gold::record("pore_migration.linearisation.lambda_law_1", e_law.l1);
    gold::record("pore_migration.linearisation.lambda_law_2", e_law.l2);

    // (ii) the coupled equilibrium, N_phi = 0.
    const double chi = model.susceptibility(phi0, kTemperature);
    const double w_prime = model.double_well_prime(phi0);
    const double p_prime = model.interpolation_prime(phi0);
    const double rho0 = rho_law + kTemperature * chi * w_prime /
                                      (p_prime * model.params().rhos *
                                       kTemperature);
    const Matrix2 fd = fd_jacobian(model, phi0, rho0, kTemperature);
    const Matrix2 an = analytic_jacobian(model, phi0, rho0, kTemperature);
    gold::record("pore_migration.linearisation.J00_fd", fd.j00);
    gold::record("pore_migration.linearisation.J01_fd", fd.j01);
    gold::record("pore_migration.linearisation.J10_fd", fd.j10);
    gold::record("pore_migration.linearisation.J11_fd", fd.j11);
    failures += gold::check_abs(
        "pore_migration.linearisation.J00_fd_vs_analytic", fd.j00, an.j00,
        fd_tolerance(an.j00));
    failures += gold::check_abs(
        "pore_migration.linearisation.J01_fd_vs_analytic", fd.j01, an.j01,
        fd_tolerance(an.j01));
    failures += gold::check_abs(
        "pore_migration.linearisation.J10_fd_vs_analytic", fd.j10, an.j10,
        fd_tolerance(an.j10));
    failures += gold::check_abs(
        "pore_migration.linearisation.J11_fd_vs_analytic", fd.j11, an.j11,
        fd_tolerance(an.j11));

    const double tr = fd.j00 + fd.j11;
    const double det = fd.j00 * fd.j11 - fd.j01 * fd.j10;
    const Eigen2 e = eigenvalues(fd);
    gold::record("pore_migration.linearisation.lambda_near_gas_well_1", e.l1);
    gold::record("pore_migration.linearisation.lambda_near_gas_well_2", e.l2);
    // The structural slaving: at N_phi = 0 the rho row is src times the phi
    // row, so the determinant vanishes identically. The FD entries carry the
    // 1e-9-relative truncation above, and the determinant scales them by the
    // other row's magnitude (~|j00 j11| + |j01 j10|), so the zero is pinned at
    // that floor, not at one absolute number.
    failures += gold::check_abs(
        "pore_migration.linearisation.det_near_gas_well_is_zero", det, 0.0,
        kFdAbsTol + kFdRelTol * (std::abs(fd.j00 * fd.j11) +
                                 std::abs(fd.j01 * fd.j10)));
    // Re-derived after fix-10 (the full rho_phi = rho_eq_phi + C_phi(psi -
    // psi_eq) in the source; the fix-9-era values were 4.020695719662539e2 for
    // both, with the trace ~ j00 + j11 where j11 carried the OLD coefficient).
    failures += gold::check(
        "pore_migration.linearisation.lambda_near_gas_well_1_documented",
        e.l1, 3.93599838122e2, 1e-6);
    failures += gold::check(
        "pore_migration.linearisation.trace_near_gas_well_documented", tr,
        3.93599838124e2, 1e-6);
    // The invariants, as a cross-check on the eigenvalue branch: a complex
    // pair shares its real part, so for the real case these pin BOTH roots.
    failures += gold::check_abs("pore_migration.linearisation.trace_invariant",
                                tr, e.l1 + e.l2, 1e-10);
    failures += gold::check_abs("pore_migration.linearisation.det_invariant",
                                det, e.l1 * e.l2, 1e-9);
  }

  // ---- the barrier top: the positive control ------------------------------
  //
  // phi0 = 1/2 is stationary (W' = 0) but UNSTABLE: W''(1/2) = -omega, so
  // dN_phi/dphi carries +M omega = +240. This is the sign the uniform-state
  // leg (i) of G4 cannot see -- its state is frozen because the densities are
  // exactly zero, not because it is stable -- and DESIGN section 7's
  // linearisation omits the -M W'' term entirely. Recording the positive
  // eigenvalue makes that omission visible. NOTE (fix-10): the determinant here
  // is NOT structurally zero. `p''(1/2) = 0` kills the `d rho_eq_phi/d phi`
  // half of `d rho_phi/dphi`, but the full coefficient's chain term survives
  // (`d rho_phi/dphi` carries `T dpsi/dphi chi_phi`), and `rho_phi` depends on
  // `rho` through `psi`, so the rho row is no longer `src` times the phi row
  // away from `N_phi = 0`. The measured det is recorded; only the N_phi = 0
  // equilibrium has the structural zero.
  {
    const double phi0 = 0.5;
    const double rho0 = model.rho_eq(phi0, kTemperature) + kDelta;
    const Matrix2 fd = fd_jacobian(model, phi0, rho0, kTemperature);
    const Matrix2 an = analytic_jacobian(model, phi0, rho0, kTemperature);
    failures += gold::check_abs(
        "pore_migration.linearisation.J00_barrier_fd_vs_analytic", fd.j00,
        an.j00, fd_tolerance(an.j00));
    failures += gold::check_abs(
        "pore_migration.linearisation.J01_barrier_fd_vs_analytic", fd.j01,
        an.j01, fd_tolerance(an.j01));
    failures += gold::check_abs(
        "pore_migration.linearisation.J10_barrier_fd_vs_analytic", fd.j10,
        an.j10, fd_tolerance(an.j10));
    failures += gold::check_abs(
        "pore_migration.linearisation.J11_barrier_fd_vs_analytic", fd.j11,
        an.j11, fd_tolerance(an.j11));
    const double tr = fd.j00 + fd.j11;
    const double det = fd.j00 * fd.j11 - fd.j01 * fd.j10;
    const Eigen2 e = eigenvalues(fd);
    gold::record("pore_migration.linearisation.lambda_barrier_1", e.l1);
    gold::record("pore_migration.linearisation.lambda_barrier_2", e.l2);
    gold::record("pore_migration.linearisation.det_barrier", det);
    check_true(
        "the barrier top is UNSTABLE: Re lambda > 0 (=-M W''(1/2) = +omega)",
        e.re_max > 0.0);
    // Re-derived after fix-10 (the fix-9-era values were 2.403630327157171e2
    // for both: the old source carried rho_eq_phi - b, which left
    // d rho_phi/dphi = p''(rhos_tilde - rho_vap_eq) - p'' xi rhos_tilde and
    // hence det = 0 and j11 = src j01 exactly).
    failures += gold::check(
        "pore_migration.linearisation.lambda_barrier_documented", e.re_max,
        2.39980919375e2, 1e-6);
    failures += gold::check_abs(
        "pore_migration.linearisation.trace_barrier_documented", tr,
        2.39598745267e2, 1e-6);
  }
  std::printf("\n");
}

}  // namespace

/**
 * \brief Run the selected gate(s).
 * \param gate The gate name, or nullptr / an empty string for all three.
 * \return 0 on success, non-zero if a gate failed or the name is unknown.
 */
static int run(const char* gate) {
  const std::string selected = (gate == nullptr) ? std::string() : gate;
  int ran = 0;
  if (selected.empty() || selected == "conservation") {
    gate_conservation();
    ++ran;
  }
  if (selected.empty() || selected == "equilibrium") {
    gate_equilibrium();
    ++ran;
  }
  if (selected.empty() || selected == "linearisation") {
    gate_linearisation();
    ++ran;
  }
  if (ran == 0) {
    std::fprintf(stderr, "unknown gate '%s'\n", gate);
    return 1;
  }
  if (failures != 0) {
    std::fprintf(stderr, "FAIL: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf("PASS: pore migration (M-b)\n");
  return 0;
}

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init; also the gate selector.
 * \param argv `argv[1]` selects the gate (default: all three).
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run(argc > 1 ? argv[1] : nullptr);
  alouette::Runtime::finalize();
  return rc;
}
