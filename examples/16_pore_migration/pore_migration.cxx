// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file pore_migration.cxx
 * \brief Example 16: thermally driven pore migration in UO2, SI units.
 * \author Tommaso Barani
 */

#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "support.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <string>
#include <vector>

namespace {

// The SI configuration of PoroMigration's tests/ThermalCoupling/2D_amr/test1
// (run line at main.cpp:48-49: `-mob 250 -rhos_tilde 5.0e-6 -eps 1e-6 -nx 400
// -tend 1e-6`), periodised per docs/DESIGN_PORE_MIGRATION.md section 5.
// SLOTH's lx = 5e-5 m holds a HALF pore centred on the x symmetry wall; the
// periodic box doubles x and centres the pore, so the collar between the pore
// and its own image is exactly R on every side.
constexpr double kLx = 1.0e-4;       ///< Box length along x [m].
constexpr double kLy = 1.0e-4;       ///< Box length along y [m].
constexpr double kRadius = 2.5e-5;   ///< Pore radius [m]; 2R = Lx/2.
constexpr double kWidth = 1.0e-6;    ///< Interface width epsilon [m].
constexpr double kSigma = 0.57;      ///< Interface energy [J/m^2].
constexpr double kMobility = 0.125;  ///< M_phi = `-mob 250` / 2000 K.
constexpr double kTempRef = 2000.0;  ///< Reference temperature [K].
constexpr double kGradTemp = 1.0e5;  ///< Imposed gradient magnitude [K/m].

// The grid: dx = 3.125e-7 m from the eps/3 criterion, dy at twice the
// resolution because the gradient direction carries the migration and the
// interface's y-profile (docs/DESIGN_PORE_MIGRATION.md section 6). The r2c
// transform is not a resolution choice: it stores the SAME real field through
// Hermitian symmetry, Nx/2 + 1 stored modes along x in place of Nx complex
// ones, so the x axis's dealias band is identical to c2c's.
constexpr int kNx = 320;
constexpr int kNy = 640;
// The measured EXPLICIT stability window, not SLOTH's step.
//
// SLOTH integrates this case with an implicit Newton solve at dt = 1e-9 s.
// This scheme treats the phi-rho coupling explicitly, so it has its own bound,
// and at this grid it is much smaller: dt = 1e-9 s refuses at step 2.
// Measured 2026-11-11 at 49f540f+, superseding the d3de8b4-era record: at
// dt = 1e-12 the last finite state is step 40 (t = 4.0e-11 s) and step 41 is
// non-finite, so the 40-step run below sits AT the window's edge, not at a
// margin. The earlier post-fix-9 scan (2026-11-10, d3de8b4) measured 1e-11
// refusing at 11, 5e-12 at 25, 3e-12 at 42 and 1e-12 at 137; fix-10's full
// rho_phi source is the HYPOTHESISED cause of the shorter window, not
// established causality (no bisect was run).
//
// In that scan the refusal time was INDEPENDENT of dt and of the substep count
// (1e-11 with 32 substeps still died at step 13), and it survived a zero
// temperature gradient: the trigger is the IC's discretisation transient at
// eps/dx = 3.2, not the migration drive. Raising eps to 2e-6 (eps/dx = 6.4) at
// this same grid made 60 steps at 1e-11 pass, the resolution signature. The
// resolution dependence points at the ported formulation's unclamped p'(phi)
// outside [0, 1] (an overshoot is amplified, not restored), not at a step-size
// artifact: no dt in that scan reached the design note's 200-step window here.
// The example therefore runs the shorter window and says so.
constexpr double kDt = 1.0e-12;  ///< Inside the measured explicit window [s].
constexpr int kSubsteps = 4;     ///< Internal updates per step.
constexpr int kSteps = 40;       ///< t = 4e-11 s: the window's edge at this HEAD.
constexpr int kSnapEvery = 20;   ///< Frames at t = 0, 2e-11, 4e-11 s.

constexpr double kPi = 3.141592653589793;
constexpr double kTwoPi = 2.0 * kPi;

/**
 * \brief The FROZEN, smooth, exactly periodic temperature profile T0(y).
 *
 * SLOTH's test1 imposes Dirichlet `T_hot` at y = 0 and `T_cold` at y = ly and
 * starts from the linear profile `T = T_ref - gradT (y - ly/2)`. A periodic
 * box cannot carry a linear ramp: its sawtooth seam has 1/k Fourier
 * coefficients and the spectral derivative of that seam rings. The port
 * freezes a smooth exactly periodic profile instead,
 *
 * \verbatim
 *   T0(y) = T_ref - (dT/2) sin(2 pi (y - Ly/2)/Ly),   dT = gradT Ly / pi,
 * \endverbatim
 *
 * chosen so that the CENTRE gradient is exactly the imposed one:
 * `dT0/dy = -gradT cos(2 pi (y - Ly/2)/Ly)` and `dT0/dy(Ly/2) = -gradT`.
 * `T0` is C-infinity and periodic, so its spectral derivative carries no
 * seam. Keep one consequence in mind when reading the rate: the sine turns
 * around at `y = Ly/4` and `3 Ly/4`, exactly the pore's bottom and top
 * (R = Ly/4), so the gradient is ZERO at those two tips and equals the centre
 * value on the horizontal line through the pore centre (the left and right
 * extremes). The chord-averaged slope over the vertical diameter is
 * `(2/pi) gradT = 0.64 gradT`. (The `cos(1) = 0.54` factor quoted in the design
 * note applies to its `R = Ly/(2 pi)` illustration, not to this `R = Ly/4`
 * geometry, where the tip value is `cos(pi/2) = 0`.)
 *
 * \param y The position along the gradient direction [m].
 * \param temp_ref The reference temperature [K].
 * \param grad_temp The centre gradient magnitude [K/m].
 * \return The frozen temperature at `y` [K].
 */
double temperature_profile(double y, double temp_ref, double grad_temp) {
  const double delta_t = grad_temp * kLy / kPi;
  return temp_ref -
         0.5 * delta_t * std::sin(kTwoPi * (y - 0.5 * kLy) / kLy);
}

/**
 * \brief Kahan-compensated sum, for a first moment over the whole grid.
 *
 * The plain sequential sum over ~200k cells leaves a relative roundoff
 * around 1e-15, and the migration signal in this window is a sub-cell
 * centroid displacement: compensate, then reduce.
 */
struct KahanSum {
  double sum{0.0};          ///< The running sum.
  double compensation{0.0}; ///< The lost low-order part.

  /**
   * \brief Add one value.
   * \param value The value to accumulate.
   */
  void add(double value) {
    const double corrected = value - compensation;
    const double next = sum + corrected;
    compensation = (next - sum) - corrected;
    sum = next;
  }
};

/**
 * \brief The first moment of the pore fraction `1 - phi`, per axis.
 */
struct Centroid {
  double x{0.0};  ///< `sum x (1 - phi) / sum (1 - phi)` [m].
  double y{0.0};  ///< `sum y (1 - phi) / sum (1 - phi)` [m].
};

/**
 * \brief Centroid of the pore fraction `1 - phi` over the whole grid.
 *
 * The position is the NODE coordinate `(oy0 + j) dy`, not the cell centre, and
 * on EACH periodic axis the seam node `g == 0` is weighted at `L/2` (half of
 * `0`, half of `L`: the composite trapezoidal rule on `[0, L]`). Weighting it
 * at `0` alone biases that axis's first moment by `-(L/2) w(0)`. The
 * convention is the one `tests/test_pore_migration_relax.cxx`'s
 * `strip_centroid` uses, where it removed an apparent 1.055e-6 relative
 * drift that was exactly this unpaired-endpoint artifact.
 *
 * COLLECTIVE: the local moments are reduced over the whole grid.
 *
 * \param phi The order parameter, in this rank's local slab.
 * \param grid The solver's authoritative grid (global extents and offsets).
 * \return The centroid [m]; the y component is the migration coordinate and
 *         the x component is a symmetry canary (it must stay at `Lx/2`).
 */
Centroid pore_centroid(const alouette::Field<double>& phi,
                       const alouette::SpectralGrid& grid) {
  KahanSum weight;
  KahanSum weighted_x;
  KahanSum weighted_y;
  for (int j = 0; j < phi.extent(1); ++j) {
    const int gj = grid.oy0 + j;
    const double y = (gj == 0) ? (0.5 * grid.Ly)
                               : (static_cast<double>(gj) * grid.dy);
    for (int i = 0; i < phi.extent(0); ++i) {
      const int gi = grid.ox0 + i;
      const double x = (gi == 0) ? (0.5 * grid.Lx)
                                 : (static_cast<double>(gi) * grid.dx);
      const double pore = 1.0 - phi.host(i, j);
      weight.add(pore);
      weighted_x.add(x * pore);
      weighted_y.add(y * pore);
    }
  }
  double total_weight = 0.0;
  double total_x = 0.0;
  double total_y = 0.0;
  MPI_Allreduce(&weight.sum, &total_weight, 1, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  MPI_Allreduce(&weighted_x.sum, &total_x, 1, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  MPI_Allreduce(&weighted_y.sum, &total_y, 1, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  Centroid centroid;
  centroid.x = total_x / total_weight;
  centroid.y = total_y / total_weight;
  return centroid;
}

}  // namespace

/**
 * \brief The example entry point.
 * \param argc The argument count.
 * \param argv The arguments: `[out_dir] [steps] [snapshot_every]`.
 * \return 0 on success, 1 on a runtime failure, 2 on bad usage.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 0;
  try {
    std::string out_dir = "out_pore_migration";
    int steps = kSteps;
    int snapshot_every = kSnapEvery;
    if (argc > 1) out_dir = argv[1];
    if (argc > 2) steps = std::atoi(argv[2]);
    if (argc > 3) snapshot_every = std::atoi(argv[3]);
    if (argc > 4) {
      std::fprintf(stderr,
                   "usage: pore_migration [out_dir] [steps] [snapshot_every]\n");
      alouette::Runtime::finalize();
      return 2;
    }
    if (steps <= 0 || snapshot_every <= 0) {
      std::fprintf(stderr,
                   "pore_migration: steps and snapshot_every must be positive\n");
      alouette::Runtime::finalize();
      return 2;
    }

    // ---- 1. model ---------------------------------------------------------
    // The SLOTH/PoroMigration coefficient set, with the run line's `-mob 250`
    // divided by T = 2000 K. The factory's defaults ARE these values; they
    // are assigned explicitly so the example reads as its own configuration.
    // M-a freezes the temperature: the model refuses `evolve_temperature`,
    // and field 1 is carried fixed for output and the M-d layout.
    alouette::PoreMigrationParams parameters =
        alouette::PoreMigration::sloth_parameters();
    parameters.thickness = kWidth;
    parameters.sigma = kSigma;
    parameters.mobility = kMobility;
    parameters.temp_ref = kTempRef;
    parameters.grad_temp = kGradTemp;
    alouette::PoreMigration model(parameters);

    // ---- 2. grid ----------------------------------------------------------
    alouette::SpectralGrid2D grid(kNx, kNy, kLx, kLy);

    // ---- 3. solver --------------------------------------------------------
    // dt = 1e-12 s and 4 substeps are INSIDE the measured explicit window of
    // this SI configuration; see the kDt block above for the scan. SLOTH's
    // dt = 1e-9 s needs an implicit Newton solve and is not available to this
    // stabilized explicit scheme, so the window is a machinery demonstration:
    // the centroid displacement over it is far below one cell.
    alouette::StabilizedSemiImplicit solver(grid, model, kDt);
    solver.set_substeps(kSubsteps);

    // The solver works on a copy of the grid; the authoritative layout (and
    // this rank's slab origin) comes from solver.grid().
    const alouette::SpectralGrid2D& g = solver.grid();
    const alouette::PoreMigrationParams& params = model.params();
    const int x0 = solver.local_x0();
    const int y0 = solver.local_y0();
    const int lnx = solver.field(0).extent(0);
    const int lny = solver.field(0).extent(1);

    // ---- 4. initial state, over THIS rank's slab, GLOBAL coordinates ------
    // The first mpirun rule: the coordinate is a function of the GLOBAL NODE
    // index ((x0 + i) dx, (y0 + j) dy), or every rank gets the same pore and
    // the run silently changes with np. `host(i, j)` is legal here only
    // because this is a 2D field (Nz = 1); it throws on anything 3D.
    //
    // phi is the EXACT equilibrium profile of the ported (lambda, omega) pair
    // (design note D-4: phi = (1/2)(1 + tanh(2(r-R)/eps))), and rho is
    // rho_eq(phi, T0), so psi = psi_eq(T0) everywhere and the state starts on
    // the constrained equilibrium of the frozen profile.
    const double cx = 0.5 * kLx;
    const double cy = 0.5 * kLy;
    for (int j = 0; j < lny; ++j) {
      const double y = g.dy * static_cast<double>(y0 + j);
      const double temperature =
          temperature_profile(y, params.temp_ref, params.grad_temp);
      for (int i = 0; i < lnx; ++i) {
        const double x = g.dx * static_cast<double>(x0 + i);
        const double r = std::hypot(x - cx, y - cy);
        const double phi = 0.5 + 0.5 * std::tanh(2.0 * (r - kRadius) / kWidth);
        solver.field(0).host(i, j) = phi;
        solver.field(1).host(i, j) = temperature;
        solver.field(2).host(i, j) = model.rho_eq(phi, temperature);
      }
    }

    // ---- 5. output --------------------------------------------------------
    // The writer picks .vti (np = 1) vs the .pvti mosaic (np > 1) by itself,
    // and nothing here touches a raw forward transform: the heFFTe r2c
    // forward clobbers a live real input on line grids, and the backend
    // stages it for exactly that reason.
    alouette::OutputSeries series(out_dir, "pore",
                                  alouette::output_grid(solver.grid()),
                                  alouette::Runtime::mpi_comm());
    series.add("phi", solver.field(0));
    series.add("T", solver.field(1));
    series.add("rho", solver.field(2));
    alouette::ConstFields views;
    for (int a = 0; a < solver.n_fields(); ++a) {
      views.emplace_back(std::cref(solver.field(a)));
    }
    // psi is NOT a field: the model recovers it pointwise from (phi, rho, T),
    // so it can only enter a frame as a derived array. The series owns each
    // buffer and refills it inside write(), so a frame can never carry a
    // stale psi.
    const char* derived_names[5] = {"psi", "mu", "rho_eq", "chi", "M_psi"};
    for (const char* name : derived_names) {
      alouette::Field<double> probe(name, lnx, lny, 1);
      if (model.derived_field(name, views, probe)) {
        series.add_derived(name, model, views);
      }
    }

    if (alouette_examples::is_rank0()) {
      std::printf(
          "pore_migration: %dx%d cells, Lx = Ly = %.3g m, dt = %.3g s "
          "(x%d substeps), %d steps\n",
          kNx, kNy, kLx, kDt, kSubsteps, steps);
      std::printf(
          "  interface: eps = %.3g m (eps/dx = %.2f, eps/dy = %.2f), "
          "R = %.3g m, sigma = %.3g J/m2, M_phi = %.3g m3/(J s)\n",
          kWidth, kWidth / g.dx, kWidth / g.dy, kRadius, kSigma, kMobility);
      std::printf(
          "  frozen T0: T_ref = %.1f K, centre gradient = -%.3g K/m "
          "(the sine's dT = %.4g K)\n",
          kTempRef, kGradTemp, kGradTemp * kLy / kPi);
      std::printf("  derived arrays: psi mu rho_eq chi M_psi\n");
    }

    // ---- 6. time loop -----------------------------------------------------
    series.write(0.0);  // collective: the t = 0 frame
    const double phi_mean_start =
        alouette_examples::global_mean(solver.field(0), g);
    const double rho_mean_start =
        alouette_examples::global_mean(solver.field(2), g);
    const Centroid centroid_start = pore_centroid(solver.field(0), g);
    if (alouette_examples::is_rank0()) {
      std::printf("  t=%9.3e s  <phi>=%.6f  <rho>=%.6e  pore y=%.9f um\n",
                  0.0, phi_mean_start, rho_mean_start, centroid_start.y * 1e6);
    }
    for (int n = 0; n < steps; ++n) {
      solver.step();
      const bool snapshot = ((n + 1) % snapshot_every == 0) || (n + 1 == steps);
      if (snapshot) {
        // Every call below is collective and stays OUTSIDE the rank-0 guard;
        // only the printf is guarded (the second mpirun rule).
        series.write(solver.time());
        const double phi_mean =
            alouette_examples::global_mean(solver.field(0), g);
        const double rho_mean =
            alouette_examples::global_mean(solver.field(2), g);
        const double centroid = pore_centroid(solver.field(0), g).y;
        if (alouette_examples::is_rank0()) {
          std::printf(
              "  t=%9.3e s  <phi>=%.6f  <rho>=%.6e  pore y=%.9f um\n",
              solver.time(), phi_mean, rho_mean, centroid * 1e6);
        }
      }
    }

    // ---- 7. final report --------------------------------------------------
    // Collected by every rank; printed by rank 0.
    const double phi_mean_end =
        alouette_examples::global_mean(solver.field(0), g);
    const double rho_mean_end =
        alouette_examples::global_mean(solver.field(2), g);
    const Centroid centroid_end = pore_centroid(solver.field(0), g);
    const double interface_energy = solver.lyapunov();  // collective
    const double time_end = solver.time();
    const double displacement = centroid_end.y - centroid_start.y;
    const double velocity = (time_end > 0.0) ? displacement / time_end : 0.0;
    // v*: the quasi-steady evaporation/condensation velocity from the model's
    // own bookkeeping (design note section 3.2): the equilibrium-potential
    // flux J = M_psi |d psi_eq/dT| |grad T| at the pore, divided by the
    // interface's mass sink xi rhos_tilde. Evaluated at phi = 0 (the gas,
    // where the potential mobility is the full D_v rho_vap/R).
    const double mobility_ref = model.potential_mobility(0.0, params.temp_ref);
    const double driving_slope = std::abs(model.dpsi_eq_dT(params.temp_ref));
    const double v_star = mobility_ref * driving_slope * params.grad_temp /
                          (params.xi * params.rhos_tilde);
    if (alouette_examples::is_rank0()) {
      std::printf("  final state (t = %.3e s): <phi> = %.9f, "
                  "<rho> = %.9e mol/m3\n",
                  time_end, phi_mean_end, rho_mean_end);
      std::printf("  pore centroid: x = %.9f -> %.9f um (symmetry canary, "
                  "the model is x-invariant)\n",
                  centroid_start.x * 1e6, centroid_end.x * 1e6);
      std::printf("                 y = %.9f -> %.9f um, "
                  "displacement = %+.6e m\n",
                  centroid_start.y * 1e6, centroid_end.y * 1e6, displacement);
      std::printf("  centroid velocity = %+.6e m/s (%+.6e um/s)\n", velocity,
                  velocity * 1e6);
      std::printf("  v* = M_psi(0,T_ref) |d psi_eq/dT| gradT / (xi rhos_tilde)"
                  " = %.6e m/s\n", v_star);
      std::printf("  measured / v* = %+.6f\n",
                  (v_star > 0.0) ? velocity / v_star : 0.0);
      const double diffusion_time =
          kRadius * kRadius / params.diffusivity_vapor;
      std::printf("  note: the default window is a MACHINERY demonstration, "
                  "not a migration measurement.\n"
                  "            %.3g s is %.3g of the pore's vapour diffusion "
                  "time R^2/D_v = %.3g s and %.3g of R/v*,\n"
                  "            so the centroid excursion above is the "
                  "initial condition's sub-cell transient and does\n"
                  "            NOT establish the migration sign or rate; a "
                  "resolved window needs SLOTH's implicit step\n"
                  "            (README, 'Time step and substepping').\n",
                  time_end, time_end / diffusion_time, diffusion_time,
                  time_end * v_star / kRadius);
      std::printf("  lyapunov() = %.6e (the interface energy; a DIAGNOSTIC "
                  "here, not a monotone functional of the coupled system)\n",
                  interface_energy);
      std::printf("  wrote %d frames + %s\n", series.frame_count(),
                  series.collector_path().c_str());
      std::printf("  open in ParaView:  paraview %s\n",
                  series.collector_path().c_str());
      std::printf("  verify with the real VTK reader:  ./scripts/verify_vti.sh "
                  "%s\n", out_dir.c_str());
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "pore_migration: %s\n", error.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
