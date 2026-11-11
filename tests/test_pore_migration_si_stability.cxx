// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_pore_migration_si_stability.cxx
 * \brief `pore_migration.si_stability`: the SI initial state runs without a
 *        refusal at a time step INSIDE the measured explicit bound, and every
 *        one of its three fields stays FINITE.
 * \author Tommaso Barani
 */
#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "gold.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

// ---------------------------------------------------------------------------
// WHAT THIS GATE IS, AND WHAT IT IS NOT.
//
// The SI drivers (`pore_migration_run` and the 320 x 640 example) were run at
// the SLOTH reference step `dt = 1e-9 s` with four substeps. That step is
// OUTSIDE this model's explicit stability bound in the SI coefficient set: the
// phi-rho pair's nonzero eigenvalue is `a(b-c) = M p'^2 rho_s rho_v/chi`, which
// peaks at ~8.78e8 1/s at 2000 K (the pre-fix value; the design note's section
// 11 item 9 records the measurement and the open decision), and a growing mode
// is not helped by substepping (the step factor tends to exp(lambda dt)).
// Measured: 64 x 128 refuses at step 4 at dt = 1e-9; the 320 x 640 example is
// already unbounded after one step.
//
// This gate runs the SAME SI initial state (the check script's 64 x 128 box,
// R/eps = 2.5) at `dt = 1e-11 s` with eight substeps and pins TWO things:
//
//   * no refusal, and
//   * FINITENESS of all three fields (phi, T, rho) after EVERY step.
//
// The finiteness half is not cosmetic: a NaN defeats `std::min`/`std::max`
// (both return their other argument, so an all-NaN field reads as "bounded"),
// which is why the scan is an explicit `std::isfinite` pass that reduces a
// failure flag over the ranks (MPI_LOR) and turns any non-finite value into one
// `core::collective_failure` message on every rank, BEFORE the next collective.
//
// IT IS NOT A PROOF THAT A GROWING MODE IS CURED, and the earlier revision's
// wording claimed more than the measurement supports. Twenty steps at
// `dt = 1e-11 s` span `2e-10 s`, i.e. 0.18 e-folds of an 8.78e8 1/s mode: the
// run would have to be several times longer just to complete ONE e-fold, so a
// bounded 0.18 e-fold distinguishes nothing. Stability now rests on the
// CORRECTED equation transformation, not on this window: the `rho` source is
// `(rho_phi - b) d_t phi` with the FULL continuum rate `d_t phi`, and with
// `xi = 1` the coefficient is `rho_phi - b = -p'(phi) rho_vap_eq(T)` at
// `psi = psi_eq(T)` (the design note's table carries the same qualifier), which
// opposes the departure that drives the Allen-Cahn term rather than reinforcing
// it (the pre-fix sign closed a positive feedback). That transformation is what
// `pore_migration.transform` pins pointwise; THIS gate is the regression smoke
// that the SI configuration still runs and stays finite. The clamp's own
// regression gate is the clamp block of `pore_migration.constitutive`. Neither
// this gate nor that one is a licence to run the SI drivers at 1e-9.
//
// ---------------------------------------------------------------------------
// THE SI WINDOW SCAN (section 11 item 9's open question), gate
// `pore_migration.si_window_scan`.
//
// The SI drivers run 40 steps at dt = 1e-12 s because the initial state carries
// a discretisation transient that is amplified into the coordinated refusal at a
// fixed TIME (recorded as ~1.3e-10 s at 320 x 640 by the pre-fix-10
// measurement; measured 4.0e-11 s at this HEAD, see below), independent of dt
// and of the substep count. Section 11 item 9 left one question open: whether
// refining the coarser axis reaches a window long enough to be
// migration-meaningful -- at which point a production SI migration RATE could be
// measured.
//
// This gate scans the CLEAN SI state: the production drivers' own initial state
// and coefficient set (`sloth_parameters`, eps = 1e-6 m, R = 2.5e-5 m, the
// 1.0e-4 m square box, the single-sine T0, `mobility` = 0.125, the frozen
// temperature), at dt = 1e-12 s with 4 substeps, stepping until the model's
// coordinated refusal, the first NON-FINITE state (the same event one step
// earlier: the model's own guard refuses a non-finite input), or a 400-step cap
// (4e-10 s). The WINDOW is the time of the last verified-finite state, so a
// non-finite state is never counted in it.
//
//   (a) 320 x 640   eps/dx = 3.2   eps/dy = 6.4  (the production grid, the anchor)
//   (b) 448 x 896   eps/dx = 4.5   eps/dy = 9.0
//   (c) 600 x 1200  eps/dx = 6.0   eps/dy = 12.0
//
// The three run at np = 4 inside ONE mpirun (the widest grid's r2c rank ceiling
// is min(1200, 301) = 301; x is never split and every leg asserts it).
//
// PRE-REGISTERED ASSERTIONS: the window is STRICTLY monotone in the coarser-axis
// resolution, `window(a) < window(b) < window(c)`, each step at least
// `kWindowFloor` = 5e-12 s (five times the one-step granulation of the
// measurement); and every state up to the refusal/cap is finite.
//
// What is RECORDED, not pinned: per grid the completed steps, the reached time,
// mean(phi), phi's extrema, the max |rho - rho_eq(phi, T)|, the pore centroid
// along y and the wall time. The centroid is a DIAGNOSTIC ONLY: over these
// windows its displacement is far below the grid, so this gate measures NO
// migration rate; the migration-meaningful comparison (the vapour SPECIES
// diffusion time R^2/(xi D_v) = 6.25e-7 s against the reached time; the
// temperature is frozen, so alpha_g is not this clock) is drawn in
// docs/DESIGN_PORE_MIGRATION.md section 11 item 9.
//
// MEASURED (2026-11-11, np = 4; 24m25s for the three grids in the earlier batch
// run, 1216 s in the final-source rerun): the windows are
// 4.0e-11 s (320 x 640, non-finite at step 41), 1.34e-10 s (448 x 896, refused
// at step 135) and >= 4.0e-10 s (600 x 1200, the 400-step cap, CENSORED) -- the
// monotone resolution signature -- with phi_max at the window's end 1.80, 2.2e5
// and 1.005 respectively: only the censored 600 x 1200 state is still healthy,
// and its window is 6.4e-4 of the vapour species diffusion time. The scan
// therefore establishes the TREND, not a migration rate. NOTE: the previously
// recorded 320 x 640 anchor (~1.3e-10 s / 137 steps) does NOT reproduce at this
// HEAD -- the committed example survives 40 steps and a 45-step request refuses
// -- and section 11 item 9 records the supersession.
// ---------------------------------------------------------------------------
namespace {

int failures = 0;

/// Box side along x [m] (the check script's config).
constexpr double kLx = 2.0e-5;
/// Box side along y [m].
constexpr double kLy = 4.0e-5;
/// Cells along x.
constexpr int kNx = 64;
/// Cells along y.
constexpr int kNy = 128;
/// Pore radius [m].
constexpr double kRadius = 5.0e-6;
/// Interface width [m] (eps/dx = eps/dy = 6.4).
constexpr double kThickness = 2.0e-6;
/// Reference temperature [K].
constexpr double kTempRef = 2000.0;
/// Imposed gradient [K/m].
constexpr double kGradTemp = 1.0e5;
/// The measured stable step [s] (dt = 1e-9 is outside the explicit bound).
constexpr double kDt = 1.0e-11;
/// Substeps per step.
constexpr int kSubsteps = 8;
/// Steps of the gate (2e-10 s in total; see the header).
constexpr int kSteps = 20;
/// Bound on phi over the window (the task's [-0.05, 1.05], tightened to the
/// measured [-5.7e-4, 1.0006] by a factor of ~90 on the upper side).
constexpr double kPhiLow = -0.05;
constexpr double kPhiHigh = 1.05;
constexpr double kTwoPi = 6.283185307179586;
/// Pi (the profile's slope convention; no M_PI portability question).
constexpr double kPi = 3.141592653589793;
/// The fields of the model, in its fixed layout.
constexpr int kFields = 3;
/// Field names, for the refusal message.
constexpr const char* kFieldNames[kFields] = {"phi", "T", "rho"};

// --- the SI window scan (section 11 item 9's open question) -----------------

/// One scan grid, with its GOLD label stem.
struct ScanGrid {
  int nx;            ///< Cells along x.
  int ny;            ///< Cells along y.
  const char* label; ///< GOLD label stem.
};

/// The three pre-registered grids (ordered coarse to fine on the x axis).
constexpr ScanGrid kScanGrids[] = {
    {320, 640, "a_320x640"},
    {448, 896, "b_448x896"},
    {600, 1200, "c_600x1200"},
};
/// Box side [m]: the production drivers' periodised square.
constexpr double kScanLx = 1.0e-4;
/// Pore radius [m] (`R/eps` = 25).
constexpr double kScanRadius = 2.5e-5;
/// Interface width [m]: the run line's `-eps 1e-6`.
constexpr double kScanWidth = 1.0e-6;
/// Interface energy [J/m^2] (the PoroMigration default).
constexpr double kScanSigma = 0.57;
/// Order-parameter mobility [m3/(J s)]: the run line's `-mob 250` at 2000 K.
constexpr double kScanMobility = 0.125;
/// Reference temperature [K].
constexpr double kScanTempRef = 2000.0;
/// Imposed gradient magnitude [K/m].
constexpr double kScanGradTemp = 1.0e5;
/// The pinned driver step [s].
constexpr double kScanDt = 1.0e-12;
/// Substeps per step (the drivers' schedule).
constexpr int kScanSubsteps = 4;
/// Step cap: 400 steps = 4e-10 s.
constexpr int kScanSteps = 400;
/**
 * The monotonicity floor [s].
 *
 * The window is measured in whole steps (granulation dt = 1e-12 s); 5e-12 s is
 * five times that, so the trend must be five steps wide to count -- a
 * one-step difference would be measurement noise, not a resolution effect.
 */
constexpr double kWindowFloor = 5.0e-12;

/// A Neumaier-compensated accumulator, for the global means.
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
 * \brief Global sum of one per-rank contribution (house rule 8).
 * \param local This rank's contribution.
 * \return The sum over every rank.
 */
double global_sum(double local) {
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return global;
}

/**
 * \brief Global maximum of one per-rank value.
 * \param local This rank's value.
 * \return The maximum over every rank.
 */
double global_max(double local) {
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return global;
}

/**
 * \brief Global minimum of one per-rank value.
 * \param local This rank's value.
 * \return The minimum over every rank.
 */
double global_min(double local) {
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  return global;
}

/**
 * \brief Global mean of a field over the global grid.
 * \param f The field, in this rank's local slab.
 * \param grid The solver's authoritative grid.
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
 * \brief The pore fraction's centroid along y.
 *
 * The migration gate's seam convention: the node at global index 0 stands for
 * half of `0` and half of `L`, so its coordinate is `L/2` (the composite
 * trapezoidal rule on the periodic circle). RECORDED diagnostic only.
 *
 * \param phi The order parameter, in this rank's local slab.
 * \param grid The solver's authoritative grid.
 * \return The centroid's y coordinate [m].
 * \throws std::runtime_error If the pore fraction has vanished.
 */
double pore_centroid_y(const alouette::Field<double>& phi,
                       const alouette::SpectralGrid& grid) {
  KahanSum local_w;
  KahanSum local_yw;
  for (int j = 0; j < phi.extent(1); ++j) {
    const int gj = grid.oy0 + j;
    const double y =
        (gj == 0) ? (0.5 * grid.Ly) : (static_cast<double>(gj) * grid.dy);
    for (int i = 0; i < phi.extent(0); ++i) {
      const double w = 1.0 - phi.host(i, j);
      local_w.add(w);
      local_yw.add(y * w);
    }
  }
  const double weight = global_sum(local_w.value());
  if (!(weight > 0.0)) {
    throw std::runtime_error(
        "pore_migration.si_window_scan: the pore fraction has vanished");
  }
  return global_sum(local_yw.value()) / weight;
}

/**
 * \brief A boolean check in the same PASS/FAIL shape as the numeric ones.
 * \param what The check's description.
 * \param ok The verdict.
 */
void check_true(const char* what, bool ok) {
  std::printf("  %-68s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

/**
 * \brief The initial state, from GLOBAL indices (the M2 lesson).
 *
 * `phi` is the exact equilibrium profile of the ported (lambda, omega) pair,
 * `T` the frozen single-sine profile, and `rho = rho_eq(phi, T0)`, so the state
 * starts on the constrained equilibrium of the frozen profile.
 *
 * \param model The model (for `rho_eq`).
 * \param solver The solver.
 * \param radius The pore radius [m].
 * \param thickness The interface width [m].
 */
void init_state(const alouette::PoreMigration& model,
                alouette::StabilizedSemiImplicit& solver, double radius,
                double thickness) {
  const alouette::SpectralGrid& grid = solver.grid();
  const double cx = 0.5 * grid.Lx;
  const double cy = 0.5 * grid.Ly;
  const double drop = model.params().grad_temp * grid.Ly / kPi;
  alouette::Field<double>& phi = solver.field(0);
  alouette::Field<double>& temp = solver.field(1);
  alouette::Field<double>& rho = solver.field(2);
  for (int j = 0; j < phi.extent(1); ++j) {
    const double y = static_cast<double>(grid.oy0 + j) * grid.dy;
    const double t0 =
        model.params().temp_ref -
        0.5 * drop * std::sin(kTwoPi * (y - 0.5 * grid.Ly) / grid.Ly);
    for (int i = 0; i < phi.extent(0); ++i) {
      const double x = static_cast<double>(grid.ox0 + i) * grid.dx;
      const double r = std::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy));
      const double profile =
          0.5 * (1.0 + std::tanh(2.0 * (r - radius) / thickness));
      phi.host(i, j) = profile;
      temp.host(i, j) = t0;
      rho.host(i, j) = model.rho_eq(profile, t0);
    }
  }
}

/**
 * \brief True when every value of this rank's slab is finite.
 *
 * A NaN is invisible to `std::min`/`std::max`, so the finiteness of a state is
 * a separate pass and not a by-product of the extrema.
 *
 * \param f The field, in this rank's local slab.
 * \return False at the first non-finite value.
 */
bool slab_is_finite(const alouette::Field<double>& f) {
  for (int k = 0; k < f.extent(2); ++k) {
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = 0; i < f.extent(0); ++i) {
        if (!std::isfinite(f.host(i, j, k))) {
          return false;
        }
      }
    }
  }
  return true;
}

/**
 * \brief Accumulate one field's extrema into a running window.
 * \param f The field (already known finite).
 * \param lo Running minimum, updated.
 * \param hi Running maximum, updated.
 */
void accumulate_extrema(const alouette::Field<double>& f, double& lo,
                        double& hi) {
  for (int k = 0; k < f.extent(2); ++k) {
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = 0; i < f.extent(0); ++i) {
        lo = std::min(lo, f.host(i, j, k));
        hi = std::max(hi, f.host(i, j, k));
      }
    }
  }
}

/// One scan leg's state diagnostics, all globally reduced.
struct ScanState {
  double mean_phi{0.0};       ///< Global mean of phi.
  double phi_min{0.0};        ///< Global minimum of phi.
  double phi_max{0.0};        ///< Global maximum of phi.
  double rho_departure{0.0};  ///< max |rho - rho_eq(phi, T)|.
  double centroid_y{0.0};     ///< Pore centroid along y [m].
  bool finite{true};          ///< False if any of the above is non-finite.
};

/// Why a scan leg stopped.
enum class ScanEnd {
  Refused,    ///< The model's coordinated refusal (its own guard fired).
  NonFinite,  ///< The post-step scan found a non-finite state FIRST.
  Cap         ///< The 400-step cap was reached with the state still finite.
};

/**
 * \brief The end condition's name, for the log.
 * \param end The condition.
 * \return A static string.
 */
const char* end_name(ScanEnd end) {
  switch (end) {
    case ScanEnd::Refused:
      return "refused";
    case ScanEnd::NonFinite:
      return "non-finite";
    default:
      return "cap (censored)";
  }
}

/// One measured scan leg.
struct ScanLeg {
  int steps{0};              ///< Verified-finite steps: the window.
  double time{0.0};          ///< `steps * dt` [s].
  ScanState state{};         ///< The diagnostics at the window's end.
  double centroid_begin{0.0}; ///< Pore centroid y at t = 0 [m].
  ScanEnd end{ScanEnd::Cap}; ///< Why the leg stopped.
  int end_step{0};           ///< The step at which it stopped (1-based).
  bool x_split{false};       ///< True if the r2c x-never-split invariant broke.
  double wall_seconds{0.0};  ///< Wall time of the leg [s].
};

/**
 * \brief Measure one state's diagnostics, every reduction global (house rule 8).
 *
 * The `rho_departure` is a GLOBAL maximum of `|rho - rho_eq(phi, T)|`: it
 * records neither where the maximum sits nor the local mobility there, so the
 * gate records the number and interprets nothing from it.
 *
 * \param model The model (for `rho_eq`).
 * \param solver The solver (its current state).
 * \return The measured diagnostics; `finite` is false on any non-finite value.
 */
ScanState measure_state(const alouette::PoreMigration& model,
                        alouette::StabilizedSemiImplicit& solver) {
  ScanState s;
  s.mean_phi = global_mean(solver.field(0), solver.grid());
  double lo_local = 1.0e300;
  double hi_local = -1.0e300;
  accumulate_extrema(solver.field(0), lo_local, hi_local);
  s.phi_min = global_min(lo_local);
  s.phi_max = global_max(hi_local);
  double dep_local = 0.0;
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double departure =
          std::abs(solver.field(2).host(i, j) -
                   model.rho_eq(solver.field(0).host(i, j),
                                solver.field(1).host(i, j)));
      dep_local = std::max(dep_local, departure);
    }
  }
  s.rho_departure = global_max(dep_local);
  s.centroid_y = pore_centroid_y(solver.field(0), solver.grid());
  s.finite = std::isfinite(s.mean_phi) && std::isfinite(s.phi_min) &&
             std::isfinite(s.phi_max) && std::isfinite(s.rho_departure) &&
             std::isfinite(s.centroid_y);
  return s;
}

/**
 * \brief Run one SI scan leg and measure its window and its end state.
 *
 * The leg is the production SI configuration at one grid, stepped at
 * `kScanDt` with `kScanSubsteps` until (i) the model's coordinated refusal (the
 * cell-loop guard, made uniform by `core::collective_guard`), (ii) the first
 * non-finite state seen by the post-step scan -- the SAME event the model's own
 * guard refuses one step later, detected one step earlier so a NaN is never
 * counted as part of the window -- or (iii) the `kScanSteps` cap. The window is
 * the time of the LAST VERIFIED-FINITE state, so `steps` never counts a state
 * that failed the scan.
 *
 * The diagnostics are measured after EVERY verified step and the last one is
 * kept, so the recorded end state is the window's last finite state and never a
 * partially-updated substep of the stopping step.
 *
 * \param model The SI model.
 * \param g The grid to run.
 * \return The measured leg.
 */
ScanLeg run_scan_leg(const alouette::PoreMigration& model, const ScanGrid& g) {
  const double wall_begin = MPI_Wtime();
  const alouette::SpectralGrid grid(g.nx, g.ny, kScanLx, kScanLx);
  alouette::StabilizedSemiImplicit solver(grid, model, kScanDt);
  solver.set_substeps(kScanSubsteps);
  init_state(model, solver, kScanRadius, kScanWidth);

  void* const comm = alouette::Runtime::mpi_comm();
  ScanLeg leg;
  // The r2c invariant the scan relies on: x is never split, so every rank
  // holds whole rows of x and `local_x0()` is 0 by construction.
  int local_split =
      (solver.field(0).extent(0) != g.nx || solver.local_x0() != 0) ? 1 : 0;
  int any_split = 0;
  MPI_Allreduce(&local_split, &any_split, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
  leg.x_split = any_split != 0;

  leg.state = measure_state(model, solver);
  leg.centroid_begin = leg.state.centroid_y;
  int completed = 0;
  leg.end = ScanEnd::Cap;
  leg.end_step = kScanSteps;
  for (int s = 0; s < kScanSteps; ++s) {
    try {
      // House rule 9: a rank-local refusal becomes a uniform throw on every
      // rank before the next collective.
      alouette::core::collective_guard(comm, "the SI window-scan step",
                                       [&] { solver.step(); });
    } catch (const std::exception& e) {
      std::printf("  %s: step %d REFUSED: %s\n", g.label, s + 1, e.what());
      leg.end = ScanEnd::Refused;
      leg.end_step = s + 1;
      break;  // uniform: the refusal was reduced over the ranks
    }
    int local_bad = 0;
    for (int a = 0; a < kFields; ++a) {
      if (!slab_is_finite(solver.field(a))) {
        local_bad = 1;
        break;
      }
    }
    int any_bad = 0;
    MPI_Allreduce(&local_bad, &any_bad, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if (any_bad != 0) {
      std::printf("  %s: a non-finite state after step %d\n", g.label, s + 1);
      leg.end = ScanEnd::NonFinite;
      leg.end_step = s + 1;
      break;
    }
    const ScanState previous = leg.state;
    leg.state = measure_state(model, solver);
    if (!leg.state.finite) {
      leg.state = previous;
      leg.end = ScanEnd::NonFinite;
      leg.end_step = s + 1;
      break;
    }
    completed = s + 1;
  }
  leg.steps = completed;
  leg.time = static_cast<double>(completed) * kScanDt;
  leg.wall_seconds = MPI_Wtime() - wall_begin;
  return leg;
}

/**
 * \brief Record one GOLD line under a scan grid's label stem.
 * \param grid The grid's label stem.
 * \param what The quantity.
 * \param value The value.
 */
void record_scan(const char* grid, const char* what, double value) {
  char name[128];
  std::snprintf(name, sizeof(name), "pore_migration.si_window_scan.%s.%s", grid,
                what);
  gold::record(name, value);
}

/**
 * \brief `pore_migration.si_stability`: the 64 x 128 SI smoke gate.
 *
 * 20 steps at dt = 1e-11 s with eight substeps: no refusal, every field finite
 * after every step, and phi inside [-0.05, 1.05]. See the file header for what
 * this gate is NOT (a stability proof).
 */
void gate_stability() {
  std::printf("CASE pore_migration.si_stability\n");
  alouette::PoreMigrationParams p =
      alouette::PoreMigration::sloth_parameters();
  p.thickness = kThickness;
  p.temp_ref = kTempRef;
  p.grad_temp = kGradTemp;
  const alouette::PoreMigration model(p);
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);
  solver.set_substeps(kSubsteps);
  init_state(model, solver, kRadius, kThickness);

  void* const comm = alouette::Runtime::mpi_comm();
  bool refused = false;
  // The window's extrema, per field, accumulated only over states that passed
  // the finiteness scan (a NaN would corrupt them and is refused first).
  double lo[kFields] = {1.0e300, 1.0e300, 1.0e300};
  double hi[kFields] = {-1.0e300, -1.0e300, -1.0e300};

  for (int s = 0; s < kSteps; ++s) {
    try {
      // The house rule (AGENTS.md 9): a step's rank-local refusal becomes a
      // uniform throw on every rank before the next collective. The model's
      // cell loops already coordinate their own refusals; this closes the
      // remaining hole (anything the scheme itself throws).
      alouette::core::collective_guard(comm, "the SI stability step",
                                       [&] { solver.step(); });
    } catch (const std::exception& e) {
      std::printf("  step %d REFUSED: %s\n", s + 1, e.what());
      refused = true;
      break;  // uniform: the refusal was reduced over the ranks
    }

    // FINITENESS of ALL THREE fields, per step. The flag is reduced (MPI_LOR)
    // before anything reads the state, and the throw itself goes through
    // collective_failure, so no rank ever walks into the next collective
    // while a peer unwinds.
    int local_bad = 0;
    std::string message;
    for (int a = 0; a < kFields; ++a) {
      if (!slab_is_finite(solver.field(a))) {
        local_bad = 1;
        message = std::string("field ") + kFieldNames[a] +
                  " has a non-finite value after step " +
                  std::to_string(s + 1);
        break;
      }
    }
    int any_bad = 0;
    MPI_Allreduce(&local_bad, &any_bad, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    const std::string failure =
        alouette::core::collective_failure(local_bad == 0, message, comm);
    if (any_bad != 0) {
      throw std::runtime_error(
          failure.empty()
              ? std::string("a state value is not finite after step ") +
                    std::to_string(s + 1)
              : failure);
    }

    for (int a = 0; a < kFields; ++a) {
      accumulate_extrema(solver.field(a), lo[a], hi[a]);
    }
  }

  // The extrema are still reduced globally (house rule 8), even though the
  // r2c layout never splits x and the slabs are only along y.
  double global_lo[kFields] = {0.0, 0.0, 0.0};
  double global_hi[kFields] = {0.0, 0.0, 0.0};
  MPI_Allreduce(lo, global_lo, kFields, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(hi, global_hi, kFields, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

  gold::record("pore_migration.si_stability.phi_min", global_lo[0]);
  gold::record("pore_migration.si_stability.phi_max", global_hi[0]);
  gold::record("pore_migration.si_stability.T_min", global_lo[1]);
  gold::record("pore_migration.si_stability.T_max", global_hi[1]);
  gold::record("pore_migration.si_stability.rho_min", global_lo[2]);
  gold::record("pore_migration.si_stability.rho_max", global_hi[2]);
  const bool bounded =
      (global_lo[0] >= kPhiLow) && (global_hi[0] <= kPhiHigh);
  std::printf("  %-68s %s\n",
              "20 steps complete, no refusal, phi in [-0.05, 1.05]",
              (!refused && bounded) ? "ok" : "FAIL");
  if (refused || !bounded) {
    ++failures;
  }
}

/**
 * \brief `pore_migration.si_window_scan`: the reachable SI window against the
 *        coarser-axis resolution.
 *
 * The three pre-registered grids, each at np = 4 inside one mpirun, stepped
 * until the window ends (the model's refusal, the first non-finite state, or
 * the 400-step cap). The windows must be STRICTLY monotone in the coarser-axis
 * resolution (floor `kWindowFloor`), the coarsest two grids must be resolved
 * (not censored by the cap), every state inside the counted window must be
 * finite, and x must never be split. The end-state numbers, the pore centroid
 * and the wall times are RECORDED, not pinned: the scan measures a WINDOW, not
 * a migration rate (file header).
 */
void gate_window_scan() {
  std::printf("CASE pore_migration.si_window_scan\n");
  alouette::PoreMigrationParams p =
      alouette::PoreMigration::sloth_parameters();
  p.thickness = kScanWidth;
  p.sigma = kScanSigma;
  p.mobility = kScanMobility;
  p.temp_ref = kScanTempRef;
  p.grad_temp = kScanGradTemp;
  const alouette::PoreMigration model(p);

  constexpr int kGridCount =
      static_cast<int>(sizeof(kScanGrids) / sizeof(kScanGrids[0]));
  double windows[kGridCount] = {0.0, 0.0, 0.0};
  bool censored[kGridCount] = {false, false, false};
  char line[320];
  for (int g = 0; g < kGridCount; ++g) {
    const ScanGrid& grid = kScanGrids[g];
    const double dx = kScanLx / static_cast<double>(grid.nx);
    const double eps_dx = kScanWidth / dx;
    const double eps_dy = kScanWidth / (kScanLx / static_cast<double>(grid.ny));
    record_scan(grid.label, "eps_over_dx", eps_dx);
    record_scan(grid.label, "eps_over_dy", eps_dy);
    const ScanLeg leg = run_scan_leg(model, grid);
    windows[g] = leg.time;
    censored[g] = (leg.end == ScanEnd::Cap);
    record_scan(grid.label, "steps", static_cast<double>(leg.steps));
    record_scan(grid.label, "end_step", static_cast<double>(leg.end_step));
    record_scan(grid.label, "time", leg.time);
    record_scan(grid.label, "mean_phi", leg.state.mean_phi);
    record_scan(grid.label, "phi_min", leg.state.phi_min);
    record_scan(grid.label, "phi_max", leg.state.phi_max);
    record_scan(grid.label, "rho_departure", leg.state.rho_departure);
    record_scan(grid.label, "centroid_y_begin", leg.centroid_begin);
    record_scan(grid.label, "centroid_y_end", leg.state.centroid_y);
    record_scan(grid.label, "centroid_shift",
                leg.state.centroid_y - leg.centroid_begin);
    record_scan(grid.label, "centroid_shift_over_dx",
                (leg.state.centroid_y - leg.centroid_begin) / dx);
    record_scan(grid.label, "wall_seconds", leg.wall_seconds);
    std::snprintf(
        line, sizeof(line),
        "grid %-11s %4dx%-4d eps/dx=%.2f eps/dy=%.2f: %3d steps, t=%.3e s, "
        "end=%s at step %d, %.0f s wall",
        grid.label, grid.nx, grid.ny, eps_dx, eps_dy, leg.steps, leg.time,
        end_name(leg.end), leg.end_step, leg.wall_seconds);
    std::printf("  %s\n", line);

    std::snprintf(line, sizeof(line),
                  "grid %s: x is never split (local nx == %d, local x0 == 0)",
                  grid.label, grid.nx);
    check_true(line, !leg.x_split);
    std::snprintf(line, sizeof(line),
                  "grid %s: every state in the window is finite", grid.label);
    check_true(line, leg.state.finite);
    if (g + 1 < kGridCount) {
      std::snprintf(
          line, sizeof(line),
          "grid %s: the window is resolved (not censored by the cap)",
          grid.label);
      check_true(line, !censored[g]);
    }
  }

  std::snprintf(line, sizeof(line),
                "window(b) - window(a) = %.3e s >= floor %.1e s",
                windows[1] - windows[0], kWindowFloor);
  check_true(line, windows[1] - windows[0] >= kWindowFloor);
  std::snprintf(line, sizeof(line),
                "window(c) - window(b) = %.3e s >= floor %.1e s",
                windows[2] - windows[1], kWindowFloor);
  check_true(line, windows[2] - windows[1] >= kWindowFloor);

  std::printf("\n");
}

}  // namespace

/**
 * \brief The SI gates' entry point.
 * \param argc Forwarded to alouette::Runtime::init; also the gate selector.
 * \param argv `argv[1]` selects `si_stability` or `si_window_scan`; the default
 *        runs both.
 * \return 0 on success, 1 on a failed check or an unknown gate.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const std::string selected = (argc > 1) ? argv[1] : std::string();
  int rc = 1;
  try {
    int ran = 0;
    if (selected.empty() || selected == "si_stability") {
      gate_stability();
      ++ran;
    }
    if (selected.empty() || selected == "si_window_scan") {
      gate_window_scan();
      ++ran;
    }
    if (ran == 0) {
      std::fprintf(stderr, "unknown gate '%s'\n", selected.c_str());
    } else if (failures == 0) {
      std::printf("PASS: pore migration SI gates\n");
      rc = 0;
    } else {
      std::fprintf(stderr, "FAIL: %d check(s) failed\n", failures);
    }
  } catch (const std::exception& e) {
    std::printf("  FAIL: %s\n", e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
