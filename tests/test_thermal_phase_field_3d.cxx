// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_thermal_phase_field_3d.cxx
 * \brief F01 regression (docs/CODE_AUDIT_2026-10-18.md): the derivative
 *        dimensionality of a 3D run must come from the GLOBAL Nz, never from
 *        this rank's slab depth.
 * \author Tommaso Barani
 *
 * THE DEFECT. StabilizedSemiImplicit's constructor set
 * `derivs_.dim = (nz > 1) ? 3 : 2` with `nz` the LOCAL pencil depth. A 3D run
 * whose decomposition leaves ONE z-plane per rank therefore allocated only x/y
 * gradients, while a derivative-taking model (ThermalPhaseField) loops
 * `c < d.dim` and silently dropped every z-direction chain-rule term. The
 * spectral Laplacian still carried the z wavenumbers, so x/y transport stayed
 * right and only the z coupling vanished: a plausible-looking, wrong answer.
 * A 32x32x4 grid under np = 4 (the single-axis z split `{1,1,np}`, chosen
 * whenever np <= Nz) is exactly that case: the physics is 3D and each rank
 * holds nz = 1.
 *
 * WHY kNz = 4 AND NOT 2 (a measured correction to the first draft). The first
 * version of this test used 32x32x2 under np = 2, where the defect should have
 * been the most visible -- and the pre-fix run PASSED it to display precision.
 * The reason is a spectral degeneracy, not luck: with Nz = 2 the only non-DC
 * z-mode is the Nyquist mode, and the discrete FIRST derivative of a real
 * Nyquist mode vanishes identically at the samples (the inverse transform of
 * `i*pi*F_Nyquist` is purely imaginary). Every dim-dependent term of
 * ThermalPhaseField contains a first z-derivative, so on a 2-point z axis the
 * dropped terms are exactly zero and the gate is blind. Measured, not assumed:
 * the pre-fix np = 2 run of the Nz = 2 draft matched the fixed run to 1e-15.
 * With Nz = 4 the IC's z-content (cos(z + phase), i.e. modes +-1, not the
 * Nyquist mode) differentiates to nonzero, and the pre-fix run fails by ~1e-3.
 *
 * THE GATE. The same 3D problem -- deterministic IC with genuine z variation,
 * a 3x conductivity contrast and non-zero latent heat, parameters reused from
 * test_thermal_phase_field.cxx CASE 3 -- is run at np = 1 and np = 4. Both runs
 * are checked against GOLD values MEASURED from the FIXED code's np = 1 run
 * (they are measured numbers, not analytic ones; the tolerances are stated and
 * sized from the measured np = 1 / np = 4 spread, the m2-anchor style).
 * PRE-FIX this gate fails at np = 4 and passes at np = 1, which is the point:
 * the serial run was right and only the decomposed run dropped the z terms.
 *
 * THE PHYSICS. Fields (phi, H); T is recovered by the model. Total enthalpy is
 * the invariant: the heat equation is a divergence. The pointwise EXPANDED form
 * was NOT discretely conservative (audit F02: a folded DC drifted the total by
 * 2.90e-4 relative over these 40 steps at BOTH np); since F02's conversion
 * (docs/DESIGN_THERMAL_FLUX_TRANSPORT.md) the transport is a flux divergence
 * whose k = 0 symbol is exactly zero, and the same measurement collapses to
 * roundoff: 1.11e-15 relative at np = 1, 1.39e-16 at np = 4. The one-sided bound
 * is therefore a PRECISION pin at 1e-12 (~900x the np = 1 measurement), with the
 * pre-F02 2.90e-4 as its teeth (~3e8x): it is no longer the loose sanity bound
 * (1e-3) the F02 note left behind.
 *
 * WHAT MOVED WITH F02, AND WHY THAT IS NOT A WEAKENING. The ten anchors below
 * were re-recorded from the F02 np = 1 run: removing the spurious DC moves the
 * whole trajectory at the 1e-5 .. 1e-3 relative level (the removed drift IS
 * 2.9e-4 of the H mean, which then feeds back through the coupled phi-H
 * dynamics). The anchor ROLE is unchanged -- they exist so the np = 4 run must
 * reproduce the np = 1 run at 1e-12, which is F01's tooth -- and the re-record
 * is the same "MEASURED from the fixed tree's np = 1 run" discipline as before.
 * `thermal3d.H_mean` is now 0.4 exactly: the IC's analytic mean, conserved to
 * roundoff, which is a stronger reference than the measured 0.4001... it had
 * while the expanded form was drifting the total.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "gold.h"

namespace {

int failures = 0;

constexpr int kNx = 32;
constexpr int kNy = 32;
constexpr int kNz = 4;
constexpr double kTwoPi = 6.283185307179586;
constexpr double kDt = 5e-3;
constexpr int kSteps = 40;

// Physical parameters, reused verbatim from test_thermal_phase_field.cxx
// (its CASE 3): a 3x conductivity contrast with non-zero latent heat, so the
// z-terms of grad(alpha).grad(T) are genuinely non-trivial.
constexpr double kAlphaA = 3.0;
constexpr double kAlphaB = 1.0;
constexpr double kLatent = 0.4;
constexpr double kMelting = 1.0;
constexpr double kCp = 1.0;

void check_true(const char* what, bool ok) {
  std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

// ---- the deterministic IC ---------------------------------------------------
// phi varies in z (cos z) AND in x; H varies in x, y and z. A z-uniform IC
// would make the dropped z-derivatives vanish identically and the test
// vacuous, which is why the z variation is load-bearing. Both fields also
// carry a small (1,1,1) mode matched to the moment weight below, so the
// moment is O(0.01) instead of zero to roundoff (see THE MOMENT MODE).
//
// THE MOMENT MODE. The obvious linear-phase weight
// `sin(2*pi*(gx + 2*gy + 3*gz)/N + 0.7)` averages to ~1e-17 on a full-period
// grid (MEASURED: 1.7e-17 at np = 1 before this was changed) -- zero to
// roundoff, and therefore blind to a wrong z-plane layout or a wrong global
// index. The product weight below is a genuine (1,1,1) Fourier mode, and the
// IC terms `0.10 * W_phi` / `0.12 * W_H` overlap it to O(0.01), so the moment
// has teeth. W uses the same physical phase as the weight:
// 2*pi*g/N == x for this grid (dx = L/N on every axis).
double moment_weight(double gx, double gy, double gz) {
  return std::cos(kTwoPi * gx / kNx + 0.4) * std::cos(kTwoPi * gy / kNy - 0.3) *
         std::cos(kTwoPi * gz / kNz + 0.7);
}

/// Amplitude of the moment-matched (1,1,1) term in each field; chosen so the
/// moment lands at O(0.01), far above roundoff and far below the field scale.
constexpr double kMomentAmpPhi = 0.10;
constexpr double kMomentAmpH = 0.12;

double phi_of(double x, double y, double z) {
  return 0.5 + 0.15 * std::cos(x) + 0.1 * std::cos(z) +
         kMomentAmpPhi * std::cos(x + 0.4) * std::cos(y - 0.3) *
             std::cos(z + 0.7);
}
double enthalpy_of(double x, double y, double z) {
  return 0.4 + 0.05 * std::cos(z + 0.3) +
         kMomentAmpH * std::cos(x + 0.4) * std::cos(y - 0.3) *
             std::cos(z + 0.7);
}

/// Per-field signatures, all GLOBAL (MPI_Allreduce'd): mean, l2 norm, min,
/// max, and a position-sensitive 3D moment
///   M = < f * cos(2*pi*gx/Nx + 0.4) cos(2*pi*gy/Ny - 0.3) cos(2*pi*gz/Nz + 0.7) >
/// evaluated at the GLOBAL indices, so a decomposition error cannot hide in
/// an index-space shift. The weight is the product form (a single linear
/// phase averages to zero to roundoff on a full-period grid: blind), and the
/// IC carries the matched mode so M is O(0.01).
struct Stats {
  double mean{0.0};
  double l2{0.0};
  double min{0.0};
  double max{0.0};
  double moment{0.0};
};

Stats measure(const alouette::StabilizedSemiImplicit& solver, int field) {
  const alouette::Field<double>& f = solver.field(field);
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const int z0 = solver.local_z0();

  double sum = 0.0;
  double sq = 0.0;
  double mom = 0.0;
  double lo = 1e300;
  double hi = -1e300;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double v = f.host(i, j, k);
        sum += v;
        sq += v * v;
        lo = std::min(lo, v);
        hi = std::max(hi, v);
        const double gx = static_cast<double>(x0 + i);
        const double gy = static_cast<double>(y0 + j);
        const double gz = static_cast<double>(z0 + k);
        mom += v * moment_weight(gx, gy, gz);
      }
    }
  }
  double counts[4] = {sum, sq, mom,
                      static_cast<double>(nx) * ny * nz};
  double red[4] = {};
  MPI_Allreduce(counts, red, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  double glo = 0.0;
  double ghi = 0.0;
  MPI_Allreduce(&lo, &glo, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&hi, &ghi, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

  Stats s;
  s.mean = red[0] / red[3];
  s.l2 = std::sqrt(red[1] / red[3]);
  s.min = glo;
  s.max = ghi;
  s.moment = red[2] / red[3];
  return s;
}

}  // namespace

/**
 * \brief Test body. All Field allocations live here, so they are destroyed
 *        before Runtime::finalize().
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  int np = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  alouette::ThermalPhaseFieldParams p;
  p.alpha_alpha = kAlphaA;
  p.alpha_beta = kAlphaB;
  p.latent = kLatent;
  p.melting = kMelting;
  p.cp = kCp;
  alouette::ThermalPhaseField model(p);

  const alouette::SpectralGrid grid(kNx, kNy, kNz, kTwoPi, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);

  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const int z0 = solver.local_z0();
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  const int nz = solver.field(0).extent(2);
  std::printf("np=%d: local slab %dx%dx%d of %dx%dx%d\n", np, nx, ny, nz, kNx,
              kNy, kNz);

  // The F01 configuration itself: under decomposition each rank must hold ONE
  // z-plane while the physics remains 3D. If a future decomposition change made
  // the local slab 3D here, this test would stop covering F01 -- so it is
  // asserted rather than assumed.
  if (np > 1) {
    check_true("one z-plane per rank (the F01 configuration)",
               nz == 1 && grid.Nz == kNz);
  }

  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = static_cast<double>(x0 + i) * grid.dx;
        const double y = static_cast<double>(y0 + j) * grid.dy;
        const double z = static_cast<double>(z0 + k) * grid.dz;
        solver.field(0).host(i, j, k) = phi_of(x, y, z);
        solver.field(1).host(i, j, k) = enthalpy_of(x, y, z);
      }
    }
  }

  const Stats H0 = measure(solver, 1);
  for (int n = 0; n < kSteps; ++n) {
    solver.step();
  }
  const Stats phi = measure(solver, 0);
  const Stats H = measure(solver, 1);

  std::printf(
      "After %d steps (t=%.3f), np=%d:\n", kSteps, solver.time(), np);
  std::printf("  phi: mean %.15g l2 %.15g min %.15g max %.15g moment %.15g\n",
              phi.mean, phi.l2, phi.min, phi.max, phi.moment);
  std::printf("  H  : mean %.15g l2 %.15g min %.15g max %.15g moment %.15g\n",
              H.mean, H.l2, H.min, H.max, H.moment);

  // ---- the anchors ----------------------------------------------------------
  // MEASURED from the F02 tree's np = 1 run (they are not analytic values;
  // that is why they are pinned with the tolerance stated below, sized from the
  // measured np = 1 / np = 4 spread, which is at most 1 ulp: the largest
  // printed discrepancy (computed vs the rounded reference constant) is
  // 2.6e-15 relative, the m2-anchor discipline, where the parallel runs
  // reproduce the serial anchors at display precision).
  //
  // RE-RECORDED at the F02 conversion (docs/DESIGN_THERMAL_FLUX_TRANSPORT.md):
  // the flux-divergence transport removes the folded DC that the expanded form
  // leaked, which moved these numbers by 1e-5 .. 1e-3 relative -- except
  // H_mean, which is now the IC's analytic 0.4 (conserved to roundoff) instead
  // of 0.400116068394371 (0.4 plus the drift). The ROLE is unchanged: this is
  // the F01 tooth, and it is the np = 4 vs np = 1 agreement at 1e-12 that
  // carries it, not the values themselves.
  //
  // The tolerance is RELATIVE (gold::check): 1e-12 gives ~380x headroom over
  // that 2.6e-15 worst case. PRE-FIX F01 the np = 4 run (nz = 1 locally,
  // derivs_.dim = 2) misses these by 4.4e-05 .. 7.1e-03 (measured: see the
  // pre-fix evidence in the audit log): the z coupling of grad(alpha).grad(T)
  // is gone, which is what this gate is for.
  constexpr double kAnchorTol = 1e-12;
  struct Anchor {
    const char* name;
    double computed;
    double reference;
  };
  const Anchor anchors[] = {
      {"thermal3d.phi_mean", phi.mean, 0.546483173813344},
      {"thermal3d.phi_l2", phi.l2, 0.565371708137995},
      {"thermal3d.phi_min", phi.min, 0.189002926844284},
      {"thermal3d.phi_max", phi.max, 0.872055195692826},
      {"thermal3d.phi_moment", phi.moment, 0.0127927236078982},
      {"thermal3d.H_mean", H.mean, 0.4},
      {"thermal3d.H_l2", H.l2, 0.40075253141807},
      {"thermal3d.H_min", H.min, 0.352781129634378},
      {"thermal3d.H_max", H.max, 0.451188018728481},
      {"thermal3d.H_moment", H.moment, -0.000151099769599109},
  };
  for (const Anchor& a : anchors) {
    failures += gold::check(a.name, a.computed, a.reference, kAnchorTol);
  }

  // ---- the physical invariant: total enthalpy is conserved -----------------
  // One-sided. The heat equation is a divergence in the continuum, and since
  // F02's conversion (docs/DESIGN_THERMAL_FLUX_TRANSPORT.md) the transport is
  // discretely one too: `div(alpha grad T)` is assembled as `sum_c i k_c
  // FT(J_c)`, whose k = 0 symbol is exactly zero, so the total cannot move
  // whatever the flux samples fold. MEASURED with this 3D IC over 40 steps:
  // 1.11e-15 relative at np = 1 and 1.39e-16 at np = 4 (the FFT round trip).
  // The pre-F02 EXPANDED pointwise form (alpha lap T + grad(alpha).grad T) was
  // NOT conservative: its folded DC drifted this same quantity by 2.90e-4
  // relative at BOTH np (audit F02, reproduced independently there). The bound
  // is therefore a PRECISION pin at 1e-12 -- ~900x the measurement, ~3e8x
  // below the pre-F02 drift -- and not the loose 1e-3 sanity bound the audit
  // fixed while the expanded form was still in place. It remains deliberately
  // NOT the F01 tooth: the anchors above are, since a decomposition defect
  // need not show up in a mean at all.
  const double h_drift = std::abs(H.mean - H0.mean) / std::abs(H0.mean);
  std::printf("  mean H drift over %d steps: %.3e (relative)\n", kSteps,
              h_drift);
  failures += gold::check_le("thermal3d.h_mean_drift", h_drift, 1e-12);

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf(
      "PASS: 3D thermal phase field, derivative dimension from the GLOBAL Nz "
      "(F01)\n");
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
