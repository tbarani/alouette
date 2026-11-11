// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_pore_migration_affine.cxx
 * \brief The coupled held-gradient (affine) mode of PoreMigration: the kernels
 *        against an independent affine transcription, the migration under a
 *        held mean gradient, the seam-isolation comparison and the np 1/2/4
 *        rank invariance.
 * \author Tommaso Barani
 */
#include "alouette/core/Collective.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "gold.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// WHAT THIS FILE CHECKS, AND THE AFFINE CONVENTIONS THAT MAKE IT CHECKABLE.
//
// docs/DESIGN_PORE_MIGRATION.md section 11 item 10's held-ends hook: the model
// can now carry a held MEAN temperature gradient in a COUPLED run. Field 1 is
// the PERIODIC temperature T_periodic and the physical temperature is
//
//   Theta(y) = T_periodic - imposed_gradient (y - Ly/2),
//   E        = (0, -imposed_gradient, 0),
//
// formed per cell from the caller-owned PoreGeometryLayout (a layout
// descriptor, not a coordinate field; 2D y-directed only). Every
// temperature-dependent thermodynamic quantity is evaluated at Theta, and the
// concentration flux's chain rule gains psi_T E_y. The four legs:
//
//   kernel          `explicit_rhs`/`flux_density`/`derived_field("Theta")`
//                   against an INDEPENDENT hand transcription of the affine
//                   thermodynamics (the M3 kernel-vs-callable rule), on a
//                   NON-UNIFORM state with a NON-ZERO global y offset, with
//                   drop-one-term negative controls (the thermodynamics at
//                   T_periodic instead of Theta; the psi_T E term omitted);
//                   plus the missing-geometry and 3D refusals.
//   migration       the pore's centroid velocity under a held gradient, on
//                   the G6 fixture (256^2, thickness 0.15, dt 1e-3, 400
//                   steps, the steps-100..400 fit): the SI sign of
//                   d psi_eq/dT (dH = 5 R T_ref), the +-E parity, the E = 0
//                   free control (no drive -> no migration) and the mass
//                   bookkeeping. Velocities are RECORDED; the DIRECTION, the
//                   parity and the control bound are checked.
//   seam            the seam-isolation comparison the oracle's advice pass
//                   asked for: the affine run against the free periodic run
//                   whose T0 is the phase-3 RAMP profile (the section-5
//                   alternative) with the SAME centre slope and its linear
//                   segment widened by 3 eps, so the two physical
//                   temperatures agree through the pore AND the surrounding
//                   solid; the free run EVOLVES its temperature (a frozen
//                   profile is a different physical model and was measured
//                   3.7x slower, so it cannot referee a seam treatment). The
//                   oracle's two budget NUMBERS are kept as EXPLICITLY
//                   AMENDED REGRESSION checks at the matched snapshot time
//                   (the gas-side potential difference <= 1% of the imposed
//                   driving contrast, the centroid-velocity difference
//                   <= 5%); they are regression pins, NOT a demonstrated
//                   seam budget. The original full-interface seam-budget
//                   CLAIM is UNRESOLVED and recorded as such: the metric was
//                   chosen after the measurement, and the long-window 30.7%
//                   velocity difference is consistent with, not proof of,
//                   the free-mean loading decay. Every number, the
//                   long-window ones included, is a GOLD record.
//   global_3d /     two MPI regressions (np = 2): a 3D GLOBAL grid
//   collective      decomposed into one-plane slabs (local nz == 1 on every
//                   rank, FieldDerivatives::dim == 3) must refuse in affine
//                   mode; and a rank-asymmetric missing layout (one rank
//                   never called set_geometry) must refuse on EVERY rank
//                   through the collective guard, not hang.
//   rank_invariance np 1/2/4 on a small affine migration state, with a
//                   per-rank geometry: the np=1 anchor is an HDF5 checkpoint,
//                   the np=2/4 legs memcmp their slabs against it, and the
//                   per-rank local_y0 is asserted NON-ZERO somewhere.
//
// THE SIGN CONVENTION, stated once and used everywhere: E = (0,
// -imposed_gradient, 0) and Theta = T_periodic - imposed_gradient (y - Ly/2).
// A POSITIVE imposed_gradient therefore makes Theta DECREASE with y: the HOT
// face is the -y face. With the SI sign of d psi_eq/dT (> 0) the equilibrium
// potential is higher where Theta is higher, and the pore migrates toward the
// HOT face -- the -y face for +E. The migration leg pins that end to end and
// its mirror image.
//
// The thermodynamic transcriptions below are INDEPENDENT of the model's
// callables: typed from the reference (SLOTH/PoroMigration) and the design
// note, exactly as `pore_migration.constitutive` and
// `pore_migration.thermal_kernel` do, so a kernel and a callable that drift
// together cannot hide here.
// ---------------------------------------------------------------------------
namespace {

int failures = 0;

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kPi = 3.141592653589793238462643383279502884;
/// Floor for a relative denominator, so a zero reference cannot divide by zero.
constexpr double kTiny = 1e-300;
/// Fields of the model, in its fixed layout (phi, T, rho).
constexpr int kFields = 3;
/// Derivative axes of the 2D gates.
constexpr int kDim = 2;

/// Grid points of the kernel fixture.
constexpr int kKernelN = 32;
/// The kernel fixture's NON-ZERO global y offset: it simulates a rank whose
/// slab starts at global row 7, which is what exercises the offset arithmetic.
constexpr int kKernelLocalY0 = 7;
/// The kernel fixture's held gradient.
constexpr double kKernelGradient = 0.05;

/// Grid points of the migration and seam fixtures (the G6 256^2 box).
constexpr int kMigrationN = 256;
/// Interface width of the migration fixtures (the nondim set's 0.15).
constexpr double kThickness = 0.15;
/// Pore radius, in the units of the 2 pi box.
constexpr double kRadius = 1.0;
/// Time step (the G6 pin: 1e-3 against the explicit bound 1.25e-2).
constexpr double kDt = 1.0e-3;
/// Steps per migration leg.
constexpr int kSteps = 400;
/// Centroid sampling period.
constexpr int kSampleEvery = 10;
/// First sample of the fitted velocity window (the G6 window).
constexpr int kFitFromStep = 100;
/// The held gradient of the migration and seam legs.
constexpr double kAffineGradient = 0.05;
/**
 * \brief The evaporation enthalpy of the SI-sign legs, in units of R T_ref.
 *
 * d psi_eq/dT = dH/T^2 - 2.5 R/T is positive iff dH > 2.5 R T_ref; 5 is the
 * G6 hotside leg's value and sits at twice that threshold.
 */
constexpr double kWarmEnthalpy = 5.0;

/**
 * \brief The direction floor, in length per unit time.
 *
 * The G6 floor: the measured driven velocities are ~1e-2, the E = 0 control's
 * centroid drift ~1e-15, so 1e-4 pins a direction, not a magnitude.
 */
constexpr double kDirectionFloor = 1.0e-4;
/// Transverse drift bound, relative to Lx (the G6 pin).
constexpr double kTransverseTol = 1.0e-12;
/// Mirror-leg symmetry bound on the signed velocities (the G6 pin).
constexpr double kParityTol = 1.0e-6;
/// Mass bookkeeping bound, relative to the accumulated source (the G6 pin).
constexpr double kBookkeepingTol = 1.0e-6;
/// Bound on the E = 0 control's velocity, relative to the driven legs'.
constexpr double kControlVelocityFraction = 0.2;

/**
 * \brief The seam gate's potential REGRESSION bound, relative to the imposed
 *        driving contrast.
 *
 * |d psi_eq/dT| * 2R|G| at the nondim warm set: 2.5 * 2 * 1 * 0.05 = 0.25, so
 * 1% is 2.5e-3 in psi units. AMENDED (post-review): this is the oracle advice
 * pass's number, kept as a REGRESSION pin at the matched snapshot time on the
 * GAS SIDE of the band. It is NOT a demonstrated full-interface seam budget:
 * the metric was chosen after the measurement, so the claim it once carried is
 * unresolved (see the gate's documentation and docs section 9 G9).
 */
constexpr double kSeamPotentialBudget = 1.0e-2;
/**
 * \brief The seam gate's velocity REGRESSION bound, relative.
 *
 * AMENDED (post-review) in the same sense as kSeamPotentialBudget: a
 * regression pin at the matched snapshot time, not a seam-budget claim.
 */
constexpr double kSeamVelocityBudget = 5.0e-2;

/// A boolean check in the same PASS/FAIL shape as the numeric ones.
void check_true(const char* what, bool ok) {
  std::printf("  %-68s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

/// Expect `fn` to throw std::invalid_argument; count one check either way.
template <typename Fn>
void expect_invalid(const char* what, Fn&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check_true(what, threw);
}

// ---------------------------------------------------------------------------
// The independent transcriptions of the reference's thermodynamics.
// ---------------------------------------------------------------------------

/// The reference constants the transcriptions need (the non-dimensional set).
struct Thermo {
  double R;           ///< Molar gas constant.
  double NA;          ///< Avogadro constant.
  double H;           ///< Planck constant.
  double M;           ///< Molar mass.
  double p0;          ///< Saturation-pressure prefactor.
  double dH;          ///< Evaporation enthalpy.
  double k;           ///< Curvature ratio.
  double rhos;        ///< Physical solid concentration (AC driving force).
  double rhos_tilde;  ///< Scaled solid concentration (the law and the latent).
};

Thermo nondim_thermo() {
  return Thermo{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0e4, 1.0, 1.0e-3};
}

double p_of(double phi) {
  return phi * phi * phi * (6.0 * phi * phi - 15.0 * phi + 10.0);
}
double pp_of(double phi) {
  return 30.0 * phi * phi * (1.0 - phi) * (1.0 - phi);
}
double ppp_of(double phi) {
  return 60.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi);
}
double p_clamped_of(double phi) {
  return std::min(1.0, std::max(0.0, p_of(phi)));
}
double pp_clamped_of(double phi) {
  return (phi > 0.0 && phi < 1.0) ? pp_of(phi) : 0.0;
}
double ppp_clamped_of(double phi) {
  return (phi > 0.0 && phi < 1.0) ? ppp_of(phi) : 0.0;
}
double rv_of(const Thermo& c, double T) {
  const double RT = c.R * T;
  return c.p0 / RT * std::exp(-c.dH / RT);
}
double drv_of(const Thermo& c, double T) {
  return rv_of(c, T) * (-1.0 / T + c.dH / (c.R * T * T));
}
double rv_second_of(const Thermo& c, double T) {
  const double gg = -1.0 / T + c.dH / (c.R * T * T);
  const double gg_prime = 1.0 / (T * T) - 2.0 * c.dH / (c.R * T * T * T);
  return rv_of(c, T) * (gg * gg + gg_prime);
}
double av_of(const Thermo& c, double T) { return c.R * T / rv_of(c, T); }
double as_of(const Thermo& c, double T) { return c.k * av_of(c, T); }
double psi_eq_of(const Thermo& c, double T) {
  const double molecular_mass = c.M / c.NA;
  const double boltzmann = c.R / c.NA;
  return c.R * (std::log(c.NA * rv_of(c, T)) +
                1.5 * std::log(c.H * c.H /
                               (kTwoPi * molecular_mass * boltzmann * T)));
}
double dpsi_eq_dT_of(const Thermo& c, double T) {
  return c.dH / (T * T) - 2.5 * c.R / T;
}
double chi_of(const Thermo& c, double phi, double T) {
  return p_clamped_of(phi) / as_of(c, T) +
         (1.0 - p_clamped_of(phi)) / av_of(c, T);
}
double rho_eq_of(const Thermo& c, double phi, double T) {
  return p_clamped_of(phi) * c.rhos_tilde +
         (1.0 - p_clamped_of(phi)) * rv_of(c, T);
}
double drho_eq_dphi_of(const Thermo& c, double phi, double T) {
  return pp_clamped_of(phi) * (c.rhos_tilde - rv_of(c, T));
}
double drho_eq_dT_of(const Thermo& c, double phi, double T) {
  return (1.0 - p_clamped_of(phi)) * drv_of(c, T);
}
double d_inv_av_of(const Thermo& c, double T) {
  return rv_of(c, T) / c.R *
         (c.dH / (c.R * T * T * T) - 2.0 / (T * T));
}
double dchi_dphi_of(const Thermo& c, double phi, double T) {
  return pp_clamped_of(phi) * (1.0 / as_of(c, T) - 1.0 / av_of(c, T));
}
double dchi_dT_of(const Thermo& c, double phi, double T) {
  const double d_inv = d_inv_av_of(c, T);
  return p_clamped_of(phi) * d_inv / c.k +
         (1.0 - p_clamped_of(phi)) * d_inv;
}
double psi_of_test(const Thermo& c, double phi, double rho, double T) {
  return psi_eq_of(c, T) +
         (rho - rho_eq_of(c, phi, T)) / (T * chi_of(c, phi, T));
}
double dpsi_drho_test(const Thermo& c, double phi, double T) {
  return 1.0 / (T * chi_of(c, phi, T));
}
double dpsi_dphi_test(const Thermo& c, double phi, double rho, double T) {
  const double psi = psi_of_test(c, phi, rho, T);
  return -(drho_eq_dphi_of(c, phi, T) +
           T * (psi - psi_eq_of(c, T)) * dchi_dphi_of(c, phi, T)) /
         (T * chi_of(c, phi, T));
}
double dpsi_dT_test(const Thermo& c, double phi, double rho, double T) {
  const double psi = psi_of_test(c, phi, rho, T);
  const double chi = chi_of(c, phi, T);
  return dpsi_eq_dT_of(c, T) -
         (drho_eq_dT_of(c, phi, T) +
          (psi - psi_eq_of(c, T)) * (chi + T * dchi_dT_of(c, phi, T))) /
             (T * chi);
}
double rho_T_test(const Thermo& c, double phi, double rho, double T) {
  return -T * chi_of(c, phi, T) * dpsi_dT_test(c, phi, rho, T);
}
double theta_ref_direct(const Thermo& c, double phi, double psi, double T) {
  return (1.0 - p_clamped_of(phi)) * rv_of(c, T) / T * (1.5 - psi / c.R) +
         psi * chi_of(c, phi, T);
}
double mobility_of_test(const Thermo& c, double phi, double T, double xi,
                        double diffu, int q_order) {
  double q = 0.0;
  if (q_order == 1) {
    q = phi;
  } else if (q_order == 3) {
    q = phi * phi * (3.0 - 2.0 * phi);
  } else {
    q = p_of(phi);
  }
  q = std::min(1.0, std::max(0.0, q));
  return (1.0 - q) * xi * diffu * rv_of(c, T) / c.R;
}
double well_prime_of(double phi, double omega) {
  return 2.0 * omega * phi * (1.0 - phi) * (1.0 - 2.0 * phi);
}

/**
 * \brief The cell's physical coordinate along y: the affine convention.
 * \param layout The caller-owned layout.
 * \param j The cell's LOCAL y index.
 * \return `origin_y + (local_y0 + j) dy`.
 */
double y_of(const alouette::PoreGeometryLayout& layout, int j) {
  return layout.origin_y +
         static_cast<double>(layout.local_y0 + j) * layout.dy;
}

/**
 * \brief The physical temperature of a cell in the affine mode.
 * \param layout The layout (`ly` and the coordinate).
 * \param j The cell's LOCAL y index.
 * \param T_periodic The cell's field-1 value.
 * \param gradient The held gradient (`imposed_gradient`).
 * \return `T_periodic - gradient (y - ly/2)`.
 */
double theta_of(const alouette::PoreGeometryLayout& layout, int j,
                double T_periodic, double gradient) {
  return T_periodic - gradient * (y_of(layout, j) - 0.5 * layout.ly);
}

/**
 * \brief The layout of a SERIAL gate: origin 0, the grid's own spacing.
 * \param ny Grid points along y.
 * \param ly Period length along y.
 * \return The layout.
 */
alouette::PoreGeometryLayout serial_layout(int ny, double ly) {
  alouette::PoreGeometryLayout layout;
  layout.origin_y = 0.0;
  layout.dy = ly / static_cast<double>(ny);
  layout.ly = ly;
  layout.local_y0 = 0;
  layout.ny = ny;
  return layout;
}

// ---------------------------------------------------------------------------
// Shared measurement helpers (the G6 pattern).
// ---------------------------------------------------------------------------

/**
 * \brief Neumaier-compensated accumulator (the M-b/M-c gates' accumulator).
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

/// The pore fraction's first moment, both axes, and its total weight.
struct Centroid {
  double x{0.0};       ///< x coordinate of the first moment.
  double y{0.0};       ///< y coordinate of the first moment.
  double weight{0.0};  ///< `sum (1 - phi)` over the grid.
};

/**
 * \brief The centroid of the pore fraction `1 - phi`, on both axes.
 *
 * The M-c trapezoidal-seam convention on both axes (the periodic seam node is
 * weighted at `L/2`), so a profile symmetric about `L/2` node-wise has its
 * centroid exactly at `L/2`.
 *
 * \param phi The order parameter, in this rank's local slab.
 * \param grid The solver's authoritative grid.
 * \return The centroid and the pore weight.
 * \throws std::runtime_error If the pore fraction has vanished.
 */
Centroid pore_centroid(const alouette::Field<double>& phi,
                       const alouette::SpectralGrid& grid) {
  KahanSum local_w;
  KahanSum local_xw;
  KahanSum local_yw;
  for (int j = 0; j < phi.extent(1); ++j) {
    const int gj = grid.oy0 + j;
    const double y =
        (gj == 0) ? (0.5 * grid.Ly) : (static_cast<double>(gj) * grid.dy);
    for (int i = 0; i < phi.extent(0); ++i) {
      const int gi = grid.ox0 + i;
      const double x =
          (gi == 0) ? (0.5 * grid.Lx) : (static_cast<double>(gi) * grid.dx);
      const double w = 1.0 - phi.host(i, j);
      local_w.add(w);
      local_xw.add(x * w);
      local_yw.add(y * w);
    }
  }
  Centroid c;
  c.weight = global_sum(local_w.value());
  if (!(c.weight > 0.0)) {
    throw std::runtime_error(
        "pore_migration.affine: the pore fraction has vanished");
  }
  c.x = global_sum(local_xw.value()) / c.weight;
  c.y = global_sum(local_yw.value()) / c.weight;
  return c;
}

/**
 * \brief Least-squares slope of `u(t)` (the fitted centroid velocity).
 * \param t Sample times.
 * \param u Sample values.
 * \return `sum (t-tbar)(u-ubar) / sum (t-tbar)^2`.
 */
double lsq_slope(const std::vector<double>& t, const std::vector<double>& u) {
  if (t.size() != u.size() || t.size() < 2) {
    throw std::invalid_argument("lsq_slope: need at least two paired samples");
  }
  double tbar = 0.0;
  double ubar = 0.0;
  for (std::size_t i = 0; i < t.size(); ++i) {
    tbar += t[i];
    ubar += u[i];
  }
  tbar /= static_cast<double>(t.size());
  ubar /= static_cast<double>(u.size());
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < t.size(); ++i) {
    num += (t[i] - tbar) * (u[i] - ubar);
    den += (t[i] - tbar) * (t[i] - tbar);
  }
  return num / den;
}

/**
 * \brief The initial pore: `phi = 1/2 (1 + tanh(2 (r - R)/eps))`.
 * \param phi Output: field 0, this rank's local slab.
 * \param grid The solver's authoritative grid.
 * \param thickness The interface width `eps`.
 * \param radius The pore radius `R`.
 */
void fill_pore(alouette::Field<double>& phi,
               const alouette::SpectralGrid& grid, double thickness,
               double radius) {
  const double cx = 0.5 * grid.Lx;
  const double cy = 0.5 * grid.Ly;
  for (int j = 0; j < phi.extent(1); ++j) {
    const double y = static_cast<double>(grid.oy0 + j) * grid.dy;
    for (int i = 0; i < phi.extent(0); ++i) {
      const double x = static_cast<double>(grid.ox0 + i) * grid.dx;
      const double r = std::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy));
      phi.host(i, j) = 0.5 + 0.5 * std::tanh(2.0 * (r - radius) / thickness);
    }
  }
}

/**
 * \brief The ramp profile laid down over the LOCAL slab through the model's
 *        own initial-condition helper (the section-5 alternative).
 * \param T Output: field 1, this rank's local slab.
 * \param grid The solver's authoritative grid.
 * \param params The model parameters (`temp_ref`; `grad_temp` is replaced).
 * \param gradient The signed ramp slope `grad_temp`.
 * \param radius The linear segment's half-width (the pore radius for the
 *        narrow form; `R + 3 eps` for the form that also covers the
 *        surrounding solid).
 */
void fill_temperature_ramp(alouette::Field<double>& T,
                           const alouette::SpectralGrid& grid,
                           const alouette::PoreMigrationParams& params,
                           double gradient, double radius = kRadius) {
  alouette::PoreMigrationParams ramp = params;
  ramp.grad_temp = gradient;
  for (int j = 0; j < T.extent(1); ++j) {
    const double y = static_cast<double>(grid.oy0 + j) * grid.dy;
    const double value = alouette::PoreMigration::initial_temperature(
        y, grid.Ly, radius, ramp,
        alouette::PoreMigration::TemperatureProfile::Ramp);
    for (int i = 0; i < T.extent(0); ++i) {
      T.host(i, j) = value;
    }
  }
}

/**
 * \brief The spectral first derivatives and Laplacians of the live fields.
 *
 * The same composition the integrator runs: `lap u = IFFT(-k^2 uhat)` and
 * `grad_c u = IFFT(i k_c uhat)` over the backend's SPECTRAL box, every
 * wavenumber read at the GLOBAL index (the M2 lesson). The derivative slabs
 * are what the model's flux and source consume, so the diagnostics below see
 * the SAME functional the solver applies.
 *
 * \param grid The solver's grid.
 * \param fft The backend (the solver's own kind).
 * \param u The live fields.
 * \param grad Output: `kFields * kDim` slabs, indexed `a * kDim + c`.
 * \param lap Output: one slab per field.
 */
void spectral_derivatives(const alouette::SpectralGrid& grid,
                          alouette::FftBackend& fft,
                          const alouette::ConstFields& u,
                          std::vector<alouette::Field<double>>& grad,
                          std::vector<alouette::Field<double>>& lap) {
  const std::array<int, 3> slow = fft.outbox_low();
  const std::array<int, 3> shigh = fft.outbox_high();
  const int snx = shigh[0] - slow[0] + 1;
  const int sny = shigh[1] - slow[1] + 1;
  const int snz = shigh[2] - slow[2] + 1;
  alouette::Field<std::complex<double>> uhat("uhat", snx, sny, snz);
  alouette::Field<std::complex<double>> work("work", snx, sny, snz);
  for (int a = 0; a < kFields; ++a) {
    fft.forward(u[static_cast<std::size_t>(a)].get().data(), uhat.data());
    for (int k = 0; k < snz; ++k) {
      for (int j = 0; j < sny; ++j) {
        for (int i = 0; i < snx; ++i) {
          const double k2 = grid.ksq(i, j, k);
          work.host(i, j, k) =
              std::complex<double>(-k2, 0.0) * uhat.host(i, j, k);
        }
      }
    }
    fft.inverse(work.data(), lap[static_cast<std::size_t>(a)].data());
    for (int c = 0; c < kDim; ++c) {
      for (int k = 0; k < snz; ++k) {
        for (int j = 0; j < sny; ++j) {
          for (int i = 0; i < snx; ++i) {
            const double kc = (c == 0) ? grid.kx_at(i) : grid.ky_at(j);
            work.host(i, j, k) =
                std::complex<double>(0.0, kc) * uhat.host(i, j, k);
          }
        }
      }
      fft.inverse(work.data(),
                  grad[static_cast<std::size_t>(a * kDim + c)].data());
    }
  }
}

// ---------------------------------------------------------------------------
// LEG 1: the affine kernels against an independent transcription
// ---------------------------------------------------------------------------

/**
 * \brief One non-uniform affine state, with its analytic derivatives.
 *
 * The state is built in terms of the PHYSICAL coordinate y (the geometry's
 * `local_y0` included), so a rank-offset error in the model's Theta shows up
 * as a mismatch against the transcription below.
 */
struct AffineCell {
  double phi;      ///< Order parameter.
  double T_p;      ///< Field 1 (T_periodic).
  double rho;      ///< Concentration.
  double theta;    ///< The physical temperature.
  double dphi_dx;  ///< d phi/dx.
  double dphi_dy;  ///< d phi/dy.
  double gT_x;     ///< d T_p/dx.
  double gT_y;     ///< d T_p/dy.
  double grho_x;   ///< d rho/dx.
  double grho_y;   ///< d rho/dy.
  double lap_phi;  ///< lap phi.
  double lap_T;    ///< lap T_p (== lap Theta).
  double lap_rho;  ///< lap rho.
};

/**
 * \brief Build the analytic affine state at one cell.
 * \param x The physical x coordinate.
 * \param y The physical y coordinate.
 * \param theta The physical temperature at the cell.
 * \param gradient The held gradient.
 * \param c The transcribed constants.
 * \param thickness The interface width (sets omega).
 * \param sigma The interface energy (sets omega).
 * \return The state and its derivatives.
 */
AffineCell affine_state(double x, double y, double theta, double gradient,
                        const Thermo& c, double thickness, double sigma) {
  const double cx = std::cos(x);
  const double sx = std::sin(x);
  const double cy = std::cos(y);
  const double sy = std::sin(y);
  const double c2x = std::cos(2.0 * x);
  const double s2x = std::sin(2.0 * x);
  AffineCell s{};
  s.phi = 0.5 + 0.2 * cx + 0.1 * sy;
  s.T_p = 0.8 + 0.1 * cy;
  s.theta = theta;
  const double pert = 0.01 * c2x * sy;
  s.rho = rho_eq_of(c, s.phi, theta) + pert;
  s.dphi_dx = -0.2 * sx;
  s.dphi_dy = 0.1 * cy;
  s.gT_x = 0.0;
  s.gT_y = -0.1 * sy;
  const double dtheta_dy = s.gT_y - gradient;
  const double dreq_dphi = drho_eq_dphi_of(c, s.phi, theta);
  const double dreq_dT = drho_eq_dT_of(c, s.phi, theta);
  s.grho_x = dreq_dphi * s.dphi_dx - 0.02 * s2x * sy;
  s.grho_y = dreq_dphi * s.dphi_dy + dreq_dT * dtheta_dy +
             0.01 * c2x * cy;
  s.lap_phi = -0.2 * cx - 0.1 * sy;
  s.lap_T = -0.1 * cy;
  const double dreq_phiphi =
      ppp_clamped_of(s.phi) * (c.rhos_tilde - rv_of(c, theta));
  const double dreq_phiT = -pp_clamped_of(s.phi) * drv_of(c, theta);
  const double dreq_TT = (1.0 - p_clamped_of(s.phi)) * rv_second_of(c, theta);
  const double grad_phi_sq =
      s.dphi_dx * s.dphi_dx + s.dphi_dy * s.dphi_dy;
  const double grad_theta_sq = s.gT_x * s.gT_x + dtheta_dy * dtheta_dy;
  const double dot = s.dphi_dx * s.gT_x + s.dphi_dy * dtheta_dy;
  const double lap_rho_eq = dreq_dphi * s.lap_phi +
                            dreq_phiphi * grad_phi_sq +
                            2.0 * dreq_phiT * dot + dreq_dT * s.lap_T +
                            dreq_TT * grad_theta_sq;
  s.lap_rho = lap_rho_eq - 0.05 * c2x * sy;
  (void)sigma;
  (void)thickness;
  return s;
}

/**
 * \brief The transcribed affine densities and fluxes at one cell.
 *
 * Every temperature argument is `theta`; the negative controls re-evaluate the
 * same expressions at `T_p` (the "wrong" temperature) and without the psi_T E
 * term in the concentration flux.
 */
struct AffineReference {
  double n0{0.0};           ///< N_phi at Theta.
  double n1{0.0};           ///< N_T at Theta (its latent source reads d_t phi).
  double n2{0.0};           ///< N_rho at Theta.
  double n0_tp{0.0};        ///< N_phi with the thermodynamics at T_periodic.
  double n1_tp{0.0};        ///< N_T with the thermodynamics at T_periodic.
  double n2_tp{0.0};        ///< N_rho with the thermodynamics at T_periodic.
  double jx{0.0};           ///< J_rho,x at Theta (grad Theta = grad T + E).
  double jy{0.0};           ///< J_rho,y ...
  double jy_no_e{0.0};      ///< J_rho,y without the psi_T E term.
  double jTx{0.0};          ///< J_T,x.
  double jTy{0.0};          ///< J_T,y.
};

/**
 * \brief Evaluate the transcription and its two negative controls.
 * \param s The cell state.
 * \param c The transcribed constants.
 * \param p The model parameters (the coefficient set).
 * \param gradient The held gradient.
 * \return The reference values.
 */
AffineReference affine_reference(const AffineCell& s, const Thermo& c,
                                 const alouette::PoreMigrationParams& p,
                                 double gradient) {
  const double omega = 12.0 * p.sigma / p.thickness;
  const double lambda = 1.5 * p.sigma * p.thickness;
  const double latent_scale = p.xi * p.rhos_tilde;
  const double d_ref = p.reference_diffusivity_rho < 0.0
                           ? 0.5 * p.xi * p.diffusivity_vapor
                           : p.reference_diffusivity_rho;
  const double a_t = p.reference_diffusivity_T < 0.0
                         ? 0.5 * (p.kappa_s * p.xi / p.cp_s +
                                  p.kappa_g * p.xi / p.cp_g)
                         : p.reference_diffusivity_T;
  const double p_cl = p_clamped_of(s.phi);
  const double pp_cl = pp_clamped_of(s.phi);
  const double kcond = (p_cl * p.kappa_s + (1.0 - p_cl) * p.kappa_g) * p.xi;
  const double cp = p_cl * p.cp_s + (1.0 - p_cl) * p.cp_g;
  const double e_y = -gradient;
  const double dtheta_dy = s.gT_y + e_y;
  const double F_x = kcond * s.gT_x;
  const double F_y = kcond * dtheta_dy;
  const double dcdphi = pp_cl * (p.cp_s - p.cp_g);
  const double corr =
      (F_x * dcdphi * s.dphi_dx + F_y * dcdphi * s.dphi_dy) / (cp * cp);
  const double dkdphi = pp_cl * (p.kappa_s - p.kappa_g) * p.xi;

  const auto densities_at = [&](double T, double* n0, double* n2) {
    const double psi = psi_of_test(c, s.phi, s.rho, T);
    const double q =
        -p.mobility * well_prime_of(s.phi, omega) +
        p.mobility * pp_of(s.phi) * p.rhos * T * (psi - psi_eq_of(c, T));
    const double q_full = q + p.mobility * lambda * s.lap_phi;
    const double latent =
        p.evap_enthalpy * latent_scale * pp_of(s.phi) * q_full;
    const double div_F_point =
        kcond * s.lap_T + dkdphi * s.dphi_dx * s.gT_x +
        dkdphi * s.dphi_dy * dtheta_dy;
    const double rate_T_full = (div_F_point + latent) / cp;
    const double rho_phi_full =
        drho_eq_dphi_of(c, s.phi, T) +
        T * (psi - psi_eq_of(c, T)) * dchi_dphi_of(c, s.phi, T);
    const double b = pp_of(s.phi) * latent_scale;
    const double rho_t = rho_T_test(c, s.phi, s.rho, T);
    const double theta_r = theta_ref_direct(c, s.phi, psi, T);
    *n0 = q;
    *n2 = -d_ref * s.lap_rho + (rho_phi_full - b) * q_full +
          (rho_t - theta_r) * rate_T_full;
  };

  AffineReference r;
  densities_at(s.theta, &r.n0, &r.n2);
  densities_at(s.T_p, &r.n0_tp, &r.n2_tp);
  const auto density_T = [&](double n0_cell) {
    const double latent =
        p.evap_enthalpy * latent_scale * pp_of(s.phi) *
        (n0_cell + p.mobility * lambda * s.lap_phi);
    return -a_t * s.lap_T + corr + latent / cp;
  };
  r.n1 = density_T(r.n0);
  r.n1_tp = density_T(r.n0_tp);

  const double mp = mobility_of_test(c, s.phi, s.theta, p.xi,
                                     p.diffusivity_vapor, p.q_order);
  const double dpr = dpsi_drho_test(c, s.phi, s.theta);
  const double dpp = dpsi_dphi_test(c, s.phi, s.rho, s.theta);
  const double dpT = dpsi_dT_test(c, s.phi, s.rho, s.theta);
  r.jx = mp * (dpr * s.grho_x + dpp * s.dphi_dx);
  r.jy = mp * (dpr * s.grho_y + dpp * s.dphi_dy + dpT * dtheta_dy);
  r.jy_no_e =
      mp * (dpr * s.grho_y + dpp * s.dphi_dy + dpT * s.gT_y);
  r.jTx = F_x / cp;
  r.jTy = F_y / cp;
  return r;
}

/**
 * \brief The kernel gate: the affine kernels against the transcription.
 */
void gate_kernel() {
  std::printf("CASE pore_migration.affine_kernel\n");
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (rank != 0) {
    throw std::runtime_error("the kernel gate is serial");
  }
  constexpr int N = kKernelN;
  constexpr double kSentinel = 12345.0;
  const alouette::SpectralGrid grid(N, N, kTwoPi, kTwoPi);

  // The LIVE coupling (mobility > 0, D_v > 0) with the held gradient: the
  // combination the old constructor refused and the geometry hook legalizes.
  alouette::PoreMigrationParams params =
      alouette::PoreMigration::nondim_parameters();
  params.evolve_temperature = true;
  params.mobility = 1.0;
  params.diffusivity_vapor = 1.0;
  params.imposed_gradient = kKernelGradient;
  alouette::PoreMigration model(params);

  // The layout: a NON-ZERO global y offset, so the model must use the GLOBAL
  // index. origin_y is deliberately not 0 either, so a dropped origin shows.
  alouette::PoreGeometryLayout layout;
  layout.origin_y = 0.25;
  layout.dy = grid.dy;
  layout.ly = grid.Ly;
  layout.local_y0 = kKernelLocalY0;
  layout.ny = N;
  model.set_geometry(layout);

  const Thermo c = nondim_thermo();
  const double gradient = params.imposed_gradient;

  alouette::Field<double> phi_f("phi", N, N, 1);
  alouette::Field<double> T_f("T", N, N, 1);
  alouette::Field<double> rho_f("rho", N, N, 1);
  std::vector<alouette::Field<double>> grad;
  for (int a = 0; a < kFields; ++a) {
    for (int axis = 0; axis < kDim; ++axis) {
      grad.emplace_back("grad", N, N, 1);
    }
  }
  std::vector<alouette::Field<double>> lap;
  for (int a = 0; a < kFields; ++a) {
    lap.emplace_back("lap", N, N, 1);
  }

  std::vector<double> n0_ref(N * N);
  std::vector<double> n1_ref(N * N);
  std::vector<double> n2_ref(N * N);
  std::vector<double> n0_tp_ref(N * N);
  std::vector<double> n1_tp_ref(N * N);
  std::vector<double> n2_tp_ref(N * N);
  std::vector<double> jx_ref(N * N);
  std::vector<double> jy_ref(N * N);
  std::vector<double> jy_no_e_ref(N * N);
  std::vector<double> jTx_ref(N * N);
  std::vector<double> jTy_ref(N * N);
  std::vector<double> theta_ref(N * N);

  double max_n0 = 0.0;
  double max_n1 = 0.0;
  double max_n2 = 0.0;
  double max_j = 0.0;

  for (int j = 0; j < N; ++j) {
    const double y = y_of(layout, j);
    for (int i = 0; i < N; ++i) {
      const double x = static_cast<double>(i) * grid.dx;
      const double theta = theta_of(layout, j, 0.8 + 0.1 * std::cos(y),
                                    gradient);
      const AffineCell s =
          affine_state(x, y, theta, gradient, c, params.thickness,
                       params.sigma);
      phi_f.host(i, j) = s.phi;
      T_f.host(i, j) = s.T_p;
      rho_f.host(i, j) = s.rho;
      grad[0 * kDim + 0].host(i, j) = s.dphi_dx;
      grad[0 * kDim + 1].host(i, j) = s.dphi_dy;
      grad[1 * kDim + 0].host(i, j) = s.gT_x;
      grad[1 * kDim + 1].host(i, j) = s.gT_y;
      grad[2 * kDim + 0].host(i, j) = s.grho_x;
      grad[2 * kDim + 1].host(i, j) = s.grho_y;
      lap[0].host(i, j) = s.lap_phi;
      lap[1].host(i, j) = s.lap_T;
      lap[2].host(i, j) = s.lap_rho;

      const AffineReference r = affine_reference(s, c, params, gradient);
      const std::size_t index = static_cast<std::size_t>(j) * N + i;
      n0_ref[index] = r.n0;
      n1_ref[index] = r.n1;
      n2_ref[index] = r.n2;
      n0_tp_ref[index] = r.n0_tp;
      n1_tp_ref[index] = r.n1_tp;
      n2_tp_ref[index] = r.n2_tp;
      jx_ref[index] = r.jx;
      jy_ref[index] = r.jy;
      jy_no_e_ref[index] = r.jy_no_e;
      jTx_ref[index] = r.jTx;
      jTy_ref[index] = r.jTy;
      theta_ref[index] = theta;
      max_n0 = std::max(max_n0, std::abs(r.n0));
      max_n1 = std::max(max_n1, std::abs(r.n1));
      max_n2 = std::max(max_n2, std::abs(r.n2));
      max_j = std::max(max_j, std::max(std::abs(r.jx), std::abs(r.jy)));
    }
  }

  alouette::FieldDerivatives derivs;
  derivs.n_fields = kFields;
  derivs.dim = kDim;
  for (alouette::Field<double>& f : grad) {
    derivs.grad.push_back(std::cref(f));
  }
  for (alouette::Field<double>& f : lap) {
    derivs.lap.push_back(std::cref(f));
  }
  alouette::ConstFields us{std::cref(phi_f), std::cref(T_f), std::cref(rho_f)};

  alouette::Field<double> n0("N_phi", N, N, 1);
  alouette::Field<double> n1("N_T", N, N, 1);
  alouette::Field<double> n2("N_rho", N, N, 1);
  alouette::Fields ns{std::ref(n0), std::ref(n1), std::ref(n2)};

  // The full n_fields * dim flux layout (a * dim + c). The non-opting slabs
  // are prefilled with a sentinel and must stay untouched.
  std::vector<alouette::Field<double>> flux;
  for (int a = 0; a < kFields; ++a) {
    for (int axis = 0; axis < kDim; ++axis) {
      flux.emplace_back("J", N, N, 1);
      for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
          flux.back().host(i, j) = kSentinel;
        }
      }
    }
  }
  alouette::Fields js;
  for (alouette::Field<double>& f : flux) {
    js.push_back(std::ref(f));
  }

  model.explicit_rhs(us, derivs, ns);
  model.flux_density(us, derivs, js);

  alouette::Field<double> theta_field("Theta", N, N, 1);
  check_true("derived_field answers \"Theta\" in the affine mode",
             model.derived_field("Theta", us, theta_field));

  double err_n0 = 0.0;
  double err_n1 = 0.0;
  double err_n2 = 0.0;
  double err_j = 0.0;
  double err_theta = 0.0;
  double drop_theta_n0 = 0.0;
  double drop_theta_n2 = 0.0;
  double drop_theta_n1 = 0.0;
  double drop_e_j = 0.0;
  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < N; ++i) {
      const std::size_t index = static_cast<std::size_t>(j) * N + i;
      err_n0 = std::max(err_n0, std::abs(n0.host(i, j) - n0_ref[index]));
      err_n1 = std::max(err_n1, std::abs(n1.host(i, j) - n1_ref[index]));
      err_n2 = std::max(err_n2, std::abs(n2.host(i, j) - n2_ref[index]));
      err_j = std::max(err_j, std::abs(flux[2 * kDim + 0].host(i, j) -
                                       jx_ref[index]));
      err_j = std::max(err_j, std::abs(flux[2 * kDim + 1].host(i, j) -
                                       jy_ref[index]));
      err_j = std::max(err_j, std::abs(flux[1 * kDim + 0].host(i, j) -
                                       jTx_ref[index]));
      err_j = std::max(err_j, std::abs(flux[1 * kDim + 1].host(i, j) -
                                       jTy_ref[index]));
      err_theta = std::max(
          err_theta, std::abs(theta_field.host(i, j) - theta_ref[index]));
      // The negative controls, on the transcribed side, as POINTWISE relative
      // moves: a cell where the theta evaluation is the whole density (the
      // barrier derivative vanishes at phi = 1/2, leaving the SolidGas term)
      // must show it even though the global maximum is barrier-dominated.
      const double scale_n0 =
          std::max(std::max(std::abs(n0_ref[index]), std::abs(n0_tp_ref[index])),
                   kTiny);
      const double scale_n2 =
          std::max(std::max(std::abs(n2_ref[index]), std::abs(n2_tp_ref[index])),
                   kTiny);
      drop_theta_n0 = std::max(
          drop_theta_n0, std::abs(n0_ref[index] - n0_tp_ref[index]) / scale_n0);
      drop_theta_n2 = std::max(
          drop_theta_n2, std::abs(n2_ref[index] - n2_tp_ref[index]) / scale_n2);
      const double scale_n1 =
          std::max(std::max(std::abs(n1_ref[index]), std::abs(n1_tp_ref[index])),
                   kTiny);
      drop_theta_n1 = std::max(
          drop_theta_n1, std::abs(n1_ref[index] - n1_tp_ref[index]) / scale_n1);
      drop_e_j = std::max(drop_e_j,
                          std::abs(jy_ref[index] - jy_no_e_ref[index]));
    }
  }

  failures += gold::check_abs("pore_migration.affine.kernel.N_phi_maxerr",
                              err_n0, 0.0, 1e-12 * std::max(max_n0, 1.0));
  failures += gold::check_abs("pore_migration.affine.kernel.N_T_maxerr",
                              err_n1, 0.0, 1e-12 * std::max(max_n1, 1.0));
  failures += gold::check_abs("pore_migration.affine.kernel.N_rho_maxerr",
                              err_n2, 0.0, 1e-12 * std::max(max_n2, 1.0));
  failures += gold::check_abs("pore_migration.affine.kernel.J_maxerr", err_j,
                              0.0, 1e-12 * std::max(max_j, 1.0));
  failures += gold::check_abs("pore_migration.affine.kernel.Theta_maxerr",
                              err_theta, 0.0, 1e-13 * 1.0);

  // Negative controls: the densities must move by at least one percent when
  // the thermodynamics is evaluated at T_periodic instead of Theta, and the
  // concentration flux by at least one percent when the psi_T E term is
  // dropped. Both are RECORDED as shares so a fixture that made a term
  // negligible cannot pass silently.
  gold::record("pore_migration.affine.kernel.scale_N_phi", max_n0);
  gold::record("pore_migration.affine.kernel.scale_N_T", max_n1);
  gold::record("pore_migration.affine.kernel.scale_N_rho", max_n2);
  gold::record("pore_migration.affine.kernel.scale_J", max_j);
  gold::record("pore_migration.affine.kernel.drop_theta_N_phi", drop_theta_n0);
  gold::record("pore_migration.affine.kernel.drop_theta_N_rho", drop_theta_n2);
  gold::record("pore_migration.affine.kernel.drop_theta_N_T", drop_theta_n1);
  const double drop_e_j_relative = drop_e_j / std::max(max_j, kTiny);
  gold::record("pore_migration.affine.kernel.drop_E_in_J", drop_e_j_relative);
  check_true(
      "teeth: the thermodynamics at T_periodic moves N_phi or N_rho by >= 1%",
      std::max(drop_theta_n0, drop_theta_n2) >= 1e-2);
  check_true("teeth: dropping the psi_T E term moves J_rho by >= 1%",
             drop_e_j_relative >= 1e-2);

  bool untouched = true;
  {
    // Field 0 (phi) carries no flux; field 1 opts in when the temperature
    // evolves (this fixture) and field 2 always does.
    const alouette::Field<double>& f = flux[0];
    for (int j = 0; j < N; ++j) {
      for (int i = 0; i < N; ++i) {
        if (f.host(i, j) != kSentinel) {
          untouched = false;
        }
      }
    }
  }
  check_true("the non-opting flux slab (phi) is left untouched", untouched);

  // ---- the refusals -------------------------------------------------------
  // (a) a live E with no geometry: constructs, refuses its first kernel call;
  {
    alouette::PoreMigration no_geometry(params);
    alouette::Field<double> f0("phi", N, N, 1);
    alouette::Field<double> f1("T", N, N, 1);
    alouette::Field<double> f2("rho", N, N, 1);
    alouette::Field<double> g0("N0", N, N, 1);
    alouette::Field<double> g1("N1", N, N, 1);
    alouette::Field<double> g2("N2", N, N, 1);
    for (int j = 0; j < N; ++j) {
      for (int i = 0; i < N; ++i) {
        f0.host(i, j) = 0.5;
        f1.host(i, j) = 1.0;
        f2.host(i, j) = 0.3;
      }
    }
    alouette::ConstFields us2{std::cref(f0), std::cref(f1), std::cref(f2)};
    alouette::Fields ns2{std::ref(g0), std::ref(g1), std::ref(g2)};
    std::vector<alouette::Field<double>> grads2;
    std::vector<alouette::Field<double>> laps2;
    for (int a = 0; a < kFields; ++a) {
      for (int axis = 0; axis < kDim; ++axis) {
        grads2.emplace_back("grad", N, N, 1);
      }
      laps2.emplace_back("lap", N, N, 1);
    }
    alouette::FieldDerivatives d2;
    d2.n_fields = kFields;
    d2.dim = kDim;
    for (alouette::Field<double>& f : grads2) {
      d2.grad.push_back(std::cref(f));
    }
    for (alouette::Field<double>& f : laps2) {
      d2.lap.push_back(std::cref(f));
    }
    bool threw = false;
    try {
      no_geometry.explicit_rhs(us2, d2, ns2);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check_true("refusal: the affine mode without set_geometry", threw);
  }
  // (b) a 3D grid in the affine mode: refused through the extents;
  {
    alouette::PoreMigration with_geometry(params);
    constexpr int M = 4;
    constexpr int Mz = 2;
    // A layout matching THIS case's y extent, so the refusal below is the
    // 3D rule and not the extent check.
    alouette::PoreGeometryLayout small = layout;
    small.ny = M;
    with_geometry.set_geometry(small);
    alouette::Field<double> f0("phi", M, M, Mz);
    alouette::Field<double> f1("T", M, M, Mz);
    alouette::Field<double> f2("rho", M, M, Mz);
    alouette::Field<double> g0("N0", M, M, Mz);
    alouette::Field<double> g1("N1", M, M, Mz);
    alouette::Field<double> g2("N2", M, M, Mz);
    for (int k = 0; k < Mz; ++k) {
      for (int j = 0; j < M; ++j) {
        for (int i = 0; i < M; ++i) {
          f0.host(i, j, k) = 0.5;
          f1.host(i, j, k) = 1.0;
          f2.host(i, j, k) = 0.3;
        }
      }
    }
    alouette::ConstFields us3{std::cref(f0), std::cref(f1), std::cref(f2)};
    alouette::Fields ns3{std::ref(g0), std::ref(g1), std::ref(g2)};
    std::vector<alouette::Field<double>> grads3;
    std::vector<alouette::Field<double>> laps3;
    for (int a = 0; a < kFields; ++a) {
      for (int axis = 0; axis < kDim; ++axis) {
        grads3.emplace_back("grad", M, M, Mz);
      }
      laps3.emplace_back("lap", M, M, Mz);
    }
    alouette::FieldDerivatives d3;
    d3.n_fields = kFields;
    d3.dim = kDim;
    for (alouette::Field<double>& f : grads3) {
      d3.grad.push_back(std::cref(f));
    }
    for (alouette::Field<double>& f : laps3) {
      d3.lap.push_back(std::cref(f));
    }
    bool threw = false;
    try {
      with_geometry.explicit_rhs(us3, d3, ns3);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check_true("refusal: the affine mode on a 3D (nz > 1) grid", threw);
  }
  // (b2) a 3D GLOBAL grid whose LOCAL slab is a single plane: `nz == 1` on
  // this rank, and only `FieldDerivatives::dim == 3` tells the truth. A 3D
  // grid split along z gives exactly this, so the local extent check alone
  // would let it through (the audit-F01 lesson: the solver keeps the GLOBAL
  // dimension in `dim`).
  {
    alouette::PoreMigration with_geometry(params);
    constexpr int M = 4;
    alouette::PoreGeometryLayout small = layout;
    small.ny = M;  // this case's local y extent
    with_geometry.set_geometry(small);
    alouette::Field<double> f0("phi", M, M, 1);
    alouette::Field<double> f1("T", M, M, 1);
    alouette::Field<double> f2("rho", M, M, 1);
    alouette::Field<double> g0("N0", M, M, 1);
    alouette::Field<double> g1("N1", M, M, 1);
    alouette::Field<double> g2("N2", M, M, 1);
    for (int j = 0; j < M; ++j) {
      for (int i = 0; i < M; ++i) {
        f0.host(i, j) = 0.5;
        f1.host(i, j) = 1.0;
        f2.host(i, j) = 0.3;
      }
    }
    alouette::ConstFields us2d{std::cref(f0), std::cref(f1), std::cref(f2)};
    alouette::Fields ns2d{std::ref(g0), std::ref(g1), std::ref(g2)};
    std::vector<alouette::Field<double>> grads2d;
    std::vector<alouette::Field<double>> laps2d;
    for (int a = 0; a < kFields; ++a) {
      for (int axis = 0; axis < 3; ++axis) {
        grads2d.emplace_back("grad", M, M, 1);
      }
      laps2d.emplace_back("lap", M, M, 1);
    }
    alouette::FieldDerivatives d3global;
    d3global.n_fields = kFields;
    d3global.dim = 3;  // the GLOBAL dimension; this rank holds one plane
    for (alouette::Field<double>& f : grads2d) {
      for (int j = 0; j < M; ++j) {
        for (int i = 0; i < M; ++i) {
          f.host(i, j) = 0.0;  // a uniform state: the derivatives are zero
        }
      }
      d3global.grad.push_back(std::cref(f));
    }
    for (alouette::Field<double>& f : laps2d) {
      for (int j = 0; j < M; ++j) {
        for (int i = 0; i < M; ++i) {
          f.host(i, j) = 0.0;
        }
      }
      d3global.lap.push_back(std::cref(f));
    }
    bool threw = false;
    try {
      with_geometry.explicit_rhs(us2d, d3global, ns2d);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check_true(
        "refusal: the affine mode on a 3D GLOBAL grid with a one-plane slab "
        "(local nz == 1, dim == 3)",
        threw);
    // The same state with `dim = 2` is the legal 2D case: the refusal above
    // is the global dimension, not the field shapes.
    alouette::FieldDerivatives d2global;
    d2global.n_fields = kFields;
    d2global.dim = 2;
    for (int a = 0; a < kFields; ++a) {
      for (int c = 0; c < 2; ++c) {
        d2global.grad.push_back(
            std::cref(grads2d[static_cast<std::size_t>(a * 3 + c)]));
      }
      d2global.lap.push_back(std::cref(laps2d[static_cast<std::size_t>(a)]));
    }
    bool accepted = true;
    try {
      with_geometry.explicit_rhs(us2d, d2global, ns2d);
    } catch (const std::runtime_error&) {
      accepted = false;
    }
    check_true(
        "control: the same one-plane state with dim == 2 is accepted",
        accepted);
    // The layout's EXTENT is validated against this rank's own field (the
    // model cannot compare ranks, so a caller-side slip shows up here, at
    // kernel evaluation, coordinated).
    alouette::PoreMigration mismatched(params);
    alouette::PoreGeometryLayout wrong = small;
    wrong.ny = M - 1;
    mismatched.set_geometry(wrong);
    bool extent_refused = false;
    try {
      mismatched.explicit_rhs(us2d, d2global, ns2d);
    } catch (const std::runtime_error&) {
      extent_refused = true;
    }
    check_true(
        "refusal: a layout.ny disagreeing with this rank's y extent",
        extent_refused);
  }
  // (c) the geometry layout's own refusals;
  {
    alouette::PoreMigration m(params);
    alouette::PoreGeometryLayout bad = layout;
    bad.ly = 0.0;
    expect_invalid("refusal: set_geometry with ly = 0", [&] { m.set_geometry(bad); });
    bad = layout;
    bad.dy = -1.0;
    expect_invalid("refusal: set_geometry with dy < 0", [&] { m.set_geometry(bad); });
    bad = layout;
    bad.ny = 0;
    expect_invalid("refusal: set_geometry with ny = 0", [&] { m.set_geometry(bad); });
    m.set_geometry(layout);
    check_true("has_geometry() after set_geometry", m.has_geometry());
    m.set_geometry(layout);  // idempotent
    check_true("set_geometry is idempotent for the same layout", true);
    alouette::PoreGeometryLayout other = layout;
    other.local_y0 += 1;
    expect_invalid("refusal: a second, DIFFERENT layout",
                   [&] { m.set_geometry(other); });
  }
  std::printf("\n");
}

// ---------------------------------------------------------------------------
// LEGS 2 AND 3: the migration fixtures (the G6 pattern)
// ---------------------------------------------------------------------------

/// How the field-1 initial condition of a leg is built.
enum class IcKind {
  /// `T_periodic = temp_ref`, uniform (the affine runs and the E = 0 control).
  Uniform,
  /// The phase-3 ramp profile with the leg's centre gradient (the free run).
  Ramp,
  /// The ramp with its linear segment widened to `R + 3 eps`, so it agrees
  /// with the affine Theta throughout the pore AND the surrounding solid
  /// (the interface band's outer tail included).
  RampWide,
};

/// One migration leg's measurements.
struct Leg {
  double vy{0.0};              ///< Least-squares y velocity, steps 100 -> 400.
  double vy_early{0.0};        ///< Least-squares y velocity, steps 20 -> 60.
  double vx{0.0};              ///< Least-squares x velocity, same window.
  double vy_endpoint{0.0};     ///< Endpoint difference over the same window.
  double y_begin{0.0};         ///< Centroid y at t = 0.
  double y_end{0.0};           ///< Centroid y at t_final.
  double area_begin{0.0};      ///< `sum (1 - phi) dx dy` at t = 0.
  double area_end{0.0};        ///< ... and at t_final.
  double mean_rho_begin{0.0};  ///< `mean(rho)` at t = 0.
  double mean_rho_end{0.0};    ///< `mean(rho)` at t_final.
  double source_integral{0.0}; ///< `sum dt mean(N_rho)` over the run.
  std::vector<double> sample_y;  ///< Centroid y, every kSampleEvery steps.
  std::vector<double> phi;       ///< Final phi (global, serial; C order j*N+i).
  std::vector<double> temp;      ///< Final field 1 (the run's own T variable).
  std::vector<double> rho;       ///< Final rho.
  std::vector<double> snap_phi;  ///< phi at the snapshot step (matched time).
  std::vector<double> snap_temp; ///< Field 1 at the snapshot step.
  std::vector<double> snap_rho;  ///< rho at the snapshot step.
};

/**
 * \brief Run one migration leg and measure the centroid velocity.
 *
 * The G6 pattern: the initial pore, the leg's temperature IC, `rho` on the
 * local equilibrium of the temperature the model will USE (Theta for an
 * affine run, field 1 otherwise), the steps-100..400 least-squares window and
 * the live-state source accumulation (the model's own `explicit_rhs` fed the
 * spectral derivatives of the state the solver holds). The model is taken by
 * REFERENCE: an affine run gets its layout here (the caller's serial rank, so
 * `local_y0 = 0`), which is exactly the CLI's order (solver, geometry, step).
 *
 * \param model The model (non-const: the geometry hook).
 * \param n Grid points along each axis.
 * \param steps Steps to run.
 * \param ic How field 1 is initialized.
 * \param ramp_gradient The ramp IC's centre slope (`IcKind::Ramp` only).
 * \param measure_source Whether to accumulate the concentration source.
 * \param keep_fields Whether to copy the final fields into the result.
 * \param snapshot_step If positive, copy the fields at this step too (a
 *        matched intermediate time for the seam comparison).
 * \param dt The time step.
 * \return The measured leg.
 */
Leg run_leg(alouette::PoreMigration& model, int n, int steps, IcKind ic,
            double ramp_gradient, bool measure_source, bool keep_fields,
            int snapshot_step = 0, double dt = kDt) {
  const alouette::SpectralGrid grid(n, n, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, model, dt);
  alouette::PoreGeometryLayout layout;
  layout.origin_y = 0.0;
  layout.dy = solver.grid().dy;
  layout.ly = solver.grid().Ly;
  layout.local_y0 = solver.local_y0();
  layout.ny = solver.field(0).extent(1);
  const bool affine = model.params().evolve_temperature &&
                      model.params().imposed_gradient != 0.0;
  const double gradient = model.params().imposed_gradient;
  if (affine) {
    model.set_geometry(layout);
  }

  fill_pore(solver.field(0), solver.grid(), model.params().thickness, kRadius);
  if (ic == IcKind::Ramp) {
    fill_temperature_ramp(solver.field(1), solver.grid(), model.params(),
                          ramp_gradient);
  } else if (ic == IcKind::RampWide) {
    fill_temperature_ramp(solver.field(1), solver.grid(), model.params(),
                          ramp_gradient, kRadius + 3.0 * kThickness);
  } else {
    alouette::Field<double>& temp = solver.field(1);
    for (int j = 0; j < temp.extent(1); ++j) {
      for (int i = 0; i < temp.extent(0); ++i) {
        temp.host(i, j) = model.params().temp_ref;
      }
    }
  }
  for (int j = 0; j < solver.field(2).extent(1); ++j) {
    for (int i = 0; i < solver.field(2).extent(0); ++i) {
      const double T_used =
          affine ? theta_of(layout, j, solver.field(1).host(i, j), gradient)
                 : solver.field(1).host(i, j);
      solver.field(2).host(i, j) =
          model.rho_eq(solver.field(0).host(i, j), T_used);
    }
  }

  // The bookkeeping scaffolding: three densities, the derivative view, and the
  // backend whose spectral slab matches the solver's (serial: one rank).
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  alouette::Field<double> n0("N_phi", nx, ny);
  alouette::Field<double> n1("N_T", nx, ny);
  alouette::Field<double> n2("N_rho", nx, ny);
  alouette::Fields ns{std::ref(n0), std::ref(n1), std::ref(n2)};
  std::vector<alouette::Field<double>> grad;
  std::vector<alouette::Field<double>> lap;
  for (int a = 0; a < kFields; ++a) {
    for (int c = 0; c < kDim; ++c) {
      grad.emplace_back("grad", nx, ny);
    }
    lap.emplace_back("lap", nx, ny);
  }
  alouette::FieldDerivatives derivs;
  derivs.n_fields = kFields;
  derivs.dim = kDim;
  for (alouette::Field<double>& f : grad) {
    derivs.grad.push_back(std::cref(f));
  }
  for (alouette::Field<double>& f : lap) {
    derivs.lap.push_back(std::cref(f));
  }
  const alouette::ConstFields us{std::cref(solver.field(0)),
                                 std::cref(solver.field(1)),
                                 std::cref(solver.field(2))};
  const std::unique_ptr<alouette::FftBackend> fft =
      measure_source
          ? alouette::make_heffte_backend_2d_r2c(solver.grid().Nx,
                                                 solver.grid().Ny,
                                                 alouette::Runtime::mpi_comm())
          : nullptr;

  Leg leg;
  const Centroid first = pore_centroid(solver.field(0), solver.grid());
  leg.y_begin = first.y;
  leg.area_begin = first.weight * solver.grid().dx * solver.grid().dy;
  leg.mean_rho_begin = global_mean(solver.field(2), solver.grid());
  leg.sample_y.push_back(first.y);

  std::vector<double> sample_t;
  std::vector<double> sample_x;
  std::vector<double> window_y;
  std::vector<double> early_t;
  std::vector<double> early_y;
  for (int s = 0; s < steps; ++s) {
    if (measure_source) {
      spectral_derivatives(solver.grid(), *fft, us, grad, lap);
      model.explicit_rhs(us, derivs, ns);
      leg.source_integral += dt * global_mean(n2, solver.grid());
    }
    solver.step();
    if (keep_fields && snapshot_step > 0 && s + 1 == snapshot_step) {
      leg.snap_phi.resize(static_cast<std::size_t>(nx) * ny);
      leg.snap_temp.resize(static_cast<std::size_t>(nx) * ny);
      leg.snap_rho.resize(static_cast<std::size_t>(nx) * ny);
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const std::size_t index = static_cast<std::size_t>(j) * nx + i;
          leg.snap_phi[index] = solver.field(0).host(i, j);
          leg.snap_temp[index] = solver.field(1).host(i, j);
          leg.snap_rho[index] = solver.field(2).host(i, j);
        }
      }
    }
    if ((s + 1) % kSampleEvery == 0) {
      const Centroid c = pore_centroid(solver.field(0), solver.grid());
      leg.sample_y.push_back(c.y);
      if (s + 1 >= 20 && s + 1 <= 60) {
        early_t.push_back(solver.time());
        early_y.push_back(c.y);
      }
      if (s + 1 >= kFitFromStep) {
        sample_t.push_back(solver.time());
        sample_x.push_back(c.x);
        window_y.push_back(c.y);
      }
    }
  }
  leg.vy = lsq_slope(sample_t, window_y);
  leg.vy_early = lsq_slope(early_t, early_y);
  leg.vx = lsq_slope(sample_t, sample_x);
  leg.vy_endpoint =
      (window_y.back() - window_y.front()) /
      (sample_t.back() - sample_t.front());
  leg.y_end = leg.sample_y.back();
  KahanSum local;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      local.add(1.0 - solver.field(0).host(i, j));
    }
  }
  leg.area_end =
      global_sum(local.value()) * solver.grid().dx * solver.grid().dy;
  leg.mean_rho_end = global_mean(solver.field(2), solver.grid());
  if (keep_fields) {
    leg.phi.resize(static_cast<std::size_t>(nx) * ny);
    leg.temp.resize(static_cast<std::size_t>(nx) * ny);
    leg.rho.resize(static_cast<std::size_t>(nx) * ny);
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const std::size_t index = static_cast<std::size_t>(j) * nx + i;
        leg.phi[index] = solver.field(0).host(i, j);
        leg.temp[index] = solver.field(1).host(i, j);
        leg.rho[index] = solver.field(2).host(i, j);
      }
    }
  }
  return leg;
}

/**
 * \brief Record one GOLD line under the leg's name.
 * \param leg The leg's name.
 * \param what The quantity.
 * \param value The value.
 */
void record_leg(const char* leg, const char* what, double value) {
  char name[128];
  std::snprintf(name, sizeof(name), "pore_migration.affine.migration.%s.%s",
                leg, what);
  gold::record(name, value);
}

/**
 * \brief The migration gate: direction, parity and the free control.
 */
void gate_migration() {
  std::printf("CASE pore_migration.affine_migration\n");
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (rank != 0) {
    throw std::runtime_error("the migration gate is serial");
  }

  alouette::PoreMigrationParams warm =
      alouette::PoreMigration::nondim_parameters();
  warm.thickness = kThickness;
  warm.evolve_temperature = true;
  warm.evap_enthalpy = kWarmEnthalpy * warm.gas_constant * warm.temp_ref;
  gold::record("pore_migration.affine.migration.dpsi_eq_dT",
               [&] {
                 alouette::PoreMigration probe(warm);
                 return probe.dpsi_eq_dT(warm.temp_ref);
               }());
  check_true("the SI-sign set has d psi_eq/dT > 0 (the leg's sign)",
             [&] {
               alouette::PoreMigration probe(warm);
               return probe.dpsi_eq_dT(warm.temp_ref);
             }() > 0.0);

  alouette::PoreMigrationParams plus_params = warm;
  plus_params.imposed_gradient = kAffineGradient;
  alouette::PoreMigration model_plus(plus_params);
  const Leg plus = run_leg(model_plus, kMigrationN, kSteps, IcKind::Uniform,
                           0.0, /*measure_source=*/true,
                           /*keep_fields=*/false);

  alouette::PoreMigrationParams minus_params = warm;
  minus_params.imposed_gradient = -kAffineGradient;
  alouette::PoreMigration model_minus(minus_params);
  const Leg minus = run_leg(model_minus, kMigrationN, kSteps, IcKind::Uniform,
                            0.0, /*measure_source=*/true,
                            /*keep_fields=*/false);

  alouette::PoreMigrationParams free_params = warm;
  free_params.imposed_gradient = 0.0;
  alouette::PoreMigration model_free(free_params);
  const Leg free_control = run_leg(model_free, kMigrationN, kSteps,
                                   IcKind::Uniform, 0.0,
                                   /*measure_source=*/false,
                                   /*keep_fields=*/false);

  record_leg("plus", "vy", plus.vy);
  record_leg("plus", "vx", plus.vx);
  record_leg("plus", "vy_endpoint", plus.vy_endpoint);
  record_leg("plus", "y_begin", plus.y_begin);
  record_leg("plus", "y_end", plus.y_end);
  record_leg("plus", "area_begin", plus.area_begin);
  record_leg("plus", "area_end", plus.area_end);
  record_leg("plus", "mean_rho_drift", plus.mean_rho_end - plus.mean_rho_begin);
  record_leg("plus", "source_integral", plus.source_integral);
  record_leg("minus", "vy", minus.vy);
  record_leg("minus", "vx", minus.vx);
  record_leg("minus", "vy_endpoint", minus.vy_endpoint);
  record_leg("minus", "y_begin", minus.y_begin);
  record_leg("minus", "y_end", minus.y_end);
  record_leg("minus", "mean_rho_drift",
             minus.mean_rho_end - minus.mean_rho_begin);
  record_leg("minus", "source_integral", minus.source_integral);
  record_leg("free", "vy", free_control.vy);
  record_leg("free", "vx", free_control.vx);
  record_leg("free", "vy_endpoint", free_control.vy_endpoint);

  // THE DIRECTION. +E puts the HOT face at -y (Theta decreases with y), and
  // with d psi_eq/dT > 0 the potential is higher there, so the pore must move
  // toward -y; the mirror leg is the positive control.
  check_true("+E leg: v_y <= -1e-4 (toward the hot -y face)",
             plus.vy <= -kDirectionFloor);
  check_true("-E leg: v_y >= +1e-4 (toward the hot +y face)",
             minus.vy >= kDirectionFloor);
  const char* parity = "pore_migration.affine.migration.parity";
  failures += gold::check_le(
      parity,
      std::abs(plus.vy + minus.vy) /
          std::max(std::max(std::abs(plus.vy), std::abs(minus.vy)), kTiny),
      kParityTol);
  char name[128];
  std::snprintf(name, sizeof(name), "%s", "pore_migration.affine.migration.vx_plus");
  failures += gold::check_le(name, std::abs(plus.vx), kTransverseTol * kTwoPi);
  std::snprintf(name, sizeof(name), "%s", "pore_migration.affine.migration.vx_minus");
  failures += gold::check_le(name, std::abs(minus.vx), kTransverseTol * kTwoPi);

  // The free-mean control: with no held gradient there is no drive, so the
  // pore dissolves symmetrically in place. A leak of E into this path would
  // move it at the driven legs' scale.
  const double driven =
      std::max(std::abs(plus.vy), std::abs(minus.vy));
  check_true("E=0 control: the pore does not migrate (|v_y| <= 20% driven)",
             std::abs(free_control.vy) <= kControlVelocityFraction * driven);

  // The mass bookkeeping, on the two driven legs (the transport's k = 0 is
  // structurally zero, so mean(rho) moves by exactly the accumulated source).
  for (const auto& pair :
       {std::make_pair("plus", &plus), std::make_pair("minus", &minus)}) {
    const Leg& leg = *pair.second;
    std::snprintf(name, sizeof(name),
                  "pore_migration.affine.migration.%s.bookkeeping",
                  pair.first);
    failures += gold::check_le(
        name,
        std::abs((leg.mean_rho_end - leg.mean_rho_begin) -
                 leg.source_integral) /
            std::max(std::abs(leg.source_integral), kTiny),
        kBookkeepingTol);
  }
  std::printf("\n");
}

// ---------------------------------------------------------------------------
// LEG 3: the seam-isolation comparison
// ---------------------------------------------------------------------------

/**
 * \brief The interface band of the seam fixture: |r - R| <= 2 eps.
 * \param x The physical x coordinate.
 * \param y The physical y coordinate.
 * \param radius The pore radius.
 * \param thickness The interface width.
 * \return Whether the cell is in the band.
 */
bool in_interface_band(double x, double y, double radius, double thickness) {
  const double cx = 0.5 * kTwoPi;
  const double cy = 0.5 * kTwoPi;
  const double r = std::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy));
  return std::abs(r - radius) <= 2.0 * thickness;
}

/**
 * \brief Whether a cell is in the seam collar: y <= 3 eps or y >= Ly - 3 eps.
 * \param y The physical y coordinate.
 * \param ly The period length.
 * \param thickness The interface width.
 * \return Whether the cell is in the seam region.
 */
bool in_seam_collar(double y, double ly, double thickness) {
  return y <= 3.0 * thickness || y >= ly - 3.0 * thickness;
}


/**
 * \brief The seam-isolation comparison (docs section 11 item 10, oracle Q4).
 *
 * WHAT IS COMPARED, AND WHY THIS FORM. The affine run evolves the physical
 * temperature with a HELD mean gradient; the free-mean run is the section-5
 * alternative: a periodic temperature field with no held gradient, whose
 * initial profile is the phase-3 RAMP with the SAME centre slope. The ramp's
 * linear segment is widened by 3 eps (`IcKind::RampWide`), so the two
 * physical temperatures agree throughout the pore AND the surrounding solid
 * -- the whole dynamically active region; only the far collar differs. The
 * free run EVOLVES its temperature too: a FROZEN profile is a different
 * physical model (no latent source, no interface thermal correction), and it
 * was measured to migrate 3.7x slower than the affine run at this set
 * (0.00586 frozen sine / 0.00036 frozen narrow ramp against 0.0216), so it
 * cannot referee a seam treatment. Both legs run the same coefficient set,
 * grid, dt and 400 steps; the comparison below is taken at the SNAPSHOT time
 * t = 60 dt, where the two formulations' physical states still coincide. The
 * LONG window is recorded as well: the free-mean loading DECAYS towards a
 * uniform temperature (section 5 item 4 / D-Md-3, `a_solid = 2.25` gives
 * ~0.9 e-folds by t = 0.4), so its late velocity is 31% below the affine
 * one. That is CONSISTENT WITH the loading decay, NOT PROVEN to be it (a seam
 * error predicts a growing difference too), so it is a GOLD record and no
 * inference is drawn from it.
 *
 * THE TWO BUDGET NUMBERS, AND WHAT THEY ARE NOW (AMENDED after review). The
 * oracle advice pass proposed them before the measurement; the review
 * established that the metric itself was CHOSEN AFTER the measurement (which
 * gas-side band, which snapshot), so the numbers are kept as EXPLICITLY
 * AMENDED REGRESSION CHECKS at the matched snapshot time -- they pin that a
 * code change does not move those two quantities -- and the original
 * FULL-INTERFACE seam-budget CLAIM is UNRESOLVED and recorded:
 *
 *  - the interface-band potential difference <= 1% of the imposed driving
 *    contrast `|d psi_eq/dT(T_ref)| 2 R |G|` = 0.25 at this set (2.5e-3),
 *    measured on the GAS SIDE of the band (`phi <= 0.5` in both runs) as the
 *    pointwise difference of the two runs' POTENTIALS psi;
 *  - the matched-time centroid-velocity difference <= 5%.
 *
 * The long-window difference (30.7% at the original measurement) is CONSISTENT
 * WITH the free-mean loading decay, NOT proven to be it: the free run's own
 * drive decays towards a uniform temperature, so a growing difference is what
 * either explanation predicts. It stays a GOLD record, never a band.
 *
 * THE POTENTIAL METRIC'S BAND is the GAS SIDE of the diffuse interface
 * (both runs' `phi <= 0.5`): chi collapses towards 1/a_s in the solid, 1e4
 * times below the vapour value at this curvature ratio, so the psi inversion
 * amplifies ANY solid-side concentration difference by that factor. A
 * solid-side psi difference would measure the conditioning, not the seam
 * (the same reason G6's `psi_departure` is a recorded diagnostic and never a
 * pin). The all-cells numbers are recorded alongside so the amplification is
 * visible rather than hidden.
 *
 * THE FLUX DIAGNOSTIC IS COMPUTED ON THE SOLVER'S OWN VARIABLE. The affine
 * run's field 1 is `T_periodic`; `flux_density` forms `grad Theta = grad
 * T_periodic + E` itself. The diagnostic therefore differentiates
 * `T_periodic` and hands THAT to the model (differentiating the non-periodic
 * `Theta` spectrally would ring at the seam and, worse, the model would
 * subtract the affine offset a second time); `Theta` is formed only for the
 * pointwise potential/mobility diagnostics.
 *
 * Everything else -- the raw potential difference (all cells and gas side),
 * the chemical-flux difference in the band, the pore-area difference, the
 * collar's maximum mobility and normal chemical flux, and both long-window
 * velocities -- is a GOLD record.
 */
void gate_seam() {
  std::printf("CASE pore_migration.affine_seam\n");
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (rank != 0) {
    throw std::runtime_error("the seam gate is serial");
  }

  alouette::PoreMigrationParams warm =
      alouette::PoreMigration::nondim_parameters();
  warm.thickness = kThickness;
  warm.evap_enthalpy = kWarmEnthalpy * warm.gas_constant * warm.temp_ref;
  constexpr double kGradient = kAffineGradient;
  /// The matched comparison time: the end of the early velocity window.
  constexpr int kCompareStep = 60;

  // The affine leg: evolving T, held gradient, uniform T_periodic.
  alouette::PoreMigrationParams affine_params = warm;
  affine_params.evolve_temperature = true;
  affine_params.imposed_gradient = kGradient;
  alouette::PoreMigration affine_model(affine_params);
  const Leg affine =
      run_leg(affine_model, kMigrationN, kSteps, IcKind::Uniform, 0.0,
              /*measure_source=*/false, /*keep_fields=*/true, kCompareStep);

  // The free-mean leg: the section-5 periodic formulation with the same
  // centre slope, its linear segment covering the pore + 3 eps of solid.
  alouette::PoreMigrationParams free_params = warm;
  free_params.evolve_temperature = true;
  free_params.imposed_gradient = 0.0;
  alouette::PoreMigration free_model(free_params);
  const Leg free_run =
      run_leg(free_model, kMigrationN, kSteps, IcKind::RampWide, kGradient,
              /*measure_source=*/false, /*keep_fields=*/true, kCompareStep);

  constexpr int N = kMigrationN;
  const alouette::SpectralGrid grid(N, N, kTwoPi, kTwoPi);
  const alouette::PoreGeometryLayout layout = serial_layout(N, kTwoPi);
  // The imposed driving contrast, from the MODEL's own callable (the warm
  // set: d psi_eq/dT = +2.5 at T_ref, so 2.5 * 2 * 1 * 0.05 = 0.25).
  const double dpsi_dT = std::abs(affine_model.dpsi_eq_dT(warm.temp_ref));
  const double contrast = dpsi_dT * 2.0 * kRadius * kGradient;
  gold::record("pore_migration.affine.seam.dpsi_eq_dT", dpsi_dT);
  gold::record("pore_migration.affine.seam.imposed_contrast", contrast);
  gold::record("pore_migration.affine.seam.potential_budget",
               kSeamPotentialBudget * contrast);

  const std::unique_ptr<alouette::FftBackend> fft =
      alouette::make_heffte_backend_2d_r2c(N, N,
                                           alouette::Runtime::mpi_comm());

  // The two comparison times: the snapshot (matched, asserted) and the final
  // state (the long-window record).
  struct TimePoint {
    const char* label;
    const std::vector<double>* phi_a;
    const std::vector<double>* temp_a;
    const std::vector<double>* rho_a;
    const std::vector<double>* phi_f;
    const std::vector<double>* temp_f;
    const std::vector<double>* rho_f;
    double vy_a;
    double vy_f;
    double vx_a;
    double vx_f;
  };
  const TimePoint points[2] = {
      {"matched", &affine.snap_phi, &affine.snap_temp, &affine.snap_rho,
       &free_run.snap_phi, &free_run.snap_temp, &free_run.snap_rho,
       affine.vy_early, free_run.vy_early, affine.vx, free_run.vx},
      {"long", &affine.phi, &affine.temp, &affine.rho, &free_run.phi,
       &free_run.temp, &free_run.rho, affine.vy, free_run.vy, affine.vx,
       free_run.vx},
  };

  for (const TimePoint& point : points) {
    if (point.phi_a->size() != static_cast<std::size_t>(N) * N ||
        point.phi_f->size() != static_cast<std::size_t>(N) * N) {
      throw std::runtime_error("the seam snapshot was not captured");
    }
    alouette::Field<double> phi_a("phi_a", N, N, 1);
    alouette::Field<double> T_a("T_a", N, N, 1);
    alouette::Field<double> rho_a("rho_a", N, N, 1);
    alouette::Field<double> phi_f("phi_f", N, N, 1);
    alouette::Field<double> T_f("T_f", N, N, 1);
    alouette::Field<double> rho_f("rho_f", N, N, 1);
    for (int j = 0; j < N; ++j) {
      for (int i = 0; i < N; ++i) {
        const std::size_t index = static_cast<std::size_t>(j) * N + i;
        phi_a.host(i, j) = (*point.phi_a)[index];
        rho_a.host(i, j) = (*point.rho_a)[index];
        // Field 1 stays EXACTLY the field the solver holds: T_periodic. The
        // model's flux_density forms grad Theta = grad T_periodic + E
        // internally, so handing it Theta would subtract the affine offset a
        // second time (and differentiating the NON-PERIODIC Theta
        // spectrally would add the ramp's own transform ringing: a seam
        // artefact of the diagnostic, not of the run). The physical
        // temperature is formed separately below, for the POINTWISE
        // diagnostics only.
        T_a.host(i, j) = (*point.temp_a)[index];
        phi_f.host(i, j) = (*point.phi_f)[index];
        T_f.host(i, j) = (*point.temp_f)[index];
        rho_f.host(i, j) = (*point.rho_f)[index];
      }
    }
    const alouette::ConstFields us_a{std::cref(phi_a), std::cref(T_a),
                                     std::cref(rho_a)};
    const alouette::ConstFields us_f{std::cref(phi_f), std::cref(T_f),
                                     std::cref(rho_f)};
    std::vector<alouette::Field<double>> grad_a;
    std::vector<alouette::Field<double>> lap_a;
    std::vector<alouette::Field<double>> grad_f;
    std::vector<alouette::Field<double>> lap_f;
    for (int a = 0; a < kFields; ++a) {
      for (int d = 0; d < kDim; ++d) {
        grad_a.emplace_back("grad", N, N, 1);
        grad_f.emplace_back("grad", N, N, 1);
      }
      lap_a.emplace_back("lap", N, N, 1);
      lap_f.emplace_back("lap", N, N, 1);
    }
    spectral_derivatives(grid, *fft, us_a, grad_a, lap_a);
    spectral_derivatives(grid, *fft, us_f, grad_f, lap_f);
    alouette::FieldDerivatives da;
    da.n_fields = kFields;
    da.dim = kDim;
    alouette::FieldDerivatives df;
    df.n_fields = kFields;
    df.dim = kDim;
    for (alouette::Field<double>& f : grad_a) da.grad.push_back(std::cref(f));
    for (alouette::Field<double>& f : lap_a) da.lap.push_back(std::cref(f));
    for (alouette::Field<double>& f : grad_f) df.grad.push_back(std::cref(f));
    for (alouette::Field<double>& f : lap_f) df.lap.push_back(std::cref(f));
    std::vector<alouette::Field<double>> flux_a;
    std::vector<alouette::Field<double>> flux_f;
    for (int a = 0; a < kFields; ++a) {
      for (int d = 0; d < kDim; ++d) {
        flux_a.emplace_back("Ja", N, N, 1);
        flux_f.emplace_back("Jf", N, N, 1);
      }
    }
    alouette::Fields ja;
    alouette::Fields jf;
    for (alouette::Field<double>& f : flux_a) ja.push_back(std::ref(f));
    for (alouette::Field<double>& f : flux_f) jf.push_back(std::ref(f));
    affine_model.flux_density(us_a, da, ja);
    free_model.flux_density(us_f, df, jf);

    double max_psi = 0.0;
    double max_psi_gas = 0.0;
    double max_dep = 0.0;
    double max_dep_gas = 0.0;
    double max_flux_diff = 0.0;
    double max_flux = 0.0;
    double max_seam_mobility_a = 0.0;
    double max_seam_mobility_f = 0.0;
    double max_seam_flux_a = 0.0;
    double max_seam_flux_f = 0.0;
    long band_cells = 0;
    long gas_cells = 0;
    KahanSum area_a;
    KahanSum area_f;
    for (int j = 0; j < N; ++j) {
      const double y = static_cast<double>(j) * grid.dy;
      for (int i = 0; i < N; ++i) {
        const double x = static_cast<double>(i) * grid.dx;
        const double phi_a_cell = phi_a.host(i, j);
        const double phi_f_cell = phi_f.host(i, j);
        area_a.add(1.0 - phi_a_cell);
        area_f.add(1.0 - phi_f_cell);
        // The POINTWISE diagnostics (psi, the departure from equilibrium, the
        // mobility) are evaluated at the PHYSICAL temperature: Theta in the
        // affine run, field 1 in the free one. The flux above was computed by
        // the model from T_periodic, which is what a step actually sees.
        const double T_used_a =
            theta_of(layout, j, T_a.host(i, j), kGradient);
        const double T_used_f = T_f.host(i, j);
        const double psi_a =
            affine_model.psi_of(phi_a_cell, rho_a.host(i, j), T_used_a);
        const double psi_f =
            free_model.psi_of(phi_f_cell, rho_f.host(i, j), T_used_f);
        const double dep_a = std::abs(psi_a - affine_model.psi_eq(T_used_a));
        const double dep_f = std::abs(psi_f - free_model.psi_eq(T_used_f));
        const double jx_a = flux_a[2 * kDim + 0].host(i, j);
        const double jy_a = flux_a[2 * kDim + 1].host(i, j);
        const double jx_f = flux_f[2 * kDim + 0].host(i, j);
        const double jy_f = flux_f[2 * kDim + 1].host(i, j);
        if (in_interface_band(x, y, kRadius, kThickness)) {
          ++band_cells;
          max_psi = std::max(max_psi, std::abs(psi_a - psi_f));
          max_dep = std::max(max_dep, std::abs(dep_a - dep_f));
          max_flux_diff = std::max(
              max_flux_diff,
              std::sqrt((jx_a - jx_f) * (jx_a - jx_f) +
                        (jy_a - jy_f) * (jy_a - jy_f)));
          max_flux = std::max(max_flux, std::sqrt(jx_a * jx_a + jy_a * jy_a));
          max_flux = std::max(max_flux, std::sqrt(jx_f * jx_f + jy_f * jy_f));
          if (phi_a_cell <= 0.5 && phi_f_cell <= 0.5) {
            ++gas_cells;
            max_psi_gas = std::max(max_psi_gas, std::abs(psi_a - psi_f));
            max_dep_gas = std::max(max_dep_gas, std::abs(dep_a - dep_f));
          }
        }
        if (in_seam_collar(y, grid.Ly, kThickness)) {
          const double ma =
              affine_model.potential_mobility(phi_a_cell, T_used_a);
          const double mf =
              free_model.potential_mobility(phi_f_cell, T_used_f);
          max_seam_mobility_a = std::max(max_seam_mobility_a, std::abs(ma));
          max_seam_mobility_f = std::max(max_seam_mobility_f, std::abs(mf));
          max_seam_flux_a = std::max(max_seam_flux_a, std::abs(jy_a));
          max_seam_flux_f = std::max(max_seam_flux_f, std::abs(jy_f));
        }
      }
    }

    const double velocity_scale =
        std::max(std::abs(point.vy_a), std::abs(point.vy_f));
    const double velocity_difference =
        std::abs(point.vy_a - point.vy_f) / std::max(velocity_scale, kTiny);
    const double area_scale = global_sum(area_a.value());
    const double area_free = global_sum(area_f.value());
    const double area_difference =
        std::abs(area_scale - area_free) / std::max(area_scale, kTiny);

    char name[160];
    const std::string prefix =
        std::string("pore_migration.affine.seam.") + point.label + ".";
    std::snprintf(name, sizeof(name), "%sband_cells", prefix.c_str());
    gold::record(name, static_cast<double>(band_cells));
    std::snprintf(name, sizeof(name), "%sgas_cells", prefix.c_str());
    gold::record(name, static_cast<double>(gas_cells));
    std::snprintf(name, sizeof(name), "%saffine_vy", prefix.c_str());
    gold::record(name, point.vy_a);
    std::snprintf(name, sizeof(name), "%sfree_vy", prefix.c_str());
    gold::record(name, point.vy_f);
    std::snprintf(name, sizeof(name), "%svelocity_difference", prefix.c_str());
    gold::record(name, velocity_difference);
    std::snprintf(name, sizeof(name), "%saffine_vx", prefix.c_str());
    gold::record(name, point.vx_a);
    std::snprintf(name, sizeof(name), "%sfree_vx", prefix.c_str());
    gold::record(name, point.vx_f);
    std::snprintf(name, sizeof(name), "%sraw_psi_difference", prefix.c_str());
    gold::record(name, max_psi);
    std::snprintf(name, sizeof(name), "%sraw_psi_difference_gas",
                  prefix.c_str());
    gold::record(name, max_psi_gas);
    std::snprintf(name, sizeof(name), "%sdeparture_difference", prefix.c_str());
    gold::record(name, max_dep);
    std::snprintf(name, sizeof(name), "%sdeparture_difference_gas",
                  prefix.c_str());
    gold::record(name, max_dep_gas);
    std::snprintf(name, sizeof(name), "%sflux_difference", prefix.c_str());
    gold::record(name, max_flux_diff);
    std::snprintf(name, sizeof(name), "%sflux_scale", prefix.c_str());
    gold::record(name, max_flux);
    std::snprintf(name, sizeof(name), "%saffine_area", prefix.c_str());
    gold::record(name, area_scale);
    std::snprintf(name, sizeof(name), "%sfree_area", prefix.c_str());
    gold::record(name, area_free);
    std::snprintf(name, sizeof(name), "%sarea_difference", prefix.c_str());
    gold::record(name, area_difference);
    std::snprintf(name, sizeof(name), "%sseam_mobility_affine", prefix.c_str());
    gold::record(name, max_seam_mobility_a);
    std::snprintf(name, sizeof(name), "%sseam_mobility_free", prefix.c_str());
    gold::record(name, max_seam_mobility_f);
    std::snprintf(name, sizeof(name), "%sseam_normal_flux_affine",
                  prefix.c_str());
    gold::record(name, max_seam_flux_a);
    std::snprintf(name, sizeof(name), "%sseam_normal_flux_free",
                  prefix.c_str());
    gold::record(name, max_seam_flux_f);

    if (std::string(point.label) == "matched") {
      // THE TWO AMENDED REGRESSION CHECKS, at the matched time where the two
      // formulations describe the same physical state. They pin the numbers a
      // code change must not move; they are NOT a demonstrated seam budget
      // (the metric was chosen after the measurement, see the function
      // header). The potential one is the psi difference on the GAS SIDE of
      // the interface band (the solid-side inversion amplifies by 1/chi ~ 1e4).
      check_true(
          "regression (matched time, amended): the gas-side potential "
          "difference is <= 1% of the imposed contrast",
          max_psi_gas <= kSeamPotentialBudget * contrast);
      check_true(
          "regression (matched time, amended): the centroid-velocity "
          "difference is <= 5%",
          velocity_difference <= kSeamVelocityBudget);
      // The collar's own statement: the pure solid has M_psi = 0 and
      // p' = 0, so a potential jump there is dynamically inert.
      check_true("the seam collar's mobility is negligible in both runs",
                 std::max(max_seam_mobility_a, max_seam_mobility_f) <=
                     1e-12 * std::max(affine_model.potential_mobility(
                                          0.0, warm.temp_ref),
                                      kTiny));
      check_true(
          "the seam collar's normal chemical flux is below 1e-12 of the "
          "interface-band flux scale",
          std::max(max_seam_flux_a, max_seam_flux_f) <=
              1e-12 * std::max(max_flux, kTiny));
    }
  }

  // The long-window difference is RECORDED, and the reading is explicitly
  // unresolved: a growing difference is what BOTH the free-mean loading decay
  // and a seam error predict, so the record cannot separate them.
  std::printf(
      "  NOTE the long-window difference is CONSISTENT WITH the free-mean "
      "loading decay (section 5 item 4), NOT PROVEN to be it; the full-\n"
      "       interface seam-budget claim stays UNRESOLVED (the metric was "
      "chosen after the measurement). The two budgets above are amended\n"
      "       regression pins at the matched snapshot time\n");
  std::printf("\n");
}

}  // namespace

// ---------------------------------------------------------------------------
// LEG 4: the affine rank invariance (np 1/2/4)
// ---------------------------------------------------------------------------

namespace {

/// Grid points of the rank-invariance fixture (the M-c trio's 64^2).
constexpr int kRankN = 64;
/// Steps of the rank-invariance fixture.
constexpr int kRankSteps = 20;
/// Time step of the rank-invariance fixture (thickness 0.5: bound 4.2e-2).
constexpr double kRankDt = 1.0e-3;
/// Interface width of the rank-invariance fixture (eps/dx = 5.1).
constexpr double kRankThickness = 0.5;
/// Pore radius of the rank-invariance fixture.
constexpr double kRankRadius = 1.5;

/**
 * \brief The rank-invariance fixture's parameter set.
 * \return The warm nondim set with the affine gradient and live kinetics.
 */
alouette::PoreMigrationParams rank_parameters() {
  alouette::PoreMigrationParams p =
      alouette::PoreMigration::nondim_parameters();
  p.thickness = kRankThickness;
  p.evolve_temperature = true;
  p.imposed_gradient = kAffineGradient;
  p.evap_enthalpy = kWarmEnthalpy * p.gas_constant * p.temp_ref;
  return p;
}

/**
 * \brief Lay the deterministic IC down from the GLOBAL index and the rank's
 *        layout, then evolve.
 *
 * The physical temperature used for the rho IC is formed from THIS rank's
 * geometry, exactly as the model will form it in the kernels, so the IC is
 * decomposition-independent.
 *
 * \param solver The solver (its model already has the geometry set).
 * \param layout The rank's layout.
 * \param params The model parameters.
 */
void evolve_rank(alouette::StabilizedSemiImplicit& solver,
                 const alouette::PoreMigration& model,
                 const alouette::PoreGeometryLayout& layout,
                 const alouette::PoreMigrationParams& params) {
  const alouette::SpectralGrid& grid = solver.grid();
  const double cx = 0.5 * grid.Lx;
  const double cy = 0.5 * grid.Ly;
  for (int j = 0; j < solver.field(0).extent(1); ++j) {
    const double y = static_cast<double>(grid.oy0 + j) * grid.dy;
    for (int i = 0; i < solver.field(0).extent(0); ++i) {
      const double x = static_cast<double>(grid.ox0 + i) * grid.dx;
      const double r = std::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy));
      const double phi =
          0.5 + 0.5 * std::tanh(2.0 * (r - kRankRadius) / kRankThickness);
      const double theta = theta_of(layout, j, params.temp_ref,
                                    params.imposed_gradient);
      solver.field(0).host(i, j) = phi;
      solver.field(1).host(i, j) = params.temp_ref;
      solver.field(2).host(i, j) = model.rho_eq(phi, theta);
    }
  }
  for (int s = 0; s < kRankSteps; ++s) {
    solver.step();
  }
}

/**
 * \brief The affine rank-invariance entry point.
 * \param argc Argument count.
 * \param argv `argv[1]` is the anchor directory, `argv[2]` optional
 *             `--anchor`.
 * \return 0 on success, 1 on a failed check, 2 on a usage error.
 */
int run_rank_invariance(int argc, char** argv) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (argc < 2) {
    std::fprintf(
        stderr,
        "usage: test_pore_migration_affine <dir> [--anchor]\n");
    return 2;
  }
  const std::filesystem::path dir(argv[1]);
  const bool anchor = argc >= 3 && std::string(argv[2]) == "--anchor";
  const alouette::PoreMigrationParams params = rank_parameters();
  const alouette::SpectralGrid grid(kRankN, kRankN, kTwoPi, kTwoPi);

  if (anchor) {
    if (size != 1) {
      throw std::runtime_error("the affine anchor is written at np = 1 only");
    }
    std::filesystem::create_directories(dir);
    alouette::PoreMigration model(params);
    alouette::StabilizedSemiImplicit solver(grid, model, kRankDt);
    alouette::PoreGeometryLayout layout;
    layout.origin_y = 0.0;
    layout.dy = grid.dy;
    layout.ly = grid.Ly;
    layout.local_y0 = solver.local_y0();
    layout.ny = solver.field(0).extent(1);
    model.set_geometry(layout);
    evolve_rank(solver, model, layout, params);
    solver.save_checkpoint((dir / "anchor_affine.h5").string());
    std::ofstream txt(dir / "anchor_affine.txt");
    txt << "F " << std::hexfloat << solver.lyapunov() << std::endl;
    if (!txt) {
      throw std::runtime_error("cannot write anchor_affine.txt");
    }
    std::printf("affine anchor written: %s (np=1, %d steps)\n",
                (dir / "anchor_affine.h5").string().c_str(), kRankSteps);
    return 0;
  }

  // The comparison leg: evolve on THIS decomposition, then load the np=1
  // anchor into a second solver that shares it, and memcmp the slabs. Every
  // validation goes through core::collective_failure (rule 9): a per-rank
  // mismatch must not unwind one rank while its peers enter the next
  // collective.
  void* const comm = alouette::Runtime::mpi_comm();
  alouette::PoreMigration model(params);
  alouette::StabilizedSemiImplicit evolved(grid, model, kRankDt);
  alouette::PoreGeometryLayout layout;
  layout.origin_y = 0.0;
  layout.dy = grid.dy;
  layout.ly = grid.Ly;
  layout.local_y0 = evolved.local_y0();
  layout.ny = evolved.field(0).extent(1);
  model.set_geometry(layout);
  evolve_rank(evolved, model, layout, params);

  // The offset arithmetic is exercised only if some rank's slab starts past
  // global row 0: assert it rather than assume the decomposition.
  {
    int any_offset = 0;
    const int local_offset = layout.local_y0 > 0 ? 1 : 0;
    MPI_Allreduce(&local_offset, &any_offset, 1, MPI_INT, MPI_LOR,
                  MPI_COMM_WORLD);
    if (size > 1) {
      const std::string message =
          any_offset == 0
              ? "no rank reported a NON-ZERO local_y0: the geometry offset "
                "arithmetic was not exercised"
              : std::string();
      const std::string failure =
          alouette::core::collective_failure(message.empty(), message, comm);
      if (!failure.empty()) {
        throw std::runtime_error(failure);
      }
    }
  }

  {
    std::string message;
    for (int a = 0; a < kFields; ++a) {
      const int lx = evolved.field(a).extent(0);
      if (lx != kRankN) {
        message = "field " + std::to_string(a) + " has local x extent " +
                  std::to_string(lx) + " at np=" + std::to_string(size) +
                  " (the x axis must never be split)";
        break;
      }
    }
    const std::string failure =
        alouette::core::collective_failure(message.empty(), message, comm);
    if (!failure.empty()) {
      throw std::runtime_error(failure);
    }
  }

  alouette::StabilizedSemiImplicit from_anchor(grid, model, kRankDt);
  from_anchor.load_checkpoint((dir / "anchor_affine.h5").string());
  for (int a = 0; a < kFields; ++a) {
    const alouette::Field<double>& fa = evolved.field(a);
    const alouette::Field<double>& fb = from_anchor.field(a);
    const std::size_t bytes = static_cast<std::size_t>(fa.extent(0)) *
                              static_cast<std::size_t>(fa.extent(1)) *
                              static_cast<std::size_t>(fa.extent(2)) *
                              sizeof(double);
    const bool local_ok =
        std::memcmp(fa.host_data(), fb.host_data(), bytes) == 0;
    const std::string message =
        local_ok ? std::string()
                 : "field " + std::to_string(a) +
                       " differs from the np=1 affine anchor (np=" +
                       std::to_string(size) + ")";
    const std::string failure =
        alouette::core::collective_failure(local_ok, message, comm);
    if (!failure.empty()) {
      throw std::runtime_error(failure);
    }
  }

  double anchor_f = 0.0;
  alouette::core::collective_guard(comm, "the affine anchor report", [&] {
    std::ifstream txt(dir / "anchor_affine.txt");
    std::string label;
    std::string token;
    txt >> label >> token;
    if (label != "F") {
      throw std::runtime_error("malformed anchor_affine.txt");
    }
    anchor_f = std::strtod(token.c_str(), nullptr);
    if (!std::isfinite(anchor_f)) {
      throw std::runtime_error("anchor_affine.txt carries a non-finite F");
    }
  });
  const double f = evolved.lyapunov();
  const double scale = std::max(std::abs(anchor_f), 1e-280);
  const bool same = std::isfinite(f) && std::abs(f - anchor_f) <= 1e-12 * scale;
  const std::string message =
      same ? std::string()
           : "lyapunov differs from the affine anchor beyond 1e-12 relative "
             "(np=" + std::to_string(size) + ")";
  const std::string failure =
      alouette::core::collective_failure(same, message, comm);
  if (!failure.empty()) {
    throw std::runtime_error(failure);
  }
  std::printf("GOLD pore_migration.affine_rank_lyapunov np=%d computed=%a "
              "anchor=%a\n",
              size, f, anchor_f);
  std::printf("PASS: pore_migration.affine_rank_invariance_%d (fields "
              "bit-exact against the anchor, some local_y0 > 0)\n",
              size);
  return 0;
}

}  // namespace

// The two MPI regressions are defined below the dispatcher (they are the last
// case arms); forward declarations keep the dispatch table first.
int run_global_3d();
int run_collective();

/**
 * \brief Dispatch the selected gate.
 * \param argc Argument count.
 * \param argv Argument vector (see `main`).
 * \return 0 on success, non-zero on a failed check or usage error.
 */
static int run(int argc, char** argv) {
  const std::string selected = (argc > 1) ? std::string(argv[1]) : std::string();
  if (selected == "rank_invariance") {
    return run_rank_invariance(argc - 1, argv + 1);
  }
  if (selected == "global_3d") {
    return run_global_3d();
  }
  if (selected == "collective") {
    return run_collective();
  }
  int ran = 0;
  if (selected.empty() || selected == "kernel") {
    gate_kernel();
    ++ran;
  }
  if (selected.empty() || selected == "migration") {
    gate_migration();
    ++ran;
  }
  if (selected.empty() || selected == "seam") {
    gate_seam();
    ++ran;
  }
  if (ran == 0) {
    std::fprintf(stderr, "unknown gate '%s'\n", selected.c_str());
    return 1;
  }
  if (failures != 0) {
    std::fprintf(stderr, "FAIL: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf("PASS: pore migration (the affine held-gradient mode)\n");
  return 0;
}

// ---------------------------------------------------------------------------
// The MPI regressions: a 3D GLOBAL grid split into one-plane slabs, and a
// rank-asymmetric missing layout. Both must REFUSE COLLECTIVELY; the second
// one is the F07 hang shape if the reduction is missing.
// ---------------------------------------------------------------------------

/// Grid points of the MPI regressions along each 2D axis.
constexpr int kCollectiveN = 32;
/// Global z extent of the 3D regression (two planes, one per rank at np = 2).
constexpr int kCollectiveNz = 2;

/**
 * \brief A 3D GLOBAL grid whose local slabs are single planes must refuse in
 *        affine mode, and the same run in the FREE mode must step.
 *
 * `StabilizedSemiImplicit` keeps the GLOBAL dimensionality in
 * `FieldDerivatives::dim` (a split along z leaves `local nz == 1` on every
 * rank), so the local-extent check alone cannot see this grid. The free
 * control proves the refusal is the affine mode's, not 3D's.
 *
 * \return 0 on success, 1 on a failed check.
 */
int run_global_3d() {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  void* const comm = alouette::Runtime::mpi_comm();
  if (size < 2) {
    std::fprintf(stderr,
                 "global_3d: this regression needs np >= 2 (a z-split is "
                 "what leaves one plane per rank)\n");
    return 2;
  }

  alouette::PoreMigrationParams params =
      alouette::PoreMigration::nondim_parameters();
  params.evolve_temperature = true;
  params.thickness = 0.5;
  params.imposed_gradient = kAffineGradient;
  params.evap_enthalpy = kWarmEnthalpy * params.gas_constant * params.temp_ref;

  const alouette::SpectralGrid grid(kCollectiveN, kCollectiveN, kCollectiveNz,
                                    kTwoPi, kTwoPi, kTwoPi);

  // A live-transport affine model with its per-rank layout.
  alouette::PoreMigration affine(params);
  alouette::StabilizedSemiImplicit solver(grid, affine, 1.0e-3);
  const bool one_plane = solver.field(0).extent(2) == 1;
  const bool global_3d = solver.grid().Nz > 1;
  {
    const bool ok = one_plane && global_3d;
    const std::string failure = alouette::core::collective_failure(
        ok,
        "the fixture did not decompose into one-plane slabs (local nz = " +
            std::to_string(solver.field(0).extent(2)) + ", global Nz = " +
            std::to_string(solver.grid().Nz) + "): the regression would not "
            "exercise the global-dimension rule",
        comm);
    if (!failure.empty()) {
      std::fprintf(stderr, "FAIL: %s\n", failure.c_str());
      return 1;
    }
  }
  alouette::PoreGeometryLayout layout;
  layout.origin_y = 0.0;
  layout.dy = solver.grid().dy;
  layout.ly = solver.grid().Ly;
  layout.local_y0 = solver.local_y0();
  layout.ny = solver.field(0).extent(1);
  affine.set_geometry(layout);
  for (int j = 0; j < solver.field(0).extent(1); ++j) {
    for (int i = 0; i < solver.field(0).extent(0); ++i) {
      solver.field(0).host(i, j, 0) = 0.5;
      solver.field(1).host(i, j, 0) = params.temp_ref;
      solver.field(2).host(i, j, 0) = affine.rho_eq(0.5, params.temp_ref);
    }
  }
  bool threw = false;
  std::string message;
  try {
    solver.step();
  } catch (const std::runtime_error& e) {
    threw = true;
    message = e.what();
  }
  const bool mentions =
      message.find("2D only") != std::string::npos &&
      message.find("GLOBAL") != std::string::npos;
  // MPI_INT reductions need int locals: passing a `bool*` (one byte) as an
  // MPI_INT buffer is a stack overwrite, not a reduction.
  const int local_threw = threw ? 1 : 0;
  const int local_mentions = mentions ? 1 : 0;
  int all_threw = 0;
  int all_mention = 0;
  MPI_Allreduce(&local_threw, &all_threw, 1, MPI_INT, MPI_LAND,
                MPI_COMM_WORLD);
  MPI_Allreduce(&local_mentions, &all_mention, 1, MPI_INT, MPI_LAND,
                MPI_COMM_WORLD);
  int ok = 1;
  if (!all_threw) {
    std::fprintf(stderr,
                 "FAIL: rank %d: a 3D global grid was NOT refused in the "
                 "affine mode (all ranks must throw)\n",
                 rank);
    ok = 0;
  }
  if (!all_mention) {
    std::fprintf(stderr,
                 "FAIL: rank %d: the refusal does not name the 2D-only / "
                 "GLOBAL rule: %s\n",
                 rank, message.c_str());
    ok = 0;
  }

  // The free control: the same 3D grid with E = 0 steps (the refusal above is
  // the affine mode's rule, not 3D support).
  alouette::PoreMigrationParams free_params = params;
  free_params.imposed_gradient = 0.0;
  alouette::PoreMigration free_model(free_params);
  alouette::StabilizedSemiImplicit free_solver(grid, free_model, 1.0e-3);
  for (int j = 0; j < free_solver.field(0).extent(1); ++j) {
    for (int i = 0; i < free_solver.field(0).extent(0); ++i) {
      free_solver.field(0).host(i, j, 0) = 0.5;
      free_solver.field(1).host(i, j, 0) = params.temp_ref;
      free_solver.field(2).host(i, j, 0) =
          free_model.rho_eq(0.5, params.temp_ref);
    }
  }
  bool free_threw = false;
  try {
    free_solver.step();
  } catch (const std::runtime_error& e) {
    free_threw = true;
    std::fprintf(stderr, "rank %d: the free 3D control threw: %s\n", rank,
                 e.what());
  }
  const int local_free_threw = free_threw ? 1 : 0;
  int any_free_threw = 0;
  MPI_Allreduce(&local_free_threw, &any_free_threw, 1, MPI_INT, MPI_LOR,
                MPI_COMM_WORLD);
  if (any_free_threw) {
    std::fprintf(stderr,
                 "FAIL: the E = 0 control was refused on a 3D grid (the "
                 "affine rule must not reject the free mode)\n");
    ok = 0;
  }
  if (!ok) {
    return 1;
  }
  if (rank == 0) {
    std::printf("PASS: pore_migration.affine_global_3d (np=%d, local nz = 1 "
                "on every rank, the affine mode refused the 3D GLOBAL grid "
                "collectively, the free mode stepped)\n",
                size);
  }
  return 0;
}

/**
 * \brief A rank-asymmetric missing layout must refuse on EVERY rank.
 *
 * Also the kernel path (`step`) on the same asymmetric models, because it
 * shares the validation helper: without the reduction, one rank unwinds while
 * its peers enter the next collective (the F07 hang).
 *
 * \return 0 on success, 1 on a failed check.
 */
int run_collective() {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size < 2) {
    std::fprintf(stderr, "collective: this regression needs np >= 2\n");
    return 2;
  }

  alouette::PoreMigrationParams params =
      alouette::PoreMigration::nondim_parameters();
  params.evolve_temperature = true;
  params.thickness = 0.5;
  params.imposed_gradient = kAffineGradient;
  params.evap_enthalpy = kWarmEnthalpy * params.gas_constant * params.temp_ref;

  const alouette::SpectralGrid grid(64, 64, kTwoPi, kTwoPi);
  alouette::PoreMigration model(params);
  alouette::StabilizedSemiImplicit solver(grid, model, 1.0e-3);
  // THE ASYMMETRY: only rank 0 hands its geometry over.
  if (rank == 0) {
    alouette::PoreGeometryLayout layout;
    layout.origin_y = 0.0;
    layout.dy = solver.grid().dy;
    layout.ly = solver.grid().Ly;
    layout.local_y0 = solver.local_y0();
    layout.ny = solver.field(0).extent(1);
    model.set_geometry(layout);
  }
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      solver.field(0).host(i, j) = 0.5;
      solver.field(1).host(i, j) = params.temp_ref;
      solver.field(2).host(i, j) = model.rho_eq(0.5, params.temp_ref);
    }
  }
  const alouette::ConstFields us{std::cref(solver.field(0)),
                                 std::cref(solver.field(1)),
                                 std::cref(solver.field(2))};

  int ok = 1;
  // (1) derived_field: collective in the affine mode.
  {
    alouette::Field<double> out("psi", nx, ny, 1);
    bool threw = false;
    std::string message;
    try {
      model.derived_field("psi", us, out);
    } catch (const std::runtime_error& e) {
      threw = true;
      message = e.what();
    }
    const int local_threw = threw ? 1 : 0;
    const int local_mentions =
        message.find("set_geometry") != std::string::npos ? 1 : 0;
    int all_threw = 0;
    int all_mention = 0;
    MPI_Allreduce(&local_threw, &all_threw, 1, MPI_INT, MPI_LAND,
                  MPI_COMM_WORLD);
    MPI_Allreduce(&local_mentions, &all_mention, 1, MPI_INT, MPI_LAND,
                  MPI_COMM_WORLD);
    if (!all_threw || !all_mention) {
      std::fprintf(stderr,
                   "FAIL: rank %d: derived_field did not refuse the "
                   "rank-asymmetric missing layout collectively (threw=%d, "
                   "message=%s)\n",
                   rank, static_cast<int>(threw), message.c_str());
      ok = 0;
    }
  }
  // (2) the kernel path (a step), the same asymmetric models.
  {
    bool threw = false;
    std::string message;
    try {
      solver.step();
    } catch (const std::runtime_error& e) {
      threw = true;
      message = e.what();
    }
    const int local_threw = threw ? 1 : 0;
    const int local_mentions =
        message.find("set_geometry") != std::string::npos ? 1 : 0;
    int all_threw = 0;
    int all_mention = 0;
    MPI_Allreduce(&local_threw, &all_threw, 1, MPI_INT, MPI_LAND,
                  MPI_COMM_WORLD);
    MPI_Allreduce(&local_mentions, &all_mention, 1, MPI_INT, MPI_LAND,
                  MPI_COMM_WORLD);
    if (!all_threw || !all_mention) {
      std::fprintf(stderr,
                   "FAIL: rank %d: the affine step did not refuse the "
                   "rank-asymmetric missing layout collectively (threw=%d, "
                   "message=%s)\n",
                   rank, static_cast<int>(threw), message.c_str());
      ok = 0;
    }
  }
  if (!ok) {
    return 1;
  }
  if (rank == 0) {
    std::printf("PASS: pore_migration.affine_collective (np=%d, one rank "
                "without set_geometry: derived_field AND the affine step "
                "refused on every rank, no hang)\n",
                size);
  }
  return 0;
}

/**
 * \brief The test entry point.
 * \param argc Argument count.
 * \param argv `argv[1]` is the gate name (`kernel`, `migration`, `seam`,
 *        `global_3d`, `collective`) or `rank_invariance`, which then takes
 *        `<dir> [--anchor]`.
 * \return 0 on success, non-zero on a failed check or a usage error.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 1;
  try {
    rc = run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_pore_migration_affine: %s\n", e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}

