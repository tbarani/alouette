// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_fission_gas_bubble.cxx
 * \brief The stage-4 bubble-on-a-grain-boundary gate: the dihedral angle.
 * \author Tommaso Barani
 *
 * THE PHYSICS. An intergranular bubble is a lens. Its semi-dihedral angle
 * alpha (the 2019 Table's theta/2) is fixed by the balance of the three
 * surface tensions at the triple line,
 *
 *   sigma_mm = 2 sigma_mb cos(alpha),
 *
 * and the interface energies are the ones the model itself produces:
 * sigma_mm = 1.5 J/m^2 exactly (the gamma = 3/2 anchor) and
 * sigma_mb = g(0.922) sqrt(kappa m) = 1.167055 J/m^2 (the independent
 * geodesic reference gated by fission_gas.interface). For those two the
 * relation gives alpha = 50.01 degrees, which is the 2019 Table's 50.
 *
 * THE SETUP. A 2D periodic cell with a flat grain boundary along the
 * middle and a bubble on it. The bubble starts as a CIRCLE of radius R
 * centred on the boundary, so its surfaces meet the boundary at 90 degrees:
 * the wrong angle by construction. The order parameters relax; the species
 * fields are closed with the GIBBS-THOMSON chemical potential (below), so
 * the bubble is held while its shape relaxes, and the angle is measured at
 * two bubble sizes.
 *
 * WHY THE CHEMICAL POTENTIAL IS IMPOSED. At mu = 0 a curved bubble is not
 * in equilibrium: the Allen-Cahn curvature flow contracts it on the same
 * R^2/(L kappa) time scale as the shape relaxes, and a measured 90-degree
 * cap was gone before the lens formed. The closure is the model's own
 * Gibbs-Thomson condition, derived by multiplying the radial
 * Euler-Lagrange equation by eta' and integrating across the interface:
 *
 *   omega_b - omega_m = -sigma_mb / R_curv,
 *
 * (one principal curvature, 2D), which at small mu is
 * mu = sigma_mb Va / (R_curv sum_s (c_bs - c_ms)). The curvature is
 * measured from the lens (R_arc = (a^2 + b^2)/(2b)) every few steps, so the
 * closure follows the shape instead of pinning the unstable fixed-mu
 * equilibrium. The species fields are set to
 * c_s = c_eq(h) + mu H_s(h)/Va, which the stage-1 kernel inverts to
 * exactly that mu.
 *
 * THE ANGLE, TWO WAYS. (a) The circle fit is the primary measurement: the
 * upper surface away from the tip is an arc, and a least-squares circle
 * through its eta = 1/2 contour gives alpha = acos(|y_c|/R) directly, free
 * of the triple-line core. (b) The tip geometry: a is the half-length on
 * the boundary and b the maximum half-height, and alpha = 2 atan(b/a) is
 * exact for the two circular arcs of an isotropic lens (the sagitta
 * relation tan(alpha/2) = (1-cos alpha)/sin alpha = b/a). The tip reading
 * is recorded and loosely gated: the diffuse core biases it high by about
 * 2.8 degrees, which the gate states rather than hides.
 *
 * THE UNITS. SI throughout, with Kim's coefficients: kappa = 5.4e-7 J/m,
 * m = 1.875e7 J/m^3, and the interface width l = 480 nm whose logistic
 * decay length is xi = sqrt(kappa/(2m)) = l/4 = 120 nm. The cell is
 * 0.125 l = 0.5 xi: two points per decay length, the knee of the width
 * gate's convergence. The mobility is set to 1 for the relaxation only: it
 * is a time scale, not a thermodynamic parameter.
 */
#include "alouette/core/Runtime.h"
#include "alouette/models/FissionGas.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int checks = 0;
constexpr double kPi = 3.14159265358979323846;
/// The grain-grain interface energy, exact from Eqs. (16)-(17).
constexpr double kSigmaMm = 1.5;  // J/m^2
/// The bubble-grain interface energy, g(0.922) sqrt(kappa m).
constexpr double kSigmaMb = 1.167054938425967;  // J/m^2
/// The logistic decay length divided by the interface width: sqrt(kappa/(2m))
/// = l/4 for the source-consistent coefficients.
constexpr double kDecayPerWidth = 0.25;

void require(bool value, const char* name) {
  ++checks;
  if (!value) throw std::runtime_error(name);
}

/// The model parameters: Kim's constants, the transport off, the mobility a
/// relaxation time scale.
alouette::FissionGasParams bubble_parameters() {
  alouette::FissionGasParams params = alouette::FissionGas::kim_parameters(2);
  params.diffusivity_gas = 0.0;
  params.diffusivity_vacancy = 0.0;
  params.reference_diffusivity_gas = 0.0;
  params.reference_diffusivity_vacancy = 0.0;
  params.production_gas = 0.0;
  params.production_vacancy = 0.0;
  params.mobility = 1.0;
  params.stabilization = 2.0;
  return params;
}

/// The value of the switching weight at one cell.
double switching_weight(const double* eta, std::size_t count) {
  double q = 0.0;
  for (std::size_t p = 0; p < count; ++p) q += eta[p] * eta[p];
  return eta[0] * eta[0] / q;
}

/**
 * \brief Project the species fields onto the constant-mu manifold.
 *
 * c_s = c_eq(h) + mu H_s(h)/Va, with H_s(h) = (1-h)/k_ms + h/k_bs. The
 * stage-1 kernel recovers mu = Va (c - c_eq)/H, so the projection puts the
 * state exactly on a uniform chemical potential. At mu = 0 this is the
 * coexistence manifold of docs/DESIGN_STAGE4_INTERFACE.md.
 *
 * \param solver The solver.
 * \param params The model parameters.
 * \param mu The chemical potential [J/defect].
 */
void project_species(alouette::StabilizedSemiImplicit& solver,
                     const alouette::FissionGasParams& params, double mu) {
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  const auto& gas = params.gas;
  const auto& vacancy = params.vacancy;
  for (int i = 0; i < nx; ++i) {
    for (int j = 0; j < ny; ++j) {
      double eta[alouette::FissionGas::max_phases];
      for (int p = 0; p < 3; ++p) eta[p] = solver.field(p).host(i, j);
      const double h = switching_weight(eta, 3);
      const double h_gas = (1.0 - h) / gas.curvature_matrix +
                           h / gas.curvature_bubble;
      const double h_vacancy = (1.0 - h) / vacancy.curvature_matrix +
                               h / vacancy.curvature_bubble;
      solver.field(3).host(i, j) =
          (1.0 - h) * gas.equilibrium_matrix +
          h * gas.equilibrium_bubble + mu * h_gas / params.atomic_volume;
      solver.field(4).host(i, j) =
          (1.0 - h) * vacancy.equilibrium_matrix +
          h * vacancy.equilibrium_bubble +
          mu * h_vacancy / params.atomic_volume;
    }
  }
}

/// The initial state: a flat boundary between grain 1 (below) and grain 2
/// (above) along y = Ly/2, and a bubble of the given radius centred on it.
/// For the first state it is a circle (the wrong, 90-degree angle).
void initial_state(alouette::StabilizedSemiImplicit& solver,
                   const alouette::SpectralGrid& grid, double radius,
                   double xi) {
  const double x0 = 0.5 * grid.Lx;
  const double y0 = 0.5 * grid.Ly;
  for (int i = 0; i < grid.Nx; ++i) {
    const double x = grid.dx * (grid.ox0 + i);
    for (int j = 0; j < grid.Ny; ++j) {
      const double y = grid.dy * (grid.oy0 + j);
      const double r = std::hypot(x - x0, y - y0);
      const double bubble = 1.0 / (1.0 + std::exp((r - radius) / xi));
      const double grain = 1.0 / (1.0 + std::exp((y - y0) / xi));
      solver.field(0).host(i, j) = bubble;
      solver.field(1).host(i, j) = (1.0 - bubble) * grain;
      solver.field(2).host(i, j) = (1.0 - bubble) * (1.0 - grain);
    }
  }
}

/// The linear interpolation of the crossing of 0.5 between two samples.
double crossing(double a, double b) {
  return (0.5 - a) / (b - a);
}

/// The measured lens geometry and angle.
struct Lens {
  double half_length{0.0};     ///< a, along the boundary, in metres.
  double half_height{0.0};     ///< b, across the boundary, in metres.
  double angle_geometry{0.0};  ///< 2 atan(b/a), degrees.
  double angle_circle{0.0};    ///< from a circle fit, degrees.
  double arc_radius{0.0};      ///< the fitted arc radius, metres.
};

/**
 * \brief Measure the lens from the bubble field.
 *
 * The bubble is symmetric about the centre column and the boundary row.
 * The half-length is where the field crosses 0.5 along the row nearest the
 * boundary, and the half-height where it crosses along the centre column;
 * both are linearly interpolated. The tangent angle uses the central
 * difference of the field at the contour point two cells above the
 * boundary, which is outside the triple-line core but still close to it.
 *
 * \param solver The relaxed solver.
 * \param grid The grid.
 * \return The measured lens.
 */
Lens measure_lens(alouette::StabilizedSemiImplicit& solver,
                  const alouette::SpectralGrid& grid) {
  const int nx = grid.Nx;
  const int ny = grid.Ny;
  const int ic = nx / 2;
  const int j0 = ny / 2;
  Lens lens;
  int i = ic;
  while (i + 1 < nx && solver.field(0).host(i + 1, j0) > 0.5) ++i;
  const double t = crossing(solver.field(0).host(i, j0),
                            solver.field(0).host(i + 1, j0));
  lens.half_length =
      (static_cast<double>(i) + t - static_cast<double>(ic)) * grid.dx;
  int j = j0;
  while (j + 1 < ny && solver.field(0).host(ic, j + 1) > 0.5) ++j;
  const double s = crossing(solver.field(0).host(ic, j),
                            solver.field(0).host(ic, j + 1));
  lens.half_height =
      (static_cast<double>(j) + s - static_cast<double>(j0)) * grid.dy;
  lens.angle_geometry =
      2.0 * std::atan(lens.half_height / lens.half_length) * 180.0 / kPi;
  // The circle fit: the upper surface away from the tip is an arc, and the
  // fit is insensitive to the triple-line core that biases a and b. The
  // circle x^2 + (y - yc)^2 = R^2 is linear in (2 yc, R^2 - yc^2), so the
  // fit is a least-squares line through (y, x^2 + y^2).
  const double x0 = 0.5 * grid.Lx;
  const double y0 = 0.5 * grid.Ly;
  double s_yy = 0.0, s_y = 0.0, s_r = 0.0, s_yr = 0.0, s_1 = 0.0;
  int points = 0;
  const int i_lo = ic - static_cast<int>(0.8 * lens.half_length / grid.dx);
  const int i_hi = ic + static_cast<int>(0.8 * lens.half_length / grid.dx);
  for (int ii = i_lo; ii <= i_hi; ++ii) {
    if (ii <= 0 || ii >= nx - 1) continue;
    int jj = j0;
    while (jj + 1 < ny && solver.field(0).host(ii, jj + 1) > 0.5) ++jj;
    if (jj + 1 >= ny) continue;
    const double yy = (static_cast<double>(jj) +
                       crossing(solver.field(0).host(ii, jj),
                                solver.field(0).host(ii, jj + 1))) *
                      grid.dy - y0;
    const double xx = grid.dx * (grid.ox0 + ii) - x0;
    const double rr = xx * xx + yy * yy;
    s_yy += yy * yy;
    s_y += yy;
    s_r += rr;
    s_yr += yy * rr;
    s_1 += 1.0;
    ++points;
  }
  if (points > 8) {
    const double denom = s_1 * s_yy - s_y * s_y;
    if (std::abs(denom) > 0.0) {
      const double A = (s_1 * s_yr - s_y * s_r) / denom;  // 2 yc
      const double B = (s_r - A * s_y) / s_1;             // R^2 - yc^2
      const double yc = 0.5 * A;
      const double radius_sq = B + yc * yc;
      if (radius_sq > 0.0) {
        const double radius = std::sqrt(radius_sq);
        lens.arc_radius = radius;
        const double cosine = std::min(1.0, std::abs(yc) / radius);
        lens.angle_circle = std::acos(cosine) * 180.0 / kPi;
      }
    }
  }
  return lens;
}

/// The result of one lens relaxation.
struct LensRun {
  Lens lens;
  int steps{0};
  double size_start{0.0};
  double size_end{0.0};
};

/**
 * \brief Relax a lens with the Gibbs-Thomson closure and measure it.
 *
 * \param nx Number of cells along each axis (the cell is square).
 * \param domain_widths The domain edge in interface widths.
 * \param radius The initial circle radius in interface widths.
 * \param max_steps The relaxation budget.
 * \param record_every When positive, print the angle every this many steps.
 * \return The measured run.
 */
LensRun relax_lens(int nx, double domain_widths, double radius,
                   int max_steps, int record_every) {
  alouette::FissionGasParams params = bubble_parameters();
  const double l = 4.0 * std::sqrt(params.kappa / (2.0 * params.barrier_coeff));
  const double xi = kDecayPerWidth * l;
  const alouette::SpectralGrid grid(nx, nx, domain_widths * l,
                                    domain_widths * l);
  alouette::FissionGas model(params);
  const double dt = 4e-9;
  alouette::StabilizedSemiImplicit solver(grid, model, dt);
  const double delta_c =
      (params.gas.equilibrium_bubble - params.gas.equilibrium_matrix) +
      (params.vacancy.equilibrium_bubble - params.vacancy.equilibrium_matrix);
  const double initial_radius = radius * l;
  double mu = kSigmaMb * params.atomic_volume / (initial_radius * delta_c);
  initial_state(solver, grid, initial_radius, xi);
  project_species(solver, params, mu);
  LensRun run;
  run.size_start = initial_radius;
  std::vector<double> before(static_cast<std::size_t>(nx * nx));
  for (int s = 0; s < max_steps; ++s) {
    for (int i = 0; i < nx; ++i)
      for (int j = 0; j < nx; ++j)
        before[static_cast<std::size_t>(i * nx + j)] =
            solver.field(0).host(i, j);
    solver.step();
    // The Gibbs-Thomson closure: every few steps, re-read the lens curvature
    // and move mu with it. Pinning mu would put the bubble at the unstable
    // fixed-mu equilibrium; following the shape holds it while the angle
    // relaxes.
    if (s % 5 == 0) {
      const Lens now = measure_lens(solver, grid);
      const double a = std::max(now.half_length, 0.25 * l);
      const double b = std::max(now.half_height, 0.1 * l);
      const double arc_radius = (a * a + b * b) / (2.0 * b);
      mu = kSigmaMb * params.atomic_volume / (arc_radius * delta_c);
    }
    project_species(solver, params, mu);
    ++run.steps;
    double change = 0.0;
    for (int i = 0; i < nx; ++i)
      for (int j = 0; j < nx; ++j)
        change = std::max(change,
                          std::abs(solver.field(0).host(i, j) -
                                   before[static_cast<std::size_t>(i * nx + j)]));
    if (record_every > 0 && s % record_every == 0) {
      const Lens probe = measure_lens(solver, grid);
      std::cout << "GOLD fission_gas.lens_t" << s
                << " geometry=" << probe.angle_geometry
                << " circle=" << probe.angle_circle
                << " a=" << probe.half_length / l
                << " b=" << probe.half_height / l
                << " mu=" << mu << '\n';
    }
    if (change < 1e-12) break;
  }
  run.lens = measure_lens(solver, grid);
  run.size_end = run.lens.half_length;
  return run;
}

}  // namespace

/**
 * \brief The stage-4 bubble-on-a-grain-boundary gate.
 * \return 0 when every check passed, 1 on the first failure.
 */
int run() {
  std::cout << std::setprecision(15);
  try {
    const double expected_angle =
        std::acos(kSigmaMm / (2.0 * kSigmaMb)) * 180.0 / kPi;

    // The primary run: 96 cells over 12 interface widths, a circle of radius
    // 1.5 widths. The cell is 0.125 l = 0.5 xi, two points per decay length.
    const LensRun primary = relax_lens(96, 12.0, 1.5, 900, 100);
    std::cout << "GOLD fission_gas.lens_angle computed="
              << primary.lens.angle_geometry << " reference="
              << expected_angle << " steps=" << primary.steps << '\n';
    std::cout << "GOLD fission_gas.lens_circle computed="
              << primary.lens.angle_circle << " reference="
              << expected_angle << '\n';
    std::cout << "GOLD fission_gas.lens_size_start=" << primary.size_start
              << " end=" << primary.size_end << '\n';
    // The PRIMARY measurement is the circle fit: the upper arc away from
    // the tip is a circle, and the fit avoids the triple-line core. The
    // tolerance is 2 DEGREES, absolute. The tip-based readings are recorded
    // and gated only loosely, because they are BIASED by that core: the
    // measured geometry (2 atan(b/a), using the tip and the top) runs ~2.8
    // degrees high, and the local normal at the tip ~8 degrees high. That is
    // a property of a diffuse triple junction, not of the model's surface
    // energies, and the circle fit is the reading that asymptotes to
    // Young's angle.
    require(std::abs(primary.lens.angle_circle - expected_angle) <= 2.0,
            "the lens circle-fit angle against Young");
    require(std::abs(primary.lens.angle_geometry - expected_angle) <= 4.0,
            "the tip geometry is the same lens (core-biased cross-check)");

    // The second run: the same resolution and the same physics at a larger
    // radius. The angle is scale invariant, and the agreement of the two is
    // the measurement that makes the self-similarity argument checkable.
    const LensRun larger = relax_lens(96, 14.0, 2.0, 900, 0);
    std::cout << "GOLD fission_gas.lens_angle_large computed="
              << larger.lens.angle_geometry << " reference="
              << expected_angle << " steps=" << larger.steps << '\n';
    std::cout << "GOLD fission_gas.lens_circle_large computed="
              << larger.lens.angle_circle << " reference="
              << expected_angle << " steps=" << larger.steps << '\n';
    require(std::abs(larger.lens.angle_circle - expected_angle) <= 2.0,
            "the larger lens circle-fit angle against Young");
    require(std::abs(primary.lens.angle_circle -
                     larger.lens.angle_circle) <= 1.0,
            "the two lens sizes agree (self-similarity)");
    require(larger.lens.half_height > 0.5e-7,
            "the lens must not have collapsed before it was measured");

    std::cout << "GOLD fission_gas.bubble_checks=" << checks << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

/**
 * \brief The test entry point.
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
