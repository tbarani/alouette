// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_boundary_conduction.cxx
 * \brief Gates for thermal::BoundaryConduction: the boundary rows, the discrete
 *        energy balance, laminate resistor chains, a dense oracle, refinement
 *        order, SPD, and the refusal/staging surface.
 * \author Tommaso Barani
 */
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Runtime.h"
#include "alouette/thermal/BoundaryConduction.h"
#include "bc_dense_oracle.h"
#include "gold.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

/// Algebraic gates (operator rows, balance, dense oracle, profile): these are the
/// scheme's OWN identities on O(1)-scaled fixtures, so the only error available is
/// roundoff. The temperature profile gate is stated as a relative-Linf bound on the
/// ANSWER, which is the quantity that matters; the solve's own stopping tolerance
/// is set by `data_atol` below and is deliberately looser than this.
constexpr double kAlgebraTol = 1e-10;
constexpr double kProfileTol = 1e-11;

/// Refinement: the error must fall by at least this factor per halving. A FLOOR on
/// the observed order (1.5 == order 0.58), deliberately not a pre-claimed second
/// order: the cell-centred half-cell closure is exact for a linear field and only
/// first-order-ish for a curved one near a boundary, and what the curved case
/// actually does is the thing this gate exists to MEASURE and print.
constexpr double kRefinementMinFactor = 1.5;

/// How far below the data scale the solve's absolute stopping floor sits.
constexpr double kAtolRelative = 1e-12;

int failures = 0;

/// Report a failed expectation.
void expect(bool condition, const std::string& what) {
  if (condition) {
    std::printf("  ok   %s\n", what.c_str());
  } else {
    std::printf("  FAIL %s\n", what.c_str());
    ++failures;
  }
}

using alouette::thermal::BoundaryConduction;
using alouette::thermal::BoundaryData;
using alouette::thermal::FaceKind;

/// A rectangle with the given cell counts and lengths, over the world comm.
alouette::core::BoundaryGrid make_grid(int nx, int ny, double lx, double ly) {
  return alouette::core::BoundaryGrid(nx, ny, lx, ly, alouette::Runtime::mpi_comm());
}

/// Fill a slab Field from an x-fastest vector.
void fill(alouette::Field<double>& f, const std::vector<double>& v) {
  const std::size_t n = f.size();
  for (std::size_t c = 0; c < n; ++c) f.host_data()[c] = v[c];
}

/// Read a slab Field into an x-fastest vector.
std::vector<double> dump(const alouette::Field<double>& f) {
  return std::vector<double>(f.host_data(), f.host_data() + f.size());
}

/// Relative L-infinity difference of two equal-length vectors.
double linf(const std::vector<double>& a, const std::vector<double>& b, double scale) {
  double worst = 0.0;
  for (std::size_t c = 0; c < a.size(); ++c) {
    worst = std::max(worst, std::abs(a[c] - b[c]));
  }
  return worst / std::max(scale, 1e-300);
}

/**
 * \brief An absolute stopping floor scaled by the problem's DATA, not by the
 *        assembled right-hand side.
 *
 * WHY THIS EXISTS. The solver stops on `||r||_V <= atol + rtol ||rhs||_V`. For a
 * constant `k` with a linear load and no source the assembled `rhs` is itself the
 * cancellation of two O(2 k T / h^2) terms, because the lift already solves the
 * problem: `||rhs||_V` is then roundoff of the DATA scale, and `rtol ||rhs||_V`
 * asks for agreement to a fraction of round-off -- an unreachable target that a
 * solver would report as non-convergence while holding the exact answer. Scaling
 * the floor by the data (`|| S ||` and the boundary term, the two things a right
 * hand side is made of) keeps the criterion meaningful on both a loaded and an
 * exactly-lifted problem.
 *
 * \param nx    Cells along x.
 * \param ny    Cells along y.
 * \param lx    Length along x.
 * \param ly    Length along y.
 * \param kmax  Largest conductivity.
 * \param smax  Largest |source|.
 * \param tref  Largest |prescribed face temperature|.
 * \param rel   How far below the data scale the floor sits (default
 *              `kAtolRelative`). The dense-oracle legs pass a decade smaller, so
 *              their discrete balance identity is not limited by the stopping
 *              floor: with the default the solve stops at `||r||_V ~ 2e-7`, and
 *              the boundary-flux error that leaves is ~30x it, which showed up as
 *              a 20% overshoot of a round-off-scaled balance tolerance. The identity is exact at
 *              the converged solution, so the way to test it at round-off is to
 *              converge, not to widen the bound.
 * \return The floor, `rel` times the V-weighted data scale.
 */
double data_atol(int nx, int ny, double lx, double ly, double kmax, double smax,
                 double tref, double rel = kAtolRelative) {
  const double hx = lx / static_cast<double>(nx);
  const double hy = ly / static_cast<double>(ny);
  const double hmin = std::min(hx, hy);
  const double unit =
      std::max(smax, 2.0 * kmax * std::abs(tref) / (hmin * hmin));
  const double n_cells = static_cast<double>(nx) * static_cast<double>(ny);
  return rel * unit * std::sqrt(n_cells * hx * hy);
}

/**
 * \brief The two boundary rows section 4.1 names explicitly.
 *
 * \verbatim
 *   one Dirichlet face, constant a:  (3 a u_0 - a u_1) / h^2   NOT (2 a u_0 - a u_1)/h^2
 *   Ny == 1, Dirichlet on both:      4 a u_0 / h^2             (+ both RHS terms)
 * \endverbatim
 */
void check_boundary_rows() {
  // nx == 1 isolates the y direction: with one column there is no x bond at all,
  // so whatever comes out is the y closure and nothing else.
  {
    const double lx = 0.7, ly = 1.0, k = 1.0;
    auto grid = make_grid(1, 2, lx, ly);
    BoundaryData faces;
    faces.x_faces = FaceKind::Insulated;
    faces.y_faces = FaceKind::Dirichlet;
    faces.bottom = 0.0;
    faces.top = 0.0;
    BoundaryConduction s(grid, faces);
    alouette::Field<double> kfield("k", 1, 2);
    fill(kfield, {k, k});
    s.set_conductivity(kfield);
    alouette::Field<double> u("u", 1, 2);
    fill(u, {3.0, 5.0});
    alouette::Field<double> out("out", 1, 2);
    s.apply_operator(u, out);
    const double hy = grid.hy();
    const double want0 = (3.0 * k * 3.0 - k * 5.0) / (hy * hy);
    const double want1 = (-k * 3.0 + 3.0 * k * 5.0) / (hy * hy);
    const std::vector<double> got = dump(out);
    std::printf("       row 0 = %.12g   want (3 a u0 - a u1)/hy^2 = %.12g\n", got[0],
                want0);
    expect(std::abs(got[0] - want0) <= kAlgebraTol * std::abs(want0),
           "boundary row is (3 a u0 - a u1)/h^2, not (2 a u0 - a u1)/h^2");
    expect(std::abs(got[1] - want1) <= kAlgebraTol * std::abs(want1),
           "top boundary row is the mirror image");
  }
  {
    // Ny == 1: BOTH faces are boundary faces of the SAME cell and there is no
    // interior bond. A periodic implementation gives 0 here -- and would pass any
    // test that never asks what a single-cell axis with two reservoirs does.
    const double lx = 0.7, ly = 0.5, k = 2.0;
    auto grid = make_grid(1, 1, lx, ly);
    BoundaryData faces;
    faces.x_faces = FaceKind::Insulated;
    faces.y_faces = FaceKind::Dirichlet;
    faces.bottom = 2000.0;
    faces.top = 1990.0;
    BoundaryConduction s(grid, faces);
    alouette::Field<double> kfield("k", 1, 1);
    fill(kfield, {k});
    s.set_conductivity(kfield);
    alouette::Field<double> u("u", 1, 1);
    fill(u, {7.0});
    alouette::Field<double> out("out", 1, 1);
    s.apply_operator(u, out);
    const double hy = grid.hy();
    const double want = 4.0 * k * 7.0 / (hy * hy);
    const std::vector<double> got = dump(out);
    std::printf("       Ny=1 row = %.12g   want 4 a u0/hy^2 = %.12g\n", got[0], want);
    expect(std::abs(got[0] - want) <= kAlgebraTol * std::abs(want),
           "single-cell axis with both faces Dirichlet is 4 a u0/h^2");

    // Its right-hand side carries BOTH boundary terms, so the 1x1 system's answer
    // is the two half-cell resistances in series: the k-weighted mean of the faces.
    alouette::Field<double> zero("s", 1, 1);
    fill(zero, {0.0});
    s.set_source(zero);
    s.solve(20, 1e-13, data_atol(1, 1, lx, ly, k, 0.0, 2000.0));
    const std::vector<double> t = dump(s.temperature());
    const double want_t = (2.0 * 2000.0 + 2.0 * 1990.0) / (2.0 * k);
    std::printf("       Ny=1 T = %.12g   want the half-cell series mean = %.12g  (%d "
                "iterations)\n",
                t[0], want_t, s.iterations());
    expect(std::abs(t[0] - want_t) <= kProfileTol * std::abs(want_t),
           "single-cell axis solves to the mean of its two face temperatures");
  }
}

/**
 * \brief Constant k, S = 0, T_hot != T_cold: the imposed linear profile.
 *
 * Also the W/m balance with zero source: the two Dirichlet faces must carry equal
 * and opposite heat, at the analytic `k dT Ly / Lx`... stated exactly below,
 * because the reported quantity is INTEGRATED over the face (per unit depth), so
 * the face measure belongs in it. Omitting that factor of Lx is the error this
 * check would otherwise hide, and it is invisible in a code that only ever printed
 * "heat out = heat in".
 */
void check_linear_profile() {
  const int nx = 7, ny = 13;
  const double lx = 3.0, ly = 11.0;  // deliberately rectangular AND anisotropic
  const double k = 2.7;
  const double t_hot = 2025.0;
  const double t_cold = 1995.0;
  auto grid = make_grid(nx, ny, lx, ly);
  BoundaryData faces;
  faces.x_faces = FaceKind::Insulated;
  faces.y_faces = FaceKind::Dirichlet;
  faces.bottom = t_hot;
  faces.top = t_cold;
  BoundaryConduction s(grid, faces);
  alouette::Field<double> kfield("k", nx, grid.local_ny());
  fill(kfield, std::vector<double>(static_cast<std::size_t>(nx) * grid.local_ny(), k));
  s.set_conductivity(kfield);
  alouette::Field<double> zero("s", nx, grid.local_ny());
  fill(zero, std::vector<double>(static_cast<std::size_t>(nx) * grid.local_ny(), 0.0));
  s.set_source(zero);
  const int its = s.solve(200, 1e-13, data_atol(nx, ny, lx, ly, k, 0.0, t_hot));

  std::vector<double> want;
  for (int j = 0; j < grid.local_ny(); ++j) {
    const double t = (grid.local_y0() + j + 0.5) / static_cast<double>(ny);
    for (int i = 0; i < nx; ++i) want.push_back(t_hot + (t_cold - t_hot) * t);
  }
  const double err = linf(dump(s.temperature()), want, std::abs(t_hot - t_cold));
  std::printf("       profile relative Linf = %.3e (tol %.1e), %d PCG iterations, "
              "||r||_V = %.3e against ||rhs||_V = %.3e\n",
              err, kProfileTol, its, s.residual(), s.rhs_norm());
  expect(err <= kProfileTol, "constant k and S=0 reproduce the linear profile");
  // Constant k makes the preconditioner EXACT (k0 = k, P = A), so one iteration is
  // the expected cost. More than two would mean the preconditioner is not the
  // operator it claims to be.
  expect(its <= 2, "constant k converges in ~1 PCG iteration (the preconditioner is"
                   " the operator itself)");

  // The analytic heat flow. T decreases along +y, so heat ENTERS at the hot (bottom)
  // face and LEAVES at the cold (top) one: with the outward-normal convention the
  // bottom value is negative and the top positive, and the integrated magnitude is
  // the flux k dT/Ly times the face measure Lx (per unit depth).
  const double q_mag = k * (t_hot - t_cold) * lx / ly;
  const double q_top = s.boundary_heat_out(1);
  const double q_bottom = s.boundary_heat_out(0);
  std::printf("       q_out top = %.12g   bottom = %.12g   want +/- k dT Lx/Ly = %.12g\n",
              q_top, q_bottom, q_mag);
  expect(std::abs(q_top - q_mag) <= kAlgebraTol * q_mag,
         "outward heat at the cold face is +k dT Ly... integrated: k dT Lx/Ly");
  expect(std::abs(q_bottom + q_mag) <= kAlgebraTol * q_mag,
         "the hot face carries the same heat INWARD (negative q_out), not zero");
  expect(std::abs(q_top + q_bottom - s.source_integral()) <= kAlgebraTol * q_mag,
         "sum q_out A_face = sum S V_cell with S = 0");
  expect(s.boundary_heat_out(2) == 0.0 && s.boundary_heat_out(3) == 0.0,
         "insulated faces report exactly zero heat, not a small number");
}

/**
 * \brief A voxel-aligned laminate: the discrete network IS a resistor chain.
 *
 * The harmonic-mean face rule is the series of two half-cell resistances, so a
 * laminate whose interfaces lie on cell faces reproduces the 1D series prediction
 * to ROUND-OFF, including the two half-cell boundary resistances. This is M4's
 * laminate result carried onto a bounded domain, and the sharpest available test
 * that the boundary closure and the interior rule are ONE convention rather than
 * two that happen to agree in the interior.
 */
void check_laminates() {
  const int nx = 5;
  const int ny = 16;
  const double lx = 2.0;
  const double ly = 9.0;
  const double k1 = 1.0;
  const double k2 = 17.0;
  auto grid = make_grid(nx, ny, lx, ly);

  // --- layers stacked ALONG the Dirichlet axis (the series case) --------------
  {
    BoundaryData faces;
    faces.x_faces = FaceKind::Insulated;
    faces.y_faces = FaceKind::Dirichlet;
    faces.bottom = 300.0;
    faces.top = 100.0;
    BoundaryConduction s(grid, faces);
    std::vector<double> kv;
    std::vector<double> chain;  // k per GLOBAL row, for the series resistance
    for (int j = 0; j < grid.local_ny(); ++j) {
      const double kj = ((grid.local_y0() + j) < ny / 2) ? k1 : k2;
      chain.push_back(kj);
      for (int i = 0; i < nx; ++i) kv.push_back(kj);
    }
    alouette::Field<double> kfield("k", nx, grid.local_ny());
    fill(kfield, kv);
    s.set_conductivity(kfield);
    alouette::Field<double> zero("s", nx, grid.local_ny());
    fill(zero, std::vector<double>(kv.size(), 0.0));
    s.set_source(zero);
    s.solve(500, 1e-13, data_atol(nx, ny, lx, ly, k2, 0.0, faces.bottom));

    // Two half-cells per interior bond, one at each end:
    //   R = (hy/2)/k_0 + sum_j[(hy/2)/k_j + (hy/2)/k_{j+1}] + (hy/2)/k_last
    double r = (grid.hy() / 2.0) / chain.front() + (grid.hy() / 2.0) / chain.back();
    for (std::size_t j = 0; j + 1 < chain.size(); ++j) {
      r += (grid.hy() / 2.0) / chain[j] + (grid.hy() / 2.0) / chain[j + 1];
    }
    // The report is INTEGRATED over the face, so the flux dT/R carries the measure.
    const double q_want = (faces.bottom - faces.top) * lx / r;
    const double q_top = s.boundary_heat_out(1);
    std::printf("       laminate q = %.12g   series prediction (x Lx) = %.12g  rel=%.2e\n",
                q_top, q_want, std::abs(q_top - q_want) / std::abs(q_want));
    expect(std::abs(q_top - q_want) <= kAlgebraTol * std::abs(q_want),
           "normal laminate flux equals the series resistance including the two "
           "half-cell boundary resistances");
    expect(std::abs(q_top + s.boundary_heat_out(0)) <= kAlgebraTol * std::abs(q_want),
           "the laminate carries one steady flux: the two faces balance");
  }

  // --- layers stacked ACROSS the gradient (the parallel case) -----------------
  {
    BoundaryData faces;
    faces.x_faces = FaceKind::Dirichlet;
    faces.y_faces = FaceKind::Insulated;
    faces.left = 300.0;
    faces.right = 100.0;
    BoundaryConduction s(grid, faces);
    std::vector<double> kv;
    double ksum = 0.0;
    for (int j = 0; j < grid.local_ny(); ++j) {
      const double kj = ((grid.local_y0() + j) < ny / 2) ? k1 : k2;
      ksum += kj;
      for (int i = 0; i < nx; ++i) kv.push_back(kj);
    }
    alouette::Field<double> kfield("k", nx, grid.local_ny());
    fill(kfield, kv);
    s.set_conductivity(kfield);
    alouette::Field<double> zero("s", nx, grid.local_ny());
    fill(zero, std::vector<double>(kv.size(), 0.0));
    s.set_source(zero);
    s.solve(500, 1e-13, data_atol(nx, ny, lx, ly, k2, 0.0, faces.left));

    // Each row is an independent channel of resistance Lx/k_row, in parallel:
    // Q = <k>_arith dT Ly / Lx (per unit depth). The COMPLEMENTARY rule to the
    // harmonic one above, from the same operator.
    const double k_arith = ksum / static_cast<double>(ny);
    const double q_want = k_arith * (faces.left - faces.right) * ly / lx;
    const double q_right = s.boundary_heat_out(3);
    std::printf("       lateral q = %.12g   parallel-channel prediction = %.12g  "
                "rel=%.2e\n",
                q_right, q_want, std::abs(q_right - q_want) / std::abs(q_want));
    expect(std::abs(q_right - q_want) <= kAlgebraTol * std::abs(q_want),
           "lateral laminate flux equals the parallel-channel (arithmetic) mean");
    expect(std::abs(q_right + s.boundary_heat_out(2)) <= kAlgebraTol * std::abs(q_want),
           "the lateral laminate's two faces balance");
    expect(s.boundary_heat_out(0) == 0.0 && s.boundary_heat_out(1) == 0.0,
           "the lateral case's insulated y faces carry no heat");
  }
}

/**
 * \brief Dense oracle on a heterogeneous grid with a nonzero-mean source, in both
 *        boundary orientations, plus the W/m balance.
 *
 * TWO FIXTURES PER ORIENTATION, deliberately.
 *
 * (a) `faces_bottom != faces_top`: a strong imposed gradient. This is what gives
 *     the lift and the `- A_hom(ell)` term teeth (for a non-constant `k` the lift
 *     is NOT a solution, and dropping its residual is the constant-k
 *     approximation wearing an exact solver's clothes). Here the answer is
 *     compared FIELD TO FIELD against the dense direct solve.
 *
 * (b) `faces_bottom == faces_top`: the SAME heterogeneous k and the SAME
 *     nonzero-mean source, but no imposed flux. The balance identity
 *     `sum q_out A_face = sum S V_cell` is then a sum of O(sum S V) terms instead
 *     of a partially cancelling one, so the fixture itself does not spend
 *     precision: the largest face flux is 23.6 against a residual of 47 (ratio
 *     0.50) on the flat case, against 298 and 761 (ratios 6.4 and 16.2) on the
 *     two gradient cases. MEASURED, at the tightened floor below: 2.0e-13 (flat)
 *     and 1.7e-13 / 2.1e-13 (gradient); at the DEFAULT stopping floor the gradient
 *     case sat at 1.2e-10, which is what first showed that the STOPPING FLOOR,
 *     not the identity, was the limit. Both variants are kept because they bind
 *     different things: (a) is where the lift and the `- A_hom(ell)` term have
 *     teeth, (b) is where the balance identity is intrinsically sharp.
 */
void check_dense_oracle() {
  const int nx = 7;
  const int ny = 11;  // 77 unknowns: the O(n^3) oracle is still cheap
  const double lx = 1.3;
  const double ly = 2.1;
  std::mt19937_64 rng(0x5EEDF00DULL);
  std::uniform_real_distribution<double> kdist(0.5, 8.0);
  std::uniform_real_distribution<double> sdist(-20.0, 60.0);

  std::vector<double> kv(static_cast<std::size_t>(nx) * ny);
  std::vector<double> sv(static_cast<std::size_t>(nx) * ny);
  for (double& v : kv) v = kdist(rng);
  for (double& v : sv) v = sdist(rng);  // deliberately NONZERO MEAN
  const double kmax = *std::max_element(kv.begin(), kv.end());
  double smax = 0.0;
  for (const double v : sv) smax = std::max(smax, std::abs(v));

  auto grid = make_grid(nx, ny, lx, ly);
  // (x-Dirichlet?, cold face equal to the hot one?)
  for (int variant = 0; variant < 4; ++variant) {
    const bool x_dirichlet = (variant % 2) == 1;
    const bool flat_faces = (variant / 2) == 1;
    const double t_hot = 421.0;
    const double t_cold = flat_faces ? t_hot : 287.0;

    BoundaryData faces;
    faces.x_faces = x_dirichlet ? FaceKind::Dirichlet : FaceKind::Insulated;
    faces.y_faces = x_dirichlet ? FaceKind::Insulated : FaceKind::Dirichlet;
    if (x_dirichlet) {
      faces.left = t_hot;
      faces.right = t_cold;
    } else {
      faces.bottom = t_hot;
      faces.top = t_cold;
    }
    BoundaryConduction s(grid, faces);
    alouette::Field<double> kfield("k", nx, grid.local_ny());
    alouette::Field<double> sfield("s", nx, grid.local_ny());
    fill(kfield, kv);
    fill(sfield, sv);
    s.set_conductivity(kfield);
    s.set_source(sfield);
    const double atol =
        data_atol(nx, ny, lx, ly, kmax, smax, t_hot, kAtolRelative * 1e-3);
    const int its = s.solve(20000, 1e-14, atol);

    const std::vector<double> want =
        bcoracle::solve(nx, ny, lx / nx, ly / ny, kv, sv, faces);
    const double err = linf(dump(s.temperature()), want, t_hot);
    std::printf("       %s / %s: relative Linf vs the dense direct solve = %.3e "
                "(%d iterations, ||r||_V = %.3e <= atol %.3e)\n",
                x_dirichlet ? "x-Dirichlet" : "y-Dirichlet",
                flat_faces ? "flat faces" : "imposed gradient", err, its, s.residual(),
                atol);
    expect(err <= kProfileTol,
           std::string(x_dirichlet ? "x-Dirichlet" : "y-Dirichlet") + "/" +
               (flat_faces ? "flat" : "gradient") +
               " heterogeneous solve matches the dense direct solve");

    // The W/m balance. Measured at this floor: 2.0e-13 relative on the flat
    // fixtures, 1.7e-13 and 2.1e-13 on the gradient ones. The flat case is asserted
    // at the round-off-scaled bound; the gradient case at `eps * the flux scale +
    // 100 * ||r||_V`, because that is what the identity can actually be held to --
    // it is only exact AT the converged solution, and the solve stops at its
    // floor. A flipped boundary-flux sign violates it by ~2 * the face flux, so the
    // bound has teeth; the linear-profile leg pins that convention exactly anyway.
    const double balance = s.source_integral();
    const double q[4] = {s.boundary_heat_out(0), s.boundary_heat_out(1),
                         s.boundary_heat_out(2), s.boundary_heat_out(3)};
    const double out = q[0] + q[1] + q[2] + q[3];
    double flux_scale = 0.0;
    for (double qi : q) flux_scale = std::max(flux_scale, std::abs(qi));
    std::printf("       sum S V = %.12g   sum q_out A = %.12g   rel = %.2e   (largest "
                "face flux %.4g -> cancellation depth %.2e)\n",
                balance, out, std::abs(out - balance) / std::max(std::abs(balance), 1e-300),
                flux_scale, flux_scale / std::max(std::abs(balance), 1e-300));
    if (flat_faces) {
      expect(std::abs(out - balance) <=
                 kAlgebraTol * std::max(std::abs(balance), 1.0),
             "integrated boundary heat equals integrated source (W/m), nonzero mean "
             "S, no cancellation in the identity");
    } else {
      // Stated as what it is: the cancellation depth sets the floor, eps * the
      // flux scale. eps here is the SOLVE's own relative residual, the only
      // inexactness left once the identity is algebraic.
      const double bound = 1e-16 * flux_scale + 100.0 * s.residual();
      expect(std::abs(out - balance) <= bound,
             "the gradient fixture's balance is inside eps * the flux scale plus the "
             "reported residual");
    }
  }
}

/**
 * \brief A manufactured field with mixed cosine/sine structure, and its refinement
 *        order.
 *
 * \verbatim
 *   T = ell + A sin(pi (y-y0)/Ly) cos(2 pi (x-x0)/Lx)
 *   S = -k lap T = k A [ (pi/Ly)^2 + (2 pi/Lx)^2 ] sin cos
 * \endverbatim
 * The perturbation vanishes on the Dirichlet faces and has zero normal derivative
 * on the insulated ones, so the boundary conditions are satisfied exactly and the
 * only error is the interior discretisation. The right-hand side is written from
 * the CONTINUUM here, never from the production operator, which is what makes the
 * refinement study a test OF the operator rather than a photograph of it.
 */
void check_refinement() {
  const double lx = 1.7;
  const double ly = 2.3;
  const double k = 3.1;
  const double t_hot = 500.0;
  const double t_cold = 300.0;
  const double a = 12.0;
  const double ky = kPi / ly;
  const double kx = 2.0 * kPi / lx;

  std::vector<double> errors;
  for (const int base : {8, 16, 32}) {
    const int nx = base;
    const int ny = 2 * base;
    auto grid = make_grid(nx, ny, lx, ly);
    BoundaryData faces;
    faces.x_faces = FaceKind::Insulated;
    faces.y_faces = FaceKind::Dirichlet;
    faces.bottom = t_hot;
    faces.top = t_cold;
    BoundaryConduction s(grid, faces);

    const double s_amp = k * a * (ky * ky + kx * kx);
    std::vector<double> kv(static_cast<std::size_t>(nx) * grid.local_ny(), k);
    std::vector<double> sv(static_cast<std::size_t>(nx) * grid.local_ny(), 0.0);
    std::vector<double> want(static_cast<std::size_t>(nx) * grid.local_ny(), 0.0);
    for (int j = 0; j < grid.local_ny(); ++j) {
      const double y = grid.y_center(grid.local_y0() + j) - grid.y_origin();
      const double sy = std::sin(ky * y);
      for (int i = 0; i < nx; ++i) {
        const double x = grid.x_center(i) - grid.x_origin();
        const std::size_t c = static_cast<std::size_t>(i) +
                              static_cast<std::size_t>(nx) * j;
        sv[c] = s_amp * sy * std::cos(kx * x);
        const double t = (grid.local_y0() + j + 0.5) / static_cast<double>(ny);
        want[c] = t_hot + (t_cold - t_hot) * t + a * sy * std::cos(kx * x);
      }
    }
    alouette::Field<double> kfield("k", nx, grid.local_ny());
    alouette::Field<double> sfield("s", nx, grid.local_ny());
    fill(kfield, kv);
    fill(sfield, sv);
    s.set_conductivity(kfield);
    s.set_source(sfield);
    s.solve(5000, 1e-12, data_atol(nx, ny, lx, ly, k, s_amp, t_hot));
    errors.push_back(linf(dump(s.temperature()), want, std::abs(a)));
  }
  const double f1 = errors[0] / errors[1];
  const double f2 = errors[1] / errors[2];
  const double order = std::log2(f2);
  std::printf("       errors %.6g %.6g %.6g   factors %.3f %.3f   OBSERVED ORDER %.3f\n",
              errors[0], errors[1], errors[2], f1, f2, order);
  gold::record("bc.refinement.order_h_to_2h", order);
  expect(errors[0] > errors[1] && errors[1] > errors[2],
         "the error falls as the grid refines");
  expect(f1 >= kRefinementMinFactor && f2 >= kRefinementMinFactor,
         "refinement factor per halving exceeds the pre-registered floor");
}

/**
 * \brief Symmetry and positivity of the homogeneous operator, on random vectors.
 *
 * CG's validity rests on both, and the handoff asks for the check rather than the
 * assumption. An asymmetric boundary row (a `2` where the derivation says `3`, or a
 * missing half-cell) breaks exactly this and nothing else visible.
 */
void check_spd() {
  const int nx = 6;
  const int ny = 5;
  auto grid = make_grid(nx, ny, 1.1, 0.9);
  BoundaryData faces;
  faces.x_faces = FaceKind::Insulated;
  faces.y_faces = FaceKind::Dirichlet;
  faces.bottom = 10.0;
  faces.top = -4.0;
  BoundaryConduction s(grid, faces);
  std::mt19937_64 rng(0xA11CEULL);
  std::uniform_real_distribution<double> kdist(0.3, 9.0);
  std::uniform_real_distribution<double> nd(-1.0, 1.0);

  std::vector<double> kv(static_cast<std::size_t>(nx) * ny);
  for (double& v : kv) v = kdist(rng);
  alouette::Field<double> kfield("k", nx, grid.local_ny());
  fill(kfield, kv);
  s.set_conductivity(kfield);

  const std::size_t n = static_cast<std::size_t>(nx) * ny;
  const double cell = grid.cell_measure();
  auto dot = [cell](const std::vector<double>& a, const std::vector<double>& b) {
    double sum = 0.0;
    for (std::size_t c = 0; c < a.size(); ++c) sum += a[c] * b[c];
    return sum * cell;
  };

  alouette::Field<double> u("u", nx, grid.local_ny());
  alouette::Field<double> v("v", nx, grid.local_ny());
  alouette::Field<double> au("au", nx, grid.local_ny());
  alouette::Field<double> av("av", nx, grid.local_ny());
  double worst_sym = 0.0;
  double min_quad = std::numeric_limits<double>::max();
  for (int trial = 0; trial < 5; ++trial) {
    std::vector<double> uv(n), vv(n);
    for (double& x : uv) x = nd(rng);
    for (double& x : vv) x = nd(rng);
    fill(u, uv);
    fill(v, vv);
    // apply_operator(a, out) computes A a INTO out, so the products go to the
    // opposite-named buffers. Comparing <u,Au> with <v,Av> would be comparing two
    // quadratic forms: equal for an SPD operator too, and so a test that an
    // asymmetric transcription still passes.
    s.apply_operator(v, av);  // av := A v
    s.apply_operator(u, au);  // au := A u
    const std::vector<double> avd = dump(av);
    const std::vector<double> aud = dump(au);
    const double uav = dot(uv, avd);
    const double vau = dot(vv, aud);
    worst_sym = std::max(worst_sym,
                         std::abs(uav - vau) / std::max(std::abs(uav), std::abs(vau)));
    min_quad = std::min(min_quad, dot(uv, aud) / std::max(dot(uv, uv), 1e-300));
  }
  std::printf("       worst asymmetry = %.3e   min <u,Au>/<u,u> = %.6g\n", worst_sym,
              min_quad);
  expect(worst_sym <= kAlgebraTol, "A is symmetric (u.Av = v.Au) for mixed BCs");
  expect(min_quad > 0.0, "v.Av > 0 for every random v (CG is admissible)");
}

/**
 * \brief The refusal surface, and the staging guarantee.
 *
 * The staging half is the one that protects a COUPLED run: a refused solve must not
 * leave a plausible half-iterated temperature behind, because the next phase step
 * would then evolve a state that was never solved for.
 */
void check_refusals_and_staging() {
  const int nx = 6, ny = 6;
  const double lx = 1.0, ly = 1.0;
  auto grid = make_grid(nx, ny, lx, ly);
  BoundaryData faces;
  faces.x_faces = FaceKind::Insulated;
  faces.y_faces = FaceKind::Dirichlet;
  faces.bottom = 2025.0;
  faces.top = 1995.0;

  auto refuses = [](const char* what, const std::function<void()>& body) {
    bool threw = false;
    std::string message;
    try {
      body();
    } catch (const std::exception& e) {
      threw = true;
      message = e.what();
    }
    std::printf("       %s\n           -> %s\n", what,
                threw ? message.c_str() : "ACCEPTED (expected a refusal)");
    expect(threw, std::string(what));
  };

  // --- construction -----------------------------------------------------------
  refuses("all-insulated box (singular, no gauge)", [] {
    auto g = make_grid(4, 4, 1.0, 1.0);
    BoundaryData f;
    (void)BoundaryConduction(g, f);
  });
  refuses("Dirichlet on both axes (the lift is one-dimensional)", [] {
    auto g = make_grid(4, 4, 1.0, 1.0);
    BoundaryData f;
    f.x_faces = FaceKind::Dirichlet;
    f.y_faces = FaceKind::Dirichlet;
    (void)BoundaryConduction(g, f);
  });
  refuses("a temperature prescribed on an insulated face", [] {
    auto g = make_grid(4, 4, 1.0, 1.0);
    BoundaryData f;
    f.x_faces = FaceKind::Dirichlet;
    f.right = 300.0;
    f.bottom = 700.0;  // y is insulated: this value has nowhere to go
    (void)BoundaryConduction(g, f);
  });
  refuses("a non-finite face temperature", [] {
    auto g = make_grid(4, 4, 1.0, 1.0);
    BoundaryData f;
    f.y_faces = FaceKind::Dirichlet;
    f.top = std::numeric_limits<double>::quiet_NaN();
    (void)BoundaryConduction(g, f);
  });
  {
    // The positive control for the parallel refusal, which this serial check CANNOT
    // drive (it has one rank, so `grid.size() > 1` is unreachable -- the np > 1
    // refusal is step 4's gate, and claiming it here would be a test that passes by
    // testing nothing). What IS checkable is that a one-rank box is accepted.
    auto g = make_grid(4, 4, 1.0, 1.0);
    BoundaryData f;
    f.y_faces = FaceKind::Dirichlet;
    f.bottom = 1.0;
    f.top = 0.0;
    bool accepted = true;
    std::string why;
    try {
      (void)BoundaryConduction(g, f);
    } catch (const std::exception& e) {
      accepted = false;
      why = e.what();
    }
    std::printf("       one-rank box %s\n",
                accepted ? "accepted (the positive control)" : why.c_str());
    expect(accepted, "a one-rank box is accepted");
  }

  // --- inputs -----------------------------------------------------------------
  BoundaryConduction s(grid, faces);
  const std::size_t n = static_cast<std::size_t>(nx) * grid.local_ny();
  auto set_k = [&](const std::vector<double>& values) {
    alouette::Field<double> kf("k", nx, grid.local_ny());
    fill(kf, values);
    s.set_conductivity(kf);
  };
  refuses("zero conductivity", [&] { set_k(std::vector<double>(n, 0.0)); });
  refuses("negative conductivity", [&] { set_k(std::vector<double>(n, -1.0)); });
  refuses("NaN conductivity", [&] {
    set_k(std::vector<double>(n, std::numeric_limits<double>::quiet_NaN()));
  });
  refuses("Inf conductivity", [&] {
    set_k(std::vector<double>(n, std::numeric_limits<double>::infinity()));
  });
  refuses("wrong-shaped conductivity", [&] {
    alouette::Field<double> kf("k", 5, grid.local_ny());
    fill(kf, std::vector<double>(kf.size(), 1.0));
    s.set_conductivity(kf);
  });
  set_k(std::vector<double>(n, 2.0));
  refuses("wrong-shaped source", [&] {
    alouette::Field<double> sf("s", nx, grid.local_ny() + 1);
    fill(sf, std::vector<double>(sf.size(), 1.0));
    s.set_source(sf);
  });
  refuses("NaN source", [&] {
    alouette::Field<double> sf("s", nx, grid.local_ny());
    fill(sf, std::vector<double>(sf.size(), std::numeric_limits<double>::quiet_NaN()));
    s.set_source(sf);
  });
  {
    BoundaryConduction fresh(grid, faces);
    alouette::Field<double> kf("k", nx, grid.local_ny());
    fill(kf, std::vector<double>(n, 2.0));
    fresh.set_conductivity(kf);
    // `solve` before `set_source` (and the mirror case) is a configuration error,
    // not something to guess a zero source for.
    refuses("solve before the source has been set", [&] { fresh.solve(10, 1e-12, 1e-9); });
  }
  {
    alouette::Field<double> sf("s", nx, grid.local_ny());
    fill(sf, std::vector<double>(n, 0.0));
    BoundaryConduction fresh(grid, faces);
    fresh.set_source(sf);
    refuses("solve before the conductivity has been set",
            [&] { fresh.solve(10, 1e-12, 1e-9); });
  }

  alouette::Field<double> sf("s", nx, grid.local_ny());
  fill(sf, std::vector<double>(n, 0.0));
  s.set_source(sf);
  refuses("solve with no absolute floor (atol = 0)", [&] { s.solve(10, 0.0, 0.0); });
  refuses("solve with max_iter = 0", [&] { s.solve(0, 1e-12, 1e-9); });
  refuses("solve with a negative rtol", [&] { s.solve(10, -1e-12, 1e-9); });
  refuses("solve with a NaN atol", [&] {
    s.solve(10, 1e-12, std::numeric_limits<double>::quiet_NaN());
  });
  refuses("a heat-flow query for an unknown face", [&] { (void)s.boundary_heat_out(7); });
  refuses("apply_operator in place", [&] {
    alouette::Field<double> u("u", nx, grid.local_ny());
    fill(u, std::vector<double>(n, 1.0));
    s.apply_operator(u, u);
  });
  refuses("a heat-flow query before any accepted solve", [] {
    // Deliberately NOT solved: the guard is `has_solution_`, which is separate from
    // `iterations_ == 0` because a zero-iteration solve (the lift already IS the
    // answer, which happens for constant k with a linear load) is a real accepted
    // state and must not be mistaken for "nothing computed yet".
    auto g = make_grid(4, 4, 1.0, 1.0);
    BoundaryData f;
    f.y_faces = FaceKind::Dirichlet;
    f.bottom = 2.0;
    f.top = 1.0;
    BoundaryConduction fresh(g, f);
    alouette::Field<double> kf("k", 4, 4);
    fill(kf, std::vector<double>(16, 1.0));
    fresh.set_conductivity(kf);
    alouette::Field<double> sf2("s", 4, 4);
    fill(sf2, std::vector<double>(16, 0.0));
    fresh.set_source(sf2);
    (void)fresh.boundary_heat_out(1);
  });

  // --- staging --------------------------------------------------------------
  // Heterogeneous k (so the zero-start iterate is genuinely wrong), a real solve,
  // then an artificially capped one: the second must throw AND leave the published
  // temperature byte-identical.
  std::vector<double> het(n);
  {
    std::mt19937_64 rng(0x5EEDULL);
    std::uniform_real_distribution<double> d(0.5, 9.0);
    for (double& x : het) x = d(rng);
  }
  set_k(het);
  alouette::Field<double> sf2("s", nx, grid.local_ny());
  fill(sf2, std::vector<double>(n, 150.0));
  s.set_source(sf2);
  const double kmax_het = *std::max_element(het.begin(), het.end());
  s.solve(5000, 1e-12, data_atol(nx, ny, lx, ly, kmax_het, 150.0, 2025.0));
  const std::vector<double> accepted = dump(s.temperature());
  expect(accepted.size() == n, "a converged solve publishes a temperature");
  const int kept_iterations = s.iterations();
  const double kept_residual = s.residual();
  bool exhausted = false;
  try {
    // atol = the smallest positive double: an unreachable target, which is the
    // point -- it exercises the exhaustion path and nothing else.
    s.solve(1, 0.0, std::numeric_limits<double>::min());
  } catch (const std::runtime_error& e) {
    exhausted = true;
    std::printf("       exhaustion refused: %.120s...\n", e.what());
  }
  expect(exhausted, "iteration exhaustion is refused, not returned as a result");
  expect(dump(s.temperature()) == accepted,
         "a refused solve leaves the accepted temperature byte-identical");
  expect(s.iterations() == kept_iterations && s.residual() == kept_residual,
         "a refused solve does not move the iteration counter or the reported "
         "residual either");
}

}  // namespace

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  std::printf("-- the two boundary rows section 4.1 names\n");
  check_boundary_rows();
  std::printf("-- constant k, no source: the linear profile and its flux\n");
  check_linear_profile();
  std::printf("-- laminates: the discrete network as a resistor chain\n");
  check_laminates();
  std::printf("-- dense oracle and the W/m balance\n");
  check_dense_oracle();
  std::printf("-- manufactured mixed-basis field: refinement order\n");
  check_refinement();
  std::printf("-- SPD of the homogeneous operator\n");
  check_spd();
  std::printf("-- refusals and staging\n");
  check_refusals_and_staging();
  return failures == 0 ? 0 : 1;
}

/**
 * \brief Entry point.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on success.
 */
int main(int argc, char** argv) {
  // Unbuffered: this gate deliberately lets an unexpected throw escape (an
  // unexpected refusal IS a failure), and stdout is block-buffered under a pipe,
  // so a buffered run loses every "ok" line that came before the abort and the
  // failure looks like a silent one.
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  alouette::Runtime::init(argc, argv);
  const int rc = run();
  alouette::Runtime::finalize();
  std::printf("%s: boundary conduction (%d failures)\n", rc == 0 ? "PASS" : "FAIL",
              failures);
  std::fflush(stdout);
  return rc;
}
