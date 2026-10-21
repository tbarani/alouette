// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_fission_gas_interface.cxx
 * \brief The stage-4 interface gates: the exact planar energy, the general
 *        interaction, the third phase and the width convergence.
 * \author Tommaso Barani
 *
 * THE PHYSICS. The 2019 original's Eq. (15) gives the interface energy of a
 * two-phase boundary as
 *
 *   sigma(gamma) = g(gamma) sqrt(kappa m),
 *
 * with g(1.5) = sqrt(2)/3 exactly, and Eqs. (16)-(17) tie kappa and m to the
 * grain-boundary energy and the interface width: kappa = (3/4) sigma_GB l,
 * m = 6 sigma_GB / l. This gate measures the MODEL's own functional against
 * that relation. The barrier is the sources' Eq. (1): ONE scalar m
 * multiplying the whole bracket, pair terms and the 1/4 included. The
 * branch's earlier per-phase reading is corrected in
 * docs/DESIGN_STAGE4_INTERFACE.md.
 *
 * THE EXACT ANCHOR. For gamma = 3/2 the two-order-parameter Euler-Lagrange
 * system has the exact solution
 *
 *   eta_1 + eta_2 = 1,
 *   eta_1(x) = 1/(1+exp(sqrt(2m/kappa)(x-x0))),
 *
 * whose energy is (sqrt(2)/3) sqrt(kappa m) = sigma_GB, identically, by
 * Eqs. (16)-(17). That is the primary gate: it is analytic, it is the
 * source's own normalisation, and it depends on the pair term being inside
 * m (outside m the pure phases are saddles and no such solution exists).
 *
 * THE GENERAL GAMMA. For gamma != 3/2 the minimal path leaves the straight
 * line and the energy is the geodesic integral. The reference values below
 * are computed independently of the model by
 * tools/fission_gas_interface_reference.py (scipy solve_bvp, cross-checked
 * by a direct relaxation of the functional) and embedded here with their
 * method:
 *
 *   g(0.922) = 0.366769983   (bubble-grain, Kim's Eq. (12b))
 *   g(1.500) = 0.471404521   (= sqrt(2)/3, the exact anchor)
 *   g(11.200) = 0.692272053  (the 2019 Table's 70-degree case)
 *
 * Through Young's relation sigma_mm = 2 sigma_mb cos(theta/2) those give
 * semi-dihedral angles 50.0108, 60.0000 and 70.0941 degrees against the
 * 2019 Table 1's 50, 60 and 70.
 *
 * THE PERIODIC CONSTRUCTION. A single kink is not periodic (its two ends
 * differ by one), so the spectral derivative would see a wrap-around jump.
 * Every gate here uses TWO interfaces, one up and one down, 20 l = 80 decay
 * lengths apart, so the tails do not interact and the measured functional
 * is twice one interface energy.
 *
 * THE MU = 0 BOOKKEEPING. The interface energy of Eq. (15) is the
 * grand-potential excess at coexistence, where the chemical energy does not
 * contribute. In this model that is mu = 0, reached by setting
 * c_s = c_eq(h) = (1-h) c_ms + h c_bs; then both phase grand potentials and
 * mu c/va vanish, the kernel's helmholtz reduces to the barrier, and
 * lyapunov() measures the barrier plus the gradient term. The relaxed gates
 * re-project c to that manifold after every step and set D = 0, so the
 * species fields cannot drift; the gate is about the interface energy, not
 * about the transport (which stage 3 gates).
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

/// The domain length, in interface widths. 40 l = 160 decay lengths.
constexpr double kDomainWidths = 40.0;

/// The g(gamma) reference values, from
/// tools/fission_gas_interface_reference.py (scipy solve_bvp, 1201 nodes,
/// tol 1e-10, cross-checked by a grid relaxation). Embedded here because the
/// gate must not compute its reference with the code it tests.
constexpr double kGReference922 = 0.366769983;
constexpr double kGReference1500 = 0.471404521;  // sqrt(2)/3
constexpr double kGReference1120 = 0.692272053;

void close(double actual, double expected, double tolerance, const char* name) {
  ++checks;
  const double scale = std::max({std::abs(expected), std::abs(actual), 1e-280});
  if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance * scale)
    throw std::runtime_error(std::string(name) + ": mismatch (computed " +
                             std::to_string(actual) + ", reference " +
                             std::to_string(expected) + ")");
}

void require(bool value, const char* name) {
  ++checks;
  if (!value) throw std::runtime_error(name);
}

/// The decreasing logistic kink: 1 at -infinity, 0 at +infinity, 1/2 at
/// the interface. Its second derivative is L''/xi^2.
double kink(double x, double x0, double xi) {
  return 1.0 / (1.0 + std::exp((x - x0) / xi));
}

/// The second derivative of the decreasing logistic kink, divided by xi^2.
double kink_second(double x, double x0, double xi) {
  const double s = (x - x0) / xi;
  const double e = std::exp(s);
  if (!std::isfinite(e)) return 0.0;  // the far tail is zero to roundoff
  return e * (e - 1.0) / ((1.0 + e) * (1.0 + e) * (1.0 + e)) / (xi * xi);
}

/// The interface energy measured from the model's own functional, divided
/// by the number of interfaces (two per periodic cell).
double measured_energy(alouette::StabilizedSemiImplicit& solver) {
  return 0.5 * solver.lyapunov();  // Ly = Lz = 1, so the area is 1
}

/**
 * \brief The value of the switching weight at one cell.
 */
double switching_weight(const double* eta, std::size_t count) {
  double q = 0.0;
  for (std::size_t p = 0; p < count; ++p) q += eta[p] * eta[p];
  return eta[0] * eta[0] / q;
}

/**
 * \brief Project the species fields onto the mu = 0 manifold.
 *
 * At mu = 0 the site fraction is the mixture's equilibrium value,
 * c_s = (1-h) c_ms + h c_bs. The projection keeps the relaxed state on the
 * manifold where the chemical part of the energy vanishes identically.
 */
void project_species(alouette::StabilizedSemiImplicit& solver,
                     const alouette::FissionGasParams& params,
                     int n_eta) {
  const auto& gas = params.gas;
  const auto& vacancy = params.vacancy;
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  for (int i = 0; i < nx; ++i) {
    for (int j = 0; j < ny; ++j) {
      double eta[alouette::FissionGas::max_phases];
      for (int p = 0; p < n_eta; ++p) eta[p] = solver.field(p).host(i, j);
      const double h = switching_weight(eta, static_cast<std::size_t>(n_eta));
      solver.field(n_eta).host(i, j) =
          (1.0 - h) * gas.equilibrium_matrix + h * gas.equilibrium_bubble;
      solver.field(n_eta + 1).host(i, j) =
          (1.0 - h) * vacancy.equilibrium_matrix +
          h * vacancy.equilibrium_bubble;
    }
  }
}

/// The nodal second derivative of the kink sum, at the global x.
double exact_curvature(const alouette::SpectralGrid& grid, int i,
                       double x1, double x2, double xi) {
  const double x = grid.dx * (grid.ox0 + i);
  return kink_second(x, x1, xi) - kink_second(x, x2, xi);
}

/// The exact two-interface profile at the global x, returning eta_1.
double exact_eta1(const alouette::SpectralGrid& grid, int i, double x1,
                  double x2, double xi) {
  const double x = grid.dx * (grid.ox0 + i);
  return kink(x, x1, xi) + (1.0 - kink(x, x2, xi));
}

/// Kim's parameters with the transport switched off: the gates are static.
alouette::FissionGasParams static_si_parameters() {
  alouette::FissionGasParams params = alouette::FissionGas::kim_parameters(2);
  params.diffusivity_gas = 0.0;
  params.diffusivity_vacancy = 0.0;
  params.reference_diffusivity_gas = 0.0;
  params.reference_diffusivity_vacancy = 0.0;
  params.production_gas = 0.0;
  params.production_vacancy = 0.0;
  // The mobility is a TIME scale, not a thermodynamic one: the interface
  // energy does not depend on it. The relaxation gates set it to 1 so the
  // SI relaxation is affordable; the equilibrium is unchanged.
  params.mobility = 1.0;
  params.stabilization = 2.0;
  return params;
}

/// The result of a relaxation: the interface energy and the largest
/// per-step field change on the LAST step (the stationarity measure; the
/// model's explicit term is the pointwise force alone, so the full
/// equilibrium residual is not visible without the spectral Laplacian).
struct Relaxed {
  double energy{0.0};
  double step_change{0.0};
  int steps{0};
  bool monotone{true};
};

/// The interface energy of a planar boundary between the bubble and one
/// grain at the given bubble-grain interaction, measured after relaxing the
/// model's own eta dynamics from the gamma = 3/2 profile.
Relaxed relaxed_bubble_grain(const alouette::SpectralGrid& grid,
                             double gamma_bubble, int max_steps, double dt,
                             double stop_change, int active_grain = 1) {
  alouette::FissionGasParams params = static_si_parameters();
  for (std::size_t i = 0; i < params.phases; ++i)
    for (std::size_t j = i + 1; j < params.phases; ++j)
      params.interaction[i * params.phases + j] =
          params.interaction[j * params.phases + i] =
              (i == 0 || j == 0) ? gamma_bubble : 1.5;
  alouette::FissionGas model(params);
  alouette::StabilizedSemiImplicit solver(grid, model, dt);
  const double xi = std::sqrt(params.kappa / (2.0 * params.barrier_coeff));
  const double x1 = 0.25 * grid.Lx;
  const double x2 = 0.75 * grid.Lx;
  for (int i = 0; i < grid.Nx; ++i) {
    // Start from the gamma = 3/2 profile: eta_b is the bubble, eta_1 the
    // grain. It is only the START; the relaxation finds the gamma's own
    // minimal path.
    const double eta_b = exact_eta1(grid, i, x1, x2, xi);
    solver.field(0).host(i, 0) = eta_b;
    solver.field(1).host(i, 0) = active_grain == 1 ? 1.0 - eta_b : 0.0;
    solver.field(2).host(i, 0) = active_grain == 2 ? 1.0 - eta_b : 0.0;
  }
  project_species(solver, params, 3);
  std::vector<double> before(static_cast<std::size_t>(grid.Nx));
  Relaxed result;
  // The Helmholtz must decrease at EVERY relaxation step (a relaxation that
  // climbs the functional is a sign or scaling error in the force that the
  // stationarity stop would otherwise converge to a wrong fixed point). The
  // slack is roundoff: the energies here are O(1) J and the reduction is an
  // MPI_Allreduce.
  double previous = solver.lyapunov();
  for (int s = 0; s < max_steps; ++s) {
    for (int i = 0; i < grid.Nx; ++i) before[static_cast<std::size_t>(i)] =
        solver.field(0).host(i, 0);
    solver.step();
    project_species(solver, params, 3);
    const double now = solver.lyapunov();
    if (now > previous + 1e-12 * std::abs(previous)) {
      result.monotone = false;
    }
    previous = now;
    result.step_change = 0.0;
    for (int i = 0; i < grid.Nx; ++i)
      result.step_change = std::max(
          result.step_change,
          std::abs(solver.field(0).host(i, 0) -
                   before[static_cast<std::size_t>(i)]));
    ++result.steps;
    if (result.step_change < stop_change) break;
  }
  result.energy = measured_energy(solver);
  return result;
}

}  // namespace

/**
 * \brief The stage-4 interface gates.
 * \return 0 when every check passed, 1 on the first failure.
 */
int run() {
  std::cout << std::setprecision(15);
  try {
    // ---- G1: the exact grain-grain interface ----------------------------
    // gamma = 3/2, the two-kink periodic state, kim_parameters. The model's
    // force must equal kappa eta'' at every cell (the Euler-Lagrange
    // identity the exact solution satisfies), the functional must be
    // sigma_GB per interface, and one step must leave the state alone.
    {
      constexpr int n = 2048;
      alouette::FissionGasParams params = static_si_parameters();
      const double l = 4.0 * std::sqrt(params.kappa / (2.0 * params.barrier_coeff));
      const alouette::SpectralGrid grid(n, 1, kDomainWidths * l, 1.0);
      alouette::FissionGas model(params);
      alouette::StabilizedSemiImplicit solver(grid, model, 1.0);
      const double xi = std::sqrt(params.kappa / (2.0 * params.barrier_coeff));
      const double x1 = 0.25 * grid.Lx;
      const double x2 = 0.75 * grid.Lx;
      for (int i = 0; i < n; ++i) {
        const double eta1 = exact_eta1(grid, i, x1, x2, xi);
        solver.field(0).host(i, 0) = 0.0;  // the bubble field is empty
        solver.field(1).host(i, 0) = eta1;
        solver.field(2).host(i, 0) = 1.0 - eta1;
        solver.field(3).host(i, 0) = 0.0;  // the matrix coexistence
        solver.field(4).host(i, 0) = 0.0;
      }
      // (a) the force against kappa eta''.
      std::vector<alouette::Field<double>> probes;
      for (int a = 0; a < 5; ++a)
        probes.emplace_back("probe" + std::to_string(a), n, 1);
      alouette::ConstFields u;
      for (int a = 0; a < 5; ++a) u.emplace_back(std::cref(solver.field(a)));
      alouette::Fields n_out;
      for (int a = 0; a < 5; ++a)
        n_out.emplace_back(std::ref(probes[static_cast<std::size_t>(a)]));
      alouette::FieldDerivatives derivatives;
      derivatives.n_fields = 5;
      derivatives.dim = 2;
      model.explicit_rhs(u, derivatives, n_out);
      double worst_force = 0.0;
      double force_scale = 0.0;
      for (int i = 0; i < n; ++i) {
        // N = -L force, with L = 1 for the order parameters.
        const double force = -probes[1].host(i, 0) / params.mobility;
        const double expected =
            params.kappa * exact_curvature(grid, i, x1, x2, xi);
        worst_force = std::max(worst_force, std::abs(force - expected));
        force_scale = std::max(force_scale, std::abs(expected));
      }
      require(worst_force <= 1e-10 * force_scale,
              "G1 the model force against kappa eta''");
      // (b) the energy, exact by Eqs. (15)-(17).
      const double energy = measured_energy(solver);
      const double expected_energy = std::sqrt(2.0) / 3.0 *
                                     std::sqrt(params.kappa * params.barrier_coeff);
      close(energy, expected_energy, 1e-9, "G1 sigma_mm");
      close(expected_energy, 1.5, 1e-12,
            "G1 the exact anchor is sigma_GB");
      std::cout << "GOLD fission_gas.sigma_mm computed=" << energy
                << " reference=" << expected_energy << '\n';
      // (c) one step leaves the state unchanged.
      solver.step();
      double worst_step = 0.0;
      for (int i = 0; i < n; ++i) {
        const double eta1 = exact_eta1(grid, i, x1, x2, xi);
        worst_step = std::max(worst_step, std::abs(solver.field(1).host(i, 0) - eta1));
        worst_step = std::max(worst_step, std::abs(solver.field(2).host(i, 0) - (1.0 - eta1)));
      }
      require(worst_step <= 1e-10, "G1 one step leaves the exact state alone");
      std::cout << "GOLD fission_gas.interface_step computed=" << worst_step
                << " reference=0" << '\n';
    }

    // The bubble-grain energy measured in G2, reused by G3 so the same
    // relaxation is not run twice.
    double bubble_grain_energy = 0.0;

    // ---- G2: the bubble-grain interface at gamma = 0.922 -----------------
    // The reference is the independent geodesic integral, g(0.922) =
    // 0.366769983, and the same Young relation that gives the 2019 Table's
    // 50 degrees. The model relaxes its own profile at mu = 0.
    {
      constexpr int n = 2048;
      alouette::FissionGasParams params = static_si_parameters();
      const double l = 4.0 * std::sqrt(params.kappa / (2.0 * params.barrier_coeff));
      const alouette::SpectralGrid grid(n, 1, kDomainWidths * l, 1.0);
      const Relaxed relaxed = relaxed_bubble_grain(grid, 0.922, 6000, 1e-8, 1e-14);
      const double energy = relaxed.energy;
      bubble_grain_energy = energy;
      const double expected =
          kGReference922 * std::sqrt(params.kappa * params.barrier_coeff);
      close(energy, expected, 1e-6, "G2 sigma_mb");
      std::cout << "GOLD fission_gas.sigma_mb computed=" << energy
                << " reference=" << expected << '\n';
      const double ratio = energy / (std::sqrt(2.0) / 3.0 *
                                     std::sqrt(params.kappa * params.barrier_coeff));
      const double angle = std::acos(1.0 / (2.0 * ratio)) * 180.0 / 3.14159265358979323846;
      close(angle, 50.0108, 1e-3, "G2 the semi-dihedral angle");
      std::cout << "GOLD fission_gas.angle_mb computed=" << angle
                << " reference=50.0108" << '\n';
      require(relaxed.step_change <= 1e-12,
              "G2 the relaxation must be stationary");
      require(relaxed.monotone,
              "G2 the Helmholtz must decrease at every relaxation step");
      std::cout << "GOLD fission_gas.relax_step computed="
                << relaxed.step_change << " reference=0 steps="
                << relaxed.steps << '\n';
    }

    // ---- G3: the third phase --------------------------------------------
    // The bubble interacts with grain 1 and grain 2 through the SAME
    // gamma_0i: the two energies must agree with each other as well as with
    // the reference, so an asymmetric table typo cannot average out. The
    // grain-grain energy keeps sigma_GB with the third field present (at
    // zero in G1's three-phase model).
    {
      constexpr int n = 2048;
      alouette::FissionGasParams params = static_si_parameters();
      const double l = 4.0 * std::sqrt(params.kappa / (2.0 * params.barrier_coeff));
      const alouette::SpectralGrid grid(n, 1, kDomainWidths * l, 1.0);
      const double first = bubble_grain_energy;
      // The bubble against the OTHER grain: eta_b and eta_2 active,
      // eta_1 = 0. The same relaxation budget and the same early stop.
      const Relaxed other =
          relaxed_bubble_grain(grid, 0.922, 6000, 1e-8, 1e-14, 2);
      const double second = other.energy;
      // The two relaxations are bit-identical by construction (the same
      // problem with the two grain fields swapped, both deterministic), so
      // the agreement is a 1e-12 pin, not a tolerance. Each is ALSO checked
      // directly against the geodesic reference: comparing the second only
      // to the first would let a wrong table average out.
      close(second, first, 1e-12,
            "G3 both bubble-grain energies agree (bit-identical)");
      const double reference = kGReference922 *
          std::sqrt(params.kappa * params.barrier_coeff);
      close(second, reference, 1e-6,
            "G3 the second grain against the reference");
      require(other.monotone, "G3 the second relaxation is monotone");
      std::cout << "GOLD fission_gas.third_phase computed=" << second
                << " reference=" << reference << " steps=" << other.steps
                << '\n';
    }

    // ---- G4: the width convergence --------------------------------------
    // The exact interface at four resolutions over the same domain. The
    // error must not increase, or be below the roundoff floor, and the
    // finest must be below 1e-6.
    {
      const double l = 4.0 * std::sqrt(alouette::FissionGasParams{}.kappa /
                                       (2.0 * alouette::FissionGasParams{}.barrier_coeff));
      alouette::FissionGasParams params = static_si_parameters();
      const double expected = std::sqrt(2.0) / 3.0 *
                              std::sqrt(params.kappa * params.barrier_coeff);
      double previous = 1e300;
      double finest = 1e300;
      for (int n : {128, 256, 512, 1024}) {
        const alouette::SpectralGrid grid(n, 1, kDomainWidths * l, 1.0);
        alouette::FissionGas model(params);
        alouette::StabilizedSemiImplicit solver(grid, model, 1.0);
        const double xi = std::sqrt(params.kappa / (2.0 * params.barrier_coeff));
        const double x1 = 0.25 * grid.Lx;
        const double x2 = 0.75 * grid.Lx;
        for (int i = 0; i < n; ++i) {
          const double eta1 = exact_eta1(grid, i, x1, x2, xi);
          solver.field(0).host(i, 0) = 0.0;
          solver.field(1).host(i, 0) = eta1;
          solver.field(2).host(i, 0) = 1.0 - eta1;
        }
        const double error = std::abs(measured_energy(solver) - expected) / expected;
        finest = error;
        if (error > previous && error > 1e-13)
          throw std::runtime_error("G4 the error increased at n = " +
                                   std::to_string(n));
        previous = error;
        std::cout << "GOLD fission_gas.width_error_n" << n << " computed="
                  << error << " reference=0" << '\n';
      }
      require(finest <= 1e-6, "G4 the finest resolution must be converged");
    }

    // ---- G5: the gamma = 11.2 case (the 70-degree case) -----------------
    {
      constexpr int n = 2048;
      alouette::FissionGasParams params = static_si_parameters();
      const double l = 4.0 * std::sqrt(params.kappa / (2.0 * params.barrier_coeff));
      const alouette::SpectralGrid grid(n, 1, kDomainWidths * l, 1.0);
      const Relaxed relaxed = relaxed_bubble_grain(grid, 11.2, 20000, 1e-9, 1e-14);
      const double energy = relaxed.energy;
      const double expected =
          kGReference1120 * std::sqrt(params.kappa * params.barrier_coeff);
      close(energy, expected, 1e-6, "G5 sigma at gamma = 11.2");
      std::cout << "GOLD fission_gas.sigma_g112 computed=" << energy
                << " reference=" << expected << " steps=" << relaxed.steps
                << '\n';
      require(relaxed.monotone, "G5 the gamma = 11.2 relaxation is monotone");
    }

    std::cout << "GOLD fission_gas.interface_checks=" << checks << '\n';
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
