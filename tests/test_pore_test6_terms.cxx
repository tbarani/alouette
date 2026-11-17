// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_pore_test6_terms.cxx
 * \brief W03: prescribed-state test6 coefficient and local-Jacobian term probe.
 * \author Tommaso Barani
 */
#include "alouette/models/PoreMigration.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <limits>
#include <string>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kR = 8.314462618;
constexpr double kNA = 6.02214076e23;
constexpr double kH = 6.62607015e-34;
constexpr double kM = 0.27003;
constexpr double kLnP0 = 32.5081;
constexpr double kHv = 6.17e5;
constexpr double kK = 1.0e4;
constexpr double kEps = 1.0e-6;
constexpr double kSigma = 0.57;
constexpr double kDv = 1.0e-3;
constexpr double kXi = 1.0;
constexpr double kRhos = 3.91e4;
constexpr double kRhosTilde = 3.91e4;
constexpr double kTempRef = 2000.0;
constexpr double kKappaS = 2.25;
constexpr double kKappaG = 0.63;

int g_failures = 0;
constexpr double kCoefficientTolerance = 5e-13;
// theta_ref subtracts vapor terms on the solid branch; allow its O(k)
// cancellation amplification without using a unit-sized absolute floor.
constexpr double kThetaTolerance = 5e-10;
constexpr double kDerivativeTolerance = 1e-6;

void check(bool ok, const char* label) {
  std::printf("%s %s\n", ok ? "ok" : "FAIL", label);
  if (!ok) ++g_failures;
}

double relative_error(double a, double b) {
  if (!std::isfinite(a) || !std::isfinite(b))
    return std::numeric_limits<double>::infinity();
  const double scale = std::max(std::abs(a), std::abs(b));
  return scale == 0.0 ? 0.0 : std::abs(a - b) / scale;
}

/// Raw test6 interpolation polynomial.
double p_raw(double phi) {
  return phi * phi * phi * (6.0 * phi * phi - 15.0 * phi + 10.0);
}
/// The piecewise continuation the generated coefficient selects.
double p_clamped(double phi) { return std::clamp(p_raw(phi), 0.0, 1.0); }
/// p'(phi) = 30 phi^2 (1-phi)^2.
double p_prime(double phi) {
  const double o = 1.0 - phi;
  return 30.0 * phi * phi * o * o;
}
/// p''(phi) = 60 phi (1-phi)(1-2phi).
double p_double_prime(double phi) {
  return 60.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi);
}
/// Vapor equilibrium concentration rho_v(T) [mol/m^3].
double rho_v(double T) { return std::exp(kLnP0 - kHv / (kR * T)) / (kR * T); }
/// a_v = R T / rho_v.
double a_v(double T) { return kR * T / rho_v(T); }
/// a_s = k a_v.
double a_s(double T) { return kK * a_v(T); }
/// psi_eq(T), SLOTH's equilibrium_potential.
double psi_eq(double T) {
  const double molecular_mass = kM / kNA;
  const double boltzmann = kR / kNA;
  const double thermal = kH * kH / (2.0 * kPi * molecular_mass * boltzmann * T);
  return kR * (std::log(kNA * rho_v(T)) + 1.5 * std::log(thermal));
}
/// C = T chi = rho_v/R (1-p+p/k).
double capacity(double phi, double T) {
  const double p = p_clamped(phi);
  return T * (p / a_s(T) + (1.0 - p) / a_v(T));
}
/// m = xi D_v (1-p) rho_v/R.
double mobility(double phi, double T) {
  return (1.0 - p_clamped(phi)) * kXi * kDv * rho_v(T) / kR;
}
/// L = xi rho_s_tilde p'(phi), unclamped.
double latent(double phi) { return kXi * kRhosTilde * p_prime(phi); }
/// theta = (1-p) rho_v/T (1.5 - psi/R) + psi chi.
double theta(double phi, double psi, double T) {
  const double p = p_clamped(phi);
  return (1.0 - p) * rho_v(T) / T * (1.5 - psi / kR) +
         psi * (p / a_s(T) + (1.0 - p) / a_v(T));
}
/// alpha = -rho_s T (psi - psi_eq).
double driving(double psi, double T) { return -kRhos * T * (psi - psi_eq(T)); }
/// W = omega phi^2 (1-phi)^2.
double double_well(double phi) {
  return 12.0 * kSigma / kEps * phi * phi * (1.0 - phi) * (1.0 - phi);
}
/// W' = omega 2 phi (1-phi)(1-2phi).
double double_well_prime(double phi) {
  return 2.0 * (12.0 * kSigma / kEps) * phi * (1.0 - phi) * (1.0 - 2.0 * phi);
}
/// W'' = omega (2 - 12 phi + 12 phi^2).
double double_well_double_prime(double phi) {
  return (12.0 * kSigma / kEps) * (2.0 - 12.0 * phi + 12.0 * phi * phi);
}
/// d theta / d phi at fixed psi, on the interior branch.
double theta_phi(double phi, double psi, double T) {
  return p_prime(phi) * rho_v(T) / T * (psi / (kK * kR) - 1.5);
}
/// d theta / d psi at fixed phi.
double theta_psi(double phi, double T) {
  return p_clamped(phi) * rho_v(T) / (kK * kR * T);
}

/// The computed test6 phase mobility at T_ref.
double computed_mobility() {
  return kDv / 1.5 / (kEps * kEps) / a_v(kTempRef) / kRhos / kRhosTilde;
}

/// Central difference of a unary function.
template <class Fn>
double central_phi(Fn&& fn, double phi, double h) {
  return (fn(phi + h) - fn(phi - h)) / (2.0 * h);
}

}  // namespace

/**
 * \brief Run the prescribed-state term checks and write the export.
 * \param argc Argument count.
 * \param argv Argument vector; `argv[1]` optionally names the JSON export.
 * \return 0 on success, 1 on a failed check or an unwritable export.
 */
int main(int argc, char** argv) {
  const std::string path = argc > 1 ? argv[1] : "pore_test6_terms.json";
  std::ofstream out(path);
  if (!out) {
    std::fprintf(stderr, "FAIL cannot write %s\n", path.c_str());
    return 1;
  }
  out << std::setprecision(17);
  const double mob = computed_mobility();
  alouette::PoreMigrationParams params;
  params.thickness = kEps;
  params.sigma = kSigma;
  params.mobility = mob;
  params.diffusivity_vapor = kDv;
  params.xi = kXi;
  params.curvature_ratio = kK;
  params.rhos = kRhos;
  params.rhos_tilde = kRhosTilde;
  params.p0 = std::exp(kLnP0);
  params.evap_enthalpy = kHv;
  params.q_order = 5;
  params.temp_ref = kTempRef;
  params.kappa_s = kKappaS;
  params.kappa_g = kKappaG;
  params.evolve_temperature = false;
  const alouette::PoreMigration model(params);

  std::printf("FIXTURE test6-uniform-defaults-v1: mob=%.17g rho_s=%.17g rho_s_tilde=%.17g\n",
              mob, kRhos, kRhosTilde);
  out << "{\n  \"schema\": \"pore-test6-terms-v2\",\n"
      << "  \"scope\": \"pointwise callables and transcribed local derivatives; no step or mesh\",\n"
      << "  \"reference\": \"PoroMigration 026b99b test6 + SLOTH 46e7b11\",\n"
      << "  \"fixture\": \"test6-uniform-defaults-v1\",\n"
      << "  \"parameters\": {\"mobility\": " << mob << ", \"rhos\": " << kRhos
      << ", \"rhos_tilde\": " << kRhosTilde << ", \"epsilon\": " << kEps
      << ", \"sigma\": " << kSigma << ", \"D_v\": " << kDv << ", \"xi\": " << kXi
      << ", \"k\": " << kK << ", \"T_ref\": " << kTempRef << "},\n"
      << "  \"samples\": [\n";

  // 1. Pointwise coefficient identity on the physical and clamped branches.
  double worst_capacity = 0.0, worst_mobility = 0.0, worst_theta = 0.0;
  double worst_rho = 0.0, worst_conductivity = 0.0, worst_double_well = 0.0;
  double largest_rho_clamp_gap = 0.0;
  bool first_sample = true;
  for (double phi : {-0.2, 0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0, 1.2}) {
    for (double T : {1995.0, 2000.0, 2005.0}) {
      worst_capacity = std::max(
          worst_capacity, relative_error(T * model.susceptibility(phi, T), capacity(phi, T)));
      worst_mobility = std::max(
          worst_mobility, relative_error(model.potential_mobility(phi, T), mobility(phi, T)));
      worst_conductivity = std::max(
          worst_conductivity,
          relative_error(model.conductivity(phi),
                         kXi * (p_clamped(phi) * kKappaS + (1.0 - p_clamped(phi)) * kKappaG)));
      worst_double_well =
          std::max(worst_double_well, relative_error(model.double_well(phi), double_well(phi)));
      for (double offset : {-50.0, 0.0, 50.0}) {
        const double psi = psi_eq(T) + offset;
        worst_theta = std::max(worst_theta,
                               relative_error(model.theta_ref(phi, psi, T), theta(phi, psi, T)));
        const double solid = kRhosTilde + T * (psi - psi_eq(T)) / a_s(T);
        const double vapor = rho_v(T) + T * (psi - psi_eq(T)) / a_v(T);
        // ConcUpdate uses RAW h(phi), not its computed-but-unused clamp.
        const double expected_rho = p_raw(phi)*solid + (1.0-p_raw(phi))*vapor;
        const double actual_rho = model.rho_of(phi, psi, T);
        if (phi >= 0.0 && phi <= 1.0) {
          worst_rho = std::max(worst_rho, relative_error(actual_rho, expected_rho));
        } else {
          largest_rho_clamp_gap =
              std::max(largest_rho_clamp_gap, std::abs(actual_rho - expected_rho));
        }
        if (!first_sample) out << ",\n";
        first_sample = false;
        out << "    {\"phi\": " << phi << ", \"T\": " << T << ", \"psi\": " << psi
            << ", \"capacity_ref\": " << capacity(phi,T)
            << ", \"capacity_model\": " << T*model.susceptibility(phi,T)
            << ", \"mobility_ref\": " << mobility(phi,T)
            << ", \"mobility_model\": " << model.potential_mobility(phi,T)
            << ", \"theta_ref\": " << theta(phi,psi,T)
            << ", \"theta_model\": " << model.theta_ref(phi,psi,T)
            << ", \"rho_raw_ref\": " << expected_rho << ", \"rho_clamped_model\": " << actual_rho
            << "}";
      }
    }
  }
  out << "\n  ],\n";
  check(worst_capacity < kCoefficientTolerance, "test6 capacity C = T chi matches the model");
  check(worst_mobility < kCoefficientTolerance, "test6 mobility matches the model");
  check(worst_theta < kThetaTolerance, "test6 theta matches the model");
  check(worst_rho < kCoefficientTolerance, "test6 raw rho matches the model inside [0,1]");
  check(largest_rho_clamp_gap > 1.0, "raw-reference/clamped-model rho discrepancy exposed outside [0,1]");
  check(worst_conductivity < kCoefficientTolerance, "test6 conductivity matches the model");
  check(worst_double_well < kCoefficientTolerance, "test6 double-well energy matches the model");
  check(relative_error(1e-20, 2e-20) == 0.5 &&
            std::isinf(relative_error(std::numeric_limits<double>::quiet_NaN(), 1.0)),
        "comparison rejects tiny-coefficient factor errors and non-finite input");
  std::printf("MEASURE coefficient_errors capacity=%.3e mobility=%.3e theta=%.3e "
              "rho=%.3e conductivity=%.3e double_well=%.3e\n",
              worst_capacity, worst_mobility, worst_theta, worst_rho, worst_conductivity,
              worst_double_well);

  // 2. Local Jacobian terms, isolated by the rate that activates each one.
  const double h_phi = 1e-6;
  const double h_psi = 1e-2;
  double worst_j00 = 0.0, worst_j01 = 0.0, worst_j10_phi = 0.0;
  double worst_j10_theta = 0.0, worst_j11_theta = 0.0, worst_capacity_j11 = 0.0;
  double worst_latent_scale = 0.0;
  out << "  \"local_derivative_samples\": [\n";
  bool first_derivative = true;
  for (double phi : {0.1, 0.25, 0.5, 0.75, 0.9}) {
    const double T = 2000.0;
    const double psi = psi_eq(T) + 25.0;
    // Phase local-source derivative only: the time mass is not included here.
    const auto r_phi = [&](double ph, double ps) {
      return mob * (double_well_prime(ph) + p_prime(ph) * driving(ps, T));
    };
    const double j00_fd = central_phi([&](double ph) { return r_phi(ph, psi); }, phi, h_phi);
    const double j00_an =
        mob * (double_well_double_prime(phi) + p_double_prime(phi) * driving(psi, T));
    const double j01_fd = (r_phi(phi, psi + h_psi) - r_phi(phi, psi - h_psi)) / (2.0 * h_psi);
    const double j01_an = mob * p_prime(phi) * (-kRhos * T);
    worst_j00 = std::max(worst_j00, relative_error(j00_fd, j00_an));
    worst_j01 = std::max(worst_j01, relative_error(j01_fd, j01_an));

    // Complete local phase-history derivative, including L/dt. Normalize
    // the residual by the fixed xi*rhos_tilde/dt scale BEFORE differencing,
    // so the large SI prefactor cannot amplify cancellation at phi=0.5.
    const double phi_history = phi - 0.01;
    const double dt_history = 1e-9;
    const double latent_scale = kXi * kRhosTilde;
    const double history_fd = central_phi([&](double ph) {
      return latent(ph) * (ph-phi_history) / latent_scale;
    }, phi, h_phi);
    const double history_an = p_prime(phi) +
        p_double_prime(phi) * (phi-phi_history);
    worst_j10_phi = std::max(worst_j10_phi, relative_error(history_fd, history_an));
    worst_latent_scale = std::max(
        worst_latent_scale,
        relative_error(latent(phi)/dt_history, latent_scale*p_prime(phi)/dt_history));

    // History block, thermal part: dphi/dt = 0, dT/dt = 1e9.
    const double dT_dt = 1.0e9;
    const auto r_psi_thermal = [&](double ph, double ps) { return theta(ph, ps, T) * dT_dt; };
    const double j10_theta_fd =
        central_phi([&](double ph) { return r_psi_thermal(ph, psi); }, phi, h_phi);
    const double j10_theta_an = theta_phi(phi, psi, T) * dT_dt;
    const double j11_theta_fd =
        (r_psi_thermal(phi, psi + h_psi) - r_psi_thermal(phi, psi - h_psi)) / (2.0 * h_psi);
    const double j11_theta_an = theta_psi(phi, T) * dT_dt;
    worst_j10_theta = std::max(worst_j10_theta, relative_error(j10_theta_fd, j10_theta_an));
    worst_j11_theta = std::max(worst_j11_theta, relative_error(j11_theta_fd, j11_theta_an));

    // Capacity block: accepted phi_n, trial psi.
    const double phi_n = phi - 0.01;
    const double psi_n = psi - 40.0;
    const double dt = 1.0e-9;
    const auto r_capacity = [&](double ps) { return capacity(phi_n, T) * (ps - psi_n) / dt; };
    const double j11_cap_fd = (r_capacity(psi + h_psi) - r_capacity(psi - h_psi)) / (2.0 * h_psi);
    const double j11_cap_an = capacity(phi_n, T) / dt;
    worst_capacity_j11 = std::max(worst_capacity_j11, relative_error(j11_cap_fd, j11_cap_an));
    if (!first_derivative) out << ",\n";
    first_derivative = false;
    out << "    {\"phi\": " << phi << ", \"psi\": " << psi << ", \"phi_n\": " << phi_n
        << ", \"psi_n\": " << psi_n << ", \"T_a\": " << T
        << ", \"T_b\": " << T-dT_dt*dt << ", \"dt\": " << dt
        << ", \"h_phi\": " << h_phi << ", \"h_psi\": " << h_psi
        << ", \"J00_source_fd\": " << j00_fd << ", \"J00_source_analytic\": " << j00_an
        << ", \"J01_source_fd\": " << j01_fd << ", \"J01_source_analytic\": " << j01_an
        << ", \"J10_history_normalized_fd\": " << history_fd
        << ", \"J10_history_normalized_analytic\": " << history_an
        << ", \"J10_history_normalization\": " << latent_scale/dt_history
        << ", \"J10_theta_fd\": " << j10_theta_fd << ", \"J10_theta_analytic\": " << j10_theta_an
        << ", \"J11_theta_fd\": " << j11_theta_fd << ", \"J11_theta_analytic\": " << j11_theta_an
        << ", \"J11_capacity_fd\": " << j11_cap_fd << ", \"J11_capacity_analytic\": " << j11_cap_an
        << "}";
  }
  out << "\n  ],\n";
  check(worst_j00 < kDerivativeTolerance, "J00 local phase-source derivative matches its finite difference");
  check(worst_j01 < kDerivativeTolerance, "J01 local phase-source derivative matches its finite difference");
  check(worst_j10_phi < kDerivativeTolerance,
        "J10 local phase history includes L/dt and L_phi*dphi_dt");
  check(worst_latent_scale < 5e-16, "J10 latent coefficient is xi rho_s_tilde p'(phi)");
  check(worst_j10_theta < kDerivativeTolerance, "J10 local theta phi-derivative matches its finite difference");
  check(worst_j11_theta < kDerivativeTolerance, "J11 local theta psi-derivative matches its finite difference");
  check(worst_capacity_j11 < kDerivativeTolerance, "J11 accepted-phi capacity matches its finite difference");
  std::printf("MEASURE jacobian_errors J00=%.3e J01=%.3e J10_phi=%.3e J10_theta=%.3e "
              "J11_theta=%.3e J11_capacity=%.3e\n",
              worst_j00, worst_j01, worst_j10_phi, worst_j10_theta, worst_j11_theta,
              worst_capacity_j11);

  // 3. Negative controls: each must be measurably different from the chosen
  //    evaluation state, so the checks above are not vacuous.
  {
    const double phi = 0.5, T = 2000.0, psi = psi_eq(T) + 25.0;
    const double phi_n = phi - 0.01, psi_n = psi - 40.0, dt = 1.0e-9;
    const double accepted = capacity(phi_n, T) / dt;
    const double trial_slope =
        central_phi([&](double ph) { return capacity(ph, T) * (psi - psi_n) / dt; }, phi, h_phi);
    const double accepted_residual = capacity(phi_n,T) * (psi-psi_n) / dt;
    const double wrong_residual = capacity(phi,T) * (psi-psi_n) / dt;
    check(relative_error(accepted_residual, wrong_residual) > 1e-3 &&
              std::isfinite(trial_slope) && trial_slope != 0.0,
          "negative control: trial capacity changes the residual and adds J10");
    const double dT_dt = 1.0e9;
    const double trial_theta_value = theta(phi, psi, T) * dT_dt;
    const double lagged_theta_value = theta(phi, psi_n, T) * dT_dt;
    check(std::abs(trial_theta_value - lagged_theta_value) >
              1e-6 * std::max(1.0, std::abs(trial_theta_value)),
          "negative control: trial and lagged theta differ");
    std::printf("MEASURE negative_controls trial_capacity_j10=%.6e accepted_j11=%.6e "
                "trial_theta=%.6e lagged_theta=%.6e\n",
                trial_slope, accepted, trial_theta_value, lagged_theta_value);
    out << "  \"history_probe\": {\"phi_trial\": " << phi << ", \"phi_n\": " << phi_n
        << ", \"psi_trial\": " << psi << ", \"psi_n\": " << psi_n
        << ", \"T_a\": " << T << ", \"T_b\": " << T-dT_dt*dt << ", \"dt\": " << dt
        << ", \"capacity_accepted_residual\": " << accepted_residual
        << ", \"capacity_trial_residual\": " << wrong_residual
        << ", \"theta_trial_source\": " << trial_theta_value
        << ", \"theta_lagged_source\": " << lagged_theta_value << "},\n";
  }

  out << "  \"errors\": {\"capacity\": " << worst_capacity << ", \"mobility\": " << worst_mobility
      << ", \"theta\": " << worst_theta << ", \"rho\": " << worst_rho
      << ", \"conductivity\": " << worst_conductivity
      << ", \"double_well\": " << worst_double_well << ", \"J00\": " << worst_j00
      << ", \"J01\": " << worst_j01 << ", \"J10_phi\": " << worst_j10_phi
      << ", \"J10_theta\": " << worst_j10_theta << ", \"J11_theta\": " << worst_j11_theta
      << ", \"J11_capacity\": " << worst_capacity_j11 << "},\n"
      << "  \"rho_clamp_max_abs_gap\": " << largest_rho_clamp_gap << ",\n"
      << "  \"failures\": " << g_failures << "\n}\n";
  out.close();
  if (!out) {
    std::fprintf(stderr, "FAIL incomplete write to %s\n", path.c_str());
    return 1;
  }
  std::printf("WROTE %s\n", path.c_str());

  if (g_failures == 0) std::printf("PASS: test6 prescribed-state terms are consistent\n");
  return g_failures == 0 ? 0 : 1;
}
