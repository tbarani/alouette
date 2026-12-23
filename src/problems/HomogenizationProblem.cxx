// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file HomogenizationProblem.cxx
 * \brief Implementation of the periodic thermal and elastic homogenization problem.
 * \author Tommaso Barani
 */
#include "alouette/problems/HomogenizationProblem.h"

#include "alouette/core/Runtime.h"
#include "alouette/homogenization/composite/LaminateLaw.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace alouette {
namespace {

constexpr int kDefaultMaxIter = 500;
constexpr double kDefaultEtaTol = 1e-8;
constexpr int kThermalTensorSize = 9;
constexpr int kElasticTensorSize = 36;
constexpr int kSymCount = homogenization::mechanics::kSymComponents;

FftKind parse_fft_kind(const Parameters& params) {
  const std::string fft_name = params.get_or<std::string>("fft", "r2c");
  if (fft_name == "r2c" || fft_name == "R2C") {
    return FftKind::R2C;
  }
  if (fft_name == "c2c" || fft_name == "C2C") {
    return FftKind::C2C;
  }
  throw std::invalid_argument(
      "HomogenizationProblem: unsupported fft kind '" + fft_name +
      "' (expected 'r2c' or 'c2c')");
}

void young_poisson_to_lame(double E, double nu, const char* label,
                           double& lambda_out, double& mu_out) {
  if (!std::isfinite(E) || !(E > 0.0)) {
    throw std::invalid_argument(
        std::string("HomogenizationProblem::set_elastic_isotropic_phases: ") +
        label + " Young's modulus must be finite and > 0");
  }
  if (!std::isfinite(nu) || !(nu > -1.0 && nu < 0.5)) {
    throw std::invalid_argument(
        std::string("HomogenizationProblem::set_elastic_isotropic_phases: ") +
        label + " Poisson's ratio must be finite and in (-1, 0.5)");
  }
  const double mu = E / (2.0 * (1.0 + nu));
  const double lambda = (E * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
  if (!std::isfinite(mu) || !std::isfinite(lambda) || !(mu > 0.0) ||
      !(3.0 * lambda + 2.0 * mu > 0.0)) {
    throw std::invalid_argument(
        std::string("HomogenizationProblem::set_elastic_isotropic_phases: ") +
        label + " Lamé parameters violate ellipticity");
  }
  lambda_out = lambda;
  mu_out = mu;
}

}  // namespace

HomogenizationProblem::HomogenizationProblem(std::string name,
                                             const SpectralGrid& grid,
                                             HomogenizationKind kind,
                                             ExecutionKind execution,
                                             void* mpi_comm)
    : name_(std::move(name)),
      grid_(grid),
      kind_(kind),
      execution_(execution),
      mpi_comm_(mpi_comm) {
  if (name_.empty()) {
    throw std::invalid_argument("HomogenizationProblem: name must not be empty");
  }
}

void HomogenizationProblem::set_phase_field(const std::string& field_name,
                                            double phi_phase0,
                                            double phi_phase1) {
  if (field_name.empty()) {
    throw std::invalid_argument(
        "HomogenizationProblem::set_phase_field: field_name must not be empty");
  }
  if (!std::isfinite(phi_phase0) || !std::isfinite(phi_phase1) ||
      !(phi_phase0 < phi_phase1)) {
    throw std::invalid_argument(
        "HomogenizationProblem::set_phase_field: require finite phi_phase0 < phi_phase1");
  }
  phi_field_ = field_name;
  phi_phase0_ = phi_phase0;
  phi_phase1_ = phi_phase1;
}

void HomogenizationProblem::set_scalar_map(
    homogenization::composite::ScalarMap rule, double prop0, double prop1) {
  if (!std::isfinite(prop0) || !(prop0 > 0.0) || !std::isfinite(prop1) ||
      !(prop1 > 0.0)) {
    throw std::invalid_argument(
        "HomogenizationProblem::set_scalar_map: properties must be finite and > 0");
  }
  scalar_map_ = rule;
  prop0_ = prop0;
  prop1_ = prop1;
  has_scalar_map_ = true;
}

void HomogenizationProblem::set_elastic_isotropic_phases(double E0, double nu0,
                                                         double E1,
                                                         double nu1) {
  double lam0 = 0.0;
  double mu0 = 0.0;
  double lam1 = 0.0;
  double mu1 = 0.0;
  young_poisson_to_lame(E0, nu0, "phase 0", lam0, mu0);
  young_poisson_to_lame(E1, nu1, "phase 1", lam1, mu1);
  lambda0_ = lam0;
  mu0_ = mu0;
  lambda1_ = lam1;
  mu1_ = mu1;
  has_elastic_phases_ = true;
}

void HomogenizationProblem::set_cadence(int every_steps) {
  if (every_steps < 1) {
    throw std::invalid_argument(
        "HomogenizationProblem::set_cadence: every_steps must be >= 1");
  }
  every_steps_ = every_steps;
}

void HomogenizationProblem::set_mgis_host_only_guard(bool active) {
  if (active && execution_ != ExecutionKind::Host) {
    throw std::invalid_argument(
        "HomogenizationProblem: MGIS constitutive laws are Host-only and "
        "cannot execute on non-Host ExecutionKind");
  }
  mgis_host_only_guard_ = active;
}

std::string HomogenizationProblem::name() const { return name_; }

std::vector<std::string> HomogenizationProblem::reads() const {
  if (phi_field_.empty()) {
    return {};
  }
  return {phi_field_};
}

std::vector<std::string> HomogenizationProblem::writes() const { return {}; }

void HomogenizationProblem::initialize(FieldState& state) {
  if (mgis_host_only_guard_ && execution_ != ExecutionKind::Host) {
    throw std::invalid_argument(
        "HomogenizationProblem::initialize: MGIS constitutive laws are Host-only");
  }
  if (phi_field_.empty()) {
    throw std::logic_error(
        "HomogenizationProblem::initialize: phase field has not been set");
  }
  if (!state.has_field(phi_field_)) {
    throw std::out_of_range(
        "HomogenizationProblem::initialize: missing phase field '" +
        phi_field_ + "' in FieldState");
  }
  step_count_ = 0;
}

SolveReport HomogenizationProblem::solve(FieldState& state, double t,
                                         double dt) {
  if (!std::isfinite(t) || !std::isfinite(dt)) {
    throw std::invalid_argument(
        "HomogenizationProblem::solve: t and dt must be finite");
  }
  if (mgis_host_only_guard_ && execution_ != ExecutionKind::Host) {
    throw std::invalid_argument(
        "HomogenizationProblem::solve: MGIS constitutive laws are Host-only");
  }
  if (phi_field_.empty()) {
    throw std::logic_error(
        "HomogenizationProblem::solve: phase field has not been set");
  }
  const Field<double>& phi_src = state.current(phi_field_);

  const bool run_now = ((step_count_ % every_steps_) == 0);
  ++step_count_;
  if (!run_now) {
    SolveReport skipped;
    skipped.converged = true;
    skipped.iterations = 0;
    skipped.residual = 0.0;
    skipped.metrics.set("skipped", true);
    last_report_ = skipped;
    return skipped;
  }

  void* comm = (mpi_comm_ != nullptr) ? mpi_comm_ : Runtime::mpi_comm();
  const int max_iter =
      solver_params_.get_or<int>("max_iter", kDefaultMaxIter);
  const double eta_tol =
      solver_params_.get_double_or("eta_tol", kDefaultEtaTol);
  const FftKind fft_kind = parse_fft_kind(solver_params_);

  const auto shape = phi_src.shape3();
  Field<double> phi_host("hom_phi_host", shape[0], shape[1], shape[2],
                         FieldResidency::Host);
  phi_host.copy_from(phi_src);

  homogenization::composite::PhaseFieldMap pf_map(
      grid_, comm, phi_phase0_, phi_phase1_, fft_kind, ExecutionKind::Host);
  const auto geom = pf_map.compute(phi_host);

  SolveReport report;
  report.converged = true;
  report.iterations = 0;
  report.residual = 0.0;
  report.metrics.set("skipped", false);
  report.metrics.set("band_voxels", static_cast<int>(geom.band_voxels));
  report.metrics.set("fallback_voxels", static_cast<int>(geom.fallback_voxels));

  if (kind_ == HomogenizationKind::Thermal) {
    if (!has_scalar_map_) {
      throw std::logic_error(
          "HomogenizationProblem::solve: scalar map must be set for Thermal homogenization");
    }
    const Field<double> lambda_field =
        pf_map.scalar_property(geom, scalar_map_, prop0_, prop1_);
    homogenization::thermal::ThermalCell cell(
        grid_, comm, lambda_field,
        homogenization::thermal::GreenOperatorKind::WillotFD,
        homogenization::thermal::FaceRule::HarmonicMean,
        std::numeric_limits<double>::quiet_NaN(), true, fft_kind,
        ExecutionKind::Host);

    const int dim = cell.d();
    std::vector<double> k_eff(kThermalTensorSize, 0.0);
    for (int j = 0; j < dim; ++j) {
      std::array<double, 3> load{0.0, 0.0, 0.0};
      load[static_cast<std::size_t>(j)] = 1.0;
      cell.set_applied_gradient(load);
      const bool ok = cell.solve(max_iter, eta_tol);
      report.converged = report.converged && ok;
      report.iterations = std::max(report.iterations, cell.iterations());
      report.residual = std::max(report.residual, cell.residual());
      for (int i = 0; i < dim; ++i) {
        k_eff[static_cast<std::size_t>(i * 3 + j)] = cell.effective(i, j);
      }
    }

    report.metrics.set("k_eff_xx", k_eff[0]);
    report.metrics.set("k_eff_xy", k_eff[1]);
    report.metrics.set("k_eff_yx", k_eff[3]);
    report.metrics.set("k_eff_yy", k_eff[4]);
    if (dim == 3) {
      report.metrics.set("k_eff_xz", k_eff[2]);
      report.metrics.set("k_eff_yz", k_eff[5]);
      report.metrics.set("k_eff_zx", k_eff[6]);
      report.metrics.set("k_eff_zy", k_eff[7]);
      report.metrics.set("k_eff_zz", k_eff[8]);
    }
    report.metrics.set("iterations", report.iterations);
    report.metrics.set("residual", report.residual);
    last_effective_tensor_ = std::move(k_eff);
  } else {
    if (!has_elastic_phases_) {
      throw std::logic_error(
          "HomogenizationProblem::solve: elastic phases must be set for Elastic homogenization");
    }
    homogenization::composite::LaminateLaw law(geom, lambda0_, mu0_, lambda1_,
                                               mu1_);
    const double lam_ref = 0.5 * (lambda0_ + lambda1_);
    const double mu_ref = 0.5 * (mu0_ + mu1_);
    homogenization::mechanics::MechanicsCell cell(
        grid_, comm, law,
        homogenization::mechanics::GreenOperatorKind::WillotHEX1, lam_ref,
        mu_ref, true, fft_kind, ExecutionKind::Host);

    const int dim = cell.d();
    std::vector<double> c_eff(kElasticTensorSize, 0.0);
    for (int j = 0; j < kSymCount; ++j) {
      // In 2D (Nz == 1), MechanicsCell enforces eps_zz == 0 (generalized plane strain).
      if (dim == 2 && j == 2) {
        continue;
      }
      std::array<double, kSymCount> strain_load{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      strain_load[static_cast<std::size_t>(j)] = 1.0;
      cell.set_applied_strain(strain_load);
      const bool ok = cell.solve(max_iter, eta_tol);
      report.converged = report.converged && ok;
      report.iterations = std::max(report.iterations, cell.iterations());
      report.residual = std::max(report.residual, cell.residual());
      for (int i = 0; i < kSymCount; ++i) {
        c_eff[static_cast<std::size_t>(i * kSymCount + j)] =
            cell.mean_stress(i);
      }
    }

    report.metrics.set("C_eff_00", c_eff[0]);
    report.metrics.set("C_eff_11", c_eff[1 * kSymCount + 1]);
    report.metrics.set("C_eff_22", c_eff[2 * kSymCount + 2]);
    report.metrics.set("C_eff_33", c_eff[3 * kSymCount + 3]);
    report.metrics.set("C_eff_44", c_eff[4 * kSymCount + 4]);
    report.metrics.set("C_eff_55", c_eff[5 * kSymCount + 5]);
    report.metrics.set("stiffness_ratio", law.stiffness_ratio());
    report.metrics.set("iterations", report.iterations);
    report.metrics.set("residual", report.residual);
    last_effective_tensor_ = std::move(c_eff);
  }

  last_report_ = report;
  return report;
}

const std::vector<double>& HomogenizationProblem::last_effective_tensor()
    const noexcept {
  return last_effective_tensor_;
}

}  // namespace alouette
