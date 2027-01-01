// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file HomogenizationProblem.cxx
 * \brief Implementation of the periodic thermal and elastic homogenization problem.
 * \author Tommaso Barani
 */
#include "alouette/problems/HomogenizationProblem.h"

#include "../core/MpiComm.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"
#include "alouette/homogenization/composite/LaminateLaw.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace alouette {
namespace {

constexpr int kDefaultMaxIter = 500;
constexpr double kDefaultEtaTol = 1e-8;
constexpr int kElasticTensorSize = 36;
constexpr int kSymCount = homogenization::mechanics::kSymComponents;

// Collectively verify that the cadence and step count agree on every rank
// before any rank-local run/skip branch. Every rank reaches this call (it
// follows a core::collectiveGuard validation) and throws the same message.
void requireCadenceAgreement(void* opaque_comm, const char* where,
                             int every_steps, int active_step, int override_mode = 0) {
  MPI_Comm comm = core::toMpiComm(opaque_comm);
  const std::array<int, 3> local{every_steps, active_step, override_mode};
  auto root = local;
  MPI_Bcast(root.data(), static_cast<int>(root.size()), MPI_INT, 0, comm);
  const auto error = core::collectiveFailure(
      local == root, "rank-disagreeing homogenization cadence, step or override",
      opaque_comm);
  if (!error.empty()) {
    throw std::runtime_error(std::string(where) + ": " + error);
  }
}

FftKind parseFftKind(const Parameters& params) {
  const std::string fft_name = params.getOr<std::string>("fft", "r2c");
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

void youngPoissonToLame(double E, double nu, const char* label,
                           double& lambda_out, double& mu_out) {
  if (!std::isfinite(E) || !(E > 0.0)) {
    throw std::invalid_argument(
        std::string("HomogenizationProblem::setElasticIsotropicPhases: ") +
        label + " Young's modulus must be finite and > 0");
  }
  if (!std::isfinite(nu) || !(nu > -1.0 && nu < 0.5)) {
    throw std::invalid_argument(
        std::string("HomogenizationProblem::setElasticIsotropicPhases: ") +
        label + " Poisson's ratio must be finite and in (-1, 0.5)");
  }
  const double mu = E / (2.0 * (1.0 + nu));
  const double lambda = (E * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
  if (!std::isfinite(mu) || !std::isfinite(lambda) || !(mu > 0.0) ||
      !(3.0 * lambda + 2.0 * mu > 0.0)) {
    throw std::invalid_argument(
        std::string("HomogenizationProblem::setElasticIsotropicPhases: ") +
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

HomogenizationProblem::~HomogenizationProblem() = default;

void* HomogenizationProblem::problemCommunicator() const {
  return mpi_comm_ != nullptr ? mpi_comm_ : Runtime::mpiComm();
}

void* HomogenizationProblem::mpiComm() const noexcept {
  return problemCommunicator();
}

ExecutionKind HomogenizationProblem::execution() const noexcept {
  return execution_;
}

HomogenizationKind HomogenizationProblem::kind() const noexcept {
  return kind_;
}

int HomogenizationProblem::stepCount() const noexcept {
  return step_count_;
}

void HomogenizationProblem::setStepCount(int step_count) {
  if (step_count < 0) {
    throw std::invalid_argument(
        "HomogenizationProblem::setStepCount: step_count must be >= 0");
  }
  if (trial_) {
    throw std::logic_error(
        "HomogenizationProblem::setStepCount: cannot modify during an active trial");
  }
  step_count_ = step_count;
}

std::size_t HomogenizationProblem::phaseMapConstructionCount() const noexcept {
  return phase_map_construction_count_;
}

std::size_t HomogenizationProblem::thermalCellConstructionCount() const noexcept {
  return thermal_cell_construction_count_;
}

void HomogenizationProblem::validateCouplingCommunicator(void* coupling_comm) const {
  int relation = MPI_UNEQUAL;
  MPI_Comm_compare(core::toMpiComm(problemCommunicator()),
                   core::toMpiComm(coupling_comm), &relation);
  if (relation != MPI_IDENT && relation != MPI_CONGRUENT) {
    throw std::invalid_argument(
        "HomogenizationProblem: coupling communicator mismatch");
  }
}

void HomogenizationProblem::setPhaseField(const std::string& field_name,
                                            double phi_phase0,
                                            double phi_phase1) {
  if (trial_) {
    throw std::logic_error(
        "HomogenizationProblem: cannot change phase mapping during a trial");
  }
  if (field_name.empty()) {
    throw std::invalid_argument(
        "HomogenizationProblem::setPhaseField: field_name must not be empty");
  }
  if (!std::isfinite(phi_phase0) || !std::isfinite(phi_phase1) ||
      !(phi_phase0 < phi_phase1)) {
    throw std::invalid_argument(
        "HomogenizationProblem::setPhaseField: require finite phi_phase0 < phi_phase1");
  }
  phi_field_ = field_name;
  phi_phase0_ = phi_phase0;
  phi_phase1_ = phi_phase1;
  phase_map_.reset();
  thermal_cell_.reset();
  thermal_conductivity_.reset();
  conductivity_from_caller_ = false;
  thermal_fft_initialized_ = false;
}

void HomogenizationProblem::setScalarMap(
    homogenization::composite::ScalarMap rule, double prop0, double prop1) {
  if (trial_) {
    throw std::logic_error(
        "HomogenizationProblem: cannot change conductivity during a trial");
  }
  if (!std::isfinite(prop0) || !(prop0 > 0.0) || !std::isfinite(prop1) ||
      !(prop1 > 0.0)) {
    throw std::invalid_argument(
        "HomogenizationProblem::setScalarMap: properties must be finite and > 0");
  }
  scalar_map_ = rule;
  prop0_ = prop0;
  prop1_ = prop1;
  has_scalar_map_ = true;
  conductivity_from_caller_ = false;
}

void HomogenizationProblem::setElasticIsotropicPhases(double E0, double nu0,
                                                         double E1,
                                                         double nu1) {
  double lam0 = 0.0;
  double mu0 = 0.0;
  double lam1 = 0.0;
  double mu1 = 0.0;
  youngPoissonToLame(E0, nu0, "phase 0", lam0, mu0);
  youngPoissonToLame(E1, nu1, "phase 1", lam1, mu1);
  lambda0_ = lam0;
  mu0_ = mu0;
  lambda1_ = lam1;
  mu1_ = mu1;
  has_elastic_phases_ = true;
}

void HomogenizationProblem::setCadence(int every_steps) {
  if (trial_) {
    throw std::logic_error(
        "HomogenizationProblem: cannot change cadence during a trial");
  }
  if (every_steps < 1) {
    throw std::invalid_argument(
        "HomogenizationProblem::setCadence: every_steps must be >= 1");
  }
  every_steps_ = every_steps;
}

void HomogenizationProblem::setMgisHostOnlyGuard(bool active) {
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
  core::collectiveGuard(problemCommunicator(),
                        "HomogenizationProblem::initialize", [&] {
    if (trial_) {
      throw std::logic_error(
          "HomogenizationProblem: cannot initialize during a trial");
    }
    if (mgis_host_only_guard_ && execution_ != ExecutionKind::Host) {
      throw std::invalid_argument(
          "HomogenizationProblem::initialize: MGIS constitutive laws are Host-only");
    }
    if (phi_field_.empty()) {
      throw std::logic_error(
          "HomogenizationProblem::initialize: phase field has not been set");
    }
    if (!state.hasField(phi_field_)) {
      throw std::out_of_range(
          "HomogenizationProblem::initialize: missing phase field '" +
          phi_field_ + "' in FieldState");
    }
  });
  step_count_ = 0;
}

Field<double> HomogenizationProblem::mapConductivity(
    const FieldState& state, long* band_voxels, long* fallback_voxels) {
  if (kind_ != HomogenizationKind::Thermal) {
    throw std::logic_error(
        "HomogenizationProblem: conductivity mapping is thermal-only");
  }
  void* comm = problemCommunicator();
  FftKind fft_kind = FftKind::R2C;
  core::collectiveGuard(comm, "HomogenizationProblem::mapConductivity", [&] {
    if (phi_field_.empty()) {
      throw std::logic_error(
          "HomogenizationProblem: phase field has not been set");
    }
    if (!state.hasField(phi_field_)) {
      throw std::out_of_range(
          "HomogenizationProblem: missing phase field in FieldState");
    }
    if (!has_scalar_map_) {
      throw std::logic_error(
          "HomogenizationProblem: scalar map must be set for Thermal homogenization");
    }
    fft_kind = parseFftKind(solver_params_);
    if (phase_map_ &&
        (!thermal_fft_initialized_ || thermal_fft_kind_ != fft_kind)) {
      throw std::logic_error(
          "HomogenizationProblem: change FFT options before preparing the map");
    }
  });

  if (!phase_map_) {
    phase_map_ = std::make_unique<homogenization::composite::PhaseFieldMap>(
        grid_, comm, phi_phase0_, phi_phase1_, fft_kind, ExecutionKind::Host);
    thermal_fft_kind_ = fft_kind;
    thermal_fft_initialized_ = true;
    ++phase_map_construction_count_;
  }

  const auto shape = state.current(phi_field_).shape3();
  Field<double> phi_host("hom_phi_host", shape[0], shape[1], shape[2],
                         FieldResidency::Host);
  phi_host.copyFrom(state.current(phi_field_));
  const auto geom = phase_map_->compute(phi_host);
  if (band_voxels != nullptr) {
    *band_voxels = geom.band_voxels;
  }
  if (fallback_voxels != nullptr) {
    *fallback_voxels = geom.fallback_voxels;
  }
  const double prop0 =
      trial_ && trial_->has_property_override ? trial_->prop0 : prop0_;
  const double prop1 =
      trial_ && trial_->has_property_override ? trial_->prop1 : prop1_;
  return phase_map_->scalarProperty(geom, scalar_map_, prop0, prop1);
}

void HomogenizationProblem::refreshThermalCell(const FieldState& state,
                                                long* band_voxels,
                                                long* fallback_voxels) {
  std::unique_ptr<Field<double>> lambda;
  if (trial_ && trial_->conductivity_override) {
    lambda = std::make_unique<Field<double>>(*trial_->conductivity_override);
    if (band_voxels != nullptr) {
      *band_voxels = 0;
    }
    if (fallback_voxels != nullptr) {
      *fallback_voxels = 0;
    }
  } else if (conductivity_from_caller_ &&
             !(trial_ && trial_->has_property_override)) {
    lambda = std::make_unique<Field<double>>(*thermal_conductivity_);
    if (band_voxels != nullptr) {
      *band_voxels = 0;
    }
    if (fallback_voxels != nullptr) {
      *fallback_voxels = 0;
    }
  } else {
    lambda = std::make_unique<Field<double>>(
        mapConductivity(state, band_voxels, fallback_voxels));
    if (trial_) {
      trial_->pending_conductivity_from_caller = false;
    } else {
      conductivity_from_caller_ = false;
    }
  }
  if (!thermal_cell_) {
    thermal_cell_ = std::make_unique<homogenization::thermal::ThermalCell>(
        grid_, problemCommunicator(), *lambda,
        homogenization::thermal::GreenOperatorKind::WillotFD,
        homogenization::thermal::FaceRule::HarmonicMean,
        std::numeric_limits<double>::quiet_NaN(), true, thermal_fft_kind_,
        ExecutionKind::Host);
    ++thermal_cell_construction_count_;
  } else {
    thermal_cell_->updateConductivity(*lambda);
  }
  if (!thermal_conductivity_) {
    const auto shape = lambda->shape3();
    thermal_conductivity_ = std::make_unique<Field<double>>(
        "hom_accepted_conductivity", shape[0], shape[1], shape[2],
        FieldResidency::Host);
  }
  thermal_conductivity_->copyFrom(*lambda);
  if (trial_) {
    trial_->conductivity_dirty = false;
  }
}

void HomogenizationProblem::prepare(const FieldState& state) {
  if (trial_) {
    throw std::logic_error(
        "HomogenizationProblem: cannot prepare during an active trial");
  }
  if (kind_ == HomogenizationKind::Thermal && !conductivity_from_caller_) {
    refreshThermalCell(state, nullptr, nullptr);
  }
}

void HomogenizationProblem::beginTrial(const FieldState& state, double dt) {
  void* comm = problemCommunicator();
  core::collectiveGuard(comm, "HomogenizationProblem::beginTrial", [&] {
    if (trial_) {
      throw std::invalid_argument(
          "HomogenizationProblem: cannot begin a trial during an active trial");
    }
    if (!std::isfinite(dt)) {
      throw std::invalid_argument(
          "HomogenizationProblem::beginTrial: dt must be finite");
    }
    if (dt < 0.0 || (dt == 0.0 && kind_ != HomogenizationKind::Thermal)) {
      throw std::invalid_argument(
          "HomogenizationProblem::beginTrial: dt must be positive, or zero "
          "for Thermal homogenization");
    }
  });
  requireCadenceAgreement(comm, "HomogenizationProblem::beginTrial",
                          every_steps_, step_count_);
  if (kind_ == HomogenizationKind::Thermal && !conductivity_from_caller_ &&
      !thermal_cell_) {
    refreshThermalCell(state, nullptr, nullptr);
  }

  auto next = std::make_unique<Trial>();
  next->accepted_step_count = step_count_;
  // The cadence advances once per accepted step: commit publishes
  // accepted + 1 regardless of how many solve() calls the trial made.
  next->pending_step_count = step_count_ + 1;
  next->accepted_report = last_report_;
  next->accepted_tensor = last_effective_tensor_;
  next->accepted_conductivity_result = last_conductivity_result_;
  next->accepted_conductivity_from_caller = conductivity_from_caller_;
  next->pending_conductivity_from_caller = conductivity_from_caller_;
  if (thermal_cell_ && thermal_conductivity_) {
    const auto shape = thermal_conductivity_->shape3();
    next->accepted_conductivity = std::make_unique<Field<double>>(
        "hom_trial_conductivity", shape[0], shape[1], shape[2],
        FieldResidency::Host);
    next->accepted_conductivity->copyFrom(*thermal_conductivity_);
    next->accepted_lambda_ref = thermal_cell_->lambda0();
  }
  trial_ = std::move(next);
}

void HomogenizationProblem::setTrialConductivity(double prop0, double prop1) {
  clearPendingEvaluation();
  void* comm = problemCommunicator();
  core::collectiveGuard(comm, "HomogenizationProblem::setTrialConductivity", [&] {
    if (!trial_) {
      throw std::logic_error(
          "HomogenizationProblem: conductivity override requires an active trial");
    }
    if (!std::isfinite(prop0) || !(prop0 > 0.0) ||
        !std::isfinite(prop1) || !(prop1 > 0.0)) {
      throw std::invalid_argument(
          "HomogenizationProblem: trial conductivities must be positive and finite");
    }
  });
  trial_->conductivity_override.reset();
  trial_->has_property_override = true;
  trial_->prop0 = prop0;
  trial_->prop1 = prop1;
  trial_->pending_conductivity_from_caller = false;
  trial_->conductivity_dirty = true;
}

void HomogenizationProblem::setTrialConductivity(
    const Field<double>& conductivity) {
  clearPendingEvaluation();
  void* comm = problemCommunicator();
  core::collectiveGuard(comm, "HomogenizationProblem::setTrialConductivity", [&] {
    if (!trial_) {
      throw std::logic_error(
          "HomogenizationProblem: conductivity override requires an active trial");
    }
    if (conductivity.residency() != FieldResidency::Host) {
      throw std::invalid_argument(
          "HomogenizationProblem: caller conductivity must be Host-resident");
    }
    if (thermal_conductivity_ &&
        conductivity.shape3() != thermal_conductivity_->shape3()) {
      throw std::invalid_argument(
          "HomogenizationProblem: caller conductivity slab mismatch");
    }
  });
  if (!trial_->conductivity_override) {
    const auto shape = conductivity.shape3();
    trial_->conductivity_override = std::make_unique<Field<double>>(
        "hom_caller_conductivity", shape[0], shape[1], shape[2],
        FieldResidency::Host);
  }
  trial_->conductivity_override->copyFrom(conductivity);
  trial_->has_property_override = false;
  trial_->pending_conductivity_from_caller = true;
  trial_->conductivity_dirty = true;
}

void HomogenizationProblem::invalidateTrialEvaluation() {
  core::collectiveGuard(problemCommunicator(),
                        "HomogenizationProblem::invalidateTrialEvaluation", [&] {
    if (!trial_) {
      throw std::logic_error(
          "HomogenizationProblem: invalidation requires an active trial");
    }
  });
  clearPendingEvaluation();
}

void HomogenizationProblem::clearPendingEvaluation() noexcept {
  if (!trial_) {
    return;
  }
  trial_->pending_evaluated = false;
  trial_->pending_tensor.clear();
  trial_->pending_conductivity_result.reset();
}

void HomogenizationProblem::validateTrialCommit() const {
  core::collectiveGuard(problemCommunicator(),
                        "HomogenizationProblem::validateTrialCommit", [&] {
    if (trial_ && !trial_->pending_evaluated) {
      throw std::logic_error(
          "HomogenizationProblem: homogenize before committing a trial");
    }
    if (trial_ && trial_->conductivity_dirty) {
      throw std::logic_error(
          "HomogenizationProblem: homogenize after the latest conductivity override before commit");
    }
    if (trial_ && !trial_->pending_report.converged) {
      throw std::logic_error(
          "HomogenizationProblem: cannot commit a non-converged trial");
    }
  });
}

void HomogenizationProblem::update(FieldState&) {
  if (!trial_) {
    return;
  }
  if (!trial_->pending_evaluated) {
    throw std::logic_error(
        "HomogenizationProblem: homogenize before committing a trial");
  }
  if (trial_->conductivity_dirty) {
    throw std::logic_error(
        "HomogenizationProblem: homogenize after the latest conductivity override before commit");
  }
  if (!trial_->pending_report.converged) {
    throw std::logic_error(
        "HomogenizationProblem: cannot commit a non-converged trial");
  }
  if (trial_->has_property_override) {
    prop0_ = trial_->prop0;
    prop1_ = trial_->prop1;
  }
  conductivity_from_caller_ = trial_->pending_conductivity_from_caller;
  step_count_ = trial_->pending_step_count;
  last_report_ = std::move(trial_->pending_report);
  last_effective_tensor_ = std::move(trial_->pending_tensor);
  last_conductivity_result_ =
      std::move(trial_->pending_conductivity_result);
  trial_.reset();
}

void HomogenizationProblem::revert(FieldState&) {
  if (!trial_) {
    return;
  }
  if (thermal_cell_ && trial_->accepted_conductivity) {
    thermal_cell_->updateConductivity(*trial_->accepted_conductivity,
                                      trial_->accepted_lambda_ref);
    thermal_conductivity_->copyFrom(*trial_->accepted_conductivity);
  }
  conductivity_from_caller_ = trial_->accepted_conductivity_from_caller;
  step_count_ = trial_->accepted_step_count;
  last_report_ = std::move(trial_->accepted_report);
  last_effective_tensor_ = std::move(trial_->accepted_tensor);
  last_conductivity_result_ =
      std::move(trial_->accepted_conductivity_result);
  trial_.reset();
}

SolveReport HomogenizationProblem::solve(FieldState& state, double t,
                                         double dt) {
  void* comm = problemCommunicator();
  if (trial_) {
    // Drop stale pending results up front: they are only republished by a
    // fully successful evaluation below, so any failure exit leaves the trial
    // without committable pending state.
    clearPendingEvaluation();
  }
  int max_iter = kDefaultMaxIter;
  double eta_tol = kDefaultEtaTol;
  FftKind fft_kind = FftKind::R2C;
  // Validate collectively BEFORE any rank-local branch: a rank-local refusal
  // (e.g. a NaN t on one rank only) would unwind that rank while its peers
  // walk into the next collective and hang.
  core::collectiveGuard(comm, "HomogenizationProblem::solve", [&] {
    if (!std::isfinite(t) || !std::isfinite(dt)) {
      throw std::invalid_argument(
          "HomogenizationProblem::solve: t and dt must be finite");
    }
    if (dt < 0.0) {
      throw std::invalid_argument(
          "HomogenizationProblem::solve: dt must not be negative");
    }
    if (mgis_host_only_guard_ && execution_ != ExecutionKind::Host) {
      throw std::invalid_argument(
          "HomogenizationProblem::solve: MGIS constitutive laws are Host-only");
    }
    if (phi_field_.empty()) {
      throw std::logic_error(
          "HomogenizationProblem::solve: phase field has not been set");
    }
    if (!state.hasField(phi_field_)) {
      throw std::out_of_range(
          "HomogenizationProblem::solve: missing phase field '" + phi_field_ +
          "' in FieldState");
    }
    max_iter = solver_params_.getOr<int>("max_iter", kDefaultMaxIter);
    eta_tol = solver_params_.getDoubleOr("eta_tol", kDefaultEtaTol);
    fft_kind = parseFftKind(solver_params_);
  });

  // The cadence and step count must agree on every rank before the run/skip
  // branch: a skipping rank returns without collectives and would hang peers
  // that evaluate.
  const int active_step = trial_ ? trial_->accepted_step_count : step_count_;
  // Explicit coefficients or a supplied slab must take effect even on an
  // otherwise skipped step, including every subsequent Picard sweep.
  const int override_mode = trial_ && trial_->conductivity_override ? 2
                            : trial_ && trial_->has_property_override ? 1 : 0;
  requireCadenceAgreement(comm, "HomogenizationProblem::solve", every_steps_,
                          active_step, override_mode);
  const bool run_now = override_mode != 0 || active_step % every_steps_ == 0;
  if (!trial_) {
    ++step_count_;
  }
  if (!run_now) {
    SolveReport skipped;
    skipped.converged = true;
    skipped.iterations = 0;
    skipped.residual = 0.0;
    skipped.tolerance = eta_tol;
    skipped.failing_problem.clear();
    skipped.metrics.set("skipped", true);
    if (trial_) {
      // An intentional cadence skip keeps the accepted results visible and
      // committable instead of exposing stale or empty pending state.
      trial_->pending_report = skipped;
      trial_->pending_tensor = trial_->accepted_tensor;
      trial_->pending_conductivity_result =
          trial_->accepted_conductivity_result;
      trial_->pending_evaluated = true;
    } else {
      last_report_ = skipped;
    }
    return skipped;
  }

  long band_voxels = 0;
  long fallback_voxels = 0;
  std::optional<homogenization::composite::InterfaceGeometry> elastic_geom;
  if (kind_ == HomogenizationKind::Thermal) {
    // refreshThermalCell stages its own Host copy of the phase field inside
    // mapConductivity; the thermal path needs no solve-local copy.
    refreshThermalCell(state, &band_voxels, &fallback_voxels);
  } else {
    const Field<double>& phi_src = state.current(phi_field_);
    const auto shape = phi_src.shape3();
    Field<double> phi_host("hom_phi_host", shape[0], shape[1], shape[2],
                           FieldResidency::Host);
    phi_host.copyFrom(phi_src);
    homogenization::composite::PhaseFieldMap pf_map(
        grid_, comm, phi_phase0_, phi_phase1_, fft_kind, ExecutionKind::Host);
    elastic_geom.emplace(pf_map.compute(phi_host));
    band_voxels = elastic_geom->band_voxels;
    fallback_voxels = elastic_geom->fallback_voxels;
  }

  SolveReport report;
  report.converged = true;
  report.iterations = 0;
  report.residual = 0.0;
  report.tolerance = eta_tol;
  report.failing_problem.clear();
  report.metrics.set("skipped", false);
  report.metrics.set("bandVoxels", static_cast<int>(band_voxels));
  report.metrics.set("fallbackVoxels", static_cast<int>(fallback_voxels));

  if (kind_ == HomogenizationKind::Thermal) {
    auto result = thermal_cell_->solveConductivityTensor(max_iter, eta_tol);
    const int dim = result.dimension;
    report.converged = result.converged;
    report.iterations = result.iterations;
    report.residual = result.residual;
    report.tolerance = eta_tol;
    report.failing_problem = report.converged ? std::string{} : name_;
    report.metrics.set("iterations", report.iterations);
    report.metrics.set("residual", report.residual);

    std::vector<double> k_eff;
    if (result.values.has_value()) {
      k_eff.assign(result.values->begin(), result.values->end());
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
    }
    if (trial_) {
      trial_->pending_conductivity_result = result;
      trial_->pending_tensor = std::move(k_eff);
    } else {
      last_conductivity_result_ = result;
      last_effective_tensor_ = std::move(k_eff);
    }
  } else {
    if (!has_elastic_phases_) {
      throw std::logic_error(
          "HomogenizationProblem::solve: elastic phases must be set for Elastic homogenization");
    }
    homogenization::composite::LaminateLaw law(*elastic_geom, lambda0_, mu0_, lambda1_,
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
      cell.setAppliedStrain(strain_load);
      const bool ok = cell.solve(max_iter, eta_tol);
      report.converged = report.converged && ok;
      report.iterations = std::max(report.iterations, cell.iterations());
      report.residual = std::max(report.residual, cell.residual());
      for (int i = 0; i < kSymCount; ++i) {
        c_eff[static_cast<std::size_t>(i * kSymCount + j)] =
            cell.meanStress(i);
      }
    }

    report.tolerance = eta_tol;
    report.failing_problem = report.converged ? std::string{} : name_;
    report.metrics.set("C_eff_00", c_eff[0]);
    report.metrics.set("C_eff_11", c_eff[1 * kSymCount + 1]);
    report.metrics.set("C_eff_22", c_eff[2 * kSymCount + 2]);
    report.metrics.set("C_eff_33", c_eff[3 * kSymCount + 3]);
    report.metrics.set("C_eff_44", c_eff[4 * kSymCount + 4]);
    report.metrics.set("C_eff_55", c_eff[5 * kSymCount + 5]);
    report.metrics.set("stiffnessRatio", law.stiffnessRatio());
    report.metrics.set("iterations", report.iterations);
    report.metrics.set("residual", report.residual);
    if (trial_) {
      trial_->pending_tensor = std::move(c_eff);
    } else {
      last_effective_tensor_ = std::move(c_eff);
    }
  }

  if (trial_) {
    trial_->pending_report = report;
    trial_->pending_evaluated = true;
  } else {
    last_report_ = report;
  }
  return report;
}

const std::vector<double>& HomogenizationProblem::lastEffectiveTensor()
    const noexcept {
  return last_effective_tensor_;
}

const std::vector<double>& HomogenizationProblem::trialEffectiveTensor()
    const noexcept {
  return trial_ ? trial_->pending_tensor : last_effective_tensor_;
}

const homogenization::thermal::ConductivityResult&
HomogenizationProblem::acceptedConductivityResult() const {
  if (!last_conductivity_result_.has_value()) {
    throw std::logic_error(
        "HomogenizationProblem: no accepted conductivity result is available");
  }
  return *last_conductivity_result_;
}

const homogenization::thermal::ConductivityResult&
HomogenizationProblem::trialConductivityResult() const {
  const auto& result = trial_ ? trial_->pending_conductivity_result
                              : last_conductivity_result_;
  if (!result.has_value()) {
    throw std::logic_error(
        "HomogenizationProblem: no trial conductivity result is available");
  }
  return *result;
}

}  // namespace alouette
