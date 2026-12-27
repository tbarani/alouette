// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file ThermalRve.h
 * \brief Owning Host thermal RVE trials with explicit MPI isolation.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Collective.h"
#include "alouette/core/FieldState.h"
#include "alouette/problems/HomogenizationProblem.h"
#include "alouette/problems/Problem.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {

/**
 * \brief Coordinate one Host spectral/thermal RVE transaction with rollback staging.
 *
 * The problem objects and accepted FieldState are borrowed and must outlive
 * this coordinator. A separate working FieldState is allocated for each
 * trial. Accepted fields, accepted effective properties, and the accepted
 * report are not published until accept(); discard() restores solver,
 * integrator-history, conductivity, cadence, and clock state for a retry.
 *
 * The ExecutionContext is borrowed, non-null, and used for every collective.
 * It must remain alive until the problems and all their plans/cells are
 * destroyed. This class does not initialize or finalize MPI or Kokkos.
 */
class ThermalRve final {
  template <typename Fn>
  decltype(auto) trialCall(const char* operation, Fn&& fn) {
    requireActive(operation);
    try {
      return std::forward<Fn>(fn)();
    } catch (...) {
      failed_ = true;
      throw;
    }
  }

 public:
  /**
   * \brief Bind an assembled spectral problem, thermal problem, and state.
   * \param evolution Assembled spectral evolution problem.
   * \param homogenization Thermal homogenization problem.
   * \param accepted_state Accepted owning or borrowed Host field state.
   * \param context Explicit caller-owned communicator context.
   */
  ThermalRve(SpectralEvolutionProblem& evolution,
             HomogenizationProblem& homogenization,
             FieldState& accepted_state, ExecutionContext context)
      : evolution_(evolution),
        homogenization_(homogenization),
        accepted_(accepted_state),
        context_(context) {}

  /**
   * \brief Validate isolation and construct persistent solver/map/cell plans.
   *
   * This method is idempotent. It refuses legacy spectral models, mixed
   * owning/borrowed model fields, invalid binding roles or layouts, non-Host
   * execution, non-thermal homogenization, and communicator mismatches before
   * initialization can enter a collective.
   */
  void prepare() {
    if (prepared_) {
      return;
    }
    core::collectiveGuard(context_.mpiComm(),
                          "ThermalRve::prepare validation", [&] {
      if (active_) {
        throw std::logic_error("ThermalRve: cannot prepare during a trial");
      }
      if (!evolution_.usesEquationSystem()) {
        throw std::invalid_argument(
            "ThermalRve: an assembled spectral equation model is required");
      }
      if (evolution_.execution() != ExecutionKind::Host ||
          homogenization_.execution() != ExecutionKind::Host ||
          accepted_.execution() != ExecutionKind::Host ||
          homogenization_.kind() != HomogenizationKind::Thermal) {
        throw std::invalid_argument(
            "ThermalRve: only the Host thermal path is supported");
      }
      evolution_.validateCouplingCommunicator(context_.mpiComm());
      homogenization_.validateCouplingCommunicator(context_.mpiComm());
    });
    validateBindings();
    evolution_.initialize(accepted_);
    homogenization_.initialize(accepted_);
    homogenization_.prepare(accepted_);
    prepared_ = true;
  }

  /**
   * \brief Start a trial from the current accepted state.
   * \param dt Positive finite proposed micro/macro step size.
   */
  void beginTrial(double dt) {
    core::collectiveGuard(context_.mpiComm(),
                          "ThermalRve::beginTrial validation", [&] {
      if (active_) {
        throw std::logic_error("ThermalRve: a trial is already active");
      }
    });
    if (!prepared_) {
      prepare();
    }
    validateBindings();
    bool evolution_started = false;
    try {
      core::collectiveGuard(context_.mpiComm(),
                            "ThermalRve::beginTrial staging", [&] {
        transfer_report_ = {};
        transfer_report_.staged_fields = accepted_.fieldNames().size();
        auto work = cloneAccepted();
        auto backup = cloneFields(evolution_.writes());
        work_ = std::move(work);
        accepted_backup_ = std::move(backup);
      });
      evolution_.beginTrial(*work_, dt);
      evolution_started = true;
      homogenization_.beginTrial(*work_, dt);
    } catch (...) {
      if (evolution_started) {
        evolution_.revert(*work_);
      }
      work_.reset();
      accepted_backup_.reset();
      transfer_report_ = {};
      throw;
    }
    active_ = true;
    failed_ = false;
  }

  /// \return Mutable working state; only valid during an active trial.
  FieldState& trialState() {
    requireActive("trialState");
    return *work_;
  }

  /// \return Read-only working state; only valid during an active trial.
  const FieldState& trialState() const {
    requireActive("trialState");
    return *work_;
  }

  /**
   * \brief Set a uniform frozen temperature when the optional field exists.
   *
   * This is a no-op when `field_name` is absent, matching an equation system
   * without frozen T. The field schema must be consistent across the owning
   * communicator.
   * \param temperature Finite uniform temperature.
   * \param field_name Frozen input field name, `T` by default.
   * \return True when the field was present and updated.
   */
  bool setTrialTemperature(double temperature,
                           const std::string& field_name = "T") {
    return trialCall("setTrialTemperature", [&] {
      const bool present = work_->hasField(field_name);
      core::collectiveGuard(context_.mpiComm(),
                            "ThermalRve::setTrialTemperature", [&] {
        if (!std::isfinite(temperature)) {
          throw std::invalid_argument(
              "ThermalRve: temperature must be finite");
        }
        if (present) {
          auto& field = work_->current(field_name);
          for (int k = 0; k < field.extent(2); ++k) {
            for (int j = 0; j < field.extent(1); ++j) {
              for (int i = 0; i < field.extent(0); ++i) {
                field.host(i, j, k) = temperature;
              }
            }
          }
        }
      });
      return present;
    });
  }

  /**
   * \brief Set micro substeps for the active trial without rebuilding plans.
   * \param nsub Number of internal updates per outer step (`>= 1`).
   */
  void setTrialSubsteps(int nsub) {
    trialCall("setTrialSubsteps",
              [&] { evolution_.setTrialSubsteps(nsub); });
  }

  /**
   * \brief Override phase conductivities for the next trial homogenization.
   * \param prop0 Phase-0 positive finite conductivity.
   * \param prop1 Phase-1 positive finite conductivity.
   */
  void setTrialConductivity(double prop0, double prop1) {
    trialCall("setTrialConductivity",
              [&] { homogenization_.setTrialConductivity(prop0, prop1); });
  }

  /**
   * \brief Supply a caller-mapped Host conductivity field for this trial.
   * \param conductivity Local caller-mapped Host conductivity slab.
   */
  void setTrialConductivity(const Field<double>& conductivity) {
    trialCall("setTrialConductivity",
              [&] { homogenization_.setTrialConductivity(conductivity); });
  }

  /// \return Mutable accepted state between trials, never during a trial.
  FieldState& acceptedState() {
    if (active_) {
      throw std::logic_error(
          "ThermalRve: accepted state is immutable during a trial");
    }
    return accepted_;
  }

  /// \return Read-only accepted state.
  const FieldState& acceptedState() const noexcept { return accepted_; }

  /**
   * \brief Advance the spectral working state without committing it.
   * \param t Trial interval start.
   * \param dt Positive finite trial step.
   * \return The spectral trial report.
   */
  SolveReport advance(double t, double dt) {
    return trialCall("advance", [&] {
      homogenization_.invalidateTrialEvaluation();
      auto report = evolution_.solve(*work_, t, dt);
      if (!report.converged) {
        failed_ = true;
      }
      return report;
    });
  }

  /**
   * \brief Homogenize the spectral working state without committing it.
   * \param t Trial interval start.
   * \param dt Positive finite trial step.
   * \return The pending homogenization report.
   */
  SolveReport homogenize(double t, double dt) {
    return trialCall("homogenize", [&] {
      auto report = homogenization_.solve(*work_, t, dt);
      if (!report.converged) {
        failed_ = true;
      }
      return report;
    });
  }

  /// \brief Publish the working fields and pending homogenization state.
  void accept() {
    requireActive("accept");
    core::collectiveGuard(context_.mpiComm(), "ThermalRve::accept", [&] {
      if (failed_) {
        throw std::logic_error(
            "ThermalRve: discard a failed trial before accepting another");
      }
    });
    try {
      homogenization_.validateTrialCommit();
    } catch (...) {
      failed_ = true;
      throw;
    }
    publishAccepted();
    try {
      evolution_.update(*work_);
      homogenization_.update(*work_);
    } catch (...) {
      failed_ = true;
      restoreAcceptedBackup();
      throw;
    }
    work_.reset();
    accepted_backup_.reset();
    active_ = false;
    failed_ = false;
  }

  /// \brief Discard the working trial and restore the accepted internal state.
  void discard() {
    if (!active_) {
      failed_ = false;
      return;
    }
    evolution_.revert(*work_);
    homogenization_.revert(*work_);
    work_.reset();
    accepted_backup_.reset();
    active_ = false;
    failed_ = false;
  }

  /// \return Accepted micro time, excluding an active trial.
  double acceptedTime() const { return evolution_.acceptedTime(); }

  /// \return Live trial micro time; only valid during an active trial.
  double trialTime() const {
    requireActive("trialTime");
    return evolution_.trialTime();
  }

  /// \return Whether a working trial is active.
  bool trialActive() const noexcept { return active_; }

  /// \return Whether the active trial must be discarded before commit.
  bool trialFailed() const noexcept { return failed_; }

  /// \return Whether persistent plans have been prepared.
  bool prepared() const noexcept { return prepared_; }

  /// \return Pending trial tensor, or the accepted tensor between trials.
  const std::vector<double>& trialEffectiveTensor() const noexcept {
    return homogenization_.trialEffectiveTensor();
  }

  /// \return The last committed effective tensor.
  const std::vector<double>& acceptedEffectiveTensor() const noexcept {
    return homogenization_.lastEffectiveTensor();
  }

  /// \return Accepted typed conductivity result and per-column evidence.
  const homogenization::thermal::ConductivityResult&
  acceptedConductivityResult() const {
    return homogenization_.acceptedConductivityResult();
  }

  /// \return Pending typed conductivity result and per-column evidence.
  const homogenization::thermal::ConductivityResult&
  trialConductivityResult() const {
    return homogenization_.trialConductivityResult();
  }

  /**
   * \brief Count plan-owning solver, phase-map, and thermal-cell constructions.
   * \return Cumulative count; conductivity-only refreshes do not increment it.
   */
  std::size_t planCreationCount() const noexcept {
    return evolution_.solverConstructionCount() +
           homogenization_.phaseMapConstructionCount() +
           homogenization_.thermalCellConstructionCount();
  }

  /// \return The explicit borrowed communicator handle.
  void* mpiComm() const noexcept { return context_.mpiComm(); }

  /// \return False; the caller retains communicator ownership.
  bool ownsMpiComm() const noexcept { return context_.ownsMpiComm(); }

  /// \return The explicit execution context.
  const ExecutionContext& executionContext() const noexcept { return context_; }

  /// \return Collective FIELD-1 validation accounting for the current bindings.
  const FieldBindingReport& bindingReport() const noexcept {
    return binding_report_;
  }

  /**
   * \return Coordinator Host staging copies for the latest trial.
   *
   * These counts include rollback snapshots and publication, not FFT or MPI
   * traffic. A borrowed RVE trial is explicitly staged, not zero-copy.
   */
  const FieldBindingReport& transferReport() const noexcept {
    return transfer_report_;
  }

 private:
  void recordCopy(const Field<double>& field) const {
    ++transfer_report_.copy_calls;
    transfer_report_.bytes_staged += field.size() * sizeof(double);
  }

  void validateBindings() {
    std::vector<std::string> names;
    std::size_t borrowed_count = 0;
    std::vector<FieldBinding> bindings;
    core::collectiveGuard(context_.mpiComm(),
                          "ThermalRve::binding validation", [&] {
      names = evolution_.reads();
      for (const auto& name : names) {
        if (accepted_.hasField(name) && accepted_.isBorrowed(name)) {
          ++borrowed_count;
        }
      }
      for (const auto& name : names) {
        if (!accepted_.hasField(name)) {
          throw std::out_of_range(
              "ThermalRve: model field missing from accepted state");
        }
      }
      if (borrowed_count != 0 && borrowed_count != names.size()) {
        throw std::invalid_argument(
            "ThermalRve: mixed owning and borrowed model fields are unsupported");
      }
      if (borrowed_count != 0) {
        const auto* model = evolution_.spectralModel();
        if (model == nullptr) {
          throw std::logic_error(
              "ThermalRve: borrowed fields require an assembled model");
        }
        bindings.reserve(names.size());
        for (std::size_t slot = 0; slot < names.size(); ++slot) {
          auto binding = accepted_.binding(names[slot]);
          binding.name = model->fieldName(static_cast<int>(slot));
          bindings.push_back(std::move(binding));
        }
      }
    });
    // Reduce ownership before branching. If any rank is borrowed, every rank
    // enters the validator; mixed modes fail uniformly on owning ranks, which
    // have no external bindings.
    const std::string not_all_owning = core::collectiveFailure(
        borrowed_count == 0,
        "ThermalRve: mixed owning and borrowed model fields are unsupported",
        context_.mpiComm());
    if (not_all_owning.empty()) {
      binding_report_ = {};
      return;
    }
    const auto& g = accepted_.geometry();
    binding_report_ = validateSpectralBindings(
        evolution_.spectralModel()->resolvedSystem(), accepted_.localShape(),
        {g.ox0, g.oy0, g.oz0}, bindings, context_.mpiComm());
  }

  void requireActive(const char* operation) const {
    if (!active_ || !work_) {
      throw std::logic_error(std::string("ThermalRve::") + operation +
                             ": no active trial");
    }
  }

  void validatePublication() const {
    core::collectiveGuard(context_.mpiComm(),
                          "ThermalRve::accept validation", [&] {
      if (!work_ || !accepted_backup_) {
        throw std::logic_error("ThermalRve: missing trial publication state");
      }
      for (const auto& name : evolution_.writes()) {
        if (!accepted_.hasField(name) || !work_->hasField(name) ||
            !accepted_backup_->hasField(name)) {
          throw std::invalid_argument(
              "ThermalRve: evolved field missing at publication");
        }
        const auto& source = work_->current(name);
        const auto& destination = accepted_.current(name);
        if (source.shape3() != destination.shape3() ||
            destination.residency() != FieldResidency::Host ||
            !destination.writable()) {
          throw std::invalid_argument(
              "ThermalRve: incompatible evolved publication buffer");
        }
        if (accepted_.hasHistory(name)) {
          const auto& previous = accepted_.previous(name);
          if (previous.shape3() != source.shape3() || !previous.writable()) {
            throw std::invalid_argument(
                "ThermalRve: incompatible evolved history buffer");
          }
        }
      }
    });
  }

  void restoreAcceptedBackup() {
    core::collectiveGuard(context_.mpiComm(),
                          "ThermalRve::accept rollback", [&] {
      for (const auto& name : evolution_.writes()) {
        accepted_.current(name).copyFrom(accepted_backup_->current(name));
        recordCopy(accepted_.current(name));
        if (accepted_.hasHistory(name)) {
          accepted_.previous(name).copyFrom(
              accepted_backup_->previous(name));
          recordCopy(accepted_.previous(name));
        }
      }
    });
  }

  void publishAccepted() {
    try {
      validateBindings();
      validatePublication();
    } catch (...) {
      failed_ = true;
      throw;
    }
    try {
      core::collectiveGuard(context_.mpiComm(),
                            "ThermalRve::accept publication", [&] {
        for (const auto& name : evolution_.writes()) {
          accepted_.current(name).copyFrom(work_->current(name));
          recordCopy(accepted_.current(name));
          if (accepted_.hasHistory(name)) {
            accepted_.previous(name).copyFrom(accepted_.current(name));
            recordCopy(accepted_.previous(name));
          }
        }
      });
    } catch (...) {
      failed_ = true;
      restoreAcceptedBackup();
      throw;
    }
  }

  std::unique_ptr<FieldState> cloneAccepted() const {
    return cloneFields(accepted_.fieldNames());
  }

  std::unique_ptr<FieldState> cloneFields(
      const std::vector<std::string>& names) const {
    const auto& g = accepted_.geometry();
    if (g.cell_centered || g.x_origin != 0.0 || g.y_origin != 0.0 ||
        g.z_origin != 0.0) {
      throw std::invalid_argument(
          "ThermalRve: only periodic spectral Host states are supported");
    }
    const SpectralGrid grid(g.nx, g.ny, g.nz, g.lx, g.ly, g.lz, g.ox0,
                            g.oy0, g.oz0);
    auto work = std::make_unique<FieldState>(
        grid, ExecutionKind::Host, g.local_nx, g.local_ny, g.local_nz, g.ox0,
        g.oy0, g.oz0);
    for (const auto& name : names) {
      work->addField(name, accepted_.hasHistory(name));
      work->current(name).copyFrom(accepted_.current(name));
      recordCopy(work->current(name));
      if (accepted_.hasHistory(name)) {
        work->previous(name).copyFrom(accepted_.previous(name));
        recordCopy(work->previous(name));
      }
    }
    return work;
  }

  SpectralEvolutionProblem& evolution_;
  HomogenizationProblem& homogenization_;
  FieldState& accepted_;
  ExecutionContext context_;
  std::unique_ptr<FieldState> work_;
  std::unique_ptr<FieldState> accepted_backup_;
  FieldBindingReport binding_report_{};
  mutable FieldBindingReport transfer_report_{};
  bool prepared_{false};
  bool active_{false};
  bool failed_{false};
};

}  // namespace alouette
