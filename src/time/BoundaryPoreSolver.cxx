// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryPoreSolver.cxx
 * \brief BoundaryPoreSolver: lifecycle, state management, and dispatch.
 * \author Tommaso Barani
 */
#include "alouette/time/BoundaryPoreSolver.h"

#include "alouette/core/Collective.h"
#include "../core/MpiComm.h"
#include "alouette/core/Runtime.h"
#include "pore_test6_generated.h"
#ifdef ALOUETTE_HAVE_GPU
#include "DeviceBoundaryPore.h"
#endif

#include <algorithm>
#include <cmath>
#include <mpi.h>
#include <stdexcept>
#include <string>

namespace alouette {
namespace time {
namespace {

using thermal::BoundaryData;
using thermal::FaceKind;

ExecutionKind resolve_execution(const core::BoundaryGrid& g, ExecutionKind execution,
                                DeviceTransport transport, BoundaryPoreScheme scheme) {
  const int packed[4] = {static_cast<int>(execution), static_cast<int>(transport),
                         -static_cast<int>(execution), -static_cast<int>(transport)};
  int reduced[4] = {0, 0, 0, 0};
  const auto comm = core::to_mpi_comm(g.communicator());  // Opaque MPI handle value.
  MPI_Allreduce(packed, reduced, 4, MPI_INT, MPI_MIN, comm);
  if (reduced[0] != -reduced[2]) {
    throw std::invalid_argument("BoundaryPoreSolver: backends differ across ranks");
  }
  if (reduced[1] != -reduced[3]) {
    throw std::invalid_argument("BoundaryPoreSolver: device transports differ across ranks");
  }
  if (transport != DeviceTransport::Staged && transport != DeviceTransport::Aware)
    throw std::invalid_argument("BoundaryPoreSolver: unknown device transport");
  if (execution == ExecutionKind::Host) {
    if (transport != DeviceTransport::Staged)
      throw std::invalid_argument("BoundaryPoreSolver: device transport requires Device execution");
    return execution;
  }
  if (execution != ExecutionKind::Cuda)
    throw std::invalid_argument("BoundaryPoreSolver: unknown execution backend");
  if (!cuda_execution_compiled())
    throw std::invalid_argument("BoundaryPoreSolver: CUDA requires ALOUETTE_WITH_GPU=ON");
  core::collective_guard(g.communicator(), "BoundaryPoreSolver: CUDA", [&] {
    if (scheme != BoundaryPoreScheme::JointTest6)
      throw std::invalid_argument("only JointTest6 supports CUDA");
    if (g.size() > 1 && !Runtime::cuda_configured())
      throw std::invalid_argument("multi-rank CUDA requires explicit Runtime::configure_cuda before init");
  });
  return execution;
}

Field<double> accepted_field(const core::BoundaryGrid& g, const char* name, ExecutionKind exec) {
  const auto residency = exec == ExecutionKind::Cuda ? FieldResidency::Cuda : FieldResidency::Host;
  return Field<double>(name, g.nx(), g.local_ny(), 1, residency);
}

}  // namespace

/// \cond INTERNAL
struct BoundaryPoreSolver::HostWorkspace {
  std::unique_ptr<thermal::BoundaryConduction> joint_heat;
  std::unique_ptr<LaggedWorkspace, void (*)(LaggedWorkspace*)> lagged{
      nullptr, &BoundaryPoreSolver::destroy_lagged};
  std::unique_ptr<HostJointWorkspace, void (*)(HostJointWorkspace*)> joint{
      nullptr, &BoundaryPoreSolver::destroy_joint};
};
/// \endcond

BoundaryPoreSolver::BoundaryPoreSolver(core::BoundaryGrid grid,
                                       const PoreMigration& model,
                                       BoundaryPoreStepParams step, ExecutionKind execution,
                                       DeviceTransport transport)
    : grid_(std::move(grid)),
      model_(model),
      step_(step),
      execution_(resolve_execution(grid_, execution, transport, step.scheme)),
      transport_(transport),
      phi_(accepted_field(grid_, "bc_phi", execution_)),
      T_(accepted_field(grid_, "bc_T", execution_)),
      psi_(accepted_field(grid_, "bc_psi", execution_)),
      rho_(accepted_field(grid_, "bc_rho", execution_)),
      phi_old_(accepted_field(grid_, "bc_phi_old", execution_)),
      T_old_(accepted_field(grid_, "bc_T_old", execution_)),
      psi_old_(accepted_field(grid_, "bc_psi_old", execution_)) {
  const bool invalid = !std::isfinite(step_.dt) || step_.dt <= 0.0 || step_.max_iter < 1 ||
      !std::isfinite(step_.rtol) || step_.rtol < 0.0 ||
      !std::isfinite(step_.atol) || step_.atol <= 0.0 ||
      !std::isfinite(step_.stabilization) || step_.stabilization < 0.0 ||
      !std::isfinite(step_.t_bottom) || !std::isfinite(step_.t_top) ||
      step_.t_bottom <= 0.0 || step_.t_top <= 0.0;
  const std::string refusal = core::collective_failure(
      !invalid,
      "BoundaryPoreSolver: invalid step parameters (need finite positive dt, "
      "t_bottom, t_top and atol, max_iter >= 1, finite rtol and stabilization >= 0)",
      grid_.communicator());
  if (!refusal.empty()) throw std::invalid_argument(refusal);

  constexpr int kControlCount = 7;
  const double controls[kControlCount] = {
      step_.dt, static_cast<double>(step_.max_iter), step_.rtol, step_.atol,
      step_.stabilization, step_.t_bottom, step_.t_top};
  double packed_controls[2 * kControlCount];
  for (int k = 0; k < kControlCount; ++k) {
    packed_controls[k] = controls[k];
    packed_controls[kControlCount + k] = -controls[k];
  }
  double reduced_controls[2 * kControlCount]{};
  MPI_Comm comm = core::to_mpi_comm(grid_.communicator());
  MPI_Allreduce(packed_controls, reduced_controls, 2 * kControlCount, MPI_DOUBLE, MPI_MIN, comm);
  for (int k = 0; k < kControlCount; ++k) {
    if (reduced_controls[k] != -reduced_controls[kControlCount + k]) {
      throw std::invalid_argument("BoundaryPoreSolver: step parameters differ across ranks");
    }
  }

  const bool joint = step_.scheme == BoundaryPoreScheme::JointTest6;
  const bool valid_scheme = joint || step_.scheme == BoundaryPoreScheme::LaggedV1;
  const bool valid_potential_theta =
      step_.potential_theta == PotentialTheta::Lagged ||
      step_.potential_theta == PotentialTheta::Trial;
  const bool joint_finite =
      std::isfinite(step_.newton_rtol) && std::isfinite(step_.newton_atol) &&
      std::isfinite(step_.krylov_rtol) && std::isfinite(step_.schur_rtol);
  const bool joint_ok = valid_scheme && valid_potential_theta && joint_finite && (!joint ||
      (step_.newton_max_iter >= 1 && step_.newton_rtol >= 0 &&
       step_.newton_atol > 0 &&
       step_.krylov_max_iter >= 1 && step_.krylov_restart >= 1 &&
       step_.krylov_rtol > 0 && step_.krylov_rtol < 1 &&
       step_.line_search_max_backtracks >= 0 && step_.stabilization == 0 &&
       step_.schur_max_iter >= 1 &&
       step_.schur_rtol > 0 && step_.schur_rtol < 1 &&
       (step_.schur_pc == SchurPreconditioner::Jacobi ||
        step_.schur_pc == SchurPreconditioner::Spectral) &&
       model_.params().q_order == 5));
  const auto joint_refusal = core::collective_failure(joint_ok,
      "BoundaryPoreSolver: invalid joint controls/scheme (test6 needs q=5, stabilization=0)",
      grid_.communicator());
  if (!joint_refusal.empty()) throw std::invalid_argument(joint_refusal);

  constexpr int kJointControlCount = 13;
  const double joint_controls[kJointControlCount] = {
      static_cast<double>(step_.scheme), static_cast<double>(step_.newton_max_iter),
      step_.newton_rtol, step_.newton_atol, static_cast<double>(step_.krylov_max_iter),
      static_cast<double>(step_.krylov_restart), step_.krylov_rtol,
      static_cast<double>(step_.line_search_max_backtracks),
      static_cast<double>(step_.schur_max_iter), step_.schur_rtol,
      static_cast<double>(step_.schur_pc),
      step_.fgmres_cgs2 ? 1.0 : 0.0,
      static_cast<double>(step_.potential_theta)};
  double packed_joint[2 * kJointControlCount];
  for (int k = 0; k < kJointControlCount; ++k) {
    packed_joint[k] = joint_controls[k];
    packed_joint[kJointControlCount + k] = -joint_controls[k];
  }
  double reduced_joint[2 * kJointControlCount]{};
  MPI_Allreduce(packed_joint, reduced_joint, 2 * kJointControlCount, MPI_DOUBLE, MPI_MIN, comm);
  for (int k = 0; k < kJointControlCount; ++k) {
    if (reduced_joint[k] != -reduced_joint[kJointControlCount + k]) {
      throw std::invalid_argument("BoundaryPoreSolver: joint controls differ across ranks");
    }
  }

#ifdef ALOUETTE_HAVE_GPU
  if (execution_ == ExecutionKind::Cuda) {
    cuda_ = std::make_unique<detail::DeviceBoundaryPore>(*this);
    for (auto* f : {&phi_, &psi_, &rho_, &phi_old_, &psi_old_}) detail::FieldOps::fill(*f, 0.0);
    detail::FieldOps::fill(T_, step_.t_bottom);
    detail::FieldOps::fill(T_old_, step_.t_bottom);
    profile_.heat_setup_count = 1;
    return;
  }
#endif
  host_ = std::make_unique<HostWorkspace>();
  if (joint) {
    BoundaryData faces;
    faces.y_faces = FaceKind::Dirichlet;
    faces.bottom = step_.t_bottom;
    faces.top = step_.t_top;
    host_->joint_heat = std::make_unique<thermal::BoundaryConduction>(grid_, faces);
    profile_.heat_setup_count = 1;
  }
  for (std::size_t c = 0; c < phi_.size(); ++c) {
    phi_.host_data()[c] = 0.0;
    T_.host_data()[c] = step_.t_bottom;
    psi_.host_data()[c] = 0.0;
    rho_.host_data()[c] = 0.0;
    phi_old_.host_data()[c] = 0.0;
    T_old_.host_data()[c] = step_.t_bottom;
    psi_old_.host_data()[c] = 0.0;
  }
}

BoundaryPoreSolver::~BoundaryPoreSolver() = default;
BoundaryPoreSolver::BoundaryPoreSolver(BoundaryPoreSolver&&) noexcept = default;

thermal::BoundaryConduction& BoundaryPoreSolver::joint_heat() {
  if (!host_ || !host_->joint_heat) {
    throw std::logic_error("JointTest6: the persistent heat solver was not constructed");
  }
  return *host_->joint_heat;
}

BoundaryPoreSolver::LaggedWorkspace* BoundaryPoreSolver::lagged_workspace() const noexcept {
  return host_ ? host_->lagged.get() : nullptr;
}

void BoundaryPoreSolver::set_lagged_workspace(
    std::unique_ptr<LaggedWorkspace, void (*)(LaggedWorkspace*)> ws) {
  if (!host_) host_ = std::make_unique<HostWorkspace>();
  host_->lagged = std::move(ws);
}

BoundaryPoreSolver::HostJointWorkspace* BoundaryPoreSolver::joint_workspace() const noexcept {
  return host_ ? host_->joint.get() : nullptr;
}

void BoundaryPoreSolver::set_joint_workspace(
    std::unique_ptr<HostJointWorkspace, void (*)(HostJointWorkspace*)> ws) {
  if (!host_) host_ = std::make_unique<HostWorkspace>();
  host_->joint = std::move(ws);
}

BoundaryPoreInitialHeat BoundaryPoreSolver::prepare_initial_heat() {
  const auto why = core::collective_failure(time_ == 0 && step_.scheme == BoundaryPoreScheme::JointTest6,
      "prepare_heat requires JointTest6 at time zero; never repeat on restart", grid_.communicator());
  if (!why.empty()) throw std::invalid_argument(why);
#ifdef ALOUETTE_HAVE_GPU
  if (cuda_) return cuda_->prepare(*this);
#endif
  auto& heat = joint_heat();
  Field<double> k("prepare_k", grid_.nx(), grid_.local_ny());
  Field<double> zero("prepare_zero", grid_.nx(), grid_.local_ny());
  core::collective_guard(grid_.communicator(), "fixed-phase conductivity", [&] {
    for (std::size_t c = 0; c < k.size(); ++c) {
      k.host_data()[c] = model_.conductivity(phi_.host_data()[c]);
      zero.host_data()[c] = 0.0;
    }
  });
  heat.set_conductivity(k);
  heat.set_source(zero);
  heat.solve(step_.max_iter, step_.rtol, step_.atol);
  const auto& heated = heat.temperature();
  const std::string t_why = validate_field(heated, true, "prepared temperature");
  if (!t_why.empty()) throw std::runtime_error("BoundaryPoreSolver: " + t_why);

  Field<double> new_psi("prepare_psi", grid_.nx(), grid_.local_ny());
  Field<double> new_rho("prepare_rho", grid_.nx(), grid_.local_ny());
  core::collective_guard(grid_.communicator(), "fixed-phase potential update", [&] {
    for (std::size_t c = 0; c < k.size(); ++c) {
      new_psi.host_data()[c] = model_.psi_eq(heated.host_data()[c]);
      new_rho.host_data()[c] = reconstruct_rho(phi_.host_data()[c], new_psi.host_data()[c],
                                               heated.host_data()[c]);
    }
  });
  const std::string psi_why = validate_field(new_psi, false, "prepared psi");
  if (!psi_why.empty()) throw std::runtime_error("BoundaryPoreSolver: " + psi_why);
  const std::string rho_why = validate_field(new_rho, false, "prepared rho");
  if (!rho_why.empty()) throw std::runtime_error("BoundaryPoreSolver: " + rho_why);
  const BoundaryPoreInitialHeat report{heat.iterations(), heat.residual(),
                                      heat.boundary_heat_out(0), heat.boundary_heat_out(1)};
  T_.copy_from(heated);
  psi_.copy_from(new_psi);
  psi_old_.copy_from(new_psi);
  rho_.copy_from(new_rho);
  return report;
}

std::array<double, 4> BoundaryPoreSolver::pore_moments() const {
#ifdef ALOUETTE_HAVE_GPU
  if (cuda_) return detail::DeviceBoundaryPore::moments(*this);
#endif
  std::array<double, 4> local{}, global{};
  for (int j = 0; j < grid_.local_ny(); ++j)
    for (int i = 0; i < grid_.nx(); ++i) {
      const double f = phi_.host(i, j);
      const double w = std::max(0.5 - f, 0.0);
      local[0] += w;
      local[1] += w * grid_.x_center(i);
      local[2] += w * grid_.y_center(grid_.local_y0() + j);
      if (f < 0.5) local[3] += grid_.cell_measure();
    }
  const auto comm = core::to_mpi_comm(grid_.communicator());  // Opaque handle.
  MPI_Allreduce(local.data(), global.data(), 4, MPI_DOUBLE, MPI_SUM, comm);
  return global;
}

std::string BoundaryPoreSolver::validate_field(const Field<double>& f,
                                               bool require_positive,
                                               const char* name) const {
  const auto want = phi_.shape3();
  bool ok = (f.shape3() == want);
  std::string why;
  if (!ok) {
    why = std::string(name) + " has wrong local slab shape";
  } else if (f.residency() != FieldResidency::Host) {
    ok = false;
    why = std::string(name) + " must be a Host input slab";
  } else {
    const double* v = f.host_data();
    for (std::size_t c = 0; c < f.size(); ++c) {
      if (!std::isfinite(v[c]) || (require_positive && v[c] <= 0.0)) {
        ok = false;
        why = std::string(name) + " must be finite" +
              (require_positive ? " and positive" : "") + " at every cell";
        break;
      }
    }
  }
  return core::collective_failure(ok, why, grid_.communicator());
}

void BoundaryPoreSolver::set_initial_state(const Field<double>& phi,
                                           const Field<double>& T,
                                           const Field<double>& psi) {
  for (const auto& item : {std::pair{&phi, "phi"}, std::pair{&psi, "psi"}}) {
    const std::string refusal = validate_field(*item.first, false, item.second);
    if (!refusal.empty()) throw std::invalid_argument("BoundaryPoreSolver: " + refusal);
  }
  const std::string refusal = validate_field(T, true, "T");
  if (!refusal.empty()) throw std::invalid_argument("BoundaryPoreSolver: " + refusal);
  Field<double> rho("rho_initial", grid_.nx(), grid_.local_ny());
  for (std::size_t c = 0; c < rho.size(); ++c) {
    rho.host_data()[c] = reconstruct_rho(phi.host_data()[c], psi.host_data()[c],
                                         T.host_data()[c]);
  }
  const std::string rho_refusal = validate_field(rho, false, "reconstructed rho");
  if (!rho_refusal.empty()) throw std::invalid_argument("BoundaryPoreSolver: " + rho_refusal);
#ifdef ALOUETTE_HAVE_GPU
  if (cuda_) {
    BoundaryPoreState state(grid_);
    state.phi.copy_from(phi);
    state.temperature.copy_from(T);
    state.psi.copy_from(psi);
    state.phi_history.copy_from(phi);
    state.temperature_history.copy_from(T);
    state.psi_history.copy_from(psi);
    cuda_->import_state(*this, state);
    return;
  }
#endif
  phi_.copy_from(phi);
  T_.copy_from(T);
  psi_.copy_from(psi);
  phi_old_.copy_from(phi);
  T_old_.copy_from(T);
  psi_old_.copy_from(psi);
  rho_.copy_from(rho);
  time_ = 0.0;
}

void BoundaryPoreSolver::set_dt(double dt) {
  bool ok = std::isfinite(dt) && dt > 0.0;
  std::string refusal =
      core::collective_failure(ok, "dt must be positive and finite", grid_.communicator());
  if (!refusal.empty()) throw std::invalid_argument("BoundaryPoreSolver: " + refusal);
  const double packed[2] = {dt, -dt};
  double reduced[2] = {0.0, 0.0};
  MPI_Comm comm = core::to_mpi_comm(grid_.communicator());
  MPI_Allreduce(packed, reduced, 2, MPI_DOUBLE, MPI_MIN, comm);
  refusal = core::collective_failure(reduced[0] == -reduced[1], "dt differs across ranks",
                                     grid_.communicator());
  if (!refusal.empty()) throw std::invalid_argument("BoundaryPoreSolver: " + refusal);
  step_.dt = dt;
}

BoundaryPoreState BoundaryPoreSolver::snapshot() const {
  BoundaryPoreState state(grid_);
#ifdef ALOUETTE_HAVE_GPU
  if (cuda_) {
    state.phi.copy_from(phi_);
    state.temperature.copy_from(T_);
    state.psi.copy_from(psi_);
    state.rho.copy_from(rho_);
    state.phi_history.copy_from(phi_old_);
    state.temperature_history.copy_from(T_old_);
    state.psi_history.copy_from(psi_old_);
    state.time = time_;
    return state;
  }
#endif
  state.phi.copy_from(phi_);
  state.temperature.copy_from(T_);
  state.psi.copy_from(psi_);
  state.rho.copy_from(rho_);
  state.phi_history.copy_from(phi_old_);
  state.temperature_history.copy_from(T_old_);
  state.psi_history.copy_from(psi_old_);
  state.time = time_;
  return state;
}

void BoundaryPoreSolver::restore_state(const BoundaryPoreState& state) {
  const auto want = phi_.shape3();
  bool ok = state.time >= 0.0 && std::isfinite(state.time);
  std::string why = ok ? "" : "state time must be finite and non-negative";
  const Field<double>* fields[6] = {&state.phi, &state.temperature, &state.psi,
                                    &state.phi_history,
                                    &state.temperature_history, &state.psi_history};
  const char* names[6] = {"phi", "temperature", "psi", "phi history",
                           "temperature history", "psi history"};
  const bool positive[6] = {false, true, false, false, true, false};
  for (int f = 0; f < 6 && ok; ++f) {
    if (fields[f]->shape3() != want || fields[f]->residency() != FieldResidency::Host) {
      ok = false;
      why = std::string(names[f]) + " requires a Host slab with the local shape";
      break;
    }
    const double* v = fields[f]->host_data();
    for (std::size_t c = 0; c < fields[f]->size(); ++c) {
      if (!std::isfinite(v[c]) || (positive[f] && v[c] <= 0.0)) {
        ok = false;
        why = std::string(names[f]) + " must be finite" +
              (positive[f] ? " and positive" : "") + " at every cell";
        break;
      }
    }
  }
  const std::string refusal =
      core::collective_failure(ok, why, grid_.communicator());
  if (!refusal.empty()) throw std::invalid_argument("BoundaryPoreSolver: " + refusal);
  const double packed_time[2] = {state.time, -state.time};
  double reduced_time[2] = {0.0, 0.0};
  MPI_Comm comm = core::to_mpi_comm(grid_.communicator());
  MPI_Allreduce(packed_time, reduced_time, 2, MPI_DOUBLE, MPI_MIN, comm);
  if (reduced_time[0] != -reduced_time[1]) {
    throw std::invalid_argument("BoundaryPoreSolver: restored time differs across ranks");
  }
  Field<double> rho("rho_restored", grid_.nx(), grid_.local_ny());
  for (std::size_t c = 0; c < rho.size(); ++c) {
    rho.host_data()[c] = reconstruct_rho(state.phi.host_data()[c], state.psi.host_data()[c],
                                         state.temperature.host_data()[c]);
  }
  const std::string rho_refusal = validate_field(rho, false, "reconstructed rho");
  if (!rho_refusal.empty()) throw std::invalid_argument("BoundaryPoreSolver: " + rho_refusal);
#ifdef ALOUETTE_HAVE_GPU
  if (cuda_) {
    cuda_->import_state(*this, state);
    return;
  }
#endif
  phi_.copy_from(state.phi);
  T_.copy_from(state.temperature);
  psi_.copy_from(state.psi);
  phi_old_.copy_from(state.phi_history);
  T_old_.copy_from(state.temperature_history);
  psi_old_.copy_from(state.psi_history);
  time_ = state.time;
  rho_.copy_from(rho);
}

void BoundaryPoreSolver::step() {
#ifdef ALOUETTE_HAVE_GPU
  if (cuda_) {
    cuda_->step(*this);
    return;
  }
#endif
  if (step_.scheme == BoundaryPoreScheme::JointTest6) {
    step_joint_test6();
    return;
  }
  step_lagged_v1();
}

double BoundaryPoreSolver::reconstruct_rho(double phi, double psi, double T) const {
  if (step_.scheme == BoundaryPoreScheme::JointTest6)
    return test6_generated::evaluate(phi, psi, T, model_).rho;
  return model_.rho_of(phi, psi, T);
}

}  // namespace time
}  // namespace alouette
