// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryPoreJointStep.cxx
 * \brief Transactional joint test6 Newton/FGMRES, steady heat and raw-rho schedule.
 * \author Tommaso Barani
 */
#include "alouette/time/BoundaryPoreSolver.h"

#include "alouette/core/FlexibleGmres.h"
#include "../core/MpiComm.h"
#include "alouette/core/NewtonKrylov.h"
#include "alouette/time/JointPoreOperator.h"
#include "pore_test6_generated.h"

#include <algorithm>
#include <cmath>
#include <mpi.h>
#include <stdexcept>

namespace alouette::time {
namespace {

constexpr double kArmijo = 1e-4;

/// Add one accepted step's local diagnostics to the cumulative profile.
void merge_profile(BoundaryPoreProfile& dst, const BoundaryPoreProfile& src) {
  dst.steps += src.steps;
  dst.step_total += src.step_total;
  dst.entry += src.entry;
  dst.initial_residual += src.initial_residual;
  dst.linearize += src.linearize;
  dst.krylov += src.krylov;
  dst.line_search += src.line_search;
  dst.heat += src.heat;
  dst.reconstruction += src.reconstruction;
  dst.budgets += src.budgets;
  dst.commit += src.commit;
  dst.newton_iterations += src.newton_iterations;
  dst.krylov_iterations += src.krylov_iterations;
  dst.residual_evaluations += src.residual_evaluations;
  dst.jacobian_actions += src.jacobian_actions;
  dst.preconditioner_applications += src.preconditioner_applications;
  dst.schur_iterations += src.schur_iterations;
  dst.schur_cap_hits += src.schur_cap_hits;
  dst.heat_iterations += src.heat_iterations;
  dst.heat_setup_count += src.heat_setup_count;
  dst.line_search_evaluations += src.line_search_evaluations;
  dst.halo_exchanges += src.halo_exchanges;
  dst.fgmres_restarts += src.fgmres_restarts;
  dst.fgmres_true_residual_checks += src.fgmres_true_residual_checks;
}

}  // namespace

/// \cond INTERNAL
struct BoundaryPoreSolver::HostJointWorkspace {
  JointPoreOperator op;
  core::FlexibleGmresWorkspace gmres_ws;
  core::KrylovVector increment;
  core::KrylovVector residual;
  core::KrylovVector rhs;
  core::KrylovVector correction;
  core::KrylovVector trial;
  core::KrylovVector candidate_residual;
  Field<double> trial_phi;
  Field<double> trial_psi;
  Field<double> joint_k;
  Field<double> joint_latent;
  Field<double> trial_rho;

  HostJointWorkspace(const core::BoundaryGrid& grid, const PoreMigration& model,
                     const BoundaryPoreStepParams& step)
      : op(grid, model, step),
        increment(2 * static_cast<std::size_t>(grid.nx()) * grid.local_ny(), 0.0),
        residual(2 * static_cast<std::size_t>(grid.nx()) * grid.local_ny()),
        rhs(2 * static_cast<std::size_t>(grid.nx()) * grid.local_ny()),
        correction(2 * static_cast<std::size_t>(grid.nx()) * grid.local_ny()),
        trial(2 * static_cast<std::size_t>(grid.nx()) * grid.local_ny()),
        candidate_residual(2 * static_cast<std::size_t>(grid.nx()) * grid.local_ny()),
        trial_phi("joint_phi", grid.nx(), grid.local_ny()),
        trial_psi("joint_psi", grid.nx(), grid.local_ny()),
        joint_k("joint_k", grid.nx(), grid.local_ny()),
        joint_latent("joint_latent", grid.nx(), grid.local_ny()),
        trial_rho("joint_rho", grid.nx(), grid.local_ny()) {}
};
/// \endcond

void BoundaryPoreSolver::destroy_joint(HostJointWorkspace* p) {
  delete p;
}

void BoundaryPoreSolver::step_joint_test6() {
  const double t_step0 = MPI_Wtime();
  HostJointWorkspace* ws = joint_workspace();
  if (ws == nullptr) {
    auto created = std::unique_ptr<HostJointWorkspace, void (*)(HostJointWorkspace*)>(
        new HostJointWorkspace(grid_, model_, step_), &BoundaryPoreSolver::destroy_joint);
    ws = created.get();
    set_joint_workspace(std::move(created));
  }

  BoundaryPoreProfile p;
  double t0 = MPI_Wtime();
  auto& op = ws->op;
  op.begin(phi_, psi_, T_, T_old_, step_.dt);
  std::fill(ws->increment.begin(), ws->increment.end(), 0.0);
  p.entry = MPI_Wtime() - t0;

  const std::size_t n = phi_.size();
  core::FlexibleGmresStats gmres_total;
  core::NewtonKrylovParams nk_params;
  nk_params.max_iter = step_.newton_max_iter;
  nk_params.rtol = step_.newton_rtol;
  nk_params.atol = step_.newton_atol;
  nk_params.line_search_max_backtracks = step_.line_search_max_backtracks;
  nk_params.armijo_c1 = kArmijo;
  nk_params.label = "JointTest6";

  core::NewtonKrylovWorkspace<core::KrylovVector> nk_ws{
      &ws->residual, &ws->rhs, &ws->correction, &ws->trial, &ws->candidate_residual};

  core::NewtonKrylovCallbacks callbacks{
      [&](const core::KrylovVector& u, core::KrylovVector& out) { op.residual(u, out); },
      [&](const core::KrylovVector& u) { op.linearize(u); },
      [&](const core::KrylovVector& v, core::KrylovVector& out) { op.jacobian(v, out); },
      [&](const core::KrylovVector& v, core::KrylovVector& out) { op.precondition(v, out); },
      [&](const core::KrylovVector& r) { return op.norms(r); },
      [&](const auto& jac, const auto& prec, const core::KrylovVector& rhs,
          core::KrylovVector& corr) {
        core::FlexibleGmresStats gmres_stats;
        const int iters = core::flexible_gmres(
            jac, prec, rhs, corr, grid_.communicator(),
            {step_.krylov_restart, step_.krylov_max_iter, step_.krylov_rtol, step_.fgmres_cgs2},
            &gmres_stats, &ws->gmres_ws);
        gmres_total.restarts += gmres_stats.restarts;
        gmres_total.true_residual_checks += gmres_stats.true_residual_checks;
        return iters;
      },
      [&](core::KrylovVector& y, double alpha, const core::KrylovVector& x) {
        const std::size_t m = y.size();
        for (std::size_t c = 0; c < m; ++c) y[c] += alpha * x[c];
      },
      [&](const core::KrylovVector& src, core::KrylovVector& dst) {
        dst.resize(src.size());
        std::copy(src.begin(), src.end(), dst.begin());
      }};

  const core::NewtonKrylovStats nk_stats =
      core::newton_krylov_solve(nk_params, ws->increment, nk_ws, callbacks);
  p.initial_residual = nk_stats.initial_residual_time;
  p.linearize = nk_stats.linearize_time;
  p.krylov = nk_stats.krylov_time;
  p.line_search = nk_stats.line_search_time;
  const int newton = nk_stats.newton_iterations;
  const int krylov = nk_stats.krylov_iterations;
  const auto norm = nk_stats.final_norms;

  const int nx = grid_.nx(), ny = grid_.local_ny();
  const auto& params = model_.params();
  double* f_data = ws->trial_phi.host_data();
  double* psi_data = ws->trial_psi.host_data();
  const double* phi_old_ptr = phi_.host_data();
  const double* psi_old_ptr = psi_.host_data();
  for (std::size_t c = 0; c < n; ++c) {
    f_data[c] = phi_old_ptr[c] + ws->increment[c];
    psi_data[c] = psi_old_ptr[c] + ws->increment[n + c];
  }
  for (const auto& item : {std::pair{&ws->trial_phi, "joint phi"},
                           std::pair{&ws->trial_psi, "joint psi"}}) {
    const auto why = validate_field(*item.first, false, item.second);
    if (!why.empty()) throw std::runtime_error(why);
  }

  auto& heat = joint_heat();
  t0 = MPI_Wtime();
  double* k_data = ws->joint_k.host_data();
  double* s_data = ws->joint_latent.host_data();
  for (std::size_t c = 0; c < n; ++c) {
    k_data[c] = model_.conductivity(f_data[c]);
    s_data[c] = params.evap_enthalpy * params.xi * params.rhos_tilde *
                (f_data[c] - phi_old_ptr[c]) / step_.dt;
  }
  heat.set_conductivity(ws->joint_k);
  heat.set_source(ws->joint_latent);
  heat.solve(step_.max_iter, step_.rtol, step_.atol);
  const auto& T_post = heat.temperature();
  const auto why = validate_field(T_post, true, "joint post-heat temperature");
  if (!why.empty()) throw std::runtime_error(why);
  p.heat = MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  double* rho_data = ws->trial_rho.host_data();
  const double* T_post_data = T_post.host_data();
  for (std::size_t c = 0; c < n; ++c) {
    rho_data[c] = reconstruct_rho(f_data[c], psi_data[c], T_post_data[c]);
  }
  const auto rho_why = validate_field(ws->trial_rho, false, "joint reconstructed rho");
  if (!rho_why.empty()) throw std::runtime_error(rho_why);
  p.reconstruction = MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  double terms[4] = {0.0, 0.0, 0.0, 0.0}, total[4] = {0.0, 0.0, 0.0, 0.0};
  const double bot = model_.psi_eq(step_.t_bottom), top = model_.psi_eq(step_.t_top);
  const double* T_cur_data = T_.host_data();
  const double* T_hist_data = T_old_.host_data();
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const std::size_t c = static_cast<std::size_t>(i) + static_cast<std::size_t>(nx) * j;
      const double Ta = T_cur_data[c], Tb = T_hist_data[c];
      const auto temp = test6_generated::temperature_data(Ta, model_);
      const auto q = test6_generated::evaluate(f_data[c], psi_data[c], temp, model_);
      const auto old = test6_generated::evaluate(phi_old_ptr[c], psi_old_ptr[c], temp, model_);
      if (grid_.local_y0() + j == 0) terms[0] += 2 * q.m * (psi_data[c] - bot) * grid_.hx() / grid_.hy();
      if (grid_.local_y0() + j + 1 == grid_.ny())
        terms[0] += 2 * q.m * (psi_data[c] - top) * grid_.hx() / grid_.hy();
      terms[1] += old.C * ws->increment[n + c] / step_.dt * grid_.cell_measure();
      terms[2] += q.L * ws->increment[c] / step_.dt * grid_.cell_measure();
      terms[3] += q.theta * (Ta - Tb) / step_.dt * grid_.cell_measure();
    }
  }
  MPI_Allreduce(terms, total, 4, MPI_DOUBLE, MPI_SUM, core::to_mpi_comm(grid_.communicator()));
  p.budgets = MPI_Wtime() - t0;
  if (!std::isfinite(time_ + step_.dt)) throw std::runtime_error("JointTest6: clock overflow");

  t0 = MPI_Wtime();
  // Single commit boundary in-place, preserving OutputSeries raw pointers.
  phi_old_.copy_from(phi_);
  psi_old_.copy_from(psi_);
  T_old_.copy_from(T_);
  phi_.copy_from(ws->trial_phi);
  psi_.copy_from(ws->trial_psi);
  T_.copy_from(T_post);
  rho_.copy_from(ws->trial_rho);
  time_ += step_.dt;
  phi_residual_ = norm.first;
  psi_residual_ = norm.second;
  T_residual_ = heat.residual();
  latent_integral_ = heat.source_integral();
  heat_out_bottom_ = heat.boundary_heat_out(0);
  heat_out_top_ = heat.boundary_heat_out(1);
  thermal_balance_error_ = latent_integral_ - heat_out_bottom_ - heat_out_top_;
  potential_flux_out_ = total[0];
  potential_capacity_term_ = total[1];
  potential_phase_source_ = total[2];
  potential_thermal_source_ = total[3];
  potential_reservoir_budget_ = total[0] + total[1] + total[2] + total[3];
  newton_iterations_ = newton;
  krylov_iterations_ = krylov;
  p.commit = MPI_Wtime() - t0;
  p.steps = 1;
  p.step_total = MPI_Wtime() - t_step0;
  p.newton_iterations = static_cast<std::size_t>(newton);
  p.krylov_iterations = static_cast<std::size_t>(krylov);
  p.residual_evaluations = op.stats().residual_evaluations;
  p.jacobian_actions = op.stats().jacobian_actions;
  p.preconditioner_applications = op.stats().preconditioner_applications;
  p.schur_iterations = op.stats().schur_iterations;
  p.schur_cap_hits = op.stats().schur_cap_hits;
  p.heat_iterations = static_cast<std::size_t>(heat.iterations());
  p.line_search_evaluations = nk_stats.line_search_evaluations;
  p.halo_exchanges = op.stats().halo_exchanges;
  p.fgmres_restarts = gmres_total.restarts;
  p.fgmres_true_residual_checks = gmres_total.true_residual_checks;
  merge_profile(profile_, p);
}

}  // namespace alouette::time
