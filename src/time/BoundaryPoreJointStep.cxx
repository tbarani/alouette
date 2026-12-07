// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryPoreJointStep.cxx
 * \brief Transactional joint test6 Newton/FGMRES, steady heat and raw-rho schedule.
 * \author Tommaso Barani
 */
#include "alouette/time/BoundaryPoreSolver.h"
#include "alouette/time/JointPoreOperator.h"
#include "alouette/core/FlexibleGmres.h"
#include "../core/MpiComm.h"
#include "pore_test6_generated.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <sstream>
#include <mpi.h>

namespace alouette::time {
namespace {
constexpr double kArmijo=1e-4;

/// Copy into an existing same-shape field, reusing its backing storage.
void copy_into(Field<double>& dst, const Field<double>& src) {
  if (dst.shape3()!=src.shape3())
    throw std::logic_error("BoundaryPoreSolver: commit shape mismatch");
  std::copy_n(src.host_data(),src.size(),dst.host_data());
}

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

void BoundaryPoreSolver::step_joint_test6() {
  const double t_step0=MPI_Wtime();
  BoundaryPoreProfile p;
  double t0=MPI_Wtime();
  const auto before=snapshot();
  p.entry=MPI_Wtime()-t0;
  const std::size_t n=phi_.size();
  JointPoreOperator op(grid_,model_,step_,before);
  core::KrylovVector increment(2*n,0),residual,correction,trial(2*n),candidate_residual;
  t0=MPI_Wtime();
  op.residual(increment,residual);
  const auto initial=op.norms(residual);
  p.initial_residual=MPI_Wtime()-t0;
  const double fstop=step_.newton_atol+step_.newton_rtol*initial.first;
  const double qstop=step_.newton_atol+step_.newton_rtol*initial.second;
  const auto merit=[&](const auto& norm) {
    return std::hypot(norm.first/fstop,norm.second/qstop);
  };
  int newton=0,krylov=0;
  std::size_t line_search_evaluations=0;
  core::FlexibleGmresStats gmres_total;
  auto norm=initial;
  for (;newton<step_.newton_max_iter;++newton) {
    if (norm.first<=fstop && norm.second<=qstop) break;
    t0=MPI_Wtime();
    op.linearize(increment);
    p.linearize+=MPI_Wtime()-t0;
    core::KrylovVector rhs=residual;
    for (auto& v:rhs) v=-v;
    core::FlexibleGmresStats gmres_stats;
    t0=MPI_Wtime();
    krylov+=core::flexible_gmres(
        [&](const auto& v,auto& out){op.jacobian(v,out);},
        [&](const auto& v,auto& out){op.precondition(v,out);},
        rhs,correction,grid_.communicator(),
        {step_.krylov_restart,step_.krylov_max_iter,step_.krylov_rtol,step_.fgmres_cgs2},
        &gmres_stats,&gmres_workspace_);
    p.krylov+=MPI_Wtime()-t0;
    gmres_total.restarts+=gmres_stats.restarts;
    gmres_total.true_residual_checks+=gmres_stats.true_residual_checks;
    double alpha=1;
    bool accepted=false;
    t0=MPI_Wtime();
    for (int backtrack=0;backtrack<=step_.line_search_max_backtracks;++backtrack) {
      for (std::size_t c=0;c<2*n;++c) trial[c]=increment[c]+alpha*correction[c];
      // All inputs are collective and finite; nonfinite candidates are refused
      // transactionally instead of changing coefficients or clipping phi.
      op.residual(trial,candidate_residual);
      ++line_search_evaluations;
      const auto next=op.norms(candidate_residual);
      if (merit(next)<=(1-kArmijo*alpha)*merit(norm)) {
        increment=trial;residual=candidate_residual;norm=next;accepted=true;break;
      }
      alpha*=0.5;
    }
    p.line_search+=MPI_Wtime()-t0;
    if (!accepted) {
      std::ostringstream message;
      message<<"JointTest6: Armijo line search exhausted at Newton "<<newton
             <<" with normalized residuals "<<norm.first<<','<<norm.second
             <<" against "<<fstop<<','<<qstop;
      throw std::runtime_error(message.str());
    }
  }
  if (!(norm.first<=fstop && norm.second<=qstop))
    throw std::runtime_error("JointTest6: Newton iteration cap exhausted");

  const int nx=grid_.nx(),ny=grid_.local_ny();
  const auto& params=model_.params();
  Field<double> f("joint_phi",nx,ny),psi("joint_psi",nx,ny);
  for (std::size_t c=0;c<n;++c) {
    f.host_data()[c]=before.phi.host_data()[c]+increment[c];
    psi.host_data()[c]=before.psi.host_data()[c]+increment[n+c];
  }
  for (const auto& item:{std::pair{&f,"joint phi"},std::pair{&psi,"joint psi"}}) {
    const auto why=validate_field(*item.first,false,item.second);
    if (!why.empty()) throw std::runtime_error(why);
  }
  if (!joint_heat_) {
    throw std::logic_error(
        "JointTest6: the persistent heat solver was not constructed");
  }
  auto& heat=*joint_heat_;
  t0=MPI_Wtime();
  Field<double> k("joint_k",nx,ny),source("joint_latent",nx,ny);
  for (std::size_t c=0;c<n;++c) {
    k.host_data()[c]=model_.conductivity(f.host_data()[c]);
    source.host_data()[c]=params.evap_enthalpy*params.xi*params.rhos_tilde*
        (f.host_data()[c]-before.phi.host_data()[c])/step_.dt;
  }
  heat.set_conductivity(k);heat.set_source(source);
  heat.solve(step_.max_iter,step_.rtol,step_.atol);
  const auto& T=heat.temperature();
  const auto why=validate_field(T,true,"joint post-heat temperature");
  if (!why.empty()) throw std::runtime_error(why);
  p.heat=MPI_Wtime()-t0;
  t0=MPI_Wtime();
  Field<double> rho("joint_rho",nx,ny);
  for (std::size_t c=0;c<n;++c) rho.host_data()[c]=reconstruct_rho(f.host_data()[c],psi.host_data()[c],T.host_data()[c]);
  const auto rho_why=validate_field(rho,false,"joint reconstructed rho");
  if (!rho_why.empty()) throw std::runtime_error(rho_why);
  p.reconstruction=MPI_Wtime()-t0;

  t0=MPI_Wtime();
  double terms[4]={0,0,0,0},total[4];
  const double bot=model_.psi_eq(step_.t_bottom),top=model_.psi_eq(step_.t_top);
  for (int j=0;j<ny;++j) for (int i=0;i<nx;++i) {
    const std::size_t c=i+nx*j;
    const double Ta=before.temperature.host_data()[c],Tb=before.temperature_history.host_data()[c];
    const auto temp=test6_generated::temperature_data(Ta,model_);
    const auto q=test6_generated::evaluate(f.host_data()[c],psi.host_data()[c],temp,model_);
    const auto old=test6_generated::evaluate(before.phi.host_data()[c],before.psi.host_data()[c],temp,model_);
    if (grid_.local_y0()+j==0) terms[0]+=2*q.m*(psi.host_data()[c]-bot)*grid_.hx()/grid_.hy();
    if (grid_.local_y0()+j+1==grid_.ny()) terms[0]+=2*q.m*(psi.host_data()[c]-top)*grid_.hx()/grid_.hy();
    terms[1]+=old.C*increment[n+c]/step_.dt*grid_.cell_measure();
    terms[2]+=q.L*increment[c]/step_.dt*grid_.cell_measure();
    terms[3]+=q.theta*(Ta-Tb)/step_.dt*grid_.cell_measure();
  }
  MPI_Allreduce(terms,total,4,MPI_DOUBLE,MPI_SUM,core::to_mpi_comm(grid_.communicator()));
  p.budgets=MPI_Wtime()-t0;
  if (!std::isfinite(time_+step_.dt)) throw std::runtime_error("JointTest6: clock overflow");
  t0=MPI_Wtime();
  // Single commit boundary, after every subsolve/validation has succeeded.
  // Copy into the existing accepted storage: field assignment would allocate a
  // new backing field for every commit.
  copy_into(phi_old_,before.phi);copy_into(psi_old_,before.psi);
  copy_into(T_old_,before.temperature);
  copy_into(phi_,f);copy_into(psi_,psi);copy_into(T_,T);copy_into(rho_,rho);
  time_+=step_.dt;
  phi_residual_=norm.first;psi_residual_=norm.second;
  T_residual_=heat.residual();
  latent_integral_=heat.source_integral();
  heat_out_bottom_=heat.boundary_heat_out(0);heat_out_top_=heat.boundary_heat_out(1);
  thermal_balance_error_=latent_integral_-heat_out_bottom_-heat_out_top_;
  potential_flux_out_=total[0];potential_capacity_term_=total[1];
  potential_phase_source_=total[2];potential_thermal_source_=total[3];
  potential_reservoir_budget_=total[0]+total[1]+total[2]+total[3];
  newton_iterations_=newton;krylov_iterations_=krylov;
  p.commit=MPI_Wtime()-t0;
  p.steps=1;
  p.step_total=MPI_Wtime()-t_step0;
  p.newton_iterations=static_cast<std::size_t>(newton);
  p.krylov_iterations=static_cast<std::size_t>(krylov);
  p.residual_evaluations=op.stats().residual_evaluations;
  p.jacobian_actions=op.stats().jacobian_actions;
  p.preconditioner_applications=op.stats().preconditioner_applications;
  p.schur_iterations=op.stats().schur_iterations;
  p.schur_cap_hits=op.stats().schur_cap_hits;
  p.heat_iterations=static_cast<std::size_t>(heat.iterations());
  p.line_search_evaluations=line_search_evaluations;
  p.halo_exchanges=op.stats().halo_exchanges;
  p.fgmres_restarts=gmres_total.restarts;
  p.fgmres_true_residual_checks=gmres_total.true_residual_checks;
  merge_profile(profile_,p);
}
}  // namespace alouette::time
