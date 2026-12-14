// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_joint_pore.cxx
 * \brief Joint test6 production operator, dense Newton, histories and failure gates.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/time/JointPoreOperator.h"
#include "alouette/io/BoundaryPoreIO.h"
#include "bc_dense_oracle.h"
#include "pore_test6_generated.h"
#ifdef ALOUETTE_HAVE_GPU
#include "../src/time/DeviceJointPoreOperator.h"
#endif
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <mpi.h>

namespace {
using namespace alouette;
using namespace alouette::time;
using Vec=core::KrylovVector;
constexpr double pi=3.14159265358979323846;
MPI_Comm comm;
void check(bool ok,const char* name) {
  int bad=ok?0:1;
  MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,comm);
  int rank=0;MPI_Comm_rank(comm,&rank);
  if (rank==0) std::cout<<(bad?"FAIL ":"PASS ")<<name<<'\n';
  if (bad) throw std::runtime_error(name);
}
template<class F> void refuses(F&& f,const char* name) {
  bool caught=false;
  try {f();} catch(const std::exception&) {caught=true;}
  check(caught,name);
}
double error(const Vec& a,const Vec& b) {
  double e=0;
  for (std::size_t c=0;c<a.size();++c) e=std::max(e,std::abs(a[c]-b[c]));
  return e;
}
double maximum(const Vec& a) {
  double e=0;for (double v:a) e=std::max(e,std::abs(v));return e;
}
Vec gather(const Field<double>& f,const core::BoundaryGrid& g) {
  std::vector<int> counts(g.size()),offset(g.size());
  for (int r=0;r<g.size();++r) {
    counts[r]=g.nx()*core::BoundaryGrid::block_count(g.ny(),g.size(),r);
    offset[r]=g.nx()*core::BoundaryGrid::block_start(g.ny(),g.size(),r);
  }
  Vec all(g.nx()*g.ny());
  MPI_Allgatherv(f.host_data(),static_cast<int>(f.size()),MPI_DOUBLE,
                 all.data(),counts.data(),offset.data(),MPI_DOUBLE,comm);
  return all;
}
struct Entry {Vec f,psi,Ta,Tb;};
Entry entry(const BoundaryPoreState& s,const core::BoundaryGrid& g) {
  return {gather(s.phi,g),gather(s.psi,g),gather(s.temperature,g),gather(s.temperature_history,g)};
}
Vec dense_residual(const core::BoundaryGrid& g,const PoreMigration& model,
                   const BoundaryPoreStepParams& p,const Entry& s,const Vec& inc) {
  const int n=g.nx()*g.ny();
  Vec f(n),psi(n),m(n),r(2*n),af(n),aq(n);
  for (int c=0;c<n;++c) {
    f[c]=s.f[c]+inc[c];psi[c]=s.psi[c]+inc[n+c];
    m[c]=model.potential_mobility(f[c],s.Ta[c]);
  }
  thermal::BoundaryData nf,df;
  df.y_faces=thermal::FaceKind::Dirichlet;df.bottom=model.psi_eq(p.t_bottom);df.top=model.psi_eq(p.t_top);
  bcoracle::assemble(g.nx(),g.ny(),g.hx(),g.hy(),Vec(n,model.params().mobility*model.lambda()),nf).apply(f,af);
  bcoracle::assemble(g.nx(),g.ny(),g.hx(),g.hy(),m,df).apply(psi,aq);
  const auto bc=bcoracle::boundary_rhs(g.nx(),g.ny(),g.hx(),g.hy(),m,df);
  const auto& mp=model.params();
  for (int c=0;c<n;++c) {
    r[c]=inc[c]/p.dt+af[c]+mp.mobility*model.double_well_prime(f[c])-
        mp.mobility*PoreMigration::interpolation_prime(f[c])*mp.rhos*s.Ta[c]*(psi[c]-model.psi_eq(s.Ta[c]));
    r[n+c]=s.Ta[c]*model.susceptibility(s.f[c],s.Ta[c])*inc[n+c]/p.dt+aq[c]-bc[c]+
        mp.xi*mp.rhos_tilde*PoreMigration::interpolation_prime(f[c])*inc[c]/p.dt+
        model.theta_ref(f[c],psi[c],s.Ta[c])*(s.Ta[c]-s.Tb[c])/p.dt;
  }
  return r;
}
Vec dense_newton(const core::BoundaryGrid& g,const PoreMigration& m,
                 const BoundaryPoreStepParams& p,const Entry& s) {
  const int n=2*g.nx()*g.ny();Vec x(n,0);
  for (int it=0;it<15;++it) {
    auto r=dense_residual(g,m,p,s,x);
    if (maximum(r)<1e-12) return x;
    bcoracle::Matrix J(n);
    for (int c=0;c<n;++c) {
      auto plus=x,minus=x;plus[c]+=1e-6;minus[c]-=1e-6;
      const auto rp=dense_residual(g,m,p,s,plus),rm=dense_residual(g,m,p,s,minus);
      for (int i=0;i<n;++i) J.at(i,c)=(rp[i]-rm[i])/2e-6;
    }
    for (auto& v:r) v=-v;
    const auto dx=J.solve(r);
    for (int c=0;c<n;++c) x[c]+=dx[c];
  }
  throw std::runtime_error("independent dense Newton cap");
}
bool same(const BoundaryPoreState& a,const BoundaryPoreState& b) {
  const Field<double>* af[]={&a.phi,&a.temperature,&a.psi,&a.rho,&a.phi_history,&a.temperature_history,&a.psi_history};
  const Field<double>* bf[]={&b.phi,&b.temperature,&b.psi,&b.rho,&b.phi_history,&b.temperature_history,&b.psi_history};
  bool ok=a.time==b.time;
  for (int i=0;i<7;++i) ok=ok && std::memcmp(af[i]->host_data(),bf[i]->host_data(),af[i]->size()*sizeof(double))==0;
  return ok;
}

class Actions {
 public:
  Actions(const core::BoundaryGrid& g, const PoreMigration& m, const BoundaryPoreStepParams& p,
          const BoundaryPoreState& s, ExecutionKind exec) {
#ifdef ALOUETTE_HAVE_GPU
    if (exec == ExecutionKind::Cuda) {
      auto make = [&](const Field<double>& in) {
        Field<double> t("operator state CUDA", g.nx(), g.local_ny(), 1, FieldResidency::Cuda);
        t.copy_from(in);
        return t;
      };
      fields_.reserve(4);
      for (const auto* f : {&s.phi, &s.psi, &s.temperature, &s.temperature_history})
        fields_.push_back(make(*f));
      gpu_ = std::make_unique<detail::DeviceJointPoreOperator>(g, m, p);
      gpu_->begin(fields_[0], fields_[1], fields_[2], fields_[3], p.dt);
      host_slab_ = std::make_unique<Field<double>>("operator IO host", g.nx(), g.local_ny(), 2);
      in_ = std::make_unique<Field<double>>("operator IO CUDA", g.nx(), g.local_ny(), 2,
                                            FieldResidency::Cuda);
      out_ = std::make_unique<Field<double>>("operator result CUDA", g.nx(), g.local_ny(), 2,
                                             FieldResidency::Cuda);
      return;
    }
#else
    (void)exec;
#endif
    host_ = std::make_unique<JointPoreOperator>(g, m, p, s);
  }
  void residual(const Vec& u, Vec& out, bool scaled = true) {
#ifdef ALOUETTE_HAVE_GPU
    if (gpu_) {
      upload(u);
      gpu_->residual(*in_, *out_, scaled);
      download(out);
      return;
    }
#endif
    host_->residual(u, out, scaled);
  }
  void linearize(const Vec& u) {
#ifdef ALOUETTE_HAVE_GPU
    if (gpu_) {
      upload(u);
      gpu_->linearize(*in_);
      return;
    }
#endif
    host_->linearize(u);
  }
  void jacobian(const Vec& u, Vec& out, bool scaled = true) {
#ifdef ALOUETTE_HAVE_GPU
    if (gpu_) {
      upload(u);
      gpu_->jacobian(*in_, *out_, scaled);
      download(out);
      return;
    }
#endif
    host_->jacobian(u, out, scaled);
  }
  void precondition(const Vec& u, Vec& out) {
#ifdef ALOUETTE_HAVE_GPU
    if (gpu_) {
      upload(u);
      gpu_->precondition(*in_, *out_);
      download(out);
      return;
    }
#endif
    host_->precondition(u, out);
  }
 private:
  std::unique_ptr<JointPoreOperator> host_;
#ifdef ALOUETTE_HAVE_GPU
  std::unique_ptr<detail::DeviceJointPoreOperator> gpu_;
  std::vector<Field<double>> fields_;
  std::unique_ptr<Field<double>> host_slab_, in_, out_;
  void upload(const Vec& u) {
    std::copy(u.begin(), u.end(), host_slab_->host_data());
    in_->copy_from(*host_slab_);
  }
  void download(Vec& out) {
    host_slab_->copy_from(*out_);
    out.assign(host_slab_->host_data(), host_slab_->host_data() + host_slab_->size());
  }
#endif
};

void run(int ny, ExecutionKind exec) {
  core::BoundaryGrid g(5,ny,1,1.4,Runtime::mpi_comm());
  auto mp=PoreMigration::nondim_parameters();
  mp.mobility=.2;mp.sigma=.001;mp.evap_enthalpy=.1;mp.curvature_ratio=7;
  const PoreMigration m(mp);
  BoundaryPoreStepParams p;p.scheme=BoundaryPoreScheme::JointTest6;p.dt=.02;
  p.t_bottom=1.01;p.t_top=.99;p.newton_rtol=1e-11;p.newton_atol=1e-14;
  p.atol=1e-14;p.rtol=1e-13;
  if (!cuda_execution_compiled())
    refuses([&]{BoundaryPoreSolver no_cuda(g,m,p,ExecutionKind::Cuda);},
            "GPU-option-OFF build refuses CUDA JointTest6");
  BoundaryPoreState state(g);
  for (int j=0;j<g.local_ny();++j) for (int i=0;i<g.nx();++i) {
    const double X=(i+.5)/g.nx(),Y=(j+g.local_y0()+.5)/g.ny();
    state.phi.host(i,j)=.45+.15*std::cos(pi*X)*std::cos(2*pi*Y);
    state.temperature.host(i,j)=1.01-.02*Y+.003*std::cos(pi*X)*std::sin(pi*Y);
    state.temperature_history.host(i,j)=state.temperature.host(i,j)-.001*std::sin(pi*Y);
    state.psi.host(i,j)=m.psi_eq(state.temperature.host(i,j))+.02*std::sin(pi*Y);
  }
  state.phi_history=state.phi;state.psi_history=state.psi;
  BoundaryPoreSolver solver(g,m,p,exec);solver.restore_state(state);
  state=solver.snapshot();
  auto s=entry(state,g);
  const auto n=state.phi.size();Vec u(2*n),v(2*n),out;
  for (int j=0;j<g.local_ny();++j) for (int i=0;i<g.nx();++i) {
    const auto c=i+g.nx()*j;
    u[c]=.001*std::cos((i+1)*.4);u[n+c]=.002*std::sin((j+g.local_y0()+1)*.7);
  }
  const auto global_inc=[&](const Vec& x) {
    Field<double> f("tmpf",g.nx(),g.local_ny()),q("tmpq",g.nx(),g.local_ny());
    for (std::size_t c=0;c<n;++c) {f.host_data()[c]=x[c];q.host_data()[c]=x[n+c];}
    auto all=gather(f,g),b=gather(q,g);all.insert(all.end(),b.begin(),b.end());return all;
  };
  Actions op(g,m,p,state,exec);op.residual(u,out,false);
  check(error(global_inc(out),dense_residual(g,m,p,s,global_inc(u)))<1e-11,"production residual vs independent dense FV");
  {
    Vec pre_out;
    bool caught_logic = false;
    try {
      op.precondition(out, pre_out);
    } catch (const std::logic_error&) {
      caught_logic = true;
    }
    check(caught_logic, "precondition before linearize throws std::logic_error");
  }
  op.linearize(u);
  for (int field=0;field<2;++field) {
    for (std::size_t c=0;c<2*n;++c) v[c]=(c/n==static_cast<std::size_t>(field))?std::cos((c%n+g.nx()*g.local_y0())*.3):0;
    Vec jv;op.jacobian(v,jv,false);
    double worst=0;
    for (double h:{1e-3,1e-4,1e-5,1e-6,1e-7}) {
      Vec plus=u,minus=u,rp,rm;
      for (std::size_t c=0;c<2*n;++c) {plus[c]+=h*v[c];minus[c]-=h*v[c];}
      op.residual(plus,rp,false);op.residual(minus,rm,false);
      for (std::size_t c=0;c<2*n;++c) rp[c]=(rp[c]-rm[c])/(2*h);
      const double e=error(rp,jv)/std::max(maximum(jv),1e-30);
      worst=std::max(worst,e);
      if (g.rank()==0) std::cout<<"Jv field="<<field<<" h="<<h<<" error="<<e<<'\n';
    }
    check(worst<2e-5,"four production Jacobian blocks FD sweep");
  }
  {
    // Trial residuals share scratch, but must not change the frozen Newton
    // linearization, mobility faces, or preconditioner.
    Vec j0,p0,r0,trial=u,scratch;
    const auto equal_finite=[](const Vec& a,const Vec& b) {
      return std::all_of(a.begin(),a.end(),[](double x){return std::isfinite(x);}) &&
          error(a,b)==0;
    };
    op.jacobian(v,j0);op.precondition(v,p0);op.residual(u,r0);
    for (std::size_t c=0;c<2*n;++c) trial[c]+=.003*std::sin(c+1.0);
    op.residual(trial,scratch);
    scratch.assign(2*n,std::numeric_limits<double>::quiet_NaN());
    op.jacobian(v,scratch);
    check(equal_finite(scratch,j0),"trial residual preserves linearized Jacobian cache");
    scratch.assign(2*n,std::numeric_limits<double>::quiet_NaN());
    op.precondition(v,scratch);
    check(equal_finite(scratch,p0),"trial residual preserves Schur cache");
    scratch.assign(2*n,std::numeric_limits<double>::quiet_NaN());
    op.residual(u,scratch);
    check(equal_finite(scratch,r0),"interleaved actions preserve residual scratch");
    op.linearize(trial);
    Actions fresh(g,m,p,state,exec);fresh.linearize(trial);
    Vec expected;
    op.jacobian(v,scratch);fresh.jacobian(v,expected);
    check(equal_finite(scratch,expected),"relinearization refreshes all Jacobian caches");
    op.precondition(v,scratch);fresh.precondition(v,expected);
    check(equal_finite(scratch,expected),"relinearization refreshes all Schur caches");
  }
  {
    // Unscaled Jacobian must stay invariant across an interleaved residual()
    // at a noticeably different iterate u_different.
    Vec u0 = u, u_different = u, v_both(2*n), J0, res, J1;
    for (std::size_t c = 0; c < n; ++c) {
      v_both[c] = std::cos(static_cast<double>(c + g.nx()*g.local_y0()) * 0.3);
      v_both[n+c] = std::sin(static_cast<double>(c + g.nx()*g.local_y0()) * 0.5 + 0.4);
      u_different[c] += 0.08 * std::cos(static_cast<double>(c + 1) * 0.7);
      u_different[n+c] += 0.04 * std::sin(static_cast<double>(c + 1) * 0.9);
    }
    op.linearize(u0);
    op.jacobian(v_both, J0, false);
    op.residual(u_different, res, false);
    op.jacobian(v_both, J1, false);
    const bool finite = std::all_of(J1.begin(), J1.end(),
                                    [](double x) { return std::isfinite(x); });
    check(finite && error(J1, J0) < 1e-14,
          "interleaved residual at different state preserves unscaled Jacobian");
  }
  // Dense Newton and heat at TWO steps distinguish previous from new heat.
  for (int step=0;step<2;++step) {
    const auto prior=solver.snapshot();
    const auto ent=entry(prior,g);
    const auto exact=dense_newton(g,m,p,ent);
    const auto transfers=field_transfers();
    solver.step();
    if (exec == ExecutionKind::Cuda) {
      const auto after=field_transfers();
      check(after.host_to_device_bytes == transfers.host_to_device_bytes &&
            after.device_to_host_bytes == transfers.device_to_host_bytes,
            "accepted CUDA step makes no full Field transfers");
    }
    const auto after=solver.snapshot();
    const auto f=gather(after.phi,g),ps=gather(after.psi,g),T=gather(after.temperature,g);
    const int N=g.nx()*g.ny();Vec expected_f(N),expected_ps(N),k(N),source(N);
    for (int c=0;c<N;++c) {
      expected_f[c]=ent.f[c]+exact[c];expected_ps[c]=ent.psi[c]+exact[N+c];
      k[c]=m.conductivity(expected_f[c]);
      source[c]=mp.evap_enthalpy*mp.xi*mp.rhos_tilde*(expected_f[c]-ent.f[c])/p.dt;
    }
    check(error(f,expected_f)<1e-8 && error(ps,expected_ps)<1e-8,"joint Newton endpoint vs independent dense Newton");
    check(maximum(exact)>1e-5 && solver.newton_iterations()>0,"nonvacuous joint implicit step");
    thermal::BoundaryData df;df.y_faces=thermal::FaceKind::Dirichlet;df.bottom=p.t_bottom;df.top=p.t_top;
    const auto heat=bcoracle::solve(g.nx(),g.ny(),g.hx(),g.hy(),k,source,df);
    check(error(T,heat)<1e-10,"production heat after joint vs dense heat");
    check(error(gather(after.temperature_history,g),ent.Ta)==0,"previous heat history promoted once");
    const auto rho=gather(after.rho,g);
    Vec expected_rho(N);
    for (int c=0;c<N;++c) {
      const double h=PoreMigration::interpolation(f[c]),delta=T[c]*(ps[c]-m.psi_eq(T[c]));
      expected_rho[c]=h*(mp.rhos_tilde+delta/m.a_sol(T[c]))+(1-h)*(m.rho_vap_eq(T[c])+delta/m.a_vap(T[c]));
    }
    check(error(rho,expected_rho)<1e-12,"raw concentration after joint and heat");
    check(std::abs(solver.thermal_balance_error()) < 2e-11 &&
          std::abs(solver.potential_reservoir_budget()) < 1e-10,
          "global heat and potential budgets close");
  }
  {
    const auto& prof=solver.profile();
    check(prof.steps==2,"profile counts accepted steps");
    check(prof.heat_setup_count==1,"persistent heat solver constructed once per driver");
    check(prof.newton_iterations>0 && prof.krylov_iterations>0,
          "profile records nonlinear/Krylov work");
    check(prof.schur_iterations>0,"profile records inner Schur work");
    if (exec == ExecutionKind::Host || g.size() > 1)
      check(prof.halo_exchanges>0,"profile records halo exchanges");
    check(prof.heat_iterations>0,"profile records heat iterations");
    check(prof.step_total>0.0 && prof.heat>0.0 && prof.krylov>0.0,
          "profile records positive region times");
  }
  for (int failure=0;failure<3;++failure) {
    auto bad=p;
    if (failure==0) bad.newton_max_iter=1;
    if (failure==1) bad.krylov_max_iter=1;
    if (failure==2) bad.max_iter=1;
    BoundaryPoreSolver failed(g,m,bad,exec);failed.restore_state(state);
    auto before=failed.snapshot();
    refuses([&]{failed.step();},"forced Newton/Krylov/heat cap refusal");
    check(same(before,failed.snapshot()) && failed.newton_iterations()==0 &&
          failed.phi_residual()==0,"failed joint step preserves seven fields, time, diagnostics");
  }
  auto invalid=state;
  if (g.rank()+1==g.size()) invalid.temperature_history.host_data()[0]=-1;
  const auto before=solver.snapshot();
  refuses([&]{solver.restore_state(invalid);},"rank-local bad history coordinated refusal");
  check(same(before,solver.snapshot()),"bad history restore transactional");
  if (exec == ExecutionKind::Cuda) {
    auto expect_lease_refusal = [&] {
      refuses([&]{solver.step();}, "rank-local rho read lease refuses joint commit everywhere");
      refuses([&]{save_boundary_pore_checkpoint(solver,"unused_cuda_lease.h5",Runtime::mpi_comm());},
              "rank-local rho read lease refuses checkpoint staging everywhere");
    };
    if (g.rank()+1 == g.size()) {
      const auto lease=solver.rho().read_host();
      expect_lease_refusal();
    } else {
      expect_lease_refusal();
    }
    check(same(before,solver.snapshot()),"read lease refusals preserve accepted state");
    const auto& input = g.rank()+1 == g.size() ? solver.phi() : state.phi;
    refuses([&]{solver.set_initial_state(input,state.temperature,state.psi);},
            "rank-local CUDA input to Host transfer API refuses everywhere");
    check(same(before,solver.snapshot()),"invalid input residency preserves accepted state");
  }

  const std::string file=(exec == ExecutionKind::Cuda ? "cuda_" : "") +
      std::string("joint_restart_")+std::to_string(g.size())+"_"+std::to_string(ny)+".h5";
  save_boundary_pore_checkpoint(solver,file,Runtime::mpi_comm());
  BoundaryPoreSolver restored(g,m,p,exec);
  load_boundary_pore_checkpoint(restored,file,Runtime::mpi_comm());
  check(same(solver.snapshot(),restored.snapshot()),"checkpoint preserves joint fields and histories");
  solver.step();restored.step();
  check(same(solver.snapshot(),restored.snapshot()),"same-rank joint restart bit-identical continuation");
  {
    const auto st=solver.snapshot();
    const std::vector<NamedField> fields = {
        {"phi",&st.phi}, {"T",&st.temperature}, {"psi",&st.psi}, {"rho",&st.rho},
        {"phi_old",&st.phi_history}, {"T_old",&st.temperature_history},
        {"psi_old",&st.psi_history}};
    const std::string suffix="|schur=100,0.01|schurpc=jacobi";
    auto old_model=boundary_pore_checkpoint_identity(solver);
    check(old_model.ends_with(suffix),"new JointTest6 writes explicit Schur settings");
    old_model.resize(old_model.size()-suffix.size());
    const auto old_file="pre_schur_"+file;
    write_checkpoint(old_file,output_grid(g),fields,st.time,old_model,Runtime::mpi_comm());
    BoundaryPoreSolver upgraded(g,m,p,exec);
    load_boundary_pore_checkpoint(upgraded,old_file,Runtime::mpi_comm());
    check(same(upgraded.snapshot(),st),"pre-Schur checkpoint restores all seven fields and time");
    solver.step();upgraded.step();
    check(same(solver.snapshot(),upgraded.snapshot()),"pre-Schur restart matches current continuation");
    for (int changed=0;changed<5;++changed) {
      auto controls=p;
      if (changed==0) controls.schur_max_iter+=1;
      if (changed==1) controls.schur_rtol*=0.5;
      if (changed==2) controls.schur_pc=SchurPreconditioner::Spectral;
      if (changed==3) controls.fgmres_cgs2=true;
      if (changed==4) controls.dt*=0.5;
      BoundaryPoreSolver incompatible(g,m,controls,exec);
      incompatible.restore_state(state);
      const auto prior=incompatible.snapshot();
      refuses([&]{load_boundary_pore_checkpoint(incompatible,old_file,Runtime::mpi_comm());},
              "pre-Schur restart refuses mismatched solver settings");
      check(same(prior,incompatible.snapshot()),"pre-Schur refusal preserves fields and time");
    }
    const auto fv=old_model.find("|fv=2");
    check(fv!=std::string::npos,"historical identity retains corrected FV operator");
    old_model.erase(fv,std::string("|fv=2").size());
    const auto pre_fv_file="pre_fv_"+file;
    write_checkpoint(pre_fv_file,output_grid(g),fields,st.time,old_model,Runtime::mpi_comm());
    refuses([&]{load_boundary_pore_checkpoint(upgraded,pre_fv_file,Runtime::mpi_comm());},
            "pre-Schur compatibility still refuses pre-fix FV checkpoint");
  }
  {
    auto cg=p;cg.fgmres_cgs2=true;
    BoundaryPoreSolver candidate(g,m,cg,exec),restarted(g,m,cg,exec);
    candidate.restore_state(state);
    const auto ent=entry(state,g);
    const auto exact=dense_newton(g,m,p,ent);
    candidate.step();
    const auto cand=candidate.snapshot();
    auto phi=gather(cand.phi,g),psi=gather(cand.psi,g);
    const auto count=phi.size();
    for (std::size_t i=0;i<count;++i) {
      phi[i]-=ent.f[i]+exact[i];
      psi[i]-=ent.psi[i]+exact[count+i];
    }
    check(maximum(phi)<1e-8 && maximum(psi)<1e-8,"CGS2 joint endpoint vs dense Newton");
    refuses([&]{load_boundary_pore_checkpoint(restarted,file,Runtime::mpi_comm());},
            "CGS2 rejects an MGS checkpoint");
    const auto cgfile="cgs2_"+file;
    save_boundary_pore_checkpoint(candidate,cgfile,Runtime::mpi_comm());
    load_boundary_pore_checkpoint(restarted,cgfile,Runtime::mpi_comm());
    candidate.step();restarted.step();
    check(same(candidate.snapshot(),restarted.snapshot()),"CGS2 restart bit-identical continuation");
  }
  auto legacy=p;legacy.scheme=BoundaryPoreScheme::LaggedV1;
  BoundaryPoreSolver wrong(g,m,legacy);
  if (exec == ExecutionKind::Cuda)
    refuses([&]{BoundaryPoreSolver no_legacy_cuda(g,m,legacy,exec);},
            "CUDA refuses the Host-only legacy integrator");
  refuses([&]{load_boundary_pore_checkpoint(wrong,file,Runtime::mpi_comm());},"wrong-scheme restart refused");
  int size=0;MPI_Comm_size(comm,&size);
  if (size>1) {
    auto bad=p;if (g.rank()==1) bad.krylov_restart+=1;
    refuses([&]{BoundaryPoreSolver nope(g,m,bad,exec);},"rank-disagreeing joint controls refused");
    auto bad_schur=p;if (g.rank()==1) bad_schur.schur_rtol*=0.5;
    refuses([&]{BoundaryPoreSolver nope(g,m,bad_schur,exec);},"rank-disagreeing Schur controls refused");
  }
  {
    auto bad_cap=p;bad_cap.schur_max_iter=0;
    refuses([&]{BoundaryPoreSolver nope(g,m,bad_cap,exec);},"zero Schur cap refused");
    auto bad_rtol=p;bad_rtol.schur_rtol=1.0;
    refuses([&]{BoundaryPoreSolver nope(g,m,bad_rtol,exec);},"Schur rtol outside (0,1) refused");
    check(p.schur_max_iter==kDefaultSchurMaxIter && p.schur_rtol==kDefaultSchurRtol,
          "P9 Schur controls default to the audited values");
    check(p.schur_pc==SchurPreconditioner::Jacobi,
          "P9 Schur preconditioner defaults to Jacobi");
  }
  {
    auto sp=p;sp.schur_pc=SchurPreconditioner::Spectral;
    Actions spec(g,m,sp,state,exec);
    Vec rr,po;spec.residual(u,rr);spec.linearize(u);spec.precondition(v,po);
    bool finite=po.size()==2*n;
    if (finite) for (double x:po) finite=finite && std::isfinite(x);
    check(finite,"opt-in spectral Schur preconditioner is finite");
    BoundaryPoreSolver spec_solver(g,m,sp,exec);spec_solver.restore_state(state);
    spec_solver.step();
    bool step_finite=true;
    const auto spectral=spec_solver.snapshot();
    for (std::size_t c=0;c<n;++c)
      step_finite=step_finite && std::isfinite(spectral.phi.host_data()[c]) &&
                  std::isfinite(spectral.temperature.host_data()[c]);
    check(step_finite,"opt-in spectral Schur Newton step succeeds");
  }
  if (exec == ExecutionKind::Cuda) {
    BoundaryPoreSolver init_host(g,m,p), init_cuda(g,m,p,exec);
    // Put the pore on the first row even at ny=np=2. A fixture leaving both
    // rows effectively solid is solved in one preconditioned heat iteration.
    const BoundaryPoreInitialConditions ic{BoundaryPoreInitialization::Analytic,
        g.x_center(2), g.y_center(0), .22, 1.0, .018, true};
    std::vector<Field<double>> stages;
    std::vector<std::string> names;
    const auto a=initialize_boundary_pore(init_host,ic);
    const auto b=initialize_boundary_pore(init_cuda,ic,
        [&](const char* name,const auto&,const auto& T,const auto& psi) {
          names.emplace_back(name);
          stages.push_back(T);
          stages.push_back(psi);
        });
    check(a && b && names==std::vector<std::string>{
              "analytic_ic","after_steady_heat","after_potential_update"},
          "CUDA fixed-phase heat emits the three initialization states");
    const auto q=init_cuda.snapshot(), h=init_host.snapshot();
    check(q.time==0 && error(gather(stages[0],g),gather(q.temperature_history,g))==0 &&
          error(gather(stages[2],g),gather(q.temperature,g))==0 &&
          error(gather(stages[1],g),gather(stages[3],g))==0 &&
          error(gather(stages[5],g),gather(q.psi_history,g))==0 &&
          error(gather(q.temperature,g),gather(h.temperature,g))<1e-12 &&
          std::abs(b->bottom_flux+b->top_flux)<1e-11,
          "CUDA zero-source heat, potential preparation and history match Host");
    check(b->iterations>1,"variable-k preparation fixture needs more than one heat iteration");
    auto failed_p=p;failed_p.max_iter=1;
    BoundaryPoreSolver failed_init(g,m,failed_p,exec);
    failed_init.restore_state(state);
    const auto before_init=failed_init.snapshot();
    refuses([&]{initialize_boundary_pore(failed_init,ic);},
            "CUDA initialization heat cap refusal");
    check(same(before_init,failed_init.snapshot()),"failed CUDA initialization leaves accepted state unchanged");
  }
  // A deliberately noncontractive first scalar Newton proposal:
  // dt*M*omega=3 at phi=.25 has a small negative-force derivative denominator.
  auto hard_mp=mp;hard_mp.sigma=1;hard_mp.mobility=1;
  PoreMigration hard_model(hard_mp);
  auto hard=p;hard.dt=.0125;hard.t_bottom=hard.t_top=1;hard.line_search_max_backtracks=0;
  BoundaryPoreSolver failed_line(g,hard_model,hard,exec);
  auto uniform=state;
  for (std::size_t c=0;c<n;++c) {
    uniform.phi.host_data()[c]=.25;uniform.temperature.host_data()[c]=1;
    uniform.temperature_history.host_data()[c]=1;uniform.psi.host_data()[c]=hard_model.psi_eq(1);
  }
  uniform.phi_history=uniform.phi;uniform.psi_history=uniform.psi;
  failed_line.restore_state(uniform);const auto initial_line=failed_line.snapshot();
  bool line_caught=false;
  try {failed_line.step();}
  catch(const std::exception& e) {line_caught=std::string(e.what()).find("Armijo")!=std::string::npos;}
  check(line_caught && same(initial_line,failed_line.snapshot()),"forced Armijo failure is transactional");

  auto easy=p;easy.t_bottom=easy.t_top=1;
  BoundaryPoreSolver uniform_solver(g,m,easy,exec);uniform_solver.restore_state(uniform);
  const auto uniform_entry=entry(uniform_solver.snapshot(),g);
  const auto uniform_exact=dense_newton(g,m,easy,uniform_entry);
  uniform_solver.step();
  Vec expected_uniform(g.nx()*g.ny());
  for (std::size_t c=0;c<expected_uniform.size();++c) expected_uniform[c]=.25+uniform_exact[c];
  check(error(gather(uniform_solver.snapshot().phi,g),expected_uniform)<1e-8 &&
        maximum(uniform_exact)>1e-5,"nonzero uniform implicit barrier increment");
}
void gmres_test() {
  Vec b={1,2,3},x;
  const auto apply=[](const Vec& v,Vec& out){out={4*v[0]+v[1],-2*v[0]+3*v[1]+v[2],v[1]+2*v[2]};};
  const auto pre=[](const Vec& v,Vec& out){out=v;};
  core::FlexibleGmresStats mgs_stats;
  core::flexible_gmres(apply,pre,b,x,Runtime::mpi_comm(),{3,30,1e-12},&mgs_stats);
  Vec ax;apply(x,ax);
  check(error(ax,b)<1e-12,"FGMRES nonsymmetric exact small system and happy breakdown");
  // The same workspace must be reusable without carrying state between solves.
  core::FlexibleGmresWorkspace ws;
  Vec x1,x2;
  core::flexible_gmres(apply,pre,b,x1,Runtime::mpi_comm(),{3,30,1e-12},nullptr,&ws);
  const auto poison=[](Vec& v) {
    std::fill(v.begin(),v.end(),std::numeric_limits<double>::quiet_NaN());
  };
  for (auto& v:ws.v) poison(v);
  for (auto& z:ws.z) poison(z);
  for (Vec* v:{&ws.h,&ws.cs,&ws.sn,&ws.g,&ws.y,&ws.r,&ws.ax,&ws.w}) poison(*v);
  core::flexible_gmres(apply,pre,b,x2,Runtime::mpi_comm(),{3,30,1e-12},nullptr,&ws);
  check(std::all_of(x2.begin(),x2.end(),[](double v){return std::isfinite(v);}) &&
        error(x1,x2) == 0.0 && error(x1,x) < 1e-12,
        "FGMRES NaN-poisoned workspace is deterministic and matches the fresh solve");
  Vec failed;
  refuses([&]{core::flexible_gmres(apply,pre,b,failed,Runtime::mpi_comm(),{1,1,1e-12});},"FGMRES true residual cap refusal");
  {
    Vec xc;
    core::FlexibleGmresStats cgs_stats;
    core::flexible_gmres(apply,pre,b,xc,Runtime::mpi_comm(),{3,30,1e-12,true},&cgs_stats);
    Vec axc;apply(xc,axc);
    check(error(axc,b)<1e-12 && error(xc,x)<1e-10,
          "opt-in CGS2 FGMRES solves the nonsymmetric system to the true residual");
    check(cgs_stats.iterations==3 && cgs_stats.arnoldi_reductions==9 &&
          mgs_stats.iterations==3 && mgs_stats.arnoldi_reductions==15,
          "CGS2 packs each Arnoldi pass into one reduction");
    core::FlexibleGmresWorkspace wsc;
    Vec y1,y2;
    core::flexible_gmres(apply,pre,b,y1,Runtime::mpi_comm(),{3,30,1e-12,true},nullptr,&wsc);
    for (auto& v:wsc.v) std::fill(v.begin(),v.end(),std::numeric_limits<double>::quiet_NaN());
    std::fill(wsc.dots.begin(),wsc.dots.end(),std::numeric_limits<double>::quiet_NaN());
    core::flexible_gmres(apply,pre,b,y2,Runtime::mpi_comm(),{3,30,1e-12,true},nullptr,&wsc);
    check(y1==y2 && y1==xc,
          "CGS2 reusable workspace is deterministic after NaN poisoning");
    core::FlexibleGmresStats restarted;
    int calls=0;
    const auto variable_pre=[&](const Vec& v,Vec& o) {
      o=v;
      o[static_cast<std::size_t>(calls++%3)]*=0.8;
    };
    core::flexible_gmres(apply,variable_pre,b,xc,Runtime::mpi_comm(),
                         {2,100,1e-12,true},&restarted,&wsc);
    apply(xc,axc);
    check(error(axc,b)<4e-12 && restarted.restarts>1 &&
          restarted.true_residual_checks==restarted.restarts &&
          restarted.arnoldi_reductions==3*static_cast<std::size_t>(restarted.iterations),
          "restarted CGS2 with variable right preconditioning verifies true residual");
    refuses([&]{core::flexible_gmres(apply,pre,b,failed,Runtime::mpi_comm(),
                                    {1,1,1e-12,true});},"CGS2 true residual cap refusal");
    Vec zero(3,0.0);
    const int iterations=core::flexible_gmres(apply,pre,zero,xc,Runtime::mpi_comm(),
                                              {3,30,1e-12,true},&cgs_stats,&wsc);
    check(iterations==0 && xc==zero && cgs_stats.arnoldi_reductions==0,"CGS2 zero RHS");
    int size;MPI_Comm_size(comm,&size);
    int rank;MPI_Comm_rank(comm,&rank);
    if (size>1)
      refuses([&]{core::flexible_gmres(apply,pre,b,xc,Runtime::mpi_comm(),
                                      {3,30,1e-12,rank==0});},"rank-disagreeing CGS2 refused");
  }
}
void export_si(const char* input,const char* output, ExecutionKind exec) {
  nlohmann::json d;{std::ifstream file(input);file>>d;}
  core::BoundaryGrid g(10,20,5e-5,1e-4,Runtime::mpi_comm());
  auto p=PoreMigration::sloth_parameters();p.rhos_tilde=3.91e4;p.mobility=d["parameters"]["M"];
  PoreMigration model(p);
  BoundaryPoreStepParams sp;sp.scheme=BoundaryPoreScheme::JointTest6;sp.t_bottom=2005;sp.t_top=1995;
  BoundaryPoreState s(g);const auto& st=d["states"];
  const auto fill=[&](Field<double>& f,const char* key){const Vec v=st[key];std::copy(v.begin(),v.end(),f.host_data());};
  fill(s.phi,"phi_n");fill(s.psi,"psi_n");fill(s.temperature,"T_a");fill(s.temperature_history,"T_b");
  s.phi_history=s.phi;s.psi_history=s.psi;
  const std::size_t n=s.phi.size();Vec inc(2*n),r;
  for (std::size_t c=0;c<n;++c) {inc[c]=st["phi"][c].get<double>()-s.phi.host_data()[c];inc[n+c]=st["psi"][c].get<double>()-s.psi.host_data()[c];}
  Actions op(g,model,sp,s,exec);op.residual(inc,r,false);op.linearize(inc);
  nlohmann::json out;out["residual"]=r;
  for (double f:{-.1,0.,1e-12,.25,.5,.9999,1-1e-8,1-1e-12,1.,1.1}) {
    const auto cf=test6_generated::evaluate(f,model.psi_eq(2000)+.1,2000,model);
    out["near_solid"].push_back({{"phi",f},{"C",cf.C},{"m",cf.m},{"m_f",cf.m_f}});
  }
  for (const auto* field:{"phi","psi"}) {
    Vec v(2*n,0),jv;
    const Vec direction=st[std::string("direction_")+field];
    const auto offset=std::string(field)=="phi"?0:n;
    std::copy(direction.begin(),direction.end(),v.begin()+offset);
    op.jacobian(v,jv,false);out[field]=jv;
  }
  std::ofstream file(output);file<<out.dump(2)<<'\n';
}
}
/**
 * \brief Run joint test6 gates or export a production SI operator probe.
 * \param argc Argument count.
 * \param argv Optional export INPUT OUTPUT.
 * \return Zero on successful checks.
 */
int main(int argc,char** argv) {
  const std::string_view mode = argc > 1 ? argv[1] : "";
  const bool cuda = mode == "cuda" || mode == "export_cuda";
  if (cuda) MPI_Init(&argc, &argv);
  int rc=0;
  try {
    if (cuda) Runtime::configure_cuda(Runtime::mpi_comm(), true);
    Runtime::init(argc,argv);
    comm=reinterpret_cast<MPI_Comm>(Runtime::mpi_comm());
    const auto exec = cuda ? ExecutionKind::Cuda : ExecutionKind::Host;
    if (argc==4 && (mode == "export" || mode == "export_cuda")) export_si(argv[2],argv[3],exec);
    else {
      if (!cuda) gmres_test();
      run(7,exec);
      int size=0;MPI_Comm_size(comm,&size);if (size>1) run(size,exec);
    }
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';rc=1;}
  Runtime::finalize();
  if (cuda) MPI_Finalize();
  return rc;
}
