// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file residual_probe.cxx
 * \brief Compare baseline and optimized joint actions at identical states.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/time/JointPoreOperator.h"
#include "alouette/io/BoundaryPoreIO.h"
#include "ReferenceJointPoreOperator.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <mpi.h>

using namespace alouette;
using namespace alouette::time;
using Vec=core::KrylovVector;
MPI_Comm comm;
int rank;

void compare(const char* label,const Vec& a,const Vec& b,bool exact=false) {
  double local[3]={0,0,0},global[3];
  for (std::size_t c=0;c<a.size();++c) {
    local[0]=std::max(local[0],std::abs(a[c]-b[c]));
    local[1]=std::max(local[1],std::abs(b[c]));
    if (a[c]!=b[c]) local[2]+=1;
  }
  MPI_Allreduce(local,global,3,MPI_DOUBLE,MPI_MAX,comm);
  const double relative=global[0]/std::max(global[1],1e-300);
  if (rank==0) std::cout<<label<<" abs="<<global[0]<<" relative="<<relative
                       <<" max_rank_different="<<global[2]<<'\n';
  if (!std::isfinite(relative) || (exact?global[0]!=0:relative>1e-10))
    throw std::runtime_error(label);
}

void run(bool si,int nx,int ny) {
  core::BoundaryGrid g(nx,ny,si?5e-5:1,si?6e-4:1.4,Runtime::mpi_comm());
  auto mp=si?PoreMigration::sloth_parameters():PoreMigration::nondim_parameters();
  if (si) mp.rhos_tilde=5e-6;
  else {mp.mobility=.2;mp.sigma=.001;mp.evap_enthalpy=.1;mp.curvature_ratio=7;}
  PoreMigration m(mp);
  BoundaryPoreStepParams p;p.scheme=BoundaryPoreScheme::JointTest6;
  p.dt=si?1e-8:.02;p.t_bottom=si?2030:1.01;p.t_top=si?1970:.99;
  BoundaryPoreState state(g);
  const std::size_t n=state.phi.size();
  Vec u(2*n),trial(2*n),v(2*n),rhs(2*n);
  for (int j=0;j<g.local_ny();++j) for (int i=0;i<nx;++i) {
    const std::size_t c=i+nx*j;
    const double X=(i+.5)/nx,Y=(j+g.local_y0()+.5)/ny;
    const double f=.5+.51*std::cos(6.28*X)*std::cos(6.28*Y);
    const double T=p.t_bottom+(p.t_top-p.t_bottom)*Y+.003*std::cos(3.14*X);
    state.phi.host_data()[c]=f;
    state.temperature.host_data()[c]=T;
    state.temperature_history.host_data()[c]=T-.001*std::sin(3.14*Y);
    state.psi.host_data()[c]=m.psi_eq(T)+.02*std::sin(3.14*Y);
    u[c]=.001*std::cos(4*X);u[n+c]=.002*std::sin(7*Y);
    trial[c]=u[c]+.003*std::sin(5*Y);trial[n+c]=u[n+c]-.001*std::cos(5*X);
    v[c]=std::cos(9*X+Y);v[n+c]=std::sin(5*Y+X);
    rhs[c]=.1*std::sin(X+Y);rhs[n+c]=.2*std::cos(X-Y);
  }
  if (rank==0) std::cout<<"case si="<<si<<" nx="<<nx<<" ny="<<ny<<'\n';
  JointPoreOperator op(g,m,p,state);
  ReferenceJointPoreOperator ref(g,m,p,state);
  Vec a,b,j0,p0,r0;
  op.residual(u,a);ref.residual(u,b);compare("residual",a,b);r0=a;
  op.linearize(u);ref.linearize(u);
  op.jacobian(v,a);ref.jacobian(v,b);compare("jacobian",a,b);j0=a;
  op.precondition(rhs,a);ref.precondition(rhs,b);compare("precondition",a,b);p0=a;
  // Trial residuals must not overwrite the accepted linearization or its halos.
  op.residual(trial,a);ref.residual(trial,b);compare("trial residual",a,b);
  op.jacobian(v,a);compare("trial isolation J",a,j0,true);
  op.precondition(rhs,a);compare("trial isolation P",a,p0,true);
  op.residual(u,a);compare("scratch reuse R",a,r0,true);
  // Re-linearizing must invalidate every mobility/face cache.
  op.linearize(trial);ref.linearize(trial);
  op.jacobian(v,a);ref.jacobian(v,b);compare("relinearized J",a,b);
  op.precondition(rhs,a);ref.precondition(rhs,b);compare("relinearized P",a,b);
  JointPoreOperator fresh(g,m,p,state);fresh.linearize(trial);
  fresh.jacobian(v,b);op.jacobian(v,a);compare("fresh versus reused J",a,b,true);
  fresh.precondition(rhs,b);op.precondition(rhs,a);compare("fresh versus reused P",a,b,true);
}

template<class Operator>
Vec solve(Operator& op,const BoundaryPoreStepParams& p,std::size_t n) {
  Vec u(2*n,0),r,trial(2*n),rt,dx;
  op.residual(u,r);
  const auto initial=op.norms(r);
  const double fs=p.newton_atol+p.newton_rtol*initial.first;
  const double qs=p.newton_atol+p.newton_rtol*initial.second;
  auto norm=initial;
  for (int it=0;it<p.newton_max_iter;++it) {
    if (norm.first<=fs && norm.second<=qs) return u;
    op.linearize(u);
    Vec rhs=r;for (auto& x:rhs) x=-x;
    core::flexible_gmres([&](const Vec& v,Vec& o){op.jacobian(v,o);},
        [&](const Vec& v,Vec& o){op.precondition(v,o);},rhs,dx,
        Runtime::mpi_comm(),{p.krylov_restart,p.krylov_max_iter,p.krylov_rtol});
    double alpha=1;bool accepted=false;
    for (int bt=0;bt<=p.line_search_max_backtracks;++bt) {
      for (std::size_t c=0;c<u.size();++c) trial[c]=u[c]+alpha*dx[c];
      op.residual(trial,rt);const auto next=op.norms(rt);
      if (std::hypot(next.first/fs,next.second/qs)<=
          (1-1e-4*alpha)*std::hypot(norm.first/fs,norm.second/qs)) {
        u=trial;r=rt;norm=next;accepted=true;break;
      }
      alpha*=.5;
    }
    if (!accepted) throw std::runtime_error("probe Armijo failure");
  }
  throw std::runtime_error("probe Newton cap");
}

void late_state(const char* checkpoint) {
  core::BoundaryGrid g(200,2400,5e-5,6e-4,Runtime::mpi_comm());
  auto mp=PoreMigration::sloth_parameters();mp.rhos_tilde=5e-6;
  const PoreMigration base(mp);
  mp.mobility=mp.diffusivity_vapor/1.5/(mp.thickness*mp.thickness)/
      base.a_vap(mp.temp_ref)/mp.rhos/mp.rhos_tilde;
  const PoreMigration model(mp);
  BoundaryPoreStepParams p;p.scheme=BoundaryPoreScheme::JointTest6;
  p.dt=1e-8;p.newton_atol=1e-16;p.t_bottom=2030;p.t_top=1970;
  BoundaryPoreSolver solver(g,model,p);
  load_boundary_pore_checkpoint(solver,checkpoint,Runtime::mpi_comm());
  auto state=solver.snapshot();const std::size_t n=state.phi.size();
  if (rank==0) std::cout<<"late checkpoint t="<<state.time<<'\n';
  JointPoreOperator op(g,model,p,state);
  ReferenceJointPoreOperator ref(g,model,p,state);
  Vec zero(2*n,0),r0;
  op.residual(zero,r0);const auto initial=op.norms(r0);
  const double fs=p.newton_atol+p.newton_rtol*initial.first;
  const double qs=p.newton_atol+p.newton_rtol*initial.second;
  auto a=solve(op,p,n),b=solve(ref,p,n);
  compare("late Newton increments",a,b);
  for (const Vec* inc:{&a,&b}) {
    Vec ra,rb;op.residual(*inc,ra);ref.residual(*inc,rb);
    const auto na=op.norms(ra),nb=ref.norms(rb);
    if (rank==0) std::cout<<"late cross residual candidate="<<na.first<<','<<na.second
        <<" baseline="<<nb.first<<','<<nb.second<<" stops="<<fs<<','<<qs<<'\n';
    if (!(na.first<=fs && na.second<=qs && nb.first<=fs && nb.second<=qs))
      throw std::runtime_error("cross residual fails original tolerance");
  }
}

int main(int argc,char** argv) {
  Runtime::init(argc,argv);comm=reinterpret_cast<MPI_Comm>(Runtime::mpi_comm());
  MPI_Comm_rank(comm,&rank);
  std::cout<<std::setprecision(17);
  int size;MPI_Comm_size(comm,&size);int rc=0;
  try {
    run(false,std::max(5,size),std::max(7,size));
    if (size>1) run(false,std::max(5,size),size); // exactly one row per rank
    run(true,std::max(20,size),std::max(40,size));
    if (argc>1) run(true,200,2400);
    if (argc>2) late_state(argv[2]);
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';rc=1;}
  Runtime::finalize();return rc;
}
