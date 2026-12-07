// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file JointPoreOperator.cxx
 * \brief Test6 FV residual and generated four-block Jacobian with physical halos.
 * \author Tommaso Barani
 */
#include "alouette/time/JointPoreOperator.h"
#include "alouette/core/Collective.h"
#include "alouette/fft/DistributedRealTransform.h"
#include "pore_test6_generated.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <mpi.h>

namespace alouette::time {
namespace {
using Vec=core::KrylovVector;
using test6_generated::Coeff;

}
/// \cond INTERNAL
struct JointPoreOperator::Impl {
  core::BoundaryGrid g;
  const PoreMigration& model;
  BoundaryPoreStepParams p;
  BoundaryPoreState state;
  std::size_t n;
  Vec C,sp,sq,inc,phi,psi,m,A,B,G,D,schur,diagonal;
  std::vector<Coeff> coeff;
  /// Temperature-only constitutive data for the accepted joint temperature.
  std::vector<test6_generated::TemperatureData> temp_data;
  bool linearized=false;
  double bottom,top,ml;
  Vec ml_vec;
  mutable JointPoreStats stats;

  // Halo-only view of a local slab: the interior is read directly from `v`,
  // and only the two received y-halo rows are stored. Indexing uses the old
  // padded coordinate `z = c + nx`, so `z < nx` is the below halo and
  // `z >= nx*(ny+1)` is the above halo.
  struct PaddedVec {
    const Vec* v=nullptr;  ///< Local slab; never copied by the halo exchange.
    Vec below,above;       ///< One received row each.
    int nx=0,ny=0;
    double operator[](std::size_t z) const {
      const std::size_t row=static_cast<std::size_t>(nx);
      if (z<row) return below[z];
      if (z>=row*static_cast<std::size_t>(ny+1))
        return above[z-row*static_cast<std::size_t>(ny+1)];
      return (*v)[z-row];
    }
  };

  // Reusable action scratch. FGMRES applies the operator sequentially, so one
  // set per operator is sufficient; every entry read below is written first.
  mutable PaddedVec s_kp,s_vp,s_dp;
  mutable Vec s_phi,s_psi,s_mob,s_fp,s_base_flux,s_inc_flux,s_psin,s_dv;
  mutable Vec s_f,s_psi_dir,s_dm,s_fq,s_fm,s_fm_inc;
  mutable PaddedVec s_f_padded,s_psi_padded,s_dm_padded;
  // The accepted psi and the frozen Newton increment are constant between
  // `linearize` calls; their halos are exchanged once per linearization. The
  // accepted psi halo alone can also be reused by every residual call.
  mutable PaddedVec cached_psin_padded,cached_dv_padded;
  mutable bool cached_psin_valid=false;
  mutable bool cached_dv_valid=false;
  mutable Vec s_send2,s_recv2;
  mutable Vec s_send3,s_recv3;
  mutable Vec s_pr,s_px,s_pz,s_pdir,s_pb,s_pap,s_pinv;
  mutable std::vector<Coeff> s_coeff;
  // The linearization mobility `m` is fixed across every Jacobian and
  // preconditioner action of one Newton correction. Its halo is cached here
  // and invalidated by `linearize` when `m` is recomputed.
  mutable PaddedVec cached_m_padded;
  mutable bool cached_m_valid=false;
  // The phase mobility `ml_vec` is constant for the operator's lifetime.
  mutable PaddedVec cached_ml_padded;
  mutable bool cached_ml_valid=false;
  // Harmonic face conductances of the constant phase mobility: same layout as
  // the linearization-mobility faces below.
  mutable Vec face_x_ml,face_y_ml;
  mutable bool face_ml_valid=false;
  // Harmonic face conductances of the linearization mobility: `face_x_m[c]` is
  // the face between c and c-1 (zero at i=0), `face_y_m[c]` the face between c
  // and c-nx (zero at the global bottom). Fixed across one Newton correction.
  mutable Vec face_x_m,face_y_m;
  mutable bool face_m_valid=false;
  // Opt-in P9 spectral Schur preconditioner: built once per operator on the
  // fixed grid (x insulated, y Dirichlet) with frozen reference coefficients.
  std::unique_ptr<fft::DistributedRealTransform> schur_transform;
  double schur_mass_ref=0.0,schur_scale_ref=0.0;

  Impl(const core::BoundaryGrid& grid,const PoreMigration& model_,
       const BoundaryPoreStepParams& params,const BoundaryPoreState& st)
      :g(grid),model(model_),p(params),state(st),n(st.phi.size()),
       C(n),sp(n,p.dt),sq(n),inc(2*n,0),phi(n),psi(n),m(n),A(n),B(n),
       G(n),D(n),schur(n),diagonal(n),coeff(n),temp_data(n),
       bottom(model.psi_eq(p.t_bottom)),top(model.psi_eq(p.t_top)),
       ml(model.params().mobility*model.lambda()),ml_vec(n,ml) {
    // Field copies are deep; there are no borrowed mutable accepted buffers.
    const auto shape=std::array<int,3>{g.nx(),g.local_ny(),1};
    bool ok=state.phi.shape3()==shape && state.psi.shape3()==shape &&
        state.temperature.shape3()==shape && state.temperature_history.shape3()==shape;
    if (ok) for (std::size_t c=0;c<n;++c)
      ok=ok && std::isfinite(state.phi.host_data()[c]) &&
          std::isfinite(state.psi.host_data()[c]) &&
          std::isfinite(state.temperature.host_data()[c]) &&
          state.temperature.host_data()[c]>0 &&
          std::isfinite(state.temperature_history.host_data()[c]) &&
          state.temperature_history.host_data()[c]>0;
    const auto why=core::collective_failure(ok,"JointPoreOperator: invalid entry state",g.communicator());
    if (!why.empty()) throw std::invalid_argument(why);
    for (std::size_t c=0;c<n;++c) {
      temp_data[c]=test6_generated::temperature_data(state.temperature.host_data()[c],model);
      auto q=test6_generated::evaluate(state.phi.host_data()[c],
                                      state.psi.host_data()[c],temp_data[c],model);
      C[c]=q.C;m[c]=q.m;
      sq[c]=1/(C[c]/p.dt+2*q.m*(1/(g.hx()*g.hx())+1/(g.hy()*g.hy())));
    }
  }
  void check(const Vec& v,std::size_t size) const {
    bool valid=v.size()==size;
    if (valid) for (double x:v) valid=valid && std::isfinite(x);
    const auto why=core::collective_failure(valid,"JointPoreOperator: invalid vector",g.communicator());
    if (!why.empty()) throw std::runtime_error(why);
  }
  double dot(const Vec& a,const Vec& b) const {
    double local=0,global=0;
    for (std::size_t c=0;c<n;++c) local+=a[c]*b[c];
    MPI_Allreduce(&local,&global,1,MPI_DOUBLE,MPI_SUM,reinterpret_cast<MPI_Comm>(g.communicator()));
    if (!std::isfinite(global)) throw std::runtime_error("JointPoreOperator: nonfinite inner product");
    return global;
  }
  // Two independent inner products in one global reduction. The local sums and
  // their values are unchanged; only the number of synchronizations drops.
  std::pair<double,double> dot2(const Vec& a,const Vec& b,
                                const Vec& c,const Vec& d) const {
    double local[2]={0,0},global[2];
    for (std::size_t i=0;i<n;++i) {
      local[0]+=a[i]*b[i];
      local[1]+=c[i]*d[i];
    }
    MPI_Allreduce(local,global,2,MPI_DOUBLE,MPI_SUM,reinterpret_cast<MPI_Comm>(g.communicator()));
    if (!std::isfinite(global[0]) || !std::isfinite(global[1]))
      throw std::runtime_error("JointPoreOperator: nonfinite packed inner product");
    return {global[0],global[1]};
  }
  void pad(const Vec& v,PaddedVec& p) const {
    const int nx=g.nx(),ny=g.local_ny();
    p.v=&v;p.nx=nx;p.ny=ny;
    p.below.assign(static_cast<std::size_t>(nx),0.0);
    p.above.assign(static_cast<std::size_t>(nx),0.0);
    stats.halo_exchanges+=2;  // one down/up Sendrecv pair
    if (ny<1) return;
    const int below=g.rank()==0?MPI_PROC_NULL:g.rank()-1;
    const int above=g.rank()+1==g.size()?MPI_PROC_NULL:g.rank()+1;
    const auto comm=reinterpret_cast<MPI_Comm>(g.communicator());
    MPI_Sendrecv(v.data(),nx,MPI_DOUBLE,below,0,
                 p.above.data(),nx,MPI_DOUBLE,above,0,comm,MPI_STATUS_IGNORE);
    MPI_Sendrecv(v.data()+static_cast<std::size_t>(nx)*(ny-1),nx,MPI_DOUBLE,above,0,
                 p.below.data(),nx,MPI_DOUBLE,below,0,comm,MPI_STATUS_IGNORE);
  }
  // Exchange the halos of two vectors in one message per direction, storing
  // only the two received rows per vector.
  void pad_two(const Vec& a,const Vec& b,PaddedVec& pa,PaddedVec& pb) const {
    const int nx=g.nx(),ny=g.local_ny();
    pa.v=&a;pa.nx=nx;pa.ny=ny;pa.below.assign(nx,0.0);pa.above.assign(nx,0.0);
    pb.v=&b;pb.nx=nx;pb.ny=ny;pb.below.assign(nx,0.0);pb.above.assign(nx,0.0);
    stats.halo_exchanges+=2;
    if (ny<1) return;
    const int below=g.rank()==0?MPI_PROC_NULL:g.rank()-1;
    const int above=g.rank()+1==g.size()?MPI_PROC_NULL:g.rank()+1;
    const auto comm=reinterpret_cast<MPI_Comm>(g.communicator());
    s_send2.resize(static_cast<std::size_t>(2*nx));
    s_recv2.resize(static_cast<std::size_t>(2*nx));
    std::copy(a.data(),a.data()+nx,s_send2.begin());
    std::copy(b.data(),b.data()+nx,s_send2.begin()+nx);
    MPI_Sendrecv(s_send2.data(),2*nx,MPI_DOUBLE,below,0,
                 s_recv2.data(),2*nx,MPI_DOUBLE,above,0,comm,MPI_STATUS_IGNORE);
    std::copy(s_recv2.begin(),s_recv2.begin()+nx,pa.above.begin());
    std::copy(s_recv2.begin()+nx,s_recv2.begin()+2*nx,pb.above.begin());
    std::copy(a.data()+static_cast<std::size_t>(nx)*(ny-1),
              a.data()+static_cast<std::size_t>(nx)*ny,s_send2.begin());
    std::copy(b.data()+static_cast<std::size_t>(nx)*(ny-1),
              b.data()+static_cast<std::size_t>(nx)*ny,s_send2.begin()+nx);
    MPI_Sendrecv(s_send2.data(),2*nx,MPI_DOUBLE,above,0,
                 s_recv2.data(),2*nx,MPI_DOUBLE,below,0,comm,MPI_STATUS_IGNORE);
    std::copy(s_recv2.begin(),s_recv2.begin()+nx,pa.below.begin());
    std::copy(s_recv2.begin()+nx,s_recv2.begin()+2*nx,pb.below.begin());
  }
  // Exchange the halos of three vectors in one message per direction. Used by
  // the fused Jacobian action, whose phase direction, potential direction and
  // differentiated mobility are all needed by the same structured loop.
  void pad_three(const Vec& a,const Vec& b,const Vec& c,
                 PaddedVec& pa,PaddedVec& pb,PaddedVec& pc) const {
    const int nx=g.nx(),ny=g.local_ny();
    pa.v=&a;pa.nx=nx;pa.ny=ny;pa.below.assign(nx,0.0);pa.above.assign(nx,0.0);
    pb.v=&b;pb.nx=nx;pb.ny=ny;pb.below.assign(nx,0.0);pb.above.assign(nx,0.0);
    pc.v=&c;pc.nx=nx;pc.ny=ny;pc.below.assign(nx,0.0);pc.above.assign(nx,0.0);
    stats.halo_exchanges+=2;
    if (ny<1) return;
    const int below=g.rank()==0?MPI_PROC_NULL:g.rank()-1;
    const int above=g.rank()+1==g.size()?MPI_PROC_NULL:g.rank()+1;
    const auto comm=reinterpret_cast<MPI_Comm>(g.communicator());
    s_send3.resize(static_cast<std::size_t>(3*nx));
    s_recv3.resize(static_cast<std::size_t>(3*nx));
    std::copy(a.data(),a.data()+nx,s_send3.begin());
    std::copy(b.data(),b.data()+nx,s_send3.begin()+nx);
    std::copy(c.data(),c.data()+nx,s_send3.begin()+2*nx);
    MPI_Sendrecv(s_send3.data(),3*nx,MPI_DOUBLE,below,0,
                 s_recv3.data(),3*nx,MPI_DOUBLE,above,0,comm,MPI_STATUS_IGNORE);
    std::copy(s_recv3.begin(),s_recv3.begin()+nx,pa.above.begin());
    std::copy(s_recv3.begin()+nx,s_recv3.begin()+2*nx,pb.above.begin());
    std::copy(s_recv3.begin()+2*nx,s_recv3.begin()+3*nx,pc.above.begin());
    std::copy(a.data()+static_cast<std::size_t>(nx)*(ny-1),
              a.data()+static_cast<std::size_t>(nx)*ny,s_send3.begin());
    std::copy(b.data()+static_cast<std::size_t>(nx)*(ny-1),
              b.data()+static_cast<std::size_t>(nx)*ny,s_send3.begin()+nx);
    std::copy(c.data()+static_cast<std::size_t>(nx)*(ny-1),
              c.data()+static_cast<std::size_t>(nx)*ny,s_send3.begin()+2*nx);
    MPI_Sendrecv(s_send3.data(),3*nx,MPI_DOUBLE,above,0,
                 s_recv3.data(),3*nx,MPI_DOUBLE,below,0,comm,MPI_STATUS_IGNORE);
    std::copy(s_recv3.begin(),s_recv3.begin()+nx,pa.below.begin());
    std::copy(s_recv3.begin()+nx,s_recv3.begin()+2*nx,pb.below.begin());
    std::copy(s_recv3.begin()+2*nx,s_recv3.begin()+3*nx,pc.below.begin());
  }
  // Build the constant phase mobility's halo and harmonic faces once. The
  // operator owns a fixed grid and mobility, so these never change.
  void ensure_ml_faces() const {
    if (face_ml_valid) return;
    if (!cached_ml_valid) {
      pad(ml_vec,cached_ml_padded);
      cached_ml_valid=true;
    }
    face_x_ml.resize(n);
    face_y_ml.resize(n+static_cast<std::size_t>(g.nx()));
    const PaddedVec& mlp=cached_ml_padded;
    for (int j=0;j<g.local_ny();++j) for (int i=0;i<g.nx();++i) {
      const int c=i+g.nx()*j,z=c+g.nx(),gj=j+g.local_y0();
      face_x_ml[c]=(i>0)?test6_generated::harmonic(mlp[z],mlp[z-1]):0.0;
      face_y_ml[c]=(gj>0)?test6_generated::harmonic(mlp[z],mlp[z-g.nx()]):0.0;
      face_y_ml[c+g.nx()]=0.0;
    }
    if (g.local_ny()>0) {
      const int jlast=g.local_ny()-1,gj=g.local_y0()+jlast;
      for (int i=0;i<g.nx();++i) {
        const int c=i+g.nx()*jlast,z=c+g.nx();
        face_y_ml[c+g.nx()]=(gj+1<g.ny())
            ? test6_generated::harmonic(mlp[z],mlp[z+g.nx()]) : 0.0;
      }
    }
    face_ml_valid=true;
  }
  // One row's signed flux sum. Optional dk differentiates the coefficient
  // at fixed u; boundary differentiation uses u-value, not u alone. A caller
  // that already padded `u` may pass it through `u_padded` to avoid a second
  // exchange.
  void diffusion(const Vec& k,const Vec& u,bool dirichlet,double bot,double up,
                 const Vec* dk,Vec& out,const PaddedVec* u_padded=nullptr) const {
    // The linearization mobility's faces are fixed across every Jacobian and
    // preconditioner action, so the cached conductances replace both the halo
    // padding and the harmonic evaluation. Differentiated-mobility actions
    // still need the padded coefficient and the direction derivative.
    const bool is_m=(&k==&m);
    const bool is_ml=(&k==&ml_vec);
    if (is_ml) ensure_ml_faces();
    const bool cached_faces=!dk && ((is_m && face_m_valid) ||
                                    (is_ml && face_ml_valid));
    const PaddedVec* kp_ptr=&s_kp;
    if (!cached_faces) {
      if (is_m && cached_m_valid) {
        kp_ptr=&cached_m_padded;
      } else if (is_ml && cached_ml_valid) {
        kp_ptr=&cached_ml_padded;
      } else {
        pad(k,s_kp);
        if (is_m) {
          cached_m_padded=s_kp;
          cached_m_valid=true;
        } else if (is_ml) {
          cached_ml_padded=s_kp;
          cached_ml_valid=true;
        }
      }
    }
    if (!u_padded) pad(u,s_vp);
    if (dk) pad(*dk,s_dp);
    out.resize(n);
    const int nx=g.nx(),ny=g.local_ny();
    const double ix=1/(g.hx()*g.hx()),iy=1/(g.hy()*g.hy());
    const PaddedVec& kp=*kp_ptr;
    const PaddedVec& vp=u_padded?*u_padded:s_vp;
    const PaddedVec* dp=dk?&s_dp:nullptr;
    // Row pointers keep the halo-only view branch-free inside the hot loop:
    // interior neighbours are `row[i±1]`, and the y neighbours are either the
    // adjacent local row or the one stored halo row.
    const double* kdata=cached_faces?nullptr:kp.v->data();
    const double* ddata=dk?dp->v->data():nullptr;
    const double* udata=vp.v->data();
    #pragma omp parallel for
    for (int j=0;j<ny;++j) {
      const int gj=j+g.local_y0();
      const double* urow=udata+static_cast<std::size_t>(nx)*j;
      const double* ubelow=j>0?urow-nx:vp.below.data();
      const double* uabove=j+1<ny?urow+nx:vp.above.data();
      const double* krow=cached_faces?nullptr:kdata+static_cast<std::size_t>(nx)*j;
      const double* kbelow=cached_faces?nullptr:(j>0?krow-nx:kp.below.data());
      const double* kabove=cached_faces?nullptr:(j+1<ny?krow+nx:kp.above.data());
      const double* drow=dk?ddata+static_cast<std::size_t>(nx)*j:nullptr;
      const double* dbelow=dk?(j>0?drow-nx:dp->below.data()):nullptr;
      const double* dabove=dk?(j+1<ny?drow+nx:dp->above.data()):nullptr;
      for (int i=0;i<nx;++i) {
        const int c=i+nx*j;
        double result=0;
        if (i>0) {
          const double kf=cached_faces?0.0:dk
              ? test6_generated::harmonic_direction(krow[i],krow[i-1],drow[i],drow[i-1])
              : test6_generated::harmonic(krow[i],krow[i-1]);
          result+=cached_faces
              ? (is_ml?face_x_ml[c]:face_x_m[c])*(urow[i]-urow[i-1])*ix
              : kf*(urow[i]-urow[i-1])*ix;
        }
        if (i+1<nx) {
          const double kf=cached_faces?0.0:dk
              ? test6_generated::harmonic_direction(krow[i],krow[i+1],drow[i],drow[i+1])
              : test6_generated::harmonic(krow[i],krow[i+1]);
          result+=cached_faces
              ? (is_ml?face_x_ml[c+1]:face_x_m[c+1])*(urow[i]-urow[i+1])*ix
              : kf*(urow[i]-urow[i+1])*ix;
        }
        if (gj>0) {
          const double kf=cached_faces?0.0:dk
              ? test6_generated::harmonic_direction(krow[i],kbelow[i],drow[i],dbelow[i])
              : test6_generated::harmonic(krow[i],kbelow[i]);
          result+=cached_faces
              ? (is_ml?face_y_ml[c]:face_y_m[c])*(urow[i]-ubelow[i])*iy
              : kf*(urow[i]-ubelow[i])*iy;
        } else if (dirichlet) result+=2*(dk?(*dk)[c]:k[c])*(u[c]-bot)*iy;
        if (gj+1<g.ny()) {
          const double kf=cached_faces?0.0:dk
              ? test6_generated::harmonic_direction(krow[i],kabove[i],drow[i],dabove[i])
              : test6_generated::harmonic(krow[i],kabove[i]);
          result+=cached_faces
              ? (is_ml?face_y_ml[c+nx]:face_y_m[c+nx])*(urow[i]-uabove[i])*iy
              : kf*(urow[i]-uabove[i])*iy;
        } else if (dirichlet) result+=2*(dk?(*dk)[c]:k[c])*(u[c]-up)*iy;
        out[c]=result;
      }
    }
  }
  // Apply the four Jacobian flux blocks in one structured pass. All five
  // inputs are already halo-padded by the caller; each output keeps exactly
  // the same face order as the separate `diffusion` calls it replaces, so the
  // block arithmetic (not only the equations) is preserved.
  void fused_block_action(const Vec& psi_dir,const Vec& psin,
                          const Vec& dv,const Vec& dm,
                          const PaddedVec& f_p,const PaddedVec& psi_p,
                          const PaddedVec& psin_p,
                          const PaddedVec& dv_p,const PaddedVec& dm_p,
                          Vec& fp,Vec& fq,Vec& fm,Vec& fminc) const {
    ensure_ml_faces();
    fp.resize(n);fq.resize(n);fm.resize(n);fminc.resize(n);
    const int nx=g.nx(),ny=g.local_ny();
    const double ix=1/(g.hx()*g.hx()),iy=1/(g.hy()*g.hy());
    const PaddedVec& mp=cached_m_padded;
    const double* mdata=mp.v->data();
    const double* fdata=f_p.v->data(),* qdata=psi_p.v->data();
    const double* psdata=psin_p.v->data(),* dvdata=dv_p.v->data();
    const double* dmdata=dm_p.v->data();
    #pragma omp parallel for
    for (int j=0;j<ny;++j) {
      const int gj=j+g.local_y0();
      const std::size_t row=static_cast<std::size_t>(nx);
      const double* mrow=mdata+row*j;
      const double* mbelow=j>0?mrow-nx:mp.below.data();
      const double* mabove=j+1<ny?mrow+nx:mp.above.data();
      const double* frow=fdata+row*j;
      const double* fbelow=j>0?frow-nx:f_p.below.data();
      const double* fabove=j+1<ny?frow+nx:f_p.above.data();
      const double* qrow=qdata+row*j;
      const double* qbelow=j>0?qrow-nx:psi_p.below.data();
      const double* qabove=j+1<ny?qrow+nx:psi_p.above.data();
      const double* psrow=psdata+row*j;
      const double* psbelow=j>0?psrow-nx:psin_p.below.data();
      const double* psabove=j+1<ny?psrow+nx:psin_p.above.data();
      const double* dvrow=dvdata+row*j;
      const double* dvbelow=j>0?dvrow-nx:dv_p.below.data();
      const double* dvabove=j+1<ny?dvrow+nx:dv_p.above.data();
      const double* dmrow=dmdata+row*j;
      const double* dmbelow=j>0?dmrow-nx:dm_p.below.data();
      const double* dmabove=j+1<ny?dmrow+nx:dm_p.above.data();
      for (int i=0;i<nx;++i) {
        const int c=i+nx*j;
        double rfp=0,rfq=0,rfm=0,rfmi=0;
        if (i>0) {
          rfp+=face_x_ml[c]*(frow[i]-frow[i-1])*ix;
          rfq+=face_x_m[c]*(qrow[i]-qrow[i-1])*ix;
          const double kfm=test6_generated::harmonic_direction(
              mrow[i],mrow[i-1],dmrow[i],dmrow[i-1]);
          rfm+=kfm*(psrow[i]-psrow[i-1])*ix;
          rfmi+=kfm*(dvrow[i]-dvrow[i-1])*ix;
        }
        if (i+1<nx) {
          rfp+=face_x_ml[c+1]*(frow[i]-frow[i+1])*ix;
          rfq+=face_x_m[c+1]*(qrow[i]-qrow[i+1])*ix;
          const double kfm=test6_generated::harmonic_direction(
              mrow[i],mrow[i+1],dmrow[i],dmrow[i+1]);
          rfm+=kfm*(psrow[i]-psrow[i+1])*ix;
          rfmi+=kfm*(dvrow[i]-dvrow[i+1])*ix;
        }
        if (gj>0) {
          rfp+=face_y_ml[c]*(frow[i]-fbelow[i])*iy;
          rfq+=face_y_m[c]*(qrow[i]-qbelow[i])*iy;
          const double kfm=test6_generated::harmonic_direction(
              mrow[i],mbelow[i],dmrow[i],dmbelow[i]);
          rfm+=kfm*(psrow[i]-psbelow[i])*iy;
          rfmi+=kfm*(dvrow[i]-dvbelow[i])*iy;
        } else {
          // The phase block has no Dirichlet y closure. The three potential
          // blocks do; their boundary data are zero, bottom/top and zero.
          rfq+=2*m[c]*(psi_dir[c]-0.0)*iy;
          rfm+=2*dm[c]*(psin[c]-bottom)*iy;
          rfmi+=2*dm[c]*(dv[c]-0.0)*iy;
        }
        if (gj+1<g.ny()) {
          rfp+=face_y_ml[c+nx]*(frow[i]-fabove[i])*iy;
          rfq+=face_y_m[c+nx]*(qrow[i]-qabove[i])*iy;
          const double kfm=test6_generated::harmonic_direction(
              mrow[i],mabove[i],dmrow[i],dmabove[i]);
          rfm+=kfm*(psrow[i]-psabove[i])*iy;
          rfmi+=kfm*(dvrow[i]-dvabove[i])*iy;
        } else {
          rfq+=2*m[c]*(psi_dir[c]-0.0)*iy;
          rfm+=2*dm[c]*(psin[c]-top)*iy;
          rfmi+=2*dm[c]*(dv[c]-0.0)*iy;
        }
        fp[c]=rfp;fq[c]=rfq;fm[c]=rfm;fminc[c]=rfmi;
      }
    }
  }
  const std::vector<Coeff>& evaluate(const Vec& u,Vec& f,Vec& ps,Vec& mobility) const {
    check(u,2*n);
    f.resize(n);ps.resize(n);mobility.resize(n);
    s_coeff.resize(n);
    #pragma omp parallel for
    for (std::size_t c=0;c<n;++c) {
      f[c]=state.phi.host_data()[c]+u[c];
      ps[c]=state.psi.host_data()[c]+u[n+c];
      s_coeff[c]=test6_generated::evaluate(f[c],ps[c],temp_data[c],model);
      mobility[c]=s_coeff[c].m;
    }
    check(mobility,n);
    return s_coeff;
  }
};
/// \endcond

JointPoreOperator::JointPoreOperator(const core::BoundaryGrid& g,const PoreMigration& m,
    const BoundaryPoreStepParams& p,const BoundaryPoreState& st)
    :impl_(std::make_unique<Impl>(g,m,p,st)) {}
JointPoreOperator::~JointPoreOperator()=default;

void JointPoreOperator::residual(const Vec& u,Vec& out,bool scaled) const {
  const auto& a=*impl_;
  ++a.stats.residual_evaluations;
  const auto& cf=a.evaluate(u,a.s_phi,a.s_psi,a.s_mob);
  a.diffusion(a.ml_vec,a.s_phi,false,0,0,nullptr,a.s_fp);
  // Split the affine potential exactly. Adding a tiny increment to a large
  // negative psi_eq and then differencing neighbours manufactures an O(ulp)
  // staircase; it is not a Newton residual of the increment being solved.
  a.s_psin.assign(a.state.psi.host_data(),a.state.psi.host_data()+a.n);
  a.s_dv.assign(u.begin()+a.n,u.end());
  // Accepted psi is fixed for this operator, so its halo is exchanged once;
  // the increment changes with every residual call and invalidates its cache.
  if (!a.cached_psin_valid) {
    a.pad(a.s_psin,a.cached_psin_padded);
    a.cached_psin_valid=true;
  }
  a.cached_dv_valid=false;
  a.diffusion(a.s_mob,a.s_psin,true,a.bottom,a.top,nullptr,a.s_base_flux,
              &a.cached_psin_padded);
  a.diffusion(a.s_mob,a.s_dv,true,0,0,nullptr,a.s_inc_flux);
  out.resize(2*a.n);
  #pragma omp parallel for
  for (std::size_t c=0;c<a.n;++c) {
    const double dT=(a.state.temperature.host_data()[c]-a.state.temperature_history.host_data()[c])/a.p.dt;
    const auto base=test6_generated::evaluate(a.s_phi[c],a.s_psin[c],a.temp_data[c],a.model);
    const double phase=base.phase+base.phase_psi*a.s_dv[c];
    const double theta=base.theta+base.theta_psi*a.s_dv[c];
    out[c]=(u[c]/a.p.dt+a.s_fp[c]+phase)*(scaled?a.sp[c]:1);
    out[a.n+c]=(a.C[c]*a.s_dv[c]/a.p.dt+a.s_base_flux[c]+a.s_inc_flux[c]+cf[c].L*u[c]/a.p.dt+
                 theta*dT)*(scaled?a.sq[c]:1);
  }
  a.check(out,2*a.n);
}

void JointPoreOperator::linearize(const Vec& u) {
  auto& a=*impl_;
  a.cached_m_valid=false;
  a.face_m_valid=false;
  a.cached_dv_valid=false;
  a.evaluate(u,a.phi,a.psi,a.m);
  std::copy(a.s_coeff.begin(),a.s_coeff.end(),a.coeff.begin());
  std::copy(u.begin(),u.end(),a.inc.begin());
  for (std::size_t c=0;c<a.n;++c) {
    const auto& q=a.coeff[c];
    const double dT=(a.state.temperature.host_data()[c]-a.state.temperature_history.host_data()[c])/a.p.dt;
    a.A[c]=1/a.p.dt+q.phase_f;
    a.B[c]=q.phase_psi;
    a.G[c]=q.L/a.p.dt+q.L_f*u[c]/a.p.dt+q.theta_f*dT;
    a.D[c]=a.C[c]/a.p.dt+q.theta_psi*dT;
    const double ap=std::max(std::abs(a.A[c]),1/a.p.dt);
    a.schur[c]=std::max(std::abs(a.D[c]-a.G[c]*a.B[c]/ap),a.C[c]/a.p.dt);
  }
  a.pad(a.m,a.cached_m_padded);
  a.cached_m_valid=true;
  a.face_x_m.resize(a.n);
  // One extra row: the above-face of the last local row uses the above halo.
  a.face_y_m.resize(a.n+static_cast<std::size_t>(a.g.nx()));
  const Impl::PaddedVec& mp=a.cached_m_padded;
  for (int j=0;j<a.g.local_ny();++j) for (int i=0;i<a.g.nx();++i) {
    const int c=i+a.g.nx()*j,z=c+a.g.nx(),gj=j+a.g.local_y0();
    const double fx=(i>0)?test6_generated::harmonic(mp[z],mp[z-1]):0.0;
    const double fy=(gj>0)?test6_generated::harmonic(mp[z],mp[z-a.g.nx()]):0.0;
    a.face_x_m[c]=fx;
    a.face_y_m[c]=fy;
    double diag=a.schur[c];
    if (i>0) diag+=fx/(a.g.hx()*a.g.hx());
    if (i+1<a.g.nx()) diag+=test6_generated::harmonic(mp[z],mp[z+1])/(a.g.hx()*a.g.hx());
    diag+=(gj>0?fy:2*mp[z])/(a.g.hy()*a.g.hy());
    diag+=(gj+1<a.g.ny()?test6_generated::harmonic(mp[z],mp[z+a.g.nx()]):2*mp[z])/(a.g.hy()*a.g.hy());
    a.diagonal[c]=diag;
  }
  // The last local row's above-face is not the next row's below-face (there is
  // no next row); it reads the above halo. Interior rows reuse the next row's
  // below-face, which is the same symmetric harmonic value.
  if (a.g.local_ny()>0) {
    const int jlast=a.g.local_ny()-1;
    const int gj=a.g.local_y0()+jlast;
    for (int i=0;i<a.g.nx();++i) {
      const int c=i+a.g.nx()*jlast,z=c+a.g.nx();
      a.face_y_m[c+a.g.nx()]=(gj+1<a.g.ny())
          ? test6_generated::harmonic(mp[z],mp[z+a.g.nx()]) : 0.0;
    }
  }
  a.face_m_valid=true;
  if (a.p.schur_pc==SchurPreconditioner::Spectral) {
    // Constant-coefficient reference for the opt-in spectral preconditioner:
    // midpoint of the GLOBAL Schur mass and mobility extremes, like the heat
    // reference conductivity. Computed once per linearization.
    double smin=a.schur[0],smax=a.schur[0],mmin=a.m[0],mmax=a.m[0];
    for (std::size_t c=1;c<a.n;++c) {
      smin=std::min(smin,a.schur[c]);smax=std::max(smax,a.schur[c]);
      mmin=std::min(mmin,a.m[c]);mmax=std::max(mmax,a.m[c]);
    }
    double gmin[2]={smin,mmin},gmax[2]={smax,mmax},lo[2],hi[2];
    const auto comm=reinterpret_cast<MPI_Comm>(a.g.communicator());
    MPI_Allreduce(gmin,lo,2,MPI_DOUBLE,MPI_MIN,comm);
    MPI_Allreduce(gmax,hi,2,MPI_DOUBLE,MPI_MAX,comm);
    a.schur_mass_ref=0.5*(lo[0]+hi[0]);
    a.schur_scale_ref=0.5*(lo[1]+hi[1]);
    if (!(a.schur_mass_ref>0.0 || a.schur_scale_ref>0.0) ||
        !std::isfinite(a.schur_mass_ref) || !std::isfinite(a.schur_scale_ref))
      throw std::runtime_error("JointPoreOperator: spectral Schur reference is singular");
    if (!a.schur_transform)
      a.schur_transform=std::make_unique<fft::DistributedRealTransform>(
          a.g,fft::RealBasis::CosineII,fft::RealBasis::SineII);
  }
  // Freeze the accepted-potential and increment halos for every Jacobian
  // action until the next linearization; they are constants of one Newton
  // correction, unlike the trial mobility in a residual.
  a.s_psin.assign(a.state.psi.host_data(),a.state.psi.host_data()+a.n);
  a.s_dv.assign(a.inc.begin()+a.n,a.inc.end());
  a.pad_two(a.s_psin,a.s_dv,a.cached_psin_padded,a.cached_dv_padded);
  a.cached_psin_valid=true;
  a.cached_dv_valid=true;
  a.check(a.diagonal,a.n);
  a.linearized=true;
}

void JointPoreOperator::jacobian(const Vec& v,Vec& out,bool scaled) const {
  const auto& a=*impl_;a.check(v,2*a.n);
  if (!a.linearized) throw std::logic_error("JointPoreOperator: linearize before action");
  ++a.stats.jacobian_actions;
  a.s_f.assign(v.begin(),v.begin()+a.n);
  a.s_psi_dir.assign(v.begin()+a.n,v.end());
  a.s_dm.resize(a.n);
  for (std::size_t c=0;c<a.n;++c) a.s_dm[c]=a.coeff[c].m_f*a.s_f[c];
  // One packed exchange carries all three vectors that vary per action; the
  // accepted-potential/increment halos were frozen by `linearize`.
  a.pad_three(a.s_f,a.s_psi_dir,a.s_dm,
              a.s_f_padded,a.s_psi_padded,a.s_dm_padded);
  if (!a.cached_dv_valid) {
    a.s_dv.assign(a.inc.begin()+a.n,a.inc.end());
    a.pad(a.s_dv,a.cached_dv_padded);
    a.cached_dv_valid=true;
  }
  if (!a.cached_psin_valid) {
    a.s_psin.assign(a.state.psi.host_data(),a.state.psi.host_data()+a.n);
    a.pad(a.s_psin,a.cached_psin_padded);
    a.cached_psin_valid=true;
  }
  a.fused_block_action(a.s_psi_dir,a.s_psin,a.s_dv,a.s_dm,
                       a.s_f_padded,a.s_psi_padded,
                       a.cached_psin_padded,a.cached_dv_padded,a.s_dm_padded,
                       a.s_fp,a.s_fq,a.s_fm,a.s_fm_inc);
  out.resize(2*a.n);
  #pragma omp parallel for
  for (std::size_t c=0;c<a.n;++c) {
    out[c]=(a.A[c]*a.s_f[c]+a.B[c]*a.s_psi_dir[c]+a.s_fp[c])*(scaled?a.sp[c]:1);
    out[a.n+c]=(a.G[c]*a.s_f[c]+a.D[c]*a.s_psi_dir[c]+a.s_fq[c]+a.s_fm[c]+a.s_fm_inc[c])*(scaled?a.sq[c]:1);
  }
  a.check(out,2*a.n);
}

void JointPoreOperator::precondition(const Vec& rhs,Vec& out) const {
  const auto& a=*impl_;a.check(rhs,2*a.n);
  if (!a.linearized) throw std::logic_error("JointPoreOperator: linearize before precondition");
  ++a.stats.preconditioner_applications;
  a.s_pr.resize(a.n);a.s_px.assign(a.n,0.0);a.s_pz.resize(a.n);a.s_pdir.resize(a.n);
  a.s_pb.resize(a.n);a.s_pap.resize(a.n);a.s_pinv.resize(a.n);
  Vec& r=a.s_pr;Vec& x=a.s_px;Vec& z=a.s_pz;Vec& dir=a.s_pdir;
  Vec& b=a.s_pb;Vec& ap=a.s_pap;Vec& inv=a.s_pinv;
  for (std::size_t c=0;c<a.n;++c) {
    inv[c]=1/std::max(std::abs(a.A[c]),1/a.p.dt);
    b[c]=rhs[a.n+c]/a.sq[c]-a.G[c]*rhs[c]/a.sp[c]*inv[c];
    r[c]=b[c];
  }
  // Default Jacobi inner preconditioner; opt-in P9 spectral reference inverse.
  const auto apply_z=[&](const Vec& rr,Vec& zz) {
    if (a.p.schur_pc==SchurPreconditioner::Spectral) {
      a.schur_transform->apply_inverse(rr.data(),zz.data(),
                                       a.schur_mass_ref,a.schur_scale_ref);
    } else {
      for (std::size_t c=0;c<a.n;++c) zz[c]=rr[c]/a.diagonal[c];
    }
  };
  apply_z(r,z);dir=z;
  const double bnorm=std::sqrt(a.dot(b,b));
  double rz=a.dot(r,z);
  // The approximate SPD Schur solve is bounded, deliberately inexact.
  // FGMRES checks the full nonsymmetric linear residual independently.
  int schur_used=0;
  bool schur_converged=false;
  for (int it=0;it<a.p.schur_max_iter && bnorm>0;++it) {
    ++schur_used;
    a.diffusion(a.m,dir,true,0,0,nullptr,ap);
    for (std::size_t c=0;c<a.n;++c) ap[c]+=a.schur[c]*dir[c];
    const double pap=a.dot(dir,ap);
    if (!(pap>0) || !(rz>0)) break;
    const double alpha=rz/pap;
    for (std::size_t c=0;c<a.n;++c) {x[c]+=alpha*dir[c];r[c]-=alpha*ap[c];}
    // Form the Jacobi vector before the packed reduction: `r.r` and `r.z` are
    // independent, so one Allreduce carries both. On a terminating iteration
    // this does slightly more local work than the old early exit, but saves a
    // synchronization on every continuing inner PCG iteration.
    apply_z(r,z);
    const auto rr_next=a.dot2(r,r,r,z);
    if (std::sqrt(rr_next.first)<=a.p.schur_rtol*bnorm) {schur_converged=true;break;}
    const double next=rr_next.second,beta=next/rz;
    for (std::size_t c=0;c<a.n;++c) dir[c]=z[c]+beta*dir[c];
    rz=next;
  }
  a.stats.schur_iterations+=static_cast<std::size_t>(schur_used);
  if (bnorm>0 && !schur_converged && schur_used==a.p.schur_max_iter)
    ++a.stats.schur_cap_hits;
  out.resize(2*a.n);
  for (std::size_t c=0;c<a.n;++c) {
    out[c]=inv[c]*(rhs[c]/a.sp[c]-a.B[c]*x[c]);
    out[a.n+c]=x[c];
  }
  a.check(out,2*a.n);
}

std::pair<double,double> JointPoreOperator::norms(const Vec& r) const {
  const auto& a=*impl_;a.check(r,2*a.n);
  double local[2]={0,0},total[2];
  for (std::size_t c=0;c<a.n;++c) {local[0]+=r[c]*r[c];local[1]+=r[a.n+c]*r[a.n+c];}
  MPI_Allreduce(local,total,2,MPI_DOUBLE,MPI_SUM,reinterpret_cast<MPI_Comm>(a.g.communicator()));
  const double count=static_cast<double>(a.g.nx())*a.g.ny();
  return {std::sqrt(total[0]/count),std::sqrt(total[1]/count)};
}

const JointPoreStats& JointPoreOperator::stats() const { return impl_->stats; }
}  // namespace alouette::time
