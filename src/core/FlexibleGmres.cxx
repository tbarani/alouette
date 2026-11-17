// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file FlexibleGmres.cxx
 * \brief Two-pass Arnoldi FGMRES with global dots and true-residual acceptance.
 * \author Tommaso Barani
 */
#include "alouette/core/FlexibleGmres.h"
#include "alouette/core/Collective.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <mpi.h>

namespace alouette::core {
namespace {
double dot(const KrylovVector& a, const KrylovVector& b, void* comm) {
  double sum=0, global=0;
  for (std::size_t c=0;c<a.size();++c) sum+=a[c]*b[c];
  MPI_Allreduce(&sum,&global,1,MPI_DOUBLE,MPI_SUM,reinterpret_cast<MPI_Comm>(comm));
  if (!std::isfinite(global)) throw std::runtime_error("FGMRES: nonfinite dot product");
  return global;
}
/// Size the reusable storage for restart `m` and local vector length `n`.
void prepare_workspace(FlexibleGmresWorkspace& w, int m, std::size_t n) {
  const std::size_t ms=static_cast<std::size_t>(m);
  w.v.resize(ms+1);
  for (auto& v:w.v) v.resize(n);
  w.z.resize(ms);
  for (auto& z:w.z) z.resize(n);
  w.h.resize((ms+1)*ms);
  w.cs.resize(ms);
  w.sn.resize(ms);
  w.g.resize(ms+1);
  w.y.resize(ms+1);
  w.r.resize(n);
  w.ax.resize(n);
  w.w.resize(n);
}
}
int flexible_gmres(const KrylovAction& apply, const KrylovAction& precondition,
                   const KrylovVector& rhs, KrylovVector& x, void* comm,
                   FlexibleGmresParams p, FlexibleGmresStats* stats,
                   FlexibleGmresWorkspace* workspace) {
  auto why=collective_failure(p.restart>0 && p.max_iter>0 && p.rtol>0 && p.rtol<1,
                              "FGMRES: invalid controls",comm);
  if (!why.empty()) throw std::invalid_argument(why);
  double controls[3]={static_cast<double>(p.restart),static_cast<double>(p.max_iter),p.rtol};
  double lo[3],hi[3];
  MPI_Allreduce(controls,lo,3,MPI_DOUBLE,MPI_MIN,reinterpret_cast<MPI_Comm>(comm));
  MPI_Allreduce(controls,hi,3,MPI_DOUBLE,MPI_MAX,reinterpret_cast<MPI_Comm>(comm));
  if (!std::equal(lo,lo+3,hi)) throw std::invalid_argument("FGMRES: rank-disagreeing controls");
  const auto n=rhs.size();
  const int m=std::min(p.restart,p.max_iter);
  const double bnorm=std::sqrt(dot(rhs,rhs,comm));
  x.assign(n,0);
  if (stats) *stats=FlexibleGmresStats{};
  if (bnorm==0) return 0;
  FlexibleGmresWorkspace local_workspace;
  FlexibleGmresWorkspace& ws=workspace?*workspace:local_workspace;
  prepare_workspace(ws,m,n);
  const double stop=p.rtol*bnorm;
  KrylovVector& r=ws.r;
  KrylovVector& ax=ws.ax;
  KrylovVector& w=ws.w;
  r=rhs;
  int total=0;
  while (total<p.max_iter) {
    const double beta=std::sqrt(dot(r,r,comm));
    if (beta<=stop) {
      if (stats) stats->iterations=total;
      return total;
    }
    if (stats) ++stats->restarts;
    std::vector<KrylovVector>& v=ws.v;
    std::vector<KrylovVector>& z=ws.z;
    std::vector<double>& h=ws.h;
    std::vector<double>& cs=ws.cs;
    std::vector<double>& sn=ws.sn;
    std::vector<double>& g=ws.g;
    std::fill(h.begin(),h.end(),0.0);
    std::fill(g.begin(),g.end(),0.0);
    const auto H=[&](int i,int j)->double& {
      return h[static_cast<std::size_t>(i)+
               static_cast<std::size_t>(m+1)*static_cast<std::size_t>(j)];
    };
    for (std::size_t c=0;c<n;++c) v[0][c]=r[c]/beta;
    g[0]=beta;
    int used=0;
    for (int j=0;j<m && total<p.max_iter;++j) {
      precondition(v[j],z[j]);
      apply(z[j],w);
      if (stats) { ++stats->preconditioner_calls; ++stats->operator_calls; }
      ++total; used=j+1;
      for (int pass=0;pass<2;++pass) for (int i=0;i<=j;++i) {
        const double t=dot(w,v[i],comm);
        H(i,j)+=t;
        for (std::size_t c=0;c<n;++c) w[c]-=t*v[i][c];
      }
      const double tail=H(j+1,j)=std::sqrt(dot(w,w,comm));
      if (tail>0) for (std::size_t c=0;c<n;++c) v[j+1][c]=w[c]/tail;
      for (int i=0;i<j;++i) {
        const double t=cs[i]*H(i,j)+sn[i]*H(i+1,j);
        H(i+1,j)=-sn[i]*H(i,j)+cs[i]*H(i+1,j); H(i,j)=t;
      }
      const double length=std::hypot(H(j,j),H(j+1,j));
      if (!(length>0)) throw std::runtime_error("FGMRES: singular Arnoldi factor");
      cs[j]=H(j,j)/length;sn[j]=H(j+1,j)/length;
      H(j,j)=length;H(j+1,j)=0;
      g[j+1]=-sn[j]*g[j];g[j]*=cs[j];
      if (std::abs(g[j+1])<=stop || tail==0) break;
    }
    std::vector<double>& y=ws.y;
    for (int i=0;i<used;++i) y[i]=g[i];
    for (int i=used-1;i>=0;--i) {
      for (int j=i+1;j<used;++j) y[i]-=H(i,j)*y[j];
      y[i]/=H(i,i);
    }
    for (int j=0;j<used;++j) for (std::size_t c=0;c<n;++c) x[c]+=z[j][c]*y[j];
    apply(x,ax);
    if (stats) { ++stats->operator_calls; ++stats->true_residual_checks; }
    for (std::size_t c=0;c<n;++c) r[c]=rhs[c]-ax[c];
    if (std::sqrt(dot(r,r,comm))<=stop) {
      if (stats) stats->iterations=total;
      return total;
    }
  }
  throw std::runtime_error("FGMRES: iteration cap exhausted (true residual)");
}
}  // namespace alouette::core
