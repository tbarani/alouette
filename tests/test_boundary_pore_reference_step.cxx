// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_boundary_pore_reference_step.cxx
 * \brief Serial prescribed-endpoint test6 FV residual and heat-stage export.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/core/BoundaryGrid.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/thermal/BoundaryConduction.h"
#include <nlohmann/json.hpp>
#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Vec = std::vector<double>;
using Arrays = std::map<std::string, Vec>;
constexpr int kNx=10, kNy=20, kN=kNx*kNy;
constexpr double kPi=3.14159265358979323846, kLx=5e-5, kLy=1e-4, kDt=1e-9;
constexpr double kHx=kLx/kNx, kHy=kLy/kNy;

// Cell-row assembly, deliberately separate from Python's face-once oracle.
Vec diffusion(const Vec& k, const Vec& u, bool dirichlet) {
  Vec r(kN,0.0);
  for(int j=0;j<kNy;++j) for(int i=0;i<kNx;++i) {
    const int c=i+kNx*j;
    const auto bond=[&](int d,double h) {
      const double sum=k[c]+k[d];
      if(sum>0.0) r[c]+=2*k[c]*k[d]/sum*(u[c]-u[d])/(h*h);
    };
    if(i>0) bond(c-1,kHx);
    if(i+1<kNx) bond(c+1,kHx);
    if(j>0) bond(c-kNx,kHy);
    else if(dirichlet) r[c]+=2*k[c]*u[c]/(kHy*kHy);
    if(j+1<kNy) bond(c+kNx,kHy);
    else if(dirichlet) r[c]+=2*k[c]*u[c]/(kHy*kHy);
  }
  return r;
}
Vec boundary(const Vec& k,double bottom,double top) {
  Vec r(kN,0.0);
  for(int i=0;i<kNx;++i) {
    r[i]+=2*k[i]*bottom/(kHy*kHy);
    const int c=i+kNx*(kNy-1);
    r[c]+=2*k[c]*top/(kHy*kHy);
  }
  return r;
}
Arrays joint(const alouette::PoreMigration& m,const Arrays& s,double bottom,double top) {
  Arrays t;
  for(const auto* name:{"phase_mass","phase_diffusion","phase_barrier","phase_driving",
      "potential_capacity","potential_diffusion","potential_phase_history",
      "potential_temperature_history","potential_boundary_rhs","R_phi","R_psi"}) t[name]=Vec(kN);
  const auto& p=m.params();
  Vec mob(kN),ones(kN,1.0);
  for(int c=0;c<kN;++c) mob[c]=m.potential_mobility(s.at("phi")[c],s.at("T_a")[c]);
  const auto ap=diffusion(ones,s.at("phi"),false);
  t["potential_diffusion"]=diffusion(mob,s.at("psi"),true);
  t["potential_boundary_rhs"]=boundary(mob,m.psi_eq(bottom),m.psi_eq(top));
  for(int c=0;c<kN;++c) {
    const double f=s.at("phi")[c],T=s.at("T_a")[c],psi=s.at("psi")[c];
    const double df=(f-s.at("phi_n")[c])/kDt;
    t["phase_mass"][c]=df;
    t["phase_diffusion"][c]=p.mobility*m.lambda()*ap[c];
    t["phase_barrier"][c]=p.mobility*m.double_well_prime(f);
    t["phase_driving"][c]=-p.mobility*alouette::PoreMigration::interpolation_prime(f)*
        p.rhos*T*(psi-m.psi_eq(T));
    t["potential_capacity"][c]=T*m.susceptibility(s.at("phi_n")[c],T)*
        (psi-s.at("psi_n")[c])/kDt;
    t["potential_phase_history"][c]=p.xi*p.rhos_tilde*
        alouette::PoreMigration::interpolation_prime(f)*df;
    t["potential_temperature_history"][c]=m.theta_ref(f,psi,T)*
        (T-s.at("T_b")[c])/kDt;
    t["R_phi"][c]=df+t["phase_diffusion"][c]+t["phase_barrier"][c]+t["phase_driving"][c];
    t["R_psi"][c]=t["potential_capacity"][c]+t["potential_diffusion"][c]-
        t["potential_boundary_rhs"][c]+t["potential_phase_history"][c]+
        t["potential_temperature_history"][c];
  }
  return t;
}

void probe(const std::string& name,const std::string& path) {
  if(name!="equilibrium" && name!="barrier" && name!="driving" && name!="coupled")
    throw std::invalid_argument("unknown case");
  alouette::PoreMigrationParams p;
  p.rhos=p.rhos_tilde=3.91e4;
  const alouette::PoreMigration base(p);
  p.mobility=p.diffusivity_vapor/1.5/(p.thickness*p.thickness)/
      base.a_vap(p.temp_ref)/p.rhos/p.rhos_tilde;
  const alouette::PoreMigration m(p);
  Arrays s;
  for(const auto* key:{"x","y","phi_n","psi_n","phi","psi","T_a","T_b",
      "direction_phi","direction_psi"}) s[key]=Vec(kN);
  const bool coupled=name=="coupled";
  const double bottom=coupled?2005:2000,top=coupled?1995:2000;
  for(int j=0;j<kNy;++j) for(int i=0;i<kNx;++i) {
    const int c=i+kNx*j;
    const double X=(i+0.5)/kNx,Y=(j+0.5)/kNy;
    const double mode=std::cos(kPi*X)*std::cos(2*kPi*Y);
    const double bump=std::pow(std::sin(kPi*Y),2)*(1+0.2*std::cos(kPi*X));
    s["x"][c]=X*kLx;s["y"][c]=Y*kLy;
    s["phi_n"][c]=coupled?0.5+0.2*mode:(name=="barrier"?0.25:(name=="driving"?0.5:0));
    s["phi"][c]=s["phi_n"][c]+(coupled?1e-10*mode:0);
    s["T_a"][c]=coupled?2005-10*Y+0.1*std::cos(kPi*X)*std::sin(kPi*Y):2000;
    s["T_b"][c]=s["T_a"][c]-(coupled?0.5*std::sin(kPi*Y):0);
    s["psi_n"][c]=m.psi_eq(s["T_a"][c]);
    s["psi"][c]=s["psi_n"][c]+((coupled||name=="driving")?bump:0);
    s["direction_phi"][c]=1e-7*mode;s["direction_psi"][c]=bump;
  }
  nlohmann::json out;
  out["schema"]="pore-test6-step-v1";
  out["fixture"]="test6-uniform-defaults-v1";
  out["source_manifest"]="PoroMigration:026b99b737ecd733ef6d2dc3b9f7c9561ad7f71f;SLOTH:46e7b1179f9652074ec12a23a149221ae4f07929";
  out["discretization"]="cell-centred-FV-harmonic-half-cell-v1";
  out["case"]=name;out["grid"]={{"nx",kNx},{"ny",kNy},{"lx",kLx},{"ly",kLy}};
  out["dt"]=kDt;out["boundary"]={{"bottom",bottom},{"top",top}};
  out["parameters"]={{"R",p.gas_constant},{"NA",p.avogadro},{"H",p.planck},
      {"molar_mass",p.molar_mass_uo2},{"lnp0",32.5081},{"hv",p.evap_enthalpy},
      {"k",p.curvature_ratio},{"xi",p.xi},{"D",p.diffusivity_vapor},
      {"rs",p.rhos},{"rsl",p.rhos_tilde},{"M",p.mobility},
      {"lambda",m.lambda()},{"omega",m.omega()},{"ks",p.kappa_s},{"kg",p.kappa_g}};
  out["states"]=s;out["joint_terms"]=joint(m,s,bottom,top);
  // Probe the joint endpoint, then execute only the real steady-heat stage.
  alouette::core::BoundaryGrid grid(kNx,kNy,kLx,kLy,alouette::Runtime::mpi_comm());
  alouette::thermal::BoundaryData faces;
  faces.y_faces=alouette::thermal::FaceKind::Dirichlet;faces.bottom=bottom;faces.top=top;
  alouette::thermal::BoundaryConduction heat(grid,faces);
  alouette::Field<double> k("k",kNx,kNy),source("source",kNx,kNy);
  Arrays post;
  for(const auto* key:{"T_new","rho_raw","rho_model","thermal_diffusion",
      "thermal_boundary_rhs","thermal_latent","R_heat"}) post[key]=Vec(kN);
  Vec kv(kN);
  for(int c=0;c<kN;++c) {
    kv[c]=k.host_data()[c]=m.conductivity(s["phi"][c]);
    source.host_data()[c]=post["thermal_latent"][c]=p.evap_enthalpy*p.xi*p.rhos_tilde*
        (s["phi"][c]-s["phi_n"][c])/kDt;
  }
  heat.set_conductivity(k);heat.set_source(source);heat.solve(5000,1e-13,1e-12);
  for(int c=0;c<kN;++c) {
    const double T=post["T_new"][c]=heat.temperature().host_data()[c];
    if(!(T>0) || !std::isfinite(T)) throw std::runtime_error("invalid post-heat T");
    post["rho_model"][c]=m.rho_of(s["phi"][c],s["psi"][c],T);
    const double h=alouette::PoreMigration::interpolation(s["phi"][c]);
    const double delta=T*(s["psi"][c]-m.psi_eq(T));
    post["rho_raw"][c]=h*(p.rhos_tilde+delta/m.a_sol(T))+
        (1-h)*(m.rho_vap_eq(T)+delta/m.a_vap(T));
  }
  post["thermal_diffusion"]=diffusion(kv,post["T_new"],true);
  post["thermal_boundary_rhs"]=boundary(kv,bottom,top);
  for(int c=0;c<kN;++c) post["R_heat"][c]=post["thermal_diffusion"][c]-
      post["thermal_boundary_rhs"][c]-post["thermal_latent"][c];
  out["post_heat"]=post;
  // All four blocks: independently perturb each unknown, keeping accepted
  // fields and both temperature histories fixed. No heat solve is perturbed.
  for(const std::string field:{"phi","psi"}) for(double h:{0.002,0.001}) {
    Arrays plus=s,minus=s;
    for(int c=0;c<kN;++c) {
      plus[field][c]+=h*s["direction_"+field][c];
      minus[field][c]-=h*s["direction_"+field][c];
    }
    out["perturbations"].push_back({{"field",field},{"h",h},
        {"plus",joint(m,plus,bottom,top)},{"minus",joint(m,minus,bottom,top)}});
  }
  std::ofstream file(path);
  if(!file) throw std::runtime_error("cannot open export");
  file << std::setprecision(17) << out.dump(2) << "\n"; file.close();
  if(!file) throw std::runtime_error("cannot finish export");
}
}

/**
 * \brief Export one prescribed test6 probe and production heat solve.
 * \param argc Argument count.
 * \param argv Case name and output JSON path.
 * \return Zero on successful export, one on invalid inputs or solve/I/O failure.
 */
int main(int argc,char** argv) {
  alouette::Runtime::init(argc,argv);
  int rc=0;
  try {
    // Runtime keeps mpi.h out of its API through a borrowed void* handle.
    int size=0;MPI_Comm_size(static_cast<MPI_Comm>(alouette::Runtime::mpi_comm()),&size);
    if(size!=1 || argc!=3) throw std::invalid_argument("serial only: CASE OUTPUT.json required");
    probe(argv[1],argv[2]);
  } catch(const std::exception& e) {std::cerr<<e.what()<<"\n";rc=1;}
  alouette::Runtime::finalize();
  return rc;
}
