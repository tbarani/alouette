// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_thermodynamics.cxx
 * \brief Independent exact-value, derivative, dimensional and refusal checks.
 * \author Tommaso Barani
 */
#include "fission_gas_thermodynamics.h"
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
int checks = 0;
void close(double actual, double expected, double tolerance, const char* name) {
  ++checks;
  if (!std::isfinite(actual) || std::abs(actual-expected) >
      tolerance * std::max({std::abs(expected), std::abs(actual), 1e-280}))
    throw std::runtime_error(std::string(name) + ": mismatch");
}
void require(bool value, const char* name) {
  ++checks;
  if (!value) throw std::runtime_error(name);
}
}

/**
 * \brief The stage-1 check: the species thermodynamics, independently checked.
 * \return 0 when every check passed, 1 on the first failure.
 */
int main() {
  using alouette::fission_gas::evaluate_species;
  try {
    // Exact rational fixture, not output recorded from the generated kernel:
    // H=(3/4)/4+(1/4)/10=17/80; ceq=9/40;
    // mu=2*(3/10-9/40)/(17/80)=12/17; chi=H/4=17/320.
    const auto exact = evaluate_species(.25, .3, 2., 4., 10., .1, .6);
    close(exact.mu, 12./17., 2e-14, "exact mu");
    close(exact.chi, 17./320., 2e-14, "exact chi");
    close(exact.matrix_c, 16./85., 2e-14, "exact matrix c");
    close(exact.bubble_c, 54./85., 2e-14, "exact bubble c");
    close(exact.mu_c, 160./17., 2e-14, "exact mu_c");
    std::cout << "GOLD fission_gas.mu computed=" << exact.mu
              << " reference=" << 12./17. << '\n';
    // The exact partial derivative of mu with respect to the switching
    // weight, at the same exact point. It is the quantity the stage-2
    // negative control PREDICTS (by differentiating mu in h), so it needs
    // an exact fixture of its own:
    //   dmu/dh = va [ -(cb - cm) H - (c - c_eq)(1/kb - 1/km) ] / H^2
    //          = 2 [ -(1/2)(17/80) - (3/40)(-3/20) ] / (17/80)^2
    //          = -1216/289.
    close(exact.mu_h, -1216./289., 2e-14, "exact mu_h");

    double max_roundtrip = 0., max_derivative = 0.;
    for (double h : {0., .1, .25, .5, .9, 1.}) {
      for (double c : {.001, .07, .3, .7}) {
        for (double va : {1., 2., 4.09e-29}) {
          for (double kb : {4., 10., 140.}) {
            const double km = 4., cm = .1, cb = .6;
            const auto s = evaluate_species(h,c,va,km,kb,cm,cb);
            const double reconstructed = (1-h)*s.matrix_c+h*s.bubble_c;
            max_roundtrip = std::max(max_roundtrip, std::abs(reconstructed-c));
            close(reconstructed,c,3e-12,"inventory roundtrip");
            close(s.mu,va*km*(s.matrix_c-cm),3e-12,"matrix equilibrium");
            close(s.mu,va*kb*(s.bubble_c-cb),3e-12,"bubble equilibrium");
            const double f = (1-h)*km*std::pow(s.matrix_c-cm,2)/2
                           + h*kb*std::pow(s.bubble_c-cb,2)/2;
            close(s.helmholtz,f,3e-12,"Helmholtz reconstruction");
            close((1-h)*s.matrix_omega+h*s.bubble_omega+s.mu*c/va,
                  f,3e-12,"Legendre identity");
            close(s.chi,((1-h)/km+h/kb)/(va*va),3e-12,"susceptibility");
            close(s.mu_c,1/(va*s.chi),3e-12,"density/site-fraction units");
            double best_c = 1., best_h = 1., best_f = 1.;
            for (double eps : {1e-4,1e-5,1e-6}) {
              const auto plus = evaluate_species(h,c+eps,va,km,kb,cm,cb);
              const auto minus = evaluate_species(h,c-eps,va,km,kb,cm,cb);
              best_c = std::min(best_c,std::abs((plus.mu-minus.mu)/(2*eps)/s.mu_c-1));
              const double expected = s.mu/va;
              if (std::abs(expected)>1e-12)
                best_f=std::min(best_f,std::abs((plus.helmholtz-minus.helmholtz)/(2*eps)/expected-1));
              else best_f=0.;
              if (h>eps && h<1-eps) {
                const double dh = (evaluate_species(h+eps,c,va,km,kb,cm,cb).mu
                                 -evaluate_species(h-eps,c,va,km,kb,cm,cb).mu)/(2*eps);
                best_h=std::min(best_h,std::abs(dh-s.mu_h)/std::max(std::abs(s.mu_h),va));
              } else best_h=0.;
            }
            require(best_c<1e-8,"finite-difference mu_c");
            require(best_h<1e-7,"finite-difference mu_h");
            require(best_f<1e-7,"finite-difference Helmholtz derivative");
            max_derivative=std::max({max_derivative,best_c,best_h,best_f});
          }
        }
      }
    }
    // Zero chemical potential must give each phase's own equilibrium composition.
    const auto equilibrium = evaluate_species(.25,.225,2.,4.,10.,.1,.6);
    require(std::abs(equilibrium.mu)<1e-15,"equilibrium chemical potential");
    require(std::abs(equilibrium.helmholtz)<1e-15,"equilibrium free energy");
    // Equal and different species parameters are independent evaluations.
    const auto gas = evaluate_species(.4,.2,4.09e-29,2.57e9,9e10,0.,.454);
    const auto vacancy = evaluate_species(.4,.3,4.09e-29,2.57e9,9e10,0.,.546);
    require(gas.mu != vacancy.mu,"distinct gas and vacancy states");
    for (int bad=0; bad<7; ++bad) {
      bool refused=false;
      try {
        double args[]={.25,.3,2.,4.,10.,.1,.6};
        args[bad]=std::numeric_limits<double>::quiet_NaN();
        (void)evaluate_species(args[0],args[1],args[2],args[3],args[4],args[5],args[6]);
      } catch(const std::invalid_argument&) {refused=true;}
      require(refused,"non-finite input refused");
    }
    for (int bad=0; bad<5; ++bad) {
      bool refused=false;
      try {
        double args[]={.25,.3,2.,4.,10.,.1,.6};
        if(bad==0) args[0]=-.01;
        if(bad==1) args[0]=1.01;
        if(bad>=2) args[bad]=0.;
        (void)evaluate_species(args[0],args[1],args[2],args[3],args[4],args[5],args[6]);
      } catch(const std::invalid_argument&) {refused=true;}
      require(refused,"invalid coefficient refused");
    }
    std::cout << "GOLD fission_gas.max_roundtrip=" << max_roundtrip
              << " max_derivative_error=" << max_derivative
              << " checks=" << checks << '\n';
    return 0;
  } catch(const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
