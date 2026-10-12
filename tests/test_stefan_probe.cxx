// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_stefan_probe.cxx
 * \brief Implements the experiments of docs/DESIGN_MOBILITY_CEILING.md.
 *        DIAGNOSTIC, not a gate.
 * \author Tommaso Barani
 *
 * Two observations, which rev 1 of the design note conflated:
 *
 *   O1  L_phi=3 races (stable, kinetics-dominated) -- the model's own solution
 *       reached from an initial condition it cannot occupy.
 *   O2  L_phi>=10 goes NaN in ~1.3 time units -- cause OPEN. Three candidates:
 *       H1 explicit-coupling gain, H2 physical runaway destroying resolution,
 *       H3 representability/aliasing (the shared endpoint of all of them).
 *
 * The experiments:
 *   E1a  consistent IC at L_phi=3   -- tests H2 where its fuel is largest
 *   E1b  consistent IC at 10/30/100 -- ASYMMETRIC: stability kills H1; an
 *        unstable run is AMBIGUOUS (any seed amplifies if a gain exists)
 *   E1c  classify the approach to the NaN: is the growth localised in the
 *        interface band or global? Plus a dealiasing-off run.
 *
 * The classification metric is the discrete second difference |phi_{i+1} -
 * 2 phi_i + phi_{i-1}|, taken inside the band |phi-0.5| < 0.4 and outside it.
 * The IC is smooth, so d2 is interface-localised at t=0; if d2_out grows the
 * state is ringing globally (H3), and if only d2_in grows the failure is at the
 * interface (H1/H2).
 *
 * \verbatim
 * Usage: test_stefan_probe <a_solid> <a_liquid> <L_phi> <dt> <t_end>
 *                     [S_phi] [S_H] [S_L] [freeze_phi] [consistent_ic] [dealias]
 * \endverbatim
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>

namespace {
constexpr double kTm = 1.0, kCp = 1.0, kSL = 1.0, kSt = 0.5;
constexpr double kT0 = kTm - kSt * kSL;
constexpr double kW = 1.0, kKappa = 0.02;
constexpr double kEps = 0.2;
constexpr double kLambda = 0.4327515994;
constexpr double kErfcLambda = 0.5405356530;
constexpr double kAlphaL = 1.0;
constexpr double kLx = 100.0;
constexpr int kNx = 2500;
constexpr double kDx = kLx / kNx;
constexpr double kS0 = 1.76;
constexpr double kW0 = 20.0;
constexpr double kA0 = kLx + kS0 - kW0;

/// Signed periodic distance from c, in (-L/2, L/2].
double pdist(double x, double c) {
  double d = x - c;
  if (d > 0.5 * kLx) d -= kLx;
  if (d < -0.5 * kLx) d += kLx;
  return d;
}
double h_of(double p) { return p * p * (3.0 - 2.0 * p); }

/// The periodic order parameter: SOLID (phi=1) on (kA0, kLx) U [0, kS0).
double phi_profile(double x) {
  const double dn = 0.5 * (1.0 - std::tanh(pdist(x, kS0) / kEps));
  const double up = 0.5 * (1.0 + std::tanh(pdist(x, kA0) / kEps));
  return dn * up;
}

/// F(lam) = sqrt(pi) lam erfc(lam) exp(lam^2), the Stefan-number map. Invertible
/// on (0, 1): bounded by 1 from below, so a solution exists iff St < 1.
double F_of(double lam) {
  return std::sqrt(M_PI) * lam * std::erfc(lam) * std::exp(lam * lam);
}
double invert_F(double st) {
  double lo = 1e-12, hi = 1.0;
  while (F_of(hi) < st) hi *= 2.0;
  for (int k = 0; k < 200; ++k) {
    const double mid = 0.5 * (lo + hi);
    if (F_of(mid) < st) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return 0.5 * (lo + hi);
}

/// The kinetically-consistent pair (lam_eff, dT_kin, t_0). One fixed point:
/// dT_kin depends on the velocity, which depends on lam_eff, which depends on
/// dT_eff = dT - dT_kin. t_0 is re-solved so the interface stays at kS0.
struct Kinetics {
  double lam_eff{kLambda}, dT_kin{0.0}, t0{0.0}, dT_eff{0.0};
};
Kinetics kinetics(double Lphi) {
  Kinetics k;
  k.lam_eff = kLambda;
  for (int it = 0; it < 200; ++it) {
    k.t0 = (kS0 / (2.0 * k.lam_eff)) * (kS0 / (2.0 * k.lam_eff));
    const double v = k.lam_eff * std::sqrt(kAlphaL / k.t0);
    k.dT_kin = v * kTm / (3.0 * kEps * Lphi * kSL);
    k.dT_eff = (kTm - kT0) - k.dT_kin;
    const double next = invert_F(k.dT_eff / kSL);
    if (std::fabs(next - k.lam_eff) < 1e-14) {
      k.lam_eff = next;
      break;
    }
    k.lam_eff = next;
  }
  k.t0 = (kS0 / (2.0 * k.lam_eff)) * (kS0 / (2.0 * k.lam_eff));
  const double v = k.lam_eff * std::sqrt(kAlphaL / k.t0);
  k.dT_kin = v * kTm / (3.0 * kEps * Lphi * kSL);
  k.dT_eff = (kTm - kT0) - k.dT_kin;
  return k;
}

/// The similarity profile, capped at the interface temperature. `kin` selects
/// the consistent (interface at T_m - dT_kin) or the original (interface at T_m)
/// construction; both use the max of the two interfaces' fields.
double t_target(double x, double tau, const Kinetics& k, bool kin) {
  const double lam = kin ? k.lam_eff : kLambda;
  const double off = kin ? k.dT_kin : 0.0;
  const double dTe = (kTm - kT0) - off;
  const double s = 2.0 * lam * std::sqrt(kAlphaL * tau);
  auto one = [&](double xx) {
    if (xx <= s) return kTm - off;
    return kT0 + dTe * std::erfc(xx / (2.0 * std::sqrt(kAlphaL * tau))) /
                     std::erfc(lam);
  };
  return std::max(one(x), one(kA0 + kS0 - x));
}
}  // namespace

/**
 * \brief Probe entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 if stable, 1 if the run blew up (the probe also aborts during
 *         shutdown; the verdict prints first, and no recorded number depends on
 *         the exit status).
 */
/// Test-only subclass. Zeroes the order-parameter part of the explicit RHS, so
/// the framework's step carries only the LINEAR phi term (the Laplacian) and the
/// whole enthalpy update. The probe then applies the LOCAL phi relaxation
/// IMPLICITLY at fixed H -- the operator splitting the solidification literature
/// uses (crystal-growth splitting: "the third, a nonlinear equation, is
/// evaluated using a closed-form solution"; enthalpy methods: a quadratic for
/// the phase fraction plus a converged inner iteration). Changes nothing in the
/// shipped model.
class SplitModel : public alouette::ThermalPhaseField {
 public:
  /**
   * \brief Construct with the usual parameters.
   * \param q Model parameters.
   */
  explicit SplitModel(alouette::ThermalPhaseFieldParams q)
      : alouette::ThermalPhaseField(q) {}
  void explicit_rhs(const alouette::ConstFields& u,
                    const alouette::FieldDerivatives& d,
                    const alouette::Fields& N) const override {
    alouette::ThermalPhaseField::explicit_rhs(u, d, N);
    alouette::Field<double>& f = N[0].get();
    for (int i = 0; i < f.extent(0); ++i) {
      for (int j = 0; j < f.extent(1); ++j) {
        for (int k = 0; k < f.extent(2); ++k) {
          f.host(i, j, k) = 0.0;
        }
      }
    }
  }
};

/**
 * \brief Probe entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 if stable, 1 if the run blew up (the probe also aborts during
 *         shutdown; the verdict prints first and no recorded number depends on
 *         the exit status).
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const double a_s = (argc > 1) ? std::atof(argv[1]) : 0.1;
  const double a_l = (argc > 2) ? std::atof(argv[2]) : 1.0;
  const double Lphi = (argc > 3) ? std::atof(argv[3]) : 100.0;
  const double dt = (argc > 4) ? std::atof(argv[4]) : 1e-3;
  const double t_end = (argc > 5) ? std::atof(argv[5]) : 12.0;
  const double S = (argc > 6) ? std::atof(argv[6]) : 0.0;
  const double SH = (argc > 7) ? std::atof(argv[7]) : 0.0;
  const double SL = (argc > 8) ? std::atof(argv[8]) : kSL;
  const int freeze_phi = (argc > 9) ? std::atoi(argv[9]) : 0;
  const int consistent = (argc > 10) ? std::atoi(argv[10]) : 0;
  const int dealias = (argc > 11) ? std::atoi(argv[11]) : 1;
  const int split_phi = (argc > 12) ? std::atoi(argv[12]) : 0;

  const Kinetics kin = kinetics(Lphi);

  alouette::ThermalPhaseFieldParams p;
  p.alpha_alpha = a_s;
  p.alpha_beta = a_l;
  p.latent = SL;
  p.melting = kTm;
  p.cp = kCp;
  p.W = kW;
  p.kappa = kKappa;
  p.L_phi = freeze_phi ? 0.0 : Lphi;
  p.stabilization = S;
  std::unique_ptr<alouette::ThermalPhaseField> holder;
  if (split_phi) {
    holder.reset(new SplitModel(p));
  } else {
    holder.reset(new alouette::ThermalPhaseField(p));
  }
  alouette::ThermalPhaseField& model = *holder;

  const alouette::SpectralGrid grid(kNx, 1, kLx, 1.0);
  alouette::StabilizedSemiImplicit solver(grid, model, dt);
  solver.set_dealiasing(dealias != 0);
  const double t_start = consistent ? kin.t0
                                    : (kS0 / (2.0 * kLambda)) * (kS0 / (2.0 * kLambda));
  solver.set_time(t_start);
  for (int i = 0; i < kNx; ++i) {
    const double x = static_cast<double>(i) * kDx;
    const double ph = phi_profile(x);
    solver.field(0).host(i, 0) = ph;
    solver.field(1).host(i, 0) = kCp * t_target(x, t_start, kin, consistent != 0) +
                                 SL * h_of(ph);
  }

  std::printf("[L=%-6.4g dt=%-7.3g S=%-5.3g SH=%-5.3g SL=%-4.3g fz=%d IC=%s deal=%d] "
              "lam_eff=%.6f dT_kin=%.6f t0=%.4f\n",
              Lphi, dt, S, SH, SL, freeze_phi, consistent ? "consistent" : "ORIGINAL",
              dealias, kin.lam_eff, kin.dT_kin, kin.t0);
  if (split_phi) std::printf("           phi: SPLIT -- local relaxation IMPLICIT at fixed H\n");
  std::fflush(stdout);

  const int total = static_cast<int>((t_end - t_start) / dt);
  const int every = std::max(1, total / 6);
  double blown_at = -1.0, d2in_last = 0.0, d2out_last = 0.0, overshoot = 0.0;
  for (int n = 0; n < total; ++n) {
    solver.step();
    if (split_phi) {
      // The local sub-step: solve, per cell, at FIXED H,
      //   phi_new - phi_old = -dt L_phi df/dphi(phi_new, T(phi_new, H))
      // by Newton on the model's OWN callables, then clamp to the physical
      // range (the enthalpy methods do the same: "the bound [0,1] for the phase
      // fraction and the truncation operation for the root").
      const int nxl = solver.field(0).extent(0);
      for (int i = 0; i < nxl; ++i) {
        const double H = solver.field(1).host(i, 0, 0);
        const double ph_old = solver.field(0).host(i, 0, 0);
        double ph = ph_old;
        for (int it = 0; it < 60; ++it) {
          const double Fp = model.dfdphi(ph, model.temperature(H, ph));
          const double g = ph - ph_old + dt * Lphi * Fp;
          const double e = 1e-7;
          const double Fp2 =
              model.dfdphi(ph + e, model.temperature(H, ph + e));
          const double gp = 1.0 + dt * Lphi * (Fp2 - Fp) / e;
          const double step = g / std::max(gp, 0.5);
          ph -= step;
          if (std::fabs(step) < 1e-13) break;
        }
        solver.field(0).host(i, 0, 0) = std::min(1.0, std::max(0.0, ph));
      }
    }
    if (n % every == 0 || n == total - 1) {
      const alouette::Field<double>& phi = solver.field(0);
      double mp = -1e30, lo = 1e30, mh = 0.0, d2in = 0.0, d2out = 0.0;
      bool bad = false;
      int s_idx = -1;
      for (int i = 0; i < kNx; ++i) {
        const double pv = phi.host(i, 0);
        const double hv = solver.field(1).host(i, 0);
        if (!std::isfinite(pv) || !std::isfinite(hv)) bad = true;
        mp = std::max(mp, pv);
        lo = std::min(lo, pv);
        mh = std::max(mh, std::fabs(hv));
        (void)pv;
      }
      // The tracked interface: the DOWNWARD phi = 1/2 crossing in the first
      // half. (Scanning for the first cell above 0.5 lands on the SOLID at
      // x = 0, which is not the interface -- that bug sampled negative indices.)
      for (int i = 1; i + 1 < kNx / 2; ++i) {
        if (phi.host(i, 0) >= 0.5 && phi.host(i + 1, 0) < 0.5) { s_idx = i; break; }
      }
      // E1c classification: second difference inside vs outside the band.
      // d2out is restricted to the FIRST HALF so the second interface's constant
      // curvature does not mask global ringing.
      for (int i = 1; i + 1 < kNx / 2; ++i) {
        const double c = phi.host(i + 1, 0) - 2.0 * phi.host(i, 0) +
                         phi.host(i - 1, 0);
        if (std::fabs(phi.host(i, 0) - 0.5) < 0.4) {
          d2in = std::max(d2in, std::fabs(c));
        } else {
          d2out = std::max(d2out, std::fabs(c));
        }
      }
      std::printf("  t=%-7.3f phi[%+.4f,%+.4f] H=%.4g d2in=%.4g d2out=%.4g ",
                  solver.time(), lo, mp, mh, d2in, d2out);
      if (s_idx >= 4 && s_idx + 4 < kNx) {
        std::printf("sig[");
        for (int kk = -4; kk <= 4; ++kk) {
          std::printf("%.3f ", phi.host(s_idx + kk, 0));
        }
        std::printf("]");
      }
      std::printf("%s\n", bad ? "  NaN!" : "");
      std::fflush(stdout);
      if (!bad) {
        d2in_last = d2in;
        d2out_last = d2out;
        overshoot = std::max(std::fabs(mp - 1.0), std::fabs(lo - 0.0));
      }
      if (bad || mp > 1.5 || lo < -0.5) {
        if (blown_at < 0.0) blown_at = solver.time();
      }
    }
  }

  std::printf("  --> %s", blown_at < 0.0 ? "STABLE" : "BLOW-UP");
  if (blown_at < 0.0) {
    std::printf("   final d2in=%.4g d2out=%.4g  d2out/d2in=%.3g  overshoot=%.3g\n",
                d2in_last, d2out_last, d2out_last / std::max(1e-300, d2in_last),
                overshoot);
    std::printf("      E1c verdict: %s\n",
                d2out_last > 10.0 * std::max(d2in_last, 1e-12)
                    ? "growth is GLOBAL -> H3/aliasing implicated"
                    : "growth is interface-LOCALISED -> H1/H2");
  } else {
    std::printf("   at t=%.3f; last good d2in=%.4g d2out=%.4g  ratio=%.3g\n",
                blown_at, d2in_last, d2out_last,
                d2out_last / std::max(1e-300, d2in_last));
    std::printf("      E1c verdict: %s\n",
                d2out_last > 10.0 * std::max(d2in_last, 1e-12)
                    ? "growth was GLOBAL -> H3/aliasing implicated"
                    : "growth was interface-LOCALISED -> H1/H2");
  }
  alouette::Runtime::finalize();
  return blown_at < 0.0 ? 0 : 1;
}
