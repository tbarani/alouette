/**
 * \file test_stefan_probe.cxx
 * \brief Stability probe for the Stefan validation. DIAGNOSTIC, not a gate.
 * \author Tommaso Barani
 *
 * The first IC this project tried had a STEP in phi and T at the periodic wrap
 * (the solid touched the wrap). The spectral Laplacian of a step is delta-like
 * and the run went NaN within t~4.7 at L_phi=100 but t~6.7 at L_phi=10 --
 * the signature of the ORDER PARAMETER, not of the thermal operator, and
 * independent of dt and of the conductivity contrast.
 *
 * A periodic domain with a growing solid NECESSARILY has TWO interfaces: the
 * liquid arc has two boundary points. The IC below makes both of them real,
 * smooth interfaces, and is exactly periodic.
 *
 * \verbatim
 * Usage: test_stefan_probe <alpha_solid> <alpha_liquid> <L_phi> <dt> <t_end>
 *                     [S_phi] [S_H] [S_L] [freeze_phi]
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

namespace {
constexpr double kTm = 1.0, kCp = 1.0, kSL = 1.0, kSt = 0.5;
constexpr double kT0 = kTm - kSt * kSL;
constexpr double kW = 1.0, kKappa = 0.02;
constexpr double kEps = 0.2;
constexpr double kLambda = 0.4327515994;
constexpr double kErfcLambda = 0.5405356530;
constexpr double kAlphaL = 1.0;  // LIQUID (phi = 0) -> alpha_beta
constexpr double kLx = 100.0;
constexpr int kNx = 2500;
constexpr double kDx = kLx / kNx;  // 0.04 -> 11 cells across the band
constexpr double kS0 = 1.76;       // tracked interface, 44 cells
constexpr double kW0 = 20.0;      // solid slab width
constexpr double kA0 = kLx + kS0 - kW0;  // second interface, 81.76
constexpr double kT0Time = (kS0 / (2.0 * kLambda)) * (kS0 / (2.0 * kLambda));

/// Signed periodic distance from c, in (-L/2, L/2].
double pdist(double x, double c) {
  double d = x - c;
  if (d > 0.5 * kLx) d -= kLx;
  if (d < -0.5 * kLx) d += kLx;
  return d;
}
double h_of(double p) { return p * p * (3.0 - 2.0 * p); }

/// Solid on the arc (kA0, kLx) U [0, kS0): both interfaces are interior and the
/// product of periodic-distance ramps is EXACTLY periodic.
double phi_profile(double x) {
  const double dn = 0.5 * (1.0 - std::tanh(pdist(x, kS0) / kEps));  // 1 if x < s0
  const double up = 0.5 * (1.0 + std::tanh(pdist(x, kA0) / kEps));  // 1 if x > a0
  return dn * up;
}

/// The similarity profile from each virtual origin, capped at T_m; the actual
/// far field is the max of the two. Both are T_0 to machine precision in the
/// middle of the liquid, so the max has no kink there.
double t_target(double x, double tau) {
  const double s = 2.0 * std::sqrt(kAlphaL * tau);
  const double T1 = std::min(kT0 + (kTm - kT0) * std::erfc(x / (2.0 * s)) / kErfcLambda, kTm);
  const double T2 = std::min(kT0 + (kTm - kT0) * std::erfc((kA0 + kS0 - x) / (2.0 * s)) / kErfcLambda, kTm);
  return std::max(T1, T2);
}
}  // namespace

/// Test-only subclass: the committed model hardcodes S_H = 0 (its
/// stabilization() returns a value only for the order parameter). This subclass
/// makes the ENTHALPY stabilization settable, to test whether the blow-up is the
/// explicit phi<->T coupling loop. It changes nothing in the shipped model.
class ProbedModel : public alouette::ThermalPhaseField {
 public:
  /// The enthalpy field's stabilization (the committed model hardcodes 0).
  double s_h = 0.0;
  /**
   * \brief Construct with the usual parameters.
   * \param q Model parameters.
   */
  explicit ProbedModel(alouette::ThermalPhaseFieldParams q)
      : alouette::ThermalPhaseField(q) {}
  double stabilization(int field) const override {
    return field == 0 ? params().stabilization : s_h;
  }
};

/**
 * \brief Probe entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 if stable, 1 if the run blew up.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const double a_s = (argc > 1) ? std::atof(argv[1]) : 0.1;
  const double a_l = (argc > 2) ? std::atof(argv[2]) : 1.0;
  const double Lphi = (argc > 3) ? std::atof(argv[3]) : 100.0;
  const double dt = (argc > 4) ? std::atof(argv[4]) : 1e-3;
  const double t_end = (argc > 5) ? std::atof(argv[5]) : 8.0;
  const double S = (argc > 6) ? std::atof(argv[6]) : 500.0;
  const double SH = (argc > 7) ? std::atof(argv[7]) : 0.0;
  const double SL = (argc > 8) ? std::atof(argv[8]) : kSL;
  const int freeze_phi = (argc > 9) ? std::atoi(argv[9]) : 0;

  alouette::ThermalPhaseFieldParams p;
  p.alpha_alpha = a_s;   // phi = 1 is the SOLID
  p.alpha_beta = a_l;     // phi = 0 is the LIQUID
  p.latent = SL;
  p.melting = kTm;
  p.cp = kCp;
  p.W = kW;
  p.kappa = kKappa;
  p.L_phi = freeze_phi ? 0.0 : Lphi;
  p.stabilization = S;
  ProbedModel model(p);
  model.s_h = SH;

  const alouette::SpectralGrid grid(kNx, 1, kLx, 1.0);
  alouette::StabilizedSemiImplicit solver(grid, model, dt);
  solver.set_time(kT0Time);
  for (int i = 0; i < kNx; ++i) {
    const double x = static_cast<double>(i) * kDx;
    const double ph = phi_profile(x);
    solver.field(0).host(i, 0) = ph;
    solver.field(1).host(i, 0) = kCp * t_target(x, kT0Time) + kSL * h_of(ph);
  }

  std::printf("[a_s=%.3g a_l=%.3g L=%.4g dt=%.3g S=%.4g SH=%.4g SL=%.3g fz=%d] ", a_s, a_l, Lphi, dt, S, SH, SL, freeze_phi);
  std::fflush(stdout);
  const int total = static_cast<int>((t_end - kT0Time) / dt);
  const int every = std::max(1, total / 6);
  double blown_at = -1.0;
  for (int n = 0; n < total; ++n) {
    solver.step();
    if (n % every == 0 || n == total - 1) {
      double mp = -1e30, mh = 0.0, lo = 1e30;
      bool bad = false;
      for (int i = 0; i < kNx; ++i) {
        const double pv = solver.field(0).host(i, 0);
        const double hv = solver.field(1).host(i, 0);
        if (!std::isfinite(pv) || !std::isfinite(hv)) bad = true;
        mp = std::max(mp, pv);
        lo = std::min(lo, pv);
        mh = std::max(mh, std::fabs(hv));
      }
      std::printf("t=%.2f phi[%.3f,%.3f] max|H|=%.4g %s ", solver.time(), lo, mp, mh,
                  bad ? "NaN!" : "");
      std::fflush(stdout);
      if (bad || mp > 1.5 || lo < -0.5) {
        if (blown_at < 0.0) blown_at = solver.time();
      }
    }
  }
  std::printf("\n  --> %s\n", blown_at < 0.0 ? "STABLE" : "BLOW-UP");
  alouette::Runtime::finalize();
  return blown_at < 0.0 ? 0 : 1;
}
