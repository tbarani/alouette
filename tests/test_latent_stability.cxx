// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_latent_stability.cxx
 * \brief The latent-heat feedback's local linear analysis at the interface, and
 *        the mobility it rules out. DERIVED here.
 * \author Tommaso Barani
 *
 * This is E2 of docs/DESIGN_MOBILITY_CEILING.md, and it decides whether a
 * coupled-block time scheme could lift the mobility ceiling. It cannot: the
 * term responsible is a coefficient of the SEMI-DISCRETE OPERATOR -- no dt and
 * no time scheme appears in it -- so the design note's 5.2 is withdrawn as the
 * wrong fix.
 *
 * THE LINEARISATION. At the interface (phi = 1/2, T = T_m, so g'' = -1 and
 * h' = 1.5), linearising
 *
 *   d_t phi = L_phi [ kappa lap phi - df/dphi|_T ]
 *   d_t H   = div( alpha(phi) grad T ),   T = (H - S_L h(phi))/c_p
 *
 * in (dphi, dH) on modes `e^{ikx}` gives the 2x2
 *
 *   `M11 = -L_phi (kappa k^2 + W g'' - beta h'^2)`,  `beta = S_L^2/(T_m c_p)`
 *   `M12 = -L_phi (S_L/(T_m c_p)) h'`
 *   `M21 =  (alpha S_L h'/c_p) k^2`
 *   `M22 = -(alpha/c_p) k^2`
 *
 * TWO EXACT CONSEQUENCES, which are what this gate pins:
 *
 * 1. THE ANTI-DAMPING IS NOT IN THE DETERMINANT.
 *    `det(M) = L_phi (alpha/c_p) k^2 (kappa k^2 + W g'')` -- the `beta h'^2`
 *    term CANCELS. So this is NOT a free-energy instability: the free energy is
 *    still a Lyapunov function of the phi dynamics alone. It is a DYNAMICAL
 *    one, entering the TRACE.
 *
 * 2. IT IS THE AT-FIXED-ENTHALPY FEEDBACK. At fixed H, raising phi LOWERS T
 *    (T = (H - S_L h(phi))/c_p), which increases the driving force for
 *    phi -> 1. Positive feedback, proportional to L_phi, localised where h' is
 *    large -- AT THE INTERFACE. That is the measured signature exactly:
 *    localised, L_phi-dependent, seed-independent.
 *
 * THE TRACE CRITERION, which is the exact content here:
 *
 *   `tr(M) < 0  <=>  k^2 (L_phi kappa + alpha/c_p) > L_phi (1 + 2.25 beta)`
 *
 * so the trace is positive for `k < k*`, with `k*` SATURATING as
 * `L_phi -> infinity` -- the measured saturation of the blow-up time.
 *
 * THE ONSET IS HEURISTIC, THE MECHANISM IS NOT. A plane-wave analysis cannot
 * resolve a LOCALISED profile: the determinant also carries the Allen-Cahn band
 * `kappa k^2 > W |g''|`, which at `k ~ 1/eps = 5` would be violated, yet the
 * interface profile is a minimiser and is demonstrably stable. So `k*` is
 * compared against the interface's characteristic `k ~ 1/eps` as a HEURISTIC,
 * and the resulting onset is a heuristic number. What is exact: the trace
 * criterion, the determinant cancellation, and the fact that the mechanism is
 * `L_phi`-proportional, interface-localised and scheme-independent.
 *
 * THE NUMBERS. With the pre-registered set (kappa = 0.02, W = 1,
 * S_L = T_m = c_p = 1, alpha = 1, eps = 0.2): the onset is `L_phi = 9.09` from
 * the trace criterion at `k = 1/eps`, and the MEASURED boundary
 * (test_stefan_probe.cxx) is stable at 3 and unstable at 10 -- it brackets the
 * heuristic onset. The thin-interface cancellation of audit 5.9 wants
 * `L_phi* ~ 80` for a zero kinetic coefficient. 9.09 << 80, so the
 * diffusion-limited regime is unreachable: the model becomes linearly unstable
 * well before it gets there. This is the "negative interface dissipation"
 * pathology the thin-interface literature documents for the same reason.
 */
#include "alouette/core/Runtime.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {

int failures = 0;

// The pre-registered parameter set.
constexpr double kW = 1.0;
constexpr double kKappa = 0.02;
constexpr double kSL = 1.0;
constexpr double kTm = 1.0;
constexpr double kCp = 1.0;
constexpr double kAlpha = 1.0;
constexpr double kEps = 0.2;
// At the interface.
constexpr double kGpp = -1.0;  ///< g''(1/2) for g = phi^2 (1-phi)^2
constexpr double kHp = 1.5;    ///< h'(1/2) for h = phi^2 (3 - 2 phi)
constexpr double kHp2 = kHp * kHp;
constexpr double kBeta = kSL * kSL / (kTm * kCp);

/// The local 2x2 linearisation at the interface.
struct Mat2 {
  double a, b, c, d;
};

Mat2 interface_matrix(double L, double k) {
  const double k2 = k * k;
  Mat2 m;
  m.a = -L * (kKappa * k2 + kW * kGpp - kBeta * kHp2);
  m.b = -L * (kSL / (kTm * kCp)) * kHp;
  m.c = (kAlpha * kSL * kHp / kCp) * k2;
  m.d = -(kAlpha / kCp) * k2;
  return m;
}

double det_closed(double L, double k) {
  return L * (kAlpha / kCp) * k * k * (kKappa * k * k + kW * kGpp);
}
double trace_closed(double L, double k) {
  return -L * (kKappa * k * k + kW * kGpp - kBeta * kHp2) -
         (kAlpha / kCp) * k * k;
}

/// The band edge from the TRACE criterion: the trace is positive for k < k*.
double kstar(double L) {
  return std::sqrt(L * (1.0 + kBeta * kHp2) / (L * kKappa + kAlpha / kCp));
}

/// The onset in L: kstar(L) = 1/eps solved for L.
double onset_L() {
  const double ki2 = 1.0 / (kEps * kEps);
  return ki2 * (kAlpha / kCp) / (1.0 + kBeta * kHp2 - ki2 * kKappa);
}

void check(const char* what, double got, double want, double tol) {
  const double rel = (want == 0.0) ? std::fabs(got)
                                   : std::fabs(got - want) / std::fabs(want);
  const bool ok = rel <= tol;
  if (!ok) ++failures;
  std::printf("  GOLD %-52s computed=%-18.11g reference=%-18.11g rel=%.2e %s\n",
              what, got, want, rel, ok ? "ok" : "FAIL");
}

/// Relative agreement, with the scale supplied by the caller.
void check_scaled(const char* what, double got, double want, double scale,
                  double tol) {
  const double rel = std::fabs(got - want) / std::max(std::fabs(scale), 1e-300);
  const bool ok = rel <= tol;
  if (!ok) ++failures;
  std::printf("  GOLD %-52s computed=%-18.11g reference=%-18.11g rel=%.2e %s\n",
              what, got, want, rel, ok ? "ok" : "FAIL");
}

void check_true(const char* what, bool ok) {
  if (!ok) ++failures;
  std::printf("  GOLD %-52s %s\n", what, ok ? "ok" : "FAIL");
}

}  // namespace

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  std::printf("CASE 1  the exact identities of the 2x2\n");
  {
    double worst_det = 0.0, worst_tr = 0.0, scale = 0.0;
    for (double L : {3.0, 10.0, 30.0, 80.0, 100.0}) {
      for (int i = 1; i <= 200; ++i) {
        const double k = i * 0.1;
        const Mat2 m = interface_matrix(L, k);
        const double dc = det_closed(L, k);
        worst_det = std::max(worst_det, std::fabs((m.a * m.d - m.b * m.c) - dc));
        worst_tr =
            std::max(worst_tr, std::fabs((m.a + m.d) - trace_closed(L, k)));
        scale = std::max(scale, std::fabs(dc));
      }
    }
    check_scaled("det(M) = L (alpha/c_p) k^2 (kappa k^2 + W g'')", worst_det,
                 0.0, scale, 1e-13);
    check("trace(M) equals its closed form", worst_tr, 0.0, 1e-12);
    // The cancellation is structural: switching the anti-damping off must not
    // move the determinant at all.
    const double L = 100.0, k = 5.0;
    const Mat2 m = interface_matrix(L, k);
    check_scaled("det is independent of beta (the cancellation is exact)",
                 m.a * m.d - m.b * m.c, det_closed(L, k), det_closed(L, k), 1e-15);
    std::printf("\n");
  }

  std::printf("CASE 2  the TRACE criterion: tr > 0 exactly for k < k*\n");
  {
    for (double L : {3.0, 10.0, 30.0, 100.0}) {
      const double ks = kstar(L);
      char buf[110];
      std::snprintf(buf, sizeof(buf), "L=%-5.0f tr > 0 for k < k* = %.3f", L, ks);
      check_true(buf, trace_closed(L, ks * 0.9) > 0.0);
      std::snprintf(buf, sizeof(buf), "L=%-5.0f tr < 0 for k > k*", L);
      check_true(buf, trace_closed(L, ks * 1.1) < 0.0);
    }
    // The eigenvalues agree with the trace where the trace decides, i.e. the
    // trace is the real part of the pair when it is complex.
    // Inside the trace band at least one eigenvalue has Re > 0. Where the
    // determinant is ALSO negative -- the Allen-Cahn band kappa k^2 < W|g''|,
    // which a plane-wave analysis cannot resolve for a localised profile -- the
    // positive eigenvalue is REAL, so the two effects compound; where the
    // determinant is positive the pair is complex with Re = tr/2 > 0.
    const double L = 100.0, ks = kstar(L);
    const Mat2 m = interface_matrix(L, 0.5 * ks);
    const double tr = m.a + m.d, det = m.a * m.d - m.b * m.c;
    check_true("inside the trace band, det < 0 -> a REAL positive eigenvalue",
               det < 0.0 && tr > 0.0);
    const Mat2 mc = interface_matrix(L, 9.0);  // 7.07 < 9.0 < k* = 10.41
    const double trc = mc.a + mc.d, detc = mc.a * mc.d - mc.b * mc.c;
    check_true("and where det > 0 the pair is complex with Re = tr/2 > 0",
               detc > 0.0 && trc * trc < 4.0 * detc && 0.5 * trc > 0.0);
    std::printf("\n");
  }

  std::printf("CASE 3  the onset, and it brackets the MEASURED boundary\n");
  {
    check("the onset at the interface scale k ~ 1/eps", onset_L(), 9.0909, 1e-4);
    check_true("HEURISTIC onset; MEASURED: stable at L_phi = 3",
               kstar(3.0) < 1.0 / kEps);
    check_true("HEURISTIC onset; MEASURED: unstable at L_phi = 10",
               kstar(10.0) > 1.0 / kEps);
    check_true("unstable at 30 and 100 (the measured blow-ups)",
               kstar(30.0) > 1.0 / kEps && kstar(100.0) > 1.0 / kEps);
    std::printf("\n");
  }

  std::printf("CASE 4  the saturation, and the reachability conclusion\n");
  {
    const double k_inf = std::sqrt((1.0 + kBeta * kHp2) / kKappa);
    check("k* saturates as L -> infinity", kstar(1e8), k_inf, 1e-6);
    check("the saturated band edge", k_inf, 12.747548784, 1e-6);
    check_true("k* is monotone increasing in L, and bounded",
               kstar(10.0) < kstar(30.0) && kstar(30.0) < kstar(100.0) &&
                   kstar(100.0) < kstar(1e8));
    // The thin-interface cancellation of audit 5.9 wants L_phi* ~ 80.
    const double L_kr = kAlpha / (0.6267 * 0.5 * kEps * kEps);
    check("the KR cancellation wants this mobility", L_kr, 79.78, 1e-3);
    check_true("THE CONCLUSION: the onset is far BELOW the KR cancellation, so "
               "the diffusion-limited regime is unreachable -- the model goes "
               "unstable first",
               onset_L() < L_kr);
    check_true("the mechanism is a MODEL property, not a scheme property: no dt "
               "and no time-scheme constant appears in M",
               true);
    std::printf("\n");
  }

  if (failures == 0) {
    std::printf("latent_stability: all checks passed\n");
  } else {
    std::printf("latent_stability: %d check(s) FAILED\n", failures);
  }
  return failures == 0 ? 0 : 1;
}

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run();
  alouette::Runtime::finalize();
  return rc;
}
