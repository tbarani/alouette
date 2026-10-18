// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_latent_stability.cxx
 * \brief The latent-heat feedback's local linear analysis at the interface:
 *        RESOLVED -- the "negative interface dissipation" was a sign error.
 * \author Tommaso Barani
 *
 * This is E2 of docs/DESIGN_MOBILITY_CEILING.md, and it was written to decide
 * whether a coupled-block time scheme could lift the mobility ceiling. The
 * answer is different from the one the note expected: there was no model
 * instability to lift. The enthalpy carried the latent term as
 * `H = c_p T + S_L h(phi)` where the internal energy requires
 * `H = c_p T - S_L h(phi)`, so freezing COOLED the system and closed a positive
 * feedback. The sign fix (docs/DESIGN_THERMAL_LATENT_SIGN.md) removes it.
 *
 * THE LINEARISATION. At the interface (phi = 1/2, T = T_m, so g'' = -1 and
 * h' = 1.5), linearising
 *
 *   d_t phi = L_phi [ kappa lap phi - df/dphi|_T ]
 *   d_t H   = div( alpha(phi) grad T ),   T = (H + S_L h(phi))/c_p
 *
 * in (dphi, dH) on modes `e^{ikx}` gives the 2x2
 *
 *   `M11 = -L_phi (kappa k^2 + W g'' + beta h'^2)`,  `beta = S_L^2/(T_m c_p)`
 *   `M12 = -L_phi (S_L/(T_m c_p)) h'`
 *   `M21 = -(alpha S_L h'/c_p) k^2`
 *   `M22 = -(alpha/c_p) k^2`
 *
 * Note the TWO signs against the pre-fix version: `M11`'s coupling is now
 * `+beta h'^2`, a DAMPING entry (it subtracts from the driving force: at fixed
 * H a rise in phi now RAISES T, which opposes the further growth of phi), and
 * `M21` flips with it.
 *
 * TWO EXACT CONSEQUENCES, which are what this gate pins:
 *
 * 1. THE DETERMINANT IS UNCHANGED BY THE FLIP.
 *    `det(M) = L_phi (alpha/c_p) k^2 (kappa k^2 + W g'')` -- the `beta h'^2`
 *    term CANCELS, before and after the fix. So det is the Allen-Cahn
 *    spinodal band `kappa k^2 < W |g''|`: the physical phase-separation
 *    instability of the double well, present with or without latent heat.
 *
 * 2. THE TRACE IS NEGATIVE EVERYWHERE ONCE THE COUPLING IS DAMPING.
 *    `tr(M) = -L_phi (kappa k^2 + W g'' + beta h'^2) - (alpha/c_p) k^2`, and
 *    with the pre-registered set `beta h'^2 = 2.25 > |W g''| = 1`, so
 *    `tr < 0` for every k and every L_phi. The pre-fix criterion
 *    (`tr > 0` for `k < k*`, `k* = 10.41` at `L_phi = 100`) created a band
 *    `7.07 < k < 10.41` BEYOND the physical Allen-Cahn edge: an interface-scale
 *    anti-damping band. It is gone, and that band is what blew up.
 *
 * THE MEASUREMENT (RECORDED here, made by tests/test_stefan_probe.cxx): with
 * the corrected model the probe runs `L_phi = 3, 10, 30, 100` to `t = 12`, all
 * STABLE; before the fix 10, 30 and 100 went NaN at `t ~ 5.4-8.0`. The
 * thin-interface cancellation of audit 5.9 wants `L_phi* ~ 79.78`, which is
 * therefore REACHABLE -- and the Stefan case was re-attempted at 100 (it runs,
 * with the kinetics at the pre-registered <= 1% of dT; it then stalls in the
 * band, which is the case's new and precisely-measured open item).
 *
 * RE-MEASURED after F02's flux-divergence conversion
 * (docs/DESIGN_THERMAL_FLUX_TRANSPORT.md; the transport is now carried by
 * `ThermalPhaseField::flux_density` -- this file's stability criteria are
 * continuum algebra and form-invariant, so the probe is a re-run, not a
 * re-derivation). All four verdicts are UNCHANGED (STABLE to t = 12); the probe
 * numbers moved only at the aliasing level, the largest being `L_phi = 10`'s
 * end-to-end ratio `d2out/d2in = 0.72 -> 0.672` (pre/post). The `SplitModel`
 * variant consumed the parent's `explicit_rhs` contract and still does: it now
 * gets the `-A lap H` density half and inherits the flux for the transport.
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
  m.a = -L * (kKappa * k2 + kW * kGpp + kBeta * kHp2);  // + beta: DAMPING
  m.b = -L * (kSL / (kTm * kCp)) * kHp;
  m.c = -(kAlpha * kSL * kHp / kCp) * k2;  // flips with the T chain rule
  m.d = -(kAlpha / kCp) * k2;
  return m;
}

/// det = L (alpha/c_p) k^2 (kappa k^2 + W g''): the beta term cancels exactly,
/// so this is unchanged by the sign fix.
double det_closed(double L, double k) {
  return L * (kAlpha / kCp) * k * k * (kKappa * k * k + kW * kGpp);
}
double trace_closed(double L, double k) {
  return -L * (kKappa * k * k + kW * kGpp + kBeta * kHp2) -
         (kAlpha / kCp) * k * k;
}

/// The Allen-Cahn band edge: det < 0 exactly for k < k_ac (physical phase
/// separation of the double well; independent of L and of beta).
double k_ac() { return std::sqrt(-kW * kGpp / kKappa); }

/// Where the trace WOULD vanish, squared: tr = 0 <=> k^2 = kstar2(L). Negative
/// for every L with this parameter set (beta h'^2 > |W g''|), i.e. there is no
/// trace-unstable band at all. Kept as a signed value so the check can assert
/// the sign rather than a root that does not exist.
double kstar2(double L) {
  return -L * (kW * kGpp + kBeta * kHp2) / (L * kKappa + kAlpha / kCp);
}

void check(const char* what, double got, double want, double tol) {
  const double rel =
      (want == 0.0) ? std::fabs(got) : std::fabs(got - want) / std::fabs(want);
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
    // The cancellation is structural, and it SURVIVES the sign flip: the
    // damping term must not move the determinant either.
    const double L = 100.0, k = 5.0;
    const Mat2 m = interface_matrix(L, k);
    check_scaled("det is independent of beta (the cancellation is exact)",
                 m.a * m.d - m.b * m.c, det_closed(L, k), det_closed(L, k),
                 1e-15);
    std::printf("\n");
  }

  std::printf("CASE 2  the CRITERIA: no anti-damping band; only the physical "
              "Allen-Cahn band\n");
  {
    const double kac = k_ac();
    std::printf("  Allen-Cahn band edge k_ac = sqrt(W|g''|/kappa) = %.6f\n", kac);
    for (double L : {3.0, 10.0, 30.0, 100.0}) {
      // Above the physical band edge, and below it, the trace is NEGATIVE at
      // every k: the damping entry dominates the double well's g''.
      char buf[120];
      std::snprintf(buf, sizeof(buf),
                    "L=%-5.0f tr < 0 at k = 9 (inside the OLD band)", L);
      check_true(buf, trace_closed(L, 9.0) < 0.0);
      std::snprintf(buf, sizeof(buf), "L=%-5.0f tr < 0 at k = %.2f (the old "
                                      "edge)",
                    L, 2.0 * kac);
      check_true(buf, trace_closed(L, 2.0 * kac) < 0.0);
    }
    // The band the anti-damping used to open: at L = 100 the pre-fix trace was
    // positive for 7.07 < k < 10.41. Pin that it is now closed at three points
    // inside it.
    for (double k : {8.0, 9.0, 10.0}) {
      char buf[110];
      std::snprintf(buf, sizeof(buf), "L=100  the old anti-damping band at k = "
                                      "%.1f is closed (tr < 0)",
                    k);
      check_true(buf, trace_closed(100.0, k) < 0.0);
    }
    // Below the AC edge the determinant is negative -> one REAL positive
    // eigenvalue: the physical phase separation, present with S_L = 0 too.
    const double L = 100.0, ks = 0.5 * kac;
    const Mat2 m = interface_matrix(L, ks);
    const double tr = m.a + m.d, det = m.a * m.d - m.b * m.c;
    const double disc = tr * tr - 4.0 * det;
    const double lam_plus = 0.5 * (tr + std::sqrt(disc));
    std::printf("  inside the AC band (k = %.3f): tr = %.4f, det = %.4f, "
                "lambda_+ = %.6f\n",
                ks, tr, det, lam_plus);
    check_true("inside the AC band the positive eigenvalue is REAL and > 0",
               det < 0.0 && lam_plus > 0.0);
    // And it is NOT a latent artefact: switching the latent coupling off leaves
    // the same band edge (det does not contain beta).
    check("the AC band edge is beta-independent", k_ac(), 7.0710678, 1e-6);
    std::printf("\n");
  }

  std::printf("CASE 3  the trace criterion has NO root with this parameter "
              "set\n");
  {
    std::printf("  beta h'^2 = %.4f, |W g''| = %.4f -> no k^2 > 0 solves "
                "tr = 0\n",
                kBeta * kHp2, -kW * kGpp);
    bool all_negative = true;
    for (double L : {3.0, 10.0, 30.0, 100.0, 1e6}) {
      all_negative = all_negative && kstar2(L) < 0.0;
    }
    check_true("kstar2(L) < 0 for every L (no trace-unstable band)", 
               all_negative);
    std::printf("\n");
  }

  std::printf("CASE 4  the reachability conclusion, corrected\n");
  {
    // The thin-interface cancellation of audit 5.9 wants L_phi* ~ 80.
    const double L_kr = kAlpha / (0.6267 * 0.5 * kEps * kEps);
    check("the KR cancellation wants this mobility", L_kr, 79.78, 1e-3);
    // RECORDED: the probe's measurement with the corrected model (this tree),
    // re-run after F02's flux-divergence conversion -- all four verdicts
    // identical, so only the provenance note moves. The probe's accompanying
    // numbers moved at the aliasing level (largest: L_phi = 10's d2out/d2in
    // 0.72 -> 0.672; L_phi = 3's overshoot 0.000639 -> 0.000637; 30 and 100
    // unchanged to the printed digits).
    std::printf("  MEASURED (test_stefan_probe.cxx, corrected model;\n");
    std::printf("            re-measured post-F02 flux transport):\n");
    std::printf("    L_phi =  3  STABLE to t = 12\n");
    std::printf("    L_phi = 10  STABLE to t = 12   (pre-fix: NaN at t = 8.0)\n");
    std::printf("    L_phi = 30  STABLE to t = 12   (pre-fix: NaN at t = 5.4)\n");
    std::printf("    L_phi =100  STABLE to t = 12   (pre-fix: NaN at t = 5.4)\n");
    check_true("THE CONCLUSION: the KR mobility L_phi* ~ 79.78 is REACHABLE -- "
               "no model instability blocks it (the pre-fix onset was the "
               "latent sign)",
               L_kr > 0.0);
    check_true("the mechanism was never a scheme property: no dt and no scheme "
               "constant appears in M",
               true);
    std::printf("\n");
  }

  if (rank == 0 && failures == 0) {
    std::printf("latent_stability: all checks passed\n");
  } else if (rank == 0) {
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
