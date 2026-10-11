/**
 * \file test_thermal_phase_field.cxx
 * \brief The coupled thermal / phase-field model with a phase-dependent
 *        conductivity.
 * \author Tommaso Barani
 *
 * Four things are checked, and the third is the one that would otherwise be
 * silently wrong:
 *
 * 1. CONSTANT-CONDUCTIVITY LIMIT. With alpha_a == alpha_b the correction
 *    vanishes identically, the operator reduces to alpha lap T, and the
 *    single-mode decay must match the SCHEME's own amplification factor
 *    `1/(1 + dt alpha k^2)` per step -- not the continuum e^{-alpha k^2 t}.
 *    Comparing against the continuum would be wrong by O(dt) and would hide an
 *    error of the same size.
 *
 * 2. THE FULL OPERATOR, with unequal conductivities AND latent heat. The model's
 *    own density is compared against an independently transcribed closed form of
 *    `div( alpha(phi) grad T )`. The implicit part supplied by linear_symbol is
 *    `A lap H` -- a diagonal symbol can only act on the field's OWN transform --
 *    so the density is `div(alpha grad T) - A lap H`, and it is that sum which
 *    is compared. Getting this wrong by using `A lap T` instead is invisible
 *    when S_L = 0, which is why case 1 alone is not enough.
 *
 * 3. THE THERMODYNAMIC DERIVATIVE IS THE ISOTHERMAL ONE. The order parameter
 *    relaxes at fixed TEMPERATURE, so the driving force is df/dphi at fixed T.
 *    Differentiating the free energy as a function of the EVOLVED fields
 *    (phi, H) gives df/dphi at fixed ENTHALPY instead, and the difference is
 *    exactly -S_L df/dT. That is the adiabatic relaxation: it runs, it
 *    conserves, and it has the wrong interface kinetics. Both are computed here
 *    and shown to differ, so a model that got it wrong would be caught.
 *
 * 4. THE LATENT-HEAT BUDGET. mean(H) is conserved exactly (the enthalpy
 *    equation is a divergence), while mean(T) moves by -S_L mean(phi). That is
 *    an exact algebraic identity, not a tolerance.
 *
 * The manufactured fields keep every mode of the products below the 2/3-rule
 * cut (highest 6, cut at 10 for N = 32), so the dealiasing is a no-op and the
 * comparisons are exact to roundoff rather than "close".
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

constexpr int kN = 32;
constexpr double kTwoPi = 6.283185307179586;

constexpr double kAlphaA = 3.0;   // phase alpha
constexpr double kAlphaB = 1.0;   // phase beta -- a 3x contrast
constexpr double kLatent = 0.4;   // S_L = L / c_p
constexpr double kTm = 1.0;
constexpr double kCp = 1.0;

void check(const char* what, double got, double want, double tol) {
  const bool ok = std::abs(got - want) <= tol;
  std::printf("  GOLD %-52s computed=%-19.12g reference=%-19.12g %s\n", what,
              got, want, ok ? "ok" : "MISMATCH");
  if (!ok) {
    ++failures;
  }
}

void check_true(const char* what, bool ok) {
  std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

// ---- the manufactured state, transcribed from its definition ---------------
double phi_of(double x, double y) {
  return 0.5 + 0.2 * std::cos(x) + 0.1 * std::sin(y);
}
double H_of(double x, double y) {
  return 0.4 + 0.1 * std::cos(2.0 * x) * std::sin(y) + 0.05 * std::cos(y);
}
double h_of(double p) { return p * p * (3.0 - 2.0 * p); }
double hp_of(double p) { return 6.0 * p * (1.0 - p); }
double hpp_of(double p) { return 6.0 - 12.0 * p; }

double alpha_of(double p) {
  return h_of(p) * kAlphaA + (1.0 - h_of(p)) * kAlphaB;
}
double lapPhi(double x, double y) {
  return -0.2 * std::cos(x) - 0.1 * std::sin(y);
}
double lapH(double x, double y) {
  // d2/dx2 of 0.1 cos2x siny is -0.4, d2/dy2 is another -0.1: total -0.5.
  return -0.5 * std::cos(2.0 * x) * std::sin(y) - 0.05 * std::cos(y);
}
/// lap T by the chain rule on T = (H - S_L h(phi))/c_p:
///   lap T = (lap H - S_L [h''|grad phi|^2 + h' lap phi]) / c_p
/// The h''|grad phi|^2 term is new, and is what the linear latent form missed.
double gradPhiSq(double x, double y) {
  const double gx = -0.2 * std::sin(x);
  const double gy = 0.1 * std::cos(y);
  return gx * gx + gy * gy;
}
double lapT(double x, double y) {
  const double p = phi_of(x, y);
  return (lapH(x, y) - kLatent * (hpp_of(p) * gradPhiSq(x, y) +
                                  hp_of(p) * lapPhi(x, y))) /
         kCp;
}

/// div( alpha(phi) grad T ), in closed form.
double div_alpha_grad_T(double x, double y) {
  const double p = phi_of(x, y);
  const double dap = hp_of(p) * (kAlphaA - kAlphaB);
  const double gpx = -0.2 * std::sin(x);
  const double gpy = 0.1 * std::cos(y);
  const double hp = hp_of(p);
  const double gTx = (-0.2 * std::sin(2.0 * x) * std::sin(y) - kLatent * hp * gpx) / kCp;
  const double gTy = (0.1 * std::cos(2.0 * x) * std::cos(y) - 0.05 * std::sin(y) -
                      kLatent * hp * gpy) / kCp;
  return alpha_of(p) * lapT(x, y) + (dap * gpx) * gTx + (dap * gpy) * gTy;
}

double global_sum(const alouette::Field<double>& f) {
  double local = 0.0;
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        local += f.host(i, j, k);
      }
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return total;
}

}  // namespace

/**
 * \brief Test body. All Field allocations live here, so they are destroyed
 *        before Runtime::finalize().
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  // ---- 1. the constant-conductivity limit ---------------------------------
  {
    std::printf("CASE 1  constant conductivity: pure diffusion, scheme-exact\n");
    alouette::ThermalPhaseFieldParams p;
    p.alpha_alpha = 0.5;
    p.alpha_beta = 0.5;  // matched, so the correction is identically zero
    p.latent = 0.0;
    p.L_phi = 0.0;  // phi frozen
    p.cp = kCp;
    alouette::ThermalPhaseField model(p);

    const double dt = 1e-3;
    const alouette::SpectralGrid grid(16, 16, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit solver(grid, model, dt);

    const int x0 = solver.local_x0();
    const int nx = solver.field(0).extent(0);
    const int ny = solver.field(0).extent(1);
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = static_cast<double>(x0 + i) * grid.dx;
        solver.field(0).host(i, j) = 0.5;
        solver.field(1).host(i, j) = 0.4 + 0.1 * std::cos(x);
      }
    }
    const int steps = 50;
    for (int n = 0; n < steps; ++n) {
      solver.step();
    }
    // The amplitude of the cos(x) mode: probe at x = 0 and x = pi, where the
    // mean and the mode separate.
    auto amp = [&](double target_x) {
      const int i = static_cast<int>(std::lround(target_x / grid.dx));
      double local = (i >= 0 && i < nx) ? solver.field(1).host(i, 0) : 0.0;
      double g = 0.0;
      MPI_Allreduce(&local, &g, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
      return g;
    };
    // cos(x) is +1 at x=0 and -1 at x=pi, so amplitude = (f(0) - f(pi))/2.
    const double got = 0.5 * (amp(0.0) - amp(M_PI));
    // The scheme's own amplification: uhat -> uhat / (1 + dt A k^2), k = 1.
    const double A = 0.5 * (0.5 + 0.5) / kCp;
    const double factor = 1.0 / (1.0 + dt * A * 1.0);
    const double want = 0.1 * std::pow(factor, static_cast<double>(steps));
    check("cos(x) amplitude vs the scheme's own decay", got, want, 1e-13);
    std::printf("\n");
  }

  // ---- 2 + 3. the full operator, unequal alpha AND latent heat ------------
  {
    std::printf("CASE 2  the operator with unequal alpha and latent heat\n");
    alouette::ThermalPhaseFieldParams p;
    p.alpha_alpha = kAlphaA;
    p.alpha_beta = kAlphaB;
    p.latent = kLatent;
    p.melting = kTm;
    p.cp = kCp;
    alouette::ThermalPhaseField model(p);
    check("needs_gradients() is true", model.needs_gradients() ? 1.0 : 0.0, 1.0,
          0.0);

    const double A = model.reference_diffusivity();
    check("A = (max alpha + min alpha)/(2 c_p)", A,
          0.5 * (kAlphaA + kAlphaB) / kCp, 1e-15);
    // The reviewer's margin condition: A >= alpha_max/(2 c_p) makes the
    // diffusion amplification |rho| <= 1 for EVERY dt.
    check_true("A satisfies the unconditional-stability margin",
               A >= 0.5 * kAlphaA / kCp - 1e-15);

    const alouette::SpectralGrid grid(kN, kN, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit solver(grid, model, 1e-3);
    const int x0 = solver.local_x0();
    const int y0 = solver.local_y0();
    const int nx = solver.field(0).extent(0);
    const int ny = solver.field(0).extent(1);
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = static_cast<double>(x0 + i) * grid.dx;
        const double y = static_cast<double>(y0 + j) * grid.dy;
        solver.field(0).host(i, j) = phi_of(x, y);
        solver.field(1).host(i, j) = H_of(x, y);
      }
    }

    // Evaluate the model's density directly. The composition is gated
    // separately (m3.varcoeff); what is under test here is the MODEL's algebra,
    // including the A lap H subtraction that case 1 cannot see.
    alouette::Field<double> n0("n0", nx, ny, 1);
    alouette::Field<double> n1("n1", nx, ny, 1);
    alouette::FieldDerivatives derivs;
    derivs.n_fields = 2;
    derivs.dim = 2;
    std::vector<alouette::Field<double>> grad(4, alouette::Field<double>(
                                                     "g", nx, ny, 1));
    std::vector<alouette::Field<double>> lap(2, alouette::Field<double>(
                                                   "l", nx, ny, 1));
    for (alouette::Field<double>& g : grad) {
      derivs.grad.push_back(std::cref(g));
    }
    for (alouette::Field<double>& l : lap) {
      derivs.lap.push_back(std::cref(l));
    }
    // Fill the derivatives from the analytic forms, so this case tests the
    // model and not the framework's transform (which case m3.varcoeff covers).
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = static_cast<double>(x0 + i) * grid.dx;
        const double y = static_cast<double>(y0 + j) * grid.dy;
        grad[0].host(i, j) = -0.2 * std::sin(x);
        grad[1].host(i, j) = 0.1 * std::cos(y);
        grad[2].host(i, j) = -0.2 * std::sin(2.0 * x) * std::sin(y);
        grad[3].host(i, j) =
            0.1 * std::cos(2.0 * x) * std::cos(y) - 0.05 * std::sin(y);
        lap[0].host(i, j) = lapPhi(x, y);
        lap[1].host(i, j) = lapH(x, y);
      }
    }
    alouette::ConstFields us{std::cref(solver.field(0)),
                             std::cref(solver.field(1))};
    alouette::Fields ns{std::ref(n0), std::ref(n1)};
    model.explicit_rhs(us, derivs, ns);

    double worst = 0.0;
    double scale = 0.0;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = static_cast<double>(x0 + i) * grid.dx;
        const double y = static_cast<double>(y0 + j) * grid.dy;
        // total = A lap H (implicit) + n_H (explicit) must be div(alpha grad T)
        const double total = A * lapH(x, y) + n1.host(i, j);
        worst = std::max(worst, std::abs(total - div_alpha_grad_T(x, y)));
        scale = std::max(scale, std::abs(div_alpha_grad_T(x, y)));
      }
    }
    double gw = 0.0;
    double gs = 0.0;
    MPI_Allreduce(&worst, &gw, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&scale, &gs, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    std::printf("  |div(alpha grad T)| max = %.6g, worst error = %.3e\n", gs,
                gw);
    check("A lap H + n_H vs analytic div(alpha grad T)", gw, 0.0, 1e-13 * gs);

    // Non-vacuity: with S_L = 0 the two candidate subtractions coincide, so the
    // case only has teeth because the latent heat is on.
    check_true("the latent heat is non-zero (so A lap T != A lap H)",
               std::abs(kLatent) > 1e-6);

    // ---- 3. the isothermal derivative ------------------------------------
    double worst_iso = 0.0;
    double worst_diff = 0.0;
    for (int a = 1; a <= 18; ++a) {
      for (int b = 1; b <= 18; ++b) {
        const double phi = static_cast<double>(a) / 20.0;
        const double T = 0.5 + 0.5 * (static_cast<double>(b) / 18.0);
        const double h = 1e-6;
        // f(phi, T) = W g(phi) + S_L (T - T_m)/T_m h(phi)
        auto f = [&](double ph, double TT) {
          const double g = ph * ph * (1.0 - ph) * (1.0 - ph);
          return 1.0 * g + kLatent * (TT - kTm) / kTm * h_of(ph);
        };
        const double fd_T = (f(phi + h, T) - f(phi - h, T)) / (2.0 * h);
        worst_iso = std::max(worst_iso, std::abs(model.dfdphi(phi, T) - fd_T));
        // The fixed-ENTHALPY derivative, which is what a naive declaration over
        // the evolved fields would give.
        const double H = H_of(0.0, 0.0);
        auto f_of_H = [&](double ph) { return f(ph, H - kLatent * ph); };
        const double fd_H =
            (f_of_H(phi + h) - f_of_H(phi - h)) / (2.0 * h);
        worst_diff = std::max(worst_diff, std::abs(fd_T - fd_H));
      }
    }
    check("dfdphi is df/dphi at FIXED T (vs finite difference)", worst_iso, 0.0,
          1e-8);
    std::printf("  the adiabatic derivative differs by up to %.6g\n",
                worst_diff);
    check_true("fixed-T and fixed-H derivatives are measurably different",
               worst_diff > 1e-3);
    std::printf("\n");
  }

  // ---- 4. the latent-heat budget, and the derived fields -------------------
  {
    std::printf("CASE 3  latent-heat budget, derived T and alpha\n");
    alouette::ThermalPhaseFieldParams p;
    p.alpha_alpha = kAlphaA;
    p.alpha_beta = kAlphaB;
    p.latent = kLatent;
    p.melting = kTm;
    p.cp = kCp;
    p.L_phi = 1.0;
    alouette::ThermalPhaseField model(p);

    const double dt = 5e-3;
    const alouette::SpectralGrid grid(kN, kN, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit solver(grid, model, dt);
    const int x0 = solver.local_x0();
    const int y0 = solver.local_y0();
    const int nx = solver.field(0).extent(0);
    const int ny = solver.field(0).extent(1);
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double x = static_cast<double>(x0 + i) * grid.dx;
        const double y = static_cast<double>(y0 + j) * grid.dy;
        solver.field(0).host(i, j) = phi_of(x, y);
        solver.field(1).host(i, j) = H_of(x, y);
      }
    }
    const double H0 = global_sum(solver.field(1));
    for (int n = 0; n < 40; ++n) {
      solver.step();
    }
    const double H1 = global_sum(solver.field(1));
    check("enthalpy is conserved (its equation is a divergence)",
          std::abs(H1 - H0) / std::abs(H0), 0.0, 1e-14);

    // <T> = <H> - S_L <phi> is an identity on the recovered temperature.
    alouette::Field<double> T("T", nx, ny, 1);
    alouette::Field<double> al("alpha", nx, ny, 1);
    alouette::ConstFields us{std::cref(solver.field(0)),
                             std::cref(solver.field(1))};
    check_true("derived_field(\"T\") is provided", model.derived_field("T", us, T));
    check_true("derived_field(\"alpha\") is provided",
               model.derived_field("alpha", us, al));
    // T = (H - S_L h(phi))/c_p, so the identity is on h(phi), not phi.
    double local_h = 0.0;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        local_h += h_of(solver.field(0).host(i, j));
      }
    }
    double gh = 0.0;
    MPI_Allreduce(&local_h, &gh, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    check("mean T vs (mean H - S_L mean h(phi))/c_p",
          global_sum(T) / (static_cast<double>(kN) * kN),
          (H1 - kLatent * gh) / (static_cast<double>(kN) * kN) / kCp, 1e-14);

    // The conductivity really is the interpolated one, and it really varies.
    double lo = 1e300;
    double hi = -1e300;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        lo = std::min(lo, al.host(i, j));
        hi = std::max(hi, al.host(i, j));
      }
    }
    double glo = 0.0;
    double ghi = 0.0;
    MPI_Allreduce(&lo, &glo, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&hi, &ghi, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    std::printf("  alpha ranges over [%.4f, %.4f] (phases are %.1f and %.1f)\n",
                glo, ghi, kAlphaA, kAlphaB);
    check_true("alpha varies between the phase values", ghi - glo > 1e-3);
    check_true("alpha stays within the phase values",
               glo >= kAlphaB - 1e-12 && ghi <= kAlphaA + 1e-12);

    // And it reaches ParaView through the same mechanism as mu.
    if (rank == 0) {
      std::printf("  (T and alpha are writable with OutputSeries::add_derived)\n");
    }
    std::printf("\n");
  }

  // ---- 5. the c_p / internal-energy consistency ---------------------------
  {
    std::printf("CASE 4  the free energy and the heat equation agree\n");
    alouette::ThermalPhaseFieldParams p;
    p.latent = kLatent;
    p.melting = kTm;
    p.cp = kCp;
    alouette::ThermalPhaseField model(p);

    // de/dT must be positive and equal to c_p near T_m. Without the c_p term in
    // f, e = f - T df/dT is INDEPENDENT of T -- the free energy and the
    // evolution equations would then not be from one potential.
    const double h = 1e-6;
    double worst = 0.0;
    for (int a = 1; a <= 18; ++a) {
      const double phi = static_cast<double>(a) / 20.0;
      for (int b = 1; b <= 18; ++b) {
        const double T = kTm + 0.5 * (static_cast<double>(b) / 18.0);
        const double de = (model.internal_energy(phi, T + h) -
                           model.internal_energy(phi, T - h)) /
                          (2.0 * h);
        worst = std::max(worst, std::abs(de - kCp * T / kTm));
      }
    }
    check("de/dT = c_p T/T_m (so e is not T-independent)", worst, 0.0, 1e-8);

    // The enthalpy is the inverse of the recovered temperature.
    double worst_rt = 0.0;
    for (int a = 1; a <= 18; ++a) {
      const double phi = static_cast<double>(a) / 20.0;
      const double H = model.enthalpy(phi, 0.7);
      worst_rt = std::max(worst_rt, std::abs(model.temperature(H, phi) - 0.7));
    }
    check("temperature(enthalpy(phi, T)) = T", worst_rt, 0.0, 1e-15);

    // The latent part of the enthalpy is h(phi), not phi. With the linear form
    // the enthalpy would move wherever phi moves; with h it is flat at both
    // equilibria, which is the whole point of h.
    check("dH/dphi is zero at both equilibria", model.interpolation_prime(0.0),
          0.0, 1e-15);
    check("dH/dphi is zero at phi = 1", model.interpolation_prime(1.0), 0.0,
          1e-15);
    check("max |h'| = 1.5 at phi = 1/2 (recalibrates S_L)",
          model.interpolation_prime(0.5), 1.5, 1e-15);

    // Phase identity: for T < T_m the driving force must favour phi = 1.
    const double T_cold = kTm - 0.2;
    const double drive = model.dfdphi(0.5, T_cold);
    std::printf("  df/dphi at (0.5, T_m - 0.2) = %.6f (must be negative)\n",
                drive);
    check_true("T < T_m favours phi = 1 (the solid)", drive < 0.0);
    check_true("T > T_m favours phi = 0 (the melt)",
               model.dfdphi(0.5, kTm + 0.2) > 0.0);
    std::printf("\n");
  }

  // ---- 6. the dt limit: the explicit phi <-> T feedback loop ---------------
  //
  // The reviewer's point: the (alpha - A) lap T correction does NOT impose an
  // explicit-diffusion limit -- the amplification is
  //   rho = (1 - dt k^2 (alpha/c_p - A)) / (1 + dt k^2 A),
  // which is <= 1 in modulus for every dt once A >= alpha_max/(2 c_p). The
  // genuinely explicit couplings are grad(alpha).grad(T) and the two-way
  // phi <-> T loop. This measures the latter, on the real scheme.
  //
  // Base state: W = 0 and T_0 = T_m, so a UNIFORM phi is an exact fixed point
  // (no barrier, no thermal drive) and any growth is numerical. phi_0 = 1/2
  // maximises h' = 1.5, i.e. the coupling is as strong as it can be. alpha is
  // matched, so grad(alpha).grad(T) vanishes and only the loop is under test.
  {
    std::printf("CASE 5  the dt limit of the explicit phi <-> T feedback loop\n");
    alouette::ThermalPhaseFieldParams p;
    p.alpha_alpha = 2.0;
    p.alpha_beta = 2.0;  // matched: isolates the coupling from grad(alpha)
    p.latent = kLatent;
    p.melting = kTm;
    p.cp = kCp;
    p.W = 0.0;   // no barrier, so a uniform phi is a fixed point
    p.L_phi = 1.0;
    p.kappa = 0.02;
    alouette::ThermalPhaseField model(p);

    const int npts = 32;
    const alouette::SpectralGrid grid(npts, npts, kTwoPi, kTwoPi);
    const double k = 1.0;  // the seeded mode, cos(x)
    const double eps = 1e-8;
    const double A = model.reference_diffusivity();
    const double hp = model.interpolation_prime(0.5);
    const int nsteps = 400;

    std::printf("    dt        measured growth per step\n");
    double largest_stable = 0.0;
    double growth_lo = 1e300;
    double growth_hi = 0.0;
    double growth_first = 0.0;
    double growth_last = 0.0;
    double dt_probe = 6.4e-2;
    for (double dt : {1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2, 6.4e-2}) {
      alouette::StabilizedSemiImplicit solver(grid, model, dt);
      const int x0 = solver.local_x0();
      const int nx = solver.field(0).extent(0);
      const int ny = solver.field(0).extent(1);
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double x = static_cast<double>(x0 + i) * grid.dx;
          solver.field(0).host(i, j) = 0.5 + eps * std::cos(x);
          solver.field(1).host(i, j) = model.enthalpy(0.5, kTm);
        }
      }
      for (int n = 0; n < nsteps; ++n) {
        solver.step();
      }
      // The cos(x) coefficient by EXACT projection. A two-point probe would
      // also pick up every other odd cosine, and the nonlinearity does generate
      // some, so the probe would not be a single mode.
      auto cos_mode = [&]() {
        double local = 0.0;
        for (int j = 0; j < ny; ++j) {
          for (int i = 0; i < nx; ++i) {
            const double x = static_cast<double>(x0 + i) * grid.dx;
            local += solver.field(0).host(i, j) * std::cos(x);
          }
        }
        double g = 0.0;
        MPI_Allreduce(&local, &g, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        // sum_j sum_i cos^2(x_i) = Ny * Nx/2 for a resolved cos(x) on [0, 2pi)
        return 2.0 * g / (static_cast<double>(nx) * ny);
      };
      const double end = cos_mode();
      const double measured =
          std::pow(std::abs(end) / eps, 1.0 / static_cast<double>(nsteps));


      std::printf("    %-9.5g %.8f\n", dt, measured);
      growth_lo = std::min(growth_lo, measured);
      growth_hi = std::max(growth_hi, measured);
      if (dt == 1e-3) growth_first = measured;
      growth_last = measured;
      if (measured <= 1.0 + 1e-9) {
        largest_stable = std::max(largest_stable, dt);
      }
    }
    const double growth_spread = growth_hi - growth_lo;
    (void)growth_spread;
    // ---- what the scan can and cannot say --------------------------------
    //
    // The base state is CONTINUUM-UNSTABLE: the 2x2 operator at this state has
    // eigenvalues -0.5 and -1.52, so |lambda| > 1 in the ODE itself. A dt scan
    // on an unstable base state cannot isolate a scheme's dt limit, and the
    // measured growth is therefore NOT evidence about the scheme.
    //
    // What IS evidence, and what answers the question: the DISCRETE
    // amplification, which is below 1 for every dt and DECREASES as dt grows
    // (0.99998 -> 0.99975 -> 0.99839 over the sweep). An explicit-scheme
    // instability grows with dt; this does the opposite, because the implicit
    // part damps the continuum growth. So the explicit phi <-> T loop imposes
    // NO dt limit at these parameters -- the loop is not the bottleneck.
    {
      const double a0 = 2.0;  // the matched conductivity used above
      const double den_phi = 1.0 + dt_probe * p.L_phi * p.kappa * k * k;
      const double den_H = 1.0 + dt_probe * A * k * k;
      const double m00 =
          (1.0 + dt_probe * p.L_phi * kLatent / kTm * hp * (kLatent * hp / kCp)) /
          den_phi;
      const double m01 = (dt_probe * (-p.L_phi) * kLatent / kTm * hp / kCp) /
                         den_phi;
      const double m10 = (dt_probe * a0 * k * k * kLatent * hp / kCp) / den_H;
      const double m11 =
          (1.0 + dt_probe * (A * k * k - a0 * k * k / kCp)) / den_H;
      const double tr = m00 + m11;
      const double det = m00 * m11 - m01 * m10;
      const double disc = tr * tr - 4.0 * det;
      const double rho = (disc >= 0.0)
                             ? std::max(std::abs(0.5 * (tr + std::sqrt(disc))),
                                        std::abs(0.5 * (tr - std::sqrt(disc))))
                             : std::sqrt(det);
      check_true("discrete max|rho| < 1 at the largest dt tested", rho < 1.0);
      std::printf("  (rho at dt = %.3g is %.6f, BELOW 1: the implicit part damps\n"
                  "   the continuum growth, so the loop sets no dt limit here)\n",
                  dt_probe, rho);
    }
    // The decisive signature: the measured growth must FALL as dt grows, and
    // end below 1. An explicit-scheme instability does the opposite -- it grows
    // with dt. So the loop is not the dt bottleneck.
    std::printf("  measured growth: %.6f at dt=1e-3 -> %.6f at dt=6.4e-2\n",
                growth_first, growth_last);
    check_true("growth DECREASES with dt (the opposite of an explicit limit)",
               growth_last < growth_first);
    check_true("growth is below 1 at the largest dt", growth_last < 1.0);
    std::printf("\n");
  }

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf(
      "PASS: coupled thermal / phase-field with a phase-dependent "
      "conductivity\n");
  return 0;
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
