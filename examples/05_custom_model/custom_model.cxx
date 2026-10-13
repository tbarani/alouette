// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file custom_model.cxx
 * \brief Example 05: a HAND-WRITTEN Model -- Cahn-Hilliard with the
 *        regular-solution free energy, with the whole interface contract
 *        spelled out.
 * \author Tommaso Barani
 *
 * WHEN TO HAND-WRITE A MODEL
 * --------------------------
 * Most models should be DECLARED in JSON and code-generated (example 10), and
 * that is the supported path. Hand-write a Model when the declaration cannot
 * express what you need: parameters that come from your code rather than a
 * file, a linear operator that is not a power of k, coupling to a state the
 * declaration has no way to name. `alouette::ThermalPhaseField` is the
 * library's own example of that decision.
 *
 * WHAT A MODEL MUST PROVIDE
 * -------------------------
 * The evolution PDE for a field u_a is du_a/dt = L_a u_a + P_a[n_a(u)], where
 * the integrator owns L_a and P_a as DIAGONAL spectral symbols and the model
 * owns the pointwise density n_a:
 *
 *   conserved (Cahn-Hilliard):     L_a = -M_a kappa_a k^4,  n_a = df/du_a,
 *                                  P_a = -M_a k^2   (the Laplacian)
 *   non-conserved (Allen-Cahn):    L_a = -M_a kappa_a k^2,  n_a = -M_a df/du_a,
 *                                  P_a = 1
 *
 * plus the local thermodynamics for the Lyapunov functional (bulk_density,
 * gradient_coeff), the layout (n_nonconserved/n_conserved, conserves_mass),
 * the stabilization S_a, and optionally derived fields. The class below
 * implements every one of them and nothing else: there is no hidden hook.
 *
 * THE PHYSICS
 * -----------
 * The regular-solution (logarithmic) free energy, defined on 0 < phi < 1:
 *
 *   f(phi)     = T [ phi ln phi + (1 - phi) ln(1 - phi) ] + Omega phi (1-phi)
 *   df/dphi    = T ln( phi / (1 - phi) ) + Omega (1 - 2 phi)
 *   d2f/dphi2  = T / phi + T / (1 - phi) - 2 Omega
 *
 * Its spinodal is d2f/dphi2 < 0, which at phi = 1/2 is T < Omega/2. The
 * example's parameters (T = 0.4, Omega = 1.2) put the state INSIDE the
 * spinodal and the analytic reference values are printed before the run --
 * derived from the parameters, not from the model, because a reference that
 * shares an implementation with the thing it checks is not a reference.
 *
 * Note the shape of the design: the two density callables (f and df/dphi) are
 * used by BOTH the evolution kernels and the derived field, so a frame's `mu`
 * and the dynamics cannot disagree -- one implementation, two consumers.
 *
 * RUN IT
 * ------
 *   ./build/examples/custom_model [out_dir] [steps]
 *   # defaults: out_custom_model, 1000 steps of dt = 0.05
 *   paraview out_custom_model/custom_model.pvd
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "support.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>

namespace {

/**
 * \brief Parameters of the regular-solution model.
 *
 * All non-dimensional, like the rest of the project. The defaults are the ones
 * the example runs with; edit them and watch the analytic block change.
 */
struct RegularSolutionParams {
  /// Temperature. The state phi = 1/2 is inside the spinodal when T < Omega/2.
  double T{0.4};
  /// Interaction energy Omega: the well depth scale of the demixing term.
  double Omega{1.2};
  /// Gradient coefficient kappa in the (kappa/2)|grad phi|^2 term.
  double kappa{0.5};
  /// Mobility M in dphi/dt = M lap(df/dphi).
  double M{1.0};
  /// Stabilization S for the nonlinear term. Cahn-Hilliard needs none (the
  /// exact spectral gradient is monotone even at S = 0); the knob is here
  /// because every Model must declare one.
  double S{0.0};
};

/**
 * \brief Cahn-Hilliard with the regular-solution free energy.
 *
 * Defined on 0 < phi < 1: the logarithmic entropy diverges at the bounds, so
 * the model does NOT clamp and does NOT guard per cell (a silent clamp would
 * change the physics). The initial condition must stay inside the interval,
 * and mass conservation keeps the mean there; a production model would add an
 * explicit refusal at the boundary instead of returning NaN.
 */
class RegularSolutionCH final : public alouette::Model {
 public:
  /**
   * \brief Construct the model.
   * \param params Model parameters.
   * \throws std::invalid_argument If T or M is not positive, or kappa is
   *         negative.
   */
  explicit RegularSolutionCH(RegularSolutionParams params = {})
      : p_(params) {
    if (!(p_.T > 0.0)) {
      throw std::invalid_argument("RegularSolutionCH: T must be > 0");
    }
    if (!(p_.M > 0.0)) {
      throw std::invalid_argument("RegularSolutionCH: M must be > 0");
    }
    if (p_.kappa < 0.0) {
      throw std::invalid_argument("RegularSolutionCH: kappa must be >= 0");
    }
  }

  /// One conserved field (Cahn-Hilliard), no non-conserved ones.
  int n_nonconserved() const override { return 0; }
  /// One conserved field (Cahn-Hilliard), no non-conserved ones.
  int n_conserved() const override { return 1; }

  /**
   * \brief The diagonal linear symbol: L = -M kappa k^4 for a conserved field.
   * \param field Field index; only 0 exists here.
   * \param grid  The solver's grid, for ksq() at GLOBAL modes.
   * \param L     Output: the symbol over this rank's slab.
   */
  void linear_symbol(int field, const alouette::SpectralGrid2D& grid,
                     alouette::Field<std::complex<double>>& L) const override {
    alouette::Runtime::for_each_3d(
        L.extent(0), L.extent(1), L.extent(2), [&](alouette::Index3D ijk) {
          const double k2 = grid.ksq(ijk.i, ijk.j, ijk.k);
          double s = 0.0;
          switch (field) {
            case 0:
              s = -p_.M * p_.kappa * k2 * k2;
              break;
            default:
              break;
          }
          L.host(ijk.i, ijk.j, ijk.k) = std::complex<double>(s, 0.0);
        });
  }

  /**
   * \brief The pointwise density n = df/dphi (Cahn-Hilliard convention).
   *
   * The integrator applies P = -M k^2 to its transform, giving
   * M lap(df/dphi) -- the conserved right-hand side.
   *
   * \param u The current fields (this rank's slab); u[0] is phi.
   * \param N Output: the density of every field.
   */
  void explicit_rhs(const alouette::ConstFields& u,
                    const alouette::Fields& N) const override {
    alouette::Runtime::for_each_3d(
        N[0].get().extent(0), N[0].get().extent(1), N[0].get().extent(2),
        [&](alouette::Index3D ijk) {
          N[0].get().host(ijk.i, ijk.j, ijk.k) =
              dfdphi(u[0].get().host(ijk.i, ijk.j, ijk.k));
        });
  }

  /**
   * \brief The diagonal symbol applied to the density: P = -M k^2.
   * \param field Field index; only 0 exists here.
   * \param grid  The solver's grid.
   * \param P     Output: the symbol over this rank's slab.
   */
  void nonlinear_symbol(int field, const alouette::SpectralGrid2D& grid,
                        alouette::Field<std::complex<double>>& P)
      const override {
    alouette::Runtime::for_each_3d(
        P.extent(0), P.extent(1), P.extent(2), [&](alouette::Index3D ijk) {
          const double k2 = grid.ksq(ijk.i, ijk.j, ijk.k);
          double s = 0.0;
          switch (field) {
            case 0:
              s = -p_.M * k2;
              break;
            default:
              break;
          }
          P.host(ijk.i, ijk.j, ijk.k) = std::complex<double>(s, 0.0);
        });
  }

  /**
   * \brief Stabilization constant for the nonlinear term.
   * \param field Field index.
   * \return S from the parameters; 0 needs no justification for CH.
   */
  double stabilization(int field) const override {
    (void)field;
    return p_.S;
  }

  /**
   * \brief The local free-energy density f(phi) for the Lyapunov functional.
   * \param u   The current fields; u[0] is phi.
   * \param out Output: f over this rank's slab.
   */
  void bulk_density(const alouette::ConstFields& u,
                    alouette::Field<double>& out) const override {
    alouette::Runtime::for_each_3d(
        out.extent(0), out.extent(1), out.extent(2),
        [&](alouette::Index3D ijk) {
          out.host(ijk.i, ijk.j, ijk.k) =
              f_density(u[0].get().host(ijk.i, ijk.j, ijk.k));
        });
  }

  /**
   * \brief The gradient coefficient kappa of the (kappa/2)|grad phi|^2 term.
   * \param field Field index.
   * \return kappa from the parameters.
   */
  double gradient_coeff(int field) const override {
    (void)field;
    return p_.kappa;
  }

  /**
   * \brief Whether the field conserves its mass.
   * \param field Field index.
   * \return True: the only field is conserved.
   */
  bool conserves_mass(int field) const override {
    (void)field;
    return true;
  }

  /**
   * \brief Derived field by name: `mu` is the chemical potential df/dphi.
   *
   * The same callable the dynamics use, exposed for post-processing. A name
   * this model does not provide returns false, and the writer then refuses it
   * rather than writing an empty array.
   *
   * \param name Requested field name.
   * \param u    The current fields; u[0] is phi.
   * \param out  Output: the derived field over this rank's slab.
   * \return True if `name` is "mu", false otherwise.
   */
  bool derived_field(const std::string& name, const alouette::ConstFields& u,
                     alouette::Field<double>& out) const override {
    if (name != "mu") {
      return false;
    }
    alouette::Runtime::for_each_3d(
        out.extent(0), out.extent(1), out.extent(2),
        [&](alouette::Index3D ijk) {
          out.host(ijk.i, ijk.j, ijk.k) =
              dfdphi(u[0].get().host(ijk.i, ijk.j, ijk.k));
        });
    return true;
  }

  /**
   * \brief The model name, matched against a checkpoint's recorded name.
   * \return The declared name of this model.
   */
  std::string name() const override { return "regular_solution_ch"; }

 private:
  /// f(phi) = T[phi ln phi + (1-phi) ln(1-phi)] + Omega phi (1-phi).
  /// \param phi The order parameter, in (0, 1).
  /// \return The local free-energy density.
  double f_density(double phi) const {
    return p_.T * (phi * std::log(phi) + (1.0 - phi) * std::log(1.0 - phi)) +
           p_.Omega * phi * (1.0 - phi);
  }

  /// df/dphi = T ln(phi/(1-phi)) + Omega (1 - 2 phi).
  /// \param phi The order parameter, in (0, 1).
  /// \return The chemical potential.
  double dfdphi(double phi) const {
    return p_.T * std::log(phi / (1.0 - phi)) + p_.Omega * (1.0 - 2.0 * phi);
  }

  RegularSolutionParams p_;
};

constexpr int kN = 128;      ///< Cells per axis.
constexpr double kL = 32.0;  ///< Domain [0, 32)^2.
constexpr double kDt = 0.05; ///< Time step.
constexpr long kSnapEvery = 50;  ///< Steps between frames.
constexpr unsigned kSeed = 5u;   ///< IC seed.

}  // namespace

/**
 * \brief Example 05 entry point.
 * \param argc Argument count; forwarded to alouette::Runtime::init.
 * \param argv Argument vector; argv[1] = output directory, argv[2] = steps.
 * \return 0 on success, 1 if the run threw.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  const std::string out_dir = (argc > 1) ? argv[1] : "out_custom_model";
  const long steps = (argc > 2) ? std::atol(argv[2]) : 1000;

  int rc = 0;
  try {
    // ---- 1. model ----------------------------------------------------------
    RegularSolutionParams p;
    RegularSolutionCH model(p);

    // ---- 2. grid -----------------------------------------------------------
    alouette::SpectralGrid2D grid(kN, kN, kL, kL);

    // ---- 3. solver ---------------------------------------------------------
    alouette::StabilizedSemiImplicit solver(grid, model, kDt);

    // ---- 4. initial state --------------------------------------------------
    // phi = 1/2 + small noise. The noise must stay well inside (0, 1): the
    // entropy diverges at the bounds and this model does not clamp.
    alouette_examples::fill_noise(solver.field(0), solver.local_x0(),
                                  solver.local_y0(), 0.5, 0.05, kSeed);

    // ---- 5. output ---------------------------------------------------------
    alouette::OutputSeries out(out_dir, "custom_model",
                               alouette::output_grid(solver.grid()),
                               alouette::Runtime::mpi_comm());
    out.add("phi", solver.field(0));

    // `mu` comes from the MODEL, exactly as it would for a generated one: the
    // interface is the same, which is the point of the interface.
    alouette::ConstFields us{std::cref(solver.field(0))};
    out.add_derived("mu", model, us);

    // The analytic reference values, derived from the PARAMETERS:
    //   f''(1/2) = 4T - 2 Omega  (spinodal iff negative)
    //   fastest mode of the linearised CH operator:
    //     k*^2 = -f''/(2 kappa),  lambda* = 2 pi / k*,  sigma* = M f''^2/(4 kappa)
    const double fpp = 4.0 * p.T - 2.0 * p.Omega;
    // Collective calls BEFORE the rank guard (lyapunov reduces across ranks).
    const double F0 = solver.lyapunov();
    const double mean0 = alouette_examples::global_mean(solver.field(0),
                                                        solver.grid());
    if (alouette_examples::is_rank0()) {
      std::printf("custom_model: %dx%d, L=%g, dt=%g, steps=%ld\n", kN, kN, kL,
                  kDt, steps);
      std::printf("  T=%g  Omega=%g  kappa=%g  M=%g\n", p.T, p.Omega, p.kappa,
                  p.M);
      if (fpp < 0.0 && p.kappa > 0.0) {
        const double k_star = std::sqrt(-fpp / (2.0 * p.kappa));
        std::printf(
            "  analytic: f''(1/2) = 4T - 2 Omega = %g < 0  -> spinodal\n", fpp);
        std::printf(
            "  analytic: fastest mode lambda* = %.3f, growth rate sigma* = "
            "%.3f\n",
            2.0 * M_PI / k_star, p.M * fpp * fpp / (4.0 * p.kappa));
      } else {
        std::printf(
            "  analytic: f''(1/2) = %g is NOT negative -> outside the "
            "spinodal,\n  nothing grows; lower T or raise Omega to see a "
            "pattern.\n",
            fpp);
      }
      std::printf("  F(0) = %.10g\n", F0);
    }

    // ---- 6. time loop ------------------------------------------------------
    for (long n = 0; n < steps; ++n) {
      solver.step();
      if ((n + 1) % kSnapEvery == 0) {
        const double F_now = solver.lyapunov();  // collective
        double pmin = 0.0;
        double pmax = 0.0;
        alouette_examples::global_min_max(solver.field(0), pmin, pmax);
        const double dev =
            std::max(std::abs(pmax - 0.5), std::abs(0.5 - pmin));
        out.write(solver.time());  // collective
        if (alouette_examples::is_rank0()) {
          std::printf("  t=%7.3f  F=%.10g  max|phi-1/2|=%.4f\n", solver.time(),
                      F_now, dev);
        }
      }
    }

    // ---- 7. final report ---------------------------------------------------
    const double F1 = solver.lyapunov();
    const double mean1 = alouette_examples::global_mean(solver.field(0),
                                                        solver.grid());
    if (alouette_examples::is_rank0()) {
      std::printf("  F(%ld) = %.10g\n", steps, F1);
      std::printf("  mean phi = %.12g  (drift %.3g vs t=0; conserved)\n",
                  mean1, mean1 - mean0);
      std::printf("  wrote %d frames + %s\n", out.frame_count(),
                  out.collector_path().c_str());
      std::printf("  open in ParaView:  paraview %s\n",
                  out.collector_path().c_str());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "custom_model: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
