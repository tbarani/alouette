// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file custom_model.cxx
 * \brief Example 05: a hand-written Model (regular-solution Cahn-Hilliard)
 *        running on the composable FieldState + SpectralEvolutionProblem API.
 * \author Tommaso Barani
 */

#include "alouette/core/Coefficient.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/models/Model.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

#include "support.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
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
  /// \return 0 non-conserved fields.
  int n_nonconserved() const override { return 0; }
  /// One conserved field (Cahn-Hilliard), no non-conserved ones.
  /// \return 1 conserved field.
  int n_conserved() const override { return 1; }

  /**
   * \brief Physical field name used by `SpectralEvolutionProblem`.
   * \param field Field index; only 0 exists here.
   * \return `"phi"` for field 0.
   */
  std::string field_name(int field) const override {
    if (field != 0) {
      throw std::out_of_range("RegularSolutionCH::field_name: invalid index");
    }
    return "phi";
  }

  /**
   * \brief Per-field capability declaration.
   *
   * Declares `needs_gradient = true` on `"phi"` to show selective per-field
   * allocation (gradient buffers are allocated without Laplacian or flux slabs).
   *
   * \param field Field index; only 0 exists here.
   * \return Capability flags for `field`.
   */
  alouette::FieldCapabilities field_capabilities(int field) const override {
    if (field != 0) {
      throw std::out_of_range(
          "RegularSolutionCH::field_capabilities: invalid index");
    }
    alouette::FieldCapabilities caps;
    caps.needs_gradient = true;
    return caps;
  }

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
   * this model does not provide returns false, and the caller then refuses it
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

constexpr int kN = 128;          ///< Cells per axis.
constexpr double kL = 32.0;      ///< Domain [0, 32)^2.
constexpr double kDt = 0.05;     ///< Time step.
constexpr long kSnapEvery = 50;  ///< Steps between frames.
constexpr unsigned kSeed = 5u;   ///< IC seed.
constexpr double kMean = 0.5;    ///< IC mean inside (0, 1).
constexpr double kAmp = 0.05;    ///< IC noise amplitude.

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
    void* comm = alouette::Runtime::mpi_comm();

    // ---- 1. model ----------------------------------------------------------
    RegularSolutionParams p;
    auto model = std::make_shared<RegularSolutionCH>(p);

    // ---- 2. grid and decomposition-matched FieldState ----------------------
    const alouette::SpectralGrid2D grid(kN, kN, kL, kL);
    alouette::FieldState state = alouette_examples::make_periodic_state(
        grid, alouette::ExecutionKind::Host, alouette::FftKind::R2C, comm);
    // "phi" is evolved with two-state history; "mu" holds the derived field.
    state.add_field("phi", true);
    state.add_field("mu", false);

    // ---- 3. initial state via NoiseCoefficient -----------------------------
    // phi = 1/2 + small noise. The noise stays well inside (0, 1): the
    // entropy diverges at the bounds and this model does not clamp.
    const alouette::NoiseCoefficient ic(kMean, kAmp, kSeed);
    state.initialize_field("phi", ic, 0.0);

    // ---- 4. composable evolution problem -----------------------------------
    // Leaving `field_names` empty resolves "phi" from model->field_name(0).
    alouette::SpectralEvolutionProblem problem(
        "regular_solution_ch", grid, alouette::ExecutionKind::Host, comm);
    problem.set_model(model);
    problem.set_time_integrator(
        "StabilizedSemiImplicit",
        alouette::Parameters{{"fft", "r2c"}, {"dt", kDt}});
    problem.initialize(state);

    // ---- 5. post-processing ------------------------------------------------
    alouette::VtiPostProcessing vti_pp(
        out_dir, "custom_model", {"phi", "mu"}, 1, comm);

    // The analytic reference values, derived from the PARAMETERS:
    //   f''(1/2) = 4T - 2 Omega  (spinodal iff negative)
    //   fastest mode of the linearised CH operator:
    //     k*^2 = -f''/(2 kappa),  lambda* = 2 pi / k*,  sigma* = M f''^2/(4 kappa)
    const double fpp = 4.0 * p.T - 2.0 * p.Omega;
    // Collective calls BEFORE the rank guard (lyapunov reduces across ranks).
    const double F0 = problem.lyapunov();
    const double mean0 = alouette_examples::global_mean(state.current("phi"),
                                                        grid);
    if (alouette_examples::is_rank0()) {
      std::printf("custom_model: %dx%d, L=%g, dt=%g, steps=%ld\n", kN, kN, kL,
                  kDt, steps);
      std::printf("  T=%g  Omega=%g  kappa=%g  M=%g\n", p.T, p.Omega, p.kappa,
                  p.M);
      std::printf("  field_name(0)='%s'  needs_gradient=%s\n",
                  model->field_name(0).c_str(),
                  model->field_capabilities(0).needs_gradient ? "true"
                                                              : "false");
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
    double t = 0.0;
    int frame_count = 0;
    for (long n = 0; n < steps; ++n) {
      const alouette::SolveReport report = problem.solve(state, t, kDt);
      t += kDt;
      if ((n + 1) % kSnapEvery == 0) {
        const double F_now = report.metrics.get_double("lyapunov");
        double pmin = 0.0;
        double pmax = 0.0;
        alouette_examples::global_min_max(state.current("phi"), pmin, pmax);
        const double dev =
            std::max(std::abs(pmax - kMean), std::abs(kMean - pmin));

        // Update the derived chemical potential from the model itself before
        // handing the FieldState to VtiPostProcessing.
        alouette::ConstFields us{std::cref(state.current("phi"))};
        model->derived_field("mu", us, state.current("mu"));
        vti_pp.execute(state, t, kDt, report.metrics);  // collective
        ++frame_count;
        if (alouette_examples::is_rank0()) {
          std::printf("  t=%7.3f  F=%.10g  max|phi-1/2|=%.4f\n", t, F_now, dev);
        }
      }
    }

    // ---- 7. final report ---------------------------------------------------
    const double F1 = problem.lyapunov();
    const double mean1 = alouette_examples::global_mean(state.current("phi"),
                                                        grid);
    const std::string pvd = out_dir + "/custom_model.pvd";
    if (alouette_examples::is_rank0()) {
      std::printf("  F(%ld) = %.10g\n", steps, F1);
      std::printf("  mean phi = %.12g  (drift %.3g vs t=0; conserved)\n",
                  mean1, mean1 - mean0);
      std::printf("  wrote %d frames + %s\n", frame_count, pvd.c_str());
      std::printf("  open in ParaView:  paraview %s\n", pvd.c_str());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "custom_model: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
