// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file ThermalPhaseField.h
 * \brief Coupled thermal / phase-field model with a PHASE-DEPENDENT
 *        conductivity.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/models/Model.h"

namespace alouette {

/// Phase interpolation polynomial used in `ThermalPhaseField`.
enum class ThermalInterpolation {
  Cubic,   ///< `h(phi) = phi^2 (3 - 2 phi)` (default; backwards-compatible).
  Quintic  ///< `h(phi) = phi^3 (10 - 15 phi + 6 phi^2)` (zero well curvature).
};

/**
 * \brief Parameters of the coupled thermal / phase-field model.
 *
 * All quantities are non-dimensional, matching the rest of the project: `f` and
 * `kappa` carry no units, and real units are a prerequisite for the application
 * layer.
 */
struct ThermalPhaseFieldParams {
  /// Thermal diffusivity of phase alpha (phi = 1).
  double alpha_alpha{1.0};
  /// Thermal diffusivity of phase beta (phi = 0).
  double alpha_beta{1.0};
  /// S_L = L / c_p: the latent heat per unit specific heat, in temperature
  /// units. Zero means no latent heat and T is then a passive diffuser.
  double latent{0.0};
  /// Melting temperature T_m.
  double melting{1.0};
  /// Specific heat c_p. Only the RATIO L/c_p enters the dynamics, but it must
  /// be explicit: without a T-dependent term in the free energy the implied
  /// internal energy does not depend on T, so the free energy and the evolution
  /// equations are not from one potential.
  double cp{1.0};
  /// Barrier height W in `W g(phi)`.
  double W{1.0};
  /// Gradient coefficient kappa of the order parameter.
  double kappa{0.02};
  /// Phase-field mobility L_phi.
  double L_phi{1.0};
  /// Stabilization S for the order parameter's nonlinear term. The enthalpy
  /// needs none: its linear part is already implicit.
  double stabilization{0.0};
  /// Interpolation polynomial `h(phi)` used for latent heat and conductivity.
  ThermalInterpolation interpolation{ThermalInterpolation::Cubic};
};

/**
 * \brief Coupled thermal / phase-field model, fields `(phi, H)`.
 *
 * Field 0 is the non-conserved order parameter `phi`; field 1 is the conserved
 * enthalpy `H`. The temperature is NOT a field -- it is recovered pointwise as
 * `T = (H + S_L h(phi)) / c_p` and is available through `derivedField("T")`,
 * along with `derivedField("alpha")` for the conductivity actually in force.
 *
 * The enthalpy's transport `div(alpha(phi) grad T)` is carried as a FLUX
 * DIVERGENCE (`hasFlux(1)`): the density is `-A lap H` (the reference split's
 * explicit half) and the flux is `J_H = alpha(phi) grad T`. That is the F02
 * conversion; the file header above derives why the expanded pointwise form is
 * not discretely conservative and this one is.
 */
class ThermalPhaseField : public Model {
 public:
  /**
   * \brief Construct the model.
   * \param params Model parameters.
   * \throws std::invalid_argument If a diffusivity is negative, or kappa or
   *         L_phi is negative, or c_p or T_m is not positive.
   */
  explicit ThermalPhaseField(ThermalPhaseFieldParams params = {});

  /**
   * \brief Number of non-conserved fields.
   * \return 1: the order parameter `phi`.
   */
  int nNonconserved() const override;
  /**
   * \brief Number of conserved fields.
   * \return 1: the enthalpy `H`.
   */
  int nConserved() const override;
  /**
   * \brief Whether this model wants the fields' gradients and Laplacians.
   * \return Always true: the flux `J_H = alpha(phi) grad T` is built from the
   *         fields' first derivatives, and the file header explains why the
   *         variable-coefficient transport cannot be a diagonal symbol.
   */
  bool needsGradients() const override;

  void linearSymbol(int field, const SpectralGrid2D& grid,
                     Field<std::complex<double>>& L) const override;
  void nonlinearSymbol(int field, const SpectralGrid2D& grid,
                        Field<std::complex<double>>& P) const override;
  double stabilization(int field) const override;
  void bulkDensity(const ConstFields& u, Field<double>& out) const override;
  double gradientCoeff(int field) const override;
  bool conservesMass(int field) const override;
  void explicitRhs(const ConstFields& u, const Fields& N) const override;
  void explicitRhs(const ConstFields& u, const FieldDerivatives& d,
                    const Fields& N) const override;

  /**
   * \brief Whether field `a`'s explicit term carries a flux-divergence
   *        component.
   *
   * True for the enthalpy (field 1) only: its transport is the flux
   * `J_H = alpha(phi) grad T` (audit F02,
   * docs/DESIGN_THERMAL_FLUX_TRANSPORT.md). The order parameter's transport is
   * local and carries no flux.
   *
   * \param field Index of the order parameter in the fixed field layout.
   * \return True for field 1, false for field 0 (and out-of-range indices).
   */
  bool hasFlux(int field) const override;
  /**
   * \brief The enthalpy flux `J_{1,c} = alpha(phi) gT_c`, per axis.
   *
   * With `gT_c = (grad H_c + S_L h'(phi) grad phi_c)/c_p`, so the spectral
   * divergence `sum_c i k_c FT(J_{1,c})` is `div(alpha grad T)` for the
   * band-limited state, with a k = 0 coefficient of exactly zero on every grid
   * (the structural conservation the expanded form lacks -- see the file
   * header).
   *
   * Only the field-1 slabs (indices `1 * dim + c`) are written; the field-0
   * slabs are left untouched (they are zeroed at solver construction and never
   * read).
   *
   * \param u The current real fields, in the fixed field layout.
   * \param d The gradients and Laplacians of `u` (the flux reads only the
   *          first derivatives).
   * \param J Output: flux densities in the `a * dim + c` layout.
   * \throws std::logic_error Never: this model always provides its flux.
   */
  void fluxDensity(const ConstFields& u, const FieldDerivatives& d,
                    Fields& J) const override;
  bool derivedField(const std::string& name, const ConstFields& u,
                     Field<double>& out) const override;
  std::string name() const override;
  /** \brief Versioned formulation and all runtime coefficients.
   * \return Canonical physics identity JSON; non-finite coefficients refuse.
   */
  std::string physicsDefinition() const override;

  // ---- the model's own thermodynamics, callable --------------------------
  // The verification suite must evaluate these directly; inlined into the
  // kernels they would be unreachable.

  /**
   * \brief h(phi) = phi^2 (3 - 2 phi), the Moelans two-phase interpolation.
   * \param phi The order parameter.
   * \return The alpha-phase fraction, in [0, 1].
   */
  static double interpolation(double phi);
  /**
   * \brief Evaluate the requested interpolation polynomial `h(phi)`.
   * \param phi The order parameter.
   * \param kind Interpolation polynomial (`Cubic` or `Quintic`).
   * \return Interpolated phase fraction.
   */
  static double interpolation(double phi, ThermalInterpolation kind);
  /**
   * \brief h'(phi) = 6 phi (1 - phi). Zero at both equilibria.
   * \param phi The order parameter.
   * \return The derivative.
   */
  static double interpolationPrime(double phi);
  /**
   * \brief Evaluate the first derivative `h'(phi)` for `kind`.
   * \param phi The order parameter.
   * \param kind Interpolation polynomial (`Cubic` or `Quintic`).
   * \return First derivative of the interpolation polynomial.
   */
  static double interpolationPrime(double phi, ThermalInterpolation kind);
  /**
   * \brief Evaluate this model's configured interpolation polynomial `h(phi)`.
   * \param phi The order parameter.
   * \return Interpolated phase fraction.
   */
  double evalInterpolation(double phi) const;
  /**
   * \brief Evaluate this model's configured interpolation derivative `h'(phi)`.
   * \param phi The order parameter.
   * \return First derivative `h'(phi)`.
   */
  double evalInterpolationPrime(double phi) const;
  /**
   * \brief Evaluate this model's configured interpolation second derivative `h''(phi)`.
   * \param phi The order parameter.
   * \return Second derivative `h''(phi)`.
   */
  double evalInterpolationDoublePrime(double phi) const;
  /**
   * \brief Diffuse-interface width `eps = sqrt(2 * kappa / W)`.
   * \return Positive interface width parameter.
   * \throws std::invalid_argument If `W <= 0` or `kappa <= 0`.
   */
  double interfaceWidth() const;
  /**
   * \brief Positive dimensionless thin-interface asymptotic correction constant `|C_TI|`.
   *
   * Defines the effective kinetic coefficient of the one-dimensional steady
   * planar interface:
   * \verbatim
   * beta_eff = T_m / (3 * eps * L_phi * S_L) - (eps * S_L / alpha_beta) * |C_TI|
   * \endverbatim
   * Exact closed forms hold at `alpha_ratio == 1`: `19/60` (`Cubic`) and
   * `209/840` (`Quintic`). General positive ratios use composite quadrature.
   *
   * \param alpha_ratio Diffusivity ratio `alpha_alpha / alpha_beta` (strictly positive).
   * \param kind Interpolation polynomial (`Cubic` or `Quintic`).
   * \return Positive dimensionless constant `|C_TI|`.
   * \throws std::invalid_argument If `alpha_ratio` is non-finite or non-positive.
   */
  static double thinInterfaceConstant(
      double alpha_ratio,
      ThermalInterpolation kind = ThermalInterpolation::Cubic);
  /**
   * \brief Thin-interface mobility `L_phi*` that cancels first-order kinetic undercooling.
   * \verbatim
   * L_phi* = (T_m * alpha_beta) / (3 * eps^2 * S_L^2 * |C_TI|)
   * \endverbatim
   * \param params Model parameters (positive `W`, `kappa`, `alpha_alpha`,
   *               `alpha_beta`, `melting`, and nonzero `latent`).
   * \return Calibrated mobility `L_phi*`.
   * \throws std::invalid_argument If any required parameter is invalid.
   */
  static double thinInterfaceMobility(const ThermalPhaseFieldParams& params);
  /**
   * \brief Effective sharp-interface kinetic coefficient `beta_eff` for this model.
   * \return `beta_eff` (zero when `L_phi == thinInterfaceMobility(params())`).
   * \throws std::invalid_argument If `L_phi <= 0`, `eps <= 0`, `latent == 0`,
   *         or either diffusivity is non-positive.
   */
  double effectiveKineticCoeff() const;
  /**
   * \brief alpha(phi), the conductivity in force.
   * \param phi The order parameter.
   * \return The interpolated diffusivity.
   */
  double conductivity(double phi) const;
  /**
   * \brief T = (H + S_L h(phi)) / c_p, the recovered temperature.
   *
   * TWO separate things fix this form: the latent part is `h(phi)`, NOT `phi`,
   * and its sign is PLUS.
   *
   * The FUNCTION is forced by the free energy: the coupling is `h(phi)`, so the
   * entropy `s = -df/dT` is proportional to `h(phi)`. Using `phi` instead
   * releases latent heat wherever `d_t phi` is non-zero -- including far from
   * either equilibrium -- which is exactly the pathology `h` was chosen to
   * avoid, since `h'(0) = h'(1) = 0`.
   *
   * The SIGN is forced by the internal energy,
   * `e = f - T df/dT = W g - S_L h + (c_p/(2 T_m))(T^2 - T_m^2)`: its latent
   * term is MINUS S_L h, i.e. the solid has the lower energy and freezing
   * RELEASES latent heat. The conserved variable the heat equation evolves has
   * to be that energy, so `H = c_p T - S_L h(phi)` (up to the approximations
   * internalEnergy() documents) and recovering T carries PLUS. The opposite
   * sign is not a convention: it makes freezing COOL the system, which raises
   * the driving force, which freezes harder -- a positive feedback. See
   * docs/DESIGN_THERMAL_LATENT_SIGN.md.
   *
   * \param H The enthalpy.
   * \param phi The order parameter.
   * \return The temperature.
   */
  double temperature(double H, double phi) const;

  /**
   * \brief H = c_p T - S_L h(phi), the inverse of temperature().
   *
   * The MINUS sign is what makes H the conserved variable: the internal energy
   * carries `-S_L h(phi)` (freezing releases latent heat) and the heat
   * equation's conserved quantity must be that energy. See temperature().
   *
   * \param phi The order parameter.
   * \param T The temperature.
   * \return The enthalpy.
   */
  double enthalpy(double phi, double T) const;

  /**
   * \brief h''(phi) = 6 - 12 phi.
   *
   * The model no longer assembles `lap T` itself -- the transport is in flux
   * form and needs only first derivatives -- but the verification suite's
   * analytic closed forms do, and this is their public handle on it.
   *
   * \param phi The order parameter.
   * \return The second derivative.
   */
  static double interpolationDoublePrime(double phi);
  /**
   * \brief Evaluate the second derivative `h''(phi)` for `kind`.
   * \param phi The order parameter.
   * \param kind Interpolation polynomial (`Cubic` or `Quintic`).
   * \return Second derivative of the interpolation polynomial.
   */
  static double interpolationDoublePrime(double phi, ThermalInterpolation kind);

  /**
   * \brief The Helmholtz free energy density f(phi, T).
   *
   *   f = W g(phi) + (S_L/T_m)(T - T_m) h(phi) - (c_p/(2 T_m))(T - T_m)^2
   *
   * The last term is the heat capacity. It carries no phi, so it changes
   * neither the driving force nor the enthalpy's phi-dependence -- but it is
   * what makes `e = f - T df/dT` depend on T at all, i.e. what makes the free
   * energy and the heat equation come from ONE potential.
   *
   * \param phi The order parameter.
   * \param T The temperature.
   * \return The free energy density.
   */
  double freeEnergy(double phi, double T) const;

  /**
   * \brief The internal energy density e = f - T df/dT.
   *
   * For the above f this is `W g(phi) - S_L h(phi) + (c_p/(2 T_m))(T^2 - T_m^2)`.
   * `de/dT = c_p T/T_m`, which is `c_p` near T = T_m -- the property the model
   * needs to be a thermodynamically closed system.
   *
   * NOTE the `W g(phi)` term: the barrier energy is part of the internal energy
   * too, and the enthalpy evolved here does NOT carry it. That is a documented
   * omission, not an oversight -- see the class comment.
   *
   * \param phi The order parameter.
   * \param T The temperature.
   * \return The internal energy density.
   */
  double internalEnergy(double phi, double T) const;
  /**
   * \brief df/dphi at FIXED T.
   *
   * The distinction matters and is easy to get wrong: the free energy is a
   * function of (phi, T), and the order parameter relaxes at fixed temperature.
   * Differentiating f(phi, (H + S_L h(phi))/c_p) with respect to phi instead
   * gives df/dphi at fixed ENTHALPY, which differs by exactly -S_L df/dT -- an
   * ADIABATIC relaxation rather than an isothermal one, and O(S_L^2). The two
   * agree only when there is no latent heat.
   *
   * \param phi The order parameter.
   * \param T The temperature, held fixed.
   * \return df/dphi at fixed T.
   */
  double dfdphi(double phi, double T) const;
  /**
   * \brief The constant reference diffusivity A = (max alpha + min alpha)/(2 c_p).
   * \return The reference diffusivity used by the implicit part (the symbol acts
   *         on H, so the c_p scaling of T = H/c_p is folded in here).
   */
  double referenceDiffusivity() const;
  /**
   * \brief The parameters this model was built with.
   * \return A const reference to the parameters.
   */
  const ThermalPhaseFieldParams& params() const { return p_; }

 private:
  /// Model parameters.
  ThermalPhaseFieldParams p_;
};

}  // namespace alouette
