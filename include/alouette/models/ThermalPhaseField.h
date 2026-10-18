// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file ThermalPhaseField.h
 * \brief Coupled thermal / phase-field model with a PHASE-DEPENDENT
 *        conductivity.
 * \author Tommaso Barani
 *
 * Solves, on a periodic domain:
 *
 *   d_t phi = L_phi [ kappa lap phi - df/dphi|_T ]
 *   d_t H   = div( alpha(phi) grad T ),   T = (H + S_L h(phi)) / c_p
 *
 * with the free energy
 *
 *   f(phi, T) = W g(phi) + (S_L/T_m)(T - T_m) h(phi)
 *               - (c_p/(2 T_m))(T - T_m)^2,
 *   g(phi) = phi^2 (1-phi)^2,   h(phi) = phi^2 (3 - 2 phi),
 *
 * and the conductivity interpolated between the phases,
 *
 *   alpha(phi) = h(phi) alpha_alpha + [1 - h(phi)] alpha_beta.
 *
 * ---------------------------------------------------------------------------
 * WHY ENTHALPY AND NOT TEMPERATURE
 * ---------------------------------------------------------------------------
 * The textbook form of the latent-heat coupling is
 *
 *   d_t T = alpha lap T + S_L d_t phi,
 *
 * and it does not fit this framework: the temperature equation would then need
 * BOTH a diagonal symbol acting on T (-alpha k^2) and a Laplacian acting on phi,
 * and the interface offers one symbol per field. Beckermann's derivation of that
 * form states the assumption it rests on -- "equal and constant specific heats
 * ... and EQUAL THERMAL CONDUCTIVITIES" -- so it is precisely the case we need
 * to leave behind.
 *
 * Evolving the enthalpy removes the problem. H = c_p T - S_L h(phi) is the
 * conserved quantity (the MINUS sign is forced: the internal energy carries
 * -S_L h(phi), so freezing releases latent heat -- see temperature()), T is
 * recovered pointwise, and
 *
 *   d_t H = div( alpha(phi) grad T ),   T = (H + S_L h(phi)) / c_p
 *
 * is expressible with a diagonal symbol for the reference part and a pointwise
 * density for the correction. The literature calls this the energy density used
 * as an auxiliary variable (Ramirez & Beckermann, PRE 70, 051608), and the
 * modern structure-preserving schemes go further in the same direction by using
 * entropy or inverse temperature as the evolved variable.
 *
 * ---------------------------------------------------------------------------
 * THE TRANSPORT IS CARRIED AS A FLUX, NOT AN EXPANDED POINTWISE FORM (F02)
 * ---------------------------------------------------------------------------
 * A phase-dependent conductivity makes the operator VARIABLE-COEFFICIENT:
 *
 *   div( alpha(phi) grad T ) = alpha lap T + grad alpha . grad T
 *
 * Both sides are the same continuum operator, and the right-hand side is a
 * product of two derivatives, which no diagonal symbol can express. Until
 * 2026-10-18 this model carried that expanded right-hand side as a pointwise
 * density and subtracted `A lap H` from it.
 *
 * DISCRETELY the two forms are NOT the same, and that was audit finding F02
 * (docs/CODE_AUDIT_2026-10-18.md): a pointwise product of sampled fields folds
 * harmonics beyond Nyquist back onto the resolved band, and the post-hoc 2/3
 * filter cannot remove content that has already folded -- so the expanded
 * form's discrete mean is not zero, while the implicit reference Laplacian
 * (`L_H(0) = 0`) cannot cancel it. Total enthalpy then drifts by the spurious
 * mean. The transport is therefore declared as a FLUX DIVERGENCE
 * (Model::has_flux / Model::flux_density; docs/DESIGN_THERMAL_FLUX_TRANSPORT.md):
 *
 *   density: n_H = -A lap H
 *   flux:    J_H = alpha(phi) grad T,   div J realized as sum_c i k_c FT(J_c)
 *
 * whose k = 0 symbol vanishes identically, so the transport cannot change the
 * total on any grid, whatever the aliasing in the flux samples. THIS MODEL is
 * the reason the hook exists; every constant-coefficient model needs nothing
 * (its `P(0) = 0` already makes conservation exact by construction).
 *
 * The implicit part uses the constant reference split of Zhu, Chen, Shen &
 * Tikare (PRE 60, 3564, 1999), acting on the field's OWN transform (H, not T):
 *
 *   A = (max alpha + min alpha)/(2 c_p),   L_H = -A k^2,   n_H = -A lap H
 *
 * so thermal diffusion -- the STIFFEST term in the system -- is treated
 * implicitly and exactly, and the explicit half `-A lap H` cancels the
 * implicit `-A k^2` below the dealiasing cut, term by term. What remains is
 * the flux. The stability argument is untouched by the conversion: the mode
 * amplification is `rho = (1 - dt k^2 (alpha/c_p - A))/(1 + dt k^2 A)` and
 * `|rho| <= 1` for every dt exactly when `A >= alpha_max/(2 c_p)`, which the
 * midpoint satisfies with the largest margin.
 *
 * The density `-A lap H` still carries the pre-existing truncation of the
 * density path (recorded as O4 in the design note: it is benign for the
 * band-limited state, since the derivative pipeline feeds it the
 * already-dealiased spectrum).
 *
 * ---------------------------------------------------------------------------
 * THE INTERPOLATION IS MOELANS'
 * ---------------------------------------------------------------------------
 * h(phi) = phi^2 (3 - 2 phi) is the two-phase member of the interpolation family
 * of Moelans, Blanpain & Wollants, whose defining property is a ZERO SLOPE at
 * the equilibrium values of the order parameter (h'(0) = h'(1) = 0). That is
 * what lets a property be interpolated without shifting the minima of the free
 * energy, and it is why the same function is used for alpha here and for the
 * phase fractions in their multi-phase models.
 *
 * ---------------------------------------------------------------------------
 * WHAT THIS MODEL DOES NOT CLAIM
 * ---------------------------------------------------------------------------
 * `lyapunov()` returns `int [W g(phi) + (kappa/2)|grad phi|^2]`, which is NOT
 * the Lyapunov functional of this system: the temperature equation is a
 * diffusion, not a gradient flow of the free energy, so no single functional
 * decreases. Gate on the enthalpy (conserved) and on the reported temperature,
 * never on `lyapunov()`.
 */
#pragma once

#include "alouette/models/Model.h"

namespace alouette {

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
};

/**
 * \brief Coupled thermal / phase-field model, fields `(phi, H)`.
 *
 * Field 0 is the non-conserved order parameter `phi`; field 1 is the conserved
 * enthalpy `H`. The temperature is NOT a field -- it is recovered pointwise as
 * `T = (H + S_L h(phi)) / c_p` and is available through `derived_field("T")`,
 * along with `derived_field("alpha")` for the conductivity actually in force.
 *
 * The enthalpy's transport `div(alpha(phi) grad T)` is carried as a FLUX
 * DIVERGENCE (`has_flux(1)`): the density is `-A lap H` (the reference split's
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
  int n_nonconserved() const override;
  /**
   * \brief Number of conserved fields.
   * \return 1: the enthalpy `H`.
   */
  int n_conserved() const override;
  /**
   * \brief Whether this model wants the fields' gradients and Laplacians.
   * \return Always true: the flux `J_H = alpha(phi) grad T` is built from the
   *         fields' first derivatives, and the file header explains why the
   *         variable-coefficient transport cannot be a diagonal symbol.
   */
  bool needs_gradients() const override;

  void linear_symbol(int field, const SpectralGrid2D& grid,
                     Field<std::complex<double>>& L) const override;
  void nonlinear_symbol(int field, const SpectralGrid2D& grid,
                        Field<std::complex<double>>& P) const override;
  double stabilization(int field) const override;
  void bulk_density(const ConstFields& u, Field<double>& out) const override;
  double gradient_coeff(int field) const override;
  bool conserves_mass(int field) const override;
  void explicit_rhs(const ConstFields& u, const Fields& N) const override;
  void explicit_rhs(const ConstFields& u, const FieldDerivatives& d,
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
  bool has_flux(int field) const override;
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
  void flux_density(const ConstFields& u, const FieldDerivatives& d,
                    Fields& J) const override;
  bool derived_field(const std::string& name, const ConstFields& u,
                     Field<double>& out) const override;
  std::string name() const override;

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
   * \brief h'(phi) = 6 phi (1 - phi). Zero at both equilibria.
   * \param phi The order parameter.
   * \return The derivative.
   */
  static double interpolation_prime(double phi);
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
   * internal_energy() documents) and recovering T carries PLUS. The opposite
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
  static double interpolation_double_prime(double phi);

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
  double free_energy(double phi, double T) const;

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
  double internal_energy(double phi, double T) const;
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
  double reference_diffusivity() const;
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
