// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PoreMigration.h
 * \brief Pore migration in UO2 under a frozen temperature gradient (the
 *        milestone M-a model).
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/models/Model.h"

#include <cmath>

namespace alouette {

/**
 * \brief Parameters of the pore-migration model.
 *
 * All quantities are SI, matching the SLOTH/PoroMigration reference run
 * (tests/ThermalCoupling/2D_amr/test1 of /home/tommy/projects/PoroMigration):
 * lengths in m, energies in J, concentrations in mol/m^3, the gas constant in
 * J/(mol K). The defaults are that run's coefficient set (with the run line's
 * `-rhos_tilde 5.0e-6`), except that the SLOTH run line's `-mob 250` is
 * divided by `T = 2000 K` to give the mobility in the model's units.
 *
 * \see PoreMigration::sloth_parameters and
 *      PoreMigration::nondim_parameters for the two recorded coefficient sets.
 */
struct PoreMigrationParams {
  /// Molar gas constant R [J/(mol K)] (SLOTH Physical::R).
  double gas_constant{8.314462618};
  /// Avogadro constant N_A [1/mol] (SLOTH Physical::NA).
  double avogadro{6.02214076e23};
  /// Planck constant h [J s] (SLOTH Physical::H).
  double planck{6.62607015e-34};
  /// Molar mass of UO2 [kg/mol] (SLOTH Physical::M_UO2 = 270.03e-3).
  double molar_mass_uo2{0.27003};

  /// Interface width epsilon [m].
  double thickness{1.0e-6};
  /// Interface energy sigma [J/m^2].
  double sigma{0.57};
  /// Order-parameter mobility M_phi [m^3/(J s)]: SLOTH's `-mob 250` divided
  /// by T = 2000 K.
  double mobility{0.125};
  /// Stabilization S of the order parameter's nonlinear term.
  double stabilization{0.0};

  /// Vapor diffusivity D_v [m^2/s].
  double diffusivity_vapor{1.0e-3};
  /// Diffusivity scaling xi: D_v(phi) = (1 - q(phi)) xi D_v.
  double xi{1.0};
  /// Curvature ratio k = a_s/a_v (the solid/vapor susceptibility ratio).
  double curvature_ratio{1.0e4};
  /// Solid molar concentration rho_s [mol/m^3]. Enters ONLY the Allen-Cahn
  /// SolidGas driving force `M p'(phi) rho_s T (psi - psi_eq)` (SLOTH's
  /// SolidGas integrator gets this value as its `solid_phase_concentration`).
  double rhos{3.91e4};
  /**
   * \brief The SCALED solid concentration of SLOTH's potential/concentration
   *        equation [mol/m^3].
   *
   * The reference run uses `-rhos_tilde 5.0e-6`, not the physical
   * 3.91e4 mol/m^3. In SLOTH this number plays two roles, and the port keeps
   * both: (a) the latent coefficient `b = p'(phi) xi rhos_tilde` of the
   * potential equation, which enters the concentration source as
   * `(rho_phi - b) d_t phi` (`LatentConcentration(1, rhos_tilde, xi, ...)`),
   * and (b) the solid branch of the constitutive law -- ConcUpdate's
   * `solid_phase_concentration` parameter is built from the rhos_tilde entry
   * (both Parameter objects share that key; the concentration update receives
   * the rhos_tilde one), and the rho initial condition uses
   * `vapor_in_solid = rhos_tilde` as well. So `rho_eq`/`rho_eq_phi`/`rho_of`
   * use rhos_tilde, keeping the law's dynamic range O(1) against rho_vap_eq;
   * the physical rhos appears only in the phase-change driving force.
   */
  double rhos_tilde{5.0e-6};

  /// Saturation pressure prefactor p0 [Pa] (SLOTH: exp(32.5081)).
  double p0{std::exp(32.5081)};
  /// Evaporation enthalpy DeltaH [J/mol].
  double evap_enthalpy{6.17e5};
  /// Order of the diffusion interpolation q(phi): 1, 3 or 5 (5 means q = p).
  int q_order{5};

  /// Reference temperature of the SLOTH initial profile [K]. Carried for
  /// M-b/M-d; the M-a model itself freezes whatever `T` the caller supplies.
  double temp_ref{2000.0};
  /// Imposed temperature gradient [K/m]. Carried for M-b/M-d (same reason).
  double grad_temp{1.0e5};
  /// Solid thermal conductivity [W/(m K)] (used from M-d; harmless now).
  double kappa_s{2.25};
  /// Gas thermal conductivity [W/(m K)] (used from M-d; harmless now).
  double kappa_g{0.63};
  /// Solid volumetric heat capacity [J/(m^3 K)] (used from M-d).
  double cp_s{3.87e6};
  /// Gas volumetric heat capacity [J/(m^3 K)] (used from M-d). The OPERATIVE
  /// SLOTH value is `TwoPhaseHeatCapacity()`'s default 1.42e2 (test1 builds the
  /// coefficient default-constructed), not TestParameters.hpp's 1.41e2, which
  /// never reaches a coefficient.
  double cp_g{1.42e2};
  /// Whether to evolve the temperature. REFUSED in M-a (see the constructor).
  bool evolve_temperature{false};
  /**
   * \brief Reference diffusivity D_ref of the conserved concentration.
   *
   * A NEGATIVE value means "use 0.5 xi D_v", the midpoint of the physical
   * mobility's range [0, xi D_v] (the Zhu/Chen/Shen/Tikare reference split,
   * the same one M3b derives independently). Zero disables the implicit
   * reference half, which is then fully explicit.
   */
  double reference_diffusivity_rho{-1.0};
};

/**
 * \brief Pore migration in UO2: `phi` (Allen-Cahn), `T` (frozen in M-a),
 *        `rho` (conserved molar concentration).
 *
 * The model is SLOTH/PoroMigration's thermal-coupling formulation re-expressed
 * in the framework's conserved variable. SLOTH evolves the potential
 * `psi = mu/T`; the framework evolves conserved quantities, so field 2 is the
 * molar concentration `rho` and `psi` is recovered pointwise, exactly as
 * SLOTH's ConcUpdate does.
 *
 * With `p(phi) = phi^3 (6 phi^2 - 15 phi + 10)`, `W(phi) = omega phi^2
 * (1-phi)^2`, `omega = 12 sigma/epsilon` and `lambda = 3 sigma epsilon/2` (the
 * pair that makes the planar interface energy exactly `sigma`):
 *
 * \verbatim
 *   d_t phi = M lambda lap phi - M W'(phi) + M p'(phi) rho_s T (psi - psi_eq)
 *   d_t T   = 0                                              (frozen in M-a)
 *   d_t rho = div( M_psi grad psi ) + (rho_phi - b) d_t phi
 *   b       = p'(phi) xi rho_s_tilde,
 *   rho_phi = d rho/d phi at FIXED psi = rho_eq_phi + C_phi (psi - psi_eq)
 *   psi     = psi_eq(T) + (rho - rho_eq(phi,T)) / (T chi(phi,T))
 *   M_psi   = (1 - clamp(q(phi), 0, 1)) xi D_v rho_vap_eq(T) / R
 * \endverbatim
 *
 * Sign derivation of the phase-change term (verified against the source, not
 * re-derived from memory): the Allen-Cahn residual is
 * `M d_t phi + [-M lambda lap phi + M W'] + M p' * phase_change = 0` with
 * `phase_change = -Delta rho (psi - psi_eq) T` (SolidGasPhaseChangeNLFormIntegrator's
 * `get_phase_change_at_ip`), and `Delta rho = rho_s` because the run fixes
 * `real_delta_rho = false`. Hence `d_t phi = M lambda lap phi - M W' + M p'
 * rho_s T (psi - psi_eq)`, which is the density written above.
 *
 * The concentration source is the faithful transform of the reference's
 * potential equation. SLOTH evolves `psi` through
 *
 * \verbatim
 *   C d_t psi + b d_t phi = div( M_psi grad psi ),   C = T chi
 * \endverbatim
 *
 * while the framework evolves `rho`. Differentiating the constitutive law
 * `rho = rho_eq + C (psi - psi_eq)` at the frozen temperature gives
 * `d_t rho = C d_t psi + rho_phi d_t phi` with the FULL chain-rule
 * derivative `rho_phi = d rho/d phi|_psi = rho_eq_phi + C_phi (psi - psi_eq)`
 * (the `C_phi (psi - psi_eq)` term is not optional: `C = T chi` depends on
 * `phi`), so substituting the potential equation yields the source
 * `(rho_phi - b) d_t phi` written above.
 *
 * The coefficient `b = p'(phi) xi rhos_tilde` is SLOTH's APPROXIMATE latent
 * coefficient (`LatentConcentration(1, rhos_tilde, xi, ...)`), not the exact
 * `rho_phi`. Keeping it reproduces the reference faithfully, at the price
 * that the two differ and the source does not conserve total `rho` exactly.
 *
 * The `d_t phi` that enters that source is the CONTINUUM rate: `N[0]`
 * deliberately omits the linear `M lambda lap phi` (it lives in the implicit
 * linear symbol), so the model adds it back from the derivative view. The
 * rate is still the explicit one: SLOTH's backward-Euler increment
 * `(phi - phi_old)/dt` is not visible through the Model interface, so the
 * model uses the rate assembled from the current state; that is the
 * documented approximation of M-a.
 *
 * The model declares `bulk_density = W(phi)` and `gradient_coeff(0) =
 * lambda`, so the framework's Lyapunov functional is the interface energy
 * density. The COUPLED system is not a gradient flow of that functional: the
 * concentration coupling and the non-conservative latent source break it, so
 * `lyapunov()` is a diagnostic here, not a monotonicity check.
 *
 * The flux `J_rho = M_psi grad psi` is carried as a FLUX DIVERGENCE
 * (`has_flux(2)`), which makes the transport's k = 0 coefficient exactly
 * zero on every grid: the concentration is conserved by the transport by
 * construction, whatever the aliasing. The phase-change source moves it, so
 * the TOTAL is conserved only up to `sum (rho_phi - b) d_t phi`; because `b`
 * is SLOTH's approximation rather than the exact `rho_phi`, that sum is not
 * zero when `d_t phi` is non-zero. That is the reference's own behaviour,
 * carried over deliberately.
 */
class PoreMigration : public Model {
 public:
  /**
   * \brief Construct the model.
   * \param params The model parameters.
   * \throws std::invalid_argument If a parameter is out of its physical
   *         domain or non-finite, if `q_order` is not 1, 3 or 5, or if
   *         `evolve_temperature` is true (M-d; M-a freezes T at its initial
   *         profile).
   */
  explicit PoreMigration(PoreMigrationParams params = {});

  /**
   * \brief The SLOTH/PoroMigration test1 coefficient set (the SI defaults).
   * \return The SI parameters; the defaults of PoreMigrationParams.
   */
  static PoreMigrationParams sloth_parameters();
  /**
   * \brief An O(1) coefficient set that makes the thermodynamics testable.
   *
   * Constants are set to one, the barrier and the gradient coefficient to
   * O(1) (`thickness = 0.05`, `sigma = 1`, `mobility = 1`), and the two
   * concentrations to O(1) (`rhos = 1`, `rhos_tilde = 1e-3`). The curvature
   * ratio stays at its physical 1e4 so the solid response remains stiff. This
   * is the set the kernel-vs-callable and psi-diffusion gates run in: in SI
   * the same identities hold, but the round trip rho -> psi -> rho is
   * conditioned by `d rho/d psi = T chi ~ 1e-8` against `rho ~ 1e4`, which
   * loses a dozen digits and would test the arithmetic, not the algebra.
   *
   * \return The non-dimensional parameter set.
   */
  static PoreMigrationParams nondim_parameters();

  /**
   * \brief Number of non-conserved fields.
   * \return 2: the order parameter `phi` and the temperature `T`.
   */
  int n_nonconserved() const override;
  /**
   * \brief Number of conserved fields.
   * \return 1: the molar concentration `rho`.
   */
  int n_conserved() const override;
  /**
   * \brief Whether this model wants the fields' gradients and Laplacians.
   * \return Always true: the concentration flux `M_psi grad psi` is a
   *         variable-coefficient transport, which no diagonal spectral symbol
   *         can express (see Model.h), and the concentration source needs
   *         `lap phi` to restore the continuum `d_t phi` (the linear half of
   *         the Allen-Cahn equation is implicit and absent from `N[0]`).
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
   * \param field Index of the order parameter in the fixed field layout.
   * \return True for the concentration (field 2) only; the order parameter and
   *         the frozen temperature carry local terms.
   */
  bool has_flux(int field) const override;
  /**
   * \brief The concentration flux `J_{2,c} = M_psi d psi/d x_c`, per axis.
   *
   * The chain rule is exact for the band-limited state:
   * `grad psi = dpsi_drho grad rho + dpsi_dphi grad phi + dpsi_dT grad T`.
   * All three terms are load-bearing; the kernel-vs-callable gate drops each
   * in turn and requires the flux to move by at least one percent.
   *
   * Only the field-2 slabs (indices `2 * dim + c`) are written; the other
   * slabs are left untouched (the solver zeroes them at construction and
   * never reads them).
   *
   * \param u The current real fields, in the fixed field layout.
   * \param d The gradients and Laplacians of `u` (the flux reads only the
   *          first derivatives).
   * \param J Output: flux densities in the `a * dim + c` layout.
   * \throws std::runtime_error If a cell holds a non-finite value or a
   *         non-positive temperature (uniform across ranks).
   */
  void flux_density(const ConstFields& u, const FieldDerivatives& d,
                    Fields& J) const override;
  bool derived_field(const std::string& name, const ConstFields& u,
                     Field<double>& out) const override;
  std::string name() const override;

  /**
   * \brief Tell the model which communicator its cell-loop refusals reduce
   *        over (the Model hook's contract).
   * \param mpi_comm The communicator as an opaque `void*`; `nullptr` means
   *                 `Runtime::mpi_comm()` at call time.
   */
  void set_mpi_comm(void* mpi_comm) override;

  // ---- the model's own thermodynamics, callable --------------------------
  // The verification suite must evaluate these directly; inlined into the
  // kernels they would be unreachable (the M3 kernel-vs-callable rule).

  /**
   * \brief p(phi) = phi^3 (6 phi^2 - 15 phi + 10), SLOTH's H().
   *
   * This is the DYNAMICAL interpolation, unclamped: it multiplies the
   * SolidGas `p'` factor and the latent source `p'`, and it is the potential
   * whose derivative the Allen-Cahn force needs at the state the dynamics
   * actually visits. The CONSTITUTIVE law (`susceptibility`, `rho_eq`,
   * `rho_of`, the `psi` partials) uses interpolation_clamped instead; the two
   * agree on [0, 1], where p is already in [0, 1] and monotone.
   *
   * \param phi The order parameter.
   * \return The solid fraction.
   */
  static double interpolation(double phi);
  /**
   * \brief The constitutive law's solid fraction: `p(phi)` clamped to [0, 1].
   *
   * Used by `susceptibility`, `rho_eq`, `rho_eq_phi`, `rho_of` and the `psi`
   * partials only; the dynamics keep the unclamped polynomial (see
   * `interpolation`). The diffusion interpolation `q` carries its own clamp
   * in `potential_mobility`, matching `PotentialMobility.hpp`: the two are
   * separate coefficients in the reference and stay separate here. The
   * constitutive clamp matches SLOTH's `Susceptibility.hpp`, whose `F` clamps
   * p to [0, 1] for exactly this reason (its `ConcUpdate` forgetting the
   * clamp is the recorded inconsistency, design note sections 3.2 and 11
   * item 9).
   *
   * It bites ONLY for phi outside [0, 1], so the law is unchanged in the
   * physical range: G0's `rho -> psi -> rho` round trip over phi in [0, 1]
   * is unaffected. Outside the physical range it regularizes the
   * flat-solid-parabola inversion (`a_s = k a_v`) against explicit-scheme
   * overshoot. With no clamp, `p - 1 > 1/k` makes
   * `chi = p/a_s + (1-p)/a_v` NEGATIVE (a_v ~ 2.7e10 in the SI set, so
   * `T chi ~ -1e-13`), and `psi = psi_eq + (rho - rho_eq)/(T chi)` returns
   * the spurious `+60` potential (`psi` units) of a solid concentration read
   * through the gas susceptibility; the SolidGas source `M p' rho_s T
   * (psi - psi_eq)` then grows like the overshoot squared against the
   * restoring `-M W'`, which grows only linearly. Clamping pins `rho_eq`
   * and `chi` to the phase values there, so a solid cell's `psi - psi_eq`
   * stays at its physical value.
   *
   * \param phi The order parameter.
   * \return `std::clamp(interpolation(phi), 0.0, 1.0)`.
   */
  static double interpolation_clamped(double phi);
  /**
   * \brief p'(phi) = 30 phi^2 (1 - phi)^2.
   * \param phi The order parameter.
   * \return The derivative.
   */
  static double interpolation_prime(double phi);
  /**
   * \brief p''(phi) = 60 phi (1 - phi)(1 - 2 phi).
   * \param phi The order parameter.
   * \return The second derivative.
   */
  static double interpolation_double_prime(double phi);
  /**
   * \brief W(phi) = omega phi^2 (1 - phi)^2 with omega().
   * \param phi The order parameter.
   * \return The double-well density [J/m^3].
   */
  double double_well(double phi) const;
  /**
   * \brief W'(phi) = 2 omega phi (1 - phi)(1 - 2 phi).
   * \param phi The order parameter.
   * \return The derivative [J/m^3].
   */
  double double_well_prime(double phi) const;
  /**
   * \brief omega = 12 sigma/epsilon.
   * \return The barrier coefficient [J/m^3].
   */
  double omega() const;
  /**
   * \brief lambda = 3 sigma epsilon/2 (instead of the (kappa/2)|grad phi|^2
   *        term).
   * \return The gradient coefficient [J/m].
   */
  double lambda() const;

  /**
   * \brief Saturation vapor concentration rho_vap_eq(T) [mol/m^3].
   * \param T The temperature [K].
   * \return `p0/(R T) exp(-DeltaH/(R T))`.
   */
  double rho_vap_eq(double T) const;
  /**
   * \brief d rho_vap_eq/dT.
   * \param T The temperature [K].
   * \return `rho_vap_eq(T) (-1/T + DeltaH/(R T^2))`.
   */
  double drho_vap_eq_dT(double T) const;
  /**
   * \brief Vapor susceptibility a_v = R T/rho_vap_eq(T) [J m^3/mol^2].
   * \param T The temperature [K].
   * \return `R T / rho_vap_eq(T)`.
   */
  double a_vap(double T) const;
  /**
   * \brief Solid susceptibility a_s = k a_v [J m^3/mol^2].
   * \param T The temperature [K].
   * \return `curvature_ratio * a_vap(T)`.
   */
  double a_sol(double T) const;
  /**
   * \brief Equilibrium potential psi_eq(T) = mu_eq/T [J/(mol K)].
   *
   * `R (ln(N_A rho_vap_eq) + 1.5 ln(h^2/(2 pi m k_B T)))` with the molecular
   * mass `m = M_UO2/N_A` and `k_B = R/N_A`: SLOTH's `equilibrium_potential`
   * verbatim.
   *
   * \param T The temperature [K].
   * \return The equilibrium potential.
   */
  double psi_eq(double T) const;
  /**
   * \brief d psi_eq/dT.
   * \param T The temperature [K].
   * \return `DeltaH/T^2 - 2.5 R/T`.
   */
  double dpsi_eq_dT(double T) const;
  /**
   * \brief Susceptibility chi = p/a_s + (1-p)/a_v [mol^2/(J m^3)].
   *
   * `p` is the CONSTITUTIVE solid fraction, `interpolation_clamped(phi)`.
   * Note `d rho/d psi = T chi`; the pure-`chi` form is the coefficient
   * ThetaPsi uses, the `T chi` form is the concentration derivative.
   *
   * \param phi The order parameter.
   * \param T The temperature [K].
   * \return The susceptibility.
   */
  double susceptibility(double phi, double T) const;
  /**
   * \brief Equilibrium concentration rho_eq = p rho_s + (1-p) rho_vap_eq.
   *
   * `p` is `interpolation_clamped(phi)`, so outside phi in [0, 1] the value
   * pins to the phase's own concentration (see interpolation_clamped).
   *
   * \param phi The order parameter.
   * \param T The temperature [K].
   * \return The equilibrium molar concentration [mol/m^3].
   */
  double rho_eq(double phi, double T) const;
  /**
   * \brief The phi-derivative of the equilibrium concentration,
   *        `d rho_eq/d phi`.
   *
   * Mirrors `rho_eq` exactly: `p` is `interpolation_clamped(phi)`, so inside
   * `[0, 1]` the derivative is `p'(phi) (rhos_tilde - rho_vap_eq(T))` and
   * outside it is zero, because the clamp pins `p` to 0 or 1. At the
   * endpoints the polynomial derivative already vanishes (`p'(0) = p'(1) =
   * 0`), so the branch taken there is immaterial.
   *
   * \param phi The order parameter.
   * \param T The temperature [K].
   * \return The derivative [mol/m^3].
   */
  double rho_eq_phi(double phi, double T) const;
  /**
   * \brief The FULL constitutive derivative `d rho/d phi` at fixed `psi` and
   *        frozen `T`: `rho_eq_phi + T (psi - psi_eq) chi_phi`.
   *
   * This is the coefficient the transformed rho equation's source uses:
   * differentiating `rho = rho_eq + T chi (psi - psi_eq)` gives
   * `d_t rho = T chi d_t psi + rho_phi d_t phi`, and with the reference's
   * potential equation `T chi d_t psi + b d_t phi = div(M_psi grad psi)` the
   * source is `(rho_phi - b) d_t phi`. The `chi_phi` term is load-bearing
   * off equilibrium (`psi != psi_eq`); omitting it leaves the transformed
   * equation inconsistent with the model's own `dpsi_dphi` (which is
   * `-rho_phi/(T chi)`). The partials follow the CLAMPED law: outside
   * `phi` in `[0, 1]` the derivative is zero.
   *
   * \param phi The order parameter.
   * \param rho The molar concentration [mol/m^3].
   * \param T The temperature [K].
   * \return The derivative [mol/m^3].
   */
  double rho_phi(double phi, double rho, double T) const;
  /**
   * \brief The concentration as a function of the potential.
   *
   * `p (rho_s + T(psi - psi_eq)/a_s) + (1-p)(rho_vap_eq + T(psi - psi_eq)/a_v)`
   * with `p = interpolation_clamped(phi)`: SLOTH's ConcUpdate expression
   * verbatim, with the clamp its Susceptibility.hpp applies.
   *
   * \param phi The order parameter.
   * \param psi The potential mu/T [J/(mol K)].
   * \param T The temperature [K].
   * \return The molar concentration [mol/m^3].
   */
  double rho_of(double phi, double psi, double T) const;
  /**
   * \brief The potential as a function of the concentration: the exact
   *        algebraic inverse of rho_of.
   *
   * `psi_eq + (rho - rho_eq)/(T chi)`, with `rho_eq` and `chi` built from
   * the CLAMPED constitutional law: for phi outside [0, 1] both pin to the
   * phase values, so the inversion stays on the phase's own parabola
   * instead of reading a solid concentration through the gas
   * susceptibility.
   *
   * \param phi The order parameter.
   * \param rho The molar concentration [mol/m^3].
   * \param T The temperature [K].
   * \return The potential mu/T [J/(mol K)].
   */
  double psi_of(double phi, double rho, double T) const;
  /**
   * \brief d psi/d rho = 1/(T chi).
   * \param phi The order parameter.
   * \param T The temperature [K].
   * \return The derivative.
   */
  double dpsi_drho(double phi, double T) const;
  /**
   * \brief d psi/d phi at fixed rho and T, derived from rho_of by the implicit
   *        function theorem.
   *
   * `-rho_phi(phi, rho, T)/(T chi)`: differentiating
   * `rho = rho_eq + T chi (psi - psi_eq)` at fixed rho gives
   * `0 = rho_phi d phi + T chi d psi`. Single source of truth with `rho_phi`,
   * so the implicit differentiation and the transformed source cannot drift
   * apart. Outside phi in [0, 1] the clamped law is flat and the derivative
   * is zero.
   *
   * \param phi The order parameter.
   * \param rho The molar concentration [mol/m^3].
   * \param T The temperature [K].
   * \return The derivative.
   */
  double dpsi_dphi(double phi, double rho, double T) const;
  /**
   * \brief d psi/dT at fixed phi and rho, derived the same way.
   *
   * `d psi_eq/dT - (d rho_eq/dT + (psi - psi_eq) d(T chi)/dT)/(T chi)`,
   * using the clamped law's `p` (constant outside [0, 1], so only the
   * phase's own branch varies there).
   * The `d psi_eq/dT` term is NOT optional: it dwarfs the rest at the
   * non-dimensional parameter set, and the finite-difference gate is what
   * caught its absence.
   *
   * \param phi The order parameter.
   * \param rho The molar concentration [mol/m^3].
   * \param T The temperature [K].
   * \return The derivative.
   */
  double dpsi_dT(double phi, double rho, double T) const;
  /**
   * \brief Potential mobility M_psi = (1 - q(phi)) xi D_v rho_vap_eq(T)/R.
   *
   * `q` is clamped to [0, 1], matching SLOTH's `PotentialMobility.hpp`: the
   * unclamped `q(phi)` exceeds 1 for `phi > 1`, which would make `1 - q` and
   * hence the mobility negative there.
   *
   * \param phi The order parameter.
   * \param T The temperature [K].
   * \return The mobility [mol^2/(J m s)].
   */
  double potential_mobility(double phi, double T) const;
  /**
   * \brief The reference diffusivity of the concentration equation.
   * \return `reference_diffusivity_rho` if non-negative, else
   *         `0.5 xi D_v`.
   */
  double reference_diffusivity_rho() const;
  /**
   * \brief Phase-interpolated thermal conductivity (used from M-d).
   * \param phi The order parameter.
   * \return `p kappa_s + (1-p) kappa_g`.
   */
  double conductivity(double phi) const;
  /**
   * \brief Phase-interpolated volumetric heat capacity (used from M-d).
   * \param phi The order parameter.
   * \return `p cp_s + (1-p) cp_g`.
   */
  double heat_capacity(double phi) const;
  /**
   * \brief The parameters this model was built with.
   * \return A const reference to the parameters.
   */
  const PoreMigrationParams& params() const { return p_; }

 private:
  /**
   * \brief The order of the diffusion interpolation q(phi).
   * \param phi The order parameter.
   * \return `phi` (order 1), `phi^2(3-2phi)` (order 3) or
   *         `interpolation(phi)` (order 5).
   */
  double q_interpolation(double phi) const;
  /**
   * \brief d(1/a_v)/dT, used by dpsi_dT.
   * \param T The temperature [K].
   * \return `(rho_vap_eq/R)(DeltaH/(R T^3) - 2/T^2)`.
   */
  double d_inverse_avap_dT(double T) const;
  /**
   * \brief Refuse a field vector that does not match the model layout.
   * \param u The fields passed by the caller.
   * \param where The entry point's name, for the message.
   * \throws std::invalid_argument If `u.size() != n_fields()`.
   */
  void require_fields(const ConstFields& u, const char* where) const;
  /**
   * \brief The communicator the cell-loop refusals reduce over.
   * \return `mpi_comm_` when set, else `Runtime::mpi_comm()` at call time.
   */
  void* guard_comm() const;

  /// Model parameters.
  PoreMigrationParams p_;
  /// Communicator plumbed through set_mpi_comm; null means the runtime's.
  void* mpi_comm_{nullptr};
};

}  // namespace alouette
