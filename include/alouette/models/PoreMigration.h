// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PoreMigration.h
 * \brief Pore migration in UO2: the frozen-temperature model and the M-d
 *        conduction equation.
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

  /// Reference temperature of the SLOTH initial profile [K]. The frozen model
  /// carries whatever `T` the caller supplies; the evolving model requires a
  /// POSITIVE field, because the thermodynamics is evaluated on it.
  double temp_ref{2000.0};
  /// Amplitude gradient of the SLOTH initial profile [K/m] (the reference
  /// run's `T0(y)` builds its sine from it). It is an INITIAL-CONDITION
  /// parameter, distinct from `imposed_gradient`, which is the mean gradient
  /// the conduction actually holds.
  double grad_temp{1.0e5};
  /**
   * \brief The imposed MEAN temperature gradient along y [K/m] held by the
   *        `E` form of the thermal conduction.
   *
   * Requires `evolve_temperature` (the constructor refuses it on the frozen
   * model: a frozen profile holds no mean gradient). With `E != 0` the port
   * solves for the PERIODIC correction of the temperature,
   * `E = (0, -imposed_gradient, 0)` standing for the held mean gradient, and
   * field 1 is the PERIODIC temperature `T_periodic` (a positive reference
   * plus the periodic correction). The physical temperature is
   * `Theta = T_periodic - imposed_gradient (y - Ly/2)`, which the model forms
   * per cell from the caller-owned `PoreGeometryLayout` (see `set_geometry`);
   * every temperature-dependent thermodynamic quantity is evaluated on
   * `Theta` once the geometry is set. Zero means the free periodic problem
   * (no held gradient), the default of every driver and of the example.
   */
  double imposed_gradient{0.0};
  /// Solid thermal conductivity [W/(m K)].
  double kappa_s{2.25};
  /// Gas thermal conductivity [W/(m K)].
  double kappa_g{0.63};
  /// Solid volumetric heat capacity [J/(m^3 K)].
  double cp_s{3.87e6};
  /// Gas volumetric heat capacity [J/(m^3 K)]. The OPERATIVE SLOTH value is
  /// `TwoPhaseHeatCapacity()`'s default 1.42e2 (test1 builds the coefficient
  /// default-constructed), not TestParameters.hpp's 1.41e2, which never
  /// reaches a coefficient.
  double cp_g{1.42e2};
  /**
   * \brief Whether to evolve the temperature (the M-d conduction equation).
   *
   * False (the default) freezes `T` at its initial profile: the field layout,
   * the symbols and every density stay bit-identical to the M-a..M-c model.
   * True enables `c(phi) d_t T = div(k(phi)(grad T + E)) + S_lat`, whose
   * reference split, flux and latent source are described in the class
   * documentation.
   */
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
  /**
   * \brief Reference diffusivity `A_T` of the temperature equation.
   *
   * A NEGATIVE value means "use the midpoint
   * `0.5 (kappa_s xi/cp_s + kappa_g xi/cp_g)`" of the physical diffusivity
   * `a(phi) = k(phi)/c(phi)`'s two phase values (the same Zhu reference
   * split). Zero disables the implicit reference half (fully explicit).
   *
   * A POSITIVE value overrides. An override below `a_max/2` loses the
   * homogeneous stability guarantee: the mode amplification
   * `(1 - dt k^2 (a - A_T))/(1 + dt k^2 A_T)` is bounded by one for every
   * `dt` exactly when `A_T >= a_max/2`, and the midpoint always satisfies it
   * because it is at least half the maximum of the two endpoint values.
   */
  double reference_diffusivity_T{-1.0};
  /**
   * \brief Evolve psi directly instead of rho (2D, frozen periodic T only).
   *
   * False preserves the original phi/T/rho layout. True selects phi/T/psi,
   * reconstructs rho as a derived field, and uses a distinct checkpoint model
   * name. The reference_diffusivity_rho override then applies to psi.
   * Requires q_order=5 (the checked M/C midpoint range). Transient/affine
   * temperature and 3D kernels are refused in this mode.
   */
  bool evolve_potential{false};
};

/**
 * \brief The caller-owned geometry of a held-gradient (affine) run.
 *
 * The model has no coordinates of its own: `Model::explicit_rhs` sees only
 * the fields and their derivatives, and the solver borrows a `const Model&`.
 * A held mean gradient therefore cannot be reconstructed from the periodic
 * field alone, so the CALLER hands the model this small layout descriptor
 * (NOT a coordinate field, NOT a solver-plumbed setter):
 *
 * \verbatim
 *   y(cell j) = origin_y + (local_y0 + j) * dy,
 *   Theta     = T_periodic - imposed_gradient (y - ly/2).
 * \endverbatim
 *
 * `local_y0` is THIS rank's global-index origin along y (the solver's
 * `local_y0()`), so every rank evaluates the same physical coordinates and
 * the affine mode is decomposition-independent. The layout is 2D only: a 3D
 * affine run is refused at kernel evaluation, both on a LOCAL `nz > 1` and
 * on the GLOBAL dimensionality the caller's derivatives report (`dim != 2`),
 * because a single y origin cannot describe the two transverse axes a 3D box
 * would need. The GLOBAL check is load-bearing: a 3D grid split into
 * one-plane slabs has `nz == 1` on every rank.
 *
 * The layout is borrowed by value at `PoreMigration::set_geometry` and never
 * read afterwards: setting a second, DIFFERENT layout ON THE SAME MODEL is
 * refused. The setter cannot compare ranks with each other (it sees one
 * model's own state); a layout whose `ny` disagrees with the rank's own field
 * extent is caught, collectively, at kernel evaluation.
 */
struct PoreGeometryLayout {
  /// Global physical origin along y (2D only; the box origin, usually 0).
  double origin_y{0.0};
  /// Grid spacing along y [m or non-dimensional].
  double dy{1.0};
  /// Global period length along y.
  double ly{1.0};
  /// This rank's global-index origin along y (the solver's `local_y0()`).
  int local_y0{0};
  /// This rank's local extent along y.
  int ny{0};
};

/**
 * \brief Pore migration in UO2: `phi` (Allen-Cahn), `T` (conduction when
 *        `evolve_temperature`, frozen otherwise), `rho` (conserved molar
 *        concentration).
 *
 * The model is SLOTH/PoroMigration's thermal-coupling formulation re-expressed
 * in the framework's conserved variable. SLOTH evolves the potential
 * `psi = mu/T`; the framework evolves conserved quantities, so field 2 is the
 * molar concentration `rho` and `psi` is recovered pointwise, exactly as
 * SLOTH's ConcUpdate does. With `evolve_potential=true`, field 2 is instead
 * psi, rho is derived, and the 2D frozen-temperature equation is used
 * directly. See docs/PORE_ONSET_2026-11-12.md for its split and validation.
 *
 * With `p(phi) = phi^3 (6 phi^2 - 15 phi + 10)`, `W(phi) = omega phi^2
 * (1-phi)^2`, `omega = 12 sigma/epsilon` and `lambda = 3 sigma epsilon/2` (the
 * pair that makes the planar interface energy exactly `sigma`):
 *
 * \verbatim
 *   d_t phi = M lambda lap phi - M W'(phi) + M p'(phi) rho_s T (psi - psi_eq)
 *   c(phi) d_t T = div( k(phi) (grad T + E) ) + S_lat   (evolve_temperature)
 *   d_t T   = 0                                         (frozen, the default)
 *   d_t rho = div( M_psi grad psi ) + (rho_phi - b) d_t phi
 *             + (rho_T - theta_ref) d_t T              (evolve_temperature)
 *   c(phi)  = p cp_s + (1-p) cp_g
 *   k(phi)  = (p kappa_s + (1-p) kappa_g) xi
 *   E       = (0, -imposed_gradient, 0)
 *   S_lat   = evap_enthalpy xi rho_s_tilde p'(phi) d_t phi
 *   b       = p'(phi) xi rho_s_tilde,
 *   rho_phi = d rho/d phi at FIXED psi = rho_eq_phi + C_phi (psi - psi_eq)
 *   psi     = psi_eq(T) + (rho - rho_eq(phi,T)) / (T chi(phi,T))
 *   M_psi   = (1 - clamp(q(phi), 0, 1)) xi D_v rho_vap_eq(T) / R
 * \endverbatim
 *
 * `p` is the CLAMPED constitutional fraction in `c`, `k` and `E`'s companion
 * partials (`p'_clamped` in `grad c` and `grad k`), and the UNCLAMPED
 * polynomial in the latent source's `p'`, following the model's three-scope
 * clamp rule (D-1): the law and the property interpolations clamp, the
 * dynamics do not.
 *
 * THE POTENTIAL-PRIMARY PATH (`evolve_potential`, 2D frozen `T` only). The
 * reference equation is used directly instead of being transformed to `rho`:
 *
 * \verbatim
 *   C d_t psi + b d_t phi = div( M_psi grad psi ),   C = T chi(phi, T),
 * \endverbatim
 *
 * divided by `C` and split the same way as every other variable-coefficient
 * term here: the implicit half is the reference symbol on `psi` ITSELF
 * (`L_2 = -D_ref k^2`, `D_ref` the same midpoint of `[0, xi D_v]`, which the
 * added and subtracted halves cancel term by term), the flux is
 * `(M_psi / C) grad psi`, and the density carries the pointwise remainder
 *
 * \verbatim
 *   N_2 = -D_ref lap psi + M_psi (grad C . grad psi) / C^2 - (b/C) d_t phi,
 *   grad C = C_phi grad phi + C_T grad T,
 *   C_phi = p'_clamped (rho_vap_eq / R) (1 / curvature_ratio - 1),
 *   C_T   = C (d rho_vap_eq / dT) / rho_vap_eq,
 * \endverbatim
 *
 * which is the identity `div(F)/C = div(F/C) + (F.grad C)/C^2` with
 * `F = M_psi grad psi` — the same identity `N_1` above uses. It is exact
 * because `C = (rho_vap_eq / R) [1 - p (1 - 1/curvature_ratio)]`. `d_t phi` is
 * the SAME lagged continuum rate as in the density path, so the two
 * formulations differ in which equation they solve, not in the kinetics they
 * feed. `rho` is recovered by `rho_of` and answered by
 * `derived_field("rho")`. The formulation and its checks are documented in
 * `docs/PORE_ONSET_2026-11-12.md`; the long-window temporal refinement and the
 * physical cross-validation remain OPEN there, so no migration rate is
 * established by choosing this mode.
 *
 * THE TEMPERATURE EQUATION AND ITS SPLIT (M-d). The framework offers one
 * diagonal implicit symbol per field, so the variable-coefficient diffusion
 * `div(k(phi)(grad T + E))` is carried exactly as `ThermalPhaseField` carries
 * `div(alpha(phi) grad T)`: the implicit half is the constant reference symbol
 * `L_1 = -A_T k^2` (i.e. `+A_T lap T`), the explicit half is the pointwise
 * remainder, and the transport itself is a FLUX DIVERGENCE of
 *
 * \verbatim
 *   J_T,c = a(phi) (d_c T + E_c),   a(phi) = k(phi)/c(phi),
 * \endverbatim
 *
 * added by the integrator AFTER the `P_1 = 1` multiply. The density carries
 * what the flux does not:
 *
 * \verbatim
 *   N_1 = -A_T lap T + (F.grad c)/c(phi)^2 + S_lat/c(phi),
 *   F_c = k(phi) (d_c T + E_c),   grad c = p'_clamped (cp_s - cp_g) grad phi,
 * \endverbatim
 *
 * which is the identity `div(F)/c = div(F/c) + (F.grad c)/c^2` applied to
 * `c(phi) d_t T = div(F) + S_lat`: the flux hook owns `div(F/c)`, the density
 * owns the rest. The `-A_T lap T` and the implicit `+A_T lap T` cancel term by
 * term below the dealiasing cut, leaving the reference split that stabilises
 * the homogeneous part. The k = 0 coefficient of the flux divergence is
 * exactly zero, so the flux term alone cannot change `mean(T)`. The OTHER two
 * density terms' k = 0 coefficients need not vanish: the capacity-gradient
 * correction `(F.grad c)/c^2` (a real-space product, not a divergence) and the
 * latent source can both change `mean(T)`, the first with no latent heat at
 * all. Two SEPARATE statements follow, and they must not be blurred: in the
 * CONTINUUM, at frozen `phi`, the conserved quantity is the weighted heat
 * `mean(c(phi) T)` EXACTLY (`d_t mean(c T) = mean(div F) + mean(S_lat)`, and
 * the divergence's mean is zero for a constant `E`); in the DISCRETE SCHEME
 * that conservation is not exact -- the reference split and the 2/3 projection
 * leave a residue that `pore_migration.thermal_bookkeeping` MEASURES (and
 * bounds) rather than asserts.
 *
 * FIELD-1 SEMANTICS WHEN A GRADIENT IS HELD. With `imposed_gradient != 0`,
 * field 1 is the PERIODIC temperature `T_periodic`: a positive reference
 * temperature plus the periodic correction, never a zero-centred fluctuation.
 * The physical temperature is
 * `Theta = T_periodic - imposed_gradient (y - Ly/2)`, and the model forms it
 * per cell from the caller-owned `PoreGeometryLayout` (2D, y-directed only),
 * so EVERY temperature-dependent thermodynamic quantity -- `psi_of`,
 * `psi_eq`, `rho_vap_eq`/`a_v`/`a_s`/`chi`, `rho_eq`/`rho_phi`, the transport
 * mobility, the SolidGas `rho_s T` factor, `rho_T` and `theta_ref` -- is
 * evaluated at `Theta`, and the concentration flux's chain rule gains the
 * affine term `psi_T E_y`. Both fields must be positive in that mode and the
 * kernels refuse a cell otherwise. The geometry is REQUIRED: a live `E != 0`
 * model without `set_geometry` refuses its first kernel evaluation
 * (coordinated across ranks), because evaluating the thermodynamics on
 * `T_periodic` would be a plausible-looking wrong answer. A layout whose `ny`
 * disagrees with the rank's own field extent refuses there too, collectively,
 * for the same reason.
 *
 * The thermal equation itself is unchanged by the affine mode: its
 * coefficients `k(phi)` and `c(phi)` do not depend on `T`, and its flux
 * `J_T = a(phi)(grad T_periodic + E)` and density correction already carry
 * `E` (M-d). Since the affine offset is time-independent, `d_t Theta` is
 * `d_t T_periodic`, so the concentration source's thermal rate is unchanged.
 * In held-gradient mode `rho` and its derived thermodynamic arrays are
 * PASSIVE auxiliary quantities: the thermal source can move `rho` even with
 * `mobility = 0`, and that is deliberate, but `rho` does not feed back into
 * the conduction.
 *
 * THE `rho` EQUATION'S THERMAL SOURCE. `rho_T = d rho/dT` at fixed
 * `(phi, psi)` multiplies `d_t T` in the transformed concentration equation,
 * exactly as `rho_phi` multiplies `d_t phi`; `theta_ref` is the reference's
 * own APPROXIMATE `Theta` coefficient (transcribed verbatim from SLOTH's
 * `ThetaPsi.hpp`, mu-independent branch), so the pair does not cancel and the
 * source is faithful rather than exact. The `d_t T` used is the FULL
 * continuum rate assembled pointwise from the derivative view (see
 * `rate_T_full` in the implementation): an independent assembly of what the
 * framework computes spectrally, so the two differ by a spatial
 * discretisation error ON TOP of the structural temporal lag the `Model`
 * interface forces on every `d_t` it cannot see (`rho_phi`'s D-2 class).
 * With `evolve_temperature` off, both `rho_T` and `theta_ref` are zero in the
 * density (the branch is not even evaluated), so the equation reduces
 * bit-identically to the frozen model.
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
 * `rho = rho_eq + C (psi - psi_eq)` at frozen `T` gives
 * `d_t rho = C d_t psi + rho_phi d_t phi` with the FULL chain-rule
 * derivative `rho_phi = d rho/d phi|_psi = rho_eq_phi + C_phi (psi - psi_eq)`
 * (the `C_phi (psi - psi_eq)` term is not optional: `C = T chi` depends on
 * `phi`), so substituting the potential equation yields the source
 * `(rho_phi - b) d_t phi` written above. With the temperature evolving, the
 * same differentiation keeps `d_t T` and adds `rho_T d_t T`; the reference's
 * `theta_ref` potential coefficient is what makes the port's source
 * `(rho_T - theta_ref) d_t T`.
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
   *         `imposed_gradient` is non-zero with `evolve_temperature` off (the
   *         temperature is frozen, so no mean gradient is held). A non-zero
   *         `imposed_gradient` no longer constrains the mobility or the vapor
   *         diffusivity: with the geometry hook (`set_geometry`) the
   *         thermodynamics is evaluated at the physical `Theta`, so the
   *         coupled held-gradient mode is legal. Its geometry requirement is
   *         enforced at kernel evaluation, where a missing layout is refused
   *         collectively (this constructor cannot know when the caller will
   *         set it).
   */
  explicit PoreMigration(PoreMigrationParams params = {});

  /**
   * \brief Hand the caller's geometry to a held-gradient run.
   *
   * Required before the first Host kernel evaluation (before solver
   * construction for CUDA, where the companion captures it) whenever
   * `evolve_temperature` and `imposed_gradient != 0` (the affine mode): the
   * model forms `Theta = T_periodic - imposed_gradient (y - Ly/2)` from it.
   * The layout is copied by value; the caller's object is not borrowed.
   * Setting the SAME layout again is idempotent (a solver loop may re-set
   * it); a second, DIFFERENT layout ON THIS MODEL is refused.
   *
   * The refusals below are LOCAL (this is not a collective call and the setter
   * performs no reduction): the geometry is caller-owned, so a rank whose
   * argument is invalid must be coordinated by the CALLER, or one rank will
   * unwind while its peers enter the next collective. The model does NOT
   * compare its layout with any other rank's. A mismatch between `ny` and
   * the local field extent is refused collectively during kernel evaluation.
   * Supplying `local_y0` and `ny` for the selected FFT partition is the
   * caller's contract; the kernels cannot infer a global row from a local field.
   *
   * \param layout The caller-owned layout descriptor.
   * \throws std::invalid_argument If `ly`, `dy` or `ny` is not positive, if
   *         `origin_y` is not finite, if `local_y0` is negative, or if a
   *         different layout was already set on this model.
   */
  void set_geometry(const PoreGeometryLayout& layout);
  /**
   * \brief Whether a geometry layout has been set.
   * \return True after the first `set_geometry` call.
   */
  bool has_geometry() const;
  /**
   * \brief The caller-owned geometry layout, for companions that must read it.
   * \return The layout set by `set_geometry`; default-constructed when unset.
   */
  const PoreGeometryLayout& geometry() const { return geometry_; }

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
   * \brief The forms of the frozen initial temperature profile `T0(y)`.
   *
   * Both are exactly periodic and seam-smooth; they differ in the LOADING
   * they impose across the pore. `Sine` is the M-c default (one spectral
   * mode, its pole-to-pole contrast over the pore is
   * `grad_temp Ly/pi sin(2 pi R/Ly)`), `Ramp` is the linear-ramp alternative
   * (slope exactly `-grad_temp` across the pore, pole-to-pole contrast
   * exactly `2 R grad_temp`), built by `initial_temperature`.
   */
  enum class TemperatureProfile {
    /// `T_ref - (dT/2) sin(2 pi (y - Ly/2)/Ly)` with `dT = grad_temp Ly/pi`:
    /// the single sine the M-c drivers build, C-infinity and one spectral
    /// mode, its CENTRE slope exactly `-grad_temp`.
    Sine,
    /// The periodic ramp: slope `-grad_temp` across the pore
    /// (`|y - Ly/2| <= R`), turned around by a quintic smoothstep blend in
    /// the outer solid collar so that `T0(0) = T0(Ly) = T_ref` and
    /// `T0'(0) = T0'(Ly) = 0`.
    Ramp
  };

  /**
   * \brief The frozen initial temperature `T0(y)` of the two profile forms.
   *
   * `Sine` reproduces the M-c drivers' profile EXACTLY,
   *
   * \verbatim
   *   T0(y) = T_ref - (dT/2) sin(2 pi (y - Ly/2)/Ly),  dT = grad_temp Ly/pi,
   * \endverbatim
   *
   * so its centre slope is `-grad_temp` and its maximum `|dT0/dy|` is exactly
   * `grad_temp` (one Fourier mode: the spectral derivative carries no seam
   * artifact, and no value exceeds the centre value).
   *
   * `Ramp` is the alternative loading the design note's section 5 blend
   * describes: linear with slope `-grad_temp` across the pore
   * (`|y - Ly/2| <= R`), then blended toward `T_ref` over the outer solid
   * collar by the quintic smoothstep `W(s) = 6 s^5 - 15 s^4 + 10 s^3`:
   *
   * \verbatim
   *   T0(y) = T_ref - grad_temp (y - Ly/2) (1 - W(s)),
   *   s = (|y - Ly/2| - R)/(Ly/2 - R)  in [0, 1],
   * \endverbatim
   *
   * with `W = 0` (the pure ramp) inside the pore and `W = 1` at the seam.
   * The construction has four exact properties:
   *
   * - pole-to-pole across the pore faces `y = Ly/2 +- R`:
   *   `T0(Ly/2 - R) - T0(Ly/2 + R) = 2 R grad_temp` exactly (the linear
   *   segment's contrast), which is the LOADING the sine under-delivers;
   * - `T0(0) = T0(Ly) = T_ref` exactly, and the seam slope `dT0/dy` is zero
   *   there: the seam is a STATIONARY CROSSING of `T_ref` (the profile passes
   *   through it with zero slope, from above on the hot side to below on the
   *   cold side), not an extremum; the smoothstep joins the seam C^2, so the
   *   profile is C^2 across the periodic identification;
   * - the mean over the period is exactly `T_ref`: the blend is
   *   mirror-symmetric about the seam, `T0(Ly - y) + T0(y) = 2 T_ref`;
   * - the turnaround overshoots the imposed slope: returning the ramp's whole
   *   drop over the collar width is an average return slope
   *   `grad_temp R/(Ly/2 - R)` (`0.467 grad_temp` at the
   *   `pore_migration.loading` gate's `R = 1`, `Ly = 2 pi`, where the width
   *   alone forbids no profile below `grad_temp`; at the drivers' default
   *   `R = Ly/4` the average IS `grad_temp`, and the smoothstep's smooth
   *   endpoint transitions do force the overshoot), so `max |dT0/dy|` is O(1)
   *   times `grad_temp`, recorded, never O(N): `1.528 grad_temp` at the
   *   gate's `R = 1` box and `2.46 grad_temp` at `R = Ly/4`. The smoothstep's
   *   continuity is what the gate's spectral-derivative pin measures.
   *
   * The outer collar must be positive (`radius < ly/2`); the drivers'
   * collar rule (`2 R <= min(Lx, Ly)/2`) is stronger and keeps it at least
   * `radius` wide.
   *
   * \param y The coordinate along the gradient [m or non-dimensional].
   * \param ly The period length along `y`.
   * \param radius The pore radius `R` (the linear segment's half-width).
   * \param params The model parameters (`temp_ref`, `grad_temp`).
   * \param profile The profile form.
   * \return `T0(y)`.
   * \throws std::invalid_argument If `ly` is not positive and finite, if `y`
   *         is not finite, or, for `Ramp`, if `radius` is not positive and
   *         finite or `radius >= ly/2` (an empty outer collar leaves the
   *         blend undefined).
   */
  static double initial_temperature(double y, double ly, double radius,
                                    const PoreMigrationParams& params,
                                    TemperatureProfile profile);

  /**
   * \brief Number of non-conserved fields.
   * \return 2 for phi/T/rho; 3 for phi/T/psi in potential-primary mode.
   */
  int n_nonconserved() const override;
  /**
   * \brief Number of conserved fields.
   * \return 1 for rho-primary mode; 0 for potential-primary mode.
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
   * \return True for the concentration (field 2) always, and for the
   *         temperature (field 1) when `evolve_temperature` is on; the order
   *         parameter carries local terms only, and a frozen temperature
   *         carries nothing at all.
   */
  bool has_flux(int field) const override;
  /**
   * \brief The flux densities `J_{a,c}`, per field and axis.
   *
   * Field 2, the concentration: `J_{2,c} = M_psi d psi/d x_c`. The chain rule
   * is exact for the band-limited state:
   * `grad psi = dpsi_drho grad rho + dpsi_dphi grad phi + dpsi_dT grad Theta`,
   * with `grad Theta = grad T_periodic + E` in the affine mode (`E = (0,
   * -imposed_gradient, 0)`; `grad T` in the free mode). All three terms are
   * load-bearing; the kernel-vs-callable gate drops each in turn and requires
   * the flux to move by at least one percent.
   *
   * Field 1, the temperature (only when `evolve_temperature` is on):
   * `J_{1,c} = a(phi) (d_c T + E_c)` with `a(phi) = k(phi)/c(phi)` and
   * `E = (0, -imposed_gradient, 0)`. The divergence of this flux is the
   * `div(F/c)` half of the conduction; the `(F.grad c)/c^2` half and the
   * latent source stay in the density (`F_c = k(phi)(d_c T + E_c)`).
   *
   * Only the slabs the model owns are written (`a * dim + c`); the other
   * slabs are left untouched (the solver zeroes them at construction and
   * never reads them).
   *
   * \param u The current real fields, in the fixed field layout.
   * \param d The gradients and Laplacians of `u` (the flux reads only the
   *          first derivatives).
   * \param J Output: flux densities in the `a * dim + c` layout.
   * \throws std::runtime_error If a cell holds a non-finite value, a
   *         non-positive temperature (`T_periodic` and `Theta` in the affine
   *         mode), or -- in the affine mode -- on a missing geometry, a local
   *         `nz > 1`, a GLOBAL dimension other than 2, or a layout whose `ny`
   *         disagrees with this rank's field; all of the affine refusals are
   *         reduced across ranks, so every rank throws the same message.
   */
  void flux_density(const ConstFields& u, const FieldDerivatives& d,
                    Fields& J) const override;

  /**
   * \brief A derived array evaluated on the run's own temperature.
   *
   * Answers `rho`, `psi`, `mu`, `T`, `rho_eq`, `chi` and `M_psi`; `Theta` only in
   * the affine mode. Every temperature-dependent array is evaluated at
   * `Theta` (the affine mode) or at field 1 (the free mode), i.e. at the SAME
   * temperature the kernels use: a frame of plausible-looking arrays at the
   * wrong temperature is exactly what this hook exists to prevent.
   *
   * In potential-primary mode the call is COLLECTIVE and validates finite
   * state, positive T and finite derived results. In the AFFINE mode the
   * call is COLLECTIVE: the affine preconditions are
   * validated through the model's collective guard (a missing geometry, a
   * local `nz > 1`, a layout `ny` that disagrees with the field), and a
   * non-positive `T_periodic`/`Theta` in any cell refuses the call on every
   * rank. The global dimension is not visible at this hook (there is no
   * `FieldDerivatives`); the kernels carry that rule. In the FREE mode the
   * call is rank-local and unchanged.
   *
   * \param name The derived quantity's name.
   * \param u The current fields, in the fixed field layout.
   * \param out Output: the array to fill (its extents are this rank's slab).
   * \return True when the name is one this model answers to; false otherwise
   *         (the caller then leaves the array alone).
   * \throws std::runtime_error If `u` does not match the layout, or the
   *         affine refusals above fire (uniform across ranks in that mode).
   */
  bool derived_field(const std::string& name, const ConstFields& u,
                     Field<double>& out) const override;
  std::string name() const override;
  /** \brief Versioned rho formulation, resolved coefficients and global affine map.
   * \return Canonical physics identity JSON, excluding initial-profile parameters
   *         and rank-local geometry offsets/extents.
   * \throws std::logic_error If affine geometry has not been supplied.
   */
  std::string physics_definition() const override;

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
   * \brief The reference diffusivity of the temperature equation.
   * \return `reference_diffusivity_T` if non-negative, else the midpoint
   *         `0.5 (kappa_s xi/cp_s + kappa_g xi/cp_g)` of the physical
   *         diffusivity `a(phi) = k(phi)/c(phi)`'s two endpoint values.
   */
  double reference_diffusivity_T() const;
  /**
   * \brief Phase-interpolated thermal conductivity `k(phi)`, WITH the
   *        diffusivity scale.
   *
   * `p` is the CONSTITUTIVE solid fraction `interpolation_clamped` (the
   * property interpolation follows the clamp scope of D-1, like
   * `TwoPhaseConductivity.hpp`), and the `xi` factor is the same scaling the
   * vapor diffusivity carries (`D_v = xi 1e-3 m^2/s` in the reference).
   *
   * \param phi The order parameter.
   * \return `(p kappa_s + (1-p) kappa_g) xi` [W/(m K)].
   */
  double conductivity(double phi) const;
  /**
   * \brief Phase-interpolated volumetric heat capacity `c(phi)`.
   *
   * `p` is the CONSTITUTIVE solid fraction `interpolation_clamped` (the
   * property interpolation follows the clamp scope of D-1, like
   * `TwoPhaseHeatCapacity.hpp`).
   *
   * \param phi The order parameter.
   * \return `p cp_s + (1-p) cp_g` [J/(m^3 K)].
   */
  double heat_capacity(double phi) const;
  /**
   * \brief The reference's APPROXIMATE `Theta` coefficient for the
   *        concentration equation's `d_t T` source.
   *
   * Transcribed VERBATIM from SLOTH's `ThetaPsi.hpp` (the mu-independent
   * branch, with the prefactor the reference run uses):
   *
   * \verbatim
   *   theta_ref = (1-p) rho_vap_eq(T)/T * (1.5 - psi/R) + psi chi(phi,T)
   * \endverbatim
   *
   * with `p` the CLAMPED constitutional fraction and `chi` the clamped
   * susceptibility. This is an APPROXIMATION of `d rho/dT` at fixed
   * `(phi, psi)` (the reference's own: its solid branch sets
   * `d rho_s/dT = 0`, which the port transcribes rather than corrects), NOT
   * the exact derivative -- that one is `rho_T`, and the difference is the
   * reason the two do not cancel in the source. The algebraically equivalent
   * cancellation-avoiding form `1.5 (1-p) rho_vap_eq/T + psi p/a_s` may be
   * used internally; the result is the same number.
   *
   * \param phi The order parameter.
   * \param psi The potential mu/T [J/(mol K)].
   * \param T The temperature [K].
   * \return The coefficient [mol/(m^3 K)].
   */
  double theta_ref(double phi, double psi, double T) const;
  /**
   * \brief `d theta_ref/d psi` at fixed `(phi, T)` [mol/(m^3 K)].
   *
   * The reference declares `StaggeredThetaPsi` as `Scheme::Implicit` with
   * `variables: psi`, so its `TemperatureTimePotential` term is evaluated at
   * the TRIAL potential and contributes a diagonal Jacobian entry. From the
   * transcribed expression,
   *
   * \verbatim
   *   theta_ref = (1-p) rho_vap_eq/T (1.5 - psi/R) + psi chi(phi,T)
   *   d theta_ref/d psi = chi - (1-p) rho_vap_eq/(R T) = p/a_s(phi,T)
   * \endverbatim
   *
   * with `p` the CLAMPED constitutional fraction and `a_s = k a_v`. The
   * second derivative is zero, so `theta_ref` is AFFINE in `psi` and the
   * trial-potential term keeps the potential subproblem LINEAR.
   *
   * \param phi The order parameter.
   * \param T The temperature [K].
   * \return The derivative [mol/(m^3 K)].
   */
  double dtheta_dpsi(double phi, double T) const;
  /**
   * \brief `d rho/dT` at fixed `(phi, psi)`: the exact thermal derivative of
   *        the constitutive law.
   *
   * By the implicit function theorem on this model's OWN `psi_of`
   * (the fix-10 discipline: one source of truth),
   *
   * \verbatim
   *   rho_T = -T chi(phi,T) dpsi_dT(phi, rho, T),
   * \endverbatim
   *
   * and `dpsi_dT` already carries the `rho_eq_T` and `C_T (psi - psi_eq)`
   * shares. Differentiating `psi = psi_eq(T) + (rho - rho_eq)/(T chi)` at
   * fixed `rho` is exactly the same statement, so the two cannot drift apart.
   *
   * \param phi The order parameter.
   * \param rho The molar concentration [mol/m^3].
   * \param T The temperature [K].
   * \return The derivative [mol/(m^3 K)].
   */
  double rho_T(double phi, double rho, double T) const;
  /**
   * \brief The parameters this model was built with.
   * \return A const reference to the parameters.
   */
  const PoreMigrationParams& params() const { return p_; }

 private:
  /**
   * \brief Assemble the potential-primary density, retaining the reference split.
   * \param u Fields phi, frozen T, psi.
   * \param d Their gradients and Laplacians.
   * \param N Output densities.
   */
  void potential_rhs(const ConstFields& u, const FieldDerivatives& d,
                     const Fields& N) const;
  /**
   * \brief Assemble the scaled potential flux (M/C) grad psi.
   * \param u Fields phi, frozen T, psi.
   * \param d Their gradients and Laplacians.
   * \param J Output flux slabs in the standard field/axis layout.
   */
  void potential_flux(const ConstFields& u, const FieldDerivatives& d,
                      Fields& J) const;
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
  /**
   * \brief Whether the affine held-gradient mode is active.
   * \return `evolve_temperature && imposed_gradient != 0`.
   */
  bool affine_mode() const;
  /**
   * \brief The physical temperature of a cell in the affine mode.
   *
   * `Theta = T_periodic - imposed_gradient (y - ly/2)` with
   * `y = origin_y + (local_y0 + j) dy`. The caller must have set the
   * geometry (the kernels refuse first); this helper does not re-check.
   *
   * \param T_periodic The cell's field-1 value.
   * \param local_j The cell's LOCAL y index (the global index is
   *        `geometry_.local_y0 + local_j`).
   * \return The physical temperature `Theta`.
   */
  double affine_temperature(double T_periodic, int local_j) const;
  /**
   * \brief Validate the affine mode's kernel preconditions, COLLECTIVELY.
   *
   * A no-op on a free (`E = 0` / frozen) model. In the affine mode it checks,
   * and reduces through `core::collective_failure` (house rule 9) so every
   * rank throws the same message before the next collective:
   *  - the GLOBAL dimensionality (`dim != 2`): a 3D grid split into
   *    one-plane slabs has `nz == 1` on every rank, so the LOCAL extent
   *    alone cannot see it (`StabilizedSemiImplicit` keeps the global
   *    dimension in `FieldDerivatives::dim`);
   *  - a local `nz > 1` (the same rule seen from the slab);
   *  - a missing `set_geometry`;
   *  - a caller layout whose `ny` disagrees with this rank's local y extent
   *    (the geometry is caller-owned and borrowed by value, so the model
   *    cannot know a peer's layout: the mismatch is detected HERE, and only
   *    against this rank's own field).
   *
   * `derived_field` has no `FieldDerivatives`, so it passes `dim = 2` (the
   * global dimension is not visible at that hook); the kernels, which do
   * receive the derivatives, carry the full check.
   *
   * COLLECTIVE: every rank must call it.
   *
   * \param ny This rank's LOCAL y extent.
   * \param nz This rank's LOCAL z extent.
   * \param dim The global dimensionality the caller sees (3 for a 3D grid).
   * \param what The entry point's name, for the message.
   * \throws std::runtime_error When any rank's validation failed: the first
   *         failing rank's message, identical on every rank.
   */
  void require_affine_kernel(int ny, int nz, int dim, const char* what) const;

  /// Model parameters.
  PoreMigrationParams p_;
  /// Communicator plumbed through set_mpi_comm; null means the runtime's.
  void* mpi_comm_{nullptr};
  /// Whether `geometry_` has been set by the caller.
  bool geometry_set_{false};
  /// The caller-owned layout of the affine mode (valid when set).
  PoreGeometryLayout geometry_{};
};

}  // namespace alouette
