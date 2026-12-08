// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PoreMigrationParams.h
 * \brief Parameter, geometry-layout and temperature-profile definitions for
 *        the pore-migration model.
 * \author Tommaso Barani
 */
#pragma once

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
 * \brief The forms of the frozen initial temperature profile `T0(y)`.
 *
 * Both are exactly periodic and seam-smooth; they differ in the LOADING
 * they impose across the pore. `Sine` is the M-c default (one spectral
 * mode, its pole-to-pole contrast over the pore is
 * `grad_temp Ly/pi sin(2 pi R/Ly)`), `Ramp` is the linear-ramp alternative
 * (slope exactly `-grad_temp` across the pore, pole-to-pole contrast
 * exactly `2 R grad_temp`), built by `PoreMigration::initial_temperature`.
 */
enum class PoreTemperatureProfile {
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

}  // namespace alouette
