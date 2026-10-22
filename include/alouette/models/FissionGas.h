// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file FissionGas.h
 * \brief The fission-gas model: gas bubbles, vacancies and grains.
 * \author Tommaso Barani
 *
 * Solves, on a periodic domain, the model of Aagesen, Schwen, Tonks and
 * Zhang, Comput. Mater. Sci. 161 (2019) 35--45, "Phase-field modeling of
 * fission gas bubble growth on grain boundaries and triple junctions in
 * UO2 nuclear fuel", in the equation form summarized by Kim et al.,
 * Materials Theory 6:7 (2022):
 *
 *   d_t eta_i = L kappa lap eta_i - L [ dB/deta_i + h_eta_i (omega_b - omega_m) ]
 *   d_t c_s   = div( Va D_s chi_s grad mu_s ) + Va s_s0 (1 - h)
 *
 * with the order parameters `eta` (the bubble at index 0, then the grains),
 * the gas and vacancy site fractions `c_g` and `c_v`, the switching weight
 * `h = eta_b^2 / Q`, the barrier `B`, and the phase grand potentials
 * `omega_p`. The design is docs/DESIGN_FISSION_GAS_PDE.md; the contract is
 * docs/DESIGN_AAGESEN_UO2.md.
 *
 * ---------------------------------------------------------------------------
 * THE THERMODYNAMICS ARE GENERATED, THE MODEL IS HAND-WRITTEN
 * ---------------------------------------------------------------------------
 * The species thermodynamics (stage 1), the switching weight, the barrier
 * and the pointwise force (stage 2) come from SymPy-generated kernels, and
 * this class only assembles them into the framework's operator. That is the
 * house's split: adding a free energy is adding a JSON, adding a KIND of
 * PDE is a class behind the interface.
 *
 * The generated kernels take POINTERS and a count, and write their
 * derivatives into the caller's buffers. The reason is the innermost loop:
 * the model evaluates the kernel once per cell, and a std::vector member
 * would be a heap allocation per cell.
 *
 * ---------------------------------------------------------------------------
 * THE TRANSPORT IS A FLUX DIVERGENCE, NOT A POINTWISE DENSITY
 * ---------------------------------------------------------------------------
 * The inventory fields' transport is variable-coefficient, because `chi_s`
 * and `mu_h,s` depend on the switching weight:
 *
 *   div( Va D_s chi_s grad mu_s ) = Va D_s chi_s lap mu_s + grad(...) . grad mu_s
 *
 * and the right-hand side is a product of two derivatives, which no diagonal
 * spectral symbol can express. The transport is therefore declared as a
 * FLUX DIVERGENCE (`Model::has_flux` / `Model::flux_density`), whose k = 0
 * symbol vanishes identically, so the inventory cannot change its total on
 * any grid, whatever the aliasing in the flux samples. This is the same
 * conversion the thermal model got in audit finding F02.
 *
 * The reference split puts the constant part of the diffusivity in the
 * IMPLICIT symbol and the rest in the flux:
 *
 *   implicit:  -D_ref_s k^2
 *   flux:      J_s = Va D_s chi_s grad mu_s - D_ref_s grad c_s
 *
 * At the PDE level the two `-D_ref_s lap c_s` pieces cancel term by term, so
 * the continuum equation does not depend on `D_ref_s` at all. Discretely it
 * does, and it must: the split decides which part of the diffusion is
 * integrated implicitly. `D_ref_s` is a numerical choice, not a physical
 * parameter, exactly as in M3b.
 *
 * ---------------------------------------------------------------------------
 * THE PRODUCTION IS STATE-DEPENDENT, SO IT IS NOT A `source`
 * ---------------------------------------------------------------------------
 * The 2019 produces gas and vacancies in the fuel MATRIX: `s_g = s_g0 h_m`
 * with `h_m = 1 - h`. The switching function is a function of the STATE, and
 * the framework's `Model::source(field, grid, t, out)` receives space and
 * time only. The production therefore sits in the density path, which is
 * where a state-dependent source belongs. This is a deliberate choice: the
 * alternative would be a change to the `Model` interface, which this model
 * does not need.
 *
 * ---------------------------------------------------------------------------
 * THE FOUR CELL-LOOP HOOKS ARE COLLECTIVE
 * ---------------------------------------------------------------------------
 * `explicit_rhs`, `flux_density`, `bulk_density` and `derived_field` each
 * reduce through `core::collective_failure` on EVERY call: the per-cell
 * refusals (Q = 0, a non-finite value) must not unwind one rank while its
 * peers walk into the next FFT collective. Every rank must therefore call
 * them -- INCLUDING `derived_field`, which is unlike the generated
 * models' -- and branch only around the USE of the result. A rank-0-only
 * call is the measured F07 hang.
 *
 * THE COMMUNICATOR OF THOSE REDUCTIONS. They reduce over the model's
 * `set_mpi_comm` communicator, resolved at call time: `nullptr` (never set)
 * means `Runtime::mpi_comm()`, so an un-set model is byte-identical to the
 * pre-plumb behaviour, while a serial micro handle sets MPI_COMM_SELF and the
 * reductions stay rank-local (docs/DESIGN_SLOTH_COUPLING.md 2.2, 3.9).
 *
 * ---------------------------------------------------------------------------
 * WHAT THIS MODEL DOES NOT CLAIM
 * ---------------------------------------------------------------------------
 * No nucleation (the 2019 initialises the bubbles), no grain tracking, no
 * fission gas release through the periodic boundary (a periodic cell does
 * not release gas), and no elastic coupling. The bubble growth is driven by
 * whatever inventory and switching weight the initial condition carries.
 */
#pragma once

#include "alouette/models/Model.h"

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace alouette {

/**
 * \brief The parabolic thermodynamics of ONE species (gas or vacancy).
 *
 * The two phases of the model are the fuel matrix and the bubble, and the
 * species are the fission gas atoms and the uranium vacancies. Each species
 * has its own parabola in each phase, with no additive energy offset: the
 * 2019's van der Waals offset is absorbed into the parabolic fit.
 */
struct FissionGasSpecies {
  /// Curvature of the matrix phase parabola [J/m^3].
  double curvature_matrix{2.57e9};
  /// Curvature of the bubble phase parabola [J/m^3].
  double curvature_bubble{9.0e10};
  /// Equilibrium site fraction of the matrix phase.
  double equilibrium_matrix{0.0};
  /// Equilibrium site fraction of the bubble phase.
  double equilibrium_bubble{0.454};
};

/**
 * \brief The parameters of the fission-gas model.
 *
 * The quantities are SI: the site fractions are dimensionless, `mu` is in
 * J per defect, `chi` in 1/(J m^3), `D` in m^2/s, `L` in m^3/(J s), `kappa`
 * in J/m, the barrier coefficient in J/m^3, and `Va` in m^3. The defaults
 * are Kim et al.'s (2022) Table 1, which is the coefficient set this branch
 * uses; the 2019 original's own set is recorded in
 * docs/DESIGN_AAGESEN_UO2.md for stage 6.
 */
struct FissionGasParams {
  /**
   * \brief The number of order parameters: the bubble and the grains.
   *
   * The bubble is index 0 and the grains follow (the sources' convention).
   * The interaction table is `phases x phases`. This used to be inferred
   * from the length of `barrier_coeff`; the sources have a SINGLE scalar
   * barrier coefficient (2019 Eq. (1), Kim Eq. (7)), so the count is
   * explicit.
   */
  std::size_t phases{2};
  /**
   * \brief The scalar barrier coefficient m [J/m^3].
   *
   * The 2019 Eq. (1) and Kim's Eq. (7) print ONE m multiplying the whole
   * bracket: the single-term sum, the pair sum and the 1/4. It is "a
   * constant free energy barrier coefficient" (2019, p. 36). The stage-2
   * per-phase reading was a misreading; docs/DESIGN_STAGE4_INTERFACE.md
   * records the evidence.
   */
  double barrier_coeff{1.875e7};
  /// The scalar gradient coefficient kappa [J/m], one for every order
  /// parameter (2019 Eq. (1), Kim Eq. (12c)).
  double kappa{5.4e-7};
  /// The interaction table, count x count, row major, symmetric, zero
  /// diagonal: the bubble-grain and the grain-grain interaction. There is
  /// deliberately no default: an empty table is refused by the constructor
  /// (which requires `phases x phases` entries), loudly rather than as a
  /// silent zero interaction.
  std::vector<double> interaction;
  /// The order-parameter mobility L [m^3/(J s)].
  double mobility{1.254e-16};
  /// The stabilization S of the order parameters' nonlinear term.
  double stabilization{0.0};
  /// The atomic volume Va [m^3].
  double atomic_volume{4.09e-29};
  /// The gas species. Kim's bubble equilibrium is 0.454; the matrix value
  /// is the small-concentration stand-in (Kim lists exp(-3 eV/kT), and the
  /// factory deliberately does not hardcode a temperature).
  FissionGasSpecies gas{};
  /// The vacancy species. Kim's bubble equilibrium is 0.546; the two
  /// bubble fractions sum to one along the bubble's Vac-Xe edge. The
  /// matrix value is the small-concentration stand-in (see `gas`).
  FissionGasSpecies vacancy{2.57e9, 9.0e10, 0.0, 0.546};
  /// The gas diffusivity D_g [m^2/s].
  double diffusivity_gas{6.4e-21};
  /// The vacancy diffusivity D_v [m^2/s].
  double diffusivity_vacancy{6.4e-21};
  /// The reference diffusivity of the gas inventory field [m^2/s], the
  /// constant part of the split.
  double reference_diffusivity_gas{6.4e-21};
  /// The reference diffusivity of the vacancy inventory field [m^2/s].
  double reference_diffusivity_vacancy{6.4e-21};
  /// The gas production rate s_g0 [1/(m^3 s)], applied in the matrix.
  double production_gas{0.0};
  /// The vacancy production rate s_v0 [1/(m^3 s)], applied in the matrix.
  double production_vacancy{0.0};
  /**
   * \brief An optional manufactured (MMS) source, as a function of the
   *        field index, the GLOBAL coordinates and the time.
   *
   * The physical production is state-dependent and lives in the density
   * path; a MANUFACTURED source is data, a function of space and time
   * only, and it rides the framework's `source` hook. Both exist, and they
   * are different mechanisms: the manufactured solution needs the second
   * one, and the 2019's production needs the first.
   *
   * The callback returns false when it does not provide the requested
   * field, and the value through the last argument otherwise. The value is
   * the field's time-derivative contribution, in the field's own units.
   *
   * The callback MUST NOT THROW: it is evaluated inside a Kokkos parallel
   * region, where an exception terminates the process at any rank count.
   * This is the one cell loop without the `guarded_cells` wrapper, because
   * the callback is test surface (the MMS gate) and its refusals are not
   * per-cell state refusals.
   */
  std::function<bool(int, double, double, double, double, double&)>
      manufactured_source;
};

/**
 * \brief The fission-gas model: bubbles, vacancies and grains.
 *
 * The field layout is the framework's: the order parameters come first (the
 * bubble at index 0, then the grains), then the two conserved inventory
 * fields (the gas site fraction, then the vacancy site fraction).
 */
class FissionGas : public Model {
 public:
  /**
   * \brief The largest number of order parameters the model can carry.
   *
   * The per-cell scratch is a stack array, so the cap is a compile-time
   * constant. The 2019 original's own simulations use four grains, so this
   * is generous; a configuration above it is refused by the constructor,
   * loudly, rather than silently truncated.
   */
  static constexpr std::size_t max_phases = 64;

  /**
   * \brief Construct the model.
   *
   * \param params The model parameters. The number of order parameters is
   *        `params.phases`.
   * \throws std::invalid_argument If the configuration is malformed: fewer
   *         than two order parameters, more than the compile-time cap, a
   *         malformed interaction table, a negative barrier or gradient
   *         coefficient, a non-positive atomic volume, a negative mobility
   *         or diffusivity, or a non-finite parameter.
   */
  explicit FissionGas(FissionGasParams params);

  /**
   * \brief The number of non-conserved fields.
   * \return The number of order parameters: the bubble and the grains.
   */
  int n_nonconserved() const override;
  /**
   * \brief The number of conserved fields.
   * \return 2: the gas and the vacancy site fractions.
   */
  int n_conserved() const override;
  /**
   * \brief Whether this model wants the fields' gradients.
   * \return Always true: the flux `J_s` is built from the first derivatives
   *         of the inventory fields and of the order parameters.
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
   * True for the two inventory fields only: their transport is the flux
   * `J_s = Va D_s chi_s grad mu_s - D_ref_s grad c_s`. The order
   * parameters' transport is local and carries no flux.
   *
   * \param field Index of the field in the fixed field layout.
   * \return True for the inventory fields, false for the order parameters.
   */
  bool has_flux(int field) const override;
  /**
   * \brief The inventory flux `J_{a,c}`, per axis.
   *
   * With `grad mu_s = mu_c_s grad c_s + mu_h,s grad h` and
   * `grad h = sum_k h_eta_k grad eta_k`. The spectral divergence
   * `sum_c i k_c FT(J_{a,c})` is `div(Va D_s chi_s grad mu_s)` for the
   * band-limited state, with a k = 0 coefficient of exactly zero on every
   * grid.
   *
   * \param u The current real fields, in the fixed field layout.
   * \param d The gradients of `u`.
   * \param J Output: the flux densities, in the `a * dim + c` layout.
   * \throws std::logic_error Never: this model always provides its flux.
   */
  void flux_density(const ConstFields& u, const FieldDerivatives& d,
                    Fields& J) const override;
  /**
   * \brief A physical field derived from the order parameters, by name.
   *
   * The names are `mu_g`, `mu_v` (the chemical potentials), `chi_g`,
   * `chi_v` (the susceptibilities), `h` (the bubble switching weight) and
   * `rho_g`, `rho_v` (the number densities, `c_s / Va`).
   *
   * \param name Key of the requested field.
   * \param u The current real fields, in the fixed field layout.
   * \param out Output: the derived field at every cell of this rank's slab.
   * \return True if this model provides `name`; false otherwise.
   */
  bool derived_field(const std::string& name, const ConstFields& u,
                     Field<double>& out) const override;
  /**
   * \brief Whether this model carries a manufactured (MMS) source.
   * \return True when the parameters carry a manufactured source.
   */
  bool has_source() const override;
  /**
   * \brief The manufactured source, evaluated at every cell.
   *
   * The source is a function of the GLOBAL coordinates and the time, and it
   * is added RAW to the transformed explicit term, exactly as the generated
   * models' source is.
   *
   * \param field Index of the field in the fixed field layout.
   * \param grid Grid whose global offsets give the cell position.
   * \param t Current time.
   * \param out Output: the source at every cell of this rank's slab.
   */
  void source(int field, const SpectralGrid2D& grid, double t,
              Field<double>& out) const override;
  /**
   * \brief The model's name.
   * \return "fission_gas".
   */
  std::string name() const override;

  /**
   * \brief Set the communicator the collective cell-loop guards reduce over.
   *
   * FissionGas is one of the models whose kernels perform collective refusals
   * (the `guarded_cells` wrapper), so it overrides the `Model` no-op hook. A
   * serial micro handle passes MPI_COMM_SELF; `nullptr` restores the default,
   * which is `Runtime::mpi_comm()` resolved AT CALL TIME and therefore exactly
   * the historical behaviour for a model that was never set
   * (docs/DESIGN_SLOTH_COUPLING.md 2.2, 3.9).
   *
   * \param mpi_comm The communicator, as the house's opaque `void*`;
   *                 `nullptr` means Runtime::mpi_comm().
   */
  void set_mpi_comm(void* mpi_comm) override;

  /**
   * \brief Kim et al.'s (2022) coefficients, for a given number of grains.
   *
   * The number of order parameters is the number of grains plus one (the
   * bubble). The interaction table carries Kim's bubble-grain (0.922) and
   * grain-grain (1.5) coefficients, and the barrier and gradient
   * coefficients are Kim's `m = (6 sigma_GB)/l = 1.875e7 J/m^3` and
   * `kappa = (3/4) sigma_GB l = 5.4e-7 J/m` with `sigma_GB = 1.5 J/m^2`
   * and `l = 480 nm`. Those two invert 2019 Eqs. (16)-(17): the
   * grain-grain interface energy is `(sqrt(2)/3) sqrt(kappa m) = 1.5
   * J/m^2` exactly.
   *
   * The factory also sets the SPECIES parabolas, because a caller that
   * gets the struct defaults would otherwise run a vacancy bubble
   * equilibrium of 0.454 instead of 0.546 (a 10% error in the
   * Gibbs-Thomson closure, invisible to the angle gates). The matrix
   * equilibrium stays at the small-concentration stand-in 0; Kim's table
   * lists exp(-3 eV/kT), which needs a temperature and is stage 6's
   * parameter set.
   *
   * \param grains The number of grains; at least one.
   * \return The parameter set.
   * \throws std::invalid_argument If `grains` is zero.
   */
  static FissionGasParams kim_parameters(std::size_t grains);

  /**
   * \brief The parameters this model was built with.
   * \return A const reference to the parameters.
   */
  const FissionGasParams& params() const { return p_; }

 private:
  /**
   * \brief The communicator the cell-loop guards reduce over: the set one, or
   *        Runtime::mpi_comm() when none was set.
   *
   * Resolved AT CALL TIME, not at construction, so an un-set model uses the
   * same Runtime::mpi_comm() value at the same points as before the hook
   * existed (byte-identical default path).
   *
   * \return The communicator as an opaque `void*`.
   */
  void* guard_comm() const;

  /// Model parameters.
  FissionGasParams p_;
  /// The number of order parameters, the bubble included.
  std::size_t phases_{0};
  /// Communicator for the collective refusal reductions; `nullptr` means
  /// Runtime::mpi_comm(), resolved at call time (see guard_comm()).
  void* mpi_comm_{nullptr};
};

}  // namespace alouette
