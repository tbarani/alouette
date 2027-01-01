// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file FissionGas.h
 * \brief The fission-gas model: gas bubbles, vacancies and grains.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/models/ExactLinearCompensation.h"
#include "alouette/models/Model.h"
#include "alouette/models/RecoveredPotentialFlux.h"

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
  /// constant part of the numerical split: implicit in the linear symbol
  /// (-D_ref k^2) and compensated exactly on ALL modes by the integrator
  /// through the ExactLinearCompensation capability, outside the dealiasing
  /// filter. It is not part of the physical flux and the continuum equation
  /// does not depend on it.
  double reference_diffusivity_gas{6.4e-21};
  /// The reference diffusivity of the vacancy inventory field [m^2/s]; see
  /// reference_diffusivity_gas.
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
   * the callback is test surface (the MMS check) and its refusals are not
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
class FissionGas : public Model,
                   public ExactLinearCompensation,
                   public RecoveredPotentialFlux {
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
  int nNonconserved() const override;
  /**
   * \brief The number of conserved fields.
   * \return 2: the gas and the vacancy site fractions.
   */
  int nConserved() const override;
  /**
   * \brief Whether this model wants the fields' gradients.
   * \return Always true: the flux `J_s` is built from the first derivatives
   *         of the inventory fields and of the order parameters.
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
   * True for the two inventory fields only: their transport is the flux
   * `J_s = Va D_s chi_s grad mu_s`. The order parameters' transport is
   * local and carries no flux. The reference diffusivity is NOT in the flux:
   * its implicit symbol is compensated on all modes through the
   * ExactLinearCompensation capability, outside the dealiasing filter.
   *
   * \param field Index of the field in the fixed field layout.
   * \return True for the inventory fields, false for the order parameters.
   */
  bool hasFlux(int field) const override;
  /**
   * \brief The inventory flux `J_{a,c}`, per axis.
   *
   * With `grad mu_s = mu_c_s grad c_s + mu_h,s grad h` and
   * `grad h = sum_k h_eta_k grad eta_k`. The spectral divergence
   * `sum_c i k_c FT(J_{a,c})` is `div(Va D_s chi_s grad mu_s)` for the
   * band-limited state, with a k = 0 coefficient of exactly zero on every
   * grid. The reference-diffusivity half of the numerical split is
   * deliberately absent here: the integrator adds it on ALL modes through
   * the ExactLinearCompensation capability, so the dealiasing filter cannot
   * strip it from the rejected modes.
   *
   * \param u The current real fields, in the fixed field layout.
   * \param d The gradients of `u`.
   * \param J Output: the flux densities, in the `a * dim + c` layout.
   * \throws std::logic_error Never: this model always provides its flux.
   */
  void fluxDensity(const ConstFields& u, const FieldDerivatives& d,
                    Fields& J) const override;
  /**
   * \brief The per-field coefficient of the exact all-modes linear
   *        compensation (the ExactLinearCompensation capability).
   *
   * The two inventory fields' implicit symbol carries `-D_ref_s k^2`; the
   * integrator adds the matching `+D_ref_s k^2 uhat` on ALL modes, outside
   * the dealiasing filter, so the reference split cancels exactly on every
   * mode -- the rejected 2/3-rule and Nyquist modes included -- instead of
   * only inside the retained band. The order parameters carry no reference
   * term.
   *
   * \param field Index of the field in the fixed field layout.
   * \return The species' reference diffusivity for the inventory fields, 0
   *         for the order parameters.
   */
  double exactLinearCoefficient(int field) const override;

  /**
   * \brief The derived potential whose recovered full-stage gradient feeds a
   *        field's flux (the RecoveredPotentialFlux capability).
   *
   * The two inventory fields name their species chemical potential ("mu_g",
   * "mu_v"); the order parameters name none.
   *
   * \param field Index of the field in the fixed field layout.
   * \return The derived-field name, or an empty string for the order parameters.
   */
  std::string fluxPotentialName(int field) const override;

  /**
   * \brief The inventory flux from the FULL stage state and the recovered
   *        potential gradients (the RecoveredPotentialFlux capability).
   *
   * `J_s = Va D_s chi_s grad mu_s` with `chi_s` evaluated pointwise on the
   * full state and `grad mu_s` the filtered spectral gradient of the potential
   * recovered from that same full state -- not the chain rule on band-limited
   * inputs, which does not commute with the dealiasing filter. Host only: on
   * Device the integrator routes through the model's device flux hook, which
   * shares the kernel with Recovered = true and the resident interaction table.
   *
   * \param full_state The full stage state, in the fixed field layout.
   * \param potential_grad Gradient view in the flat `a * dim + c` layout; only
   *        the inventory fields' slots are read.
   * \param J Output: the flux densities, in the `a * dim + c` layout.
   */
  void recoveredFluxDensity(const ConstFields& full_state,
                            const ConstFields& potential_grad,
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
  bool derivedField(const std::string& name, const ConstFields& u,
                     Field<double>& out) const override;
  /**
   * \brief Whether this model carries a manufactured (MMS) source.
   * \return True when the parameters carry a manufactured source.
   */
  bool hasSource() const override;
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
  /** \brief Versioned inventory formulation and all runtime coefficients.
   * \return Canonical physics identity JSON.
   * \throws std::logic_error If an arbitrary manufactured-source callback is present.
   */
  std::string physicsDefinition() const override;

  /**
   * \brief Set the communicator the collective cell-loop guards reduce over.
   *
   * FissionGas is one of the models whose kernels perform collective refusals
   * (the `guarded_cells` wrapper), so it overrides the `Model` no-op hook. A
   * serial micro handle passes MPI_COMM_SELF; `nullptr` restores the default,
   * which is `Runtime::mpiComm()` resolved AT CALL TIME and therefore exactly
   * the historical behaviour for a model that was never set
   * (docs/DESIGN_SLOTH_COUPLING.md 2.2, 3.9).
   *
   * \param mpi_comm The communicator, as the house's opaque `void*`;
   *                 `nullptr` means Runtime::mpiComm().
   */
  void setMpiComm(void* mpi_comm) override;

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
   * Gibbs-Thomson closure, invisible to the angle checks). The matrix
   * equilibrium stays at the small-concentration stand-in 0; Kim's table
   * lists exp(-3 eV/kT), which needs a temperature and is stage 6's
   * parameter set.
   *
   * \param grains The number of grains; at least one.
   * \return The parameter set.
   * \throws std::invalid_argument If `grains` is zero.
   */
  static FissionGasParams kimParameters(std::size_t grains);

  /**
   * \brief The parameters this model was built with.
   * \return A const reference to the parameters.
   */
  const FissionGasParams& params() const { return p_; }

 private:
  /**
   * \brief The communicator the cell-loop guards reduce over: the set one, or
   *        Runtime::mpiComm() when none was set.
   *
   * Resolved AT CALL TIME, not at construction, so an un-set model uses the
   * same Runtime::mpiComm() value at the same points as before the hook
   * existed (byte-identical default path).
   *
   * \return The communicator as an opaque `void*`.
   */
  void* guardComm() const;

  /// Model parameters.
  FissionGasParams p_;
  /// The number of order parameters, the bubble included.
  std::size_t phases_{0};
  /// Communicator for the collective refusal reductions; `nullptr` means
  /// Runtime::mpiComm(), resolved at call time (see guardComm()).
  void* mpi_comm_{nullptr};
};

}  // namespace alouette
