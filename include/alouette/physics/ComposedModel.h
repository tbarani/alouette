// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file ComposedModel.h
 * \brief MFEM-style explicit multiphysics model assembly over Model.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Execution.h"
#include "alouette/core/Parameters.h"
#include "alouette/models/Model.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace alouette {

/**
 * \brief Phase-field interpolation polynomial choices for composed terms.
 */
enum class InterpKind {
  Cubic,            ///< \verbatim h3(phi) = phi^2 * (3 - 2 * phi) \endverbatim
  Quintic,          ///< \verbatim h5(phi) = phi^3 * (10 - 15 * phi + 6 * phi^2) \endverbatim
  MultiPhaseSwitch  ///< \verbatim h_a(eta) = eta_a^2 / sum_b eta_b^2 \endverbatim
};

/**
 * \brief Double-well potential choices for Allen-Cahn and Cahn-Hilliard terms.
 */
enum class DoubleWellKind {
  ZeroOne,      ///< \verbatim g(phi) = phi^2 * (1 - phi)^2 \endverbatim
  MinusOneOne,  ///< \verbatim g(phi) = (phi^2 - 1)^2 / 4 \endverbatim
};

/**
 * \brief Parabolic phase free-energy specification for GrandPotentialTerm.
 *
 * Defines
 * \verbatim
 *   f_a(c_a) = (c_a - c_eq)^2 / (2 * chi) + offset
 *   c_a(mu)  = c_eq + chi * mu
 *   omega_a(mu) = offset - mu * c_eq - 0.5 * chi * mu^2
 * \endverbatim
 */
struct ParabolicPhaseSpec {
  double chi{1.0};     ///< Susceptibility \verbatim 1 / f_a'' > 0 \endverbatim.
  double c_eq{0.0};    ///< Equilibrium composition at \verbatim mu = 0 \endverbatim.
  double offset{0.0};  ///< Free-energy offset constant.
};

/**
 * \brief Nonlinear spectral symbol convention required by a term on a field.
 */
enum class NonlinearSymbolKind {
  Any,     ///< Neutral pointwise source compatible with any symbol on the field.
  One,     ///< \verbatim P_a(k) = 1 \endverbatim.
  NegK2,   ///< \verbatim P_a(k) = -k^2 \endverbatim (grand-potential split).
  NegMK2,  ///< \verbatim P_a(k) = -M * k^2 \endverbatim (Cahn-Hilliard split).
};

/**
 * \brief Canonical metadata describing a registered field in ComposedModel.
 */
struct ComposedFieldInfo {
  std::string name;            ///< Unique field name.
  bool conserved{false};       ///< True for conserved fields, false for non-conserved.
  double stabilization{0.0};   ///< Stabilization constant \verbatim S_a \endverbatim.
  double gradient_coeff{0.0};  ///< Gradient coefficient \verbatim kappa_a \endverbatim.
  bool frozen{false};          ///< True if held constant during time stepping.
};

/**
 * \brief Metadata describing a derived scalar expression registered on ComposedModel.
 */
struct ComposedDerivedInfo {
  std::string name;               ///< Unique derived field name.
  std::string expr;               ///< ScalarExpr formula text.
  std::vector<std::string> deps;  ///< Optional explicit dependency list.
};

/**
 * \brief Finalized field/parameter context passed to EquationTerm::resolve().
 */
struct ComposedContext {
  /// Fields in canonical order (non-conserved first, conserved second).
  std::vector<ComposedFieldInfo> fields;
  /// Map from field name to canonical field index.
  std::map<std::string, int> field_indices;
  /// Derived expressions registered on the parent model.
  std::vector<ComposedDerivedInfo> derived;
  /// Read-only model parameter container.
  const Parameters* params{nullptr};
  /// Requested execution backend.
  ExecutionKind execution{ExecutionKind::Host};

  /**
   * \brief Look up a required canonical field index by name.
   * \param field_name Field name to look up.
   * \return Canonical field index in `[0, fields.size())`.
   * \throws std::invalid_argument If `field_name` is not registered.
   */
  int require_field(const std::string& field_name) const;
};

/**
 * \brief Base class for explicit multiphysics PDE terms added to ComposedModel.
 *
 * Each built-in subclass is lowered during `ComposedModel::finalize()` into a
 * trivially-copyable descriptor executed via single-source Kokkos kernels on
 * Host and Device. Custom external subclasses may override the host fallback
 * accumulation hooks.
 */
class EquationTerm {
 public:
  /// Default virtual destructor.
  virtual ~EquationTerm() = default;

  /**
   * \brief Short identifier string for this term kind.
   * \return Term kind label (e.g. `"allen_cahn"`, `"flux_transport"`).
   */
  virtual std::string term_kind() const = 0;

  /**
   * \brief Resolve and validate field indices and parameters against `ctx`.
   * \param ctx Finalized parent model context.
   * \throws std::invalid_argument If any referenced field, derived field, or
   *         parameter is missing or incompatible with this term.
   */
  virtual void resolve(const ComposedContext& ctx) = 0;

  /**
   * \brief Capabilities this term requires on canonical field `field`.
   * \param field Canonical field index.
   * \return Required gradient, Laplacian, and flux flags for `field`.
   */
  virtual FieldCapabilities field_capabilities_contrib(int field) const {
    (void)field;
    return {};
  }

  /**
   * \brief Coefficient multiplying \verbatim k^2 \endverbatim in `L_field(k)`.
   * \param field Canonical field index.
   * \return Additive \verbatim k^2 \endverbatim symbol coefficient.
   */
  virtual double linear_coeff_k2(int field) const {
    (void)field;
    return 0.0;
  }

  /**
   * \brief Coefficient multiplying \verbatim k^4 \endverbatim in `L_field(k)`.
   * \param field Canonical field index.
   * \return Additive \verbatim k^4 \endverbatim symbol coefficient.
   */
  virtual double linear_coeff_k4(int field) const {
    (void)field;
    return 0.0;
  }

  /**
   * \brief Nonlinear spectral symbol convention required on `field`.
   * \param field Canonical field index.
   * \param mobility_out Output mobility when returning `NegMK2`.
   * \return Required symbol kind (`Any` when unconstrained).
   */
  virtual NonlinearSymbolKind nonlinear_symbol_kind(int field,
                                                    double& mobility_out) const {
    (void)field;
    mobility_out = 0.0;
    return NonlinearSymbolKind::Any;
  }

  /**
   * \brief Gradient energy coefficient hint \verbatim kappa_a \endverbatim.
   * \param field Canonical field index.
   * \return Suggested gradient coefficient, or `0.0` if none.
   */
  virtual double gradient_coeff_hint(int field) const {
    (void)field;
    return 0.0;
  }

  /**
   * \brief Serialize this term's canonical configuration to JSON text.
   * \return Compact JSON object string describing the term and its parameters.
   */
  virtual std::string to_json() const = 0;

  /**
   * \brief Host fallback hook adding explicit density contributions to `N`.
   *
   * Built-in terms are executed directly through single-source Kokkos device/host
   * kernels and do not use this fallback.
   *
   * \param u Current real fields in canonical order.
   * \param d Field derivatives (may be empty if gradients are not needed).
   * \param N Output real-space densities to accumulate into.
   */
  virtual void add_explicit_rhs(const ConstFields& u, const FieldDerivatives& d,
                                const Fields& N) const {
    (void)u;
    (void)d;
    (void)N;
  }

  /**
   * \brief Host fallback hook adding flux density contributions to `J`.
   * \param u Current real fields in canonical order.
   * \param d Field derivatives.
   * \param J Output flux buffers indexed `field * dim + axis`.
   */
  virtual void add_flux_density(const ConstFields& u, const FieldDerivatives& d,
                                Fields& J) const {
    (void)u;
    (void)d;
    (void)J;
  }

  /**
   * \brief Host fallback hook adding bulk free-energy density contributions.
   * \param u Current real fields in canonical order.
   * \param out Output bulk energy density buffer to accumulate into.
   */
  virtual void add_bulk_density(const ConstFields& u, Field<double>& out) const {
    (void)u;
    (void)out;
  }

  /**
   * \brief Whether this term is implemented as a built-in portable Kokkos term.
   * \return True for built-in subclasses, false for custom external subclasses.
   */
  virtual bool is_builtin_portable() const noexcept { return false; }
};

/**
 * \brief Allen-Cahn relaxation term with double-well potential.
 *
 * Contributes:
 * \verbatim
 *   L_a(k) = -mobility * kappa * k^2
 *   P_a(k) = 1
 *   n_a    += -mobility * W * g'(phi)
 *   f_bulk += W * g(phi)
 * \endverbatim
 */
class AllenCahnTerm final : public EquationTerm {
 public:
  /**
   * \brief Construct an Allen-Cahn term.
   * \param field Target non-conserved field name.
   * \param mobility Allen-Cahn mobility \verbatim L >= 0 \endverbatim.
   * \param kappa Gradient energy coefficient \verbatim kappa >= 0 \endverbatim.
   * \param double_well_W Double-well barrier height \verbatim W >= 0 \endverbatim.
   * \param variant Double-well polynomial variant (default `ZeroOne`).
   * \throws std::invalid_argument If `field` is empty or any parameter is
   *         non-finite or negative.
   */
  AllenCahnTerm(std::string field, double mobility, double kappa,
                double double_well_W,
                DoubleWellKind variant = DoubleWellKind::ZeroOne);

  /// \return `"allen_cahn"`.
  std::string term_kind() const override;
  /// \param ctx Finalized context.
  void resolve(const ComposedContext& ctx) override;
  /// \param field Canonical field index.
  /// \return Linear \verbatim k^2 \endverbatim coefficient.
  double linear_coeff_k2(int field) const override;
  /// \param field Canonical field index.
  /// \param mobility_out Unused mobility output.
  /// \return `One` for the target field, `Any` otherwise.
  NonlinearSymbolKind nonlinear_symbol_kind(int field,
                                            double& mobility_out) const override;
  /// \param field Canonical field index.
  /// \return `kappa` for the target field, `0.0` otherwise.
  double gradient_coeff_hint(int field) const override;
  /// \return Canonical JSON object string.
  std::string to_json() const override;
  /// \return True (runs via portable Kokkos kernel).
  bool is_builtin_portable() const noexcept override { return true; }

  /// \return Target field name.
  const std::string& field() const noexcept { return field_; }
  /// \return Resolved canonical field index.
  int field_index() const noexcept { return field_idx_; }
  /// \return Mobility coefficient.
  double mobility() const noexcept { return mobility_; }
  /// \return Gradient coefficient.
  double kappa() const noexcept { return kappa_; }
  /// \return Double-well barrier height.
  double barrier_W() const noexcept { return barrier_W_; }
  /// \return Double-well polynomial variant.
  DoubleWellKind variant() const noexcept { return variant_; }

 private:
  std::string field_;
  int field_idx_{-1};
  double mobility_{0.0};
  double kappa_{0.0};
  double barrier_W_{0.0};
  DoubleWellKind variant_{DoubleWellKind::ZeroOne};
};

/**
 * \brief Cahn-Hilliard conserved diffusion term with double-well potential.
 *
 * Contributes:
 * \verbatim
 *   L_a(k) = -mobility * kappa * k^4
 *   P_a(k) = -mobility * k^2
 *   n_a    += W * g'(phi)
 *   f_bulk += W * g(phi)
 * \endverbatim
 */
class CahnHilliardTerm final : public EquationTerm {
 public:
  /**
   * \brief Construct a Cahn-Hilliard term.
   * \param field Target conserved field name.
   * \param mobility Mobility \verbatim M >= 0 \endverbatim.
   * \param kappa Gradient energy coefficient \verbatim kappa >= 0 \endverbatim.
   * \param double_well_W Double-well barrier height \verbatim W >= 0 \endverbatim.
   * \param variant Double-well polynomial variant (default `ZeroOne`).
   * \throws std::invalid_argument If `field` is empty or any parameter is
   *         non-finite or negative.
   */
  CahnHilliardTerm(std::string field, double mobility, double kappa,
                   double double_well_W,
                   DoubleWellKind variant = DoubleWellKind::ZeroOne);

  /// \return `"cahn_hilliard"`.
  std::string term_kind() const override;
  /// \param ctx Finalized context.
  void resolve(const ComposedContext& ctx) override;
  /// \param field Canonical field index.
  /// \return Linear \verbatim k^4 \endverbatim coefficient.
  double linear_coeff_k4(int field) const override;
  /// \param field Canonical field index.
  /// \param mobility_out Set to `mobility` when matching the target field.
  /// \return `NegMK2` for the target field, `Any` otherwise.
  NonlinearSymbolKind nonlinear_symbol_kind(int field,
                                            double& mobility_out) const override;
  /// \param field Canonical field index.
  /// \return `kappa` for the target field, `0.0` otherwise.
  double gradient_coeff_hint(int field) const override;
  /// \return Canonical JSON object string.
  std::string to_json() const override;
  /// \return True (runs via portable Kokkos kernel).
  bool is_builtin_portable() const noexcept override { return true; }

  /// \return Target field name.
  const std::string& field() const noexcept { return field_; }
  /// \return Resolved canonical field index.
  int field_index() const noexcept { return field_idx_; }
  /// \return Mobility coefficient.
  double mobility() const noexcept { return mobility_; }
  /// \return Gradient coefficient.
  double kappa() const noexcept { return kappa_; }
  /// \return Double-well barrier height.
  double barrier_W() const noexcept { return barrier_W_; }
  /// \return Double-well polynomial variant.
  DoubleWellKind variant() const noexcept { return variant_; }

 private:
  std::string field_;
  int field_idx_{-1};
  double mobility_{0.0};
  double kappa_{0.0};
  double barrier_W_{0.0};
  DoubleWellKind variant_{DoubleWellKind::ZeroOne};
};

/**
 * \brief Grand-potential (KKS/Plapp) term for two or more parabolic phases.
 *
 * Recovers the exact chemical potential for matched or unequal susceptibilities:
 * \verbatim
 *   c_eq(eta) = sum_a h_a(eta) * c_eq_a
 *   chi(eta)  = sum_a h_a(eta) * chi_a
 *   mu        = (c - c_eq(eta)) / chi(eta)
 *   omega_a   = offset_a - mu * c_eq_a - 0.5 * chi_a * mu^2
 *   L_c(k)    = -D_ref * k^2,  P_c(k) = -k^2,  n_c += M * mu - D_ref * c
 *   L_phi(k)  = -L_phi * kappa * k^2,  P_phi(k) = 1
 *   n_phi    += -L_phi * (W * g'(phi) + sum_a (dh_a/dphi) * omega_a)
 *   f_bulk   += W * sum_b g(eta_b) + sum_a h_a * (0.5 * chi_a * mu^2 + offset_a)
 * \endverbatim
 *
 * Supports both single-order-parameter two-phase (`Cubic`/`Quintic`) and
 * multi-order-parameter \verbatim N >= 2 \endverbatim (`MultiPhaseSwitch`).
 */
class GrandPotentialTerm final : public EquationTerm {
 public:
  /// Maximum number of phases supported by the device-portable kernel.
  static constexpr int kMaxPhases = 16;

  /**
   * \brief Construct a two-phase grand-potential term with one order parameter.
   * \param phi_field Non-conserved order-parameter field name (`phi = 1` is phase 0).
   * \param comp_field Conserved composition field name.
   * \param phases Exactly two parabolic phase specifications (`[alpha, beta]`).
   * \param mobility Chemical diffusion mobility \verbatim M >= 0 \endverbatim.
   * \param interp_kind Interpolation kind (`Cubic` or `Quintic`).
   * \param barrier_W Double-well barrier height \verbatim W >= 0 \endverbatim.
   * \param kappa Order-parameter gradient coefficient \verbatim kappa >= 0 \endverbatim.
   * \param D_ref_override Reference diffusivity override (`-1.0` selects `M / min(chi)`).
   * \param phi_mobility Allen-Cahn mobility \verbatim L_phi >= 0 \endverbatim.
   * \throws std::invalid_argument On invalid field names, phase specs, or parameters.
   */
  GrandPotentialTerm(std::string phi_field, std::string comp_field,
                     std::vector<ParabolicPhaseSpec> phases, double mobility,
                     InterpKind interp_kind, double barrier_W, double kappa,
                     double D_ref_override = -1.0, double phi_mobility = 1.0);

  /**
   * \brief Construct a multi-order-parameter grand-potential term for two or more phases.
   * \param phi_fields Non-conserved order-parameter field names (one per phase).
   * \param comp_field Conserved composition field name.
   * \param phases Parabolic phase specifications (at least two).
   * \param mobility Chemical diffusion mobility (non-negative).
   * \param interp_kind Interpolation kind (MultiPhaseSwitch for two or more fields).
   * \param barrier_W Double-well barrier height (non-negative).
   * \param kappa Order-parameter gradient coefficient (non-negative).
   * \param D_ref_override Reference diffusivity override (-1.0 selects M / min(chi)).
   * \param phi_mobility Allen-Cahn mobility (non-negative).
   * \throws std::invalid_argument On invalid field counts, phase specs, or parameters.
   */
  GrandPotentialTerm(std::vector<std::string> phi_fields,
                     std::string comp_field,
                     std::vector<ParabolicPhaseSpec> phases, double mobility,
                     InterpKind interp_kind, double barrier_W, double kappa,
                     double D_ref_override = -1.0, double phi_mobility = 1.0);

  /// \return `"grand_potential"`.
  std::string term_kind() const override;
  /// \param ctx Finalized context.
  void resolve(const ComposedContext& ctx) override;
  /// \param field Canonical field index.
  /// \return Linear \verbatim k^2 \endverbatim coefficient.
  double linear_coeff_k2(int field) const override;
  /// \param field Canonical field index.
  /// \param mobility_out Unused mobility output.
  /// \return `One` on order parameters, `NegK2` on composition, `Any` otherwise.
  NonlinearSymbolKind nonlinear_symbol_kind(int field,
                                            double& mobility_out) const override;
  /// \param field Canonical field index.
  /// \return `kappa` on order parameters, `0.0` otherwise.
  double gradient_coeff_hint(int field) const override;
  /// \return Canonical JSON object string.
  std::string to_json() const override;
  /// \return True (runs via portable Kokkos kernel).
  bool is_builtin_portable() const noexcept override { return true; }

  /// \return Order-parameter field names.
  const std::vector<std::string>& phi_fields() const noexcept { return phi_fields_; }
  /// \return Composition field name.
  const std::string& comp_field() const noexcept { return comp_field_; }
  /// \return Resolved canonical order-parameter indices.
  const std::vector<int>& phi_indices() const noexcept { return phi_indices_; }
  /// \return Resolved canonical composition index.
  int comp_index() const noexcept { return comp_idx_; }
  /// \return Parabolic phase specifications.
  const std::vector<ParabolicPhaseSpec>& phases() const noexcept { return phases_; }
  /// \return Chemical mobility `M`.
  double mobility() const noexcept { return mobility_; }
  /// \return Allen-Cahn mobility `L_phi`.
  double phi_mobility() const noexcept { return phi_mobility_; }
  /// \return Interpolation kind.
  InterpKind interp_kind() const noexcept { return interp_kind_; }
  /// \return Double-well barrier height `W`.
  double barrier_W() const noexcept { return barrier_W_; }
  /// \return Gradient coefficient `kappa`.
  double kappa() const noexcept { return kappa_; }
  /// \return Resolved reference diffusivity `D_ref`.
  double reference_diffusivity() const noexcept { return D_ref_; }
  /// \return Configured `D_ref_override` (`-1.0` for automatic).
  double D_ref_override() const noexcept { return D_ref_override_; }

 private:
  void validate_construction();

  std::vector<std::string> phi_fields_;
  std::string comp_field_;
  std::vector<int> phi_indices_;
  int comp_idx_{-1};
  std::vector<ParabolicPhaseSpec> phases_;
  double mobility_{0.0};
  double phi_mobility_{1.0};
  InterpKind interp_kind_{InterpKind::Quintic};
  double barrier_W_{0.0};
  double kappa_{0.0};
  double D_ref_override_{-1.0};
  double D_ref_{0.0};
};

/**
 * \brief Flux-divergence thermal transport term matching ThermalPhaseField.
 *
 * Declares `has_flux(field) = true`, `needs_gradient = true`, and
 * `needs_laplacian = true` ONLY on the participating fields (`field` and the
 * phase field controlling conductivity/latent heat).
 *
 * Contributes:
 * \verbatim
 *   A      = 0.5 * (alpha_a + alpha_b) / cp  (unless ref_diffusivity >= 0)
 *   L_H(k) = -A * k^2,  P_H(k) = 1
 *   n_H   += -A * lap(H)
 *   alpha  = h(phi) * alpha_a + (1 - h(phi)) * alpha_b
 *   grad T = (grad H + latent * h'(phi) * grad phi) / cp
 *   J_H   += alpha(phi) * grad T
 * \endverbatim
 */
class FluxTransportTerm final : public EquationTerm {
 public:
  /**
   * \brief Construct a flux-divergence transport term.
   * \param field Conserved enthalpy/transport field name (e.g. `"H"`).
   * \param temp_field_or_derived Phase field name (e.g. `"phi"`) or registered
   *        derived temperature name whose non-`field` dependency identifies it.
   * \param alpha_a Diffusivity of phase alpha (`phi = 1`, must be `>= 0`).
   * \param alpha_b Diffusivity of phase beta (`phi = 0`, must be `>= 0`).
   * \param interp_kind Interpolation kind (`Cubic` or `Quintic`).
   * \param cp Specific heat capacity (`> 0`).
   * \param latent Latent heat parameter \verbatim S_L = L / c_p \endverbatim.
   * \param ref_diffusivity Reference split diffusivity (`-1.0` for midpoint).
   * \throws std::invalid_argument On invalid names, interpolation, or coefficients.
   */
  FluxTransportTerm(std::string field, std::string temp_field_or_derived,
                    double alpha_a, double alpha_b, InterpKind interp_kind,
                    double cp, double latent = 0.0,
                    double ref_diffusivity = -1.0);

  /// \return `"flux_transport"`.
  std::string term_kind() const override;
  /// \param ctx Finalized context.
  void resolve(const ComposedContext& ctx) override;
  /// \param field Canonical field index.
  /// \return Capabilities requested on participating fields only.
  FieldCapabilities field_capabilities_contrib(int field) const override;
  /// \param field Canonical field index.
  /// \return Linear \verbatim k^2 \endverbatim coefficient.
  double linear_coeff_k2(int field) const override;
  /// \param field Canonical field index.
  /// \param mobility_out Unused mobility output.
  /// \return `One` on the transported field, `Any` otherwise.
  NonlinearSymbolKind nonlinear_symbol_kind(int field,
                                            double& mobility_out) const override;
  /// \return Canonical JSON object string.
  std::string to_json() const override;
  /// \return True (runs via portable Kokkos kernel).
  bool is_builtin_portable() const noexcept override { return true; }

  /// \return Transported field name.
  const std::string& field() const noexcept { return field_; }
  /// \return Phase field or derived temperature name passed at construction.
  const std::string& temp_field_or_derived() const noexcept {
    return temp_field_or_derived_;
  }
  /// \return Resolved canonical transported field index.
  int field_index() const noexcept { return field_idx_; }
  /// \return Resolved canonical phase field index.
  int phi_index() const noexcept { return phi_idx_; }
  /// \return Phase alpha diffusivity.
  double alpha_a() const noexcept { return alpha_a_; }
  /// \return Phase beta diffusivity.
  double alpha_b() const noexcept { return alpha_b_; }
  /// \return Interpolation kind.
  InterpKind interp_kind() const noexcept { return interp_kind_; }
  /// \return Specific heat `cp`.
  double cp() const noexcept { return cp_; }
  /// \return Latent heat `S_L`.
  double latent() const noexcept { return latent_; }
  /// \return Resolved reference diffusivity `A`.
  double reference_diffusivity() const noexcept { return A_; }

 private:
  std::string field_;
  std::string temp_field_or_derived_;
  int field_idx_{-1};
  int phi_idx_{-1};
  double alpha_a_{1.0};
  double alpha_b_{1.0};
  InterpKind interp_kind_{InterpKind::Cubic};
  double cp_{1.0};
  double latent_{0.0};
  double ref_diffusivity_override_{-1.0};
  double A_{1.0};
};

/**
 * \brief Clausius-Clapeyron latent-heat coupling source on an order parameter.
 *
 * Contributes:
 * \verbatim
 *   T      = (H + latent * h(phi)) / cp
 *   n_phi += -mobility * (latent / T_m) * (T - T_m) * h'(phi)
 *   f_bulk += (latent / T_m) * (T - T_m) * h(phi)
 * \endverbatim
 */
class LatentHeatSourceTerm final : public EquationTerm {
 public:
  /**
   * \brief Construct a latent-heat coupling source term.
   * \param phi_field Non-conserved order-parameter field name.
   * \param enthalpy_field Enthalpy field name.
   * \param cp Specific heat capacity (`> 0`).
   * \param latent Latent heat parameter \verbatim S_L = L / c_p \endverbatim.
   * \param T_m Melting temperature (`> 0`).
   * \param mobility Order-parameter mobility \verbatim L_phi >= 0 \endverbatim.
   * \param interp_kind Interpolation kind (`Cubic` or `Quintic`).
   * \throws std::invalid_argument On invalid field names, interpolation, or parameters.
   */
  LatentHeatSourceTerm(std::string phi_field, std::string enthalpy_field,
                       double cp, double latent, double T_m, double mobility,
                       InterpKind interp_kind = InterpKind::Cubic);

  /// \return `"latent_heat_source"`.
  std::string term_kind() const override;
  /// \param ctx Finalized context.
  void resolve(const ComposedContext& ctx) override;
  /// \return Canonical JSON object string.
  std::string to_json() const override;
  /// \return True (runs via portable Kokkos kernel).
  bool is_builtin_portable() const noexcept override { return true; }

  /// \return Order-parameter field name.
  const std::string& phi_field() const noexcept { return phi_field_; }
  /// \return Enthalpy field name.
  const std::string& enthalpy_field() const noexcept { return enthalpy_field_; }
  /// \return Resolved canonical order-parameter index.
  int phi_index() const noexcept { return phi_idx_; }
  /// \return Resolved canonical enthalpy index.
  int enthalpy_index() const noexcept { return enthalpy_idx_; }
  /// \return Specific heat `cp`.
  double cp() const noexcept { return cp_; }
  /// \return Latent heat `S_L`.
  double latent() const noexcept { return latent_; }
  /// \return Melting temperature `T_m`.
  double T_m() const noexcept { return T_m_; }
  /// \return Order-parameter mobility `L_phi`.
  double mobility() const noexcept { return mobility_; }
  /// \return Interpolation kind.
  InterpKind interp_kind() const noexcept { return interp_kind_; }

 private:
  std::string phi_field_;
  std::string enthalpy_field_;
  int phi_idx_{-1};
  int enthalpy_idx_{-1};
  double cp_{1.0};
  double latent_{0.0};
  double T_m_{1.0};
  double mobility_{1.0};
  InterpKind interp_kind_{InterpKind::Cubic};
};

/**
 * \brief Pointwise algebraic reaction/source term compiled via ScalarExpr.
 *
 * Adds the evaluated scalar formula directly into `n_field`. Dependencies may
 * name registered fields and/or numeric parameters stored in the model.
 */
class ReactionSourceTerm final : public EquationTerm {
 public:
  /**
   * \brief Construct a pointwise reaction/source term.
   * \param field Target field name.
   * \param expr ScalarExpr formula text.
   * \param deps Optional explicit variable list (fields or numeric parameters);
   *        empty binds referenced fields and parameters automatically.
   * \throws std::invalid_argument If `field` or `expr` is empty.
   */
  ReactionSourceTerm(std::string field, std::string expr,
                     std::vector<std::string> deps = {});

  /// \return `"reaction_source"`.
  std::string term_kind() const override;
  /// \param ctx Finalized context.
  void resolve(const ComposedContext& ctx) override;
  /// \return Canonical JSON object string.
  std::string to_json() const override;
  /// \return True (runs via portable Kokkos kernel).
  bool is_builtin_portable() const noexcept override { return true; }

  /// \return Target field name.
  const std::string& field() const noexcept { return field_; }
  /// \return Resolved canonical field index.
  int field_index() const noexcept { return field_idx_; }
  /// \return Formula text.
  const std::string& expr() const noexcept { return expr_; }
  /// \return Explicit dependency list (may be empty).
  const std::vector<std::string>& deps() const noexcept { return deps_; }

 private:
  std::string field_;
  int field_idx_{-1};
  std::string expr_;
  std::vector<std::string> deps_;
};

/**
 * \brief MFEM-style explicitly assembled multiphysics Model.
 *
 * Users register fields, parameters, derived expressions, and `EquationTerm`
 * objects independently, then call `finalize()` to lock the canonical layout
 * (non-conserved fields first, conserved fields second), validate all terms,
 * compute per-field capabilities, and lower built-in terms into portable
 * Kokkos kernels for both Host and Device execution.
 */
class ComposedModel final : public Model {
 public:
  /// Maximum number of fields supported by the device-portable kernels.
  static constexpr int kMaxFields = 16;

  /**
   * \brief Construct an empty composed model.
   * \param name Model name reported by `name()` and `physics_definition()`.
   * \param params Initial typed parameter container.
   * \param execution Preferred execution backend (`Host` or `Cuda`/`Device`).
   * \throws std::invalid_argument If `name` is empty or CUDA is requested
   *         without GPU support compiled in.
   */
  explicit ComposedModel(std::string name, Parameters params = {},
                         ExecutionKind execution = ExecutionKind::Host);

  /// Default destructor.
  ~ComposedModel() override;

  /// Default copy constructor (deleted).
  ComposedModel(const ComposedModel&) = delete;
  /// Default copy assignment (deleted).
  ComposedModel& operator=(const ComposedModel&) = delete;
  /// Move constructor.
  /// \param other Source model.
  ComposedModel(ComposedModel&& other) noexcept;
  /// Move assignment operator.
  /// \param other Source model.
  /// \return Reference to this model.
  ComposedModel& operator=(ComposedModel&& other) noexcept;

  /**
   * \brief Register a state field prior to `finalize()`.
   * \param name Unique non-empty field name.
   * \param conserved True for conserved (Cahn-Hilliard/enthalpy), false for non-conserved.
   * \param stabilization Stabilization constant \verbatim S_a \endverbatim.
   * \param gradient_coeff Gradient coefficient \verbatim kappa_a >= 0 \endverbatim.
   * \param frozen True to hold this field constant during time stepping.
   * \throws std::logic_error If called after `finalize()`.
   * \throws std::invalid_argument On empty/duplicate name, field limit exceeded,
   *         non-finite parameters, or negative `gradient_coeff`.
   */
  void add_field(const std::string& name, bool conserved,
                 double stabilization = 0.0, double gradient_coeff = 0.0,
                 bool frozen = false);

  /**
   * \brief Register a derived scalar field expression backed by ScalarExpr.
   * \param name Unique derived field name (must not collide with fields).
   * \param expr ScalarExpr formula text.
   * \param deps Optional explicit dependency list (fields or numeric parameters);
   *        empty binds referenced fields and parameters automatically.
   * \throws std::logic_error If called after `finalize()`.
   * \throws std::invalid_argument On empty/duplicate name or empty expression.
   */
  void add_derived(const std::string& name, const std::string& expr,
                   const std::vector<std::string>& deps = {});

  /**
   * \brief Insert or overwrite a finite numeric parameter prior to `finalize()`.
   * \param name Non-empty parameter name.
   * \param value Finite scalar parameter value.
   * \throws std::logic_error If called after `finalize()`.
   * \throws std::invalid_argument On empty name or non-finite value.
   */
  void set_parameter(const std::string& name, double value);

  /**
   * \brief Append an equation term to the model assembly prior to `finalize()`.
   * \param term Owned equation term instance (must be non-null).
   * \throws std::logic_error If called after `finalize()`.
   * \throws std::invalid_argument If `term` is null.
   */
  void add_term(std::unique_ptr<EquationTerm> term);

  /**
   * \brief Lock canonical field layout, validate terms, and compile kernels.
   *
   * Must be called before querying `Model` methods or `field_index()`.
   *
   * \throws std::logic_error If already finalized or no fields were registered.
   * \throws std::invalid_argument If any term, derived expression, or symbol
   *         combination is invalid.
   */
  void finalize();

  /**
   * \brief Query whether `finalize()` has completed.
   * \return True once finalized.
   */
  bool is_finalized() const noexcept { return finalized_; }

  /**
   * \brief Return the preferred execution backend.
   * \return Configured `ExecutionKind`.
   */
  ExecutionKind execution() const noexcept { return execution_; }

  /**
   * \brief Read-only access to the model parameter container.
   * \return Const reference to the stored `Parameters`.
   */
  const Parameters& parameters() const noexcept { return params_; }

  /**
   * \brief Look up a field's canonical index (non-conserved first, conserved second).
   * \param name Registered field name.
   * \return Canonical field index in `[0, n_fields())`.
   * \throws std::logic_error If called before `finalize()`.
   * \throws std::invalid_argument If `name` is unknown.
   */
  int field_index(const std::string& name) const;

  // ---- Model interface -----------------------------------------------------

  /// \return Number of non-conserved fields.
  int n_nonconserved() const override;
  /// \return Number of conserved fields.
  int n_conserved() const override;
  /// \return True if any field requires gradients, Laplacians, or flux transport.
  bool needs_gradients() const override;
  /// \param field Canonical field index.
  /// \return Registered field name.
  std::string field_name(int field) const override;
  /// \param field Canonical field index.
  /// \return Per-field derivative, flux, and freezing capabilities.
  FieldCapabilities field_capabilities(int field) const override;

  /// \param field Canonical field index.
  /// \param grid Spectral grid providing global wavenumbers.
  /// \param L Output linear symbol field.
  void linear_symbol(int field, const SpectralGrid2D& grid,
                     Field<std::complex<double>>& L) const override;
  /// \param field Canonical field index.
  /// \param grid Spectral grid providing global wavenumbers.
  /// \param P Output nonlinear symbol field.
  void nonlinear_symbol(int field, const SpectralGrid2D& grid,
                        Field<std::complex<double>>& P) const override;
  /// \param field Canonical field index.
  /// \return Stabilization constant (0 for frozen fields).
  double stabilization(int field) const override;
  /// \param u Current real fields in canonical order.
  /// \param out Output bulk free-energy density field.
  void bulk_density(const ConstFields& u, Field<double>& out) const override;
  /// \param field Canonical field index.
  /// \return Gradient coefficient \verbatim kappa_a \endverbatim.
  double gradient_coeff(int field) const override;
  /// \param field Canonical field index.
  /// \return True if the field is conserved.
  bool conserves_mass(int field) const override;
  /// \param field Canonical field index.
  /// \return True if a non-frozen flux term acts on `field`.
  bool has_flux(int field) const override;
  /// \param u Current real fields in canonical order.
  /// \param N Output real-space densities.
  void explicit_rhs(const ConstFields& u, const Fields& N) const override;
  /// \param u Current real fields in canonical order.
  /// \param d Field gradients and Laplacians.
  /// \param N Output real-space densities.
  void explicit_rhs(const ConstFields& u, const FieldDerivatives& d,
                    const Fields& N) const override;
  /// \param u Current real fields in canonical order.
  /// \param d Field gradients and Laplacians.
  /// \param J Output flux buffers indexed `field * dim + axis`.
  void flux_density(const ConstFields& u, const FieldDerivatives& d,
                    Fields& J) const override;
  /// \param name Derived field key.
  /// \param u Current real fields in canonical order.
  /// \param out Output derived field buffer.
  /// \return True if `name` is provided by this model.
  bool derived_field(const std::string& name, const ConstFields& u,
                     Field<double>& out) const override;
  /// \return Model name.
  std::string name() const override;
  /// \return Canonical sorted physics definition JSON string.
  std::string physics_definition() const override;

 private:
  void require_mutable(const char* caller) const;
  void require_finalized(const char* caller) const;
  void require_field_range(int field, const char* caller) const;

  struct Impl;

  std::string name_;
  Parameters params_;
  ExecutionKind execution_{ExecutionKind::Host};
  bool finalized_{false};

  std::vector<ComposedFieldInfo> pending_fields_;
  std::vector<ComposedDerivedInfo> pending_derived_;
  std::vector<std::unique_ptr<EquationTerm>> terms_;

  std::vector<ComposedFieldInfo> fields_;
  std::vector<FieldCapabilities> caps_;
  std::vector<double> linear_k2_;
  std::vector<double> linear_k4_;
  std::vector<NonlinearSymbolKind> symbol_kind_;
  std::vector<double> symbol_mobility_;
  std::map<std::string, int> field_indices_;
  int n_nonconserved_{0};
  int n_conserved_{0};
  bool needs_gradients_{false};

  std::unique_ptr<Impl> impl_;
};

}  // namespace alouette
