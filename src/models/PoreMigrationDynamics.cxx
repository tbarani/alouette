// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PoreMigrationDynamics.cxx
 * \brief Pore migration in UO2: spectral symbols, unified Kokkos explicit RHS,
 *        fluxes, derived fields, and device hooks.
 * \author Tommaso Barani
 */
#include "alouette/models/PoreMigration.h"
#include "DeviceThermodynamics.h"
#include "ModelKernelUtils.h"
#include "PoreConstitutive.h"
#include "PoreMigrationInternal.h"

#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"

#include <Kokkos_Core.hpp>
#include <Kokkos_MathematicalFunctions.hpp>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>

namespace alouette {
namespace detail {
namespace {

/// The field layout: phi, periodic T and (rho or psi).
inline constexpr std::size_t kFields = 3;
/// The largest field-by-axis derivative set (3 fields, 3 axes).
inline constexpr std::size_t kMaxSlabs = kFields * 3;

/**
 * \brief Immutable pointwise parameters and layout shared by Host and Device kernels.
 */
struct Context {
  PoreConstitutive law;              ///< Pointwise algebra and parameters.
  double reference_diffusivity_rho{};  ///< Resolved D_ref of the concentration.
  double reference_diffusivity_T{};    ///< Resolved A_T of the temperature.
  bool thermal{};                      ///< evolve_temperature, resolved once.
  bool potential{};                    ///< evolve_potential, resolved once.
  /// Affine held-gradient mode (2D only): the physical temperature is
  /// Theta = T - G (y - Ly/2) with y from the caller-owned geometry. The
  /// partition-dependent local_y0 is baked in per rank at construction.
  bool affine{};
  double imposed_gradient{};  ///< Held mean temperature gradient G.
  double origin_y{};          ///< Global y origin of the caller layout.
  double dy{};                ///< Cell spacing along y.
  double ly{};                ///< Global period length along y.
  int local_y0{};             ///< This rank's first global y index.
  int layout_ny{};            ///< Local y extent recorded in the layout.
  std::array<double, kFields> kappa{};          ///< Gradient coefficients.
  std::array<double, kFields> stabilization{};  ///< Stabilization coefficients.
};

static_assert(std::is_trivially_copyable_v<PoreConstitutive>,
              "the device constitutive helper must remain trivially copyable");

/**
 * \brief Snapshot immutable parameters and affine geometry from a `PoreMigration` model.
 * \param pore Host model instance.
 * \return Populated `Context`.
 */
Context context_from(const PoreMigration& pore) {
  Context ctx{};
  ctx.law.params = pore.params();
  // Resolve the reference diffusivity through the Host accessor: the raw
  // parameter is a sentinel (negative means "use 0.5 xi D_v"), not a value.
  ctx.reference_diffusivity_rho = pore.reference_diffusivity_rho();
  ctx.reference_diffusivity_T = pore.reference_diffusivity_T();
  ctx.thermal = pore.params().evolve_temperature;
  ctx.potential = pore.params().evolve_potential;
  ctx.affine = ctx.thermal && pore.params().imposed_gradient != 0.0;
  if (ctx.affine && pore.has_geometry()) {
    const auto& layout = pore.geometry();
    ctx.imposed_gradient = pore.params().imposed_gradient;
    ctx.origin_y = layout.origin_y;
    ctx.dy = layout.dy;
    ctx.ly = layout.ly;
    ctx.local_y0 = layout.local_y0;
    ctx.layout_ny = layout.ny;
  }
  for (int a = 0; a < static_cast<int>(kFields); ++a) {
    const auto slot = static_cast<std::size_t>(a);
    ctx.kappa[slot] = pore.gradient_coeff(a);
    ctx.stabilization[slot] = pore.stabilization(a);
  }
  return ctx;
}

/**
 * \brief Map a derived-field name to `DerivedKind`, or `-1` when unsupported.
 * \param name   Requested derived-field name.
 * \param affine Whether affine held-gradient mode is active (`"Theta"` requires it).
 * \return `DerivedKind` enumerator value, or `-1`.
 */
int parse_derived_kind(const std::string& name, bool affine) {
  if (name == "psi") return kPsi;
  if (name == "mu") return kMu;
  if (name == "T") return kTemperature;
  if (name == "rho_eq") return kRhoEq;
  if (name == "chi") return kChi;
  if (name == "M_psi") return kMobility;
  if (name == "rho") return kRho;
  // "Theta" is refused with every unknown name when not in affine mode: it
  // spells a physical temperature the free mode cannot form, and a second
  // spelling of T would be a trap, not a convenience.
  if (name == "Theta" && affine) return kTheta;
  return -1;
}

/**
 * \brief Acquire resident read-only state views and pack their raw pointers.
 * \tparam Exec  Kokkos execution space (`HostExec` or `DeviceExec`).
 * \param state  Input state fields.
 * \param views  Backing view storage kept alive during kernel launch.
 * \return POD `CellPointers<kFields>` pack.
 */
template <class Exec>
CellPointers<kFields> pore_input_pointers(
    const ConstFields& state, std::array<RealView<Exec>, kFields>& views) {
  CellPointers<kFields> pointers{};
  for (std::size_t a = 0; a < state.size(); ++a) {
    views[a] = FieldAccess::view<Exec>(state[a].get(), true);
    pointers.state[a] = views[a].data();
  }
  return pointers;
}

/**
 * \brief Acquire resident writable output views and pack their raw pointers.
 * \tparam Exec  Kokkos execution space (`HostExec` or `DeviceExec`).
 * \param out    Writable output fields.
 * \param views  Backing view storage kept alive during kernel launch.
 * \return POD `WritePointers<kFields>` pack.
 */
template <class Exec>
WritePointers<kFields> pore_output_pointers(
    const Fields& out, std::array<RealView<Exec>, kFields>& views) {
  WritePointers<kFields> pointers{};
  for (std::size_t a = 0; a < out.size(); ++a) {
    views[a] = FieldAccess::view<Exec>(out[a].get(), false);
    pointers.values[a] = views[a].data();
  }
  return pointers;
}

/**
 * \brief Acquire resident gradient and Laplacian views and pack their raw pointers.
 * \tparam Exec       Kokkos execution space (`HostExec` or `DeviceExec`).
 * \param grad        Gradient slabs (`kFields * dim` or empty when unread).
 * \param lap         Laplacian slabs (`kFields`).
 * \param grad_views  Backing gradient view storage.
 * \param lap_views   Backing Laplacian view storage.
 * \return POD `DerivPointers<kFields, kMaxSlabs>` pack.
 */
template <class Exec>
DerivPointers<kFields, kMaxSlabs> pore_deriv_pointers(
    const ConstFields& grad, const ConstFields& lap,
    std::array<RealView<Exec>, kMaxSlabs>& grad_views,
    std::array<RealView<Exec>, kFields>& lap_views) {
  DerivPointers<kFields, kMaxSlabs> pointers{};
  for (std::size_t a = 0; a < grad.size(); ++a) {
    grad_views[a] = FieldAccess::view<Exec>(grad[a].get(), true);
    pointers.gradient[a] = grad_views[a].data();
  }
  for (std::size_t a = 0; a < lap.size(); ++a) {
    lap_views[a] = FieldAccess::view<Exec>(lap[a].get(), true);
    pointers.laplacian[a] = lap_views[a].data();
  }
  return pointers;
}

/**
 * \brief Acquire resident gradient and active flux views and pack their raw pointers.
 * \tparam Exec            Kokkos execution space (`HostExec` or `DeviceExec`).
 * \param grad             Gradient slabs (`kFields * dim`).
 * \param flux             Flux slabs (`kFields * dim`).
 * \param dim              Spatial dimension (`1..3`).
 * \param thermal          Whether field 1 (temperature) carries an active flux.
 * \param gradient_views   Backing gradient view storage.
 * \param flux_views       Backing flux view storage.
 * \return POD `FluxPointers<kMaxSlabs>` pack.
 */
template <class Exec>
FluxPointers<kMaxSlabs> pore_flux_pointers(
    const ConstFields& grad, const Fields& flux, int dim, bool thermal,
    std::array<RealView<Exec>, kMaxSlabs>& gradient_views,
    std::array<RealView<Exec>, kMaxSlabs>& flux_views) {
  FluxPointers<kMaxSlabs> pointers{};
  for (std::size_t a = 0; a < grad.size(); ++a) {
    gradient_views[a] = FieldAccess::view<Exec>(grad[a].get(), true);
    pointers.gradient[a] = gradient_views[a].data();
  }
  for (int axis = 0; axis < dim; ++axis) {
    if (thermal) {
      const std::size_t slot = static_cast<std::size_t>(1 * dim + axis);
      flux_views[slot] = FieldAccess::view<Exec>(flux[slot].get(), false);
      pointers.flux[slot] = flux_views[slot].data();
    }
    const std::size_t slot = static_cast<std::size_t>(2 * dim + axis);
    flux_views[slot] = FieldAccess::view<Exec>(flux[slot].get(), false);
    pointers.flux[slot] = flux_views[slot].data();
  }
  return pointers;
}

/**
 * \brief Evaluate bulk double-well energy density `W(phi)` across `Exec`.
 * \tparam Exec       Kokkos execution space (`HostExec` or `DeviceExec`).
 * \tparam Collective True for Host collective semantics; false for local Device hooks.
 * \param law         Pointwise constitutive parameters.
 * \param state       Input fields `(phi, T, rho_or_psi)`.
 * \param out         Writable output field.
 */
template <class Exec, bool Collective>
void pore_bulk_impl(const PoreConstitutive& law, const ConstFields& state,
                    Field<double>& out) {
  const std::array outputs{std::ref(out)};
  if constexpr (!Collective) {
    validate_model_state_and_outputs<Exec>(state, kFields, outputs,
                                           out.shape3(), "CUDA PoreMigration");
  }
  const std::size_t count = out.size();
  int failure = 0;
  if (count > 0) {
    std::array<RealView<Exec>, kFields> state_views;
    CellPointers<kFields> inputs{};
    state_views[0] = FieldAccess::view<Exec>(state[0].get(), true);
    inputs.state[0] = state_views[0].data();
    const auto bulk = FieldAccess::view<Exec>(out, false);
    const Exec exec;
    Kokkos::parallel_reduce(
        "alouette_pore_migration_bulk", RangePolicy<Exec>(exec, 0, count),
        KOKKOS_LAMBDA(std::size_t i, int& bad) {
          const double value = law.double_well(inputs.state[0][i]);
          if constexpr (!Collective) {
            if (!Kokkos::isfinite(value)) {
              bad = 1;
              return;
            }
          }
          bulk(i) = value;
        },
        Kokkos::Max<int>(failure));
    exec.fence();
  }
  mark_model_outputs_written<Exec>(outputs);
  if constexpr (!Collective) {
    if (failure > 0) {
      throw std::runtime_error(
          "CUDA PoreMigration: the bulk density refused a cell (non-finite "
          "value)");
    }
  }
}

/**
 * \brief Evaluate one derived field across `Exec`.
 * \tparam Exec       Kokkos execution space (`HostExec` or `DeviceExec`).
 * \tparam Collective True for Host collective semantics; false for local Device hooks.
 * \param c           Immutable model context.
 * \param kind        Parsed `DerivedKind` enumerator.
 * \param state       Input fields `(phi, T, rho_or_psi)`.
 * \param out         Writable output field.
 * \param mpi_comm    Communicator for collective refusal (unused when `!Collective`).
 */
template <class Exec, bool Collective>
void pore_derived_impl(const Context& c, int kind, const ConstFields& state,
                       Field<double>& out, void* mpi_comm) {
  const std::array outputs{std::ref(out)};
  if constexpr (!Collective) {
    validate_model_state_and_outputs<Exec>(state, kFields, outputs,
                                           out.shape3(), "CUDA PoreMigration");
    if (c.affine) {
      const auto shape = state[0].get().shape3();
      if (shape[2] > 1 || c.layout_ny != shape[1]) {
        throw std::runtime_error(
            "CUDA PoreMigration: the affine derived field needs a 2D slab "
            "whose y extent matches the layout");
      }
    }
  }
  const PoreConstitutive law = c.law;
  const bool affine = c.affine;
  const bool potential = c.potential;
  const bool thermodynamic = (kind != kRho && kind != kTemperature);
  const bool validate_all = !Collective;
  // On Host (`Collective`), free rho-primary mode does not validate T
  // positivity here; affine (for thermodynamic fields) and potential-primary
  // paths require positive temperature. On Device (`!Collective`), affine and
  // potential-primary paths always require positive temperature.
  const bool validate_positivity =
      validate_all ? (affine || potential)
                   : (potential || (affine && thermodynamic));
  const double grad_G = c.imposed_gradient;
  const double origin_y = c.origin_y;
  const double geom_dy = c.dy;
  const double geom_ly = c.ly;
  const int local_y0 = c.local_y0;
  const int nx = state[0].get().extent(0);
  const int ny = state[0].get().extent(1);
  const std::size_t count = out.size();
  int failure = 0;
  if (count > 0) {
    const std::size_t unx = static_cast<std::size_t>(nx);
    const std::size_t uny = static_cast<std::size_t>(ny);
    std::array<RealView<Exec>, kFields> state_views;
    const CellPointers<kFields> inputs =
        pore_input_pointers<Exec>(state, state_views);
    const auto destination = FieldAccess::view<Exec>(out, false);
    const Exec exec;
    Kokkos::parallel_reduce(
        "alouette_pore_migration_derived", RangePolicy<Exec>(exec, 0, count),
        KOKKOS_LAMBDA(std::size_t idx, int& bad) {
          const double phi = inputs.state[0][idx];
          const double T = inputs.state[1][idx];
          const double field_2 = inputs.state[2][idx];
          const int local_j = static_cast<int>((idx / unx) % uny);
          const double T_cell =
              affine ? affine_theta(grad_G, origin_y, geom_dy, geom_ly,
                                    local_y0, T, local_j)
                     : T;
          if (validate_all || potential) {
            if (!Kokkos::isfinite(phi) || !Kokkos::isfinite(T) ||
                !Kokkos::isfinite(field_2)) {
              bad = 1;
              return;
            }
          }
          if (validate_positivity) {
            if (!(T > 0.0) || !Kokkos::isfinite(T_cell) || !(T_cell > 0.0)) {
              bad = 1;
              return;
            }
          }
          // "T" is the evolved periodic field itself in BOTH modes; every
          // thermodynamic field uses Theta in the affine mode.
          const double value =
              derived_value(law, kind, potential, phi, field_2,
                            kind == kTemperature ? T : T_cell);
          if (validate_all || potential) {
            if (!Kokkos::isfinite(value)) {
              bad = 1;
              return;
            }
          }
          destination(idx) = value;
        },
        Kokkos::Max<int>(failure));
    exec.fence();
  }
  mark_model_outputs_written<Exec>(outputs);
  if constexpr (Collective) {
    if (affine || potential) {
      const std::string refusal = core::collective_failure(
          failure <= 0,
          "pore-migration: a cell was refused by the pointwise kernel (the "
          "derived field)",
          mpi_comm);
      if (!refusal.empty()) {
        throw std::runtime_error(refusal);
      }
    }
  } else {
    if (failure > 0) {
      throw std::runtime_error(
          "CUDA PoreMigration: the derived field refused a cell (non-finite "
          "state or value, or a non-positive temperature)");
    }
  }
}

/**
 * \brief Evaluate explicit pointwise densities `N` across `Exec`.
 * \tparam Exec       Kokkos execution space (`HostExec` or `DeviceExec`).
 * \tparam Collective True for Host collective semantics; false for local Device hooks.
 * \param c           Immutable model context.
 * \param state       Input fields `(phi, T, rho_or_psi)`.
 * \param dim         Spatial dimension (`1..3` on Host; inferred on Device).
 * \param grad        Gradient slabs (`kFields * dim`).
 * \param lap         Laplacian slabs (`kFields`).
 * \param out         Writable density fields (`kFields`).
 * \param mpi_comm    Communicator for collective refusal (unused when `!Collective`).
 */
template <class Exec, bool Collective>
void pore_density_impl(const Context& c, const ConstFields& state, int dim,
                       const ConstFields& grad, const ConstFields& lap,
                       const Fields& out, void* mpi_comm) {
  if constexpr (!Collective) {
    if (state.size() != kFields) {
      throw std::invalid_argument(
          "CUDA PoreMigration: the density expects exactly the phi/T/rho "
          "fields");
    }
    if (out.size() != kFields) {
      throw std::invalid_argument(
          "CUDA PoreMigration: the density expects one output per field");
    }
    const auto shape = state[0].get().shape3();
    validate_model_state_and_outputs<Exec>(state, kFields, out, shape,
                                           "CUDA PoreMigration");
    if (grad.size() % kFields != 0) {
      throw std::invalid_argument(
          "CUDA PoreMigration: the density expects one gradient per field and "
          "axis");
    }
    dim = static_cast<int>(grad.size() / kFields);
    if (dim != 2 && dim != 3) {
      throw std::invalid_argument(
          "CUDA PoreMigration: the density expects 2D or 3D derivatives");
    }
    if (lap.size() != kFields) {
      throw std::invalid_argument(
          "CUDA PoreMigration: the density expects one Laplacian per field");
    }
    validate_model_inputs<Exec>(grad, out, shape, "CUDA PoreMigration");
    validate_model_inputs<Exec>(lap, out, shape, "CUDA PoreMigration");
    if (c.potential && (dim != 2 || shape[2] > 1)) {
      throw std::runtime_error(
          "Device PoreMigration: potential-primary pore migration requires 2D");
    }
    if (c.affine) {
      if (dim != 2) {
        throw std::runtime_error(
            "CUDA PoreMigration: the affine held-gradient mode is 2D only "
            "(a 3D GLOBAL grid was found)");
      }
      if (shape[2] > 1) {
        throw std::runtime_error(
            "CUDA PoreMigration: the affine held-gradient mode is 2D only "
            "(a local nz > 1 was found)");
      }
      if (c.layout_ny != shape[1]) {
        throw std::runtime_error(
            "CUDA PoreMigration: the layout.ny (" +
            std::to_string(c.layout_ny) +
            ") disagrees with this rank's local y extent (" +
            std::to_string(shape[1]) + ")");
      }
    }
  } else {
    if (lap.size() != kFields) {
      throw std::out_of_range(
          "FieldDerivatives::laplacian: out of range (did the model declare "
          "needs_gradients()?)");
    }
    if ((c.thermal || c.potential) &&
        grad.size() != kFields * static_cast<std::size_t>(dim)) {
      throw std::out_of_range(
          "FieldDerivatives::d: out of range (did the model declare "
          "needs_gradients()?)");
    }
    if (grad.size() > kMaxSlabs) {
      throw std::invalid_argument(
          "PoreMigration::explicit_rhs: gradient slab count exceeds 3D layout");
    }
  }

  const PoreConstitutive law = c.law;
  const double reference = c.reference_diffusivity_rho;
  const double reference_T = c.reference_diffusivity_T;
  const bool thermal = c.thermal;
  const bool potential = c.potential;
  const bool affine = c.affine;
  const double grad_G = c.imposed_gradient;
  const double origin_y = c.origin_y;
  const double geom_dy = c.dy;
  const double geom_ly = c.ly;
  const int local_y0 = c.local_y0;
  const int nx = state[0].get().extent(0);
  const int ny = state[0].get().extent(1);
  const std::size_t count = state[0].get().size();
  int failure = 0;
  if (count > 0) {
    const std::size_t unx = static_cast<std::size_t>(nx);
    const std::size_t uny = static_cast<std::size_t>(ny);
    std::array<RealView<Exec>, kFields> state_views;
    std::array<RealView<Exec>, kFields> output_views;
    std::array<RealView<Exec>, kMaxSlabs> grad_views;
    std::array<RealView<Exec>, kFields> lap_views;
    const CellPointers<kFields> inputs =
        pore_input_pointers<Exec>(state, state_views);
    const WritePointers<kFields> outputs =
        pore_output_pointers<Exec>(out, output_views);
    const DerivPointers<kFields, kMaxSlabs> derivs =
        pore_deriv_pointers<Exec>(grad, lap, grad_views, lap_views);
    const Exec exec;
    Kokkos::parallel_reduce(
        "alouette_pore_migration_density", RangePolicy<Exec>(exec, 0, count),
        KOKKOS_LAMBDA(std::size_t idx, int& bad) {
          const double phi = inputs.state[0][idx];
          const double T = inputs.state[1][idx];
          const double field_2 = inputs.state[2][idx];
          if (!Kokkos::isfinite(phi) || !Kokkos::isfinite(T) ||
              !Kokkos::isfinite(field_2)) {
            bad = 1;
            return;
          }
          const int local_j = static_cast<int>((idx / unx) % uny);
          const double T_cell =
              affine ? affine_theta(grad_G, origin_y, geom_dy, geom_ly,
                                    local_y0, T, local_j)
                     : T;
          if (!(T > 0.0) || !Kokkos::isfinite(T_cell) || !(T_cell > 0.0)) {
            bad = 1;
            return;
          }
          const ThermalPoint tp = evaluate_thermal_point(law.params, T_cell);
          const double mobility = law.params.mobility;
          if (potential) {
            const CellThermo thermo =
                evaluate_cell_thermo_potential(law.params, tp, phi, field_2);
            const double capacity = T_cell * thermo.chi;
            if (!(capacity > 0.0) || !Kokkos::isfinite(capacity)) {
              bad = 1;
              return;
            }
            const double rate_phi =
                -mobility * law.double_well_prime(phi) +
                mobility * law.interpolation_prime(phi) * law.params.rhos *
                    T_cell * (field_2 - tp.psi_eq);
            const double phi_rate =
                rate_phi + mobility * law.lambda() * derivs.laplacian[0][idx];
            const double latent =
                law.interpolation_prime(phi) * law.params.xi *
                law.params.rhos_tilde;
            const double d_capacity_dphi =
                tp.rho_vap_eq / law.params.gas_constant *
                (1.0 / law.params.curvature_ratio - 1.0) * thermo.pp;
            const double d_capacity_dT =
                capacity * tp.drho_vap_eq_dT / tp.rho_vap_eq;
            double correction = 0.0;
            for (int axis = 0; axis < 2; ++axis) {
              const double grad_capacity =
                  d_capacity_dphi *
                      derivs.gradient[static_cast<std::size_t>(0 * dim + axis)]
                                     [idx] +
                  d_capacity_dT *
                      derivs.gradient[static_cast<std::size_t>(1 * dim + axis)]
                                     [idx];
              correction +=
                  thermo.potential_mobility / (capacity * capacity) *
                  grad_capacity *
                  derivs.gradient[static_cast<std::size_t>(2 * dim + axis)]
                                 [idx];
            }
            const double density_psi =
                -reference * derivs.laplacian[2][idx] + correction -
                latent / capacity * phi_rate;
            if (!Kokkos::isfinite(rate_phi) || !Kokkos::isfinite(phi_rate) ||
                !Kokkos::isfinite(density_psi)) {
              bad = 1;
              return;
            }
            outputs.values[0][idx] = rate_phi;
            outputs.values[1][idx] = 0.0;
            outputs.values[2][idx] = density_psi;
            return;
          }

          const CellThermo thermo =
              evaluate_cell_thermo(law.params, tp, phi, field_2);
          const double rate_phi =
              -mobility * law.double_well_prime(phi) +
              mobility * law.interpolation_prime(phi) * law.params.rhos *
                  T_cell * (thermo.psi - tp.psi_eq);
          const double rate_phi_full =
              rate_phi + mobility * law.lambda() * derivs.laplacian[0][idx];
          const double latent_coeff =
              law.interpolation_prime(phi) *
              (law.params.xi * law.params.rhos_tilde);
          const double source_coeff = thermo.rho_phi - latent_coeff;
          double density_T = 0.0;
          double density_rho =
              -reference * derivs.laplacian[2][idx] +
              source_coeff * rate_phi_full;
          if (thermal) {
            const double cp = law.heat_capacity_from_p(thermo.p);
            const double kcond = law.conductivity_from_p(thermo.p);
            const double pp_clamped = thermo.pp;
            // The latent source keeps the UNCLAMPED p' (only the property
            // interpolations clamp, D-1's scope) and carries latent_scale =
            // xi * rhos_tilde WITHOUT its own p' factor.
            const double latent =
                law.params.evap_enthalpy *
                (law.params.xi * law.params.rhos_tilde) *
                law.interpolation_prime(phi) * rate_phi_full;
            double f_dot_grad_c = 0.0;
            double gradk_dot_dT = 0.0;
            for (int axis = 0; axis < dim; ++axis) {
              // E = (0, -G, 0) in the affine mode: grad Theta = grad T + E.
              double a_c =
                  derivs.gradient[static_cast<std::size_t>(1 * dim + axis)]
                                 [idx];
              if (affine && axis == 1) {
                a_c -= grad_G;
              }
              const double f_c = kcond * a_c;
              const double gphi =
                  derivs.gradient[static_cast<std::size_t>(0 * dim + axis)]
                                 [idx];
              f_dot_grad_c += f_c * pp_clamped *
                              (law.params.cp_s - law.params.cp_g) * gphi;
              gradk_dot_dT += pp_clamped *
                              (law.params.kappa_s - law.params.kappa_g) *
                              law.params.xi * a_c * gphi;
            }
            density_T = -reference_T * derivs.laplacian[1][idx] +
                        f_dot_grad_c / (cp * cp) + latent / cp;
            const double rate_T_full =
                (kcond * derivs.laplacian[1][idx] + gradk_dot_dT + latent) / cp;
            const double thermal_source =
                (thermo.rho_T - thermo.theta_ref) * rate_T_full;
            density_rho += thermal_source;
            if (!Kokkos::isfinite(cp) || !Kokkos::isfinite(kcond) ||
                !Kokkos::isfinite(latent) || !Kokkos::isfinite(rate_T_full) ||
                !Kokkos::isfinite(density_T) ||
                !Kokkos::isfinite(thermal_source)) {
              bad = 1;
              return;
            }
          }
          if (!Kokkos::isfinite(rate_phi) || !Kokkos::isfinite(thermo.rho_phi) ||
              !Kokkos::isfinite(rate_phi_full) ||
              !Kokkos::isfinite(density_rho)) {
            bad = 1;
            return;
          }
          outputs.values[0][idx] = rate_phi;
          outputs.values[1][idx] = density_T;
          outputs.values[2][idx] = density_rho;
        },
        Kokkos::Max<int>(failure));
    exec.fence();
  }
  mark_model_outputs_written<Exec>(out);
  if constexpr (Collective) {
    const char* what = potential ? "the potential-primary density"
                                 : "the explicit right-hand side";
    const std::string refusal = core::collective_failure(
        failure <= 0,
        std::string("pore-migration: a cell was refused by the pointwise "
                    "kernel (") +
            what + ")",
        mpi_comm);
    if (!refusal.empty()) {
      throw std::runtime_error(refusal);
    }
  } else {
    if (failure > 0) {
      throw std::runtime_error(
          "CUDA PoreMigration: the density refused a cell (non-finite state "
          "or result, or a non-positive temperature)");
    }
  }
}

/**
 * \brief Evaluate pointwise active fluxes `J` across `Exec`.
 * \tparam Exec       Kokkos execution space (`HostExec` or `DeviceExec`).
 * \tparam Collective True for Host collective semantics; false for local Device hooks.
 * \param c           Immutable model context.
 * \param state       Input fields `(phi, T, rho_or_psi)`.
 * \param dim         Spatial dimension (`1..3` on Host; inferred on Device).
 * \param grad        Gradient slabs (`kFields * dim`).
 * \param J           Writable flux slabs (`kFields * dim`).
 * \param mpi_comm    Communicator for collective refusal (unused when `!Collective`).
 */
template <class Exec, bool Collective>
void pore_flux_impl(const Context& c, const ConstFields& state, int dim,
                    const ConstFields& grad, Fields& J, void* mpi_comm) {
  if constexpr (!Collective) {
    if (state.size() != kFields) {
      throw std::invalid_argument(
          "CUDA PoreMigration: the density flux expects exactly the phi/T/rho "
          "fields");
    }
    const auto shape = state[0].get().shape3();
    dim = validate_model_flux_slabs<Exec>(state, kFields, grad, J, shape,
                                          c.thermal ? 1 : 2,
                                          "CUDA PoreMigration");
    if (dim != 2 && dim != 3) {
      throw std::invalid_argument(
          "CUDA PoreMigration: the density flux expects 2D or 3D derivatives");
    }
    if (c.potential && (dim != 2 || shape[2] > 1)) {
      throw std::runtime_error(
          "Device PoreMigration: potential-primary pore migration requires 2D");
    }
    if (c.affine) {
      if (dim != 2) {
        throw std::runtime_error(
            "CUDA PoreMigration: the affine held-gradient mode is 2D only "
            "(a 3D GLOBAL grid was found)");
      }
      if (shape[2] > 1) {
        throw std::runtime_error(
            "CUDA PoreMigration: the affine held-gradient mode is 2D only "
            "(a local nz > 1 was found)");
      }
      if (c.layout_ny != shape[1]) {
        throw std::runtime_error(
            "CUDA PoreMigration: the layout.ny disagrees with this rank's "
            "local y extent");
      }
    }
  } else {
    if (grad.size() != kFields * static_cast<std::size_t>(dim)) {
      throw std::out_of_range(
          "FieldDerivatives::d: out of range (did the model declare "
          "needs_gradients()?)");
    }
  }

  const PoreConstitutive law = c.law;
  const bool thermal = c.thermal;
  const bool potential = c.potential;
  const bool affine = c.affine;
  const double grad_G = c.imposed_gradient;
  const double origin_y = c.origin_y;
  const double geom_dy = c.dy;
  const double geom_ly = c.ly;
  const int local_y0 = c.local_y0;
  const int nx = state[0].get().extent(0);
  const int ny = state[0].get().extent(1);
  const std::size_t count = state[0].get().size();
  int failure = 0;
  if (count > 0) {
    const std::size_t unx = static_cast<std::size_t>(nx);
    const std::size_t uny = static_cast<std::size_t>(ny);
    std::array<RealView<Exec>, kFields> state_views;
    std::array<RealView<Exec>, kMaxSlabs> gradient_views;
    std::array<RealView<Exec>, kMaxSlabs> flux_views;
    const CellPointers<kFields> inputs =
        pore_input_pointers<Exec>(state, state_views);
    const FluxPointers<kMaxSlabs> pointers =
        pore_flux_pointers<Exec>(grad, J, dim, thermal, gradient_views,
                                 flux_views);
    const Exec exec;
    // Failure codes in rho-primary mode: 2 for concentration/state errors, 1
    // for temperature-flux errors, so Kokkos::Max preserves the Host order
    // (concentration loop before temperature loop).
    Kokkos::parallel_reduce(
        "alouette_pore_migration_flux", RangePolicy<Exec>(exec, 0, count),
        KOKKOS_LAMBDA(std::size_t idx, int& bad) {
          const double phi = inputs.state[0][idx];
          const double T = inputs.state[1][idx];
          const double field_2 = inputs.state[2][idx];
          if (!Kokkos::isfinite(phi) || !Kokkos::isfinite(T) ||
              !Kokkos::isfinite(field_2)) {
            bad = potential ? 1 : 2;
            return;
          }
          const int local_j = static_cast<int>((idx / unx) % uny);
          const double T_cell =
              affine ? affine_theta(grad_G, origin_y, geom_dy, geom_ly,
                                    local_y0, T, local_j)
                     : T;
          if (!(T > 0.0) || !Kokkos::isfinite(T_cell) || !(T_cell > 0.0)) {
            bad = potential ? 1 : 2;
            return;
          }
          const ThermalPoint tp = evaluate_thermal_point(law.params, T_cell);
          if (potential) {
            const CellThermo thermo =
                evaluate_cell_thermo_potential(law.params, tp, phi, field_2);
            const double capacity = T_cell * thermo.chi;
            const double diffusivity = thermo.potential_mobility / capacity;
            if (!(capacity > 0.0) || !Kokkos::isfinite(capacity) ||
                !Kokkos::isfinite(diffusivity)) {
              bad = 1;
              return;
            }
            for (int axis = 0; axis < 2; ++axis) {
              const std::size_t slot =
                  static_cast<std::size_t>(2 * dim + axis);
              const double flux_value =
                  diffusivity * pointers.gradient[slot][idx];
              if (!Kokkos::isfinite(flux_value)) {
                bad = 1;
                return;
              }
              pointers.flux[slot][idx] = flux_value;
            }
            return;
          }

          const CellThermo thermo =
              evaluate_cell_thermo(law.params, tp, phi, field_2);
          const double mobility = thermo.potential_mobility;
          const double d_rho = thermo.dpsi_drho;
          const double d_phi = thermo.dpsi_dphi;
          const double d_T = thermo.dpsi_dT;
          for (int axis = 0; axis < dim; ++axis) {
            const std::size_t slot = static_cast<std::size_t>(2 * dim + axis);
            // grad Theta = grad T + E. The affine branch is kept OUT of the
            // free path so the E = 0 flux stays byte-identical (a `+ 0.0`
            // would flip a -0.0 gradient's sign).
            double grad_theta =
                pointers.gradient[static_cast<std::size_t>(dim + axis)][idx];
            if (affine && axis == 1) {
              grad_theta -= grad_G;
            }
            const double value =
                mobility *
                (d_rho * pointers.gradient[slot][idx] +
                 d_phi * pointers.gradient[static_cast<std::size_t>(axis)][idx] +
                 d_T * grad_theta);
            if (!Kokkos::isfinite(value)) {
              bad = 2;
              return;
            }
            pointers.flux[slot][idx] = value;
          }
          if (thermal) {
            const double kcond = law.conductivity_from_p(thermo.p);
            const double cp = law.heat_capacity_from_p(thermo.p);
            for (int axis = 0; axis < dim; ++axis) {
              double grad_t_axis =
                  pointers.gradient[static_cast<std::size_t>(dim + axis)][idx];
              if (affine && axis == 1) {
                grad_t_axis -= grad_G;
              }
              const double j_t = kcond * grad_t_axis / cp;
              if (!Kokkos::isfinite(j_t) || !Kokkos::isfinite(cp) ||
                  !Kokkos::isfinite(kcond)) {
                bad = 1;
                return;
              }
              pointers.flux[static_cast<std::size_t>(1 * dim + axis)][idx] = j_t;
            }
          }
        },
        Kokkos::Max<int>(failure));
    exec.fence();
  }
  // Only rho (and, transient, T) declare has_flux(); the phi slabs keep
  // the zeros the integrator gave them and are never read, so they are left
  // untouched.
  for (int axis = 0; axis < dim; ++axis) {
    if (thermal) {
      FieldAccess::mark_written<Exec>(
          J[static_cast<std::size_t>(1 * dim + axis)].get());
    }
    FieldAccess::mark_written<Exec>(
        J[static_cast<std::size_t>(2 * dim + axis)].get());
  }
  if constexpr (Collective) {
    const char* what =
        potential ? "the potential-primary flux"
                  : (failure == 1 ? "the temperature flux"
                                  : "the concentration flux");
    const std::string refusal = core::collective_failure(
        failure <= 0,
        std::string("pore-migration: a cell was refused by the pointwise "
                    "kernel (") +
            what + ")",
        mpi_comm);
    if (!refusal.empty()) {
      throw std::runtime_error(refusal);
    }
  } else {
    if (failure > 0) {
      throw std::runtime_error(
          "CUDA PoreMigration: the flux refused a cell (non-finite state or "
          "flux, or a non-positive temperature)");
    }
  }
}

#ifdef ALOUETTE_HAVE_GPU
/**
 * \brief Evaluate device spectral linear and nonlinear symbols for `PoreMigration`.
 * \param c  Immutable model context.
 * \param a  Field index (`0..2`).
 * \param k2 Device resident squared wavenumber field.
 * \param l  Output linear symbol field.
 * \param n  Output nonlinear symbol field.
 */
void pore_symbols_device(const Context& c, int a, const Field<double>& k2,
                         DeviceThermodynamics::ComplexField& l,
                         DeviceThermodynamics::ComplexField& n) {
  if (a < 0 || a > 2) {
    throw std::out_of_range("CUDA PoreMigration: symbol field index");
  }
  if (&l == &n || l.shape3() != k2.shape3() || n.shape3() != k2.shape3()) {
    throw std::invalid_argument(
        "CUDA PoreMigration: incompatible symbol fields");
  }
  FieldAccess::check<DeviceExec>(k2);
  FieldAccess::check<DeviceExec>(l);
  FieldAccess::check<DeviceExec>(n);
  // Precompute the scalar rates on the Host; the kernel captures only
  // values, never a reference to the Context.
  const double mobility = c.law.params.mobility;
  const double gradient = c.law.lambda();
  const double reference = c.reference_diffusivity_rho;
  const double reference_T = c.reference_diffusivity_T;
  const bool thermal = c.thermal;
  const std::size_t count = k2.size();
  if (count > 0) {
    const ConstRealView<DeviceExec> squared =
        FieldAccess::view<DeviceExec>(k2, true);
    const auto linear = FieldAccess::complex_span<DeviceExec>(l, false);
    const auto nonlinear = FieldAccess::complex_span<DeviceExec>(n, false);
    const DeviceExec exec;
    Kokkos::parallel_for(
        "alouette_cuda_pore_migration_symbols",
        RangePolicy<DeviceExec>(exec, 0, count), KOKKOS_LAMBDA(std::size_t i) {
          const double k = squared(i);
          double s = 0.0;
          if (a == 0) {
            s = -mobility * gradient * k;
          } else if (a == 1) {
            s = thermal ? -reference_T * k : 0.0;
          } else if (a == 2) {
            s = -reference * k;
          }
          linear.store(i, Kokkos::complex<double>(s, 0.0));
          nonlinear.store(i, Kokkos::complex<double>(1.0, 0.0));
        });
    exec.fence();
  }
  FieldAccess::mark_written<DeviceExec>(l);
  FieldAccess::mark_written<DeviceExec>(n);
}
#endif

}  // namespace

#ifdef ALOUETTE_HAVE_GPU
std::optional<DeviceThermodynamics> device_pore_migration(const Model& model) {
  if (typeid(model) != typeid(PoreMigration)) return std::nullopt;
  const auto& pore = static_cast<const PoreMigration&>(model);
  const auto& q = pore.params();
  if (q.evolve_potential &&
      (q.evolve_temperature || q.imposed_gradient != 0.0 || q.q_order != 5)) {
    throw std::invalid_argument(
        "CUDA PoreMigration: evolve_potential implements the 2D "
        "frozen-periodic-temperature, q_order=5 case only: it requires "
        "evolve_temperature = false, imposed_gradient = 0 and q_order = 5");
  }
  const bool affine = q.evolve_temperature && q.imposed_gradient != 0.0;
  if (q.imposed_gradient != 0.0 && !q.evolve_temperature) {
    throw std::invalid_argument(
        "CUDA PoreMigration: imposed_gradient requires evolve_temperature");
  }
  if (affine && !pore.has_geometry()) {
    throw std::invalid_argument(
        "CUDA PoreMigration: the affine held-gradient mode requires "
        "PoreMigration::set_geometry");
  }
  const int expected_nonconserved = q.evolve_potential ? 3 : 2;
  if (pore.n_fields() != static_cast<int>(kFields) ||
      pore.n_nonconserved() != expected_nonconserved) {
    throw std::invalid_argument(
        "CUDA PoreMigration: unexpected field layout for phi/T/(rho or psi)");
  }

  auto owned = std::make_shared<Context>(context_from(pore));
  if (owned->thermal && !std::isfinite(owned->reference_diffusivity_T)) {
    throw std::invalid_argument(
        "CUDA PoreMigration: the temperature equation's reference diffusivity "
        "is not finite");
  }

  const std::shared_ptr<const void> parameters = owned;
  const std::span<const double> kappa{owned->kappa.data(), kFields};
  const std::span<const double> stabilization{owned->stabilization.data(),
                                              kFields};
  return DeviceThermodynamics{
      expected_nonconserved,
      kappa,
      stabilization,
      parameters,
      [](const void* context, int a, const Field<double>& k2,
         DeviceThermodynamics::ComplexField& l,
         DeviceThermodynamics::ComplexField& n) {
        pore_symbols_device(*static_cast<const Context*>(context), a, k2, l, n);
      },
      nullptr,  // the model declares needs_gradients(), so density3 is used
      [](const void* context, const ConstFields& state, Field<double>& out) {
        pore_bulk_impl<DeviceExec, false>(
            static_cast<const Context*>(context)->law, state, out);
      },
      nullptr,  // no manufactured source
      [](const void* context, const std::string& name, const ConstFields& state,
         Field<double>& out) {
        const auto& c = *static_cast<const Context*>(context);
        const int kind = parse_derived_kind(name, c.affine);
        if (kind < 0) return false;
        pore_derived_impl<DeviceExec, false>(c, kind, state, out, nullptr);
        return true;
      },
      [](const void* context, const ConstFields& state, const ConstFields& grad,
         const ConstFields& lap, const Fields& out) {
        pore_density_impl<DeviceExec, false>(
            *static_cast<const Context*>(context), state, 0, grad, lap, out,
            nullptr);
      },
      [](const void* context, const ConstFields& state, const ConstFields& grad,
         Fields& J) {
        pore_flux_impl<DeviceExec, false>(
            *static_cast<const Context*>(context), state, 0, grad, J, nullptr);
      },
      true};
}
#endif

}  // namespace detail

void PoreMigration::linear_symbol(int field, const SpectralGrid2D& grid,
                                  Field<std::complex<double>>& L) const {
  const double l_phi = -p_.mobility * lambda();
  const double d_ref = reference_diffusivity_rho();
  const double a_t =
      p_.evolve_temperature ? reference_diffusivity_T() : 0.0;
  // Finite PARAMETERS can still produce a non-finite A_T (a subnormal capacity
  // divides to infinity). The symbol is built from A_T, so the refusal is here,
  // before any mode is written: every rank computes the same parameter-level
  // value, so every rank refuses identically.
  if (p_.evolve_temperature && !std::isfinite(a_t)) {
    throw std::invalid_argument(
        "PoreMigration::linear_symbol: the temperature equation's reference "
        "diffusivity is not finite (check reference_diffusivity_T and the "
        "heat capacities)");
  }
  Runtime::for_each_3d(L.extent(0), L.extent(1), L.extent(2),
                       [&](Index3D ijk) {
                         const double k2 = grid.ksq(ijk.i, ijk.j, ijk.k);
                         double s = 0.0;
                         switch (field) {
                           case 0:
                             // M lambda lap phi, the implicit half of the
                             // Allen-Cahn transport.
                             s = l_phi * k2;
                             break;
                           case 1:
                             // The reference half of the conduction's
                             // div(k(phi)(grad T + E)); the correction and the
                             // flux divergence are explicit. A frozen
                             // temperature has no dynamics at all.
                             s = p_.evolve_temperature ? -a_t * k2 : 0.0;
                             break;
                           case 2:
                             // The reference half of div(M_psi grad psi); the
                             // correction is in the pointwise density and in
                             // the flux.
                             s = -d_ref * k2;
                             break;
                           default:
                             s = 0.0;
                             break;
                         }
                         L.host(ijk.i, ijk.j, ijk.k) =
                             std::complex<double>(s, 0.0);
                       });
}

void PoreMigration::nonlinear_symbol(int field, const SpectralGrid2D&,
                                     Field<std::complex<double>>& P) const {
  // Every field carries its whole explicit term as a pointwise density: the
  // variable-coefficient transport has become local (the flux hook) and the
  // rest was local already.
  (void)field;
  Runtime::for_each_3d(P.extent(0), P.extent(1), P.extent(2),
                       [&](Index3D ijk) {
                         P.host(ijk.i, ijk.j, ijk.k) =
                             std::complex<double>(1.0, 0.0);
                       });
}

void PoreMigration::bulk_density(const ConstFields& u,
                                 Field<double>& out) const {
  require_fields(u, "bulk_density");
  detail::pore_bulk_impl<detail::HostExec, true>(detail::PoreConstitutive{p_},
                                                 u, out);
}

void PoreMigration::explicit_rhs(const ConstFields& u,
                                 const Fields& N) const {
  (void)u;
  (void)N;
  throw std::logic_error(
      "PoreMigration: the framework called the derivative-free explicit_rhs, "
      "but needs_gradients() is true");
}

void PoreMigration::explicit_rhs(const ConstFields& u, const FieldDerivatives& d,
                                 const Fields& N) const {
  require_fields(u, "explicit_rhs");
  if (p_.evolve_potential) {
    potential_rhs(u, d, N);
    return;
  }
  const int ny = N[0].get().extent(1);
  const int nz = N[0].get().extent(2);
  // The affine preconditions, coordinated before the loop:
  // a 3D GLOBAL grid is refused even when this rank holds a single plane,
  // a local nz > 1 the same way, a missing layout and a layout whose extent
  // disagrees with this rank's field likewise.
  require_affine_kernel(ny, nz, d.dim, "the explicit right-hand side");
  detail::pore_density_impl<detail::HostExec, true>(
      detail::context_from(*this), u, d.dim, d.grad, d.lap, N, guard_comm());
}

void PoreMigration::flux_density(const ConstFields& u,
                                 const FieldDerivatives& d, Fields& J) const {
  require_fields(u, "flux_density");
  if (p_.evolve_potential) {
    potential_flux(u, d, J);
    return;
  }
  const int dim = d.dim;
  if (dim < 1 || dim > 3) {
    throw std::invalid_argument(
        "PoreMigration::flux_density: the derivative view must carry 1 to 3 "
        "axes");
  }
  if (J.size() !=
      static_cast<std::size_t>(n_fields()) * static_cast<std::size_t>(dim)) {
    throw std::invalid_argument(
        "PoreMigration::flux_density: expected " +
        std::to_string(n_fields() * dim) + " flux slabs, got " +
        std::to_string(J.size()));
  }

  const int ny = J[static_cast<std::size_t>(2 * dim)].get().extent(1);
  const int nz = J[static_cast<std::size_t>(2 * dim)].get().extent(2);
  require_affine_kernel(ny, nz, dim, "the flux density");
  detail::pore_flux_impl<detail::HostExec, true>(
      detail::context_from(*this), u, dim, d.grad, J, guard_comm());
}

void PoreMigration::potential_rhs(const ConstFields& u,
                                  const FieldDerivatives& d,
                                  const Fields& N) const {
  const std::string refusal = core::collective_failure(
      d.dim == 2 && u[0].get().extent(2) == 1 &&
          N.size() == static_cast<std::size_t>(n_fields()),
      "potential-primary pore migration requires 2D and one density slab per "
      "field",
      guard_comm());
  if (!refusal.empty()) {
    throw std::runtime_error(refusal);
  }
  detail::pore_density_impl<detail::HostExec, true>(
      detail::context_from(*this), u, d.dim, d.grad, d.lap, N, guard_comm());
}

void PoreMigration::potential_flux(const ConstFields& u,
                                   const FieldDerivatives& d,
                                   Fields& J) const {
  const std::string refusal = core::collective_failure(
      d.dim == 2 && u[0].get().extent(2) == 1 &&
          J.size() == static_cast<std::size_t>(n_fields()) * d.dim,
      "potential-primary pore migration requires 2D and one flux slab per "
      "field and axis",
      guard_comm());
  if (!refusal.empty()) {
    throw std::runtime_error(refusal);
  }
  detail::pore_flux_impl<detail::HostExec, true>(
      detail::context_from(*this), u, d.dim, d.grad, J, guard_comm());
}

bool PoreMigration::derived_field(const std::string& name, const ConstFields& u,
                                  Field<double>& out) const {
  const bool affine = affine_mode();
  const int kind = detail::parse_derived_kind(name, affine);
  if (kind < 0) {
    return false;
  }
  require_fields(u, "derived_field");
  if (affine) {
    require_affine_kernel(out.extent(1), out.extent(2), 2, "derived_field");
  }
  detail::pore_derived_impl<detail::HostExec, true>(
      detail::context_from(*this), kind, u, out, guard_comm());
  return true;
}

}  // namespace alouette
