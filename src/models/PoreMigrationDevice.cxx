// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PoreMigrationDevice.cxx
 * \brief Portable Kokkos device hooks for periodic PoreMigration.
 * \author Tommaso Barani
 */
#include "DeviceThermodynamics.h"

#include "alouette/models/PoreMigration.h"
#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"
#include "PoreConstitutive.h"

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>

#include <Kokkos_Core.hpp>

namespace alouette::detail {
namespace {

using Range = RangePolicy<DeviceExec>;
using DeviceView = RealView<DeviceExec>;

/// The field layout: phi, periodic T and (rho or psi).
inline constexpr std::size_t kFields = 3;
/// The largest field-by-axis derivative set (3 fields, 3 axes).
inline constexpr std::size_t kMaxSlabs = kFields * 3;

/**
 * \brief One cell's requested derived field, by name.
 *
 * The values match the Host `PoreMigration::derived_field` branches; "Theta"
 * is available only in affine mode.
 */
enum DerivedKind : int {
  kPsi = 0,
  kMu = 1,
  kTemperature = 2,
  kRhoEq = 3,
  kChi = 4,
  kMobility = 5,
  kRho = 6,
  kTheta = 7
};

/**
 * \brief Evaluate one derived field.
 * \param law Device constitutive algebra.
 * \param kind Requested kind.
 * \param potential Whether field 2 is potential `psi` rather than `rho`.
 * \param phi Order parameter.
 * \param field_2 Conserved concentration `rho` or potential `psi`.
 * \param T Temperature [K], selected by the caller for the requested field.
 * \return The derived value, exactly as the Host branch computes it.
 */
KOKKOS_INLINE_FUNCTION double derived_value(const PoreConstitutive& law,
                                            int kind, bool potential,
                                            double phi, double field_2,
                                            double T) {
  switch (kind) {
    case kPsi:
      return potential ? field_2 : law.psi_of(phi, field_2, T);
    case kMu:
      return T * (potential ? field_2 : law.psi_of(phi, field_2, T));
    case kTemperature:
      return T;
    case kRhoEq:
      return law.rho_eq(phi, T);
    case kChi:
      return law.susceptibility(phi, T);
    case kMobility:
      return law.potential_mobility(phi, T);
    case kTheta:
      // Only meaningful in the affine mode, where T is Theta; the caller
      // (the derived hook) only selects this kind when affine is set.
      return T;
    default:
      return potential ? law.rho_of(phi, field_2, T) : field_2;
  }
}

/**
 * \brief The immutable state one companion owns.
 *
 * `reference_diffusivity_rho` is resolved from the Host model's own accessor,
 * so the sentinel rule (`< 0` means `0.5 xi D_v`) stays in one place. `kappa`
 * and `stabilization` back the hook table's spans and must outlive it. Every
 * launcher copies the POD fields it needs into its kernel by value.
 */
struct Context {
  PoreConstitutive law;          ///< Pointwise algebra and parameters.
  double reference_diffusivity_rho;  ///< Resolved D_ref of the concentration.
  double reference_diffusivity_T;    ///< Resolved A_T of the temperature.
  bool thermal;                      ///< evolve_temperature, resolved once.
  bool potential{};                  ///< evolve_potential, resolved once.
  /// Affine held-gradient mode (2D only): the physical temperature is
  /// Theta = T - G (y - Ly/2) with y from the caller-owned geometry. The
  /// partition-dependent local_y0 is baked in per rank at construction.
  bool affine{};
  double imposed_gradient{};
  double origin_y{};
  double dy{};
  double ly{};
  int local_y0{};
  int layout_ny{};
  std::array<double, kFields> kappa{};          ///< Gradient coefficients.
  std::array<double, kFields> stabilization{};  ///< Stabilization coefficients.
};

/**
 * \brief The physical temperature at a cell, Host affine_temperature verbatim.
 * \param G Imposed mean gradient.
 * \param origin_y Global y origin of the layout.
 * \param dy Cell height.
 * \param ly Global length in y.
 * \param local_y0 This rank's first global row.
 * \param T_periodic The evolved periodic temperature field value.
 * \param local_j This cell's local y index.
 * \return Theta = T - G (origin_y + (local_y0 + local_j) dy - Ly/2).
 */
KOKKOS_INLINE_FUNCTION double affine_theta(double G, double origin_y, double dy,
                                           double ly, int local_y0,
                                           double T_periodic, int local_j) {
  const double y = origin_y +
                   static_cast<double>(local_y0 + local_j) * dy;
  return T_periodic - G * (y - 0.5 * ly);
}
static_assert(std::is_trivially_copyable_v<PoreConstitutive>,
              "the device constitutive helper must remain trivially copyable");

/// The raw resident state pointers one launcher reads, by value.
struct CellPointers {
  const double* state[kFields]{};
};
static_assert(std::is_trivially_copyable_v<CellPointers>);

/// The raw resident output pointers one launcher writes, by value.
struct WritePointers {
  double* values[kFields]{};
};
static_assert(std::is_trivially_copyable_v<WritePointers>);

/// The raw resident gradient and flux pointers one flux launch reads/writes.
struct FluxPointers {
  const double* gradient[kMaxSlabs]{};  ///< Field-major: field a, axis c.
  double* flux[kMaxSlabs]{};            ///< Field-major: field a, axis c.
};

/// The raw resident gradient pointers a density launch reads.
///
/// A POD of raw pointers, NOT a std::array of Views: a std::array<Kokkos::View>
/// captured by value in a device lambda read back as zeros on sm_70 (the same
/// failure class as the std::vector capture fixed for the flux hooks), which
/// silently zeroed the gradient-dependent density terms.
struct GradPointers {
  const double* gradient[kMaxSlabs]{};  ///< Field-major: field a, axis c.
};
static_assert(std::is_trivially_copyable_v<FluxPointers>);

}  // namespace

/// Periodic PoreMigration launchers with private FieldOps access.
struct PoreHooks {
  /**
   * \brief Construct one companion with its own immutable parameter storage.
   *
   * The companion supports frozen and evolving periodic temperature,
   * the 2D affine held-gradient mode with a supplied layout, and the
   * 2D frozen-temperature potential-primary mode.
   *
   * \param model CPU model to match.
   * \return Hooks for the exact PoreMigration type, or no match.
   * \throws std::invalid_argument For incompatible potential-primary or affine
   *         settings, or an unexpected field layout.
   */
  static std::optional<DeviceThermodynamics> build(const Model& model);

 private:
  /// Validate the phi/T/rho state, its residency and its shape.
  static void require_state(const ConstFields& state, const char* what);
  /// Validate one writable output against the read state.
  static void require_output(Field<double>& out, const ConstFields& state,
                             const char* what);
  /// Validate the density outputs, the derivative layout and aliasing.
  static void require_density(const Fields& out, const ConstFields& state,
                              const ConstFields& grad, const ConstFields& lap,
                              const char* what);
  /// Validate the READ derivative set of a flux call.
  static void require_derivatives(const ConstFields& state,
                                  const ConstFields& grad, std::size_t& dim,
                                  const char* what);
  /// Validate the full flux slab set, its layout, residency and aliasing.
  static void require_flux(const Fields& flux, const ConstFields& state,
                           const ConstFields& grad, bool evolve_temperature,
                           const char* what);
  /// Acquire the resident views that keep the state alive during the launch.
  static CellPointers input_pointers(
      const ConstFields& state, std::array<DeviceView, kFields>& views);
  /// Acquire the resident views that carry the outputs during a launch.
  static WritePointers output_pointers(
      const Fields& out, std::array<DeviceView, kFields>& views);
  /// Acquire the resident views behind one flux launch's pointers.
  static FluxPointers flux_pointers(
      const ConstFields& grad, const Fields& flux,
      std::array<DeviceView, kMaxSlabs>& gradient_views,
      std::array<DeviceView, kMaxSlabs>& flux_views);
  /// Acquire the resident gradient pointers a density launch reads.
  static GradPointers gradient_pointers(
      const ConstFields& grad, std::array<DeviceView, kMaxSlabs>& views);
};

void PoreHooks::require_state(const ConstFields& state, const char* what) {
  if (state.size() != kFields)
    throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                " expects exactly the phi/T/rho fields");
  const auto shape = state[0].get().shape3();
  for (const auto& field : state) {
    FieldAccess::check<DeviceExec>(field.get());
    if (field.get().shape3() != shape)
      throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                  " received mismatched field shapes");
  }
}

void PoreHooks::require_output(Field<double>& out, const ConstFields& state,
                               const char* what) {
  FieldAccess::check<DeviceExec>(out);
  if (out.shape3() != state[0].get().shape3())
    throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                " output shape");
  for (const auto& field : state)
    if (&field.get() == &out)
      throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                  " output aliases an input");
}

void PoreHooks::require_density(const Fields& out, const ConstFields& state,
                                const ConstFields& grad, const ConstFields& lap,
                                const char* what) {
  require_state(state, what);
  if (out.size() != state.size())
    throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                " expects one output per field");
  if (grad.size() % state.size() != 0)
    throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                " expects one gradient per field and axis");
  const std::size_t dim = grad.size() / state.size();
  if (dim != 2 && dim != 3)
    throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                " expects 2D or 3D derivatives");
  if (lap.size() != state.size())
    throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                " expects one Laplacian per field");
  const auto shape = state[0].get().shape3();
  for (const auto& field : grad) {
    FieldAccess::check<DeviceExec>(field.get());
    if (field.get().shape3() != shape)
      throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                  " received a gradient field of another shape");
  }
  for (const auto& field : lap) {
    FieldAccess::check<DeviceExec>(field.get());
    if (field.get().shape3() != shape)
      throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                  " received a Laplacian of another shape");
  }
  for (std::size_t a = 0; a < out.size(); ++a) {
    Field<double>& field = out[a].get();
    FieldAccess::check<DeviceExec>(field);
    if (field.shape3() != shape)
      throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                  " output shape");
    for (const auto& input : state)
      if (&input.get() == &field)
        throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                    " output aliases the state");
    for (const auto& input : grad)
      if (&input.get() == &field)
        throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                    " output aliases a gradient");
    for (const auto& input : lap)
      if (&input.get() == &field)
        throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                    " output aliases a Laplacian");
    for (std::size_t b = 0; b < a; ++b)
      if (&out[b].get() == &field)
        throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                    " outputs alias one another");
  }
}

void PoreHooks::require_flux(const Fields& flux, const ConstFields& state,
                             const ConstFields& grad, bool evolve_temperature,
                             const char* what) {
  require_state(state, what);
  // The flux contract is the FULL `n_fields * dim` set, indexed `a * dim + c`
  // (Model::flux_density), so the count fixes the dimension: a set matching
  // neither 2D nor 3D was built for another slab and is refused rather than
  // misinterpreted.
  if (flux.size() != grad.size() || grad.size() % kFields != 0)
    throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                " expects one flux and one gradient per field "
                                "and axis");
  const std::size_t dim = grad.size() / kFields;
  if (dim != 2 && dim != 3)
    throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                " expects 2D or 3D derivatives");
  const auto shape = state[0].get().shape3();
  for (const auto& field : grad) {
    FieldAccess::check<DeviceExec>(field.get());
    if (field.get().shape3() != shape)
      throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                  " received a gradient field of another shape");
  }
  constexpr std::array<int, 3> empty_shape{0, 0, 0};
  for (std::size_t a = 0; a < flux.size(); ++a) {
    Field<double>& field = flux[a].get();
    FieldAccess::check<DeviceExec>(field);
    const std::size_t field_idx = a / dim;
    const bool required =
        field_idx == 2 || (field_idx == 1 && evolve_temperature);
    if (required ? (field.shape3() != shape)
                 : (field.shape3() != shape && field.shape3() != empty_shape))
      throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                  " output shape");
    for (const auto& input : state)
      if (&input.get() == &field)
        throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                    " output aliases the state");
    for (const auto& input : grad)
      if (&input.get() == &field)
        throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                    " output aliases a gradient");
    for (std::size_t b = 0; b < a; ++b)
      if (&flux[b].get() == &field)
        throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                    " outputs alias one another");
  }
}

CellPointers PoreHooks::input_pointers(
    const ConstFields& state, std::array<DeviceView, kFields>& views) {
  CellPointers pointers{};
  for (std::size_t a = 0; a < state.size(); ++a) {
    views[a] = FieldAccess::view<DeviceExec>(state[a].get(), true);
    pointers.state[a] = views[a].data();
  }
  return pointers;
}

WritePointers PoreHooks::output_pointers(
    const Fields& out, std::array<DeviceView, kFields>& views) {
  WritePointers pointers{};
  for (std::size_t a = 0; a < out.size(); ++a) {
    views[a] = FieldAccess::view<DeviceExec>(out[a].get(), false);
    pointers.values[a] = views[a].data();
  }
  return pointers;
}

GradPointers PoreHooks::gradient_pointers(
    const ConstFields& grad, std::array<DeviceView, kMaxSlabs>& views) {
  GradPointers pointers{};
  for (std::size_t a = 0; a < grad.size(); ++a) {
    views[a] = FieldAccess::view<DeviceExec>(grad[a].get(), true);
    pointers.gradient[a] = views[a].data();
  }
  return pointers;
}

FluxPointers PoreHooks::flux_pointers(
    const ConstFields& grad, const Fields& flux,
    std::array<DeviceView, kMaxSlabs>& gradient_views,
    std::array<DeviceView, kMaxSlabs>& flux_views) {
  FluxPointers pointers{};
  for (std::size_t a = 0; a < grad.size(); ++a) {
    gradient_views[a] = FieldAccess::view<DeviceExec>(grad[a].get(), true);
    pointers.gradient[a] = gradient_views[a].data();
  }
  for (std::size_t a = 0; a < flux.size(); ++a) {
    if (flux[a].get().size() == 0) continue;
    flux_views[a] = FieldAccess::view<DeviceExec>(flux[a].get(), false);
    pointers.flux[a] = flux_views[a].data();
  }
  return pointers;
}

std::optional<DeviceThermodynamics> PoreHooks::build(const Model& model) {
  if (typeid(model) != typeid(PoreMigration)) return std::nullopt;
  const auto& pore = static_cast<const PoreMigration&>(model);
  const auto& q = pore.params();
  if (q.evolve_potential &&
      (q.evolve_temperature || q.imposed_gradient != 0.0 || q.q_order != 5))
    throw std::invalid_argument(
        "CUDA PoreMigration: evolve_potential implements the 2D "
        "frozen-periodic-temperature, q_order=5 case only: it requires "
        "evolve_temperature = false, imposed_gradient = 0 and q_order = 5");
  const bool affine = q.evolve_temperature && q.imposed_gradient != 0.0;
  if (q.imposed_gradient != 0.0 && !q.evolve_temperature)
    throw std::invalid_argument(
        "CUDA PoreMigration: imposed_gradient requires evolve_temperature");
  if (affine && !pore.has_geometry())
    throw std::invalid_argument(
        "CUDA PoreMigration: the affine held-gradient mode requires "
        "PoreMigration::set_geometry");
  const int expected_nonconserved = q.evolve_potential ? 3 : 2;
  if (pore.n_fields() != static_cast<int>(kFields) ||
      pore.n_nonconserved() != expected_nonconserved)
    throw std::invalid_argument(
        "CUDA PoreMigration: unexpected field layout for phi/T/(rho or psi)");

  auto owned = std::make_shared<Context>();
  owned->law.params = q;
  // Resolve the reference diffusivity through the Host accessor: the raw
  // parameter is a sentinel (negative means "use 0.5 xi D_v"), not a value.
  owned->reference_diffusivity_rho = pore.reference_diffusivity_rho();
  owned->reference_diffusivity_T = pore.reference_diffusivity_T();
  owned->thermal = q.evolve_temperature;
  owned->potential = q.evolve_potential;
  owned->affine = affine;
  if (affine) {
    // Copy this rank's immutable layout from the model.
    const auto& layout = pore.geometry();
    owned->imposed_gradient = q.imposed_gradient;
    owned->origin_y = layout.origin_y;
    owned->dy = layout.dy;
    owned->ly = layout.ly;
    owned->local_y0 = layout.local_y0;
    owned->layout_ny = layout.ny;
  }
  if (owned->thermal && !std::isfinite(owned->reference_diffusivity_T))
    throw std::invalid_argument(
        "CUDA PoreMigration: the temperature equation's reference diffusivity "
        "is not finite");
  for (int a = 0; a < static_cast<int>(kFields); ++a) {
    const auto slot = static_cast<std::size_t>(a);
    owned->kappa[slot] = pore.gradient_coeff(a);
    owned->stabilization[slot] = pore.stabilization(a);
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
         CudaThermodynamics::ComplexField& l, CudaThermodynamics::ComplexField& n) {
        if (a < 0 || a > 2)
          throw std::out_of_range("CUDA PoreMigration: symbol field index");
        if (&l == &n || l.shape3() != k2.shape3() || n.shape3() != k2.shape3())
          throw std::invalid_argument(
              "CUDA PoreMigration: incompatible symbol fields");
        FieldAccess::check<DeviceExec>(k2);
        FieldAccess::check<DeviceExec>(l);
        FieldAccess::check<DeviceExec>(n);
        const auto& c = *static_cast<const Context*>(context);
        // Precompute the scalar rates on the Host; the kernel captures only
        // values, never a reference to the Context.
        const double mobility = c.law.params.mobility;
        const double gradient = c.law.lambda();
        const double reference = c.reference_diffusivity_rho;
        const double reference_T = c.reference_diffusivity_T;
        const bool thermal = c.thermal;
        const ConstRealView<DeviceExec> squared = FieldAccess::view<DeviceExec>(k2, true);
        const auto linear = FieldAccess::view<DeviceExec>(l, false);
        const auto nonlinear = FieldAccess::view<DeviceExec>(n, false);
        const DeviceExec exec;
        Kokkos::parallel_for("alouette_cuda_pore_migration_symbols",
                             Range(exec, 0, k2.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          const double k = squared(i);
          // L = {-M lambda k^2, -A_T k^2 (transient only), -D_ref k^2};
          // a frozen temperature has no dynamics, and every explicit term is
          // pointwise, so P = 1.
          double s = 0.0;
          if (a == 0) {
            s = -mobility * gradient * k;
          } else if (a == 1) {
            s = thermal ? -reference_T * k : 0.0;
          } else if (a == 2) {
            s = -reference * k;
          }
          linear(i) = Kokkos::complex<double>(s, 0.0);
          nonlinear(i) = Kokkos::complex<double>(1.0, 0.0);
        });
        exec.fence();
        FieldAccess::mark_written<DeviceExec>(l);
        FieldAccess::mark_written<DeviceExec>(n);
      },
      nullptr,  // the model declares needs_gradients(), so density3 is used
      [](const void* context, const ConstFields& state, Field<double>& out) {
        const auto& c = *static_cast<const Context*>(context);
        const PoreConstitutive law = c.law;
        require_state(state, "the bulk density");
        require_output(out, state, "the bulk density");
        std::array<DeviceView, kFields> state_views;
        const CellPointers inputs = input_pointers(state, state_views);
        const auto bulk = FieldAccess::view<DeviceExec>(out, false);
        const std::size_t count = out.size();
        const DeviceExec exec;
        int failure = 0;
        Kokkos::parallel_reduce(
            "alouette_cuda_pore_migration_bulk", Range(exec, 0, count),
            KOKKOS_LAMBDA(std::size_t i, int& bad) {
          const double value = law.double_well(inputs.state[0][i]);
          if (!Kokkos::isfinite(value)) {
            bad = 1;
            return;
          }
          bulk(i) = value;
        },
            Kokkos::Max<int>(failure));
        exec.fence();
        FieldAccess::mark_written<DeviceExec>(out);
        if (failure > 0)
          throw std::runtime_error(
              "CUDA PoreMigration: the bulk density refused a cell (non-finite "
              "value)");
      },
      nullptr,  // no manufactured source
      [](const void* context, const std::string& name, const ConstFields& state,
         Field<double>& out) {
         // Match the Host's derived-field names.
        // "Theta" is refused with every unknown name: it spells a physical
        // temperature this companion cannot form (no held gradient), and a
        // second spelling of T would be a trap, not a convenience.
        int kind = -1;
        if (name == "psi") {
          kind = kPsi;
        } else if (name == "mu") {
          kind = kMu;
        } else if (name == "T") {
          kind = kTemperature;
        } else if (name == "rho_eq") {
          kind = kRhoEq;
        } else if (name == "chi") {
          kind = kChi;
        } else if (name == "M_psi") {
          kind = kMobility;
        } else if (name == "rho") {
          kind = kRho;
        } else if (name == "Theta") {
          kind = kTheta;
        } else {
          return false;
        }
        const auto& c = *static_cast<const Context*>(context);
        const PoreConstitutive law = c.law;
        const bool affine = c.affine;
        const bool potential = c.potential;
        // "Theta" is the affine mode's physical temperature; in the free mode
        // the field itself is T and the name is not answered (a second
        // spelling would be a trap, exactly as on the Host).
        if (kind == kTheta && !affine) return false;
        require_state(state, "a derived field");
        require_output(out, state, "a derived field");
        if (affine) {
          const auto shape = state[0].get().shape3();
          if (shape[2] > 1 || c.layout_ny != shape[1])
            throw std::runtime_error(
                "CUDA PoreMigration: the affine derived field needs a 2D slab "
                "whose y extent matches the layout");
        }
        const double grad_G = c.imposed_gradient;
        const double origin_y = c.origin_y;
        const double geom_dy = c.dy;
        const double geom_ly = c.ly;
        const int local_y0 = c.local_y0;
        const int nx = state[0].get().extent(0);
        const int ny = state[0].get().extent(1);
        std::array<DeviceView, kFields> state_views;
        const CellPointers inputs = input_pointers(state, state_views);
        const auto destination = FieldAccess::view<DeviceExec>(out, false);
        const std::size_t count = out.size();
        const DeviceExec exec;
        int failure = 0;
        Kokkos::parallel_reduce(
            "alouette_cuda_pore_migration_derived", Range(exec, 0, count),
            KOKKOS_LAMBDA(std::size_t i, int& bad) {
          const double phi = inputs.state[0][i];
          const double T = inputs.state[1][i];
          const double field_2 = inputs.state[2][i];
          // The free path evaluates the thermodynamics on the field itself,
          // the affine one on Theta; a non-finite state or a non-positive
          // temperature would return a plausible but meaningless number.
          const int local_j = static_cast<int>((i / static_cast<std::size_t>(nx)) %
                                               static_cast<std::size_t>(ny));
          const double T_cell =
              affine ? affine_theta(grad_G, origin_y, geom_dy, geom_ly,
                                    local_y0, T, local_j)
                     : T;
          if (!Kokkos::isfinite(phi) || !Kokkos::isfinite(T) ||
              !Kokkos::isfinite(field_2)) {
            bad = 1;
            return;
          }
          // The Host free density path does not validate T positivity here; the
          // affine and potential-primary paths require positive temperature.
          if ((affine || potential) &&
              (!(T > 0.0) || !Kokkos::isfinite(T_cell) || !(T_cell > 0.0))) {
            bad = 1;
            return;
          }
          // "T" is the evolved periodic field itself in BOTH modes; every
          // thermodynamic field uses Theta in the affine mode.
          const double value =
              derived_value(law, kind, potential, phi, field_2,
                            kind == kTemperature ? T : T_cell);
          if (!Kokkos::isfinite(value)) {
            bad = 1;
            return;
          }
          destination(i) = value;
        },
            Kokkos::Max<int>(failure));
        exec.fence();
        FieldAccess::mark_written<DeviceExec>(out);
        if (failure > 0)
          throw std::runtime_error(
              "CUDA PoreMigration: the derived field refused a cell (non-finite "
              "state or value, or a non-positive temperature)");
        return true;
      },
      [](const void* context, const ConstFields& state, const ConstFields& grad,
         const ConstFields& lap, const Fields& out) {
        const auto& c = *static_cast<const Context*>(context);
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
        const int layout_ny = c.layout_ny;
        require_density(out, state, grad, lap, "the density");
        const auto shape = state[0].get().shape3();
        const int dim = static_cast<int>(grad.size() / kFields);
        if (potential && (dim != 2 || shape[2] > 1))
          throw std::runtime_error(
              "Device PoreMigration: potential-primary pore migration requires 2D");
        // Host require_affine_kernel, per call: uniform verdicts, coordinated
        // by the solver's cuda_guard before the next collective.
        if (affine) {
          if (dim != 2)
            throw std::runtime_error(
                "CUDA PoreMigration: the affine held-gradient mode is 2D only "
                "(a 3D GLOBAL grid was found)");
          if (shape[2] > 1)
            throw std::runtime_error(
                "CUDA PoreMigration: the affine held-gradient mode is 2D only "
                "(a local nz > 1 was found)");
          if (layout_ny != shape[1])
            throw std::runtime_error(
                "CUDA PoreMigration: the layout.ny (" +
                std::to_string(layout_ny) + ") disagrees with this rank's local "
                "y extent (" + std::to_string(shape[1]) + ")");
        }
        const int nx = state[0].get().extent(0);
        const int ny = state[0].get().extent(1);
        // The gradients are validated for layout and residency; the transient
        // branch additionally reads grad phi and grad T, the frozen one only
        // the two Laplacians below.
        std::array<DeviceView, kFields> state_views;
        std::array<DeviceView, kFields> output_views;
        std::array<DeviceView, kMaxSlabs> gradient_views;
        const CellPointers inputs = input_pointers(state, state_views);
        const WritePointers outputs = output_pointers(out, output_views);
        // Raw pointers, not the view array: a std::array<View> captured by
        // value read as zeros on device (the std::vector capture bug class).
        const GradPointers gradients = gradient_pointers(grad, gradient_views);
        const auto lap_phi = FieldAccess::view<DeviceExec>(lap[0].get(), true);
        const auto lap_T = FieldAccess::view<DeviceExec>(lap[1].get(), true);
        const auto lap_rho = FieldAccess::view<DeviceExec>(lap[2].get(), true);
        const std::size_t count = state[0].get().size();
        const DeviceExec exec;
        int failure = 0;
        Kokkos::parallel_reduce(
            "alouette_cuda_pore_migration_density", Range(exec, 0, count),
            KOKKOS_LAMBDA(std::size_t i, int& bad) {
          const double phi = inputs.state[0][i];
          const double T = inputs.state[1][i];
          const double field_2 = inputs.state[2][i];
          if (!Kokkos::isfinite(phi) || !Kokkos::isfinite(T) ||
              !Kokkos::isfinite(field_2)) {
            bad = 1;
            return;
          }
          // The frozen/free path evaluates the thermodynamics on the field
          // itself; the affine path on Theta. Both temperatures must be
          // positive, exactly as on the Host.
          const int local_j = static_cast<int>((i / static_cast<std::size_t>(nx)) %
                                               static_cast<std::size_t>(ny));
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
                rate_phi + mobility * law.lambda() * lap_phi(i);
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
                      gradients.gradient[static_cast<std::size_t>(0 * dim + axis)][i] +
                  d_capacity_dT *
                      gradients.gradient[static_cast<std::size_t>(1 * dim + axis)][i];
              correction +=
                  thermo.potential_mobility / (capacity * capacity) *
                  grad_capacity *
                  gradients.gradient[static_cast<std::size_t>(2 * dim + axis)][i];
            }
            const double density_psi =
                -reference * lap_rho(i) + correction -
                latent / capacity * phi_rate;
            if (!Kokkos::isfinite(rate_phi) || !Kokkos::isfinite(phi_rate) ||
                !Kokkos::isfinite(density_psi)) {
              bad = 1;
              return;
            }
            outputs.values[0][i] = rate_phi;
            outputs.values[1][i] = 0.0;
            outputs.values[2][i] = density_psi;
            return;
          }
          // This is the Host explicit_rhs, term by term. Frozen branch:
          //   psi           = psi_of(phi, rho, T)
          //   rate_phi      = -M W' + M p' rho_s T (psi - psi_eq)
          //   rate_phi_full = rate_phi + M lambda lap phi
          //   N = {rate_phi, 0,
          //        -D_ref lap rho + (rho_phi - p' xi rho_s_tilde)
          //                          rate_phi_full}
          // Transient branch adds (Host lines 872-937): the latent source, the
          // two pointwise remainders of div(F)/c = div(F/c) + (F.grad c)/c^2,
          // and the (rho_T - theta_ref) d_t T coupling.
          const CellThermo thermo =
              evaluate_cell_thermo(law.params, tp, phi, field_2);
          const double rate_phi =
              -mobility * law.double_well_prime(phi) +
              mobility * law.interpolation_prime(phi) * law.params.rhos *
                  T_cell * (thermo.psi - tp.psi_eq);
          const double rate_phi_full =
              rate_phi + mobility * law.lambda() * lap_phi(i);
          const double latent_coeff =
              law.interpolation_prime(phi) *
              (law.params.xi * law.params.rhos_tilde);
          const double source_coeff = thermo.rho_phi - latent_coeff;
          double density_T = 0.0;
          double density_rho =
              -reference * lap_rho(i) + source_coeff * rate_phi_full;
          if (thermal) {
            const double cp = law.heat_capacity_from_p(thermo.p);
            const double kcond = law.conductivity_from_p(thermo.p);
            const double pp_clamped = thermo.pp;
            // The latent source keeps the UNCLAMPED p' (only the property
            // interpolations clamp, D-1's scope) and carries latent_scale =
            // xi * rhos_tilde WITHOUT its own p' factor (that lives in
            // latent_coeff, used by the concentration source below).
            const double latent =
                law.params.evap_enthalpy *
                (law.params.xi * law.params.rhos_tilde) *
                law.interpolation_prime(phi) * rate_phi_full;
            double f_dot_grad_c = 0.0;
            double gradk_dot_dT = 0.0;
            for (int axis = 0; axis < dim; ++axis) {
              // E = (0, -G, 0) in the affine mode: the held mean gradient
              // along y. grad Theta = grad T + E.
              const double e_c = (affine && axis == 1) ? -grad_G : 0.0;
              const double a_c = gradients.gradient[static_cast<std::size_t>(
                  1 * dim + axis)][i] + e_c;
              const double f_c = kcond * a_c;
              const double gphi = gradients.gradient[static_cast<std::size_t>(
                  0 * dim + axis)][i];
              f_dot_grad_c += f_c * pp_clamped *
                              (law.params.cp_s - law.params.cp_g) * gphi;
              gradk_dot_dT += pp_clamped *
                              (law.params.kappa_s - law.params.kappa_g) *
                              law.params.xi * a_c * gphi;
            }
            density_T = -reference_T * lap_T(i) + f_dot_grad_c / (cp * cp) +
                        latent / cp;
            // The full continuum d_t T, assembled pointwise from the
            // derivative view, feeds the concentration's thermal source.
            const double rate_T_full =
                (kcond * lap_T(i) + gradk_dot_dT + latent) / cp;
            const double thermal_source =
                (thermo.rho_T - thermo.theta_ref) * rate_T_full;
            density_rho += thermal_source;
            if (!Kokkos::isfinite(cp) || !Kokkos::isfinite(kcond) ||
                !Kokkos::isfinite(latent) ||
                !Kokkos::isfinite(rate_T_full) ||
                !Kokkos::isfinite(density_T) ||
                !Kokkos::isfinite(thermal_source)) {
              bad = 1;
              return;
            }
          }
          if (!Kokkos::isfinite(rate_phi) ||
              !Kokkos::isfinite(rate_phi_full) ||
              !Kokkos::isfinite(density_rho)) {
            bad = 1;
            return;
          }
          outputs.values[0][i] = rate_phi;
          outputs.values[1][i] = density_T;
          outputs.values[2][i] = density_rho;
        },
            Kokkos::Max<int>(failure));
        exec.fence();
        for (const auto& field : out) FieldAccess::mark_written<DeviceExec>(field.get());
        if (failure > 0)
          throw std::runtime_error(
              "CUDA PoreMigration: the density refused a cell (non-finite "
              "state or result, or a non-positive temperature)");
      },
      [](const void* context, const ConstFields& state, const ConstFields& grad,
         Fields& J) {
        const auto& c = *static_cast<const Context*>(context);
        const PoreConstitutive law = c.law;
        const bool thermal = c.thermal;
        const bool potential = c.potential;
        const bool affine = c.affine;
        const double grad_G = c.imposed_gradient;
        const double origin_y = c.origin_y;
        const double geom_dy = c.dy;
        const double geom_ly = c.ly;
        const int local_y0 = c.local_y0;
        const int layout_ny = c.layout_ny;
        // The FULL `n_fields * dim` set arrives (Model::flux_density), indexed
        // `a * dim + c`; the count and the shapes fix the dimension.
        require_flux(J, state, grad, thermal, "the density flux");
        const auto shape = state[0].get().shape3();
        const int dim = static_cast<int>(grad.size() / kFields);
        if (potential && (dim != 2 || shape[2] > 1))
          throw std::runtime_error(
              "Device PoreMigration: potential-primary pore migration requires 2D");
        // Host require_affine_kernel in the flux hook, per call.
        if (affine) {
          if (dim != 2)
            throw std::runtime_error(
                "CUDA PoreMigration: the affine held-gradient mode is 2D only "
                "(a 3D GLOBAL grid was found)");
          if (shape[2] > 1)
            throw std::runtime_error(
                "CUDA PoreMigration: the affine held-gradient mode is 2D only "
                "(a local nz > 1 was found)");
          if (layout_ny != shape[1])
            throw std::runtime_error(
                "CUDA PoreMigration: the layout.ny disagrees with this rank's "
                "local y extent");
        }
        const int nx = state[0].get().extent(0);
        const int ny = state[0].get().extent(1);
        std::array<DeviceView, kFields> state_views;
        std::array<DeviceView, kMaxSlabs> gradient_views;
        std::array<DeviceView, kMaxSlabs> flux_views;
        const CellPointers inputs = input_pointers(state, state_views);
        const FluxPointers pointers =
            flux_pointers(grad, J, gradient_views, flux_views);
        const std::size_t count = state[0].get().size();
        const DeviceExec exec;
        int failure = 0;
        Kokkos::parallel_reduce(
            "alouette_cuda_pore_migration_flux", Range(exec, 0, count),
            KOKKOS_LAMBDA(std::size_t i, int& bad) {
          const double phi = inputs.state[0][i];
          const double T = inputs.state[1][i];
          const double field_2 = inputs.state[2][i];
          if (!Kokkos::isfinite(phi) || !Kokkos::isfinite(T) ||
              !Kokkos::isfinite(field_2)) {
            bad = 1;
            return;
          }
          // The free mode evaluates the thermodynamics on the field itself;
          // the affine mode on Theta. Both temperatures must be positive.
          const int local_j = static_cast<int>((i / static_cast<std::size_t>(nx)) %
                                               static_cast<std::size_t>(ny));
          const double T_cell =
              affine ? affine_theta(grad_G, origin_y, geom_dy, geom_ly,
                                    local_y0, T, local_j)
                     : T;
          if (!(T > 0.0) || !Kokkos::isfinite(T_cell) || !(T_cell > 0.0)) {
            bad = 1;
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
              const double flux_value = diffusivity * pointers.gradient[slot][i];
              if (!Kokkos::isfinite(flux_value)) {
                bad = 1;
                return;
              }
              pointers.flux[slot][i] = flux_value;
            }
            return;
          }
          // This is the Host flux_density rho-primary flux, term by term:
          //   J_c = M_psi grad psi with
          //   grad psi = dpsi_drho grad rho + dpsi_dphi grad phi
          //              + dpsi_dT grad Theta,
          // where grad Theta = grad T in the free mode and grad T + E in the
          // affine one (E = (0, -G, 0)). The reference split's -D_ref grad rho
          // is NOT part of the flux.
          const CellThermo thermo =
              evaluate_cell_thermo(law.params, tp, phi, field_2);
          const double mobility = thermo.potential_mobility;
          const double d_rho = thermo.dpsi_drho;
          const double d_phi = thermo.dpsi_dphi;
          const double d_T = thermo.dpsi_dT;
          for (int axis = 0; axis < dim; ++axis) {
            const std::size_t slot =
                static_cast<std::size_t>(2 * dim + axis);
            const double e_c = (affine && axis == 1) ? -grad_G : 0.0;
            const double grad_theta =
                pointers.gradient[static_cast<std::size_t>(dim + axis)][i] +
                e_c;
            const double value =
                mobility *
                (d_rho * pointers.gradient[slot][i] +
                 d_phi *
                     pointers.gradient[static_cast<std::size_t>(axis)][i] +
                 d_T * grad_theta);
            if (!Kokkos::isfinite(value)) {
              bad = 1;
              return;
            }
            pointers.flux[slot][i] = value;
          }
          // The transient temperature's flux, only when it evolves (Host
          // flux_density's thermal branch): J_{1,c} = k(phi)/c(phi) grad T,
          // with E = 0 in the free mode. The divergence of this flux is the
          // div(F/c) half of the conduction; the (F.grad c)/c^2 half and the
          // latent source stay in the density.
          if (thermal) {
            const double kcond = law.conductivity_from_p(thermo.p);
            const double cp = law.heat_capacity_from_p(thermo.p);
            for (int axis = 0; axis < dim; ++axis) {
              // J_{1,c} = k/c (grad T + E)_c, E = (0, -G, 0) in affine mode.
              const double e_c = (affine && axis == 1) ? -grad_G : 0.0;
              const double j_t =
                  kcond *
                      (pointers.gradient[static_cast<std::size_t>(dim + axis)][i] +
                       e_c) /
                  cp;
              if (!Kokkos::isfinite(j_t) || !Kokkos::isfinite(cp) ||
                  !Kokkos::isfinite(kcond)) {
                bad = 1;
                return;
              }
              pointers.flux[static_cast<std::size_t>(1 * dim + axis)][i] = j_t;
            }
          }
        },
            Kokkos::Max<int>(failure));
        exec.fence();
        // Only rho (and, transient, T) declare has_flux(); the phi slabs keep
        // the zeros the integrator gave them and are never read, exactly as on
        // the Host, so they are left untouched.
        for (int axis = 0; axis < dim; ++axis) {
          if (thermal)
            FieldAccess::mark_written<DeviceExec>(
                J[static_cast<std::size_t>(1 * dim + axis)].get());
          FieldAccess::mark_written<DeviceExec>(
              J[static_cast<std::size_t>(2 * dim + axis)].get());
        }
        if (failure > 0)
          throw std::runtime_error(
              "CUDA PoreMigration: the flux refused a cell (non-finite "
              "state or flux, or a non-positive temperature)");
      }};
}

std::optional<DeviceThermodynamics> device_pore_migration(const Model& model) {
  return PoreHooks::build(model);
}

}  // namespace alouette::detail
