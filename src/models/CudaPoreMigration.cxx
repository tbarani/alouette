// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CudaPoreMigration.cxx
 * \brief Device companion for the frozen periodic PoreMigration model.
 * \author Tommaso Barani
 */
#include "CudaThermodynamics.h"

#include "alouette/models/PoreMigration.h"
#include "../core/FieldOps.h"
#include "CudaPoreConstitutive.h"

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

using Range = Kokkos::RangePolicy<Kokkos::Cuda, Kokkos::IndexType<std::size_t>>;
using DeviceView = Kokkos::View<double*, Kokkos::CudaSpace>;

/// The frozen rho-primary layout: phi, frozen T and rho.
inline constexpr std::size_t kFields = 3;
/// The two non-conserved fields of that layout.
inline constexpr int kNonconserved = 2;
/// The largest field-by-axis derivative set (3 fields, 3 axes).
inline constexpr std::size_t kMaxSlabs = kFields * 3;

/**
 * \brief One cell's requested derived field, by name.
 *
 * The values match the Host `PoreMigration::derived_field` branches; "Theta"
 * is deliberately absent because this companion is non-affine.
 */
enum DerivedKind : int {
  kPsi = 0,
  kMu = 1,
  kTemperature = 2,
  kRhoEq = 3,
  kChi = 4,
  kMobility = 5,
  kRho = 6
};

/**
 * \brief Evaluate one derived field from the frozen, non-affine state.
 * \param law Device constitutive algebra.
 * \param kind Requested kind.
 * \param phi Order parameter.
 * \param rho Conserved concentration.
 * \param T Temperature [K] (the field itself: non-affine).
 * \return The derived value, exactly as the Host branch computes it.
 */
KOKKOS_INLINE_FUNCTION double derived_value(const CudaPoreConstitutive& law,
                                            int kind, double phi, double rho,
                                            double T) {
  switch (kind) {
    case kPsi:
      return law.psi_of(phi, rho, T);
    case kMu:
      return T * law.psi_of(phi, rho, T);
    case kTemperature:
      return T;
    case kRhoEq:
      return law.rho_eq(phi, T);
    case kChi:
      return law.susceptibility(phi, T);
    case kMobility:
      return law.potential_mobility(phi, T);
    default:
      // The density mode's field 2 IS rho; a potential-primary state is
      // refused by the factory, so there is no rho_of inversion here.
      return rho;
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
  CudaPoreConstitutive law;          ///< Pointwise algebra and parameters.
  double reference_diffusivity_rho;  ///< Resolved D_ref of the concentration.
  double reference_diffusivity_T;    ///< Resolved A_T of the temperature.
  bool thermal;                      ///< evolve_temperature, resolved once.
  std::array<double, kFields> kappa{};          ///< Gradient coefficients.
  std::array<double, kFields> stabilization{};  ///< Stabilization coefficients.
};
static_assert(std::is_trivially_copyable_v<CudaPoreConstitutive>,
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

/// Frozen periodic PoreMigration launchers with private FieldOps access.
struct PoreHooks {
  /**
   * \brief Construct one companion with its own immutable parameter storage.
   *
   * Only the frozen rho-primary, periodic problem is representable. The
   * not-yet-ported modes are refused here rather than at a kernel boundary, so
   * a caller that reaches the factory gets a clear refusal before any device
   * state exists.
   *
   * \param model CPU model to match.
   * \return Hooks for the exact PoreMigration type, or no match.
   * \throws std::invalid_argument For an evolving temperature, the
   *         potential-primary mode, a held mean gradient, or an unexpected
   *         field layout.
   */
  static std::optional<CudaThermodynamics> build(const Model& model);

 private:
  /// Validate the frozen phi/T/rho state, its residency and its shape.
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
                           const ConstFields& grad, const char* what);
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
    FieldOps::check(field.get());
    if (field.get().shape3() != shape)
      throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                  " received mismatched field shapes");
  }
}

void PoreHooks::require_output(Field<double>& out, const ConstFields& state,
                               const char* what) {
  FieldOps::check(out);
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
    FieldOps::check(field.get());
    if (field.get().shape3() != shape)
      throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                  " received a gradient field of another shape");
  }
  for (const auto& field : lap) {
    FieldOps::check(field.get());
    if (field.get().shape3() != shape)
      throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                  " received a Laplacian of another shape");
  }
  for (std::size_t a = 0; a < out.size(); ++a) {
    Field<double>& field = out[a].get();
    FieldOps::check(field);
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
                             const ConstFields& grad, const char* what) {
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
    FieldOps::check(field.get());
    if (field.get().shape3() != shape)
      throw std::invalid_argument(std::string("CUDA PoreMigration: ") + what +
                                  " received a gradient field of another shape");
  }
  for (std::size_t a = 0; a < flux.size(); ++a) {
    Field<double>& field = flux[a].get();
    FieldOps::check(field);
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
    views[a] = FieldOps::view(state[a].get(), true);
    pointers.state[a] = views[a].data();
  }
  return pointers;
}

WritePointers PoreHooks::output_pointers(
    const Fields& out, std::array<DeviceView, kFields>& views) {
  WritePointers pointers{};
  for (std::size_t a = 0; a < out.size(); ++a) {
    views[a] = FieldOps::view(out[a].get(), false);
    pointers.values[a] = views[a].data();
  }
  return pointers;
}

GradPointers PoreHooks::gradient_pointers(
    const ConstFields& grad, std::array<DeviceView, kMaxSlabs>& views) {
  GradPointers pointers{};
  for (std::size_t a = 0; a < grad.size(); ++a) {
    views[a] = FieldOps::view(grad[a].get(), true);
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
    gradient_views[a] = FieldOps::view(grad[a].get(), true);
    pointers.gradient[a] = gradient_views[a].data();
  }
  for (std::size_t a = 0; a < flux.size(); ++a) {
    flux_views[a] = FieldOps::view(flux[a].get(), false);
    pointers.flux[a] = flux_views[a].data();
  }
  return pointers;
}

std::optional<CudaThermodynamics> PoreHooks::build(const Model& model) {
  if (typeid(model) != typeid(PoreMigration)) return std::nullopt;
  const auto& pore = static_cast<const PoreMigration&>(model);
  const auto& q = pore.params();
  if (q.evolve_potential)
    throw std::invalid_argument(
        "CUDA PoreMigration: the potential-primary mode is not ported");
  if (q.imposed_gradient != 0.0)
    throw std::invalid_argument(
        "CUDA PoreMigration: the affine (held-gradient) mode is not ported");
  if (pore.n_fields() != static_cast<int>(kFields) ||
      pore.n_nonconserved() != kNonconserved)
    throw std::invalid_argument(
        "CUDA PoreMigration: the frozen rho-primary layout must be phi/T/rho");

  auto owned = std::make_shared<Context>();
  owned->law.params = q;
  // Resolve the reference diffusivity through the Host accessor: the raw
  // parameter is a sentinel (negative means "use 0.5 xi D_v"), not a value.
  owned->reference_diffusivity_rho = pore.reference_diffusivity_rho();
  owned->reference_diffusivity_T = pore.reference_diffusivity_T();
  owned->thermal = q.evolve_temperature;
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
  return CudaThermodynamics{
      kNonconserved,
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
        FieldOps::check(k2);
        FieldOps::check(l);
        FieldOps::check(n);
        const auto& c = *static_cast<const Context*>(context);
        // Precompute the scalar rates on the Host; the kernel captures only
        // values, never a reference to the Context.
        const double mobility = c.law.params.mobility;
        const double gradient = c.law.lambda();
        const double reference = c.reference_diffusivity_rho;
        const double reference_T = c.reference_diffusivity_T;
        const bool thermal = c.thermal;
        const FieldOps::View::const_type squared = FieldOps::view(k2, true);
        const auto linear = FieldOps::view(l, false);
        const auto nonlinear = FieldOps::view(n, false);
        const Kokkos::Cuda exec;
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
          linear(i) = {s, 0.0};
          nonlinear(i) = {1.0, 0.0};
        });
        exec.fence();
        FieldOps::device_written(l);
        FieldOps::device_written(n);
      },
      nullptr,  // the model declares needs_gradients(), so density3 is used
      [](const void* context, const ConstFields& state, Field<double>& out) {
        const auto& c = *static_cast<const Context*>(context);
        const CudaPoreConstitutive law = c.law;
        require_state(state, "the bulk density");
        require_output(out, state, "the bulk density");
        std::array<DeviceView, kFields> state_views;
        const CellPointers inputs = input_pointers(state, state_views);
        const auto bulk = FieldOps::view(out, false);
        const std::size_t count = out.size();
        const Kokkos::Cuda exec;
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
            failure);
        exec.fence();
        if (failure != 0)
          throw std::runtime_error(
              "CUDA PoreMigration: the bulk density refused a cell (non-finite "
              "value)");
        FieldOps::device_written(out);
      },
      nullptr,  // no manufactured source
      [](const void* context, const std::string& name, const ConstFields& state,
         Field<double>& out) {
        // Only the names the Host model answers in its FREE (non-affine) mode.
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
        } else {
          return false;
        }
        const auto& c = *static_cast<const Context*>(context);
        const CudaPoreConstitutive law = c.law;
        require_state(state, "a derived field");
        require_output(out, state, "a derived field");
        std::array<DeviceView, kFields> state_views;
        const CellPointers inputs = input_pointers(state, state_views);
        const auto destination = FieldOps::view(out, false);
        const std::size_t count = out.size();
        const Kokkos::Cuda exec;
        int failure = 0;
        Kokkos::parallel_reduce(
            "alouette_cuda_pore_migration_derived", Range(exec, 0, count),
            KOKKOS_LAMBDA(std::size_t i, int& bad) {
          const double phi = inputs.state[0][i];
          const double T = inputs.state[1][i];
          const double rho = inputs.state[2][i];
          // The free path evaluates the thermodynamics on the field itself, so
          // a non-finite state or a non-positive temperature would return a
          // plausible but meaningless number; refuse it, as the density does.
          if (!Kokkos::isfinite(phi) || !Kokkos::isfinite(T) ||
              !Kokkos::isfinite(rho)) {
            bad = 1;
            return;
          }
          if (!(T > 0.0)) {
            bad = 1;
            return;
          }
          const double value = derived_value(law, kind, phi, rho, T);
          if (!Kokkos::isfinite(value)) {
            bad = 1;
            return;
          }
          destination(i) = value;
        },
            failure);
        exec.fence();
        if (failure != 0)
          throw std::runtime_error(
              "CUDA PoreMigration: the derived field refused a cell (non-finite "
              "state or value, or a non-positive temperature)");
        FieldOps::device_written(out);
        return true;
      },
      [](const void* context, const ConstFields& state, const ConstFields& grad,
         const ConstFields& lap, const Fields& out) {
        const auto& c = *static_cast<const Context*>(context);
        const CudaPoreConstitutive law = c.law;
        const double reference = c.reference_diffusivity_rho;
        const double reference_T = c.reference_diffusivity_T;
        const bool thermal = c.thermal;
        require_density(out, state, grad, lap, "the density");
        // The gradients are validated for layout and residency; the transient
        // branch additionally reads grad phi and grad T, the frozen one only
        // the two Laplacians below.
        std::array<DeviceView, kFields> state_views;
        std::array<DeviceView, kFields> output_views;
        std::array<DeviceView, kMaxSlabs> gradient_views;
        const CellPointers inputs = input_pointers(state, state_views);
        const WritePointers outputs = output_pointers(out, output_views);
        const int dim = static_cast<int>(grad.size() / kFields);
        // Raw pointers, not the view array: a std::array<View> captured by
        // value read as zeros on device (the std::vector capture bug class).
        const GradPointers gradients = gradient_pointers(grad, gradient_views);
        const auto lap_phi = FieldOps::view(lap[0].get(), true);
        const auto lap_T = FieldOps::view(lap[1].get(), true);
        const auto lap_rho = FieldOps::view(lap[2].get(), true);
        const std::size_t count = state[0].get().size();
        const Kokkos::Cuda exec;
        int failure = 0;
        Kokkos::parallel_reduce(
            "alouette_cuda_pore_migration_density", Range(exec, 0, count),
            KOKKOS_LAMBDA(std::size_t i, int& bad) {
          const double phi = inputs.state[0][i];
          const double T = inputs.state[1][i];
          const double rho = inputs.state[2][i];
          if (!Kokkos::isfinite(phi) || !Kokkos::isfinite(T) ||
              !Kokkos::isfinite(rho)) {
            bad = 1;
            return;
          }
          // The frozen path evaluates the thermodynamics on the field itself;
          // it must be positive, exactly as on the Host.
          if (!(T > 0.0)) {
            bad = 1;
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
          const double psi = law.psi_of(phi, rho, T);
          const double mobility = law.params.mobility;
          const double rate_phi =
              -mobility * law.double_well_prime(phi) +
              mobility * law.interpolation_prime(phi) * law.params.rhos * T *
                  (psi - law.psi_eq(T));
          const double rate_phi_full =
              rate_phi + mobility * law.lambda() * lap_phi(i);
          const double latent_coeff =
              law.interpolation_prime(phi) *
              (law.params.xi * law.params.rhos_tilde);
          const double source_coeff = law.rho_phi(phi, rho, T) - latent_coeff;
          double density_T = 0.0;
          double density_rho =
              -reference * lap_rho(i) + source_coeff * rate_phi_full;
          if (thermal) {
            const double cp = law.heat_capacity(phi);
            const double kcond = law.conductivity(phi);
            // The PROPERTY interpolations clamp (D-1); the latent source keeps
            // the unclamped p'.
            const double pp_clamped =
                (phi > 0.0 && phi < 1.0) ? law.interpolation_prime(phi) : 0.0;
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
              // E = 0 in the free (non-affine) mode; the affine branch is
              // refused by the factory, so no gradient shift is added.
              const double a_c = gradients.gradient[static_cast<std::size_t>(
                  1 * dim + axis)][i];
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
                (law.rho_T(phi, rho, T) - law.theta_ref(phi, psi, T)) *
                rate_T_full;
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
            failure);
        exec.fence();
        if (failure != 0)
          throw std::runtime_error(
              "CUDA PoreMigration: the density refused a cell (non-finite "
              "state or result, or a non-positive temperature)");
        for (const auto& field : out) FieldOps::device_written(field.get());
      },
      [](const void* context, const ConstFields& state, const ConstFields& grad,
         Fields& J) {
        const auto& c = *static_cast<const Context*>(context);
        const CudaPoreConstitutive law = c.law;
        const bool thermal = c.thermal;
        // The FULL `n_fields * dim` set arrives (Model::flux_density), indexed
        // `a * dim + c`; the count and the shapes fix the dimension.
        require_flux(J, state, grad, "the density flux");
        const int dim = static_cast<int>(grad.size() / kFields);
        std::array<DeviceView, kFields> state_views;
        std::array<DeviceView, kMaxSlabs> gradient_views;
        std::array<DeviceView, kMaxSlabs> flux_views;
        const CellPointers inputs = input_pointers(state, state_views);
        const FluxPointers pointers =
            flux_pointers(grad, J, gradient_views, flux_views);
        const std::size_t count = state[0].get().size();
        const Kokkos::Cuda exec;
        int failure = 0;
        Kokkos::parallel_reduce(
            "alouette_cuda_pore_migration_flux", Range(exec, 0, count),
            KOKKOS_LAMBDA(std::size_t i, int& bad) {
          const double phi = inputs.state[0][i];
          const double T = inputs.state[1][i];
          const double rho = inputs.state[2][i];
          if (!Kokkos::isfinite(phi) || !Kokkos::isfinite(T) ||
              !Kokkos::isfinite(rho)) {
            bad = 1;
            return;
          }
          // The free (non-affine) mode evaluates the thermodynamics on the
          // field itself, so it must be positive exactly as on the Host.
          if (!(T > 0.0)) {
            bad = 1;
            return;
          }
          // This is the Host explicit_rhs rho-primary flux, term by term:
          //   J_c = M_psi grad psi with
          //   grad psi = dpsi_drho grad rho + dpsi_dphi grad phi + dpsi_dT grad T.
          // The reference split's -D_ref grad rho is NOT part of the flux.
          const double mobility = law.potential_mobility(phi, T);
          const double d_rho = law.dpsi_drho(phi, T);
          const double d_phi = law.dpsi_dphi(phi, rho, T);
          const double d_T = law.dpsi_dT(phi, rho, T);
          for (int axis = 0; axis < dim; ++axis) {
            const std::size_t slot =
                static_cast<std::size_t>(2 * dim + axis);
            const double value =
                mobility *
                (d_rho * pointers.gradient[slot][i] +
                 d_phi *
                     pointers.gradient[static_cast<std::size_t>(axis)][i] +
                 d_T *
                     pointers.gradient[static_cast<std::size_t>(dim + axis)][i]);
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
            const double kcond = law.conductivity(phi);
            const double cp = law.heat_capacity(phi);
            for (int axis = 0; axis < dim; ++axis) {
              const double j_t =
                  kcond *
                      pointers.gradient[static_cast<std::size_t>(dim + axis)][i] /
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
            failure);
        exec.fence();
        if (failure != 0)
          throw std::runtime_error(
              "CUDA PoreMigration: the flux refused a cell (non-finite "
              "state or flux, or a non-positive temperature)");
        // Only rho (and, transient, T) declare has_flux(); the phi slabs keep
        // the zeros the integrator gave them and are never read, exactly as on
        // the Host, so they are left untouched.
        for (int axis = 0; axis < dim; ++axis) {
          if (thermal)
            FieldOps::device_written(
                J[static_cast<std::size_t>(1 * dim + axis)].get());
          FieldOps::device_written(
              J[static_cast<std::size_t>(2 * dim + axis)].get());
        }
      }};
}

std::optional<CudaThermodynamics> cuda_pore_migration(const Model& model) {
  return PoreHooks::build(model);
}

}  // namespace alouette::detail
