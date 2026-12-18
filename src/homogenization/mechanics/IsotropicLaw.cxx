// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file IsotropicLaw.cxx
 * \brief The built-in isotropic local law of the M5 tensor cell solver: the
 *        implementation.
 * \author Tommaso Barani
 */
#include "alouette/homogenization/mechanics/IsotropicLaw.h"
#include "../../core/ExecSpace.h"
#include "../../core/FieldAccess.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {
namespace homogenization {
namespace mechanics {

namespace {

/// The number of normal (diagonal) components, in TFEL order (xx, yy, zz).
constexpr int kNormalComponents = 3;

/// The 6x6 per-voxel tangent entry count (row-major `K[a*6+b]`).
constexpr int kTangentComponents = kStrainComponents * kStrainComponents;

/// `sigma_ij = lambda eps_mm delta_ij + 2 mu eps_ij`: the stored shear
/// components are TRUE tensor components, so the tangent's shear diagonal
/// reads `2 mu`, never `mu` (measured against MFront/MGIS; note section
/// 3(g)-iii: `K[0] = lambda + 2 mu`, `K[1] = lambda`, `K[21] = 2 mu`).
constexpr double kShearFactor = 2.0;

/// Map field residency to its matching Kokkos execution kind.
ExecutionKind exec_of(FieldResidency residency) noexcept {
  return residency == FieldResidency::Device ? ExecutionKind::Device
                                             : ExecutionKind::Host;
}

/// The local shape of a field, for the refusal messages.
std::string shape_of(const Field<double>& f) {
  return "(" + std::to_string(f.extent(0)) + ", " +
         std::to_string(f.extent(1)) + ", " + std::to_string(f.extent(2)) + ")";
}

/// Convert a flat x-fastest linear index back to local voxel coordinates `(i, j, k)`.
void decode_coords(std::size_t idx, int nx, int ny, int& i, int& j,
                   int& k) noexcept {
  const std::size_t unx = static_cast<std::size_t>(nx);
  const std::size_t uny = static_cast<std::size_t>(ny);
  i = static_cast<int>(idx % unx);
  j = static_cast<int>((idx / unx) % uny);
  k = static_cast<int>(idx / (unx * uny));
}

/// Read one scalar value from `view(idx)` onto the host for error reporting.
template <class Exec>
double read_scalar_at(const detail::ConstRealView<Exec>& view,
                      std::size_t idx) {
  double val = 0.0;
  const Kokkos::View<double, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>
      host_val(&val);
  const Exec exec;
  Kokkos::deep_copy(exec, host_val, Kokkos::subview(view, idx));
  exec.fence();
  return val;
}

/**
 * \brief Refuse a non-physical Lame coefficient, naming the value and its
 *        voxel.
 *
 * The predicate `!(value > 0.0) || !std::isfinite(value)` catches NaN (every
 * comparison is false), both infinities and zero/negative values in one
 * expression. The field name and the voxel indices are in the message
 * because "the first bad voxel" must be locatable without a second run: a
 * non-physical stiffness is a loud refusal, not a NaN that propagates into a
 * plausible-looking `C*`.
 *
 * \param value      The coefficient to check.
 * \param i          The voxel's local index along the fast axis.
 * \param j          The voxel's local index along the middle axis.
 * \param k          The voxel's local index along the slow axis.
 * \param field_name Which field the value came from (for the message).
 * \throws std::invalid_argument If the value is not positive and finite.
 */
void check_positive_finite(double value, int i, int j, int k,
                           const char* field_name) {
  if (!(value > 0.0) || !std::isfinite(value)) {
    throw std::invalid_argument(
        std::string("IsotropicLaw: ") + field_name + "(" + std::to_string(i) +
        ", " + std::to_string(j) + ", " + std::to_string(k) + ") = " +
        std::to_string(value) +
        " is not positive and finite (a non-physical stiffness is a loud "
        "refusal, not a NaN that propagates into C*)");
  }
}

FieldResidency validate_construction_inputs(const Field<double>& lambda_voxels,
                                            const Field<double>& mu_voxels,
                                            ExecutionKind execution) {
  if (execution != ExecutionKind::Host &&
      (execution != ExecutionKind::Device || !device_execution_compiled())) {
    throw std::invalid_argument("IsotropicLaw: unsupported execution kind");
  }
  if (lambda_voxels.extent(0) != mu_voxels.extent(0) ||
      lambda_voxels.extent(1) != mu_voxels.extent(1) ||
      lambda_voxels.extent(2) != mu_voxels.extent(2)) {
    throw std::invalid_argument(
        "IsotropicLaw: lambda_voxels has local shape " +
        shape_of(lambda_voxels) + " but mu_voxels has local shape " +
        shape_of(mu_voxels));
  }
  if (execution == ExecutionKind::Host) {
    (void)lambda_voxels.data();
    (void)mu_voxels.data();
    return FieldResidency::Host;
  }
  return FieldResidency::Device;
}

/// Validate that all Lamé voxels are strictly positive and finite in `Exec`.
template <class Exec>
void validate_lame_impl(const Field<double>& lambda, const Field<double>& mu) {
  detail::FieldAccess::check<Exec>(lambda);
  detail::FieldAccess::check<Exec>(mu);
  const std::size_t n = lambda.size();
  if (n == 0) {
    return;
  }
  const detail::ConstRealView<Exec> lam_v =
      detail::FieldAccess::view<Exec>(lambda, true);
  const detail::ConstRealView<Exec> mu_v =
      detail::FieldAccess::view<Exec>(mu, true);
  const Exec exec;
  std::size_t first_bad = 2 * n;
  Kokkos::parallel_reduce(
      "IsotropicLaw::validate_lame",
      detail::RangePolicy<Exec>(exec, 0, n),
      KOKKOS_LAMBDA(std::size_t idx, std::size_t& min_key) {
        const double l = lam_v(idx);
        const double m = mu_v(idx);
        if (!(l > 0.0) || !Kokkos::isfinite(l)) {
          const std::size_t key = 2 * idx;
          if (key < min_key) min_key = key;
        } else if (!(m > 0.0) || !Kokkos::isfinite(m)) {
          const std::size_t key = 2 * idx + 1;
          if (key < min_key) min_key = key;
        }
      },
      Kokkos::Min<std::size_t>(first_bad));
  if (first_bad < 2 * n) {
    const std::size_t idx = first_bad / 2;
    const bool is_mu = (first_bad % 2) != 0;
    int i = 0;
    int j = 0;
    int k = 0;
    decode_coords(idx, lambda.extent(0), lambda.extent(1), i, j, k);
    const double bad_val = read_scalar_at<Exec>(is_mu ? mu_v : lam_v, idx);
    check_positive_finite(bad_val, i, j, k,
                          is_mu ? "mu_voxels" : "lambda_voxels");
  }
}

/// Validate component counts and local slab shapes for `stress()`.
void validate_stress_shapes(const Field<double>& lambda,
                            const std::vector<Field<double>>& strain,
                            const std::vector<Field<double>>& sigma) {
  const std::size_t n_components =
      static_cast<std::size_t>(kStrainComponents);
  if (strain.size() != n_components || sigma.size() != n_components) {
    throw std::invalid_argument(
        "IsotropicLaw::stress: expected " + std::to_string(n_components) +
        " strain and " + std::to_string(n_components) +
        " stress components, got " + std::to_string(strain.size()) + " and " +
        std::to_string(sigma.size()));
  }

  const int nx = lambda.extent(0);
  const int ny = lambda.extent(1);
  const int nz = lambda.extent(2);
  for (int a = 0; a < kStrainComponents; ++a) {
    const Field<double>& s = strain[static_cast<std::size_t>(a)];
    if (s.extent(0) != nx || s.extent(1) != ny || s.extent(2) != nz) {
      throw std::invalid_argument(
          "IsotropicLaw::stress: strain_" + std::to_string(a) +
          " has local shape " + shape_of(s) + " but the Lame fields are " +
          shape_of(lambda));
    }
    const Field<double>& out = sigma[static_cast<std::size_t>(a)];
    if (out.extent(0) != nx || out.extent(1) != ny || out.extent(2) != nz) {
      throw std::invalid_argument(
          "IsotropicLaw::stress: sigma_" + std::to_string(a) +
          " has local shape " + shape_of(out) + " but the Lame fields are " +
          shape_of(lambda));
    }
  }
}

/// Portable Kokkos Hooke's law evaluation in `Exec` (Host or Device).
template <class Exec>
void stress_impl(const Field<double>& lambda_field,
                 const Field<double>& mu_field,
                 const std::vector<Field<double>>& strain,
                 std::vector<Field<double>>& sigma) {
  validate_stress_shapes(lambda_field, strain, sigma);
  detail::FieldAccess::check<Exec>(lambda_field);
  detail::FieldAccess::check<Exec>(mu_field);
  Kokkos::Array<detail::ConstRealView<Exec>, kStrainComponents> e{};
  for (int a = 0; a < kStrainComponents; ++a) {
    const auto idx_a = static_cast<std::size_t>(a);
    detail::FieldAccess::check<Exec>(strain[idx_a]);
    detail::FieldAccess::check<Exec>(sigma[idx_a]);
    e[a] = detail::FieldAccess::view<Exec>(strain[idx_a], true);
  }
  const std::size_t n = lambda_field.size();
  if (n == 0) {
    for (auto& out : sigma) {
      detail::FieldAccess::mark_written<Exec>(out);
    }
    return;
  }

  // The loud finiteness validation of the seam contract (LocalLaw.h).
  // Completes before any output is written, so a refused call leaves sigma
  // untouched rather than half-written.
  const Exec exec;
  const std::size_t sentinel = static_cast<std::size_t>(kStrainComponents) * n;
  std::size_t first_bad = sentinel;
  Kokkos::parallel_reduce(
      "IsotropicLaw::validate_strain",
      detail::RangePolicy<Exec>(exec, 0, n),
      KOKKOS_LAMBDA(std::size_t idx, std::size_t& min_key) {
        for (int a = 0; a < kStrainComponents; ++a) {
          if (!Kokkos::isfinite(e[a](idx))) {
            const std::size_t key = static_cast<std::size_t>(a) * n + idx;
            if (key < min_key) min_key = key;
            break;
          }
        }
      },
      Kokkos::Min<std::size_t>(first_bad));
  if (first_bad < sentinel) {
    const int bad_a = static_cast<int>(first_bad / n);
    const std::size_t bad_idx = first_bad % n;
    int i = 0;
    int j = 0;
    int k = 0;
    decode_coords(bad_idx, lambda_field.extent(0), lambda_field.extent(1),
                  i, j, k);
    const double bad_val = read_scalar_at<Exec>(e[bad_a], bad_idx);
    throw std::runtime_error(
        "IsotropicLaw::stress: strain_" + std::to_string(bad_a) + "(" +
        std::to_string(i) + ", " + std::to_string(j) + ", " +
        std::to_string(k) + ") = " + std::to_string(bad_val) +
        " is not finite (the seam's loud refusal, LocalLaw.h)");
  }

  const detail::ConstRealView<Exec> lambda =
      detail::FieldAccess::view<Exec>(lambda_field, true);
  const detail::ConstRealView<Exec> mu =
      detail::FieldAccess::view<Exec>(mu_field, true);
  Kokkos::Array<detail::RealView<Exec>, kStrainComponents> s{};
  for (int a = 0; a < kStrainComponents; ++a) {
    s[a] = detail::FieldAccess::view<Exec>(
        sigma[static_cast<std::size_t>(a)], false);
  }
  Kokkos::parallel_for(
      "IsotropicLaw::stress",
      detail::RangePolicy<Exec>(exec, 0, n),
      KOKKOS_LAMBDA(std::size_t idx) {
        const double ltr = lambda(idx) * (e[0](idx) + e[1](idx) + e[2](idx));
        const double two_mu = kShearFactor * mu(idx);
        for (int a = 0; a < kNormalComponents; ++a) {
          s[a](idx) = ltr + two_mu * e[a](idx);
        }
        for (int a = kNormalComponents; a < kStrainComponents; ++a) {
          s[a](idx) = two_mu * e[a](idx);
        }
      });
  for (auto& out : sigma) {
    detail::FieldAccess::mark_written<Exec>(out);
  }
}

/// Portable Kokkos stress + 6x6 consistent tangent evaluation in `Exec`.
template <class Exec>
void stress_and_tangent_impl(const Field<double>& lambda_field,
                             const Field<double>& mu_field,
                             const std::vector<Field<double>>& strain,
                             std::vector<Field<double>>& sigma,
                             std::vector<Field<double>>& tangent) {
  for (auto& t : tangent) {
    detail::FieldAccess::check<Exec>(t);
  }
  stress_impl<Exec>(lambda_field, mu_field, strain, sigma);

  const std::size_t n = lambda_field.size();
  if (n == 0) {
    for (auto& t : tangent) {
      detail::FieldAccess::mark_written<Exec>(t);
    }
    return;
  }

  Kokkos::Array<detail::RealView<Exec>, kTangentComponents> k_views{};
  for (int a = 0; a < kTangentComponents; ++a) {
    k_views[a] = detail::FieldAccess::view<Exec>(
        tangent[static_cast<std::size_t>(a)], false);
  }
  const detail::ConstRealView<Exec> lambda =
      detail::FieldAccess::view<Exec>(lambda_field, true);
  const detail::ConstRealView<Exec> mu =
      detail::FieldAccess::view<Exec>(mu_field, true);
  const Exec exec;
  // The tangent: C(x) in the stored TRUE-shear convention, per voxel. The
  // three branches mirror `sigma = lambda tr(eps) I + 2 mu eps`: the normal
  // block carries lambda off-diagonal, the shear diagonal carries 2 mu,
  // and every other entry is structurally zero.
  Kokkos::parallel_for(
      "IsotropicLaw::tangent",
      detail::RangePolicy<Exec>(exec, 0, n),
      KOKKOS_LAMBDA(std::size_t idx) {
        const double lam = lambda(idx);
        const double two_mu = kShearFactor * mu(idx);
        const double diag = lam + two_mu;
        for (int a = 0; a < kStrainComponents; ++a) {
          for (int b = 0; b < kStrainComponents; ++b) {
            double val = 0.0;
            if (a < kNormalComponents && b < kNormalComponents) {
              val = (a == b) ? diag : lam;
            } else if (a == b) {
              val = two_mu;
            }
            k_views[a * kStrainComponents + b](idx) = val;
          }
        }
      });
  for (auto& t : tangent) {
    detail::FieldAccess::mark_written<Exec>(t);
  }
}

}  // namespace

/**
 * \brief Construct the law from the per-voxel Lame fields.
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in IsotropicLaw.h; this comment records only the implementation decisions.
 * The reduction over the two fields is the loud-refusal policy (see the
 * file header); the per-voxel order (lambda first, then mu) makes "the first
 * bad value" a deterministic, reproducible statement.
 *
 * \throws std::invalid_argument On an extent mismatch, or on the first
 *         non-positive or non-finite lambda or mu.
 */
IsotropicLaw::IsotropicLaw(const Field<double>& lambda_voxels,
                           const Field<double>& mu_voxels, ExecutionKind execution)
    : lambda_("isotropic_lambda", lambda_voxels.extent(0),
              lambda_voxels.extent(1), lambda_voxels.extent(2),
              validate_construction_inputs(lambda_voxels, mu_voxels, execution)),
      mu_("isotropic_mu", mu_voxels.extent(0), mu_voxels.extent(1),
          mu_voxels.extent(2),
          execution == ExecutionKind::Device ? FieldResidency::Device
                                             : FieldResidency::Host) {
  lambda_.copy_from(lambda_voxels);
  mu_.copy_from(mu_voxels);

  detail::dispatch_exec(exec_of(lambda_.residency()), [&](auto tag) {
    validate_lame_impl<typename decltype(tag)::type>(lambda_, mu_);
  });
}

bool IsotropicLaw::supports_execution(ExecutionKind execution) const noexcept {
  return execution == (lambda_.residency() == FieldResidency::Device
                           ? ExecutionKind::Device
                           : ExecutionKind::Host);
}

/**
 * \brief Pointwise `sigma = C(x) : eps` over the local slab.
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in IsotropicLaw.h. The body runs in two phases, deliberately: the
 * finiteness reduction completes before any output is written, then the
 * Hooke's law kernel runs where nothing can throw. The normal components
 * carry the trace term, the shear components only `2 mu eps` (their trace
 * contribution is zero by symmetry), so the true-shear convention of the
 * header holds by construction.
 *
 * \throws std::invalid_argument On a component-count or shape mismatch (a
 *         seam misuse; refused rather than written out of bounds).
 * \throws std::runtime_error On the first non-finite strain value.
 */
void IsotropicLaw::stress(const std::vector<Field<double>>& strain,
                          std::vector<Field<double>>& sigma) {
  detail::dispatch_exec(exec_of(lambda_.residency()), [&](auto tag) {
    stress_impl<typename decltype(tag)::type>(lambda_, mu_, strain, sigma);
  });
}

/**
 * \brief Whether this law can produce the consistent tangent: yes --
 *        the isotropic stiffness is its own exact tangent (declaration
 *        documentation in IsotropicLaw.h).
 * \return Always true (Host and Device).
 */
bool IsotropicLaw::supports_tangent() const {
  return true;
}

/**
 * \brief Pointwise `sigma = C(x) : eps` plus the exact per-voxel tangent
 *        `K = C(x)` (declaration documentation in IsotropicLaw.h).
 *
 * The body delegates the stress to the shared stress kernel -- so the stress
 * and the tangent can never disagree, and the loud-refusal validation is
 * shared -- and then fills the 36 tangent entries from the voxel
 * `(lambda, mu)`.
 *
 * \throws std::invalid_argument On a tangent-vector shape or residency
 *         mismatch (the seam misuse), before any output is written.
 * \throws std::runtime_error On the first non-finite strain value (from
 *         stress validation).
 */
void IsotropicLaw::stress_and_tangent(
    const std::vector<Field<double>>& strain,
    std::vector<Field<double>>& sigma,
    std::vector<Field<double>>& tangent) {
  const int nx = lambda_.extent(0);
  const int ny = lambda_.extent(1);
  const int nz = lambda_.extent(2);
  const FieldResidency res = lambda_.residency();

  // The seam contract says the tangent is resized by the callee; Field is
  // not default-constructible, so a size mismatch is rebuilt explicitly
  // with named local-slab entries matching the law's residency. An
  // already-sized vector (the driver's reuse pattern) keeps its buffers --
  // nothing is reallocated per call.
  const std::size_t n_entries = static_cast<std::size_t>(kTangentComponents);
  if (tangent.size() != n_entries) {
    tangent.clear();
    tangent.reserve(n_entries);
    for (int a = 0; a < kTangentComponents; ++a) {
      tangent.emplace_back("K_" + std::to_string(a), nx, ny, nz, res);
    }
  }
  // Shape and residency validation BEFORE any output is written (a refused
  // call leaves sigma and tangent untouched).
  for (int a = 0; a < kTangentComponents; ++a) {
    const Field<double>& t = tangent[static_cast<std::size_t>(a)];
    if (t.extent(0) != nx || t.extent(1) != ny || t.extent(2) != nz) {
      throw std::invalid_argument(
          "IsotropicLaw::stress_and_tangent: tangent_" + std::to_string(a) +
          " has local shape " + shape_of(t) + " but the Lame fields are " +
          shape_of(lambda_));
    }
    if (t.residency() != res) {
      throw std::invalid_argument(
          "IsotropicLaw::stress_and_tangent: tangent_" + std::to_string(a) +
          " residency does not match law residency");
    }
  }

  detail::dispatch_exec(exec_of(res), [&](auto tag) {
    stress_and_tangent_impl<typename decltype(tag)::type>(
        lambda_, mu_, strain, sigma, tangent);
  });
}

}  // namespace mechanics
}  // namespace homogenization
}  // namespace alouette
