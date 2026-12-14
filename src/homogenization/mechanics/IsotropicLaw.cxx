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
#include "../../core/FieldOps.h"

#include <cmath>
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

/// The local shape of a field, for the refusal messages.
std::string shape_of(const Field<double>& f) {
  return "(" + std::to_string(f.extent(0)) + ", " +
         std::to_string(f.extent(1)) + ", " + std::to_string(f.extent(2)) + ")";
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
      (execution != ExecutionKind::Cuda || !cuda_execution_compiled())) {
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
  return FieldResidency::Cuda;
}

}  // namespace

/**
 * \brief Construct the law from the per-voxel Lame fields.
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in IsotropicLaw.h; this comment records only the implementation decisions.
 * The serial pass over the two fields is the loud-refusal policy (see the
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
          execution == ExecutionKind::Cuda ? FieldResidency::Cuda
                                           : FieldResidency::Host) {
  lambda_.copy_from(lambda_voxels);
  mu_.copy_from(mu_voxels);

#ifdef ALOUETTE_HAVE_GPU
  if (execution == ExecutionKind::Cuda) {
    if (!(detail::FieldOps::positive_extrema(lambda_)[0] > 0.0))
      throw std::invalid_argument("IsotropicLaw: lambda_voxels must be positive and finite");
    if (!(detail::FieldOps::positive_extrema(mu_)[0] > 0.0))
      throw std::invalid_argument("IsotropicLaw: mu_voxels must be positive and finite");
    return;
  }
#endif

  const int nx = lambda_.extent(0);
  const int ny = lambda_.extent(1);
  const int nz = lambda_.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        check_positive_finite(lambda_.host(i, j, k), i, j, k,
                              "lambda_voxels");
        check_positive_finite(mu_.host(i, j, k), i, j, k, "mu_voxels");
      }
    }
  }
}

bool IsotropicLaw::supports_execution(ExecutionKind execution) const noexcept {
  return execution == (lambda_.residency() == FieldResidency::Cuda
                          ? ExecutionKind::Cuda : ExecutionKind::Host);
}

/**
 * \brief Pointwise `sigma = C(x) : eps` over the local slab.
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in IsotropicLaw.h. The body runs in two phases, deliberately: the
 * finiteness validation completes serially (a throw must not leave a Kokkos
 * parallel region), then the kernel runs through `for_each_3d` where nothing
 * can throw. The normal components carry the trace term, the shear
 * components only `2 mu eps` (their trace contribution is zero by symmetry),
 * so the true-shear convention of the header holds by construction.
 *
 * \throws std::invalid_argument On a component-count or shape mismatch (a
 *         seam misuse; refused rather than written out of bounds).
 * \throws std::runtime_error On the first non-finite strain value.
 */
void IsotropicLaw::stress(const std::vector<Field<double>>& strain,
                          std::vector<Field<double>>& sigma) {
  const std::size_t n_components =
      static_cast<std::size_t>(kStrainComponents);
  if (strain.size() != n_components || sigma.size() != n_components) {
    throw std::invalid_argument(
        "IsotropicLaw::stress: expected " + std::to_string(n_components) +
        " strain and " + std::to_string(n_components) +
        " stress components, got " + std::to_string(strain.size()) + " and " +
        std::to_string(sigma.size()));
  }

  const int nx = lambda_.extent(0);
  const int ny = lambda_.extent(1);
  const int nz = lambda_.extent(2);
  for (int a = 0; a < kStrainComponents; ++a) {
    const Field<double>& s = strain[static_cast<std::size_t>(a)];
    if (s.extent(0) != nx || s.extent(1) != ny || s.extent(2) != nz) {
      throw std::invalid_argument(
          "IsotropicLaw::stress: strain_" + std::to_string(a) +
          " has local shape " + shape_of(s) + " but the Lame fields are " +
          shape_of(lambda_));
    }
    const Field<double>& out = sigma[static_cast<std::size_t>(a)];
    if (out.extent(0) != nx || out.extent(1) != ny || out.extent(2) != nz) {
      throw std::invalid_argument(
          "IsotropicLaw::stress: sigma_" + std::to_string(a) +
          " has local shape " + shape_of(out) + " but the Lame fields are " +
          shape_of(lambda_));
    }
  }

#ifdef ALOUETTE_HAVE_GPU
  if (lambda_.residency() == FieldResidency::Cuda) {
    using detail::DeviceExec;
    using detail::FieldAccess;
    using ConstView = detail::ConstRealView<DeviceExec>;
    Kokkos::Array<ConstView, kStrainComponents> e{};
    Kokkos::Array<detail::RealView<DeviceExec>, kStrainComponents> s{};
    for (int a = 0; a < kStrainComponents; ++a) {
      FieldAccess::check<DeviceExec>(strain[a]);
      FieldAccess::check<DeviceExec>(sigma[a]);
      e[a] = FieldAccess::view<DeviceExec>(strain[a], true);
      s[a] = FieldAccess::view<DeviceExec>(sigma[a], false);
    }
    using Range = detail::RangePolicy<DeviceExec>;
    const DeviceExec exec;
    std::size_t bad = 0;
    Kokkos::parallel_reduce("isotropic strain validation", Range(exec, 0, lambda_.size()),
        KOKKOS_LAMBDA(std::size_t i, std::size_t& acc) {
      for (int a = 0; a < kStrainComponents; ++a)
        if (!Kokkos::isfinite(e[a](i))) { ++acc; break; }
    }, bad);
    if (bad != 0) throw std::runtime_error("IsotropicLaw: CUDA strain is not finite");
    FieldAccess::check<DeviceExec>(lambda_);
    FieldAccess::check<DeviceExec>(mu_);
    const ConstView lambda = FieldAccess::view<DeviceExec>(lambda_, true);
    const ConstView mu = FieldAccess::view<DeviceExec>(mu_, true);
    Kokkos::parallel_for("isotropic stress", Range(exec, 0, lambda_.size()),
        KOKKOS_LAMBDA(std::size_t i) {
      const double ltr = lambda(i) * (e[0](i) + e[1](i) + e[2](i));
      const double two_mu = kShearFactor * mu(i);
      for (int a = 0; a < kStrainComponents; ++a)
        s[a](i) = two_mu * e[a](i) + (a < kNormalComponents ? ltr : 0.0);
    });
    for (auto& out : sigma) FieldAccess::mark_written<DeviceExec>(out);
    return;
  }
#endif

  // The loud finiteness validation of the seam contract (LocalLaw.h).
  // Serial, so the throw never escapes a parallel region (see the file
  // header); it completes before any output is written, so a refused call
  // leaves sigma untouched rather than half-written.
  for (int a = 0; a < kStrainComponents; ++a) {
    const Field<double>& s = strain[static_cast<std::size_t>(a)];
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double v = s.host(i, j, k);
          if (!std::isfinite(v)) {
            throw std::runtime_error(
                "IsotropicLaw::stress: strain_" + std::to_string(a) + "(" +
                std::to_string(i) + ", " + std::to_string(j) + ", " +
                std::to_string(k) + ") = " + std::to_string(v) +
                " is not finite (the seam's loud refusal, LocalLaw.h)");
          }
        }
      }
    }
  }

  // The kernel. Nothing here can throw (validated inputs, positive finite
  // coefficients), so it is safe inside the Kokkos parallel loop.
  for (int a = 0; a < kNormalComponents; ++a) {
    const Field<double>& ea = strain[static_cast<std::size_t>(a)];
    Field<double>& sa = sigma[static_cast<std::size_t>(a)];
    Runtime::for_each_3d(nx, ny, nz, [&](Index3D c) {
      const double tr = strain[0].host(c.i, c.j, c.k) +
                        strain[1].host(c.i, c.j, c.k) +
                        strain[2].host(c.i, c.j, c.k);
      sa.host(c.i, c.j, c.k) =
          lambda_.host(c.i, c.j, c.k) * tr +
          2.0 * mu_.host(c.i, c.j, c.k) * ea.host(c.i, c.j, c.k);
    });
  }
  for (int a = kNormalComponents; a < kStrainComponents; ++a) {
    const Field<double>& ea = strain[static_cast<std::size_t>(a)];
    Field<double>& sa = sigma[static_cast<std::size_t>(a)];
    Runtime::for_each_3d(nx, ny, nz, [&](Index3D c) {
      sa.host(c.i, c.j, c.k) =
          2.0 * mu_.host(c.i, c.j, c.k) * ea.host(c.i, c.j, c.k);
    });
  }
}

/**
 * \brief Whether this law can produce the consistent tangent: yes --
 *        the isotropic stiffness is its own exact tangent (declaration
 *        documentation in IsotropicLaw.h).
 * \return Always true (Host and CUDA).
 */
bool IsotropicLaw::supports_tangent() const {
  return true;
}

/**
 * \brief Pointwise `sigma = C(x) : eps` plus the exact per-voxel tangent
 *        `K = C(x)` (declaration documentation in IsotropicLaw.h).
 *
 * The body delegates the stress to `stress()` -- so the stress and the
 * tangent can never disagree, and the loud-refusal validation is shared --
 * and then fills the 36 tangent entries from the voxel `(lambda, mu)`.
 * Two phases, deliberately (the `stress()` discipline): every validation
 * completes serially before anything writes, then the kernels run
 * where nothing can throw (a throw out of a Kokkos parallel region would
 * be undefined behaviour).
 *
 * \throws std::invalid_argument On a tangent-vector shape or residency
 *         mismatch (the seam misuse), before any output is written.
 * \throws std::runtime_error On the first non-finite strain value (from
 *         `stress()`).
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
  // Shape and residency validation BEFORE any output is written (and BEFORE
  // any CUDA early return; a refused call leaves sigma and tangent untouched).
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

  // The stress: exactly stress()'s arithmetic (its validation included).
  stress(strain, sigma);

#ifdef ALOUETTE_HAVE_GPU
  if (res == FieldResidency::Cuda) {
    using detail::DeviceExec;
    using detail::FieldAccess;
    using ConstView = detail::ConstRealView<DeviceExec>;
    Kokkos::Array<double*, kTangentComponents> k_ptrs{};
    for (int a = 0; a < kTangentComponents; ++a) {
      Field<double>& t = tangent[static_cast<std::size_t>(a)];
      FieldAccess::check<DeviceExec>(t);
      k_ptrs[a] = FieldAccess::view<DeviceExec>(t, false).data();
    }
    FieldAccess::check<DeviceExec>(lambda_);
    FieldAccess::check<DeviceExec>(mu_);
    const ConstView lambda = FieldAccess::view<DeviceExec>(lambda_, true);
    const ConstView mu = FieldAccess::view<DeviceExec>(mu_, true);
    const double* lam_ptr = lambda.data();
    const double* mu_ptr = mu.data();
    using Range = detail::RangePolicy<DeviceExec>;
    const DeviceExec exec;
    Kokkos::parallel_for("isotropic tangent", Range(exec, 0, lambda_.size()),
        KOKKOS_LAMBDA(std::size_t i) {
      const double lam = lam_ptr[i];
      const double two_mu = kShearFactor * mu_ptr[i];
      const double diag = lam + two_mu;
      for (int a = 0; a < kStrainComponents; ++a) {
        for (int b = 0; b < kStrainComponents; ++b) {
          double val = 0.0;
          if (a < kNormalComponents && b < kNormalComponents) {
            val = (a == b) ? diag : lam;
          } else if (a == b) {
            val = two_mu;
          }
          k_ptrs[a * kStrainComponents + b][i] = val;
        }
      }
    });
    for (auto& t : tangent) FieldAccess::mark_written<DeviceExec>(t);
    return;
  }
#endif

  // The tangent: C(x) in the stored TRUE-shear convention, per voxel. The
  // three branches mirror `sigma = lambda tr(eps) I + 2 mu eps`: the normal
  // block carries lambda off-diagonal, the shear diagonal carries 2 mu,
  // and every other entry is structurally zero.
  for (int a = 0; a < kStrainComponents; ++a) {
    for (int b = 0; b < kStrainComponents; ++b) {
      Field<double>& t =
          tangent[static_cast<std::size_t>(a * kStrainComponents + b)];
      Runtime::for_each_3d(nx, ny, nz, [&](Index3D c) {
        const double lambda = lambda_.host(c.i, c.j, c.k);
        const double mu = mu_.host(c.i, c.j, c.k);
        double value = 0.0;
        if (a < kNormalComponents && b < kNormalComponents) {
          value = (a == b) ? lambda + kShearFactor * mu : lambda;
        } else if (a == b) {
          value = kShearFactor * mu;
        }
        t.host(c.i, c.j, c.k) = value;
      });
    }
  }
}

}  // namespace mechanics
}  // namespace homogenization
}  // namespace alouette
