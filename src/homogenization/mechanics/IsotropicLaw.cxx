// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file IsotropicLaw.cxx
 * \brief The built-in isotropic local law of the M5 tensor cell solver: the
 *        implementation.
 * \author Tommaso Barani
 *
 * VOXEL-CENTERED SAMPLING IS THE DESIGN DECISION, not an implementation
 * shortcut (docs/DESIGN_M5_ELASTICITY.md section 3(b), v3). Evaluating every
 * constitutive product at the voxel centre with the voxel's own phase
 * constants is the structure under which the voxel-aligned laminate's FULL
 * closed form is EXACT -- every component, every load, every contrast, zero
 * interface corrections (the section's exactness theorem). The M4-style
 * face/bond sampling was derived and REJECTED for the tensor path: it
 * reproduces the series/parallel scalars exactly but misses the coupling
 * stiffnesses at O(1/N) -- it survives only as the `m5.laminate_teeth`
 * negative control inside the test. That rejection is why this file has no
 * faces, no halos and no history: `sigma = C(x) : eps`, pointwise, stateless
 * and O(n) -- and it is also why the tensor driver needs no real-space
 * stencil anywhere.
 *
 * The storage convention is TFEL's (xx, yy, zz, xy, xz, yz) with TRUE
 * tensorial shear components (measured, note section 3(g)-iii):
 * `sigma_xy = 2 mu eps_xy` EXACTLY, written once, here. Nothing downstream
 * may re-introduce an engineering-shear factor.
 *
 * Validation is the seam's loud-refusal policy (LocalLaw.h): a non-positive
 * or non-finite Lame coefficient is refused at construction -- the failure
 * this kills is a NaN that propagates into a plausible-looking `C*` -- and a
 * non-finite strain is refused at evaluation, naming the first offending
 * voxel. Both checks run SERIALLY, deliberately: `for_each_3d` is a Kokkos
 * (OpenMP) parallel loop on this build and a throw out of a parallel region
 * is undefined behaviour, so every refusal completes before the kernel runs.
 */
#include "alouette/homogenization/mechanics/IsotropicLaw.h"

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
                           const Field<double>& mu_voxels)
    : lambda_(lambda_voxels), mu_(mu_voxels) {
  if (lambda_voxels.extent(0) != mu_voxels.extent(0) ||
      lambda_voxels.extent(1) != mu_voxels.extent(1) ||
      lambda_voxels.extent(2) != mu_voxels.extent(2)) {
    throw std::invalid_argument(
        "IsotropicLaw: lambda_voxels has local shape " +
        shape_of(lambda_voxels) + " but mu_voxels has local shape " +
        shape_of(mu_voxels));
  }

  const int nx = lambda_voxels.extent(0);
  const int ny = lambda_voxels.extent(1);
  const int nz = lambda_voxels.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        check_positive_finite(lambda_voxels.host(i, j, k), i, j, k,
                              "lambda_voxels");
        check_positive_finite(mu_voxels.host(i, j, k), i, j, k, "mu_voxels");
      }
    }
  }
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

}  // namespace mechanics
}  // namespace homogenization
}  // namespace alouette
