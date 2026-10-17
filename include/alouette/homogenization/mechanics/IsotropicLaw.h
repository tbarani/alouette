// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file IsotropicLaw.h
 * \brief The built-in isotropic local law of the M5 tensor cell solver.
 * \author Tommaso Barani
 *
 * The fast path every linear gate uses: sigma = C(x) : eps, pointwise at
 * VOXEL CENTRES, with C isotropic per voxel -- sigma_ij = lambda(x)
 * eps_mm delta_ij + 2 mu(x) eps_ij. The voxel-centered sampling IS the
 * design decision (docs/DESIGN_M5_ELASTICITY.md section 3(b), v3: the
 * structure under which the voxel-aligned laminate's full closed form is
 * exact with zero interface corrections; the M4-style face sampling is the
 * rejected alternative and lives only as the m5.laminate_teeth negative
 * control, in the test).
 *
 * No faces, no halos, no history: the law is stateless and O(n) per call.
 * The stress storage convention is TFEL's (xx, yy, zz, xy, xz, yz) with
 * TRUE tensor shear components -- sigma_xy = 2 mu eps_xy exactly.
 */
#pragma once

#include "alouette/homogenization/mechanics/LocalLaw.h"

namespace alouette {
namespace homogenization {
namespace mechanics {

/**
 * \brief The built-in isotropic constitutive law.
 *
 * Evaluates sigma = C(x) : eps pointwise from the per-voxel Lamé fields.
 * The fields are borrowed (read-only) and must outlive the law.
 */
class IsotropicLaw : public LocalLaw {
 public:
  /**
   * \brief Construct the law from the per-voxel Lamé coefficients.
   * \param lambda_voxels The first Lamé coefficient per voxel (local slab).
   * \param mu_voxels     The shear modulus per voxel (local slab).
   * \throws std::invalid_argument On extent mismatch between the two
   *         fields, or on any non-positive or non-finite coefficient
   *         (a non-physical stiffness is a loud refusal, not a NaN that
   *         propagates into a plausible-looking C*).
   */
  IsotropicLaw(const Field<double>& lambda_voxels, const Field<double>& mu_voxels);

  /**
   * \brief Pointwise sigma = C(x) : eps over the local slab.
   * \param strain The 6 strain components (read-only).
   * \param sigma  OUT: the 6 stress components (overwritten).
   * \throws std::runtime_error On a non-finite strain value (the loud
   *         refusal of the seam contract).
   */
  void stress(const std::vector<Field<double>>& strain,
              std::vector<Field<double>>& sigma) override;

  /**
   * \brief Whether this law can produce the consistent tangent.
   *
   * The isotropic stiffness is its own exact tangent, constant per voxel,
   * so this law serves the D13 Newton driver's v1 homogeneous scope.
   *
   * \return Always true.
   */
  bool supports_tangent() const override;

  /**
   * \brief Pointwise `sigma = C(x) : eps` AND the exact per-voxel tangent
   *        `K = C(x)` (the D13 Newton driver's input).
   *
   * `sigma` is exactly the stress() result: stress() runs first, so the
   * two entry points cannot disagree. The tangent is each voxel's isotropic
   * stiffness in the stored TRUE-shear convention -- `lambda + 2 mu` on the
   * normal diagonal, `lambda` off it, `2 mu` on the shear diagonal, zero
   * elsewhere -- so `sigma_a = K_ab eps_b` holds pointwise by construction
   * (the measured MFront/MGIS convention, note section 3(g)-iii).
   *
   * \param strain  The 6 strain components (read-only).
   * \param sigma   OUT: the 6 stress components (overwritten).
   * \param tangent OUT: the 36 per-voxel tangent components `K[a*6+b]`,
   *                row-major, each a local-slab `Field<double>`; rebuilt
   *                when the caller does not already pass 36 entries.
   * \throws std::invalid_argument On a component-count or shape mismatch.
   * \throws std::runtime_error On the first non-finite strain value (the
   *         seam's loud refusal, raised by stress()).
   */
  void stress_and_tangent(const std::vector<Field<double>>& strain,
                          std::vector<Field<double>>& sigma,
                          std::vector<Field<double>>& tangent) override;

 private:
  const Field<double>& lambda_;
  const Field<double>& mu_;
};

}  // namespace mechanics
}  // namespace homogenization
}  // namespace alouette
