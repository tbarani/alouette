// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file LocalLaw.h
 * \brief The constitutive seam of the M5 tensor cell solver: strain in,
 *        stress out, per voxel -- with no MGIS type in sight.
 * \author Tommaso Barani
 *
 * docs/DESIGN_M5_ELASTICITY.md D9: the cell's fixed point is agnostic of
 * where sigma comes from. The built-in isotropic law (IsotropicLaw.h) is
 * the fast path every linear gate uses; materials::MgisLaw (built only
 * under ALOUETTE_WITH_MGIS=ON) implements the SAME seam over one MGIS
 * manager whose integration points are the voxels, 1:1 (the plan's
 * "integration points are voxels; borrow your buffers"). Because the seam
 * is C-agnostic, the anti-plane reduction gate rides it with a test-local
 * law for an anisotropic stiffness the built-in path does not carry (v1).
 *
 * The interface is BULK over the local slab's per-component Fields: both
 * implementations are vectorized over voxels, so per-point virtual calls
 * would be a cost with no benefit. The MGIS adapter owns its point-major
 * staging buffers internally and repacks at its own boundary (the
 * measured permutation, note section 3(g)-vi) -- the borrow contract's
 * pointer-identity proof is adapter-local.
 *
 * v1 shipped stress() only. The tangent joined the interface with the
 * Newton driver (note D13, phase two): supports_tangent() gates it, the
 * MGIS IntegrationType maps onto it (INTEGRATION_NO_TANGENT_OPERATOR on
 * the plain path, INTEGRATION_CONSISTENT_TANGENT_OPERATOR on the Newton
 * path), and the default implementation refuses loudly so a tangent-less
 * law can never silently serve a constant.
 */
#pragma once

#include "alouette/core/Field.h"

#include <stdexcept>
#include <vector>

namespace alouette {
namespace homogenization {
namespace mechanics {

/// The number of symmetric strain/stress components carried everywhere.
/// The order is TFEL's (xx, yy, zz, xy, xz, yz) with TRUE tensor shear
/// components (never doubled; measured, note section 3(g)-iii). A 2D run
/// (Nz = 1) carries all six with eps_zz == 0: at kz = 0 the operator's
/// zz row and column vanish, so the generalized-plane-strain component
/// set {11, 22, 12, 13, 23} decouples for free (note section 2).
inline constexpr int kStrainComponents = 6;

/**
 * \brief The constitutive seam of the tensor cell solver.
 *
 * Implementations evaluate the stress over the whole local slab from the
 * strain components. The buffers are the CALLER's; nothing is copied in
 * or out of the law beyond them.
 */
class LocalLaw {
 public:
  virtual ~LocalLaw() = default;

  /**
   * \brief Evaluate the stress on the whole local slab.
   *
   * The restart discipline is the LAW's own (note section 3(g)-v): every
   * call re-integrates from the step's s0 -- within one cell solve the
   * fixed-point (or Newton) iterates are CANDIDATE strains for the same
   * step, so the internal state must not accumulate across iterations.
   * Promote the state between pseudo-steps through the law's own commit
   * (MGIS update; materials::MgisLaw::commit).
   *
   * \param strain The kStrainComponents per-voxel strain components
   *               (read-only, the caller's buffers).
   * \param sigma  OUT: the kStrainComponents stress components, the same
   *               order (overwritten).
   * \throws std::runtime_error (implementations) on a non-finite input or
   *         a failed integration -- a loud refusal, never a silent value.
   */
  virtual void stress(const std::vector<Field<double>>& strain,
                      std::vector<Field<double>>& sigma) = 0;

  /**
   * \brief Whether this law can produce the consistent tangent.
   *
   * The Newton driver (MechanicsCell::solve_newton, note D13) requires a
   * law that answers true; the plain fixed point never asks.
   *
   * \return false by default.
   */
  virtual bool supports_tangent() const { return false; }

  /**
   * \brief Evaluate the stress AND the consistent tangent over the whole
   *        local slab (the Newton driver's input, note D13; the MGIS path
   *        maps this to INTEGRATION_CONSISTENT_TANGENT_OPERATOR).
   *
   * \param strain  The kStrainComponents strain components (read-only).
   * \param sigma   OUT: the stress components (overwritten).
   * \param tangent OUT: the 36 per-voxel tangent components, K[a*6+b]
   *                row-major with sigma_a = K_ab eps_b on the TFEL TRUE
   *                shear components (so the shear-shear diagonal reads
   *                2 mu, note section 3(g)-iii). Resized by the callee.
   * \throws std::logic_error If the law supports no tangent (the default
   *         implementation -- a loud refusal, never a silent constant).
   */
  virtual void stress_and_tangent(const std::vector<Field<double>>& strain,
                                  std::vector<Field<double>>& sigma,
                                  std::vector<Field<double>>& tangent) {
    (void)strain;
    (void)sigma;
    (void)tangent;
    throw std::logic_error(
        "LocalLaw::stress_and_tangent: this law supports no tangent");
  }
};

}  // namespace mechanics
}  // namespace homogenization
}  // namespace alouette
