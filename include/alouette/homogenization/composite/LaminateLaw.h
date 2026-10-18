// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file LaminateLaw.h
 * \brief The M6 elastic composite: the rank-one laminate effective
 *        stiffness per interface voxel, as a LocalLaw on the M5 seam.
 * \author Tommaso Barani
 *
 * docs/DESIGN_M6_PIPELINE.md D4 (reviewed): for a voxel crossed by a planar
 * interface with fractions (f_1, f_2) and unit normal n, the laminate
 * effective stiffness is defined by traction continuity and Hadamard
 * compatibility (the note sec 3.1, after Lendvai–Kabel–Schneider 2026):
 *
 *   eps_1 = ⟨eps⟩ + f_2 (a ⊗^s n),   eps_2 = ⟨eps⟩ - f_1 (a ⊗^s n),
 *   (f_2 D(C_1) + f_1 D(C_2)) a = ([C_2 - C_1] : ⟨eps⟩) n,
 *       with D(C)_ik = C_ijkl n_j n_l  and  (a ⊗^s n) = (a⊗n + n⊗a)/2,
 *   ⟨sigma⟩ = (f_1 C_1 + f_2 C_2) : ⟨eps⟩
 *             + f_1 f_2 (C_1 - C_2) : (a ⊗^s n).
 *
 * The system is LINEAR in ⟨eps⟩, so the effective law sigma = C* : eps is a
 * fixed per-voxel stiffness: this class assembles C*(x) ONCE at construction
 * (six 3x3 solves per band voxel, one per strain basis vector) and `stress()`
 * is a pointwise contraction -- the IsotropicLaw cost class (the note's D4).
 * The result is ANISOTROPIC (transversely isotropic about n): neither the
 * arithmetic nor the harmonic mean, which survive only in the decoupled modi
 * (the Backus forms the rule gate pins).
 *
 * THE SEAM: the M5 `LocalLaw` was built C-agnostic (the anti-plane gate's
 * test-local law proved the path), and the compositing theorems are
 * VOXEL-CENTERED results -- M5's scheme is exactly that regime (the note
 * sec 3.4, R8), which is why this law rides the seam rather than extending
 * the (lam, mu) voxel-field constructor, which cannot express an anisotropic
 * voxel.
 *
 * THE CONVENTIONS: the TFEL component order (xx, yy, zz, xy, xz, yz) with TRUE
 * tensor shear components throughout (the measured M5 sec 3(g)-iii
 * convention); pure-phase voxels (f in {0, 1}) get their phase's exact
 * isotropic stiffness; the composite is LINEAR, so the consistent tangent IS
 * C* and `supports_tangent()` is true by construction.
 *
 * THE DEGENERACY RECORD (the note sec 3.5): at extreme contrasts (a phase
 * -> void, or -> rigid) the laminate degenerates and compositing can be
 * worse than plain voxels (the literature's measured caveat); the rule
 * selection is the CALLER's named choice, and `stiffness_ratio()` is the
 * diagnostic that makes the choice auditable -- never a silent rule switch.
 */
#pragma once

#include "alouette/core/Field.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/homogenization/mechanics/LocalLaw.h"

#include <vector>

namespace alouette {
namespace homogenization {
namespace composite {

/**
 * \brief The rank-one laminate composite law over one snapshot's interface
 *        geometry.
 *
 * Constructed per snapshot (with the geometry the PhaseFieldMap produced);
 * the per-voxel C* is assembled once, at construction.
 */
class LaminateLaw : public homogenization::mechanics::LocalLaw {
 public:
  /**
   * \brief Constructor: the geometry + the two phases' isotropic constants.
   *
   * \param geometry The interface geometry (this snapshot's; the fractions
   *                 and the normals; borrowed, read-only, must outlive the
   *                 law only through the constructor -- C* is assembled
   *                 here and the geometry is not retained).
   * \param lambda1, mu1  Phase 1's isotropic Lamé coefficients.
   * \param lambda2, mu2  Phase 2's isotropic Lamé coefficients.
   * \throws std::invalid_argument On non-physical Lamé coefficients (the
   *         ellipticity requirement: `mu > 0`, `3 lam + 2 mu > 0` for both
   *         phases), geometry fields of disagreeing extents, or a band
   *         voxel whose fraction lies outside [0, 1] (the geometry is
   *         inconsistent with the band definition -- a loud refusal).
   */
  LaminateLaw(const InterfaceGeometry& geometry, double lambda1, double mu1,
              double lambda2, double mu2);

  /**
   * \brief The pointwise laminate stress: `sigma_a = C*_{ab}(x) eps_b`.
   *
   * \param strain The 6 per-voxel strain components (read-only, the TFEL
   *              order, TRUE shears).
   * \param sigma  OUT: the 6 stress components (overwritten).
   * \throws std::invalid_argument On a wrong component count or a slab
   *         shape mismatch; std::runtime_error on the first non-finite
   *         strain value (the seam's loud refusal).
   */
  void stress(const std::vector<Field<double>>& strain,
              std::vector<Field<double>>& sigma) override;

  /// The composite is linear: the consistent tangent exists by construction.
  /// \return Always true (C* IS the tangent).
  bool supports_tangent() const override { return true; }

  /**
   * \brief The stress AND the tangent: the tangent IS the assembled C*.
   *
   * \param strain  The strain components (read-only).
   * \param sigma   OUT: the stress components (overwritten; identical to
   *                `stress()`).
   * \param tangent OUT: the 36 per-voxel tangent components K[a*6+b],
   *                row-major, `sigma_a = K_ab eps_b` (resized by the callee;
   *                a copy of the assembled C* fields).
   * \throws as `stress()`.
   */
  void stress_and_tangent(const std::vector<Field<double>>& strain,
                          std::vector<Field<double>>& sigma,
                          std::vector<Field<double>>& tangent) override;

  /**
   * \brief The phases' stiffness-scale ratio (the degeneracy diagnostic, the
   *        note sec 3.5): `max(lam+2mu)/min(lam+2mu)` over the two phases.
   *
   * The caller reads it to audit the rule choice (the laminate is the
   * finite-contrast rule; the void/rigid degenerate limits are the
   * literature's recorded caveat). This is a DIAGNOSTIC, never a silent
   * rule switch.
   *
   * \return The stiffness ratio (>= 1).
   */
  double stiffness_ratio() const { return stiffness_ratio_; }

  /**
   * \brief The band voxel count of the construction (the results-JSON
   *        monitor; matches the geometry's count).
   * \return The count (>= 0; INCLUDES the sub-floor fallback voxels --
   *         they are interface voxels whose fraction was replaced, the
   *         fb(t) correlate counts them).
   */
  long band_voxels() const { return band_voxels_; }

 private:
  /// The assembled per-voxel C*: 36 fields, row-major K[a*6+b].
  std::vector<Field<double>> cstar_;
  double stiffness_ratio_;
  long band_voxels_;
};

}  // namespace composite
}  // namespace homogenization
}  // namespace alouette
