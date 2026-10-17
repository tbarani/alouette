// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file MgisLaw.h
 * \brief The MFront/MGIS constitutive adapter: one behaviour library, one
 *        1:1 material data manager whose integration points ARE the local
 *        slab's voxels, driven through the LocalLaw seam.
 * \author Tommaso Barani
 *
 * docs/DESIGN_M5_ELASTICITY.md D1/D9/§3(g): the cell's fixed point is
 * agnostic of where sigma comes from, and this class is the MGIS side of
 * that seam. The plan's "integration points are voxels; borrow your
 * buffers, no copying" is taken literally: the manager is sized to the
 * LOCAL slab (each rank constructs its own law over its own extents -- the
 * adapter is collective-free, the SPMD pattern), one manager for all
 * voxels, 1:1, and phase differences enter through SPATIALLY VARYING
 * material properties written into the manager's own per-point property
 * storage. Per-phase managers (needed only when phases run different
 * behaviour libraries) are the recorded v2 extension, with their
 * compaction copy measured when they come (§3(g)-ii).
 *
 * THE BORROWED-BUFFER CONTRACT, ADAPTER-LOCAL (D9): the manager OWNS the
 * point-major storage (s0/s1 state spans, the K array); the repack between
 * the cell's per-component Fields and the manager's point-major spans
 * happens at THIS boundary (the measured permutation, §3(g)-vi) and writes
 * the manager's spans DIRECTLY -- no intermediate copy sits between the
 * repack and the integrate call, and the mgis.adapter_contract gate proves
 * it on this class's own memory through the read-only manager() accessor.
 *
 * THE MEASURED CONVENTIONS (§3(g)-iii, the 2026-10-16 smoke test against
 * tfel 5.2.0-dev / MGIS master, all pinned by mgis.adapter_contract):
 * gradients and thermodynamic forces are 6-component in the TFEL order
 * (xx, yy, zz, xy, xz, yz) with TRUE tensor shear components
 * (sigma_xy = 2 mu eps_xy, verified); K is the 36-entry 6x6 tangent with
 * sigma_a = K_ab eps_b on those components (K[21] = 2 mu); the strides are
 * 6/6/36 under Tridimensional; integrate returns 1 on success; MFront
 * declares Temperature as an external state variable on every behaviour
 * and it MUST be set or the first integration throws.
 *
 * THE RESTART DISCIPLINE (§3(g)-v): every stress()/stress_and_tangent()
 * call integrates FROM s0 -- within one cell solve the iterates are
 * candidate strains for the same step, so the internal state must not
 * accumulate across iterations. MGIS's update() promotes s0 <- s1 (verified
 * against the source; the master header comment claims the opposite
 * direction, an upstream documentation defect recorded in the note). THIS
 * class never calls update() implicitly: the pseudo-time driver promotes
 * between steps through commit().
 *
 * THE HYPOTHESIS MAP: a 2D cell run (Nz = 1) uses Tridimensional -- the
 * generalized-plane-strain constraint is the cell's (eps_zz pinned to
 * zero in the gradients it hands the law), and the anti-plane block stays
 * expressible. MGIS's PlaneStrain is exposed for the 4-component worlds
 * (order (xx, yy, zz, xy), eps_zz = 0): under it the anti-plane
 * components are NOT expressible -- a PERMANENT hypothesis limitation,
 * recorded in the note §9 -- and this class refuses them loudly rather
 * than silently dropping them.
 *
 * This header exists only under ALOUETTE_WITH_MGIS=ON (D10); it includes
 * the MGIS headers because its members need complete types (the
 * HeffteBackend.h precedent).
 */
#pragma once

#include "alouette/core/Field.h"
#include "alouette/homogenization/mechanics/LocalLaw.h"

#include "MGIS/Behaviour/Behaviour.hxx"
#include "MGIS/Behaviour/Integrate.hxx"
#include "MGIS/Behaviour/MaterialDataManager.hxx"

#include <map>
#include <string>
#include <vector>

namespace alouette {
namespace materials {

/// The modelling hypothesis the behaviour is integrated under. A 2D cell
/// run uses Tridimensional (Nz = 1, the cell pins eps_zz = 0); MGIS's
/// PlaneStrain is the 4-component (xx, yy, zz, xy) form, which CANNOT
/// express the anti-plane components (note §9, pinned by
/// mgis.adapter_contract).
enum class MgisHypothesis { Tridimensional, PlaneStrain };

/**
 * \brief The MFront/MGIS constitutive adapter over ONE 1:1 manager.
 *
 * The manager's integration points are the local slab's voxels, in the
 * Field's own storage order (x-fastest, the same layout the I/O layer
 * uses); the repack at this boundary is the only layout translation.
 */
class MgisLaw : public homogenization::mechanics::LocalLaw {
 public:
  /**
   * \brief Constructor: load the behaviour and size the manager to the
   *        local slab.
   *
   * \param nx, ny, nz  The LOCAL slab extents (the same slab the cell
   *                    owns; each rank constructs its own law).
   * \param library_path   The behaviour library (.so) path -- absolute;
   *                       the tests pass the build-tree path, the example
   *                       documents its own discovery (D11).
   * \param behaviour_name  The behaviour inside the library.
   * \param hypothesis   The modelling hypothesis.
   * \param time_step    The pseudo-time step dt handed to integrate()
   *                     (rate-independent behaviours ignore it; the creep
   *                     gates scale with it). Change it between pseudo-steps
   *                     through set_time_step().
   * \param material_properties  Per-voxel material properties by their
   *                             MGIS names (e.g. "YoungModulus"), the
   *                             LOCAL-slab fields. An empty map serves a
   *                             behaviour whose defaults suffice.
   * \param temperature  The temperature written to the Temperature
   *                     external state variable on every voxel (a
   *                     constant; the per-voxel field is the v2).
   * \throws std::runtime_error On a failed library/behaviour load (the
   *         MGIS error, with the paths named), an unknown property name
   *         (mapped from the manager's span lookup, the name quoted), a
   *         property field whose extents disagree with the slab (a named
   *         refusal -- a silent broadcast would poison the solve
   *         invisibly), or a non-physical time step.
   */
  MgisLaw(int nx, int ny, int nz, const std::string& library_path,
          const std::string& behaviour_name, MgisHypothesis hypothesis,
          double time_step,
          const std::map<std::string, Field<double>>& material_properties,
          double temperature = 293.15);

  /**
   * \brief Set the pseudo-time step for the next integrate() calls.
   * \param dt The time step (positive, finite).
   * \throws std::invalid_argument On a non-physical value.
   */
  void set_time_step(double dt);

  /**
   * \brief Promote the state: s0 <- s1 (the verified update() direction).
   *
   * The pseudo-time driver calls this BETWEEN steps, after a converged
   * solve; within a step the adapter keeps re-integrating from s0.
   */
  void commit();

  /**
   * \brief Read-only access to the underlying manager -- the
   *        mgis.adapter_contract gate's pointer-identity proof.
   *
   * The gate checks, on THIS object's own memory, that the spans handed
   * to integrate() are the manager's storage (no copy between the repack
   * and the integration), that the strides are the measured 6/6/36, and
   * that the external state variables are set per point.
   *
   * \return The manager (borrowed, read-only by contract).
   */
  const mgis::behaviour::MaterialDataManager& manager() const {
    return manager_;
  }

  /// \brief The loaded behaviour's metadata (name, hypothesis, ...).
  /// \return The behaviour struct (borrowed, read-only).
  const mgis::behaviour::Behaviour& behaviour() const { return behaviour_; }

  /**
   * \brief The plain stress path (INTEGRATION_NO_TANGENT_OPERATOR):
   *        repack, integrate from s0, repack back. No tangent is paid for.
   *
   * \param strain The per-voxel strain components (read-only, the
   *               caller's buffers).
   * \param sigma  OUT: the stress components (overwritten).
   * \throws std::runtime_error On a failed integration or a non-finite
   *         input (a loud refusal, never a silent value).
   */
  void stress(const std::vector<Field<double>>& strain,
              std::vector<Field<double>>& sigma) override;

  /**
   * \brief The tangent gate for the Newton driver (note D13).
   * \return Always true: the MGIS consistent-tangent integration backs
   *         this law.
   */
  bool supports_tangent() const override { return true; }

  /**
   * \brief The tangent path (INTEGRATION_CONSISTENT_TANGENT_OPERATOR):
   *        stress plus the 36-component per-voxel tangent K[a*6+b],
   *        sigma_a = K_ab eps_b on the TFEL TRUE shear components.
   *
   * \param strain  The per-voxel strain components (read-only).
   * \param sigma   OUT: the stress components (overwritten).
   * \param tangent OUT: the 36 per-voxel tangent components (resized by
   *                the callee).
   * \throws std::runtime_error On a failed integration or a non-finite
   *         input.
   */
  void stress_and_tangent(const std::vector<Field<double>>& strain,
                          std::vector<Field<double>>& sigma,
                          std::vector<Field<double>>& tangent) override;

 private:
  // The repack at this boundary (the measured permutation): the manager's
  // point-major spans written directly from/to the per-component Fields.
  void pack_gradients(const std::vector<Field<double>>& strain) const;
  void unpack_forces(std::vector<Field<double>>& sigma) const;
  void unpack_forces_and_tangent(std::vector<Field<double>>& sigma,
                                 std::vector<Field<double>>& tangent) const;

  // The per-call common path (set the gradients, integrate, check the
  // status) is the .cxx-local integrate_from_s0, called from BOTH
  // non-const public paths: MGIS's integrate() takes a MUTABLE
  // MaterialDataManager& (measured -- no const overload exists in MGIS
  // master), so the shared path cannot be a const member. The earlier
  // const-qualified declaration here was un-implementable (found by the
  // adapter's implementation, 2026-10-17) and is REMOVED rather than
  // de-constened: a declared-but-undefined private method is a latent
  // trap, and the helper is file-local by design.

  int nx_, ny_, nz_;
  int ng_;  ///< the MGIS component count (6 Tridimensional, 4 PlaneStrain)
  mgis::behaviour::Hypothesis hypothesis_;
  double dt_;
  double temperature_;
  mgis::behaviour::Behaviour behaviour_;
  mgis::behaviour::MaterialDataManager manager_;
};

}  // namespace materials
}  // namespace alouette
