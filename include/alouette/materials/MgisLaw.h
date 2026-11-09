// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file MgisLaw.h
 * \brief The MFront/MGIS constitutive adapter: one behaviour library, one
 *        1:1 material data manager whose integration points ARE the local
 *        slab's voxels, driven through the LocalLaw seam.
 * \author Tommaso Barani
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
   *                     checks scale with it). Change it between pseudo-steps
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
   *        mgis.adapter_contract check's pointer-identity proof.
   *
   * The check verifies, on THIS object's own memory, that the spans handed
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
   * \brief The tangent check for the Newton driver (note D13).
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
