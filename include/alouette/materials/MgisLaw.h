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
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/mechanics/LocalLaw.h"

#include "MGIS/Behaviour/Behaviour.hxx"
#include "MGIS/Behaviour/Integrate.hxx"
#include "MGIS/Behaviour/MaterialDataManager.hxx"

#include <array>
#include <map>
#include <memory>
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

/// Stress measure used for finite-strain MFront behaviours.
enum class MgisFiniteStrainStress { PK1, Cauchy, PK2 };

/**
 * \brief The MFront/MGIS constitutive adapter over ONE 1:1 manager.
 *
 * The manager's integration points are the local slab's voxels, in the
 * Field's own storage order (x-fastest, the same layout the I/O layer
 * uses); the repack at this boundary is the only layout translation.
 *
 * Supports small-strain and finite-strain behaviours, per-voxel external
 * state variables (including Temperature), internal state variable
 * extraction/seeding, parallel HDF5 state checkpointing, and crystal
 * orientation rotations (uniform or per-voxel).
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
   *                     external state variable on every voxel.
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
   * \brief Set a uniform temperature on the Temperature external state variable.
   *
   * \param temperature Temperature value (finite).
   * \param update_s0   If true, write to both s1 and s0; otherwise write to s1 only.
   * \throws std::invalid_argument If `temperature` is non-finite.
   * \throws std::runtime_error If the behaviour declares no Temperature ESV.
   */
  void set_temperature(double temperature, bool update_s0 = false);

  /**
   * \brief Set a per-voxel temperature field on the Temperature external state variable.
   *
   * \param temperature Host-resident local-slab field of shape `(nx_, ny_, nz_)`.
   * \param update_s0   If true, write to both s1 and s0; otherwise write to s1 only.
   * \throws std::invalid_argument On shape mismatch, non-Host residency, or non-finite values.
   * \throws std::runtime_error If the behaviour declares no Temperature ESV.
   */
  void set_temperature(const Field<double>& temperature, bool update_s0 = false);

  /**
   * \brief Set a uniform scalar value on an arbitrary external state variable.
   *
   * \param name      External state variable name declared by the behaviour.
   * \param value     Scalar value (finite).
   * \param update_s0 If true, write to both s1 and s0; otherwise write to s1 only.
   * \throws std::invalid_argument If `value` is non-finite or the ESV is not scalar.
   * \throws std::runtime_error If `name` is not declared in `behaviour_->esvs`.
   */
  void set_external_state_variable(const std::string& name, double value,
                                   bool update_s0 = false);

  /**
   * \brief Set a per-voxel field on an arbitrary external state variable.
   *
   * \param name      External state variable name declared by the behaviour.
   * \param field     Host-resident local-slab field of shape `(nx_, ny_, nz_)`.
   * \param update_s0 If true, write to both s1 and s0; otherwise write to s1 only.
   * \throws std::invalid_argument On shape mismatch, non-Host residency, non-finite values, or non-scalar ESV.
   * \throws std::runtime_error If `name` is not declared in `behaviour_->esvs`.
   */
  void set_external_state_variable(const std::string& name,
                                   const Field<double>& field,
                                   bool update_s0 = false);

  /**
   * \brief List all declared internal state variable names in declaration order.
   * \return Vector of ISV names.
   */
  std::vector<std::string> internal_state_variable_names() const;

  /**
   * \brief Query the number of scalar components of an internal state variable.
   *
   * \param name Internal state variable name.
   * \return Component count under the active modelling hypothesis.
   * \throws std::invalid_argument If `name` is not declared in `behaviour_->isvs`.
   */
  int internal_state_variable_components(const std::string& name) const;

  /**
   * \brief Extract one component of an internal state variable as a Host Field.
   *
   * \param name      Internal state variable name.
   * \param component Zero-based component index.
   * \param committed If true, read from committed state s0; otherwise read from s1.
   * \return Host-resident Field of shape `(nx_, ny_, nz_)`.
   * \throws std::invalid_argument If `name` is not declared.
   * \throws std::out_of_range If `component` is out of bounds.
   */
  Field<double> internal_state_variable(const std::string& name,
                                        int component = 0,
                                        bool committed = false) const;

  /**
   * \brief Seed one component of an internal state variable from a Host Field.
   *
   * \param name           Internal state variable name.
   * \param field          Host-resident local-slab field of shape `(nx_, ny_, nz_)`.
   * \param component      Zero-based component index.
   * \param also_commit_s0 If true, write to both s1 and s0; otherwise write to s1 only.
   * \throws std::invalid_argument On unknown ISV, shape mismatch, non-Host residency, or non-finite values.
   * \throws std::out_of_range If `component` is out of bounds.
   */
  void set_internal_state_variable(const std::string& name,
                                   const Field<double>& field,
                                   int component = 0,
                                   bool also_commit_s0 = true);

  /**
   * \brief Collectively save committed s0 state to a parallel HDF5 checkpoint.
   *
   * Saves s0 internal state variables, s0 gradients, s0 thermodynamic forces,
   * time step `dt_`, behaviour name, and hypothesis in `(nz, ny, nx)` C-order.
   * Uses atomic `.tmp` + rename coordinated via `core::collective_failure`.
   *
   * \param path     Destination HDF5 file path.
   * \param grid     Spectral grid carrying global extents and this rank's slab origin.
   * \param mpi_comm Opaque MPI communicator (`nullptr` maps to `MPI_COMM_WORLD`).
   * \throws std::invalid_argument On invalid grid/slab geometry.
   * \throws std::runtime_error If HDF5 I/O or atomic rename fails on any rank.
   */
  void save_state(const std::string& path, const SpectralGrid& grid,
                  void* mpi_comm) const;

  /**
   * \brief Collectively restore committed s0 state from a parallel HDF5 checkpoint.
   *
   * Validates metadata, behaviour name, hypothesis, grid dimensions, and dataset
   * shapes and finiteness before mutating `dt_`, `s0`, or `s1`.
   *
   * \param path     Source HDF5 checkpoint file path.
   * \param grid     Spectral grid carrying global extents and this rank's slab origin.
   * \param mpi_comm Opaque MPI communicator (`nullptr` maps to `MPI_COMM_WORLD`).
   * \throws std::runtime_error On file open/read error, metadata mismatch, or corrupt data.
   */
  void load_state(const std::string& path, const SpectralGrid& grid,
                  void* mpi_comm);

  /**
   * \brief Set a uniform crystal rotation matrix mapping global to material frame.
   *
   * \verbatim
   * v_material = R * v_global
   * eps_material = R * eps_global * R^T
   * sigma_global = R^T * sigma_material * R
   * \endverbatim
   *
   * \param r_row_major Row-major 3x3 proper orthogonal matrix (`||R^T R - I||_inf < 1e-8`, `det(R) > 0`).
   * \throws std::invalid_argument If entries are non-finite, non-orthogonal, `det(R) <= 0`,
   *         or incompatible with `PlaneStrain`.
   */
  void set_rotation(const std::array<double, 9>& r_row_major);

  /**
   * \brief Set a per-voxel crystal rotation matrix field mapping global to material frame.
   *
   * \param r9_fields Nine Host-resident Fields `(R00, R01, R02, R10, R11, R12, R20, R21, R22)`
   *                  of shape `(nx_, ny_, nz_)`, each voxel validated orthogonal with `det(R) > 0`.
   * \throws std::invalid_argument On wrong field count, shape mismatch, non-orthogonal or improper rotation,
   *         or incompatible out-of-plane rotation under `PlaneStrain`.
   */
  void set_rotation_field(const std::vector<Field<double>>& r9_fields);

  /**
   * \brief Convert per-voxel Bunge ZXZ Euler angles (radians) into 9 row-major rotation fields.
   *
   * Uses the standard Bunge ZXZ convention mapping global (sample) coordinates
   * to material (crystal) coordinates:
   * \verbatim
   * R = Rz(phi2) * Rx(Phi) * Rz(phi1)
   *   R00 =  cos(phi1)*cos(phi2) - sin(phi1)*sin(phi2)*cos(Phi)
   *   R01 =  sin(phi1)*cos(phi2) + cos(phi1)*sin(phi2)*cos(Phi)
   *   R02 =  sin(phi2)*sin(Phi)
   *   R10 = -cos(phi1)*sin(phi2) - sin(phi1)*cos(phi2)*cos(Phi)
   *   R11 = -sin(phi1)*sin(phi2) + cos(phi1)*cos(phi2)*cos(Phi)
   *   R12 =  cos(phi2)*sin(Phi)
   *   R20 =  sin(phi1)*sin(Phi)
   *   R21 = -cos(phi1)*sin(Phi)
   *   R22 =  cos(Phi)
   * \endverbatim
   *
   * \param phi1 First Bunge angle (rotation about global Z), radians.
   * \param Phi  Second Bunge angle (tilt about X'), radians.
   * \param phi2 Third Bunge angle (rotation about crystal Z''), radians.
   * \return Nine Host-resident Fields `(R00..R22)` in row-major order.
   * \throws std::invalid_argument On shape mismatch, non-Host residency, or non-finite angles.
   */
  static std::vector<Field<double>> euler_bunge_to_rotation(
      const Field<double>& phi1, const Field<double>& Phi,
      const Field<double>& phi2);

  /**
   * \brief Whether the loaded behaviour is a finite-strain behaviour.
   * \return True if `behaviour_->btype == STANDARDFINITESTRAINBEHAVIOUR`.
   */
  bool is_finite_strain() const noexcept;

  /**
   * \brief Configure the finite-strain stress measure and consistent tangent operator.
   *
   * Re-initializes the behaviour and manager with the requested option (`Cauchy`/`DSIG_DF`,
   * `PK1`/`DPK1_DF`, or `PK2`/`DS_DEGL`), re-applying stored material properties and
   * resetting committed/current state.
   *
   * \param stress_measure Target finite-strain stress measure.
   * \throws std::logic_error If the behaviour is not a finite-strain behaviour.
   */
  void set_finite_strain_options(MgisFiniteStrainStress stress_measure);

  /**
   * \brief Active finite-strain stress measure (only meaningful when `is_finite_strain()`).
   * \return Active `MgisFiniteStrainStress`.
   */
  MgisFiniteStrainStress finite_strain_stress() const noexcept {
    return finite_strain_stress_;
  }

  /**
   * \brief Read-only access to the underlying manager -- the
   *        mgis.adapter_contract check's pointer-identity proof.
   *
   * \return The manager (borrowed, read-only by contract).
   */
  const mgis::behaviour::MaterialDataManager& manager() const {
    return *manager_;
  }

  /// \brief The loaded behaviour's metadata (name, hypothesis, ...).
  /// \return The behaviour struct (borrowed, read-only).
  const mgis::behaviour::Behaviour& behaviour() const { return *behaviour_; }

  /**
   * \brief The plain stress path (INTEGRATION_NO_TANGENT_OPERATOR):
   *        repack, integrate from s0, repack back. No tangent is paid for.
   *
   * For finite-strain behaviours in `MgisFiniteStrainStress::Cauchy` mode,
   * maps symmetric strain `eps` to `F = I + eps` and unpacks the symmetric
   * Cauchy stress (dividing TFEL shear slots by sqrt(2)). Throws
   * `std::logic_error` for finite-strain behaviours configured with `PK1` or `PK2`.
   *
   * \param strain The per-voxel strain components (read-only, the
   *               caller's buffers).
   * \param sigma  OUT: the stress components (overwritten).
   * \throws std::logic_error If finite-strain mode is `PK1` or `PK2`.
   * \throws std::runtime_error On a failed integration or a non-finite input.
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
   * For finite-strain behaviours in `MgisFiniteStrainStress::Cauchy` mode,
   * maps `F = I + eps` and contracts `DSIG_DF` with the symmetric variation
   * of `F` wrt `eps`. Throws `std::logic_error` for `PK1` or `PK2`.
   *
   * \param strain  The per-voxel strain components (read-only).
   * \param sigma   OUT: the stress components (overwritten).
   * \param tangent OUT: the 36 per-voxel tangent components (resized by
   *                the callee).
   * \throws std::logic_error If finite-strain mode is `PK1` or `PK2`.
   * \throws std::runtime_error On a failed integration or a non-finite input.
   */
  void stress_and_tangent(const std::vector<Field<double>>& strain,
                          std::vector<Field<double>>& sigma,
                          std::vector<Field<double>>& tangent) override;

  /**
   * \brief Evaluate a finite-strain behaviour on the 9-component deformation gradient `F`.
   *
   * Components follow TFEL tensor ordering:
   * `(xx, yy, zz, xy, yx, xz, zx, yz, zy)`.
   *
   * \param F9      Nine per-voxel deformation gradient fields.
   * \param stress9 OUT: nine per-voxel stress fields in the same TFEL tensor order.
   * \throws std::logic_error If the behaviour is not finite-strain.
   * \throws std::invalid_argument On component count or slab shape mismatch.
   * \throws std::runtime_error On non-finite input/output, PlaneStrain out-of-plane components, or failed integration.
   */
  void stress_finite_strain(const std::vector<Field<double>>& F9,
                            std::vector<Field<double>>& stress9);

  /**
   * \brief Evaluate stress and 81-component consistent tangent `d(stress9[a])/d(F9[b])`.
   *
   * \param F9        Nine per-voxel deformation gradient fields in TFEL tensor order.
   * \param stress9   OUT: nine per-voxel stress fields.
   * \param tangent81 OUT: 81 per-voxel tangent fields `K[a*9 + b]` (resized by callee).
   * \throws std::logic_error If the behaviour is not finite-strain.
   * \throws std::invalid_argument On component count or slab shape mismatch.
   * \throws std::runtime_error On non-finite input/output, PlaneStrain out-of-plane components, or failed integration.
   */
  void stress_and_tangent_finite_strain(const std::vector<Field<double>>& F9,
                                        std::vector<Field<double>>& stress9,
                                        std::vector<Field<double>>& tangent81);

 private:
  void pack_gradients(const std::vector<Field<double>>& strain) const;
  void unpack_forces(std::vector<Field<double>>& sigma) const;
  void unpack_forces_and_tangent(std::vector<Field<double>>& sigma,
                                 std::vector<Field<double>>& tangent) const;

  void pack_finite_gradients(const std::vector<Field<double>>& F9) const;
  void unpack_finite_forces(std::vector<Field<double>>& stress9) const;
  void unpack_finite_forces_and_tangent(const std::vector<Field<double>>& F9,
                                        std::vector<Field<double>>& stress9,
                                        std::vector<Field<double>>& tangent81) const;

  void pack_sym_as_finite_gradients(const std::vector<Field<double>>& strain) const;
  void unpack_finite_cauchy_as_sym(std::vector<Field<double>>& sigma) const;
  void unpack_finite_cauchy_tangent_as_sym(std::vector<Field<double>>& sigma,
                                           std::vector<Field<double>>& tangent) const;

  int nx_, ny_, nz_;
  int ng_;  ///< the MGIS small-strain component count (6 Tridimensional, 4 PlaneStrain)
  mgis::behaviour::Hypothesis hypothesis_;
  double dt_;
  double temperature_;
  std::string library_path_;
  std::string behaviour_name_;
  std::map<std::string, Field<double>> material_properties_;
  MgisFiniteStrainStress finite_strain_stress_{MgisFiniteStrainStress::Cauchy};
  std::unique_ptr<mgis::behaviour::Behaviour> behaviour_;
  std::unique_ptr<mgis::behaviour::MaterialDataManager> manager_;

  /// Cached external state variable entry replayed across manager rebuilds.
  struct EsvEntry {
    bool is_field{false};  ///< True when per-voxel values are stored.
    double scalar{0.0};    ///< Uniform scalar ESV value.
    std::vector<mgis::real> values;  ///< Flattened per-voxel ESV values.
  };
  std::map<std::string, EsvEntry> esv_s0_;  ///< Cached ESVs for s0 across manager rebuilds.
  std::map<std::string, EsvEntry> esv_s1_;  ///< Cached ESVs for s1 across manager rebuilds.

  bool has_rotation_{false};
  bool rotation_is_field_{false};
  std::array<double, 9> uniform_rotation_{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  std::vector<std::array<double, 9>> field_rotations_;
};

}  // namespace materials
}  // namespace alouette
