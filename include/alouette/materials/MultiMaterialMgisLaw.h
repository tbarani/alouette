// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file MultiMaterialMgisLaw.h
 * \brief Multi-material MGIS constitutive adapter with compact per-phase
 *        MaterialDataManagers over arbitrary voxelized phase layouts.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Field.h"
#include "alouette/homogenization/mechanics/LocalLaw.h"
#include "alouette/materials/MgisLaw.h"

#include "MGIS/Behaviour/Behaviour.hxx"
#include "MGIS/Behaviour/MaterialDataManager.hxx"

#include <array>
#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace alouette {
namespace materials {

/**
 * \brief Specification of one material phase in a `MultiMaterialMgisLaw` RVE.
 */
struct MgisPhaseSpec {
  int phase_id{0};                ///< Integer phase identifier matching `phase_ids`.
  std::string library_path;       ///< Absolute path to the compiled behaviour `.so`.
  std::string behaviour_name;     ///< Behaviour name inside `library_path`.
  MgisHypothesis hypothesis{MgisHypothesis::Tridimensional};  ///< Modelling hypothesis.
  std::map<std::string, Field<double>> material_properties;   ///< Full-slab local property fields.
  double temperature{293.15};     ///< Initial uniform temperature (K).
  std::optional<std::array<double, 9>> rotation;  ///< Optional uniform 3x3 row-major rotation.
  std::vector<Field<double>> rotation_fields;     ///< Optional 9 per-voxel rotation fields.
};

/**
 * \brief Multi-phase constitutive law driving compact per-phase MGIS managers.
 *
 * Groups the local slab's voxels by `phase_id`, constructs one compact
 * `mgis::behaviour::MaterialDataManager` per non-empty phase (zero wasted
 * integration points), gathers strains per phase, integrates, and scatters
 * stresses and 36-component tangents back into the full local slab.
 *
 * Compatible with both `MechanicsCell::solve()` and heterogeneous
 * `MechanicsCell::solve_newton()`.
 */
class MultiMaterialMgisLaw : public homogenization::mechanics::LocalLaw {
 public:
  /**
   * \brief Construct from a flat `(k, j, i)` vector of integer phase IDs.
   *
   * \param nx, ny, nz Local slab extents.
   * \param phase_ids  Flat vector of length `nx * ny * nz` in x-fastest `(k, j, i)` order.
   * \param specs      Phase specifications covering every phase ID present in `phase_ids`.
   * \param time_step  Initial pseudo-time step (`> 0`, finite).
   * \throws std::invalid_argument On invalid extents, time step, empty/duplicate specs,
   *         size mismatch, unmapped phase ID, or invalid property/rotation fields.
   * \throws std::runtime_error On failed MGIS behaviour load or unsupported behaviour type.
   */
  MultiMaterialMgisLaw(int nx, int ny, int nz, const std::vector<int>& phase_ids,
                       const std::vector<MgisPhaseSpec>& specs, double time_step);

  /**
   * \brief Construct from a Host-resident `Field<double>` carrying integer phase IDs.
   *
   * \param nx, ny, nz Local slab extents.
   * \param phase_ids  Host Field of shape `(nx, ny, nz)` whose values are exact integers.
   * \param specs      Phase specifications covering every phase ID present in `phase_ids`.
   * \param time_step  Initial pseudo-time step (`> 0`, finite).
   * \throws std::invalid_argument If `phase_ids` is non-Host, shape-mismatched, or non-integral,
   *         or on any invalid spec/property/rotation.
   * \throws std::runtime_error On failed MGIS behaviour load or unsupported behaviour type.
   */
  MultiMaterialMgisLaw(int nx, int ny, int nz, const Field<double>& phase_ids,
                       const std::vector<MgisPhaseSpec>& specs, double time_step);

  /**
   * \brief Set the pseudo-time step for subsequent integrations across all phases.
   * \param dt Positive finite pseudo-time step.
   * \throws std::invalid_argument If `dt` is non-positive or non-finite.
   */
  void set_time_step(double dt);

  /**
   * \brief Commit `s0 <- s1` across all active phase managers.
   */
  void commit();

  /**
   * \brief Set a uniform temperature across all phases.
   *
   * \param temperature Finite temperature value.
   * \param update_s0   If true, update both `s1` and `s0`; otherwise `s1` only.
   * \throws std::invalid_argument If `temperature` is non-finite.
   * \throws std::runtime_error If any phase declares no `Temperature` ESV.
   */
  void set_temperature(double temperature, bool update_s0 = false);

  /**
   * \brief Set a per-voxel temperature field, gathered compactly per phase.
   *
   * \param temperature Host Field of shape `(nx, ny, nz)`.
   * \param update_s0   If true, update both `s1` and `s0`; otherwise `s1` only.
   * \throws std::invalid_argument On shape mismatch, non-Host residency, or non-finite values.
   * \throws std::runtime_error If any phase declares no `Temperature` ESV.
   */
  void set_temperature(const Field<double>& temperature, bool update_s0 = false);

  /**
   * \brief Set a uniform scalar external state variable across all phases.
   *
   * \param name      External state variable name declared by every phase.
   * \param value     Finite scalar value.
   * \param update_s0 If true, update both `s1` and `s0`; otherwise `s1` only.
   * \throws std::invalid_argument If `value` is non-finite or the ESV is non-scalar.
   * \throws std::runtime_error If any phase does not declare `name`.
   */
  void set_external_state_variable(const std::string& name, double value,
                                   bool update_s0 = false);

  /**
   * \brief Set a per-voxel external state variable field, gathered compactly per phase.
   *
   * \param name      External state variable name declared by every phase.
   * \param field     Host Field of shape `(nx, ny, nz)`.
   * \param update_s0 If true, update both `s1` and `s0`; otherwise `s1` only.
   * \throws std::invalid_argument On shape mismatch, non-Host residency, non-finite values, or non-scalar ESV.
   * \throws std::runtime_error If any phase does not declare `name`.
   */
  void set_external_state_variable(const std::string& name,
                                   const Field<double>& field,
                                   bool update_s0 = false);

  /**
   * \brief Extract one component of an internal state variable for a given phase.
   *
   * Voxels belonging to `phase_id` hold the phase's ISV values; all other
   * voxels in the returned slab Field are zero.
   *
   * \param phase_id  Target phase identifier.
   * \param name      Internal state variable name in that phase's behaviour.
   * \param component Zero-based component index.
   * \param committed If true, read from `s0`; otherwise read from `s1`.
   * \return Host Field of shape `(nx, ny, nz)`.
   * \throws std::invalid_argument If `phase_id` or `name` is unknown.
   * \throws std::out_of_range If `component` is out of bounds.
   */
  Field<double> internal_state_variable(int phase_id, const std::string& name,
                                        int component = 0,
                                        bool committed = false) const;

  /**
   * \brief Number of local-slab voxels assigned to `phase_id`.
   * \param phase_id Target phase identifier.
   * \return Local voxel count (may be 0 on an MPI rank whose slab lacks `phase_id`).
   * \throws std::invalid_argument If `phase_id` is not registered.
   */
  std::size_t phase_voxel_count(int phase_id) const;

  /**
   * \brief Read-only access to the compact `MaterialDataManager` for `phase_id`.
   * \param phase_id Target phase identifier.
   * \return Pointer to the compact manager, or `nullptr` if `phase_voxel_count(phase_id) == 0`.
   * \throws std::invalid_argument If `phase_id` is not registered.
   */
  const mgis::behaviour::MaterialDataManager* phase_manager(int phase_id) const;

  /**
   * \brief Evaluate per-voxel stress across all phases (gather, integrate, scatter).
   *
   * \param strain Six per-voxel strain components in TFEL true-shear order.
   * \param sigma  OUT: six per-voxel stress components (overwritten).
   * \throws std::invalid_argument On wrong buffer count or shape mismatch.
   * \throws std::runtime_error On non-finite strain, PlaneStrain anti-plane strain, or failed integration.
   */
  void stress(const std::vector<Field<double>>& strain,
              std::vector<Field<double>>& sigma) override;

  /**
   * \brief Consistent tangent is supported across all phases.
   * \return Always true.
   */
  bool supports_tangent() const override { return true; }

  /**
   * \brief Evaluate per-voxel stress and 36-component tangent across all phases.
   *
   * \param strain  Six per-voxel strain components in TFEL true-shear order.
   * \param sigma   OUT: six per-voxel stress components (overwritten).
   * \param tangent OUT: 36 per-voxel tangent components `K[a*6 + b]` (resized by callee).
   * \throws std::invalid_argument On wrong buffer count or shape mismatch.
   * \throws std::runtime_error On non-finite strain/output, PlaneStrain violation, or failed integration.
   */
  void stress_and_tangent(const std::vector<Field<double>>& strain,
                          std::vector<Field<double>>& sigma,
                          std::vector<Field<double>>& tangent) override;

 private:
  struct PhaseState {
    int phase_id{0};
    int ng{6};
    mgis::behaviour::Hypothesis hypothesis{
        mgis::behaviour::Hypothesis::TRIDIMENSIONAL};
    bool is_finite_strain{false};
    mgis::behaviour::Behaviour behaviour;
    std::vector<std::size_t> voxel_indices;
    std::unique_ptr<mgis::behaviour::MaterialDataManager> manager;
    bool has_rotation{false};
    bool rotation_is_field{false};
    std::array<double, 9> uniform_rotation{1.0, 0.0, 0.0, 0.0, 1.0,
                                           0.0, 0.0, 0.0, 1.0};
    std::vector<std::array<double, 9>> phase_rotations;
  };

  void initialize(const std::vector<int>& phase_ids,
                  const std::vector<MgisPhaseSpec>& specs);
  const PhaseState& find_phase(int phase_id) const;

  void pack_phase_gradients(const PhaseState& phase,
                            const std::vector<Field<double>>& strain) const;
  void unpack_phase_forces(const PhaseState& phase,
                           std::vector<Field<double>>& sigma) const;
  void unpack_phase_tangent(const PhaseState& phase,
                            std::vector<Field<double>>& tangent) const;

  int nx_, ny_, nz_;
  double dt_;
  std::vector<PhaseState> phases_;
  std::map<int, std::size_t> phase_index_;
};

}  // namespace materials
}  // namespace alouette
