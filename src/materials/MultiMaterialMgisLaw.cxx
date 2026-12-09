// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file MultiMaterialMgisLaw.cxx
 * \brief Multi-material MGIS constitutive adapter implementation.
 * \author Tommaso Barani
 */
#include "alouette/materials/MultiMaterialMgisLaw.h"

#include "MgisHelpers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "MGIS/Behaviour/Hypothesis.hxx"
#include "MGIS/Behaviour/Variable.hxx"

namespace alouette {
namespace materials {

namespace {

std::vector<int> extract_phase_ids_from_field(const Field<double>& phase_ids,
                                              int nx, int ny, int nz) {
  detail::require_host_slab_shape(phase_ids, nx, ny, nz, "phase_ids",
                                  "MultiMaterialMgisLaw");
  const std::size_t npoints = static_cast<std::size_t>(nx) *
                              static_cast<std::size_t>(ny) *
                              static_cast<std::size_t>(nz);
  std::vector<int> ids(npoints);
  std::size_t point = 0;
  for (int k = 0; k != nz; ++k) {
    for (int j = 0; j != ny; ++j) {
      for (int i = 0; i != nx; ++i, ++point) {
        const double v = phase_ids.host(i, j, k);
        if (!std::isfinite(v) || std::floor(v) != v) {
          throw std::invalid_argument(
              "MultiMaterialMgisLaw: non-integral phase id at voxel (i=" +
              std::to_string(i) + ", j=" + std::to_string(j) + ", k=" +
              std::to_string(k) + "): " + std::to_string(v));
        }
        ids[point] = static_cast<int>(v);
      }
    }
  }
  return ids;
}

void validate_material_properties_empty_phase(
    const mgis::behaviour::Behaviour& behaviour, int nx, int ny, int nz,
    const std::map<std::string, Field<double>>& properties) {
  for (const auto& entry : properties) {
    const std::string& name = entry.first;
    detail::require_host_slab_shape(entry.second, nx, ny, nz,
                                    "material property '" + name + "'",
                                    "MultiMaterialMgisLaw");
    if (!mgis::behaviour::contains(behaviour.mps, name)) {
      throw std::runtime_error(
          "MultiMaterialMgisLaw: behaviour '" + behaviour.behaviour +
          "' declares no material property '" + name + "'; declared: " +
          detail::declared_names(behaviour.mps));
    }
    if (mgis::behaviour::getVariable(behaviour.mps, name).type !=
        mgis::behaviour::Variable::SCALAR) {
      throw std::invalid_argument(
          "MultiMaterialMgisLaw: material property '" + name +
          "' is not scalar");
    }
  }
  for (const auto& mp : behaviour.mps) {
    if (properties.find(mp.name) == properties.end()) {
      throw std::invalid_argument(
          "MultiMaterialMgisLaw: missing required material property '" +
          mp.name + "' for behaviour '" + behaviour.behaviour + "'");
    }
  }
}

}  // namespace

MultiMaterialMgisLaw::MultiMaterialMgisLaw(
    int nx, int ny, int nz, const std::vector<int>& phase_ids,
    const std::vector<MgisPhaseSpec>& specs, double time_step)
    : nx_(detail::checked_extent(nx, "nx", "MultiMaterialMgisLaw")),
      ny_(detail::checked_extent(ny, "ny", "MultiMaterialMgisLaw")),
      nz_(detail::checked_extent(nz, "nz", "MultiMaterialMgisLaw")),
      dt_(time_step) {
  if (!detail::is_physical_time_step(dt_)) {
    throw std::invalid_argument("MultiMaterialMgisLaw: non-physical time step " +
                                std::to_string(dt_) +
                                " (must be finite and > 0)");
  }
  initialize(phase_ids, specs);
}

MultiMaterialMgisLaw::MultiMaterialMgisLaw(
    int nx, int ny, int nz, const Field<double>& phase_ids,
    const std::vector<MgisPhaseSpec>& specs, double time_step)
    : nx_(detail::checked_extent(nx, "nx", "MultiMaterialMgisLaw")),
      ny_(detail::checked_extent(ny, "ny", "MultiMaterialMgisLaw")),
      nz_(detail::checked_extent(nz, "nz", "MultiMaterialMgisLaw")),
      dt_(time_step) {
  if (!detail::is_physical_time_step(dt_)) {
    throw std::invalid_argument("MultiMaterialMgisLaw: non-physical time step " +
                                std::to_string(dt_) +
                                " (must be finite and > 0)");
  }
  const auto ids = extract_phase_ids_from_field(phase_ids, nx_, ny_, nz_);
  initialize(ids, specs);
}

void MultiMaterialMgisLaw::initialize(const std::vector<int>& phase_ids,
                                      const std::vector<MgisPhaseSpec>& specs) {
  if (specs.empty()) {
    throw std::invalid_argument(
        "MultiMaterialMgisLaw: specs must not be empty");
  }
  const std::size_t npoints = static_cast<std::size_t>(nx_) *
                              static_cast<std::size_t>(ny_) *
                              static_cast<std::size_t>(nz_);
  if (phase_ids.size() != npoints) {
    throw std::invalid_argument(
        "MultiMaterialMgisLaw: phase_ids length " +
        std::to_string(phase_ids.size()) + " does not match slab voxel count " +
        std::to_string(npoints));
  }

  phases_.reserve(specs.size());
  for (std::size_t s = 0; s != specs.size(); ++s) {
    const MgisPhaseSpec& spec = specs[s];
    if (phase_index_.find(spec.phase_id) != phase_index_.end()) {
      throw std::invalid_argument(
          "MultiMaterialMgisLaw: duplicate phase_id " +
          std::to_string(spec.phase_id));
    }
    if (!std::isfinite(spec.temperature)) {
      throw std::invalid_argument(
          "MultiMaterialMgisLaw: non-finite temperature for phase " +
          std::to_string(spec.phase_id));
    }
    if (spec.rotation.has_value() && !spec.rotation_fields.empty()) {
      throw std::invalid_argument(
          "MultiMaterialMgisLaw: phase " + std::to_string(spec.phase_id) +
          " cannot specify both uniform rotation and rotation_fields");
    }

    PhaseState ps;
    ps.phase_id = spec.phase_id;
    ps.ng = detail::mgis_component_count(spec.hypothesis);
    ps.hypothesis = detail::to_mgis_hypothesis(spec.hypothesis);
    ps.behaviour = detail::load_behaviour_or_throw(
        spec.library_path, spec.behaviour_name, ps.hypothesis,
        MgisFiniteStrainStress::Cauchy, "MultiMaterialMgisLaw");
    if (ps.behaviour.btype !=
            mgis::behaviour::Behaviour::STANDARDSTRAINBASEDBEHAVIOUR &&
        ps.behaviour.btype !=
            mgis::behaviour::Behaviour::STANDARDFINITESTRAINBEHAVIOUR) {
      throw std::runtime_error(
          "MultiMaterialMgisLaw: behaviour '" + ps.behaviour.behaviour +
          "' is not a standard small-strain or finite-strain behaviour");
    }
    if (ps.behaviour.symmetry != mgis::behaviour::Behaviour::ISOTROPIC &&
        ps.behaviour.symmetry != mgis::behaviour::Behaviour::ORTHOTROPIC) {
      throw std::runtime_error(
          "MultiMaterialMgisLaw: behaviour '" + ps.behaviour.behaviour +
          "' has unsupported symmetry");
    }
    ps.is_finite_strain =
        ps.behaviour.btype ==
        mgis::behaviour::Behaviour::STANDARDFINITESTRAINBEHAVIOUR;

    const bool plane_strain =
        ps.hypothesis == mgis::behaviour::Hypothesis::PLANESTRAIN;
    if (spec.rotation.has_value()) {
      detail::validate_rotation_matrix(*spec.rotation, "MultiMaterialMgisLaw");
      if (plane_strain) {
        detail::check_plane_strain_rotation(*spec.rotation,
                                            "MultiMaterialMgisLaw");
      }
      ps.has_rotation = true;
      ps.uniform_rotation = *spec.rotation;
    }

    phase_index_[spec.phase_id] = s;
    phases_.push_back(std::move(ps));
  }

  for (std::size_t idx = 0; idx != npoints; ++idx) {
    const int pid = phase_ids[idx];
    const auto it = phase_index_.find(pid);
    if (it == phase_index_.end()) {
      throw std::invalid_argument(
          "MultiMaterialMgisLaw: phase_id " + std::to_string(pid) +
          " at linear voxel index " + std::to_string(idx) +
          " has no matching MgisPhaseSpec");
    }
    phases_[it->second].voxel_indices.push_back(idx);
  }

  for (std::size_t s = 0; s != specs.size(); ++s) {
    const MgisPhaseSpec& spec = specs[s];
    PhaseState& ps = phases_[s];
    const bool plane_strain =
        ps.hypothesis == mgis::behaviour::Hypothesis::PLANESTRAIN;

    if (!spec.rotation_fields.empty()) {
      auto all_rot = detail::validate_and_pack_rotation_fields(
          spec.rotation_fields, nx_, ny_, nz_, plane_strain,
          "MultiMaterialMgisLaw");
      ps.has_rotation = true;
      ps.rotation_is_field = true;
      ps.phase_rotations.reserve(ps.voxel_indices.size());
      for (const std::size_t idx : ps.voxel_indices) {
        ps.phase_rotations.push_back(all_rot[idx]);
      }
    }

    detail::validate_scalar_esv(ps.behaviour, "Temperature",
                                "MultiMaterialMgisLaw");

    if (ps.voxel_indices.empty()) {
      validate_material_properties_empty_phase(ps.behaviour, nx_, ny_, nz_,
                                               spec.material_properties);
      continue;
    }

    ps.manager = std::make_unique<mgis::behaviour::MaterialDataManager>(
        ps.behaviour, static_cast<mgis::size_type>(ps.voxel_indices.size()));
    detail::write_material_properties(
        ps.manager->s1, ps.behaviour, nx_, ny_, nz_, spec.material_properties,
        &ps.voxel_indices, "MultiMaterialMgisLaw");
    mgis::behaviour::setExternalStateVariable(
        ps.manager->s1, "Temperature",
        static_cast<mgis::real>(spec.temperature),
        mgis::behaviour::MaterialStateManager::UPDATE);
    mgis::behaviour::update(*ps.manager);
  }
}

const MultiMaterialMgisLaw::PhaseState& MultiMaterialMgisLaw::find_phase(
    int phase_id) const {
  const auto it = phase_index_.find(phase_id);
  if (it == phase_index_.end()) {
    throw std::invalid_argument("MultiMaterialMgisLaw: unknown phase_id " +
                                std::to_string(phase_id));
  }
  return phases_[it->second];
}

void MultiMaterialMgisLaw::set_time_step(double dt) {
  if (!detail::is_physical_time_step(dt)) {
    throw std::invalid_argument(
        "MultiMaterialMgisLaw::set_time_step: non-physical time step " +
        std::to_string(dt) + " (must be finite and > 0)");
  }
  dt_ = dt;
}

void MultiMaterialMgisLaw::commit() {
  for (auto& ps : phases_) {
    if (ps.manager != nullptr) {
      mgis::behaviour::update(*ps.manager);
    }
  }
}

void MultiMaterialMgisLaw::set_temperature(double temperature, bool update_s0) {
  if (!std::isfinite(temperature)) {
    throw std::invalid_argument(
        "MultiMaterialMgisLaw::set_temperature: non-finite value " +
        std::to_string(temperature));
  }
  set_external_state_variable("Temperature", temperature, update_s0);
}

void MultiMaterialMgisLaw::set_temperature(const Field<double>& temperature,
                                           bool update_s0) {
  set_external_state_variable("Temperature", temperature, update_s0);
}

void MultiMaterialMgisLaw::set_external_state_variable(const std::string& name,
                                                       double value,
                                                       bool update_s0) {
  if (!std::isfinite(value)) {
    throw std::invalid_argument(
        "MultiMaterialMgisLaw::set_external_state_variable: non-finite value "
        "for '" +
        name + "'");
  }
  for (const auto& ps : phases_) {
    detail::validate_scalar_esv(
        ps.behaviour, name,
        "MultiMaterialMgisLaw::set_external_state_variable");
  }
  const auto val = static_cast<mgis::real>(value);
  for (auto& ps : phases_) {
    if (ps.manager == nullptr) continue;
    mgis::behaviour::setExternalStateVariable(
        ps.manager->s1, name, val,
        mgis::behaviour::MaterialStateManager::UPDATE);
    if (update_s0) {
      mgis::behaviour::setExternalStateVariable(
          ps.manager->s0, name, val,
          mgis::behaviour::MaterialStateManager::UPDATE);
    }
  }
}

void MultiMaterialMgisLaw::set_external_state_variable(
    const std::string& name, const Field<double>& field, bool update_s0) {
  detail::require_host_slab_shape(
      field, nx_, ny_, nz_, "external state variable '" + name + "'",
      "MultiMaterialMgisLaw::set_external_state_variable");
  for (const auto& ps : phases_) {
    detail::validate_scalar_esv(
        ps.behaviour, name,
        "MultiMaterialMgisLaw::set_external_state_variable");
  }
  const double* const raw = field.host_data();
  const std::size_t npoints = field.size();
  for (std::size_t idx = 0; idx != npoints; ++idx) {
    if (!std::isfinite(raw[idx])) {
      throw std::invalid_argument(
          "MultiMaterialMgisLaw::set_external_state_variable: non-finite "
          "value for '" +
          name + "' at linear index " + std::to_string(idx));
    }
  }
  for (auto& ps : phases_) {
    if (ps.manager == nullptr) continue;
    std::vector<mgis::real> values(ps.voxel_indices.size());
    for (std::size_t p = 0; p != ps.voxel_indices.size(); ++p) {
      values[p] = static_cast<mgis::real>(raw[ps.voxel_indices[p]]);
    }
    mgis::behaviour::setExternalStateVariable(
        ps.manager->s1, name, std::span<mgis::real>(values),
        mgis::behaviour::MaterialStateManager::LOCAL_STORAGE,
        mgis::behaviour::MaterialStateManager::UPDATE);
    if (update_s0) {
      mgis::behaviour::setExternalStateVariable(
          ps.manager->s0, name, std::span<mgis::real>(values),
          mgis::behaviour::MaterialStateManager::LOCAL_STORAGE,
          mgis::behaviour::MaterialStateManager::UPDATE);
    }
  }
}

Field<double> MultiMaterialMgisLaw::internal_state_variable(
    int phase_id, const std::string& name, int component,
    bool committed) const {
  const PhaseState& ps = find_phase(phase_id);
  const auto [offset, ncomp] = detail::resolve_isv(
      ps.behaviour, ps.hypothesis, name, component,
      "MultiMaterialMgisLaw::internal_state_variable");
  (void)ncomp;
  Field<double> out(name, nx_, ny_, nz_);
  double* const dst = out.host_data();
  std::fill_n(dst, out.size(), 0.0);
  if (ps.manager == nullptr) {
    return out;
  }
  const auto& state = committed ? ps.manager->s0 : ps.manager->s1;
  const auto stride =
      static_cast<std::size_t>(state.internal_state_variables_stride);
  for (std::size_t p = 0; p != ps.voxel_indices.size(); ++p) {
    dst[ps.voxel_indices[p]] = static_cast<double>(
        state.internal_state_variables[p * stride + offset +
                                       static_cast<std::size_t>(component)]);
  }
  return out;
}

std::size_t MultiMaterialMgisLaw::phase_voxel_count(int phase_id) const {
  return find_phase(phase_id).voxel_indices.size();
}

const mgis::behaviour::MaterialDataManager* MultiMaterialMgisLaw::phase_manager(
    int phase_id) const {
  return find_phase(phase_id).manager.get();
}

void MultiMaterialMgisLaw::stress(const std::vector<Field<double>>& strain,
                                  std::vector<Field<double>>& sigma) {
  detail::require_component_buffers(
      strain, sigma, detail::kStrainComponentCount,
      detail::kStrainComponentCount, "strain", "stress", nx_, ny_, nz_,
      "MultiMaterialMgisLaw::stress");
  detail::require_finite_components(strain, nx_, ny_, nz_, "strain",
                                    "MultiMaterialMgisLaw::stress");
  for (auto& ps : phases_) {
    if (ps.manager == nullptr) continue;
    pack_phase_gradients(ps, strain);
    detail::integrate_from_s0(
        *ps.manager, ps.behaviour,
        mgis::behaviour::IntegrationType::INTEGRATION_NO_TANGENT_OPERATOR, dt_,
        "MultiMaterialMgisLaw::stress");
    unpack_phase_forces(ps, sigma);
  }
}

void MultiMaterialMgisLaw::stress_and_tangent(
    const std::vector<Field<double>>& strain, std::vector<Field<double>>& sigma,
    std::vector<Field<double>>& tangent) {
  detail::require_component_buffers(
      strain, sigma, detail::kStrainComponentCount,
      detail::kStrainComponentCount, "strain", "stress", nx_, ny_, nz_,
      "MultiMaterialMgisLaw::stress_and_tangent");
  detail::require_finite_components(strain, nx_, ny_, nz_, "strain",
                                    "MultiMaterialMgisLaw::stress_and_tangent");
  if (tangent.size() !=
      static_cast<std::size_t>(detail::kTangentComponentCount)) {
    tangent.clear();
    tangent.reserve(detail::kTangentComponentCount);
    for (int a = 0; a != detail::kTangentComponentCount; ++a) {
      tangent.emplace_back("K" + std::to_string(a), nx_, ny_, nz_);
    }
  } else {
    for (std::size_t a = 0; a != tangent.size(); ++a) {
      detail::require_host_slab_shape(
          tangent[a], nx_, ny_, nz_,
          "tangent component " + std::to_string(a),
          "MultiMaterialMgisLaw::stress_and_tangent");
    }
  }

  for (auto& ps : phases_) {
    if (ps.manager == nullptr) continue;
    pack_phase_gradients(ps, strain);
    detail::integrate_from_s0(
        *ps.manager, ps.behaviour,
        mgis::behaviour::IntegrationType::INTEGRATION_CONSISTENT_TANGENT_OPERATOR,
        dt_, "MultiMaterialMgisLaw::stress_and_tangent");
    unpack_phase_forces(ps, sigma);
    unpack_phase_tangent(ps, tangent);
  }
}

void MultiMaterialMgisLaw::pack_phase_gradients(
    const PhaseState& phase, const std::vector<Field<double>>& strain) const {
  const bool plane_strain =
      phase.hypothesis == mgis::behaviour::Hypothesis::PLANESTRAIN;
  const double* raw[6] = {strain[0].host_data(), strain[1].host_data(),
                          strain[2].host_data(), strain[3].host_data(),
                          strain[4].host_data(), strain[5].host_data()};
  const auto stride =
      static_cast<std::size_t>(phase.manager->s1.gradients_stride);
  mgis::real* const gradients = phase.manager->s1.gradients.data();

  for (std::size_t p = 0; p != phase.voxel_indices.size(); ++p) {
    const std::size_t idx = phase.voxel_indices[p];
    double eps[6] = {raw[0][idx], raw[1][idx], raw[2][idx],
                     raw[3][idx], raw[4][idx], raw[5][idx]};
    if (plane_strain && (eps[detail::kAntiPlaneComponentXz] != 0.0 ||
                         eps[detail::kAntiPlaneComponentYz] != 0.0)) {
      throw std::runtime_error(
          "MultiMaterialMgisLaw: non-zero anti-plane strain under PlaneStrain "
          "at linear voxel index " +
          std::to_string(idx));
    }
    if (phase.has_rotation) {
      const auto& r = phase.rotation_is_field ? phase.phase_rotations[p]
                                              : phase.uniform_rotation;
      double eps_m[6] = {};
      detail::rotate_sym_global_to_material(r, eps, eps_m);
      std::copy_n(eps_m, 6, eps);
    }
    const std::size_t base = p * stride;
    if (!phase.is_finite_strain) {
      for (int c = 0; c < phase.ng; ++c) {
        gradients[base + static_cast<std::size_t>(c)] =
            static_cast<mgis::real>(eps[c]);
      }
    } else {
      const int nf = detail::mgis_finite_tensor_count(phase.hypothesis);
      const double f_m[9] = {1.0 + eps[0], 1.0 + eps[1], 1.0 + eps[2],
                             eps[3],       eps[3],       eps[4],
                             eps[4],       eps[5],       eps[5]};
      for (int c = 0; c < nf; ++c) {
        gradients[base + static_cast<std::size_t>(c)] =
            static_cast<mgis::real>(f_m[c]);
      }
    }
  }
}

void MultiMaterialMgisLaw::unpack_phase_forces(
    const PhaseState& phase, std::vector<Field<double>>& sigma) const {
  const bool plane_strain =
      phase.hypothesis == mgis::behaviour::Hypothesis::PLANESTRAIN;
  const auto stride =
      static_cast<std::size_t>(phase.manager->s1.thermodynamic_forces_stride);
  const mgis::real* const forces =
      phase.manager->s1.thermodynamic_forces.data();
  double* dst[6] = {sigma[0].host_data(), sigma[1].host_data(),
                    sigma[2].host_data(), sigma[3].host_data(),
                    sigma[4].host_data(), sigma[5].host_data()};

  for (std::size_t p = 0; p != phase.voxel_indices.size(); ++p) {
    const std::size_t idx = phase.voxel_indices[p];
    const std::size_t base = p * stride;
    double sig_m[6] = {};
    for (int c = 0; c < phase.ng; ++c) {
      const double raw =
          static_cast<double>(forces[base + static_cast<std::size_t>(c)]);
      if (!std::isfinite(raw)) {
        throw std::runtime_error(
            "MultiMaterialMgisLaw: non-finite stress component " +
            std::to_string(c) + " for phase " +
            std::to_string(phase.phase_id) + " at linear voxel index " +
            std::to_string(idx));
      }
      sig_m[c] = (phase.is_finite_strain && c >= 3) ? raw * detail::kInvSqrt2
                                                    : raw;
    }
    if (phase.has_rotation) {
      const auto& r = phase.rotation_is_field ? phase.phase_rotations[p]
                                              : phase.uniform_rotation;
      double sig_g[6] = {};
      detail::rotate_sym_material_to_global(r, sig_m, sig_g);
      std::copy_n(sig_g, 6, sig_m);
    }
    for (int c = 0; c < detail::kStrainComponentCount; ++c) {
      dst[c][idx] = (plane_strain && c >= 4) ? 0.0 : sig_m[c];
    }
  }
}

void MultiMaterialMgisLaw::unpack_phase_tangent(
    const PhaseState& phase, std::vector<Field<double>>& tangent) const {
  const bool plane_strain =
      phase.hypothesis == mgis::behaviour::Hypothesis::PLANESTRAIN;
  const auto kstride = static_cast<std::size_t>(phase.manager->K_stride);
  const mgis::real* const K = phase.manager->K.data();
  const int nf = phase.is_finite_strain
                     ? detail::mgis_finite_tensor_count(phase.hypothesis)
                     : phase.ng;

  double* dst[36];
  for (int c = 0; c < detail::kTangentComponentCount; ++c) {
    dst[c] = tangent[static_cast<std::size_t>(c)].host_data();
  }

  for (std::size_t p = 0; p != phase.voxel_indices.size(); ++p) {
    const std::size_t idx = phase.voxel_indices[p];
    const std::size_t base = p * kstride;
    for (std::size_t k = 0; k < kstride; ++k) {
      if (!std::isfinite(static_cast<double>(K[base + k]))) {
        throw std::runtime_error(
            "MultiMaterialMgisLaw: non-finite tangent entry for phase " +
            std::to_string(phase.phase_id) + " at linear voxel index " +
            std::to_string(idx));
      }
    }
    double k_m[36] = {};
    if (!phase.is_finite_strain) {
      for (int a = 0; a < phase.ng; ++a) {
        for (int b = 0; b < phase.ng; ++b) {
          k_m[a * 6 + b] = static_cast<double>(
              K[base + static_cast<std::size_t>(a * phase.ng + b)]);
        }
      }
    } else {
      for (int a = 0; a < phase.ng; ++a) {
        const double row_scale = (a >= 3) ? detail::kInvSqrt2 : 1.0;
        k_m[a * 6 + 0] = row_scale * static_cast<double>(K[base + a * nf + 0]);
        k_m[a * 6 + 1] = row_scale * static_cast<double>(K[base + a * nf + 1]);
        k_m[a * 6 + 2] = row_scale * static_cast<double>(K[base + a * nf + 2]);
        k_m[a * 6 + 3] = row_scale * (static_cast<double>(K[base + a * nf + 3]) +
                                      static_cast<double>(K[base + a * nf + 4]));
        if (!plane_strain) {
          k_m[a * 6 + 4] = row_scale * (static_cast<double>(K[base + a * nf + 5]) +
                                        static_cast<double>(K[base + a * nf + 6]));
          k_m[a * 6 + 5] = row_scale * (static_cast<double>(K[base + a * nf + 7]) +
                                        static_cast<double>(K[base + a * nf + 8]));
        }
      }
    }
    if (phase.has_rotation) {
      const auto& r = phase.rotation_is_field ? phase.phase_rotations[p]
                                              : phase.uniform_rotation;
      double k_g[36] = {};
      detail::rotate_sym_tangent_material_to_global(r, k_m, k_g);
      for (int c = 0; c < detail::kTangentComponentCount; ++c) {
        dst[c][idx] = k_g[c];
      }
    } else {
      for (int c = 0; c < detail::kTangentComponentCount; ++c) {
        dst[c][idx] = k_m[c];
      }
    }
  }
}

}  // namespace materials
}  // namespace alouette
