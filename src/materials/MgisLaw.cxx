// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file MgisLaw.cxx
 * \brief The MFront/MGIS constitutive adapter: lifecycle, state variables, rotations, and integration entrypoints.
 * \author Tommaso Barani
 */
#include "alouette/materials/MgisLaw.h"

#include "materials/MgisHelpers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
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


void writeTemperatureInitial(mgis::behaviour::MaterialStateManager& state,
                               const mgis::behaviour::Behaviour& behaviour,
                               double temperature) {
  detail::validateScalarEsv(behaviour, "Temperature", "MgisLaw");
  mgis::behaviour::setExternalStateVariable(
      state, "Temperature", static_cast<mgis::real>(temperature));
}

void checkBehaviourSupported(const mgis::behaviour::Behaviour& behaviour) {
  if (behaviour.btype !=
          mgis::behaviour::Behaviour::STANDARDSTRAINBASEDBEHAVIOUR &&
      behaviour.btype !=
          mgis::behaviour::Behaviour::STANDARDFINITESTRAINBEHAVIOUR) {
    throw std::invalid_argument(
        "MgisLaw: behaviour '" + behaviour.behaviour +
        "' is not a standard small-strain or finite-strain behaviour (btype = " +
        std::to_string(static_cast<int>(behaviour.btype)) + ")");
  }
  if (behaviour.symmetry != mgis::behaviour::Behaviour::ISOTROPIC &&
      behaviour.symmetry != mgis::behaviour::Behaviour::ORTHOTROPIC) {
    throw std::invalid_argument(
        "MgisLaw: behaviour '" + behaviour.behaviour +
        "' has unsupported material symmetry (symmetry = " +
        std::to_string(static_cast<int>(behaviour.symmetry)) +
        "; expected ISOTROPIC or ORTHOTROPIC)");
  }
}

}  // namespace

MgisLaw::MgisLaw(int nx, int ny, int nz, const std::string& library_path,
                 const std::string& behaviour_name, MgisHypothesis hypothesis,
                 double time_step,
                 const std::map<std::string, Field<double>>& material_properties,
                 double temperature)
    : nx_(detail::checkedExtent(nx, "nx", "MgisLaw")),
      ny_(detail::checkedExtent(ny, "ny", "MgisLaw")),
      nz_(detail::checkedExtent(nz, "nz", "MgisLaw")),
      ng_(detail::mgisComponentCount(hypothesis)),
      hypothesis_(detail::toMgisHypothesis(hypothesis)),
      dt_(time_step),
      temperature_(temperature),
      library_path_(library_path),
      behaviour_name_(behaviour_name),
      material_properties_(material_properties),
      behaviour_(std::make_unique<mgis::behaviour::Behaviour>(
          detail::loadBehaviourOrThrow(
              library_path_, behaviour_name_, hypothesis_,
              finite_strain_stress_, "MgisLaw"))),
      manager_(std::make_unique<mgis::behaviour::MaterialDataManager>(
          *behaviour_, static_cast<mgis::size_type>(
                           static_cast<std::size_t>(nx_) *
                           static_cast<std::size_t>(ny_) *
                           static_cast<std::size_t>(nz_)))) {
  checkBehaviourSupported(*behaviour_);
  if (!detail::isPhysicalTimeStep(dt_)) {
    throw std::runtime_error("MgisLaw: non-physical time step " +
                             std::to_string(dt_) +
                             " (must be finite and > 0)");
  }
  if (!std::isfinite(temperature_)) {
    throw std::invalid_argument("MgisLaw: non-finite temperature " +
                                std::to_string(temperature_));
  }
  detail::writeMaterialProperties(manager_->s1, *behaviour_, nx_, ny_, nz_,
                                    material_properties_, nullptr, "MgisLaw");
  writeTemperatureInitial(manager_->s1, *behaviour_, temperature_);
  // Seed s0 from s1: material properties and Temperature must exist at s0 too.
  mgis::behaviour::update(*manager_);
}

void MgisLaw::setTimeStep(double dt) {
  if (!detail::isPhysicalTimeStep(dt)) {
    throw std::invalid_argument(
        "MgisLaw::setTimeStep: non-physical time step " + std::to_string(dt) +
        " (must be finite and > 0)");
  }
  dt_ = dt;
}

void MgisLaw::commit() {
  mgis::behaviour::update(*manager_);
  esv_s0_ = esv_s1_;
}

void MgisLaw::setTemperature(double temperature, bool update_s0) {
  if (!std::isfinite(temperature)) {
    throw std::invalid_argument("MgisLaw::setTemperature: non-finite value " +
                                std::to_string(temperature));
  }
  setExternalStateVariable("Temperature", temperature, update_s0);
  temperature_ = temperature;
}

void MgisLaw::setTemperature(const Field<double>& temperature,
                              bool update_s0) {
  setExternalStateVariable("Temperature", temperature, update_s0);
}

void MgisLaw::setExternalStateVariable(const std::string& name, double value,
                                          bool update_s0) {
  detail::validateScalarEsv(*behaviour_, name,
                              "MgisLaw::setExternalStateVariable");
  if (!std::isfinite(value)) {
    throw std::invalid_argument(
        "MgisLaw::setExternalStateVariable: non-finite value for '" + name +
        "': " + std::to_string(value));
  }
  const auto val = static_cast<mgis::real>(value);
  mgis::behaviour::setExternalStateVariable(
      manager_->s1, name, val, mgis::behaviour::MaterialStateManager::UPDATE);
  if (update_s0) {
    mgis::behaviour::setExternalStateVariable(
        manager_->s0, name, val, mgis::behaviour::MaterialStateManager::UPDATE);
  }
  EsvEntry entry;
  entry.is_field = false;
  entry.scalar = value;
  esv_s1_[name] = entry;
  if (update_s0) {
    esv_s0_[name] = std::move(entry);
  }
}

void MgisLaw::setExternalStateVariable(const std::string& name,
                                          const Field<double>& field,
                                          bool update_s0) {
  detail::validateScalarEsv(*behaviour_, name,
                              "MgisLaw::setExternalStateVariable");
  detail::requireHostSlabShape(field, nx_, ny_, nz_,
                                  "external state variable '" + name + "'",
                                  "MgisLaw::setExternalStateVariable");
  std::vector<mgis::real> values(field.size());
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const double v = field.host(i, j, k);
        if (!std::isfinite(v)) {
          throw std::invalid_argument(
              "MgisLaw::setExternalStateVariable: non-finite value for '" +
              name + "' at voxel (i=" + std::to_string(i) + ", j=" +
              std::to_string(j) + ", k=" + std::to_string(k) + "): " +
              std::to_string(v));
        }
        values[point] = static_cast<mgis::real>(v);
      }
    }
  }
  mgis::behaviour::setExternalStateVariable(
      manager_->s1, name, std::span<mgis::real>(values),
      mgis::behaviour::MaterialStateManager::LOCAL_STORAGE,
      mgis::behaviour::MaterialStateManager::UPDATE);
  if (update_s0) {
    mgis::behaviour::setExternalStateVariable(
        manager_->s0, name, std::span<mgis::real>(values),
        mgis::behaviour::MaterialStateManager::LOCAL_STORAGE,
        mgis::behaviour::MaterialStateManager::UPDATE);
  }
  EsvEntry entry;
  entry.is_field = true;
  entry.values = std::move(values);
  if (update_s0) {
    esv_s0_[name] = entry;
  }
  esv_s1_[name] = std::move(entry);
}

std::vector<std::string> MgisLaw::internalStateVariableNames() const {
  std::vector<std::string> names;
  names.reserve(behaviour_->isvs.size());
  for (const auto& isv : behaviour_->isvs) {
    names.push_back(isv.name);
  }
  return names;
}

int MgisLaw::internalStateVariableComponents(
    const std::string& name) const {
  const auto [offset, ncomp] = detail::resolveIsv(
      *behaviour_, hypothesis_, name, -1,
      "MgisLaw::internalStateVariableComponents");
  (void)offset;
  return ncomp;
}

Field<double> MgisLaw::internalStateVariable(const std::string& name,
                                               int component,
                                               bool committed) const {
  const auto [offset, ncomp] =
      detail::resolveIsv(*behaviour_, hypothesis_, name, component,
                          "MgisLaw::internalStateVariable");
  (void)ncomp;
  const auto& state = committed ? manager_->s0 : manager_->s1;
  const auto stride =
      static_cast<std::size_t>(state.internal_state_variables_stride);
  Field<double> out(name, nx_, ny_, nz_);
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        out.host(i, j, k) = static_cast<double>(
            state.internal_state_variables[point * stride + offset +
                                           static_cast<std::size_t>(component)]);
      }
    }
  }
  return out;
}

void MgisLaw::setInternalStateVariable(const std::string& name,
                                          const Field<double>& field,
                                          int component, bool also_commit_s0) {
  const auto [offset, ncomp] =
      detail::resolveIsv(*behaviour_, hypothesis_, name, component,
                          "MgisLaw::setInternalStateVariable");
  (void)ncomp;
  detail::requireHostSlabShape(field, nx_, ny_, nz_,
                                  "internal state variable '" + name + "'",
                                  "MgisLaw::setInternalStateVariable");
  std::vector<mgis::real> values(field.size());
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const double v = field.host(i, j, k);
        if (!std::isfinite(v)) {
          throw std::invalid_argument(
              "MgisLaw::setInternalStateVariable: non-finite value for '" +
              name + "' at voxel (i=" + std::to_string(i) + ", j=" +
              std::to_string(j) + ", k=" + std::to_string(k) + "): " +
              std::to_string(v));
        }
        values[point] = static_cast<mgis::real>(v);
      }
    }
  }
  const auto s1_stride =
      static_cast<std::size_t>(manager_->s1.internal_state_variables_stride);
  const auto s0_stride =
      static_cast<std::size_t>(manager_->s0.internal_state_variables_stride);
  for (std::size_t p = 0; p != values.size(); ++p) {
    manager_->s1.internal_state_variables[p * s1_stride + offset +
                                          static_cast<std::size_t>(component)] =
        values[p];
    if (also_commit_s0) {
      manager_->s0.internal_state_variables
          [p * s0_stride + offset + static_cast<std::size_t>(component)] =
          values[p];
    }
  }
}


void MgisLaw::setRotation(const std::array<double, 9>& r_row_major) {
  detail::validateRotationMatrix(r_row_major, "MgisLaw::setRotation");
  if (hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN) {
    detail::checkPlaneStrainRotation(r_row_major, "MgisLaw::setRotation");
  }
  has_rotation_ = true;
  rotation_is_field_ = false;
  uniform_rotation_ = r_row_major;
  field_rotations_.clear();
}

void MgisLaw::setRotationField(const std::vector<Field<double>>& r9_fields) {
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  auto packed = detail::validateAndPackRotationFields(
      r9_fields, nx_, ny_, nz_, plane_strain, "MgisLaw::setRotationField");
  has_rotation_ = true;
  rotation_is_field_ = true;
  field_rotations_ = std::move(packed);
}

std::vector<Field<double>> MgisLaw::eulerBungeToRotation(
    const Field<double>& phi1, const Field<double>& Phi,
    const Field<double>& phi2) {
  if (phi1.residency() != FieldResidency::Host ||
      Phi.residency() != FieldResidency::Host ||
      phi2.residency() != FieldResidency::Host) {
    throw std::invalid_argument(
        "MgisLaw::eulerBungeToRotation: angle fields must be Host-resident");
  }
  const auto shape = phi1.shape3();
  if (Phi.shape3() != shape || phi2.shape3() != shape) {
    throw std::invalid_argument(
        "MgisLaw::eulerBungeToRotation: angle fields must share one shape");
  }
  const int nx = shape[0];
  const int ny = shape[1];
  const int nz = shape[2];
  std::vector<Field<double>> r9;
  r9.reserve(9);
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      r9.emplace_back("R" + std::to_string(row) + std::to_string(col), nx, ny,
                      nz);
    }
  }
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double a1 = phi1.host(i, j, k);
        const double a2 = Phi.host(i, j, k);
        const double a3 = phi2.host(i, j, k);
        if (!std::isfinite(a1) || !std::isfinite(a2) || !std::isfinite(a3)) {
          throw std::invalid_argument(
              "MgisLaw::eulerBungeToRotation: non-finite Euler angle at "
              "voxel (i=" +
              std::to_string(i) + ", j=" + std::to_string(j) + ", k=" +
              std::to_string(k) + ")");
        }
        const double c1 = std::cos(a1);
        const double s1 = std::sin(a1);
        const double c = std::cos(a2);
        const double s = std::sin(a2);
        const double c2 = std::cos(a3);
        const double s2 = std::sin(a3);
        r9[0].host(i, j, k) = c1 * c2 - s1 * s2 * c;
        r9[1].host(i, j, k) = s1 * c2 + c1 * s2 * c;
        r9[2].host(i, j, k) = s2 * s;
        r9[3].host(i, j, k) = -c1 * s2 - s1 * c2 * c;
        r9[4].host(i, j, k) = -s1 * s2 + c1 * c2 * c;
        r9[5].host(i, j, k) = c2 * s;
        r9[6].host(i, j, k) = s1 * s;
        r9[7].host(i, j, k) = -c1 * s;
        r9[8].host(i, j, k) = c;
      }
    }
  }
  return r9;
}

bool MgisLaw::isFiniteStrain() const noexcept {
  return behaviour_->btype ==
         mgis::behaviour::Behaviour::STANDARDFINITESTRAINBEHAVIOUR;
}

void MgisLaw::setFiniteStrainOptions(
    MgisFiniteStrainStress stress_measure) {
  if (!isFiniteStrain()) {
    throw std::logic_error(
        "MgisLaw::setFiniteStrainOptions: behaviour '" +
        behaviour_->behaviour + "' is not a finite-strain behaviour");
  }
  if (stress_measure == finite_strain_stress_) {
    return;
  }
  auto new_behaviour = std::make_unique<mgis::behaviour::Behaviour>(
      detail::loadBehaviourOrThrow(library_path_, behaviour_name_,
                                      hypothesis_, stress_measure,
                                      "MgisLaw::setFiniteStrainOptions"));
  const mgis::size_type npoints = static_cast<mgis::size_type>(
      static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_) *
      static_cast<std::size_t>(nz_));
  // Allocate Behaviour on the heap so MaterialDataManager's `const Behaviour&`
  // binding remains stable, and perform every fallible step before committing.
  auto new_manager = std::make_unique<mgis::behaviour::MaterialDataManager>(
      *new_behaviour, npoints);
  detail::writeMaterialProperties(new_manager->s1, *new_behaviour, nx_, ny_,
                                    nz_, material_properties_, nullptr,
                                    "MgisLaw::setFiniteStrainOptions");
  writeTemperatureInitial(new_manager->s1, *new_behaviour, temperature_);
  mgis::behaviour::update(*new_manager);

  auto replay_esvs = [](mgis::behaviour::MaterialStateManager& state,
                        std::map<std::string, EsvEntry>& cache) {
    for (auto& [esv_name, entry] : cache) {
      if (entry.is_field) {
        mgis::behaviour::setExternalStateVariable(
            state, esv_name, std::span<mgis::real>(entry.values),
            mgis::behaviour::MaterialStateManager::LOCAL_STORAGE,
            mgis::behaviour::MaterialStateManager::UPDATE);
      } else {
        mgis::behaviour::setExternalStateVariable(
            state, esv_name, static_cast<mgis::real>(entry.scalar),
            mgis::behaviour::MaterialStateManager::UPDATE);
      }
    }
  };
  replay_esvs(new_manager->s1, esv_s1_);
  replay_esvs(new_manager->s0, esv_s0_);

  // Commit in destruction-safe order: old manager_ destroys while old
  // behaviour_ is still alive, then old behaviour_ is destroyed.
  manager_ = std::move(new_manager);
  behaviour_ = std::move(new_behaviour);
  finite_strain_stress_ = stress_measure;
}

void MgisLaw::stress(const std::vector<Field<double>>& strain,
                     std::vector<Field<double>>& sigma) {
  if (isFiniteStrain() &&
      finite_strain_stress_ != MgisFiniteStrainStress::Cauchy) {
    throw std::logic_error(
        "MgisLaw::stress: symmetric LocalLaw::stress requires "
        "MgisFiniteStrainStress::Cauchy for finite-strain behaviours "
        "(use stressFiniteStrain for PK1/PK2)");
  }
  detail::requireComponentBuffers(
      strain, sigma, detail::kStrainComponentCount,
      detail::kStrainComponentCount, "strain", "stress", nx_, ny_, nz_,
      "MgisLaw::stress");
  detail::requireFiniteComponents(strain, nx_, ny_, nz_, "strain",
                                    "MgisLaw::stress");
  if (isFiniteStrain()) {
    packSymAsFiniteGradients(strain);
    detail::integrateFromS0(
        *manager_, *behaviour_,
        mgis::behaviour::IntegrationType::INTEGRATION_NO_TANGENT_OPERATOR, dt_,
        "MgisLaw::stress");
    unpackFiniteCauchyAsSym(sigma);
    return;
  }
  packGradients(strain);
  detail::integrateFromS0(
      *manager_, *behaviour_,
      mgis::behaviour::IntegrationType::INTEGRATION_NO_TANGENT_OPERATOR, dt_,
      "MgisLaw::stress");
  unpackForces(sigma);
}

void MgisLaw::stressAndTangent(const std::vector<Field<double>>& strain,
                                 std::vector<Field<double>>& sigma,
                                 std::vector<Field<double>>& tangent) {
  if (isFiniteStrain() &&
      finite_strain_stress_ != MgisFiniteStrainStress::Cauchy) {
    throw std::logic_error(
        "MgisLaw::stressAndTangent: symmetric LocalLaw::stressAndTangent "
        "requires MgisFiniteStrainStress::Cauchy for finite-strain behaviours "
        "(use stressAndTangentFiniteStrain for PK1/PK2)");
  }
  detail::requireComponentBuffers(
      strain, sigma, detail::kStrainComponentCount,
      detail::kStrainComponentCount, "strain", "stress", nx_, ny_, nz_,
      "MgisLaw::stressAndTangent");
  detail::requireFiniteComponents(strain, nx_, ny_, nz_, "strain",
                                    "MgisLaw::stressAndTangent");
  if (isFiniteStrain()) {
    packSymAsFiniteGradients(strain);
    detail::integrateFromS0(
        *manager_, *behaviour_,
        mgis::behaviour::IntegrationType::INTEGRATION_CONSISTENT_TANGENT_OPERATOR,
        dt_, "MgisLaw::stressAndTangent");
    unpackFiniteCauchyTangentAsSym(sigma, tangent);
    return;
  }
  packGradients(strain);
  detail::integrateFromS0(
      *manager_, *behaviour_,
      mgis::behaviour::IntegrationType::INTEGRATION_CONSISTENT_TANGENT_OPERATOR,
      dt_, "MgisLaw::stressAndTangent");
  unpackForcesAndTangent(sigma, tangent);
}

void MgisLaw::stressFiniteStrain(const std::vector<Field<double>>& F9,
                                   std::vector<Field<double>>& stress9) {
  if (!isFiniteStrain()) {
    throw std::logic_error(
        "MgisLaw::stressFiniteStrain: behaviour '" + behaviour_->behaviour +
        "' is not a finite-strain behaviour");
  }
  detail::requireComponentBuffers(
      F9, stress9, detail::kTensorComponentCount, detail::kTensorComponentCount,
      "deformation gradient", "stress", nx_, ny_, nz_,
      "MgisLaw::stressFiniteStrain");
  detail::requireFiniteComponents(F9, nx_, ny_, nz_, "deformation gradient",
                                    "MgisLaw::stressFiniteStrain");
  packFiniteGradients(F9);
  detail::integrateFromS0(
      *manager_, *behaviour_,
      mgis::behaviour::IntegrationType::INTEGRATION_NO_TANGENT_OPERATOR, dt_,
      "MgisLaw::stressFiniteStrain");
  unpackFiniteForces(stress9);
}

void MgisLaw::stressAndTangentFiniteStrain(
    const std::vector<Field<double>>& F9, std::vector<Field<double>>& stress9,
    std::vector<Field<double>>& tangent81) {
  if (!isFiniteStrain()) {
    throw std::logic_error(
        "MgisLaw::stressAndTangentFiniteStrain: behaviour '" +
        behaviour_->behaviour + "' is not a finite-strain behaviour");
  }
  detail::requireComponentBuffers(
      F9, stress9, detail::kTensorComponentCount, detail::kTensorComponentCount,
      "deformation gradient", "stress", nx_, ny_, nz_,
      "MgisLaw::stressAndTangentFiniteStrain");
  detail::requireFiniteComponents(
      F9, nx_, ny_, nz_, "deformation gradient",
      "MgisLaw::stressAndTangentFiniteStrain");
  packFiniteGradients(F9);
  detail::integrateFromS0(
      *manager_, *behaviour_,
      mgis::behaviour::IntegrationType::INTEGRATION_CONSISTENT_TANGENT_OPERATOR,
      dt_, "MgisLaw::stressAndTangentFiniteStrain");
  unpackFiniteForcesAndTangent(F9, stress9, tangent81);
}



}  // namespace materials
}  // namespace alouette
