// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file MgisLaw.cxx
 * \brief The MFront/MGIS constitutive adapter: implementation.
 * \author Tommaso Barani
 */
#include "alouette/materials/MgisLaw.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "MGIS/Behaviour/Hypothesis.hxx"
#include "MGIS/Behaviour/Variable.hxx"

namespace alouette {
namespace materials {

namespace {

/// The seam's component count (LocalLaw.h): six per-voxel strain/stress
/// components, TFEL order (xx, yy, zz, xy, xz, yz), true tensor shears.
constexpr int kStrainComponentCount = homogenization::mechanics::kStrainComponents;

/// The MGIS component count under Tridimensional (measured: strides 6/6/36).
constexpr int kTridimensionalComponentCount = 6;

/// The MGIS component count under PlaneStrain (measured: strides 4/4/16),
/// order (xx, yy, zz, xy).
constexpr int kPlaneStrainComponentCount = 4;

/// TFEL indices of the ANTI-PLANE strain components (xz, yz): the ones
/// MGIS's PlaneStrain hypothesis cannot express (design note section 9).
constexpr int kAntiPlaneComponentXz = 4;
constexpr int kAntiPlaneComponentYz = 5;

/// The tangent's row stride: `K[a*6 + b]` with `sigma_a = K_ab eps_b`
/// (LocalLaw.h; MGIS's own K is row-major `a*ng + b`, the identity map on
/// the Tridimensional components).
constexpr int kTangentRowStride = kStrainComponentCount;
constexpr int kTangentComponentCount = kTangentRowStride * kTangentRowStride;

/**
 * \brief A local slab extent, refused unless positive.
 *
 * Field's own constructors refuse non-positive extents the same way, so a
 * law can never describe a slab the fields cannot.
 *
 * \param value The requested extent.
 * \param name  The axis name, for the refusal message.
 * \return `value`, unchanged.
 * \throws std::invalid_argument If `value <= 0`.
 */
int checked_extent(int value, const char* name) {
  if (value <= 0) {
    throw std::invalid_argument(std::string("MgisLaw: non-positive slab extent ") +
                                name + " = " + std::to_string(value));
  }
  return value;
}

/**
 * \brief Whether a pseudo-time step is physical for integrate().
 *
 * \param dt The candidate time step.
 * \return true iff `dt` is finite and strictly positive.
 */
bool is_physical_time_step(double dt) {
  return std::isfinite(dt) && (dt > 0.0);
}

/**
 * \brief Map the public hypothesis enum onto MGIS's.
 *
 * \param hypothesis The public hypothesis.
 * \return The MGIS hypothesis.
 * \throws std::runtime_error If the enum holds no known value (unreachable
 *         through the public API; the throw keeps the switch total).
 */
mgis::behaviour::Hypothesis to_mgis_hypothesis(MgisHypothesis hypothesis) {
  switch (hypothesis) {
    case MgisHypothesis::Tridimensional:
      return mgis::behaviour::Hypothesis::TRIDIMENSIONAL;
    case MgisHypothesis::PlaneStrain:
      return mgis::behaviour::Hypothesis::PLANESTRAIN;
  }
  throw std::runtime_error("MgisLaw: unsupported modelling hypothesis");
}

/**
 * \brief The MGIS component count of a hypothesis.
 *
 * \param hypothesis The public hypothesis.
 * \return 6 for Tridimensional, 4 for PlaneStrain.
 */
int mgis_component_count(MgisHypothesis hypothesis) {
  return hypothesis == MgisHypothesis::Tridimensional
             ? kTridimensionalComponentCount
             : kPlaneStrainComponentCount;
}

/**
 * \brief Load a behaviour, mapping MGIS's failure into the adapter's own
 *        message with both paths named.
 *
 * \param library_path   The behaviour library (.so) path.
 * \param behaviour_name The behaviour inside it.
 * \param hypothesis     The MGIS hypothesis to load for.
 * \return The loaded behaviour.
 * \throws std::runtime_error If MGIS refuses the load (missing library,
 *         missing behaviour, or the behaviour not defined for the
 *         hypothesis); MGIS's own message is appended.
 */
mgis::behaviour::Behaviour load_behaviour_or_throw(
    const std::string& library_path, const std::string& behaviour_name,
    mgis::behaviour::Hypothesis hypothesis) {
  try {
    return mgis::behaviour::load(library_path, behaviour_name, hypothesis);
  } catch (const std::exception& error) {
    throw std::runtime_error("MgisLaw: failed to load behaviour '" +
                             behaviour_name + "' from '" + library_path +
                             "' (hypothesis " +
                             mgis::behaviour::toString(hypothesis) + "): " +
                             error.what());
  }
}

/**
 * \brief Render a field's extents for a refusal message.
 *
 * \param field The field to describe.
 * \return The local extents as "(nx, ny, nz)".
 */
std::string field_shape_text(const Field<double>& field) {
  const auto shape = field.shape3();
  return "(" + std::to_string(shape[0]) + ", " + std::to_string(shape[1]) +
         ", " + std::to_string(shape[2]) + ")";
}

/**
 * \brief Refuse a field whose extents are not the local slab's.
 *
 * The refusal is a hard requirement of this adapter: the manager's
 * integration points ARE the slab's voxels, so a field of another shape
 * cannot be repacked without either truncation or broadcast -- both
 * silently wrong.
 *
 * \param field The field to check.
 * \param nx    Slab extent along the fast axis.
 * \param ny    Slab extent along the middle axis.
 * \param nz    Slab extent along the slow axis.
 * \param what  The refusal subject (e.g. "material property 'YoungModulus'").
 * \throws std::invalid_argument If the extents disagree, naming both.
 */
void require_slab_shape(const Field<double>& field, int nx, int ny, int nz,
                        const std::string& what) {
  const auto shape = field.shape3();
  if (shape[0] != nx || shape[1] != ny || shape[2] != nz) {
    throw std::invalid_argument("MgisLaw: " + what + " has extents " +
                                field_shape_text(field) + ", expected (" +
                                std::to_string(nx) + ", " + std::to_string(ny) +
                                ", " + std::to_string(nz) + ")");
  }
}

/**
 * \brief The declared names of a MGIS variable list, comma-joined.
 *
 * \param variables The declaration list (mps, esvs, ...).
 * \return The names in declaration order, or "(none)" for an empty list.
 */
std::string declared_names(const std::vector<mgis::behaviour::Variable>& variables) {
  std::string names;
  for (const auto& variable : variables) {
    if (!names.empty()) {
      names += ", ";
    }
    names += variable.name;
  }
  return names.empty() ? "(none)" : names;
}

/**
 * \brief Write the per-voxel material properties into the manager's own
 *        per-point property storage.
 *
 * The points are filled in the x-fastest (k, j, i) order the Fields are
 * stored in, which is exactly the manager's point order -- so phase
 * differences enter as spatially varying properties without any per-phase
 * manager (design note section 3(g)-ii).
 *
 * \param state      The manager state to write (s1 at construction; update()
 *                   then promotes the values to s0).
 * \param behaviour  The loaded behaviour, for name/type validation and the
 *                   refusal messages.
 * \param nx, ny, nz The local slab extents.
 * \param properties The per-voxel property fields keyed by their MGIS names.
 * \throws std::runtime_error If a name is not a declared material property
 *         of the behaviour (the name and the declared list are quoted).
 * \throws std::invalid_argument If a field's extents are not the slab's,
 *         a declared property is not scalar (a Field carries scalars), any
 *         property voxel is non-finite, or a declared material property is
 *         missing from `properties`.
 */
void write_material_properties(
    mgis::behaviour::MaterialStateManager& state,
    const mgis::behaviour::Behaviour& behaviour, int nx, int ny, int nz,
    const std::map<std::string, Field<double>>& properties) {
  for (const auto& entry : properties) {
    const std::string& name = entry.first;
    const Field<double>& field = entry.second;
    require_slab_shape(field, nx, ny, nz, "material property '" + name + "'");
    if (!mgis::behaviour::contains(behaviour.mps, name)) {
      throw std::runtime_error(
          "MgisLaw: behaviour '" + behaviour.behaviour +
          "' declares no material property '" + name + "'; declared: " +
          declared_names(behaviour.mps));
    }
    if (mgis::behaviour::getVariable(behaviour.mps, name).type !=
        mgis::behaviour::Variable::SCALAR) {
      throw std::invalid_argument(
          "MgisLaw: material property '" + name + "' of behaviour '" +
          behaviour.behaviour +
          "' is not scalar; a Field can only carry a scalar property (v1)");
    }
    // The x-fastest (k, j, i) traversal IS the Field's storage order and IS
    // the manager's point order: the values arrive at the integration points
    // in the layout they were written in, with no transpose anywhere.
    std::vector<mgis::real> values(field.size());
    std::size_t point = 0;
    for (int k = 0; k != nz; ++k) {
      for (int j = 0; j != ny; ++j) {
        for (int i = 0; i != nx; ++i, ++point) {
          const double value = field.host(i, j, k);
          if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "MgisLaw: non-finite material property '" + name +
                "' at voxel (i=" + std::to_string(i) + ", j=" +
                std::to_string(j) + ", k=" + std::to_string(k) +
                "): value " + std::to_string(value));
          }
          values[point] = static_cast<mgis::real>(value);
        }
      }
    }
    // LOCAL_STORAGE: the manager COPIES into its own per-point vector (the
    // header's "manager's own per-point property storage"), so the Field
    // does not have to outlive the law.
    mgis::behaviour::setMaterialProperty(
        state, name, std::span<mgis::real>(values),
        mgis::behaviour::MaterialStateManager::LOCAL_STORAGE,
        mgis::behaviour::MaterialStateManager::UPDATE);
  }
  for (const auto& mp : behaviour.mps) {
    if (properties.find(mp.name) == properties.end()) {
      throw std::invalid_argument(
          "MgisLaw: missing required material property '" + mp.name +
          "' for behaviour '" + behaviour.behaviour + "'; declared: " +
          declared_names(behaviour.mps));
    }
  }
}

/**
 * \brief Write the constant temperature on the Temperature external state
 *        variable, on every voxel (a uniform holder: MGIS broadcasts it).
 *
 * \param state       The manager state to write.
 * \param behaviour   The loaded behaviour, for validation.
 * \param temperature The temperature value.
 * \throws std::runtime_error If the behaviour declares no Temperature
 *         external state variable: MFront declares it on every behaviour,
 *         and an integration without it throws at the first call, so the
 *         adapter refuses up front with the behaviour named.
 */
void write_temperature(mgis::behaviour::MaterialStateManager& state,
                       const mgis::behaviour::Behaviour& behaviour,
                       double temperature) {
  if (!mgis::behaviour::contains(behaviour.esvs, "Temperature")) {
    throw std::runtime_error(
        "MgisLaw: behaviour '" + behaviour.behaviour +
        "' declares no 'Temperature' external state variable; the adapter "
        "sets it (the MFront convention) and cannot drive this behaviour "
        "without it");
  }
  mgis::behaviour::setExternalStateVariable(
      state, "Temperature", static_cast<mgis::real>(temperature));
}

/**
 * \brief Refuse strain/sigma buffers that do not match the seam.
 *
 * \param strain The six per-voxel strain components.
 * \param sigma  The six per-voxel stress components.
 * \param nx, ny, nz The local slab extents.
 * \param where  The calling method, for the refusal message.
 * \throws std::invalid_argument On a wrong component count or a field whose
 *         extents are not the slab's.
 */
void require_component_buffers(const std::vector<Field<double>>& strain,
                               const std::vector<Field<double>>& sigma, int nx,
                               int ny, int nz, const char* where) {
  if (strain.size() != static_cast<std::size_t>(kStrainComponentCount)) {
    throw std::invalid_argument(
        std::string(where) + ": expected " +
        std::to_string(kStrainComponentCount) + " strain components, got " +
        std::to_string(strain.size()));
  }
  if (sigma.size() != static_cast<std::size_t>(kStrainComponentCount)) {
    throw std::invalid_argument(
        std::string(where) + ": expected " +
        std::to_string(kStrainComponentCount) + " stress components, got " +
        std::to_string(sigma.size()));
  }
  for (std::size_t c = 0; c != strain.size(); ++c) {
    require_slab_shape(strain[c], nx, ny, nz,
                       std::string(where) + ": strain component " +
                           std::to_string(c));
  }
  for (std::size_t c = 0; c != sigma.size(); ++c) {
    require_slab_shape(sigma[c], nx, ny, nz,
                       std::string(where) + ": stress component " +
                           std::to_string(c));
  }
}

/**
 * \brief Refuse a non-finite strain component before it reaches MGIS.
 *
 * The house rule: never let NaN flow into a constitutive integration
 * silently -- a NaN that enters the behaviour comes back as a plausible-
 * looking NaN field at best, and as an MFront convergence failure whose
 * message does not name the input at worst.
 *
 * \param strain The six per-voxel strain components.
 * \param nx, ny, nz The local slab extents.
 * \param where  The calling method, for the refusal message.
 * \throws std::runtime_error If any component holds a non-finite value, at
 *         the first (component, voxel) where it is found.
 */
void require_finite_strain(const std::vector<Field<double>>& strain, int nx,
                           int ny, int nz, const char* where) {
  for (std::size_t c = 0; c != strain.size(); ++c) {
    const Field<double>& field = strain[c];
    for (int k = 0; k != nz; ++k) {
      for (int j = 0; j != ny; ++j) {
        for (int i = 0; i != nx; ++i) {
          const double value = field.host(i, j, k);
          if (!std::isfinite(value)) {
            throw std::runtime_error(
                std::string(where) + ": non-finite strain component " +
                std::to_string(c) + " at voxel (i=" + std::to_string(i) +
                ", j=" + std::to_string(j) + ", k=" + std::to_string(k) +
                "): value " + std::to_string(value));
          }
        }
      }
    }
  }
}

/**
 * \brief Integrate the manager's voxels from s0 and refuse any exit status
 *        other than 1.
 *
 * This is the shared body of the two public paths. It lives in a free
 * function, not in the header's `integrate_now`, because MGIS's integrate
 * takes a MUTABLE manager and `integrate_now` is declared const (see the
 * file comment); the caller is the non-const public method, where the
 * object -- and its manager -- are mutable.
 *
 * \param manager   The one 1:1 manager (its s1 gradients were just packed).
 * \param behaviour The behaviour, for the refusal message.
 * \param type      The integration type: INTEGRATION_NO_TANGENT_OPERATOR on
 *                  the plain fixed-point path, the consistent-tangent type
 *                  on the Newton path.
 * \param dt        The pseudo-time step.
 * \param where     The calling method, for the refusal message.
 * \throws std::runtime_error If the exit status is not 1 (1 = reliable;
 *         0 = computed but unreliable; -1 = failed): the status, the first
 *         flagged integration point and MGIS's own message are carried.
 */
void integrate_from_s0(mgis::behaviour::MaterialDataManager& manager,
                       const mgis::behaviour::Behaviour& behaviour,
                       mgis::behaviour::IntegrationType type, double dt,
                       const char* where) {
  mgis::behaviour::BehaviourIntegrationOptions options;
  options.integration_type = type;
  const auto result =
      mgis::behaviour::integrate(manager, options, dt, 0, manager.n);
  if (result.exit_status == 1) {
    return;
  }
  std::string message = std::string(where) +
                        ": integration of behaviour '" + behaviour.behaviour +
                        "' returned exit status " +
                        std::to_string(result.exit_status) +
                        " (only 1 is reliable)";
  if (result.n != std::numeric_limits<mgis::size_type>::max()) {
    message += " at integration point " + std::to_string(result.n);
  }
  if (!result.error_message.empty()) {
    message += ": " + result.error_message;
  }
  throw std::runtime_error(message);
}

}  // namespace

MgisLaw::MgisLaw(int nx, int ny, int nz, const std::string& library_path,
                 const std::string& behaviour_name, MgisHypothesis hypothesis,
                 double time_step,
                 const std::map<std::string, Field<double>>& material_properties,
                 double temperature)
    : nx_(checked_extent(nx, "nx")),
      ny_(checked_extent(ny, "ny")),
      nz_(checked_extent(nz, "nz")),
      ng_(mgis_component_count(hypothesis)),
      hypothesis_(to_mgis_hypothesis(hypothesis)),
      dt_(time_step),
      temperature_(temperature),
      behaviour_(load_behaviour_or_throw(library_path, behaviour_name,
                                         hypothesis_)),
      manager_(behaviour_,
               static_cast<mgis::size_type>(
                   static_cast<std::size_t>(nx_) *
                   static_cast<std::size_t>(ny_) *
                   static_cast<std::size_t>(nz_))) {
  if (behaviour_.btype !=
      mgis::behaviour::Behaviour::STANDARDSTRAINBASEDBEHAVIOUR) {
    throw std::invalid_argument(
        "MgisLaw: behaviour '" + behaviour_.behaviour +
        "' is not a standard small-strain behaviour (btype = " +
        std::to_string(static_cast<int>(behaviour_.btype)) +
        "); finite-strain and non-strain-based behaviours are unsupported");
  }
  if (behaviour_.symmetry != mgis::behaviour::Behaviour::ISOTROPIC &&
      behaviour_.symmetry != mgis::behaviour::Behaviour::ORTHOTROPIC) {
    throw std::invalid_argument(
        "MgisLaw: behaviour '" + behaviour_.behaviour +
        "' has unsupported material symmetry (symmetry = " +
        std::to_string(static_cast<int>(behaviour_.symmetry)) +
        "; expected ISOTROPIC or ORTHOTROPIC)");
  }
  if (!is_physical_time_step(dt_)) {
    throw std::runtime_error("MgisLaw: non-physical time step " +
                             std::to_string(dt_) +
                             " (must be finite and > 0)");
  }
  if (!std::isfinite(temperature_)) {
    throw std::invalid_argument("MgisLaw: non-finite temperature " +
                                std::to_string(temperature_));
  }
  write_material_properties(manager_.s1, behaviour_, nx_, ny_, nz_,
                            material_properties);
  write_temperature(manager_.s1, behaviour_, temperature_);
  // Seed s0 from s1: the per-point properties and the Temperature external
  // state variable must exist at the START of the step too, or the first
  // integration reads them from an empty state. update() (verified direction
  // s0 <- s1, design note section 3(g)-v) also zeroes K, the wanted initial
  // tangent state.
  mgis::behaviour::update(manager_);
}

// The header carries the contract. The refusal shares the constructor's
// physicality check, so the two can never disagree on what a usable dt is.
void MgisLaw::set_time_step(double dt) {
  if (!is_physical_time_step(dt)) {
    throw std::invalid_argument("MgisLaw::set_time_step: non-physical time "
                                "step " +
                                std::to_string(dt) +
                                " (must be finite and > 0)");
  }
  dt_ = dt;
}

// Promotes the state: s0 <- s1, the verified update() direction (the
// upstream header comment claims the opposite; see the file comment). The
// pseudo-time driver calls this BETWEEN steps, after a converged solve;
// within a step the adapter keeps re-integrating from s0.
void MgisLaw::commit() {
  // mgis::behaviour::update(): s0 <- s1 and K zeroed -- verified against
  // MaterialDataManager.cxx; the upstream header comment claims the opposite
  // direction (upstream documentation defect, design note section 3(g)-v).
  mgis::behaviour::update(manager_);
}

// The header carries the contract. The plain path: validate, repack into
// s1's gradients, integrate FROM s0 (dt_ is the current pseudo-step), then
// repack s1's thermodynamic forces out.
void MgisLaw::stress(const std::vector<Field<double>>& strain,
                     std::vector<Field<double>>& sigma) {
  require_component_buffers(strain, sigma, nx_, ny_, nz_, "MgisLaw::stress");
  require_finite_strain(strain, nx_, ny_, nz_, "MgisLaw::stress");
  pack_gradients(strain);
  integrate_from_s0(manager_, behaviour_,
                    mgis::behaviour::IntegrationType::INTEGRATION_NO_TANGENT_OPERATOR,
                    dt_, "MgisLaw::stress");
  unpack_forces(sigma);
}

// The header carries the contract. The Newton path: same repack and s0
// discipline as stress(), with INTEGRATION_CONSISTENT_TANGENT_OPERATOR, then
// forces and the K array out.
void MgisLaw::stress_and_tangent(const std::vector<Field<double>>& strain,
                                 std::vector<Field<double>>& sigma,
                                 std::vector<Field<double>>& tangent) {
  require_component_buffers(strain, sigma, nx_, ny_, nz_,
                            "MgisLaw::stress_and_tangent");
  require_finite_strain(strain, nx_, ny_, nz_, "MgisLaw::stress_and_tangent");
  pack_gradients(strain);
  integrate_from_s0(
      manager_, behaviour_,
      mgis::behaviour::IntegrationType::INTEGRATION_CONSISTENT_TANGENT_OPERATOR,
      dt_, "MgisLaw::stress_and_tangent");
  unpack_forces_and_tangent(sigma, tangent);
}

/**
 * \brief The repack in: the per-component Fields into the manager's
 *        point-major gradients span, written directly.
 *
 * Under PlaneStrain the anti-plane components (xz, yz) are refused BEFORE
 * anything is written: the hypothesis's 4-component world (xx, yy, zz, xy)
 * has no slot for them, and packing only the expressible part would
 * silently drop the load (a permanent hypothesis limitation, design note
 * section 9).
 *
 * \param strain The six per-voxel strain components.
 * \throws std::runtime_error On a non-zero anti-plane component under
 *         PlaneStrain, naming the component and the voxel.
 */
void MgisLaw::pack_gradients(const std::vector<Field<double>>& strain) const {
  if (hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN) {
    for (int k = 0; k != nz_; ++k) {
      for (int j = 0; j != ny_; ++j) {
        for (int i = 0; i != nx_; ++i) {
          const double xz = strain[kAntiPlaneComponentXz].host(i, j, k);
          const double yz = strain[kAntiPlaneComponentYz].host(i, j, k);
          if (xz != 0.0 || yz != 0.0) {
            throw std::runtime_error(
                "MgisLaw: non-zero anti-plane strain (xz = " +
                std::to_string(xz) + ", yz = " + std::to_string(yz) +
                ") at voxel (i=" + std::to_string(i) + ", j=" +
                std::to_string(j) + ", k=" + std::to_string(k) +
                "): MGIS's PlaneStrain hypothesis cannot express the "
                "anti-plane components (a permanent hypothesis limitation, "
                "design note section 9); use MgisHypothesis::Tridimensional "
                "for 2D mechanics");
          }
        }
      }
    }
  }
  const auto stride =
      static_cast<std::size_t>(manager_.s1.gradients_stride);
  mgis::real* const gradients = manager_.s1.gradients.data();
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * stride;
        for (int c = 0; c != ng_; ++c) {
          gradients[base + static_cast<std::size_t>(c)] =
              static_cast<mgis::real>(
                  strain[static_cast<std::size_t>(c)].host(i, j, k));
        }
      }
    }
  }
}

/**
 * \brief The repack out: the manager's point-major thermodynamic forces
 *        into the per-component stress Fields.
 *
 * Under PlaneStrain the anti-plane output slots (xz, yz) are written as
 * zero: the hypothesis produces no datum for them, the caller's anti-plane
 * strains were verified zero on the way in, and the served 4-component
 * world uses only its own block (design note section 9).
 *
 * \param sigma OUT: the six per-voxel stress components.
 * \throws std::runtime_error If any unpacked stress entry is non-finite.
 */
void MgisLaw::unpack_forces(std::vector<Field<double>>& sigma) const {
  const auto stride =
      static_cast<std::size_t>(manager_.s1.thermodynamic_forces_stride);
  const mgis::real* const forces =
      manager_.s1.thermodynamic_forces.data();
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * stride;
        for (int c = 0; c != ng_; ++c) {
          const double value =
              static_cast<double>(forces[base + static_cast<std::size_t>(c)]);
          if (!std::isfinite(value)) {
            throw std::runtime_error(
                "MgisLaw: non-finite stress component " + std::to_string(c) +
                " at voxel (i=" + std::to_string(i) + ", j=" +
                std::to_string(j) + ", k=" + std::to_string(k) +
                "): value " + std::to_string(value));
          }
        }
      }
    }
  }
  point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * stride;
        for (int c = 0; c != ng_; ++c) {
          sigma[static_cast<std::size_t>(c)].host(i, j, k) =
              static_cast<double>(forces[base + static_cast<std::size_t>(c)]);
        }
        if (plane_strain) {
          sigma[kAntiPlaneComponentXz].host(i, j, k) = 0.0;
          sigma[kAntiPlaneComponentYz].host(i, j, k) = 0.0;
        }
      }
    }
  }
}

/**
 * \brief The repack out for the tangent path: forces plus the manager's
 *        K array into the 36 per-voxel tangent Fields.
 *
 * The TRUE-shear convention is native to MGIS (K[21] = 2 mu, measured):
 * the values are copied, never corrected. Under PlaneStrain the 4x4 block
 * maps onto the (0..3)x(0..3) corner and every entry touching the
 * anti-plane axes is zero -- the hypothesis's scope, matching the refusal
 * on the way in (design note section 9).
 *
 * \param sigma   OUT: the six per-voxel stress components.
 * \param tangent OUT: the 36 per-voxel tangent components K[a*6+b];
 *                rebuilt when its size is not 36.
 * \throws std::invalid_argument If a pre-sized tangent field's extents
 *         disagree with the slab.
 * \throws std::runtime_error If any unpacked stress or tangent entry is
 *         non-finite.
 */
void MgisLaw::unpack_forces_and_tangent(
    std::vector<Field<double>>& sigma,
    std::vector<Field<double>>& tangent) const {
  unpack_forces(sigma);
  const auto kstride = static_cast<std::size_t>(manager_.K_stride);
  const mgis::real* const K = manager_.K.data();
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * kstride;
        for (int a = 0; a != kStrainComponentCount; ++a) {
          for (int b = 0; b != kStrainComponentCount; ++b) {
            if (!plane_strain || (a < ng_ && b < ng_)) {
              const double value = static_cast<double>(
                  K[base + static_cast<std::size_t>(a * ng_ + b)]);
              if (!std::isfinite(value)) {
                throw std::runtime_error(
                    "MgisLaw: non-finite tangent entry K(" + std::to_string(a) +
                    ", " + std::to_string(b) + ") at voxel (i=" +
                    std::to_string(i) + ", j=" + std::to_string(j) + ", k=" +
                    std::to_string(k) + "): value " + std::to_string(value));
              }
            }
          }
        }
      }
    }
  }
  if (tangent.size() != static_cast<std::size_t>(kTangentComponentCount)) {
    tangent.clear();
    tangent.reserve(kTangentComponentCount);
    for (int a = 0; a != kTangentComponentCount; ++a) {
      tangent.emplace_back(Field<double>("K" + std::to_string(a), nx_, ny_,
                                         nz_));
    }
  } else {
    for (std::size_t a = 0; a != tangent.size(); ++a) {
      require_slab_shape(tangent[a], nx_, ny_, nz_,
                         "tangent component " + std::to_string(a));
    }
  }
  point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * kstride;
        for (int a = 0; a != kStrainComponentCount; ++a) {
          for (int b = 0; b != kStrainComponentCount; ++b) {
            double value = 0.0;
            if (!plane_strain || (a < ng_ && b < ng_)) {
              value = static_cast<double>(
                  K[base + static_cast<std::size_t>(a * ng_ + b)]);
            }
            tangent[static_cast<std::size_t>(a * kTangentRowStride + b)]
                .host(i, j, k) = value;
          }
        }
      }
    }
  }
}

}  // namespace materials
}  // namespace alouette
