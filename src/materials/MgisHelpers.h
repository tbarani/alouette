// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file MgisHelpers.h
 * \brief Internal shared helpers for MFront/MGIS constitutive adapters.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Field.h"
#include "alouette/homogenization/mechanics/LocalLaw.h"
#include "alouette/materials/MgisLaw.h"

#include "MGIS/Behaviour/Behaviour.hxx"
#include "MGIS/Behaviour/BehaviourDescription.hxx"
#include "MGIS/Behaviour/FiniteStrainBehaviourOptions.hxx"
#include "MGIS/Behaviour/Hypothesis.hxx"
#include "MGIS/Behaviour/Integrate.hxx"
#include "MGIS/Behaviour/MaterialDataManager.hxx"
#include "MGIS/Behaviour/Variable.hxx"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {
namespace materials {
namespace detail {

/// Six symmetric strain/stress components in TFEL true-shear order (xx, yy, zz, xy, xz, yz).
inline constexpr int kStrainComponentCount =
    homogenization::mechanics::kStrainComponents;

/// Nine full-tensor components in TFEL order (xx, yy, zz, xy, yx, xz, zx, yz, zy).
inline constexpr int kTensorComponentCount = 9;

/// MGIS small-strain component count under Tridimensional.
inline constexpr int kTridimensionalComponentCount = 6;

/// MGIS small-strain component count under PlaneStrain (xx, yy, zz, xy).
inline constexpr int kPlaneStrainComponentCount = 4;

/// MGIS finite-strain tensor component count under PlaneStrain (xx, yy, zz, xy, yx).
inline constexpr int kPlaneStrainTensorComponentCount = 5;

/// TFEL anti-plane symmetric component index xz.
inline constexpr int kAntiPlaneComponentXz = 4;
/// TFEL anti-plane symmetric component index yz.
inline constexpr int kAntiPlaneComponentYz = 5;

/// Row stride of the 6x6 small-strain tangent.
inline constexpr int kTangentRowStride = kStrainComponentCount;
/// Total component count of the 6x6 small-strain tangent.
inline constexpr int kTangentComponentCount =
    kTangentRowStride * kTangentRowStride;

/// Row stride of the 9x9 finite-strain tangent.
inline constexpr int kFiniteTangentRowStride = kTensorComponentCount;
/// Total component count of the 9x9 finite-strain tangent.
inline constexpr int kFiniteTangentComponentCount =
    kFiniteTangentRowStride * kFiniteTangentRowStride;

/// Orthogonality tolerance for crystal rotation matrices.
inline constexpr double kRotationOrthoTol = 1e-8;

/// Tolerance for out-of-plane rotation entries under PlaneStrain.
inline constexpr double kPlaneStrainOrthoTol = 1e-12;

/// sqrt(2) for TFEL Stensor symmetric shear components.
inline constexpr double kSqrt2 = std::numbers::sqrt2;
/// 1/sqrt(2) for TFEL Stensor symmetric shear components.
inline constexpr double kInvSqrt2 = 0.5 * std::numbers::sqrt2;

/**
 * \brief Validate a positive local slab extent.
 * \param value   Candidate extent.
 * \param name    Axis name for diagnostics.
 * \param context Calling class/method prefix.
 * \return Validated extent `value`.
 * \throws std::invalid_argument If `value <= 0`.
 */
inline int checked_extent(int value, const char* name, const char* context) {
  if (value <= 0) {
    throw std::invalid_argument(std::string(context) +
                                ": non-positive slab extent " + name + " = " +
                                std::to_string(value));
  }
  return value;
}

/**
 * \brief Check whether a pseudo-time step is finite and strictly positive.
 * \param dt Candidate time step.
 * \return True iff `dt` is finite and `dt > 0`.
 */
inline bool is_physical_time_step(double dt) noexcept {
  return std::isfinite(dt) && (dt > 0.0);
}

/**
 * \brief Map public `MgisHypothesis` onto MGIS's `Hypothesis`.
 * \param hypothesis Public hypothesis enum.
 * \return Matching `mgis::behaviour::Hypothesis`.
 * \throws std::runtime_error If `hypothesis` holds an unknown enumerator.
 */
inline mgis::behaviour::Hypothesis to_mgis_hypothesis(
    MgisHypothesis hypothesis) {
  switch (hypothesis) {
    case MgisHypothesis::Tridimensional:
      return mgis::behaviour::Hypothesis::TRIDIMENSIONAL;
    case MgisHypothesis::PlaneStrain:
      return mgis::behaviour::Hypothesis::PLANESTRAIN;
  }
  throw std::runtime_error("MgisLaw: unsupported modelling hypothesis");
}

/**
 * \brief Number of small-strain components for a public hypothesis.
 * \param hypothesis Public hypothesis enum.
 * \return 6 for Tridimensional, 4 for PlaneStrain.
 */
inline int mgis_component_count(MgisHypothesis hypothesis) noexcept {
  return hypothesis == MgisHypothesis::Tridimensional
             ? kTridimensionalComponentCount
             : kPlaneStrainComponentCount;
}

/**
 * \brief Number of finite-strain tensor components for an MGIS hypothesis.
 * \param hypothesis MGIS hypothesis.
 * \return 9 for TRIDIMENSIONAL, 5 for PLANESTRAIN.
 */
inline int mgis_finite_tensor_count(
    mgis::behaviour::Hypothesis hypothesis) noexcept {
  return hypothesis == mgis::behaviour::Hypothesis::TRIDIMENSIONAL
             ? kTensorComponentCount
             : kPlaneStrainTensorComponentCount;
}

/**
 * \brief Map `MgisFiniteStrainStress` onto MGIS `FiniteStrainBehaviourOptions`.
 * \param stress_measure Requested finite-strain stress measure.
 * \return Configured `mgis::behaviour::FiniteStrainBehaviourOptions`.
 * \throws std::invalid_argument If `stress_measure` is unknown.
 */
inline mgis::behaviour::FiniteStrainBehaviourOptions
to_mgis_finite_strain_options(MgisFiniteStrainStress stress_measure) {
  mgis::behaviour::FiniteStrainBehaviourOptions opts;
  switch (stress_measure) {
    case MgisFiniteStrainStress::Cauchy:
      opts.stress_measure =
          mgis::behaviour::FiniteStrainBehaviourOptions::CAUCHY;
      opts.tangent_operator =
          mgis::behaviour::FiniteStrainBehaviourOptions::DSIG_DF;
      return opts;
    case MgisFiniteStrainStress::PK1:
      opts.stress_measure = mgis::behaviour::FiniteStrainBehaviourOptions::PK1;
      opts.tangent_operator =
          mgis::behaviour::FiniteStrainBehaviourOptions::DPK1_DF;
      return opts;
    case MgisFiniteStrainStress::PK2:
      opts.stress_measure = mgis::behaviour::FiniteStrainBehaviourOptions::PK2;
      opts.tangent_operator =
          mgis::behaviour::FiniteStrainBehaviourOptions::DS_DEGL;
      return opts;
  }
  throw std::invalid_argument(
      "MgisLaw: unsupported finite-strain stress measure");
}

/**
 * \brief Load a small-strain or finite-strain MGIS behaviour with uniform error reporting.
 * \param library_path   Absolute path to the compiled behaviour library.
 * \param behaviour_name Behaviour name inside the library.
 * \param hypothesis     MGIS modelling hypothesis.
 * \param fs_stress      Finite-strain stress measure if the behaviour is finite-strain.
 * \param context        Calling class prefix for error messages.
 * \return Loaded `mgis::behaviour::Behaviour`.
 * \throws std::runtime_error If MGIS fails to load the description or behaviour.
 */
inline mgis::behaviour::Behaviour load_behaviour_or_throw(
    const std::string& library_path, const std::string& behaviour_name,
    mgis::behaviour::Hypothesis hypothesis, MgisFiniteStrainStress fs_stress,
    const char* context) {
  try {
    if (mgis::behaviour::isStandardFiniteStrainBehaviour(library_path,
                                                         behaviour_name)) {
      return mgis::behaviour::load(to_mgis_finite_strain_options(fs_stress),
                                   library_path, behaviour_name, hypothesis);
    }
    return mgis::behaviour::load(library_path, behaviour_name, hypothesis);
  } catch (const std::exception& error) {
    throw std::runtime_error(
        std::string(context) + ": failed to load behaviour '" + behaviour_name +
        "' from '" + library_path + "' (hypothesis " +
        mgis::behaviour::toString(hypothesis) + "): " + error.what());
  }
}

/**
 * \brief Format a Field's 3D shape as `(nx, ny, nz)`.
 * \param field Field to describe.
 * \return Formatted extent string.
 */
inline std::string field_shape_text(const Field<double>& field) {
  const auto shape = field.shape3();
  return "(" + std::to_string(shape[0]) + ", " + std::to_string(shape[1]) +
         ", " + std::to_string(shape[2]) + ")";
}

/**
 * \brief Require that a Field is Host-resident and matches `(nx, ny, nz)`.
 * \param field   Field to validate.
 * \param nx      Expected fast-axis extent.
 * \param ny      Expected middle-axis extent.
 * \param nz      Expected slow-axis extent.
 * \param what    Description of the field for diagnostics.
 * \param context Calling prefix for diagnostics.
 * \throws std::invalid_argument On non-Host residency or extent mismatch.
 */
inline void require_host_slab_shape(const Field<double>& field, int nx, int ny,
                                    int nz, const std::string& what,
                                    const char* context) {
  if (field.residency() != FieldResidency::Host) {
    throw std::invalid_argument(std::string(context) + ": " + what +
                                " must be Host-resident");
  }
  const auto shape = field.shape3();
  if (shape[0] != nx || shape[1] != ny || shape[2] != nz) {
    throw std::invalid_argument(std::string(context) + ": " + what +
                                " has extents " + field_shape_text(field) +
                                ", expected (" + std::to_string(nx) + ", " +
                                std::to_string(ny) + ", " +
                                std::to_string(nz) + ")");
  }
}

/**
 * \brief Comma-join declared MGIS variable names.
 * \param variables MGIS variable list.
 * \return Joined string or `"(none)"` when empty.
 */
inline std::string declared_names(
    const std::vector<mgis::behaviour::Variable>& variables) {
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
 * \brief Validate input and output component field vectors against expected counts and slab shape.
 * \param inputs         Input component vector.
 * \param outputs        Output component vector.
 * \param expected_in    Required input component count.
 * \param expected_out   Required output component count.
 * \param in_label       Input label for error messages.
 * \param out_label      Output label for error messages.
 * \param nx             Slab extent along x.
 * \param ny             Slab extent along y.
 * \param nz             Slab extent along z.
 * \param where          Calling method name.
 * \throws std::invalid_argument On count mismatch, non-Host residency, or extent mismatch.
 */
inline void require_component_buffers(const std::vector<Field<double>>& inputs,
                                      const std::vector<Field<double>>& outputs,
                                      int expected_in, int expected_out,
                                      const char* in_label,
                                      const char* out_label, int nx, int ny,
                                      int nz, const char* where) {
  if (inputs.size() != static_cast<std::size_t>(expected_in)) {
    throw std::invalid_argument(
        std::string(where) + ": expected " + std::to_string(expected_in) + " " +
        in_label + " components, got " + std::to_string(inputs.size()));
  }
  if (outputs.size() != static_cast<std::size_t>(expected_out)) {
    throw std::invalid_argument(
        std::string(where) + ": expected " + std::to_string(expected_out) +
        " " + out_label + " components, got " + std::to_string(outputs.size()));
  }
  for (std::size_t c = 0; c != inputs.size(); ++c) {
    require_host_slab_shape(
        inputs[c], nx, ny, nz,
        std::string(in_label) + " component " + std::to_string(c), where);
  }
  for (std::size_t c = 0; c != outputs.size(); ++c) {
    require_host_slab_shape(
        outputs[c], nx, ny, nz,
        std::string(out_label) + " component " + std::to_string(c), where);
  }
}

/**
 * \brief Refuse any non-finite entry in an input component vector before MGIS integration.
 * \param components Input component Fields.
 * \param nx         Slab extent along x.
 * \param ny         Slab extent along y.
 * \param nz         Slab extent along z.
 * \param label      Input label (e.g. "strain" or "deformation gradient").
 * \param where      Calling method name.
 * \throws std::runtime_error At the first non-finite entry.
 */
inline void require_finite_components(
    const std::vector<Field<double>>& components, int nx, int ny, int nz,
    const char* label, const char* where) {
  for (std::size_t c = 0; c != components.size(); ++c) {
    const Field<double>& field = components[c];
    for (int k = 0; k != nz; ++k) {
      for (int j = 0; j != ny; ++j) {
        for (int i = 0; i != nx; ++i) {
          const double value = field.host(i, j, k);
          if (!std::isfinite(value)) {
            throw std::runtime_error(
                std::string(where) + ": non-finite " + label + " component " +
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
 * \brief Validate that a row-major 3x3 matrix is finite, orthogonal (`||R^T R - I||_inf < 1e-8`), and proper (`det(R) > 0`).
 * \param r       Row-major 3x3 rotation matrix.
 * \param context Calling method name for error messages.
 * \throws std::invalid_argument If any validation check fails.
 */
inline void validate_rotation_matrix(const std::array<double, 9>& r,
                                     const char* context) {
  for (std::size_t idx = 0; idx != 9; ++idx) {
    if (!std::isfinite(r[idx])) {
      throw std::invalid_argument(std::string(context) +
                                  ": non-finite rotation matrix entry at index " +
                                  std::to_string(idx));
    }
  }
  double max_err = 0.0;
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) {
      double dot = 0.0;
      for (int k = 0; k < 3; ++k) {
        dot += r[static_cast<std::size_t>(k * 3 + a)] *
               r[static_cast<std::size_t>(k * 3 + b)];
      }
      const double target = (a == b) ? 1.0 : 0.0;
      max_err = std::max(max_err, std::abs(dot - target));
    }
  }
  if (max_err >= kRotationOrthoTol) {
    throw std::invalid_argument(
        std::string(context) + ": rotation matrix is not orthogonal "
        "(||R^T R - I||_inf = " +
        std::to_string(max_err) + " >= 1e-8)");
  }
  const double det =
      r[0] * (r[4] * r[8] - r[5] * r[7]) - r[1] * (r[3] * r[8] - r[5] * r[6]) +
      r[2] * (r[3] * r[7] - r[4] * r[6]);
  if (!(det > 0.0)) {
    throw std::invalid_argument(std::string(context) +
                                ": rotation matrix must be proper (det(R) = " +
                                std::to_string(det) + " <= 0)");
  }
}

/**
 * \brief Check that a rotation matrix preserves the out-of-plane z-axis under PlaneStrain.
 * \param r       Validated 3x3 rotation matrix.
 * \param context Calling method name.
 * \throws std::invalid_argument If the rotation couples in-plane and out-of-plane axes.
 */
inline void check_plane_strain_rotation(const std::array<double, 9>& r,
                                        const char* context) {
  if (std::abs(r[2]) > kPlaneStrainOrthoTol ||
      std::abs(r[5]) > kPlaneStrainOrthoTol ||
      std::abs(r[6]) > kPlaneStrainOrthoTol ||
      std::abs(r[7]) > kPlaneStrainOrthoTol) {
    throw std::invalid_argument(
        std::string(context) +
        ": out-of-plane 3D rotations are incompatible with MgisHypothesis::PlaneStrain; "
        "use MgisHypothesis::Tridimensional");
  }
}

/**
 * \brief Validate 9 rotation Fields and pack into `(k, j, i)` voxel order.
 * \param r9_fields Nine row-major rotation Fields `(R00..R22)`.
 * \param nx        Slab extent along x.
 * \param ny        Slab extent along y.
 * \param nz        Slab extent along z.
 * \param plane_strain True if running under PlaneStrain.
 * \param context   Calling method name.
 * \return Compact vector of validated 3x3 rotation matrices in `(k, j, i)` order.
 * \throws std::invalid_argument On wrong count, shape mismatch, non-orthogonality, improper det, or PlaneStrain violation.
 */
inline std::vector<std::array<double, 9>> validate_and_pack_rotation_fields(
    const std::vector<Field<double>>& r9_fields, int nx, int ny, int nz,
    bool plane_strain, const char* context) {
  if (r9_fields.size() != 9) {
    throw std::invalid_argument(
        std::string(context) + ": expected 9 rotation fields, got " +
        std::to_string(r9_fields.size()));
  }
  for (std::size_t c = 0; c != 9; ++c) {
    require_host_slab_shape(r9_fields[c], nx, ny, nz,
                            "rotation field " + std::to_string(c), context);
  }
  const std::size_t npoints = static_cast<std::size_t>(nx) *
                              static_cast<std::size_t>(ny) *
                              static_cast<std::size_t>(nz);
  std::vector<std::array<double, 9>> packed(npoints);
  std::size_t point = 0;
  for (int k = 0; k != nz; ++k) {
    for (int j = 0; j != ny; ++j) {
      for (int i = 0; i != nx; ++i, ++point) {
        std::array<double, 9> r{};
        for (std::size_t c = 0; c != 9; ++c) {
          r[c] = r9_fields[c].host(i, j, k);
        }
        validate_rotation_matrix(r, context);
        if (plane_strain) {
          check_plane_strain_rotation(r, context);
        }
        packed[point] = r;
      }
    }
  }
  return packed;
}

/**
 * \brief Rotate a symmetric 6-component tensor from global to material frame: `A_m = R * A_g * R^T`.
 * \param r   Row-major 3x3 rotation matrix.
 * \param g   Global true-shear 6-vector `(xx, yy, zz, xy, xz, yz)`.
 * \param out OUT: material true-shear 6-vector `(xx, yy, zz, xy, xz, yz)`.
 */
inline void rotate_sym_global_to_material(const std::array<double, 9>& r,
                                          const double g[6], double out[6]) {
  const double a[3][3] = {
      {g[0], g[3], g[4]},
      {g[3], g[1], g[5]},
      {g[4], g[5], g[2]},
  };
  double t[3][3] = {};
  for (int p = 0; p < 3; ++p) {
    for (int j = 0; j < 3; ++j) {
      t[p][j] = r[p * 3 + 0] * a[0][j] + r[p * 3 + 1] * a[1][j] +
                r[p * 3 + 2] * a[2][j];
    }
  }
  double m[3][3] = {};
  for (int p = 0; p < 3; ++p) {
    for (int q = 0; q < 3; ++q) {
      m[p][q] = t[p][0] * r[q * 3 + 0] + t[p][1] * r[q * 3 + 1] +
                t[p][2] * r[q * 3 + 2];
    }
  }
  out[0] = m[0][0];
  out[1] = m[1][1];
  out[2] = m[2][2];
  out[3] = m[0][1];
  out[4] = m[0][2];
  out[5] = m[1][2];
}

/**
 * \brief Rotate a symmetric 6-component tensor from material to global frame: `A_g = R^T * A_m * R`.
 * \param r   Row-major 3x3 rotation matrix.
 * \param m_v Material true-shear 6-vector `(xx, yy, zz, xy, xz, yz)`.
 * \param out OUT: global true-shear 6-vector `(xx, yy, zz, xy, xz, yz)`.
 */
inline void rotate_sym_material_to_global(const std::array<double, 9>& r,
                                          const double m_v[6], double out[6]) {
  const std::array<double, 9> rt = {r[0], r[3], r[6], r[1], r[4],
                                    r[7], r[2], r[5], r[8]};
  rotate_sym_global_to_material(rt, m_v, out);
}

/**
 * \brief Transform a 6x6 true-shear tangent from material frame to global frame.
 *
 * Let `Q_eps` map global true-shear strain to material true-shear strain
 * (`eps_m = Q_eps eps_g`), and `Q_sig = W^{-1} Q_eps^T W` map material
 * true-shear stress to global true-shear stress (`sig_g = Q_sig sig_m`),
 * where `W = diag(1, 1, 1, 2, 2, 2)`. Then `K_g = Q_sig * K_m * Q_eps`.
 *
 * \param r   Row-major 3x3 rotation matrix.
 * \param k_m Material-frame 6x6 tangent `K_m[a*6 + b]`.
 * \param k_g OUT: global-frame 6x6 tangent `K_g[a*6 + b]`.
 */
inline void rotate_sym_tangent_material_to_global(
    const std::array<double, 9>& r, const double k_m[36], double k_g[36]) {
  constexpr int p_idx[6] = {0, 1, 2, 0, 0, 1};
  constexpr int q_idx[6] = {0, 1, 2, 1, 2, 2};
  constexpr double w[6] = {1.0, 1.0, 1.0, 2.0, 2.0, 2.0};

  double q_eps[6][6] = {};
  for (int a = 0; a < 6; ++a) {
    const int pa = p_idx[a];
    const int qa = q_idx[a];
    for (int b = 0; b < 6; ++b) {
      const int rb = p_idx[b];
      const int sb = q_idx[b];
      if (b < 3) {
        q_eps[a][b] = r[pa * 3 + rb] * r[qa * 3 + rb];
      } else {
        q_eps[a][b] =
            r[pa * 3 + rb] * r[qa * 3 + sb] + r[pa * 3 + sb] * r[qa * 3 + rb];
      }
    }
  }
  double tmp[6][6] = {};
  for (int a = 0; a < 6; ++a) {
    for (int b = 0; b < 6; ++b) {
      double acc = 0.0;
      for (int c = 0; c < 6; ++c) {
        acc += k_m[a * 6 + c] * q_eps[c][b];
      }
      tmp[a][b] = acc;
    }
  }
  for (int a = 0; a < 6; ++a) {
    for (int b = 0; b < 6; ++b) {
      double acc = 0.0;
      for (int c = 0; c < 6; ++c) {
        const double q_sig_ac = (w[c] / w[a]) * q_eps[c][a];
        acc += q_sig_ac * tmp[c][b];
      }
      k_g[a * 6 + b] = acc;
    }
  }
}

/**
 * \brief Rotate a full 9-component TFEL tensor `(xx,yy,zz,xy,yx,xz,zx,yz,zy)` via `R * A * R^T`.
 * \param r   Row-major 3x3 rotation matrix.
 * \param g   Global 9-component tensor.
 * \param out OUT: material 9-component tensor.
 */
inline void rotate_tensor_global_to_material(const std::array<double, 9>& r,
                                             const double g[9], double out[9]) {
  const double a[3][3] = {
      {g[0], g[3], g[5]},
      {g[4], g[1], g[7]},
      {g[6], g[8], g[2]},
  };
  double t[3][3] = {};
  for (int p = 0; p < 3; ++p) {
    for (int j = 0; j < 3; ++j) {
      t[p][j] = r[p * 3 + 0] * a[0][j] + r[p * 3 + 1] * a[1][j] +
                r[p * 3 + 2] * a[2][j];
    }
  }
  double m[3][3] = {};
  for (int p = 0; p < 3; ++p) {
    for (int q = 0; q < 3; ++q) {
      m[p][q] = t[p][0] * r[q * 3 + 0] + t[p][1] * r[q * 3 + 1] +
                t[p][2] * r[q * 3 + 2];
    }
  }
  out[0] = m[0][0];
  out[1] = m[1][1];
  out[2] = m[2][2];
  out[3] = m[0][1];
  out[4] = m[1][0];
  out[5] = m[0][2];
  out[6] = m[2][0];
  out[7] = m[1][2];
  out[8] = m[2][1];
}

/**
 * \brief Rotate a full 9-component TFEL tensor from material to global frame: `R^T * A * R`.
 * \param r   Row-major 3x3 rotation matrix.
 * \param m_v Material 9-component tensor.
 * \param out OUT: global 9-component tensor.
 */
inline void rotate_tensor_material_to_global(const std::array<double, 9>& r,
                                             const double m_v[9],
                                             double out[9]) {
  const std::array<double, 9> rt = {r[0], r[3], r[6], r[1], r[4],
                                    r[7], r[2], r[5], r[8]};
  rotate_tensor_global_to_material(rt, m_v, out);
}

/**
 * \brief Rotate a 9x9 finite-strain tangent from material frame to global frame: `K_g = Q_F^T * K_m * Q_F`.
 * \param r   Row-major 3x3 rotation matrix.
 * \param k_m Material-frame 9x9 tangent `K_m[a*9 + b]`.
 * \param k_g OUT: global-frame 9x9 tangent `K_g[a*9 + b]`.
 */
inline void rotate_tensor_tangent_material_to_global(
    const std::array<double, 9>& r, const double k_m[81], double k_g[81]) {
  constexpr int p_idx[9] = {0, 1, 2, 0, 1, 0, 2, 1, 2};
  constexpr int q_idx[9] = {0, 1, 2, 1, 0, 2, 0, 2, 1};
  double q[9][9] = {};
  for (int a = 0; a < 9; ++a) {
    for (int b = 0; b < 9; ++b) {
      q[a][b] = r[p_idx[a] * 3 + p_idx[b]] * r[q_idx[a] * 3 + q_idx[b]];
    }
  }
  double tmp[9][9] = {};
  for (int a = 0; a < 9; ++a) {
    for (int b = 0; b < 9; ++b) {
      double acc = 0.0;
      for (int c = 0; c < 9; ++c) {
        acc += k_m[a * 9 + c] * q[c][b];
      }
      tmp[a][b] = acc;
    }
  }
  for (int a = 0; a < 9; ++a) {
    for (int b = 0; b < 9; ++b) {
      double acc = 0.0;
      for (int c = 0; c < 9; ++c) {
        acc += q[c][a] * tmp[c][b];
      }
      k_g[a * 9 + b] = acc;
    }
  }
}

/**
 * \brief Validate that an external state variable exists and is scalar.
 * \param behaviour Behaviour metadata.
 * \param name      External state variable name.
 * \param context   Calling prefix.
 * \throws std::runtime_error If `name` is not declared in `behaviour.esvs`.
 * \throws std::invalid_argument If the ESV is not scalar.
 */
inline void validate_scalar_esv(const mgis::behaviour::Behaviour& behaviour,
                                const std::string& name, const char* context) {
  if (!mgis::behaviour::contains(behaviour.esvs, name)) {
    throw std::runtime_error(
        std::string(context) + ": behaviour '" + behaviour.behaviour +
        "' declares no '" + name + "' external state variable; declared: " +
        declared_names(behaviour.esvs));
  }
  if (mgis::behaviour::getVariable(behaviour.esvs, name).type !=
      mgis::behaviour::Variable::SCALAR) {
    throw std::invalid_argument(std::string(context) +
                                ": external state variable '" + name +
                                "' is not scalar");
  }
}

/**
 * \brief Resolve an ISV's offset and component count under the active hypothesis.
 * \param behaviour Behaviour metadata.
 * \param hyp       MGIS hypothesis.
 * \param name      Internal state variable name.
 * \param component Component index (`-1` to skip component bounds check).
 * \param context   Calling prefix.
 * \return Pair `(offset, n_components)`.
 * \throws std::invalid_argument If `name` is not declared in `behaviour.isvs`.
 * \throws std::out_of_range If `component >= 0` and out of `[0, n_components)`.
 */
inline std::pair<std::size_t, int> resolve_isv(
    const mgis::behaviour::Behaviour& behaviour,
    mgis::behaviour::Hypothesis hyp, const std::string& name, int component,
    const char* context) {
  if (!mgis::behaviour::contains(behaviour.isvs, name)) {
    throw std::invalid_argument(
        std::string(context) + ": behaviour '" + behaviour.behaviour +
        "' declares no internal state variable '" + name + "'; declared: " +
        declared_names(behaviour.isvs));
  }
  const auto& var = mgis::behaviour::getVariable(behaviour.isvs, name);
  const int ncomp = static_cast<int>(mgis::behaviour::getVariableSize(var, hyp));
  if (component >= 0 && (component < 0 || component >= ncomp)) {
    throw std::out_of_range(
        std::string(context) + ": component " + std::to_string(component) +
        " out of range [0, " + std::to_string(ncomp) + ") for ISV '" + name +
        "'");
  }
  const std::size_t offset = static_cast<std::size_t>(
      mgis::behaviour::getVariableOffset(behaviour.isvs, name, hyp));
  return {offset, ncomp};
}

/**
 * \brief Integrate `manager` from `s0` and refuse any exit status other than 1.
 * \param manager   MGIS MaterialDataManager whose s1 gradients are populated.
 * \param behaviour Behaviour metadata for diagnostics.
 * \param type      Integration type (no tangent vs consistent tangent).
 * \param dt        Pseudo-time step.
 * \param where     Calling method name.
 * \throws std::runtime_error If MGIS returns an exit status != 1.
 */
inline void integrate_from_s0(mgis::behaviour::MaterialDataManager& manager,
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
  std::string message = std::string(where) + ": integration of behaviour '" +
                        behaviour.behaviour + "' returned exit status " +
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

/**
 * \brief Write material properties from local-slab Fields into a compact or 1:1 MaterialStateManager.
 * \param state       Destination `MaterialStateManager` (typically `s1`).
 * \param behaviour   Behaviour metadata.
 * \param nx          Slab extent along x.
 * \param ny          Slab extent along y.
 * \param nz          Slab extent along z.
 * \param properties  Map of property name to Host-resident local-slab Field.
 * \param voxel_indices Optional compact index list (`point = i + nx*(j + ny*k)`); empty means full slab 1:1.
 * \param context     Calling prefix.
 * \throws std::runtime_error On unknown property name.
 * \throws std::invalid_argument On missing required property, shape mismatch, non-scalar property, or non-finite values.
 */
inline void write_material_properties(
    mgis::behaviour::MaterialStateManager& state,
    const mgis::behaviour::Behaviour& behaviour, int nx, int ny, int nz,
    const std::map<std::string, Field<double>>& properties,
    const std::vector<std::size_t>* voxel_indices, const char* context) {
  for (const auto& entry : properties) {
    const std::string& name = entry.first;
    const Field<double>& field = entry.second;
    require_host_slab_shape(field, nx, ny, nz,
                            "material property '" + name + "'", context);
    if (!mgis::behaviour::contains(behaviour.mps, name)) {
      throw std::runtime_error(
          std::string(context) + ": behaviour '" + behaviour.behaviour +
          "' declares no material property '" + name + "'; declared: " +
          declared_names(behaviour.mps));
    }
    if (mgis::behaviour::getVariable(behaviour.mps, name).type !=
        mgis::behaviour::Variable::SCALAR) {
      throw std::invalid_argument(
          std::string(context) + ": material property '" + name +
          "' of behaviour '" + behaviour.behaviour +
          "' is not scalar; a Field can only carry a scalar property (v1)");
    }
    const std::size_t full_size = field.size();
    const double* const raw = field.host_data();
    std::vector<mgis::real> values;
    if (voxel_indices != nullptr) {
      values.resize(voxel_indices->size());
      for (std::size_t p = 0; p != voxel_indices->size(); ++p) {
        const std::size_t idx = (*voxel_indices)[p];
        const double value = raw[idx];
        if (!std::isfinite(value)) {
          throw std::invalid_argument(
              std::string(context) + ": non-finite material property '" + name +
              "' at linear voxel index " + std::to_string(idx) + ": value " +
              std::to_string(value));
        }
        values[p] = static_cast<mgis::real>(value);
      }
    } else {
      values.resize(full_size);
      std::size_t point = 0;
      for (int k = 0; k != nz; ++k) {
        for (int j = 0; j != ny; ++j) {
          for (int i = 0; i != nx; ++i, ++point) {
            const double value = field.host(i, j, k);
            if (!std::isfinite(value)) {
              throw std::invalid_argument(
                  std::string(context) + ": non-finite material property '" +
                  name + "' at voxel (i=" + std::to_string(i) +
                  ", j=" + std::to_string(j) + ", k=" + std::to_string(k) +
                  "): value " + std::to_string(value));
            }
            values[point] = static_cast<mgis::real>(value);
          }
        }
      }
    }
    if (!values.empty()) {
      mgis::behaviour::setMaterialProperty(
          state, name, std::span<mgis::real>(values),
          mgis::behaviour::MaterialStateManager::LOCAL_STORAGE,
          mgis::behaviour::MaterialStateManager::UPDATE);
    }
  }
  for (const auto& mp : behaviour.mps) {
    if (properties.find(mp.name) == properties.end()) {
      throw std::invalid_argument(
          std::string(context) + ": missing required material property '" +
          mp.name + "' for behaviour '" + behaviour.behaviour +
          "'; declared: " + declared_names(behaviour.mps));
    }
  }
}

}  // namespace detail
}  // namespace materials
}  // namespace alouette
