// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file MgisLawPacking.cxx
 * \brief Small-strain and finite-strain gradient/force/tangent pack and unpack routines for MgisLaw.
 * \author Tommaso Barani
 */
#include "alouette/materials/MgisLaw.h"

#include "materials/MgisHelpers.h"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "MGIS/Behaviour/Hypothesis.hxx"

namespace alouette {
namespace materials {

void MgisLaw::packGradients(const std::vector<Field<double>>& strain) const {
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  if (plane_strain) {
    for (int k = 0; k != nz_; ++k) {
      for (int j = 0; j != ny_; ++j) {
        for (int i = 0; i != nx_; ++i) {
          const double xz = strain[detail::kAntiPlaneComponentXz].host(i, j, k);
          const double yz = strain[detail::kAntiPlaneComponentYz].host(i, j, k);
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
      static_cast<std::size_t>(manager_->s1.gradients_stride);
  mgis::real* const gradients = manager_->s1.gradients.data();
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * stride;
        if (!has_rotation_) {
          for (int c = 0; c != ng_; ++c) {
            gradients[base + static_cast<std::size_t>(c)] =
                static_cast<mgis::real>(
                    strain[static_cast<std::size_t>(c)].host(i, j, k));
          }
        } else {
          double eps_g[6] = {};
          for (int c = 0; c < detail::kStrainComponentCount; ++c) {
            eps_g[c] = strain[static_cast<std::size_t>(c)].host(i, j, k);
          }
          const auto& r =
              rotation_is_field_ ? field_rotations_[point] : uniform_rotation_;
          double eps_m[6] = {};
          detail::rotateSymGlobalToMaterial(r, eps_g, eps_m);
          for (int c = 0; c != ng_; ++c) {
            gradients[base + static_cast<std::size_t>(c)] =
                static_cast<mgis::real>(eps_m[c]);
          }
        }
      }
    }
  }
}

void MgisLaw::unpackForces(std::vector<Field<double>>& sigma) const {
  const auto stride =
      static_cast<std::size_t>(manager_->s1.thermodynamic_forces_stride);
  const mgis::real* const forces =
      manager_->s1.thermodynamic_forces.data();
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
        if (!has_rotation_) {
          for (int c = 0; c != ng_; ++c) {
            sigma[static_cast<std::size_t>(c)].host(i, j, k) =
                static_cast<double>(forces[base + static_cast<std::size_t>(c)]);
          }
          if (plane_strain) {
            sigma[detail::kAntiPlaneComponentXz].host(i, j, k) = 0.0;
            sigma[detail::kAntiPlaneComponentYz].host(i, j, k) = 0.0;
          }
        } else {
          double sig_m[6] = {};
          for (int c = 0; c != ng_; ++c) {
            sig_m[c] =
                static_cast<double>(forces[base + static_cast<std::size_t>(c)]);
          }
          const auto& r =
              rotation_is_field_ ? field_rotations_[point] : uniform_rotation_;
          double sig_g[6] = {};
          detail::rotateSymMaterialToGlobal(r, sig_m, sig_g);
          for (int c = 0; c < detail::kStrainComponentCount; ++c) {
            sigma[static_cast<std::size_t>(c)].host(i, j, k) = sig_g[c];
          }
          if (plane_strain) {
            sigma[detail::kAntiPlaneComponentXz].host(i, j, k) = 0.0;
            sigma[detail::kAntiPlaneComponentYz].host(i, j, k) = 0.0;
          }
        }
      }
    }
  }
}

void MgisLaw::unpackForcesAndTangent(
    std::vector<Field<double>>& sigma,
    std::vector<Field<double>>& tangent) const {
  unpackForces(sigma);
  const auto kstride = static_cast<std::size_t>(manager_->K_stride);
  const mgis::real* const K = manager_->K.data();
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * kstride;
        for (int a = 0; a != detail::kStrainComponentCount; ++a) {
          for (int b = 0; b != detail::kStrainComponentCount; ++b) {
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
  if (tangent.size() != static_cast<std::size_t>(detail::kTangentComponentCount)) {
    tangent.clear();
    tangent.reserve(detail::kTangentComponentCount);
    for (int a = 0; a != detail::kTangentComponentCount; ++a) {
      tangent.emplace_back("K" + std::to_string(a), nx_, ny_, nz_);
    }
  } else {
    for (std::size_t a = 0; a != tangent.size(); ++a) {
      detail::requireHostSlabShape(
          tangent[a], nx_, ny_, nz_,
          "tangent component " + std::to_string(a),
          "MgisLaw::stressAndTangent");
    }
  }
  point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * kstride;
        double k_m[36] = {};
        for (int a = 0; a != detail::kStrainComponentCount; ++a) {
          for (int b = 0; b != detail::kStrainComponentCount; ++b) {
            if (!plane_strain || (a < ng_ && b < ng_)) {
              k_m[a * 6 + b] = static_cast<double>(
                  K[base + static_cast<std::size_t>(a * ng_ + b)]);
            }
          }
        }
        if (!has_rotation_) {
          for (int c = 0; c != detail::kTangentComponentCount; ++c) {
            tangent[static_cast<std::size_t>(c)].host(i, j, k) = k_m[c];
          }
        } else {
          const auto& r =
              rotation_is_field_ ? field_rotations_[point] : uniform_rotation_;
          double k_g[36] = {};
          detail::rotateSymTangentMaterialToGlobal(r, k_m, k_g);
          for (int c = 0; c != detail::kTangentComponentCount; ++c) {
            tangent[static_cast<std::size_t>(c)].host(i, j, k) = k_g[c];
          }
        }
      }
    }
  }
}

void MgisLaw::packFiniteGradients(const std::vector<Field<double>>& F9) const {
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  const int nf = detail::mgisFiniteTensorCount(hypothesis_);
  if (plane_strain) {
    for (int k = 0; k != nz_; ++k) {
      for (int j = 0; j != ny_; ++j) {
        for (int i = 0; i != nx_; ++i) {
          for (int c = 5; c < detail::kTensorComponentCount; ++c) {
            const double v = F9[static_cast<std::size_t>(c)].host(i, j, k);
            if (v != 0.0) {
              throw std::runtime_error(
                  "MgisLaw: non-zero out-of-plane deformation gradient "
                  "component " +
                  std::to_string(c) + " under PlaneStrain at voxel (i=" +
                  std::to_string(i) + ", j=" + std::to_string(j) + ", k=" +
                  std::to_string(k) + ")");
            }
          }
        }
      }
    }
  }
  const auto stride =
      static_cast<std::size_t>(manager_->s1.gradients_stride);
  mgis::real* const gradients = manager_->s1.gradients.data();
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * stride;
        if (!has_rotation_) {
          for (int c = 0; c < nf; ++c) {
            gradients[base + static_cast<std::size_t>(c)] =
                static_cast<mgis::real>(
                    F9[static_cast<std::size_t>(c)].host(i, j, k));
          }
        } else {
          double f_g[9] = {};
          for (int c = 0; c < 9; ++c) {
            f_g[c] = F9[static_cast<std::size_t>(c)].host(i, j, k);
          }
          const auto& r =
              rotation_is_field_ ? field_rotations_[point] : uniform_rotation_;
          double f_m[9] = {};
          detail::rotateTensorGlobalToMaterial(r, f_g, f_m);
          for (int c = 0; c < nf; ++c) {
            gradients[base + static_cast<std::size_t>(c)] =
                static_cast<mgis::real>(f_m[c]);
          }
        }
      }
    }
  }
}

void MgisLaw::unpackFiniteForces(std::vector<Field<double>>& stress9) const {
  const auto stride =
      static_cast<std::size_t>(manager_->s1.thermodynamic_forces_stride);
  const mgis::real* const forces = manager_->s1.thermodynamic_forces.data();
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  const int n_out = static_cast<int>(stride);
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * stride;
        for (int c = 0; c < n_out; ++c) {
          const double v =
              static_cast<double>(forces[base + static_cast<std::size_t>(c)]);
          if (!std::isfinite(v)) {
            throw std::runtime_error(
                "MgisLaw: non-finite finite-strain stress component " +
                std::to_string(c) + " at voxel (i=" + std::to_string(i) +
                ", j=" + std::to_string(j) + ", k=" + std::to_string(k) + ")");
          }
        }
        double s_m[9] = {};
        if (finite_strain_stress_ == MgisFiniteStrainStress::PK1) {
          for (int c = 0; c < n_out; ++c) {
            s_m[c] =
                static_cast<double>(forces[base + static_cast<std::size_t>(c)]);
          }
        } else {
          // Symmetric StressStensor (Cauchy or PK2): MGIS stores [xx,yy,zz,sqrt2*xy,...].
          s_m[0] = static_cast<double>(forces[base + 0]);
          s_m[1] = static_cast<double>(forces[base + 1]);
          s_m[2] = static_cast<double>(forces[base + 2]);
          const double sxy =
              static_cast<double>(forces[base + 3]) * detail::kInvSqrt2;
          s_m[3] = sxy;
          s_m[4] = sxy;
          if (!plane_strain) {
            const double sxz =
                static_cast<double>(forces[base + 4]) * detail::kInvSqrt2;
            const double syz =
                static_cast<double>(forces[base + 5]) * detail::kInvSqrt2;
            s_m[5] = sxz;
            s_m[6] = sxz;
            s_m[7] = syz;
            s_m[8] = syz;
          }
        }
        if (!has_rotation_) {
          for (int c = 0; c < 9; ++c) {
            stress9[static_cast<std::size_t>(c)].host(i, j, k) = s_m[c];
          }
        } else {
          const auto& r =
              rotation_is_field_ ? field_rotations_[point] : uniform_rotation_;
          double s_g[9] = {};
          detail::rotateTensorMaterialToGlobal(r, s_m, s_g);
          for (int c = 0; c < 9; ++c) {
            stress9[static_cast<std::size_t>(c)].host(i, j, k) = s_g[c];
          }
        }
      }
    }
  }
}

void MgisLaw::unpackFiniteForcesAndTangent(
    const std::vector<Field<double>>& F9, std::vector<Field<double>>& stress9,
    std::vector<Field<double>>& tangent81) const {
  unpackFiniteForces(stress9);
  const auto kstride = static_cast<std::size_t>(manager_->K_stride);
  const mgis::real* const K = manager_->K.data();
  const auto gstride = static_cast<std::size_t>(manager_->s1.gradients_stride);
  const mgis::real* const F_m_buf = manager_->s1.gradients.data();
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  const int nf = detail::mgisFiniteTensorCount(hypothesis_);
  const int ns = static_cast<int>(manager_->s1.thermodynamic_forces_stride);
  (void)F9;

  if (tangent81.size() !=
      static_cast<std::size_t>(detail::kFiniteTangentComponentCount)) {
    tangent81.clear();
    tangent81.reserve(detail::kFiniteTangentComponentCount);
    for (int a = 0; a != detail::kFiniteTangentComponentCount; ++a) {
      tangent81.emplace_back("K" + std::to_string(a), nx_, ny_, nz_);
    }
  } else {
    for (std::size_t a = 0; a != tangent81.size(); ++a) {
      detail::requireHostSlabShape(
          tangent81[a], nx_, ny_, nz_,
          "tangent81 component " + std::to_string(a),
          "MgisLaw::stressAndTangentFiniteStrain");
    }
  }

  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * kstride;
        for (std::size_t idx = 0; idx < kstride; ++idx) {
          if (!std::isfinite(static_cast<double>(K[base + idx]))) {
            throw std::runtime_error(
                "MgisLaw: non-finite finite-strain tangent at voxel (i=" +
                std::to_string(i) + ", j=" + std::to_string(j) + ", k=" +
                std::to_string(k) + ")");
          }
        }
        double k_m[81] = {};
        if (finite_strain_stress_ == MgisFiniteStrainStress::PK1) {
          for (int a = 0; a < nf; ++a) {
            for (int b = 0; b < nf; ++b) {
              k_m[a * 9 + b] = static_cast<double>(
                  K[base + static_cast<std::size_t>(a * nf + b)]);
            }
          }
        } else if (finite_strain_stress_ == MgisFiniteStrainStress::Cauchy) {
          // Map symmetric Cauchy rows [0,1,2,3,4,5] -> 9-tensor rows [0,1,2,3,3,4,4,5,5]
          // dividing TFEL Stensor shear rows (3..5) by sqrt(2).
          constexpr int row_to_sym[9] = {0, 1, 2, 3, 3, 4, 4, 5, 5};
          for (int r9 = 0; r9 < 9; ++r9) {
            const int sr = row_to_sym[r9];
            if (plane_strain && sr >= ns) {
              continue;
            }
            const double scale = (sr >= 3) ? detail::kInvSqrt2 : 1.0;
            for (int b = 0; b < nf; ++b) {
              k_m[r9 * 9 + b] =
                  scale * static_cast<double>(
                              K[base + static_cast<std::size_t>(sr * nf + b)]);
            }
          }
        } else {
          // PK2: MGIS K is DS_DEGL (ns x ns in TFEL Stensor storage).
          // Convert dS_hat / dE_hat = S^{-1} K_mgis S, then multiply by dE_hat / dF.
          const auto gbase = point * gstride;
          double fm[3][3] = {};
          fm[0][0] = static_cast<double>(F_m_buf[gbase + 0]);
          fm[1][1] = static_cast<double>(F_m_buf[gbase + 1]);
          fm[2][2] = static_cast<double>(F_m_buf[gbase + 2]);
          fm[0][1] = static_cast<double>(F_m_buf[gbase + 3]);
          fm[1][0] = static_cast<double>(F_m_buf[gbase + 4]);
          if (!plane_strain) {
            fm[0][2] = static_cast<double>(F_m_buf[gbase + 5]);
            fm[2][0] = static_cast<double>(F_m_buf[gbase + 6]);
            fm[1][2] = static_cast<double>(F_m_buf[gbase + 7]);
            fm[2][1] = static_cast<double>(F_m_buf[gbase + 8]);
          }
          // dE_hat[c] / dF[b] for c in 0..5, b in 0..8
          constexpr int k_col[9] = {0, 1, 2, 0, 1, 0, 2, 1, 2};
          constexpr int l_col[9] = {0, 1, 2, 1, 0, 2, 0, 2, 1};
          constexpr int sym_k[6] = {0, 1, 2, 0, 0, 1};
          constexpr int sym_l[6] = {0, 1, 2, 1, 2, 2};
          double dEdF[6][9] = {};
          for (int c = 0; c < 6; ++c) {
            const int Kc = sym_k[c];
            const int Lc = sym_l[c];
            for (int b = 0; b < nf; ++b) {
              const int pb = k_col[b];
              const int Qb = l_col[b];
              double val = 0.0;
              if (Kc == Qb) val += 0.5 * fm[pb][Lc];
              if (Lc == Qb) val += 0.5 * fm[pb][Kc];
              dEdF[c][b] = val;
            }
          }
          double dSdF_sym[6][9] = {};
          for (int a = 0; a < ns; ++a) {
            const double inv_sa = (a >= 3) ? detail::kInvSqrt2 : 1.0;
            for (int b = 0; b < nf; ++b) {
              double acc = 0.0;
              for (int c = 0; c < ns; ++c) {
                const double sc = (c >= 3) ? detail::kSqrt2 : 1.0;
                const double kab = static_cast<double>(
                    K[base + static_cast<std::size_t>(a * ns + c)]);
                acc += (inv_sa * kab * sc) * dEdF[c][b];
              }
              dSdF_sym[a][b] = acc;
            }
          }
          constexpr int row_to_sym[9] = {0, 1, 2, 3, 3, 4, 4, 5, 5};
          for (int r9 = 0; r9 < 9; ++r9) {
            const int sr = row_to_sym[r9];
            if (plane_strain && sr >= ns) {
              continue;
            }
            for (int b = 0; b < nf; ++b) {
              k_m[r9 * 9 + b] = dSdF_sym[sr][b];
            }
          }
        }

        if (!has_rotation_) {
          for (int c = 0; c < detail::kFiniteTangentComponentCount; ++c) {
            tangent81[static_cast<std::size_t>(c)].host(i, j, k) = k_m[c];
          }
        } else {
          const auto& r =
              rotation_is_field_ ? field_rotations_[point] : uniform_rotation_;
          double k_g[81] = {};
          detail::rotateTensorTangentMaterialToGlobal(r, k_m, k_g);
          for (int c = 0; c < detail::kFiniteTangentComponentCount; ++c) {
            tangent81[static_cast<std::size_t>(c)].host(i, j, k) = k_g[c];
          }
        }
      }
    }
  }
}

void MgisLaw::packSymAsFiniteGradients(
    const std::vector<Field<double>>& strain) const {
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  const int nf = detail::mgisFiniteTensorCount(hypothesis_);
  if (plane_strain) {
    for (int k = 0; k != nz_; ++k) {
      for (int j = 0; j != ny_; ++j) {
        for (int i = 0; i != nx_; ++i) {
          const double xz = strain[detail::kAntiPlaneComponentXz].host(i, j, k);
          const double yz = strain[detail::kAntiPlaneComponentYz].host(i, j, k);
          if (xz != 0.0 || yz != 0.0) {
            throw std::runtime_error(
                "MgisLaw: non-zero anti-plane strain under PlaneStrain");
          }
        }
      }
    }
  }
  const auto stride = static_cast<std::size_t>(manager_->s1.gradients_stride);
  mgis::real* const gradients = manager_->s1.gradients.data();
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        double eps_v[6] = {};
        for (int c = 0; c < detail::kStrainComponentCount; ++c) {
          eps_v[c] = strain[static_cast<std::size_t>(c)].host(i, j, k);
        }
        if (has_rotation_) {
          const auto& r =
              rotation_is_field_ ? field_rotations_[point] : uniform_rotation_;
          double eps_m[6] = {};
          detail::rotateSymGlobalToMaterial(r, eps_v, eps_m);
          std::copy_n(eps_m, 6, eps_v);
        }
        const double f_m[9] = {1.0 + eps_v[0], 1.0 + eps_v[1], 1.0 + eps_v[2],
                               eps_v[3],       eps_v[3],       eps_v[4],
                               eps_v[4],       eps_v[5],       eps_v[5]};
        const auto base = point * stride;
        for (int c = 0; c < nf; ++c) {
          gradients[base + static_cast<std::size_t>(c)] =
              static_cast<mgis::real>(f_m[c]);
        }
      }
    }
  }
}

void MgisLaw::unpackFiniteCauchyAsSym(
    std::vector<Field<double>>& sigma) const {
  const auto stride =
      static_cast<std::size_t>(manager_->s1.thermodynamic_forces_stride);
  const mgis::real* const forces = manager_->s1.thermodynamic_forces.data();
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * stride;
        double sig_m[6] = {};
        for (int c = 0; c < ng_; ++c) {
          const double raw =
              static_cast<double>(forces[base + static_cast<std::size_t>(c)]);
          if (!std::isfinite(raw)) {
            throw std::runtime_error(
                "MgisLaw: non-finite Cauchy stress at voxel (i=" +
                std::to_string(i) + ", j=" + std::to_string(j) + ", k=" +
                std::to_string(k) + ")");
          }
          sig_m[c] = (c >= 3) ? raw * detail::kInvSqrt2 : raw;
        }
        if (has_rotation_) {
          const auto& r =
              rotation_is_field_ ? field_rotations_[point] : uniform_rotation_;
          double sig_g[6] = {};
          detail::rotateSymMaterialToGlobal(r, sig_m, sig_g);
          std::copy_n(sig_g, 6, sig_m);
        }
        for (int c = 0; c < detail::kStrainComponentCount; ++c) {
          sigma[static_cast<std::size_t>(c)].host(i, j, k) = sig_m[c];
        }
        if (plane_strain) {
          sigma[detail::kAntiPlaneComponentXz].host(i, j, k) = 0.0;
          sigma[detail::kAntiPlaneComponentYz].host(i, j, k) = 0.0;
        }
      }
    }
  }
}

void MgisLaw::unpackFiniteCauchyTangentAsSym(
    std::vector<Field<double>>& sigma,
    std::vector<Field<double>>& tangent) const {
  unpackFiniteCauchyAsSym(sigma);
  const auto kstride = static_cast<std::size_t>(manager_->K_stride);
  const mgis::real* const K = manager_->K.data();
  const bool plane_strain =
      hypothesis_ == mgis::behaviour::Hypothesis::PLANESTRAIN;
  const int nf = detail::mgisFiniteTensorCount(hypothesis_);

  if (tangent.size() !=
      static_cast<std::size_t>(detail::kTangentComponentCount)) {
    tangent.clear();
    tangent.reserve(detail::kTangentComponentCount);
    for (int a = 0; a != detail::kTangentComponentCount; ++a) {
      tangent.emplace_back("K" + std::to_string(a), nx_, ny_, nz_);
    }
  } else {
    for (std::size_t a = 0; a != tangent.size(); ++a) {
      detail::requireHostSlabShape(
          tangent[a], nx_, ny_, nz_,
          "tangent component " + std::to_string(a),
          "MgisLaw::stressAndTangent");
    }
  }

  std::size_t point = 0;
  for (int k = 0; k != nz_; ++k) {
    for (int j = 0; j != ny_; ++j) {
      for (int i = 0; i != nx_; ++i, ++point) {
        const auto base = point * kstride;
        for (std::size_t idx = 0; idx < kstride; ++idx) {
          if (!std::isfinite(static_cast<double>(K[base + idx]))) {
            throw std::runtime_error(
                "MgisLaw: non-finite finite-strain tangent at voxel (i=" +
                std::to_string(i) + ", j=" + std::to_string(j) + ", k=" +
                std::to_string(k) + ")");
          }
        }
        double k_m[36] = {};
        for (int a = 0; a < ng_; ++a) {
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
        if (has_rotation_) {
          const auto& r =
              rotation_is_field_ ? field_rotations_[point] : uniform_rotation_;
          double k_g[36] = {};
          detail::rotateSymTangentMaterialToGlobal(r, k_m, k_g);
          for (int c = 0; c < detail::kTangentComponentCount; ++c) {
            tangent[static_cast<std::size_t>(c)].host(i, j, k) = k_g[c];
          }
        } else {
          for (int c = 0; c < detail::kTangentComponentCount; ++c) {
            tangent[static_cast<std::size_t>(c)].host(i, j, k) = k_m[c];
          }
        }
      }
    }
  }
}


}  // namespace materials
}  // namespace alouette
