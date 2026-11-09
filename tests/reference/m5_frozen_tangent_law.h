// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file m5_frozen_tangent_law.h
 * \brief The A01/A02 fixture law: a heterogeneous laminate stress with a
 *        CONSTANT tangent, so the v1 homogeneous-scope Newton driver can be
 *        exercised on a heterogeneous material field.
 * \author Tommaso Barani
 *
 * The v1 Newton driver refuses a spatially varying tangent (note D13, the
 * homogeneous scope), so `IsotropicLaw` cannot stand behind it on a laminate.
 * This law returns the SAME pointwise isotropic stress from per-voxel
 * `(lambda, mu)` and the CONSTANT reference stiffness `C0` as the tangent.
 * With `K == C0` the Newton system is `J = I - symbol(K - C0) = I`, so the
 * update is exactly the plain Lippmann-Schwinger fixed point with reference
 * `C0`: the driver's own code path with a well-defined answer (the including
 * tests pin the two-layer laminate's closed form, `sigma_xx = 24/5` under a
 * unit load). It is deliberately NOT a physical Newton linearisation; it is
 * a fixture for the convergence guard and the reported-mean consistency, not
 * for quadratic convergence (`m5.newton_quadratic` owns that).
 */
#pragma once

#include "alouette/core/Field.h"
#include "alouette/homogenization/mechanics/LocalLaw.h"

#include <cstddef>
#include <string>
#include <vector>

namespace m5ref {

/**
 * \brief Pointwise isotropic stress with a constant tangent `C0`.
 */
class FrozenTangentLaw final
    : public alouette::homogenization::mechanics::LocalLaw {
 public:
  /**
   * \brief Construct the law from the laminate's voxel fields.
   *
   * \param lambda  The first Lame coefficient per voxel (copied).
   * \param mu      The shear modulus per voxel (copied).
   * \param lambda0 The constant tangent's first Lame coefficient.
   * \param mu0     The constant tangent's shear modulus.
   */
  FrozenTangentLaw(const alouette::Field<double>& lambda,
                   const alouette::Field<double>& mu, double lambda0,
                   double mu0)
      : lambda_(lambda), mu_(mu), lambda0_(lambda0), mu0_(mu0) {}

  /**
   * \brief Pointwise `sigma = lambda tr(eps) I + 2 mu eps` (true shears).
   *
   * \param strain The six per-voxel strain components (read-only).
   * \param sigma  OUT: the six per-voxel stress components (overwritten).
   */
  void stress(
      const std::vector<alouette::Field<double>>& strain,
      std::vector<alouette::Field<double>>& sigma) override {
    const int nx = lambda_.extent(0);
    const int ny = lambda_.extent(1);
    const int nz = lambda_.extent(2);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double tr = strain[0].host(i, j, k) +
                            strain[1].host(i, j, k) +
                            strain[2].host(i, j, k);
          const double lam = lambda_.host(i, j, k);
          const double mu = mu_.host(i, j, k);
          for (int a = 0; a < 3; ++a) {
            sigma[static_cast<std::size_t>(a)].host(i, j, k) =
                lam * tr +
                2.0 * mu * strain[static_cast<std::size_t>(a)].host(i, j, k);
          }
          for (int a = 3;
               a < alouette::homogenization::mechanics::kStrainComponents;
               ++a) {
            sigma[static_cast<std::size_t>(a)].host(i, j, k) =
                2.0 * mu *
                strain[static_cast<std::size_t>(a)].host(i, j, k);
          }
        }
      }
    }
  }

  /// The law carries a tangent (the constant `C0`).
  /// \return Always true.
  bool supports_tangent() const override { return true; }

  /**
   * \brief The stress plus the CONSTANT tangent `C0` (36 row-major fields).
   *
   * \param strain  The six per-voxel strain components (read-only).
   * \param sigma   OUT: the six per-voxel stress components (overwritten).
   * \param tangent OUT: the 36 per-voxel tangent fields, `K[a*6+b]`.
   */
  void stress_and_tangent(
      const std::vector<alouette::Field<double>>& strain,
      std::vector<alouette::Field<double>>& sigma,
      std::vector<alouette::Field<double>>& tangent) override {
    stress(strain, sigma);
    constexpr int kTangentEntries =
        alouette::homogenization::mechanics::kStrainComponents *
        alouette::homogenization::mechanics::kStrainComponents;
    if (tangent.size() != static_cast<std::size_t>(kTangentEntries)) {
      tangent.clear();
      tangent.reserve(static_cast<std::size_t>(kTangentEntries));
      for (int c = 0; c < kTangentEntries; ++c) {
        tangent.emplace_back("K_" + std::to_string(c), lambda_.extent(0),
                             lambda_.extent(1), lambda_.extent(2));
      }
    }
    constexpr int kN = alouette::homogenization::mechanics::kStrainComponents;
    for (int a = 0; a < kN; ++a) {
      for (int b = 0; b < kN; ++b) {
        double value = 0.0;
        if (a < 3 && b < 3) {
          value = (a == b) ? lambda0_ + 2.0 * mu0_ : lambda0_;
        } else if (a >= 3 && a == b) {
          value = 2.0 * mu0_;
        }
        alouette::Field<double>& t =
            tangent[static_cast<std::size_t>(a * kN + b)];
        for (int k = 0; k < t.extent(2); ++k) {
          for (int j = 0; j < t.extent(1); ++j) {
            for (int i = 0; i < t.extent(0); ++i) {
              t.host(i, j, k) = value;
            }
          }
        }
      }
    }
  }

 private:
  alouette::Field<double> lambda_;  ///< The first Lame coefficient per voxel.
  alouette::Field<double> mu_;      ///< The shear modulus per voxel.
  double lambda0_{0.0};  ///< The constant tangent's first Lame coefficient.
  double mu0_{0.0};      ///< The constant tangent's shear modulus.
};

}  // namespace m5ref
