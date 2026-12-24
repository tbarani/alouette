// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_cell_coupling_api.cxx
 * \brief Unit tests for the full-field coupling APIs of MechanicsCell and ThermalCell.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/mechanics/LocalLaw.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <mpi.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

using alouette::Field;
using alouette::SpectralGrid;
using alouette::homogenization::mechanics::GreenOperatorKind;
using alouette::homogenization::mechanics::kStrainComponents;
using alouette::homogenization::mechanics::LocalLaw;
using alouette::homogenization::mechanics::MechanicsCell;
using alouette::homogenization::thermal::FaceRule;
using alouette::homogenization::thermal::ThermalCell;

/**
 * \brief Isotropic elastic law with an additive hydrostatic pore pressure
 *        `-p(x) I` for testing zero-macro-strain coupling solves.
 */
class IsotropicPoreLaw final : public LocalLaw {
 public:
  /**
   * \brief Construct the law from per-voxel Lamé moduli and pore pressure.
   * \param lambda   First Lamé modulus field (local slab).
   * \param mu       Shear modulus field (local slab).
   * \param pressure Hydrostatic pore pressure field (local slab).
   */
  IsotropicPoreLaw(const Field<double>& lambda, const Field<double>& mu,
                   const Field<double>& pressure)
      : lambda_(lambda), mu_(mu), pressure_(pressure) {}

  /**
   * \brief Evaluate `sigma = lambda tr(eps) I + 2 mu eps - p I` on the slab.
   * \param strain Symmetric strain components (TFEL order, true shear).
   * \param sigma  OUT: symmetric stress components (same order).
   */
  void stress(const std::vector<Field<double>>& strain,
              std::vector<Field<double>>& sigma) override {
    const int nx = lambda_.extent(0);
    const int ny = lambda_.extent(1);
    const int nz = lambda_.extent(2);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double lam = lambda_.host(i, j, k);
          const double mu = mu_.host(i, j, k);
          const double p = pressure_.host(i, j, k);
          const double exx = strain[0].host(i, j, k);
          const double eyy = strain[1].host(i, j, k);
          const double ezz = strain[2].host(i, j, k);
          const double tr = exx + eyy + ezz;
          sigma[0].host(i, j, k) = lam * tr + 2.0 * mu * exx - p;
          sigma[1].host(i, j, k) = lam * tr + 2.0 * mu * eyy - p;
          sigma[2].host(i, j, k) = lam * tr + 2.0 * mu * ezz - p;
          sigma[3].host(i, j, k) = 2.0 * mu * strain[3].host(i, j, k);
          sigma[4].host(i, j, k) = 2.0 * mu * strain[4].host(i, j, k);
          sigma[5].host(i, j, k) = 2.0 * mu * strain[5].host(i, j, k);
        }
      }
    }
  }

 private:
  Field<double> lambda_;
  Field<double> mu_;
  Field<double> pressure_;
};

/**
 * \brief Report a failed check.
 * \param ok   The check outcome.
 * \param what Description printed on failure.
 * \return 0 on success, 1 on failure.
 */
int check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    return 1;
  }
  return 0;
}

/**
 * \brief Mean of a 2D host field.
 * \param f The field (Nz == 1).
 * \return The arithmetic mean over the slab.
 */
double mean2d(const Field<double>& f) {
  double s = 0.0;
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      s += f.host(i, j, 0);
    }
  }
  return s / static_cast<double>(f.extent(0) * f.extent(1));
}

/**
 * \brief Exercise the MechanicsCell coupling API.
 * \return The number of failed checks.
 */
int testMechanicsApi() {
  int fails = 0;
  constexpr int kNx = 16;
  constexpr int kNy = 16;
  constexpr double kLx = 16.0;
  constexpr double kLy = 16.0;
  SpectralGrid grid(kNx, kNy, kLx, kLy);
  MPI_Comm comm = MPI_COMM_SELF;
  void* opaque_comm = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*

  Field<double> lam("lambda", kNx, kNy, 1);
  Field<double> mu("mu", kNx, kNy, 1);
  Field<double> press("pressure", kNx, kNy, 1);
  for (int j = 0; j < kNy; ++j) {
    for (int i = 0; i < kNx; ++i) {
      const bool soft = (i >= 4 && i < 12 && j >= 4 && j < 12);
      lam.host(i, j, 0) = soft ? 2.0 : 4.0;
      mu.host(i, j, 0) = soft ? 1.0 : 2.0;
      press.host(i, j, 0) = soft ? 0.5 : 0.0;
    }
  }

  IsotropicPoreLaw law(lam, mu, press);
  MechanicsCell cell(grid, opaque_comm, law, GreenOperatorKind::WillotHEX1,
                     3.0, 1.5, true);
  const auto lo = cell.localLow();
  const auto hi = cell.localHigh();
  fails += check(lo[0] == 0 && lo[1] == 0 && lo[2] == 0, "mech localLow");
  fails += check(hi[0] == kNx - 1 && hi[1] == kNy - 1 && hi[2] == 0,
                 "mech localHigh");

  // 1) Zero macro strain with non-uniform pore pressure.
  const std::array<double, kStrainComponents> zero_E = {0, 0, 0, 0, 0, 0};
  cell.setMacroStrain(zero_E, /*reset_iterate=*/true);
  fails += check(cell.solve(2000, 1e-10), "mech zero-macro pore solve");
  for (int c = 0; c < kStrainComponents; ++c) {
    fails += check(std::abs(cell.meanStrain(c)) < 1e-12,
                   "mech zero mean strain");
  }
  const double sigma_xx_0 = cell.stress(0).host(8, 8, 0);
  fails += check(std::isfinite(sigma_xx_0) && sigma_xx_0 < 0.0,
                 "mech compressive stress inside pressurized inclusion");

  // 2) Warm start on an identical load converges quickly.
  cell.setMacroStrain(zero_E, /*reset_iterate=*/false);
  fails += check(cell.solve(2000, 1e-10), "mech warm-start solve");
  fails += check(cell.iterations() <= 3, "mech warm-start <= 3 iters");
  fails += check(std::abs(cell.stress(0).host(8, 8, 0) - sigma_xx_0) < 1e-9,
                 "mech warm-start stress matches");

  // 3) Updating the reference moduli leaves the solution unchanged.
  cell.setReferenceModuli(3.5, 1.8);
  fails += check(std::abs(cell.lambda0() - 3.5) < 1e-15 &&
                     std::abs(cell.mu0() - 1.8) < 1e-15,
                 "mech updated reference moduli");
  cell.setMacroStrain(zero_E, /*reset_iterate=*/true);
  fails += check(cell.solve(2000, 1e-10), "mech post-ref-update solve");
  fails += check(std::abs(cell.stress(0).host(8, 8, 0) - sigma_xx_0) < 1e-8,
                 "mech post-ref-update stress matches");

  // 4) Non-unit macro strain, warm-started.
  const std::array<double, kStrainComponents> macro_E = {0.02, -0.01, 0.0,
                                                         0.005, 0.0, 0.0};
  cell.setMacroStrain(macro_E, /*reset_iterate=*/false);
  fails += check(cell.solve(2000, 1e-10), "mech non-unit macro strain solve");
  for (int c = 0; c < kStrainComponents; ++c) {
    fails += check(std::abs(cell.meanStrain(c) - macro_E[c]) < 1e-12,
                   "mech mean strain equals macro_E");
  }

  // 5) Refusals: eps_zz != 0 in 2D, invalid reference moduli.
  bool threw_zz = false;
  try {
    cell.setMacroStrain({0, 0, 0.01, 0, 0, 0}, true);
  } catch (const std::invalid_argument&) {
    threw_zz = true;
  }
  fails += check(threw_zz, "mech rejects eps_zz != 0 in 2D");

  bool threw_ref = false;
  try {
    cell.setReferenceModuli(-1.0, 1.0);
  } catch (const std::invalid_argument&) {
    threw_ref = true;
  }
  fails += check(threw_ref, "mech rejects negative lambda_ref");

  return fails;
}

/**
 * \brief Exercise the ThermalCell coupling API (scalar and anisotropic).
 * \return The number of failed checks.
 */
int testThermalApi() {
  int fails = 0;
  constexpr int kNx = 16;
  constexpr int kNy = 16;
  SpectralGrid grid(kNx, kNy, 1.0, 1.0);
  MPI_Comm comm = MPI_COMM_SELF;
  void* opaque_comm = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*

  // Two-layer laminate along x: k1 = 1, k2 = 9, f1 = f2 = 0.5.
  // Series (along x): 2 / (1/1 + 1/9) = 1.8. Parallel (along y): 5.0.
  Field<double> lam("lambda", kNx, kNy, 1);
  for (int j = 0; j < kNy; ++j) {
    for (int i = 0; i < kNx; ++i) {
      lam.host(i, j, 0) = (i < kNx / 2) ? 1.0 : 9.0;
    }
  }

  ThermalCell cell(grid, opaque_comm, lam,
                   alouette::homogenization::thermal::GreenOperatorKind::WillotFD,
                   FaceRule::HarmonicMean);
  const auto lo = cell.localLow();
  const auto hi = cell.localHigh();
  fails += check(lo[0] == 0 && lo[1] == 0 && lo[2] == 0, "therm localLow");
  fails += check(hi[0] == kNx - 1 && hi[1] == kNy - 1 && hi[2] == 0,
                 "therm localHigh");

  const std::array<double, 3> E_x = {2.5, 0.0, 0.0};
  cell.setMacroGradient(E_x, /*reset_iterate=*/true);
  fails += check(cell.solve(2000, 1e-10), "therm series solve");
  fails += check(std::abs(mean2d(cell.flux(0)) - 1.8 * E_x[0]) < 1e-8,
                 "therm series mean flux == Reuss * Ex");

  // Warm start on an identical load.
  cell.setMacroGradient(E_x, /*reset_iterate=*/false);
  fails += check(cell.solve(2000, 1e-10), "therm warm-start solve");
  fails += check(cell.iterations() <= 3, "therm warm-start <= 3 iters");

  // Scaled laminate (k1 = 2, k2 = 8 -> Reuss 3.2, Voigt 5.0).
  for (int j = 0; j < kNy; ++j) {
    for (int i = 0; i < kNx; ++i) {
      lam.host(i, j, 0) = (i < kNx / 2) ? 2.0 : 8.0;
    }
  }
  cell.updateConductivity(lam);
  fails += check(std::abs(cell.lambda0() - 5.0) < 1e-15,
                 "therm updated midpoint lambda0");
  const std::array<double, 3> E_y = {0.0, 3.0, 0.0};
  cell.setMacroGradient(E_y, /*reset_iterate=*/true);
  fails += check(cell.solve(2000, 1e-10), "therm updated parallel solve");
  fails += check(std::abs(mean2d(cell.flux(1)) - 5.0 * E_y[1]) < 1e-8,
                 "therm updated parallel mean flux == Voigt * Ey");
  cell.setMacroGradient(E_x, /*reset_iterate=*/true);
  fails += check(cell.solve(2000, 1e-10), "therm updated series solve");
  fails += check(std::abs(mean2d(cell.flux(0)) - 3.2 * E_x[0]) < 1e-8,
                 "therm updated series mean flux == Reuss * Ex");

  // Refusals: out-of-range flux axis, inactive gradient axis in 2D.
  bool threw_axis = false;
  try {
    (void)cell.flux(2);
  } catch (const std::invalid_argument&) {
    threw_axis = true;
  }
  fails += check(threw_axis, "therm flux rejects axis >= d");
  bool threw_inactive = false;
  try {
    cell.setMacroGradient({0.0, 0.0, 1.0}, true);
  } catch (const std::invalid_argument&) {
    threw_inactive = true;
  }
  fails += check(threw_inactive, "therm rejects non-zero inactive axis");

  // Anisotropic cell: homogeneous tensor (xx, yy, xy) = (3, 2, 0.5). With a
  // uniform tensor the iterate stays eps = E, so J = K E exactly.
  std::vector<Field<double>> kappa;
  const double kv[3] = {3.0, 2.0, 0.5};
  for (int c = 0; c < 3; ++c) {
    kappa.emplace_back("kappa", kNx, kNy, 1);
    for (int j = 0; j < kNy; ++j) {
      for (int i = 0; i < kNx; ++i) {
        kappa.back().host(i, j, 0) = kv[c];
      }
    }
  }
  ThermalCell aniso(grid, opaque_comm, kappa);
  const std::array<double, 3> E_a = {1.0, -2.0, 0.0};
  aniso.setMacroGradient(E_a, true);
  fails += check(aniso.solve(2000, 1e-10), "aniso solve");
  const double jx = 3.0 * 1.0 + 0.5 * -2.0;
  const double jy = 0.5 * 1.0 + 2.0 * -2.0;
  fails += check(std::abs(mean2d(aniso.flux(0)) - jx) < 1e-10, "aniso Jx = K E");
  fails += check(std::abs(mean2d(aniso.flux(1)) - jy) < 1e-10, "aniso Jy = K E");
  bool threw_aniso = false;
  try {
    aniso.updateConductivity(lam);
  } catch (const std::invalid_argument&) {
    threw_aniso = true;
  }
  fails += check(threw_aniso, "aniso rejects updateConductivity");

  return fails;
}

}  // namespace

/**
 * \brief Run the coupling cell API unit checks.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 if all checks pass, 1 otherwise.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int fails = 0;
  fails += testMechanicsApi();
  fails += testThermalApi();
  alouette::Runtime::finalize();
  if (fails == 0) {
    std::printf("PASS: test_cell_coupling_api\n");
    return 0;
  }
  std::fprintf(stderr, "FAIL: test_cell_coupling_api (%d failures)\n", fails);
  return 1;
}
