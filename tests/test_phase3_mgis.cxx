// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_phase3_mgis.cxx
 * \brief Verification suite for Phase 3 MGIS extensions:
 *        (1) per-voxel temperature and arbitrary external state variables,
 *        (2) ISV extraction, seeding, and parallel HDF5 state checkpointing,
 *        (3) polycrystal rotations with Bunge Euler angles and FD tangent check,
 *        (4) finite-strain Neo-Hookean Cauchy/PK1/PK2 and LocalLaw bridge,
 *        (5) MultiMaterialMgisLaw compact per-phase managers inside MechanicsCell.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/HeffteBackend.h"
#include "alouette/homogenization/mechanics/GreenOperator.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"
#include "alouette/materials/MgisLaw.h"
#include "alouette/materials/MultiMaterialMgisLaw.h"

#include "MGIS/Behaviour/MaterialStateManager.hxx"

#include "gold.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <map>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace {

using alouette::Field;
using alouette::Runtime;
using alouette::SpectralGrid;
using alouette::homogenization::mechanics::GreenOperatorKind;
using alouette::homogenization::mechanics::kSymComponents;
using alouette::homogenization::mechanics::MechanicsCell;
using alouette::materials::MgisFiniteStrainStress;
using alouette::materials::MgisHypothesis;
using alouette::materials::MgisLaw;
using alouette::materials::MgisPhaseSpec;
using alouette::materials::MultiMaterialMgisLaw;

struct BehaviourPaths {
  std::string elasticity;
  std::string j2;
  std::string orthotropic;
  std::string thermal;
  std::string neo_hookean;
};

/**
 * \brief Record a boolean condition check.
 * \param ok   Condition to check.
 * \param what Diagnostic message on failure.
 * \return 0 on pass, 1 on failure.
 */
int check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    return 1;
  }
  return 0;
}

/**
 * \brief Verify that `body()` throws an exception carrying `needle`.
 * \param what   Check label.
 * \param needle Expected substring in `what()`.
 * \param body   Callable expected to throw.
 * \return 0 on expected refusal, 1 otherwise.
 */
template <typename F>
int expectRefusal(const std::string& what, const std::string& needle,
                   F&& body) {
  try {
    body();
  } catch (const std::exception& err) {
    const std::string msg = err.what();
    if (msg.find(needle) != std::string::npos) {
      return 0;
    }
    std::fprintf(stderr, "FAIL: %s threw unexpected message: %s\n",
                 what.c_str(), msg.c_str());
    return 1;
  }
  std::fprintf(stderr, "FAIL: %s did not throw\n", what.c_str());
  return 1;
}

/**
 * \brief Build a uniform Host Field on `(nx, ny, nz)`.
 * \param name       Field name.
 * \param nx, ny, nz Slab extents.
 * \param val        Constant value.
 * \return Initialized Host Field.
 */
Field<double> makeConstField(const std::string& name, int nx, int ny, int nz,
                               double val) {
  Field<double> f(name, nx, ny, nz);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        f.host(i, j, k) = val;
      }
    }
  }
  return f;
}

/**
 * \brief Build a vector of `count` zero-initialized Host Fields of shape `(nx, ny, nz)`.
 * \param prefix     Field name prefix.
 * \param count      Number of components.
 * \param nx, ny, nz Slab extents.
 * \return Vector of zero-initialized Host Fields.
 */
std::vector<Field<double>> makeZeroComponents(const std::string& prefix,
                                                int count, int nx, int ny,
                                                int nz) {
  std::vector<Field<double>> out;
  out.reserve(static_cast<std::size_t>(count));
  for (int c = 0; c < count; ++c) {
    out.push_back(makeConstField(prefix + std::to_string(c), nx, ny, nz, 0.0));
  }
  return out;
}

/**
 * \brief Read voxel `point` of scalar external state variable `name` from `state`.
 * \param state MGIS material state manager (`s0` or `s1`).
 * \param name  External state variable name.
 * \param point Linear integration-point index.
 * \return Stored scalar value at `point`, or NaN if unavailable.
 */
double readEsvAt(const mgis::behaviour::MaterialStateManager& state,
                   const std::string& name, std::size_t point) {
  using State = mgis::behaviour::MaterialStateManager;
  const auto it = state.external_state_variables.find(name);
  if (it == state.external_state_variables.end()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const auto& holder = it->second;
  if (const auto* mutable_holder =
          std::get_if<State::MutableFieldHolder>(&holder)) {
    if (const auto* scalar = std::get_if<mgis::real>(&mutable_holder->value)) {
      return static_cast<double>(*scalar);
    }
    if (const auto* span =
            std::get_if<std::span<mgis::real>>(&mutable_holder->value)) {
      return point < span->size() ? static_cast<double>((*span)[point])
                                  : std::numeric_limits<double>::quiet_NaN();
    }
    if (const auto* values =
            std::get_if<std::vector<mgis::real>>(&mutable_holder->value)) {
      return point < values->size() ? static_cast<double>((*values)[point])
                                    : std::numeric_limits<double>::quiet_NaN();
    }
  }
  if (const auto* span = std::get_if<std::span<const mgis::real>>(&holder)) {
    return point < span->size() ? static_cast<double>((*span)[point])
                                : std::numeric_limits<double>::quiet_NaN();
  }
  return std::numeric_limits<double>::quiet_NaN();
}

/**
 * \brief Part 1: per-voxel temperature and arbitrary external state variables.
 * \param paths Compiled behaviour library paths.
 * \return Failure count (0 on pass).
 */
int testPerVoxelTemperatureAndEsv(const BehaviourPaths& paths) {
  std::printf("\n=== Part 1: Per-voxel Temperature & Arbitrary ESVs ===\n");
  int failures = 0;
  constexpr int nx = 4, ny = 3, nz = 2;
  constexpr double E = 200.0e9;
  constexpr double nu = 0.25;
  constexpr double alpha = 1.2e-5;
  constexpr double Tref = 293.15;

  std::map<std::string, Field<double>> props;
  props.emplace("YoungModulus", makeConstField("YoungModulus", nx, ny, nz, E));
  props.emplace("PoissonRatio", makeConstField("PoissonRatio", nx, ny, nz, nu));
  props.emplace("ThermalExpansion",
                makeConstField("ThermalExpansion", nx, ny, nz, alpha));

  MgisLaw law(nx, ny, nz, paths.thermal, "ThermalElasticity",
              MgisHypothesis::Tridimensional, 1.0, props, Tref);

  Field<double> T_field("Temperature", nx, ny, nz);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        T_field.host(i, j, k) =
            Tref + 10.0 * static_cast<double>(i) + 2.5 * static_cast<double>(j) +
            0.5 * static_cast<double>(k);
      }
    }
  }
  law.setTemperature(T_field, false);

  auto eps = makeZeroComponents("eps", 6, nx, ny, nz);
  auto sigma = makeZeroComponents("sig", 6, nx, ny, nz);
  law.stress(eps, sigma);

  const double lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
  const double mu = E / (2.0 * (1.0 + nu));
  const double bulk3 = 3.0 * lambda + 2.0 * mu;

  double max_rel = 0.0;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double dT = T_field.host(i, j, k) - Tref;
        const double expected_diag = -bulk3 * alpha * dT;
        for (int c = 0; c < 3; ++c) {
          const double got = sigma[static_cast<std::size_t>(c)].host(i, j, k);
          const double scale = std::max(1.0, std::abs(expected_diag));
          max_rel = std::max(max_rel, std::abs(got - expected_diag) / scale);
        }
        for (int c = 3; c < 6; ++c) {
          max_rel = std::max(
              max_rel, std::abs(sigma[static_cast<std::size_t>(c)].host(i, j, k)));
        }
      }
    }
  }
  failures += check(max_rel < 1e-12, "per-voxel thermal stress matches analytical");
  failures += gold::check("p1.thermal_sigma_xx_321",
                          sigma[0].host(3, 2, 1),
                          -bulk3 * alpha * (T_field.host(3, 2, 1) - Tref),
                          1e-12);

  // Verify s0 was untouched when update_s0 == false, and updated when true.
  failures += check(
      mgis::behaviour::isExternalStateVariableUniform(law.manager().s0,
                                                      "Temperature"),
      "s0 Temperature remains uniform when update_s0=false");

  law.setExternalStateVariable("Temperature", T_field, true);
  failures += check(
      !mgis::behaviour::isExternalStateVariableUniform(law.manager().s0,
                                                       "Temperature"),
      "s0 Temperature becomes per-voxel when update_s0=true");

  // Refusals
  failures += expectRefusal("unknown ESV scalar", "declares no 'BogusESV'", [&] {
    law.setExternalStateVariable("BogusESV", 1.0);
  });
  failures += expectRefusal("non-finite scalar T", "non-finite", [&] {
    law.setTemperature(std::numeric_limits<double>::quiet_NaN());
  });
  failures += expectRefusal("ESV shape mismatch", "expected (4, 3, 2)", [&] {
    Field<double> bad("T", nx + 1, ny, nz);
    law.setTemperature(bad);
  });
  failures += expectRefusal("ESV non-finite voxel", "non-finite", [&] {
    Field<double> bad = T_field;
    bad.host(1, 1, 1) = std::numeric_limits<double>::infinity();
    law.setExternalStateVariable("Temperature", bad);
  });
  return failures;
}

/**
 * \brief Part 2: ISV extraction, seeding, and parallel HDF5 checkpointing.
 * \param paths Compiled behaviour library paths.
 * \return Failure count (0 on pass).
 */
int testIsvAndHdf5Checkpoint(const BehaviourPaths& paths) {
  std::printf("\n=== Part 2: ISV Extraction, Seeding & HDF5 Checkpoint ===\n");
  int failures = 0;
  constexpr int nx = 4, ny = 4, nz = 2;

  MgisLaw law(nx, ny, nz, paths.j2, "J2", MgisHypothesis::Tridimensional, 1.0,
              {}, 293.15);
  const auto names = law.internalStateVariableNames();
  failures += check(names.size() == 2, "J2 declares 2 ISVs");
  failures += check(law.internalStateVariableComponents("ElasticStrain") == 6,
                    "ElasticStrain has 6 components");
  failures += check(
      law.internalStateVariableComponents("EquivalentPlasticStrain") == 1,
      "EquivalentPlasticStrain has 1 component");

  auto eps = makeZeroComponents("eps", 6, nx, ny, nz);
  auto sigma = makeZeroComponents("sig", 6, nx, ny, nz);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        eps[0].host(i, j, k) = 0.015 + 0.001 * static_cast<double>(i);
      }
    }
  }
  law.stress(eps, sigma);

  const Field<double> p_s1 =
      law.internalStateVariable("EquivalentPlasticStrain", 0, false);
  const Field<double> p_s0 =
      law.internalStateVariable("EquivalentPlasticStrain", 0, true);
  failures += check(p_s1.host(2, 1, 0) > 1e-3, "plastic strain generated in s1");
  failures += gold::checkAbs("p2.s0_before_commit", p_s0.host(2, 1, 0), 0.0, 1e-15);

  law.commit();
  const Field<double> p_s0_after =
      law.internalStateVariable("EquivalentPlasticStrain", 0, true);
  failures += gold::check("p2.s0_after_commit", p_s0_after.host(2, 1, 0),
                          p_s1.host(2, 1, 0), 1e-15);

  // Save HDF5 state checkpoint and load into a fresh MgisLaw
  const std::string ckpt_path = "/tmp/test_phase3_mgis_state.h5";
  const SpectralGrid grid(nx, ny, nz, 1.0, 1.0, 1.0);
  law.saveState(ckpt_path, grid, nullptr);

  MgisLaw restored(nx, ny, nz, paths.j2, "J2", MgisHypothesis::Tridimensional,
                   0.5, {}, 293.15);
  restored.loadState(ckpt_path, grid, nullptr);

  // Advance both laws by one further plastic step and compare stresses & ISVs.
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        eps[0].host(i, j, k) += 0.005;
      }
    }
  }
  auto sigma_ref = makeZeroComponents("sig_ref", 6, nx, ny, nz);
  auto sigma_res = makeZeroComponents("sig_res", 6, nx, ny, nz);
  law.stress(eps, sigma_ref);
  restored.stress(eps, sigma_res);

  double max_diff = 0.0;
  for (int c = 0; c < 6; ++c) {
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          max_diff = std::max(
              max_diff, std::abs(sigma_ref[c].host(i, j, k) -
                                 sigma_res[c].host(i, j, k)));
        }
      }
    }
  }
  failures += gold::checkAbs("p2.restart_stress_diff", max_diff, 0.0, 1e-12);

  // Test setInternalStateVariable seeding
  Field<double> seed_p("p_seed", nx, ny, nz);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        seed_p.host(i, j, k) = 0.02;
      }
    }
  }
  MgisLaw seeded(nx, ny, nz, paths.j2, "J2", MgisHypothesis::Tridimensional,
                 1.0, {}, 293.15);
  seeded.setInternalStateVariable("EquivalentPlasticStrain", seed_p, 0, true);
  const Field<double> read_back =
      seeded.internalStateVariable("EquivalentPlasticStrain", 0, true);
  failures += gold::check("p2.isv_seed_readback", read_back.host(1, 2, 1), 0.02, 1e-15);

  // Transactional loadState refusal: mismatched behaviour leaves state intact
  MgisLaw elastic_law(
      nx, ny, nz, paths.elasticity, "Elasticity", MgisHypothesis::Tridimensional,
      1.0,
      {{"YoungModulus", makeConstField("YoungModulus", nx, ny, nz, 100.0)},
       {"PoissonRatio", makeConstField("PoissonRatio", nx, ny, nz, 0.3)}},
      293.15);
  failures += expectRefusal("loadState behaviour mismatch", "behaviour mismatch", [&] {
    elastic_law.loadState(ckpt_path, grid, nullptr);
  });
  std::filesystem::remove(ckpt_path);
  return failures;
}

/**
 * \brief Part 3: Polycrystal rotations, Bunge Euler angles, and FD tangent check.
 * \param paths Compiled behaviour library paths.
 * \return Failure count (0 on pass).
 */
int testPolycrystalRotations(const BehaviourPaths& paths) {
  std::printf("\n=== Part 3: Polycrystal Rotations & FD Tangent ===\n");
  int failures = 0;
  constexpr int nx = 3, ny = 2, nz = 2;

  std::map<std::string, Field<double>> props;
  props.emplace("YoungModulus1", makeConstField("YoungModulus1", nx, ny, nz, 220.0));
  props.emplace("YoungModulus2", makeConstField("YoungModulus2", nx, ny, nz, 120.0));
  props.emplace("YoungModulus3", makeConstField("YoungModulus3", nx, ny, nz, 160.0));
  props.emplace("PoissonRatio12", makeConstField("PoissonRatio12", nx, ny, nz, 0.30));
  props.emplace("PoissonRatio23", makeConstField("PoissonRatio23", nx, ny, nz, 0.25));
  props.emplace("PoissonRatio13", makeConstField("PoissonRatio13", nx, ny, nz, 0.20));
  props.emplace("ShearModulus12", makeConstField("ShearModulus12", nx, ny, nz, 45.0));
  props.emplace("ShearModulus23", makeConstField("ShearModulus23", nx, ny, nz, 32.0));
  props.emplace("ShearModulus13", makeConstField("ShearModulus13", nx, ny, nz, 38.0));

  MgisLaw law(nx, ny, nz, paths.orthotropic, "OrthotropicElasticity",
              MgisHypothesis::Tridimensional, 1.0, props, 293.15);

  // 1) 90-degree Z-rotation swaps crystal axes 1 and 2
  Field<double> phi1 = makeConstField("phi1", nx, ny, nz, 0.5 * std::numbers::pi);
  Field<double> Phi = makeConstField("Phi", nx, ny, nz, 0.0);
  Field<double> phi2 = makeConstField("phi2", nx, ny, nz, 0.0);
  auto r90 = MgisLaw::eulerBungeToRotation(phi1, Phi, phi2);
  law.setRotationField(r90);

  auto eps = makeZeroComponents("eps", 6, nx, ny, nz);
  auto sigma = makeZeroComponents("sig", 6, nx, ny, nz);
  std::vector<Field<double>> tangent;
  law.stressAndTangent(eps, sigma, tangent);

  // Unrotated K[0] == C1111, K[7] == C2222; after 90 deg Z rotation, global xx sees C2222!
  MgisLaw unrot(nx, ny, nz, paths.orthotropic, "OrthotropicElasticity",
                MgisHypothesis::Tridimensional, 1.0, props, 293.15);
  std::vector<Field<double>> tangent_unrot;
  unrot.stressAndTangent(eps, sigma, tangent_unrot);

  failures += gold::check("p3.rot90_K00_eq_unrot_K11",
                          tangent[0].host(0, 0, 0),
                          tangent_unrot[7].host(0, 0, 0), 1e-12);
  failures += gold::check("p3.rot90_K11_eq_unrot_K00",
                          tangent[7].host(0, 0, 0),
                          tangent_unrot[0].host(0, 0, 0), 1e-12);

  // 2) General non-trivial 3D spatially varying Bunge Euler angles + FD tangent check
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        phi1.host(i, j, k) = 0.4 + 0.1 * static_cast<double>(i);
        Phi.host(i, j, k) = 0.7 + 0.05 * static_cast<double>(j);
        phi2.host(i, j, k) = -0.3 + 0.08 * static_cast<double>(k);
      }
    }
  }
  law.setRotationField(MgisLaw::eulerBungeToRotation(phi1, Phi, phi2));

  for (int c = 0; c < 6; ++c) {
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          eps[c].host(i, j, k) = 0.002 * static_cast<double>(c + 1);
        }
      }
    }
  }
  law.stressAndTangent(eps, sigma, tangent);

  constexpr double delta = 1e-7;
  double max_fd_rel = 0.0;
  for (int b = 0; b < 6; ++b) {
    auto eps_p = eps;
    auto eps_m = eps;
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          eps_p[b].host(i, j, k) += delta;
          eps_m[b].host(i, j, k) -= delta;
        }
      }
    }
    auto sig_p = makeZeroComponents("sp", 6, nx, ny, nz);
    auto sig_m = makeZeroComponents("sm", 6, nx, ny, nz);
    law.stress(eps_p, sig_p);
    law.stress(eps_m, sig_m);
    for (int a = 0; a < 6; ++a) {
      for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
          for (int i = 0; i < nx; ++i) {
            const double fd =
                (sig_p[a].host(i, j, k) - sig_m[a].host(i, j, k)) /
                (2.0 * delta);
            const double an = tangent[a * 6 + b].host(i, j, k);
            const double scale = std::max(1.0, std::abs(an));
            max_fd_rel = std::max(max_fd_rel, std::abs(fd - an) / scale);
          }
        }
      }
    }
  }
  failures += gold::checkAbs("p3.rot3d_fd_tangent_rel", max_fd_rel, 0.0, 1e-8);

  // Refusals
  failures += expectRefusal("non-orthogonal rotation", "not orthogonal", [&] {
    law.setRotation({2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
  });
  failures += expectRefusal("improper reflection det=-1", "must be proper", [&] {
    law.setRotation({-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
  });
  return failures;
}

/**
 * \brief Part 4: Finite-strain Neo-Hookean Cauchy/PK1/PK2 and LocalLaw bridge.
 * \param paths Compiled behaviour library paths.
 * \return Failure count (0 on pass).
 */
int testFiniteStrain(const BehaviourPaths& paths) {
  std::printf("\n=== Part 4: Finite-Strain Neo-Hookean ===\n");
  int failures = 0;
  constexpr int nx = 2, ny = 2, nz = 2;
  constexpr double E = 120.0;
  constexpr double nu = 0.3;
  const double lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
  const double mu = E / (2.0 * (1.0 + nu));

  std::map<std::string, Field<double>> props;
  props.emplace("YoungModulus", makeConstField("YoungModulus", nx, ny, nz, E));
  props.emplace("PoissonRatio", makeConstField("PoissonRatio", nx, ny, nz, nu));

  MgisLaw law(nx, ny, nz, paths.neo_hookean, "NeoHookean",
              MgisHypothesis::Tridimensional, 1.0, props, 293.15);
  failures += check(law.isFiniteStrain(), "NeoHookean isFiniteStrain()");

  // Test F = (xx, yy, zz, xy, yx, xz, zx, yz, zy)
  const std::array<double, 9> f_vals = {1.15, 0.95, 1.05, 0.20, -0.05,
                                        0.08, 0.03, -0.04, 0.06};
  std::vector<Field<double>> F9;
  for (int c = 0; c < 9; ++c) {
    F9.push_back(makeConstField("F" + std::to_string(c), nx, ny, nz, f_vals[c]));
  }

  for (const auto measure :
       {MgisFiniteStrainStress::Cauchy, MgisFiniteStrainStress::PK1,
        MgisFiniteStrainStress::PK2}) {
    law.setFiniteStrainOptions(measure);
    auto stress9 = makeZeroComponents("S", 9, nx, ny, nz);
    std::vector<Field<double>> tangent81;
    law.stressAndTangentFiniteStrain(F9, stress9, tangent81);
    failures += check(tangent81.size() == 81, "tangent81 has 81 components");

    // Analytical Cauchy check in Cauchy mode
    if (measure == MgisFiniteStrainStress::Cauchy) {
      const double Fm[3][3] = {
          {f_vals[0], f_vals[3], f_vals[5]},
          {f_vals[4], f_vals[1], f_vals[7]},
          {f_vals[6], f_vals[8], f_vals[2]},
      };
      double B[3][3] = {};
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
          for (int k = 0; k < 3; ++k) B[a][b] += Fm[a][k] * Fm[b][k];
      const double J = Fm[0][0] * (Fm[1][1] * Fm[2][2] - Fm[1][2] * Fm[2][1]) -
                       Fm[0][1] * (Fm[1][0] * Fm[2][2] - Fm[1][2] * Fm[2][0]) +
                       Fm[0][2] * (Fm[1][0] * Fm[2][1] - Fm[1][1] * Fm[2][0]);
      const double sig_xy_expected = (mu * B[0][1]) / J;
      failures += gold::check("p4.nh_cauchy_xy", stress9[3].host(0, 0, 0),
                              sig_xy_expected, 1e-12);
    }

    // Centered FD check across all 81 components of tangent81
    constexpr double delta = 1e-7;
    double max_fd_err = 0.0;
    for (int b = 0; b < 9; ++b) {
      auto Fp = F9;
      auto Fm = F9;
      for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
          for (int i = 0; i < nx; ++i) {
            Fp[b].host(i, j, k) += delta;
            Fm[b].host(i, j, k) -= delta;
          }
        }
      }
      auto sp = makeZeroComponents("sp", 9, nx, ny, nz);
      auto sm = makeZeroComponents("sm", 9, nx, ny, nz);
      law.stressFiniteStrain(Fp, sp);
      law.stressFiniteStrain(Fm, sm);
      for (int a = 0; a < 9; ++a) {
        const double fd =
            (sp[a].host(0, 0, 0) - sm[a].host(0, 0, 0)) / (2.0 * delta);
        const double an = tangent81[a * 9 + b].host(0, 0, 0);
        const double scale = std::max(1.0, std::abs(an));
        max_fd_err = std::max(max_fd_err, std::abs(fd - an) / scale);
      }
    }
    failures += gold::checkAbs("p4.nh_fd_tangent81_rel", max_fd_err, 0.0, 1e-6);
  }

  // Verify per-voxel Temperature survives finite-strain stress measure switches.
  Field<double> per_voxel_T("Temperature", nx, ny, nz);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        per_voxel_T.host(i, j, k) = 300.0 + 10.0 * static_cast<double>(i) +
                                    5.0 * static_cast<double>(j) +
                                    2.0 * static_cast<double>(k);
      }
    }
  }
  law.setTemperature(per_voxel_T, /*update_s0=*/true);

  auto check_temperature_preserved = [&](const std::string& label) {
    failures += check(
        !mgis::behaviour::isExternalStateVariableUniform(law.manager().s0,
                                                         "Temperature"),
        label + ": s0 Temperature remains per-voxel");
    failures += check(
        !mgis::behaviour::isExternalStateVariableUniform(law.manager().s1,
                                                         "Temperature"),
        label + ": s1 Temperature remains per-voxel");
    double max_err = 0.0;
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const auto point = static_cast<std::size_t>(i + nx * (j + ny * k));
          const double expected = per_voxel_T.host(i, j, k);
          max_err = std::max(
              max_err,
              std::abs(readEsvAt(law.manager().s0, "Temperature", point) -
                       expected));
          max_err = std::max(
              max_err,
              std::abs(readEsvAt(law.manager().s1, "Temperature", point) -
                       expected));
        }
      }
    }
    failures += check(max_err < 1e-12,
                      label + ": s0/s1 per-voxel Temperature values preserved");
  };

  // Test LocalLaw::stressAndTangent in Cauchy mode vs PK1 refusal
  law.setFiniteStrainOptions(MgisFiniteStrainStress::PK1);
  check_temperature_preserved("PK1 switch");
  auto pk1_stress = makeZeroComponents("pk1_S", 9, nx, ny, nz);
  law.stressFiniteStrain(F9, pk1_stress);
  failures += check(std::isfinite(pk1_stress[0].host(0, 0, 0)),
                    "PK1 stressFiniteStrain succeeds after switch");

  auto sym_eps = makeZeroComponents("sym_eps", 6, nx, ny, nz);
  auto sym_sig = makeZeroComponents("sym_sig", 6, nx, ny, nz);
  failures += expectRefusal("LocalLaw::stress refused in PK1", "Cauchy", [&] {
    law.stress(sym_eps, sym_sig);
  });

  law.setFiniteStrainOptions(MgisFiniteStrainStress::Cauchy);
  check_temperature_preserved("Cauchy switch");
  auto cauchy_stress = makeZeroComponents("cauchy_S", 9, nx, ny, nz);
  law.stressFiniteStrain(F9, cauchy_stress);
  failures += check(std::isfinite(cauchy_stress[0].host(0, 0, 0)),
                    "Cauchy stressFiniteStrain succeeds after switch");

  std::vector<Field<double>> sym_tan;
  law.stressAndTangent(sym_eps, sym_sig, sym_tan);
  failures += gold::check("p4.nh_locallaw_K0", sym_tan[0].host(0, 0, 0),
                          lam + 2.0 * mu, 1e-12);
  failures += gold::check("p4.nh_locallaw_K21", sym_tan[21].host(0, 0, 0),
                          2.0 * mu, 1e-12);

  return failures;
}

/**
 * \brief Part 5: MultiMaterialMgisLaw inside MechanicsCell::solve and solveNewton.
 * \param paths Compiled behaviour library paths.
 * \return Failure count (0 on pass).
 */
int testMultimaterialRve(const BehaviourPaths& paths) {
  std::printf("\n=== Part 5: MultiMaterialMgisLaw in MechanicsCell ===\n");
  int failures = 0;
  constexpr int nx = 16, ny = 16, nz = 1;
  const SpectralGrid grid(nx, ny, static_cast<double>(nx),
                          static_cast<double>(ny));

  // Two-layer vertical laminate (phase 0 on i < nx/2, phase 1 on i >= nx/2)
  std::vector<int> phase_ids(static_cast<std::size_t>(nx * ny * nz), 0);
  for (int j = 0; j < ny; ++j) {
    for (int i = nx / 2; i < nx; ++i) {
      phase_ids[static_cast<std::size_t>(i + nx * j)] = 1;
    }
  }

  constexpr double E0 = 100.0, nu0 = 0.25;
  constexpr double E1 = 300.0, nu1 = 0.30;
  const double lam0 = E0 * nu0 / ((1.0 + nu0) * (1.0 - 2.0 * nu0));
  const double mu0 = E0 / (2.0 * (1.0 + nu0));
  const double lam1 = E1 * nu1 / ((1.0 + nu1) * (1.0 - 2.0 * nu1));
  const double mu1 = E1 / (2.0 * (1.0 + nu1));

  std::vector<MgisPhaseSpec> specs(2);
  specs[0].phase_id = 0;
  specs[0].library_path = paths.elasticity;
  specs[0].behaviour_name = "Elasticity";
  specs[0].hypothesis = MgisHypothesis::Tridimensional;
  specs[0].material_properties.emplace(
      "YoungModulus", makeConstField("YoungModulus", nx, ny, nz, E0));
  specs[0].material_properties.emplace(
      "PoissonRatio", makeConstField("PoissonRatio", nx, ny, nz, nu0));

  specs[1].phase_id = 1;
  specs[1].library_path = paths.elasticity;
  specs[1].behaviour_name = "Elasticity";
  specs[1].hypothesis = MgisHypothesis::Tridimensional;
  specs[1].material_properties.emplace(
      "YoungModulus", makeConstField("YoungModulus", nx, ny, nz, E1));
  specs[1].material_properties.emplace(
      "PoissonRatio", makeConstField("PoissonRatio", nx, ny, nz, nu1));

  MultiMaterialMgisLaw rve_law(nx, ny, nz, phase_ids, specs, 1.0);
  failures += check(rve_law.phaseVoxelCount(0) == 128 &&
                        rve_law.phaseManager(0)->n == 128,
                    "phase 0 compact manager has exact 128 points");
  failures += check(rve_law.phaseVoxelCount(1) == 128 &&
                        rve_law.phaseManager(1)->n == 128,
                    "phase 1 compact manager has exact 128 points");

  const double lam_ref = 0.5 * (lam0 + lam1);
  const double mu_ref = 0.5 * (mu0 + mu1);
  MechanicsCell cell(grid, Runtime::mpiComm(), rve_law,
                     GreenOperatorKind::WillotHEX1, lam_ref, mu_ref);

  // Series stiffness C*_xx = harmonic mean of (lam + 2*mu) for vertical laminate
  const double m0 = lam0 + 2.0 * mu0;
  const double m1 = lam1 + 2.0 * mu1;
  const double cstar_xx_exact = 2.0 * m0 * m1 / (m0 + m1);
  cell.setAppliedStrain({1.0, 0.0, 0.0, 0.0, 0.0, 0.0});
  const bool conv_xx = cell.solve(500, 1e-10);
  failures += check(conv_xx, "MechanicsCell::solve converged on 2-phase laminate (xx)");
  failures += gold::check("p5.laminate_C_xxxx", cell.meanStress(0),
                          cstar_xx_exact, 1e-8);

  // Series shear stiffness C*_xy,xy = harmonic mean of 2*mu for x-normal laminate (true shear!)
  const double cstar_xy_exact = 4.0 * mu0 * mu1 / (mu0 + mu1);
  cell.setAppliedStrain({0.0, 0.0, 0.0, 1.0, 0.0, 0.0});
  const bool conv_xy = cell.solve(500, 1e-10);
  failures += check(conv_xy, "MechanicsCell::solve converged on 2-phase laminate (xy)");
  failures += gold::check("p5.laminate_C_xyxy", cell.meanStress(3),
                          cstar_xy_exact, 1e-8);

  // Parallel shear stiffness C*_yz,yz = arithmetic mean of 2*mu for x-normal laminate
  const double cstar_yz_exact = 0.5 * (2.0 * mu0 + 2.0 * mu1);
  cell.setAppliedStrain({0.0, 0.0, 0.0, 0.0, 0.0, 1.0});
  const bool conv_yz = cell.solve(500, 1e-10);
  failures += check(conv_yz, "MechanicsCell::solve converged on 2-phase laminate (yz)");
  failures += gold::check("p5.laminate_C_yzyz", cell.meanStress(5),
                          cstar_yz_exact, 1e-8);

  // Homogeneous-tangent MultiMaterialMgisLaw inside MechanicsCell::solveNewton()
  std::vector<MgisPhaseSpec> homo_specs(2);
  homo_specs[0] = specs[0];
  homo_specs[1] = specs[0];
  homo_specs[1].phase_id = 1;
  MultiMaterialMgisLaw homo_rve(nx, ny, nz, phase_ids, homo_specs, 1.0);
  MechanicsCell newton_cell(grid, Runtime::mpiComm(), homo_rve,
                            GreenOperatorKind::WillotHEX1, lam0, mu0);
  newton_cell.setAppliedStrain({1.0, 0.0, 0.0, 0.0, 0.0, 0.0});
  newton_cell.strain(0).host(3, 5, 0) += 0.1;  // noisy start
  const bool conv_newton = newton_cell.solveNewton(20, 1e-10);
  failures += check(conv_newton, "MechanicsCell::solveNewton converged with MultiMaterialMgisLaw");
  failures += gold::check("p5.newton_C_xxxx", newton_cell.meanStress(0), m0, 1e-10);

  return failures;
}

/**
 * \brief MPI distributed test: parallel HDF5 save/load and 0-voxel phase handling.
 * \param paths Compiled behaviour library paths.
 * \return Failure count (0 on pass).
 */
int testMpiDistributed(const BehaviourPaths& paths) {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);
  if (rank == 0) {
    std::printf("\n=== MPI Test (np=%d): Parallel Checkpoint & MultiMaterial ===\n",
                np);
  }
  int failures = 0;

  // A single bad offset must be refused collectively before file access.
  // A regular file as parent makes a missed preflight fail without a write.
  {
    constexpr int width = 4, rows = 3;
    MgisLaw slab(width, rows, 1, paths.j2, "J2", MgisHypothesis::Tridimensional,
                 1.0, {}, 293.15);
    SpectralGrid grid(width, rows * np, 1, 1.0, 1.0, 1.0, 0, rows * rank, 0);
    auto invalid = grid;
    if (rank == 0) invalid.ox0 = std::numeric_limits<int>::max();
    const std::string path = "/tmp/test_phase3_mgis_2d.h5";
    slab.saveState(path, grid, Runtime::mpiComm());
    Field<double> seed("seed", width, rows, 1);
    std::fill_n(seed.data(), width * rows, 0.02 + rank);
    slab.setInternalStateVariable("EquivalentPlasticStrain", seed, 0, true);
    auto negative = grid;
    if (rank == 0) negative.ox0 = -1;
    failures += expectRefusal("overwrite refusal", "rank 0:", [&] {
      slab.saveState(path, negative, Runtime::mpiComm());
    });
    const std::string bad_path = path + "/invalid";
    failures += expectRefusal(
        "save offset overflow", "local slab does not fit", [&] {
          slab.saveState(bad_path, invalid, Runtime::mpiComm());
        });
    failures += expectRefusal(
        "load offset overflow", "local slab does not fit", [&] {
          slab.loadState(bad_path, invalid, Runtime::mpiComm());
        });
    slab.loadState(path, grid, Runtime::mpiComm());
    const auto previous =
        slab.internalStateVariable("EquivalentPlasticStrain", 0, true);
    failures += check(previous.host(0, 0) == 0.0, "previous checkpoint intact");
    slab.setInternalStateVariable("EquivalentPlasticStrain", seed, 0, true);
    slab.saveState(path, grid, Runtime::mpiComm());
    MgisLaw retry(width, rows, 1, paths.j2, "J2", MgisHypothesis::Tridimensional,
                  1.0, {}, 293.15);
    retry.loadState(path, grid, Runtime::mpiComm());
    const auto saved =
        retry.internalStateVariable("EquivalentPlasticStrain", 0, true);
    failures += check(saved.host(0, 0) == seed.host(0, 0), "retry saved new state");
    if (rank == 0) std::filesystem::remove(path);
  }

  constexpr int nx = 8, ny = 8, nz = 4;
  alouette::HeffteBackendR2C fft(nx, ny, nz, Runtime::mpiComm());
  const auto low = fft.inboxLow();
  const auto high = fft.inboxHigh();
  const int lnx = high[0] - low[0] + 1;
  const int lny = high[1] - low[1] + 1;
  const int lnz = high[2] - low[2] + 1;
  SpectralGrid grid(nx, ny, nz, 1.0, 1.0, 1.0, low[0], low[1], low[2]);

  MgisLaw law(lnx, lny, lnz, paths.j2, "J2", MgisHypothesis::Tridimensional, 1.0,
              {}, 293.15);
  auto eps = makeZeroComponents("eps", 6, lnx, lny, lnz);
  auto sig = makeZeroComponents("sig", 6, lnx, lny, lnz);
  for (int k = 0; k < lnz; ++k) {
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        eps[0].host(i, j, k) =
            0.015 + 0.001 * static_cast<double>(low[0] + i);
      }
    }
  }
  law.stress(eps, sig);
  law.commit();

  const std::string ckpt = "/tmp/test_phase3_mgis_mpi_state.h5";
  law.saveState(ckpt, grid, Runtime::mpiComm());

  MgisLaw restored(lnx, lny, lnz, paths.j2, "J2",
                   MgisHypothesis::Tridimensional, 0.25, {}, 293.15);
  restored.loadState(ckpt, grid, Runtime::mpiComm());

  for (int k = 0; k < lnz; ++k)
    for (int j = 0; j < lny; ++j)
      for (int i = 0; i < lnx; ++i) eps[0].host(i, j, k) += 0.004;

  auto sig_ref = makeZeroComponents("sref", 6, lnx, lny, lnz);
  auto sig_res = makeZeroComponents("sres", 6, lnx, lny, lnz);
  law.stress(eps, sig_ref);
  restored.stress(eps, sig_res);

  double local_max = 0.0;
  for (int c = 0; c < 6; ++c) {
    for (int k = 0; k < lnz; ++k)
      for (int j = 0; j < lny; ++j)
        for (int i = 0; i < lnx; ++i)
          local_max = std::max(
              local_max,
              std::abs(sig_ref[c].host(i, j, k) - sig_res[c].host(i, j, k)));
  }
  double global_max = 0.0;
  MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  failures += check(global_max < 1e-12, "MPI parallel HDF5 state restart exact");

  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    std::filesystem::remove(ckpt);
  }

  // MultiMaterialMgisLaw where phase 1 exists ONLY in global z >= nz/2
  // (so at np=2, rank 0 has 0 voxels of phase 1 and rank 1 has 0 voxels of phase 0).
  Field<double> pids("phase_ids", lnx, lny, lnz);
  for (int k = 0; k < lnz; ++k) {
    const int gk = low[2] + k;
    const double pid = (gk < nz / 2) ? 0.0 : 1.0;
    for (int j = 0; j < lny; ++j)
      for (int i = 0; i < lnx; ++i) pids.host(i, j, k) = pid;
  }
  std::vector<MgisPhaseSpec> specs(2);
  specs[0].phase_id = 0;
  specs[0].library_path = paths.elasticity;
  specs[0].behaviour_name = "Elasticity";
  specs[0].material_properties.emplace(
      "YoungModulus", makeConstField("YoungModulus", lnx, lny, lnz, 100.0));
  specs[0].material_properties.emplace(
      "PoissonRatio", makeConstField("PoissonRatio", lnx, lny, lnz, 0.25));
  specs[1].phase_id = 1;
  specs[1].library_path = paths.elasticity;
  specs[1].behaviour_name = "Elasticity";
  specs[1].material_properties.emplace(
      "YoungModulus", makeConstField("YoungModulus", lnx, lny, lnz, 200.0));
  specs[1].material_properties.emplace(
      "PoissonRatio", makeConstField("PoissonRatio", lnx, lny, lnz, 0.25));

  MultiMaterialMgisLaw dist_rve(lnx, lny, lnz, pids, specs, 1.0);
  MechanicsCell dist_cell(grid, Runtime::mpiComm(), dist_rve,
                          GreenOperatorKind::WillotHEX1, 60.0, 60.0);
  dist_cell.setAppliedStrain({1.0, 0.0, 0.0, 0.0, 0.0, 0.0});
  const bool dist_conv = dist_cell.solve(500, 1e-10);
  failures += check(dist_conv, "Distributed MultiMaterialMgisLaw converged");

  int global_failures = 0;
  MPI_Allreduce(&failures, &global_failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  return global_failures;
}

}  // namespace

/**
 * \brief Test runner entry point for Phase 3 MGIS checks.
 * \param argc Argument count.
 * \param argv Argument vector: `<serial|mpi> <Elasticity.so> <J2.so> <OrthotropicElasticity.so> <ThermalElasticity.so> <NeoHookean.so>`.
 * \return 0 on pass, 1 on test failure, 2 on invalid CLI usage.
 */
int main(int argc, char** argv) {
  Runtime::init(argc, argv);
  struct RuntimeGuard {
    ~RuntimeGuard() { Runtime::finalize(); }
  } guard;
  if (argc < 7) {
    std::fprintf(
        stderr,
        "Usage: %s <serial|mpi> <Elasticity.so> <J2.so> "
        "<OrthotropicElasticity.so> <ThermalElasticity.so> <NeoHookean.so>\n",
        argv[0]);
    return 2;
  }
  const std::string mode = argv[1];
  const BehaviourPaths paths{argv[2], argv[3], argv[4], argv[5], argv[6]};

  int failures = 0;
  if (mode == "serial") {
    failures += testPerVoxelTemperatureAndEsv(paths);
    failures += testIsvAndHdf5Checkpoint(paths);
    failures += testPolycrystalRotations(paths);
    failures += testFiniteStrain(paths);
    failures += testMultimaterialRve(paths);
  } else if (mode == "mpi") {
    failures += testMpiDistributed(paths);
  } else {
    std::fprintf(stderr, "Unknown mode '%s'\n", mode.c_str());
    return 2;
  }

  if (failures == 0) {
    std::printf("\nPASS: test_phase3_mgis (%s)\n", mode.c_str());
  }
  return failures == 0 ? 0 : 1;
}
