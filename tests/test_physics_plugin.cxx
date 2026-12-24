// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_physics_plugin.cxx
 * \brief Wave 1 checks for makePhysics, loadPhysics, and opt-in JIT cache.
 * \author Tommaso Barani
 */

#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/models/PhysicsIdentity.h"
#include "alouette/physics/PhysicsPlugin.h"

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

/// \cond
#ifndef ALOUETTE_TEST_PLUGIN_PATH
#define ALOUETTE_TEST_PLUGIN_PATH ""
#endif
/// \endcond

namespace {

void require(bool condition, const std::string& msg) {
  if (!condition) {
    throw std::runtime_error("test_physics_plugin failed: " + msg);
  }
}

void requireClose(double a, double b, double tol, const std::string& msg) {
  if (!(std::fabs(a - b) <= tol)) {
    throw std::runtime_error("test_physics_plugin mismatch in " + msg +
                             ": got " + std::to_string(a) + ", expected " +
                             std::to_string(b));
  }
}

void testMakePhysics() {
  auto m = alouette::makePhysics("spinodal_ch");
  require(m != nullptr && m->name() == "spinodal_ch", "built-in makePhysics");

  bool threw = false;
  try {
    (void)alouette::makePhysics("spinodal_ch", alouette::Parameters{{"M", 2.0}});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "legacy v1 rejects runtime parameter override");
}

void testLoadPlugin() {
  const std::string plugin_path = ALOUETTE_TEST_PLUGIN_PATH;
  require(!plugin_path.empty(), "ALOUETTE_TEST_PLUGIN_PATH must be set");
  auto m1 = alouette::loadPhysics(plugin_path, "thermal_phase_field");
  require(m1 != nullptr && m1->name() == "thermal_phase_field", "loadPhysics name");

  auto m2 = alouette::loadPhysics(
      plugin_path, "thermal_phase_field",
      alouette::Parameters{{"kappa", 0.09}, {"S", 0.4}});
  requireClose(m2->gradientCoeff(0), 0.09, 1e-15, "plugin override kappa");
  requireClose(m2->stabilization(0), 0.4, 1e-15, "plugin override S");
  require(alouette::physicsFingerprint(m1->physicsDefinition()) !=
              alouette::physicsFingerprint(m2->physicsDefinition()),
          "plugin fingerprint changes with runtime parameter");
}

void testJitCacheKeyAndCompile(int rank, int size) {
  const std::string spec_a = R"json({
    "schemaVersion": 2,
    "name": "jit_probe",
    "parameters": { "W": 1.0, "kappa": 0.02, "L": 1.0 },
    "variables": [
      { "name": "phi", "kind": "nonconserved", "mobility": "L", "kappa": "kappa", "stabilization": 0.0 }
    ],
    "helmholtz": "W * g(phi)"
  })json";
  const std::string spec_b = R"json({
    "schemaVersion": 2,
    "name": "jit_probe",
    "parameters": { "W": 5.0, "kappa": 0.08, "L": 2.0 },
    "variables": [
      { "name": "phi", "kind": "nonconserved", "mobility": "L", "kappa": "kappa", "stabilization": 0.0 }
    ],
    "helmholtz": "W * g(phi)"
  })json";
  const std::string ka = alouette::computePhysicsCacheKey(spec_a, "test-abi");
  const std::string kb = alouette::computePhysicsCacheKey(spec_b, "test-abi");
  require(ka.size() == 32 && ka == kb,
          "cache key ignores runtime parameter values");

  const std::filesystem::path tmp_cache =
      std::filesystem::temp_directory_path() / "alouette_test_jit_cache";
  if (rank == 0) {
    std::error_code ec;
    std::filesystem::remove_all(tmp_cache, ec);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  alouette::JitCompileOptions opts;
  opts.cache_dir = tmp_cache.string();
  auto m1 = alouette::compilePhysics(
      spec_a, alouette::Parameters{{"kappa", 0.05}},
      alouette::Runtime::mpiComm(), opts);
  require(m1 != nullptr && m1->name() == "jit_probe", "jit compile first");
  requireClose(m1->gradientCoeff(0), 0.05, 1e-15, "jit override kappa");

  // Second call with different parameter values hits the cache!
  auto m2 = alouette::compilePhysics(
      spec_b, alouette::Parameters{{"kappa", 0.12}},
      alouette::Runtime::mpiComm(), opts);
  require(m2 != nullptr, "jit compile cache hit");
  requireClose(m2->gradientCoeff(0), 0.12, 1e-15, "jit cached override kappa");

  // Collective refusal on invalid spec on rank 1 (or single rank).
  bool threw = false;
  try {
    const std::string bad = (size == 1 || rank == 1) ? "{bad json" : spec_a;
    (void)alouette::compilePhysics(bad, {}, alouette::Runtime::mpiComm(), opts);
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw, "jit collective failure throws on all ranks");

  // Destroy models before removing the temporary plugin cache directory.
  m2.reset();
  m1.reset();
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    std::error_code ec;
    std::filesystem::remove_all(tmp_cache, ec);
  }
}

}  // namespace

/**
 * \brief Entry point for Wave 1 PhysicsPlugin tests.
 * \param argc Argument count forwarded to Runtime::init.
 * \param argv Argument vector forwarded to Runtime::init.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  int rc = 0;
  try {
    testMakePhysics();
    testLoadPlugin();
    testJitCacheKeyAndCompile(rank, size);
    if (rank == 0) {
      std::printf("PASS: test_physics_plugin (ranks=%d)\n", size);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL (rank %d): %s\n", rank, e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
