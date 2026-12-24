// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PhysicsPlugin.h
 * \brief Dynamic physics plugin registry, loader, and opt-in cached JIT compiler.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Parameters.h"
#include "alouette/models/Model.h"

#include <memory>
#include <string>
#include <vector>

/**
 * \brief ABI version required for dynamically loaded physics plugins.
 */
#define ALOUETTE_PHYSICS_PLUGIN_ABI 1

namespace alouette {

/**
 * \brief Factory function signature for instantiating a parameterized Model.
 * \param params Runtime parameter overrides.
 * \return Newly constructed Model instance.
 */
using PhysicsFactoryFn = std::unique_ptr<Model> (*)(const Parameters&);

/**
 * \brief Options controlling opt-in runtime JIT compilation of a physics spec.
 *
 * Any field left empty falls back to the corresponding compile-time default
 * macro (`ALOUETTE_JIT_PYTHON`, `ALOUETTE_JIT_CODEGEN_SCRIPT`,
 * `ALOUETTE_JIT_CXX`, `ALOUETTE_JIT_INCLUDE_DIR`) or
 * `physicsPluginCacheDir()`.
 */
struct JitCompileOptions {
  /// Path to Python interpreter used to run the code generator.
  std::string codegen_python;
  /// Path to `codegen_physics.py`.
  std::string codegen_script;
  /// C++20 compiler executable used to build the shared plugin library.
  std::string cxx_compiler;
  /// Public include directory providing `alouette/models/Model.h`.
  std::string include_dir;
  /// Directory storing cached `<key>.so` plugin libraries.
  std::string cache_dir;
};

/**
 * \brief Register a named physics model factory in the process-wide registry.
 * \param name Non-empty unique physics name.
 * \param factory Non-null factory function constructing the model.
 * \throws std::invalid_argument If `name` is empty or `factory` is null.
 */
void registerPhysics(const std::string& name, PhysicsFactoryFn factory);

/**
 * \brief Return all available physics names (registered and built-in), sorted.
 * \return Sorted list of unique physics names.
 */
std::vector<std::string> registeredPhysicsNames();

/**
 * \brief Construct a physics model by name with optional parameter overrides.
 *
 * Checks the process-wide factory registry first; if absent, falls back to the
 * legacy generated free-energy registry (`alouette::generated::makeModel`).
 * Legacy generated models do not accept non-empty `overrides`.
 *
 * \param name Physics name to instantiate.
 * \param overrides Optional runtime parameter overrides.
 * \return Newly constructed Model instance.
 * \throws std::invalid_argument If `name` is unknown, or if non-empty
 *         `overrides` are supplied for a legacy generated model.
 * \throws std::runtime_error If a registered factory returns null.
 */
std::unique_ptr<Model> makePhysics(const std::string& name,
                                    const Parameters& overrides = {});

/**
 * \brief Load a compiled physics plugin shared library via `dlopen`.
 *
 * Verifies the four required C entry points:
 * `alouettePhysicsPluginAbi`, `alouettePhysicsPluginName`,
 * `alouettePhysicsCreate`, and `alouettePhysicsDestroy`.
 * The returned wrapper keeps the shared library alive until after
 * `alouettePhysicsDestroy` has completed, preventing unloaded vtable calls.
 *
 * \param library_path Filesystem path to the plugin `.so` library.
 * \param expected_name If non-empty, must match `alouettePhysicsPluginName()`.
 * \param overrides Runtime parameter overrides serialized to JSON for creation.
 * \return Owned Model wrapper keeping the plugin library loaded for its lifetime.
 * \throws std::runtime_error If opening the library, resolving symbols,
 *         verifying ABI/name, or instantiating the model fails.
 */
std::unique_ptr<Model> loadPhysics(const std::string& library_path,
                                    const std::string& expected_name = {},
                                    const Parameters& overrides = {});

/**
 * \brief Resolve the default directory for cached JIT physics plugins.
 *
 * Uses `$ALOUETTE_CACHE_DIR/plugins` when `ALOUETTE_CACHE_DIR` is set and
 * non-empty; otherwise `$HOME/.cache/alouette/plugins`; otherwise a temporary
 * directory fallback.
 *
 * \return Filesystem path to the plugin cache directory.
 */
std::string physicsPluginCacheDir();

/**
 * \brief Compute a deterministic cache key for a JSON physics specification.
 *
 * Hashes the canonicalized JSON AST (preserving parameter names, types, and
 * structure while excluding numeric values inside the top-level `"parameters"`
 * object so parameter-only changes hit the cache), together with
 * `ALOUETTE_PHYSICS_PLUGIN_ABI` and the ABI/compiler stamp.
 *
 * \param json_spec Physics specification JSON object string.
 * \param abi_stamp Optional compiler/architecture stamp; empty selects the
 *        compile-time default stamp.
 * \return 32-character lowercase hexadecimal cache key.
 * \throws std::invalid_argument If `json_spec` is invalid JSON or not an object.
 */
std::string computePhysicsCacheKey(const std::string& json_spec,
                                      const std::string& abi_stamp = {});

/**
 * \brief Opt-in cached JIT compilation and loading of a JSON physics spec.
 *
 * When `mpi_comm` is non-null, ONLY rank 0 checks/populates the cache, invokes
 * the code generator and compiler via `posix_spawnp` (no shell), atomically
 * renames the resulting `.so` into the cache, and removes temporary files.
 * Success or failure is reduced collectively via `core::collectiveFailure`
 * before all ranks load the cached library with `loadPhysics()`.
 *
 * \param json_spec Physics specification JSON object string.
 * \param overrides Runtime parameter overrides passed to `loadPhysics()`.
 * \param mpi_comm Optional opaque `MPI_Comm` pointer (`nullptr` for serial).
 * \param options Optional toolchain and cache directory overrides.
 * \return Loaded Model instance backed by the cached plugin library.
 * \throws std::invalid_argument If `json_spec` is malformed or not an object.
 * \throws std::runtime_error If required tools are missing, code generation or
 *         compilation fails, cache publication fails, or loading fails.
 */
std::unique_ptr<Model> compilePhysics(const std::string& json_spec,
                                       const Parameters& overrides = {},
                                       void* mpi_comm = nullptr,
                                       const JitCompileOptions& options = {});

}  // namespace alouette
