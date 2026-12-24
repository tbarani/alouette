// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file BuildInfo.cxx
 * \brief Embedded build snapshot and configured toolchain information.
 * \author Tommaso Barani
 */
#include "alouette/core/BuildInfo.h"
#include "alouette/core/Execution.h"
#include "BuildStamp.h"

#include <nlohmann/json.hpp>

namespace alouette {
std::string buildInfoJson() {
  return nlohmann::json{
      {"schemaVersion", 1}, {"project_version", build_stamp::version},
      {"source", {{"revision", build_stamp::revision},
          {"tracked_dirty", build_stamp::git_available ?
              nlohmann::json(build_stamp::tracked_dirty) : nlohmann::json(nullptr)},
          {"snapshot", "build_time_git_tracked_files_only"},
          {"untracked_files_recorded", false}}},
      {"compiler", {{"id", build_stamp::compiler_id},
          {"version", build_stamp::compiler_version}}},
      {"configuration", ALOUETTE_BUILD_CONFIGURATION},
      {"cmake_version", build_stamp::cmake_version},
      {"configured_dependencies", {{"kokkos", build_stamp::kokkos_version},
          {"heffte", build_stamp::heffte_version}, {"hdf5", build_stamp::hdf5_version}}},
      {"features", {{"mgis", build_stamp::mgis},
          {"cudaExecution", cudaExecutionCompiled()},
          {"python_bindings_requested", build_stamp::python}}},
      {"fft", {{"direct_backend", build_stamp::host_fft_backend},
          {"fftw_allowed", build_stamp::allow_fftw},
          {"periodic_backend",
              build_stamp::heffte_has_fftw ? "heffte-fftw" : "heffte-stock"},
          {"heffte_avx", build_stamp::heffte_has_avx},
          {"heffte_avx512", build_stamp::heffte_has_avx512}}},
      {"binary_digest", nullptr}, {"reproducible_build_certified", false}}.dump();
}
}  // namespace alouette
