# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
cmake_minimum_required(VERSION 3.22)
project(alouette
  VERSION 0.1.0
  LANGUAGES CXX
  DESCRIPTION "Fourier-spectral phase-field + homogenization solver")

# C++20 (MGIS 3 requires it; everyone else is happy with it)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Position-independent code (heFFTe/Kokkos/MPI want this)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Emit build/compile_commands.json for clangd / editor tooling.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Warnings. These were absent until the code audit; turning them on immediately
# found a malformed printf format ("2%)") and several unused-parameter
# overrides. Kept as warnings, not errors, so a new compiler cannot block a
# build on a style change -- but the build is expected to be clean.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra)
endif()

# Find packages ---------------------------------------------------------------
# Kokkos and heFFTe are provided by the spack env. After
#   spack env activate alouette && spack install
# the env's view exposes KokkosConfig.cmake and HeffteConfig.cmake.
find_package(Kokkos 4 REQUIRED)

# heFFTe installs `HeffteConfig.cmake` (capital H) and exports the imported
# target `Heffte::Heffte` (which pulls in the FFTW backend and MPI).
find_package(Heffte 2.4 REQUIRED)

# MPI is a transitive dep of heffte; surface it explicitly.
find_package(MPI REQUIRED)

# JSON for runtime input
find_package(nlohmann_json 3 REQUIRED)

# HDF5 (parallel) for checkpoints. The spack build is +mpi, and it ships no
# CMake config in the view, so CMake's own FindHDF5 locates it.
set(HDF5_PREFER_PARALLEL TRUE)
find_package(HDF5 REQUIRED COMPONENTS C)

# Local CMake modules (AlouetteCodegen.cmake)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")

# Testing must be enabled before the subdirectories register their tests.
include(CTest)
enable_testing()

# Codegen --------------------------------------------------------------------
# tools/codegen_free_energy.py reads free_energies/*.json and emits
# generated/free_energy_<name>.{h,cpp} into the build dir. The script
# must be runnable at build time: it uses the spack-provided py-sympy
# from the env.
find_package(Python3 COMPONENTS Interpreter REQUIRED)

# Subdirectories -------------------------------------------------------------
add_subdirectory(src)
add_subdirectory(tests)

# Benchmark cases reproduced from external codes for cross-validation.
# Built by default (they are small), but registered as ctest tests only for the
# ones that are cheap enough; the rest are run by hand via benchmarks/README.md.
add_subdirectory(benchmarks)

# Runnable examples, one directory each with a README.md; examples/README.md is
# the index and explains the common skeleton. Built by default so they cannot
# rot, but NOT registered as ctest tests: they are user-facing documentation
# that prints, not gates. The gated equivalents live in tests/.
add_subdirectory(examples)

# Convenience target
add_custom_target(run-ctest
  COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
  USES_TERMINAL)
