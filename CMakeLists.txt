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

# zlib: the PNG reader's deflate primitive (io/png.cxx). Not an image
# library -- PNG mandates a zlib stream, and libhdf5.so already loads
# libz.so.1 dynamically (measured), so this adds no new library to the
# process. The view's libz is zlib-ng in compat mode (compatible API and
# symbols, measured); CMAKE_PREFIX_PATH ordering resolves it inside the view
# (the system /usr/include/zlib.h also exists and must not win).
find_package(ZLIB REQUIRED)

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
#
# Development.Module is the M8 addition: pybind11 compiles against the
# interpreter's headers, so the component is found in the SAME call (a
# second find_package(Python3) would reset the found-component set), and
# pybind11's own tools resolve their Python from these artifacts.
#
# In the spack-env context, FindPython3 resolves the include dir via
# `python3.14-config --prefix`, which returns the concretized spec's
# internal prefix (e.g. .../spack/opt/.../python-3.14.5-.../), not the
# view. The actual headers and lib live in the view. Force the view
# paths as cache variables so pybind11_new_tools (which links the
# Python development library) finds them.
set(Python3_INCLUDE_DIRS
  "${CMAKE_CURRENT_SOURCE_DIR}/.spack-env/view/include/python3.14"
  CACHE PATH "Python3 include directory (view)" FORCE)
set(Python3_LIBRARY
  "${CMAKE_CURRENT_SOURCE_DIR}/.spack-env/view/lib/libpython3.14.so"
  CACHE FILEPATH "Python3 library (view)" FORCE)
find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)

# Python bindings (M8) -------------------------------------------------------
# The option is ON by default (a checkout inside the spack env builds the
# module), with explicit degrade semantics -- the pair is the gate:
#   * option ON  + pybind11 absent -> FATAL_ERROR. Never a silent skip: a
#     binding that was not built must not be able to masquerade as passing.
#   * option OFF -> src/python is not processed and no m8.* entry is
#     registered, so a C++-only checkout stays green.
option(ALOUETTE_BUILD_PYTHON "Build the Python bindings" ON)

if(ALOUETTE_BUILD_PYTHON)
  # pybind11 from the spack env: the view exposes it under the standard
  # pybind11Config.cmake path. The version pairing (3.x for Python 3.14)
  # was measured in M8.0 -- see docs/DESIGN_M8_PYTHON.md sec 1.
  find_package(pybind11 CONFIG QUIET)
  if(NOT pybind11_FOUND)
    message(FATAL_ERROR
      "ALOUETTE_BUILD_PYTHON is ON but pybind11 was not found. "
      "Activate the spack env (`spack env activate -d . --sh`) and "
      "source /tmp/alouette_env.sh with CMAKE_PREFIX_PATH set to the "
      ".spack-env/view. The binding depends on py-pybind11@3.")
  endif()
endif()

# Whether the Python module target is actually built. tests/CMakeLists.txt
# reads this to register (or not) the m8.* entries, so "build the module" and
# "gate the module" cannot drift apart.
if(ALOUETTE_BUILD_PYTHON AND pybind11_FOUND)
  set(ALOUETTE_HAS_PYTHON TRUE)
else()
  set(ALOUETTE_HAS_PYTHON FALSE)
endif()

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

# The Python module. Optional: when the option is OFF (or pybind11 was absent,
# which is already a hard error when the option is ON) the directory is not
# processed at all.
if(ALOUETTE_BUILD_PYTHON AND pybind11_FOUND)
  add_subdirectory(src/python)
endif()

# The default suite run: the two-phase strategy (measured ~2x on this
# 4-physical-core box, and the only safe way to use ctest's own -j here).
# Phase 1 runs the serial bulk 4-at-a-time -- ctest's parallelism, not
# mpirun's; every test stays single-threaded (OMP_NUM_THREADS=1 is baked
# in, the house rule). Phase 2 runs the `mpi`-labelled entries
# sequentially, because concurrent mpirun launches exhaust OpenMPI's slot
# count (a second np=4 launch FAILS, it does not merely slow down) and the
# wall-time gate m2.strong_scale needs a quiet machine. The label contract
# lives in tests/CMakeLists.txt: every entry that involves MPI ranks at any
# point carries LABELS mpi -- adding an MPI test means adding the label.
add_custom_target(run-ctest
  COMMAND ${CMAKE_COMMAND} -E env OMP_NUM_THREADS=1
          ${CMAKE_CTEST_COMMAND} -j4 -LE mpi --output-on-failure
  COMMAND ${CMAKE_COMMAND} -E env OMP_NUM_THREADS=1
          ${CMAKE_CTEST_COMMAND} -L mpi --output-on-failure
  USES_TERMINAL)
