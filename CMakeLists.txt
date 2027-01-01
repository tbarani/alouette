# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
cmake_minimum_required(VERSION 3.22)
# C is enabled for HDF5 discovery: FindHDF5 locates the C library (HDF5's
# canonical API) and `COMPONENTS C` below is only coherent when the C
# language is enabled. No C sources are compiled by this project.
project(alouette
  VERSION 0.1.0
  LANGUAGES C CXX
  DESCRIPTION "Fourier-spectral phase-field + homogenization solver")

# Refuse this unsupported capability combination before dependency discovery:
# otherwise a missing MGIS installation hides the actionable integration error.
option(ALOUETTE_WITH_GPU
       "Build the GPU execution path (CUDA/HIP/SYCL via Kokkos)" OFF)
option(ALOUETTE_WITH_MGIS
       "Build the MFront/MGIS constitutive interface (materials/) and its gates" OFF)
if(ALOUETTE_WITH_GPU AND ALOUETTE_WITH_MGIS)
  message(FATAL_ERROR
    "ALOUETTE_WITH_GPU=ON with ALOUETTE_WITH_MGIS=ON is not supported. "
    "Use separate GPU and host MGIS build directories; CUDA/MGIS integration "
    "has not been qualified.")
endif()

# Host FFT backend selector (FFTW3-removal plan PR 2; default flipped to
# POCKETFFT by the PR 3 go/no-go of 2026-12-24, "middle rule": PocketFFT direct
# + heFFTe keeps its own FFTW backend). Two INDEPENDENT controls:
#   * ALOUETTE_HOST_FFT_BACKEND picks the backend of the DIRECT host transforms
#     (RealLineTransform in fft/RealTransform.cxx and BatchedR2C<HostExec> in
#     fft/BatchedR2C.cxx). It says nothing about heFFTe's own CPU backend,
#     which keeps whatever the resolved heFFTe was built with (FFTW in the
#     reference spack env). Default POCKETFFT: measured 2-6x faster line
#     transforms and ~2000x cheaper plan construction than FFTW with
#     roundoff-only drift (docs/THEORY_FFT.md §6); FFTW remains one configure
#     flag away (-DALOUETTE_HOST_FFT_BACKEND=FFTW).
#   * ALOUETTE_ALLOW_FFTW is THE user-facing "build with FFTW or not" switch
#     (opt-in-FFTW3 plan, 2026-12-24). OFF (default, licensing-clean builds):
#     hard no-FFTW -- the direct backend must be POCKETFFT and the resolved
#     heFFTe must be built ~fftw, else configure fails with the opt-in
#     instructions. ON: FFTW3 may be linked -- the direct backend follows
#     ALOUETTE_HOST_FFT_BACKEND and the periodic path follows the resolved
#     heFFTe (fftw or stock, both qualified). Pair the default with a no-FFTW
#     spack env (e.g. alouette-nofftw: heffte ~fftw +avx +avx512); opt in with
#     -DALOUETTE_ALLOW_FFTW=ON against a +fftw env. Existing build trees keep
#     their cached value across the default change. ALOUETTE_REQUIRE_NO_FFTW
#     survives as a deprecated alias of OFF.
set(ALOUETTE_HOST_FFT_BACKEND "POCKETFFT" CACHE STRING
    "Backend for local Host FFTs (RealLineTransform and BatchedR2C<HostExec>): FFTW or POCKETFFT")
set_property(CACHE ALOUETTE_HOST_FFT_BACKEND PROPERTY STRINGS FFTW POCKETFFT)
set(_alouette_valid_host_fft_backends FFTW POCKETFFT)
if(NOT ALOUETTE_HOST_FFT_BACKEND IN_LIST _alouette_valid_host_fft_backends)
  message(FATAL_ERROR
    "Invalid ALOUETTE_HOST_FFT_BACKEND='${ALOUETTE_HOST_FFT_BACKEND}'. "
    "Expected FFTW or POCKETFFT.")
endif()
option(ALOUETTE_ALLOW_FFTW
       "Allow linking FFTW3 (direct backend opt-in and/or heFFTe+fftw periodic path). OFF (default) enforces a fully FFTW-free build; ON opts in" OFF)
option(ALOUETTE_REQUIRE_NO_FFTW
       "Deprecated alias of ALOUETTE_ALLOW_FFTW=OFF" OFF)
if(NOT ALOUETTE_ALLOW_FFTW OR ALOUETTE_REQUIRE_NO_FFTW)
  set(_alouette_no_fftw ON)
  set(ALOUETTE_FFTW_PERMITTED OFF)
else()
  set(_alouette_no_fftw OFF)
  set(ALOUETTE_FFTW_PERMITTED ON)
endif()
if(ALOUETTE_HOST_FFT_BACKEND STREQUAL "FFTW")
  set(ALOUETTE_WITH_FFTW TRUE)
else()
  set(ALOUETTE_WITH_FFTW FALSE)
endif()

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

# The authoritative FFTW-state query for the RESOLVED heFFTe, verified against
# the installed HeffteConfig.cmake of heFFTe 2.4.1: that file sets
# Heffte_FFTW_FOUND to "ON"/"OFF" and creates the Heffte::FFTW imported target
# exactly when heFFTe was built with FFTW (Gate 0 of the FFTW3-removal plan).
# This is a property of the heFFTe installation, independent of
# ALOUETTE_HOST_FFT_BACKEND.
if(Heffte_FFTW_FOUND)
  set(ALOUETTE_HEFFTE_HAS_FFTW ON)
else()
  set(ALOUETTE_HEFFTE_HAS_FFTW OFF)
endif()

# No-FFTW enforcement (ALOUETTE_ALLOW_FFTW=OFF, or its deprecated alias
# ALOUETTE_REQUIRE_NO_FFTW=ON): refuse any configuration that still carries
# FFTW, whether directly (this project's own transforms) or transitively
# (heFFTe's CPU backend).
if(_alouette_no_fftw)
  if(ALOUETTE_WITH_FFTW)
    message(FATAL_ERROR
      "ALOUETTE_ALLOW_FFTW is OFF (the default) but ALOUETTE_HOST_FFT_BACKEND="
      "FFTW. Select ALOUETTE_HOST_FFT_BACKEND=POCKETFFT (the default), or opt "
      "in to FFTW with -DALOUETTE_ALLOW_FFTW=ON.")
  endif()
  if(ALOUETTE_HEFFTE_HAS_FFTW)
    message(FATAL_ERROR
      "ALOUETTE_ALLOW_FFTW is OFF (the default) but the resolved heFFTe was "
      "built with FFTW (Heffte_FFTW_FOUND=ON). Either point "
      "Heffte_DIR/CMAKE_PREFIX_PATH at a heFFTe built ~fftw (e.g. the "
      "alouette-nofftw spack env: heffte ~fftw +avx +avx512), or opt in to "
      "FFTW with -DALOUETTE_ALLOW_FFTW=ON.")
  endif()
endif()

# FFT provenance for the build stamp: the stock backend's ISA state rides on
# Heffte::Heffte's PUBLIC INTERFACE_COMPILE_OPTIONS (-mfma -mavx, plus
# -mavx512f -mavx512dq when heFFTe was built with Heffte_ENABLE_AVX512).
get_target_property(_alouette_heffte_iface_opts Heffte::Heffte INTERFACE_COMPILE_OPTIONS)
set(ALOUETTE_HEFFTE_HAS_AVX OFF)
set(ALOUETTE_HEFFTE_HAS_AVX512 OFF)
if(_alouette_heffte_iface_opts)
  string(REPLACE ";" " " _alouette_heffte_iface_opts_str "${_alouette_heffte_iface_opts}")
  if(_alouette_heffte_iface_opts_str MATCHES "(^| )-mavx512f( |$)")
    set(ALOUETTE_HEFFTE_HAS_AVX512 ON)
    set(ALOUETTE_HEFFTE_HAS_AVX ON)
  elseif(_alouette_heffte_iface_opts_str MATCHES "(^| )-mavx( |$)")
    set(ALOUETTE_HEFFTE_HAS_AVX ON)
  endif()
endif()
unset(_alouette_heffte_iface_opts)
unset(_alouette_heffte_iface_opts_str)

# MPI is a transitive dep of heffte; surface it explicitly.
find_package(MPI REQUIRED)

# JSON for runtime input
find_package(nlohmann_json 3 REQUIRED)

# HDF5 (parallel) for checkpoints. The spack build is +mpi, and it ships no
# CMake config in the view, so CMake's own FindHDF5 locates it. The C
# component is the one requested (C is enabled in project() for exactly
# this), which keeps the discovery coherent: requesting COMPONENTS C while
# enabling only CXX made the component set and the enabled languages
# disagree (audit F12). HDF5_PREFER_PARALLEL steers the search; the
# checkpoint's `H5Pset_fapl_mpio` calls make a parallel build REQUIRED, so
# a serial result is a hard error rather than a silent link.
set(HDF5_PREFER_PARALLEL TRUE)
find_package(HDF5 REQUIRED COMPONENTS C)
if(NOT HDF5_IS_PARALLEL)
  message(FATAL_ERROR
    "checkpoint/restart needs a PARALLEL HDF5 (H5Pset_fapl_mpio); "
    "found a serial build at ${HDF5_LIBRARIES}")
endif()

# zlib: the PNG reader's deflate primitive (io/png.cxx). Not an image
# library -- PNG mandates a zlib stream, and libhdf5.so already loads
# libz.so.1 dynamically (measured), so this adds no new library to the
# process. The view's libz is zlib-ng in compat mode (compatible API and
# symbols, measured); CMAKE_PREFIX_PATH ordering resolves it inside the view
# (the system /usr/include/zlib.h also exists and must not win).
find_package(ZLIB REQUIRED)

# libpng: full 1/2/4/8/16-bit grayscale, indexed palette, and Adam7 PNG
# decoding in io/png.cxx. View-first resolution via CMAKE_PREFIX_PATH.
find_package(PNG REQUIRED)

# FFTW3, discovered DIRECTLY, only when ALOUETTE_HOST_FFT_BACKEND=FFTW.
# The direct host transforms that need it are fft/RealTransform.cxx
# (fftw_plan_many_r2r: DCT-II/DST-II line transforms of the mixed-boundary
# path) and fft/BatchedR2C.cxx (fftw_plan_many_dft_r2c/c2r: the host batched
# half-spectrum transforms behind FieldRealTransform). heFFTe's own CPU
# backend is a SEPARATE question governed by the heFFTe build
# (ALOUETTE_HEFFTE_HAS_FFTW above); this find_package covers only Alouette's
# own calls, because heFFTe's linkage is not a portable promise that the FFTW
# headers and symbols reach us as public transitives.
#
# CMake ships no FindFFTW3 module and upstream's own config is unusable here (it
# sets FFTW3_LIBRARIES to the bare name `fftw3`, points includes at the
# concretized spec's store path instead of the view, and exports no imported
# target), so the discovery lives in cmake/FindFFTW3.cmake: view-first through
# CMAKE_PREFIX_PATH, never a hard-coded store hash. That module is also
# installed beside AlouetteConfig.cmake (only for FFTW builds), so the installed
# export names the FFTW3::FFTW3 target and a downstream find_dependency(FFTW3)
# resolves it exactly as this build did -- instead of the export baking the
# absolute path of this host's spack view. The measured hazard the module guards
# (two libfftw3 in one process, fftw_malloc and fftw_plan_many_r2r binding to
# different libraries) is documented at the top of that file.
#
# The serial library is the right one: each rank transforms its own lines and
# exchanges the result with MPI transposes, so no fftw_mpi plan is created and
# libfftw3_threads is not used either (FFTW runs one thread per rank, Kokkos
# included). The POCKETFFT backend needs no discovery at all: the header is
# vendored under include/internal/fft/third_party/pocketfft/ and compiled privately.
# Local CMake modules (FindFFTW3.cmake here, AlouetteCodegen.cmake below).
list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
if(ALOUETTE_WITH_FFTW)
  find_package(FFTW3 REQUIRED)
endif()

# Standard installation directories and package config helpers
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# Testing must be enabled before the subdirectories register their tests.
include(CTest)
if(BUILD_TESTING)
  enable_testing()
endif()

# Codegen --------------------------------------------------------------------
# tools/codegen_free_energy.py reads free_energies/*.json and emits
# generated/free_energy_<name>.{h,cxx} into the build dir. It is run at build
# time by the interpreter in ALOUETTE_CODEGEN_PYTHON, discovered SEPARATELY
# in cmake/AlouetteCodegen.cmake (audit F12): the codegen runs in every
# configure -- bindings ON or OFF -- so it must not ride on the binding's
# Python development discovery. A C++-only configure (option OFF) therefore
# requires no Python development component at all.

# Python bindings (M8) -------------------------------------------------------
# The option is ON by default (a checkout inside the spack env builds the
# module), with explicit degrade semantics -- the pair is the gate:
#   * option ON  + pybind11 absent -> FATAL_ERROR. Never a silent skip: a
#     binding that was not built must not be able to masquerade as passing.
#   * option OFF -> src/python is not processed and no m8.* entry is
#     registered, so a C++-only checkout stays green.
# The option comes FIRST, BEFORE any Python discovery (audit F12): the
# development components below are needed ONLY when the binding is built.
option(ALOUETTE_BUILD_PYTHON "Build the Python bindings" ON)

if(ALOUETTE_BUILD_PYTHON)
  # Development.Module is the M8 addition: pybind11 compiles against the
  # interpreter's headers, so Interpreter + Development.Module must be found
  # in the SAME find_package call (a second find_package(Python3) would reset
  # the found-component set), and pybind11's own tools resolve their Python
  # from these artifacts.
  #
  # Checkout-local spack-view fallback, binding-block-scoped and applied ONLY
  # when the checkout-local view directory actually exists. In the spack-env
  # context, FindPython3 resolves the include dir via
  # `python3.14-config --prefix`, which returns the concretized spec's
  # internal prefix (e.g. .../spack/opt/.../python-3.14.5-.../), not the
  # view; pybind11_new_tools -- which links the Python development library --
  # then needs the view's artifacts. These two cache seeds only ever apply
  # to THIS checkout (a configure elsewhere, or with the option OFF, never
  # reaches them) and are kept as the measured workaround for the spack-view
  # flow, not as a general Python discovery rule. They are deliberately
  # NON-FORCE: measured on a fresh view configure, the seeds stick --
  # FindPython3 consumes the seeded library as its documented special-case
  # input and both cache values survive the configure -- so a tree whose
  # cache already holds other Python3 paths is left to the operator's
  # explicit choice rather than silently overridden.
  if(EXISTS "${PROJECT_SOURCE_DIR}/.spack-env/view")
    file(GLOB _alouette_py_inc_candidates LIST_DIRECTORIES true
         "${PROJECT_SOURCE_DIR}/.spack-env/view/include/python3.*")
    list(SORT _alouette_py_inc_candidates)
    set(_alouette_py_inc "")
    foreach(_cand IN LISTS _alouette_py_inc_candidates)
      if(IS_DIRECTORY "${_cand}" AND NOT _cand MATCHES "-config$")
        set(_alouette_py_inc "${_cand}")
        break()
      endif()
    endforeach()
    if(NOT _alouette_py_inc AND _alouette_py_inc_candidates)
      list(GET _alouette_py_inc_candidates 0 _alouette_py_inc)
    endif()
    if(_alouette_py_inc)
      set(Python3_INCLUDE_DIRS "${_alouette_py_inc}"
        CACHE PATH "Python3 include directory (checkout-local spack view)")
    endif()

    file(GLOB _alouette_py_lib_candidates
         "${PROJECT_SOURCE_DIR}/.spack-env/view/lib/libpython3.*.so")
    list(SORT _alouette_py_lib_candidates)
    if(_alouette_py_lib_candidates)
      list(GET _alouette_py_lib_candidates 0 _alouette_py_lib)
      set(Python3_LIBRARY "${_alouette_py_lib}"
        CACHE FILEPATH "Python3 library (checkout-local spack view)")
    endif()
  endif()

  find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)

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

# ---------------------------------------------------------------------------
# The MFront/MGIS constitutive interface (M5, docs/DESIGN_M5_ELASTICITY.md
# D10). OFF by default -- recorded so a consistency-fixer does not flip it:
# unlike ALOUETTE_BUILD_PYTHON (whose pybind11 is already in every
# environment), TFEL is this project's heaviest single build (11m33s
# measured here) and no non-MGIS feature needs it. OFF means NOTHING: no
# materials/ sources, no MGIS headers, no behaviours, no MGIS-dependent
# ctest entries -- the base build needs neither TFEL nor MGIS.
if(ALOUETTE_WITH_MGIS)
  # The measured discovery recipe (AGENTS.md): the package config lives at
  # <view>/share/mgis/cmake/ -- the view's directory is `mgis` while the
  # package name is MFrontGenericInterface, so CMake's
  # <prefix>/share/cmake/<PackageName>* convention misses it; the suffix
  # form below carries the directory explicitly (both forms measured
  # working). The exported target is mgis::MFrontGenericInterface, and the
  # config's own find_dependency(TFEL...) resolves from the view's
  # share/tfel/cmake (measured).
  find_package(MFrontGenericInterface CONFIG REQUIRED
               HINTS ${CMAKE_PREFIX_PATH}
               PATH_SUFFIXES share/mgis/cmake)

  # The behaviours are checked-in .mfront sources compiled at build time
  # (D11), mfront-globbed like free_energies/. A missing mfront is a hard
  # error, never a silent skip (the ALOUETTE_BUILD_PYTHON semantics).
  find_program(MFRONT_EXECUTABLE mfront REQUIRED)
  file(GLOB ALOUETTE_BEHAVIOUR_SOURCES CONFIGURE_DEPENDS behaviours/*.mfront)
  if(NOT ALOUETTE_BEHAVIOUR_SOURCES)
    message(FATAL_ERROR
      "ALOUETTE_WITH_MGIS is ON but behaviours/*.mfront is empty")
  endif()
  set(ALOUETTE_BEHAVIOURS_DIR ${PROJECT_BINARY_DIR}/behaviours)
  set(ALOUETTE_BEHAVIOUR_STAMPS "")
  foreach(bh ${ALOUETTE_BEHAVIOUR_SOURCES})
    get_filename_component(bname ${bh} NAME_WE)
    string(TOUPPER "${bname}" bkey)
    set(bdir ${ALOUETTE_BEHAVIOURS_DIR}/${bname})
    # The artifact name depends on the DSL (measured): behaviours write
    # src/libBehaviour.so; MaterialLaw sources write
    # src/libGeneric<Material>.so with the @Material name
    # (ThermalConductivity -> libGenericAlouette.so). One directory per
    # source, so the two forms never collide.
    file(READ "${bh}" bh_content)
    if(bh_content MATCHES "@DSL[ \t]+MaterialLaw")
      string(REGEX MATCH "@Material[ \t]+([A-Za-z0-9_]+)" _material "${bh_content}")
      if(NOT CMAKE_MATCH_1)
        message(FATAL_ERROR "behaviours/${bname}.mfront: a MaterialLaw without @Material")
      endif()
      set(blib ${bdir}/src/libGeneric${CMAKE_MATCH_1}.so)
    else()
      set(blib ${bdir}/src/libBehaviour.so)
    endif()
    add_custom_command(
      OUTPUT ${bdir}/built.stamp
      COMMAND ${CMAKE_COMMAND} -E make_directory ${bdir}
      COMMAND ${CMAKE_COMMAND} -E chdir ${bdir}
              ${MFRONT_EXECUTABLE} --obuild --interface=generic ${bh}
      COMMAND ${CMAKE_COMMAND} -E touch ${bdir}/built.stamp
      DEPENDS ${bh}
      COMMENT "mfront behaviours/${bname}.mfront"
      VERBATIM)
    list(APPEND ALOUETTE_BEHAVIOUR_STAMPS ${bdir}/built.stamp)
    set(ALOUETTE_BH_${bkey}_LIB ${blib})
  endforeach()
  # The tests and the example consume ALOUETTE_BEHAVIOURS_DIR plus the
  # ALOUETTE_BH_<NAME>_LIB paths (D11: absolute build-tree paths, no rpath
  # guessing).
  add_custom_target(alouette_behaviours ALL DEPENDS ${ALOUETTE_BEHAVIOUR_STAMPS})
endif()

# ---------------------------------------------------------------------------
# GPU capability is OFF by default. Existing Fields and host loops use explicit
# host memory/execution types even with GPU-enabled dependencies.
# ON defines ALOUETTE_HAVE_GPU=1 for core and consumers, detects the enabled
# Kokkos device backend (CUDA, HIP, or SYCL), and compile-checks a real
# Kokkos::DefaultExecutionSpace kernel through the effective compiler/launcher.
# configureAlouette.sh --gpu selects nvcc_wrapper explicitly for CUDA builds.
# Consume the package's exported capabilities, not implementation-header regexes.
# Kokkos_ARCH includes host as well as device architectures; report it verbatim.
set(ALOUETTE_KOKKOS_HAS_CUDA "${Kokkos_ENABLE_CUDA}")
set(ALOUETTE_KOKKOS_HAS_HIP "${Kokkos_ENABLE_HIP}")
set(ALOUETTE_KOKKOS_HAS_SYCL "${Kokkos_ENABLE_SYCL}")
set(ALOUETTE_GPU_BACKEND "NONE")

if(ALOUETTE_WITH_GPU)
  if(ALOUETTE_KOKKOS_HAS_CUDA)
    set(ALOUETTE_GPU_BACKEND "CUDA")
    find_package(CUDAToolkit REQUIRED)
  elseif(ALOUETTE_KOKKOS_HAS_HIP)
    set(ALOUETTE_GPU_BACKEND "HIP")
    find_package(rocfft CONFIG REQUIRED)
  elseif(ALOUETTE_KOKKOS_HAS_SYCL)
    set(ALOUETTE_GPU_BACKEND "SYCL")
    find_package(MKL CONFIG REQUIRED)
  else()
    message(FATAL_ERROR
      "ALOUETTE_WITH_GPU=ON but the Kokkos found via CMAKE_PREFIX_PATH has no "
      "GPU backend enabled (CUDA, HIP, or SYCL). Activate the GPU spack "
      "env and source envAlouette.sh so the view comes first, or configure without --gpu.")
  endif()
  include(cmake/AlouetteGpu.cmake)
  alouetteCheckGpuCompiler()
  # No extra nvcc flags needed here: the Kokkos::kokkos target already exports
  # --extended-lambda and -arch=sm_<N> from its own cuda_arch (measured in
  # build-gpu's flags.make; adding a second -gencode makes nvcc error with
  # "ARCH is being set twice").
  set(ALOUETTE_HAVE_GPU TRUE)
  if(ALOUETTE_GPU_BACKEND STREQUAL "CUDA")
    message(STATUS
      "GPU capability build (CUDA): Kokkos arches ${Kokkos_ARCH}, "
      "CUDAToolkit ${CUDAToolkit_VERSION}, compiler ${CMAKE_CXX_COMPILER}")
  else()
    message(STATUS
      "GPU capability build (${ALOUETTE_GPU_BACKEND}): Kokkos arches ${Kokkos_ARCH}, "
      "compiler ${CMAKE_CXX_COMPILER}")
  endif()
else()
  set(ALOUETTE_HAVE_GPU FALSE)
endif()

# Subdirectories -------------------------------------------------------------
add_subdirectory(src)
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()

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

# The default suite run: the two-phase strategy. Phase 1 runs the serial bulk
# on the detected PHYSICAL cores -- ctest's parallelism, not mpirun's; every
# test stays single-threaded (OMP_NUM_THREADS=1 is baked in, the house rule).
# Phase 2 runs the `mpi`-labelled entries sequentially by default, because
# concurrent mpirun launches can exhaust OpenMPI's slot count and the wall-time
# gate m2.strong_scale needs a quiet machine; raise ALOUETTE_CTEST_MPI_JOBS
# only on a host with slots to spare and with that gate in mind. The label
# contract lives in tests/CMakeLists.txt: every entry that involves MPI ranks
# at any point carries LABELS mpi -- adding an MPI test means adding the label.
if(BUILD_TESTING)
  cmake_host_system_information(RESULT _alouette_physical_cores
                                QUERY NUMBER_OF_PHYSICAL_CORES)
  cmake_host_system_information(RESULT _alouette_logical_cores
                                QUERY NUMBER_OF_LOGICAL_CORES)
  if(NOT _alouette_physical_cores OR _alouette_physical_cores LESS 1)
    set(_alouette_physical_cores 4)
  endif()
  if(_alouette_logical_cores AND _alouette_physical_cores GREATER _alouette_logical_cores)
    set(_alouette_physical_cores ${_alouette_logical_cores})
  endif()
  set(ALOUETTE_CTEST_JOBS "${_alouette_physical_cores}" CACHE STRING
      "Parallel ctest jobs for the serial phase of run-ctest (default: physical cores)")
  set(ALOUETTE_CTEST_MPI_JOBS "1" CACHE STRING
      "Parallel ctest jobs for the MPI phase of run-ctest (default: 1, sequential)")
  add_custom_target(run-ctest
    COMMAND ${CMAKE_COMMAND} -E env OMP_NUM_THREADS=1
            ${CMAKE_CTEST_COMMAND} -j${ALOUETTE_CTEST_JOBS} -LE mpi --output-on-failure
    COMMAND ${CMAKE_COMMAND} -E env OMP_NUM_THREADS=1
            ${CMAKE_CTEST_COMMAND} -j${ALOUETTE_CTEST_MPI_JOBS} -L mpi --output-on-failure
    USES_TERMINAL)
endif()

# Package config -------------------------------------------------------------
configure_package_config_file(
  "${PROJECT_SOURCE_DIR}/cmake/AlouetteConfigTemplate.cmake"
  "${PROJECT_BINARY_DIR}/AlouetteConfig.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Alouette
)
write_basic_package_version_file(
  "${PROJECT_BINARY_DIR}/AlouetteConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)
install(FILES
  "${PROJECT_BINARY_DIR}/AlouetteConfig.cmake"
  "${PROJECT_BINARY_DIR}/AlouetteConfigVersion.cmake"
  "${PROJECT_SOURCE_DIR}/cmake/AlouetteCodegen.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Alouette
)
# FindFFTW3.cmake travels with the package ONLY for FFTW builds: CMake ships no
# FindFFTW3 module and an FFTW-build AlouetteConfig.cmake calls
# find_dependency(FFTW3), so without the module a downstream find_package(Alouette)
# would fail on an unknown module instead of resolving the FFT stack. A
# POCKETFFT build's config never looks FFTW3 up and must not install the module.
if(ALOUETTE_WITH_FFTW)
  install(FILES
    "${PROJECT_SOURCE_DIR}/cmake/FindFFTW3.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Alouette
  )
endif()
install(FILES
  "${PROJECT_SOURCE_DIR}/tools/codegen_physics.py"
  "${PROJECT_SOURCE_DIR}/tools/codegen_free_energy.py"
  "${PROJECT_SOURCE_DIR}/tools/codegen_registry.py"
  "${PROJECT_SOURCE_DIR}/tools/_safe_expr.py"
  DESTINATION ${CMAKE_INSTALL_DATADIR}/alouette/tools
)
