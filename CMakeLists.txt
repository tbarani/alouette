# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
cmake_minimum_required(VERSION 3.22)
# C is enabled for HDF5 discovery: FindHDF5 locates the C library (HDF5's
# canonical API) and `COMPONENTS C` below is only coherent when the C
# language is enabled. No C sources are compiled by this project.
project(alouette
  VERSION 0.1.0
  LANGUAGES C CXX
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

# FFTW3, discovered DIRECTLY (docs/HANDOFF_NONPERIODIC_BC.md step 2 item 1).
# heFFTe links FFTW for its own backend, and that linkage is not a portable
# promise that the FFTW headers and symbols reach us as public transitives --
# the mixed-boundary path calls fftw_plan_many_r2r itself (DCT-II / DST-II:
# heFFTe has no real-to-real transforms at all), so it owns its dependency.
#
# The discovery is find_path/find_library rather than find_package(FFTW3): the
# config the port ships sets FFTW3_LIBRARIES to the bare name `fftw3` and
# points its include directory at the concretized spec's store path instead of
# the view, and it exports no imported target. View-first resolution through
# CMAKE_PREFIX_PATH is what the rest of this project relies on (the same
# reason zlib is resolved view-first above), and no store hash is hard-coded.
#
# The serial library is the right one: each rank transforms its own lines and
# exchanges the result with MPI transposes, so no fftw_mpi plan is created and
# libfftw3_threads is not used either (FFTW runs one thread per rank, Kokkos
# included).
# The hints are derived from the FFT stack ALREADY in the process, never left
# to the search order. Measured on this box: /usr/include/fftw3.h and
# /usr/lib/x86-64-linux-gnu/libfftw3.so EXIST here (they do not on the machine
# AGENTS.md documents), and a plain find_library picked the system one while
# Heffte::Heffte links the spack one. Two libfftw3 in one process export the
# same unprefixed symbols, so `fftw_malloc` and `fftw_plan_many_r2r` can bind
# to different libraries: a plan allocated by one and destroyed by the other is
# an ABI coin toss, the same class of hazard as the MKL symbol note in AGENTS.md.
# Heffte exports `Heffte::FFTW` with the absolute path of the library it links
# and its include directory; both are therefore used as the FIRST hint, and the
# pair is verified below.
set(ALOUETTE_FFTW_LIB_HINTS "")
set(ALOUETTE_FFTW_INCLUDE_HINTS "")
set(ALOUETTE_FFTW_EXPECTED "")
if(TARGET Heffte::FFTW)
  get_target_property(ALOUETTE_FFTW_INCLUDE_HINTS Heffte::FFTW
                      INTERFACE_INCLUDE_DIRECTORIES)
  get_target_property(_alouette_heffte_fftw_libs Heffte::FFTW
                      INTERFACE_LINK_LIBRARIES)
  foreach(_alouette_lib ${_alouette_heffte_fftw_libs})
    if(_alouette_lib MATCHES "/libfftw3\\.(so|a)$")
      list(APPEND ALOUETTE_FFTW_EXPECTED ${_alouette_lib})
      get_filename_component(_alouette_dir ${_alouette_lib} DIRECTORY)
      list(APPEND ALOUETTE_FFTW_LIB_HINTS ${_alouette_dir})
    endif()
  endforeach()
endif()

find_path(FFTW3_INCLUDE_DIR fftw3.h
  HINTS ${ALOUETTE_FFTW_INCLUDE_HINTS} ${CMAKE_PREFIX_PATH}
  PATH_SUFFIXES include)
find_library(FFTW3_LIBRARY NAMES fftw3 libfftw3
  HINTS ${ALOUETTE_FFTW_LIB_HINTS} ${CMAKE_PREFIX_PATH}
  PATH_SUFFIXES lib lib64)
if(NOT FFTW3_INCLUDE_DIR OR NOT FFTW3_LIBRARY)
  message(FATAL_ERROR
    "FFTW3 (fftw3.h and libfftw3) not found. The mixed-boundary path "
    "(fft/RealTransform.cxx) plans its own real-to-real transforms. "
    "Activate the spack env and source envAlouette.sh so CMAKE_PREFIX_PATH "
    "carries the .spack-env/view, which provides fftw@3.3.10.")
endif()
if(ALOUETTE_FFTW_EXPECTED)
  foreach(_alouette_expected ${ALOUETTE_FFTW_EXPECTED})
    get_filename_component(_alouette_expected_real ${_alouette_expected} REALPATH)
    get_filename_component(_alouette_found_real ${FFTW3_LIBRARY} REALPATH)
    if(_alouette_expected_real STREQUAL _alouette_found_real)
      set(ALOUETTE_FFTW_MATCHES_HEFFTE TRUE)
    endif()
  endforeach()
  if(NOT ALOUETTE_FFTW_MATCHES_HEFFTE)
    message(FATAL_ERROR
      "FFTW3 resolved to ${FFTW3_LIBRARY}, but heFFTe links "
      "${ALOUETTE_FFTW_EXPECTED}. Loading a second libfftw3 into the process "
      "would let fftw_malloc and fftw_plan_many_r2r bind to different "
      "libraries (they export the same unprefixed symbols). Fix "
      "CMAKE_PREFIX_PATH so the spack view comes first, or delete the cached "
      "FFTW3_INCLUDE_DIR / FFTW3_LIBRARY and reconfigure.")
  endif()
endif()
message(STATUS "Found FFTW3 (direct, for real-to-real transforms): "
               "${FFTW3_LIBRARY}; ${FFTW3_INCLUDE_DIR}")
add_library(alouette_fftw3 UNKNOWN IMPORTED)
set_target_properties(alouette_fftw3 PROPERTIES
  IMPORTED_LOCATION "${FFTW3_LIBRARY}"
  INTERFACE_INCLUDE_DIRECTORIES "${FFTW3_INCLUDE_DIR}")

# Local CMake modules (AlouetteCodegen.cmake)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")

# Testing must be enabled before the subdirectories register their tests.
include(CTest)
enable_testing()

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
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.spack-env/view")
    set(Python3_INCLUDE_DIRS
      "${CMAKE_CURRENT_SOURCE_DIR}/.spack-env/view/include/python3.14"
      CACHE PATH "Python3 include directory (checkout-local spack view)")
    set(Python3_LIBRARY
      "${CMAKE_CURRENT_SOURCE_DIR}/.spack-env/view/lib/libpython3.14.so"
      CACHE FILEPATH "Python3 library (checkout-local spack view)")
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
option(ALOUETTE_WITH_MGIS
       "Build the MFront/MGIS constitutive interface (materials/) and its gates" OFF)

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
  set(ALOUETTE_BEHAVIOURS_DIR ${CMAKE_BINARY_DIR}/behaviours)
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
# The CUDA GPU path (2026-11-18; AGENTS.md "Build / test"). OFF by default --
# recorded so a consistency-fixer does not flip it: the DEFAULT build must
# stay host-only. On a GPU host the spack env carries kokkos +cuda, and a
# +cuda Kokkos makes Kokkos::DefaultExecutionSpace = Cuda in every TU (the
# enabled-backend fallback in Kokkos_Macros.hpp), so OFF is not a no-op: it
# pins the default execution space back to the host through Kokkos' own
# consumer override (defining exactly one KOKKOS_ENABLE_DEFAULT_DEVICE_TYPE_*
# wins over that fallback). ON leaves the Kokkos default (Cuda) alone,
# defines ALOUETTE_HAVE_GPU=1 for the frontends, requires CUDAToolkit plus a
# +cuda Kokkos (loud errors, never a silent skip), and expects the build to
# run through nvcc_wrapper -- configureAlouette.sh --gpu sets that as
# CMAKE_CXX_COMPILER, because a TU with KOKKOS_LAMBDA device code cannot be
# compiled by plain g++.
option(ALOUETTE_WITH_GPU
       "Build the CUDA GPU path (needs a +cuda Kokkos spack env and nvcc_wrapper)" OFF)

# Inspect the found Kokkos' generated config header (it ships with the
# install): does it have CUDA / OpenMP, and for which device arch?
set(ALOUETTE_KOKKOS_HAS_CUDA FALSE)
set(ALOUETTE_KOKKOS_HAS_OPENMP FALSE)
set(ALOUETTE_GPU_ARCH_NAME "")
foreach(_alouette_kokkos_target Kokkos::kokkos Kokkos::kokkoscore)
  if(NOT TARGET ${_alouette_kokkos_target})
    continue()
  endif()
  get_target_property(_alouette_kokkos_incs ${_alouette_kokkos_target}
                       INTERFACE_INCLUDE_DIRECTORIES)
  foreach(_inc IN LISTS _alouette_kokkos_incs)
    if(EXISTS "${_inc}/KokkosCore_config.h")
      file(STRINGS "${_inc}/KokkosCore_config.h" _alouette_kokkos_cfg
           REGEX "^#define KOKKOS_(ENABLE_CUDA|ENABLE_OPENMP|ARCH_[A-Z0-9]+)([ \t]|$)")
      foreach(_line IN LISTS _alouette_kokkos_cfg)
        if(_line MATCHES "^#define KOKKOS_ENABLE_CUDA")
          set(ALOUETTE_KOKKOS_HAS_CUDA TRUE)
        elseif(_line MATCHES "^#define KOKKOS_ENABLE_OPENMP")
          set(ALOUETTE_KOKKOS_HAS_OPENMP TRUE)
        elseif(_line MATCHES "^#define KOKKOS_ARCH_([A-Z0-9]+)")
          # Capture BEFORE the next MATCHES: a second MATCHES overwrites
          # CMAKE_MATCH_1 (measured: "VOLTA70" came out as "VOLTA").
          set(_arch_name "${CMAKE_MATCH_1}")
          # Device arches only: the host arch (AVX512XEON, CASCADELAKE, ...)
          # is not a GPU arch.
          if(_arch_name MATCHES "^(KEPLER|MAXWELL|PASCAL|VOLTA|TURING|AMPERE|ADA|HOPPER|BLACKWELL)")
            set(ALOUETTE_GPU_ARCH_NAME "${_arch_name}")
          endif()
        endif()
      endforeach()
    endif()
  endforeach()
endforeach()

if(ALOUETTE_WITH_GPU)
  if(NOT ALOUETTE_KOKKOS_HAS_CUDA)
    message(FATAL_ERROR
      "ALOUETTE_WITH_GPU=ON but the Kokkos found via CMAKE_PREFIX_PATH has no "
      "KOKKOS_ENABLE_CUDA in its KokkosCore_config.h. Activate the GPU spack "
      "env (spack.yaml: kokkos +cuda cuda_arch=70) and source envAlouette.sh "
      "so the view comes first, or configure without --gpu.")
  endif()
  find_package(CUDAToolkit REQUIRED)
  if(NOT CMAKE_CXX_COMPILER MATCHES "nvcc")
    message(FATAL_ERROR
      "ALOUETTE_WITH_GPU=ON needs CMAKE_CXX_COMPILER=nvcc_wrapper (a TU with "
      "KOKKOS_LAMBDA device code cannot be compiled by plain g++). Configure "
      "a FRESH dir with ./configureAlouette.sh build-gpu --gpu, which sets it "
      "from the view.")
  endif()
  # No extra nvcc flags needed here: the Kokkos::kokkos target already exports
  # --extended-lambda and -arch=sm_<N> from its own cuda_arch (measured in
  # build-gpu's flags.make; adding a second -gencode makes nvcc error with
  # "ARCH is being set twice").
  set(ALOUETTE_HAVE_GPU TRUE)
  message(STATUS
    "GPU build: Kokkos device arch KOKKOS_ARCH_${ALOUETTE_GPU_ARCH_NAME}, "
    "CUDAToolkit ${CUDAToolkit_VERSION}, compiler ${CMAKE_CXX_COMPILER}")
else()
  set(ALOUETTE_HAVE_GPU FALSE)
  if(ALOUETTE_KOKKOS_HAS_CUDA AND ALOUETTE_KOKKOS_HAS_OPENMP)
    set(ALOUETTE_PIN_HOST_EXEC_SPACE TRUE)
  endif()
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

# The default suite run: the two-phase strategy. Phase 1 runs the serial bulk
# on the detected PHYSICAL cores -- ctest's parallelism, not mpirun's; every
# test stays single-threaded (OMP_NUM_THREADS=1 is baked in, the house rule).
# Phase 2 runs the `mpi`-labelled entries sequentially by default, because
# concurrent mpirun launches can exhaust OpenMPI's slot count and the wall-time
# gate m2.strong_scale needs a quiet machine; raise ALOUETTE_CTEST_MPI_JOBS
# only on a host with slots to spare and with that gate in mind. The label
# contract lives in tests/CMakeLists.txt: every entry that involves MPI ranks
# at any point carries LABELS mpi -- adding an MPI test means adding the label.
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
