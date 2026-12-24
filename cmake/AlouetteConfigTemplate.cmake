# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
@PACKAGE_INIT@
# Preserve PACKAGE_PREFIX_DIR before find_dependency() calls overwrite it.
set(_alouette_package_prefix_dir "${PACKAGE_PREFIX_DIR}")

include(CMakeFindDependencyMacro)

find_dependency(Kokkos 4)
find_dependency(Heffte 2.4)

# CMake ships no FindFFTW3 module: ours is installed beside this file, and
# find_dependency searches CMAKE_MODULE_PATH, so lend it this directory for the
# call and restore the caller's path afterwards. The order matters -- Heffte is
# found first so FindFFTW3 can prefer the FFT stack heFFTe already loaded and
# refuse a second libfftw3 in the process.
set(_alouette_saved_module_path "${CMAKE_MODULE_PATH}")
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}")
find_dependency(FFTW3)
set(CMAKE_MODULE_PATH "${_alouette_saved_module_path}")
unset(_alouette_saved_module_path)

find_dependency(MPI)
find_dependency(nlohmann_json 3)
set(HDF5_PREFER_PARALLEL TRUE)
find_dependency(HDF5 COMPONENTS C)
find_dependency(ZLIB)
find_dependency(PNG)

set(ALOUETTE_WITH_GPU @ALOUETTE_WITH_GPU@)
set(ALOUETTE_GPU_BACKEND "@ALOUETTE_GPU_BACKEND@")
set(ALOUETTE_WITH_MGIS @ALOUETTE_WITH_MGIS@)

# Expose installed codegen script directory and CMake helper without forcing
# sympy discovery on downstream consumers that do not call codegen.
set(_alouette_datadir "@CMAKE_INSTALL_DATADIR@")
if(_alouette_datadir STREQUAL "")
  set(_alouette_datadir "share")
endif()
if(IS_ABSOLUTE "${_alouette_datadir}")
  set(ALOUETTE_TOOLS_DIR "${_alouette_datadir}/alouette/tools")
else()
  set(ALOUETTE_TOOLS_DIR "${_alouette_package_prefix_dir}/${_alouette_datadir}/alouette/tools")
endif()
unset(_alouette_datadir)
unset(_alouette_package_prefix_dir)

if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/AlouetteCodegen.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/AlouetteCodegen.cmake")
endif()

if(ALOUETTE_WITH_GPU)
  if(ALOUETTE_GPU_BACKEND STREQUAL "CUDA")
    find_dependency(CUDAToolkit)
  elseif(ALOUETTE_GPU_BACKEND STREQUAL "HIP")
    find_dependency(rocfft CONFIG)
  elseif(ALOUETTE_GPU_BACKEND STREQUAL "SYCL")
    find_dependency(MKL CONFIG)
  endif()
endif()

if(ALOUETTE_WITH_MGIS)
  find_dependency(MFrontGenericInterface CONFIG PATH_SUFFIXES share/mgis/cmake)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/AlouetteTargets.cmake")
check_required_components(Alouette)
