# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani

####### Expanded from @PACKAGE_INIT@ by configure_package_config_file() #######
####### Any changes to this file will be overwritten by the next CMake run ####
####### The input file was AlouetteConfigTemplate.cmake                            ########

get_filename_component(PACKAGE_PREFIX_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../" ABSOLUTE)

macro(set_and_check _var _file)
  set(${_var} "${_file}")
  if(NOT EXISTS "${_file}")
    message(FATAL_ERROR "File or directory ${_file} referenced by variable ${_var} does not exist !")
  endif()
endmacro()

macro(check_required_components _NAME)
  foreach(comp ${${_NAME}_FIND_COMPONENTS})
    if(NOT ${_NAME}_${comp}_FOUND)
      if(${_NAME}_FIND_REQUIRED_${comp})
        set(${_NAME}_FOUND FALSE)
      endif()
    endif()
  endforeach()
endmacro()

####################################################################################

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

set(ALOUETTE_WITH_GPU OFF)
set(ALOUETTE_GPU_BACKEND "NONE")
set(ALOUETTE_WITH_MGIS OFF)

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
