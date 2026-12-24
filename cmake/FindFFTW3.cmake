# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani

# FindFFTW3.cmake -- locate the SERIAL FFTW3 library (libfftw3 + fftw3.h).
#
# WHY THIS MODULE EXISTS. CMake ships no FindFFTW3 module, and upstream's
# FFTW3Config.cmake is not a usable substitute: it sets FFTW3_LIBRARIES to the
# bare name `fftw3`, points its include directory at the concretized spec's
# store path instead of the view, and exports no imported target. This module
# resolves view-first through CMAKE_PREFIX_PATH (the rule the rest of the
# project follows) and never hard-codes a store hash.
#
# THE HAZARD IT EXISTS TO PREVENT. Two libfftw3 in one process export the same
# unprefixed symbols, so `fftw_malloc` and `fftw_plan_many_r2r` can bind to
# different libraries; a plan allocated by one and destroyed by the other is an
# ABI coin toss (the MKL symbol hazard class in AGENTS.md). Measured on the
# development box: /usr/include/fftw3.h and /usr/lib/x86-64-linux-gnu/
# libfftw3.so EXIST, and a plain find_library picks the system one while
# Heffte::Heffte links the spack one. The hints therefore come from the FFT
# stack ALREADY in the process -- Heffte::FFTW exports the absolute path of the
# library it links plus its include directory -- and the resolved library is
# then verified against that path.
#
# THE SERIAL LIBRARY IS THE RIGHT ONE: each rank transforms its own lines and
# exchanges the result with MPI transposes, so no fftw_mpi plan is created and
# libfftw3_threads is unused (FFTW runs one thread per rank, Kokkos included).
#
# The same file is installed beside AlouetteConfig.cmake, so a downstream
# find_dependency(FFTW3) resolves exactly as the build did.
#
# Result variables: FFTW3_FOUND, FFTW3_INCLUDE_DIR, FFTW3_INCLUDE_DIRS,
# FFTW3_LIBRARY, FFTW3_LIBRARIES, FFTW3_VERSION.
# Imported target: FFTW3::FFTW3.

include(FindPackageHandleStandardArgs)

set(_fftw3_lib_hints "")
set(_fftw3_include_hints "")
set(_fftw3_expected "")

if(TARGET Heffte::FFTW)
  get_target_property(_fftw3_heffte_inc Heffte::FFTW
                      INTERFACE_INCLUDE_DIRECTORIES)
  if(_fftw3_heffte_inc)
    foreach(_fftw3_dir ${_fftw3_heffte_inc})
      # A generator expression is not a usable find_path hint.
      if(NOT _fftw3_dir MATCHES "^\\$<")
        list(APPEND _fftw3_include_hints "${_fftw3_dir}")
      endif()
    endforeach()
  endif()
  get_target_property(_fftw3_heffte_libs Heffte::FFTW
                      INTERFACE_LINK_LIBRARIES)
  if(_fftw3_heffte_libs)
    foreach(_fftw3_lib ${_fftw3_heffte_libs})
      if(_fftw3_lib MATCHES "/libfftw3\\.(so(\\.[0-9]+)*|a)$")
        list(APPEND _fftw3_expected "${_fftw3_lib}")
        get_filename_component(_fftw3_dir "${_fftw3_lib}" DIRECTORY)
        list(APPEND _fftw3_lib_hints "${_fftw3_dir}")
      endif()
    endforeach()
  endif()
endif()

# The cache variables stay overridable: a caller that knows its FFT stack can
# set FFTW3_INCLUDE_DIR / FFTW3_LIBRARY and skip the search entirely.
find_path(FFTW3_INCLUDE_DIR
  NAMES fftw3.h
  HINTS ${_fftw3_include_hints} ${CMAKE_PREFIX_PATH}
  PATH_SUFFIXES include
)
find_library(FFTW3_LIBRARY
  NAMES fftw3 libfftw3
  HINTS ${_fftw3_lib_hints} ${CMAKE_PREFIX_PATH}
  PATH_SUFFIXES lib lib64
)

# FFTW exposes no version macro in fftw3.h (verified against 3.3.10: the header
# defines no *_VERSION symbol at all), so the version is read from the
# pkg-config file that ships beside the library. Left unset when absent, so the
# failure message does not report `(found version "")` and no bogus version
# constraint is ever satisfied.
if(FFTW3_LIBRARY)
  get_filename_component(_fftw3_libdir "${FFTW3_LIBRARY}" DIRECTORY)
  foreach(_fftw3_pc "${_fftw3_libdir}/pkgconfig/fftw3.pc"
                    "${_fftw3_libdir}/../lib/pkgconfig/fftw3.pc")
    if(EXISTS "${_fftw3_pc}")
      file(STRINGS "${_fftw3_pc}" _fftw3_version_line
           REGEX "^Version:[ \t]+[0-9]")
      if(_fftw3_version_line)
        string(REGEX MATCH "[0-9]+\\.[0-9]+(\\.[0-9]+)?" _fftw3_version_match
               "${_fftw3_version_line}")
        set(FFTW3_VERSION "${_fftw3_version_match}")
      endif()
      break()
    endif()
  endforeach()
endif()

find_package_handle_standard_args(FFTW3
  REQUIRED_VARS FFTW3_LIBRARY FFTW3_INCLUDE_DIR
  VERSION_VAR FFTW3_VERSION
  REASON_FAILURE_MESSAGE
    "The direct host FFT backend (ALOUETTE_HOST_FFT_BACKEND=FFTW) plans its own \\
transforms in fft/RealTransform.cxx (real-to-real DCT-II/DST-II lines) and \\
fft/BatchedR2C.cxx (batched r2c/c2r). Activate the spack env and source \\
envAlouette.sh so CMAKE_PREFIX_PATH carries the .spack-env/view, which \\
provides the fftw package, or select ALOUETTE_HOST_FFT_BACKEND=POCKETFFT \\
(the vendored backend needs no FFTW discovery)."
)

# Refuse a second libfftw3 in the process: see the header. Checked AFTER the
# search so an overriding cache entry is verified too, and only when heFFTe
# actually reported a library path to compare against.
if(FFTW3_FOUND AND _fftw3_expected)
  set(_fftw3_matches_heffte FALSE)
  foreach(_fftw3_wanted ${_fftw3_expected})
    get_filename_component(_fftw3_wanted_real "${_fftw3_wanted}" REALPATH)
    get_filename_component(_fftw3_found_real "${FFTW3_LIBRARY}" REALPATH)
    if(_fftw3_wanted_real STREQUAL _fftw3_found_real)
      set(_fftw3_matches_heffte TRUE)
    endif()
  endforeach()
  if(NOT _fftw3_matches_heffte)
    message(FATAL_ERROR
      "FFTW3 resolved to ${FFTW3_LIBRARY}, but heFFTe links \
${_fftw3_expected}. Loading a second libfftw3 into the process would let \
fftw_malloc and fftw_plan_many_r2r bind to different libraries (they export \
the same unprefixed symbols). Put the FFT stack first on CMAKE_PREFIX_PATH, or \
set FFTW3_INCLUDE_DIR / FFTW3_LIBRARY explicitly.")
  endif()
endif()

if(FFTW3_FOUND)
  set(FFTW3_INCLUDE_DIRS "${FFTW3_INCLUDE_DIR}")
  set(FFTW3_LIBRARIES "${FFTW3_LIBRARY}")
  if(NOT TARGET FFTW3::FFTW3)
    add_library(FFTW3::FFTW3 UNKNOWN IMPORTED)
    set_target_properties(FFTW3::FFTW3 PROPERTIES
      IMPORTED_LOCATION "${FFTW3_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${FFTW3_INCLUDE_DIR}"
    )
  endif()
endif()

mark_as_advanced(FFTW3_INCLUDE_DIR FFTW3_LIBRARY)

unset(_fftw3_lib_hints)
unset(_fftw3_include_hints)
unset(_fftw3_expected)
unset(_fftw3_heffte_inc)
unset(_fftw3_heffte_libs)
unset(_fftw3_dir)
unset(_fftw3_lib)
unset(_fftw3_version_line)
unset(_fftw3_version_match)
unset(_fftw3_libdir)
unset(_fftw3_pc)
unset(_fftw3_matches_heffte)
unset(_fftw3_wanted)
unset(_fftw3_wanted_real)
unset(_fftw3_found_real)
