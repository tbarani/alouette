# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# Snapshot tracked Git state at build time, not when a binary runs.
set(STAMP_VERSION "0.1.0")
set(STAMP_COMPILER_ID "GNU")
set(STAMP_COMPILER_VERSION "11.4.0")
set(STAMP_CMAKE_VERSION "3.28.6")
set(STAMP_KOKKOS_VERSION "4.7.4")
set(STAMP_HEFFTE_VERSION "2.4.1")
set(STAMP_HDF5_VERSION "1.14.6")
foreach(dependency KOKKOS HEFFTE HDF5)
  if(STAMP_${dependency}_VERSION STREQUAL "")
    set(STAMP_${dependency}_VERSION "unknown")
  endif()
endforeach()
set(STAMP_MGIS false)
set(_alouette_mgis "OFF")
if(_alouette_mgis)
  set(STAMP_MGIS true)
endif()
set(STAMP_PYTHON false)
set(_alouette_python "ON")
if(_alouette_python)
  set(STAMP_PYTHON true)
endif()
set(STAMP_REVISION "unknown")
set(STAMP_GIT_AVAILABLE false)
set(STAMP_DIRTY false)
execute_process(COMMAND git -C "/home/tb263902/projects/alouette" rev-parse --verify HEAD
  RESULT_VARIABLE revision_rc OUTPUT_VARIABLE revision ERROR_QUIET
  OUTPUT_STRIP_TRAILING_WHITESPACE)
execute_process(COMMAND git -C "/home/tb263902/projects/alouette" status --porcelain --untracked-files=no
  RESULT_VARIABLE status_rc OUTPUT_VARIABLE status ERROR_QUIET
  OUTPUT_STRIP_TRAILING_WHITESPACE)
if(revision_rc EQUAL 0 AND status_rc EQUAL 0)
  set(STAMP_REVISION "${revision}")
  set(STAMP_GIT_AVAILABLE true)
  if(NOT status STREQUAL "")
    set(STAMP_DIRTY true)
  endif()
endif()
file(MAKE_DIRECTORY "/home/tb263902/projects/alouette/build-split/src/provenance")
configure_file("/home/tb263902/projects/alouette/cmake/BuildStamp.h.in"
  "/home/tb263902/projects/alouette/build-split/src/provenance/BuildStamp.h" @ONLY)
