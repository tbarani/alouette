# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# AlouetteCodegen.cmake
#
# Free-energy codegen: free_energies/<name>.json -> generated/free_energy_<name>.{h,cxx}
#
# The codegen script (tools/codegen_free_energy.py) reads the JSON, parses the
# free-energy density symbolically with sympy, differentiates as needed, applies
# CSE, and emits C++ that implements a `Model` subclass.
#
# Each JSON is wired into the build by
#   alouette_codegen_free_energy(<target> <path-to-json>)
# which must be called from the same directory scope that defines the
# target so the generated .cxx can be
# attached to it. The generated files land in
# <current-binary-dir>/generated and are compiled into alouette_core.

# The code-generation interpreter is discovered SEPARATELY from the Python
# bindings' development discovery (audit F12). The codegen runs at build time
# in BOTH configurations -- bindings ON and OFF -- and needs only an
# interpreter with sympy, never Python development artifacts. A dedicated
# cache variable also means it can be pointed elsewhere without touching the
# find_package(Python3) that the binding performs in the root CMakeLists (a
# second call there would reset the found-component set). When the spack env
# is activated its `python3` comes first on PATH, so the default search finds
# the view's interpreter -- the one whose site-packages carry py-sympy.
# Resolve codegen scripts for both in-tree and installed find_package(Alouette).
if(DEFINED PROJECT_SOURCE_DIR AND EXISTS "${PROJECT_SOURCE_DIR}/tools/codegen_free_energy.py")
  set(_alouette_default_fe_script "${PROJECT_SOURCE_DIR}/tools/codegen_free_energy.py")
  set(_alouette_default_phys_script "${PROJECT_SOURCE_DIR}/tools/codegen_physics.py")
  set(_alouette_in_tree_codegen TRUE)
else()
  set(_alouette_default_fe_script "${ALOUETTE_TOOLS_DIR}/codegen_free_energy.py")
  set(_alouette_default_phys_script "${ALOUETTE_TOOLS_DIR}/codegen_physics.py")
  set(_alouette_in_tree_codegen FALSE)
endif()

set(ALOUETTE_CODEGEN_SCRIPT "${_alouette_default_fe_script}"
  CACHE FILEPATH "Path to the free-energy codegen script")
set(ALOUETTE_CODEGEN_PHYSICS_SCRIPT "${_alouette_default_phys_script}"
  CACHE FILEPATH "Path to the unified Schema v2 physics codegen script")

function(_alouette_require_codegen_sympy)
  get_property(_checked GLOBAL PROPERTY _ALOUETTE_CODEGEN_SYMPY_PYTHON)
  if(_checked AND _checked STREQUAL "${ALOUETTE_CODEGEN_PYTHON}")
    return()
  endif()
  if(NOT ALOUETTE_CODEGEN_PYTHON)
    find_program(ALOUETTE_CODEGEN_PYTHON
      NAMES python3 python
      DOC "Python >= 3.10 with sympy for Alouette codegen")
  endif()
  if(NOT ALOUETTE_CODEGEN_PYTHON)
    message(FATAL_ERROR
      "No Python interpreter was found for Alouette codegen. "
      "Set ALOUETTE_CODEGEN_PYTHON to a Python >= 3.10 with sympy.")
  endif()
  execute_process(
    COMMAND "${ALOUETTE_CODEGEN_PYTHON}" -c "import sympy"
    RESULT_VARIABLE _alouette_sympy_ok
    OUTPUT_QUIET ERROR_QUIET)
  if(NOT _alouette_sympy_ok EQUAL 0)
    message(FATAL_ERROR
      "ALOUETTE_CODEGEN_PYTHON (${ALOUETTE_CODEGEN_PYTHON}) cannot import "
      "sympy, which Alouette codegen requires at build time.")
  endif()
  message(STATUS "Alouette codegen interpreter: ${ALOUETTE_CODEGEN_PYTHON}")
  if(NOT Python3_EXECUTABLE)
    set(Python3_EXECUTABLE "${ALOUETTE_CODEGEN_PYTHON}" CACHE FILEPATH
        "Python interpreter (seeded from ALOUETTE_CODEGEN_PYTHON)")
  endif()
  set_property(GLOBAL PROPERTY _ALOUETTE_CODEGEN_SYMPY_PYTHON
               "${ALOUETTE_CODEGEN_PYTHON}")
endfunction()

if(_alouette_in_tree_codegen)
  _alouette_require_codegen_sympy()
endif()

function(alouette_codegen_free_energy target json_path)
  _alouette_require_codegen_sympy()
  if(NOT IS_ABSOLUTE "${json_path}")
    set(json_path "${CMAKE_CURRENT_SOURCE_DIR}/${json_path}")
  endif()

  get_filename_component(json_name "${json_path}" NAME_WE)
  set(out_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
  set(out_h "${out_dir}/free_energy_${json_name}.h")
  set(out_cxx "${out_dir}/free_energy_${json_name}.cxx")
  set(outputs "${out_h}" "${out_cxx}")

  add_custom_command(
    OUTPUT ${outputs}
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${out_dir}"
    COMMAND "${ALOUETTE_CODEGEN_PYTHON}" "${ALOUETTE_CODEGEN_SCRIPT}"
            "${json_path}" "${out_dir}"
    DEPENDS "${json_path}" "${ALOUETTE_CODEGEN_SCRIPT}"
    COMMENT "codegen free energy: ${json_name}"
    VERBATIM)

  target_sources(${target} PRIVATE ${outputs})
endfunction()

function(alouette_codegen_physics target json_path)
  cmake_parse_arguments(ARG "PLUGIN;HEADER_ONLY" "NAME" "" ${ARGN})
  if(ARG_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR
      "alouette_codegen_physics: unexpected arguments: ${ARG_UNPARSED_ARGUMENTS}")
  endif()
  _alouette_require_codegen_sympy()
  if(NOT ALOUETTE_CODEGEN_PHYSICS_SCRIPT OR
     NOT EXISTS "${ALOUETTE_CODEGEN_PHYSICS_SCRIPT}")
    message(FATAL_ERROR
      "Physics codegen script not found: '${ALOUETTE_CODEGEN_PHYSICS_SCRIPT}'.")
  endif()
  if(NOT IS_ABSOLUTE "${json_path}")
    set(json_path "${CMAKE_CURRENT_SOURCE_DIR}/${json_path}")
  endif()
  if(ARG_NAME)
    set(out_name "${ARG_NAME}")
  else()
    get_filename_component(out_name "${json_path}" NAME_WE)
  endif()
  set(out_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/${target}")
  set(out_h "${out_dir}/physics_${out_name}.h")
  set(outputs "${out_h}")
  set(extra_flags)
  if(ARG_HEADER_ONLY)
    list(APPEND extra_flags --header-only)
  else()
    set(out_cxx "${out_dir}/physics_${out_name}.cxx")
    list(APPEND outputs "${out_cxx}")
  endif()
  if(ARG_PLUGIN)
    list(APPEND extra_flags --plugin)
  endif()
  add_custom_command(
    OUTPUT ${outputs}
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${out_dir}"
    COMMAND "${ALOUETTE_CODEGEN_PYTHON}" "${ALOUETTE_CODEGEN_PHYSICS_SCRIPT}"
            "${json_path}" "${out_dir}" ${extra_flags}
    DEPENDS "${json_path}" "${ALOUETTE_CODEGEN_PHYSICS_SCRIPT}"
    COMMENT "codegen physics: ${out_name}"
    VERBATIM)
  target_sources(${target} PRIVATE ${outputs})
  target_include_directories(${target} PRIVATE "${out_dir}")
endfunction()
