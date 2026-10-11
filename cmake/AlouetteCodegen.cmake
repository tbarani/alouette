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
#   alouette_codegen_free_energy(<path-to-json>)
# which must be called from the same directory scope that defines the
# `alouette_core` target (src/CMakeLists.txt) so the generated .cxx can be
# attached to it. The generated files land in
# <current-binary-dir>/generated and are compiled into alouette_core.

find_package(Python3 COMPONENTS Interpreter REQUIRED)

# Prefer the spack env view's python if it exists and has sympy. The
# view's python ships with py-sympy in its site-packages, so the codegen
# subprocess (run via this interpreter) can `import sympy` without any
# extra PYTHONPATH. Without this, `find_package(Python3)` may pick a
# spack-built `python@X.Y` whose site-packages don't include the env's
# py-sympy, and the codegen step fails with "cannot import sympy".
set(ALOUETTE_VIEW_PY
    "${CMAKE_SOURCE_DIR}/.spack-env/view/bin/python3")
if(EXISTS "${ALOUETTE_VIEW_PY}")
  execute_process(
    COMMAND "${ALOUETTE_VIEW_PY}" -c "import sympy"
    RESULT_VARIABLE ALOUETTE_VIEW_SYMPY_OK
    OUTPUT_QUIET ERROR_QUIET)
  if(ALOUETTE_VIEW_SYMPY_OK EQUAL 0)
    set(Python3_EXECUTABLE "${ALOUETTE_VIEW_PY}" CACHE FILEPATH
        "Python interpreter for the codegen (overridden by env view)" FORCE)
  endif()
endif()

# Fail early if the chosen interpreter cannot import sympy (the codegen dependency).
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c "import sympy"
  RESULT_VARIABLE ALOUETTE_SYMPY_OK
  OUTPUT_QUIET ERROR_QUIET)
if(NOT ALOUETTE_SYMPY_OK EQUAL 0)
  message(FATAL_ERROR
    "The Python interpreter found by CMake (${Python3_EXECUTABLE}) cannot "
    "import sympy. Free-energy codegen needs the spack env's py-sympy. "
    "Re-run inside the spack environment, or pass "
    "-DPython3_EXECUTABLE=<env-view>/bin/python3.")
endif()

set(ALOUETTE_CODEGEN_SCRIPT
  "${CMAKE_SOURCE_DIR}/tools/codegen_free_energy.py"
  CACHE FILEPATH "Path to the codegen script")

function(alouette_codegen_free_energy json_path)
  if(NOT IS_ABSOLUTE "${json_path}")
    set(json_path "${CMAKE_CURRENT_SOURCE_DIR}/${json_path}")
  endif()

  get_filename_component(json_name "${json_path}" NAME_WE)
  set(out_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
  set(out_h "${out_dir}/free_energy_${json_name}.h")
  set(out_cxx "${out_dir}/free_energy_${json_name}.cxx")

  # The real generated files are the OUTPUT. Listing the header as well as the
  # .cxx gives CMake a complete dependency graph (and lets consumers depend on
  # the header). No stamp files: the outputs are the artifacts.
  add_custom_command(
    OUTPUT "${out_h}" "${out_cxx}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${out_dir}"
    COMMAND "${Python3_EXECUTABLE}" "${ALOUETTE_CODEGEN_SCRIPT}"
            "${json_path}" "${out_dir}"
    DEPENDS "${json_path}" "${ALOUETTE_CODEGEN_SCRIPT}"
    COMMENT "codegen free energy: ${json_name}"
    VERBATIM)

  # Attaching both generated files to the target wires the custom command in.
  target_sources(alouette_core PRIVATE "${out_cxx}" "${out_h}")
endfunction()
