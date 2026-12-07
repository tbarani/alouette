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
find_program(ALOUETTE_CODEGEN_PYTHON
  NAMES python3 python
  DOC "Python >= 3.10 with sympy, used at build time by the free-energy code generator; override to point at another interpreter")

if(NOT ALOUETTE_CODEGEN_PYTHON)
  message(FATAL_ERROR
    "No Python interpreter was found for the free-energy code generator. "
    "Set ALOUETTE_CODEGEN_PYTHON to a Python >= 3.10 with sympy, e.g. the "
    "spack env view's python3: -DALOUETTE_CODEGEN_PYTHON=<view>/bin/python3.")
endif()

# The configure-time smoke check: importing sympy is the codegen's only
# Python dependency, and a missing one must fail HERE (naming the variable
# and how to set it) rather than halfway through a build.
execute_process(
  COMMAND "${ALOUETTE_CODEGEN_PYTHON}" -c "import sympy"
  RESULT_VARIABLE ALOUETTE_SYMPY_OK
  OUTPUT_QUIET ERROR_QUIET)
if(NOT ALOUETTE_SYMPY_OK EQUAL 0)
  message(FATAL_ERROR
    "ALOUETTE_CODEGEN_PYTHON (${ALOUETTE_CODEGEN_PYTHON}) cannot import "
    "sympy, which the free-energy code generator requires at build time. "
    "Set it to a Python >= 3.10 with sympy, e.g. the spack env view's "
    "python3: -DALOUETTE_CODEGEN_PYTHON=<view>/bin/python3.")
endif()
message(STATUS "free-energy codegen interpreter: ${ALOUETTE_CODEGEN_PYTHON}")

# One ctest entry (codegen.rejects_unknown_symbol) runs the generator through
# Python3_EXECUTABLE, and with ALOUETTE_BUILD_PYTHON=OFF nothing else defines
# that name (the binding's find_package(Python3) is inside the binding block
# in the root CMakeLists). Seed it from the codegen interpreter -- the same
# interpreter the generator itself runs with -- non-FORCE, so an explicit
# -DPython3_EXECUTABLE still wins and a bindings-ON configure (whose
# find_package(Python3) ran first) is untouched.
if(NOT Python3_EXECUTABLE)
  set(Python3_EXECUTABLE "${ALOUETTE_CODEGEN_PYTHON}" CACHE FILEPATH
      "Python interpreter (seeded from ALOUETTE_CODEGEN_PYTHON when the bindings are OFF)")
endif()

set(ALOUETTE_CODEGEN_SCRIPT
  "${PROJECT_SOURCE_DIR}/tools/codegen_free_energy.py"
  CACHE FILEPATH "Path to the codegen script")

function(alouette_codegen_free_energy target json_path)
  if(NOT IS_ABSOLUTE "${json_path}")
    set(json_path "${CMAKE_CURRENT_SOURCE_DIR}/${json_path}")
  endif()

  get_filename_component(json_name "${json_path}" NAME_WE)
  set(out_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
  set(out_h "${out_dir}/free_energy_${json_name}.h")
  set(out_cxx "${out_dir}/free_energy_${json_name}.cxx")
  set(outputs "${out_h}" "${out_cxx}")
  if(ALOUETTE_HAVE_GPU)
    list(APPEND outputs "${out_dir}/cuda_free_energy_${json_name}.cxx")
    set(cuda_flag --cuda)
  endif()

  # The real generated files are the OUTPUT. Listing the header as well as the
  # .cxx gives CMake a complete dependency graph (and lets consumers depend on
  # the header). No stamp files: the outputs are the artifacts.
  add_custom_command(
    OUTPUT ${outputs}
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${out_dir}"
    COMMAND "${ALOUETTE_CODEGEN_PYTHON}" "${ALOUETTE_CODEGEN_SCRIPT}"
            "${json_path}" "${out_dir}" ${cuda_flag}
    DEPENDS "${json_path}" "${ALOUETTE_CODEGEN_SCRIPT}"
    COMMENT "codegen free energy: ${json_name}"
    VERBATIM)

  # Attaching both generated files to the target wires the custom command in.
  target_sources(${target} PRIVATE ${outputs})
endfunction()
