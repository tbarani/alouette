# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# The Python module. Built only when ALOUETTE_BUILD_PYTHON is ON and
# pybind11 was found (the root CMakeLists gates that).
#
# M8.1 ships the full binding: module (Runtime + registry), Grid, Model,
# Solver. The binding TUs are split per class (docs/DESIGN_M8_PYTHON.md
# sec 4.1) and each is a thin pybind11 class_<> block; module.cxx calls
# the per-class bind_* helpers in its PYBIND11_MODULE invocation.
#
# Containment rule (docs/DESIGN_M8_PYTHON.md sec 4.1): <pybind11/...> is
# included in TUs under this directory ONLY. alouette_core never sees it,
# and this module never includes HeffteBackend.h.

# CMake target name is `alouette_py` to avoid collision with the CLI
# executable `alouette` in src/CMakeLists.txt. The OUTPUT_NAME makes the
# importable file `alouette*.so`, and the PYBIND11_MODULE macro inside
# the TU defines PyInit_alouette -- the import name matches the file.
# A CUDA-enabled Kokkos can route even a Host build through nvcc. GCC LTO on
# these objects merges nvcc's fatbinData symbols and fails at the Python link.
# Disable pybind11's optional LTO/strip extras for this dependency combination,
# not globally for CPU-only builds.
set(_alouette_python_extras)
if(Kokkos_ENABLE_CUDA)
  list(APPEND _alouette_python_extras NO_EXTRAS)
endif()
pybind11_add_module(alouette_py ${_alouette_python_extras}
  module.cxx
  grid.cxx
  model.cxx
  thermal.cxx
  fission_gas.cxx
  voxel.cxx
  thermalcell.cxx
  mechanics.cxx
  problems.cxx
  solver.cxx
  output.cxx
  equations.cxx
)

target_link_libraries(alouette_py
  PRIVATE
    alouette_core
)

target_include_directories(alouette_py PRIVATE
  "${PROJECT_SOURCE_DIR}/include/internal"
)

set_target_properties(alouette_py PROPERTIES
  OUTPUT_NAME _alouette
  LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/python/alouette"
)

add_custom_command(
  TARGET alouette_py POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${PROJECT_BINARY_DIR}/python/alouette"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${PROJECT_SOURCE_DIR}/python/alouette/__init__.py"
    "${PROJECT_BINARY_DIR}/python/alouette/__init__.py"
  COMMENT "Staging python/alouette/__init__.py"
  VERBATIM
)

# The binding TUs include <pybind11/...> headers. They must also see the
# alouette public headers (already on alouette_core PUBLIC) and the
# generated free-energy registry header (also PUBLIC on alouette_core via
# the build/include dir).
#
# FindPython3 in the spack-env context resolves the Python include dir
# to the concretized spec's internal prefix (e.g.
# <spack-prefix>/opt/spack/.../python-3.14.5-.../include/python3.14)
# rather than the view. The actual headers live in the view at
# .spack-env/view/include/python3.14/, and pybind11/numpy.h needs them.
# Force the module's include path and library to the view's locations.
target_include_directories(alouette_py PRIVATE ${Python3_INCLUDE_DIRS})
if(Python3_LIBRARY_DIRS)
  target_link_directories(alouette_py PRIVATE ${Python3_LIBRARY_DIRS})
elseif(EXISTS "${PROJECT_SOURCE_DIR}/.spack-env/view/lib")
  target_link_directories(alouette_py PRIVATE
    "${PROJECT_SOURCE_DIR}/.spack-env/view/lib")
endif()
