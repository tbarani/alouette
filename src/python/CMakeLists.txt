# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# The Python module. Built only when ALOUETTE_BUILD_PYTHON is ON and
# pybind11 was found (the root CMakeLists gates that).
#
# M8.0.3 ships a stub module that exports the Runtime surface (init,
# finalize, rank, size) plus the generated model registry, and proves the
# pybind11 3 x Python 3.14 x gcc 13.3 pairing in-tree. The real binding
# lands in M8.1 (docs/DEVELOPMENT_PLAN.md sec M8; the layout decision is
# docs/DESIGN_M8_PYTHON.md sec 4.1).
#
# Containment rule (docs/DESIGN_M8_PYTHON.md sec 4.1): <pybind11/...> is
# included in TUs under this directory ONLY. alouette_core never sees it,
# and this module never includes HeffteBackend.h.

# CMake target name is `alouette_py` to avoid collision with the CLI
# executable `alouette` in src/CMakeLists.txt. The OUTPUT_NAME makes the
# importable file `alouette*.so`, and the PYBIND11_MODULE macro inside
# the TU defines PyInit_alouette -- the import name matches the file.
pybind11_add_module(alouette_py
  module.cxx
)

target_link_libraries(alouette_py
  PRIVATE
    alouette_core
)

set_target_properties(alouette_py PROPERTIES
  OUTPUT_NAME alouette
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python"
)

# The binding TUs include <pybind11/...> headers. They must also see the
# alouette public headers (already on alouette_core PUBLIC) and the
# generated free-energy registry header (also PUBLIC on alouette_core via
# the build/include dir).
