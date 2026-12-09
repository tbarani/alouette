# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
@PACKAGE_INIT@

include(CMakeFindDependencyMacro)

find_dependency(Kokkos 4)
find_dependency(Heffte 2.4)
find_dependency(MPI)
find_dependency(nlohmann_json 3)
set(HDF5_PREFER_PARALLEL TRUE)
find_dependency(HDF5 COMPONENTS C)
find_dependency(ZLIB)
find_dependency(PNG)

set(ALOUETTE_WITH_GPU @ALOUETTE_WITH_GPU@)
set(ALOUETTE_WITH_MGIS @ALOUETTE_WITH_MGIS@)

if(ALOUETTE_WITH_GPU)
  find_dependency(CUDAToolkit)
endif()

if(ALOUETTE_WITH_MGIS)
  find_dependency(MFrontGenericInterface CONFIG PATH_SUFFIXES share/mgis/cmake)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/AlouetteTargets.cmake")
check_required_components(Alouette)
