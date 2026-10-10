# alouette library --------------------------------------------------------
add_library(alouette_core
  core/Runtime.cxx
  core/Field.cxx
  core/SpectralGrid.cxx
  fft/HeffteBackend.cxx
  io/vti.cxx
  io/pvd.cxx
  io/pvti.cxx
  io/Output.cxx
  io/Checkpoint.cxx
  time/AdamsBashforthMoulton.cxx
  time/StabilizedSemiImplicit.cxx
)

target_link_libraries(alouette_core
  PUBLIC
    Kokkos::kokkos
    Heffte::Heffte
    MPI::MPI_CXX
    nlohmann_json::nlohmann_json
    HDF5::HDF5
)

target_include_directories(alouette_core
  PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_CURRENT_BINARY_DIR}/generated
)

# Generated free-energy models via the sympy codegen -----------------------
# Every free_energies/*.json is compiled into alouette_core as a Model.
include(AlouetteCodegen)

file(GLOB ALOUETTE_FREE_ENERGIES CONFIGURE_DEPENDS
     "${CMAKE_SOURCE_DIR}/free_energies/*.json")
if(NOT ALOUETTE_FREE_ENERGIES)
  message(FATAL_ERROR "No free-energy JSONs found in free_energies/.")
endif()
foreach(fe_json IN LISTS ALOUETTE_FREE_ENERGIES)
  alouette_codegen_free_energy("${fe_json}")
endforeach()

# Executable ---------------------------------------------------------------
add_executable(alouette cli/main.cxx)
target_link_libraries(alouette PRIVATE alouette_core)
# The CLI includes generated free-energy headers, so it must wait for the
# codegen custom commands wired into alouette_core.
add_dependencies(alouette alouette_core)
