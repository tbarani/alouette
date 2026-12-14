# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# alouette library --------------------------------------------------------
add_library(alouette_core
  core/Runtime.cxx
  core/DeviceRuntime.cxx
  core/BuildInfo.cxx
  core/Field.cxx
  core/FieldOps.cxx
  fft/CudaFft.cxx
  core/SpectralGrid.cxx
  core/Anderson.cxx
  core/FlexibleGmres.cxx
  core/CellSupport.cxx
  core/Collective.cxx
  core/BoundaryGrid.cxx
  core/SlabHalo2D.cxx
  core/FVOperator2D.cxx
  core/ConjugateGradient.cxx
  homogenization/thermal/GreenOperator.cxx
  homogenization/CellFft.cxx
  homogenization/thermal/ThermalCell.cxx
  homogenization/mechanics/GreenOperator.cxx
  homogenization/mechanics/MechanicsCell.cxx
  homogenization/mechanics/IsotropicLaw.cxx
  fft/HeffteBackend.cxx
  fft/RealTransform.cxx
  fft/DistributedRealTransform.cxx
  io/vti.cxx
  io/pvd.cxx
  io/pvti.cxx
  io/xdmf.cxx
  io/Output.cxx
  io/Checkpoint.cxx
  io/BoundaryPoreIO.cxx
  io/RunManifest.cxx
  io/voxel.cxx
  io/png.cxx
  time/AdamsBashforthMoulton.cxx
  time/BoundaryPoreSolver.cxx
  time/BoundaryPoreLaggedStep.cxx
  time/BoundaryPoreInitialization.cxx
  time/JointPoreOperator.cxx
  time/BoundaryPoreJointStep.cxx
  time/StabilizedSemiImplicit.cxx
  time/CudaStep.cxx
  time/WorkloadReport.cxx
  models/ThermalPhaseField.cxx
  models/PhysicsIdentity.cxx
  models/PoreMigration.cxx
  models/PoreMigrationAffine.cxx
  models/PoreMigrationConstitutive.cxx
  models/PoreMigrationDynamics.cxx
  coupling/alouette_micro.cxx
)
add_library(alouette::core ALIAS alouette_core)
set_target_properties(alouette_core PROPERTIES
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR}
  EXPORT_NAME core
)

# Recheck Git on each build, not only on configure. configure_file preserves
# the generated header's timestamp unless its content changes.
configure_file("${PROJECT_SOURCE_DIR}/cmake/BuildStamp.cmake.in"
               "${CMAKE_CURRENT_BINARY_DIR}/BuildStamp.cmake" @ONLY)
add_custom_target(alouette_build_stamp
  COMMAND ${CMAKE_COMMAND} -P "${CMAKE_CURRENT_BINARY_DIR}/BuildStamp.cmake"
  BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/provenance/BuildStamp.h"
  VERBATIM)
add_dependencies(alouette_core alouette_build_stamp)
target_include_directories(alouette_core PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/provenance)
set_source_files_properties(core/BuildInfo.cxx PROPERTIES
  COMPILE_DEFINITIONS "ALOUETTE_BUILD_CONFIGURATION=\"$<CONFIG>\"")

target_link_libraries(alouette_core
  PUBLIC
    Kokkos::kokkos
    Heffte::Heffte
    MPI::MPI_CXX
    nlohmann_json::nlohmann_json
    HDF5::HDF5
  PRIVATE
    # FFTW directly, for the real-to-real transforms of the mixed-boundary
    # path (fft/RealTransform.cxx). See the discovery block in the root
    # CMakeLists: heFFTe's linkage is not a public-transitive promise.
    # PRIVATE because fftw3.h stays out of the public headers entirely --
    # RealTransform.h carries an opaque pimpl, exactly like Field.h.
    # The imported target from cmake/FindFFTW3.cmake, never an absolute path: a
    # static build carries this into INTERFACE_LINK_LIBRARIES as
    # $<LINK_ONLY:FFTW3::FFTW3>, so the installed export names a target that
    # AlouetteConfig.cmake re-creates with find_dependency(FFTW3) instead of
    # baking the build host's spack view.
    FFTW3::FFTW3
    # zlib, for the PNG reader (io/png.cxx): the deflate primitive the PNG
    # spec mandates -- NOT an image library. Measured: libhdf5.so's
    # DT_NEEDED already loads libz.so.1, so no new library enters the
    # process; the CMake-level visibility is what is new. The view's libz is
    # zlib-ng in compat mode (crc32/inflate/inflateInit_/zlibVersion present
    # unmangled -- the opposite of the MKL case). PRIVATE: zlib must not leak
    # into the public headers (io/png.h includes none of it).
    ZLIB::ZLIB
    # libpng for io/png.cxx (PRIVATE: <png.h> stays out of public headers).
    PNG::PNG
)

target_include_directories(alouette_core
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    "${FFTW3_INCLUDE_DIR}"
)

# The M6 composite-voxel module (docs/DESIGN_M6_PIPELINE.md D1): the
# phase-field-to-property precompute + the laminate law. Globs like
# materials/ (CONFIGURE_DEPENDS): the sources arrive with the implementation
# waves, and the glob keeps the configure green through the window. Depends
# on core + fft only (D1, R14a) -- never the solvers; the solvers consume
# its output as plain property fields / a LocalLaw.
file(GLOB ALOUETTE_COMPOSITE_SOURCES CONFIGURE_DEPENDS
     homogenization/composite/*.cxx)
if(ALOUETTE_COMPOSITE_SOURCES)
  target_sources(alouette_core PRIVATE ${ALOUETTE_COMPOSITE_SOURCES})
endif()

# The mixed-boundary source-driven thermal module
# (docs/HANDOFF_NONPERIODIC_BC.md section 5). `thermal/` here is a SOURCE-DRIVEN
# PDE service -- -div(k grad T) = S with boundary data -- and is NOT the M4
# homogenization module: no unit loads, no effective properties, no
# source-free cell problem. The CUDA companions are registered only below.
target_sources(alouette_core PRIVATE thermal/BoundaryConduction.cxx)

# The MFront/MGIS constitutive interface (M5 D10): materials/ compiles into
# alouette_core ONLY under ALOUETTE_WITH_MGIS=ON. The glob means the sources
# arrive with the adapter, never a stub. The link is PUBLIC -- materials/
# MgisLaw.h includes the MGIS headers (the HeffteBackend.h precedent), so
# every consumer of that header needs the include path -- and
# ALOUETTE_HAVE_MGIS=1 is an INTERFACE define so the frontends can refuse
# their MGIS flags politely under OFF.
if(ALOUETTE_WITH_MGIS)
  file(GLOB ALOUETTE_MATERIALS_SOURCES CONFIGURE_DEPENDS materials/*.cxx)
  if(ALOUETTE_MATERIALS_SOURCES)
    target_sources(alouette_core PRIVATE ${ALOUETTE_MATERIALS_SOURCES})
  endif()
  target_link_libraries(alouette_core PUBLIC mgis::MFrontGenericInterface)
  target_compile_definitions(alouette_core INTERFACE ALOUETTE_HAVE_MGIS=1)
endif()

# The GPU gate (root CMakeLists, ALOUETTE_WITH_GPU). ON: ALOUETTE_HAVE_GPU=1 is
# a PUBLIC capability define for both implementation and consumers;
# this does not imply a device-ready solver. cudart is PUBLIC because
# device code is instantiated in consumer TUs. Host storage/execution is explicit
# and independent of Kokkos' default device type, in both build configurations.
if(ALOUETTE_HAVE_GPU)
  target_sources(alouette_core PRIVATE core/CudaFlexibleGmres.cxx
                                       core/CudaPhysicalRows.cxx
                                       models/CudaThermalPhaseField.cxx
                                       models/CudaFissionGas.cxx
                                       models/CudaPoreMigration.cxx
                                       fft/CudaRealTransform.cxx
                                       time/CudaJointPoreOperator.cxx
                                       time/CudaBoundaryPore.cxx
                                       thermal/CudaBoundaryStencil.cxx
                                       thermal/CudaBoundaryConduction.cxx)
  target_compile_definitions(alouette_core PUBLIC ALOUETTE_HAVE_GPU=1)
  if(ALOUETTE_GPU_BACKEND STREQUAL "CUDA")
    target_compile_definitions(alouette_core PRIVATE ALOUETTE_GPU_BACKEND_CUDA=1)
    target_link_libraries(alouette_core PRIVATE CUDA::cudart CUDA::cufft)
    if(UNIX)
      # nvcc treats the toolkit library directory as implicit, so CMake's
      # automatic build rpath may omit it. Carry the actual runtime directory to
      # core consumers without exposing CUDA headers on the PUBLIC interface.
      target_link_options(alouette_core PUBLIC
        "$<BUILD_INTERFACE:LINKER:-rpath,$<TARGET_FILE_DIR:CUDA::cudart>>")
    endif()
  elseif(ALOUETTE_GPU_BACKEND STREQUAL "HIP")
    target_compile_definitions(alouette_core PRIVATE ALOUETTE_GPU_BACKEND_HIP=1)
  elseif(ALOUETTE_GPU_BACKEND STREQUAL "SYCL")
    target_compile_definitions(alouette_core PRIVATE ALOUETTE_GPU_BACKEND_SYCL=1)
  endif()
endif()

# Generated free-energy models via the sympy codegen -----------------------
# Every free_energies/*.json is compiled into alouette_core as a Model.
include(AlouetteCodegen)

file(GLOB ALOUETTE_FREE_ENERGIES CONFIGURE_DEPENDS
     "${PROJECT_SOURCE_DIR}/free_energies/*.json")
if(NOT ALOUETTE_FREE_ENERGIES)
  message(FATAL_ERROR "No free-energy JSONs found in free_energies/.")
endif()
foreach(fe_json IN LISTS ALOUETTE_FREE_ENERGIES)
  alouette_codegen_free_energy(alouette_core "${fe_json}")
endforeach()

# The model registry, generated from the same declarations. The CLI used to
# resolve names through a hand-written if-chain, and it drifted: five of nine
# declarations were unreachable from the command line, including both benchmark
# models, and the only symptom was "unknown model name". Generating it means a
# declaration is selectable because it exists.
set(ALOUETTE_REGISTRY_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(ALOUETTE_REGISTRY_H "${ALOUETTE_REGISTRY_DIR}/free_energy_registry.h")
set(ALOUETTE_REGISTRY_CXX "${ALOUETTE_REGISTRY_DIR}/free_energy_registry.cxx")
set(registry_outputs "${ALOUETTE_REGISTRY_H}" "${ALOUETTE_REGISTRY_CXX}")
if(ALOUETTE_HAVE_GPU)
  list(APPEND registry_outputs "${ALOUETTE_REGISTRY_DIR}/cuda_free_energy_registry.cxx")
  set(registry_cuda_flag --cuda)
  target_include_directories(alouette_core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/models")
endif()
add_custom_command(
  OUTPUT ${registry_outputs}
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${ALOUETTE_REGISTRY_DIR}"
  # ALOUETTE_CODEGEN_PYTHON is the codegen interpreter discovered by
  # cmake/AlouetteCodegen.cmake: the registry generator reads the same
  # free-energy JSONs (and imports sympy), and it must keep working in a
  # C++-only configure, where no Python3 discovery runs at all.
  COMMAND "${ALOUETTE_CODEGEN_PYTHON}"
          "${PROJECT_SOURCE_DIR}/tools/codegen_registry.py"
          ${registry_cuda_flag} "${ALOUETTE_REGISTRY_DIR}" ${ALOUETTE_FREE_ENERGIES}
  DEPENDS ${ALOUETTE_FREE_ENERGIES}
          "${PROJECT_SOURCE_DIR}/tools/codegen_registry.py"
  COMMENT "codegen model registry"
  VERBATIM)
target_sources(alouette_core PRIVATE ${registry_outputs})

set(ALOUETTE_TEST6_H "${CMAKE_CURRENT_BINARY_DIR}/generated/pore_test6_generated.h")
add_custom_command(
  OUTPUT "${ALOUETTE_TEST6_H}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
  COMMAND "${ALOUETTE_CODEGEN_PYTHON}"
          "${PROJECT_SOURCE_DIR}/tools/codegen_pore_test6.py" "${ALOUETTE_TEST6_H}"
  DEPENDS "${PROJECT_SOURCE_DIR}/tools/codegen_pore_test6.py"
          "${PROJECT_SOURCE_DIR}/tools/pore_test6_laws.json"
  COMMENT "codegen test6 joint constitutive derivatives"
  VERBATIM)
target_sources(alouette_core PRIVATE "${ALOUETTE_TEST6_H}")

# The fission-gas thermodynamics (stage 1) and the switching weight, the
# barrier and the pointwise force (stage 2): SymPy-generated headers the
# fission-gas model includes. They are NOT free energies: their derivatives
# come from their own generators, and the model that uses them is
# hand-written (models/FissionGas.cxx), because a fission-gas run is a new
# KIND of PDE and not a new JSON.
#
# The interpolation generator imports the thermodynamics generator, so a
# change in the thermodynamics must regenerate the composite header too.
set(ALOUETTE_FISSION_THERMO_H
    "${CMAKE_CURRENT_BINARY_DIR}/generated/fission_gas_thermodynamics.h")
set(ALOUETTE_FISSION_INTERP_H
    "${CMAKE_CURRENT_BINARY_DIR}/generated/fission_gas_interpolation.h")
add_custom_command(
  OUTPUT "${ALOUETTE_FISSION_THERMO_H}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory
          "${CMAKE_CURRENT_BINARY_DIR}/generated"
  COMMAND "${ALOUETTE_CODEGEN_PYTHON}"
          "${PROJECT_SOURCE_DIR}/tools/codegen_fission_gas_thermodynamics.py"
          "${ALOUETTE_FISSION_THERMO_H}"
  DEPENDS "${PROJECT_SOURCE_DIR}/tools/codegen_fission_gas_thermodynamics.py"
  COMMENT "codegen fission-gas thermodynamics"
  VERBATIM)
add_custom_command(
  OUTPUT "${ALOUETTE_FISSION_INTERP_H}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory
          "${CMAKE_CURRENT_BINARY_DIR}/generated"
  COMMAND "${ALOUETTE_CODEGEN_PYTHON}"
          "${PROJECT_SOURCE_DIR}/tools/codegen_fission_gas_interpolation.py"
          "${ALOUETTE_FISSION_INTERP_H}"
  DEPENDS "${PROJECT_SOURCE_DIR}/tools/codegen_fission_gas_interpolation.py"
          "${PROJECT_SOURCE_DIR}/tools/codegen_fission_gas_thermodynamics.py"
  COMMENT "codegen fission-gas interpolation and force"
  VERBATIM)
target_sources(alouette_core PRIVATE models/FissionGas.cxx
                                     "${ALOUETTE_FISSION_THERMO_H}"
                                     "${ALOUETTE_FISSION_INTERP_H}")
if(ALOUETTE_HAVE_GPU)
  # Additive device companions. They include the Host generated headers for
  # the shared POD structs and reuse the SAME symbolic expressions; the Host
  # headers above are emitted byte-identically and nothing selects them from
  # the solver. The fission-gas model still refuses CUDA construction until
  # its own gates land.
  set(cuda_fission_thermo_h
      "${CMAKE_CURRENT_BINARY_DIR}/generated/cuda_fission_gas_thermodynamics.h")
  set(cuda_fission_interp_h
      "${CMAKE_CURRENT_BINARY_DIR}/generated/cuda_fission_gas_interpolation.h")
  add_custom_command(
    OUTPUT "${cuda_fission_thermo_h}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMAND "${ALOUETTE_CODEGEN_PYTHON}"
            "${PROJECT_SOURCE_DIR}/tools/codegen_fission_gas_thermodynamics.py"
            "${cuda_fission_thermo_h}" --device
    DEPENDS "${PROJECT_SOURCE_DIR}/tools/codegen_fission_gas_thermodynamics.py"
    COMMENT "codegen CUDA fission-gas thermodynamics"
    VERBATIM)
  add_custom_command(
    OUTPUT "${cuda_fission_interp_h}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMAND "${ALOUETTE_CODEGEN_PYTHON}"
            "${PROJECT_SOURCE_DIR}/tools/codegen_fission_gas_interpolation.py"
            "${cuda_fission_interp_h}" --device
    DEPENDS "${PROJECT_SOURCE_DIR}/tools/codegen_fission_gas_interpolation.py"
            "${PROJECT_SOURCE_DIR}/tools/codegen_fission_gas_thermodynamics.py"
    COMMENT "codegen CUDA fission-gas interpolation and force"
    VERBATIM)
  target_sources(alouette_core PRIVATE "${cuda_fission_thermo_h}"
                                       "${cuda_fission_interp_h}")
endif()

# Executable ---------------------------------------------------------------
# fission_gas_run.cxx is the stage-5 fission-gas command's own TU
# (docs/DESIGN_STAGE5_MULTID.md); pore_migration_run.cxx is the M-c
# pore-migration command's (docs/DESIGN_PORE_MIGRATION.md section 10); main.cxx
# dispatches to each before its own Runtime::init.
add_executable(alouette cli/main.cxx cli/Arguments.cxx cli/CliCommon.cxx
                        cli/PeriodicRunner.cxx cli/fission_gas_run.cxx
                        cli/pore_migration_run.cxx cli/boundary_pore_run.cxx)
target_link_libraries(alouette PRIVATE alouette_core)
# The CLI includes generated free-energy headers, so it must wait for the
# codegen custom commands wired into alouette_core.
add_dependencies(alouette alouette_core)

# The S1 offline batch (docs/DESIGN_SLOTH_COUPLING.md 3.10 and 6): reads a
# macro dump, solves one M4 cell per material point through the FROZEN C ABI,
# and writes the lambda*(t) response table. It links the library for the ABI's
# implementation only -- no CLI, no Python, no coupling view: the offline
# variant's whole point is that the two sides exchange text, not a runtime.
add_executable(alouette_offline_batch offline/batch.cxx)
target_link_libraries(alouette_offline_batch PRIVATE alouette_core)
add_dependencies(alouette_offline_batch alouette_core)

# Install & export ---------------------------------------------------------
install(TARGETS alouette_core alouette alouette_offline_batch
  EXPORT AlouetteTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/alouette"
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT AlouetteTargets
  FILE AlouetteTargets.cmake
  NAMESPACE alouette::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Alouette)
