# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# alouette library --------------------------------------------------------
add_library(alouette_core
  core/Runtime.cxx
  core/DeviceRuntime.cxx
  core/BuildInfo.cxx
  core/Field.cxx
  core/FieldOps.cxx
  core/Parameters.cxx
  core/ScalarExpr.cxx
  core/Coefficient.cxx
  core/FieldState.cxx
  fft/FieldFft.cxx
  fft/SpectralOperators.cxx
  fft/FieldFftHostPlan.cxx
  fft/BatchedR2C.cxx
  fft/FieldRealTransform.cxx
  core/SpectralGrid.cxx
  core/Anderson.cxx
  core/FlexibleGmres.cxx
  core/DeviceFlexibleGmres.cxx
  core/CellSupport.cxx
  core/Collective.cxx
  core/BoundaryGrid.cxx
  core/DevicePhysicalRows.cxx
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
  io/RunManifest.cxx
  io/voxel.cxx
  io/VoxelPhaseMap.cxx
  io/png.cxx
  time/AdamsBashforthMoulton.cxx
  time/AdaptiveTimeController.cxx
  time/ImexBdf2.cxx
  time/StabilizedSemiImplicit.cxx
  time/DeviceStep.cxx
  time/WorkloadReport.cxx
  models/ThermalPhaseField.cxx
  models/PhysicsIdentity.cxx
  physics/PhysicsPlugin.cxx
  physics/PhysicsPluginCache.cxx
  physics/MaterialLaw.cxx
  physics/ComposedModel.cxx
  equations/EquationSystem.cxx
  equations/EquationResolver.cxx
  equations/Runtime.cxx
  equations/RuntimeMacros.cxx
  equations/RuntimePlan.cxx
  assembly/BoundaryFvLowering.cxx
  assembly/SpectralAssembly.cxx
  problems/PostProcessing.cxx
  problems/Problem.cxx
  problems/Coupling.cxx
  problems/SpectralEvolutionProblem.cxx
  problems/BoundaryAssembly.cxx
  problems/BoundaryEvolutionProblem.cxx
  problems/SteadyConductionProblem.cxx
  problems/HomogenizationProblem.cxx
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
    ${CMAKE_DL_LIBS}
)

# The DIRECT host FFT backend (root CMakeLists: ALOUETTE_HOST_FFT_BACKEND).
# FFTW builds link FFTW3::FFTW3 privately for fft/RealTransform.cxx
# (fftw_plan_many_r2r) and fft/BatchedR2C.cxx (fftw_plan_many_dft_r2c/c2r).
# PRIVATE because fftw3.h stays out of the public headers entirely --
# RealTransform.h carries an opaque pimpl, exactly like Field.h.
# The imported target from cmake/FindFFTW3.cmake, never an absolute path: a
# static build carries this into INTERFACE_LINK_LIBRARIES as
# $<LINK_ONLY:FFTW3::FFTW3>, so the installed export names a target that
# AlouetteConfig.cmake re-creates with find_dependency(FFTW3) instead of
# baking the build host's spack view. POCKETFFT builds link nothing: the
# header is vendored under include/internal/fft/third_party/pocketfft/ and compiled into
# these two translation units only, with POCKETFFT_NO_MULTITHREADING to match
# the single-thread-per-rank execution model (OMP_NUM_THREADS=1).
if(ALOUETTE_WITH_FFTW)
  target_link_libraries(alouette_core PRIVATE FFTW3::FFTW3)
  target_include_directories(alouette_core PRIVATE "${FFTW3_INCLUDE_DIR}")
  target_compile_definitions(alouette_core PRIVATE ALOUETTE_HOST_FFT_FFTW=1)
else()
  target_compile_definitions(alouette_core PRIVATE
    ALOUETTE_HOST_FFT_POCKETFFT=1 POCKETFFT_NO_MULTITHREADING POCKETFFT_CACHE_SIZE=16)
endif()

# Codegen interpreter discovery MUST happen before the JIT defaults below:
# include(AlouetteCodegen) runs _alouette_require_codegen_sympy() at include
# time, and the set_source_files_properties further down bakes
# ALOUETTE_JIT_PYTHON=\"${ALOUETTE_CODEGEN_PYTHON}\" into PhysicsPluginCache.cxx.
# The include previously sat with the free-energy section, AFTER that bake, so
# a fresh configure baked an empty ALOUETTE_JIT_PYTHON and wave1.physics_plugin
# / wave5.problems_api failed at runtime until the configure was re-run once
# (warm cache). Measured 2026-12-24 on a fresh build-mgis. Re-includes (tests/)
# are idempotent: the discovery guards on a global property.
include(AlouetteCodegen)

# Opt-in cached JIT plugin compilation paths (Wave 1 PhysicsPluginCache).
set(_alouette_jit_includes "")
foreach(_jit_tgt Kokkos::kokkos nlohmann_json::nlohmann_json)
  if(TARGET ${_jit_tgt})
    get_target_property(_jit_dirs ${_jit_tgt} INTERFACE_INCLUDE_DIRECTORIES)
    if(_jit_dirs)
      foreach(_d ${_jit_dirs})
        if(_d MATCHES "^\\$<BUILD_INTERFACE:(.*)>$")
          set(_d "${CMAKE_MATCH_1}")
        elseif(_d MATCHES "^\\$<")
          continue()
        endif()
        list(APPEND _alouette_jit_includes "${_d}")
      endforeach()
    endif()
  endif()
endforeach()
if(EXISTS "${PROJECT_SOURCE_DIR}/.spack-env/view/include")
  list(APPEND _alouette_jit_includes "${PROJECT_SOURCE_DIR}/.spack-env/view/include")
endif()
list(REMOVE_DUPLICATES _alouette_jit_includes)
string(JOIN ";" _alouette_jit_includes_str ${_alouette_jit_includes})
# The C++ side splits ALOUETTE_JIT_EXTRA_INCLUDE_DIRS on ';' (PhysicsPluginCache.cxx),
# so the joined value must keep literal semicolons. Escaped as \; they survive both
# CMake list semantics (single COMPILE_DEFINITIONS entry) and shell quoting; unescaped,
# any list with more than one entry split the -D flag and broke the compile with
# "/bin/sh: Syntax error: Unterminated quoted string" (measured 2026-12-24 on
# build-gnu-ompi5, where Kokkos/nlohmann export view include dirs unlike the
# single-entry .spack-env build tree).
string(REPLACE ";" "\\;" _alouette_jit_includes_str "${_alouette_jit_includes_str}")
set_source_files_properties(physics/PhysicsPluginCache.cxx PROPERTIES
  COMPILE_DEFINITIONS
    "ALOUETTE_JIT_CXX=\"${CMAKE_CXX_COMPILER}\";ALOUETTE_JIT_PYTHON=\"${ALOUETTE_CODEGEN_PYTHON}\";ALOUETTE_JIT_CODEGEN_SCRIPT=\"${PROJECT_SOURCE_DIR}/tools/codegen_physics.py\";ALOUETTE_JIT_INCLUDE_DIR=\"${PROJECT_SOURCE_DIR}/include\";ALOUETTE_JIT_EXTRA_INCLUDE_DIRS=\"${_alouette_jit_includes_str}\"")

target_include_directories(alouette_core
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    "${PROJECT_SOURCE_DIR}/include/internal"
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

# The mixed-boundary source-driven thermal module.
# `thermal/` here is a SOURCE-DRIVEN
# PDE service -- -div(k grad T) = S with boundary data -- and is NOT the M4
# homogenization module: no unit loads, no effective properties, no
# source-free cell problem. The CUDA companions are registered only below.
target_sources(alouette_core PRIVATE core/BoundaryGrid3D.cxx
                                       core/FVOperator3D.cxx
                                       thermal/BoundaryConduction.cxx
                                       thermal/DeviceBoundaryStencil.cxx
                                       thermal/DeviceBoundaryConduction.cxx
                                       thermal/DeviceFVEvolution2D.cxx)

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
# this does not imply a device-ready solver. Backend runtime and FFT libraries
# (CUDA::cudart, CUDA::cufft, roc::rocfft, MKL::MKL_DPCPP) are PRIVATE to
# alouette_core. Host storage/execution is explicit and independent of Kokkos'
# default device type, in both build configurations.
if(ALOUETTE_KOKKOS_HAS_CUDA)
  # Suppress nvcc's sm_<75 deprecation spam on every compile and link when
  # targeting sm_70 (GV100) via nvcc_wrapper; BUILD_INTERFACE-only so it never
  # leaks into installed consumer targets.
  target_compile_options(alouette_core PUBLIC
    "$<BUILD_INTERFACE:-Wno-deprecated-gpu-targets>")
  target_link_options(alouette_core PUBLIC
    "$<BUILD_INTERFACE:-Wno-deprecated-gpu-targets>")
  get_filename_component(_alouette_cxx_name "${CMAKE_CXX_COMPILER}" NAME)
  if(_alouette_cxx_name STREQUAL "nvcc_wrapper")
    set_source_files_properties(
      fft/HeffteBackend.cxx
      fft/FieldFftHostPlan.cxx
      PROPERTIES COMPILE_OPTIONS "--host-only")
  endif()
  unset(_alouette_cxx_name)
endif()

if(NOT ALOUETTE_WITH_FFTW)
  set_property(SOURCE fft/FieldFftHostPlan.cxx APPEND PROPERTY COMPILE_OPTIONS
    "$<$<OR:$<CXX_COMPILER_ID:GNU>,$<CXX_COMPILER_ID:Clang>>:-ffp-contract=off>")
  # Keep the Host spectral update reproducible across MPI slab sizes too.
  # Contracted arithmetic can break the bitwise fission-gas rank gate.
  if(NOT ALOUETTE_HAVE_GPU)
    set_property(SOURCE time/DeviceStep.cxx APPEND PROPERTY COMPILE_OPTIONS
      "$<$<OR:$<CXX_COMPILER_ID:GNU>,$<CXX_COMPILER_ID:Clang>>:-ffp-contract=off>")
  endif()
endif()

if(ALOUETTE_HAVE_GPU)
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
    target_link_libraries(alouette_core PRIVATE roc::rocfft)
    if(TARGET hip::host)
      target_link_libraries(alouette_core PRIVATE hip::host)
    endif()
  elseif(ALOUETTE_GPU_BACKEND STREQUAL "SYCL")
    target_compile_definitions(alouette_core PRIVATE ALOUETTE_GPU_BACKEND_SYCL=1)
    target_link_libraries(alouette_core PRIVATE MKL::MKL_DPCPP)
  endif()
endif()

# Generated free-energy models via the sympy codegen -----------------------
# Every free_energies/*.json is compiled into alouette_core as a Model.
# (AlouetteCodegen is included earlier, before the JIT defaults bake
# ALOUETTE_JIT_PYTHON -- see the note at that include.)

file(GLOB ALOUETTE_FREE_ENERGIES CONFIGURE_DEPENDS
     "${PROJECT_SOURCE_DIR}/free_energies/*.json")
if(NOT ALOUETTE_FREE_ENERGIES)
  message(FATAL_ERROR "No free-energy JSONs found in free_energies/.")
endif()
foreach(fe_json IN LISTS ALOUETTE_FREE_ENERGIES)
  alouetteCodegenFreeEnergy(alouette_core "${fe_json}")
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
  target_include_directories(alouette_core PRIVATE "${PROJECT_SOURCE_DIR}/include/internal/models")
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
          "${ALOUETTE_REGISTRY_DIR}" ${ALOUETTE_FREE_ENERGIES}
  DEPENDS ${ALOUETTE_FREE_ENERGIES}
          "${PROJECT_SOURCE_DIR}/tools/codegen_registry.py"
  COMMENT "codegen model registry"
  VERBATIM)
target_sources(alouette_core PRIVATE ${registry_outputs})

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

# Executable ---------------------------------------------------------------
# fission_gas_run.cxx is the stage-5 fission-gas command's own TU
add_executable(alouette cli/main.cxx cli/Arguments.cxx cli/CliCommon.cxx
                        cli/PeriodicRunner.cxx cli/fission_gas_run.cxx
                        cli/PhysicsQuery.cxx cli/SimRunConfig.cxx
                        cli/SimRunProblems.cxx cli/sim_run.cxx)
target_link_libraries(alouette PRIVATE alouette_core)
target_include_directories(alouette PRIVATE "${PROJECT_SOURCE_DIR}/include/internal")
set_target_properties(alouette PROPERTIES ENABLE_EXPORTS ON)
# The CLI includes generated free-energy headers, so it must wait for the
# codegen custom commands wired into alouette_core.
add_dependencies(alouette alouette_core)

# Install & export ---------------------------------------------------------
install(TARGETS alouette_core alouette
  EXPORT AlouetteTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/alouette"
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES "${ALOUETTE_REGISTRY_H}"
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT AlouetteTargets
  FILE AlouetteTargets.cmake
  NAMESPACE alouette::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Alouette)
