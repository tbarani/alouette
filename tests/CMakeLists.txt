# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# Each test links alouette_core, which transitively pulls in Kokkos, heFFTe,
# MPI, and any generated free-energy models.
#
# THE `mpi` LABEL CONTRACT. Every test whose execution involves MPI ranks at
# any point -- launched through ${ALOUETTE_MPIRUN}, or shelling out to
# mpirun internally (test_checkpoint, m8.checkpoint_from_python) -- carries
# `LABELS mpi`. The default suite run (the run-ctest target in the root
# CMakeLists) keys on it: the serial bulk runs 4-at-a-time (ctest's own
# parallelism; every test stays single-threaded), the mpi-labelled entries
# run sequentially, because concurrent mpirun launches exhaust OpenMPI's
# slot count (the second np=4 launch FAILS, it does not merely slow down)
# and the wall-time gate m2.strong_scale needs a quiet machine. ADDING AN
# MPI TEST MEANS ADDING THE LABEL.

if(MPI_CXX_LIBRARY_VERSION_STRING MATCHES "Open MPI")
  set(_alouette_default_mpirun_flags "-x;OMP_NUM_THREADS=1")
  set(_alouette_default_oversubscribe "--oversubscribe")
else()
  set(_alouette_default_mpirun_flags "")
  set(_alouette_default_oversubscribe "")
endif()
set(ALOUETTE_MPIRUN_FLAGS "${_alouette_default_mpirun_flags}" CACHE STRING
    "Launcher flags prepended to MPIEXEC_EXECUTABLE in CTest")
set(ALOUETTE_MPI_OVERSUBSCRIBE_FLAG "${_alouette_default_oversubscribe}" CACHE STRING
    "Optional oversubscribe launcher flag for high-rank tests")

if(MPIEXEC_EXECUTABLE)
  set(ALOUETTE_MPIRUN "${MPIEXEC_EXECUTABLE}" ${ALOUETTE_MPIRUN_FLAGS})
else()
  set(ALOUETTE_MPIRUN "")
endif()

include(AlouetteCodegen)
file(GLOB ALOUETTE_TEST_FREE_ENERGIES CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/free_energies/*.json")
if(NOT ALOUETTE_TEST_FREE_ENERGIES)
  message(FATAL_ERROR "No test free-energy JSONs found in tests/free_energies/.")
endif()
add_library(alouette_test_free_energies OBJECT)
foreach(fe_json IN LISTS ALOUETTE_TEST_FREE_ENERGIES)
  alouette_codegen_free_energy(alouette_test_free_energies "${fe_json}")
endforeach()
set(ALOUETTE_TEST_REGISTRY_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(ALOUETTE_TEST_REGISTRY_H "${ALOUETTE_TEST_REGISTRY_DIR}/test_free_energy_registry.h")
set(ALOUETTE_TEST_REGISTRY_CXX "${ALOUETTE_TEST_REGISTRY_DIR}/test_free_energy_registry.cxx")
set(test_registry_outputs "${ALOUETTE_TEST_REGISTRY_H}" "${ALOUETTE_TEST_REGISTRY_CXX}")
if(ALOUETTE_HAVE_GPU)
  target_include_directories(alouette_test_free_energies PRIVATE
    "${PROJECT_SOURCE_DIR}/src/models")
endif()
add_custom_command(
  OUTPUT ${test_registry_outputs}
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${ALOUETTE_TEST_REGISTRY_DIR}"
  COMMAND "${ALOUETTE_CODEGEN_PYTHON}"
          "${PROJECT_SOURCE_DIR}/tools/codegen_registry.py"
          --namespace test_generated
          "${ALOUETTE_TEST_REGISTRY_DIR}" ${ALOUETTE_TEST_FREE_ENERGIES}
  DEPENDS ${ALOUETTE_TEST_FREE_ENERGIES}
          "${PROJECT_SOURCE_DIR}/tools/codegen_registry.py"
  COMMENT "codegen test model registry"
  VERBATIM)
target_sources(alouette_test_free_energies PRIVATE ${test_registry_outputs})
target_link_libraries(alouette_test_free_energies PUBLIC alouette_core)
target_include_directories(alouette_test_free_energies PUBLIC
  "${ALOUETTE_TEST_REGISTRY_DIR}")

# G0 qualifies the dependency/runtime boundary independently of alouette_core:
# the current solver is not device-ready merely because this test succeeds.
add_test(NAME gpu.configure_refusal
  COMMAND ${ALOUETTE_CODEGEN_PYTHON}
          ${CMAKE_CURRENT_SOURCE_DIR}/python/gpu_configure_refusal.py
          ${CMAKE_COMMAND} ${PROJECT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(gpu.configure_refusal PROPERTIES
  TIMEOUT 120 SKIP_RETURN_CODE 77)
add_test(NAME gpu.configure_contract
  COMMAND ${ALOUETTE_CODEGEN_PYTHON}
          ${CMAKE_CURRENT_SOURCE_DIR}/python/gpu_configure_contract.py
          ${PROJECT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(gpu.configure_contract PROPERTIES
  TIMEOUT 60 SKIP_RETURN_CODE 77)
if(ALOUETTE_WITH_GPU)
  set_tests_properties(gpu.configure_refusal gpu.configure_contract PROPERTIES
    LABELS gpu)
endif()
add_executable(test_gpu_field_storage test_gpu_field_storage.cxx)
target_include_directories(test_gpu_field_storage PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_gpu_field_storage PRIVATE alouette_core)
add_test(NAME field.residency COMMAND test_gpu_field_storage)
set_tests_properties(field.residency PROPERTIES
  TIMEOUT 60 ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
add_executable(test_periodic_physics test_periodic_physics.cxx)
target_link_libraries(test_periodic_physics PRIVATE alouette_test_free_energies alouette_core)
set(g6_cli_script "${CMAKE_CURRENT_SOURCE_DIR}/python/cuda_cli_io.py")
if(NOT ALOUETTE_WITH_GPU)
  add_test(NAME cli.cuda_disabled COMMAND ${ALOUETTE_CODEGEN_PYTHON}
    "${g6_cli_script}" $<TARGET_FILE:alouette> ${PROJECT_SOURCE_DIR})
  set_tests_properties(cli.cuda_disabled PROPERTIES
    TIMEOUT 60 SKIP_RETURN_CODE 77)
endif()
if(ALOUETTE_WITH_GPU)
  set(ALOUETTE_G5_HOST_WORKER "" CACHE FILEPATH
    "Optional test_periodic_physics executable from an independent CPU-only build")
  set(g5_host "$<TARGET_FILE:test_periodic_physics>")
  if(ALOUETTE_G5_HOST_WORKER)
    set(g5_host "${ALOUETTE_G5_HOST_WORKER}")
  endif()
  foreach(dim 2 3)
    foreach(fft r2c c2c)
      set(g5_test gpu.periodic_physics_${dim}d_${fft})
      add_test(NAME ${g5_test}
        COMMAND ${ALOUETTE_CODEGEN_PYTHON}
          ${CMAKE_CURRENT_SOURCE_DIR}/python/periodic_physics_compare.py
          "${g5_host}" $<TARGET_FILE:test_periodic_physics> ${dim} ${fft})
      set_tests_properties(${g5_test} PROPERTIES
        TIMEOUT 300 LABELS gpu RESOURCE_LOCK alouette_gpu SKIP_RETURN_CODE 77
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
      if(dim EQUAL 2)
        set_tests_properties(${g5_test} PROPERTIES FIXTURES_SETUP gpu_periodic_2d)
      else()
        set_tests_properties(${g5_test} PROPERTIES FIXTURES_REQUIRED gpu_periodic_2d)
      endif()
    endforeach()
  endforeach()
  set(ALOUETTE_G6_HOST_CLI "" CACHE FILEPATH
    "Optional alouette executable from an independent CPU-only build")
  set(g6_host "$<TARGET_FILE:alouette>")
  if(ALOUETTE_G6_HOST_CLI)
    set(g6_host "${ALOUETTE_G6_HOST_CLI}")
  endif()
  add_executable(test_cuda_restart_transaction test_cuda_restart_transaction.cxx)
  target_link_libraries(test_cuda_restart_transaction PRIVATE alouette_core HDF5::HDF5)
  foreach(dim 2 3)
    foreach(fft r2c c2c)
      set(g6_cli gpu.cli_io_${dim}d_${fft})
      set(g6_tx gpu.restart_transaction_${dim}d_${fft})
      add_test(NAME ${g6_cli} COMMAND ${ALOUETTE_CODEGEN_PYTHON}
        "${g6_cli_script}" $<TARGET_FILE:alouette> ${PROJECT_SOURCE_DIR}
        --host-cli "${g6_host}" --dimension ${dim} --fft ${fft})
      add_test(NAME ${g6_tx} COMMAND test_cuda_restart_transaction
        "${CMAKE_CURRENT_BINARY_DIR}/cuda_tx_${dim}d_${fft}" ${dim} ${fft})
      set_tests_properties(${g6_cli} PROPERTIES
        TIMEOUT 120 LABELS gpu RESOURCE_LOCK alouette_gpu SKIP_RETURN_CODE 77
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
      set_tests_properties(${g6_tx} PROPERTIES
        TIMEOUT 120 LABELS gpu RESOURCE_LOCK alouette_gpu
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
      if(dim EQUAL 2)
        set_tests_properties(${g6_cli} ${g6_tx} PROPERTIES FIXTURES_SETUP gpu_io_2d)
      else()
        set_tests_properties(${g6_cli} ${g6_tx} PROPERTIES FIXTURES_REQUIRED gpu_io_2d)
      endif()
    endforeach()
  endforeach()
  set(g6_launcher)
  set(g6_labels gpu)
  if(MPIEXEC_EXECUTABLE)
    set(g6_launcher --launcher "${MPIEXEC_EXECUTABLE}")
    set(g6_labels "gpu;mpi")
  endif()
  add_test(NAME gpu.cli_refusals COMMAND ${ALOUETTE_CODEGEN_PYTHON}
    "${g6_cli_script}" $<TARGET_FILE:alouette> ${PROJECT_SOURCE_DIR} --compiled ${g6_launcher})
  set_tests_properties(gpu.cli_refusals PROPERTIES TIMEOUT 90 LABELS "${g6_labels}"
    RESOURCE_LOCK alouette_gpu SKIP_RETURN_CODE 77
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  set_tests_properties(field.residency PROPERTIES LABELS gpu RESOURCE_LOCK alouette_gpu)
  add_executable(test_gpu_fft_complex test_gpu_fft_complex.cxx)
  target_link_libraries(test_gpu_fft_complex PRIVATE alouette_core)
  if(ALOUETTE_GPU_BACKEND STREQUAL "CUDA")
    target_link_libraries(test_gpu_fft_complex PRIVATE CUDA::cufft)
  endif()
  add_test(NAME gpu.fft_complex_storage COMMAND test_gpu_fft_complex)
  set_tests_properties(gpu.fft_complex_storage PROPERTIES
    TIMEOUT 60 LABELS gpu RESOURCE_LOCK alouette_gpu
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  add_executable(test_cuda_fft test_cuda_fft.cxx)
  target_link_libraries(test_cuda_fft PRIVATE alouette_core)
  add_test(NAME gpu.fft_field_contract COMMAND test_cuda_fft)
  set_tests_properties(gpu.fft_field_contract PROPERTIES
    TIMEOUT 60 LABELS gpu RESOURCE_LOCK alouette_gpu
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  add_executable(test_cuda_thermodynamics test_cuda_thermodynamics.cxx)
  target_link_libraries(test_cuda_thermodynamics PRIVATE alouette_test_free_energies alouette_core)
  target_include_directories(test_cuda_thermodynamics PRIVATE
    "${PROJECT_SOURCE_DIR}/src/models" "${CMAKE_CURRENT_BINARY_DIR}/generated")
  alouette_codegen_free_energy(test_cuda_thermodynamics reference/m7_unequal.json)
  foreach(dim 2 3)
    add_test(NAME gpu.thermodynamics_${dim}d COMMAND test_cuda_thermodynamics ${dim})
    set_tests_properties(gpu.thermodynamics_${dim}d PROPERTIES
      TIMEOUT 60 LABELS gpu RESOURCE_LOCK alouette_gpu
      ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  endforeach()
  set_tests_properties(gpu.thermodynamics_3d PROPERTIES DEPENDS gpu.thermodynamics_2d)
  add_executable(test_cuda_step test_cuda_step.cxx)
  target_link_libraries(test_cuda_step PRIVATE alouette_test_free_energies alouette_core)
  foreach(dim 2 3)
    add_test(NAME gpu.step_assembly_${dim}d COMMAND test_cuda_step ${dim})
    set_tests_properties(gpu.step_assembly_${dim}d PROPERTIES
      TIMEOUT 90 LABELS gpu RESOURCE_LOCK alouette_gpu
      ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  endforeach()
  set_tests_properties(gpu.step_assembly_3d PROPERTIES DEPENDS gpu.step_assembly_2d)
  add_executable(test_cuda_abm test_cuda_abm.cxx)
  target_link_libraries(test_cuda_abm PRIVATE alouette_core)
  foreach(dim 2 3)
    add_test(NAME gpu.abm_${dim}d COMMAND test_cuda_abm ${dim})
    set_tests_properties(gpu.abm_${dim}d PROPERTIES
      TIMEOUT 120 LABELS gpu RESOURCE_LOCK alouette_gpu
      ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  endforeach()
  set_tests_properties(gpu.abm_3d PROPERTIES DEPENDS gpu.abm_2d)
  add_executable(test_gpu_runtime_smoke test_gpu_runtime_smoke.cxx)
  target_link_libraries(test_gpu_runtime_smoke PRIVATE Kokkos::kokkos)
  if(ALOUETTE_GPU_BACKEND STREQUAL "CUDA")
    # nvcc makes the toolkit directory an implicit link directory, so CMake may
    # omit it from the generated rpath. Activation need not set LD_LIBRARY_PATH.
    set_property(TARGET test_gpu_runtime_smoke APPEND PROPERTY
      BUILD_RPATH "$<TARGET_FILE_DIR:CUDA::cudart>")
  endif()
  add_test(NAME gpu.runtime_smoke COMMAND test_gpu_runtime_smoke)
  set_tests_properties(gpu.runtime_smoke PROPERTIES
    TIMEOUT 60 LABELS gpu RESOURCE_LOCK alouette_gpu
    ENVIRONMENT "OMP_NUM_THREADS=1")
  add_test(NAME gpu.host_default COMMAND test_gpu_host_default)
  set_tests_properties(gpu.host_default PROPERTIES
    TIMEOUT 60 LABELS gpu RESOURCE_LOCK alouette_gpu
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")

  # Serial GP and FissionGas CUDA staged I/O gates (no MPI required).
  set(g8_gp_script "${CMAKE_CURRENT_SOURCE_DIR}/python/cuda_gp_io.py")
  foreach(dim 2 3)
    foreach(fft r2c c2c)
      add_test(NAME gpu.gp_cli_io_${dim}d_${fft} COMMAND ${ALOUETTE_CODEGEN_PYTHON}
        "${g8_gp_script}" $<TARGET_FILE:alouette> ${PROJECT_SOURCE_DIR} --dimension ${dim} --fft ${fft})
      set_tests_properties(gpu.gp_cli_io_${dim}d_${fft} PROPERTIES
        TIMEOUT 120 LABELS gpu RESOURCE_LOCK alouette_gpu SKIP_RETURN_CODE 77
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
    endforeach()
  endforeach()
  set_tests_properties(gpu.gp_cli_io_2d_r2c PROPERTIES FIXTURES_SETUP gpu_gp_2d)
  foreach(tail 2d_c2c 3d_r2c 3d_c2c)
    set_tests_properties(gpu.gp_cli_io_${tail} PROPERTIES FIXTURES_REQUIRED gpu_gp_2d)
  endforeach()
  # G8: the hand-written fission-gas model through the same staged frame,
  # derived-array and checkpoint paths, serial 2D/3D, both FFT kinds.
  add_executable(test_cuda_fission_io test_cuda_fission_io.cxx)
  target_link_libraries(test_cuda_fission_io PRIVATE alouette_core)
  foreach(dim 2 3)
    add_test(NAME gpu.fission_io_${dim}d COMMAND ${ALOUETTE_CODEGEN_PYTHON}
      "${CMAKE_CURRENT_SOURCE_DIR}/python/cuda_fission_io.py"
      $<TARGET_FILE:test_cuda_fission_io> ${dim})
    set_tests_properties(gpu.fission_io_${dim}d PROPERTIES
      TIMEOUT 180 LABELS gpu RESOURCE_LOCK alouette_gpu SKIP_RETURN_CODE 77
      ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  endforeach()
  set_tests_properties(gpu.fission_io_2d PROPERTIES FIXTURES_SETUP gpu_fission_2d)
  set_tests_properties(gpu.fission_io_3d PROPERTIES FIXTURES_REQUIRED gpu_fission_2d)

  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gpu_cli_fission_gas.json"
"{
  \"grid\": {\"Nx\": 16, \"Ny\": 16, \"Nz\": 1, \"Lx\": 12.0, \"Ly\": 12.0, \"Lz\": 1.0},
  \"params\": {
    \"grains\": 2, \"barrier_coeff\": 1.0, \"kappa\": 1.0,
    \"interaction_bubble\": 0.922, \"interaction_grain\": 1.5,
    \"mobility\": 1.0, \"stabilization\": 2.0, \"atomic_volume\": 1.0,
    \"gas_curvature_matrix\": 1.0, \"gas_curvature_bubble\": 4.0,
    \"gas_equilibrium_matrix\": 0.0, \"gas_equilibrium_bubble\": 0.5,
    \"vacancy_curvature_matrix\": 1.0, \"vacancy_curvature_bubble\": 4.0,
    \"vacancy_equilibrium_matrix\": 0.0, \"vacancy_equilibrium_bubble\": 0.5,
    \"diffusivity_gas\": 0.0, \"diffusivity_vacancy\": 0.0,
    \"production_gas\": 0.0, \"production_vacancy\": 0.0
  },
  \"initial_condition\": {\"kind\": \"bubble_gb\", \"radius\": 1.5},
  \"output\": {\"label\": \"fission_gas_gpu_smoke\"}
}
")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gpu_cli_pore_migration.json"
"{
  \"nx\": 32, \"ny\": 32, \"lx\": 1.0e-5, \"ly\": 1.0e-5,
  \"radius\": 2.5e-6, \"steps\": 2, \"dt\": 1.0e-12,
  \"substeps\": 1, \"snapshot_every\": 1
}
")
  add_test(NAME gpu.cli_fission_gas
    COMMAND $<TARGET_FILE:alouette> fission_gas_run
            --params "${CMAKE_CURRENT_BINARY_DIR}/gpu_cli_fission_gas.json"
            --execution cuda --steps 2 --dt 0.01 --snapshot-every 1
            --out "${CMAKE_CURRENT_BINARY_DIR}/gpu_cli_fission_gas_out")
  add_test(NAME gpu.cli_pore_migration
    COMMAND $<TARGET_FILE:alouette> pore_migration_run
            --params "${CMAKE_CURRENT_BINARY_DIR}/gpu_cli_pore_migration.json"
            --execution cuda --steps 2 --dt 1e-12 --substeps 1 --snapshot-every 1
            --out "${CMAKE_CURRENT_BINARY_DIR}/gpu_cli_pore_migration_out")
  add_test(NAME gpu.cli_boundary_pore
    COMMAND $<TARGET_FILE:alouette> boundary_pore_run
            --execution cuda --scheme joint-test6 --nx 12 --ny 16
            --lx 2e-5 --ly 4e-5 --radius 1e-5 --steps 2 --dt 1e-10
            --snapshot-every 1
            --out "${CMAKE_CURRENT_BINARY_DIR}/gpu_cli_boundary_pore_out")
  set_tests_properties(gpu.cli_fission_gas gpu.cli_pore_migration gpu.cli_boundary_pore
    PROPERTIES TIMEOUT 90 LABELS gpu RESOURCE_LOCK alouette_gpu
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()

add_executable(test_fft_roundtrip
  test_fft_roundtrip.cxx)
target_link_libraries(test_fft_roundtrip PRIVATE alouette_core)
add_test(NAME fft.roundtrip COMMAND test_fft_roundtrip)
set_tests_properties(fft.roundtrip PROPERTIES TIMEOUT 60)

add_executable(test_cli_arguments test_cli_arguments.cxx ../src/cli/Arguments.cxx)
target_include_directories(test_cli_arguments PRIVATE ${PROJECT_SOURCE_DIR}/src/cli)
target_link_libraries(test_cli_arguments PRIVATE alouette_core)
add_test(NAME cli.arguments COMMAND test_cli_arguments)
set_tests_properties(cli.arguments PROPERTIES TIMEOUT 30)
add_test(NAME cli.help
  COMMAND ${ALOUETTE_CODEGEN_PYTHON} -c
    "import subprocess, sys; cli = sys.argv[1]; cmds = ([], ['phase_field_run'], ['fission_gas_run'], ['pore_migration_run'], ['boundary_pore_run']); outs = [subprocess.run([cli, *c, '--help'], check=True, text=True, capture_output=True) for c in cmds]; assert all(r.stdout and not r.stderr and 'usage:' in r.stdout for r in outs); assert all('--execution host|cuda' in r.stdout or '--execution host|device|cuda' in r.stdout for r in outs[1:])"
    $<TARGET_FILE:alouette>)
set_tests_properties(cli.help PROPERTIES TIMEOUT 30 LABELS smoke)
add_test(NAME cli.contract
  COMMAND ${ALOUETTE_CODEGEN_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/python/cli_contract.py
          $<TARGET_FILE:alouette> ${PROJECT_SOURCE_DIR})
set_tests_properties(cli.contract PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)

add_executable(test_spectral_derivative
  test_spectral_derivative.cxx)
target_link_libraries(test_spectral_derivative PRIVATE alouette_core)
add_test(NAME fft.spectral_derivative COMMAND test_spectral_derivative)
set_tests_properties(fft.spectral_derivative PROPERTIES TIMEOUT 60)

add_executable(test_vti
  test_vti.cxx)
target_link_libraries(test_vti PRIVATE alouette_core)
add_test(NAME io.vti COMMAND test_vti)
set_tests_properties(io.vti PROPERTIES TIMEOUT 60)

add_executable(test_codegen_double_well
  test_codegen_double_well.cxx)
target_link_libraries(test_codegen_double_well PRIVATE alouette_test_free_energies alouette_core)
# The test #includes a codegen header; make sure alouette_core (and hence the
# generator) is fully built before this target starts compiling.
add_dependencies(test_codegen_double_well alouette_core)
add_test(NAME codegen.double_well COMMAND test_codegen_double_well)
set_tests_properties(codegen.double_well PROPERTIES TIMEOUT 60)

add_executable(test_physics_identity test_physics_identity.cxx)
target_link_libraries(test_physics_identity PRIVATE alouette_core HDF5::HDF5)
add_dependencies(test_physics_identity alouette_core)
add_test(NAME models.physics_identity COMMAND test_physics_identity)
set_tests_properties(models.physics_identity PROPERTIES TIMEOUT 90)

add_executable(test_checkpoint_integration test_checkpoint_integration.cxx)
target_link_libraries(test_checkpoint_integration PRIVATE alouette_core HDF5::HDF5)
add_dependencies(test_checkpoint_integration alouette_core)
add_test(NAME checkpoint.integration COMMAND test_checkpoint_integration)
set_tests_properties(checkpoint.integration PROPERTIES TIMEOUT 90)

add_executable(test_handwritten_identity test_handwritten_identity.cxx)
target_link_libraries(test_handwritten_identity PRIVATE alouette_core)
add_test(NAME models.handwritten_identity COMMAND test_handwritten_identity)
set_tests_properties(models.handwritten_identity PROPERTIES TIMEOUT 120)

add_executable(test_run_manifest test_run_manifest.cxx)
target_link_libraries(test_run_manifest PRIVATE alouette_core)
add_dependencies(test_run_manifest alouette_core)
add_test(NAME io.run_manifest COMMAND test_run_manifest)
set_tests_properties(io.run_manifest PROPERTIES TIMEOUT 120)

# Source-derived workload/memory accounting, plus the predicted-vs-measured
# peak-RSS gate. Serial: the worker processes are fresh singleton execs, not
# mpirun ranks.
add_executable(test_workload_report test_workload_report.cxx)
target_link_libraries(test_workload_report PRIVATE alouette_core)
add_dependencies(test_workload_report alouette_core)
add_test(NAME solver.workload_report COMMAND test_workload_report)
set_tests_properties(solver.workload_report PROPERTIES TIMEOUT 180)

# Anderson circular history: ordering, no Field allocation after warm-up, and
# the rank-deficient-history fallback. Core-level, so it does not need the M4
# thermal fixture.
add_executable(test_anderson_history test_anderson_history.cxx)
target_link_libraries(test_anderson_history PRIVATE alouette_core)
add_dependencies(test_anderson_history alouette_core)
add_test(NAME anderson.history COMMAND test_anderson_history)
set_tests_properties(anderson.history PROPERTIES TIMEOUT 120)
if(ALOUETTE_WITH_GPU)
  add_executable(test_cuda_anderson test_cuda_anderson.cxx)
  target_link_libraries(test_cuda_anderson PRIVATE alouette_core)
  add_executable(test_cuda_thermal_cell test_cuda_thermal_cell.cxx)
  target_link_libraries(test_cuda_thermal_cell PRIVATE alouette_core)
  add_executable(test_cuda_mechanics_cell test_cuda_mechanics_cell.cxx)
  target_link_libraries(test_cuda_mechanics_cell PRIVATE alouette_core)
  add_executable(test_cuda_composite test_cuda_composite.cxx)
  target_link_libraries(test_cuda_composite PRIVATE alouette_core)
  add_test(NAME gpu.homogenization_anderson COMMAND test_cuda_anderson)
  add_test(NAME gpu.homogenization_thermal_2d COMMAND test_cuda_thermal_cell 2d)
  add_test(NAME gpu.homogenization_thermal_3d COMMAND test_cuda_thermal_cell 3d)
  add_test(NAME gpu.homogenization_mechanics_2d COMMAND test_cuda_mechanics_cell 2d)
  add_test(NAME gpu.homogenization_mechanics_3d COMMAND test_cuda_mechanics_cell 3d)
  add_test(NAME gpu.homogenization_composite COMMAND test_cuda_composite)
  set_tests_properties(gpu.homogenization_anderson gpu.homogenization_thermal_2d
    gpu.homogenization_thermal_3d gpu.homogenization_mechanics_2d
    gpu.homogenization_mechanics_3d gpu.homogenization_composite PROPERTIES
    TIMEOUT 180 LABELS gpu RESOURCE_LOCK alouette_gpu
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  add_test(NAME gpu.homogenization_pipeline_example
           COMMAND $<TARGET_FILE:effective_properties> --execution cuda --steps 4 --snapshot-every 2)
  set_tests_properties(gpu.homogenization_pipeline_example PROPERTIES
    TIMEOUT 90 LABELS gpu RESOURCE_LOCK alouette_gpu
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()

# --- M1 phase-field gates ---------------------------------------------------

function(alouette_add_pf_target tname)
  add_executable(${tname} ${tname}.cxx)
  target_link_libraries(${tname} PRIVATE alouette_test_free_energies alouette_core)
  add_dependencies(${tname} alouette_core)
  # tests/reference holds the checked-in reference tables (gold.h, and the
  # sympy cross-check table).
  target_include_directories(${tname} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/reference)
endfunction()

function(alouette_add_pf_test tname)
  alouette_add_pf_target(${tname})
  add_test(NAME ${tname} COMMAND ${tname})
endfunction()

alouette_add_pf_test(test_ch_mass_conservation)
set_tests_properties(test_ch_mass_conservation PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_pf_lyapunov)
set_tests_properties(test_pf_lyapunov PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_ch_spinodal_decomposition)
set_tests_properties(test_ch_spinodal_decomposition PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_ac_grain_shrinkage)
set_tests_properties(test_ac_grain_shrinkage PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_pf_dt_halving)
set_tests_properties(test_pf_dt_halving PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_ch_linear_mode)
set_tests_properties(test_ch_linear_mode PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_pfhub_bm1a)
set_tests_properties(test_pfhub_bm1a PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_regression_mms_ac)
set_tests_properties(test_regression_mms_ac PROPERTIES TIMEOUT 300)

# --- M1 verification-suite deepening ---------------------------------------

# Cross-checks every generated free-energy Model against a checked-in,
# independently sympy-computed reference table (tests/reference/).
alouette_add_pf_test(test_codegen_sympy_crosscheck)
target_include_directories(test_codegen_sympy_crosscheck PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
set_tests_properties(test_codegen_sympy_crosscheck PROPERTIES TIMEOUT 60)

alouette_add_pf_test(test_lyapunov_negative_control)
set_tests_properties(test_lyapunov_negative_control PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_dealiasing_ablation)
set_tests_properties(test_dealiasing_ablation PROPERTIES TIMEOUT 300)

# A08 (the 2026-11-09 audit): the 2/3 filter's ACTUAL scope on a cubic
# nonlinearity. One step of cos(7x) on N = 24 leaves a mode-3 amplitude that is
# a sample-level alias (cos(21x) samples as cos(3x)), not roundoff. The
# amplitude is pinned to the closed form derived in the test header and
# recorded on every run, so a filter change is a visible event. The filter
# itself is NOT moved: ALOUETTE-MONO-1 and the PFHub gold samples are pinned
# at the current cut.
alouette_add_pf_test(test_dealiasing_alias_pin)
set_tests_properties(test_dealiasing_alias_pin PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_spectral_grid_convergence)
set_tests_properties(test_spectral_grid_convergence PROPERTIES TIMEOUT 120)

alouette_add_pf_test(test_ch_dt_convergence)
set_tests_properties(test_ch_dt_convergence PROPERTIES TIMEOUT 300)

# --- M2 gates: MPI pencils -----------------------------------------------
# Run under `mpirun -np N`; the test builds its own M1 serial reference over
# MPI_COMM_SELF and compares the distributed result against it.
#
# OMP_NUM_THREADS=1 is essential: Kokkos' OpenMP backend otherwise runs
# `nproc` (8) threads in EVERY rank, so `-np 4` would put 32 software threads
# on 8 cores and the run would thrash rather than scale.
add_executable(test_m2_np_invariance test_m2_np_invariance.cxx)
target_link_libraries(test_m2_np_invariance PRIVATE alouette_test_free_energies alouette_core)
add_dependencies(test_m2_np_invariance alouette_core)
if(MPIEXEC_EXECUTABLE)
  if(ALOUETTE_WITH_GPU)
    add_test(NAME gpu.homogenization_anderson_np2
      COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_cuda_anderson>)
    add_test(NAME gpu.homogenization_thermal_2d_np2
      COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_cuda_thermal_cell> 2d)
    add_test(NAME gpu.homogenization_thermal_3d_np2
      COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_cuda_thermal_cell> 3d)
    add_test(NAME gpu.homogenization_mechanics_2d_np2
      COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_cuda_mechanics_cell> 2d)
    add_test(NAME gpu.homogenization_mechanics_3d_np2
      COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_cuda_mechanics_cell> 3d)
    add_test(NAME gpu.homogenization_composite_np2
      COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_cuda_composite>)
    set_tests_properties(gpu.homogenization_anderson_np2 gpu.homogenization_thermal_2d_np2
      gpu.homogenization_thermal_3d_np2 gpu.homogenization_mechanics_2d_np2
      gpu.homogenization_mechanics_3d_np2 gpu.homogenization_composite_np2 PROPERTIES
      TIMEOUT 180 LABELS "gpu;mpi" RESOURCE_LOCK alouette_gpu
      ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
    add_executable(test_cuda_distributed test_cuda_distributed.cxx)
    target_link_libraries(test_cuda_distributed PRIVATE alouette_core)
    foreach(mode 2d 3d_z 3d_2axis failures split)
      foreach(nranks 2 4)
        add_test(NAME gpu.distributed_${mode}_np${nranks}
          COMMAND ${ALOUETTE_MPIRUN} -np ${nranks} $<TARGET_FILE:test_cuda_distributed> ${mode})
        set_tests_properties(gpu.distributed_${mode}_np${nranks} PROPERTIES
          TIMEOUT 180 LABELS "gpu;mpi" RESOURCE_LOCK alouette_gpu
          ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
      endforeach()
    endforeach()
    set_tests_properties(gpu.distributed_2d_np2 PROPERTIES FIXTURES_SETUP gpu_dist_2d)
    foreach(tail 3d_z_np2 3d_2axis_np2 failures_np2 split_np2
                  2d_np4 3d_z_np4 3d_2axis_np4 failures_np4 split_np4)
      set_tests_properties(gpu.distributed_${tail} PROPERTIES FIXTURES_REQUIRED gpu_dist_2d)
    endforeach()
    set(g7_script "${CMAKE_CURRENT_SOURCE_DIR}/python/cuda_distributed_io.py")
    set(g7_host "$<TARGET_FILE:alouette>")
    if(ALOUETTE_G6_HOST_CLI)
      set(g7_host "${ALOUETTE_G6_HOST_CLI}")
    endif()
    foreach(dim 2 3)
      foreach(fft r2c c2c)
        add_test(NAME gpu.distributed_cli_${dim}d_${fft} COMMAND ${ALOUETTE_CODEGEN_PYTHON}
          "${g7_script}" $<TARGET_FILE:alouette> ${PROJECT_SOURCE_DIR} --host-cli "${g7_host}"
          --launcher "${MPIEXEC_EXECUTABLE}" --dimension ${dim} --fft ${fft})
        set_tests_properties(gpu.distributed_cli_${dim}d_${fft} PROPERTIES
          TIMEOUT 240 LABELS "gpu;mpi" RESOURCE_LOCK alouette_gpu SKIP_RETURN_CODE 77
          ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
      endforeach()
    endforeach()
    set_tests_properties(gpu.distributed_cli_2d_r2c PROPERTIES FIXTURES_SETUP gpu_dist_cli)
    foreach(tail 2d_c2c 3d_r2c 3d_c2c)
      set_tests_properties(gpu.distributed_cli_${tail} PROPERTIES FIXTURES_REQUIRED gpu_dist_cli)
    endforeach()
    foreach(dim 2 3)
      math(EXPR nranks "2 * (${dim} - 1)")
      add_test(NAME gpu.thermal_distributed_${dim}d COMMAND ${ALOUETTE_CODEGEN_PYTHON}
        "${CMAKE_CURRENT_SOURCE_DIR}/python/cuda_thermal_io.py"
        "${MPIEXEC_EXECUTABLE}" $<TARGET_FILE:test_cuda_distributed> ${dim} ${nranks})
      set_tests_properties(gpu.thermal_distributed_${dim}d PROPERTIES
        TIMEOUT 180 LABELS "gpu;mpi" RESOURCE_LOCK alouette_gpu SKIP_RETURN_CODE 77
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
    endforeach()
    set_tests_properties(gpu.thermal_distributed_2d PROPERTIES FIXTURES_SETUP gpu_thermal_2d)
    set_tests_properties(gpu.thermal_distributed_3d PROPERTIES FIXTURES_REQUIRED gpu_thermal_2d)
    foreach(tail 2d_np2 2d_np4 3d_np4)
      string(SUBSTRING ${tail} 0 1 dim)
      string(SUBSTRING ${tail} 5 1 nranks)
      add_test(NAME gpu.pore_distributed_${tail} COMMAND ${ALOUETTE_CODEGEN_PYTHON}
        "${CMAKE_CURRENT_SOURCE_DIR}/python/cuda_pore_io.py"
        "${MPIEXEC_EXECUTABLE}" $<TARGET_FILE:test_cuda_distributed> ${dim} ${nranks})
      set_tests_properties(gpu.pore_distributed_${tail} PROPERTIES
        TIMEOUT 180 LABELS "gpu;mpi" RESOURCE_LOCK alouette_gpu SKIP_RETURN_CODE 77
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
    endforeach()
    set_tests_properties(gpu.pore_distributed_2d_np2 PROPERTIES FIXTURES_SETUP gpu_pore_2d)
    set_tests_properties(gpu.pore_distributed_2d_np4 gpu.pore_distributed_3d_np4
      PROPERTIES FIXTURES_REQUIRED gpu_pore_2d)
  endif()
  add_test(NAME models.physics_identity_np2
           COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_physics_identity>)
  set_tests_properties(models.physics_identity_np2 PROPERTIES TIMEOUT 90 LABELS mpi)
  add_test(NAME models.handwritten_identity_np2
           COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_handwritten_identity>)
  set_tests_properties(models.handwritten_identity_np2 PROPERTIES TIMEOUT 120 LABELS mpi)
  add_test(NAME io.run_manifest_np2
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_run_manifest>)
  set_tests_properties(io.run_manifest_np2 PROPERTIES TIMEOUT 120 LABELS mpi)
  foreach(writer_np 1 2)
    if(writer_np EQUAL 1)
      set(reader_np 2)
    else()
      set(reader_np 1)
    endif()
    set(identity_fixture "affine_identity_np${writer_np}")
    set(identity_checkpoint "${CMAKE_CURRENT_BINARY_DIR}/${identity_fixture}.h5")
    add_test(NAME models.${identity_fixture}_write
      COMMAND ${ALOUETTE_MPIRUN} -np ${writer_np}
        $<TARGET_FILE:test_handwritten_identity> write ${identity_checkpoint})
    add_test(NAME models.${identity_fixture}_read
      COMMAND ${ALOUETTE_MPIRUN} -np ${reader_np}
        $<TARGET_FILE:test_handwritten_identity> read ${identity_checkpoint})
    set_tests_properties(models.${identity_fixture}_write PROPERTIES
      FIXTURES_SETUP ${identity_fixture} TIMEOUT 90 LABELS mpi)
    set_tests_properties(models.${identity_fixture}_read PROPERTIES
      FIXTURES_REQUIRED ${identity_fixture} TIMEOUT 90 LABELS mpi)
  endforeach()
  add_test(NAME checkpoint.integration_np2
           COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_checkpoint_integration>)
  set_tests_properties(checkpoint.integration_np2 PROPERTIES TIMEOUT 90 LABELS mpi)
endif()
add_test(NAME m2.np_match_serial_1 COMMAND $<TARGET_FILE:test_m2_np_invariance>)
set_tests_properties(m2.np_match_serial_1 PROPERTIES TIMEOUT 600 LABELS mpi)
if(ALOUETTE_MPIRUN)
  add_test(NAME m2.np_match_serial_2 COMMAND ${ALOUETTE_MPIRUN} -np 2
           $<TARGET_FILE:test_m2_np_invariance>)
  add_test(NAME m2.np_match_serial_4 COMMAND ${ALOUETTE_MPIRUN} -np 4
           $<TARGET_FILE:test_m2_np_invariance>)
  # np=8 needs oversubscription: this box has 4 physical cores (8 hyperthreads),
  # so Open MPI's default slot count refuses an 8-rank launch. Correctness is
  # what is gated here; the scaling gate is separate and is honest about the
  # 4-core reality.
  add_test(NAME m2.np_match_serial_8 COMMAND ${ALOUETTE_MPIRUN} ${ALOUETTE_MPI_OVERSUBSCRIBE_FLAG}
           -np 8 $<TARGET_FILE:test_m2_np_invariance>)
  foreach(np 2 4 8)
    set_tests_properties(m2.np_match_serial_${np} PROPERTIES TIMEOUT 600
      LABELS mpi)
  endforeach()
endif()

# Gate 4: parallel .pvti mosaic has no seams. Run at several np so the tiling
# logic is exercised for uneven splits too.
add_executable(test_m2_pvti test_m2_pvti.cxx)
target_link_libraries(test_m2_pvti PRIVATE alouette_test_free_energies alouette_core)
add_dependencies(test_m2_pvti alouette_core)
add_test(NAME m2.pvti_mosaic_1 COMMAND test_m2_pvti out_pvti_np1)
set_tests_properties(m2.pvti_mosaic_1 PROPERTIES TIMEOUT 300 LABELS mpi)
if(ALOUETTE_MPIRUN)
  add_test(NAME m2.pvti_mosaic_3 COMMAND ${ALOUETTE_MPIRUN} -np 3
           $<TARGET_FILE:test_m2_pvti> out_pvti_np3)
  add_test(NAME m2.pvti_mosaic_4 COMMAND ${ALOUETTE_MPIRUN} -np 4
           $<TARGET_FILE:test_m2_pvti> out_pvti_np4)
  foreach(np 3 4)
    set_tests_properties(m2.pvti_mosaic_${np} PROPERTIES TIMEOUT 300
      LABELS mpi)
  endforeach()
endif()

# Gate 4b: the two-axis .pvti. np=8 > Nz=4 forces the y/z split; the writer
# does two sequential face exchanges (z, then y, with the corner arriving with
# the second) and the real VTK reader is the gate. --oversubscribe because this
# box has 4 physical cores.
add_executable(test_m2_pvti_multiaxis test_m2_pvti_multiaxis.cxx)
target_link_libraries(test_m2_pvti_multiaxis PRIVATE alouette_test_free_energies alouette_core)
add_dependencies(test_m2_pvti_multiaxis alouette_core)
if(ALOUETTE_MPIRUN)
  add_test(NAME m2.pvti_multiaxis_np8
           COMMAND ${ALOUETTE_MPIRUN} ${ALOUETTE_MPI_OVERSUBSCRIBE_FLAG} -np 8
                   $<TARGET_FILE:test_m2_pvti_multiaxis>
                   ${PROJECT_SOURCE_DIR}/scripts/verify_vti.sh
                   out_pvti_multiaxis_np8)
  set_tests_properties(m2.pvti_multiaxis_np8 PROPERTIES TIMEOUT 300
    LABELS mpi)
endif()

# Gate 3: strong scaling. The test is its own driver (it shells out to mpirun
# for each rank count), so ctest must NOT wrap it in mpirun.
add_executable(test_m2_strong_scale test_m2_strong_scale.cxx)
target_link_libraries(test_m2_strong_scale PRIVATE alouette_test_free_energies alouette_core)
add_dependencies(test_m2_strong_scale alouette_core)
add_test(NAME m2.strong_scale COMMAND test_m2_strong_scale)
set_tests_properties(m2.strong_scale PROPERTIES TIMEOUT 900 LABELS mpi)

# --- Post-processing API -----------------------------------------------------
# The user-facing snapshot API (io/Output.h): labels, output path, multi-array
# frames, collector. Exercised single-rank and under the pencil decomposition.
add_executable(test_io_output test_io_output.cxx)
target_link_libraries(test_io_output PRIVATE alouette_test_free_energies alouette_core)
add_dependencies(test_io_output alouette_core)
add_test(NAME io.output_series_1 COMMAND test_io_output out_output_test_np1)
set_tests_properties(io.output_series_1 PROPERTIES TIMEOUT 300 LABELS mpi)
if(ALOUETTE_MPIRUN)
  add_test(NAME io.output_series_4 COMMAND ${ALOUETTE_MPIRUN} -np 4
           $<TARGET_FILE:test_io_output> out_output_test_np4)
  set_tests_properties(io.output_series_4 PROPERTIES TIMEOUT 300 LABELS mpi)
endif()
# Writes a ParaView time series: out_spinodal/spinodal_f0.pvd + .vti frames.
# Not a numerical gate; verifies the output writer and gives something to open
# in ParaView. Also runnable standalone:
#   ./spinodal_demo [out_dir] [steps] [snapshot_every]
add_executable(spinodal_demo test_spinodal_demo.cxx)
target_link_libraries(spinodal_demo PRIVATE alouette_test_free_energies alouette_core)
add_dependencies(spinodal_demo alouette_core)
add_test(NAME demo.spinodal_vti COMMAND spinodal_demo)
set_tests_properties(demo.spinodal_vti PROPERTIES TIMEOUT 180)

# --- M2: 3D ----------------------------------------------------------------
add_executable(test_m2_3d test_m2_3d.cxx)
target_link_libraries(test_m2_3d PRIVATE alouette_test_free_energies alouette_core)
add_dependencies(test_m2_3d alouette_core)
add_test(NAME m2.three_d_1 COMMAND test_m2_3d)
set_tests_properties(m2.three_d_1 PROPERTIES TIMEOUT 600 LABELS mpi)
if(ALOUETTE_MPIRUN)
  add_test(NAME m2.three_d_4 COMMAND ${ALOUETTE_MPIRUN} -np 4
           $<TARGET_FILE:test_m2_3d>)
  set_tests_properties(m2.three_d_4 PROPERTIES TIMEOUT 600 LABELS mpi)
endif()

add_executable(test_m2_3d_ac test_m2_3d_ac.cxx)
target_link_libraries(test_m2_3d_ac PRIVATE alouette_core)
add_dependencies(test_m2_3d_ac alouette_core)
target_include_directories(test_m2_3d_ac PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME m2.three_d_ac_1 COMMAND test_m2_3d_ac)
set_tests_properties(m2.three_d_ac_1 PROPERTIES TIMEOUT 900 LABELS mpi)
if(ALOUETTE_MPIRUN)
  add_test(NAME m2.three_d_ac_4 COMMAND ${ALOUETTE_MPIRUN} -np 4
           $<TARGET_FILE:test_m2_3d_ac>)
  set_tests_properties(m2.three_d_ac_4 PROPERTIES TIMEOUT 900 LABELS mpi)
endif()

# --- 3D ParaView output -----------------------------------------------------
# Writes a 3D snapshot series (single-rank .vti and, under mpirun, a .pvti
# mosaic split along z) and checks the geometry and payload. The real VTK
# reader check is scripts/verify_vti.sh.
add_executable(test_io_output_3d test_io_output_3d.cxx)
target_link_libraries(test_io_output_3d PRIVATE alouette_test_free_energies alouette_core)
add_dependencies(test_io_output_3d alouette_core)
add_test(NAME io.output_3d_1 COMMAND test_io_output_3d out_pvti_3d_np1)
set_tests_properties(io.output_3d_1 PROPERTIES TIMEOUT 300 LABELS mpi)
if(ALOUETTE_MPIRUN)
  add_test(NAME io.output_3d_4 COMMAND ${ALOUETTE_MPIRUN} -np 4
           $<TARGET_FILE:test_io_output_3d> out_pvti_3d_np4)
  set_tests_properties(io.output_3d_4 PROPERTIES TIMEOUT 300 LABELS mpi)
endif()

# --- Adams-Bashforth-Moulton scheme ------------------------------------------
alouette_add_pf_test(test_abm)
set_tests_properties(test_abm PROPERTIES TIMEOUT 300)

# Which scheme should be the default: both must keep the declared Lyapunov
# monotone, and the large-dt accuracy of each is measured.
alouette_add_pf_test(test_abm_lyapunov)
set_tests_properties(test_abm_lyapunov PROPERTIES TIMEOUT 900)

# A06 (the 2026-11-09 audit): the public stage primitive advance(h, t)
# refuses NaN/zero/negative/infinite steps and a non-finite stage time, and a
# refused call leaves the fields BIT-IDENTICAL; a valid call integrates
# without moving the clock (step() owns the clock).
add_executable(test_advance_contract test_advance_contract.cxx)
target_link_libraries(test_advance_contract PRIVATE alouette_core)
add_dependencies(test_advance_contract alouette_core)
add_test(NAME advance.contract COMMAND test_advance_contract)
set_tests_properties(advance.contract PROPERTIES TIMEOUT 60)

# --- Checkpoint / restart (M2) ----------------------------------------------
# The test is its own driver: it shells out to mpirun at np=1 and np=4, because
# a cross-rank-count restart cannot be checked inside one MPI job (an np=4 job
# has no np=1 solver to compare against). ctest must NOT wrap it in mpirun.
alouette_add_pf_test(test_checkpoint)
# The malformed-file cases craft corrupted checkpoints with the HDF5 C API.
target_link_libraries(test_checkpoint PRIVATE HDF5::HDF5)
set_tests_properties(test_checkpoint PROPERTIES TIMEOUT 600 LABELS mpi)

# --- codegen guard ----------------------------------------------------------
# The codegen must REJECT a free energy whose 'helmholtz' names something that
# is not a declared field. sympy's sympify silently accepts an unknown
# identifier as a free symbol, and sp.diff then returns 0, so a typo would
# compile into a model with no driving force and no error anywhere. This test
# pins the guard (WILL_FAIL: the command is expected to exit non-zero).
add_test(NAME codegen.rejects_unknown_symbol
  COMMAND ${Python3_EXECUTABLE}
          ${PROJECT_SOURCE_DIR}/tools/codegen_free_energy.py
          ${CMAKE_CURRENT_SOURCE_DIR}/reference/bad_helmholtz.json
          ${CMAKE_CURRENT_BINARY_DIR}/gen_bad)
set_tests_properties(codegen.rejects_unknown_symbol PROPERTIES WILL_FAIL TRUE)

# --- heFFTe rank ceiling (docs/HEFFTE_LIMITATION.md) -------------------------
# np is capped by the number of 1-D lines heFFTe can distribute before each
# reshape: np <= min(Ny*Nz, Nx*Nz, Nx*Ny). The grid 2x2x16 over np=8 is chosen so
# that this bound -- and NOT the empty-box rule -- is what refuses it, and a
# 4x4x16 grid at the same np is accepted, so the refusal is shown to be specific.
# SUPERSEDES test_heffte_empty_pencil.cxx, whose explanation was wrong.
add_executable(test_heffte_rank_ceiling test_heffte_rank_ceiling.cxx)
target_link_libraries(test_heffte_rank_ceiling PRIVATE alouette_test_free_energies alouette_core)
add_dependencies(test_heffte_rank_ceiling alouette_core)
if(ALOUETTE_MPIRUN)
  add_test(NAME m2.rank_ceiling_refused
           COMMAND ${ALOUETTE_MPIRUN} ${ALOUETTE_MPI_OVERSUBSCRIBE_FLAG} -np 8
                   $<TARGET_FILE:test_heffte_rank_ceiling>)
  set_tests_properties(m2.rank_ceiling_refused PROPERTIES TIMEOUT 120
    LABELS mpi)
endif()

# --- the independent VTK check must itself be verified ----------------------
# scripts/verify_vti.sh is named as the independent check for the parallel
# output path by tests/test_m2_pvti.cxx, tests/test_io_output_3d.cxx and
# AGENTS.md -- and it turned out to use the single-piece reader on .pvti
# mosaics, so every np>1 frame was reported as READ ERROR while the files were
# fine. This runs the script on a single-rank .vti series and a parallel .pvti
# mosaic, requires both to pass, then corrupts a mosaic and requires a failure.
if(MPIEXEC_EXECUTABLE)
  add_test(NAME io.verify_vti_script
           COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/verify_vti_selftest.sh
                   $<TARGET_FILE:test_io_output> ${MPIEXEC_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/verify_vti.sh)
  set_tests_properties(io.verify_vti_script PROPERTIES TIMEOUT 300
    LABELS mpi SKIP_RETURN_CODE 77)
endif()

# --- Field access contract --------------------------------------------------
# host(i, j) is the 2D accessor and must REFUSE on a 3D field (it used to
# silently address k = 0); host() must refuse non-host-accessible storage.
# Both guards throw rather than assert, because asserts are compiled out in the
# Release build that is actually tested.
add_executable(test_field_contract test_field_contract.cxx)
target_link_libraries(test_field_contract PRIVATE alouette_core)
add_executable(test_gpu_host_default test_gpu_host_default.cxx)
target_link_libraries(test_gpu_host_default PRIVATE alouette_core)
add_dependencies(test_gpu_host_default alouette_core)
if(NOT ALOUETTE_WITH_GPU)
  add_test(NAME runtime.host_default COMMAND test_gpu_host_default)
  set_tests_properties(runtime.host_default PROPERTIES
    TIMEOUT 60 ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()
if(ALOUETTE_WITH_GPU AND ALOUETTE_GPU_BACKEND STREQUAL "CUDA")
  set_property(TARGET test_field_contract APPEND PROPERTY
    BUILD_RPATH "$<TARGET_FILE_DIR:CUDA::cudart>")
  set_property(TARGET test_gpu_host_default APPEND PROPERTY
    BUILD_RPATH "$<TARGET_FILE_DIR:CUDA::cudart>")
endif()
add_dependencies(test_field_contract alouette_core)
add_test(NAME field.access_contract COMMAND test_field_contract)
set_tests_properties(field.access_contract PROPERTIES TIMEOUT 60)

# --- Runtime init/finalize contract -----------------------------------------
# init must be idempotent and must NOT re-init MPI; finalize must be idempotent
# and must NOT tear down MPI it does not own. The test brings MPI up itself to
# simulate a pybind11 embedding / scheduler-launched job.
add_executable(test_runtime_contract test_runtime_contract.cxx)
target_link_libraries(test_runtime_contract PRIVATE alouette_core)
add_dependencies(test_runtime_contract alouette_core)
add_test(NAME runtime.init_contract COMMAND test_runtime_contract)
set_tests_properties(runtime.init_contract PROPERTIES TIMEOUT 60)

# --- M2 amendment: the two-axis decomposition (3D rank ceiling lifted) -------
# A thin-in-z grid where np > Nz is impossible for the single-axis split, so the
# run must go through the two-axis fallback. The test asserts the slab really was
# split in two axes, then checks np-invariance against serial anchors.
add_executable(test_m2_multiaxis test_m2_multiaxis.cxx)
target_link_libraries(test_m2_multiaxis PRIVATE alouette_test_free_energies alouette_core)
add_dependencies(test_m2_multiaxis alouette_core)
add_test(NAME m2.multiaxis_np1 COMMAND test_m2_multiaxis)
set_tests_properties(m2.multiaxis_np1 PROPERTIES TIMEOUT 300 LABELS mpi)
# np=8 > Nz=4, so this run CANNOT use the single-axis split and must take the
# two-axis fallback -- which is the point of the test. --oversubscribe because
# this box has 4 physical cores; without it mpirun refuses to start.
if(ALOUETTE_MPIRUN)
  add_test(NAME m2.multiaxis_np8
           COMMAND ${ALOUETTE_MPIRUN} ${ALOUETTE_MPI_OVERSUBSCRIBE_FLAG} -np 8
                   $<TARGET_FILE:test_m2_multiaxis>)
  set_tests_properties(m2.multiaxis_np8 PROPERTIES TIMEOUT 300
    LABELS mpi)
endif()

# --- documentation is verified, not asserted --------------------------------
# "The docs are warning-clean" was true once, by hand. This makes it a gate:
# scripts/check_docs.sh runs Doxygen and fails on ANY warning (the Doxyfile sets
# WARN_NO_PARAMDOC, so a missing \param counts). It SKIPS cleanly when doxygen is
# not installed, so it cannot break a machine without it.
add_test(NAME docs.doxygen_clean
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/check_docs.sh)
set_tests_properties(docs.doxygen_clean PROPERTIES
  TIMEOUT 300 SKIP_RETURN_CODE 77)

# --- codegen additivity gate ------------------------------------------------
# Proves the free-energy codegen still emits byte-identical code for the
# EXISTING declarations. Built for the M3 schema change (a `grand_potential`
# block must be purely additive) but valuable on its own: without it, "the
# schema change is additive" is a claim that rots. SKIPs cleanly without sympy.
add_test(NAME codegen.baseline_identical
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/check_codegen_baseline.sh)
set_tests_properties(codegen.baseline_identical PROPERTIES
  TIMEOUT 300 SKIP_RETURN_CODE 77)

# --- the fission-gas codegen baseline --------------------------------------
# The fission-gas generators are a SECOND codegen path, and the generated
# headers are where both of the house's costliest historical bugs lived.
# Without a hash, a silent change in what they emit is a green run.
add_test(NAME fission_gas.codegen_baseline
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/check_fission_gas_baseline.sh)
set_tests_properties(fission_gas.codegen_baseline PROPERTIES
  TIMEOUT 300 SKIP_RETURN_CODE 77)

# --- grand-potential codegen refusals ---------------------------------------
# The interesting logic in the M3 schema is what it REFUSES: a non-invertible
# f, unequal susceptibilities (M3b), a composition-dependent chi, an
# interpolation that does not sum to 1, and an undeclared parameter name. Each
# is a claim about behaviour, so each gets a case that must trip it.
add_test(NAME codegen.grand_potential_refusals
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/check_codegen_refusals.sh)
set_tests_properties(codegen.grand_potential_refusals PROPERTIES
  TIMEOUT 300 SKIP_RETURN_CODE 77)

# --- M3: grand-potential local equilibrium ----------------------------------
# Exact values derived independently with sympy: the common-tangent mu* = 1/2
# (a non-trivial constant, because the phases have unequal offsets), the derived
# composition c, the Helmholtz bulk density, and the constant-coefficient mu
# operator that the matched-susceptibility restriction buys.
add_executable(test_m3_grand_potential test_m3_grand_potential.cxx)
target_link_libraries(test_m3_grand_potential PRIVATE alouette_core)
add_dependencies(test_m3_grand_potential alouette_core)
add_test(NAME m3.grand_potential_equilibrium COMMAND test_m3_grand_potential)
set_tests_properties(m3.grand_potential_equilibrium PROPERTIES TIMEOUT 120)

# --- M3 / O1: composition conservation --------------------------------------
# Two controlled configurations, because the audit's measurement was confounded
# (the CLI fills EVERY field with noise, mu included, so comparing runs at
# different dt compared different trajectories). Case 1 isolates the transport
# by setting h'(phi) = 0; case 2 activates the coupling and proves it moved.
add_executable(test_m3_transport test_m3_transport.cxx)
target_link_libraries(test_m3_transport PRIVATE alouette_core)
add_dependencies(test_m3_transport alouette_core)
add_test(NAME m3.transport_conservation COMMAND test_m3_transport)
set_tests_properties(m3.transport_conservation PROPERTIES TIMEOUT 300)


# --- M3 / test F: the equilibrium interface ---------------------------------
# Gated on what is TRUE: the sigma measurement against the analytic
# sqrt(2 kappa W)/6 = 1/3, mass conservation, and the relaxation direction.
# OPEN FINDING O9 -- the local-equilibrium property (mu uniform at mu*) FAILS and
# is RECORDED rather than asserted, so the finding is visible in every run
# without a permanently red suite. See docs/M3_CONFORMANCE_AUDIT.md.
add_executable(test_m3_interface test_m3_interface.cxx)
target_link_libraries(test_m3_interface PRIVATE alouette_core)
add_dependencies(test_m3_interface alouette_core)
add_test(NAME m3.interface_equilibrium COMMAND test_m3_interface)
set_tests_properties(m3.interface_equilibrium PROPERTIES TIMEOUT 300)

# --- initial conditions are declared, not invented ---------------------------
# The CLI's generic default fills EVERY field with noise, so a grand-potential
# run started at c ~ 0 when the physical composition is ~0.75: it converged and
# looked plausible while simulating nothing. The IC now lives in the declaration.
# This checks it is honoured, that a bad one is REFUSED rather than defaulted,
# and that a declaration without one is unchanged.
add_test(NAME cli.initial_condition
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/check_initial_condition.sh
                 $<TARGET_FILE:alouette>)
set_tests_properties(cli.initial_condition PROPERTIES
  TIMEOUT 300 SKIP_RETURN_CODE 77)

# --- the specification's grand-potential fixture -----------------------------
# Unequal susceptibilities (chi_a = 0.8, chi_b = 1.2), deliberately, "to expose
# coupling mistakes". It VALIDATES and reproduces the specification's closed
# forms, but cannot be EMITTED until M3b (the variable-coefficient mu operator).
# This pins both halves; invert it when M3b lands.
add_test(NAME gp.fixture_valid_and_blocked
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/check_gp_fixture.sh)
set_tests_properties(gp.fixture_valid_and_blocked PROPERTIES
  TIMEOUT 120 SKIP_RETURN_CODE 77)

# --- spec section 5: grand-potential thermodynamics (TH-01..TH-05) -----------
# The model's CALLABLE thermodynamics against analytic values, with a
# finite-difference step sweep so truncation error is distinguished from
# roundoff. Runs on the shipped matched-chi declaration because the spec's
# unequal-chi fixture cannot be emitted until M3b; everything is written against
# the declared h and g and the model's reported chi, so it transfers unchanged.
add_executable(test_m3_thermodynamics test_m3_thermodynamics.cxx)
target_link_libraries(test_m3_thermodynamics PRIVATE alouette_core)
add_dependencies(test_m3_thermodynamics alouette_core)
add_test(NAME m3.thermodynamics COMMAND test_m3_thermodynamics)
set_tests_properties(m3.thermodynamics PROPERTIES TIMEOUT 120)

# --- spec TI-03: the reference-operator split is exact -----------------------
# L_c = -Dref k^2, n_c = M*mu - Dref*c, P_c = -k^2 gives EXACTLY div(M grad mu)
# for any Dref, so the answer must not depend on it. Two declarations identical
# except Dref (8x apart) must converge to the same solution, and the composition
# zero mode must not move at all -- both terms carry a factor k^2.
add_test(NAME m3.reference_split
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/check_reference_split.sh
                 $<TARGET_FILE:alouette>)
set_tests_properties(m3.reference_split PROPERTIES
  TIMEOUT 600 SKIP_RETURN_CODE 77)

# --- spec §7 CP-02/03/04: the coupling, isolated -----------------------------
# Homogeneous transformation against an independent RK4 scalar ODE, zero
# mobility, and a frozen order parameter. Plus the regression for the
# unequal-chi constitutive defect these exposed.
alouette_add_pf_target(test_m3_coupling)
add_test(NAME m3.coupling COMMAND test_m3_coupling)
set_tests_properties(m3.coupling PROPERTIES TIMEOUT 300)

# --- spec §8 TI-02: the fully coupled manufactured solution ------------------
# phi and c driven together against a known answer, with the forcing derived
# twice (sympy in the declaration, closed form in the test) so a derivation or
# emitter error cannot hide.
alouette_add_pf_target(test_m3_mms)
add_test(NAME m3.mms COMMAND test_m3_mms)
set_tests_properties(m3.mms PROPERTIES TIMEOUT 600)

# --- spec §10 CO-02: free-energy directional derivatives ---------------------
# F is the DECLARED Lyapunov (omega + mu c = sum h_p f_p(c_p) identically), so
# this checks the solver's own energy against its own derivatives.
alouette_add_pf_target(test_m3_energy)
add_test(NAME m3.energy_derivatives COMMAND test_m3_energy)
set_tests_properties(m3.energy_derivatives PROPERTIES TIMEOUT 300)

# --- spec §11 IO-01/02 + PA-01/02: checkpoint/restart and rank equivalence ----
add_test(NAME m3.io_pa
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/check_m3_io_pa.sh
                 $<TARGET_FILE:alouette>)
set_tests_properties(m3.io_pa PROPERTIES
  TIMEOUT 600 LABELS mpi SKIP_RETURN_CODE 77)

# --- spec §13: the machine-readable verification report ----------------------
add_test(NAME m3.report
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/report_m3.sh
                 ${PROJECT_BINARY_DIR})
set_tests_properties(m3.report PROPERTIES
  TIMEOUT 1200 LABELS mpi SKIP_RETURN_CODE 77)

# --- derived fields in the frames (spec D2) ---------------------------------
# `mu` is not a solver field, so add() cannot take it. Checks that it is in the
# file, that its VALUES match an independent constitutive inversion, and that it
# is REFRESHED per frame -- a stale buffer is indistinguishable from physics.
alouette_add_pf_target(test_io_derived_field)
add_test(NAME io.derived_field COMMAND test_io_derived_field)
set_tests_properties(io.derived_field PROPERTIES TIMEOUT 300)

# --- spec SP-03 machinery: variable-coefficient operators --------------------
# div(a(u) grad v) = a lap v + grad a . grad v is a product of two derivatives,
# so no diagonal symbol can express it. The framework now supplies the
# derivatives and the operator becomes pointwise. Gated against an independently
# transcribed closed form, with the manufactured fields chosen so the 2/3-rule
# dealiasing is a no-op and the comparison is exact to roundoff.
alouette_add_pf_target(test_m3_varcoeff)
add_test(NAME m3.varcoeff COMMAND test_m3_varcoeff)
set_tests_properties(m3.varcoeff PROPERTIES TIMEOUT 300)

# --- spec SP-03 proper: a GENERATED model with a variable mobility ----------
# The machinery above is the framework capability; this is the grand-potential
# model that declares `M(phi)` and gets the pointwise operator emitted for it.
# The correction grad(M).grad(mu) cannot ride in the old density (P_c = -k^2
# would apply a Laplacian to it), so the model switches to P_c = 1 with the
# chain-rule partials of mu(phi, c) -- and those partials are the exact shape of
# the constant-chi bug this suite already paid for, hence the unequal-chi
# fixture and the non-uniform state. The kernel is compared against an
# independently transcribed closed form, to roundoff, and the one-step k = 0
# identity pins the conservation structure of both paths.
alouette_add_pf_target(test_m3_varmob)
add_test(NAME m3.varmob COMMAND test_m3_varmob)
set_tests_properties(m3.varmob PROPERTIES TIMEOUT 300)

# --- coupled thermal / phase-field with a phase-dependent conductivity -------
# The model this whole extension exists for: enthalpy form (so the latent heat is
# expressible at all), Moelans interpolation for alpha(phi), and the derivatives
# supplied by the framework to make div(alpha grad T) pointwise.
alouette_add_pf_target(test_thermal_phase_field)
add_test(NAME thermal.phase_field COMMAND test_thermal_phase_field)
set_tests_properties(thermal.phase_field PROPERTIES TIMEOUT 300)

# --- pore migration in UO2 (milestone M-a) -----------------------------------
# The SLOTH/PoroMigration model re-expressed in the conserved concentration:
# phi and rho evolve, T is frozen. Three serial gates on one binary: the
# constitutive callables (the factory values, the rho <-> psi round trip, the
# finite-difference partials, the refusals), the kernels against independently
# transcribed closed forms with non-vacuity teeth on every chain-rule term of
# the concentration flux, and the concentration diffusion in the frozen-phi
# limit (the scheme's own factor to 1e-12 plus first-order convergence).
# Experimental runner only; no production model/CLI registration.
add_executable(pore_potential_probe pore_potential_probe.cxx)
target_link_libraries(pore_potential_probe PRIVATE alouette_core)
add_test(NAME pore_migration.potential_probe_mode COMMAND pore_potential_probe --check)
set_tests_properties(pore_migration.potential_probe_mode PROPERTIES TIMEOUT 60)
if(MPIEXEC_EXECUTABLE)
  add_test(NAME pore_migration.potential_probe_mpi
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:pore_potential_probe> --check)
  set_tests_properties(pore_migration.potential_probe_mpi PROPERTIES TIMEOUT 60 LABELS mpi)
endif()

add_executable(test_pore_migration test_pore_migration.cxx)
target_link_libraries(test_pore_migration PRIVATE alouette_core)
add_dependencies(test_pore_migration alouette_core)
target_include_directories(test_pore_migration PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
foreach(gate IN ITEMS constitutive kernel_vs_callable psi_diffusion
                          thermal_smoke nonfinite_result_refusal)
  add_test(NAME pore_migration.${gate} COMMAND test_pore_migration ${gate})
  set_tests_properties(pore_migration.${gate} PROPERTIES TIMEOUT 300)
endforeach()

# --- pore migration (milestone M-b): the coupled relaxation -----------------
# Three serial gates on one binary, argv[1] selecting: the mass bookkeeping at
# a smooth band-limited state (G3), the uniform state plus the flat laminate's
# no-drift control and the interface energy on 320 and 448 (G4), and the
# coupled linearisation at a well bottom with the barrier top as its positive
# control. The state and dt choices are measured, not assumed: the explicit
# double well bounds dt < 4.2e-3, and an interface at the factory thickness is
# under-resolved enough that the dealiased state's constitutive image is the
# dominant error (the test header and DESIGN_PORE_MIGRATION.md sections 9-11
# record both).
add_executable(test_pore_migration_relax test_pore_migration_relax.cxx)
target_link_libraries(test_pore_migration_relax PRIVATE alouette_core)
add_dependencies(test_pore_migration_relax alouette_core)
target_include_directories(test_pore_migration_relax PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
foreach(gate IN ITEMS conservation equilibrium linearisation)
  add_test(NAME pore_migration.${gate} COMMAND test_pore_migration_relax ${gate})
  set_tests_properties(pore_migration.${gate} PROPERTIES TIMEOUT 600)
endforeach()

# --- pore migration (milestone M-c): migration and rank invariance -----------
# G6: the pore centroid's velocity under the frozen single-sine T0(y), on
# 256^2 at eps/dx = 6.1 (DESIGN section 11 item 9's resolution floor), three
# legs -- the spec's non-dimensional set, the same set with the gradient
# flipped (the parity control), and a set whose d psi_eq/dT has the SI sign
# (the physical, hot-ward direction). The direction is a sign, the rate is a
# pre-registered band in the KINETIC-limited velocity from the model's own
# callables (the diffusion-limited v* is 200x away here; the test header and
# DESIGN section 9 record why), and the transverse drift is a machine-level
# bound. The `migration` ctest entry selects that gate explicitly so the
# refined-grid control below does not add to its runtime.
add_executable(test_pore_migration_migration test_pore_migration_migration.cxx)
target_link_libraries(test_pore_migration_migration PRIVATE alouette_core)
add_dependencies(test_pore_migration_migration alouette_core)
target_include_directories(test_pore_migration_migration PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME pore_migration.migration COMMAND test_pore_migration_migration
         migration)
set_tests_properties(pore_migration.migration PROPERTIES TIMEOUT 600)

# G6's refined-grid filter control (DESIGN section 11 item 9): exactly the
# stock leg above, at 512^2 (eps/dx = 12.22) on the same 2 pi box, run twice --
# the 2/3 filter ON and OFF -- so the original 2% dealias-sensitivity band is
# re-tested at the resolution that can support it. np = 4 is for WALL TIME (the
# migration path's np-invariance is pore_migration.rank_invariance's job); the
# r2c rank ceiling at 512^2 is min(512, 257) = 257, so np = 4 is legal. One
# entry, not a fixture trio: both filter settings run inside one mpirun.
if(ALOUETTE_MPIRUN)
  add_test(NAME pore_migration.refined_filter
    COMMAND ${ALOUETTE_MPIRUN} -np 4
            $<TARGET_FILE:test_pore_migration_migration> refined_filter)
  set_tests_properties(pore_migration.refined_filter PROPERTIES
    TIMEOUT 2400 LABELS mpi)
endif()

# The thermal-LOADING gate (DESIGN section 5 item 2's ramp alternative, the
# oracle advice pass's item 10 finding): the ramp profile's exact identities
# (pole-to-pole 2 R grad_temp, seam continuity, and the sampled spectral
# derivative against the profile's own analytic peak -- the no-seam-spike pin)
# plus one migration leg with the ramp T0 against the same-window sine leg's
# direction. Serial: the sine stays the default everywhere else, and the ramp
# is an ALTERNATIVE IC, so nothing here re-pins a G6 number. Two 400-step legs
# at 256^2 (one without the source accumulation), hence TIMEOUT 900.
add_test(NAME pore_migration.loading COMMAND test_pore_migration_migration
         loading)
set_tests_properties(pore_migration.loading PROPERTIES TIMEOUT 900)

# The coupled held-gradient (affine) mode (DESIGN section 11 item 10's hook):
# the caller-owned geometry, the thermodynamics at Theta and the psi_T E flux
# term. Three serial gates on one binary (the kernels vs an independent affine
# transcription with drop-one-term teeth and the missing-geometry/3D refusals;
# the migration direction/parity/free-control; the seam-isolation comparison
# against the phase-3 ramp profile with its two pre-registered budgets) plus the
# np 1/2/4 rank-invariance fixture trio (a per-rank geometry, so the offset
# arithmetic is exercised). The frozen and E = 0 paths are untouched: this is a
# new mode, not a change to the pinned ones.
add_executable(test_pore_migration_affine test_pore_migration_affine.cxx)
target_link_libraries(test_pore_migration_affine PRIVATE alouette_core)
add_dependencies(test_pore_migration_affine alouette_core)
target_include_directories(test_pore_migration_affine PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME pore_migration.affine_kernel
  COMMAND test_pore_migration_affine kernel)
set_tests_properties(pore_migration.affine_kernel PROPERTIES TIMEOUT 900)
add_test(NAME pore_migration.affine_migration
  COMMAND test_pore_migration_affine migration)
set_tests_properties(pore_migration.affine_migration PROPERTIES TIMEOUT 1200)
add_test(NAME pore_migration.affine_seam
  COMMAND test_pore_migration_affine seam)
set_tests_properties(pore_migration.affine_seam PROPERTIES TIMEOUT 1200)
add_test(NAME pore_migration.affine_rank_invariance_1
  COMMAND test_pore_migration_affine rank_invariance
          ${CMAKE_CURRENT_BINARY_DIR}/pore_migration_affine_rank --anchor)
set_tests_properties(pore_migration.affine_rank_invariance_1 PROPERTIES
  FIXTURES_SETUP pore_migration_affine_rank_anchor TIMEOUT 900 LABELS mpi)
if(ALOUETTE_MPIRUN)
  foreach(np 2 4)
    add_test(NAME pore_migration.affine_rank_invariance_${np}
      COMMAND ${ALOUETTE_MPIRUN} -np ${np}
              $<TARGET_FILE:test_pore_migration_affine>
              rank_invariance ${CMAKE_CURRENT_BINARY_DIR}/pore_migration_affine_rank)
    set_tests_properties(pore_migration.affine_rank_invariance_${np} PROPERTIES
      FIXTURES_REQUIRED pore_migration_affine_rank_anchor RUN_SERIAL TRUE
      TIMEOUT 900 LABELS mpi)
  endforeach()

  # The two MPI regressions of the affine mode's REFUSALS (2026-11-11 review,
  # ora-6 items 3 and 4). global_3d: a 3D GLOBAL grid decomposed into one-plane
  # slabs (local nz == 1 on every rank, FieldDerivatives::dim == 3) must refuse
  # in affine mode; the local-extent check alone cannot see it. collective: one
  # rank never calls set_geometry, and BOTH derived_field and the affine step
  # must refuse on EVERY rank through the collective guard (the F07 hang shape)
  # rather than let one rank unwind into the next collective.
  add_test(NAME pore_migration.affine_global_3d
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_pore_migration_affine>
            global_3d)
  set_tests_properties(pore_migration.affine_global_3d PROPERTIES
    RUN_SERIAL TRUE TIMEOUT 300 LABELS mpi)
  add_test(NAME pore_migration.affine_collective
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_pore_migration_affine>
            collective)
  set_tests_properties(pore_migration.affine_collective PROPERTIES
    RUN_SERIAL TRUE TIMEOUT 300 LABELS mpi)
endif()

# W03 first slice: the prescribed-state test6 coefficient and LOCAL Jacobian
# terms, transcribed independently from test6/coefficients.json and checked
# against the model's callables. Serial and solver-free: it does not assemble
# an FE residual, run the reference or implement the monolithic solve.
add_executable(test_pore_test6_terms test_pore_test6_terms.cxx)
target_link_libraries(test_pore_test6_terms PRIVATE alouette_core)
add_dependencies(test_pore_test6_terms alouette_core)
add_test(NAME pore_migration.test6_terms COMMAND test_pore_test6_terms)
set_tests_properties(pore_migration.test6_terms PROPERTIES TIMEOUT 120)

# W03 complete alouette-only probe: real model callables and heat solve versus
# an independent symbolic-law/face-once oracle, with four-block directional
# checks and malformed-export/omission negative controls. No SLOTH execution.
add_executable(test_boundary_pore_reference_step test_boundary_pore_reference_step.cxx)
target_link_libraries(test_boundary_pore_reference_step PRIVATE alouette_core)
add_test(NAME pore_migration.test6_step
  COMMAND ${ALOUETTE_CODEGEN_PYTHON}
          ${PROJECT_SOURCE_DIR}/scripts/compare_pore_sloth_step.py self-test
          $<TARGET_FILE:test_boundary_pore_reference_step>
          ${CMAKE_CURRENT_BINARY_DIR}/test6_step_exports)
set_tests_properties(pore_migration.test6_step PROPERTIES TIMEOUT 180
  SKIP_RETURN_CODE 77 ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")

add_executable(test_joint_pore test_joint_pore.cxx)
target_link_libraries(test_joint_pore PRIVATE alouette_core)
add_test(NAME bc.joint_test6 COMMAND test_joint_pore)
set_tests_properties(bc.joint_test6 PROPERTIES TIMEOUT 180 ENVIRONMENT "OMP_NUM_THREADS=1")
if(ALOUETTE_WITH_GPU)
  add_test(NAME gpu.bc_joint_1 COMMAND test_joint_pore cuda)
  set_tests_properties(gpu.bc_joint_1 PROPERTIES
    TIMEOUT 240 LABELS gpu RESOURCE_LOCK alouette_gpu
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  if(MPIEXEC_EXECUTABLE)
    foreach(np 2 4)
      add_test(NAME gpu.bc_joint_${np}
        COMMAND ${ALOUETTE_MPIRUN} -np ${np} $<TARGET_FILE:test_joint_pore> cuda)
      set_tests_properties(gpu.bc_joint_${np} PROPERTIES
        TIMEOUT 240 LABELS "gpu;mpi" RESOURCE_LOCK alouette_gpu
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
    endforeach()
  endif()
endif()
if(ALOUETTE_MPIRUN)
  foreach(np IN ITEMS 2 3 4)
    add_test(NAME bc.joint_test6_mpi_${np}
      COMMAND ${ALOUETTE_MPIRUN} -np ${np} $<TARGET_FILE:test_joint_pore>)
    set_tests_properties(bc.joint_test6_mpi_${np} PROPERTIES TIMEOUT 180 LABELS mpi)
  endforeach()
endif()
add_test(NAME bc.joint_test6_si_oracle
  COMMAND ${ALOUETTE_CODEGEN_PYTHON} ${PROJECT_SOURCE_DIR}/tests/python/joint_pore_oracle.py
          $<TARGET_FILE:test_joint_pore> ${CMAKE_CURRENT_BINARY_DIR}/joint_si_operator.json)
set_tests_properties(bc.joint_test6_si_oracle PROPERTIES
  TIMEOUT 120 SKIP_RETURN_CODE 77 ENVIRONMENT "OMP_NUM_THREADS=1")
if(ALOUETTE_WITH_GPU)
  add_test(NAME gpu.bc_joint_si_oracle
    COMMAND ${ALOUETTE_CODEGEN_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/python/joint_pore_oracle.py
            $<TARGET_FILE:test_joint_pore> ${CMAKE_CURRENT_BINARY_DIR}/cuda_joint_si_operator.json --cuda)
  set_tests_properties(gpu.bc_joint_si_oracle PROPERTIES TIMEOUT 120
    LABELS gpu RESOURCE_LOCK alouette_gpu SKIP_RETURN_CODE 77
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()

# The equation-transformation gate (fix-9): the concentration source and the
# flux hook must compose to the reference's POTENTIAL equation pointwise on a
# non-uniform state with nonzero lap(phi) -- reconstruct d_t psi from the
# scheme's own total rate and require C d_t psi + b d_t phi == div J. Serial.
add_executable(test_pore_migration_transform
               test_pore_migration_transform.cxx)
target_link_libraries(test_pore_migration_transform PRIVATE alouette_core)
add_dependencies(test_pore_migration_transform alouette_core)
target_include_directories(test_pore_migration_transform PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME pore_migration.transform COMMAND test_pore_migration_transform)
set_tests_properties(pore_migration.transform PROPERTIES TIMEOUT 300)

# The rank-invariance trio: the np=1 anchor writes anchor.h5 + the hexfloat
# Lyapunov report (FIXTURES_SETUP); the np=2/4 entries load the anchor as the
# gather and memcmp their local slabs against it (FIXTURES_REQUIRED,
# RUN_SERIAL because they read the same directory -- the fission_gas and
# m4.rank_invariance pattern). The problem is a small MIGRATION state, so the
# flux hook is under every decomposition, not just the pointwise terms.
add_executable(test_pore_migration_rank_invariance
               test_pore_migration_rank_invariance.cxx)
target_link_libraries(test_pore_migration_rank_invariance PRIVATE alouette_core)
add_dependencies(test_pore_migration_rank_invariance alouette_core)
add_test(NAME pore_migration.rank_invariance_1
  COMMAND test_pore_migration_rank_invariance
          ${CMAKE_CURRENT_BINARY_DIR}/pore_migration_rank --anchor)
set_tests_properties(pore_migration.rank_invariance_1 PROPERTIES
  FIXTURES_SETUP pore_migration_rank_anchor TIMEOUT 300 LABELS mpi)
if(ALOUETTE_MPIRUN)
  foreach(np 2 4)
    add_test(NAME pore_migration.rank_invariance_${np}
      COMMAND ${ALOUETTE_MPIRUN} -np ${np}
              $<TARGET_FILE:test_pore_migration_rank_invariance>
              ${CMAKE_CURRENT_BINARY_DIR}/pore_migration_rank)
    set_tests_properties(pore_migration.rank_invariance_${np} PROPERTIES
      FIXTURES_REQUIRED pore_migration_rank_anchor RUN_SERIAL TRUE
      TIMEOUT 600 LABELS mpi)
  endforeach()
endif()

# The `pore_migration_run` CLI (M-c): 2D frames through the real VTK reader,
# every declared and derived array, the bit-exact restart leg and the
# unknown-key refusal. The script is owned by the CLI lane; this only registers
# it, in the fission_gas.cli shape.
add_test(NAME pore_migration.cli
  COMMAND ${PROJECT_SOURCE_DIR}/scripts/check_pore_migration_cli.sh
          $<TARGET_FILE:alouette> ${PROJECT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(pore_migration.cli PROPERTIES
  TIMEOUT 300 SKIP_RETURN_CODE 77)

# The SI initial state at a step INSIDE the measured explicit bound. The
# reference step dt = 1e-9 with four substeps is OUTSIDE it in the SI set
# (DESIGN_PORE_MIGRATION.md section 11 item 9: pre-fix-9 the phi-rho pair had
# a spurious growing eigenvalue peaking at 8.77568e8 1/s; fix-9's corrected
# source makes the coupling restoring, but the explicit pair is still stiff,
# so the drivers run at a measured-stable step); this gate pins that the
# model, the IC and the scheme run bounded and finite at dt = 1e-11 with
# eight substeps. The clamp's own regression gate is the clamp block of
# pore_migration.constitutive.
add_executable(test_pore_migration_si_stability
               test_pore_migration_si_stability.cxx)
target_link_libraries(test_pore_migration_si_stability PRIVATE alouette_core)
add_dependencies(test_pore_migration_si_stability alouette_core)
target_include_directories(test_pore_migration_si_stability PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME pore_migration.si_stability
  COMMAND test_pore_migration_si_stability si_stability)
set_tests_properties(pore_migration.si_stability PROPERTIES TIMEOUT 300)

# The SI window scan (DESIGN section 11 item 9's open question): the clean SI
# state at three grids -- 320x640 (the anchor, eps/dx = 3.2), 448x896 (4.5) and
# 600x1200 (6.0) -- stepped at dt = 1e-12 s with four substeps until the window
# ends (the model's coordinated refusal, the first non-finite state, or a
# 400-step cap = 4e-10 s), all three inside ONE mpirun at np = 4 for wall time.
# The widest grid's 2D r2c rank ceiling is min(1200, 301) = 301, so np = 4 is
# legal, and each leg asserts x is never split. The gate pins that the reachable
# window is strictly monotone in the coarser-axis resolution and that every state
# in the counted window is finite; the window lengths, end-state numbers and the
# pore centroid are GOLD records.
if(ALOUETTE_MPIRUN)
  add_test(NAME pore_migration.si_window_scan
    COMMAND ${ALOUETTE_MPIRUN} -np 4
            $<TARGET_FILE:test_pore_migration_si_stability> si_window_scan)
  set_tests_properties(pore_migration.si_window_scan PROPERTIES
    TIMEOUT 2400 LABELS mpi)
endif()

# --- pore migration, M-d: the thermal gate suite -----------------------------
# One binary, argv[1] selecting the leg: the thermal kernels against hand
# transcriptions (with drop-one-term teeth), the scheme's own amplification and
# first-order convergence, G5 proper (the quasi-steady slope ratio on a slab,
# the pore diagnostic, the high-contrast transient), the heat bookkeeping and
# the checkpoint continuation. The conduction leg is the expensive one and gets
# its own 1800 s budget; the others run in seconds to a minute.
add_executable(test_pore_migration_thermal test_pore_migration_thermal.cxx)
target_link_libraries(test_pore_migration_thermal PRIVATE alouette_core)
add_dependencies(test_pore_migration_thermal alouette_core)
target_include_directories(test_pore_migration_thermal PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
foreach(gate IN ITEMS kernel scheme bookkeeping checkpoint)
  add_test(NAME pore_migration.thermal_${gate}
           COMMAND test_pore_migration_thermal ${gate})
  set_tests_properties(pore_migration.thermal_${gate} PROPERTIES TIMEOUT 600)
endforeach()
add_test(NAME pore_migration.conduction
  COMMAND test_pore_migration_thermal conduction)
set_tests_properties(pore_migration.conduction PROPERTIES TIMEOUT 1800)

# The thermal rank-invariance trio: the M-c fixture with the temperature
# EVOLVING. np=1 writes the anchor (the global fields plus the report); np=2/4
# load it as the gather and memcmp their local slabs. The extra assertion this
# family carries is that the thermal path is ACTIVE, not merely present: the
# rho field must move and mean(rho)'s move must be accounted for by the
# accumulated thermal + phase-change source.
add_executable(test_pore_migration_thermal_rank_invariance
               test_pore_migration_thermal_rank_invariance.cxx)
target_link_libraries(test_pore_migration_thermal_rank_invariance
                      PRIVATE alouette_core)
add_dependencies(test_pore_migration_thermal_rank_invariance alouette_core)
add_test(NAME pore_migration.thermal_rank_invariance_1
  COMMAND test_pore_migration_thermal_rank_invariance
          ${CMAKE_CURRENT_BINARY_DIR}/pore_migration_thermal_rank --anchor)
set_tests_properties(pore_migration.thermal_rank_invariance_1 PROPERTIES
  FIXTURES_SETUP pore_migration_thermal_rank_anchor TIMEOUT 600 LABELS mpi)
if(ALOUETTE_MPIRUN)
  foreach(np 2 4)
    add_test(NAME pore_migration.thermal_rank_invariance_${np}
      COMMAND ${ALOUETTE_MPIRUN} -np ${np}
              $<TARGET_FILE:test_pore_migration_thermal_rank_invariance>
              ${CMAKE_CURRENT_BINARY_DIR}/pore_migration_thermal_rank)
    set_tests_properties(pore_migration.thermal_rank_invariance_${np} PROPERTIES
      FIXTURES_REQUIRED pore_migration_thermal_rank_anchor RUN_SERIAL TRUE
      TIMEOUT 600 LABELS mpi)
  endforeach()
endif()

# --- F02: the flux-divergence transport (audit 2026-10-18) -------------------
# The model used to assemble div(alpha grad T) as the EXPANDED pointwise form
# `alpha lap T + grad(alpha).grad T`, whose sampled products fold unresolved
# harmonics onto the DC mode: the enthalpy total drifted by dt * 0.288 per step
# on the audit's fixture at Nx = 24. The transport is now a flux divergence
# (Model::has_flux / flux_density; D1-D3 of docs/DESIGN_THERMAL_FLUX_TRANSPORT.md),
# whose k = 0 symbol is exactly zero on every grid. This gate carries the old
# assembly IN-TEST (the m4 negative-control pattern) so the failure stays
# demonstrable after the conversion, plus the resolved-grid operator leg and the
# matched-conductivity invariance. SERIAL: the fixture is 1D-in-2D (Ny = 1),
# where the 2D rank ceiling is min(Nx, Ny) = 1 by design, like the Stefan case.
# One ctest entry (the dotted name IS the gate), like the F01 block below:
# the bare+dotted pairs of older blocks run the same binary twice.
add_executable(test_thermal_flux_conservation test_thermal_flux_conservation.cxx)
target_link_libraries(test_thermal_flux_conservation PRIVATE alouette_core)
add_dependencies(test_thermal_flux_conservation alouette_core)
target_include_directories(test_thermal_flux_conservation PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME thermal.flux_conservation COMMAND test_thermal_flux_conservation)
set_tests_properties(thermal.flux_conservation PROPERTIES TIMEOUT 300)

# --- the fission-gas model: the stage-3 gates ------------------------------
# The pointwise kernels are generated (tools/codegen_fission_gas_*.py) and
# compiled into alouette_core, so this test only needs the library.
add_executable(test_fission_gas test_fission_gas.cxx)
target_link_libraries(test_fission_gas PRIVATE alouette_core)
add_dependencies(test_fission_gas alouette_core)
add_test(NAME fission_gas.gates COMMAND test_fission_gas)
set_tests_properties(fission_gas.gates PROPERTIES TIMEOUT 300)

# The stage-1 and stage-2 gates: the exact-value pins on the generated
# kernels the model runs. They used to live in a standalone CMake project
# (tests/fission_gas/CMakeLists.txt) with its own interpreter discovery and
# its own copy of the generated headers, which put the ONLY exact-value pins
# on those kernels OUTSIDE the default suite: a generator regression would
# have shipped unverified. The generated headers are PUBLIC on
# alouette_core, so the tests register like any other gate.
add_executable(test_fission_gas_thermodynamics
               fission_gas/test_thermodynamics.cxx)
target_link_libraries(test_fission_gas_thermodynamics PRIVATE alouette_core)
add_dependencies(test_fission_gas_thermodynamics alouette_core)
add_test(NAME fission_gas.thermodynamics COMMAND test_fission_gas_thermodynamics)
set_tests_properties(fission_gas.thermodynamics PROPERTIES TIMEOUT 60)

add_executable(test_fission_gas_interpolation
               fission_gas/test_interpolation.cxx)
target_link_libraries(test_fission_gas_interpolation PRIVATE alouette_core)
add_dependencies(test_fission_gas_interpolation alouette_core)
add_test(NAME fission_gas.interpolation COMMAND test_fission_gas_interpolation)
set_tests_properties(fission_gas.interpolation PROPERTIES TIMEOUT 60)

# --- the fission-gas stage-4 gates: the interface ---------------------------
# The planar interface energy against the 2019 Eq. (15), the exact gamma =
# 3/2 anchor, the general-gamma references (computed independently by
# tools/fission_gas_interface_reference.py), the third phase and the width
# convergence. The gate runs in SI with Kim's parameters, because the
# numbers it checks (sigma_mm = 1.5 J/m^2, sigma_mb = 1.167 J/m^2) are the
# material's. See docs/DESIGN_STAGE4_INTERFACE.md.
add_executable(test_fission_gas_interface
               test_fission_gas_interface.cxx)
target_link_libraries(test_fission_gas_interface PRIVATE alouette_core)
add_dependencies(test_fission_gas_interface alouette_core)
add_test(NAME fission_gas.interface COMMAND test_fission_gas_interface)
set_tests_properties(fission_gas.interface PROPERTIES TIMEOUT 300)

# The stage-4 bubble on a grain boundary: the dihedral angle against Young's
# relation, with the interface energies the model itself produces. It runs
# in SI with Kim's constants and relaxes a deliberately wrong (90 degree)
# circular cap toward the lens. See docs/DESIGN_STAGE4_INTERFACE.md.
add_executable(test_fission_gas_bubble test_fission_gas_bubble.cxx)
target_link_libraries(test_fission_gas_bubble PRIVATE alouette_core)
add_dependencies(test_fission_gas_bubble alouette_core)
add_test(NAME fission_gas.bubble_gb COMMAND test_fission_gas_bubble)
set_tests_properties(fission_gas.bubble_gb PROPERTIES TIMEOUT 600)

# --- stage 5 (docs/DESIGN_STAGE5_MULTID.md) -------------------------------
# three_d: the 3D MMS and the exact 3D planar interface, np = 1.
add_executable(test_fission_gas_three_d test_fission_gas_three_d.cxx)
target_link_libraries(test_fission_gas_three_d PRIVATE alouette_core)
add_dependencies(test_fission_gas_three_d alouette_core)
add_test(NAME fission_gas.three_d COMMAND test_fission_gas_three_d)
set_tests_properties(fission_gas.three_d PROPERTIES TIMEOUT 600)

# The rank-invariance trio: the np=1 anchor writes anchor.h5 + the hexfloat
# report (FIXTURES_SETUP); the np=2/4 entries load the anchor as the gather
# and memcmp their local slabs against it (FIXTURES_REQUIRED, RUN_SERIAL
# because they read the same directory -- the m4.rank_invariance pattern).
add_executable(test_fission_gas_rank_invariance
               test_fission_gas_rank_invariance.cxx)
target_link_libraries(test_fission_gas_rank_invariance PRIVATE alouette_core)
add_dependencies(test_fission_gas_rank_invariance alouette_core)
add_test(NAME fission_gas.rank_invariance_1
  COMMAND test_fission_gas_rank_invariance
          ${CMAKE_CURRENT_BINARY_DIR}/fission_gas_rank --anchor)
set_tests_properties(fission_gas.rank_invariance_1 PROPERTIES
  FIXTURES_SETUP fission_gas_rank_anchor TIMEOUT 300 LABELS mpi)
if(ALOUETTE_MPIRUN)
  foreach(np 2 4)
    add_test(NAME fission_gas.rank_invariance_${np}
      COMMAND ${ALOUETTE_MPIRUN} -np ${np}
              $<TARGET_FILE:test_fission_gas_rank_invariance>
              ${CMAKE_CURRENT_BINARY_DIR}/fission_gas_rank)
    set_tests_properties(fission_gas.rank_invariance_${np} PROPERTIES
      FIXTURES_REQUIRED fission_gas_rank_anchor RUN_SERIAL TRUE
      TIMEOUT 600 LABELS mpi)
  endforeach()
endif()

# checkpoint: the five-field restart, 2D and 3D, bit-identical, np = 1.
add_executable(test_fission_gas_checkpoint test_fission_gas_checkpoint.cxx)
target_link_libraries(test_fission_gas_checkpoint PRIVATE alouette_core)
add_dependencies(test_fission_gas_checkpoint alouette_core)
add_test(NAME fission_gas.checkpoint COMMAND test_fission_gas_checkpoint)
set_tests_properties(fission_gas.checkpoint PROPERTIES TIMEOUT 600)

# cli: the fission_gas_run command's 2D and 3D frames through the real VTK
# reader, the seven derived arrays, the bit-exact restart leg and the
# config refusal.
add_test(NAME fission_gas.cli
  COMMAND ${PROJECT_SOURCE_DIR}/scripts/check_fission_gas_cli.sh
          $<TARGET_FILE:alouette> ${PROJECT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(fission_gas.cli PROPERTIES
  TIMEOUT 600 SKIP_RETURN_CODE 77)

# A10 (the 2026-11-09 audit): phase_field_run refuses an unknown argument and
# a value flag at end of argv, with exit 2 and the usage text on stderr, the
# contract fission_gas_run already had. The script runs a valid one-step case
# first as a positive control.
add_test(NAME cli.phase_field_run
  COMMAND ${PROJECT_SOURCE_DIR}/scripts/check_phase_field_cli.sh
          $<TARGET_FILE:alouette> ${PROJECT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(cli.phase_field_run PROPERTIES
  TIMEOUT 300 SKIP_RETURN_CODE 77)

# P4 (2026-11-10): `--fft c2c` must actually select FftKind::C2C in BOTH CLI
# front ends. The check discriminates the backend on a 4x8 grid at np=4: the
# r2c ceiling is min(Ny*Nz, (Nx/2+1)*Nz, (Nx/2+1)*Ny) = 3, while the c2c cap is
# min(Nx, Ny) = 4, so explicit r2c and the default must refuse and c2c must
# complete. It also checks the unknown-value refusal and the fission_gas_run
# np=1 paths. The pre-fix behavior can be reproduced by passing the baseline
# CLI as the script's optional fourth argument (ctest passes none).
if(ALOUETTE_MPIRUN)
  add_test(NAME cli.fft_selection
    COMMAND ${CMAKE_COMMAND} -E env "MPI_LAUNCHER=${ALOUETTE_MPIRUN}"
            ${PROJECT_SOURCE_DIR}/scripts/check_cli_fft_selection.sh
            $<TARGET_FILE:alouette> ${PROJECT_SOURCE_DIR}
            ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(cli.fft_selection PROPERTIES
    TIMEOUT 300 LABELS mpi SKIP_RETURN_CODE 77)
endif()

# --- F01 regression: 3D derivative dimensionality under decomposition --------
# derivs_.dim must come from the GLOBAL Nz, not this rank's slab depth: with
# np = Nz each rank holds ONE z-plane, and a slab-derived dimension silently
# dropped every z chain-rule term of ThermalPhaseField while the Laplacian kept
# the z wavenumbers (audit F01). The gate runs the same 3D problem at np = 1
# (the measured anchors) and np = 4; pre-fix np = 4 misses the anchors by
# >= 4e-5 relative (tolerance 1e-12). NOT Nz = 2: on a 2-point z axis the only
# non-DC z-mode is the Nyquist mode, whose discrete first derivative vanishes
# identically, so that grid is blind to the defect (measured with the unfixed
# code; see the test's header). The test asserts its own "one z-plane per rank"
# configuration, so a future decomposition change fails loudly instead of
# quietly losing its teeth.
add_executable(test_thermal_phase_field_3d test_thermal_phase_field_3d.cxx)
target_link_libraries(test_thermal_phase_field_3d PRIVATE alouette_core)
add_dependencies(test_thermal_phase_field_3d alouette_core)
target_include_directories(test_thermal_phase_field_3d PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME thermal.phase_field_3d_1 COMMAND test_thermal_phase_field_3d)
set_tests_properties(thermal.phase_field_3d_1 PROPERTIES TIMEOUT 600 LABELS mpi)
if(ALOUETTE_MPIRUN)
  add_test(NAME thermal.phase_field_3d_4 COMMAND ${ALOUETTE_MPIRUN} -np 4
           $<TARGET_FILE:test_thermal_phase_field_3d>)
  set_tests_properties(thermal.phase_field_3d_4 PROPERTIES TIMEOUT 600
    LABELS mpi)
endif()

# --- F07 regression: the collective-safe validation gate ---------------------
# A pre-collective validation that can fail on ONE rank must not strand its
# peers inside the collective (audit F07: a NaN in rank 0's slab used to throw
# there while rank 1 walked into heFFTe -- a deadlock, or an abort naming no
# cause). core/Collective.h reduces the local verdict BEFORE the collective;
# the PhaseFieldMap conversions are its first caller. This gate plants
# one-rank faults (a NaN in a local slab, an inverted coexistence pair, a
# wrong-shaped field) and requires EVERY rank to catch, with the message
# naming the culprit. np=2 is the tooth; the np=1 entry pins the degenerate
# single-rank behaviour. The binary's `nan` mode runs case 2 alone and is the
# fix's step-1 capture lane (run it under `timeout` against unfixed code).
add_executable(test_collective_validation test_collective_validation.cxx)
target_link_libraries(test_collective_validation PRIVATE alouette_core)
add_dependencies(test_collective_validation alouette_core)
add_test(NAME runtime.collective_validation_1
  COMMAND $<TARGET_FILE:test_collective_validation>)
set_tests_properties(runtime.collective_validation_1 PROPERTIES TIMEOUT 120 LABELS mpi)
if(ALOUETTE_MPIRUN)
  add_test(NAME runtime.collective_validation
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_collective_validation>)
  set_tests_properties(runtime.collective_validation PROPERTIES TIMEOUT 120 LABELS mpi)

  # A03 (the 2026-11-09 audit): the constitutive and provider EXCEPTION paths.
  # Each is its own entry so a regression fails ONE named check inside a bounded
  # timeout (a deadlock is the pre-fix signature, and the timeout is what turns
  # it into a FAIL instead of a stalled suite). The binary asserts the
  # byte-identical message on EVERY rank inside each case.
  foreach(a03_case mechanics_nan_coordinated mechanics_property_coordinated
          output_provider_throw)
    add_test(NAME runtime.${a03_case}
      COMMAND ${ALOUETTE_MPIRUN} -np 2
              $<TARGET_FILE:test_collective_validation> ${a03_case})
    set_tests_properties(runtime.${a03_case} PROPERTIES TIMEOUT 60 LABELS mpi)
  endforeach()
endif()

# --- Stefan validation, case 1 ----------------------------------------------
# The first PHYSICAL validation of the coupled model: a 1D one-phase Stefan
# problem against the similarity solution, with the five diagnostics and the
# failure partition pre-registered in docs/M3_CONFORMANCE_AUDIT.md section 5.
# Serial on purpose: the grid is Ny = 1, so the 2D rank ceiling is 1.
alouette_add_pf_target(test_stefan)
add_test(NAME stefan.validation COMMAND test_stefan)
set_tests_properties(stefan.validation PROPERTIES TIMEOUT 1200)

# --- Stefan stability probe (DIAGNOSTIC, not a gate) ------------------------
# Takes its knobs on the command line so the variants run CONCURRENTLY.
add_executable(test_stefan_probe test_stefan_probe.cxx)
target_link_libraries(test_stefan_probe PRIVATE alouette_core)

# --- the latent-heat feedback's linear stability at the interface ------------
# E2 of docs/DESIGN_MOBILITY_CEILING.md: the coupled model is linearly unstable
# above a critical mobility, and the unstable eigenvalue belongs to the
# SEMI-DISCRETE OPERATOR, so no time scheme can remove it.
alouette_add_pf_target(test_latent_stability)
add_test(NAME latent_stability COMMAND test_latent_stability)

# --- M8.0: environment + build wiring probe ---------------------------------
# Permanent cheap test: imports the module, round-trips a numpy array through
# a trivial function. Catches ABI drift on env changes.
# Registered only when ALOUETTE_BUILD_PYTHON is ON and pybind11 was found.

# ALOUETTE_HAS_PYTHON is set by the root CMakeLists when the binding was
# built. If it is not set (option OFF, or pybind11 absent at configure time),
# we skip the registration entirely so a C++-only checkout stays green.
if(ALOUETTE_HAS_PYTHON)
  add_test(NAME m8.readme_smoke
    COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
      ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/python/readme_smoke.py
      ${PROJECT_SOURCE_DIR})
  set_tests_properties(m8.readme_smoke PROPERTIES
    TIMEOUT 90 SKIP_RETURN_CODE 77)
  add_test(NAME build.provenance_fallback
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/python/build_provenance.py
            ${PROJECT_SOURCE_DIR} ${CMAKE_COMMAND})
  set_tests_properties(build.provenance_fallback PROPERTIES
    TIMEOUT 90 SKIP_RETURN_CODE 77)
  add_test(NAME m8.run_manifest
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
            ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/python/run_manifest.py
            $<TARGET_FILE:alouette>)
  set_tests_properties(m8.run_manifest PROPERTIES
    TIMEOUT 180 SKIP_RETURN_CODE 77)
  add_test(NAME m8.checkpoint_integration
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/checkpoint_integration.py
            $<TARGET_FILE:alouette>)
  set_tests_properties(m8.checkpoint_integration PROPERTIES
    TIMEOUT 180 SKIP_RETURN_CODE 77)
  add_test(NAME m8.physics_identity
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/physics_identity.py
            $<TARGET_FILE:alouette>)
  set_tests_properties(m8.physics_identity PROPERTIES
    TIMEOUT 180 SKIP_RETURN_CODE 77)
  add_test(NAME m8.env_pairing
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/env_pairing.py)
  set_tests_properties(m8.env_pairing PROPERTIES
    TIMEOUT 60 SKIP_RETURN_CODE 77)

  # M8.1 gate 1: the binding contract (imports, refusals, the zero-copy
  # proof, keep-alive, exception mapping, the init-required guard).
  add_test(NAME m8.binding_contract
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/binding_contract.py)
  set_tests_properties(m8.binding_contract PROPERTIES
    TIMEOUT 120 SKIP_RETURN_CODE 77)

  # M8.1 gate 2: serial equivalence against a C++ anchor driver.
  # test_m8_anchor is a HELPER binary, not its own gate: it prints the
  # reference values and the gate is the Python comparison against them.
  add_executable(test_m8_anchor test_m8_anchor.cxx)
  target_link_libraries(test_m8_anchor PRIVATE alouette_core)
  add_dependencies(test_m8_anchor alouette_core)

  add_test(NAME m8.serial_equivalence
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/serial_equivalence.py
            $<TARGET_FILE:test_m8_anchor>)
  set_tests_properties(m8.serial_equivalence PROPERTIES
    TIMEOUT 300 SKIP_RETURN_CODE 77)

  # The hand-written FissionGas model's binding: the C++ anchor writes the
  # IC and the final five fields as raw doubles and %a diagnostics; the
  # script constructs the same model through the binding and compares BYTE
  # for byte (the binding adds no arithmetic), plus the explicit-D_ref path
  # and the refusals. np = 1 only: the model's np > 1 coverage is the
  # stage-5 rank-invariance gate (docs/DESIGN_STAGE5_MULTID.md).
  add_executable(test_fission_gas_anchor test_fission_gas_anchor.cxx)
  target_link_libraries(test_fission_gas_anchor PRIVATE alouette_core)
  add_dependencies(test_fission_gas_anchor alouette_core)
  add_test(NAME fission_gas.python
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/fission_gas_equivalence.py
            $<TARGET_FILE:test_fission_gas_anchor>)
  set_tests_properties(fission_gas.python PROPERTIES
    TIMEOUT 300 SKIP_RETURN_CODE 77)

  if(ALOUETTE_MPIRUN)
    foreach(np 1 2)
      add_test(NAME pore_migration.potential_python_${np}
        COMMAND ${ALOUETTE_MPIRUN} -np ${np} ${CMAKE_COMMAND} -E env
          "PYTHONPATH=${PROJECT_BINARY_DIR}/python" ${Python3_EXECUTABLE}
          ${CMAKE_CURRENT_SOURCE_DIR}/python/pore_potential.py)
      set_tests_properties(pore_migration.potential_python_${np}
        PROPERTIES TIMEOUT 120 LABELS mpi SKIP_RETURN_CODE 77)
    endforeach()
  endif()

  # M8.1 gate 3: the CLI is reproduced from Python (same declaration,
  # same grid/dt/steps). The CLI path is passed in as argv[1].
  add_test(NAME m8.cli_reproduction
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/cli_reproduction.py
            $<TARGET_FILE:alouette>)
  set_tests_properties(m8.cli_reproduction PROPERTIES
    TIMEOUT 300 SKIP_RETURN_CODE 77)

  # The CLI workload preflight: `--report-only` is byte-reproducible and
  # writes no output; `--report` keeps the accounting during a real run. The
  # CLI path is argv[1]. The numerical accounting is solver.workload_report.
  add_test(NAME cli.workload_report
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/cli_workload_report.py
            $<TARGET_FILE:alouette>)
  set_tests_properties(cli.workload_report PROPERTIES
    TIMEOUT 120 SKIP_RETURN_CODE 77)

  # M8.2 gate 4: np-invariance of set_field/gather/lyapunov from Python.
  # ctest gives no ordering guarantee, so the np=1 entry is a FIXTURE that
  # writes the anchor (global field + scalars); np=2/4 require it.
  add_test(NAME m8.rank_invariance_1
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/rank_invariance.py --anchor)
  set_tests_properties(m8.rank_invariance_1 PROPERTIES
    TIMEOUT 300 FIXTURES_SETUP m8_np1_anchor LABELS mpi SKIP_RETURN_CODE 77)
  if(ALOUETTE_MPIRUN)
    foreach(np 2 4)
      add_test(NAME m8.rank_invariance_${np}
        COMMAND ${ALOUETTE_MPIRUN} -np ${np}
                ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/python/rank_invariance.py)
      set_tests_properties(m8.rank_invariance_${np} PROPERTIES
        TIMEOUT 300 FIXTURES_REQUIRED m8_np1_anchor LABELS mpi SKIP_RETURN_CODE 77)
    endforeach()
  endif()

  # The local transfer path: each rank supplies only its own slab, and a
  # rank-local bad index/shape is a coordinated refusal on every rank.
  add_test(NAME m8.transfer_local_1
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/transfer_local.py)
  set_tests_properties(m8.transfer_local_1 PROPERTIES
    TIMEOUT 120 SKIP_RETURN_CODE 77)
  if(ALOUETTE_MPIRUN)
    add_test(NAME m8.transfer_local_2
      COMMAND ${ALOUETTE_MPIRUN} -np 2
              ${CMAKE_COMMAND} -E env
              "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
              ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/python/transfer_local.py)
    set_tests_properties(m8.transfer_local_2 PROPERTIES
      TIMEOUT 120 LABELS mpi SKIP_RETURN_CODE 77)
  endif()

  # M8.2 gate 5: ParaView frames written from Python, verified by the REAL
  # VTK reader (scripts/verify_vti.sh, which is itself tested).
  # argv[1] is the output directory (relative to the ctest CWD, build/tests).
  add_test(NAME m8.io_from_python_1
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/io_from_python.py out_m8_io_np1)
  set_tests_properties(m8.io_from_python_1 PROPERTIES
    TIMEOUT 300 SKIP_RETURN_CODE 77)
  if(ALOUETTE_MPIRUN)
    add_test(NAME m8.io_from_python_4
      COMMAND ${ALOUETTE_MPIRUN} -np 4
              ${CMAKE_COMMAND} -E env
              "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
              ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/python/io_from_python.py out_m8_io_np4)
    set_tests_properties(m8.io_from_python_4 PROPERTIES TIMEOUT 300
      LABELS mpi SKIP_RETURN_CODE 77)
  endif()

  # A03 (the 2026-11-09 audit): a Python derived provider that RAISES (or
  # returns a non-boolean) on one rank is refused, collectively, on every
  # rank. The C++ counterpart is runtime.output_provider_throw; this one also
  # pins the py::error_already_set / py::cast_error translation in
  # src/python/output.cxx. A deadlock fails the bounded TIMEOUT.
  if(ALOUETTE_MPIRUN)
    add_test(NAME m8.output_provider_throw
      COMMAND ${ALOUETTE_MPIRUN} -np 2
              ${CMAKE_COMMAND} -E env
              "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
              ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/python/output_provider_throw.py)
    set_tests_properties(m8.output_provider_throw PROPERTIES TIMEOUT 120
      LABELS mpi SKIP_RETURN_CODE 77)
  endif()

  # M8.2 gate 6: checkpoint/restart from Python, including the cross-np leg
  # (the script shells out to mpirun itself, like tests/test_checkpoint.cxx).
  # argv[1] is the mpirun executable.
  if(MPIEXEC_EXECUTABLE)
    add_test(NAME m8.checkpoint_from_python
      COMMAND ${CMAKE_COMMAND} -E env
              "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
              ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/python/checkpoint_from_python.py
              ${MPIEXEC_EXECUTABLE})
    set_tests_properties(m8.checkpoint_from_python PROPERTIES TIMEOUT 600
      LABELS mpi SKIP_RETURN_CODE 77)
  endif()

  # M8.2 gate 7: the embedding/shutdown contract (docs/DESIGN_M8_PYTHON.md
  # sec 4.4): the eight exit paths (a)-(h), each in a subprocess so exit
  # behaviour is observable. (a)-(e) are the original contract; (f)-(h) are
  # the F11 cases added by the 2026-10-18 audit fix -- owned teardown,
  # foreign-MPI teardown, and externally finalised MPI.)
  add_test(NAME m8.embedding_contract
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/embedding_contract.py)
  set_tests_properties(m8.embedding_contract PROPERTIES
    TIMEOUT 300 SKIP_RETURN_CODE 77)

  # G10: explicit Python CUDA selection, owned snapshots/setters/gather,
  # refusals, staged output, checkpoint and CLI mirror. Serial first, then
  # the shared-device np=2 leg.
  if(ALOUETTE_WITH_GPU)
    add_test(NAME gpu.python_cuda_binding
      COMMAND ${CMAKE_COMMAND} -E env
              "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
              ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/python/g10_cuda_binding.py
              $<TARGET_FILE:alouette> ${CMAKE_CURRENT_BINARY_DIR}/g10_python)
    set_tests_properties(gpu.python_cuda_binding PROPERTIES
      TIMEOUT 240 LABELS gpu RESOURCE_LOCK alouette_gpu SKIP_RETURN_CODE 77
      ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
    add_test(NAME gpu.homogenization_thermal_python
      COMMAND ${CMAKE_COMMAND} -E env
              "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
              ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/python/cuda_thermal_cell.py)
    set_tests_properties(gpu.homogenization_thermal_python PROPERTIES
      TIMEOUT 180 LABELS gpu RESOURCE_LOCK alouette_gpu SKIP_RETURN_CODE 77
      ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
    if(MPIEXEC_EXECUTABLE)
      add_test(NAME gpu.python_cuda_binding_np2
        COMMAND ${ALOUETTE_MPIRUN} -np 2
                ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/python/g10_cuda_binding.py
                $<TARGET_FILE:alouette> ${CMAKE_CURRENT_BINARY_DIR}/g10_python_np2)
      set_tests_properties(gpu.python_cuda_binding_np2 PROPERTIES
        TIMEOUT 240 LABELS "gpu;mpi" RESOURCE_LOCK alouette_gpu SKIP_RETURN_CODE 77
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
      add_test(NAME gpu.python_cuda_subcomm_np4
        COMMAND ${ALOUETTE_MPIRUN} -np 4
                ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/python/g10_subcommunicator.py
                ${CMAKE_CURRENT_BINARY_DIR}/g10_python_subcomm)
      set_tests_properties(gpu.python_cuda_subcomm_np4 PROPERTIES
        TIMEOUT 240 LABELS "gpu;mpi" RESOURCE_LOCK alouette_gpu SKIP_RETURN_CODE 77
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
      add_test(NAME gpu.homogenization_thermal_python_np2
        COMMAND ${ALOUETTE_MPIRUN} -np 2
                ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/python/cuda_thermal_cell.py)
      set_tests_properties(gpu.homogenization_thermal_python_np2 PROPERTIES
        TIMEOUT 180 LABELS "gpu;mpi" RESOURCE_LOCK alouette_gpu SKIP_RETURN_CODE 77
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
    endif()
  endif()

  # examples.python_smoke: a ROT ALARM for the Python mirrors of the C++
  # examples (docs/HANDOVER_M8.md section 11). The C++ examples cannot rot
  # against the library because they are build targets; the Python mirrors
  # have no build step, so this runs every examples/*/*.py with a tiny
  # step override and checks EXIT CODES only. Not a physics gate.
  add_test(NAME examples.python_smoke
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
            "OMP_NUM_THREADS=1"
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/examples_smoke.py
            ${PROJECT_SOURCE_DIR})
  set_tests_properties(examples.python_smoke PROPERTIES
    TIMEOUT 600 SKIP_RETURN_CODE 77)

  # pore_migration.morphology_example: the PYTHON-ONLY example
  # (examples/17_pore_morphology has no C++ program) end to end. The driver
  # runs the example for the three shape presets on the design note's tiny
  # config in isolated scratch dirs, then checks the exit code, the three
  # frames and three CSV rows, the pinned CSV schema, the monotone times, the
  # eight arrays through the REAL VTK reader (scripts/verify_vti.sh) and the
  # moment ordering. The same file is the analytic unittest module (its
  # __main__ branch is this driver; unittest discovery only sees the pure
  # geometry/morphology TestCases).
  add_test(NAME pore_migration.morphology_example
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
            "OMP_NUM_THREADS=1"
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/test_pore_morphology_example.py)
  set_tests_properties(pore_migration.morphology_example PROPERTIES
    TIMEOUT 60 SKIP_RETURN_CODE 77)

  # pore_migration.morphology_failure_2: the rank-0 FAILURE-PATH regression
  # under np = 2 (ora-8). A diagnostic failure (a degenerate mask) or an
  # unwritable CSV on rank 0 must terminate BOTH ranks promptly through the
  # collective provider refusal, never strand the peers in the next
  # collective. The driver shells out to mpirun itself (argv[1] is the
  # launcher, the m8.checkpoint_from_python pattern), and its own deadline
  # turns a stranded rank into a FAIL instead of a hung entry; the mpi label
  # keeps the launch out of the concurrent serial bulk.
  if(MPIEXEC_EXECUTABLE)
    add_test(NAME pore_migration.morphology_failure_2
      COMMAND ${CMAKE_COMMAND} -E env
              "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
              "OMP_NUM_THREADS=1"
              ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/python/test_pore_morphology_example.py
              failure-mpi ${MPIEXEC_EXECUTABLE})
    set_tests_properties(pore_migration.morphology_failure_2 PROPERTIES
      TIMEOUT 120 LABELS mpi SKIP_RETURN_CODE 77)
  endif()

  # --- the voxel-input Python gates (DESIGN_VOXEL_INPUT.md sec 10) -----------
  # voxel.python_binding: the whole bound contract at np=1 (owned-copy vs
  # live-view proofs, every refusal, the laminate pipeline to the pinned
  # values). Single-rank MPI runs fine concurrently (the m8.binding_contract
  # precedent, green in phase 1), so it carries NO mpi label.
  add_test(NAME voxel.python_binding
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
            "OMP_NUM_THREADS=1"
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/voxel_pipeline.py contract)
  set_tests_properties(voxel.python_binding PROPERTIES
    TIMEOUT 600 SKIP_RETURN_CODE 77)

  # voxel.python_rank_invariance: the binding's SLICE PROOF (design sec 10,
  # D9) -- a wrong rank/size slicing is invisible at np=1 and must break
  # lambda* at np=2/4. The m4 recipe (plain scheme, FIXED 50-iteration
  # schedule) makes the comparison well-posed across np. The anchor is
  # LABELS mpi not because one rank is expensive but because the FIXTURES
  # ordering must hold within phase 2 of the two-phase default suite run.
  add_test(NAME voxel.python_rank_invariance_1
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
            "OMP_NUM_THREADS=1"
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/voxel_pipeline.py anchor
            ${CMAKE_CURRENT_BINARY_DIR}/voxel_py_anchor.json)
  set_tests_properties(voxel.python_rank_invariance_1 PROPERTIES
    FIXTURES_SETUP voxel_py_anchor TIMEOUT 300 LABELS mpi SKIP_RETURN_CODE 77)
  if(ALOUETTE_MPIRUN)
    foreach(np 2 4)
      add_test(NAME voxel.python_rank_invariance_${np}
        COMMAND ${ALOUETTE_MPIRUN} -np ${np}
                ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/python/voxel_pipeline.py compare
                ${CMAKE_CURRENT_BINARY_DIR}/voxel_py_anchor.json)
      set_tests_properties(voxel.python_rank_invariance_${np} PROPERTIES
        FIXTURES_REQUIRED voxel_py_anchor RUN_SERIAL TRUE TIMEOUT 300
        LABELS mpi SKIP_RETURN_CODE 77)
    endforeach()
  endif()
endif()

# --- M4 homogenization gates -------------------------------------------------
# The gate table is pre-registered by docs/DESIGN_M4_HOMOGENIZATION.md
# section 6. The first gate proves the whole pipeline (the harmonic-face
# laminate is EXACT, design note section 3(b)); the rest are dispatched
# against the ThermalCell surface and registered here as they land.
#
# One gate: one target `test_m4_<gate>`, one ctest entry `m4.<gate>`, the
# gold-sample include path, and a timeout generous enough for a contrast-1e4
# plain-scheme budget run (the negative control walks up to 3x the FD count
# at ~1 ms per iteration).
function(alouette_add_m4_gate target)
  add_executable(${target} ${target}.cxx)
  target_link_libraries(${target} PRIVATE alouette_core)
  add_dependencies(${target} alouette_core)
  target_include_directories(${target} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/reference)
  string(REGEX REPLACE "^test_m4_" "" gate "${target}")
  add_test(NAME m4.${gate} COMMAND ${target})
  set_tests_properties(m4.${gate} PROPERTIES TIMEOUT 900)
endfunction()

alouette_add_m4_gate(test_m4_laminate_2d)
alouette_add_m4_gate(test_m4_anderson)
alouette_add_m4_gate(test_m4_classical_negative_control)
alouette_add_m4_gate(test_m4_contrast_1e4)
alouette_add_m4_gate(test_m4_hs_bounds_2d)
alouette_add_m4_gate(test_m4_laminate_teeth)
alouette_add_m4_gate(test_m4_mean_gradient)
alouette_add_m4_gate(test_m4_symmetry)
alouette_add_m4_gate(test_m4_three_d)
# The np = 2 entry for the 3D gate: the z-aligned laminate puts the interface
# ON the slab boundary, so the run genuinely exercises the construction-time
# D9 halo exchange -- the reason the fixture is z-aligned in the first place
# (docs/DESIGN_M4_HOMOGENIZATION.md section 6, the m4.three_d row).
if(ALOUETTE_MPIRUN)
  add_test(NAME m4.three_d_2 COMMAND ${ALOUETTE_MPIRUN} -np 2
           $<TARGET_FILE:test_m4_three_d>)
  set_tests_properties(m4.three_d_2 PROPERTIES TIMEOUT 900 LABELS mpi)
endif()

# The rank-invariance trio (docs/DESIGN_M4_HOMOGENIZATION.md section 6): the
# np=1 anchor writes the reference dumps (FIXTURES_SETUP); the np=2/4 entries
# reassemble the global fields from their per-rank slabs and compare
# byte-for-byte (FIXTURES_REQUIRED). The comparison modes write per-rank files
# into the SAME directory, so they must not overlap: RUN_SERIAL makes that
# explicit (ctest -j would otherwise interleave them).
add_executable(test_m4_rank_invariance test_m4_rank_invariance.cxx)
target_link_libraries(test_m4_rank_invariance PRIVATE alouette_core)
add_dependencies(test_m4_rank_invariance alouette_core)
target_include_directories(test_m4_rank_invariance PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME m4.rank_invariance_1
  COMMAND test_m4_rank_invariance ${CMAKE_CURRENT_BINARY_DIR}/m4_rank
          --anchor)
set_tests_properties(m4.rank_invariance_1 PROPERTIES
  FIXTURES_SETUP m4_rank_anchor TIMEOUT 300 LABELS mpi)
if(ALOUETTE_MPIRUN)
  add_test(NAME m4.rank_invariance_2
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_m4_rank_invariance>
            ${CMAKE_CURRENT_BINARY_DIR}/m4_rank)
  set_tests_properties(m4.rank_invariance_2 PROPERTIES
    FIXTURES_REQUIRED m4_rank_anchor RUN_SERIAL TRUE TIMEOUT 300 LABELS mpi)
  add_test(NAME m4.rank_invariance_4
    COMMAND ${ALOUETTE_MPIRUN} -np 4 $<TARGET_FILE:test_m4_rank_invariance>
            ${CMAKE_CURRENT_BINARY_DIR}/m4_rank)
  set_tests_properties(m4.rank_invariance_4 PROPERTIES
    FIXTURES_REQUIRED m4_rank_anchor RUN_SERIAL TRUE TIMEOUT 300 LABELS mpi)
endif()

# The monitor on ANISOTROPIC pitches: the residual symbols must be the
# PHYSICAL backward symbols, or the eta1 monitor stalls at the exact fixed
# point (found by the voxel example with real Merope spacing; the fix is in
# src/thermal/GreenOperator.cxx). Every other m4 gate runs h=1 isotropic,
# which is exactly why this cover was missing. The 2000-iteration budget is
# deliberately tight: the old h-scaled form burned 20000 and still reported
# converged=no, so it FAILS this gate, not merely its tolerance.
alouette_add_m4_gate(test_m4_anisotropic_monitor)

# A01 (the 2026-11-09 audit): the pre-projection monitor may not declare
# convergence. Both seeds are DIVERGENCE-FREE (eta == 0 at it = 0) yet wrong:
# `mean` seeds gradient(0) = 2E (the doubled mean reported effective(0,0) = 4
# instead of 2) and `curl` seeds E + 0.1 sin(2 pi y/L) e_x (a
# curl-incompatible mode the monitor cannot see). One binary, two entries;
# the `iterations() >= 2` assertion is the guard's direct pin.
add_executable(test_m4_iterate_guards test_m4_iterate_guards.cxx)
target_link_libraries(test_m4_iterate_guards PRIVATE alouette_core)
add_dependencies(test_m4_iterate_guards alouette_core)
target_include_directories(test_m4_iterate_guards PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME m4.iterate_mean_guard COMMAND test_m4_iterate_guards mean)
add_test(NAME m4.iterate_curl_guard COMMAND test_m4_iterate_guards curl)
set_tests_properties(m4.iterate_mean_guard m4.iterate_curl_guard
  PROPERTIES TIMEOUT 300)

# A05 (the 2026-11-09 audit): a non-physical conductivity voxel is refused at
# construction, also when an explicit positive lambda_ref would have hidden it
# from the midpoint test. `negative` and `zero` are uniform fields, `nan` is
# one NaN voxel, and `nan-mpi` plants the NaN on rank 1 only: the scan is
# rank-local data, so every rank must throw the byte-identical message before
# the constructor's first reduction (LABELS mpi, bounded TIMEOUT turns a
# missing coordination into a FAIL).
add_executable(test_m4_lambda_refusals test_m4_lambda_refusals.cxx)
target_link_libraries(test_m4_lambda_refusals PRIVATE alouette_core)
add_dependencies(test_m4_lambda_refusals alouette_core)
add_test(NAME m4.rejects_negative_lambda
  COMMAND test_m4_lambda_refusals negative)
add_test(NAME m4.rejects_zero_lambda COMMAND test_m4_lambda_refusals zero)
add_test(NAME m4.rejects_nan_lambda COMMAND test_m4_lambda_refusals nan)
set_tests_properties(m4.rejects_negative_lambda m4.rejects_zero_lambda
  m4.rejects_nan_lambda PROPERTIES TIMEOUT 60)
if(ALOUETTE_MPIRUN)
  add_test(NAME m4.rejects_nan_lambda_mpi
    COMMAND ${ALOUETTE_MPIRUN} -np 2
            $<TARGET_FILE:test_m4_lambda_refusals> nan-mpi)
  set_tests_properties(m4.rejects_nan_lambda_mpi PROPERTIES TIMEOUT 60
    LABELS mpi)
endif()

# --- the M5 gates (docs/DESIGN_M5_ELASTICITY.md sec 6) ----------------------
# The laminate family: the exact closed form (zero interface corrections,
# sec 3(b) v3 -- the voxel-centered sampling), the teeth (the free-entry face
# sampling must pass the scalars and FAIL the coupling loads), the anti-plane
# reduction (the M4 continuation proof), and the monitor-equilibrium pin (the
# gate the review proved necessary: the laminate PROVABLY cannot referee the
# eq. (24) transposition class, because both candidate assemblies coincide
# identically on the laminate's 1D spectral support; eta can). Serial gates:
# the fixtures are local-slab and the driver's reductions are global.
add_executable(test_m5_laminate test_m5_laminate.cxx)
target_link_libraries(test_m5_laminate PRIVATE alouette_core)
add_dependencies(test_m5_laminate alouette_core)
target_include_directories(test_m5_laminate PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME m5.laminate_exact COMMAND test_m5_laminate exact)
add_test(NAME m5.laminate_teeth COMMAND test_m5_laminate teeth)
add_test(NAME m5.antiplane_reduction COMMAND test_m5_laminate antiplane)
add_test(NAME m5.monitor_equilibrium COMMAND test_m5_laminate monitor)
set_tests_properties(m5.laminate_exact m5.laminate_teeth
  m5.antiplane_reduction m5.monitor_equilibrium
  PROPERTIES TIMEOUT 300)

# A01/A02 (the 2026-11-09 audit): the two mechanics-driver guards, checked
# against the two-layer `lambda/mu in {1,4}` laminate (exact C*_xxxx = 24/5
# under the unit xx load; the derivation is in the test headers).
#   * m5.iterate_mean_guard: a divergence-free seed with the WRONG mean
#     (strain == 0) used to satisfy eta == 0 at it = 0; both solve() and
#     solve_newton() must project before declaring convergence.
#   * m5.mean_stress_consistent: on the budget-exhausted return (and with
#     max_iter == 0) the reported mean stress must equal the volume average
#     of C(x):strain() from the RETURNED strain, to 1e-14.
add_executable(test_m5_iterate_guards test_m5_iterate_guards.cxx)
target_link_libraries(test_m5_iterate_guards PRIVATE alouette_core)
add_dependencies(test_m5_iterate_guards alouette_core)
target_include_directories(test_m5_iterate_guards PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME m5.iterate_mean_guard COMMAND test_m5_iterate_guards)
set_tests_properties(m5.iterate_mean_guard PROPERTIES TIMEOUT 300)

add_executable(test_m5_mean_stress_consistent
  test_m5_mean_stress_consistent.cxx)
target_link_libraries(test_m5_mean_stress_consistent PRIVATE alouette_core)
add_dependencies(test_m5_mean_stress_consistent alouette_core)
target_include_directories(test_m5_mean_stress_consistent PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME m5.mean_stress_consistent COMMAND test_m5_mean_stress_consistent)
set_tests_properties(m5.mean_stress_consistent PROPERTIES TIMEOUT 300)

# The M5 rank invariance (the m4.rank_invariance pattern): the PLAIN scheme
# at a FIXED iteration count is bit-identical across np -- the k = 0-owner
# and global-offset discipline (v3: the tensor path has no halos, so this is
# the decomposition edge case the three_d gate also exercises). np=1 writes
# the anchor into the working directory; np=2/4 compare against it
# (RUN_SERIAL + LABELS mpi: concurrent mpirun launches exhaust OpenMPI's
# slots, the two-phase default's contract).
add_executable(test_m5_rank test_m5_rank.cxx)
target_link_libraries(test_m5_rank PRIVATE alouette_core)
add_dependencies(test_m5_rank alouette_core)
target_include_directories(test_m5_rank PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME m5.rank_invariance_1
  COMMAND test_m5_rank ${CMAKE_CURRENT_BINARY_DIR}/m5_rank_anchor)
set_tests_properties(m5.rank_invariance_1 PROPERTIES
  FIXTURES_SETUP m5_rank_anchor TIMEOUT 300 LABELS mpi)
if(ALOUETTE_MPIRUN)
  add_test(NAME m5.rank_invariance_2
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_m5_rank>
            ${CMAKE_CURRENT_BINARY_DIR}/m5_rank_anchor)
  set_tests_properties(m5.rank_invariance_2 PROPERTIES
    FIXTURES_REQUIRED m5_rank_anchor RUN_SERIAL TRUE TIMEOUT 300 LABELS mpi)
  add_test(NAME m5.rank_invariance_4
    COMMAND ${ALOUETTE_MPIRUN} -np 4 $<TARGET_FILE:test_m5_rank>
            ${CMAKE_CURRENT_BINARY_DIR}/m5_rank_anchor)
  set_tests_properties(m5.rank_invariance_4 PROPERTIES
    FIXTURES_REQUIRED m5_rank_anchor RUN_SERIAL TRUE TIMEOUT 300 LABELS mpi)
endif()

# The M5 Eshelby + checkerboard gates: the dilute-inclusion reference (the
# oracle-pinned closed forms, dimension-dispatched, the builder's own mutual
# assembly-vs-closed-form assert as the transcription proof) and the
# local-field oscillation index (the interface band, the 2h neighbour mean,
# the RATIO criterion -- the laminate PROVABLY cannot referee the operator's
# transposition class; the monitor and the local-field index can).
add_executable(test_m5_eshelby test_m5_eshelby.cxx)
target_link_libraries(test_m5_eshelby PRIVATE alouette_core)
add_dependencies(test_m5_eshelby alouette_core)
target_include_directories(test_m5_eshelby PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME m5.eshelby COMMAND test_m5_eshelby dilute)
add_test(NAME m5.checkerboard COMMAND test_m5_eshelby checkerboard)
set_tests_properties(m5.eshelby m5.checkerboard PROPERTIES TIMEOUT 600)

# The M5 bounds family: the Hashin-Shtrikman bounds (with the opposite-sign
# contrast pair -- the case the scalar stability heuristic cannot speak to),
# the contrast-1e4 iteration statistic, the Continuum negative control (its
# Nyquist convention declared in the operator), the C* symmetries (major and
# minor), and the k = 0 bookkeeping.
add_executable(test_m5_bounds test_m5_bounds.cxx)
target_link_libraries(test_m5_bounds PRIVATE alouette_core)
add_dependencies(test_m5_bounds alouette_core)
target_include_directories(test_m5_bounds PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME m5.hs_bounds COMMAND test_m5_bounds hs)
add_test(NAME m5.contrast_1e4 COMMAND test_m5_bounds contrast)
add_test(NAME m5.classical_negative_control COMMAND test_m5_bounds classical)
add_test(NAME m5.symmetry COMMAND test_m5_bounds symmetry)
add_test(NAME m5.mean_strain COMMAND test_m5_bounds mean_strain)
set_tests_properties(m5.hs_bounds m5.contrast_1e4
  m5.classical_negative_control m5.symmetry m5.mean_strain
  PROPERTIES TIMEOUT 900)

# The M5 3D gates: the 3D laminate (the closed form is dimension-agnostic)
# and the 3D sphere (the 3D dilute and HS references), with the np = 2 entry
# putting the interface ON the slab boundary -- the decomposition edge case
# (v3: the tensor path has no halos, so the teeth are the k = 0-owner and
# the global-offset discipline). 64^3 x six components x six loads is the
# sizing; the long timeout is measured, not guessed.
add_executable(test_m5_three_d test_m5_three_d.cxx)
target_link_libraries(test_m5_three_d PRIVATE alouette_core)
add_dependencies(test_m5_three_d alouette_core)
target_include_directories(test_m5_three_d PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME m5.three_d COMMAND test_m5_three_d)
set_tests_properties(m5.three_d PROPERTIES TIMEOUT 1800)
if(ALOUETTE_MPIRUN)
  add_test(NAME m5.three_d_2
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_m5_three_d>
            ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(m5.three_d_2 PROPERTIES RUN_SERIAL TRUE TIMEOUT 1800
    LABELS mpi)
endif()

# --- the MFront/MGIS gates (M5 D10; only under ALOUETTE_WITH_MGIS=ON) -------
# Each test receives the BUILT behaviour-library paths as absolute argv
# (D11's runtime-discovery pin -- no rpath guessing, no CWD reliance), in a
# fixed order: <mode> <Elasticity> <Norton> <J2> <ThermalConductivity>;
# each mode consumes what it needs. The tests set their WORKING_DIRECTORY
# explicitly and depend on the behaviours target so the .so files exist
# before the run. The entries record themselves as "not configured" in the
# results JSON when the option is OFF (report_m5.sh).
if(ALOUETTE_WITH_MGIS)
  set(ALOUETTE_MGIS_TEST_ARGS
      ${ALOUETTE_BH_ELASTICITY_LIB}
      ${ALOUETTE_BH_NORTON_LIB}
      ${ALOUETTE_BH_J2_LIB}
      ${ALOUETTE_BH_THERMALCONDUCTIVITY_LIB})

  add_executable(test_mgis_adapter test_mgis_adapter.cxx)
  target_link_libraries(test_mgis_adapter PRIVATE alouette_core)
  add_dependencies(test_mgis_adapter alouette_core alouette_behaviours)
  target_include_directories(test_mgis_adapter PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/reference)
  add_test(NAME mgis.adapter_contract
    COMMAND test_mgis_adapter ${ALOUETTE_MGIS_TEST_ARGS}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(mgis.adapter_contract PROPERTIES TIMEOUT 300)

  add_executable(test_m5_mgis test_m5_mgis.cxx)
  target_link_libraries(test_m5_mgis PRIVATE alouette_core)
  add_dependencies(test_m5_mgis alouette_core alouette_behaviours)
  target_include_directories(test_m5_mgis PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/reference)
  add_test(NAME m5.mgis_elastic
    COMMAND test_m5_mgis elastic ${ALOUETTE_MGIS_TEST_ARGS}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  add_test(NAME m5.mgis_conductivity
    COMMAND test_m5_mgis conductivity ${ALOUETTE_MGIS_TEST_ARGS}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(m5.mgis_elastic m5.mgis_conductivity
    PROPERTIES TIMEOUT 600)

  add_executable(test_m5_nonlinear test_m5_nonlinear.cxx)
  target_link_libraries(test_m5_nonlinear PRIVATE alouette_core)
  add_dependencies(test_m5_nonlinear alouette_core alouette_behaviours)
  target_include_directories(test_m5_nonlinear PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/reference)
  add_test(NAME m5.nonlinear_laminate
    COMMAND test_m5_nonlinear laminate ${ALOUETTE_MGIS_TEST_ARGS}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  add_test(NAME m5.newton_quadratic
    COMMAND test_m5_nonlinear newton ${ALOUETTE_MGIS_TEST_ARGS}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  add_test(NAME m5.j2_uniaxial
    COMMAND test_m5_nonlinear j2 ${ALOUETTE_MGIS_TEST_ARGS}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(m5.nonlinear_laminate m5.newton_quadratic
    m5.j2_uniaxial PROPERTIES TIMEOUT 900)

  # --- the P1 distributed-failure gate (the 2026-11-09 audit, A03) ----------
  # The same real MgisLaw + MechanicsCell fixture in six modes: a valid
  # direct solve and a valid homogeneous-tangent Newton solve at np=1, the
  # rank-1-only non-finite strain at np=2 on each driver, and the same refusal
  # on a small 3D cell. The np=2 entries are `LABELS mpi` (the label contract
  # at the top of this file) and all six are bounded at 60 s: a hang is the
  # regression the coordination prevents, so a timeout is a failed test, never
  # success.
  add_executable(test_mgis_collective_failures
    test_mgis_collective_failures.cxx)
  target_link_libraries(test_mgis_collective_failures PRIVATE alouette_core)
  add_dependencies(test_mgis_collective_failures
    alouette_core alouette_behaviours)
  target_include_directories(test_mgis_collective_failures PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/reference)
  add_test(NAME mgis.collective_failure_direct
    COMMAND test_mgis_collective_failures direct
            ${ALOUETTE_BH_ELASTICITY_LIB}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  add_test(NAME mgis.collective_failure_newton
    COMMAND test_mgis_collective_failures newton
            ${ALOUETTE_BH_ELASTICITY_LIB}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(mgis.collective_failure_direct
    mgis.collective_failure_newton PROPERTIES TIMEOUT 60)
  if(ALOUETTE_MPIRUN)
    add_test(NAME mgis.collective_failure_direct_np2
      COMMAND ${ALOUETTE_MPIRUN} -np 2
              $<TARGET_FILE:test_mgis_collective_failures> direct_np2
              ${ALOUETTE_BH_ELASTICITY_LIB}
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    add_test(NAME mgis.collective_failure_newton_np2
      COMMAND ${ALOUETTE_MPIRUN} -np 2
              $<TARGET_FILE:test_mgis_collective_failures> newton_np2
              ${ALOUETTE_BH_ELASTICITY_LIB}
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    # The same refusal on a small 3D cell (8x8x4, the backend's z-split at
    # np=2): the local-slab indexing of the failure path in three dimensions.
    add_test(NAME mgis.collective_failure_direct_3d_np2
      COMMAND ${ALOUETTE_MPIRUN} -np 2
              $<TARGET_FILE:test_mgis_collective_failures> direct_3d_np2
              ${ALOUETTE_BH_ELASTICITY_LIB}
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    add_test(NAME mgis.collective_failure_newton_3d_np2
      COMMAND ${ALOUETTE_MPIRUN} -np 2
              $<TARGET_FILE:test_mgis_collective_failures> newton_3d_np2
              ${ALOUETTE_BH_ELASTICITY_LIB}
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    set_tests_properties(mgis.collective_failure_direct_np2
      mgis.collective_failure_newton_np2 mgis.collective_failure_direct_3d_np2
      mgis.collective_failure_newton_3d_np2 PROPERTIES TIMEOUT 60 LABELS mpi)
  endif()

  add_executable(test_phase3_mgis test_phase3_mgis.cxx)
  target_link_libraries(test_phase3_mgis PRIVATE alouette_core)
  add_dependencies(test_phase3_mgis alouette_core alouette_behaviours)
  target_include_directories(test_phase3_mgis PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/reference)
  set(ALOUETTE_PHASE3_MGIS_LIBS
      ${ALOUETTE_BH_ELASTICITY_LIB}
      ${ALOUETTE_BH_J2_LIB}
      ${ALOUETTE_BH_ORTHOTROPICELASTICITY_LIB}
      ${ALOUETTE_BH_THERMALELASTICITY_LIB}
      ${ALOUETTE_BH_NEOHOOKEAN_LIB})
  add_test(NAME mgis.phase3_serial
    COMMAND test_phase3_mgis serial ${ALOUETTE_PHASE3_MGIS_LIBS}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(mgis.phase3_serial PROPERTIES TIMEOUT 300)
  if(MPIEXEC_EXECUTABLE)
    add_test(NAME mgis.phase3_mpi_np2
      COMMAND ${ALOUETTE_MPIRUN} -np 2
              $<TARGET_FILE:test_phase3_mgis> mpi ${ALOUETTE_PHASE3_MGIS_LIBS}
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    set_tests_properties(mgis.phase3_mpi_np2 PROPERTIES TIMEOUT 300 LABELS mpi)
  endif()
endif()

# --- the M6 gates (docs/DESIGN_M6_PIPELINE.md sec 6) ------------------------
# The composite-voxel + pipeline family. All serial for v1 (the 2D-first
# discipline; the multi-rank mirrors follow once the 2D family is green, the
# note sec 9). The argv modes follow the house pattern.
add_executable(test_m6_rule test_m6_rule.cxx)
target_link_libraries(test_m6_rule PRIVATE alouette_core)
add_dependencies(test_m6_rule alouette_core)
target_include_directories(test_m6_rule PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME m6.laminate_rule COMMAND test_m6_rule laminate)
add_test(NAME m6.normal_spectral COMMAND test_m6_rule normal)
set_tests_properties(m6.laminate_rule m6.normal_spectral PROPERTIES TIMEOUT 300)

add_executable(test_m6_maps test_m6_maps.cxx)
target_link_libraries(test_m6_maps PRIVATE alouette_core)
add_dependencies(test_m6_maps alouette_core)
target_include_directories(test_m6_maps PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME m6.scalar_maps COMMAND test_m6_maps)
set_tests_properties(m6.scalar_maps PROPERTIES TIMEOUT 600)

add_executable(test_m6_pipeline test_m6_pipeline.cxx)
target_link_libraries(test_m6_pipeline PRIVATE alouette_core)
add_dependencies(test_m6_pipeline alouette_core)
target_include_directories(test_m6_pipeline PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME m6.pipeline_endtoend COMMAND test_m6_pipeline)
set_tests_properties(m6.pipeline_endtoend PROPERTIES TIMEOUT 1800)

add_executable(test_m6_composite test_m6_composite.cxx)
target_link_libraries(test_m6_composite PRIVATE alouette_core)
add_dependencies(test_m6_composite alouette_core)
target_include_directories(test_m6_composite PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME m6.composite_vs_threshold COMMAND test_m6_composite vs_threshold)
add_test(NAME m6.elastic_composite COMMAND test_m6_composite elastic)
if(ALOUETTE_WITH_GPU)
  add_test(NAME gpu.homogenization_composite_anchor COMMAND test_m6_composite elastic_cuda)
  set_tests_properties(gpu.homogenization_composite_anchor PROPERTIES
    TIMEOUT 180 LABELS gpu RESOURCE_LOCK alouette_gpu
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()
set_tests_properties(m6.composite_vs_threshold m6.elastic_composite
  PROPERTIES TIMEOUT 1800)

# --- the voxel-input gates (docs/DESIGN_VOXEL_INPUT.md sec 5) ---------------
# One binary per gate file, argv-selected modes (the house pattern). The
# serial reader is MPI-free (D1), so only the mpirun entries carry
# LABELS mpi; the phase-2 sequencing of the two-phase default suite run
# keeps concurrent mpirun launches from exhausting OpenMPI's slots.
add_executable(test_voxel_read test_voxel_read.cxx)
target_link_libraries(test_voxel_read PRIVATE alouette_core)
add_dependencies(test_voxel_read alouette_core)
target_include_directories(test_voxel_read PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME voxel.read_binary COMMAND test_voxel_read read_binary)
add_test(NAME voxel.read_ascii COMMAND test_voxel_read read_ascii)
add_test(NAME voxel.merope_semantics COMMAND test_voxel_read merope_semantics)
set_tests_properties(voxel.read_binary voxel.read_ascii voxel.merope_semantics
  PROPERTIES TIMEOUT 60)

add_executable(test_voxel_fill test_voxel_fill.cxx)
target_link_libraries(test_voxel_fill PRIVATE alouette_core)
add_dependencies(test_voxel_fill alouette_core)
target_include_directories(test_voxel_fill PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME voxel.phase_map COMMAND test_voxel_fill phase_map)
add_test(NAME voxel.fill_local COMMAND test_voxel_fill fill_local)
set_tests_properties(voxel.phase_map voxel.fill_local PROPERTIES TIMEOUT 60)
if(ALOUETTE_MPIRUN)
  add_test(NAME voxel.fill_local_mpi_2
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_voxel_fill>
            fill_local_mpi)
  add_test(NAME voxel.fill_local_mpi_4
    COMMAND ${ALOUETTE_MPIRUN} -np 4 $<TARGET_FILE:test_voxel_fill>
            fill_local_mpi)
  set_tests_properties(voxel.fill_local_mpi_2 voxel.fill_local_mpi_4
    PROPERTIES TIMEOUT 120 LABELS mpi)
endif()

add_executable(test_voxel_thermal_cell test_voxel_thermal_cell.cxx)
target_link_libraries(test_voxel_thermal_cell PRIVATE alouette_core)
add_dependencies(test_voxel_thermal_cell alouette_core)
target_include_directories(test_voxel_thermal_cell PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME voxel.thermal_cell COMMAND test_voxel_thermal_cell
  ${CMAKE_CURRENT_BINARY_DIR}/voxel_thermal_cell)
set_tests_properties(voxel.thermal_cell PROPERTIES TIMEOUT 900)

add_executable(test_voxel_cross_read test_voxel_cross_read.cxx)
target_link_libraries(test_voxel_cross_read PRIVATE alouette_core)
add_dependencies(test_voxel_cross_read alouette_core)
target_include_directories(test_voxel_cross_read PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
# Both paths explicit: argv[1] is the script, argv[2] is the checked-in
# REAL-Merope fixture (tests/reference/merope_zone64/). The gate compares
# the hand-authored fixture AND the real file against the real VTK reader.
add_test(NAME voxel.vtk_cross_read COMMAND test_voxel_cross_read
  ${PROJECT_SOURCE_DIR}/scripts/verify_voxel_vtk.sh
  ${CMAKE_CURRENT_SOURCE_DIR}/reference/merope_zone64/Zone.vtk)
set_tests_properties(voxel.vtk_cross_read PROPERTIES TIMEOUT 120)

# The grayscale-PNG gates (docs/DESIGN_VOXEL_INPUT.md section 12): the
# hand-written decoder against the checked-in fixtures (full arrays vs the
# generator's formulas), the PIL cross-read through scripts/verify_png_gray.py
# (which the gate self-tests: it MUST reject corrupt_crc.png), and the m4
# laminate anchors through the PNG pipeline. Serial: the reader is MPI-free
# and fill_local's offset teeth live in the VTK fixtures.
add_executable(test_voxel_png test_voxel_png.cxx)
target_link_libraries(test_voxel_png PRIVATE alouette_core)
add_dependencies(test_voxel_png alouette_core)
target_include_directories(test_voxel_png PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME voxel.png_read COMMAND test_voxel_png png_read
  ${PROJECT_SOURCE_DIR}/scripts/verify_png_gray.py
  ${CMAKE_CURRENT_SOURCE_DIR}/reference/png)
add_test(NAME voxel.png_thermal_cell COMMAND test_voxel_png png_thermal_cell
  ${PROJECT_SOURCE_DIR}/scripts/verify_png_gray.py
  ${CMAKE_CURRENT_SOURCE_DIR}/reference/png)
set_tests_properties(voxel.png_read voxel.png_thermal_cell
  PROPERTIES TIMEOUT 300)

# --- the S0 communicator-plumb gates (docs/DESIGN_SLOTH_COUPLING.md) -------
# Both entries run at np = 2 because the ASYMMETRY is the tooth: one rank's
# SELF-communicator work must not reach the other rank's collectives.
add_executable(test_communicator_isolation test_communicator_isolation.cxx)
target_link_libraries(test_communicator_isolation PRIVATE alouette_core)
add_dependencies(test_communicator_isolation alouette_core)
target_include_directories(test_communicator_isolation PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
if(ALOUETTE_MPIRUN)
  add_test(NAME t.communicator_isolation
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_communicator_isolation>)
  set_tests_properties(t.communicator_isolation
    PROPERTIES TIMEOUT 120 LABELS mpi)
endif()

add_executable(test_coordinated_refusal test_coordinated_refusal.cxx)
target_link_libraries(test_coordinated_refusal PRIVATE alouette_core)
add_dependencies(test_coordinated_refusal alouette_core)
target_include_directories(test_coordinated_refusal PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
if(ALOUETTE_MPIRUN)
  add_test(NAME t.coordinated_refusal
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_coordinated_refusal>)
  set_tests_properties(t.coordinated_refusal
    PROPERTIES TIMEOUT 120 LABELS mpi)
endif()

# --- the S0 C ABI gates (include/alouette/coupling/alouette_micro.h) ------
# The serial contract gate drives the whole surface in the host lifecycle
# (MPI_Init first, then alouette_micro_init). The pairing gate is the np = 2
# asymmetry: a SELF-communicator handle on world rank 1 must refuse through the
# MODEL's SELF communicator while world rank 0's healthy run completes.
add_executable(test_coupling_abi test_coupling_abi.cxx)
target_link_libraries(test_coupling_abi PRIVATE alouette_core)
add_dependencies(test_coupling_abi alouette_core)
target_include_directories(test_coupling_abi PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME t.abi COMMAND test_coupling_abi
  ${CMAKE_CURRENT_BINARY_DIR}/coupling_abi_roundtrip.h5)
set_tests_properties(t.abi PROPERTIES TIMEOUT 120)

# The ABI v2 gate: the case matrix and its create-time refusals, the
# transactional set_macro_state contract, the micro-clock readback and the M6
# property query (the anti-mirror memcmp pin). Serial: the handles are one rank
# per process, and the test links alouette_core so it can call M6 directly.
add_executable(test_coupling_abi_v2 test_coupling_abi_v2.cxx)
target_link_libraries(test_coupling_abi_v2 PRIVATE alouette_core)
add_dependencies(test_coupling_abi_v2 alouette_core)
target_include_directories(test_coupling_abi_v2 PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME t.abi_v2 COMMAND test_coupling_abi_v2)
set_tests_properties(t.abi_v2 PROPERTIES TIMEOUT 120)

add_executable(test_coupling_abi_guard_pairing test_coupling_abi_guard_pairing.cxx)
target_link_libraries(test_coupling_abi_guard_pairing PRIVATE alouette_core)
add_dependencies(test_coupling_abi_guard_pairing alouette_core)
target_include_directories(test_coupling_abi_guard_pairing PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
if(ALOUETTE_MPIRUN)
  add_test(NAME t.abi_guard_pairing
    COMMAND ${ALOUETTE_MPIRUN} -np 2
            $<TARGET_FILE:test_coupling_abi_guard_pairing>)
  set_tests_properties(t.abi_guard_pairing
    PROPERTIES TIMEOUT 120 LABELS mpi)
endif()

# --- the S3/T0 monotone-schedule archive (docs/DESIGN_SLOTH_COUPLING.md) ----
# The coupled schedule's micro-energy monotonicity, measured on a DIRECT solver:
# the spectral Lyapunov functional exists only on this side (the frozen C ABI
# exposes fields, the clock and the checkpoint, not the energy), so the stage's
# "micro energy monotone" claim is carried to the macro manager by an ARCHIVED
# trajectory: this test writes it and proves it reproducible, and the SLOTH-side
# `t.monotone_micro` memcmps the manager's per-step fields against it.
#
# It runs at np = 1 (the T0 scope) and writes its archive into the build tree;
# the committed copy is the SLOTH-side fixture
# tests/Alouette/2D/test4/fixtures/monotone_trajectory.bin.
add_executable(test_monotone_schedule test_monotone_schedule.cxx)
target_link_libraries(test_monotone_schedule PRIVATE alouette_core)
add_dependencies(test_monotone_schedule alouette_core)
target_include_directories(test_monotone_schedule PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME t.monotone_schedule COMMAND test_monotone_schedule
  ${CMAKE_CURRENT_BINARY_DIR}/monotone_trajectory.bin)
set_tests_properties(t.monotone_schedule PROPERTIES TIMEOUT 300)

# --- the S1 offline batch (docs/DESIGN_SLOTH_COUPLING.md 3.10 and 6) ------
# The gate drives the batch as a SEPARATE PROCESS, exactly as S1 runs it: the
# exchange format is the interface, so the round trip and every refusal are
# what it pins. It never calls the C ABI itself (t.abi owns that), which is why
# it is a plain serial entry.
add_executable(test_offline_batch test_offline_batch.cxx)
target_include_directories(test_offline_batch PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_dependencies(test_offline_batch alouette_offline_batch)
add_test(NAME t.offline_batch
  COMMAND test_offline_batch $<TARGET_FILE:alouette_offline_batch>)
set_tests_properties(t.offline_batch PROPERTIES TIMEOUT 300)

# --- r2c gates (docs/DESIGN_R2C.md): each implementation lane drops its own
# file in tests/r2c_gates/ and this glob picks it up, so parallel lanes never
# edit this file. Re-run the configure step after adding a file. -------------
file(GLOB ALOUETTE_R2C_GATES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/r2c_gates/*.cmake)
foreach(r2c_gate ${ALOUETTE_R2C_GATES})
  include(${r2c_gate})
endforeach()
if(TARGET test_r2c_solver)
  target_link_libraries(test_r2c_solver PRIVATE alouette_test_free_energies)
endif()

# --- mixed-boundary gates (docs/HANDOFF_NONPERIODIC_BC.md) ------------------
# The non-periodic path's own family. `bc.transform_eigenpairs` is the gate that
# makes the transform trustworthy: the DCT-II/DST-II basis, its eigenvalues and
# its normalization are compared against an INDEPENDENTLY transcribed
# cell-centred finite-volume matrix assembled inside the test, on n = 1 and on
# odd/even, rectangular and anisotropic grids. A round-trip-only test cannot
# distinguish a wrong basis from a right one (a forward/inverse pair round-trips
# for either), which is why the eigenvector comparison is not optional here.
add_executable(test_boundary_transform test_boundary_transform.cxx)
target_link_libraries(test_boundary_transform PRIVATE alouette_core)
add_dependencies(test_boundary_transform alouette_core)
target_include_directories(test_boundary_transform PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME bc.transform_eigenpairs COMMAND test_boundary_transform)
set_tests_properties(bc.transform_eigenpairs PROPERTIES TIMEOUT 300)

# The operator and solve gates. `tests/bc_dense_oracle.h` is an independently
# transcribed dense assembly (O(n^3), tiny grids only) so that the boundary rows,
# the lift, and the boundary right-hand side are checked against something that
# shares no code with them. The refinement leg MEASURES and prints its order; the
# pre-registered assertion is only the 1.5x-per-halving floor, because the
# cell-centred half-cell closure is exact for a linear field and the curved case
# is what is being asked, not what is being assumed.
add_executable(test_boundary_conduction test_boundary_conduction.cxx)
target_link_libraries(test_boundary_conduction PRIVATE alouette_core)
add_dependencies(test_boundary_conduction alouette_core)
target_include_directories(test_boundary_conduction PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME bc.conduction_operator COMMAND test_boundary_conduction)
set_tests_properties(bc.conduction_operator PROPERTIES TIMEOUT 600)

if(ALOUETTE_WITH_GPU)
  add_executable(test_cuda_boundary_stencil test_cuda_boundary_stencil.cxx)
  target_link_libraries(test_cuda_boundary_stencil PRIVATE alouette_core)
  add_test(NAME gpu.bc_stencil_1 COMMAND test_cuda_boundary_stencil)
  add_test(NAME gpu.bc_real_transform_1 COMMAND test_cuda_boundary_stencil transform)
  add_test(NAME gpu.bc_fgmres_1 COMMAND test_cuda_boundary_stencil fgmres)
  set_tests_properties(gpu.bc_stencil_1 gpu.bc_real_transform_1 gpu.bc_fgmres_1 PROPERTIES
    TIMEOUT 120 LABELS gpu RESOURCE_LOCK alouette_gpu
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  if(MPIEXEC_EXECUTABLE)
    foreach(np 2 4)
      add_test(NAME gpu.bc_stencil_${np}
        COMMAND ${ALOUETTE_MPIRUN} -np ${np} $<TARGET_FILE:test_cuda_boundary_stencil>)
      add_test(NAME gpu.bc_real_transform_${np}
        COMMAND ${ALOUETTE_MPIRUN} -np ${np} $<TARGET_FILE:test_cuda_boundary_stencil> transform)
      add_test(NAME gpu.bc_fgmres_${np}
        COMMAND ${ALOUETTE_MPIRUN} -np ${np} $<TARGET_FILE:test_cuda_boundary_stencil> fgmres)
      set_tests_properties(gpu.bc_stencil_${np} gpu.bc_real_transform_${np} gpu.bc_fgmres_${np}
        PROPERTIES TIMEOUT 120 LABELS "gpu;mpi" RESOURCE_LOCK alouette_gpu
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
    endforeach()
  endif()
endif()

add_executable(test_boundary_distributed test_boundary_distributed.cxx)
target_link_libraries(test_boundary_distributed PRIVATE alouette_core)
if(ALOUETTE_MPIRUN)
  foreach(np 1 2 3 4)
    foreach(mode transform conduction)
      add_test(NAME bc.distributed_${mode}_${np}
        COMMAND ${ALOUETTE_MPIRUN} -np ${np}
          $<TARGET_FILE:test_boundary_distributed> ${mode} ${np})
      set_tests_properties(bc.distributed_${mode}_${np}
        PROPERTIES TIMEOUT 120 LABELS mpi)
    endforeach()
  endforeach()
endif()

# Coupled mixed-boundary pore driver (docs/DESIGN_BC_PORE_SCHEDULE_2026-11-16.md):
# equilibrium, latent bookkeeping and subsolve-residual gates.
add_executable(test_boundary_pore test_boundary_pore.cxx)
target_link_libraries(test_boundary_pore PRIVATE alouette_core)
add_test(NAME bc.pore_driver COMMAND test_boundary_pore)
set_tests_properties(bc.pore_driver PROPERTIES TIMEOUT 300)

# W05 remainder (roadmap W05): the potential subsolve's evaluation states,
# Jacobian, dense reference and history controls, each as its own gate.
add_executable(test_boundary_pore_potential test_boundary_pore_potential.cxx)
target_link_libraries(test_boundary_pore_potential PRIVATE alouette_core)
foreach(case states jacobian dense history)
  add_test(NAME bc.potential_${case} COMMAND test_boundary_pore_potential ${case})
  set_tests_properties(bc.potential_${case} PROPERTIES TIMEOUT 120
    ENVIRONMENT "OMP_NUM_THREADS=1")
endforeach()
if(ALOUETTE_MPIRUN)
  add_test(NAME bc.potential_states_mpi
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_boundary_pore_potential> states)
  set_tests_properties(bc.potential_states_mpi PROPERTIES TIMEOUT 120 LABELS mpi)
  add_test(NAME bc.pore_driver_mpi
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_boundary_pore>)
  set_tests_properties(bc.pore_driver_mpi PROPERTIES TIMEOUT 300 LABELS mpi)

  # Step-6 rank/restart gates: each launch embeds an np=1 reference on a
  # rank-zero-only communicator and restarts it onto the np>1 slabs.
  foreach(np 2 3 4)
    add_test(NAME bc.pore_rank_invariance_${np}
      COMMAND ${ALOUETTE_MPIRUN} -np ${np} $<TARGET_FILE:test_boundary_pore> rank ${np})
    set_tests_properties(bc.pore_rank_invariance_${np}
      PROPERTIES TIMEOUT 300 LABELS mpi)
  endforeach()
endif()

# Step-7 first slice: cell-centred VTI/PVTI frames through OutputSeries and the
# distinct mixed-BC checkpoint identity, verified by the real VTK reader.
add_test(NAME bc.pore_io
  COMMAND test_boundary_pore io bc_pore_io_serial
          ${PROJECT_SOURCE_DIR}/scripts/verify_vti.sh)
set_tests_properties(bc.pore_io PROPERTIES TIMEOUT 300)
if(ALOUETTE_MPIRUN)
  add_test(NAME bc.pore_io_mpi
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_boundary_pore> io
            bc_pore_io_mpi ${PROJECT_SOURCE_DIR}/scripts/verify_vti.sh)
  set_tests_properties(bc.pore_io_mpi PROPERTIES TIMEOUT 300 LABELS mpi)
endif()

# Step-8 first slice: the new path's own CLI command. The run writes frames and
# a checkpoint; the verify entry checks the frames with the real VTK reader and
# the restart entry continues from the checkpoint (fixture-ordered).
add_test(NAME bc.pore_cli
  COMMAND $<TARGET_FILE:alouette> boundary_pore_run --nx 12 --ny 16
          --lx 2e-5 --ly 4e-5 --radius 1e-5 --steps 2 --dt 1e-10
          --snapshot-every 1 --out bc_pore_cli_out
          --checkpoint bc_pore_cli_out/ckpt.h5)
set_tests_properties(bc.pore_cli PROPERTIES TIMEOUT 300
  FIXTURES_SETUP bc_pore_cli_out)
add_test(NAME bc.pore_cli_verify
  COMMAND ${PROJECT_SOURCE_DIR}/scripts/verify_vti.sh bc_pore_cli_out)
set_tests_properties(bc.pore_cli_verify PROPERTIES TIMEOUT 120
  SKIP_RETURN_CODE 77 FIXTURES_REQUIRED bc_pore_cli_out)
add_test(NAME bc.pore_cli_restart
  COMMAND $<TARGET_FILE:alouette> boundary_pore_run --nx 12 --ny 16
          --lx 2e-5 --ly 4e-5 --radius 1e-5 --steps 1 --dt 1e-10
          --snapshot-every 1 --out bc_pore_cli_restart_out
          --restart bc_pore_cli_out/ckpt.h5)
set_tests_properties(bc.pore_cli_restart PROPERTIES TIMEOUT 300
  FIXTURES_REQUIRED bc_pore_cli_out)
if(ALOUETTE_MPIRUN)
  add_test(NAME bc.pore_cli_mpi
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:alouette> boundary_pore_run
            --nx 12 --ny 16 --lx 2e-5 --ly 4e-5 --radius 1e-5 --steps 2
            --dt 1e-10 --snapshot-every 1 --out bc_pore_cli_mpi_out)
  set_tests_properties(bc.pore_cli_mpi PROPERTIES TIMEOUT 300 LABELS mpi
    FIXTURES_SETUP bc_pore_cli_mpi_out)
  add_test(NAME bc.pore_cli_mpi_verify
    COMMAND ${PROJECT_SOURCE_DIR}/scripts/verify_vti.sh bc_pore_cli_mpi_out)
  set_tests_properties(bc.pore_cli_mpi_verify PROPERTIES TIMEOUT 120 LABELS mpi
    SKIP_RETURN_CODE 77 FIXTURES_REQUIRED bc_pore_cli_mpi_out)
endif()

if(ALOUETTE_HAS_PYTHON AND MPIEXEC_EXECUTABLE)
  if(ALOUETTE_WITH_GPU)
    add_test(NAME gpu.bc_example18
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/python/boundary_pore_cuda.py ${MPIEXEC_EXECUTABLE})
    set_tests_properties(gpu.bc_example18 PROPERTIES TIMEOUT 180 LABELS "gpu;mpi"
      RESOURCE_LOCK alouette_gpu SKIP_RETURN_CODE 77
      ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false;PYTHONPATH=${PROJECT_BINARY_DIR}/python")
  endif()
  add_test(NAME bc.pore_contour_metrics
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/python/pore_contour_metrics.py)
  set_tests_properties(bc.pore_contour_metrics PROPERTIES SKIP_RETURN_CODE 77)
  add_test(NAME bc.initialization_local
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/boundary_pore_initialization.py
            $<TARGET_FILE:alouette>)
  set_tests_properties(bc.initialization_local PROPERTIES TIMEOUT 120
    SKIP_RETURN_CODE 77 ENVIRONMENT "OMP_NUM_THREADS=1")
  add_test(NAME bc.pore_cli_diagnostics
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/boundary_pore_cli.py
            $<TARGET_FILE:alouette> ${MPIEXEC_EXECUTABLE})
  set_tests_properties(bc.pore_cli_diagnostics PROPERTIES TIMEOUT 150 LABELS mpi
    SKIP_RETURN_CODE 77 ENVIRONMENT "OMP_NUM_THREADS=1")

  foreach(np 1 2 3 4)
    add_test(NAME bc.pore_python_${np}
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/python/boundary_pore.py
              --cli $<TARGET_FILE:alouette> --mpirun ${MPIEXEC_EXECUTABLE} --np ${np})
    set_tests_properties(bc.pore_python_${np} PROPERTIES TIMEOUT 300
      LABELS mpi SKIP_RETURN_CODE 77
      ENVIRONMENT "OMP_NUM_THREADS=1;PYTHONPATH=${PROJECT_BINARY_DIR}/python")
  endforeach()
endif()

# --- Phase 3 C++ gates -------------------------------------------------------
add_executable(test_phase3_io test_phase3_io.cxx)
target_link_libraries(test_phase3_io PRIVATE alouette_core)
add_test(NAME phase3.io_serial COMMAND test_phase3_io)
set_tests_properties(phase3.io_serial PROPERTIES
  TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
if(ALOUETTE_MPIRUN)
  add_test(NAME phase3.io_mpi
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_phase3_io>)
  set_tests_properties(phase3.io_mpi PROPERTIES
    TIMEOUT 120 LABELS mpi
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()

add_executable(test_phase3_abm_checkpoint test_phase3_abm_checkpoint.cxx)
target_link_libraries(test_phase3_abm_checkpoint PRIVATE alouette_core)
add_test(NAME phase3.abm_checkpoint_serial COMMAND test_phase3_abm_checkpoint)
set_tests_properties(phase3.abm_checkpoint_serial PROPERTIES
  TIMEOUT 180 ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
if(ALOUETTE_HAVE_GPU)
  set_tests_properties(phase3.abm_checkpoint_serial PROPERTIES
    LABELS gpu RESOURCE_LOCK alouette_gpu)
endif()
if(ALOUETTE_MPIRUN)
  add_test(NAME phase3.abm_checkpoint_mpi
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_phase3_abm_checkpoint>)
  set_tests_properties(phase3.abm_checkpoint_mpi PROPERTIES
    TIMEOUT 180 LABELS mpi
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  if(ALOUETTE_HAVE_GPU)
    set_tests_properties(phase3.abm_checkpoint_mpi PROPERTIES
      LABELS "mpi;gpu" RESOURCE_LOCK alouette_gpu)
  endif()
endif()

add_executable(test_phase3_voxel_png test_phase3_voxel_png.cxx)
target_link_libraries(test_phase3_voxel_png PRIVATE alouette_core)
add_test(NAME phase3.voxel_png_serial COMMAND test_phase3_voxel_png)
set_tests_properties(phase3.voxel_png_serial PROPERTIES
  TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
if(ALOUETTE_MPIRUN)
  add_test(NAME phase3.voxel_png_mpi
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_phase3_voxel_png>)
  set_tests_properties(phase3.voxel_png_mpi PROPERTIES
    TIMEOUT 120 LABELS mpi
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()

add_executable(test_phase3_mechanics test_phase3_mechanics.cxx)
target_link_libraries(test_phase3_mechanics PRIVATE alouette_core)
add_test(NAME phase3.mechanics_2d COMMAND test_phase3_mechanics)
add_test(NAME phase3.mechanics_3d COMMAND test_phase3_mechanics 3d)
set_tests_properties(phase3.mechanics_2d phase3.mechanics_3d PROPERTIES
  TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
if(ALOUETTE_HAVE_GPU)
  set_tests_properties(phase3.mechanics_2d phase3.mechanics_3d PROPERTIES
    LABELS gpu RESOURCE_LOCK alouette_gpu)
endif()
if(ALOUETTE_MPIRUN)
  add_test(NAME phase3.mechanics_2d_mpi
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_phase3_mechanics>)
  add_test(NAME phase3.mechanics_3d_mpi4
    COMMAND ${ALOUETTE_MPIRUN} -np 4 $<TARGET_FILE:test_phase3_mechanics> 3d)
  set_tests_properties(phase3.mechanics_2d_mpi phase3.mechanics_3d_mpi4 PROPERTIES
    TIMEOUT 300 LABELS mpi
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  if(ALOUETTE_HAVE_GPU)
    set_tests_properties(phase3.mechanics_2d_mpi phase3.mechanics_3d_mpi4 PROPERTIES
      LABELS "mpi;gpu" RESOURCE_LOCK alouette_gpu)
  endif()
endif()

add_executable(test_phase3_thermal test_phase3_thermal.cxx)
target_link_libraries(test_phase3_thermal PRIVATE alouette_core)
add_test(NAME phase3.thermal_serial COMMAND test_phase3_thermal)
set_tests_properties(phase3.thermal_serial PROPERTIES
  TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
if(ALOUETTE_HAVE_GPU)
  set_tests_properties(phase3.thermal_serial PROPERTIES
    LABELS gpu RESOURCE_LOCK alouette_gpu)
endif()
if(ALOUETTE_MPIRUN)
  add_test(NAME phase3.thermal_mpi2
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_phase3_thermal>)
  add_test(NAME phase3.thermal_mpi4
    COMMAND ${ALOUETTE_MPIRUN} -np 4 $<TARGET_FILE:test_phase3_thermal>)
  add_test(NAME phase3.thermal_mpi8
    COMMAND ${ALOUETTE_MPIRUN} -np 8 $<TARGET_FILE:test_phase3_thermal>)
  set_tests_properties(phase3.thermal_mpi2 phase3.thermal_mpi4 phase3.thermal_mpi8
    PROPERTIES TIMEOUT 300 LABELS mpi
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  if(ALOUETTE_HAVE_GPU)
    set_tests_properties(phase3.thermal_mpi2 phase3.thermal_mpi4 phase3.thermal_mpi8
      PROPERTIES LABELS "mpi;gpu" RESOURCE_LOCK alouette_gpu)
  endif()
endif()

add_executable(test_track_a_regressions test_track_a_regressions.cxx)
target_link_libraries(test_track_a_regressions PRIVATE alouette_core HDF5::HDF5)
add_test(NAME track_a.serial COMMAND test_track_a_regressions serial)
set_tests_properties(track_a.serial PROPERTIES
  TIMEOUT 60 ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
if(ALOUETTE_MPIRUN)
  add_test(NAME track_a.mpi_np2
    COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_track_a_regressions> mpi)
  set_tests_properties(track_a.mpi_np2 PROPERTIES
    TIMEOUT 60 LABELS mpi
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()
if(ALOUETTE_HAVE_GPU)
  add_test(NAME track_a.gpu_serial COMMAND test_track_a_regressions gpu_serial)
  set_tests_properties(track_a.gpu_serial PROPERTIES
    TIMEOUT 60 LABELS gpu RESOURCE_LOCK alouette_gpu
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  if(ALOUETTE_MPIRUN)
    add_test(NAME track_a.gpu_mpi_np2
      COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_track_a_regressions> gpu_mpi)
    set_tests_properties(track_a.gpu_mpi_np2 PROPERTIES
      TIMEOUT 60 LABELS "mpi;gpu" RESOURCE_LOCK alouette_gpu
      ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  endif()
endif()

add_executable(test_track_b_regressions test_track_b_regressions.cxx)
target_link_libraries(test_track_b_regressions PRIVATE alouette_core)
add_test(NAME track_b.serial COMMAND test_track_b_regressions serial)
set_tests_properties(track_b.serial PROPERTIES
  TIMEOUT 60 ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
if(ALOUETTE_WITH_GPU)
  add_test(NAME track_b.gpu_serial COMMAND test_track_b_regressions gpu_serial)
  set_tests_properties(track_b.gpu_serial PROPERTIES
    TIMEOUT 60 LABELS gpu RESOURCE_LOCK alouette_gpu
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  if(MPIEXEC_EXECUTABLE)
    add_test(NAME track_b.gpu_mpi_np2
      COMMAND ${ALOUETTE_MPIRUN} -np 2 $<TARGET_FILE:test_track_b_regressions> gpu_mpi)
    set_tests_properties(track_b.gpu_mpi_np2 PROPERTIES
      TIMEOUT 60 LABELS "mpi;gpu" RESOURCE_LOCK alouette_gpu
      ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  endif()
endif()

# Ensure every MPI test gets OMP_NUM_THREADS=1 even when using a non-OpenMPI launcher.
get_property(_alouette_all_tests DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" PROPERTY TESTS)
foreach(_t IN LISTS _alouette_all_tests)
  get_test_property(_t_labels "${_t}" LABELS)
  if(_t_labels MATCHES "(^|;)mpi(;|$)")
    get_test_property(_t_env "${_t}" ENVIRONMENT)
    if(NOT _t_env OR NOT _t_env MATCHES "OMP_NUM_THREADS=")
      set_property(TEST "${_t}" APPEND PROPERTY ENVIRONMENT "OMP_NUM_THREADS=1")
    endif()
  endif()
endforeach()

# --- CTest execution tiers: smoke (fast PR) and nightly (slow >60s) --------
foreach(_smoke_test IN ITEMS
    fft.roundtrip
    fft.spectral_derivative
    io.vti
    codegen.double_well
    models.physics_identity
    checkpoint.integration
    models.handwritten_identity
    io.run_manifest
    solver.workload_report
    anderson.history
    cli.arguments
    t.abi
    t.abi_v2
    t.offline_batch
    m4.rank_invariance_1
    m5.rank_invariance_1
    m5.iterate_mean_guard
    m6.scalar_maps
    m8.binding_contract
    bc.joint_test6
    voxel.png_read)
  if(TEST "${_smoke_test}")
    set_property(TEST "${_smoke_test}" APPEND PROPERTY LABELS smoke)
  endif()
endforeach()

# Note: benchmark.1a_run and benchmark.2a_run receive LABELS nightly in
# benchmarks/CMakeLists.txt (processed after tests/).
foreach(_nightly_test IN ITEMS
    pore_migration.si_window_scan
    pore_migration.migration
    pore_migration.affine_migration
    pore_migration.equilibrium
    pore_migration.conduction
    pore_migration.loading
    pore_migration.affine_seam
    pore_migration.refined_filter
    m5.classical_negative_control
    m5.three_d
    m5.three_d_2
    m5.checkerboard
    m6.elastic_composite
    m3.report
    m5.nonlinear_laminate
    m5.newton_quadratic
    m5.j2_uniaxial
    benchmark.1a_run
    benchmark.2a_run)
  if(TEST "${_nightly_test}")
    set_property(TEST "${_nightly_test}" APPEND PROPERTY LABELS nightly)
  endif()
endforeach()
