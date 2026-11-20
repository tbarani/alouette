# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
#
# The examples suite. Built by default so it cannot rot against the library,
# but deliberately NOT registered as ctest tests: examples are user-facing
# documentation that prints, not checks. The CHECKED versions of the same
# workflows live in tests/ -- see examples/README.md for the mapping.
#
# Layout: one numbered directory per example, each with a README.md; the
# executable is named after the example without the number, so
#   01_spinodal_decomposition/  ->  build/examples/spinodal_decomposition

function(alouette_add_example target dir)
  add_executable(${target}
    "${CMAKE_CURRENT_SOURCE_DIR}/${dir}/${target}.cxx")
  target_link_libraries(${target} PRIVATE alouette_core)
  # An example that includes a generated free-energy header must wait for the
  # codegen custom commands wired into alouette_core.
  add_dependencies(${target} alouette_core)
  # support.h lives at the top of examples/ and is shared by every example.
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
endfunction()

alouette_add_example(spinodal_decomposition 01_spinodal_decomposition)
alouette_add_example(grain_growth           02_grain_growth)
alouette_add_example(grand_potential        03_grand_potential)
alouette_add_example(coupled_thermal        04_coupled_thermal)
alouette_add_example(custom_model           05_custom_model)
alouette_add_example(checkpoint_restart     06_checkpoint_restart)
alouette_add_example(parallel_output        07_parallel_output)
alouette_add_example(three_dimensional      08_three_dimensional)
alouette_add_example(data_driven_run        09_data_driven_run)
alouette_add_example(thermal_cell           12_thermal_cell)
alouette_add_example(mechanics_cell         13_mechanics_cell)
alouette_add_example(effective_properties  14_effective_properties)
if(ALOUETTE_WITH_GPU)
  add_test(NAME gpu.homogenization_pipeline_example
           COMMAND effective_properties --execution cuda --steps 4 --snapshot-every 2)
  set_tests_properties(gpu.homogenization_pipeline_example PROPERTIES
    TIMEOUT 90 LABELS gpu RESOURCE_LOCK alouette_gpu
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()
alouette_add_example(fission_gas            15_fission_gas)
alouette_add_example(pore_migration         16_pore_migration)
