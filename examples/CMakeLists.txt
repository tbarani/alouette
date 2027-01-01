# SPDX-License-Identifier: BSD-3-Clause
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

function(alouetteAddExample target dir)
  add_executable(${target}
    "${CMAKE_CURRENT_SOURCE_DIR}/${dir}/${target}.cxx")
  target_link_libraries(${target} PRIVATE alouette_core)
  # An example that includes a generated free-energy header must wait for the
  # codegen custom commands wired into alouette_core.
  add_dependencies(${target} alouette_core)
  # support.h lives at the top of examples/ and is shared by every example.
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
endfunction()

alouetteAddExample(spinodal_decomposition 01_spinodal_decomposition)
alouetteAddExample(grain_growth           02_grain_growth)
alouetteAddExample(grand_potential        03_grand_potential)
alouetteAddExample(coupled_thermal        04_coupled_thermal)
alouetteAddExample(custom_model           05_custom_model)
alouetteAddExample(checkpoint_restart     06_checkpoint_restart)
alouetteAddExample(parallel_output        07_parallel_output)
alouetteAddExample(three_dimensional      08_three_dimensional)
alouetteAddExample(data_driven_run        09_data_driven_run)
alouetteAddExample(thermal_cell           12_thermal_cell)
alouetteAddExample(mechanics_cell         13_mechanics_cell)
alouetteAddExample(effective_properties  14_effective_properties)
alouetteAddExample(fission_gas            15_fission_gas)
alouetteAddExample(composable_multiphysics 16_composable_multiphysics)
alouetteAddExample(composable_equations    17_composable_equations)
alouetteAddExample(equation_frontends     17_composable_equations)
alouetteAddExample(coupling_diagnostics_rollback 18_coupling_diagnostics_rollback)
alouetteAddExample(abm_fieldstate_restart 19_abm_fieldstate_restart)
