# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
cmake_minimum_required(VERSION 3.20)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  project(alouette_installed_consumer LANGUAGES C CXX)
  find_package(Alouette CONFIG REQUIRED)
  find_package(MPI REQUIRED)
  include(CTest)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Standalone builds use only the installed package's public target.
foreach(component IN ITEMS fft field tensor rve batch)
  set(client sloth_${component})
  add_executable(${client} ${client}.cxx)
  target_link_libraries(${client} PRIVATE alouette::core MPI::MPI_CXX)
  add_test(NAME embedding.${component} COMMAND ${client})
  set_tests_properties(embedding.${component} PROPERTIES TIMEOUT 90
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  if(MPIEXEC_EXECUTABLE)
    add_test(NAME embedding.${component}_mpi COMMAND ${MPIEXEC_EXECUTABLE}
      ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${client}> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(embedding.${component}_mpi PROPERTIES TIMEOUT 90 LABELS mpi
      ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  endif()
endforeach()

if(MPIEXEC_EXECUTABLE AND MPIEXEC_MAX_NUMPROCS GREATER_EQUAL 4)
  add_test(NAME embedding.field_split_mpi COMMAND ${MPIEXEC_EXECUTABLE}
    ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:sloth_field> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(embedding.field_split_mpi PROPERTIES TIMEOUT 90 LABELS mpi
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()

if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  return()
endif()

add_executable(installed_legacy_test installed_legacy_test.cxx)
target_link_libraries(installed_legacy_test PRIVATE alouette::core MPI::MPI_CXX)

add_test(NAME eq.installed_legacy COMMAND installed_legacy_test)
set_tests_properties(eq.installed_legacy PROPERTIES
  TIMEOUT 120
  ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")

if(MPIEXEC_EXECUTABLE)
  add_test(NAME eq.installed_legacy_mpi
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
            $<TARGET_FILE:installed_legacy_test>)
  set_tests_properties(eq.installed_legacy_mpi PROPERTIES
    TIMEOUT 120
    LABELS mpi
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()

add_executable(installed_p1_headers_test installed_p1_headers_test.cxx)
target_link_libraries(installed_p1_headers_test PRIVATE alouette::core)
add_test(NAME eq.installed_p1_headers COMMAND installed_p1_headers_test)
set_tests_properties(eq.installed_p1_headers PROPERTIES
  TIMEOUT 60
  ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")

add_executable(installed_p2_heat_test installed_p2_heat_test.cxx)
target_link_libraries(installed_p2_heat_test PRIVATE alouette::core MPI::MPI_CXX)
add_test(NAME eq.installed_p2_heat COMMAND installed_p2_heat_test)
set_tests_properties(eq.installed_p2_heat PROPERTIES
  TIMEOUT 60
  ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
if(MPIEXEC_EXECUTABLE)
  add_test(NAME eq.installed_p2_heat_mpi
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
            $<TARGET_FILE:installed_p2_heat_test>)
  set_tests_properties(eq.installed_p2_heat_mpi PROPERTIES
    TIMEOUT 60
    LABELS mpi
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()

add_executable(installed_p4_system_test installed_p4_system_test.cxx)
if(ALOUETTE_WITH_GPU)
  foreach(fixture IN ITEMS p2_heat p4_system)
    set(test_name eq.installed_${fixture}_device)
    add_test(NAME ${test_name} COMMAND installed_${fixture}_test --device)
    set_tests_properties(${test_name} PROPERTIES TIMEOUT 90 LABELS gpu
      RESOURCE_LOCK alouette_gpu ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
    if(MPIEXEC_EXECUTABLE)
      add_test(NAME ${test_name}_mpi COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
        $<TARGET_FILE:installed_${fixture}_test> --device)
      set_tests_properties(${test_name}_mpi PROPERTIES TIMEOUT 90 LABELS "mpi;gpu"
        RESOURCE_LOCK alouette_gpu ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
    endif()
  endforeach()
endif()
target_link_libraries(installed_p4_system_test PRIVATE alouette::core MPI::MPI_CXX)
add_test(NAME eq.installed_system COMMAND installed_p4_system_test)
set_tests_properties(eq.installed_system PROPERTIES
  TIMEOUT 60
  ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
if(MPIEXEC_EXECUTABLE)
  add_test(NAME eq.installed_system_mpi
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
            $<TARGET_FILE:installed_p4_system_test>)
  set_tests_properties(eq.installed_system_mpi PROPERTIES
    TIMEOUT 60
    LABELS mpi
    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()
