# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# Standalone stage gates: deliberately no production registry or solver changes.
cmake_minimum_required(VERSION 3.22)
project(AlouetteFissionGas LANGUAGES CXX)
enable_testing()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import sympy"
                RESULT_VARIABLE sympy_status)
if(NOT sympy_status EQUAL 0)
  message(FATAL_ERROR "The selected Python3_EXECUTABLE must provide sympy")
endif()
set(generator_thermodynamics
    "${CMAKE_CURRENT_SOURCE_DIR}/../../tools/codegen_fission_gas_thermodynamics.py")
set(generator_interpolation
    "${CMAKE_CURRENT_SOURCE_DIR}/../../tools/codegen_fission_gas_interpolation.py")
set(generated_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(header_thermodynamics "${generated_dir}/fission_gas_thermodynamics.h")
set(header_interpolation "${generated_dir}/fission_gas_interpolation.h")
add_custom_command(OUTPUT "${header_thermodynamics}"
  COMMAND "${Python3_EXECUTABLE}" "${generator_thermodynamics}"
          "${header_thermodynamics}"
  DEPENDS "${generator_thermodynamics}" VERBATIM)
# The interpolation generator imports the thermodynamics generator, so a
# change in the thermodynamics must regenerate the composite header as well.
add_custom_command(OUTPUT "${header_interpolation}"
  COMMAND "${Python3_EXECUTABLE}" "${generator_interpolation}"
          "${header_interpolation}"
  DEPENDS "${generator_interpolation}" "${generator_thermodynamics}" VERBATIM)
add_executable(test_fission_gas_thermodynamics test_thermodynamics.cxx
               "${header_thermodynamics}")
add_executable(test_fission_gas_interpolation test_interpolation.cxx
               "${header_thermodynamics}" "${header_interpolation}")
foreach(target test_fission_gas_thermodynamics test_fission_gas_interpolation)
  target_compile_features(${target} PRIVATE cxx_std_20)
  target_include_directories(${target} PRIVATE "${generated_dir}")
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endforeach()
add_test(NAME fission_gas.thermodynamics COMMAND test_fission_gas_thermodynamics)
add_test(NAME fission_gas.interpolation COMMAND test_fission_gas_interpolation)
set_tests_properties(fission_gas.thermodynamics PROPERTIES TIMEOUT 60)
set_tests_properties(fission_gas.interpolation PROPERTIES TIMEOUT 60)
