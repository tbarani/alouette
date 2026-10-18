# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# Standalone stage-1 gate: deliberately no production registry or solver changes.
cmake_minimum_required(VERSION 3.22)
project(AlouetteFissionGasThermodynamics LANGUAGES CXX)
enable_testing()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import sympy"
                RESULT_VARIABLE sympy_status)
if(NOT sympy_status EQUAL 0)
  message(FATAL_ERROR "The selected Python3_EXECUTABLE must provide sympy")
endif()
set(generator "${CMAKE_CURRENT_SOURCE_DIR}/../../tools/codegen_fission_gas_thermodynamics.py")
set(header "${CMAKE_CURRENT_BINARY_DIR}/generated/fission_gas_thermodynamics.h")
add_custom_command(OUTPUT "${header}"
  COMMAND "${Python3_EXECUTABLE}" "${generator}" "${header}"
  DEPENDS "${generator}" VERBATIM)
add_executable(test_fission_gas_thermodynamics test_thermodynamics.cxx "${header}")
target_compile_features(test_fission_gas_thermodynamics PRIVATE cxx_std_20)
target_include_directories(test_fission_gas_thermodynamics PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}/generated")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(test_fission_gas_thermodynamics PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME fission_gas.thermodynamics COMMAND test_fission_gas_thermodynamics)
set_tests_properties(fission_gas.thermodynamics PROPERTIES TIMEOUT 60)
