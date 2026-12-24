# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
cmake_minimum_required(VERSION 3.20)
project(alouette_out_of_tree_example LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Alouette REQUIRED)

add_library(custom_ch_plugin SHARED)
target_link_libraries(custom_ch_plugin PRIVATE alouette::core)
alouette_codegen_physics(
  custom_ch_plugin
  "${CMAKE_CURRENT_SOURCE_DIR}/physics/custom_ch.json"
  PLUGIN)

add_executable(out_of_tree_app app.cxx)
target_link_libraries(out_of_tree_app PRIVATE alouette::core)
add_dependencies(out_of_tree_app custom_ch_plugin)
target_compile_definitions(out_of_tree_app PRIVATE
  "ALOUETTE_CUSTOM_CH_PLUGIN=\"$<TARGET_FILE:custom_ch_plugin>\"")
