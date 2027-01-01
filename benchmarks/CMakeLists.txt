# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# Benchmark runners.
#
# These reproduce cases from other codes so alouette can be compared against an
# independent reference. They are NOT checks: the checks live in tests/ and are
# pinned to analytically-derived or independently-recomputed values.
#
# Each case has:
#   alouette_<case>   the runner, writing CSV (time, F, ...)
#   compare*.py       the scientific comparison against the published curves
#   check_run.py      a cheap sanity check used by the ctest smoke entries
#
# See benchmarks/README.md for what each case is and where it comes from.

if(ALOUETTE_WITH_GPU)
  # Hardware microbenchmark, not a phase-field solver speedup measurement.
  add_executable(gpu_field_benchmark gpu_field_benchmark.cxx)
  target_link_libraries(gpu_field_benchmark PRIVATE Kokkos::kokkos)
  if(ALOUETTE_GPU_BACKEND STREQUAL "CUDA")
    set_property(TARGET gpu_field_benchmark APPEND PROPERTY
      BUILD_RPATH "$<TARGET_FILE_DIR:CUDA::cudart>")
  endif()
  # First assembled-step timing, separate from field microbenchmarks and CTest.
  add_executable(gpu_step_benchmark gpu_step_benchmark.cxx)
  target_link_libraries(gpu_step_benchmark PRIVATE alouette_core)
  add_executable(gpu_cell_benchmark gpu_cell_benchmark.cxx)
  target_link_libraries(gpu_cell_benchmark PRIVATE alouette_core)
endif()

# --- 01a: spinodal decomposition (Marlin / PFHub Benchmark 1a) ---------------
add_executable(alouette_1a 01_spinodal_decomposition/alouette_1a.cxx)
target_link_libraries(alouette_1a PRIVATE alouette_core)
add_dependencies(alouette_1a alouette_core)

# --- 02a: Ostwald ripening (Marlin benchmark 02a) ----------------------------
add_executable(alouette_2a 02_ostwald_ripening/alouette_2a.cxx)
target_link_libraries(alouette_2a PRIVATE alouette_core)
add_dependencies(alouette_2a alouette_core)

# --- Host FFT backend A/B micro-benchmark (FFTW3-removal plan PR 1 §4.3) ------
# Manual harness (like scripts/bench_r2c.sh), NOT a ctest gate: it times the
# selectable host backend (ALOUETTE_HOST_FFT_BACKEND) and is driven by
# scripts/bench_host_fft_backend.sh, which runs it from two build trees and
# collates the medians. Needs the private src/ headers.
add_executable(bench_host_fft bench_host_fft.cxx)
target_include_directories(bench_host_fft PRIVATE ${PROJECT_SOURCE_DIR}/include/internal)
target_link_libraries(bench_host_fft PRIVATE alouette_core)
add_dependencies(bench_host_fft alouette_core)

# --- ctest smoke coverage ----------------------------------------------------
# Short runs so the drivers are built and exercised by CI. The scientific
# comparison is run by hand (benchmarks/README.md) because it needs the
# reference curves and is not a pass/fail check for the solver.
if(BUILD_TESTING)
  find_program(ALOUETTE_PYTHON NAMES python3)
  if(ALOUETTE_PYTHON)
    add_test(NAME benchmark.1a_smoke
             COMMAND ${ALOUETTE_PYTHON}
                     ${CMAKE_CURRENT_SOURCE_DIR}/check_run.py
                     ${CMAKE_CURRENT_BINARY_DIR}/smoke_1a.csv)
    set_tests_properties(benchmark.1a_smoke PROPERTIES
      FIXTURES_REQUIRED benchmark_1a_run SKIP_RETURN_CODE 77)
    add_test(NAME benchmark.1a_run
             COMMAND $<TARGET_FILE:alouette_1a>
                     ${CMAKE_CURRENT_BINARY_DIR}/smoke_1a.csv 0.05 5)
    set_tests_properties(benchmark.1a_run PROPERTIES
      FIXTURES_SETUP benchmark_1a_run TIMEOUT 600 LABELS nightly)

    add_test(NAME benchmark.2a_smoke
             COMMAND ${ALOUETTE_PYTHON}
                     ${CMAKE_CURRENT_SOURCE_DIR}/check_run.py
                     ${CMAKE_CURRENT_BINARY_DIR}/smoke_2a.csv)
    set_tests_properties(benchmark.2a_smoke PROPERTIES
      FIXTURES_REQUIRED benchmark_2a_run SKIP_RETURN_CODE 77)
    add_test(NAME benchmark.2a_run
             COMMAND $<TARGET_FILE:alouette_2a>
                     ${CMAKE_CURRENT_BINARY_DIR}/smoke_2a.csv 0.01 1)
    set_tests_properties(benchmark.2a_run PROPERTIES
      FIXTURES_SETUP benchmark_2a_run TIMEOUT 900 LABELS nightly)
  endif()
endif()
