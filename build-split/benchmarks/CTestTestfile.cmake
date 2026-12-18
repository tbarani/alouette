# CMake generated Testfile for 
# Source directory: /home/tb263902/projects/alouette/benchmarks
# Build directory: /home/tb263902/projects/alouette/build-split/benchmarks
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test([=[benchmark.1a_smoke]=] "/home/tb263902/projects/alouette/.spack-env/view/bin/python3" "/home/tb263902/projects/alouette/benchmarks/check_run.py" "/home/tb263902/projects/alouette/build-split/benchmarks/smoke_1a.csv")
set_tests_properties([=[benchmark.1a_smoke]=] PROPERTIES  FIXTURES_REQUIRED "benchmark_1a_run" SKIP_RETURN_CODE "77" _BACKTRACE_TRIPLES "/home/tb263902/projects/alouette/benchmarks/CMakeLists.txt;48;add_test;/home/tb263902/projects/alouette/benchmarks/CMakeLists.txt;0;")
add_test([=[benchmark.1a_run]=] "/home/tb263902/projects/alouette/build-split/benchmarks/alouette_1a" "/home/tb263902/projects/alouette/build-split/benchmarks/smoke_1a.csv" "0.05" "5")
set_tests_properties([=[benchmark.1a_run]=] PROPERTIES  FIXTURES_SETUP "benchmark_1a_run" LABELS "nightly" TIMEOUT "600" _BACKTRACE_TRIPLES "/home/tb263902/projects/alouette/benchmarks/CMakeLists.txt;54;add_test;/home/tb263902/projects/alouette/benchmarks/CMakeLists.txt;0;")
add_test([=[benchmark.2a_smoke]=] "/home/tb263902/projects/alouette/.spack-env/view/bin/python3" "/home/tb263902/projects/alouette/benchmarks/check_run.py" "/home/tb263902/projects/alouette/build-split/benchmarks/smoke_2a.csv")
set_tests_properties([=[benchmark.2a_smoke]=] PROPERTIES  FIXTURES_REQUIRED "benchmark_2a_run" SKIP_RETURN_CODE "77" _BACKTRACE_TRIPLES "/home/tb263902/projects/alouette/benchmarks/CMakeLists.txt;60;add_test;/home/tb263902/projects/alouette/benchmarks/CMakeLists.txt;0;")
add_test([=[benchmark.2a_run]=] "/home/tb263902/projects/alouette/build-split/benchmarks/alouette_2a" "/home/tb263902/projects/alouette/build-split/benchmarks/smoke_2a.csv" "0.01" "1")
set_tests_properties([=[benchmark.2a_run]=] PROPERTIES  FIXTURES_SETUP "benchmark_2a_run" LABELS "nightly" TIMEOUT "900" _BACKTRACE_TRIPLES "/home/tb263902/projects/alouette/benchmarks/CMakeLists.txt;66;add_test;/home/tb263902/projects/alouette/benchmarks/CMakeLists.txt;0;")
