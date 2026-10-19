# CMake generated Testfile for 
# Source directory: /home/tommy/projects/alouette/tests/fission_gas
# Build directory: /home/tommy/projects/alouette/build-fission-gas
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test([=[fission_gas.thermodynamics]=] "/home/tommy/projects/alouette/build-fission-gas/test_fission_gas_thermodynamics")
set_tests_properties([=[fission_gas.thermodynamics]=] PROPERTIES  TIMEOUT "60" _BACKTRACE_TRIPLES "/home/tommy/projects/alouette/tests/fission_gas/CMakeLists.txt;41;add_test;/home/tommy/projects/alouette/tests/fission_gas/CMakeLists.txt;0;")
add_test([=[fission_gas.interpolation]=] "/home/tommy/projects/alouette/build-fission-gas/test_fission_gas_interpolation")
set_tests_properties([=[fission_gas.interpolation]=] PROPERTIES  TIMEOUT "60" _BACKTRACE_TRIPLES "/home/tommy/projects/alouette/tests/fission_gas/CMakeLists.txt;42;add_test;/home/tommy/projects/alouette/tests/fission_gas/CMakeLists.txt;0;")
