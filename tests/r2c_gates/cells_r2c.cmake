# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
#
# Lane C r2c gates (docs/DESIGN_R2C.md section 6): the M4 scalar cell, the
# residual monitor and the M6 composite precompute through the Hermitian half
# spectrum. One binary, four argv modes. The np=4 entry uses the
# m2.np_match_serial_* mpirun pattern and carries the `mpi` label (concurrent
# mpirun launches exhaust OpenMPI's slot count, so the family runs serially).
#
# The glob include in tests/CMakeLists.txt picks this file up; re-run the
# configure step after editing it.
add_executable(test_r2c_cells ${CMAKE_CURRENT_SOURCE_DIR}/test_r2c_cells.cxx)
target_link_libraries(test_r2c_cells PRIVATE alouette_core)
add_dependencies(test_r2c_cells alouette_core)
target_include_directories(test_r2c_cells PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)

add_test(NAME m4.r2c_laminate COMMAND test_r2c_cells laminate)
add_test(NAME r2c.residual_parity COMMAND test_r2c_cells residual)
add_test(NAME m6.r2c_normal COMMAND test_r2c_cells normal)
set_tests_properties(m4.r2c_laminate r2c.residual_parity m6.r2c_normal
                     PROPERTIES TIMEOUT 900)

# The m4.mean_gradient analogue through r2c at np > 1: the k = 0 injection
# uses the backend's outbox_low(), so the GLOBAL mean of the iterate is the
# pin (a wrong global corner would break it while leaving local fields
# plausible).
if(ALOUETTE_MPIRUN)
  add_test(NAME m4.r2c_mean_gradient_np4
           COMMAND ${ALOUETTE_MPIRUN} -np 4
                   $<TARGET_FILE:test_r2c_cells> mean_gradient)
  set_tests_properties(m4.r2c_mean_gradient_np4 PROPERTIES TIMEOUT 900
    LABELS mpi)
endif()
