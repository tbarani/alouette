# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
#
# Lane B r2c gates (docs/DESIGN_R2C.md section 6): the SOLVER through the
# Hermitian half spectrum -- c2c-vs-r2c equivalence with Nyquist-bearing
# content, decomposition invariance at np 1/2/4, the 3D case, the two-axis
# thin-z fallback with a per-rank outbox assert, and the checkpoint round trip.
#
# The glob include in tests/CMakeLists.txt picks this file up; re-run the
# configure step after editing it.
add_executable(test_r2c_solver ${CMAKE_CURRENT_SOURCE_DIR}/test_r2c_solver.cxx)
target_link_libraries(test_r2c_solver PRIVATE alouette_core)
add_dependencies(test_r2c_solver alouette_core)

add_test(NAME r2c.solver_equivalence
         COMMAND $<TARGET_FILE:test_r2c_solver> equivalence)
add_test(NAME r2c.checkpoint
         COMMAND $<TARGET_FILE:test_r2c_solver> checkpoint)
set_tests_properties(r2c.solver_equivalence r2c.checkpoint
                     PROPERTIES TIMEOUT 300)

# The mpirun registration pattern of the m2.np_match_serial_* entries, with
# the `mpi` label (concurrent mpirun launches exhaust OpenMPI's slot count, so
# these run sequentially). The single-rank entries are labelled too, as the
# family runs as one serial block.
add_test(NAME m2.r2c_np_invariance_1
         COMMAND $<TARGET_FILE:test_r2c_solver> np)
set_tests_properties(m2.r2c_np_invariance_1
                     PROPERTIES TIMEOUT 600 LABELS mpi)
if(ALOUETTE_MPIRUN)
  add_test(NAME m2.r2c_np_invariance_2
           COMMAND ${ALOUETTE_MPIRUN} -np 2
                   $<TARGET_FILE:test_r2c_solver> np)
  add_test(NAME m2.r2c_np_invariance_4
           COMMAND ${ALOUETTE_MPIRUN} -np 4
                   $<TARGET_FILE:test_r2c_solver> np)
  set_tests_properties(m2.r2c_np_invariance_2
                       m2.r2c_np_invariance_4
                       PROPERTIES TIMEOUT 600 LABELS mpi)
endif()

add_test(NAME m2.r2c_three_d_1
         COMMAND $<TARGET_FILE:test_r2c_solver> three_d)
set_tests_properties(m2.r2c_three_d_1
                     PROPERTIES TIMEOUT 300 LABELS mpi)
if(ALOUETTE_MPIRUN)
  add_test(NAME m2.r2c_three_d_4
           COMMAND ${ALOUETTE_MPIRUN} -np 4
                   $<TARGET_FILE:test_r2c_solver> three_d)
  set_tests_properties(m2.r2c_three_d_4
                       PROPERTIES TIMEOUT 300 LABELS mpi)

  # np=8 > Nz=4, so this run cannot use the single-axis z-split and must take
  # the two-axis fallback under r2c -- which is the point of the gate.
  # --oversubscribe because this box has 4 physical cores (the m2.multiaxis_np8
  # precedent).
  add_test(NAME m2.r2c_multiaxis_np8
           COMMAND ${ALOUETTE_MPIRUN} ${ALOUETTE_MPI_OVERSUBSCRIBE_FLAG} -np 8
                   $<TARGET_FILE:test_r2c_solver> multiaxis)
  set_tests_properties(m2.r2c_multiaxis_np8 PROPERTIES TIMEOUT 300 LABELS mpi)
endif()
