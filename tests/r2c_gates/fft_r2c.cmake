# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
#
# Lane A r2c gates (docs/DESIGN_R2C.md section 6): round trip, weighted
# Parseval, the Nyquist negative control, c2c-vs-r2c agreement, the spectral
# derivative, odd Nx, the distributed shape/Parseval invariants, and the
# forward input-preservation pin (the FFTW r2c line-grid clobber). The
# ceiling cases re-use tests/test_heffte_rank_ceiling.cxx at the rank counts
# where the r2c bound and the c2c bound differ.
#
# The glob include in tests/CMakeLists.txt picks this file up; re-run the
# configure step after editing it.
add_executable(test_fft_r2c ${CMAKE_CURRENT_SOURCE_DIR}/test_fft_r2c.cxx)
target_link_libraries(test_fft_r2c PRIVATE alouette_core)
add_dependencies(test_fft_r2c alouette_core)

add_test(NAME fft.r2c_roundtrip COMMAND test_fft_r2c roundtrip)
add_test(NAME fft.r2c_nyquist_control COMMAND test_fft_r2c nyquist)
add_test(NAME fft.r2c_vs_c2c COMMAND test_fft_r2c vs_c2c)
add_test(NAME fft.r2c_derivative COMMAND test_fft_r2c derivative)
add_test(NAME r2c.odd_nx_roundtrip COMMAND test_fft_r2c odd)
# The forward input-preservation pin: heFFTe's FFTW r2c executor rewrote the
# caller's real input on the single-pencil line grid (Nx=2048, Ny=Nz=1) until
# the backend staged it through an internal scratch. Both kinds are checked.
add_test(NAME fft.r2c_input_preserved COMMAND test_fft_r2c input_preserved)
set_tests_properties(
  fft.r2c_roundtrip
  fft.r2c_nyquist_control
  fft.r2c_vs_c2c
  fft.r2c_derivative
  r2c.odd_nx_roundtrip
  fft.r2c_input_preserved
  PROPERTIES TIMEOUT 120)

# Distributed r2c: the mpirun pattern of the m2.np_match_serial_* entries, and
# the `mpi` label (concurrent mpirun launches exhaust OpenMPI's slot count).
if(ALOUETTE_MPIRUN)
  add_test(NAME fft.r2c_np2
           COMMAND ${ALOUETTE_MPIRUN} -np 2
                   $<TARGET_FILE:test_fft_r2c> distributed)
  add_test(NAME fft.r2c_np4
           COMMAND ${ALOUETTE_MPIRUN} -np 4
                   $<TARGET_FILE:test_fft_r2c> distributed)
  set_tests_properties(fft.r2c_np2 fft.r2c_np4 PROPERTIES TIMEOUT 300
    LABELS mpi)
endif()

# The r2c rank ceiling cases, through the existing rank-ceiling binary:
#   * np=4, 2D 64x2: both backends refuse (r2c's own bound is 2), and the r2c
#     message must name `min(Ny*Nz, (Nx/2+1)*Nz, (Nx/2+1)*Ny)`;
#   * np=40, 2D 64x64: c2c's ceiling 64 allows it, r2c's min(64, 33) = 33
#     refuses it -- the D5 tightened 2D ceiling.
if(TARGET test_heffte_rank_ceiling AND ALOUETTE_MPIRUN)
  add_test(NAME fft.r2c_ceiling_2d_np4
           COMMAND ${ALOUETTE_MPIRUN} ${ALOUETTE_MPI_OVERSUBSCRIBE_FLAG} -np 4
                   $<TARGET_FILE:test_heffte_rank_ceiling>)
  add_test(NAME fft.r2c_ceiling_2d_np40
           COMMAND ${ALOUETTE_MPIRUN} ${ALOUETTE_MPI_OVERSUBSCRIBE_FLAG} -np 40
                   $<TARGET_FILE:test_heffte_rank_ceiling>)
  set_tests_properties(fft.r2c_ceiling_2d_np4
                       fft.r2c_ceiling_2d_np40 PROPERTIES TIMEOUT 300
    LABELS mpi)
endif()
