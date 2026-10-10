# Each test links alouette_core, which transitively pulls in Kokkos, heFFTe,
# MPI, and any generated free-energy models.

add_executable(test_fft_roundtrip
  test_fft_roundtrip.cxx)
target_link_libraries(test_fft_roundtrip PRIVATE alouette_core)
add_test(NAME fft.roundtrip COMMAND test_fft_roundtrip)
set_tests_properties(fft.roundtrip PROPERTIES TIMEOUT 60)

add_executable(test_spectral_derivative
  test_spectral_derivative.cxx)
target_link_libraries(test_spectral_derivative PRIVATE alouette_core)
add_test(NAME fft.spectral_derivative COMMAND test_spectral_derivative)
set_tests_properties(fft.spectral_derivative PROPERTIES TIMEOUT 60)

add_executable(test_vti
  test_vti.cxx)
target_link_libraries(test_vti PRIVATE alouette_core)
add_test(NAME io.vti COMMAND test_vti)
set_tests_properties(io.vti PROPERTIES TIMEOUT 60)

add_executable(test_codegen_double_well
  test_codegen_double_well.cxx)
target_link_libraries(test_codegen_double_well PRIVATE alouette_core)
# The test #includes a codegen header; make sure alouette_core (and hence the
# generator) is fully built before this target starts compiling.
add_dependencies(test_codegen_double_well alouette_core)
add_test(NAME codegen.double_well COMMAND test_codegen_double_well)
set_tests_properties(codegen.double_well PROPERTIES TIMEOUT 60)

# --- M1 phase-field gates ---------------------------------------------------

function(alouette_add_pf_test tname)
  add_executable(${tname} ${tname}.cxx)
  target_link_libraries(${tname} PRIVATE alouette_core)
  add_dependencies(${tname} alouette_core)
  # tests/reference holds the checked-in reference tables (gold.h, and the
  # sympy cross-check table).
  target_include_directories(${tname} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/reference)
  add_test(NAME ${tname} COMMAND ${tname})
endfunction()

alouette_add_pf_test(test_ch_mass_conservation)
set_tests_properties(test_ch_mass_conservation PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_pf_lyapunov)
set_tests_properties(test_pf_lyapunov PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_ch_spinodal_decomposition)
set_tests_properties(test_ch_spinodal_decomposition PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_ac_grain_shrinkage)
set_tests_properties(test_ac_grain_shrinkage PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_pf_dt_halving)
set_tests_properties(test_pf_dt_halving PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_ch_linear_mode)
set_tests_properties(test_ch_linear_mode PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_pfhub_bm1a)
set_tests_properties(test_pfhub_bm1a PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_regression_mms_ac)
set_tests_properties(test_regression_mms_ac PROPERTIES TIMEOUT 300)

# --- M1 verification-suite deepening ---------------------------------------

# Cross-checks every generated free-energy Model against a checked-in,
# independently sympy-computed reference table (tests/reference/).
alouette_add_pf_test(test_codegen_sympy_crosscheck)
target_include_directories(test_codegen_sympy_crosscheck PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
set_tests_properties(test_codegen_sympy_crosscheck PROPERTIES TIMEOUT 60)

alouette_add_pf_test(test_lyapunov_negative_control)
set_tests_properties(test_lyapunov_negative_control PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_dealiasing_ablation)
set_tests_properties(test_dealiasing_ablation PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_spectral_grid_convergence)
set_tests_properties(test_spectral_grid_convergence PROPERTIES TIMEOUT 120)

alouette_add_pf_test(test_ch_dt_convergence)
set_tests_properties(test_ch_dt_convergence PROPERTIES TIMEOUT 300)

# --- M2 gates: MPI pencils -----------------------------------------------
# Run under `mpirun -np N`; the test builds its own M1 serial reference over
# MPI_COMM_SELF and compares the distributed result against it.
#
# OMP_NUM_THREADS=1 is essential: Kokkos' OpenMP backend otherwise runs
# `nproc` (8) threads in EVERY rank, so `-np 4` would put 32 software threads
# on 8 cores and the run would thrash rather than scale.
add_executable(test_m2_np_invariance test_m2_np_invariance.cxx)
target_link_libraries(test_m2_np_invariance PRIVATE alouette_core)
add_dependencies(test_m2_np_invariance alouette_core)
if(MPIEXEC_EXECUTABLE)
  set(ALOUETTE_MPIRUN "${MPIEXEC_EXECUTABLE}" -x OMP_NUM_THREADS=1)
else()
  set(ALOUETTE_MPIRUN "")
endif()
add_test(NAME m2.np_match_serial_1 COMMAND $<TARGET_FILE:test_m2_np_invariance>)
add_test(NAME m2.np_match_serial_2 COMMAND ${ALOUETTE_MPIRUN} -np 2
         $<TARGET_FILE:test_m2_np_invariance>)
add_test(NAME m2.np_match_serial_4 COMMAND ${ALOUETTE_MPIRUN} -np 4
         $<TARGET_FILE:test_m2_np_invariance>)
# np=8 needs oversubscription: this box has 4 physical cores (8 hyperthreads),
# so Open MPI's default slot count refuses an 8-rank launch. Correctness is
# what is gated here; the scaling gate is separate and is honest about the
# 4-core reality.
add_test(NAME m2.np_match_serial_8 COMMAND ${ALOUETTE_MPIRUN} --oversubscribe
         -np 8 $<TARGET_FILE:test_m2_np_invariance>)
foreach(np 1 2 4 8)
  set_tests_properties(m2.np_match_serial_${np} PROPERTIES TIMEOUT 600)
endforeach()

# Gate 4: parallel .pvti mosaic has no seams. Run at several np so the tiling
# logic is exercised for uneven splits too.
add_executable(test_m2_pvti test_m2_pvti.cxx)
target_link_libraries(test_m2_pvti PRIVATE alouette_core)
add_dependencies(test_m2_pvti alouette_core)
add_test(NAME m2.pvti_mosaic_1 COMMAND test_m2_pvti out_pvti_np1)
add_test(NAME m2.pvti_mosaic_3 COMMAND ${ALOUETTE_MPIRUN} -np 3
         $<TARGET_FILE:test_m2_pvti> out_pvti_np3)
add_test(NAME m2.pvti_mosaic_4 COMMAND ${ALOUETTE_MPIRUN} -np 4
         $<TARGET_FILE:test_m2_pvti> out_pvti_np4)
foreach(np 1 3 4)
  set_tests_properties(m2.pvti_mosaic_${np} PROPERTIES TIMEOUT 300)
endforeach()

# Gate 3: strong scaling. The test is its own driver (it shells out to mpirun
# for each rank count), so ctest must NOT wrap it in mpirun.
add_executable(test_m2_strong_scale test_m2_strong_scale.cxx)
target_link_libraries(test_m2_strong_scale PRIVATE alouette_core)
add_dependencies(test_m2_strong_scale alouette_core)
add_test(NAME m2.strong_scale COMMAND test_m2_strong_scale)
set_tests_properties(m2.strong_scale PROPERTIES TIMEOUT 900)

# --- Post-processing API -----------------------------------------------------
# The user-facing snapshot API (io/Output.h): labels, output path, multi-array
# frames, collector. Exercised single-rank and under the pencil decomposition.
add_executable(test_io_output test_io_output.cxx)
target_link_libraries(test_io_output PRIVATE alouette_core)
add_dependencies(test_io_output alouette_core)
add_test(NAME io.output_series_1 COMMAND test_io_output out_output_test_np1)
add_test(NAME io.output_series_4 COMMAND ${ALOUETTE_MPIRUN} -np 4
         $<TARGET_FILE:test_io_output> out_output_test_np4)
foreach(np 1 4)
  set_tests_properties(io.output_series_${np} PROPERTIES TIMEOUT 300)
endforeach()
# Writes a ParaView time series: out_spinodal/spinodal_f0.pvd + .vti frames.
# Not a numerical gate; verifies the output writer and gives something to open
# in ParaView. Also runnable standalone:
#   ./spinodal_demo [out_dir] [steps] [snapshot_every]
add_executable(spinodal_demo test_spinodal_demo.cxx)
target_link_libraries(spinodal_demo PRIVATE alouette_core)
add_dependencies(spinodal_demo alouette_core)
add_test(NAME demo.spinodal_vti COMMAND spinodal_demo)
set_tests_properties(demo.spinodal_vti PROPERTIES TIMEOUT 180)

# --- M2: 3D ----------------------------------------------------------------
add_executable(test_m2_3d test_m2_3d.cxx)
target_link_libraries(test_m2_3d PRIVATE alouette_core)
add_dependencies(test_m2_3d alouette_core)
add_test(NAME m2.three_d_1 COMMAND test_m2_3d)
add_test(NAME m2.three_d_4 COMMAND ${ALOUETTE_MPIRUN} -np 4
         $<TARGET_FILE:test_m2_3d>)
foreach(np 1 4)
  set_tests_properties(m2.three_d_${np} PROPERTIES TIMEOUT 600)
endforeach()

add_executable(test_m2_3d_ac test_m2_3d_ac.cxx)
target_link_libraries(test_m2_3d_ac PRIVATE alouette_core)
add_dependencies(test_m2_3d_ac alouette_core)
target_include_directories(test_m2_3d_ac PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/reference)
add_test(NAME m2.three_d_ac_1 COMMAND test_m2_3d_ac)
add_test(NAME m2.three_d_ac_4 COMMAND ${ALOUETTE_MPIRUN} -np 4
         $<TARGET_FILE:test_m2_3d_ac>)
foreach(np 1 4)
  set_tests_properties(m2.three_d_ac_${np} PROPERTIES TIMEOUT 900)
endforeach()

# --- 3D ParaView output -----------------------------------------------------
# Writes a 3D snapshot series (single-rank .vti and, under mpirun, a .pvti
# mosaic split along z) and checks the geometry and payload. The real VTK
# reader check is scripts/verify_vti.sh.
add_executable(test_io_output_3d test_io_output_3d.cxx)
target_link_libraries(test_io_output_3d PRIVATE alouette_core)
add_dependencies(test_io_output_3d alouette_core)
add_test(NAME io.output_3d_1 COMMAND test_io_output_3d out_pvti_3d_np1)
add_test(NAME io.output_3d_4 COMMAND ${ALOUETTE_MPIRUN} -np 4
         $<TARGET_FILE:test_io_output_3d> out_pvti_3d_np4)
foreach(np 1 4)
  set_tests_properties(io.output_3d_${np} PROPERTIES TIMEOUT 300)
endforeach()

# --- Adams-Bashforth-Moulton scheme ------------------------------------------
alouette_add_pf_test(test_abm)
set_tests_properties(test_abm PROPERTIES TIMEOUT 300)

# Which scheme should be the default: both must keep the declared Lyapunov
# monotone, and the large-dt accuracy of each is measured.
alouette_add_pf_test(test_abm_lyapunov)
set_tests_properties(test_abm_lyapunov PROPERTIES TIMEOUT 900)

# --- Checkpoint / restart (M2) ----------------------------------------------
# The test is its own driver: it shells out to mpirun at np=1 and np=4, because
# a cross-rank-count restart cannot be checked inside one MPI job (an np=4 job
# has no np=1 solver to compare against). ctest must NOT wrap it in mpirun.
alouette_add_pf_test(test_checkpoint)
set_tests_properties(test_checkpoint PROPERTIES TIMEOUT 600)

# --- codegen guard ----------------------------------------------------------
# The codegen must REJECT a free energy whose 'helmholtz' names something that
# is not a declared field. sympy's sympify silently accepts an unknown
# identifier as a free symbol, and sp.diff then returns 0, so a typo would
# compile into a model with no driving force and no error anywhere. This test
# pins the guard (WILL_FAIL: the command is expected to exit non-zero).
add_test(NAME codegen.rejects_unknown_symbol
  COMMAND ${Python3_EXECUTABLE}
          ${CMAKE_SOURCE_DIR}/tools/codegen_free_energy.py
          ${CMAKE_CURRENT_SOURCE_DIR}/reference/bad_helmholtz.json
          ${CMAKE_CURRENT_BINARY_DIR}/gen_bad)
set_tests_properties(codegen.rejects_unknown_symbol PROPERTIES WILL_FAIL TRUE)

# --- heFFTe empty-pencil limitation (docs/HEFFTE_LIMITATION.md) -------------
# The decomposition must REFUSE a configuration that would leave a rank with 0
# cells, because heFFTe's transform segfaults on one. np=4 over a 2-row grid
# would need two empty ranks. If this ever starts failing because the
# constructor SUCCEEDED, heFFTe has been fixed and the guard can go.
add_executable(test_heffte_empty_pencil test_heffte_empty_pencil.cxx)
target_link_libraries(test_heffte_empty_pencil PRIVATE alouette_core)
add_dependencies(test_heffte_empty_pencil alouette_core)
add_test(NAME m2.empty_pencil_refused
         COMMAND ${ALOUETTE_MPIRUN} -np 4 $<TARGET_FILE:test_heffte_empty_pencil>)
set_tests_properties(m2.empty_pencil_refused PROPERTIES TIMEOUT 120)
