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
  add_test(NAME ${tname} COMMAND ${tname})
endfunction()

alouette_add_pf_test(test_ch_mass_conservation)
set_tests_properties(test_ch_mass_conservation PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_pf_lyapunov)
set_tests_properties(test_pf_lyapunov PROPERTIES TIMEOUT 300)

alouette_add_pf_test(test_ch_spinodal_dispersion)
set_tests_properties(test_ch_spinodal_dispersion PROPERTIES TIMEOUT 300)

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

# --- Visualization demo -----------------------------------------------------
# Writes a ParaView time series: out_spinodal/spinodal_f0.pvd + .vti frames.
# Not a numerical gate; verifies the output writer and gives something to open
# in ParaView. Also runnable standalone:
#   ./spinodal_demo [out_dir] [steps] [snapshot_every]
add_executable(spinodal_demo test_spinodal_demo.cxx)
target_link_libraries(spinodal_demo PRIVATE alouette_core)
add_dependencies(spinodal_demo alouette_core)
add_test(NAME demo.spinodal_vti COMMAND spinodal_demo)
set_tests_properties(demo.spinodal_vti PROPERTIES TIMEOUT 180)
