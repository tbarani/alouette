# Benchmark runners.
#
# These reproduce cases from other codes so alouette can be compared against a
# published reference. They are NOT gates: they are cross-validation drivers,
# and the comparison lives in each case's compare.py. They are built by default
# because they are small, but only the cheap ones are registered with ctest.
#
# See benchmarks/README.md for what each case is and where it comes from.

# --- 01a: spinodal decomposition (Marlin / PFHub Benchmark 1a) ---------------
add_executable(alouette_1a 01_spinodal_decomposition/alouette_1a.cxx)
target_link_libraries(alouette_1a PRIVATE alouette_core)
add_dependencies(alouette_1a alouette_core)
