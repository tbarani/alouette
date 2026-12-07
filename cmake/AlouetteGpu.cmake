# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani

# Test the effective compiler/launcher and imported flags rather than the
# compiler filename: Kokkos may launch nvcc behind a host compiler driver.
function(alouette_check_cuda_compiler)
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_LIBRARIES Kokkos::kokkos CUDA::cudart)
  # Recheck after compiler, architecture or failed previous probe changes.
  set(_probe_key "${CMAKE_CXX_COMPILER}|${Kokkos_ARCH}")
  if(NOT DEFINED ALOUETTE_CUDA_PROBE_KEY
     OR NOT ALOUETTE_CUDA_PROBE_KEY STREQUAL _probe_key
     OR NOT ALOUETTE_CUDA_KERNEL_COMPILES)
    unset(ALOUETTE_CUDA_KERNEL_COMPILES CACHE)
  endif()
  check_cxx_source_compiles([=[
    #include <Kokkos_Core.hpp>
    int main(int argc, char** argv) {
      Kokkos::ScopeGuard runtime(argc, argv);
      Kokkos::View<double*, Kokkos::CudaSpace> v("probe", 1);
      Kokkos::parallel_for("probe", Kokkos::RangePolicy<Kokkos::Cuda>(0, 1),
                          KOKKOS_LAMBDA(int i) { v(i) = 1.0; });
      Kokkos::fence();
      return 0;
    }
  ]=] ALOUETTE_CUDA_KERNEL_COMPILES)
  if(NOT ALOUETTE_CUDA_KERNEL_COMPILES)
    unset(ALOUETTE_CUDA_PROBE_KEY CACHE)
    message(FATAL_ERROR
      "ALOUETTE_WITH_GPU=ON requires a compiler/launcher that compiles Kokkos "
      "CUDA kernels. Inspect CMakeFiles/CMakeConfigureLog.yaml. Configure a "
      "fresh directory with ./configureAlouette.sh build-gpu --gpu; do not "
      "change the compiler in an existing build directory.")
  endif()
  set(ALOUETTE_CUDA_PROBE_KEY "${_probe_key}" CACHE INTERNAL "CUDA compiler probe key")
endfunction()
