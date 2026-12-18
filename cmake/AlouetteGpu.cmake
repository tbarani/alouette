# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani

# Test the effective compiler/launcher and imported flags rather than the
# compiler filename: Kokkos may launch nvcc or hipcc behind a host compiler driver.
function(alouette_check_gpu_compiler)
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_LIBRARIES Kokkos::kokkos)
  if(ALOUETTE_GPU_BACKEND STREQUAL "CUDA")
    list(APPEND CMAKE_REQUIRED_LIBRARIES CUDA::cudart)
  elseif(ALOUETTE_GPU_BACKEND STREQUAL "HIP" AND TARGET hip::host)
    list(APPEND CMAKE_REQUIRED_LIBRARIES hip::host)
  endif()
  # Recheck after compiler, backend, architecture or failed previous probe changes.
  set(_probe_key "${CMAKE_CXX_COMPILER}|${ALOUETTE_GPU_BACKEND}|${Kokkos_ARCH}")
  if(NOT DEFINED ALOUETTE_GPU_PROBE_KEY
     OR NOT ALOUETTE_GPU_PROBE_KEY STREQUAL _probe_key
     OR NOT ALOUETTE_GPU_KERNEL_COMPILES)
    unset(ALOUETTE_GPU_KERNEL_COMPILES CACHE)
  endif()
  check_cxx_source_compiles([=[
    #include <Kokkos_Core.hpp>
    #include <type_traits>
    int main(int argc, char** argv) {
      static_assert(!std::is_same_v<Kokkos::DefaultExecutionSpace,
                                    Kokkos::DefaultHostExecutionSpace>,
                    "DefaultExecutionSpace must be a device execution space");
      Kokkos::ScopeGuard runtime(argc, argv);
      Kokkos::View<double*, Kokkos::DefaultExecutionSpace::memory_space> v("probe", 1);
      Kokkos::parallel_for("probe",
                           Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, 1),
                           KOKKOS_LAMBDA(int i) { v(i) = 1.0; });
      Kokkos::fence();
      return 0;
    }
  ]=] ALOUETTE_GPU_KERNEL_COMPILES)
  if(NOT ALOUETTE_GPU_KERNEL_COMPILES)
    unset(ALOUETTE_GPU_PROBE_KEY CACHE)
    message(FATAL_ERROR
      "ALOUETTE_WITH_GPU=ON requires a compiler/launcher that compiles Kokkos "
      "DefaultExecutionSpace kernels. Inspect CMakeFiles/CMakeConfigureLog.yaml. "
      "Configure a fresh directory with ./configureAlouette.sh build-gpu --gpu; "
      "do not change the compiler in an existing build directory.")
  endif()
  set(ALOUETTE_GPU_PROBE_KEY "${_probe_key}" CACHE INTERNAL "GPU compiler probe key")
endfunction()
