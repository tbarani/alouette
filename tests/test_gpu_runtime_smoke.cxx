// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_gpu_runtime_smoke.cxx
 * \brief Qualify CUDA kernels, transfers and scoped Kokkos teardown.
 * \author Tommaso Barani
 */
#include <Kokkos_Core.hpp>
#include <cuda_runtime_api.h>

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
constexpr int kEntries = 4096;
constexpr double kExpectedSum =
    static_cast<double>(kEntries) * (kEntries + 1) / 2;

void check_cuda(const cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

void exercise_device() {
  // Explicit types: this gate must exercise CUDA even if consumers pin the
  // Kokkos default execution space to OpenMP.
  const Kokkos::Cuda execution;
  Kokkos::View<double*, Kokkos::CudaSpace> values("gpu.runtime_smoke", kEntries);
  auto host = Kokkos::create_mirror_view(values);
  for (int i = 0; i < kEntries; ++i) {
    host(i) = static_cast<double>(i);
  }
  Kokkos::deep_copy(execution, values, host);
  Kokkos::parallel_for(
      "gpu.runtime_smoke.increment",
      Kokkos::RangePolicy<Kokkos::Cuda>(execution, 0, kEntries),
      KOKKOS_LAMBDA(const int i) { values(i) += 1.0; });
  double sum = 0.0;
  Kokkos::parallel_reduce(
      "gpu.runtime_smoke.sum",
      Kokkos::RangePolicy<Kokkos::Cuda>(execution, 0, kEntries),
      KOKKOS_LAMBDA(const int i, double& local) { local += values(i); }, sum);
  Kokkos::deep_copy(execution, host, values);
  execution.fence("gpu.runtime_smoke.completed");
  check_cuda(cudaGetLastError(), "CUDA kernel completion");

  if (sum != kExpectedSum) {
    throw std::runtime_error("CUDA reduction differs from exact integer sum");
  }
  for (int i = 0; i < kEntries; ++i) {
    if (host(i) != static_cast<double>(i + 1)) {
      throw std::runtime_error("CUDA transfer/kernel mismatch at index " +
                               std::to_string(i));
    }
  }
  std::cout << "CUDA sum=" << sum << " expected=" << kExpectedSum
            << " entries=" << kEntries << '\n';
  // All Views and execution instances die before the caller's ScopeGuard.
}
}  // namespace

/**
 * \brief Run the required-device runtime gate.
 * \param argc Argument count passed to Kokkos.
 * \param argv Arguments passed to Kokkos.
 * \return Zero only after correct device results and clean teardown.
 */
int main(int argc, char** argv) {
  try {
    int devices = 0;
    check_cuda(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    if (devices == 0) {
      throw std::runtime_error("GPU-required test: no visible CUDA device");
    }
    {
      const Kokkos::ScopeGuard runtime(argc, argv);
      int selected = 0;
      check_cuda(cudaGetDevice(&selected), "cudaGetDevice");
      cudaDeviceProp properties{};
      check_cuda(cudaGetDeviceProperties(&properties, selected),
                 "cudaGetDeviceProperties");
      std::cout << "visible_devices=" << devices << " selected=" << selected
                << " name=" << properties.name
                << " compute_capability=" << properties.major << '.'
                << properties.minor << '\n';
      exercise_device();
    }
    if (Kokkos::is_initialized() && !Kokkos::is_finalized()) {
      throw std::runtime_error("owned Kokkos runtime remains active");
    }
    std::cout << "PASS gpu.runtime_smoke: clean teardown\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "FAIL gpu.runtime_smoke: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
