// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file gpu_field_benchmark.cxx
 * \brief Compare FP64 host/CUDA field kernels with and without transfer costs.
 * \author Tommaso Barani
 */
#include <Kokkos_Core.hpp>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
constexpr int kTrials = 7;
constexpr double kA = 1.25;
constexpr double kB = 0.75;
using Clock = std::chrono::steady_clock;

template <class Execution, class View>
void apply(const Execution& execution, const View& x, const View& z,
           const View& y) {
  Kokkos::parallel_for(
      "field_axpby",
      Kokkos::RangePolicy<Execution>(execution, 0, x.extent_int(0)),
      KOKKOS_LAMBDA(const int i) { y(i) = kA * x(i) + kB * z(i); });
}

template <class Execution, class Work>
double measure(const Execution& execution, const int repetitions,
               const Work& work) {
  execution.fence();
  const auto start = Clock::now();
  for (int i = 0; i < repetitions; ++i) work();
  execution.fence();
  return std::chrono::duration<double>(Clock::now() - start).count() /
         repetitions;
}

void run(const int entries) {
  const Kokkos::DefaultHostExecutionSpace host_execution;
  const Kokkos::Cuda device_execution;
  Kokkos::View<double*, Kokkos::HostSpace> x("host.x", entries);
  Kokkos::View<double*, Kokkos::HostSpace> z("host.z", entries);
  Kokkos::View<double*, Kokkos::HostSpace> y("host.y", entries);
  Kokkos::View<double*, Kokkos::HostSpace> returned("host.returned", entries);
  Kokkos::View<double*, Kokkos::CudaSpace> dx("cuda.x", entries);
  Kokkos::View<double*, Kokkos::CudaSpace> dz("cuda.z", entries);
  Kokkos::View<double*, Kokkos::CudaSpace> dy("cuda.y", entries);
  Kokkos::parallel_for(
      "initialize",
      Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(
          host_execution, 0, entries),
      KOKKOS_LAMBDA(const int i) {
        x(i) = static_cast<double>(i % 97) / 128.0;
        z(i) = static_cast<double>(i % 31) / 64.0;
      });
  host_execution.fence();
  Kokkos::deep_copy(device_execution, dx, x);
  Kokkos::deep_copy(device_execution, dz, z);

  const auto cpu = [&] { apply(host_execution, x, z, y); };
  const auto gpu = [&] { apply(device_execution, dx, dz, dy); };
  const auto transferred = [&] {
    // Pageable host memory, explicit synchronization. This is deliberately
    // charged on every operation, unlike the device-resident path.
    Kokkos::deep_copy(device_execution, dx, x);
    Kokkos::deep_copy(device_execution, dz, z);
    gpu();
    Kokkos::deep_copy(device_execution, returned, dy);
    device_execution.fence();
  };
  for (int i = 0; i < 5; ++i) { cpu(); gpu(); }
  host_execution.fence();
  device_execution.fence();
  transferred();

  const int repetitions = entries < 1048576 ? 1000 : 20;
  std::array<double, kTrials> host_times{}, device_times{}, transfer_times{};
  for (int trial = 0; trial < kTrials; ++trial) {
    // Alternate order to reduce systematic warm-up/thermal ordering bias.
    if (trial % 2 == 0) {
      host_times[trial] = measure(host_execution, repetitions, cpu);
      device_times[trial] = measure(device_execution, repetitions, gpu);
    } else {
      device_times[trial] = measure(device_execution, repetitions, gpu);
      host_times[trial] = measure(host_execution, repetitions, cpu);
    }
    transfer_times[trial] = measure(device_execution, repetitions, transferred);
  }
  for (int i = 0; i < entries; ++i) {
    const double expected = kA * x(i) + kB * z(i);
    if (y(i) != expected || returned(i) != expected)
      throw std::runtime_error("field benchmark mismatch at " + std::to_string(i));
  }
  std::sort(host_times.begin(), host_times.end());
  std::sort(device_times.begin(), device_times.end());
  std::sort(transfer_times.begin(), transfer_times.end());
  constexpr int kMedian = kTrials / 2;
  const double host = host_times[kMedian];
  const double device = device_times[kMedian];
  const double transfer = transfer_times[kMedian];
  constexpr double kMilliseconds = 1000.0;
  std::cout << entries << ',' << host * kMilliseconds << ','
            << device * kMilliseconds << ',' << transfer * kMilliseconds << ','
            << host / device << ',' << host / transfer << ','
            << host_times.front() * kMilliseconds << ','
            << host_times.back() * kMilliseconds << ','
            << device_times.front() * kMilliseconds << ','
            << device_times.back() * kMilliseconds << ','
            << transfer_times.front() * kMilliseconds << ','
            << transfer_times.back() * kMilliseconds << '\n';
}
}  // namespace

/**
 * \brief Measure identical host/device field operations.
 * \param argc Argument count passed to Kokkos.
 * \param argv Arguments passed to Kokkos.
 * \return Zero when all timing cases finish with correct results.
 */
int main(int argc, char** argv) {
  try {
    const Kokkos::ScopeGuard runtime(argc, argv);
    int selected = 0;
    auto status = cudaGetDevice(&selected);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    cudaDeviceProp properties{};
    status = cudaGetDeviceProperties(&properties, selected);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    std::cout << "# FP64 y=1.25*x+0.75*z; NOT solver timing\n"
              << "# GPU=" << properties.name
              << " host_threads=" << Kokkos::DefaultHostExecutionSpace().concurrency()
              << " trials=" << kTrials << '\n'
              << "entries,cpu_ms,gpu_resident_ms,gpu_with_copies_ms,"
                 "resident_speedup,with_copies_speedup,cpu_min_ms,cpu_max_ms,"
                 "gpu_min_ms,gpu_max_ms,copies_min_ms,copies_max_ms\n"
              << std::setprecision(8);
    for (const int entries : {4096, 1048576, 16777216}) run(entries);
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
