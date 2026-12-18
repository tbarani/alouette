// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_gpu_runtime_smoke.cxx
 * \brief Qualify GPU kernels, transfers and scoped Kokkos teardown.
 * \author Tommaso Barani
 */
#include <Kokkos_Core.hpp>

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
using DeviceExec = Kokkos::DefaultExecutionSpace;
using DeviceMem = DeviceExec::memory_space;
static_assert(!std::is_same_v<DeviceExec, Kokkos::DefaultHostExecutionSpace>,
              "test_gpu_runtime_smoke requires a GPU DefaultExecutionSpace");

constexpr int kEntries = 4096;
constexpr double kExpectedSum =
    static_cast<double>(kEntries) * (kEntries + 1) / 2;

void exercise_device() {
  const DeviceExec execution;
  Kokkos::View<double*, DeviceMem> values("gpu.runtime_smoke", kEntries);
  auto host = Kokkos::create_mirror_view(values);
  for (int i = 0; i < kEntries; ++i) {
    host(i) = static_cast<double>(i);
  }
  Kokkos::deep_copy(execution, values, host);
  Kokkos::parallel_for(
      "gpu.runtime_smoke.increment",
      Kokkos::RangePolicy<DeviceExec>(execution, 0, kEntries),
      KOKKOS_LAMBDA(const int i) { values(i) += 1.0; });
  double sum = 0.0;
  Kokkos::parallel_reduce(
      "gpu.runtime_smoke.sum",
      Kokkos::RangePolicy<DeviceExec>(execution, 0, kEntries),
      KOKKOS_LAMBDA(const int i, double& local) { local += values(i); }, sum);
  Kokkos::deep_copy(execution, host, values);
  execution.fence("gpu.runtime_smoke.completed");

  if (sum != kExpectedSum) {
    throw std::runtime_error("GPU reduction differs from exact integer sum");
  }
  for (int i = 0; i < kEntries; ++i) {
    if (host(i) != static_cast<double>(i + 1)) {
      throw std::runtime_error("GPU transfer/kernel mismatch at index " +
                               std::to_string(i));
    }
  }
  std::cout << "GPU sum=" << sum << " expected=" << kExpectedSum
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
    {
      const Kokkos::ScopeGuard runtime(argc, argv);
      const int devices = Kokkos::num_devices();
      if (devices <= 0) {
        throw std::runtime_error("GPU-required test: no visible GPU device");
      }
      const int selected = Kokkos::device_id();
      std::cout << "visible_devices=" << devices << " selected=" << selected
                << " execution_space=" << DeviceExec().name() << '\n';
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
