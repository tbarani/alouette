// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceRuntime.cxx
 * \brief Backend-isolated GPU device runtime queries.
 * \author Tommaso Barani
 */
#include "core/DeviceRuntime.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#if defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_CUDA)
#include <cuda_runtime_api.h>
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_HIP)
#include <hip/hip_runtime_api.h>
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_SYCL)
#include <Kokkos_Core.hpp>
#include <sycl/sycl.hpp>

#include <vector>
#endif

namespace alouette::detail {

namespace {
#if defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_CUDA)
void requireStatus(cudaError_t status, const char* action) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
  }
}
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_HIP)
void requireStatus(hipError_t status, const char* action) {
  if (status != hipSuccess) {
    throw std::runtime_error(std::string(action) + ": " + hipGetErrorString(status));
  }
}
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_SYCL)
int g_selected_sycl_device = 0;
#endif
}  // namespace

int DeviceRuntime::deviceCount() noexcept {
#if defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_CUDA)
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) return -1;
  return count;
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_HIP)
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess) return -1;
  return count;
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_SYCL)
  try {
    return static_cast<int>(sycl::device::get_devices(sycl::info::device_type::gpu).size());
  } catch (...) {
    return -1;
  }
#elif defined(ALOUETTE_HAVE_GPU)
  return -1;
#else
  return 0;
#endif
}

int DeviceRuntime::currentDevice() {
#if defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_CUDA)
  int ordinal = -1;
  requireStatus(cudaGetDevice(&ordinal), "Device current ordinal");
  return ordinal;
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_HIP)
  int ordinal = -1;
  requireStatus(hipGetDevice(&ordinal), "Device current ordinal");
  return ordinal;
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_SYCL)
  return Kokkos::is_initialized() ? Kokkos::device_id() : g_selected_sycl_device;
#else
  throw std::invalid_argument("DeviceRuntime::currentDevice requires a supported GPU backend");
#endif
}

void DeviceRuntime::setDevice(int ordinal) {
#if defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_CUDA)
  requireStatus(cudaSetDevice(ordinal), "Device selection");
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_HIP)
  requireStatus(hipSetDevice(ordinal), "Device selection");
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_SYCL)
  const int count = deviceCount();
  if (count <= 0 || ordinal < 0 || ordinal >= count) {
    throw std::runtime_error("Device selection: SYCL GPU ordinal out of range");
  }
  g_selected_sycl_device = ordinal;
#else
  (void)ordinal;
  throw std::invalid_argument("DeviceRuntime::setDevice requires a supported GPU backend");
#endif
}

void DeviceRuntime::readUuid(int ordinal, std::array<unsigned char, 16>& uuid) {
#if defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_CUDA)
  cudaDeviceProp prop{};
  requireStatus(cudaGetDeviceProperties(&prop, ordinal), "Device properties");
  static_assert(sizeof(prop.uuid.bytes) == 16);
  std::copy_n(prop.uuid.bytes, uuid.size(), uuid.begin());
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_HIP)
  hipUUID raw{};
  requireStatus(hipDeviceGetUuid(&raw, ordinal), "Device UUID");
  static_assert(sizeof(raw.bytes) == 16);
  std::copy_n(raw.bytes, uuid.size(), uuid.begin());
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_SYCL)
  const auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
  if (ordinal < 0 || static_cast<std::size_t>(ordinal) >= devices.size()) {
    throw std::runtime_error("Device UUID: SYCL GPU ordinal out of range");
  }
#if defined(SYCL_EXT_INTEL_DEVICE_INFO) && SYCL_EXT_INTEL_DEVICE_INFO >= 2
  if (!devices[static_cast<std::size_t>(ordinal)].has(
          sycl::aspect::ext_intel_device_info_uuid)) {
    throw std::runtime_error("SYCL device does not support UUID query");
  }
  const auto raw = devices[static_cast<std::size_t>(ordinal)]
                       .get_info<sycl::ext::intel::info::device::uuid>();
  static_assert(sizeof(raw) == 16);
  std::copy_n(raw.data(), uuid.size(), uuid.begin());
#else
  (void)uuid;
  throw std::runtime_error(
      "Device UUID: sycl::ext::intel::info::device::uuid requires SYCL_EXT_INTEL_DEVICE_INFO >= 2");
#endif
#else
  (void)ordinal;
  (void)uuid;
  throw std::invalid_argument("DeviceRuntime::readUuid requires a supported GPU backend");
#endif
}

}  // namespace alouette::detail
