// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceRuntime.cxx
 * \brief Backend-isolated GPU device runtime queries.
 * \author Tommaso Barani
 */
#include "DeviceRuntime.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#if defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_CUDA)
#include <cuda_runtime_api.h>
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_HIP)
#include <hip/hip_runtime_api.h>
#endif

namespace alouette::detail {

namespace {
#if defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_CUDA)
void require_status(cudaError_t status, const char* action) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
  }
}
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_HIP)
void require_status(hipError_t status, const char* action) {
  if (status != hipSuccess) {
    throw std::runtime_error(std::string(action) + ": " + hipGetErrorString(status));
  }
}
#endif
}  // namespace

int DeviceRuntime::device_count() noexcept {
#if defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_CUDA)
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) return -1;
  return count;
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_HIP)
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess) return -1;
  return count;
#elif defined(ALOUETTE_HAVE_GPU)
  return -1;
#else
  return 0;
#endif
}

int DeviceRuntime::current_device() {
#if defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_CUDA)
  int ordinal = -1;
  require_status(cudaGetDevice(&ordinal), "Device current ordinal");
  return ordinal;
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_HIP)
  int ordinal = -1;
  require_status(hipGetDevice(&ordinal), "Device current ordinal");
  return ordinal;
#else
  throw std::invalid_argument("DeviceRuntime::current_device requires a supported GPU backend");
#endif
}

void DeviceRuntime::set_device(int ordinal) {
#if defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_CUDA)
  require_status(cudaSetDevice(ordinal), "Device selection");
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_HIP)
  require_status(hipSetDevice(ordinal), "Device selection");
#else
  (void)ordinal;
  throw std::invalid_argument("DeviceRuntime::set_device requires a supported GPU backend");
#endif
}

void DeviceRuntime::read_uuid(int ordinal, std::array<unsigned char, 16>& uuid) {
#if defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_CUDA)
  cudaDeviceProp prop{};
  require_status(cudaGetDeviceProperties(&prop, ordinal), "Device properties");
  static_assert(sizeof(prop.uuid.bytes) == 16);
  std::copy_n(prop.uuid.bytes, uuid.size(), uuid.begin());
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_HIP)
  hipUUID raw{};
  require_status(hipDeviceGetUuid(&raw, ordinal), "Device UUID");
  static_assert(sizeof(raw.bytes) == 16);
  std::copy_n(raw.bytes, uuid.size(), uuid.begin());
#else
  (void)ordinal;
  (void)uuid;
  throw std::invalid_argument("DeviceRuntime::read_uuid requires a supported GPU backend");
#endif
}

}  // namespace alouette::detail
