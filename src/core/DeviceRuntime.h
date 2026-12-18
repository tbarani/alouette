// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceRuntime.h
 * \brief Thin backend-isolated shim for GPU device enumeration, selection, and UUIDs.
 * \author Tommaso Barani
 */
#pragma once

#include <array>

namespace alouette::detail {

/// Backend-isolated device runtime queries (CUDA today; HIP/SYCL-extensible).
struct DeviceRuntime {
  /// \return Visible device count, 0 without GPU support, or -1 on query failure.
  static int device_count() noexcept;

  /// \return Currently selected device ordinal on this process.
  static int current_device();

  /// \brief Select device ordinal for this process.
  /// \param ordinal Zero-based ordinal among visible devices.
  static void set_device(int ordinal);

  /// \brief Read the 16-byte physical UUID for the given visible device ordinal.
  /// \param ordinal Zero-based ordinal among visible devices.
  /// \param uuid    Destination 16-byte UUID array.
  static void read_uuid(int ordinal, std::array<unsigned char, 16>& uuid);
};

}  // namespace alouette::detail
