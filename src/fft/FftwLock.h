// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file FftwLock.h
 * \brief Process-wide mutex serializing non-thread-safe FFTW plan creation and destruction.
 * \author Tommaso Barani
 */
#pragma once

#include <mutex>

namespace alouette::fft {

/**
 * \brief Return the process-wide mutex guarding FFTW planner calls.
 * \return Reference to the singleton planner mutex.
 */
inline std::mutex& fftw_planner_mutex() {
  static std::mutex mutex;
  return mutex;
}

}  // namespace alouette::fft
