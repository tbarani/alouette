// SPDX-License-Identifier: BSD-3-Clause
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
inline std::mutex& fftwPlannerMutex() {
  static std::mutex mutex;
  return mutex;
}

}  // namespace alouette::fft
