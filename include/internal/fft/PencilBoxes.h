// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file PencilBoxes.h
 * \brief Common Host and CUDA external heFFTe pencil layout.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/fft/FftBackend.h"

#if defined(__NVCC__) && !defined(HEFFTE_BACKEND_STOCK_FFT_H)
#define HEFFTE_BACKEND_STOCK_FFT_H
#include <heffte_r2r_executor.h>
#endif
#include <heffte.h>

#include <utility>

namespace alouette::detail {
/**
 * \brief Compute this rank's checked real and spectral boxes without building a plan.
 * \param kind FFT representation.
 * \param shape Global grid dimensions.
 * \param comm Opaque MPI communicator.
 * \return Inbox and outbox, both x-fastest and with equal origins.
 */
std::pair<heffte::box3d<int>, heffte::box3d<int>>
pencilBoxes(FftKind kind, std::array<int, 3> shape, void* comm);
}
