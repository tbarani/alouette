// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CellFft.cxx
 * \brief Construct the unified FieldFft for periodic homogenization.
 * \author Tommaso Barani
 */
#include "CellFft.h"

namespace alouette::detail {

CellFft::CellFft(FftKind kind, std::array<int, 3> shape, void* comm,
                 ExecutionKind execution, DeviceTransport transport)
    : fft_(kind, shape, comm, execution, transport) {}

}  // namespace alouette::detail
