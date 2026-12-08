// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CudaPoreConstitutive.h
 * \brief Forwarding header aliasing the unified `PoreConstitutive` algebra as
 *        `CudaPoreConstitutive`.
 * \author Tommaso Barani
 */
#pragma once

#include "PoreConstitutive.h"

namespace alouette::detail {

/// Backward-compatible alias for the unified Host/CUDA constitutive algebra.
using CudaPoreConstitutive = PoreConstitutive;

}  // namespace alouette::detail
