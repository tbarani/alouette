// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file StateFieldPreflight.h
 * \brief Local access preflight without copying or staging FieldState storage.
 * \author Tommaso Barani
 */
#pragma once

#include "../core/FieldAccess.h"

namespace alouette::detail {

/**
 * \brief Verify a state field is live, unleased, and matches the expected residency.
 * \param field Field to inspect.
 * \param residency Residency required by its state owner.
 */
inline void preflightStateField(const Field<double>& field, FieldResidency residency) {
#ifdef ALOUETTE_HAVE_GPU
  if (residency == FieldResidency::Device) {
    FieldAccess::check<DeviceExec>(field);
    return;
  }
#else
  (void)residency;
#endif
  FieldAccess::check<HostExec>(field);
}

}  // namespace alouette::detail
