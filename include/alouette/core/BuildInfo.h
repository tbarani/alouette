// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BuildInfo.h
 * \brief Build-time provenance without runtime source-tree dependencies.
 * \author Tommaso Barani
 */
#pragma once

#include <string>

namespace alouette {
/** \brief Query embedded provenance without initializing MPI/Kokkos.
 * \return Versioned JSON; the Git snapshot is not a binary digest.
 */
std::string build_info_json();
}  // namespace alouette
