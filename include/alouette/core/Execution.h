// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Execution.h
 * \brief Backend-independent execution selection.
 * \author Tommaso Barani
 */
#pragma once

namespace alouette {

/// Execution is selected separately from transform representation.
enum class ExecutionKind {
  Host,  ///< Existing CPU execution.
  Cuda,  ///< Explicit device execution; rejected by unsupported services.
};

}  // namespace alouette
