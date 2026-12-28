// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file RuntimeMacros.h
 * \brief Private pre-validation index macro expander for runtime equation JSON.
 * \author Tommaso Barani
 */
#pragma once

#include <nlohmann/json.hpp>

namespace alouette::detail {

/**
 * \brief Expand `for`, `{start..end}`, and `sum(...)` macros in place before validation.
 * \param doc Mutable JSON object representing a runtime equation document.
 * \throws std::invalid_argument On malformed macro syntax, nesting, or capacity overflow.
 */
void expandDocumentMacros(nlohmann::json& doc);

}  // namespace alouette::detail
