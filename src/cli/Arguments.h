// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Arguments.h
 * \brief Shared whole-token numeric parsing for simulation commands.
 * \author Tommaso Barani
 */
#pragma once
#include <string>

namespace alouette::cli {
/** \brief Consume a required option value, never another long option.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \param index Current option index, advanced to its value on success.
 * \param flag Option name for diagnostics.
 * \return The value token.
 */
std::string next_value(int argc, char** argv, int& index, const char* flag);
/** \brief Parse a non-negative decimal long without whitespace/sign/trailing data.
 * \param text Value token.
 * \param flag Option name for diagnostics.
 * \return The representable value; throws invalid_argument on refusal.
 */
long nonnegative_long(const std::string& text, const char* flag);
/** \brief Parse a strictly positive decimal int.
 * \param text Value token.
 * \param flag Option name for diagnostics.
 * \return The representable value; throws invalid_argument on refusal.
 */
int positive_int(const std::string& text, const char* flag);
/** \brief Parse an unsigned seed without narrowing or wrapping.
 * \param text Value token.
 * \param flag Option name for diagnostics.
 * \return The representable unsigned value; throws invalid_argument on refusal.
 */
unsigned unsigned_seed(const std::string& text, const char* flag);
/** \brief Parse a positive finite decimal/scientific double, locale independently.
 * \param text Value token.
 * \param flag Option name for diagnostics.
 * \return The representable value; throws invalid_argument on refusal.
 */
double positive_double(const std::string& text, const char* flag);
}  // namespace alouette::cli
