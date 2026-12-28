// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file VoxelText.h
 * \brief Shared private text-parsing helpers and constants for voxel I/O.
 * \author Tommaso Barani
 */
#pragma once

#include <charconv>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette::voxel::detail {

/// Number of spatial axes in STRUCTURED_POINTS voxel files.
constexpr int kAxes = 3;

/// Largest phase identifier representable in `unsigned_short` payloads.
constexpr long long kMaxPhaseId =
    static_cast<long long>(std::numeric_limits<std::uint16_t>::max());

/**
 * \brief Split a text line into whitespace-separated tokens.
 * \param line Input line text.
 * \return Ordered list of non-empty tokens.
 */
inline std::vector<std::string> tokenize(const std::string& line) {
  std::istringstream stream(line);
  std::vector<std::string> tokens;
  std::string token;
  while (stream >> token) {
    tokens.push_back(token);
  }
  return tokens;
}

/**
 * \brief Parse an entire token strictly as a base-10 integer.
 * \param token Input token text.
 * \param where Diagnostic context string for error messages.
 * \return Parsed 64-bit signed integer.
 * \throws std::runtime_error If parsing fails or leaves trailing characters.
 */
inline long long parseInteger(const std::string& token,
                              const std::string& where) {
  long long value = 0;
  const char* first = token.data();
  const char* last = first + token.size();
  const std::from_chars_result result = std::from_chars(first, last, value);
  if (result.ec != std::errc() || result.ptr != last) {
    throw std::runtime_error(where + ": expected an integer, got '" + token +
                             "'");
  }
  return value;
}

/**
 * \brief Parse an entire token strictly as a floating-point number.
 * \param token Input token text.
 * \param where Diagnostic context string for error messages.
 * \return Parsed double value.
 * \throws std::runtime_error If parsing fails or leaves trailing characters.
 */
inline double parseReal(const std::string& token, const std::string& where) {
  double value = 0.0;
  const char* first = token.data();
  const char* last = first + token.size();
  const std::from_chars_result result = std::from_chars(first, last, value);
  if (result.ec != std::errc() || result.ptr != last) {
    throw std::runtime_error(where + ": expected a number, got '" + token +
                             "'");
  }
  return value;
}

}  // namespace alouette::voxel::detail
