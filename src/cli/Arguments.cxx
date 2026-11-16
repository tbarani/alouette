// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Arguments.cxx
 * \brief Strict range-checked CLI values with named-option errors.
 * \author Tommaso Barani
 */
#include "Arguments.h"

#include <charconv>
#include <cmath>
#include <stdexcept>
#include <system_error>

namespace alouette::cli {
namespace {
template<class T>
T integer(const std::string& text, const char* flag, bool positive) {
  bool digits = !text.empty();
  for (const char c : text) digits = digits && c >= '0' && c <= '9';
  T value{};
  const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
  if (!digits || result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
      (positive && value == 0)) {
    throw std::invalid_argument(std::string(flag) + ": expected an integer (representable " +
        (positive ? "positive" : "non-negative") + " decimal value), got '" + text + "'");
  }
  return value;
}
}  // namespace

std::string next_value(int argc, char** argv, int& index, const char* flag) {
  if (index + 1 >= argc || std::string(argv[index + 1]).starts_with("--")) {
    throw std::invalid_argument(std::string("missing value for ") + flag);
  }
  return argv[++index];
}
long nonnegative_long(const std::string& text, const char* flag) {
  return integer<long>(text, flag, false);
}
int positive_int(const std::string& text, const char* flag) {
  return integer<int>(text, flag, true);
}
unsigned unsigned_seed(const std::string& text, const char* flag) {
  return integer<unsigned>(text, flag, false);
}
double positive_double(const std::string& text, const char* flag) {
  double value{};
  const auto result = std::from_chars(text.data(), text.data() + text.size(), value,
                                      std::chars_format::general);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
      !std::isfinite(value) || value <= 0.0) {
    throw std::invalid_argument(std::string(flag) +
        ": expected a positive finite decimal number, got '" + text + "'");
  }
  return value;
}
}  // namespace alouette::cli
