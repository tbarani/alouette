// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file ScalarExprIdentifiers.h
 * \brief Shared private identifier validation and extraction helpers for ScalarExpr.
 * \author Tommaso Barani
 */
#pragma once

#include <cctype>
#include <cstddef>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace alouette::core {

/**
 * \brief Check whether an identifier is a reserved `ScalarExpr` built-in function.
 * \param ident Candidate identifier text.
 * \return True when `ident` matches a `ScalarExpr` built-in name.
 */
inline bool isScalarExprBuiltin(std::string_view ident) {
  static const std::set<std::string_view> kBuiltins = {
      "sin", "cos",   "tanh", "exp", "log", "sqrt", "abs", "min",
      "max", "hypot", "clamp", "h3", "h5",  "g",    "mix"};
  return kBuiltins.find(ident) != kBuiltins.end();
}

/**
 * \brief Validate that a name is a well-formed, non-reserved identifier.
 * \param name Identifier to check.
 * \param path Structured error path reported in the exception message.
 * \throws std::invalid_argument If empty, malformed, or collides with a built-in.
 */
inline void requireValidScalarIdentifier(const std::string& name,
                                         const std::string& path) {
  if (name.empty()) {
    throw std::invalid_argument(path + ": identifier must not be empty");
  }
  const unsigned char first = static_cast<unsigned char>(name[0]);
  if (!(std::isalpha(first) || name[0] == '_')) {
    throw std::invalid_argument(path + ": invalid identifier '" + name + "'");
  }
  for (std::size_t i = 1; i < name.size(); ++i) {
    const unsigned char ch = static_cast<unsigned char>(name[i]);
    if (!(std::isalnum(ch) || name[i] == '_')) {
      throw std::invalid_argument(path + ": invalid identifier '" + name + "'");
    }
  }
  if (isScalarExprBuiltin(name)) {
    throw std::invalid_argument(path + ": identifier '" + name +
                                "' collides with a ScalarExpr built-in");
  }
}

/**
 * \brief Extract distinct non-builtin identifiers from a scalar formula in order.
 * \param expr                          Formula text to scan.
 * \param skip_builtins_only_when_called When true, skip built-in names only when
 *                                       followed by optional whitespace and `'('`.
 * \return Ordered vector of unique identifier names.
 */
inline std::vector<std::string> extractScalarIdentifiers(
    const std::string& expr, bool skip_builtins_only_when_called = false) {
  std::vector<std::string> ids;
  std::set<std::string> seen;
  const std::size_t n = expr.size();
  std::size_t i = 0;
  while (i < n) {
    const unsigned char ch = static_cast<unsigned char>(expr[i]);
    if (std::isdigit(ch) ||
        (expr[i] == '.' && i + 1 < n &&
         std::isdigit(static_cast<unsigned char>(expr[i + 1])))) {
      while (i < n &&
             (std::isdigit(static_cast<unsigned char>(expr[i])) ||
              expr[i] == '.')) {
        ++i;
      }
      if (i < n && (expr[i] == 'e' || expr[i] == 'E')) {
        ++i;
        if (i < n && (expr[i] == '+' || expr[i] == '-')) {
          ++i;
        }
        while (i < n && std::isdigit(static_cast<unsigned char>(expr[i]))) {
          ++i;
        }
      }
      continue;
    }
    if (std::isalpha(ch) || expr[i] == '_') {
      const std::size_t start = i;
      ++i;
      while (i < n && (std::isalnum(static_cast<unsigned char>(expr[i])) ||
                       expr[i] == '_')) {
        ++i;
      }
      std::string ident = expr.substr(start, i - start);
      if (isScalarExprBuiltin(ident)) {
        if (!skip_builtins_only_when_called) {
          continue;
        }
        std::size_t j = i;
        while (j < n && std::isspace(static_cast<unsigned char>(expr[j]))) {
          ++j;
        }
        if (j < n && expr[j] == '(') {
          continue;
        }
      }
      if (seen.insert(ident).second) {
        ids.push_back(std::move(ident));
      }
      continue;
    }
    ++i;
  }
  return ids;
}

}  // namespace alouette::core
