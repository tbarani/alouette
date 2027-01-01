// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file RuntimeMacros.cxx
 * \brief Pre-validation index macro expander for runtime equation JSON.
 * \author Tommaso Barani
 */

#include "equations/RuntimeMacros.h"

#include "core/ScalarExprIdentifiers.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Runtime.h"

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace alouette::detail {
namespace {

using nlohmann::json;

static_assert(kMaxMacroIndex <= std::numeric_limits<std::int64_t>::max() / 4,
              "kMaxMacroIndex must leave headroom for range-count arithmetic");

[[noreturn]] void fail(const std::string& path, const std::string& message) {
  throw std::invalid_argument(path + ": " + message);
}

bool isIdentChar(unsigned char ch) noexcept {
  return std::isalnum(ch) || ch == '_';
}

std::int64_t parseIndexBound(const std::string& text, const std::string& path,
                             const std::string& what) {
  if (text.empty()) {
    fail(path, what + " must be non-negative integers");
  }
  std::int64_t acc = 0;
  for (unsigned char ch : text) {
    if (!std::isdigit(ch)) {
      fail(path, what + " must be non-negative integers");
    }
    const std::int64_t digit = ch - '0';
    if (acc > (kMaxMacroIndex - digit) / 10) {
      fail(path, what + " exceed the maximum index value " +
                     std::to_string(kMaxMacroIndex));
    }
    acc = acc * 10 + digit;
  }
  return acc;
}

std::int64_t jsonIndexBound(const json& node, const std::string& path) {
  if (node.is_number_unsigned()) {
    const std::uint64_t raw = node.get<std::uint64_t>();
    if (raw > static_cast<std::uint64_t>(kMaxMacroIndex)) {
      fail(path, "index bound exceeds the maximum index value " +
                     std::to_string(kMaxMacroIndex));
    }
    return static_cast<std::int64_t>(raw);
  }
  if (node.is_number_integer()) {
    const std::int64_t raw = node.get<std::int64_t>();
    if (raw < 0) {
      fail(path, "bounds must be non-negative");
    }
    if (raw > kMaxMacroIndex) {
      fail(path, "index bound exceeds the maximum index value " +
                     std::to_string(kMaxMacroIndex));
    }
    return raw;
  }
  fail(path, "bounds must be a 2-element integer array [start, end]");
}

std::string replaceAll(std::string text, const std::string& from,
                       const std::string& to) {
  if (from.empty()) {
    return text;
  }
  std::size_t pos = 0;
  while ((pos = text.find(from, pos)) != std::string::npos) {
    text.replace(pos, from.size(), to);
    pos += to.size();
  }
  return text;
}

void substitutePlaceholder(json& node, const std::string& placeholder,
                           const std::string& replacement) {
  if (node.is_string()) {
    node = replaceAll(node.get<std::string>(), placeholder, replacement);
  } else if (node.is_array()) {
    for (auto& item : node) {
      substitutePlaceholder(item, placeholder, replacement);
    }
  } else if (node.is_object()) {
    for (auto& item : node.items()) {
      substitutePlaceholder(item.value(), placeholder, replacement);
    }
  }
}

void expandStringRangeList(json& list, std::size_t max_items,
                           const std::string& path) {
  if (!list.is_array()) {
    return;
  }
  json expanded = json::array();
  for (std::size_t i = 0; i < list.size(); ++i) {
    const std::string item_path = path + "[" + std::to_string(i) + "]";
    if (!list[i].is_string()) {
      expanded.push_back(list[i]);
      continue;
    }
    const std::string token = list[i].get<std::string>();
    const std::size_t lb = token.find('{');
    const std::size_t rb = token.find('}');
    if (lb == std::string::npos && rb == std::string::npos) {
      expanded.push_back(token);
      continue;
    }
    if (lb == std::string::npos || rb == std::string::npos || rb <= lb ||
        token.find('{', lb + 1) != std::string::npos ||
        token.find('}', rb + 1) != std::string::npos) {
      fail(item_path, "malformed range shorthand '" + token +
                          "' (expected prefix{start..end}suffix)");
    }
    const std::string inside = token.substr(lb + 1, rb - lb - 1);
    const std::size_t dots = inside.find("..");
    if (dots == std::string::npos ||
        inside.find("..", dots + 2) != std::string::npos) {
      fail(item_path, "malformed range shorthand '" + token +
                          "' (expected start..end)");
    }
    const std::string what = "range bounds in '" + token + "'";
    const std::int64_t start =
        parseIndexBound(inside.substr(0, dots), item_path, what);
    const std::int64_t end =
        parseIndexBound(inside.substr(dots + 2), item_path, what);
    if (start > end) {
      fail(item_path, "range start exceeds end in '" + token + "'");
    }
    const std::int64_t count = end - start + 1;
    if (count > static_cast<std::int64_t>(max_items) ||
        expanded.size() + static_cast<std::size_t>(count) > max_items) {
      fail(item_path,
           "expanded range exceeds capacity (" + std::to_string(max_items) +
               ")");
    }
    const std::string prefix = token.substr(0, lb);
    const std::string suffix = token.substr(rb + 1);
    for (std::int64_t k = start; k <= end; ++k) {
      expanded.push_back(prefix + std::to_string(k) + suffix);
    }
  }
  list = std::move(expanded);
}

std::string trimAscii(const std::string& s) {
  std::size_t a = 0;
  std::size_t b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) {
    ++a;
  }
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
    --b;
  }
  return s.substr(a, b - a);
}

std::string expandSumMacros(std::string expr, const std::string& path) {
  constexpr int kMaxExpansions = 16;
  int expansions = 0;
  std::size_t search = 0;
  while (search < expr.size()) {
    const std::size_t pos = expr.find("sum(", search);
    if (pos == std::string::npos) {
      break;
    }
    if (pos > 0 && isIdentChar(static_cast<unsigned char>(expr[pos - 1]))) {
      search = pos + 4;
      continue;
    }
    if (++expansions > kMaxExpansions) {
      fail(path, "expression exceeds maximum sum(...) expansion count");
    }
    const std::size_t start_args = pos + 4;
    int depth = 1;
    std::size_t close = start_args;
    for (; close < expr.size(); ++close) {
      if (expr[close] == '(') {
        ++depth;
      } else if (expr[close] == ')') {
        --depth;
        if (depth == 0) {
          break;
        }
      }
    }
    if (depth != 0 || close >= expr.size()) {
      fail(path, "unbalanced parentheses in sum(...) macro");
    }
    const std::string inner = expr.substr(start_args, close - start_args);
    std::size_t scan = 0;
    while ((scan = inner.find("sum(", scan)) != std::string::npos) {
      if (scan == 0 ||
          !isIdentChar(static_cast<unsigned char>(inner[scan - 1]))) {
        fail(path, "nested sum(...) macros are not supported");
      }
      scan += 4;
    }
    const std::size_t colon = inner.find(':');
    if (colon == std::string::npos) {
      fail(path,
           "sum(...) macro requires ':' separating range header and body");
    }
    const std::string header = trimAscii(inner.substr(0, colon));
    const std::string body = trimAscii(inner.substr(colon + 1));
    if (body.empty()) {
      fail(path, "sum(...) macro body must not be empty");
    }
    const std::size_t eq = header.find('=');
    if (eq == std::string::npos) {
      fail(path, "sum(...) header must have form 'var=start..end'");
    }
    const std::string var = trimAscii(header.substr(0, eq));
    core::requireValidScalarIdentifier(var, path + ".sum");
    const std::string range = trimAscii(header.substr(eq + 1));
    const std::size_t dots = range.find("..");
    if (dots == std::string::npos ||
        range.find("..", dots + 2) != std::string::npos) {
      fail(path, "sum(...) range must have form 'start..end'");
    }
    const std::int64_t lo = parseIndexBound(
        trimAscii(range.substr(0, dots)), path, "sum(...) range bounds");
    const std::int64_t hi = parseIndexBound(
        trimAscii(range.substr(dots + 2)), path, "sum(...) range bounds");
    if (lo > hi) {
      fail(path, "sum(...) range start exceeds end");
    }
    if (hi - lo + 1 > static_cast<std::int64_t>(kMaxEquationFields)) {
      fail(path, "sum(...) range exceeds maximum capacity (" +
                     std::to_string(kMaxEquationFields) + ")");
    }
    const std::string placeholder = "{" + var + "}";
    std::string replacement = "(";
    for (std::int64_t k = lo; k <= hi; ++k) {
      if (k > lo) {
        replacement += " + ";
      }
      replacement += "(" + replaceAll(body, placeholder, std::to_string(k)) + ")";
    }
    replacement += ")";
    expr.replace(pos, close - pos + 1, replacement);
    search = pos + replacement.size();
  }
  return expr;
}

void expandForArray(json& arr, const char* arr_name, std::size_t max_items) {
  if (!arr.is_array()) {
    return;
  }
  json expanded = json::array();
  for (std::size_t i = 0; i < arr.size(); ++i) {
    const std::string path =
        std::string(arr_name) + "[" + std::to_string(i) + "]";
    const json& entry = arr[i];
    if (!entry.is_object()) {
      expanded.push_back(entry);
      continue;
    }
    const auto fit = entry.find("for");
    if (fit == entry.end()) {
      expanded.push_back(entry);
      continue;
    }
    const std::string for_path = path + ".for";
    if (!fit->is_object() || fit->size() != 1) {
      fail(for_path, "must be an object with exactly one index variable");
    }
    const auto spec_it = fit->begin();
    const std::string var = spec_it.key();
    core::requireValidScalarIdentifier(var, for_path);
    const json& bounds = spec_it.value();
    if (!bounds.is_array() || bounds.size() != 2) {
      fail(for_path, "bounds must be a 2-element integer array [start, end]");
    }
    const std::int64_t start = jsonIndexBound(bounds[0], for_path);
    const std::int64_t end = jsonIndexBound(bounds[1], for_path);
    if (start > end) {
      fail(for_path, "range start exceeds end");
    }
    const std::int64_t count = end - start + 1;
    if (count > static_cast<std::int64_t>(max_items) ||
        expanded.size() + static_cast<std::size_t>(count) > max_items) {
      fail(arr_name, "exceeds maximum field capacity (" +
                         std::to_string(max_items) + ")");
    }
    json tmpl = entry;
    tmpl.erase("for");
    const std::string placeholder = "{" + var + "}";
    for (std::int64_t k = start; k <= end; ++k) {
      json copy = tmpl;
      substitutePlaceholder(copy, placeholder, std::to_string(k));
      expanded.push_back(std::move(copy));
    }
  }
  arr = std::move(expanded);
}

}  // namespace

/**
 * \brief Expand declarative loop macros in `fields`, `equations`, and `bulkLaws`.
 * \param doc Parsed equation-system JSON document updated in place.
 */
void expandDocumentMacros(json& doc) {
  if (auto it = doc.find("fields"); it != doc.end()) {
    expandForArray(*it, "fields", static_cast<std::size_t>(kMaxEquationFields));
  }
  if (auto it = doc.find("equations"); it != doc.end()) {
    expandForArray(*it, "equations",
                   static_cast<std::size_t>(kMaxEquationFields));
  }
  if (auto it = doc.find("bulkLaws"); it != doc.end() && it->is_array()) {
    for (std::size_t i = 0; i < it->size(); ++i) {
      auto& law = (*it)[i];
      if (law.is_object()) {
        if (auto fit = law.find("fields"); fit != law.end()) {
          expandStringRangeList(*fit,
                                static_cast<std::size_t>(kMaxBulkLawFields),
                                "bulkLaws[" + std::to_string(i) + "].fields");
        }
      }
    }
  }
  if (auto it = doc.find("derived"); it != doc.end() && it->is_object()) {
    for (auto& item : it->items()) {
      if (item.value().is_object()) {
        if (auto eit = item.value().find("expr");
            eit != item.value().end() && eit->is_string()) {
          *eit = expandSumMacros(eit->get<std::string>(),
                                 "derived['" + item.key() + "'].expr");
        }
      }
    }
  }
  if (auto it = doc.find("equations"); it != doc.end() && it->is_array()) {
    for (std::size_t i = 0; i < it->size(); ++i) {
      auto& eq = (*it)[i];
      if (!eq.is_object()) {
        continue;
      }
      auto rit = eq.find("rhs");
      if (rit == eq.end() || !rit->is_array()) {
        continue;
      }
      for (std::size_t j = 0; j < rit->size(); ++j) {
        auto& term = (*rit)[j];
        if (!term.is_object()) {
          continue;
        }
        const std::string tpath = "equations[" + std::to_string(i) + "].rhs[" +
                                  std::to_string(j) + "]";
        if (auto eit = term.find("expr");
            eit != term.end() && eit->is_string()) {
          *eit = expandSumMacros(eit->get<std::string>(), tpath + ".expr");
        }
        if (auto dit = term.find("deps"); dit != term.end()) {
          expandStringRangeList(
              *dit, static_cast<std::size_t>(kMaxEquationExprVars),
              tpath + ".deps");
        }
        if (auto bit = term.find("bulkLaw");
            bit != term.end() && bit->is_object()) {
          if (auto fit = bit->find("fields"); fit != bit->end()) {
            expandStringRangeList(*fit,
                                  static_cast<std::size_t>(kMaxBulkLawFields),
                                  tpath + ".bulkLaw.fields");
          }
        }
      }
    }
  }
}

}  // namespace alouette::detail
