// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Parameters.cxx
 * \brief Implementation of alouette::Parameters.
 * \author Tommaso Barani
 */
#include "alouette/core/Parameters.h"
#include "alouette/core/Collective.h"
#include "MpiComm.h"

#include <mpi.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace alouette {
namespace {

constexpr const char* kMatrixTag = "__matrix__";
constexpr const char* kMatrixRows = "rows";
constexpr const char* kMatrixCols = "cols";
constexpr const char* kMatrixValues = "values";
constexpr std::size_t kMatrixFieldCount = 4;

std::string format_double(double value) {
  std::ostringstream out;
  out << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
  return out.str();
}

double canonical_double(double value, const std::string& context) {
  if (!std::isfinite(value)) {
    throw std::invalid_argument(context + ": non-finite value (" +
                                format_double(value) + ")");
  }
  return (value == 0.0) ? 0.0 : value;
}

std::size_t checked_matrix_size(const MatrixParam& matrix,
                                const std::string& context) {
  if (matrix.rows < 0 || matrix.cols < 0) {
    throw std::invalid_argument(context + ": negative matrix dimensions (" +
                                std::to_string(matrix.rows) + "x" +
                                std::to_string(matrix.cols) + ")");
  }
  const auto rows = static_cast<std::size_t>(matrix.rows);
  const auto cols = static_cast<std::size_t>(matrix.cols);
  if (rows > 0 && cols > std::numeric_limits<std::size_t>::max() / rows) {
    throw std::invalid_argument(context + ": matrix dimensions overflow (" +
                                std::to_string(matrix.rows) + "x" +
                                std::to_string(matrix.cols) + ")");
  }
  const std::size_t expected = rows * cols;
  if (matrix.values.size() != expected) {
    throw std::invalid_argument(
        context + ": expected " + std::to_string(expected) + " values for " +
        std::to_string(matrix.rows) + "x" + std::to_string(matrix.cols) +
        " matrix, got " + std::to_string(matrix.values.size()));
  }
  return expected;
}

std::string_view trim_ascii(std::string_view text) {
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.front())) != 0) {
    text.remove_prefix(1);
  }
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.back())) != 0) {
    text.remove_suffix(1);
  }
  return text;
}

std::string to_lower_ascii(std::string_view text) {
  std::string result;
  result.reserve(text.size());
  for (const char ch : text) {
    result.push_back(
        static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  }
  return result;
}

std::optional<int> try_parse_int(std::string_view text) {
  text = trim_ascii(text);
  if (text.empty()) {
    return std::nullopt;
  }
  if (text.front() == '+') {
    if (text.size() < 2 ||
        std::isdigit(static_cast<unsigned char>(text[1])) == 0) {
      return std::nullopt;
    }
    text.remove_prefix(1);
  }
  int value = 0;
  const char* begin = text.data();
  const char* end = begin + text.size();
  const auto [ptr, ec] = std::from_chars(begin, end, value);
  if (ec != std::errc{} || ptr != end) {
    return std::nullopt;
  }
  return value;
}

bool is_decimal_float_syntax(std::string_view text) {
  if (text.empty()) {
    return false;
  }
  std::size_t idx = 0;
  if (text[idx] == '+' || text[idx] == '-') {
    ++idx;
    if (idx == text.size()) {
      return false;
    }
  }

  std::size_t int_digits = 0;
  while (idx < text.size() &&
         std::isdigit(static_cast<unsigned char>(text[idx])) != 0) {
    ++int_digits;
    ++idx;
  }

  std::size_t frac_digits = 0;
  if (idx < text.size() && text[idx] == '.') {
    ++idx;
    while (idx < text.size() &&
           std::isdigit(static_cast<unsigned char>(text[idx])) != 0) {
      ++frac_digits;
      ++idx;
    }
  }

  if (int_digits == 0 && frac_digits == 0) {
    return false;
  }

  if (idx < text.size() && (text[idx] == 'e' || text[idx] == 'E')) {
    ++idx;
    if (idx < text.size() && (text[idx] == '+' || text[idx] == '-')) {
      ++idx;
    }
    std::size_t exp_digits = 0;
    while (idx < text.size() &&
           std::isdigit(static_cast<unsigned char>(text[idx])) != 0) {
      ++exp_digits;
      ++idx;
    }
    if (exp_digits == 0) {
      return false;
    }
  }

  return idx == text.size();
}

std::optional<double> try_parse_double(std::string_view text) {
  text = trim_ascii(text);
  if (!is_decimal_float_syntax(text)) {
    return std::nullopt;
  }
  const std::string buffer(text);
  errno = 0;
  char* end_ptr = nullptr;
  const double value = std::strtod(buffer.c_str(), &end_ptr);
  if (end_ptr != buffer.c_str() + buffer.size()) {
    return std::nullopt;
  }
  if (!std::isfinite(value)) {
    return std::nullopt;
  }
  return (value == 0.0) ? 0.0 : value;
}

bool parse_bool_strict(std::string_view raw, const std::string& context) {
  const std::string lower = to_lower_ascii(trim_ascii(raw));
  if (lower == "true" || lower == "1") {
    return true;
  }
  if (lower == "false" || lower == "0") {
    return false;
  }
  throw std::invalid_argument(
      context + ": invalid bool value '" + std::string(raw) +
      "' (expected true/false/1/0)");
}

int parse_int_strict(std::string_view raw, const std::string& context) {
  const auto parsed = try_parse_int(raw);
  if (!parsed.has_value()) {
    throw std::invalid_argument(context + ": invalid int value '" +
                                std::string(raw) + "'");
  }
  return *parsed;
}

double parse_double_strict(std::string_view raw, const std::string& context) {
  const auto parsed = try_parse_double(raw);
  if (!parsed.has_value()) {
    throw std::invalid_argument(context + ": invalid finite double value '" +
                                std::string(raw) + "'");
  }
  return *parsed;
}

std::vector<std::string> split_char(std::string_view text, char delimiter) {
  std::vector<std::string> parts;
  std::size_t start = 0;
  while (true) {
    const std::size_t pos = text.find(delimiter, start);
    if (pos == std::string_view::npos) {
      parts.emplace_back(text.substr(start));
      break;
    }
    parts.emplace_back(text.substr(start, pos - start));
    start = pos + 1;
  }
  return parts;
}

std::vector<double> parse_double_vector_strict(std::string_view raw,
                                               const std::string& context) {
  const std::string_view trimmed = trim_ascii(raw);
  if (trimmed.empty()) {
    return {};
  }
  std::vector<double> result;
  for (const std::string& token : split_char(trimmed, ',')) {
    result.push_back(parse_double_strict(token, context));
  }
  return result;
}

std::vector<std::string> parse_string_vector_strict(std::string_view raw) {
  const std::string_view trimmed = trim_ascii(raw);
  if (trimmed.empty()) {
    return {};
  }
  std::vector<std::string> result;
  for (const std::string& token : split_char(trimmed, ',')) {
    result.emplace_back(trim_ascii(token));
  }
  return result;
}

std::string join_path(const std::string& prefix, const std::string& key) {
  return prefix.empty() ? key : (prefix + "." + key);
}

nlohmann::json parameters_to_json(const Parameters& params,
                                  const std::string& path) {
  nlohmann::json obj = nlohmann::json::object();
  for (const auto& [key, val] : params.entries()) {
    const std::string full_path = join_path(path, key);
    if (val.is<double>()) {
      obj[key] =
          canonical_double(val.get_or_throw<double>(full_path),
                           "Parameters::to_json_string: key '" + full_path + "'");
    } else if (val.is<int>()) {
      obj[key] = val.get_or_throw<int>(full_path);
    } else if (val.is<bool>()) {
      obj[key] = val.get_or_throw<bool>(full_path);
    } else if (val.is<std::string>()) {
      obj[key] = val.get_or_throw<std::string>(full_path);
    } else if (val.is<std::vector<double>>()) {
      const auto& vec = val.get_or_throw<std::vector<double>>(full_path);
      nlohmann::json arr = nlohmann::json::array();
      for (std::size_t i = 0; i < vec.size(); ++i) {
        arr.push_back(canonical_double(
            vec[i], "Parameters::to_json_string: key '" + full_path + "[" +
                        std::to_string(i) + "]'"));
      }
      obj[key] = std::move(arr);
    } else if (val.is<std::vector<std::string>>()) {
      obj[key] = val.get_or_throw<std::vector<std::string>>(full_path);
    } else if (val.is<MatrixParam>()) {
      const auto& matrix = val.get_or_throw<MatrixParam>(full_path);
      const std::string context =
          "Parameters::to_json_string: key '" + full_path + "'";
      const std::size_t count = checked_matrix_size(matrix, context);
      nlohmann::json arr = nlohmann::json::array();
      for (std::size_t i = 0; i < count; ++i) {
        arr.push_back(canonical_double(
            matrix.values[i],
            context + "[" + std::to_string(i) + "]"));
      }
      obj[key] = nlohmann::json{
          {kMatrixTag, true},
          {kMatrixRows, matrix.rows},
          {kMatrixCols, matrix.cols},
          {kMatrixValues, std::move(arr)},
      };
    } else if (const auto* nested = val.try_parameters()) {
      obj[key] = parameters_to_json(*nested, full_path);
    } else {
      throw std::invalid_argument(
          "Parameters::to_json_string: unsupported value at key '" + full_path +
          "'");
    }
  }
  return obj;
}

int parse_non_negative_json_int(const nlohmann::json& node,
                                const std::string& context) {
  if (node.is_number_unsigned()) {
    const auto uval = node.get<std::uint64_t>();
    if (uval > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument(context + ": integer exceeds int range");
    }
    return static_cast<int>(uval);
  }
  if (node.is_number_integer()) {
    const auto ival = node.get<std::int64_t>();
    if (ival < 0 ||
        ival > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument(context +
                                  ": expected non-negative int value");
    }
    return static_cast<int>(ival);
  }
  throw std::invalid_argument(context + ": expected integer value");
}

MatrixParam matrix_from_json(const nlohmann::json& obj,
                             const std::string& full_path) {
  const std::string context =
      "Parameters::from_json_string: key '" + full_path + "'";
  const auto tag_it = obj.find(kMatrixTag);
  if (tag_it == obj.end() || !tag_it->is_boolean() || !tag_it->get<bool>()) {
    throw std::invalid_argument(context + ": '" + kMatrixTag +
                                "' must be boolean true");
  }
  if (obj.size() != kMatrixFieldCount || !obj.contains(kMatrixRows) ||
      !obj.contains(kMatrixCols) || !obj.contains(kMatrixValues)) {
    throw std::invalid_argument(
        context + ": MatrixParam object must contain exactly '" + kMatrixTag +
        "', '" + kMatrixRows + "', '" + kMatrixCols + "', and '" +
        kMatrixValues + "'");
  }

  MatrixParam matrix;
  matrix.rows =
      parse_non_negative_json_int(obj.at(kMatrixRows), context + ".rows");
  matrix.cols =
      parse_non_negative_json_int(obj.at(kMatrixCols), context + ".cols");
  const auto& arr = obj.at(kMatrixValues);
  if (!arr.is_array()) {
    throw std::invalid_argument(context + ".values: expected JSON array");
  }
  matrix.values.reserve(arr.size());
  for (std::size_t i = 0; i < arr.size(); ++i) {
    if (!arr[i].is_number()) {
      throw std::invalid_argument(context + ".values[" + std::to_string(i) +
                                  "]: expected number");
    }
    matrix.values.push_back(canonical_double(
        arr[i].get<double>(), context + ".values[" + std::to_string(i) + "]"));
  }
  (void)checked_matrix_size(matrix, context);
  return matrix;
}

Parameters parameters_from_json(const nlohmann::json& obj,
                                const std::string& path) {
  if (!obj.is_object()) {
    throw std::invalid_argument(
        "Parameters::from_json_string: expected a JSON object");
  }
  Parameters result;
  for (const auto& [key, node] : obj.items()) {
    if (key.empty()) {
      throw std::invalid_argument(
          "Parameters::from_json_string: empty key is not allowed");
    }
    const std::string full_path = join_path(path, key);
    const std::string context =
        "Parameters::from_json_string: key '" + full_path + "'";

    if (node.is_boolean()) {
      result.set(key, node.get<bool>());
    } else if (node.is_number_unsigned()) {
      const auto uval = node.get<std::uint64_t>();
      if (uval <= static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        result.set(key, static_cast<int>(uval));
      } else {
        result.set(key, canonical_double(static_cast<double>(uval), context));
      }
    } else if (node.is_number_integer()) {
      const auto ival = node.get<std::int64_t>();
      if (ival >= static_cast<std::int64_t>(std::numeric_limits<int>::min()) &&
          ival <= static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
        result.set(key, static_cast<int>(ival));
      } else {
        result.set(key, canonical_double(static_cast<double>(ival), context));
      }
    } else if (node.is_number_float()) {
      result.set(key, canonical_double(node.get<double>(), context));
    } else if (node.is_string()) {
      result.set(key, node.get<std::string>());
    } else if (node.is_array()) {
      if (node.empty()) {
        result.set(key, std::vector<double>{});
      } else if (std::all_of(node.begin(), node.end(),
                             [](const nlohmann::json& el) {
                               return el.is_number();
                             })) {
        std::vector<double> vec;
        vec.reserve(node.size());
        for (std::size_t i = 0; i < node.size(); ++i) {
          vec.push_back(canonical_double(
              node[i].get<double>(), context + "[" + std::to_string(i) + "]"));
        }
        result.set(key, std::move(vec));
      } else if (std::all_of(node.begin(), node.end(),
                             [](const nlohmann::json& el) {
                               return el.is_string();
                             })) {
        std::vector<std::string> vec;
        vec.reserve(node.size());
        for (const auto& el : node) {
          vec.push_back(el.get<std::string>());
        }
        result.set(key, std::move(vec));
      } else {
        throw std::invalid_argument(
            context +
            ": JSON array must contain only numbers or only strings");
      }
    } else if (node.is_object()) {
      if (node.contains(kMatrixTag)) {
        result.set(key, matrix_from_json(node, full_path));
      } else {
        result.set(key, parameters_from_json(node, full_path));
      }
    } else {
      throw std::invalid_argument(
          context + ": unsupported JSON type (" + node.type_name() + ")");
    }
  }
  return result;
}

}  // namespace

// -----------------------------------------------------------------------------
// Parameters::Value
// -----------------------------------------------------------------------------

Parameters::Value::Value(const char* value) {
  if (value == nullptr) {
    throw std::invalid_argument("Parameters::Value: null C string pointer");
  }
  storage_ = std::string(value);
}

Parameters::Value::Value(const Parameters& value)
    : storage_(std::make_unique<Parameters>(value)) {}

Parameters::Value::Value(Parameters&& value)
    : storage_(std::make_unique<Parameters>(std::move(value))) {}

Parameters::Value::~Value() = default;

Parameters::Value::Value(const Value& other) {
  std::visit(
      [this](const auto& alt) {
        using Alt = std::decay_t<decltype(alt)>;
        if constexpr (std::is_same_v<Alt, std::unique_ptr<Parameters>>) {
          if (alt != nullptr) {
            storage_ = std::make_unique<Parameters>(*alt);
          } else {
            storage_ = std::unique_ptr<Parameters>{};
          }
        } else {
          storage_ = alt;
        }
      },
      other.storage_);
}

Parameters::Value& Parameters::Value::operator=(const Value& other) {
  if (this != &other) {
    Value copy(other);
    *this = std::move(copy);
  }
  return *this;
}

Parameters::Value::Value(Value&& other) noexcept = default;

Parameters::Value& Parameters::Value::operator=(Value&& other) noexcept =
    default;

bool Parameters::Value::operator==(const Value& other) const {
  if (storage_.index() != other.storage_.index()) {
    return false;
  }
  if (const auto* lhs = std::get_if<std::unique_ptr<Parameters>>(&storage_)) {
    const auto* rhs =
        std::get_if<std::unique_ptr<Parameters>>(&other.storage_);
    if (*lhs == nullptr || *rhs == nullptr) {
      return *lhs == *rhs;
    }
    return **lhs == **rhs;
  }
  return storage_ == other.storage_;
}

bool Parameters::Value::operator!=(const Value& other) const {
  return !(*this == other);
}

std::string Parameters::Value::type_name() const {
  return std::visit(
      [](const auto& alt) -> std::string {
        using Alt = std::decay_t<decltype(alt)>;
        if constexpr (std::is_same_v<Alt, double>) {
          return "double";
        } else if constexpr (std::is_same_v<Alt, int>) {
          return "int";
        } else if constexpr (std::is_same_v<Alt, bool>) {
          return "bool";
        } else if constexpr (std::is_same_v<Alt, std::string>) {
          return "string";
        } else if constexpr (std::is_same_v<Alt, std::vector<double>>) {
          return "vector<double>";
        } else if constexpr (std::is_same_v<Alt, std::vector<std::string>>) {
          return "vector<string>";
        } else if constexpr (std::is_same_v<Alt, MatrixParam>) {
          return "MatrixParam";
        } else {
          return "Parameters";
        }
      },
      storage_);
}

Parameters* Parameters::Value::try_mutable_parameters() noexcept {
  auto* ptr = std::get_if<std::unique_ptr<Parameters>>(&storage_);
  return (ptr != nullptr) ? ptr->get() : nullptr;
}

const Parameters* Parameters::Value::try_parameters() const noexcept {
  const auto* ptr = std::get_if<std::unique_ptr<Parameters>>(&storage_);
  return (ptr != nullptr) ? ptr->get() : nullptr;
}

// -----------------------------------------------------------------------------
// Parameters
// -----------------------------------------------------------------------------

Parameters::Parameters(
    std::initializer_list<std::pair<const std::string, Value>> init) {
  for (const auto& [key, value] : init) {
    set(key, value);
  }
}

bool Parameters::contains(const std::string& key) const {
  return values_.find(key) != values_.end();
}

std::vector<std::string> Parameters::keys() const {
  std::vector<std::string> result;
  result.reserve(values_.size());
  for (const auto& [key, value] : values_) {
    (void)value;
    result.push_back(key);
  }
  return result;
}

void Parameters::set(const std::string& key, Value value) {
  if (key.empty()) {
    throw std::invalid_argument("Parameters::set: empty key is not allowed");
  }
  values_.insert_or_assign(key, std::move(value));
}

double Parameters::get_double(const std::string& key) const {
  const auto it = values_.find(key);
  if (it == values_.end()) {
    throw std::invalid_argument("Parameters: missing key '" + key + "'");
  }
  if (it->second.is<double>()) {
    return it->second.get_or_throw<double>(key);
  }
  if (it->second.is<int>()) {
    return static_cast<double>(it->second.get_or_throw<int>(key));
  }
  throw std::invalid_argument("Parameters: key '" + key + "' has type " +
                              it->second.type_name() +
                              ", expected double or int");
}

double Parameters::get_double_or(const std::string& key,
                                 double fallback) const {
  if (!contains(key)) {
    return fallback;
  }
  return get_double(key);
}

const Parameters& Parameters::sub(const std::string& key) const {
  return get<Parameters>(key);
}

void Parameters::merge(const Parameters& overrides) {
  for (const auto& [key, ov_value] : overrides.values_) {
    const auto dst_it = values_.find(key);
    if (dst_it != values_.end()) {
      auto* dst_sub = dst_it->second.try_mutable_parameters();
      const auto* src_sub = ov_value.try_parameters();
      if (dst_sub != nullptr && src_sub != nullptr) {
        dst_sub->merge(*src_sub);
        continue;
      }
    }
    values_.insert_or_assign(key, ov_value);
  }
}

void Parameters::require_positive(const std::string& key) const {
  const double value = get_double(key);
  if (!std::isfinite(value) || !(value > 0.0)) {
    throw std::invalid_argument("Parameters: key '" + key +
                                "' must be finite and > 0, got " +
                                format_double(value));
  }
}

void Parameters::require_non_negative(const std::string& key) const {
  const double value = get_double(key);
  if (!std::isfinite(value) || !(value >= 0.0)) {
    throw std::invalid_argument("Parameters: key '" + key +
                                "' must be finite and >= 0, got " +
                                format_double(value));
  }
}

void Parameters::require_finite(const std::string& key) const {
  const auto it = values_.find(key);
  if (it == values_.end()) {
    throw std::invalid_argument("Parameters: missing key '" + key + "'");
  }
  const std::string context = "Parameters: key '" + key + "'";
  if (it->second.is<double>()) {
    (void)canonical_double(it->second.get_or_throw<double>(key), context);
  } else if (it->second.is<int>()) {
    // Integers are always finite.
  } else if (it->second.is<std::vector<double>>()) {
    const auto& vec = it->second.get_or_throw<std::vector<double>>(key);
    for (std::size_t i = 0; i < vec.size(); ++i) {
      (void)canonical_double(
          vec[i], "Parameters: key '" + key + "[" + std::to_string(i) + "]'");
    }
  } else if (it->second.is<MatrixParam>()) {
    const auto& matrix = it->second.get_or_throw<MatrixParam>(key);
    const std::size_t count = checked_matrix_size(matrix, context);
    for (std::size_t i = 0; i < count; ++i) {
      (void)canonical_double(matrix.values[i],
                             "Parameters: key '" + key + "[" +
                                 std::to_string(i) + "]'");
    }
  } else {
    throw std::invalid_argument(
        context + " has type " + it->second.type_name() +
        ", expected double, int, vector<double>, or MatrixParam");
  }
}

void Parameters::require_in_range(const std::string& key, double lo,
                                  double hi) const {
  if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi) {
    throw std::invalid_argument(
        "Parameters::require_in_range: invalid bounds [" + format_double(lo) +
        ", " + format_double(hi) + "] for key '" + key + "'");
  }
  const double value = get_double(key);
  if (!std::isfinite(value) || value < lo || value > hi) {
    throw std::invalid_argument(
        "Parameters: key '" + key + "' must be in [" + format_double(lo) +
        ", " + format_double(hi) + "], got " + format_double(value));
  }
}

void Parameters::require_symmetric_zero_diag(const std::string& key,
                                             double tol) const {
  if (!std::isfinite(tol) || tol < 0.0) {
    throw std::invalid_argument(
        "Parameters::require_symmetric_zero_diag: tolerance must be finite and "
        ">= 0, got " +
        format_double(tol));
  }
  const auto& matrix = get<MatrixParam>(key);
  const std::string context = "Parameters: matrix '" + key + "'";
  const std::size_t count = checked_matrix_size(matrix, context);
  if (matrix.rows != matrix.cols) {
    throw std::invalid_argument(context + " must be square, got " +
                                std::to_string(matrix.rows) + "x" +
                                std::to_string(matrix.cols));
  }
  for (std::size_t i = 0; i < count; ++i) {
    (void)canonical_double(matrix.values[i],
                           context + "[" + std::to_string(i) + "]");
  }
  const auto n = static_cast<std::size_t>(matrix.rows);
  for (std::size_t i = 0; i < n; ++i) {
    const double diag = matrix.values[i * n + i];
    if (std::abs(diag) > tol) {
      throw std::invalid_argument(
          context + " diagonal entry (" + std::to_string(i) + "," +
          std::to_string(i) + ") = " + format_double(diag) +
          " exceeds tolerance " + format_double(tol));
    }
    for (std::size_t j = i + 1; j < n; ++j) {
      const double a = matrix.values[i * n + j];
      const double b = matrix.values[j * n + i];
      const double diff = std::abs(a - b);
      if (diff > tol) {
        throw std::invalid_argument(
            context + " is asymmetric at (" + std::to_string(i) + "," +
            std::to_string(j) + "): " + format_double(a) + " vs " +
            format_double(b) + " (diff " + format_double(diff) +
            " > tolerance " + format_double(tol) + ")");
      }
    }
  }
}

void Parameters::require_known_keys(
    const std::vector<std::string>& allowed) const {
  const std::set<std::string> allowed_set(allowed.begin(), allowed.end());
  std::vector<std::string> unknown;
  for (const auto& [key, value] : values_) {
    (void)value;
    if (allowed_set.find(key) == allowed_set.end()) {
      unknown.push_back(key);
    }
  }
  if (!unknown.empty()) {
    std::ostringstream msg;
    msg << "Parameters: unknown key(s): ";
    for (std::size_t i = 0; i < unknown.size(); ++i) {
      if (i > 0) {
        msg << ", ";
      }
      msg << unknown[i];
    }
    msg << " (allowed: ";
    if (allowed_set.empty()) {
      msg << "<none>";
    } else {
      bool first = true;
      for (const auto& name : allowed_set) {
        if (!first) {
          msg << ", ";
        }
        first = false;
        msg << name;
      }
    }
    msg << ")";
    throw std::invalid_argument(msg.str());
  }
}

void Parameters::verify_rank_agreement(void* mpi_comm) const {
  if (mpi_comm == nullptr) {
    throw std::invalid_argument(
        "Parameters::verify_rank_agreement: null communicator");
  }

  std::string local_json;
  core::collective_guard(mpi_comm, "Parameters::verify_rank_agreement", [&] {
    local_json = to_json_string();
    if (local_json.size() >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument("serialized JSON exceeds MPI_INT length");
    }
  });

  MPI_Comm comm = core::to_mpi_comm(mpi_comm);
  int rank = 0;
  MPI_Comm_rank(comm, &rank);

  int root_len = (rank == 0) ? static_cast<int>(local_json.size()) : 0;
  MPI_Bcast(&root_len, 1, MPI_INT, 0, comm);

  std::string root_json =
      (rank == 0) ? local_json
                  : std::string(static_cast<std::size_t>(root_len), '\0');
  if (root_len > 0) {
    MPI_Bcast(root_json.data(), root_len, MPI_CHAR, 0, comm);
  }

  const bool agrees = (local_json == root_json);
  const std::string failure = core::collective_failure(
      agrees,
      "Parameters::verify_rank_agreement: parameter mismatch with rank 0",
      mpi_comm);
  if (!failure.empty()) {
    throw std::invalid_argument(failure);
  }
}

void Parameters::apply_override(const std::string& dotted_key,
                                const std::string& raw_value) {
  if (dotted_key.empty()) {
    throw std::invalid_argument(
        "Parameters::apply_override: empty key path is not allowed");
  }
  const std::vector<std::string> segments = split_char(dotted_key, '.');
  for (const auto& segment : segments) {
    if (segment.empty()) {
      throw std::invalid_argument(
          "Parameters::apply_override: empty path segment in '" + dotted_key +
          "'");
    }
  }

  Parameters* current = this;
  for (std::size_t i = 0; i + 1 < segments.size(); ++i) {
    const std::string& seg = segments[i];
    auto it = current->values_.find(seg);
    if (it == current->values_.end()) {
      auto [inserted_it, ok] =
          current->values_.emplace(seg, Value(Parameters{}));
      (void)ok;
      current = inserted_it->second.try_mutable_parameters();
    } else {
      Parameters* nested = it->second.try_mutable_parameters();
      if (nested == nullptr) {
        throw std::invalid_argument(
            "Parameters::apply_override: path segment '" + seg + "' in '" +
            dotted_key + "' has type " + it->second.type_name() +
            ", expected Parameters");
      }
      current = nested;
    }
  }

  const std::string& leaf = segments.back();
  const std::string context =
      "Parameters::apply_override: key '" + dotted_key + "'";
  const auto existing = current->values_.find(leaf);
  if (existing != current->values_.end()) {
    if (existing->second.is<bool>()) {
      existing->second = Value(parse_bool_strict(raw_value, context));
    } else if (existing->second.is<int>()) {
      existing->second = Value(parse_int_strict(raw_value, context));
    } else if (existing->second.is<double>()) {
      existing->second = Value(parse_double_strict(raw_value, context));
    } else if (existing->second.is<std::string>()) {
      existing->second = Value(raw_value);
    } else if (existing->second.is<std::vector<double>>()) {
      existing->second = Value(parse_double_vector_strict(raw_value, context));
    } else if (existing->second.is<std::vector<std::string>>()) {
      existing->second = Value(parse_string_vector_strict(raw_value));
    } else if (existing->second.is<MatrixParam>()) {
      throw std::invalid_argument(
          context + ": cannot override MatrixParam from a scalar string");
    } else {
      throw std::invalid_argument(
          context +
          ": cannot overwrite nested Parameters with a scalar string");
    }
    return;
  }

  const std::string_view trimmed = trim_ascii(raw_value);
  const std::string lower = to_lower_ascii(trimmed);
  if (lower == "true") {
    current->set(leaf, true);
  } else if (lower == "false") {
    current->set(leaf, false);
  } else if (const auto parsed_int = try_parse_int(trimmed)) {
    current->set(leaf, *parsed_int);
  } else if (const auto parsed_double = try_parse_double(trimmed)) {
    current->set(leaf, *parsed_double);
  } else {
    current->set(leaf, raw_value);
  }
}

std::string Parameters::to_json_string() const {
  return parameters_to_json(*this, "").dump();
}

Parameters Parameters::from_json_string(const std::string& json_text) {
  try {
    const auto parsed = nlohmann::json::parse(json_text);
    return parameters_from_json(parsed, "");
  } catch (const nlohmann::json::exception& error) {
    throw std::invalid_argument(
        std::string("Parameters::from_json_string: ") + error.what());
  }
}

}  // namespace alouette
