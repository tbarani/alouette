// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file Parameters.cxx
 * \brief Implementation of alouette::Parameters.
 * \author Tommaso Barani
 */
#include "alouette/core/Parameters.h"
#include "alouette/core/Collective.h"
#include "core/MpiComm.h"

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

std::string formatDouble(double value) {
  std::ostringstream out;
  out << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
  return out.str();
}

double canonicalDouble(double value, const std::string& context) {
  if (!std::isfinite(value)) {
    throw std::invalid_argument(context + ": non-finite value (" +
                                formatDouble(value) + ")");
  }
  return (value == 0.0) ? 0.0 : value;
}

std::size_t checkedMatrixSize(const MatrixParam& matrix,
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

std::string_view trimAscii(std::string_view text) {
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

std::string toLowerAscii(std::string_view text) {
  std::string result;
  result.reserve(text.size());
  for (const char ch : text) {
    result.push_back(
        static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  }
  return result;
}

std::optional<int> tryParseInt(std::string_view text) {
  text = trimAscii(text);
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

bool isDecimalFloatSyntax(std::string_view text) {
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

std::optional<double> tryParseDouble(std::string_view text) {
  text = trimAscii(text);
  if (!isDecimalFloatSyntax(text)) {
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

bool parseBoolStrict(std::string_view raw, const std::string& context) {
  const std::string lower = toLowerAscii(trimAscii(raw));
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

int parseIntStrict(std::string_view raw, const std::string& context) {
  const auto parsed = tryParseInt(raw);
  if (!parsed.has_value()) {
    throw std::invalid_argument(context + ": invalid int value '" +
                                std::string(raw) + "'");
  }
  return *parsed;
}

double parseDoubleStrict(std::string_view raw, const std::string& context) {
  const auto parsed = tryParseDouble(raw);
  if (!parsed.has_value()) {
    throw std::invalid_argument(context + ": invalid finite double value '" +
                                std::string(raw) + "'");
  }
  return *parsed;
}

std::vector<std::string> splitChar(std::string_view text, char delimiter) {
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

std::vector<double> parseDoubleVectorStrict(std::string_view raw,
                                               const std::string& context) {
  const std::string_view trimmed = trimAscii(raw);
  if (trimmed.empty()) {
    return {};
  }
  std::vector<double> result;
  for (const std::string& token : splitChar(trimmed, ',')) {
    result.push_back(parseDoubleStrict(token, context));
  }
  return result;
}

std::vector<std::string> parseStringVectorStrict(std::string_view raw) {
  const std::string_view trimmed = trimAscii(raw);
  if (trimmed.empty()) {
    return {};
  }
  std::vector<std::string> result;
  for (const std::string& token : splitChar(trimmed, ',')) {
    result.emplace_back(trimAscii(token));
  }
  return result;
}

std::string joinPath(const std::string& prefix, const std::string& key) {
  return prefix.empty() ? key : (prefix + "." + key);
}

nlohmann::json parametersToJson(const Parameters& params,
                                  const std::string& path) {
  nlohmann::json obj = nlohmann::json::object();
  for (const auto& [key, val] : params.entries()) {
    const std::string full_path = joinPath(path, key);
    if (val.is<double>()) {
      obj[key] =
          canonicalDouble(val.getOrThrow<double>(full_path),
                           "Parameters::toJsonString: key '" + full_path + "'");
    } else if (val.is<int>()) {
      obj[key] = val.getOrThrow<int>(full_path);
    } else if (val.is<bool>()) {
      obj[key] = val.getOrThrow<bool>(full_path);
    } else if (val.is<std::string>()) {
      obj[key] = val.getOrThrow<std::string>(full_path);
    } else if (val.is<std::vector<double>>()) {
      const auto& vec = val.getOrThrow<std::vector<double>>(full_path);
      nlohmann::json arr = nlohmann::json::array();
      for (std::size_t i = 0; i < vec.size(); ++i) {
        arr.push_back(canonicalDouble(
            vec[i], "Parameters::toJsonString: key '" + full_path + "[" +
                        std::to_string(i) + "]'"));
      }
      obj[key] = std::move(arr);
    } else if (val.is<std::vector<std::string>>()) {
      obj[key] = val.getOrThrow<std::vector<std::string>>(full_path);
    } else if (val.is<MatrixParam>()) {
      const auto& matrix = val.getOrThrow<MatrixParam>(full_path);
      const std::string context =
          "Parameters::toJsonString: key '" + full_path + "'";
      const std::size_t count = checkedMatrixSize(matrix, context);
      nlohmann::json arr = nlohmann::json::array();
      for (std::size_t i = 0; i < count; ++i) {
        arr.push_back(canonicalDouble(
            matrix.values[i],
            context + "[" + std::to_string(i) + "]"));
      }
      obj[key] = nlohmann::json{
          {kMatrixTag, true},
          {kMatrixRows, matrix.rows},
          {kMatrixCols, matrix.cols},
          {kMatrixValues, std::move(arr)},
      };
    } else if (const auto* nested = val.tryParameters()) {
      obj[key] = parametersToJson(*nested, full_path);
    } else {
      throw std::invalid_argument(
          "Parameters::toJsonString: unsupported value at key '" + full_path +
          "'");
    }
  }
  return obj;
}

int parseNonNegativeJsonInt(const nlohmann::json& node,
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

MatrixParam matrixFromJson(const nlohmann::json& obj,
                             const std::string& full_path) {
  const std::string context =
      "Parameters::fromJsonString: key '" + full_path + "'";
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
      parseNonNegativeJsonInt(obj.at(kMatrixRows), context + ".rows");
  matrix.cols =
      parseNonNegativeJsonInt(obj.at(kMatrixCols), context + ".cols");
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
    matrix.values.push_back(canonicalDouble(
        arr[i].get<double>(), context + ".values[" + std::to_string(i) + "]"));
  }
  (void)checkedMatrixSize(matrix, context);
  return matrix;
}

Parameters parametersFromJson(const nlohmann::json& obj,
                                const std::string& path) {
  if (!obj.is_object()) {
    throw std::invalid_argument(
        "Parameters::fromJsonString: expected a JSON object");
  }
  Parameters result;
  for (const auto& [key, node] : obj.items()) {
    if (key.empty()) {
      throw std::invalid_argument(
          "Parameters::fromJsonString: empty key is not allowed");
    }
    const std::string full_path = joinPath(path, key);
    const std::string context =
        "Parameters::fromJsonString: key '" + full_path + "'";

    if (node.is_boolean()) {
      result.set(key, node.get<bool>());
    } else if (node.is_number_unsigned()) {
      const auto uval = node.get<std::uint64_t>();
      if (uval <= static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        result.set(key, static_cast<int>(uval));
      } else {
        result.set(key, canonicalDouble(static_cast<double>(uval), context));
      }
    } else if (node.is_number_integer()) {
      const auto ival = node.get<std::int64_t>();
      if (ival >= static_cast<std::int64_t>(std::numeric_limits<int>::min()) &&
          ival <= static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
        result.set(key, static_cast<int>(ival));
      } else {
        result.set(key, canonicalDouble(static_cast<double>(ival), context));
      }
    } else if (node.is_number_float()) {
      result.set(key, canonicalDouble(node.get<double>(), context));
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
          vec.push_back(canonicalDouble(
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
        result.set(key, matrixFromJson(node, full_path));
      } else {
        result.set(key, parametersFromJson(node, full_path));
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

std::string Parameters::Value::typeName() const {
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

Parameters* Parameters::Value::tryMutableParameters() noexcept {
  auto* ptr = std::get_if<std::unique_ptr<Parameters>>(&storage_);
  return (ptr != nullptr) ? ptr->get() : nullptr;
}

const Parameters* Parameters::Value::tryParameters() const noexcept {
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

double Parameters::getDouble(const std::string& key) const {
  const auto it = values_.find(key);
  if (it == values_.end()) {
    throw std::invalid_argument("Parameters: missing key '" + key + "'");
  }
  if (it->second.is<double>()) {
    return it->second.getOrThrow<double>(key);
  }
  if (it->second.is<int>()) {
    return static_cast<double>(it->second.getOrThrow<int>(key));
  }
  throw std::invalid_argument("Parameters: key '" + key + "' has type " +
                              it->second.typeName() +
                              ", expected double or int");
}

double Parameters::getDoubleOr(const std::string& key,
                                 double fallback) const {
  if (!contains(key)) {
    return fallback;
  }
  return getDouble(key);
}

const Parameters& Parameters::sub(const std::string& key) const {
  return get<Parameters>(key);
}

void Parameters::merge(const Parameters& overrides) {
  for (const auto& [key, ov_value] : overrides.values_) {
    const auto dst_it = values_.find(key);
    if (dst_it != values_.end()) {
      auto* dst_sub = dst_it->second.tryMutableParameters();
      const auto* src_sub = ov_value.tryParameters();
      if (dst_sub != nullptr && src_sub != nullptr) {
        dst_sub->merge(*src_sub);
        continue;
      }
    }
    values_.insert_or_assign(key, ov_value);
  }
}

void Parameters::requirePositive(const std::string& key) const {
  const double value = getDouble(key);
  if (!std::isfinite(value) || !(value > 0.0)) {
    throw std::invalid_argument("Parameters: key '" + key +
                                "' must be finite and > 0, got " +
                                formatDouble(value));
  }
}

void Parameters::requireNonNegative(const std::string& key) const {
  const double value = getDouble(key);
  if (!std::isfinite(value) || !(value >= 0.0)) {
    throw std::invalid_argument("Parameters: key '" + key +
                                "' must be finite and >= 0, got " +
                                formatDouble(value));
  }
}

void Parameters::requireFinite(const std::string& key) const {
  const auto it = values_.find(key);
  if (it == values_.end()) {
    throw std::invalid_argument("Parameters: missing key '" + key + "'");
  }
  const std::string context = "Parameters: key '" + key + "'";
  if (it->second.is<double>()) {
    (void)canonicalDouble(it->second.getOrThrow<double>(key), context);
  } else if (it->second.is<int>()) {
    // Integers are always finite.
  } else if (it->second.is<std::vector<double>>()) {
    const auto& vec = it->second.getOrThrow<std::vector<double>>(key);
    for (std::size_t i = 0; i < vec.size(); ++i) {
      (void)canonicalDouble(
          vec[i], "Parameters: key '" + key + "[" + std::to_string(i) + "]'");
    }
  } else if (it->second.is<MatrixParam>()) {
    const auto& matrix = it->second.getOrThrow<MatrixParam>(key);
    const std::size_t count = checkedMatrixSize(matrix, context);
    for (std::size_t i = 0; i < count; ++i) {
      (void)canonicalDouble(matrix.values[i],
                             "Parameters: key '" + key + "[" +
                                 std::to_string(i) + "]'");
    }
  } else {
    throw std::invalid_argument(
        context + " has type " + it->second.typeName() +
        ", expected double, int, vector<double>, or MatrixParam");
  }
}

void Parameters::requireInRange(const std::string& key, double lo,
                                  double hi) const {
  if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi) {
    throw std::invalid_argument(
        "Parameters::requireInRange: invalid bounds [" + formatDouble(lo) +
        ", " + formatDouble(hi) + "] for key '" + key + "'");
  }
  const double value = getDouble(key);
  if (!std::isfinite(value) || value < lo || value > hi) {
    throw std::invalid_argument(
        "Parameters: key '" + key + "' must be in [" + formatDouble(lo) +
        ", " + formatDouble(hi) + "], got " + formatDouble(value));
  }
}

void Parameters::requireSymmetricZeroDiag(const std::string& key,
                                             double tol) const {
  if (!std::isfinite(tol) || tol < 0.0) {
    throw std::invalid_argument(
        "Parameters::requireSymmetricZeroDiag: tolerance must be finite and "
        ">= 0, got " +
        formatDouble(tol));
  }
  const auto& matrix = get<MatrixParam>(key);
  const std::string context = "Parameters: matrix '" + key + "'";
  const std::size_t count = checkedMatrixSize(matrix, context);
  if (matrix.rows != matrix.cols) {
    throw std::invalid_argument(context + " must be square, got " +
                                std::to_string(matrix.rows) + "x" +
                                std::to_string(matrix.cols));
  }
  for (std::size_t i = 0; i < count; ++i) {
    (void)canonicalDouble(matrix.values[i],
                           context + "[" + std::to_string(i) + "]");
  }
  const auto n = static_cast<std::size_t>(matrix.rows);
  for (std::size_t i = 0; i < n; ++i) {
    const double diag = matrix.values[i * n + i];
    if (std::abs(diag) > tol) {
      throw std::invalid_argument(
          context + " diagonal entry (" + std::to_string(i) + "," +
          std::to_string(i) + ") = " + formatDouble(diag) +
          " exceeds tolerance " + formatDouble(tol));
    }
    for (std::size_t j = i + 1; j < n; ++j) {
      const double a = matrix.values[i * n + j];
      const double b = matrix.values[j * n + i];
      const double diff = std::abs(a - b);
      if (diff > tol) {
        throw std::invalid_argument(
            context + " is asymmetric at (" + std::to_string(i) + "," +
            std::to_string(j) + "): " + formatDouble(a) + " vs " +
            formatDouble(b) + " (diff " + formatDouble(diff) +
            " > tolerance " + formatDouble(tol) + ")");
      }
    }
  }
}

void Parameters::requireKnownKeys(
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

void Parameters::verifyRankAgreement(void* mpi_comm) const {
  if (mpi_comm == nullptr) {
    throw std::invalid_argument(
        "Parameters::verifyRankAgreement: null communicator");
  }

  std::string local_json;
  core::collectiveGuard(mpi_comm, "Parameters::verifyRankAgreement", [&] {
    local_json = toJsonString();
    if (local_json.size() >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument("serialized JSON exceeds MPI_INT length");
    }
  });

  MPI_Comm comm = core::toMpiComm(mpi_comm);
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
  const std::string failure = core::collectiveFailure(
      agrees,
      "Parameters::verifyRankAgreement: parameter mismatch with rank 0",
      mpi_comm);
  if (!failure.empty()) {
    throw std::invalid_argument(failure);
  }
}

void Parameters::applyOverride(const std::string& dotted_key,
                                const std::string& raw_value) {
  if (dotted_key.empty()) {
    throw std::invalid_argument(
        "Parameters::applyOverride: empty key path is not allowed");
  }
  const std::vector<std::string> segments = splitChar(dotted_key, '.');
  for (const auto& segment : segments) {
    if (segment.empty()) {
      throw std::invalid_argument(
          "Parameters::applyOverride: empty path segment in '" + dotted_key +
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
      current = inserted_it->second.tryMutableParameters();
    } else {
      Parameters* nested = it->second.tryMutableParameters();
      if (nested == nullptr) {
        throw std::invalid_argument(
            "Parameters::applyOverride: path segment '" + seg + "' in '" +
            dotted_key + "' has type " + it->second.typeName() +
            ", expected Parameters");
      }
      current = nested;
    }
  }

  const std::string& leaf = segments.back();
  const std::string context =
      "Parameters::applyOverride: key '" + dotted_key + "'";
  const auto existing = current->values_.find(leaf);
  if (existing != current->values_.end()) {
    if (existing->second.is<bool>()) {
      existing->second = Value(parseBoolStrict(raw_value, context));
    } else if (existing->second.is<int>()) {
      existing->second = Value(parseIntStrict(raw_value, context));
    } else if (existing->second.is<double>()) {
      existing->second = Value(parseDoubleStrict(raw_value, context));
    } else if (existing->second.is<std::string>()) {
      existing->second = Value(raw_value);
    } else if (existing->second.is<std::vector<double>>()) {
      existing->second = Value(parseDoubleVectorStrict(raw_value, context));
    } else if (existing->second.is<std::vector<std::string>>()) {
      existing->second = Value(parseStringVectorStrict(raw_value));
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

  const std::string_view trimmed = trimAscii(raw_value);
  const std::string lower = toLowerAscii(trimmed);
  if (lower == "true") {
    current->set(leaf, true);
  } else if (lower == "false") {
    current->set(leaf, false);
  } else if (const auto parsed_int = tryParseInt(trimmed)) {
    current->set(leaf, *parsed_int);
  } else if (const auto parsed_double = tryParseDouble(trimmed)) {
    current->set(leaf, *parsed_double);
  } else {
    current->set(leaf, raw_value);
  }
}

std::string Parameters::toJsonString() const {
  return parametersToJson(*this, "").dump();
}

Parameters Parameters::fromJsonString(const std::string& json_text) {
  try {
    const auto parsed = nlohmann::json::parse(json_text);
    return parametersFromJson(parsed, "");
  } catch (const nlohmann::json::exception& error) {
    throw std::invalid_argument(
        std::string("Parameters::fromJsonString: ") + error.what());
  }
}

}  // namespace alouette
