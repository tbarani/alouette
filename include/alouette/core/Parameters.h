// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Parameters.h
 * \brief Typed, serializable, MPI-verifiable key-value parameter container.
 * \author Tommaso Barani
 */
#pragma once

#include <cstddef>
#include <initializer_list>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace alouette {

/**
 * \brief Dense row-major matrix parameter value.
 *
 * Stores \verbatim rows * cols \endverbatim entries in row-major order.
 */
struct MatrixParam {
  int rows{0};                 ///< Number of rows.
  int cols{0};                 ///< Number of columns.
  std::vector<double> values;  ///< Row-major matrix entries.

  /**
   * \brief Equality comparison for MatrixParam.
   * \param other Matrix to compare against.
   * \return True if dimensions and all entries compare equal.
   */
  bool operator==(const MatrixParam& other) const = default;
};

/**
 * \brief Typed, deterministic key-value parameter container (MFEM-MGIS idiom).
 *
 * Entries are stored in a sorted `std::map<std::string, Value>` so iteration
 * and JSON serialization are deterministic across runs and MPI ranks.
 *
 * Supported value types are `double`, `int`, `bool`, `std::string`,
 * `std::vector<double>`, `std::vector<std::string>`, `MatrixParam`, and nested
 * `Parameters`.
 *
 * Note on JSON round-tripping: an empty JSON array `[]` carries no element
 * type tag and deserializes as `std::vector<double>{}`.
 */
class Parameters {
 public:
  /**
   * \brief Default tolerance for `require_symmetric_zero_diag()`.
   */
  static constexpr double kDefaultSymmetryTolerance = 1e-12;

  /**
   * \brief Discriminated union holding one supported parameter value.
   *
   * Nested `Parameters` values are stored in a `std::unique_ptr<Parameters>`
   * with deep-copy semantics and value-based equality comparison.
   */
  class Value {
   public:
    /**
     * \brief Construct a default value (`0.0`).
     */
    Value() noexcept : storage_(0.0) {}

    /**
     * \brief Construct from a `double`.
     * \param value Floating-point value to store.
     */
    Value(double value) noexcept : storage_(value) {}  // NOLINT(google-explicit-constructor)

    /**
     * \brief Construct from an `int`.
     * \param value Integer value to store.
     */
    Value(int value) noexcept : storage_(value) {}  // NOLINT(google-explicit-constructor)

    /**
     * \brief Construct from a `bool`.
     * \param value Boolean value to store.
     */
    Value(bool value) noexcept : storage_(value) {}  // NOLINT(google-explicit-constructor)

    /**
     * \brief Construct from a `std::string`.
     * \param value String value to store.
     */
    Value(std::string value) noexcept  // NOLINT(google-explicit-constructor)
        : storage_(std::move(value)) {}

    /**
     * \brief Construct from a C string literal (never converts to `bool`).
     * \param value Null-terminated string to copy.
     */
    Value(const char* value);  // NOLINT(google-explicit-constructor)

    /**
     * \brief Reject null pointer literals so they cannot convert to `bool`.
     */
    Value(std::nullptr_t) = delete;

    /**
     * \brief Construct from a vector of `double`.
     * \param value Vector of floating-point values to store.
     */
    Value(std::vector<double> value) noexcept  // NOLINT(google-explicit-constructor)
        : storage_(std::move(value)) {}

    /**
     * \brief Construct from a vector of `std::string`.
     * \param value Vector of strings to store.
     */
    Value(std::vector<std::string> value) noexcept  // NOLINT(google-explicit-constructor)
        : storage_(std::move(value)) {}

    /**
     * \brief Construct from a `MatrixParam`.
     * \param value Matrix parameter to store.
     */
    Value(MatrixParam value) noexcept  // NOLINT(google-explicit-constructor)
        : storage_(std::move(value)) {}

    /**
     * \brief Construct from nested `Parameters` (deep copy).
     * \param value Nested parameter container to copy.
     */
    Value(const Parameters& value);  // NOLINT(google-explicit-constructor)

    /**
     * \brief Construct from nested `Parameters` (move).
     * \param value Nested parameter container to move.
     */
    Value(Parameters&& value);  // NOLINT(google-explicit-constructor)

    /**
     * \brief Destroy the stored value.
     */
    ~Value();

    /**
     * \brief Copy-construct a value (deep-copies nested `Parameters`).
     * \param other Value to copy.
     */
    Value(const Value& other);

    /**
     * \brief Copy-assign a value (deep-copies nested `Parameters`).
     * \param other Value to copy.
     * \return Reference to `*this`.
     */
    Value& operator=(const Value& other);

    /**
     * \brief Move-construct a value.
     * \param other Value to move from.
     */
    Value(Value&& other) noexcept;

    /**
     * \brief Move-assign a value.
     * \param other Value to move from.
     * \return Reference to `*this`.
     */
    Value& operator=(Value&& other) noexcept;

    /**
     * \brief Deep equality comparison between two values.
     * \param other Value to compare against.
     * \return True if both hold the same type and equal contents.
     */
    bool operator==(const Value& other) const;

    /**
     * \brief Deep inequality comparison between two values.
     * \param other Value to compare against.
     * \return True if the values differ in type or contents.
     */
    bool operator!=(const Value& other) const;

    /**
     * \brief Return a human-readable name for the active value type.
     * \return Type name string (e.g. `"double"`, `"MatrixParam"`, `"Parameters"`).
     */
    std::string type_name() const;

    /**
     * \brief Check whether the active alternative has type `T`.
     * \tparam T One of the supported `Parameters::Value` types.
     * \return True if this value holds a `T`.
     */
    template <typename T>
    bool is() const noexcept {
      check_supported_type<T>();
      if constexpr (std::is_same_v<T, Parameters>) {
        return std::holds_alternative<std::unique_ptr<Parameters>>(storage_);
      } else {
        return std::holds_alternative<T>(storage_);
      }
    }

    /**
     * \brief Extract a const reference to the stored `T`, or throw on mismatch.
     * \tparam T One of the supported `Parameters::Value` types.
     * \param key Key name included in error messages.
     * \return Const reference to the stored `T`.
     * \throws std::invalid_argument If the stored type does not match `T`.
     */
    template <typename T>
    const T& get_or_throw(const std::string& key) const {
      check_supported_type<T>();
      if constexpr (std::is_same_v<T, Parameters>) {
        const auto* ptr =
            std::get_if<std::unique_ptr<Parameters>>(&storage_);
        if (ptr == nullptr || *ptr == nullptr) {
          throw std::invalid_argument(
              "Parameters: key '" + key + "' has type " + type_name() +
              ", expected " + expected_type_name<T>());
        }
        return **ptr;
      } else {
        const auto* ptr = std::get_if<T>(&storage_);
        if (ptr == nullptr) {
          throw std::invalid_argument(
              "Parameters: key '" + key + "' has type " + type_name() +
              ", expected " + expected_type_name<T>());
        }
        return *ptr;
      }
    }

    /**
     * \brief Extract a mutable pointer to nested `Parameters`, or nullptr.
     * \return Pointer to nested `Parameters` if active, otherwise `nullptr`.
     */
    Parameters* try_mutable_parameters() noexcept;

    /**
     * \brief Extract a const pointer to nested `Parameters`, or nullptr.
     * \return Pointer to nested `Parameters` if active, otherwise `nullptr`.
     */
    const Parameters* try_parameters() const noexcept;

   private:
    using Storage = std::variant<double, int, bool, std::string,
                                 std::vector<double>,
                                 std::vector<std::string>,
                                 MatrixParam,
                                 std::unique_ptr<Parameters>>;

    template <typename T>
    static constexpr void check_supported_type() noexcept {
      static_assert(
          std::is_same_v<T, double> || std::is_same_v<T, int> ||
              std::is_same_v<T, bool> || std::is_same_v<T, std::string> ||
              std::is_same_v<T, std::vector<double>> ||
              std::is_same_v<T, std::vector<std::string>> ||
              std::is_same_v<T, MatrixParam> ||
              std::is_same_v<T, Parameters>,
          "Unsupported Parameters::Value type");
    }

    template <typename T>
    static const char* expected_type_name() noexcept {
      if constexpr (std::is_same_v<T, double>) {
        return "double";
      } else if constexpr (std::is_same_v<T, int>) {
        return "int";
      } else if constexpr (std::is_same_v<T, bool>) {
        return "bool";
      } else if constexpr (std::is_same_v<T, std::string>) {
        return "string";
      } else if constexpr (std::is_same_v<T, std::vector<double>>) {
        return "vector<double>";
      } else if constexpr (std::is_same_v<T, std::vector<std::string>>) {
        return "vector<string>";
      } else if constexpr (std::is_same_v<T, MatrixParam>) {
        return "MatrixParam";
      } else {
        return "Parameters";
      }
    }

    Storage storage_;
  };

  /**
   * \brief Construct an empty parameter container.
   */
  Parameters() = default;

  /**
   * \brief Construct a parameter container from key-value pairs.
   * \param init Initializer list of `(key, value)` entries.
   * \throws std::invalid_argument If any key is empty.
   */
  Parameters(std::initializer_list<std::pair<const std::string, Value>> init);

  /**
   * \brief Copy constructor (deep-copies nested `Parameters`).
   * \param other Container to copy.
   */
  Parameters(const Parameters& other) = default;

  /**
   * \brief Copy assignment operator (deep-copies nested `Parameters`).
   * \param other Container to copy.
   * \return Reference to `*this`.
   */
  Parameters& operator=(const Parameters& other) = default;

  /**
   * \brief Move constructor.
   * \param other Container to move from.
   */
  Parameters(Parameters&& other) noexcept = default;

  /**
   * \brief Move assignment operator.
   * \param other Container to move from.
   * \return Reference to `*this`.
   */
  Parameters& operator=(Parameters&& other) noexcept = default;

  /**
   * \brief Default destructor.
   */
  ~Parameters() = default;

  /**
   * \brief Deep equality comparison (keys and values).
   * \param other Container to compare against.
   * \return True if both containers hold identical keys and values.
   */
  bool operator==(const Parameters& other) const = default;

  /**
   * \brief Deep inequality comparison (keys and values).
   * \param other Container to compare against.
   * \return True if the containers differ in keys or values.
   */
  bool operator!=(const Parameters& other) const = default;

  /**
   * \brief Check whether a key is present at the top level.
   * \param key Parameter key to look up.
   * \return True if `key` exists.
   */
  bool contains(const std::string& key) const;

  /**
   * \brief Check whether the container has no entries.
   * \return True if `size() == 0`.
   */
  bool empty() const noexcept { return values_.empty(); }

  /**
   * \brief Return the number of top-level entries.
   * \return Entry count.
   */
  std::size_t size() const noexcept { return values_.size(); }

  /**
   * \brief Return all top-level keys in deterministic sorted order.
   * \return Sorted vector of keys.
   */
  std::vector<std::string> keys() const;

  /**
   * \brief Read-only access to the underlying sorted map.
   * \return Const reference to the entry map.
   */
  const std::map<std::string, Value>& entries() const noexcept {
    return values_;
  }

  /**
   * \brief Insert or overwrite a top-level entry.
   * \param key Non-empty parameter key.
   * \param value Parameter value to store.
   * \throws std::invalid_argument If `key` is empty.
   */
  void set(const std::string& key, Value value);

  /**
   * \brief Retrieve a parameter with strict type checking.
   *
   * Does not implicitly convert `int` to `double`; use `get_double()` when
   * accepting either numeric representation.
   *
   * \tparam T Expected value type.
   * \param key Parameter key to retrieve.
   * \return Const reference to the stored value.
   * \throws std::invalid_argument If `key` is missing or has another type.
   */
  template <typename T>
  const T& get(const std::string& key) const {
    const auto it = values_.find(key);
    if (it == values_.end()) {
      throw std::invalid_argument("Parameters: missing key '" + key + "'");
    }
    return it->second.template get_or_throw<T>(key);
  }

  /**
   * \brief Retrieve a parameter with strict type checking, or a fallback if absent.
   *
   * Still throws if `key` is present with a mismatched type.
   *
   * \tparam T Expected value type.
   * \param key Parameter key to retrieve.
   * \param fallback Value returned when `key` is absent.
   * \return Copy of the stored value, or `fallback`.
   * \throws std::invalid_argument If `key` is present with another type.
   */
  template <typename T>
  T get_or(const std::string& key, const T& fallback) const {
    const auto it = values_.find(key);
    if (it == values_.end()) {
      return fallback;
    }
    return it->second.template get_or_throw<T>(key);
  }

  /**
   * \brief Retrieve a numeric parameter (`double` or `int`) as `double`.
   * \param key Parameter key to retrieve.
   * \return Stored numeric value converted to `double`.
   * \throws std::invalid_argument If `key` is missing or non-numeric.
   */
  double get_double(const std::string& key) const;

  /**
   * \brief Retrieve a numeric parameter as `double`, or `fallback` if absent.
   *
   * Still throws if `key` is present with a non-numeric type.
   *
   * \param key Parameter key to retrieve.
   * \param fallback Value returned when `key` is absent.
   * \return Stored numeric value as `double`, or `fallback`.
   * \throws std::invalid_argument If `key` is present with a non-numeric type.
   */
  double get_double_or(const std::string& key, double fallback) const;

  /**
   * \brief Retrieve a nested `Parameters` sub-container.
   * \param key Parameter key naming the nested container.
   * \return Const reference to the nested `Parameters`.
   * \throws std::invalid_argument If `key` is missing or not a `Parameters`.
   */
  const Parameters& sub(const std::string& key) const;

  /**
   * \brief Recursively merge `overrides` into this container.
   *
   * When a key holds nested `Parameters` in both `*this` and `overrides`,
   * the nested containers are merged recursively. Otherwise the entry from
   * `overrides` replaces (or inserts) the entry in `*this`.
   *
   * \param overrides Parameter overrides to apply.
   */
  void merge(const Parameters& overrides);

  /**
   * \brief Verify that a numeric parameter is finite and strictly positive.
   * \param key Parameter key (`double` or `int`).
   * \throws std::invalid_argument If missing, non-numeric, non-finite, or `<= 0`.
   */
  void require_positive(const std::string& key) const;

  /**
   * \brief Verify that a numeric parameter is finite and non-negative.
   * \param key Parameter key (`double` or `int`).
   * \throws std::invalid_argument If missing, non-numeric, non-finite, or `< 0`.
   */
  void require_non_negative(const std::string& key) const;

  /**
   * \brief Verify that a scalar, vector, or matrix parameter contains only finite values.
   *
   * Accepts `double`, `int`, `std::vector<double>`, and `MatrixParam` (also
   * checking matrix dimensions match `values.size()`).
   *
   * \param key Parameter key to validate.
   * \throws std::invalid_argument If missing, wrong type, malformed matrix, or non-finite.
   */
  void require_finite(const std::string& key) const;

  /**
   * \brief Verify that a numeric parameter is finite and lies in `[lo, hi]`.
   * \param key Parameter key (`double` or `int`).
   * \param lo Inclusive lower bound (must be finite and `<= hi`).
   * \param hi Inclusive upper bound (must be finite and `>= lo`).
   * \throws std::invalid_argument If bounds are invalid, or value is missing,
   *         non-numeric, non-finite, or outside `[lo, hi]`.
   */
  void require_in_range(const std::string& key, double lo, double hi) const;

  /**
   * \brief Verify that a `MatrixParam` is square, finite, symmetric, and zero-diagonal.
   *
   * Checks \verbatim |M(i, i)| <= tol \endverbatim and
   * \verbatim |M(i, j) - M(j, i)| <= tol \endverbatim for all `i < j`.
   *
   * \param key Parameter key holding a `MatrixParam`.
   * \param tol Non-negative finite tolerance (default `1e-12`).
   * \throws std::invalid_argument If tolerance is invalid, or the matrix is missing,
   *         malformed, non-finite, non-square, asymmetric, or has non-zero diagonal.
   */
  void require_symmetric_zero_diag(
      const std::string& key, double tol = kDefaultSymmetryTolerance) const;

  /**
   * \brief Verify that every top-level key appears in `allowed`.
   * \param allowed List of permitted key names.
   * \throws std::invalid_argument If any key is not in `allowed`.
   */
  void require_known_keys(const std::vector<std::string>& allowed) const;

  /**
   * \brief Collectively verify that all MPI ranks hold identical parameters.
   *
   * Serializes `*this` to canonical sorted JSON inside `core::collective_guard`,
   * broadcasts rank 0's payload, and compares every rank against it via
   * `core::collective_failure`.
   *
   * COLLECTIVE: every rank of `mpi_comm` must call this method.
   *
   * \param mpi_comm Opaque MPI communicator pointer (must not be null).
   * \throws std::invalid_argument If `mpi_comm` is null or any rank disagrees with rank 0.
   * \throws std::runtime_error If serialization fails on any rank.
   */
  void verify_rank_agreement(void* mpi_comm) const;

  /**
   * \brief Apply a dotted-path CLI override such as `"solver.tol"` = `"1e-8"`.
   *
   * Splits `dotted_key` on `.`, creating missing intermediate nested `Parameters`.
   * If the leaf key already exists, `raw_value` is parsed strictly into its
   * existing type (`bool` accepts `true`/`false`/`1`/`0`; vectors are
   * comma-separated; overriding a `MatrixParam` or nested `Parameters` throws).
   * Otherwise the type is inferred as `bool` (`true`/`false`), `int`, finite
   * `double`, or `std::string`.
   *
   * \param dotted_key Non-empty dot-separated key path without empty segments.
   * \param raw_value Raw textual override value.
   * \throws std::invalid_argument If the path is malformed, traverses a non-nested
   *         key, or `raw_value` cannot be parsed into the existing key's type.
   */
  void apply_override(const std::string& dotted_key,
                      const std::string& raw_value);

  /**
   * \brief Serialize parameters to compact, canonical sorted-key JSON.
   *
   * Negative zero is normalized to `+0.0`. `MatrixParam` entries are encoded as
   * `{"__matrix__": true, "rows": r, "cols": c, "values": [...]}` for lossless
   * round-tripping.
   *
   * \return Compact canonical JSON object string.
   * \throws std::invalid_argument If any numeric value is non-finite or a
   *         `MatrixParam` has mismatched dimensions.
   */
  std::string to_json_string() const;

  /**
   * \brief Deserialize parameters from a JSON object string.
   *
   * Empty JSON arrays deserialize as `std::vector<double>{}`. Non-empty arrays
   * must be homogeneously numeric or homogeneously string. Objects containing
   * `"__matrix__": true` are decoded as `MatrixParam`.
   *
   * \param json_text JSON object text.
   * \return Parsed `Parameters` instance.
   * \throws std::invalid_argument If JSON is invalid, not an object, or contains
   *         unsupported types, non-finite numbers, or malformed matrices.
   */
  static Parameters from_json_string(const std::string& json_text);

 private:
  std::map<std::string, Value> values_;
};

}  // namespace alouette
