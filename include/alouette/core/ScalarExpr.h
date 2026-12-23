// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file ScalarExpr.h
 * \brief Dependency-free Host+Device stack-VM compiler for scalar expressions.
 * \author Tommaso Barani
 */
#pragma once

#include <cstdint>
#include <initializer_list>
#include <string>
#include <type_traits>
#include <vector>

#include <Kokkos_Macros.hpp>
#include <Kokkos_MathematicalFunctions.hpp>

namespace alouette {

/**
 * \brief Fixed-size, trivially-copyable bytecode program evaluated by a stack VM.
 *
 * Designed to be captured by value inside a `KOKKOS_LAMBDA` on both Host and
 * CUDA execution spaces without heap allocation or dynamic dispatch.
 *
 * Built-in functions:
 * \verbatim
 *   sin(x), cos(x), tanh(x), exp(x), log(x), sqrt(x), abs(x)
 *   min(a, b), max(a, b), hypot(a, b)
 *   clamp(x, lo, hi) = x < lo ? lo : (x > hi ? hi : x)
 *   h3(phi)          = phi^2 * (3 - 2*phi)
 *   h5(phi)          = phi^3 * (10 + phi*(-15 + 6*phi))
 *   g(phi)           = phi^2 * (1 - phi)^2
 *   mix(h, a, b)     = (1 - h)*a + h*b
 * \endverbatim
 */
struct CompiledExpr {
  static constexpr int kMaxOps = 128;    ///< Maximum bytecode instructions.
  static constexpr int kMaxVars = 16;    ///< Maximum distinct input variables.
  static constexpr int kMaxConsts = 32;  ///< Maximum distinct numeric constants.
  static constexpr int kMaxStack = 32;   ///< Maximum operand stack depth.

  /// Bytecode opcodes for the scalar stack machine.
  enum class OpCode : std::uint8_t {
    PushConst,  ///< Push `consts[arg]`.
    PushVar,    ///< Push `vars[arg]`.
    Neg,        ///< Unary negation.
    Add,        ///< Binary addition.
    Sub,        ///< Binary subtraction.
    Mul,        ///< Binary multiplication.
    Div,        ///< Binary division.
    Pow,        ///< Binary right-associative exponentiation.
    Sin,        ///< Sine.
    Cos,        ///< Cosine.
    Tanh,       ///< Hyperbolic tangent.
    Exp,        ///< Natural exponential.
    Log,        ///< Natural logarithm.
    Sqrt,       ///< Square root.
    Abs,        ///< Absolute value.
    Min,        ///< Minimum of two values.
    Max,        ///< Maximum of two values.
    Hypot,      ///< Euclidean norm `sqrt(a^2 + b^2)`.
    Clamp,      ///< Clamp `x` to `[lo, hi]`.
    H3,         ///< Cubic phase-field interpolation polynomial.
    H5,         ///< Quintic phase-field interpolation polynomial.
    G,          ///< Double-well polynomial `phi^2 (1 - phi)^2`.
    Mix,        ///< Linear interpolation `(1 - h)*a + h*b`.
  };

  /// Single VM instruction.
  struct Op {
    OpCode code{};       ///< Operation to execute.
    std::uint8_t arg{};  ///< Constant or variable slot index (when used).
  };

  Op ops[kMaxOps]{};            ///< Instruction stream.
  double consts[kMaxConsts]{};  ///< Constant pool.
  int n_ops{0};                 ///< Number of active instructions.
  int n_vars{0};                ///< Number of expected input variables.
  int n_consts{0};              ///< Number of active constants.

  /**
   * \brief Evaluate the compiled program on the given variable array.
   *
   * Safe to invoke from Host or CUDA device kernels. Never throws; malformed
   * bytecode or stack overflow/underflow guards return `0.0`.
   *
   * \param vars Pointer to at least `n_vars` input values (may be `nullptr`
   *             only when the expression references no variables).
   * \return Evaluated scalar value, or `0.0` if internal guards fail.
   */
  KOKKOS_INLINE_FUNCTION double eval(const double* vars) const noexcept {
    constexpr double kOne = 1.0;
    constexpr double kTwo = 2.0;
    constexpr double kThree = 3.0;
    constexpr double kSix = 6.0;
    constexpr double kTen = 10.0;
    constexpr double kMinusFifteen = -15.0;

    if (n_ops <= 0 || n_ops > kMaxOps || n_consts < 0 || n_consts > kMaxConsts ||
        n_vars < 0 || n_vars > kMaxVars) {
      return 0.0;
    }

    double stack[kMaxStack]{};
    int sp = 0;

    for (int i = 0; i < n_ops; ++i) {
      const Op op = ops[i];
      switch (op.code) {
        case OpCode::PushConst:
          if (static_cast<int>(op.arg) >= n_consts || sp >= kMaxStack) {
            return 0.0;
          }
          stack[sp++] = consts[op.arg];
          break;
        case OpCode::PushVar:
          if (vars == nullptr || static_cast<int>(op.arg) >= n_vars ||
              sp >= kMaxStack) {
            return 0.0;
          }
          stack[sp++] = vars[op.arg];
          break;
        case OpCode::Neg:
          if (sp < 1) {
            return 0.0;
          }
          stack[sp - 1] = -stack[sp - 1];
          break;
        case OpCode::Add:
          if (sp < 2) {
            return 0.0;
          }
          stack[sp - 2] += stack[sp - 1];
          --sp;
          break;
        case OpCode::Sub:
          if (sp < 2) {
            return 0.0;
          }
          stack[sp - 2] -= stack[sp - 1];
          --sp;
          break;
        case OpCode::Mul:
          if (sp < 2) {
            return 0.0;
          }
          stack[sp - 2] *= stack[sp - 1];
          --sp;
          break;
        case OpCode::Div:
          if (sp < 2) {
            return 0.0;
          }
          stack[sp - 2] /= stack[sp - 1];
          --sp;
          break;
        case OpCode::Pow:
          if (sp < 2) {
            return 0.0;
          }
          stack[sp - 2] = Kokkos::pow(stack[sp - 2], stack[sp - 1]);
          --sp;
          break;
        case OpCode::Sin:
          if (sp < 1) {
            return 0.0;
          }
          stack[sp - 1] = Kokkos::sin(stack[sp - 1]);
          break;
        case OpCode::Cos:
          if (sp < 1) {
            return 0.0;
          }
          stack[sp - 1] = Kokkos::cos(stack[sp - 1]);
          break;
        case OpCode::Tanh:
          if (sp < 1) {
            return 0.0;
          }
          stack[sp - 1] = Kokkos::tanh(stack[sp - 1]);
          break;
        case OpCode::Exp:
          if (sp < 1) {
            return 0.0;
          }
          stack[sp - 1] = Kokkos::exp(stack[sp - 1]);
          break;
        case OpCode::Log:
          if (sp < 1) {
            return 0.0;
          }
          stack[sp - 1] = Kokkos::log(stack[sp - 1]);
          break;
        case OpCode::Sqrt:
          if (sp < 1) {
            return 0.0;
          }
          stack[sp - 1] = Kokkos::sqrt(stack[sp - 1]);
          break;
        case OpCode::Abs:
          if (sp < 1) {
            return 0.0;
          }
          stack[sp - 1] = Kokkos::fabs(stack[sp - 1]);
          break;
        case OpCode::Min:
          if (sp < 2) {
            return 0.0;
          }
          stack[sp - 2] = Kokkos::fmin(stack[sp - 2], stack[sp - 1]);
          --sp;
          break;
        case OpCode::Max:
          if (sp < 2) {
            return 0.0;
          }
          stack[sp - 2] = Kokkos::fmax(stack[sp - 2], stack[sp - 1]);
          --sp;
          break;
        case OpCode::Hypot:
          if (sp < 2) {
            return 0.0;
          }
          stack[sp - 2] = Kokkos::hypot(stack[sp - 2], stack[sp - 1]);
          --sp;
          break;
        case OpCode::Clamp: {
          if (sp < 3) {
            return 0.0;
          }
          const double x = stack[sp - 3];
          const double lo = stack[sp - 2];
          const double hi = stack[sp - 1];
          stack[sp - 3] = x < lo ? lo : (x > hi ? hi : x);
          sp -= 2;
          break;
        }
        case OpCode::H3: {
          if (sp < 1) {
            return 0.0;
          }
          const double phi = stack[sp - 1];
          stack[sp - 1] = phi * phi * (kThree - kTwo * phi);
          break;
        }
        case OpCode::H5: {
          if (sp < 1) {
            return 0.0;
          }
          const double phi = stack[sp - 1];
          stack[sp - 1] =
              phi * phi * phi * (kTen + phi * (kMinusFifteen + kSix * phi));
          break;
        }
        case OpCode::G: {
          if (sp < 1) {
            return 0.0;
          }
          const double phi = stack[sp - 1];
          stack[sp - 1] = phi * phi * (kOne - phi) * (kOne - phi);
          break;
        }
        case OpCode::Mix: {
          if (sp < 3) {
            return 0.0;
          }
          const double h = stack[sp - 3];
          const double a = stack[sp - 2];
          const double b = stack[sp - 1];
          stack[sp - 3] = (kOne - h) * a + h * b;
          sp -= 2;
          break;
        }
        default:
          return 0.0;
      }
    }

    return (sp == 1) ? stack[0] : 0.0;
  }
};

static_assert(std::is_trivially_copyable_v<CompiledExpr>,
              "CompiledExpr must be trivially copyable for device capture");

/**
 * \brief Host-side compiler and wrapper around a `CompiledExpr`.
 *
 * Parses an algebraic formula string with precedence:
 * \verbatim
 *   + -   <   * /   <   unary + -   <   ^ (right-associative)
 * \endverbatim
 * into a fixed-size `CompiledExpr` bytecode program.
 */
class ScalarExpr {
 public:
  /// \brief Default-construct an empty expression.
  ScalarExpr() = default;

  /**
   * \brief Compile a scalar mathematical formula into bytecode.
   *
   * Rejects empty formulas, invalid or duplicate variable names, unknown
   * identifiers/functions, wrong function arity, unmatched parentheses,
   * trailing tokens, non-finite literals, and expressions exceeding
   * `CompiledExpr` resource limits (`kMaxOps`, `kMaxVars`, `kMaxConsts`,
   * `kMaxStack`).
   *
   * \param formula   Mathematical expression text.
   * \param var_names Ordered list of allowed variable names.
   * \return Compiled expression instance.
   * \throws std::invalid_argument If the formula or variable list is invalid.
   */
  static ScalarExpr compile(const std::string& formula,
                            const std::vector<std::string>& var_names);

  /**
   * \brief Access the trivially-copyable compiled bytecode program.
   * \return Const reference to the underlying `CompiledExpr`.
   */
  const CompiledExpr& program() const noexcept { return program_; }

  /**
   * \brief Retrieve the original formula text.
   * \return Const reference to the formula string.
   */
  const std::string& formula() const noexcept { return formula_; }

  /**
   * \brief Retrieve the ordered list of variable names.
   * \return Const reference to the variable names vector.
   */
  const std::vector<std::string>& variables() const noexcept {
    return variables_;
  }

  /**
   * \brief Evaluate the expression on a raw variable array.
   * \param vars Pointer to at least `variables().size()` values.
   * \return Evaluated scalar result.
   */
  double eval(const double* vars) const noexcept { return program_.eval(vars); }

  /**
   * \brief Evaluate the expression from an initializer list of values.
   * \param vars Variable values matching `variables()` order.
   * \return Evaluated scalar result.
   * \throws std::invalid_argument If `vars.size() != variables().size()`.
   */
  double eval(std::initializer_list<double> vars) const;

 private:
  ScalarExpr(CompiledExpr program, std::string formula,
             std::vector<std::string> variables);

  CompiledExpr program_{};
  std::string formula_{};
  std::vector<std::string> variables_{};
};

}  // namespace alouette
