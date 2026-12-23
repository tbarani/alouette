// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file ScalarExpr.cxx
 * \brief Recursive-descent compiler for ScalarExpr stack-VM bytecode.
 * \author Tommaso Barani
 */
#include "alouette/core/ScalarExpr.h"

#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace alouette {
namespace {

using OpCode = CompiledExpr::OpCode;

struct BuiltinFunc {
  std::string_view name;
  OpCode code;
  int arity;
};

constexpr BuiltinFunc kBuiltins[] = {
    {"sin", OpCode::Sin, 1},      {"cos", OpCode::Cos, 1},
    {"tanh", OpCode::Tanh, 1},    {"exp", OpCode::Exp, 1},
    {"log", OpCode::Log, 1},      {"sqrt", OpCode::Sqrt, 1},
    {"abs", OpCode::Abs, 1},      {"min", OpCode::Min, 2},
    {"max", OpCode::Max, 2},      {"hypot", OpCode::Hypot, 2},
    {"clamp", OpCode::Clamp, 3},  {"h3", OpCode::H3, 1},
    {"h5", OpCode::H5, 1},        {"g", OpCode::G, 1},
    {"mix", OpCode::Mix, 3},
};

const BuiltinFunc* find_builtin(std::string_view name) noexcept {
  for (const auto& fn : kBuiltins) {
    if (fn.name == name) {
      return &fn;
    }
  }
  return nullptr;
}

bool is_ident_start(char c) noexcept {
  const auto uc = static_cast<unsigned char>(c);
  return std::isalpha(uc) != 0 || c == '_';
}

bool is_ident_char(char c) noexcept {
  const auto uc = static_cast<unsigned char>(c);
  return std::isalnum(uc) != 0 || c == '_';
}

bool is_digit(char c) noexcept {
  return std::isdigit(static_cast<unsigned char>(c)) != 0;
}

void validate_var_names(const std::vector<std::string>& var_names) {
  if (static_cast<int>(var_names.size()) > CompiledExpr::kMaxVars) {
    throw std::invalid_argument(
        "ScalarExpr: variable count " + std::to_string(var_names.size()) +
        " exceeds kMaxVars (" + std::to_string(CompiledExpr::kMaxVars) + ")");
  }

  std::unordered_set<std::string> seen;
  seen.reserve(var_names.size());
  for (const auto& name : var_names) {
    if (name.empty() || !is_ident_start(name[0])) {
      throw std::invalid_argument(
          "ScalarExpr: invalid variable name '" + name + "'");
    }
    for (std::size_t i = 1; i < name.size(); ++i) {
      if (!is_ident_char(name[i])) {
        throw std::invalid_argument(
            "ScalarExpr: invalid variable name '" + name + "'");
      }
    }
    if (!seen.insert(name).second) {
      throw std::invalid_argument(
          "ScalarExpr: duplicate variable name '" + name + "'");
    }
  }
}

enum class TokenKind {
  Number,
  Ident,
  Plus,
  Minus,
  Star,
  Slash,
  Caret,
  LParen,
  RParen,
  Comma,
  End,
};

struct Token {
  TokenKind kind{TokenKind::End};
  std::string text{};
  double number{0.0};
  std::size_t pos{0};
};

class Lexer {
 public:
  explicit Lexer(std::string_view input) : input_(input) {}

  Token next() {
    skip_whitespace();
    if (pos_ >= input_.size()) {
      return Token{TokenKind::End, {}, 0.0, pos_};
    }

    const std::size_t start = pos_;
    const char c = input_[pos_];

    switch (c) {
      case '+':
        ++pos_;
        return Token{TokenKind::Plus, "+", 0.0, start};
      case '-':
        ++pos_;
        return Token{TokenKind::Minus, "-", 0.0, start};
      case '*':
        ++pos_;
        return Token{TokenKind::Star, "*", 0.0, start};
      case '/':
        ++pos_;
        return Token{TokenKind::Slash, "/", 0.0, start};
      case '^':
        ++pos_;
        return Token{TokenKind::Caret, "^", 0.0, start};
      case '(':
        ++pos_;
        return Token{TokenKind::LParen, "(", 0.0, start};
      case ')':
        ++pos_;
        return Token{TokenKind::RParen, ")", 0.0, start};
      case ',':
        ++pos_;
        return Token{TokenKind::Comma, ",", 0.0, start};
      default:
        break;
    }

    if (is_digit(c) || c == '.') {
      return lex_number(start);
    }
    if (is_ident_start(c)) {
      return lex_ident(start);
    }

    throw std::invalid_argument(
        std::string("ScalarExpr: unexpected character '") + c +
        "' at position " + std::to_string(start));
  }

 private:
  void skip_whitespace() noexcept {
    while (pos_ < input_.size() &&
           std::isspace(static_cast<unsigned char>(input_[pos_])) != 0) {
      ++pos_;
    }
  }

  Token lex_number(std::size_t start) {
    bool has_digits = false;
    while (pos_ < input_.size() && is_digit(input_[pos_])) {
      has_digits = true;
      ++pos_;
    }
    if (pos_ < input_.size() && input_[pos_] == '.') {
      ++pos_;
      while (pos_ < input_.size() && is_digit(input_[pos_])) {
        has_digits = true;
        ++pos_;
      }
    }
    if (!has_digits) {
      throw std::invalid_argument(
          "ScalarExpr: invalid numeric literal at position " +
          std::to_string(start));
    }
    if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < input_.size() &&
          (input_[pos_] == '+' || input_[pos_] == '-')) {
        ++pos_;
      }
      bool has_exp_digits = false;
      while (pos_ < input_.size() && is_digit(input_[pos_])) {
        has_exp_digits = true;
        ++pos_;
      }
      if (!has_exp_digits) {
        throw std::invalid_argument(
            "ScalarExpr: incomplete exponent in numeric literal at position " +
            std::to_string(start));
      }
    }

    const std::string text(input_.substr(start, pos_ - start));
    std::istringstream iss(text);
    iss.imbue(std::locale::classic());
    double value = 0.0;
    if (!(iss >> value) || !iss.eof() || !std::isfinite(value)) {
      throw std::invalid_argument(
          "ScalarExpr: invalid or non-finite numeric literal '" + text +
          "' at position " + std::to_string(start));
    }
    return Token{TokenKind::Number, text, value, start};
  }

  Token lex_ident(std::size_t start) {
    ++pos_;
    while (pos_ < input_.size() && is_ident_char(input_[pos_])) {
      ++pos_;
    }
    return Token{TokenKind::Ident, std::string(input_.substr(start, pos_ - start)),
                 0.0, start};
  }

  std::string_view input_;
  std::size_t pos_{0};
};

class Parser {
 public:
  Parser(std::string_view formula, const std::vector<std::string>& var_names)
      : lexer_(formula), var_names_(var_names) {
    program_.n_vars = static_cast<int>(var_names_.size());
    advance();
  }

  CompiledExpr parse() {
    if (cur_.kind == TokenKind::End) {
      throw std::invalid_argument("ScalarExpr: formula must not be empty");
    }

    parse_expr();

    if (cur_.kind != TokenKind::End) {
      throw std::invalid_argument(
          "ScalarExpr: unexpected trailing token '" + cur_.text +
          "' at position " + std::to_string(cur_.pos));
    }
    if (stack_depth_ != 1) {
      throw std::invalid_argument(
          "ScalarExpr: internal error — malformed expression stack depth");
    }

    return program_;
  }

 private:
  void advance() { cur_ = lexer_.next(); }

  int find_var(std::string_view name) const noexcept {
    for (std::size_t i = 0; i < var_names_.size(); ++i) {
      if (var_names_[i] == name) {
        return static_cast<int>(i);
      }
    }
    return -1;
  }

  std::uint8_t intern_const(double value) {
    const auto bits = std::bit_cast<std::uint64_t>(value);
    for (int i = 0; i < program_.n_consts; ++i) {
      if (std::bit_cast<std::uint64_t>(program_.consts[i]) == bits) {
        return static_cast<std::uint8_t>(i);
      }
    }
    if (program_.n_consts >= CompiledExpr::kMaxConsts) {
      throw std::invalid_argument(
          "ScalarExpr: constant pool exceeds kMaxConsts (" +
          std::to_string(CompiledExpr::kMaxConsts) + ")");
    }
    const int idx = program_.n_consts++;
    program_.consts[idx] = value;
    return static_cast<std::uint8_t>(idx);
  }

  void emit(OpCode code, std::uint8_t arg, int pop_count, int push_count) {
    if (program_.n_ops >= CompiledExpr::kMaxOps) {
      throw std::invalid_argument(
          "ScalarExpr: instruction count exceeds kMaxOps (" +
          std::to_string(CompiledExpr::kMaxOps) + ")");
    }
    if (stack_depth_ < pop_count) {
      throw std::invalid_argument(
          "ScalarExpr: internal error — operand stack underflow");
    }
    stack_depth_ = stack_depth_ - pop_count + push_count;
    if (stack_depth_ > CompiledExpr::kMaxStack) {
      throw std::invalid_argument(
          "ScalarExpr: expression exceeds kMaxStack (" +
          std::to_string(CompiledExpr::kMaxStack) + ")");
    }
    program_.ops[program_.n_ops++] = CompiledExpr::Op{code, arg};
  }

  // expr := term (('+' | '-') term)*
  void parse_expr() {
    parse_term();
    while (cur_.kind == TokenKind::Plus || cur_.kind == TokenKind::Minus) {
      const TokenKind op = cur_.kind;
      advance();
      parse_term();
      emit(op == TokenKind::Plus ? OpCode::Add : OpCode::Sub, 0, 2, 1);
    }
  }

  // term := unary (('*' | '/') unary)*
  void parse_term() {
    parse_unary();
    while (cur_.kind == TokenKind::Star || cur_.kind == TokenKind::Slash) {
      const TokenKind op = cur_.kind;
      advance();
      parse_unary();
      emit(op == TokenKind::Star ? OpCode::Mul : OpCode::Div, 0, 2, 1);
    }
  }

  // unary := ('+' | '-') unary | power
  void parse_unary() {
    if (cur_.kind == TokenKind::Plus) {
      advance();
      parse_unary();
      return;
    }
    if (cur_.kind == TokenKind::Minus) {
      advance();
      parse_unary();
      emit(OpCode::Neg, 0, 1, 1);
      return;
    }
    parse_power();
  }

  // power := primary ('^' unary)?   (right-associative; -2^2 == -(2^2), 2^-3 == 2^(-3))
  void parse_power() {
    parse_primary();
    if (cur_.kind == TokenKind::Caret) {
      advance();
      parse_unary();
      emit(OpCode::Pow, 0, 2, 1);
    }
  }

  // primary := NUMBER | IDENT | IDENT '(' arg_list? ')' | '(' expr ')'
  void parse_primary() {
    if (cur_.kind == TokenKind::Number) {
      const double value = cur_.number;
      advance();
      emit(OpCode::PushConst, intern_const(value), 0, 1);
      return;
    }

    if (cur_.kind == TokenKind::Ident) {
      const Token ident = cur_;
      advance();
      if (cur_.kind == TokenKind::LParen) {
        parse_call(ident);
        return;
      }
      const int var_idx = find_var(ident.text);
      if (var_idx < 0) {
        throw std::invalid_argument(
            "ScalarExpr: unknown identifier '" + ident.text +
            "' at position " + std::to_string(ident.pos));
      }
      emit(OpCode::PushVar, static_cast<std::uint8_t>(var_idx), 0, 1);
      return;
    }

    if (cur_.kind == TokenKind::LParen) {
      const std::size_t open_pos = cur_.pos;
      advance();
      parse_expr();
      if (cur_.kind != TokenKind::RParen) {
        throw std::invalid_argument(
            "ScalarExpr: unmatched '(' at position " + std::to_string(open_pos));
      }
      advance();
      return;
    }

    if (cur_.kind == TokenKind::RParen) {
      throw std::invalid_argument(
          "ScalarExpr: unmatched ')' at position " + std::to_string(cur_.pos));
    }
    if (cur_.kind == TokenKind::End) {
      throw std::invalid_argument(
          "ScalarExpr: unexpected end of expression at position " +
          std::to_string(cur_.pos));
    }
    throw std::invalid_argument(
        "ScalarExpr: unexpected token '" + cur_.text +
        "' at position " + std::to_string(cur_.pos));
  }

  void parse_call(const Token& ident) {
    const BuiltinFunc* fn = find_builtin(ident.text);
    if (fn == nullptr) {
      throw std::invalid_argument(
          "ScalarExpr: unknown function '" + ident.text +
          "' at position " + std::to_string(ident.pos));
    }

    const std::size_t open_pos = cur_.pos;
    advance();  // consume '('

    int argc = 0;
    if (cur_.kind != TokenKind::RParen) {
      parse_expr();
      ++argc;
      while (cur_.kind == TokenKind::Comma) {
        advance();
        parse_expr();
        ++argc;
      }
    }

    if (cur_.kind != TokenKind::RParen) {
      throw std::invalid_argument(
          "ScalarExpr: unmatched '(' in call to '" + ident.text +
          "' at position " + std::to_string(open_pos));
    }
    advance();  // consume ')'

    if (argc != fn->arity) {
      throw std::invalid_argument(
          "ScalarExpr: function '" + ident.text + "' expects " +
          std::to_string(fn->arity) + " argument(s), got " +
          std::to_string(argc));
    }

    emit(fn->code, 0, fn->arity, 1);
  }

  Lexer lexer_;
  const std::vector<std::string>& var_names_;
  Token cur_{};
  CompiledExpr program_{};
  int stack_depth_{0};
};

}  // namespace

ScalarExpr::ScalarExpr(CompiledExpr program, std::string formula,
                       std::vector<std::string> variables)
    : program_(program),
      formula_(std::move(formula)),
      variables_(std::move(variables)) {}

ScalarExpr ScalarExpr::compile(const std::string& formula,
                               const std::vector<std::string>& var_names) {
  validate_var_names(var_names);
  Parser parser(formula, var_names);
  CompiledExpr program = parser.parse();
  return ScalarExpr(program, formula, var_names);
}

double ScalarExpr::eval(std::initializer_list<double> vars) const {
  if (vars.size() != variables_.size()) {
    throw std::invalid_argument(
        "ScalarExpr::eval: expected " + std::to_string(variables_.size()) +
        " variable(s), got " + std::to_string(vars.size()));
  }
  return program_.eval(vars.size() == 0 ? nullptr : vars.begin());
}

}  // namespace alouette
