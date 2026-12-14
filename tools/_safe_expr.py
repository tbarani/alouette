# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file
\brief Restricted AST-based mathematical expression parser for SymPy.
\author Tommaso Barani
"""
from __future__ import annotations

import ast
import operator
import sympy as sp

DEFAULT_ALLOWED_FUNCS: dict[str, object] = {
    "sin": sp.sin,
    "cos": sp.cos,
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "tanh": sp.tanh,
    "Abs": sp.Abs,
}

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(
    node: ast.AST,
    symbols: dict[str, sp.Basic],
    funcs: dict[str, object],
    *,
    allow_unknown_symbols: bool,
) -> sp.Basic:
    r"""Recursively evaluate a restricted AST node into a SymPy expression.

    \param node AST node to convert.
    \param symbols Mapping of known symbol names to SymPy objects.
    \param funcs Mapping of allowed function names to callables.
    \param allow_unknown_symbols Whether unknown names become fresh SymPy symbols.
    \return Parsed SymPy expression.
    """
    if isinstance(node, ast.Expression):
        return _eval_node(
            node.body, symbols, funcs, allow_unknown_symbols=allow_unknown_symbols
        )

    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported binary operator '{type(node.op).__name__}'")
        left = _eval_node(
            node.left, symbols, funcs, allow_unknown_symbols=allow_unknown_symbols
        )
        right = _eval_node(
            node.right, symbols, funcs, allow_unknown_symbols=allow_unknown_symbols
        )
        return op(left, right)

    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported unary operator '{type(node.op).__name__}'")
        operand = _eval_node(
            node.operand, symbols, funcs, allow_unknown_symbols=allow_unknown_symbols
        )
        return op(operand)

    if isinstance(node, ast.Constant):
        val = node.value
        if isinstance(val, bool) or type(val) not in (int, float):
            raise ValueError(f"Unsupported constant of type '{type(val).__name__}'")
        return sp.Integer(val) if type(val) is int else sp.Float(val)

    if isinstance(node, ast.Name):
        if node.id in symbols:
            return symbols[node.id]
        if allow_unknown_symbols:
            return sp.Symbol(node.id)
        raise ValueError(f"Unknown symbol '{node.id}' in expression")

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct function calls by name are allowed")
        if node.keywords:
            raise ValueError("Keyword arguments are not allowed in expressions")
        if any(isinstance(arg, ast.Starred) for arg in node.args):
            raise ValueError("Starred arguments are not allowed in expressions")
        if node.func.id not in funcs:
            raise ValueError(f"Disallowed function '{node.func.id}' in expression")
        args = [
            _eval_node(arg, symbols, funcs, allow_unknown_symbols=allow_unknown_symbols)
            for arg in node.args
        ]
        return funcs[node.func.id](*args)

    raise ValueError(f"Unsupported AST node '{type(node).__name__}' in expression")


def safe_parse_expr(
    expr_str: str,
    locals_map: dict[str, sp.Basic] | None = None,
    allowed_funcs: dict[str, object] | None = None,
    *,
    allow_unknown_symbols: bool = True,
) -> sp.Basic:
    r"""Parse a mathematical expression string via a strict AST allowlist.

    \param expr_str Mathematical expression string to parse.
    \param locals_map Optional mapping of variable names to SymPy objects.
    \param allowed_funcs Optional mapping of allowed function names to callables.
    \param allow_unknown_symbols Whether unknown names become fresh SymPy symbols.
    \return Parsed SymPy expression.
    """
    if not isinstance(expr_str, str) or not expr_str.strip():
        raise ValueError("Expression must be a non-empty string")
    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression syntax: {exc}") from exc

    symbols = {} if locals_map is None else locals_map
    funcs = DEFAULT_ALLOWED_FUNCS if allowed_funcs is None else allowed_funcs
    return _eval_node(
        tree, symbols, funcs, allow_unknown_symbols=allow_unknown_symbols
    )
