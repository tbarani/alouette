#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""
\\file codegen_physics.py
\\brief Generate single-source portable Kokkos C++20 physics models from Schema v2 JSON.
\\author Tommaso Barani
"""

import argparse
import ast
import json
import math
from pathlib import Path
import re
import subprocess
import sys

try:
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        parse_expr,
        standard_transformations,
    )
except ImportError:
    sys.stderr.write(
        "ERROR: sympy is required for physics codegen "
        "(install via the spack env or `pip install sympy`).\n"
    )
    raise

## Physics plugin C ABI version emitted when `--plugin` is requested.
ALOUETTE_PHYSICS_PLUGIN_ABI = 1

## Maximum integer exponent expanded to explicit multiplications.
_MAX_INLINE_POW = 8

## Reserved identifiers that cannot be used as variable or parameter names.
_RESERVED_NAMES = frozenset({
    "auto", "bool", "case", "class", "const", "default", "double", "else",
    "false", "for", "if", "int", "namespace", "return", "struct", "switch",
    "throw", "true", "void", "Params", "Model", "Field", "Fields",
    "ConstFields", "FieldDerivatives", "SpectralGrid2D", "ExecutionKind",
    "MemSpace", "Exec",
})

## Coordinate symbols allowed in manufactured source expressions.
_SOURCE_COORDS = frozenset({"x", "y", "z", "t"})

## Valid C++ identifier pattern (forbids leading underscores by policy).
_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


class CodegenError(Exception):
    """Raised when a physics specification is invalid or unsafe."""


class _Clamp(sp.Function):
    """SymPy clamp(expr, lo, hi) with piecewise unit derivative on (lo, hi)."""

    nargs = 3

    def fdiff(self, argindex=1):
        """Return derivative of clamp(x, lo, hi) with respect to argument `argindex`.

        \\param argindex 1-based argument index.
        \\return Piecewise derivative expression.
        """
        if argindex == 1:
            val, lo, hi = self.args
            return sp.Piecewise(
                (sp.Integer(1), sp.And(val > lo, val < hi)),
                (sp.Integer(0), True),
            )
        raise sp.core.function.ArgumentIndexError(self, argindex)


def _h3(phi):
    """Moelans cubic interpolation polynomial h3(phi) = phi^2 (3 - 2 phi)."""
    return phi**2 * (3 - 2 * phi)


def _h5(phi):
    """Quintic interpolation polynomial h5(phi) = phi^3 (10 - 15 phi + 6 phi^2)."""
    return phi**3 * (10 - 15 * phi + 6 * phi**2)


def _double_well_g(phi):
    """Standard double-well barrier g(phi) = phi^2 (1 - phi)^2."""
    return phi**2 * (1 - phi)**2


def _mix(h, a, b):
    """Linear mixture mix(h, a, b) = (1 - h) * a + h * b."""
    return (1 - h) * a + h * b


## Allowed elementary function calls inside safe_parse().
_SAFE_FUNCTIONS = {
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tanh": sp.tanh,
    "Abs": sp.Abs,
    "Min": sp.Min,
    "Max": sp.Max,
    "clamp": _Clamp,
    "h3": _h3,
    "h5": _h5,
    "g": _double_well_g,
    "mix": _mix,
    "diff": sp.diff,
}

## Allowed AST node classes for expression validation.
_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Constant,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.UAdd,
    ast.USub,
)

## Mapping of SymPy elementary function names to portable Kokkos math calls.
_KOKKOS_UNARY_FUNCS = {
    "exp": "Kokkos::exp",
    "log": "Kokkos::log",
    "sqrt": "Kokkos::sqrt",
    "sin": "Kokkos::sin",
    "cos": "Kokkos::cos",
    "tanh": "Kokkos::tanh",
    "Abs": "Kokkos::fabs",
}


def _validate_identifier(name, context):
    """Validate that `name` is a safe C++ identifier without leading underscore.

    \\param name Identifier string to check.
    \\param context Description of where the name came from.
    \\return The validated identifier string.
    """
    if not isinstance(name, str) or not _IDENT_RE.match(name):
        raise CodegenError(
            f"{context}: invalid identifier {name!r} "
            "(must start with an ASCII letter and contain only [A-Za-z0-9_])"
        )
    if name in _RESERVED_NAMES:
        raise CodegenError(f"{context}: identifier {name!r} is reserved")
    if len(name) > 1 and name[0] == "x" and name[1:].isdigit():
        raise CodegenError(
            f"{context}: identifier {name!r} collides with CSE temporaries (x0, x1, ...)"
        )
    return name


def _validate_ast(tree, allowed_symbols, context):
    """Walk parsed Python AST and reject any unsafe construct or unknown name.

    \\param tree Parsed `ast.Expression` node.
    \\param allowed_symbols Set of declared variable/aux/parameter symbol names.
    \\param context Label used in error diagnostics.
    """
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise CodegenError(
                f"{context}: disallowed expression syntax {type(node).__name__!r}"
            )
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise CodegenError(
                    f"{context}: disallowed literal {node.value!r} (only int/float allowed)"
                )
            if isinstance(node.value, float) and not math.isfinite(node.value):
                raise CodegenError(f"{context}: non-finite literal {node.value!r}")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise CodegenError(f"{context}: only direct calls to safe functions are allowed")
            if node.func.id.startswith("_") or node.func.id not in _SAFE_FUNCTIONS:
                raise CodegenError(
                    f"{context}: disallowed function call {node.func.id!r}"
                )
            if node.keywords:
                raise CodegenError(
                    f"{context}: keyword arguments are not allowed in {node.func.id!r}"
                )
            if node.func.id == "clamp" and len(node.args) != 3:
                raise CodegenError(f"{context}: clamp() requires exactly 3 arguments")
            if node.func.id in ("h3", "h5", "g") and len(node.args) != 1:
                raise CodegenError(f"{context}: {node.func.id}() requires exactly 1 argument")
            if node.func.id == "mix" and len(node.args) != 3:
                raise CodegenError(f"{context}: mix() requires exactly 3 arguments")
            if node.func.id == "diff" and len(node.args) < 2:
                raise CodegenError(f"{context}: diff() requires at least 2 arguments")
        elif isinstance(node, ast.Name):
            if node.id.startswith("_"):
                raise CodegenError(
                    f"{context}: identifier starting with '_' is disallowed: {node.id!r}"
                )
            if node.id not in allowed_symbols and node.id not in _SAFE_FUNCTIONS:
                raise CodegenError(
                    f"{context}: unknown symbol {node.id!r}"
                )


def _validate_sympy_node(expr, allowed_symbols, context):
    """Ensure a parsed SymPy expression contains only supported nodes and symbols.

    \\param expr SymPy expression to inspect.
    \\param allowed_symbols Mapping/set of permitted symbol names.
    \\param context Label used in error diagnostics.
    """
    for sym in expr.free_symbols:
        if sym.name not in allowed_symbols:
            raise CodegenError(
                f"{context}: unexpected free symbol {sym.name!r} after parsing"
            )
    for node in sp.preorder_traversal(expr):
        if node.is_Number or node.is_Symbol:
            continue
        if isinstance(node, (sp.Add, sp.Mul, sp.Pow, _Clamp, sp.Min, sp.Max)):
            continue
        if isinstance(node, (sp.Piecewise, sp.And, sp.Or, sp.core.relational.Relational)):
            continue
        if node in (sp.true, sp.false):
            continue
        if type(node).__name__ == "ExprCondPair":
            continue
        if type(node).__name__ in _KOKKOS_UNARY_FUNCS:
            continue
        raise CodegenError(
            f"{context}: unsupported SymPy node {type(node).__name__!r} in {expr}"
        )


def safe_parse(expr_value, local_symbols, context="expression", expr_macros=None):
    """Safely parse a mathematical expression string or number into SymPy.

    Never invokes raw `sp.sympify()`. Validates tokens and AST before parsing
    with empty `__builtins__` and a strict whitelist of symbols and functions.

    \\param expr_value Expression text (`str`) or numeric literal (`int`/`float`).
    \\param local_symbols Dict mapping declared symbol names to SymPy objects.
    \\param context Label used in error diagnostics.
    \\param expr_macros Optional dict mapping named subexpression names to SymPy exprs.
    \\return Validated SymPy expression.
    """
    if isinstance(expr_value, bool):
        raise CodegenError(f"{context}: boolean literal is not a valid math expression")
    if isinstance(expr_value, (int, float)):
        if not math.isfinite(float(expr_value)):
            raise CodegenError(f"{context}: non-finite number {expr_value!r}")
        if isinstance(expr_value, int):
            return sp.Integer(expr_value)
        return sp.Float(expr_value)
    if not isinstance(expr_value, str):
        raise CodegenError(
            f"{context}: expected string or number, got {type(expr_value).__name__}"
        )
    text = expr_value.strip()
    if not text:
        raise CodegenError(f"{context}: empty expression")

    allowed_names = set(local_symbols.keys())
    if expr_macros:
        allowed_names.update(expr_macros.keys())

    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise CodegenError(f"{context}: syntax error in {text!r}: {exc}") from exc

    _validate_ast(tree, allowed_names, context)

    # Extra check: reject any Name used in non-call position that is only a function.
    call_funcs = {
        node.func for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node not in call_funcs:
            if node.id not in allowed_names:
                raise CodegenError(
                    f"{context}: function name {node.id!r} cannot be used as a value"
                )

    safe_locals = dict(local_symbols)
    if expr_macros:
        safe_locals.update(expr_macros)
    safe_locals.update(_SAFE_FUNCTIONS)

    safe_globals = {
        "__builtins__": {},
        "Integer": sp.Integer,
        "Float": sp.Float,
        "Rational": sp.Rational,
        "Symbol": sp.Symbol,
    }

    try:
        expr = parse_expr(
            text,
            local_dict=safe_locals,
            global_dict=safe_globals,
            transformations=standard_transformations,
            evaluate=True,
        )
    except CodegenError:
        raise
    except Exception as exc:
        raise CodegenError(f"{context}: failed to parse {text!r}: {exc}") from exc

    if not isinstance(expr, sp.Basic):
        raise CodegenError(f"{context}: expression did not evaluate to a SymPy value")

    _validate_sympy_node(expr, set(local_symbols.keys()), context)
    return expr


def _render_condition(cond, sym_map):
    """Render a SymPy boolean/relational condition to C++."""
    if cond is sp.true or cond is True:
        return "true"
    if cond is sp.false or cond is False:
        return "false"
    if isinstance(cond, sp.And):
        return "(" + " && ".join(_render_condition(a, sym_map) for a in cond.args) + ")"
    if isinstance(cond, sp.Or):
        return "(" + " || ".join(_render_condition(a, sym_map) for a in cond.args) + ")"
    if isinstance(cond, sp.StrictGreaterThan):
        return f"({to_kokkos(cond.lhs, sym_map)} > {to_kokkos(cond.rhs, sym_map)})"
    if isinstance(cond, sp.StrictLessThan):
        return f"({to_kokkos(cond.lhs, sym_map)} < {to_kokkos(cond.rhs, sym_map)})"
    if isinstance(cond, sp.GreaterThan):
        return f"({to_kokkos(cond.lhs, sym_map)} >= {to_kokkos(cond.rhs, sym_map)})"
    if isinstance(cond, sp.LessThan):
        return f"({to_kokkos(cond.lhs, sym_map)} <= {to_kokkos(cond.rhs, sym_map)})"
    if isinstance(cond, sp.Equality):
        return f"({to_kokkos(cond.lhs, sym_map)} == {to_kokkos(cond.rhs, sym_map)})"
    if isinstance(cond, sp.Unequality):
        return f"({to_kokkos(cond.lhs, sym_map)} != {to_kokkos(cond.rhs, sym_map)})"
    raise CodegenError(f"unsupported condition node {type(cond).__name__!r} in {cond}")


def to_kokkos(expr, sym_map):
    """Render a SymPy expression as a portable Kokkos C++20 double expression.

    \\param expr SymPy expression to render.
    \\param sym_map Mapping from SymPy symbol name to C++ expression text.
    \\return Portable C++20 expression string using `Kokkos::*` math.
    """
    if isinstance(expr, (int, float)):
        return repr(float(expr))
    if expr.is_Number:
        if expr.is_Integer:
            return f"{int(expr)}.0"
        if expr.is_Rational:
            return f"({int(expr.p)}.0 / {int(expr.q)}.0)"
        val = float(expr)
        if not math.isfinite(val):
            raise CodegenError(f"non-finite numeric constant {expr!r} in code emission")
        return repr(val)
    if expr.is_Symbol:
        return sym_map.get(expr.name, expr.name)
    if expr.is_Add:
        return "(" + " + ".join(to_kokkos(a, sym_map) for a in expr.args) + ")"
    if expr.is_Mul:
        return "(" + " * ".join(to_kokkos(a, sym_map) for a in expr.args) + ")"
    if expr.is_Pow:
        base, exp = expr.as_base_exp()
        b_txt = to_kokkos(base, sym_map)
        if exp.is_Integer:
            ival = int(exp)
            if ival == 0:
                return "1.0"
            if ival == 1:
                return f"({b_txt})"
            if 2 <= ival <= _MAX_INLINE_POW:
                return "(" + " * ".join(f"({b_txt})" for _ in range(ival)) + ")"
            if ival == -1:
                return f"(1.0 / ({b_txt}))"
            if -_MAX_INLINE_POW <= ival <= -2:
                denom = " * ".join(f"({b_txt})" for _ in range(-ival))
                return f"(1.0 / ({denom}))"
        return f"Kokkos::pow({b_txt}, {to_kokkos(exp, sym_map)})"
    if isinstance(expr, _Clamp):
        v, lo, hi = (to_kokkos(a, sym_map) for a in expr.args)
        return f"alouette_clamp({v}, {lo}, {hi})"
    if isinstance(expr, sp.Min):
        args = [to_kokkos(a, sym_map) for a in expr.args]
        acc = args[0]
        for nxt in args[1:]:
            acc = f"Kokkos::fmin({acc}, {nxt})"
        return acc
    if isinstance(expr, sp.Max):
        args = [to_kokkos(a, sym_map) for a in expr.args]
        acc = args[0]
        for nxt in args[1:]:
            acc = f"Kokkos::fmax({acc}, {nxt})"
        return acc
    if isinstance(expr, sp.Piecewise):
        result = "0.0"
        for body, cond in reversed(expr.args):
            b_txt = to_kokkos(body, sym_map)
            if cond is sp.true or cond is True:
                result = b_txt
            else:
                c_txt = _render_condition(cond, sym_map)
                result = f"({c_txt} ? ({b_txt}) : ({result}))"
        return result
    fname = type(expr).__name__
    if fname in _KOKKOS_UNARY_FUNCS:
        return f"{_KOKKOS_UNARY_FUNCS[fname]}({to_kokkos(expr.args[0], sym_map)})"
    raise CodegenError(f"unsupported expression node {fname!r} in {expr}")


def cse_lines(exprs, sym_map, indent="    ", prefix="cse_"):
    """Emit shared CSE temporaries and rendered expressions using Kokkos math.

    \\param exprs Sequence of SymPy expressions.
    \\param sym_map Mapping from SymPy symbol names to C++ expressions.
    \\param indent Leading whitespace for each generated line.
    \\param prefix Prefix for generated CSE temporary variable names.
    \\return Pair `(declaration_lines, rendered_exprs)`.
    """
    if not exprs:
        return [], []
    reps, reduced = sp.cse(
        exprs,
        symbols=sp.numbered_symbols(prefix),
        optimizations="basic",
    )
    if not isinstance(reduced, (list, tuple)):
        reduced = [reduced]
    lines = [
        f"{indent}const double {sym} = {to_kokkos(sub, sym_map)};"
        for sym, sub in reps
    ]
    return lines, [to_kokkos(r, sym_map) for r in reduced]


def _normalize_v1_to_v2(raw):
    """Convert a Schema v1 `free_energies/*.json` dict into Schema v2 format.

    \\param raw Parsed Schema v1 JSON object.
    \\return Normalized Schema v2 dict.
    """
    name = raw.get("name")
    if not name:
        raise CodegenError("Schema v1 spec is missing required 'name'")
    nonconserved = list(raw.get("nonconserved", []))
    conserved = list(raw.get("conserved", []))
    params = dict(raw.get("parameters", {}))
    kappas = raw.get("gradient_coeff", {})
    mobilities = raw.get("mobility", {})
    stabilizations = raw.get("stabilization", {})

    variables = []
    for fld in nonconserved:
        variables.append({
            "name": fld,
            "kind": "nonconserved",
            "mobility": mobilities.get(fld, 1.0),
            "kappa": kappas.get(fld, 0.0),
            "stabilization": stabilizations.get(fld, 0.0),
        })
    for fld in conserved:
        variables.append({
            "name": fld,
            "kind": "conserved",
            "mobility": mobilities.get(fld, 1.0),
            "kappa": kappas.get(fld, 0.0),
            "stabilization": stabilizations.get(fld, 0.0),
        })

    v2 = {
        "schema_version": 2,
        "name": name,
        "variables": variables,
        "parameters": params,
    }
    if "description" in raw:
        v2["description"] = raw["description"]
    if "helmholtz" in raw:
        v2["helmholtz"] = raw["helmholtz"]
    if "source" in raw:
        v2["source"] = raw["source"]
    if "grand_potential" in raw:
        gp_raw = raw["grand_potential"]
        interp_raw = gp_raw.get("interpolation", {})
        phases_v2 = {}
        for pname, pspec in gp_raw.get("phases", {}).items():
            entry = {"f": pspec["f"]}
            if "interpolation" in pspec:
                entry["interpolation"] = pspec["interpolation"]
            elif pname in interp_raw:
                entry["interpolation"] = interp_raw[pname]
            phases_v2[pname] = entry
        gp_v2 = {
            "composition_field": gp_raw.get("composition_field"),
            "phases": phases_v2,
            "mobility": gp_raw.get("mobility", 1.0),
        }
        if "reference_diffusivity" in gp_raw:
            gp_v2["ref_diffusivity"] = gp_raw["reference_diffusivity"]
        v2["grand_potential"] = gp_v2
    return v2


def _cpp_string_literal(text):
    """Encode arbitrary UTF-8 text as a safe escaped C++ string literal.

    \\param text Input string.
    \\return Quoted C++ string literal.
    """
    escaped = (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _format_double_literal(val):
    """Format a finite float as a valid C++ double literal."""
    if not math.isfinite(val):
        raise CodegenError(f"non-finite default parameter value {val!r}")
    if val == 0.0:
        return "0.0"
    txt = repr(float(val))
    if "." not in txt and "e" not in txt and "E" not in txt:
        txt += ".0"
    return txt


def _parse_and_validate_spec(spec):
    """Parse a Schema v2 spec into a verified symbolic IR dictionary.

    \\param spec Schema v2 JSON object.
    \\return Validated intermediate representation dict.
    """
    if spec.get("schema_version") != 2:
        raise CodegenError(
            f"expected schema_version == 2, got {spec.get('schema_version')!r}"
        )
    name = _validate_identifier(spec.get("name"), "spec.name")
    ir = {
        "name": name,
        "class_name": f"Physics_{name}",
        "raw_spec": spec,
        "parameters": {},
        "variables": [],
        "auxiliary": [],
        "expressions": {},
        "has_model": False,
        "has_grand_potential": False,
        "has_jacobian": False,
        "has_source": False,
        "needs_gradients": False,
        "derived": {},
    }

    # --- Parameters ---
    raw_params = spec.get("parameters", {})
    if not isinstance(raw_params, dict):
        raise CodegenError("parameters must be a JSON object")
    param_syms = {}
    param_vals = {}
    for pname, pval in raw_params.items():
        _validate_identifier(pname, f"parameters.{pname}")
        if isinstance(pval, bool) or not isinstance(pval, (int, float)):
            raise CodegenError(f"parameters.{pname}: expected numeric value")
        fval = float(pval)
        if not math.isfinite(fval):
            raise CodegenError(f"parameters.{pname}: non-finite default value")
        ir["parameters"][pname] = fval
        param_syms[pname] = sp.Symbol(pname, real=True)
        param_vals[param_syms[pname]] = fval

    # --- Jacobian / constitutive block (optional; may be standalone) ---
    if "jacobian" in spec:
        ir["has_jacobian"] = True
        ir["jacobian"] = _build_jacobian_ir(spec["jacobian"], param_syms)

    # --- Model variables (optional if jacobian-only) ---
    raw_vars = spec.get("variables", [])
    if raw_vars:
        ir["has_model"] = True
        _build_model_ir(ir, spec, param_syms, param_vals)
    elif not ir["has_jacobian"]:
        raise CodegenError("spec must define at least 'variables' or 'jacobian'")

    return ir


def _build_jacobian_ir(jsec, param_syms):
    """Parse and symbolically differentiate a Schema v2 `jacobian` section.

    \\param jsec The `jacobian` JSON dict.
    \\param param_syms Dict of top-level parameter symbols.
    \\return Verified Jacobian IR dict.
    """
    if not isinstance(jsec, dict):
        raise CodegenError("jacobian must be a JSON object")
    var_names = list(jsec.get("vars", []))
    if not var_names:
        raise CodegenError("jacobian.vars must be a non-empty list")
    var_syms = {}
    for vn in var_names:
        _validate_identifier(vn, f"jacobian.vars.{vn}")
        var_syms[vn] = sp.Symbol(vn, real=True)

    all_syms = dict(param_syms)
    all_syms.update(var_syms)

    macros = {}
    raw_exprs = jsec.get("expressions", {})
    if not isinstance(raw_exprs, dict):
        raise CodegenError("jacobian.expressions must be a JSON object")
    for ename, etxt in raw_exprs.items():
        _validate_identifier(ename, f"jacobian.expressions.{ename}")
        macros[ename] = safe_parse(
            etxt, all_syms, context=f"jacobian.expressions.{ename}", expr_macros=macros
        )

    raw_laws = jsec.get("laws", {})
    if not isinstance(raw_laws, dict) or not raw_laws:
        raise CodegenError("jacobian.laws must be a non-empty JSON object")
    laws = {}
    for lname, ltxt in raw_laws.items():
        _validate_identifier(lname, f"jacobian.laws.{lname}")
        laws[lname] = safe_parse(
            ltxt, all_syms, context=f"jacobian.laws.{lname}", expr_macros=macros
        )

    clamped_var = jsec.get("clamped_var")
    if clamped_var is not None and clamped_var not in var_syms:
        raise CodegenError(f"jacobian.clamped_var {clamped_var!r} not in jacobian.vars")

    raw_chain = jsec.get("chain_vars", {})
    chain_vars = {}
    for wrt, mappings in raw_chain.items():
        if wrt not in var_syms:
            raise CodegenError(f"jacobian.chain_vars.{wrt}: not in jacobian.vars")
        parsed_map = {}
        extra_syms = {}
        for dep, weight_name in mappings.items():
            if dep not in var_syms:
                raise CodegenError(
                    f"jacobian.chain_vars.{wrt}.{dep}: not in jacobian.vars"
                )
            # Allow simple symbolic weight like 'ds' or '-ds'.
            if isinstance(weight_name, str):
                base_name = weight_name.lstrip("-")
                _validate_identifier(base_name, f"jacobian.chain_vars.{wrt}.{dep}")
                if base_name not in extra_syms:
                    extra_syms[base_name] = sp.Symbol(base_name, real=True)
                parsed_map[dep] = safe_parse(
                    weight_name,
                    {**all_syms, **extra_syms},
                    context=f"jacobian.chain_vars.{wrt}.{dep}",
                )
            else:
                parsed_map[dep] = safe_parse(
                    weight_name, all_syms, context=f"jacobian.chain_vars.{wrt}.{dep}"
                )
        chain_vars[wrt] = parsed_map

    outputs = {}
    diff_spec = jsec.get("differentiate", {})
    for lname, lexpr in laws.items():
        outputs[lname] = lexpr
        wrt_list = diff_spec.get(lname, [])
        for wrt in wrt_list:
            if wrt not in var_syms:
                raise CodegenError(
                    f"jacobian.differentiate.{lname}: unknown variable {wrt!r}"
                )
            deriv = sp.diff(lexpr, var_syms[wrt])
            if wrt in chain_vars:
                for dep, weight in chain_vars[wrt].items():
                    deriv += sp.diff(lexpr, var_syms[dep]) * weight
            outputs[f"{lname}_{wrt}"] = sp.simplify(deriv)

    harmonic_expr = None
    if "harmonic" in jsec:
        a_sym, b_sym = sp.symbols("a b", real=True)
        harmonic_expr = safe_parse(
            jsec["harmonic"],
            {"a": a_sym, "b": b_sym},
            context="jacobian.harmonic",
        )

    return {
        "vars": var_names,
        "var_syms": var_syms,
        "macros": macros,
        "laws": laws,
        "outputs": outputs,
        "diff_spec": diff_spec,
        "clamped_var": clamped_var,
        "chain_vars": chain_vars,
        "harmonic": harmonic_expr,
    }


def _eval_at_defaults(expr, param_vals, context):
    """Evaluate a parameter-only expression at default parameter values."""
    try:
        val = expr.subs(param_vals)
        if val.free_symbols:
            raise CodegenError(
                f"{context}: expression depends on non-parameter symbols {sorted(s.name for s in val.free_symbols)}"
            )
        fval = float(val)
    except CodegenError:
        raise
    except Exception as exc:
        raise CodegenError(f"{context}: failed numeric evaluation: {exc}") from exc
    if not math.isfinite(fval):
        raise CodegenError(f"{context}: non-finite default value {fval!r}")
    return fval


def _build_model_ir(ir, spec, param_syms, param_vals):
    """Populate `ir` with validated Model equations, fluxes, and grand potential.

    \\param ir Mutable IR dictionary.
    \\param spec Schema v2 spec JSON object.
    \\param param_syms Dict mapping parameter name to SymPy Symbol.
    \\param param_vals Dict mapping parameter SymPy Symbol to default float value.
    """
    raw_vars = spec["variables"]
    if not isinstance(raw_vars, list) or not raw_vars:
        raise CodegenError("variables must be a non-empty list")

    # Separate nonconserved first, then conserved (Model.h fixed layout invariant).
    seen_vars = set()
    nc_entries = []
    con_entries = []
    for idx, ventry in enumerate(raw_vars):
        if not isinstance(ventry, dict):
            raise CodegenError(f"variables[{idx}] must be an object")
        vname = _validate_identifier(ventry.get("name"), f"variables[{idx}].name")
        if vname in seen_vars:
            raise CodegenError(f"variables[{idx}]: duplicate variable {vname!r}")
        if vname in param_syms:
            raise CodegenError(
                f"variables[{idx}]: variable {vname!r} collides with parameter of same name"
            )
        seen_vars.add(vname)
        kind = ventry.get("kind")
        if kind == "nonconserved":
            nc_entries.append(ventry)
        elif kind == "conserved":
            con_entries.append(ventry)
        else:
            raise CodegenError(
                f"variables[{idx}] ({vname}): kind must be 'nonconserved' or 'conserved', got {kind!r}"
            )

    # Preserve nonconserved-before-conserved layout strictly.
    ordered_entries = nc_entries + con_entries
    field_names = [e["name"] for e in ordered_entries]
    field_syms = {fn: sp.Symbol(fn, real=True) for fn in field_names}
    field_index = {fn: i for i, fn in enumerate(field_names)}
    ir["n_nonconserved"] = len(nc_entries)
    ir["n_conserved"] = len(con_entries)
    ir["field_names"] = field_names
    ir["field_syms"] = field_syms
    ir["field_index"] = field_index

    # --- Auxiliary variables ---
    aux_syms = {}
    aux_defs = {}
    aux_order = []
    raw_aux = spec.get("auxiliary", [])
    if not isinstance(raw_aux, list):
        raise CodegenError("auxiliary must be a list of {'name', 'expr'} objects")
    for idx, aentry in enumerate(raw_aux):
        if not isinstance(aentry, dict):
            raise CodegenError(f"auxiliary[{idx}] must be an object")
        aname = _validate_identifier(aentry.get("name"), f"auxiliary[{idx}].name")
        if aname in seen_vars or aname in param_syms or aname in aux_syms:
            raise CodegenError(f"auxiliary[{idx}]: name {aname!r} already declared")
        scope = {**param_syms, **field_syms, **aux_syms}
        aexpr = safe_parse(aentry.get("expr"), scope, context=f"auxiliary[{idx}].expr")
        aux_syms[aname] = sp.Symbol(aname, real=True)
        aux_defs[aname] = aexpr
        aux_order.append(aname)
        ir["auxiliary"].append((aname, aexpr))

    # Full substitution map from auxiliary symbols to field/parameter expressions.
    aux_full_subs = {}
    for aname in aux_order:
        aux_full_subs[aux_syms[aname]] = aux_defs[aname].subs(aux_full_subs)

    # --- Named helper expressions (macros) ---
    base_scope = {**param_syms, **field_syms, **aux_syms}
    macros = {}
    raw_exprs = spec.get("expressions", {})
    if not isinstance(raw_exprs, dict):
        raise CodegenError("expressions must be a JSON object")
    for ename, etxt in raw_exprs.items():
        _validate_identifier(ename, f"expressions.{ename}")
        if ename in base_scope:
            raise CodegenError(f"expressions.{ename}: collides with existing symbol")
        macros[ename] = safe_parse(
            etxt, base_scope, context=f"expressions.{ename}", expr_macros=macros
        )
    ir["expressions"] = macros

    # --- Gradient symbols for flux parsing ---
    grad_syms = {}
    for fn in field_names:
        gname = f"grad_{fn}"
        grad_syms[gname] = sp.Symbol(gname, real=True)
    for aname in aux_order:
        gname = f"grad_{aname}"
        grad_syms[gname] = sp.Symbol(gname, real=True)

    # --- Variable metadata (mobility, kappa, stabilization, flux, ref_diffusivity) ---
    for ventry in ordered_entries:
        vname = ventry["name"]
        kind = ventry["kind"]
        mob_expr = safe_parse(
            ventry.get("mobility", 1.0),
            {**param_syms, **field_syms, **aux_syms},
            context=f"variables.{vname}.mobility",
            expr_macros=macros,
        )
        kappa_expr = safe_parse(
            ventry.get("kappa", 0.0),
            param_syms,
            context=f"variables.{vname}.kappa",
        )
        stab_expr = safe_parse(
            ventry.get("stabilization", 0.0),
            param_syms,
            context=f"variables.{vname}.stabilization",
        )
        kappa_default = _eval_at_defaults(kappa_expr, param_vals, f"variables.{vname}.kappa")
        if kappa_default < 0.0:
            raise CodegenError(f"variables.{vname}.kappa default must be >= 0")
        stab_default = _eval_at_defaults(stab_expr, param_vals, f"variables.{vname}.stabilization")
        if stab_default < 0.0:
            raise CodegenError(f"variables.{vname}.stabilization default must be >= 0")
        mob_only_params = not (mob_expr.free_symbols - set(param_syms.values()))
        if mob_only_params:
            mob_default = _eval_at_defaults(mob_expr, param_vals, f"variables.{vname}.mobility")
            if mob_default < 0.0:
                raise CodegenError(f"variables.{vname}.mobility default must be >= 0")

        flux_expr = None
        ref_diff_expr = None
        if "flux" in ventry and ventry["flux"] is not None:
            if kind != "conserved":
                raise CodegenError(
                    f"variables.{vname}: flux is currently supported on conserved fields only"
                )
            flux_scope = {**param_syms, **field_syms, **aux_syms, **grad_syms}
            flux_expr = safe_parse(
                ventry["flux"],
                flux_scope,
                context=f"variables.{vname}.flux",
                expr_macros=macros,
            )
            ir["needs_gradients"] = True
            if "ref_diffusivity" in ventry and ventry["ref_diffusivity"] is not None:
                ref_diff_expr = safe_parse(
                    ventry["ref_diffusivity"],
                    param_syms,
                    context=f"variables.{vname}.ref_diffusivity",
                )
                ref_default = _eval_at_defaults(
                    ref_diff_expr, param_vals, f"variables.{vname}.ref_diffusivity"
                )
                if ref_default < 0.0:
                    raise CodegenError(
                        f"variables.{vname}.ref_diffusivity default must be >= 0"
                    )
            else:
                ref_diff_expr = sp.Integer(0)

        ir["variables"].append({
            "name": vname,
            "kind": kind,
            "index": field_index[vname],
            "mobility": mob_expr,
            "kappa": kappa_expr,
            "stabilization": stab_expr,
            "flux": flux_expr,
            "ref_diffusivity": ref_diff_expr,
        })

    # --- Helmholtz density ---
    if "helmholtz" in spec:
        helm_expr = safe_parse(
            spec["helmholtz"],
            base_scope,
            context="helmholtz",
            expr_macros=macros,
        )
    else:
        helm_expr = sp.Integer(0)
    ir["helmholtz_raw"] = helm_expr
    ir["helmholtz_expanded"] = helm_expr.subs(aux_full_subs)

    # --- Grand potential (arbitrary N >= 2 phases) ---
    if "grand_potential" in spec:
        ir["has_grand_potential"] = True
        gp_ir = _build_grand_potential_ir(
            spec["grand_potential"],
            ir,
            param_syms,
            param_vals,
            field_syms,
            aux_syms,
            aux_full_subs,
            macros,
        )
        ir["grand_potential"] = gp_ir
        if gp_ir["variable_mobility"]:
            ir["needs_gradients"] = True

    # --- Derived fields ---
    raw_derived = spec.get("derived", {})
    if not isinstance(raw_derived, dict):
        raise CodegenError("derived must be a JSON object")
    for dname, dtxt in raw_derived.items():
        if not isinstance(dname, str) or not dname:
            raise CodegenError("derived keys must be non-empty strings")
        dscope = {**param_syms, **field_syms, **aux_syms}
        if ir["has_grand_potential"]:
            dscope["mu"] = sp.Symbol("mu", real=True)
            dscope["omega"] = sp.Symbol("omega", real=True)
            dscope["chi"] = sp.Symbol("chi", real=True)
        dexpr = safe_parse(
            dtxt, dscope, context=f"derived.{dname}", expr_macros=macros
        )
        dexpr = dexpr.subs(aux_full_subs)
        if ir["has_grand_potential"]:
            gp_ir = ir["grand_potential"]
            dexpr = dexpr.subs({
                sp.Symbol("mu", real=True): gp_ir["mu_expr"],
                sp.Symbol("omega", real=True): gp_ir["omega_expr"],
                sp.Symbol("chi", real=True): gp_ir["chi_eff"],
            })
        ir["derived"][dname] = dexpr

    # --- Standard RHS & flux expressions ---
    ir["rhs_exprs"] = []
    ir["flux_exprs"] = {}
    ir["has_flux_flags"] = []
    ir["is_gp_comp"] = []

    gp_comp_name = ir["grand_potential"]["composition_field"] if ir["has_grand_potential"] else None
    for vinfo in ir["variables"]:
        vname = vinfo["name"]
        idx = vinfo["index"]
        vsym = field_syms[vname]
        is_gp_c = (vname == gp_comp_name)
        ir["is_gp_comp"].append(is_gp_c)

        if is_gp_c:
            gp_ir = ir["grand_potential"]
            if gp_ir["variable_mobility"]:
                ir["has_flux_flags"].append(True)
                ir["rhs_exprs"].append(None)  # -Dref * lap(c) handled specially
                ir["flux_exprs"][idx] = gp_ir["flux_expr"]
            else:
                ir["has_flux_flags"].append(False)
                # n_c = M * mu - D_ref * c (D_ref evaluated at runtime via ref_diff_expr)
                ir["rhs_exprs"].append(gp_ir["const_nc_expr"])
        elif vinfo["flux"] is not None:
            ir["has_flux_flags"].append(True)
            ir["rhs_exprs"].append(None)  # -A_ref * lap(u_idx) handled specially
            # Expand grad_<aux> via chain rule into sum_v (daux/dv) * grad_v.
            expanded_flux = vinfo["flux"]
            for aname in aux_order:
                gsym = grad_syms[f"grad_{aname}"]
                if gsym in expanded_flux.free_symbols:
                    a_full = aux_full_subs[aux_syms[aname]]
                    chain = sp.Integer(0)
                    for fn in field_names:
                        chain += sp.diff(a_full, field_syms[fn]) * grad_syms[f"grad_{fn}"]
                    expanded_flux = expanded_flux.subs(gsym, chain)
            expanded_flux = expanded_flux.subs(aux_full_subs)
            ir["flux_exprs"][idx] = expanded_flux
        elif vinfo["kind"] == "nonconserved":
            ir["has_flux_flags"].append(False)
            if ir["has_grand_potential"]:
                gp_ir = ir["grand_potential"]
                dbarrier = sp.diff(ir["helmholtz_raw"], vsym).subs(aux_full_subs)
                gp_force = sp.Integer(0)
                for pinfo in gp_ir["phases"]:
                    hp = sp.diff(pinfo["h_expr"], vsym)
                    gp_force += hp * pinfo["omega_at_mu"]
                rhs = -vinfo["mobility"].subs(aux_full_subs) * (dbarrier + gp_force)
            else:
                # Differentiate holding auxiliary variables fixed (e.g. df/dphi|_T),
                # then substitute auxiliary definitions T(u).
                dfdv = sp.diff(ir["helmholtz_raw"], vsym).subs(aux_full_subs)
                rhs = -vinfo["mobility"].subs(aux_full_subs) * dfdv
            ir["rhs_exprs"].append(rhs)
        else:
            # Standard conserved Cahn-Hilliard field: P = -M k^2, n = df/dv.
            ir["has_flux_flags"].append(False)
            dfdv = sp.diff(ir["helmholtz_raw"], vsym).subs(aux_full_subs)
            ir["rhs_exprs"].append(dfdv)

    # Full bulk density for Model::bulk_density().
    if ir["has_grand_potential"]:
        ir["bulk_density"] = ir["grand_potential"]["bulk_helmholtz"]
    else:
        ir["bulk_density"] = ir["helmholtz_expanded"]

    # Optional manufactured sources.
    raw_source = spec.get("source", {})
    if raw_source:
        if not isinstance(raw_source, dict):
            raise CodegenError("source must be a JSON object")
        coord_syms = {cn: sp.Symbol(cn, real=True) for cn in _SOURCE_COORDS}
        src_map = {}
        for sname, stxt in raw_source.items():
            if sname not in field_index:
                raise CodegenError(f"source.{sname}: unknown field")
            src_map[field_index[sname]] = safe_parse(
                stxt, {**param_syms, **coord_syms}, context=f"source.{sname}"
            )
        ir["has_source"] = True
        ir["source_exprs"] = src_map

    # Convenience metadata for auxiliary/grad symbols.
    ir["grad_syms"] = grad_syms


def _build_grand_potential_ir(
    gp_spec, ir, param_syms, param_vals, field_syms, aux_syms, aux_full_subs, macros
):
    """Symbolically construct an N-phase (N >= 2) grand-potential formulation.

    \\param gp_spec The `grand_potential` JSON object.
    \\param ir Parent model IR dict.
    \\param param_syms Parameter symbol map.
    \\param param_vals Parameter default value map.
    \\param field_syms Field symbol map.
    \\param aux_syms Auxiliary symbol map.
    \\param aux_full_subs Full substitution dict for auxiliary variables.
    \\param macros Named subexpression macros.
    \\return Grand-potential IR dict.
    """
    if not isinstance(gp_spec, dict):
        raise CodegenError("grand_potential must be a JSON object")
    comp_name = gp_spec.get("composition_field")
    if comp_name not in field_syms:
        raise CodegenError(
            f"grand_potential.composition_field {comp_name!r} is not a declared variable"
        )
    comp_idx = ir["field_index"][comp_name]
    if ir["variables"][comp_idx]["kind"] != "conserved":
        raise CodegenError(
            f"grand_potential.composition_field {comp_name!r} must be conserved"
        )
    c_sym = field_syms[comp_name]
    mu_sym = sp.Symbol("mu", real=True)

    raw_phases = gp_spec.get("phases", {})
    if not isinstance(raw_phases, dict) or len(raw_phases) < 2:
        raise CodegenError(
            f"grand_potential.phases requires at least 2 phases, got {len(raw_phases) if isinstance(raw_phases, dict) else 'non-object'}"
        )

    separate_interp = gp_spec.get("interpolation", {})
    interp_scope = {**param_syms, **field_syms, **aux_syms}
    phase_scope = {**param_syms, comp_name: c_sym}

    phases = []
    h_sum = sp.Integer(0)
    chi_eff = sp.Integer(0)
    c0_eff = sp.Integer(0)

    for pname, pentry in raw_phases.items():
        _validate_identifier(pname, f"grand_potential.phases.{pname}")
        if not isinstance(pentry, dict) or "f" not in pentry:
            raise CodegenError(
                f"grand_potential.phases.{pname}: must be an object with key 'f'"
            )
        f_expr = safe_parse(
            pentry["f"],
            phase_scope,
            context=f"grand_potential.phases.{pname}.f",
            expr_macros=macros,
        )
        interp_raw = pentry.get("interpolation", separate_interp.get(pname))
        if interp_raw is None:
            raise CodegenError(
                f"grand_potential.phases.{pname}: missing 'interpolation'"
            )
        h_expr = safe_parse(
            interp_raw,
            interp_scope,
            context=f"grand_potential.phases.{pname}.interpolation",
            expr_macros=macros,
        ).subs(aux_full_subs)
        if c_sym in h_expr.free_symbols:
            raise CodegenError(
                f"grand_potential.phases.{pname}.interpolation must not depend on {comp_name!r}"
            )

        # Verify strict convex quadratic in c (constant positive chi_alpha = 1/f_alpha'').
        fp = sp.diff(f_expr, c_sym)
        fpp = sp.simplify(sp.diff(fp, c_sym))
        if c_sym in fpp.free_symbols:
            raise CodegenError(
                f"grand_potential.phases.{pname}.f must be quadratic in {comp_name!r} "
                f"(second derivative depends on {comp_name}: {fpp})"
            )
        if fpp == 0:
            raise CodegenError(
                f"grand_potential.phases.{pname}.f has zero second derivative in {comp_name!r}"
            )
        fpp_default = _eval_at_defaults(
            fpp, param_vals, f"grand_potential.phases.{pname}.f''"
        )
        if fpp_default <= 0.0:
            raise CodegenError(
                f"grand_potential.phases.{pname}.f must be strictly convex "
                f"(f'' = {fpp_default} <= 0 at default parameters)"
            )
        chi_a = sp.simplify(1 / fpp)

        roots = sp.solve(sp.Eq(fp, mu_sym), c_sym)
        if len(roots) != 1:
            raise CodegenError(
                f"grand_potential.phases.{pname}: f'({comp_name}) = mu must invert "
                f"to a single closed form, got {len(roots)} roots"
            )
        c_of_mu = sp.simplify(roots[0])
        omega_a = sp.simplify(f_expr.subs(c_sym, c_of_mu) - mu_sym * c_of_mu)

        h_sum += h_expr
        chi_eff += h_expr * chi_a
        c0_eff += h_expr * sp.simplify(c_of_mu.subs(mu_sym, 0))

        phases.append({
            "name": pname,
            "f_expr": f_expr,
            "h_expr": h_expr,
            "chi_expr": chi_a,
            "c_of_mu": c_of_mu,
            "omega_expr": omega_a,
        })

    # Verify partition of unity sum_alpha h_alpha == 1 symbolically.
    if sp.simplify(h_sum - 1) != 0:
        raise CodegenError(
            f"grand_potential: phase interpolations must sum to 1 symbolically; "
            f"got sum - 1 = {sp.simplify(h_sum - 1)}"
        )

    # Solve c = sum_alpha h_alpha * c_alpha(mu) symbolically for mu.
    c_mix = sum(p["h_expr"] * p["c_of_mu"] for p in phases)
    mu_roots = sp.solve(sp.Eq(c_sym, c_mix), mu_sym)
    if len(mu_roots) != 1:
        raise CodegenError(
            f"grand_potential: could not solve c = sum(h_a * c_a(mu)) uniquely for mu "
            f"(got {len(mu_roots)} solutions)"
        )
    mu_expr = sp.simplify(mu_roots[0])

    # Evaluate omega_alpha and Helmholtz density at recovered mu(phi..., c).
    omega_total = sp.Integer(0)
    bulk_gp_part = sp.Integer(0)
    for p in phases:
        p["omega_at_mu"] = p["omega_expr"].subs(mu_sym, mu_expr)
        c_alpha_at_mu = p["c_of_mu"].subs(mu_sym, mu_expr)
        omega_total += p["h_expr"] * p["omega_at_mu"]
        bulk_gp_part += p["h_expr"] * p["f_expr"].subs(c_sym, c_alpha_at_mu)

    bulk_helmholtz = ir["helmholtz_expanded"] + bulk_gp_part

    # Mobility & constant vs variable flux path.
    mob_expr = safe_parse(
        gp_spec.get("mobility", 1.0),
        interp_scope,
        context="grand_potential.mobility",
        expr_macros=macros,
    ).subs(aux_full_subs)
    non_param_syms = mob_expr.free_symbols - set(param_syms.values())
    variable_mobility = bool(non_param_syms)
    if not variable_mobility:
        mob_default = _eval_at_defaults(
            mob_expr, param_vals, "grand_potential.mobility"
        )
        if mob_default < 0.0:
            raise CodegenError("grand_potential.mobility default must be >= 0")

    # Reference diffusivity D_ref.
    if "ref_diffusivity" in gp_spec and gp_spec["ref_diffusivity"] is not None:
        ref_diff_expr = safe_parse(
            gp_spec["ref_diffusivity"],
            param_syms,
            context="grand_potential.ref_diffusivity",
        )
        ref_default = _eval_at_defaults(
            ref_diff_expr, param_vals, "grand_potential.ref_diffusivity"
        )
        if ref_default < 0.0:
            raise CodegenError("grand_potential.ref_diffusivity default must be >= 0")
    else:
        # Default runtime D_ref: max_alpha(1/chi_alpha) * M (for variable M,
        # use the phase-free numeric bound if possible, else M_expr at 0.5).
        inv_chis = [sp.simplify(1 / p["chi_expr"]) for p in phases]
        if variable_mobility:
            # Conservative runtime estimate using max(1/chi_alpha) * mobility_param_scale.
            max_inv = inv_chis[0]
            for term in inv_chis[1:]:
                max_inv = sp.Max(max_inv, term)
            # Sample mobility at equal weights if it depends on order parameters.
            nc_fields = [field_syms[v["name"]] for v in ir["variables"] if v["kind"] == "nonconserved"]
            sample_subs = {s: sp.Rational(1, max(1, len(nc_fields))) for s in nc_fields}
            ref_diff_expr = sp.simplify(mob_expr.subs(sample_subs) * max_inv)
            if ref_diff_expr.free_symbols - set(param_syms.values()):
                ref_diff_expr = sp.Integer(0)
        else:
            max_inv = inv_chis[0]
            for term in inv_chis[1:]:
                max_inv = sp.Max(max_inv, term)
            ref_diff_expr = mob_expr * max_inv

    grad_c = sp.Symbol(f"grad_{comp_name}", real=True)
    flux_expr = None
    const_nc_expr = None
    if variable_mobility:
        grad_mu = sp.diff(mu_expr, c_sym) * grad_c
        for vinfo in ir["variables"]:
            if vinfo["name"] == comp_name:
                continue
            vsym = field_syms[vinfo["name"]]
            gvsym = sp.Symbol(f"grad_{vinfo['name']}", real=True)
            grad_mu += sp.diff(mu_expr, vsym) * gvsym
        flux_expr = mob_expr * grad_mu
    else:
        const_nc_expr = mob_expr * mu_expr - ref_diff_expr * c_sym

    return {
        "composition_field": comp_name,
        "composition_index": comp_idx,
        "phases": phases,
        "mu_expr": mu_expr,
        "chi_eff": chi_eff,
        "omega_expr": omega_total,
        "bulk_helmholtz": bulk_helmholtz,
        "mobility": mob_expr,
        "variable_mobility": variable_mobility,
        "ref_diffusivity": ref_diff_expr,
        "flux_expr": flux_expr,
        "const_nc_expr": const_nc_expr,
    }


def _emit_clamp_helper():
    """Return the NaN-safe KOKKOS_INLINE_FUNCTION clamp helper."""
    return [
        "#ifndef ALOUETTE_GENERATED_CLAMP_DEFINED",
        "#define ALOUETTE_GENERATED_CLAMP_DEFINED",
        "KOKKOS_INLINE_FUNCTION double alouette_clamp(double v, double lo, double hi) {",
        "  return (v < lo) ? lo : ((v > hi) ? hi : v);",
        "}",
        "#endif",
    ]


def _emit_jacobian_block(ir, indent=""):
    """Emit the optional Schema v2 `jacobian` POD struct and Kokkos helpers.

    \\param ir Parsed IR dict containing `jacobian`.
    \\param indent Optional indentation prefix.
    \\return List of C++ lines.
    """
    jac = ir["jacobian"]
    param_map = {pn: f"p.{pn}" for pn in ir["parameters"]}
    sym_map = {vn: vn for vn in jac["vars"]}
    sym_map.update(param_map)
    lines = []

    lines.append(f"{indent}/**")
    lines.append(f"{indent} * \\brief Evaluated constitutive law values and derivatives.")
    lines.append(f"{indent} */")
    lines.append(f"{indent}struct Coeff {{")
    for oname in jac["outputs"]:
        lines.append(f"{indent}  double {oname}{{}};  ///< Generated output `{oname}`.")
    lines.append(f"{indent}}};")
    lines.append("")

    # Build evaluate_law signature with declared vars (plus Params if any).
    sig_args = [f"double {vn}" for vn in jac["vars"]]
    if ir["parameters"]:
        sig_args.append("const Params& p")
    lines.append(f"{indent}/**")
    lines.append(f"{indent} * \\brief Evaluate constitutive laws and analytical derivatives.")
    for vn in jac["vars"]:
        lines.append(f"{indent} * \\param {vn} Input variable `{vn}`.")
    if ir["parameters"]:
        lines.append(f"{indent} * \\param p Runtime model parameters.")
    lines.append(f"{indent} * \\return Evaluated Coeff struct.")
    lines.append(f"{indent} */")
    lines.append(f"{indent}KOKKOS_INLINE_FUNCTION Coeff evaluate_law({', '.join(sig_args)}) {{")

    clamped = jac["clamped_var"]
    if clamped and clamped in jac["chain_vars"]:
        # Emit clamped derivative weight ds = (0 < f < 1) ? dh/df : 0.
        if "h" in jac["macros"]:
            dh_df = sp.diff(jac["macros"]["h"], jac["var_syms"][clamped])
            lines.append(
                f"{indent}  const double ds = ({clamped} > 0.0 && {clamped} < 1.0) "
                f"? {to_kokkos(dh_df, sym_map)} : 0.0;"
            )
        else:
            lines.append(f"{indent}  const double ds = 0.0;")

    out_exprs = list(jac["outputs"].values())
    cse_decls, rendered = cse_lines(out_exprs, sym_map, indent=f"{indent}  ", prefix="jt_")
    lines.extend(cse_decls)
    lines.append(f"{indent}  return Coeff{{{', '.join(rendered)}}};")
    lines.append(f"{indent}}}")

    if jac["harmonic"] is not None:
        a_sym, b_sym = sp.symbols("a b", real=True)
        h_expr = jac["harmonic"]
        da_expr = sp.simplify(sp.diff(h_expr, a_sym))
        db_expr = sp.simplify(sp.diff(h_expr, b_sym))
        hmap = {"a": "a", "b": "b"}
        lines.append("")
        lines.append(f"{indent}/**")
        lines.append(f"{indent} * \\brief Harmonic face interpolation between two positive values.")
        lines.append(f"{indent} * \\param a Left value.")
        lines.append(f"{indent} * \\param b Right value.")
        lines.append(f"{indent} * \\return Harmonic mean, or 0 when `a + b <= 0`.")
        lines.append(f"{indent} */")
        lines.append(f"{indent}KOKKOS_INLINE_FUNCTION double harmonic(double a, double b) {{")
        lines.append(f"{indent}  return (a + b > 0.0) ? {to_kokkos(h_expr, hmap)} : 0.0;")
        lines.append(f"{indent}}}")
        lines.append("")
        lines.append(f"{indent}/**")
        lines.append(f"{indent} * \\brief Directional derivative of harmonic(a, b).")
        lines.append(f"{indent} * \\param a Left value.")
        lines.append(f"{indent} * \\param b Right value.")
        lines.append(f"{indent} * \\param da Variation of `a`.")
        lines.append(f"{indent} * \\param db Variation of `b`.")
        lines.append(f"{indent} * \\return Directional derivative `dh/da * da + dh/db * db`.")
        lines.append(f"{indent} */")
        lines.append(
            f"{indent}KOKKOS_INLINE_FUNCTION double harmonic_direction("
            f"double a, double b, double da, double db) {{"
        )
        lines.append(f"{indent}  if (a + b == 0.0) return 0.0;")
        lines.append(
            f"{indent}  return ({to_kokkos(da_expr, hmap)}) * da + ({to_kokkos(db_expr, hmap)}) * db;"
        )
        lines.append(f"{indent}}}")
    return lines


def _emit_params_struct(ir):
    """Emit the trivially-copyable POD `Params` struct and `from_parameters()` helper."""
    cname = ir["class_name"]
    lines = [
        "  /**",
        f"   * \\brief Runtime parameters for `{cname}` (POD, device-copyable).",
        "   */",
        "  struct Params {",
    ]
    for pname, pval in ir["parameters"].items():
        lines.append(f"    double {pname}{{{_format_double_literal(pval)}}};  ///< Parameter `{pname}`.")
    lines.extend([
        "",
        "    /**",
        "     * \\brief Build Params from defaults merged with validated runtime overrides.",
        "     * \\param overrides Runtime key-value overrides.",
        "     * \\return Validated Params instance.",
        "     * \\throws std::invalid_argument On unknown keys, non-numeric or non-finite values.",
        "     */",
        "    static Params from_parameters(const alouette::Parameters& overrides) {",
        "      Params p{};",
    ])
    if ir["parameters"]:
        lines.append("      for (const auto& [key, val] : overrides.entries()) {")
        lines.append("        (void)val;")
        lines.append("        const double num = overrides.get_double(key);")
        lines.append("        if (!std::isfinite(num)) {")
        lines.append(
            f'          throw std::invalid_argument("{cname}: parameter \'" + key + "\' must be finite");'
        )
        lines.append("        }")
        first = True
        for pname in ir["parameters"]:
            branch = "if" if first else "else if"
            first = False
            lines.append(f'        {branch} (key == "{pname}") {{')
            lines.append(f"          p.{pname} = num;")
            lines.append("        }")
        lines.extend([
            "        else {",
            f'          throw std::invalid_argument("{cname}: unknown parameter \'" + key + "\'");',
            "        }",
            "      }",
        ])
    else:
        lines.append("      if (!overrides.empty()) {")
        lines.append(
            f'        throw std::invalid_argument("{cname}: this model declares no parameters");'
        )
        lines.append("      }")
    lines.extend([
        "      return p;",
        "    }",
        "  };",
    ])
    return lines


def _emit_method_bodies(ir, inline_mode=False):
    """Emit the method implementations for `Physics_<name>`.

    \\param ir Validated IR dictionary.
    \\param inline_mode If True, emit inline method definitions for `--header-only`.
    \\return List of C++ lines.
    """
    cname = ir["class_name"]
    prefix = "inline " if inline_mode else ""
    param_map = {pn: f"p.{pn}" for pn in ir["parameters"]}

    def sym_map_for_u(u_expr_fmt):
        smap = dict(param_map)
        for fn, idx in ir["field_index"].items():
            smap[fn] = u_expr_fmt(idx)
        return smap

    lines = [
        f"{prefix}{cname}::{cname}() : {cname}(Params{{}}) {{}}",
        "",
        f"{prefix}{cname}::{cname}(Params params) : p_(params) {{",
    ]
    for pname in ir["parameters"]:
        lines.append(
            f'  if (!std::isfinite(p_.{pname})) throw std::invalid_argument("{cname}: non-finite {pname}");'
        )
    lines.extend([
        "}",
        "",
        f"{prefix}{cname}::{cname}(const alouette::Parameters& overrides)",
        "    : p_(Params::from_parameters(overrides)) {}",
        "",
        f"{prefix}int {cname}::n_nonconserved() const {{ return {ir['n_nonconserved']}; }}",
        f"{prefix}int {cname}::n_conserved() const {{ return {ir['n_conserved']}; }}",
        f"{prefix}bool {cname}::needs_gradients() const {{ return {'true' if ir['needs_gradients'] else 'false'}; }}",
        f"{prefix}std::string {cname}::name() const {{ return {_cpp_string_literal(ir['name'])}; }}",
        "",
        f"{prefix}double {cname}::stabilization(int field) const {{",
        "  const Params p = p_;",
        "  (void)p;",
        "  switch (field) {",
    ])
    for vinfo in ir["variables"]:
        lines.append(
            f"    case {vinfo['index']}: return {to_kokkos(vinfo['stabilization'], param_map)};"
        )
    lines.extend([
        "    default: return 0.0;",
        "  }",
        "}",
        "",
        f"{prefix}double {cname}::gradient_coeff(int field) const {{",
        "  const Params p = p_;",
        "  (void)p;",
        "  switch (field) {",
    ])
    for vinfo in ir["variables"]:
        lines.append(
            f"    case {vinfo['index']}: return {to_kokkos(vinfo['kappa'], param_map)};"
        )
    lines.extend([
        "    default: return 0.0;",
        "  }",
        "}",
        "",
        f"{prefix}bool {cname}::conserves_mass(int field) const {{",
        f"  return field >= {ir['n_nonconserved']} && field < {ir['n_nonconserved'] + ir['n_conserved']};",
        "}",
        "",
        f"{prefix}bool {cname}::has_flux(int field) const {{",
        "  switch (field) {",
    ])
    for idx, flag in enumerate(ir["has_flux_flags"]):
        if flag:
            lines.append(f"    case {idx}: return true;")
    lines.extend([
        "    default: return false;",
        "  }",
        "}",
        "",
    ])

    # --- linear_symbol ---
    lines.extend([
        f"{prefix}void {cname}::linear_symbol(int field, const alouette::SpectralGrid2D& grid,",
        "                                    alouette::Field<std::complex<double>>& L) const {",
        "  const Params p = p_;",
        "  (void)p;",
        "  const int nx = L.extent(0);",
        "  const int ny = L.extent(1);",
        "  const int nz = L.extent(2);",
        "  const int Nx = grid.Nx;",
        "  const int Ny = grid.Ny;",
        "  const int Nz = grid.Nz;",
        "  const int ox0 = grid.ox0;",
        "  const int oy0 = grid.oy0;",
        "  const int oz0 = grid.oz0;",
        "  const double dkx = 2.0 * detail::kPi / grid.Lx;",
        "  const double dky = 2.0 * detail::kPi / grid.Ly;",
        "  const double dkz = (Nz > 1) ? (2.0 * detail::kPi / grid.Lz) : 0.0;",
        "  double coeff_k2 = 0.0;",
        "  double coeff_k4 = 0.0;",
        "  switch (field) {",
    ])
    gp_comp_idx = ir["grand_potential"]["composition_index"] if ir["has_grand_potential"] else -1
    for vinfo in ir["variables"]:
        idx = vinfo["index"]
        if idx == gp_comp_idx:
            dref = to_kokkos(ir["grand_potential"]["ref_diffusivity"], param_map)
            lines.append(f"    case {idx}: coeff_k2 = -({dref}); break;")
        elif vinfo["flux"] is not None:
            aref = to_kokkos(vinfo["ref_diffusivity"], param_map)
            lines.append(f"    case {idx}: coeff_k2 = -({aref}); break;")
        elif vinfo["kind"] == "nonconserved":
            mk = to_kokkos(vinfo["mobility"] * vinfo["kappa"], param_map)
            lines.append(f"    case {idx}: coeff_k2 = -({mk}); break;")
        else:
            mk = to_kokkos(vinfo["mobility"] * vinfo["kappa"], param_map)
            lines.append(f"    case {idx}: coeff_k4 = -({mk}); break;")
    lines.extend([
        "    default: break;",
        "  }",
        "  const std::size_t total = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz);",
        "#if ALOUETTE_PHYSICS_HAS_INTERNAL_CORE",
        "  const alouette::ExecutionKind exec = (L.residency() == alouette::FieldResidency::Cuda)",
        "      ? alouette::ExecutionKind::Cuda : alouette::ExecutionKind::Host;",
        "  alouette::detail::dispatch_exec(exec, [&](auto tag) {",
        "    using Exec = typename decltype(tag)::type;",
        "    auto out_v = alouette::detail::FieldAccess::complex_span<Exec>(L, false);",
        "    Kokkos::parallel_for(",
        f'        "{cname}::linear_symbol",',
        "        alouette::detail::RangePolicy<Exec>(0, total),",
        "        KOKKOS_LAMBDA(std::size_t idx) {",
        "          const int i = static_cast<int>(idx % static_cast<std::size_t>(nx));",
        "          const std::size_t jk = idx / static_cast<std::size_t>(nx);",
        "          const int j = static_cast<int>(jk % static_cast<std::size_t>(ny));",
        "          const int k = static_cast<int>(jk / static_cast<std::size_t>(ny));",
        "          const double k2 = detail::spectral_k2(i + ox0, j + oy0, k + oz0, Nx, Ny, Nz, dkx, dky, dkz);",
        "          out_v.store(idx, Kokkos::complex<double>(coeff_k2 * k2 + coeff_k4 * k2 * k2, 0.0));",
        "        });",
        "    alouette::detail::FieldAccess::mark_written<Exec>(L);",
        "  });",
        "#else",
        "  (void)total;",
        "  alouette::Runtime::for_each_3d(nx, ny, nz, [&](alouette::Index3D ijk) {",
        "    const double k2 = detail::spectral_k2(ijk.i + ox0, ijk.j + oy0, ijk.k + oz0, Nx, Ny, Nz, dkx, dky, dkz);",
        "    L.host(ijk.i, ijk.j, ijk.k) = std::complex<double>(coeff_k2 * k2 + coeff_k4 * k2 * k2, 0.0);",
        "  });",
        "#endif",
        "}",
        "",
    ])

    # --- nonlinear_symbol ---
    lines.extend([
        f"{prefix}void {cname}::nonlinear_symbol(int field, const alouette::SpectralGrid2D& grid,",
        "                                       alouette::Field<std::complex<double>>& P) const {",
        "  const Params p = p_;",
        "  (void)p;",
        "  const int nx = P.extent(0);",
        "  const int ny = P.extent(1);",
        "  const int nz = P.extent(2);",
        "  const int Nx = grid.Nx;",
        "  const int Ny = grid.Ny;",
        "  const int Nz = grid.Nz;",
        "  const int ox0 = grid.ox0;",
        "  const int oy0 = grid.oy0;",
        "  const int oz0 = grid.oz0;",
        "  const double dkx = 2.0 * detail::kPi / grid.Lx;",
        "  const double dky = 2.0 * detail::kPi / grid.Ly;",
        "  const double dkz = (Nz > 1) ? (2.0 * detail::kPi / grid.Lz) : 0.0;",
        "  double coeff_c = 1.0;",
        "  double coeff_k2 = 0.0;",
        "  switch (field) {",
    ])
    for vinfo in ir["variables"]:
        idx = vinfo["index"]
        if idx == gp_comp_idx and not ir["grand_potential"]["variable_mobility"]:
            lines.append(f"    case {idx}: coeff_c = 0.0; coeff_k2 = -1.0; break;")
        elif vinfo["kind"] == "conserved" and vinfo["flux"] is None and idx != gp_comp_idx:
            m_txt = to_kokkos(vinfo["mobility"], param_map)
            lines.append(f"    case {idx}: coeff_c = 0.0; coeff_k2 = -({m_txt}); break;")
        else:
            lines.append(f"    case {idx}: coeff_c = 1.0; coeff_k2 = 0.0; break;")
    lines.extend([
        "    default: break;",
        "  }",
        "  const std::size_t total = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz);",
        "#if ALOUETTE_PHYSICS_HAS_INTERNAL_CORE",
        "  const alouette::ExecutionKind exec = (P.residency() == alouette::FieldResidency::Cuda)",
        "      ? alouette::ExecutionKind::Cuda : alouette::ExecutionKind::Host;",
        "  alouette::detail::dispatch_exec(exec, [&](auto tag) {",
        "    using Exec = typename decltype(tag)::type;",
        "    auto out_v = alouette::detail::FieldAccess::complex_span<Exec>(P, false);",
        "    Kokkos::parallel_for(",
        f'        "{cname}::nonlinear_symbol",',
        "        alouette::detail::RangePolicy<Exec>(0, total),",
        "        KOKKOS_LAMBDA(std::size_t idx) {",
        "          const int i = static_cast<int>(idx % static_cast<std::size_t>(nx));",
        "          const std::size_t jk = idx / static_cast<std::size_t>(nx);",
        "          const int j = static_cast<int>(jk % static_cast<std::size_t>(ny));",
        "          const int k = static_cast<int>(jk / static_cast<std::size_t>(ny));",
        "          const double k2 = detail::spectral_k2(i + ox0, j + oy0, k + oz0, Nx, Ny, Nz, dkx, dky, dkz);",
        "          out_v.store(idx, Kokkos::complex<double>(coeff_c + coeff_k2 * k2, 0.0));",
        "        });",
        "    alouette::detail::FieldAccess::mark_written<Exec>(P);",
        "  });",
        "#else",
        "  (void)total;",
        "  alouette::Runtime::for_each_3d(nx, ny, nz, [&](alouette::Index3D ijk) {",
        "    const double k2 = detail::spectral_k2(ijk.i + ox0, ijk.j + oy0, ijk.k + oz0, Nx, Ny, Nz, dkx, dky, dkz);",
        "    P.host(ijk.i, ijk.j, ijk.k) = std::complex<double>(coeff_c + coeff_k2 * k2, 0.0);",
        "  });",
        "#endif",
        "}",
        "",
    ])

    n_fields = ir["n_nonconserved"] + ir["n_conserved"]

    # --- Helper to emit pointwise loop body for Host+Device ---
    def emit_pointwise_kernel(kname, target_field_expr, n_out, setup_lines_fn, body_lines_fn, extra_check_lines=None):
        klines = []
        if extra_check_lines:
            klines.extend(extra_check_lines)
        klines.append(f"  if (u.size() != static_cast<std::size_t>({n_fields})) {{")
        klines.append(f'    throw std::invalid_argument("{cname}::{kname}: unexpected field count");')
        klines.append("  }")
        klines.append("  const Params p = p_;")
        klines.append("  (void)p;")
        klines.append(f"  const int nx = {target_field_expr}.extent(0);")
        klines.append(f"  const int ny = {target_field_expr}.extent(1);")
        klines.append(f"  const int nz = {target_field_expr}.extent(2);")
        klines.append("  const std::size_t total = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz);")
        klines.append("#if ALOUETTE_PHYSICS_HAS_INTERNAL_CORE")
        klines.append(f"  const alouette::ExecutionKind exec = ({target_field_expr}.residency() == alouette::FieldResidency::Cuda)")
        klines.append("      ? alouette::ExecutionKind::Cuda : alouette::ExecutionKind::Host;")
        klines.append("  alouette::detail::dispatch_exec(exec, [&](auto tag) {")
        klines.append("    using Exec = typename decltype(tag)::type;")
        klines.extend(setup_lines_fn(True))
        klines.append("    Kokkos::parallel_for(")
        klines.append(f'        "{cname}::{kname}",')
        klines.append("        alouette::detail::RangePolicy<Exec>(0, total),")
        klines.append("        KOKKOS_LAMBDA(std::size_t idx) {")
        klines.extend(body_lines_fn(True))
        klines.append("        });")
        if n_out == "single":
            klines.append("    alouette::detail::FieldAccess::mark_written<Exec>(out);")
        else:
            for oi in range(n_out):
                klines.append(f"    alouette::detail::FieldAccess::mark_written<Exec>(N[{oi}].get());")
        klines.append("  });")
        klines.append("#else")
        klines.append("  (void)total;")
        klines.extend(setup_lines_fn(False))
        klines.append("  alouette::Runtime::for_each_3d(nx, ny, nz, [&](alouette::Index3D ijk) {")
        klines.append("    const int i = ijk.i;")
        klines.append("    const int j = ijk.j;")
        klines.append("    const int k = ijk.k;")
        klines.extend(body_lines_fn(False))
        klines.append("  });")
        klines.append("#endif")
        return klines

    # --- bulk_density ---
    bulk_used_u = {
        idx for fn, idx in ir["field_index"].items()
        if ir["field_syms"][fn] in ir["bulk_density"].free_symbols
    }

    def bulk_setup(is_internal):
        if is_internal:
            s = [f"    auto u{i} = alouette::detail::FieldAccess::view<Exec>(u[{i}].get());" for i in sorted(bulk_used_u)]
            s.append("    auto out_v = alouette::detail::FieldAccess::view<Exec>(out, false);")
            return s
        return []

    def bulk_body(is_internal):
        u_fmt = (lambda idx: f"u{idx}(idx)") if is_internal else (lambda idx: f"u[{idx}].get().host(i, j, k)")
        out_lhs = "out_v(idx)" if is_internal else "out.host(i, j, k)"
        smap = sym_map_for_u(u_fmt)
        ind = "          " if is_internal else "    "
        decls, vals = cse_lines([ir["bulk_density"]], smap, indent=ind, prefix="bf_")
        decls.append(f"{ind}{out_lhs} = {vals[0]};")
        return decls

    lines.append(f"{prefix}void {cname}::bulk_density(const alouette::ConstFields& u, alouette::Field<double>& out) const {{")
    lines.extend(emit_pointwise_kernel("bulk_density", "out", "single", bulk_setup, bulk_body))
    lines.extend(["}", ""])

    # --- explicit_rhs (2-arg and 3-arg) ---
    if ir["needs_gradients"]:
        lines.extend([
            f"{prefix}void {cname}::explicit_rhs(const alouette::ConstFields& u, const alouette::Fields& N) const {{",
            "  (void)u;",
            "  (void)N;",
            f'  throw std::logic_error("{cname}: explicit_rhs called without derivatives, but needs_gradients() is true");',
            "}",
            "",
            f"{prefix}void {cname}::explicit_rhs(const alouette::ConstFields& u,",
            "                                   const alouette::FieldDerivatives& d,",
            "                                   const alouette::Fields& N) const {",
        ])
        rhs_used_u = set()
        for expr in ir["rhs_exprs"]:
            if expr is not None:
                for fn, idx in ir["field_index"].items():
                    if ir["field_syms"][fn] in expr.free_symbols:
                        rhs_used_u.add(idx)

        def rhs_setup(is_internal):
            if not is_internal:
                return []
            s = [f"    auto u{i} = alouette::detail::FieldAccess::view<Exec>(u[{i}].get());" for i in sorted(rhs_used_u)]
            s.extend([f"    auto n{i} = alouette::detail::FieldAccess::view<Exec>(N[{i}].get(), false);" for i in range(n_fields)])
            for i, expr in enumerate(ir["rhs_exprs"]):
                if expr is None:
                    s.append(f"    auto lap{i} = alouette::detail::FieldAccess::view<Exec>(d.laplacian({i}));")
            return s

        def rhs_body(is_internal):
            u_fmt = (lambda idx: f"u{idx}(idx)") if is_internal else (lambda idx: f"u[{idx}].get().host(i, j, k)")
            n_fmt = (lambda idx: f"n{idx}(idx)") if is_internal else (lambda idx: f"N[{idx}].get().host(i, j, k)")
            lap_fmt = (lambda idx: f"lap{idx}(idx)") if is_internal else (lambda idx: f"d.laplacian({idx}).host(i, j, k)")
            ind = "          " if is_internal else "    "
            smap = sym_map_for_u(u_fmt)
            dense_exprs = [e for e in ir["rhs_exprs"] if e is not None]
            decls, vals = cse_lines(dense_exprs, smap, indent=ind, prefix="rn_")
            vpos = 0
            for i, expr in enumerate(ir["rhs_exprs"]):
                if expr is not None:
                    decls.append(f"{ind}{n_fmt(i)} = {vals[vpos]};")
                    vpos += 1
                else:
                    if i == gp_comp_idx:
                        dref = to_kokkos(ir["grand_potential"]["ref_diffusivity"], param_map)
                    else:
                        dref = to_kokkos(ir["variables"][i]["ref_diffusivity"], param_map)
                    decls.append(f"{ind}{n_fmt(i)} = -({dref}) * {lap_fmt(i)};")
            return decls

        lines.extend(emit_pointwise_kernel(
            "explicit_rhs", "N[0].get()", n_fields, rhs_setup, rhs_body,
            extra_check_lines=[
                f"  if (N.size() != static_cast<std::size_t>({n_fields})) {{",
                f'    throw std::invalid_argument("{cname}::explicit_rhs: unexpected output count");',
                "  }",
            ],
        ))
        lines.extend(["}", ""])
    else:
        lines.append(f"{prefix}void {cname}::explicit_rhs(const alouette::ConstFields& u, const alouette::Fields& N) const {{")

        rhs_used_u_nod = set()
        for expr in ir["rhs_exprs"]:
            if expr is not None:
                for fn, idx in ir["field_index"].items():
                    if ir["field_syms"][fn] in expr.free_symbols:
                        rhs_used_u_nod.add(idx)

        def rhs_setup_nod(is_internal):
            if not is_internal:
                return []
            s = [f"    auto u{i} = alouette::detail::FieldAccess::view<Exec>(u[{i}].get());" for i in sorted(rhs_used_u_nod)]
            s.extend([f"    auto n{i} = alouette::detail::FieldAccess::view<Exec>(N[{i}].get(), false);" for i in range(n_fields)])
            return s

        def rhs_body_nod(is_internal):
            u_fmt = (lambda idx: f"u{idx}(idx)") if is_internal else (lambda idx: f"u[{idx}].get().host(i, j, k)")
            n_fmt = (lambda idx: f"n{idx}(idx)") if is_internal else (lambda idx: f"N[{idx}].get().host(i, j, k)")
            ind = "          " if is_internal else "    "
            smap = sym_map_for_u(u_fmt)
            decls, vals = cse_lines(ir["rhs_exprs"], smap, indent=ind, prefix="rn_")
            for i in range(n_fields):
                decls.append(f"{ind}{n_fmt(i)} = {vals[i]};")
            return decls

        lines.extend(emit_pointwise_kernel(
            "explicit_rhs", "N[0].get()", n_fields, rhs_setup_nod, rhs_body_nod,
            extra_check_lines=[
                f"  if (N.size() != static_cast<std::size_t>({n_fields})) {{",
                f'    throw std::invalid_argument("{cname}::explicit_rhs: unexpected output count");',
                "  }",
            ],
        ))
        lines.extend(["}", ""])

    # --- flux_density ---
    if ir["flux_exprs"]:
        lines.extend([
            f"{prefix}void {cname}::flux_density(const alouette::ConstFields& u,",
            "                                   const alouette::FieldDerivatives& d,",
            "                                   alouette::Fields& J) const {",
            f"  if (u.size() != static_cast<std::size_t>({n_fields})) {{",
            f'    throw std::invalid_argument("{cname}::flux_density: unexpected field count");',
            "  }",
            "  const Params p = p_;",
            "  (void)p;",
            "  const int dim = d.dim;",
            "  for (int axis = 0; axis < dim; ++axis) {",
        ])
        flux_indices = sorted(ir["flux_exprs"].keys())
        first_fi = flux_indices[0]
        lines.extend([
            f"    auto& j_ref = J[static_cast<std::size_t>({first_fi} * dim + axis)].get();",
            "    const int nx = j_ref.extent(0);",
            "    const int ny = j_ref.extent(1);",
            "    const int nz = j_ref.extent(2);",
            "    const std::size_t total = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz);",
            "#if ALOUETTE_PHYSICS_HAS_INTERNAL_CORE",
            "    const alouette::ExecutionKind exec = (j_ref.residency() == alouette::FieldResidency::Cuda)",
            "        ? alouette::ExecutionKind::Cuda : alouette::ExecutionKind::Host;",
            "    alouette::detail::dispatch_exec(exec, [&](auto tag) {",
            "      using Exec = typename decltype(tag)::type;",
        ])
        flux_used_u = set()
        flux_used_g = set()
        for fi in flux_indices:
            fsyms = ir["flux_exprs"][fi].free_symbols
            for fn, idx in ir["field_index"].items():
                if ir["field_syms"][fn] in fsyms:
                    flux_used_u.add(idx)
                if sp.Symbol(f"grad_{fn}", real=True) in fsyms:
                    flux_used_g.add(idx)
        for i in sorted(flux_used_u):
            lines.append(f"      auto u{i} = alouette::detail::FieldAccess::view<Exec>(u[{i}].get());")
        for i in sorted(flux_used_g):
            lines.append(f"      auto g{i} = alouette::detail::FieldAccess::view<Exec>(d.d({i}, axis));")
        for fi in flux_indices:
            lines.append(
                f"      auto jc{fi} = alouette::detail::FieldAccess::view<Exec>(J[static_cast<std::size_t>({fi} * dim + axis)].get(), false);"
            )
        lines.extend([
            "      Kokkos::parallel_for(",
            f'          "{cname}::flux_density",',
            "          alouette::detail::RangePolicy<Exec>(0, total),",
            "          KOKKOS_LAMBDA(std::size_t idx) {",
        ])
        smap_dev = sym_map_for_u(lambda idx: f"u{idx}(idx)")
        for fn, idx in ir["field_index"].items():
            smap_dev[f"grad_{fn}"] = f"g{idx}(idx)"
        fexprs = [ir["flux_exprs"][fi] for fi in flux_indices]
        fdecls, fvals = cse_lines(fexprs, smap_dev, indent="            ", prefix="fl_")
        lines.extend(fdecls)
        for pos, fi in enumerate(flux_indices):
            lines.append(f"            jc{fi}(idx) = {fvals[pos]};")
        lines.append("          });")
        for fi in flux_indices:
            lines.append(
                f"      alouette::detail::FieldAccess::mark_written<Exec>(J[static_cast<std::size_t>({fi} * dim + axis)].get());"
            )
        lines.extend([
            "    });",
            "#else",
            "    (void)total;",
            "    alouette::Runtime::for_each_3d(nx, ny, nz, [&](alouette::Index3D ijk) {",
            "      const int i = ijk.i;",
            "      const int j = ijk.j;",
            "      const int k = ijk.k;",
        ])
        smap_host = sym_map_for_u(lambda idx: f"u[{idx}].get().host(i, j, k)")
        for fn, idx in ir["field_index"].items():
            smap_host[f"grad_{fn}"] = f"d.d({idx}, axis).host(i, j, k)"
        hdecls, hvals = cse_lines(fexprs, smap_host, indent="      ", prefix="fl_")
        lines.extend(hdecls)
        for pos, fi in enumerate(flux_indices):
            lines.append(
                f"      J[static_cast<std::size_t>({fi} * dim + axis)].get().host(i, j, k) = {hvals[pos]};"
            )
        lines.extend([
            "    });",
            "#endif",
            "  }",
            "}",
            "",
        ])

    # --- derived_field ---
    derived_map = dict(ir["derived"])
    if ir["has_grand_potential"]:
        gp_ir = ir["grand_potential"]
        derived_map.setdefault("mu", gp_ir["mu_expr"])
        derived_map.setdefault("c", ir["field_syms"][gp_ir["composition_field"]])
        derived_map.setdefault("omega", gp_ir["omega_expr"])
        derived_map.setdefault("chi", gp_ir["chi_eff"])

    lines.append(f"{prefix}bool {cname}::derived_field(const std::string& name, const alouette::ConstFields& u,")
    lines.append("                                    alouette::Field<double>& out) const {")
    if not derived_map:
        lines.extend(["  (void)name;", "  (void)u;", "  (void)out;", "  return false;", "}", ""])
    else:
        derived_items = list(derived_map.items())
        lines.append("  int which = -1;")
        for di, (dname, _) in enumerate(derived_items):
            branch = "if" if di == 0 else "else if"
            lines.append(f'  {branch} (name == {_cpp_string_literal(dname)}) which = {di};')
        lines.append("  if (which < 0) return false;")

        derived_used_u = set()
        for _, dexpr in derived_items:
            for fn, idx in ir["field_index"].items():
                if ir["field_syms"][fn] in dexpr.free_symbols:
                    derived_used_u.add(idx)

        def d_setup(is_internal):
            if not is_internal:
                return []
            s = [f"    auto u{i} = alouette::detail::FieldAccess::view<Exec>(u[{i}].get());" for i in sorted(derived_used_u)]
            s.append("    auto out_v = alouette::detail::FieldAccess::view<Exec>(out, false);")
            return s

        def d_body(is_internal):
            u_fmt = (lambda idx: f"u{idx}(idx)") if is_internal else (lambda idx: f"u[{idx}].get().host(i, j, k)")
            out_lhs = "out_v(idx)" if is_internal else "out.host(i, j, k)"
            ind = "          " if is_internal else "    "
            smap = sym_map_for_u(u_fmt)
            blines = [f"{ind}double val = 0.0;", f"{ind}switch (which) {{"]
            for di, (_, dexpr) in enumerate(derived_items):
                blines.append(f"{ind}  case {di}: {{")
                dd, dv = cse_lines([dexpr], smap, indent=f"{ind}    ", prefix=f"d{di}_")
                blines.extend(dd)
                blines.append(f"{ind}    val = {dv[0]};")
                blines.append(f"{ind}    break;")
                blines.append(f"{ind}  }}")
            blines.append(f"{ind}  default: break;")
            blines.append(f"{ind}}}")
            blines.append(f"{ind}{out_lhs} = val;")
            return blines

        lines.extend(emit_pointwise_kernel("derived_field", "out", "single", d_setup, d_body))
        lines.extend(["  return true;", "}", ""])

    # --- source (optional MMS) ---
    if ir["has_source"]:
        lines.extend([
            f"{prefix}bool {cname}::has_source() const {{ return true; }}",
            "",
            f"{prefix}void {cname}::source(int field, const alouette::SpectralGrid2D& grid, double t,",
            "                             alouette::Field<double>& out) const {",
            "  const Params p = p_;",
            "  (void)p;",
            "  const int nx = out.extent(0);",
            "  const int ny = out.extent(1);",
            "  const int nz = out.extent(2);",
            "  const int ox0 = grid.ox0;",
            "  const int oy0 = grid.oy0;",
            "  const int oz0 = grid.oz0;",
            "  const double dx = grid.dx;",
            "  const double dy = grid.dy;",
            "  const double dz = grid.dz;",
            "  const std::size_t total = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz);",
            "#if ALOUETTE_PHYSICS_HAS_INTERNAL_CORE",
            "  const alouette::ExecutionKind exec = (out.residency() == alouette::FieldResidency::Cuda)",
            "      ? alouette::ExecutionKind::Cuda : alouette::ExecutionKind::Host;",
            "  alouette::detail::dispatch_exec(exec, [&](auto tag) {",
            "    using Exec = typename decltype(tag)::type;",
            "    auto out_v = alouette::detail::FieldAccess::view<Exec>(out, false);",
            "    Kokkos::parallel_for(",
            f'        "{cname}::source",',
            "        alouette::detail::RangePolicy<Exec>(0, total),",
            "        KOKKOS_LAMBDA(std::size_t idx) {",
            "          const int i = static_cast<int>(idx % static_cast<std::size_t>(nx));",
            "          const std::size_t jk = idx / static_cast<std::size_t>(nx);",
            "          const int j = static_cast<int>(jk % static_cast<std::size_t>(ny));",
            "          const int k = static_cast<int>(jk / static_cast<std::size_t>(ny));",
            "          const double x = dx * (ox0 + i);",
            "          const double y = dy * (oy0 + j);",
            "          const double z = dz * (oz0 + k);",
            "          (void)x; (void)y; (void)z;",
            "          double val = 0.0;",
            "          switch (field) {",
        ])
        smap = {**param_map, "x": "x", "y": "y", "z": "z", "t": "t"}
        for fi, sexpr in sorted(ir["source_exprs"].items()):
            lines.append(f"            case {fi}: val = {to_kokkos(sexpr, smap)}; break;")
        lines.extend([
            "            default: break;",
            "          }",
            "          out_v(idx) = val;",
            "        });",
            "    alouette::detail::FieldAccess::mark_written<Exec>(out);",
            "  });",
            "#else",
            "  (void)total;",
            "  alouette::Runtime::for_each_3d(nx, ny, nz, [&](alouette::Index3D ijk) {",
            "    const double x = dx * (ox0 + ijk.i);",
            "    const double y = dy * (oy0 + ijk.j);",
            "    const double z = dz * (oz0 + ijk.k);",
            "    (void)x; (void)y; (void)z;",
            "    double val = 0.0;",
            "    switch (field) {",
        ])
        for fi, sexpr in sorted(ir["source_exprs"].items()):
            lines.append(f"      case {fi}: val = {to_kokkos(sexpr, smap)}; break;")
        lines.extend([
            "      default: break;",
            "    }",
            "    out.host(ijk.i, ijk.j, ijk.k) = val;",
            "  });",
            "#endif",
            "}",
            "",
        ])

    # --- physics_definition (includes active runtime Params so fingerprint tracks changes) ---
    decl_json = json.dumps(ir["raw_spec"], sort_keys=True, separators=(",", ":"))
    formulation = "generated_physics_v2_gp" if ir["has_grand_potential"] else "generated_physics_v2"
    lines.extend([
        f"{prefix}std::string {cname}::physics_definition() const {{",
        "  auto fmt = [](double v, const char* key) -> std::string {",
        "    if (!std::isfinite(v)) {",
        f'      throw std::invalid_argument(std::string("{cname}: non-finite parameter ") + key);',
        "    }",
        "    const double norm = (v == 0.0) ? 0.0 : v;",
        "    std::ostringstream oss;",
        "    oss.imbue(std::locale::classic());",
        "    oss << std::setprecision(17) << norm;",
        "    return oss.str();",
        "  };",
        "  std::string params_json = \"{\";",
    ])
    for pi, pname in enumerate(ir["parameters"]):
        sep = "," if pi > 0 else ""
        lines.append(
            f'  params_json += "{sep}\\"{pname}\\":" + fmt(p_.{pname}, "{pname}");'
        )
    lines.extend([
        "  params_json += \"}\";",
        f"  const std::string decl_json = {_cpp_string_literal(decl_json)};",
        f'  const std::string payload = "{{\\"name\\":\\"{ir["name"]}\\",\\"schema_version\\":2,\\"formulation\\":\\"{formulation}\\",\\"parameters\\":" + params_json + ",\\"declaration\\":" + decl_json + "}}";',
        "  return alouette::canonical_physics_definition(payload);",
        "}",
        "",
    ])
    return lines


def _emit_internal_helpers():
    """Emit header-safe detail math helpers used by generated kernels."""
    return [
        "namespace detail {",
        "constexpr double kPi = 3.141592653589793238462643383279502884;",
        "",
        "KOKKOS_INLINE_FUNCTION double spectral_k2(int gi, int gj, int gk,",
        "                                          int Nx, int Ny, int Nz,",
        "                                          double dkx, double dky, double dkz) {",
        "  const int mi = (gi < (Nx + 1) / 2) ? gi : (gi - Nx);",
        "  const int mj = (gj < (Ny + 1) / 2) ? gj : (gj - Ny);",
        "  const int mk = (gk < (Nz + 1) / 2) ? gk : (gk - Nz);",
        "  const double kx = dkx * static_cast<double>(mi);",
        "  const double ky = dky * static_cast<double>(mj);",
        "  const double kz = (Nz > 1) ? (dkz * static_cast<double>(mk)) : 0.0;",
        "  return kx * kx + ky * ky + kz * kz;",
        "}",
        "}  // namespace detail",
    ]


def _emit_plugin_exports_header(ir):
    """Emit C ABI plugin declarations."""
    return [
        "",
        "/**",
        " * \\brief Physics plugin ABI version (caller must link same alouette_core build).",
        " */",
        f"inline constexpr int kPhysicsPluginAbi = {ALOUETTE_PHYSICS_PLUGIN_ABI};",
        "",
        "extern \"C\" {",
        "/** \\brief Return plugin ABI version. \\return ALOUETTE_PHYSICS_PLUGIN_ABI (1). */",
        "int alouette_physics_plugin_abi();",
        "/** \\brief Return plugin model name. \\return Null-terminated model name string. */",
        "const char* alouette_physics_plugin_name();",
        "/** \\brief Construct a model instance from JSON parameters. \\param params_json JSON object string or nullptr. \\return Owning pointer to Model. */",
        "alouette::Model* alouette_physics_create(const char* params_json);",
        "/** \\brief Destroy a model instance created by alouette_physics_create(). \\param model Model pointer to delete. */",
        "void alouette_physics_destroy(alouette::Model* model);",
        "}  // extern \"C\"",
    ]


def _emit_plugin_exports_impl(ir, inline_mode=False):
    """Emit C ABI plugin definitions."""
    cname = ir["class_name"]
    prefix = "inline " if inline_mode else ""
    return [
        "extern \"C\" {",
        f"{prefix}int alouette_physics_plugin_abi() {{ return {ALOUETTE_PHYSICS_PLUGIN_ABI}; }}",
        f"{prefix}const char* alouette_physics_plugin_name() {{ return {_cpp_string_literal(ir['name'])}; }}",
        f"{prefix}alouette::Model* alouette_physics_create(const char* params_json) {{",
        "  const alouette::Parameters params = alouette::Parameters::from_json_string(",
        "      params_json ? params_json : \"{}\");",
        f"  return new alouette::generated::{cname}(params);",
        "}",
        f"{prefix}void alouette_physics_destroy(alouette::Model* model) {{",
        "  delete model;",
        "}",
        "}  // extern \"C\"",
    ]


def emit_files(ir, out_dir, plugin=False, header_only=False):
    """Generate `<out_dir>/physics_<name>.h` (and `.cxx` unless header-only/jacobian-only).

    \\param ir Validated IR dictionary.
    \\param out_dir Output directory path.
    \\param plugin Emit `extern "C"` plugin ABI entry points when True.
    \\param header_only Emit only the `.h` file when True.
    \\return List of written file paths.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = ir["name"]
    cname = ir["class_name"]
    h_path = out_dir / f"physics_{name}.h"
    cxx_path = out_dir / f"physics_{name}.cxx"

    h_lines = [
        "// SPDX-License-Identifier: GPL-3.0-or-later",
        "// Copyright 2026 Tommaso Barani",
        "/**",
        f" * \\file physics_{name}.h",
        f" * \\brief Generated portable Kokkos physics declarations for `{name}`; do not edit.",
        " * \\author Tommaso Barani",
        " */",
        "#pragma once",
        "",
        "#include <Kokkos_Core.hpp>",
        "#include <cmath>",
        "#include <complex>",
        "#include <cstddef>",
        "#include <iomanip>",
        "#include <locale>",
        "#include <sstream>",
        "#include <stdexcept>",
        "#include <string>",
        "#include <type_traits>",
        "",
    ]

    if ir["has_model"]:
        h_lines.extend([
            '#include "alouette/core/Parameters.h"',
            '#include "alouette/models/Model.h"',
            '#include "alouette/models/PhysicsIdentity.h"',
        ])
        if header_only:
            h_lines.extend([
                "#if __has_include(\"ExecSpace.h\") && __has_include(\"FieldAccess.h\")",
                '#include "ExecSpace.h"',
                '#include "FieldAccess.h"',
                "#define ALOUETTE_PHYSICS_HAS_INTERNAL_CORE 1",
                "#else",
                '#include "alouette/core/Runtime.h"',
                "#define ALOUETTE_PHYSICS_HAS_INTERNAL_CORE 0",
                "#endif",
            ])
        h_lines.append("")
    elif ir["parameters"]:
        h_lines.extend(['#include "alouette/core/Parameters.h"', ""])

    h_lines.extend([
        "namespace alouette::generated {",
        "",
    ])
    h_lines.extend(_emit_clamp_helper())
    h_lines.append("")

    if not ir["has_model"] and ir["has_jacobian"]:
        # Standalone Jacobian / constitutive header.
        h_lines.extend([
            f"namespace {name} {{",
            "",
        ])
        if ir["parameters"]:
            h_lines.extend(_emit_params_struct(ir))
            h_lines.append("")
        h_lines.extend(_emit_jacobian_block(ir, indent=""))
        h_lines.extend([
            "",
            f"}}  // namespace {name}",
            "",
            "}  // namespace alouette::generated",
        ])
        h_path.write_text("\n".join(h_lines) + "\n", encoding="utf-8")
        return [h_path]

    # Model class declaration.
    h_lines.extend([
        f"/**",
        f" * \\brief Generated single-source Host+Device Model for `{name}`.",
        f" */",
        f"class {cname} : public alouette::Model {{",
        " public:",
    ])
    h_lines.extend(_emit_params_struct(ir))
    h_lines.append("")
    if ir["has_jacobian"]:
        h_lines.extend(_emit_jacobian_block(ir, indent="  "))
        h_lines.append("")
    h_lines.extend([
        f"  /**",
        f"   * \\brief Construct `{cname}` with default parameters.",
        f"   */",
        f"  {cname}();",
        f"  /**",
        f"   * \\brief Construct `{cname}` with explicit POD parameters.",
        f"   * \\param params Runtime model parameters.",
        f"   */",
        f"  explicit {cname}(Params params);",
        f"  /**",
        f"   * \\brief Construct `{cname}` from validated key-value parameter overrides.",
        f"   * \\param overrides Runtime parameter overrides.",
        f"   */",
        f"  explicit {cname}(const alouette::Parameters& overrides);",
        f"  ~{cname}() override = default;",
        "",
        "  /** \\brief Number of non-conserved fields. \\return Non-conserved count. */",
        "  int n_nonconserved() const override;",
        "  /** \\brief Number of conserved fields. \\return Conserved count. */",
        "  int n_conserved() const override;",
        "  /** \\brief Whether spectral gradients/Laplacians are required. \\return True if needed. */",
        "  bool needs_gradients() const override;",
        "  /** \\brief Evaluate linear spectral symbol L_a(k). \\param field Field index. \\param grid Spectral grid. \\param L Output complex field. */",
        "  void linear_symbol(int field, const alouette::SpectralGrid2D& grid,",
        "                     alouette::Field<std::complex<double>>& L) const override;",
        "  /** \\brief Evaluate nonlinear spectral symbol P_a(k). \\param field Field index. \\param grid Spectral grid. \\param P Output complex field. */",
        "  void nonlinear_symbol(int field, const alouette::SpectralGrid2D& grid,",
        "                        alouette::Field<std::complex<double>>& P) const override;",
        "  /** \\brief Stabilization parameter S_a. \\param field Field index. \\return S_a. */",
        "  double stabilization(int field) const override;",
        "  /** \\brief Gradient energy coefficient kappa_a. \\param field Field index. \\return kappa_a. */",
        "  double gradient_coeff(int field) const override;",
        "  /** \\brief Whether field conserves mass. \\param field Field index. \\return True if conserved. */",
        "  bool conserves_mass(int field) const override;",
        "  /** \\brief Whether field carries a flux-divergence term. \\param field Field index. \\return True if flux-form. */",
        "  bool has_flux(int field) const override;",
        "  /** \\brief Evaluate local bulk energy density f(u). \\param u Input fields. \\param out Output density field. */",
        "  void bulk_density(const alouette::ConstFields& u,",
        "                    alouette::Field<double>& out) const override;",
        "  /** \\brief Evaluate local explicit RHS densities. \\param u Input fields. \\param N Output density fields. */",
        "  void explicit_rhs(const alouette::ConstFields& u,",
        "                    const alouette::Fields& N) const override;",
    ])
    if ir["needs_gradients"]:
        h_lines.extend([
            "  /** \\brief Evaluate derivative-dependent explicit RHS densities. \\param u Input fields. \\param d Field derivatives. \\param N Output density fields. */",
            "  void explicit_rhs(const alouette::ConstFields& u,",
            "                    const alouette::FieldDerivatives& d,",
            "                    const alouette::Fields& N) const override;",
        ])
    if ir["flux_exprs"]:
        h_lines.extend([
            "  /** \\brief Evaluate pointwise flux densities J_{a,c}. \\param u Input fields. \\param d Field derivatives. \\param J Output flux fields. */",
            "  void flux_density(const alouette::ConstFields& u,",
            "                    const alouette::FieldDerivatives& d,",
            "                    alouette::Fields& J) const override;",
        ])
    h_lines.extend([
        "  /** \\brief Evaluate a named derived field. \\param name Derived field name. \\param u Input fields. \\param out Output field. \\return True if provided. */",
        "  bool derived_field(const std::string& name, const alouette::ConstFields& u,",
        "                     alouette::Field<double>& out) const override;",
    ])
    if ir["has_source"]:
        h_lines.extend([
            "  /** \\brief Whether a manufactured source is present. \\return Always true. */",
            "  bool has_source() const override;",
            "  /** \\brief Evaluate manufactured source S_a(x, y, z, t). \\param field Field index. \\param grid Spectral grid. \\param t Simulation time. \\param out Output field. */",
            "  void source(int field, const alouette::SpectralGrid2D& grid, double t,",
            "              alouette::Field<double>& out) const override;",
        ])
    h_lines.extend([
        "  /** \\brief Model name. \\return Model name string. */",
        "  std::string name() const override;",
        "  /** \\brief Canonical physics definition including active runtime Params. \\return Canonical JSON string. */",
        "  std::string physics_definition() const override;",
        "  /** \\brief Active runtime parameters. \\return Const reference to Params. */",
        "  const Params& params() const noexcept { return p_; }",
        "",
        " private:",
        "  Params p_{};",
        "};",
    ])

    if header_only:
        h_lines.append("")
        h_lines.extend(_emit_internal_helpers())
        h_lines.append("")
        h_lines.extend(_emit_method_bodies(ir, inline_mode=True))
    h_lines.extend(["", "}  // namespace alouette::generated"])

    if plugin:
        h_lines.extend(_emit_plugin_exports_header(ir))
        if header_only:
            h_lines.append("")
            h_lines.extend(_emit_plugin_exports_impl(ir, inline_mode=True))

    h_path.write_text("\n".join(h_lines) + "\n", encoding="utf-8")
    written = [h_path]

    if not header_only:
        cxx_lines = [
            "// SPDX-License-Identifier: GPL-3.0-or-later",
            "// Copyright 2026 Tommaso Barani",
            "/**",
            f" * \\file physics_{name}.cxx",
            f" * \\brief Generated portable Kokkos physics implementation for `{name}`; do not edit.",
            " * \\author Tommaso Barani",
            " */",
            f'#include "physics_{name}.h"',
            "",
            "#if __has_include(\"ExecSpace.h\") && __has_include(\"FieldAccess.h\")",
            '#include "ExecSpace.h"',
            '#include "FieldAccess.h"',
            "#define ALOUETTE_PHYSICS_HAS_INTERNAL_CORE 1",
            "#else",
            '#include "alouette/core/Runtime.h"',
            "#define ALOUETTE_PHYSICS_HAS_INTERNAL_CORE 0",
            "#endif",
            "",
            "namespace alouette::generated {",
            "",
        ]
        cxx_lines.extend(_emit_internal_helpers())
        cxx_lines.append("")
        cxx_lines.extend(_emit_method_bodies(ir, inline_mode=False))
        cxx_lines.append("}  // namespace alouette::generated")
        if plugin:
            cxx_lines.append("")
            cxx_lines.extend(_emit_plugin_exports_impl(ir, inline_mode=False))
        cxx_path.write_text("\n".join(cxx_lines) + "\n", encoding="utf-8")
        written.append(cxx_path)

    return written


def _print_summary(ir):
    """Print a concise symbolic validation summary for `--check`."""
    print(f"OK: {ir['name']} (schema_version=2)")
    print(f"  parameters: {len(ir['parameters'])} ({', '.join(ir['parameters'])})")
    if ir["has_model"]:
        print(f"  fields: {ir['n_nonconserved']} nonconserved, {ir['n_conserved']} conserved "
              f"({', '.join(ir['field_names'])})")
        print(f"  needs_gradients: {ir['needs_gradients']}")
        print(f"  flux_fields: {[i for i, f in enumerate(ir['has_flux_flags']) if f]}")
        if ir["has_grand_potential"]:
            gp = ir["grand_potential"]
            print(f"  grand_potential: {len(gp['phases'])} phases "
                  f"({', '.join(p['name'] for p in gp['phases'])}), "
                  f"variable_mobility={gp['variable_mobility']}, "
                  f"partition_of_unity=verified")
        if ir["derived"]:
            print(f"  derived: {', '.join(ir['derived'])}")
    if ir["has_jacobian"]:
        jac = ir["jacobian"]
        print(f"  jacobian: {len(jac['laws'])} laws, {len(jac['outputs'])} outputs, "
              f"harmonic={'yes' if jac['harmonic'] is not None else 'no'}")


def main(argv=None):
    """CLI entry point for Schema v2 physics codegen.

    \\param argv Optional argument list (defaults to `sys.argv[1:]`).
    \\return Process exit code (0 on success, non-zero on error).
    """
    parser = argparse.ArgumentParser(
        description="Generate single-source portable Kokkos C++20 physics models from Schema v2 JSON."
    )
    parser.add_argument("spec", help="Path to Schema v2 (or v1) JSON specification.")
    parser.add_argument("out_dir", nargs="?", default=".", help="Output directory (default: .).")
    parser.add_argument("--check", action="store_true", help="Validate symbolically and print summary.")
    parser.add_argument("--plugin", action="store_true", help="Emit extern \"C\" plugin ABI v1 entry points.")
    parser.add_argument("--header-only", action="store_true", help="Emit only physics_<name>.h.")
    parser.add_argument("--v1-forward", action="store_true",
                        help="Forward Schema v1 specs directly to tools/codegen_free_energy.py.")
    args = parser.parse_args(argv)

    spec_path = Path(args.spec)
    try:
        raw = json.loads(spec_path.read_text(encoding="utf-8"))
    except Exception as exc:
        sys.stderr.write(f"ERROR: failed to read {spec_path}: {exc}\n")
        return 1

    if not isinstance(raw, dict):
        sys.stderr.write(f"ERROR: {spec_path} must contain a JSON object\n")
        return 1

    is_v2 = raw.get("schema_version") == 2
    if not is_v2 and args.v1_forward:
        v1_tool = Path(__file__).with_name("codegen_free_energy.py")
        cmd = [sys.executable, str(v1_tool), str(spec_path)]
        if args.check:
            cmd.append("--check")
        else:
            cmd.append(args.out_dir)
        return subprocess.call(cmd)

    try:
        spec_v2 = raw if is_v2 else _normalize_v1_to_v2(raw)
        ir = _parse_and_validate_spec(spec_v2)
        if args.check:
            _print_summary(ir)
            return 0
        written = emit_files(ir, args.out_dir, plugin=args.plugin, header_only=args.header_only)
        for path in written:
            print(f"wrote {path}")
        return 0
    except CodegenError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
