#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""
\file
\brief Generate test6 constitutive and harmonic-face derivatives from JSON.
\author Tommaso Barani
"""
import json
from pathlib import Path
import sys

import sympy as sp
from sympy.printing.cxx import CXX11CodePrinter
from sympy.printing.precedence import PRECEDENCE

try:
    from _safe_expr import DEFAULT_ALLOWED_FUNCS, safe_parse_expr
except ImportError:
    from tools._safe_expr import DEFAULT_ALLOWED_FUNCS, safe_parse_expr


class _PoreCodePrinter(CXX11CodePrinter):
    r"""C++ expression printer expanding small integer powers to products."""

    def _print_Pow(self, expr):
        r"""Render integer powers in [-8, 8] without calling `pow`.

        \param expr SymPy power expression.
        \return C++ source text for the power expression.
        """
        base, exp = expr.as_base_exp()
        if exp.is_Integer:
            n = int(exp)
            if n == 0:
                return "1.0"
            if 1 <= n <= 8:
                b = self.parenthesize(base, PRECEDENCE["Mul"])
                return "(" + " * ".join(b for _ in range(n)) + ")"
            if -8 <= n <= -1:
                b = self.parenthesize(base, PRECEDENCE["Mul"])
                denom = " * ".join(b for _ in range(-n))
                return f"(1.0 / ({denom}))" if -n > 1 else f"(1.0 / {b})"
        return super()._print_Pow(expr)


def _cxx(expr):
    r"""Render a SymPy expression to C++ with small integer powers expanded.

    \param expr SymPy expression to render.
    \return C++ source string.
    """
    return _PoreCodePrinter().doprint(expr)


def generate(output):
    r"""Emit a standalone header; derivatives follow the clamped fraction branch.

    \param output Path to the generated C++ header file.
    """
    data = json.loads(Path(__file__).with_name("pore_test6_laws.json").read_text())
    f, psi, T, s, z, rv, R, k, xi, D, M, rs, rsl, omega, eq = sp.symbols(
        "f psi T s z rv R k xi D M rs rsl omega eq")
    variables = {str(x): x for x in (f, psi, T, s, z, rv, R, k, xi, D, M, rs, rsl, omega, eq)}
    allowed_funcs = {**DEFAULT_ALLOWED_FUNCS, "diff": sp.diff}
    h = safe_parse_expr(
        data["interpolation"],
        locals_map=variables,
        allowed_funcs=allowed_funcs,
        allow_unknown_symbols=False,
    )
    W = safe_parse_expr(
        data["barrier"],
        locals_map=variables,
        allowed_funcs=allowed_funcs,
        allow_unknown_symbols=False,
    )
    variables.update(h=h, W=W)
    expressions = {
        name: safe_parse_expr(
            data[key],
            locals_map=variables,
            allowed_funcs=allowed_funcs,
            allow_unknown_symbols=False,
        )
        for name, key in (("C", "capacity"), ("m", "mobility"),
                          ("phase", "phase"), ("L", "history"),
                          ("theta", "theta"), ("rho", "rho"))
    }
    outputs = {}
    for name, expression in expressions.items():
        outputs[name] = expression
        if name in ("m", "phase", "L", "theta"):
            outputs[name+"_f"] = sp.diff(expression, f) + (sp.diff(expression, s)-sp.diff(expression, z))*sp.Symbol("ds")
        if name in ("phase", "theta"):
            outputs[name+"_psi"] = sp.diff(expression, psi)
    lines = [
        "// SPDX-License-Identifier: GPL-3.0-or-later",
        "// Copyright 2026 Tommaso Barani",
        "/** \\file pore_test6_generated.h",
        " * \\brief Generated test6 coefficients and derivatives; do not edit.",
        " * \\author Tommaso Barani */",
        "#pragma once",
        '#include "alouette/models/PoreMigration.h"',
        "#include <cmath>",
        "#ifdef ALOUETTE_HAVE_GPU",
        "#include <Kokkos_Macros.hpp>",
        "#define ALOUETTE_TEST6_INLINE KOKKOS_INLINE_FUNCTION",
        "#else",
        "#define ALOUETTE_TEST6_INLINE inline",
        "#endif",
        "namespace alouette::time::test6_generated {",
        "struct Coeff {",
    ]
    lines += [f"  double {name};" for name in outputs]
    lines += ["};",
              "/// Temperature-only constitutive data, reusable while `T` is fixed.",
              "struct TemperatureData {",
              "  double T;   ///< Temperature.",
              "  double rv;  ///< Vapour equilibrium concentration.",
              "  double eq;  ///< Equilibrium potential.",
              "};",
              "/// Evaluate the temperature-only part once for a fixed `T`.",
              "inline TemperatureData temperature_data(double T, const PoreMigration& model) {",
              "  return {T, model.rho_vap_eq(T), model.psi_eq(T)};",
              "}",
              "ALOUETTE_TEST6_INLINE Coeff evaluate_law(double f, double psi, const TemperatureData& temp,",
              "                                          const PoreMigrationParams& p, double omega) {",
              "  const double t=f<0.0 ? 0.0 : (f>1.0 ? 1.0 : f);",
              "  const double h="+_cxx(sp.factor(h.subs(f, sp.Symbol("t"))))+";",
              "  const double u=1-t, hc="+_cxx(sp.factor(h.subs(f, sp.Symbol("u"))))+";",
              "  const double s=t>0.5 ? 1-hc : h, z=t>0.5 ? hc : 1-h;",
              "  const double ds = (f>0 && f<1) ? "+_cxx(sp.factor(sp.diff(h, f)))+" : 0.0;",
              "  const double T=temp.T;",
              "  const double rv=temp.rv, eq=temp.eq;",
              "  const double R=p.gas_constant, k=p.curvature_ratio, xi=p.xi;",
              "  const double D=p.diffusivity_vapor, M=p.mobility, rs=p.rhos, rsl=p.rhos_tilde;"]
    common, reduced = sp.cse([sp.factor(v) for v in outputs.values()])
    lines += [f"  const double {symbol} = {_cxx(expression)};" for symbol, expression in common]
    lines += ["  return {"+", ".join(_cxx(v) for v in reduced)+"};", "}",
              "inline Coeff evaluate(double f, double psi, const TemperatureData& temp, const PoreMigration& model) {",
              "  return evaluate_law(f, psi, temp, model.params(), model.omega());",
              "}",
              "/// Compatibility wrapper: evaluate the temperature data on the fly.",
              "inline Coeff evaluate(double f, double psi, double T, const PoreMigration& model) {",
              "  return evaluate(f, psi, temperature_data(T, model), model);",
              "}"]
    a, b = sp.symbols("a b")
    harmonic = safe_parse_expr(
        data["harmonic"],
        locals_map={"a": a, "b": b},
        allowed_funcs=allowed_funcs,
        allow_unknown_symbols=False,
    )
    lines += ["ALOUETTE_TEST6_INLINE double harmonic(double a, double b) {",
              "  return a+b>0 ? "+_cxx(harmonic)+" : 0.0;", "}",
              "ALOUETTE_TEST6_INLINE double harmonic_direction(double a, double b, double da, double db) {",
              "  if (a+b==0) return 0.0;",
              "  return ("+_cxx(sp.factor(sp.diff(harmonic, a)))+")*da + ("+
              _cxx(sp.factor(sp.diff(harmonic, b)))+")*db;", "}", "}",
              "#undef ALOUETTE_TEST6_INLINE"]
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    generate(sys.argv[1])
