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


def generate(output):
    """Emit a standalone header; derivatives follow the clamped fraction branch."""
    data = json.loads(Path(__file__).with_name("pore_test6_laws.json").read_text())
    f, psi, T, s, z, rv, R, k, xi, D, M, rs, rsl, omega, eq = sp.symbols(
        "f psi T s z rv R k xi D M rs rsl omega eq")
    variables = {str(x): x for x in (f, psi, T, s, z, rv, R, k, xi, D, M, rs, rsl, omega, eq)}
    h = sp.sympify(data["interpolation"], locals=variables)
    W = sp.sympify(data["barrier"], locals=variables)
    variables.update(h=h, W=W, diff=sp.diff)
    expressions = {name: sp.sympify(data[key], locals=variables)
                   for name, key in (("C", "capacity"), ("m", "mobility"),
                                     ("phase", "phase"), ("L", "history"),
                                     ("theta", "theta"), ("rho", "rho"))}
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
        "#if defined(__CUDACC__)",
        "#define ALOUETTE_TEST6_INLINE __host__ __device__ inline",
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
              "  const double h="+sp.cxxcode(sp.factor(h.subs(f, sp.Symbol("t"))))+";",
              "  const double u=1-t, hc="+sp.cxxcode(sp.factor(h.subs(f, sp.Symbol("u"))))+";",
              "  const double s=t>0.5 ? 1-hc : h, z=t>0.5 ? hc : 1-h;",
              "  const double ds = (f>0 && f<1) ? "+sp.cxxcode(sp.factor(sp.diff(h, f)))+" : 0.0;",
              "  const double T=temp.T;",
              "  const double rv=temp.rv, eq=temp.eq;",
              "  const double R=p.gas_constant, k=p.curvature_ratio, xi=p.xi;",
              "  const double D=p.diffusivity_vapor, M=p.mobility, rs=p.rhos, rsl=p.rhos_tilde;"]
    common, reduced = sp.cse([sp.factor(v) for v in outputs.values()])
    lines += [f"  const double {symbol} = {sp.cxxcode(expression)};" for symbol, expression in common]
    lines += ["  return {"+", ".join(sp.cxxcode(v) for v in reduced)+"};", "}",
              "inline Coeff evaluate(double f, double psi, const TemperatureData& temp, const PoreMigration& model) {",
              "  return evaluate_law(f, psi, temp, model.params(), model.omega());",
              "}",
              "/// Compatibility wrapper: evaluate the temperature data on the fly.",
              "inline Coeff evaluate(double f, double psi, double T, const PoreMigration& model) {",
              "  return evaluate(f, psi, temperature_data(T, model), model);",
              "}"]
    a, b = sp.symbols("a b")
    harmonic = sp.sympify(data["harmonic"], locals={"a": a, "b": b})
    lines += ["ALOUETTE_TEST6_INLINE double harmonic(double a, double b) {",
              "  return a+b>0 ? "+sp.cxxcode(harmonic)+" : 0.0;", "}",
              "ALOUETTE_TEST6_INLINE double harmonic_direction(double a, double b, double da, double db) {",
              "  if (a+b==0) return 0.0;",
              "  return ("+sp.cxxcode(sp.factor(sp.diff(harmonic, a)))+")*da + ("+
              sp.cxxcode(sp.factor(sp.diff(harmonic, b)))+")*db;", "}", "}",
              "#undef ALOUETTE_TEST6_INLINE"]
    # CUDA provides its device overloads in the global namespace. Keep the
    # symbolic expressions identical in the Host and CUDA builds.
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(("\n".join(lines)+"\n").replace("std::pow", "::pow"))


if __name__ == "__main__":
    generate(sys.argv[1])
