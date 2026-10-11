#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""
gen_derivative_reference.py — emit a checked-in, sympy-computed reference table
for the free-energy codegen cross-check (tests/test_codegen_sympy_crosscheck.cxx).

\file gen_derivative_reference.py
\brief Emit the sympy-computed reference table for the codegen cross-check.
\author Tommaso Barani

For every free_energies/*.json it evaluates the *declared* bulk free energy and
its exact symbolic derivative d(f)/d(u_a) at a deterministic set of sample
field tuples, applies the Model interface convention for the explicit density

    n_a = -M_a * df/du_a   (non-conserved)   or   df/du_a   (conserved)

and writes a C++ header with the resulting tables plus a `for_each_model`
template that instantiates each generated Model. The C++ test never imports
sympy: it only reads the generated header.

This is deliberately an *independent* computation path from the codegen: it
differentiates and evaluates directly with sympy (no CSE, no C++ rendering),
so a bug in the codegen's expression rendering or CSE would show up as a
mismatch.

Usage:

    python3 tools/gen_derivative_reference.py \
        free_energies tests/reference/codegen_reference.h

Regenerate whenever a free_energies/*.json is added or changed.
"""
import argparse
import glob
import json
import os
import sys

try:
    import sympy as sp
except ImportError:  # pragma: no cover
    sys.stderr.write("ERROR: sympy is required (spack py-sympy).\n")
    raise

## Number of sample field tuples evaluated per model (low-discrepancy, so the
## tables are reproducible without a random seed).
N_SAMPLES = 64
## Lower and upper bound of the sampling interval, per field.
LO, HI = -1.5, 1.5
## Golden-ratio conjugate: the additive-series stride of the 1-D sample lattice.
_PHI = 0.6180339887498949
## Second conjugate shift, so each field sees a different sample lattice.
_PSI = 0.3819660112501051


def frac(x):
    r"""Return the fractional part of x.

    \param x Value to reduce.
    \return `x - int(x)`, in [0, 1).
    """
    return x - int(x)


def sample_value(s, a):
    r"""Deterministic sample value for sample s, field a in [LO, HI].

    \param s Sample index in [0, N_SAMPLES).
    \param a Field index.
    \return The sample value for tuple s, field a, inside [LO, HI].
    """
    f = frac((s + 1) * _PHI + (a + 1) * _PSI)
    return LO + (HI - LO) * f


def resolve(params, value):
    r"""Resolve a coefficient that may be a parameter name or a number.

    \param params Declared parameter table from the JSON.
    \param value Parameter name (a `str` key into params) or a number.
    \return The coefficient as a float.
    """
    if isinstance(value, str):
        if value not in params:
            raise KeyError(f"unknown parameter {value!r}")
        return float(params[value])
    return float(value)


def emit(out_path, out_dir):
    r"""Evaluate the reference tables and write the cross-check header.

    Re-implements the Model convention independently of the codegen (plain
    sympy `subs`, no CSE and no C++ rendering), which is what makes the
    resulting header a genuine cross-check.

    \param out_path Header file to write.
    \param out_dir Directory holding the free-energy JSON declarations.
    \return 0 on success, 1 when no JSON declaration is found.
    """
    json_paths = sorted(glob.glob(os.path.join(out_dir, "*.json")))
    if not json_paths:
        sys.stderr.write(f"ERROR: no JSON found in {out_dir}\n")
        return 1

    blocks = []       # (name, cname, nf, nc, arrays)
    for path in json_paths:
        with open(path) as f:
            spec = json.load(f)
        name = spec["name"]
        params = spec.get("parameters", {})
        noncons = list(spec.get("nonconserved", []))
        cons = list(spec.get("conserved", []))
        fields = noncons + cons
        nc = len(noncons)
        nf = len(fields)

        bulk_str = spec.get("helmholtz", spec.get("bulk"))
        syms = {fld: sp.symbols(fld, real=True) for fld in fields}
        bulk = sp.sympify(bulk_str, locals=syms)
        derivs = [sp.diff(bulk, syms[fld]) for fld in fields]

        grad = spec.get("gradient_coeff", {})
        mob = spec.get("mobility", {})
        cap = {}
        for a, fld in enumerate(fields):
            _ = resolve(params, grad.get(fld, params.get("kappa", 1.0)))
            cap[a] = resolve(params, mob.get(fld, params.get("M", 1.0)))

        field_vals = []
        rhs_vals = []
        bulk_vals = []
        for s in range(N_SAMPLES):
            vals = [sample_value(s, a) for a in range(nf)]
            sub = {syms[fields[a]]: sp.Float(vals[a]) for a in range(nf)}
            bval = float(sp.N(bulk.subs(sub), 20))
            bulk_vals.append(bval)
            for a in range(nf):
                d = float(sp.N(derivs[a].subs(sub), 20))
                exp = (-cap[a] * d) if a < nc else d
                field_vals.append(vals[a])
                rhs_vals.append(exp)
        blocks.append((name, fields, nc, nf, field_vals, rhs_vals, bulk_vals,
                       [cap[a] for a in range(nf)]))

    lines = []
    lines.append("// SPDX-License-Identifier: GPL-3.0-or-later")
    lines.append("// Copyright 2026 Tommaso Barani")
    lines.append("/**")
    lines.append(f" * \\file {os.path.basename(out_path)}")
    lines.append(" * \\brief AUTO-GENERATED reference tables for "
                 "tests/test_codegen_sympy_crosscheck.cxx.")
    lines.append(" * \\author Tommaso Barani")
    lines.append(" *")
    lines.append(" * Generated by tools/gen_derivative_reference.py -- do not "
                 "edit by hand;")
    lines.append(" * edit the generator and re-run it, or the change will be "
                 "overwritten.")
    lines.append(f" * {N_SAMPLES} sample field tuples per model over "
                 f"[{LO}, {HI}] per field.")
    lines.append(" * The C++ test compares the generated Model against these "
                 "values; it does not import sympy.")
    lines.append(" */")
    lines.append("#pragma once")
    lines.append("")
    for name, _f, _nc, _nf, *_ in blocks:
        lines.append(f'#include "free_energy_{name}.h"')
    lines.append("")
    lines.append("#include <cstddef>")
    lines.append("")
    lines.append("namespace alouette {")
    lines.append("namespace reference {")
    lines.append("")
    lines.append("/// Number of sample field tuples stored per model.")
    lines.append(f"constexpr int kNSamples = {N_SAMPLES};")
    lines.append("")
    lines.append("/**")
    lines.append(" * \\brief One model's reference tables, as produced by sympy.")
    lines.append(" *")
    lines.append(" * The pointers are non-owning: each points at one of the "
                 "`inline constexpr`")
    lines.append(" * arrays below, which live for the duration of the program.")
    lines.append(" */")
    lines.append("struct ModelReference {")
    lines.append("  const char* name;            ///< Model name, e.g. "
                 "\\c spinodal_ch.")
    lines.append("  int n_fields;                ///< Total number of fields.")
    lines.append("  int n_nonconserved;          ///< Non-conserved fields "
                 "(conserved follow).")
    lines.append("  int n_samples;               ///< Rows in the tables below.")
    lines.append("  const double* field_values;  ///< [n_samples * n_fields] "
                 "sample tuples.")
    lines.append("  const double* explicit_rhs;  ///< [n_samples * n_fields] "
                 "exact d(f)/du_a.")
    lines.append("  const double* bulk_value;    ///< [n_samples] local bulk "
                 "density f.")
    lines.append("  const double* mobility;      ///< [n_fields] declared "
                 "mobilities.")
    lines.append("};")
    lines.append("")

    def fmt_arr(vals):
        return ", ".join(repr(float(v)) for v in vals)

    for name, fields, nc, nf, fv, rv, bv, mv in blocks:
        lines.append(f"/// Reference field tuples for model \\c {name}, "
                     f"[n_samples * n_fields].")
        lines.append(f"inline constexpr double {name}_field_values[] = "
                     f"{{{fmt_arr(fv)}}};")
        lines.append(f"/// Exact symbolic d(f)/du_a for \\c {name}, "
                     f"[n_samples * n_fields].")
        lines.append(f"inline constexpr double {name}_explicit_rhs[] = "
                     f"{{{fmt_arr(rv)}}};")
        lines.append(f"/// Local bulk density f for \\c {name}, [n_samples].")
        lines.append(f"inline constexpr double {name}_bulk_value[] = "
                     f"{{{fmt_arr(bv)}}};")
        lines.append(f"/// Declared mobilities for \\c {name}, [n_fields].")
        lines.append(f"inline constexpr double {name}_mobility[] = "
                     f"{{{fmt_arr(mv)}}};")
        lines.append("")

    lines.append("/**")
    lines.append(" * \\brief Invoke a callback once per generated model.")
    lines.append(" * \\tparam Fn Callable taking (const alouette::Model&, "
                 "const ModelReference&).")
    lines.append(" * \\param fn Callback invoked once per model, in a stable "
                 "order.")
    lines.append(" */")
    lines.append("template <class Fn>")
    lines.append("void for_each_model(Fn&& fn) {")
    for name, fields, nc, nf, *_ in blocks:
        lines.append("  {")
        lines.append(f"    alouette::generated::FreeEnergy_{name} m;")
        lines.append("    ModelReference r{"
                     f'"{name}", {nf}, {nc}, kNSamples,'
                     f" {name}_field_values, {name}_explicit_rhs,"
                     f" {name}_bulk_value, {name}_mobility}};")
        lines.append("    fn(m, r);")
        lines.append("  }")
    lines.append("}")
    lines.append("")
    lines.append("}  // namespace reference")
    lines.append("}  // namespace alouette")
    lines.append("")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"wrote {out_path} ({len(blocks)} models, {N_SAMPLES} samples each)")
    return 0


def main():
    r"""Regenerate the cross-check reference header from the free energies.

    \return The exit code returned by \ref emit.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("free_energy_dir", help="directory of free-energy JSONs")
    p.add_argument("out_path", help="output C++ header")
    args = p.parse_args()
    return emit(args.out_path, args.free_energy_dir)


if __name__ == "__main__":
    sys.exit(main())
