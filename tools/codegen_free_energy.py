#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file codegen_free_energy.py
# \brief Generate a C++ `Model` implementation from a free-energy JSON declaration.
# \author Tommaso Barani

import argparse
import json
import math
import os
import sys

try:
    import sympy as sp
except ImportError:
    sys.stderr.write(
        "ERROR: sympy is required for free-energy codegen "
        "(install via the spack env: `spack env activate alouette` "
        "or `pip install sympy`).\n"
    )
    raise

## Elementary functions we know how to render (any other sympy node makes the
## codegen fail loudly rather than emit something unverifiable).
FUNC_MAP = {
    "exp": "std::exp",
    "log": "std::log",
    "sqrt": "std::sqrt",
    "sin": "std::sin",
    "cos": "std::cos",
    "tanh": "std::tanh",
    "Abs": "std::fabs",
}

DEVICE_FUNC_MAP = {
    "exp": "Kokkos::exp",
    "log": "Kokkos::log",
    "sqrt": "Kokkos::sqrt",
    "sin": "Kokkos::sin",
    "cos": "Kokkos::cos",
    "tanh": "Kokkos::tanh",
    "Abs": "Kokkos::fabs",
}


def to_c(expr, sym_map, device=False):
    r"""Render a sympy expression as a C++ double expression.

    `sym_map` maps a sympy symbol name to the C++ text that accesses it
    (e.g. "phi" -> "u[0].get().host(i, j)"). Symbol names not in the map
    are emitted verbatim (used for CSE temporaries and x/y/t).

    \param expr Sympy expression to render.
    \param sym_map Symbol name to the C++ text that reads it.
    \param device Emit Kokkos device math functions instead of `std::`.
    \return The C++ source text evaluating expr.
    """
    if expr.is_Number:
        if expr.is_Integer:
            return f"{int(expr)}.0"
        if expr.is_Rational:
            return f"({int(expr.p)}.0 / {int(expr.q)}.0)"
        return f"{float(expr)!r}"
    if expr.is_Symbol:
        return sym_map.get(expr.name, expr.name)
    if expr.is_Add:
        return " + ".join(
            f"({to_c(a, sym_map, device=device)})" for a in expr.args
        )
    if expr.is_Mul:
        return " * ".join(
            f"({to_c(a, sym_map, device=device)})" for a in expr.args
        )
    if expr.is_Pow:
        base, exp = expr.as_base_exp()
        if exp.is_Integer and 0 <= int(exp) <= 8:
            n = int(exp)
            if n == 0:
                return "1.0"
            return "(" + " * ".join(
                f"({to_c(base, sym_map, device=device)})" for _ in range(n)
            ) + ")"
        pow_fn = "Kokkos::pow" if device else "std::pow"
        return (
            f"{pow_fn}({to_c(base, sym_map, device=device)}, "
            f"{to_c(exp, sym_map, device=device)})"
        )
    name = type(expr).__name__
    fmap = DEVICE_FUNC_MAP if device else FUNC_MAP
    if name in fmap:
        return f"{fmap[name]}({to_c(expr.args[0], sym_map, device=device)})"
    raise ValueError(
        f"codegen: unsupported expression node {name!r} in {expr}. "
        "Simplify the free-energy expression or extend the codegen."
    )


def cse_block(exprs, sym_map, indent, device=False, prefix="x"):
    r"""Return (declaration_lines, [rendered_exprs]) with shared CSE.

    Common subexpressions are lifted into `const double` temporaries so the
    generated body evaluates each shared subexpression once.

    \param exprs Expressions to share subexpressions across.
    \param sym_map Symbol name to the C++ text that reads it.
    \param indent Leading whitespace for each generated declaration line.
    \param device Emit Kokkos device math functions instead of `std::`.
    \param prefix Symbol prefix for generated CSE temporaries.
    \return A (declaration_lines, rendered_exprs) pair, one rendered
            expression per entry of exprs.
    """
    reps, reduced = sp.cse(
        exprs, symbols=sp.numbered_symbols(prefix), optimizations="basic"
    )
    if not isinstance(reduced, (list, tuple)):
        reduced = [reduced]
    lines = [
        f"{indent}const double {sym} = {to_c(sub, sym_map, device=device)};"
        for sym, sub in reps
    ]
    return lines, [to_c(r, sym_map, device=device) for r in reduced]


def resolve(params, value):
    r"""Resolve a coefficient that may be a parameter name or a number.

    \param params Declared parameter table from the JSON.
    \param value Parameter name (a `str` key into params) or a number.
    \return The coefficient as a float.
    """
    if isinstance(value, bool):
        raise CodegenError(
            f"codegen: coefficient {value!r} must be numeric, not bool")
    try:
        if isinstance(value, str):
            if value not in params:
                raise CodegenError(f"codegen: unknown parameter {value!r}")
            resolved = params[value]
            if isinstance(resolved, bool):
                raise CodegenError(
                    f"codegen: parameter {value!r} ({resolved!r}) must be numeric, not bool")
            return float(resolved)
        return float(value)
    except (KeyError, ValueError, TypeError) as e:
        raise CodegenError(
            f"codegen: invalid coefficient {value!r}: {e}") from e


class CodegenError(Exception):
    r"""A declaration the generator refuses, with a reason to show the user."""


## Field names the generated translation unit already uses as C++ identifiers
## or as expression symbols. `to_c` emits an unmapped symbol VERBATIM (that is
## how the manufactured source's x/y/z/t reach the generated code), so a field
## with one of those names would be rendered as the coordinate instead of
## through its `u[a]` accessor.
_RESERVED_FIELD_NAMES = frozenset({"x", "y", "z", "t"})

## C++ keywords the emitters use as identifiers in the generated text. A field
## named like one of them is refused rather than admitted into a declaration
## whose generated code already means something else by that word.
_EMITTER_KEYWORDS = frozenset({
    "auto", "bool", "case", "class", "const", "default", "double", "else",
    "false", "for", "if", "int", "namespace", "return", "struct", "switch",
    "throw", "true", "void",
})


def validate_field_names(fields, params):
    r"""Refuse field names the generated code cannot keep distinct.

    A07 of the 2026-11-09 audit. The field list is `nonconserved + conserved`,
    so a name in both lists used to produce two model fields mapped to the
    same C++ expression: the generated `N[a]` writes then race over one value.
    A name that collides with a declared parameter, with the manufactured
    source's coordinate symbols, with SymPy's common-subexpression temporaries
    (`x0`, `x1`, ...), or with a C++ keyword the emitter uses is refused for
    the same reason: the generated text cannot say which one was meant.

    \param fields Field names in interface order.
    \param params Declared parameter table.
    \raises CodegenError On a duplicate, a parameter-name collision, or a name
            the generated text already uses.
    """
    seen = set()
    for fld in fields:
        if fld in seen:
            raise CodegenError(
                "the field {!r} is declared more than once (across "
                "'nonconserved' and 'conserved', or inside one list); two "
                "model fields would map to the same C++ expression".format(fld))
        seen.add(fld)
        if fld in params:
            raise CodegenError(
                "the field name {!r} collides with a declared parameter of the "
                "same name; rename one of them".format(fld))
        if fld in _RESERVED_FIELD_NAMES:
            raise CodegenError(
                "the field name {!r} is reserved by the generated code (the "
                "manufactured source's coordinate symbols); choose "
                "another".format(fld))
        if fld in _EMITTER_KEYWORDS:
            raise CodegenError(
                "the field name {!r} is a C++ keyword used by the generated "
                "code; choose another".format(fld))
        if len(fld) > 1 and fld[0] == "x" and fld[1:].isdigit():
            raise CodegenError(
                "the field name {!r} collides with the generated code's "
                "common-subexpression temporaries (x0, x1, ...); choose "
                "another".format(fld))


def validate_coefficients(fields, kappas, mobilities, Ss):
    r"""Refuse a non-finite or negative kappa, mobility or stabilization.

    A07 of the 2026-11-09 audit. The grand-potential path already refuses a
    negative mobility (`parse_grand_potential_mobility`); the standard path
    accepted one, and a negative kappa or M turns the implicit linear symbol
    into an anti-diffusion that will run and amplify. `kappa = 0` is legal (no
    gradient energy), negative is not.

    \param fields Field names in interface order.
    \param kappas Per-field gradient coefficients.
    \param mobilities Per-field mobilities.
    \param Ss Per-field stabilization coefficients.
    \raises CodegenError On any non-finite or negative value, naming every
            offender.
    """
    bad = []
    for label, values in (("kappa", kappas), ("mobility", mobilities),
                          ("S", Ss)):
        for fld, value in zip(fields, values):
            if not math.isfinite(value) or value < 0.0:
                bad.append("{}[{}] = {!r}".format(label, fld, value))
    if bad:
        raise CodegenError(
            "the kappa, mobility and S coefficients must be finite and "
            "non-negative; got {}".format(", ".join(bad)))


## The composition symbol inside a phase free energy, and its conjugate.
## A phase declares `f` as a function of `c` ALONE: the Legendre transform is
## per phase, so it cannot be taken of a lumped expression -- which is why the
## grand-potential schema carries per-phase f rather than reusing `helmholtz`.
COMPOSITION = sp.Symbol("c", real=True)
MU = sp.Symbol("mu", real=True)


def build_grand_potential(spec, params, fields):
    r"""Derive the grand-potential quantities, or refuse with a reason.

    The symbolic job, and the three refusals that keep it honest:

      * ``f'(c) = mu`` must invert to a SINGLE closed form. A general free
        energy does not: sympy returns several roots, or a ``RootOf``. Falling
        back to a runtime root find would bury a per-cell Newton solve in a hot
        loop, so it is refused here instead.
      * The phases must have EQUAL susceptibility ``chi = 1/f''``. That is the
        approved M3 restriction; unequal chi makes the mu operator
        variable-coefficient, which is milestone M3b and must not be generated
        silently.
      * The interpolation functions must sum to 1, or the bulk contributions are
        double counted.

    \param spec   The whole declaration.
    \param params Declared parameter table (name -> value).
    \param fields Order-parameter field names, in layout order.
    \return Dict of derived sympy expressions and names.
    \raises CodegenError On any refusal, naming the cause.
    """
    gp = spec["grand_potential"]
    phases = gp.get("phases", {})
    interp = gp.get("interpolation", {})
    if len(phases) != 2:
        raise CodegenError(
            "grand_potential requires exactly two phases, got {}.".format(
                len(phases)))
    if set(interp) != set(phases):
        raise CodegenError(
            "grand_potential: 'interpolation' must name exactly the declared "
            "phases {}; got {}.".format(sorted(phases), sorted(interp)))

    # A phase f may reference parameters BY NAME (unlike `helmholtz`, whose
    # existing declarations inline their numbers). Resolve them to numbers
    # before deriving, so the emitted code inlines constants exactly as the rest
    # of the generator does.
    #
    # Match by NAME, not by symbol identity: `sympify` creates its free symbols
    # with default assumptions, so `Symbol("chi")` from the parser is NOT equal
    # to a `Symbol("chi", real=True)` we construct ourselves.
    syms = {f: sp.Symbol(f, real=True) for f in fields}

    derived = {}
    for pname, pdef in phases.items():
        if "f" not in pdef:
            raise CodegenError(
                "grand_potential phase {!r} declares no 'f'.".format(pname))
        expr = sp.sympify(pdef["f"], locals=dict(syms, c=COMPOSITION))
        unknown = expr.free_symbols - {COMPOSITION} - set(syms.values())
        bad = [u for u in unknown if str(u) not in params]
        if bad:
            raise CodegenError(
                "grand_potential phase {!r}: 'f' mentions {} which is neither a "
                "declared parameter nor the composition symbol 'c'.".format(
                    pname, ", ".join(sorted(str(u) for u in bad))))
        f_expr = sp.expand(expr.subs({u: float(params[str(u)]) for u in unknown}))

        if COMPOSITION not in f_expr.free_symbols:
            raise CodegenError(
                "grand_potential phase {!r}: 'f' does not depend on 'c', so "
                "f'(c) = mu cannot be inverted.".format(pname))

        fpp = sp.diff(f_expr, COMPOSITION, 2)
        roots = sp.solve(sp.Eq(sp.diff(f_expr, COMPOSITION), MU), COMPOSITION)
        if len(roots) != 1:
            raise CodegenError(
                "grand_potential phase {!r}: f'(c) = mu has {} roots, not one, "
                "so the local-equilibrium solve would be ambiguous. Use a free "
                "energy with a single-valued inverse (a parabola does).".format(
                    pname, len(roots)))
        c_of_mu = sp.simplify(roots[0])
        if c_of_mu.atoms(sp.RootOf):
            raise CodegenError(
                "grand_potential phase {!r}: f'(c) = mu has NO CLOSED FORM "
                "(sympy returned a RootOf). A runtime root find is deliberately "
                "not generated: it would hide a per-cell Newton solve in the "
                "inner loop. Use a free energy that inverts in closed form."
                .format(pname))

        derived[pname] = {
            "f": f_expr,
            "c_of_mu": sp.expand(c_of_mu),
            "omega": sp.expand(sp.simplify(
                f_expr.subs(COMPOSITION, c_of_mu) - MU * c_of_mu)),
            "chi": sp.simplify(1 / fpp),
        }

    # Each phase's susceptibility must be a CONSTANT. That much is required for
    # the closed-form recovery mu = mu_eq + (c - c_eq(phi))/chi(phi) to be a
    # division rather than a root find.
    #
    # Whether the phases must have the SAME constant is a different question, and
    # it belongs to the EMISSION, not here: unequal chi is perfectly well defined
    # pointwise -- c_p, omega_p and chi_p are all exact -- and only the emitted
    # OPERATOR needs matching chi. Enforcing it here would refuse the
    # thermodynamic half of a legitimate fixture.
    for pname, d in derived.items():
        if d["chi"].free_symbols:
            raise CodegenError(
                "grand_potential phase {!r}: the susceptibility 1/f'' = {} "
                "depends on the composition, so it is not a constant. Only "
                "constant susceptibilities are supported.".format(
                    pname, d["chi"]))
        # chi = 1/f'' must be POSITIVE: it is a susceptibility, and the
        # inversion mu = (c - c_eq)/chi divides by it. A zero or negative chi
        # would either divide by zero or silently invert the sign of the driving
        # force, so it is refused rather than carried.
        if d["chi"].is_real and d["chi"] <= 0:
            raise CodegenError(
                "grand_potential phase {!r}: the susceptibility 1/f'' = {} is "
                "not positive. f must be convex in c for the inversion to be "
                "well posed.".format(pname, d["chi"]))
    ref_name = next(iter(derived))
    ref_chi = derived[ref_name]["chi"]
    chi_matched = all(sp.simplify(d["chi"] - ref_chi) == 0
                      for d in derived.values())

    h_exprs = {}
    for p, h in interp.items():
        try:
            h_expr = sp.sympify(h, locals=syms)
        except (sp.SympifyError, SyntaxError, TypeError, ValueError) as e:
            raise CodegenError(
                "grand_potential interpolation {!r}: invalid expression {!r} ({})."
                .format(p, h, e)) from e
        unknown_h = h_expr.free_symbols - set(syms.values())
        if unknown_h:
            raise CodegenError(
                "grand_potential interpolation {!r} mentions {} which are not "
                "declared fields {}.".format(
                    p, ", ".join(sorted(str(s) for s in unknown_h)),
                    ", ".join(sorted(syms))))
        h_exprs[p] = h_expr
    h_sum = sp.simplify(sum(h_exprs.values()) - 1)
    if h_sum != 0:
        raise CodegenError(
            "grand_potential: the interpolation functions must sum to 1; their "
            "sum minus 1 simplifies to {}.".format(h_sum))

    interp_out = {}
    for pname, h_expr in h_exprs.items():
        deps = h_expr.free_symbols & set(syms.values())
        if len(deps) != 1:
            raise CodegenError(
                "grand_potential interpolation {!r} depends on {} order "
                "parameters; exactly one is required.".format(
                    pname, len(deps)))
        phi = next(iter(deps))
        interp_out[pname] = {"h": h_expr, "dh": sp.diff(h_expr, phi),
                             "order_parameter": phi}

    out = {"phases": derived, "interpolation": interp_out,
           "chi": ref_chi, "chi_matched": chi_matched,
           "composition_field": gp.get("composition_field", "mu")}
    if "reference_diffusivity" in gp:
        raw_dref = gp["reference_diffusivity"]
        if isinstance(raw_dref, bool):
            raise CodegenError(
                "grand_potential: reference_diffusivity {!r} must be numeric.".format(
                    raw_dref))
        try:
            dref = float(raw_dref)
        except (TypeError, ValueError) as e:
            raise CodegenError(
                "grand_potential: reference_diffusivity {!r} must be numeric ({}).".format(
                    raw_dref, e))
        if not math.isfinite(dref) or dref <= 0.0:
            raise CodegenError(
                "grand_potential: reference_diffusivity must be finite and "
                "positive, got {!r}.".format(raw_dref))
        out["reference_diffusivity"] = dref
    return out


def _validate_constant_mobility(value, source_label):
    r"""Validate that a constant mobility is numeric, finite and non-negative."""
    if isinstance(value, bool):
        raise CodegenError(
            "grand_potential: mobility {} {!r} must be numeric.".format(
                source_label, value))
    try:
        mval = float(value)
    except (TypeError, ValueError) as e:
        raise CodegenError(
            "grand_potential: mobility {} {!r} is not numeric ({}).".format(
                source_label, value, e))
    if not math.isfinite(mval) or mval < 0.0:
        raise CodegenError(
            "grand_potential: the mobility must be finite and non-negative; "
            "got {!r} (a mobility must not be negative or non-finite).".format(
                mval))
    return mval


def parse_grand_potential_mobility(decl, params, phi_sym):
    r"""Resolve the grand-potential mobility, constant or phi-dependent.

    Two paths, and the declaration chooses:

      * a number, or the NAME of a declared parameter, is the constant path --
        byte-for-byte the M3b emission, where `L_c = -D_ref k^2`,
        `n_c = M mu - D_ref c`, `P_c = -k^2` reproduces `div(M grad mu)`
        exactly for any constant M;
      * an expression that MENTIONS the order parameter selects the variable
        path, where `div(M(phi) grad mu) = M lap mu + grad M . grad mu` is no
        longer one Laplacian and the density must be pointwise (see
        `emit_grand_potential`).

    An expression that mentions neither the order parameter nor a declared
    parameter is REFUSED, for the same reason the `helmholtz` check refuses an
    undeclared field: sympify accepts an unknown name as a free symbol, and a
    typo would otherwise compile into a mobility that silently ignores it.

    The parameters are converted to exact rationals (from their decimal text)
    before differentiating, so `M'(phi)` carries no floating-point noise. Each
    value differs from the emitted float literal by at most half an ulp -- far
    below the discretisation error of anything that uses it.

    \param decl    The declared value: number, parameter name, or expression.
    \param params  Declared parameter table (name -> value).
    \param phi_sym The sympy symbol of the order parameter.
    \return `{"constant": float}` on the constant path, or
            `{"expr": M(phi), "prime": M'(phi), "max": float}` on the variable
            one, `max` being the sampled maximum over `phi` in `[0, 1]`.
    \raises CodegenError On an undeclared name, an unparsable expression, or a
            mobility that is negative somewhere on `[0, 1]`.
    """
    if not isinstance(decl, str):
        return {"constant": _validate_constant_mobility(decl, "declaration")}
    if decl in params:
        return {"constant": _validate_constant_mobility(
            params[decl], f"parameter {decl!r}")}
    try:
        expr = sp.sympify(decl, locals={str(phi_sym): phi_sym})
    except sp.SympifyError as e:
        raise CodegenError(
            "grand_potential: the mobility {!r} is neither a declared parameter "
            "nor a parsable expression ({}).".format(decl, e))
    unknown = expr.free_symbols - {phi_sym}
    bad = [u for u in unknown if str(u) not in params]
    if bad:
        raise CodegenError(
            "grand_potential: the mobility expression mentions {} which is "
            "neither the order parameter {!r} nor a declared parameter.".format(
                ", ".join(sorted(str(u) for u in bad)), str(phi_sym)))
    # Rationalise the literals BEFORE the arithmetic: a declared `0.5` is a
    # Float, and `M * (1 - 0.5 * h)` then carries rounding noise into both the
    # emitted expression and its derivative (0.07500000000000001 for 0.075).
    expr = expr.xreplace({f: sp.Rational(str(f)) for f in expr.atoms(sp.Float)})
    expr = sp.expand(expr.subs(
        {u: sp.Rational(str(float(params[str(u)]))) for u in unknown}))
    if phi_sym not in expr.free_symbols:
        return {"constant": _validate_constant_mobility(
            expr, f"expression {decl!r}")}
    # The mobility multiplies a gradient, so a negative value would silently
    # INVERT the transport. Refused rather than carried, like a non-positive
    # susceptibility. The scan is on the nominal range of the order parameter.
    samples = [float(expr.subs(phi_sym, sp.Rational(t, 1000)))
               for t in range(1001)]
    if any(not math.isfinite(s) for s in samples):
        raise CodegenError(
            "grand_potential: the mobility is non-finite somewhere on phi in [0, 1].")
    if min(samples) < 0.0:
        raise CodegenError(
            "grand_potential: the mobility is negative somewhere on phi in "
            "[0, 1] (min {:.6g}); a mobility must not be.".format(min(samples)))
    return {"expr": expr, "prime": sp.expand(sp.diff(expr, phi_sym)),
            "max": max(samples)}


def grand_potential_mu_partials(gp, phi_sym, c_sym):
    r"""The chain-rule partials of `mu(phi, c)`, for the variable-mobility path.

    The variable path's flux needs the FIRST derivatives of the recovered
    chemical potential:

    \verbatim
    grad mu = mu_c grad c + mu_phi grad phi
    \endverbatim

    (The second-order partials are still derived, so the chi-splitting refusal
    below keeps covering the full pointwise chain rule; the old expanded `lap
    mu` assembly they fed is history -- audit F02, the transport is a flux now
    -- and the emission reads only `mu_c` and `mu_phi`.)

    They are derived with `chi(phi)` and `c_eq(phi)` as FUNCTIONS and only then
    substituted, so each partial comes out factored over a power of `chi` rather
    than as one expanded rational function -- which is what keeps the emitted C++
    readable. The phase parameters are converted to exact rationals first, so the
    derivatives are exact and no floating-point noise survives into the generated
    code.

    \param gp      The derived grand-potential dict (`build_grand_potential`).
    \param phi_sym The sympy symbol of the order parameter.
    \param c_sym   The sympy symbol of the composition.
    \return Dict with `chi`, `c_eq`, and `partials`: a name -> (numerator,
            power of chi in the denominator) map.
    \raises CodegenError If a partial does not split over a power of chi, which
            would mean the schema admitted a `mu` the emitter cannot write
            pointwise.
    """
    names = list(gp["phases"])
    a_name, b_name = names[0], names[1]
    h_a = gp["interpolation"][a_name]["h"]
    h_b = sp.expand(1 - h_a)   # the interpolation is a partition of unity
    ca0 = sp.Rational(str(float(gp["phases"][a_name]["c_of_mu"].subs(MU, 0))))
    cb0 = sp.Rational(str(float(gp["phases"][b_name]["c_of_mu"].subs(MU, 0))))
    chi_a = sp.Rational(str(float(gp["phases"][a_name]["chi"])))
    chi_b = sp.Rational(str(float(gp["phases"][b_name]["chi"])))
    chi = sp.expand(h_a * chi_a + h_b * chi_b)
    c_eq = sp.expand(h_a * ca0 + h_b * cb0)

    chi_f = sp.Function("chi_p")(phi_sym)
    ceq_f = sp.Function("ceq_p")(phi_sym)
    mu_f = (c_sym - ceq_f) / chi_f
    # Derivatives FIRST, then the functions: substituting chi_p(phi) into
    # Derivative(chi_p(phi), phi) would leave an unevaluated derivative behind.
    dsubs = {sp.Derivative(chi_f, (phi_sym, 1)): sp.diff(chi, phi_sym),
             sp.Derivative(chi_f, (phi_sym, 2)): sp.diff(chi, phi_sym, 2),
             sp.Derivative(ceq_f, (phi_sym, 1)): sp.diff(c_eq, phi_sym),
             sp.Derivative(ceq_f, (phi_sym, 2)): sp.diff(c_eq, phi_sym, 2)}
    fsubs = {chi_f: chi, ceq_f: c_eq}

    partials = {}
    for pname, expr_f in [
            ("mu_c", sp.diff(mu_f, c_sym)),
            ("mu_phi", sp.diff(mu_f, phi_sym)),
            ("mu_cc", sp.diff(mu_f, c_sym, 2)),
            ("mu_cphi", sp.diff(mu_f, c_sym, phi_sym)),
            ("mu_phiphi", sp.diff(mu_f, phi_sym, 2))]:
        num, den = sp.fraction(sp.together(expr_f))
        power = 0
        while den.has(chi_f):
            den = den / chi_f
            power += 1
        if den != 1:
            raise CodegenError(
                "grand_potential: the partial {} does not split over a power of "
                "chi(phi); the variable-mobility emitter cannot write it "
                "pointwise.".format(pname))
        partials[pname] = (sp.factor(num.subs(dsubs).subs(fsubs)), power)
    return {"chi": chi, "c_eq": c_eq, "partials": partials}


def _parse_gp_barrier(barrier_str, phi_sym, params):
    r"""Parse and validate the phi-only grand-potential barrier expression.

    \param barrier_str Declared barrier expression string.
    \param phi_sym Order-parameter symbol.
    \param params Declared parameter table.
    \return Barrier expression with declared parameters substituted.
    \raises ValueError If the barrier references any unknown symbol.
    """
    g_expr = sp.sympify(barrier_str, locals={str(phi_sym): phi_sym})
    bad = sorted(
        str(u) for u in g_expr.free_symbols
        if u != phi_sym and str(u) not in params
    )
    if bad:
        raise ValueError(
            "grand_potential: 'helmholtz' barrier mentions {} which is neither "
            "the order parameter {!r} nor a declared parameter.".format(
                ", ".join(bad), str(phi_sym)))
    return g_expr.subs({u: float(params[str(u)]) for u in g_expr.free_symbols
                        if str(u) in params})


def _gp_rhs_cse_lines(gp, phi_field, g_expr, ca0_expr, cb0_expr, chi_a, chi_b,
                      a_name, b_name, indent, device=False):
    r"""Emit CSE-factored grand-potential RHS intermediates for Host or CUDA.

    \param gp Derived grand-potential dictionary.
    \param phi_field Order-parameter symbol or name.
    \param g_expr Parsed barrier expression.
    \param ca0_expr Zero-potential composition of phase a.
    \param cb0_expr Zero-potential composition of phase b.
    \param chi_a Susceptibility of phase a.
    \param chi_b Susceptibility of phase b.
    \param a_name Name of phase a.
    \param b_name Name of phase b.
    \param indent Leading whitespace for generated lines.
    \param device Emit Kokkos device math functions instead of `std::`.
    \return Pair `(lines, dg_c)` where `dg_c` evaluates `g'(phi)`.
    """
    phi_name = str(phi_field)
    phi_sym = sp.Symbol(phi_name, real=True)
    h_a_expr = gp["interpolation"][a_name]["h"]
    h_b_expr = gp["interpolation"][b_name]["h"]
    dh_a_expr = gp["interpolation"][a_name]["dh"]
    dg_expr = sp.diff(g_expr, phi_sym)
    w_a_expr = gp["phases"][a_name]["omega"]
    w_b_expr = gp["phases"][b_name]["omega"]

    phi_lines, phi_vals = cse_block(
        [h_a_expr, h_b_expr, dh_a_expr, dg_expr],
        {phi_name: "phi"}, indent, device=device, prefix="x",
    )
    ca0 = to_c(ca0_expr, {}, device=device)
    cb0 = to_c(cb0_expr, {}, device=device)
    w_lines, w_vals = cse_block(
        [w_a_expr, w_b_expr], {str(MU): "mu"}, indent, device=device, prefix="xm"
    )

    lines = []
    lines.extend(phi_lines)
    lines.append(f"{indent}const double h_a = {phi_vals[0]};")
    lines.append(f"{indent}const double h_b = {phi_vals[1]};")
    lines.append(f"{indent}const double c_eq = h_a * ({ca0}) + h_b * ({cb0});")
    lines.append(f"{indent}const double chi = h_a * ({chi_a!r}) + h_b * ({chi_b!r});")
    lines.append(f"{indent}const double mu = (c - c_eq) / chi;")
    lines.append(f"{indent}const double dh_a = {phi_vals[2]};")
    lines.append(f"{indent}const double dh_b = -dh_a;   // the interpolation is a partition of unity")
    lines.extend(w_lines)
    lines.append(f"{indent}const double w_a = {w_vals[0]};")
    lines.append(f"{indent}const double w_b = {w_vals[1]};")
    return lines, phi_vals[3]


def _gp_bulk_cse_lines(gp, phi_field, g_expr, ca0_expr, cb0_expr, chi_a, chi_b,
                       a_name, b_name, indent, device=False):
    r"""Emit CSE-factored grand-potential Helmholtz bulk density lines.

    \param gp Derived grand-potential dictionary.
    \param phi_field Order-parameter symbol or name.
    \param g_expr Parsed barrier expression.
    \param ca0_expr Zero-potential composition of phase a.
    \param cb0_expr Zero-potential composition of phase b.
    \param chi_a Susceptibility of phase a.
    \param chi_b Susceptibility of phase b.
    \param a_name Name of phase a.
    \param b_name Name of phase b.
    \param indent Leading whitespace for generated lines.
    \param device Emit Kokkos device math functions instead of `std::`.
    \return Pair `(lines, bulk_expr_cpp)` evaluating the Helmholtz bulk density.
    """
    phi_name = str(phi_field)
    h_a_expr = gp["interpolation"][a_name]["h"]
    h_b_expr = gp["interpolation"][b_name]["h"]
    c_a_expr = gp["phases"][a_name]["c_of_mu"]
    c_b_expr = gp["phases"][b_name]["c_of_mu"]
    f_a_expr = gp["phases"][a_name]["f"]
    f_b_expr = gp["phases"][b_name]["f"]

    phi_lines, phi_vals = cse_block(
        [h_a_expr, h_b_expr, g_expr],
        {phi_name: "phi"}, indent, device=device, prefix="x",
    )
    ca0 = to_c(ca0_expr, {}, device=device)
    cb0 = to_c(cb0_expr, {}, device=device)
    c_lines, c_vals = cse_block(
        [c_a_expr, c_b_expr], {str(MU): "mu"}, indent, device=device, prefix="xm"
    )
    fa_lines, fa_vals = cse_block(
        [f_a_expr], {"c": "c_a"}, indent, device=device, prefix="xfa"
    )
    fb_lines, fb_vals = cse_block(
        [f_b_expr], {"c": "c_b"}, indent, device=device, prefix="xfb"
    )

    lines = []
    lines.extend(phi_lines)
    lines.append(f"{indent}const double h_a = {phi_vals[0]};")
    lines.append(f"{indent}const double h_b = {phi_vals[1]};")
    lines.append(f"{indent}const double c_eq = h_a * ({ca0}) + h_b * ({cb0});")
    lines.append(f"{indent}const double chi = h_a * ({chi_a!r}) + h_b * ({chi_b!r});")
    lines.append(f"{indent}const double mu = (c - c_eq) / chi;")
    lines.extend(c_lines)
    lines.append(f"{indent}const double c_a = {c_vals[0]};")
    lines.append(f"{indent}const double c_b = {c_vals[1]};")
    lines.extend(fa_lines)
    lines.append(f"{indent}const double f_a = {fa_vals[0]};")
    lines.extend(fb_lines)
    lines.append(f"{indent}const double f_b = {fb_vals[0]};")
    return lines, f"({phi_vals[2]}) + (h_a * f_a + h_b * f_b)"


def _gp_mu_cse_lines(gp, phi_field, ca0_expr, cb0_expr, chi_a, chi_b,
                     a_name, b_name, indent, device=False):
    r"""Emit CSE-factored grand-potential chemical potential recovery lines.

    \param gp Derived grand-potential dictionary.
    \param phi_field Order-parameter symbol or name.
    \param ca0_expr Zero-potential composition of phase a.
    \param cb0_expr Zero-potential composition of phase b.
    \param chi_a Susceptibility of phase a.
    \param chi_b Susceptibility of phase b.
    \param a_name Name of phase a.
    \param b_name Name of phase b.
    \param indent Leading whitespace for generated lines.
    \param device Emit Kokkos device math functions instead of `std::`.
    \return Pair `(lines, mu_expr_cpp)` evaluating `mu(phi, c)`.
    """
    phi_name = str(phi_field)
    h_a_expr = gp["interpolation"][a_name]["h"]
    h_b_expr = gp["interpolation"][b_name]["h"]
    phi_lines, phi_vals = cse_block(
        [h_a_expr, h_b_expr],
        {phi_name: "phi"}, indent, device=device, prefix="x",
    )
    ca0 = to_c(ca0_expr, {}, device=device)
    cb0 = to_c(cb0_expr, {}, device=device)

    lines = []
    lines.extend(phi_lines)
    lines.append(f"{indent}const double h_a = {phi_vals[0]};")
    lines.append(f"{indent}const double h_b = {phi_vals[1]};")
    lines.append(f"{indent}const double c_eq = h_a * ({ca0}) + h_b * ({cb0});")
    lines.append(f"{indent}const double chi = h_a * ({chi_a!r}) + h_b * ({chi_b!r});")
    return lines, "(c - c_eq) / chi"


def _gp_flux_cse_lines(gp, phi_field, comp, mob, chi_a, chi_b,
                       a_name, b_name, indent, device=False):
    r"""Emit CSE-factored variable-mobility grand-potential flux lines.

    \param gp Derived grand-potential dictionary.
    \param phi_field Order-parameter symbol or name.
    \param comp Composition field name.
    \param mob Parsed variable-mobility dictionary.
    \param chi_a Susceptibility of phase a.
    \param chi_b Susceptibility of phase b.
    \param a_name Name of phase a.
    \param b_name Name of phase b.
    \param indent Leading whitespace for generated lines.
    \param device Emit Kokkos device math functions instead of `std::`.
    \return Declaration lines binding `chi`, `mu_c`, `mu_phi`, and `mob`.
    """
    phi_sym = sp.Symbol(str(phi_field), real=True)
    c_sym = sp.Symbol(str(comp), real=True)
    csym = {str(phi_field): "phi", str(comp): "c"}
    parts = grand_potential_mu_partials(gp, phi_sym, c_sym)
    num_c, pow_c = parts["partials"]["mu_c"]
    num_phi, pow_phi = parts["partials"]["mu_phi"]
    h_a_expr = gp["interpolation"][a_name]["h"]
    h_b_expr = gp["interpolation"][b_name]["h"]

    cse_lines, cse_vals = cse_block(
        [h_a_expr, h_b_expr, num_c, num_phi, mob["expr"]],
        csym, indent, device=device, prefix="x",
    )
    chi_max_power = max(pow_c, pow_phi)

    def ratio(val, power):
        if power == 0:
            return val
        den = "chi" if power == 1 else f"chi{power}"
        return f"({val}) / {den}"

    lines = []
    lines.extend(cse_lines)
    lines.append(f"{indent}const double h_a = {cse_vals[0]};")
    lines.append(f"{indent}const double h_b = {cse_vals[1]};")
    lines.append(f"{indent}const double chi = h_a * ({chi_a!r}) + h_b * ({chi_b!r});")
    if chi_max_power >= 2:
        lines.append(f"{indent}const double chi2 = chi * chi;")
    if chi_max_power >= 3:
        lines.append(f"{indent}const double chi3 = chi2 * chi;")
    lines.append(f"{indent}const double mu_c = {ratio(cse_vals[2], pow_c)};")
    lines.append(f"{indent}const double mu_phi = {ratio(cse_vals[3], pow_phi)};")
    lines.append(f"{indent}const double mob = {cse_vals[4]};")
    return lines


def render_grand_potential(name, cname, fields, nc, ncon, gp, params,
                           stab, barrier_str, kappa, L_mob, mob,
                           state="phi-c", source=None):
    r"""Render the `.h`/`.cxx` texts for a grand-potential `Model` subclass.

    STATE REPRESENTATION: phi and c (Option A of the integration spec). The
    conserved field is the COMPOSITION, and mu is recovered from it pointwise:

        c = c(phi, mu)  =>  mu = [c - c_eq(phi)] / chi ,
        c_eq(phi) = h(phi) ca + [1 - h(phi)] cb          (chi constant, matched)

    Why not evolve mu directly (Option B). The mu equation is

        chi dmu/dt = div( M grad mu ) - c_phi dphi/dt

    and that last term needs the FULL dphi/dt. The framework's split hands
    `explicit_rhs` only the LOCAL part -- the Laplacian is applied separately by
    the integrator through `linear_symbol` -- so a model cannot supply it. At
    equilibrium W g' - kappa lap phi = 0, so the true rate vanishes while the
    local part is -L W g' != 0, and the mu source drives mu away from
    equilibrium even AT equilibrium. Measured: an equilibrium interface
    collapsed from sigma = 0.3355 to the fully homogenised 0.9991
    (tests/test_m3_interface.cxx, and docs/M3_CONFORMANCE_AUDIT.md).

    Option A has no dphi/dt term at all. Substituting the recovery into
    dc/dt = div(M grad mu) gives, for constant M and chi,

        dc/dt = (M/chi) lap c - (M/chi) lap c_eq(phi)

    and BOTH terms are constant-coefficient Laplacians, so both are exactly
    diagonal in Fourier space and the k = 0 mode is untouched: composition is
    conserved by construction, independent of dealiasing. The second term is a
    spectral operator applied to a pointwise function of phi, which is exactly
    what `nonlinear_symbol` + `explicit_rhs` exist for.

    The phi equation is unchanged in form:

        dphi/dt = L kappa lap phi - L [ W g'(phi) + h'(phi)(omega_a - omega_b) ]

    with mu evaluated pointwise from (phi, c).

    \param name    Snake-case free-energy name.
    \param cname   Camel-case generated class name.
    \param fields  Field names in interface order.
    \param nc      Number of non-conserved fields (phi).
    \param ncon    Number of conserved fields (c).
    \param gp      The derived grand-potential dict from build_grand_potential.
    \param source  Optional manufactured (MMS) source map, field name to an
                   expression in x, y, z, t. The integrator adds a source RAW to
                   the spectral explicit term -- it is NOT passed through P_a --
                   so a composition source is representable exactly, including
                   its zero mode. That is what makes spec TI-02 possible, and
                   without it the grand-potential emitter silently ignored a
                   declared `source` block.
    \param params  Declared parameter table (for the barrier expression).
    \param stab    Per-field stabilization coefficients.
    \param barrier_str The declared phi-only part of `helmholtz`.
    \param kappa   Gradient coefficient of the order parameter.
    \param L_mob   Allen-Cahn mobility.
    \param mob     Atomic mobility in the transport equation: the parsed dict
                   from `parse_grand_potential_mobility`. `{"constant": M}` is
                   the M3b emission, unchanged; `{"expr": ..., "prime": ...}`
                   selects the POINTWISE variable-mobility path.
    \param state   Only "phi-c" is implemented; kept explicit so the choice is
                   visible at the call site.
    \return The `(header, source)` texts, in that order. Nothing is written:
             the caller writes them, and `--check` only skips that write
             (A07 of the 2026-11-09 audit).
    """
    if state != "phi-c":
        raise CodegenError(
            "grand_potential: state {!r} is not implemented; only 'phi-c' "
            "(evolve phi and c, recover mu) is.".format(state))

    comp = gp["composition_field"]
    if comp not in fields:
        raise CodegenError(
            "grand_potential: composition_field {!r} is not a declared field "
            "{}.".format(comp, fields))
    phi_field = gp["interpolation"][next(iter(gp["interpolation"]))]["order_parameter"]
    phi_idx = fields.index(str(phi_field))
    c_idx = fields.index(comp)
    if phi_idx == c_idx:
        raise CodegenError("grand_potential: phi and c must be different fields.")
    # Model.h fixes the layout: non-conserved fields first, then conserved. The
    # grand-potential model has one of each, so phi must precede c. Getting this
    # wrong is silent -- the counts come out right but every index is off.
    if phi_idx != 0 or c_idx != 1:
        raise CodegenError(
            "grand_potential: the field layout must be [phi, c] (non-conserved "
            "first, then conserved); got phi at {} and {} at {}.".format(
                phi_idx, comp, c_idx))
    chi = gp["chi"]
    phase_names = list(gp["phases"])
    a_name, b_name = phase_names[0], phase_names[1]

    smu = {str(MU): "mu"}

    def render(expr):
        return to_c(expr, smu)

    c_a = render(gp["phases"][a_name]["c_of_mu"])
    c_b = render(gp["phases"][b_name]["c_of_mu"])
    w_a = render(gp["phases"][a_name]["omega"])
    w_b = render(gp["phases"][b_name]["omega"])
    h_a = render(gp["interpolation"][a_name]["h"])
    h_b = render(gp["interpolation"][b_name]["h"])
    dh_a = render(gp["interpolation"][a_name]["dh"])
    ca0_expr = gp["phases"][a_name]["c_of_mu"].subs(MU, 0)
    cb0_expr = gp["phases"][b_name]["c_of_mu"].subs(MU, 0)
    chi_a = float(gp["phases"][a_name]["chi"])
    chi_b = float(gp["phases"][b_name]["chi"])
    # The reference diffusivity: M / min(chi), i.e. the LARGEST diffusivity the
    # model can present, so the implicit part damps at least as fast as the true
    # transport everywhere. The split is exact for ANY value; this choice is for
    # stability, and a test pins that the result does not depend on it.
    # An override exists ONLY so TI-03 can pin that the answer does not depend
    # on it: the split is exact for any value, and the choice is numerical.
    # On the variable path the mobility is a function of phi, so the reference is
    # max_phi M(phi) / min(chi) -- still the largest diffusivity presented.
    m_ref = float(mob["constant"]) if "constant" in mob else float(mob["max"])
    d_ref = float(gp.get("reference_diffusivity", m_ref / min(chi_a, chi_b)))

    phi_sym = sp.Symbol(str(phi_field), real=True)
    g_expr = _parse_gp_barrier(barrier_str, phi_sym, params)
    g_c = to_c(g_expr, {str(phi_field): "phi"})
    dg_c = to_c(sp.diff(g_expr, phi_sym), {str(phi_field): "phi"})

    variable_mob = "constant" not in mob

    nf = len(fields)
    # The transport coefficients, as C++ literals.
    l_phi = -float(L_mob) * float(kappa)

    # The optional manufactured source. `render_source_fn` is shared with the
    # plain (non-grand-potential) emitter, so there is ONE implementation of the
    # source kernel and one place for its conventions to live.
    src_fn = render_source_fn(cname, fields, source)
    src_decl = ""
    if src_fn:
        src_decl = (
            "  bool has_source() const override { return true; }\n"
            "  void source(int field, const SpectralGrid2D& grid, double t,\n"
            "              Field<double>& out) const override;\n"
        )

    # ---- the pieces that differ between the two mobility paths --------------
    #
    # Everything below is built so that the CONSTANT path reproduces the M3b
    # emission BYTE FOR BYTE (a diff of build/src/generated is the check), and
    # the variable path adds only what it needs.
    if variable_mob:
        needs_grad_decl = (
            "\n  bool needs_gradients() const override { return true; }\n")
        rhs3_decl = (
            "  void explicit_rhs(const ConstFields& u, const FieldDerivatives& d,\n"
            "                    const Fields& N) const override;\n")
        km_decl = ""
        # The composition opts into the flux-divergence hook (audit F02): the
        # transport `div(M(phi) grad mu)` is assembled by the integrator as
        # `sum_c i k_c FT(J_c)` from `flux_density`, AFTER the P_c multiply and
        # NOT subject to P_c (D3 of docs/DESIGN_THERMAL_FLUX_TRANSPORT.md). The
        # k = 0 symbol of that sum vanishes identically, so the total
        # composition cannot move on ANY grid, whatever the aliasing in the
        # flux samples -- the structural conservation the old expanded density
        # (M lap mu + grad M . grad mu) could not have.
        flux_decl = (
            "  bool has_flux(int field) const override;\n"
            "  void flux_density(const ConstFields& u, const FieldDerivatives& d,\n"
            "                    Fields& J) const override;\n")
        # No wavenumber is needed here (computing k2 anyway was an
        # unused-variable warning): the composition's density is the reference
        # split's subtraction half, which is multiplied by P_c = 1, and the
        # transport arrives as a flux divergence added by the integrator
        # WITHOUT P_c.
        nonlinear_def = (
            f"void {cname}::nonlinear_symbol(int field, const SpectralGrid2D& grid,\n"
            f"                               Field<std::complex<double>>& P) const {{\n"
            f"  // The variable-mobility operator is POINTWISE, so no symbol is applied\n"
            f"  // to it: P = 1 on BOTH fields, exactly as for a hand-written\n"
            f"  // variable-coefficient model. The composition's density is the\n"
            f"  // reference split's subtraction half (-Dref lap c); the transport\n"
            f"  // itself is a flux divergence, added by the integrator without P_c.\n"
            f"  (void)field;\n"
            f"  (void)grid;\n"
            f"  Runtime::for_each_3d(P.extent(0), P.extent(1), P.extent(2),\n"
            f"                       [&](Index3D ijk) {{\n"
            f"                         P.host(ijk.i, ijk.j, ijk.k) =\n"
            f"                             std::complex<double>(1.0, 0.0);\n"
            f"                       }});\n"
            f"}}\n")
        var_mob_hdr = (
            " *\n"
            " * The declared mobility depends on the order parameter, so the\n"
            " * transport is a FLUX DIVERGENCE: the model declares\n"
            " * `needs_gradients()`, opts the composition into the flux hook\n"
            " * (`has_flux`) and writes `J_c = M(phi) grad mu(phi, c)` in\n"
            " * `flux_density`. The density is the reference split's subtraction\n"
            " * half only, which is what makes the conservation structural\n"
            " * (audit F02). See the .cxx for the derivation and the history.\n")
    else:
        needs_grad_decl = ""
        rhs3_decl = ""
        flux_decl = ""
        km_decl = f"constexpr double kM = {float(mob['constant'])!r};\n"
        nonlinear_def = (
            f"void {cname}::nonlinear_symbol(int field, const SpectralGrid2D& grid,\n"
            f"                               Field<std::complex<double>>& P) const {{\n"
            f"  Runtime::for_each_3d(P.extent(0), P.extent(1), P.extent(2), [&](Index3D ijk) {{\n"
            f"    const double k2 = grid.ksq(ijk.i, ijk.j, ijk.k);\n"
            f"    double s = 0.0;\n"
            f"    switch (field) {{\n"
            f"      case {phi_idx}: s = 1.0; break;              // the local driving force\n"
            f"      case {c_idx}: s = -k2; break;                // lap( M mu - Dref c )\n"
            f"      default: s = 0.0; break;\n"
            f"    }}\n"
            f"    P.host(ijk.i, ijk.j, ijk.k) = std::complex<double>(s, 0.0);\n"
            f"  }});\n"
            f"}}\n")
        var_mob_hdr = ""

    ca0 = render(ca0_expr)
    cb0 = render(cb0_expr)
    rhs_cse_lines, rhs_dg_c = _gp_rhs_cse_lines(
        gp, phi_field, g_expr, ca0_expr, cb0_expr, chi_a, chi_b,
        a_name, b_name, "    ", device=False,
    )
    rhs_cse_block = "\n".join(rhs_cse_lines)
    bulk_cse_lines, bulk_expr_cpp = _gp_bulk_cse_lines(
        gp, phi_field, g_expr, ca0_expr, cb0_expr, chi_a, chi_b,
        a_name, b_name, "    ", device=False,
    )
    bulk_cse_block = "\n".join(bulk_cse_lines)
    mu_cse_lines, mu_expr_cpp = _gp_mu_cse_lines(
        gp, phi_field, ca0_expr, cb0_expr, chi_a, chi_b,
        a_name, b_name, "    ", device=False,
    )
    mu_cse_block = "\n".join(mu_cse_lines)

    # The two explicit_rhs definitions. The constant path's is the M3b text,
    # verbatim; the variable path's throws from the derivative-free overload (the
    # framework must not be able to call it -- the density NEEDS the gradients)
    # and writes the reference split's density half; its transport rides the
    # flux-divergence hook (audit F02).
    if variable_mob:
        flux_cse_lines = _gp_flux_cse_lines(
            gp, phi_field, comp, mob, chi_a, chi_b,
            a_name, b_name, "    ", device=False,
        )
        flux_cse_block = "\n".join(flux_cse_lines)

        flux_defs = f"""bool {cname}::has_flux(int field) const {{ return field == {c_idx}; }}

void {cname}::flux_density(const ConstFields& u, const FieldDerivatives& d,
                           Fields& J) const {{
  // The transport flux, per axis, from the chain-rule partials of the recovered
  // chemical potential:
  //
  //     J_c = M(phi) grad mu(phi, c) ,
  //     grad mu = mu_c grad c + mu_phi grad phi .
  //
  // The integrator assembles the spectral divergence sum_c i k_c FT(J_c) and
  // adds it to the transformed explicit term AFTER the P_c multiply, NOT subject
  // to P_c (D3). That sum's k = 0 coefficient is exactly zero, so the total
  // composition cannot move on ANY grid, whatever the aliasing in the flux
  // samples -- the structural conservation (audit F02,
  // docs/DESIGN_THERMAL_FLUX_TRANSPORT.md section 5) this path did not have
  // while it assembled the expanded form (see the file header's HISTORY).
  const int Nx = u[0].get().extent(0);
  const int Ny = u[0].get().extent(1);
  const int Nz = u[0].get().extent(2);
  Runtime::for_each_3d(Nx, Ny, Nz, [&](Index3D ijk) {{
    const int i = ijk.i;
    const int j = ijk.j;
    const int k = ijk.k;
    const double phi = u[{phi_idx}].get().host(i, j, k);
    [[maybe_unused]] const double c = u[{c_idx}].get().host(i, j, k);
{flux_cse_block}
    for (int cc = 0; cc < d.dim; ++cc) {{
      const double gc = d.d({c_idx}, cc).host(i, j, k);
      const double gphi = d.d({phi_idx}, cc).host(i, j, k);
      // The FULL n_fields * dim layout (Model::flux_density): the composition is
      // field {c_idx}, at index {c_idx} * dim + cc. The order parameter's slabs
      // are left untouched (zeroed at construction, never read).
      J[static_cast<std::size_t>({c_idx} * d.dim + cc)].get().host(i, j, k) =
          mob * (mu_c * gc + mu_phi * gphi);
    }}
  }});
}}

"""
        rhs_defs = f"""void {cname}::explicit_rhs(const ConstFields& u,
                                    const Fields& N) const {{
  (void)u;
  (void)N;
  throw std::logic_error(
      "{cname}: the framework called the derivative-free explicit_rhs, but "
      "needs_gradients() is true");
}}

void {cname}::explicit_rhs(const ConstFields& u, const FieldDerivatives& d,
                           const Fields& N) const {{
  const int Nx = u[0].get().extent(0);
  const int Ny = u[0].get().extent(1);
  const int Nz = u[0].get().extent(2);
  Runtime::for_each_3d(Nx, Ny, Nz, [&](Index3D ijk) {{
    const int i = ijk.i;
    const int j = ijk.j;
    const int k = ijk.k;
    const double phi = u[{phi_idx}].get().host(i, j, k);
    const double c = u[{c_idx}].get().host(i, j, k);

    // Local recovery of the chemical potential. Closed form, no iteration, and
    // no clipping: for a parabolic f every real c is admissible.
{rhs_cse_block}

    // Allen-Cahn rate, LOCAL part only: its gradient term is implicit and is
    // applied by the integrator through linear_symbol.
    N[{phi_idx}].get().host(i, j, k) =
        -kL * (({rhs_dg_c}) + (dh_a * w_a + dh_b * w_b));

    // The composition's transport is a FLUX DIVERGENCE (flux_density): the
    // density is the reference split's subtraction half only,
    //
    //     L_c = -Dref k^2 ,  P_c = 1 ,
    //     n_c = - Dref lap c
    //     =>  dc/dt = -Dref k^2 c_hat + FT(n_c) + div( J_c )
    //               = div( J_c )
    //
    // EXACTLY, for ANY Dref: FT(lap c) = -k^2 c_hat on the SAME state, so the
    // added and subtracted reference operators cancel term by term below the
    // cut. Dref is a numerical choice for stability.
    //
    // The assembled divergence has a k = 0 symbol of exactly zero, so this path
    // cannot move the total composition on any grid -- the structural
    // conservation the pre-2026-10-18 expanded density
    // `M lap mu + grad M . grad mu - Dref lap c` did NOT have (audit F02; the
    // old form is recorded as HISTORY in the file header).
    const double lap_c = d.laplacian({c_idx}).host(i, j, k);
    N[{c_idx}].get().host(i, j, k) = -kDref * lap_c;
  }});
}}

{flux_defs}"""
    else:
        rhs_defs = f"""void {cname}::explicit_rhs(const ConstFields& u, const Fields& N) const {{
  const int Nx = u[0].get().extent(0);
  const int Ny = u[0].get().extent(1);
  const int Nz = u[0].get().extent(2);
  Runtime::for_each_3d(Nx, Ny, Nz, [&](Index3D ijk) {{
    const int i = ijk.i;
    const int j = ijk.j;
    const int k = ijk.k;
    const double phi = u[{phi_idx}].get().host(i, j, k);
    const double c = u[{c_idx}].get().host(i, j, k);

    // Local recovery of the chemical potential. Closed form, no iteration, and
    // no clipping: for a parabolic f every real c is admissible.
{rhs_cse_block}

    // Allen-Cahn rate, LOCAL part only: its gradient term is implicit and is
    // applied by the integrator through linear_symbol.
    N[{phi_idx}].get().host(i, j, k) =
        -kL * (({rhs_dg_c}) + (dh_a * w_a + dh_b * w_b));

    // The composition's source, in the form that makes the transport EXACT for
    // any constant per-phase chi. The framework applies a DIAGONAL symbol to a
    // POINTWISE function, so:
    //
    //     L_c = -Dref k^2 ,  n_c = M mu - Dref c ,  P_c = -k^2
    //     =>  dc/dt = -Dref k^2 c_hat - k^2 FT(M mu - Dref c)
    //               = -k^2 FT(M mu)  =  div( M grad mu )
    //
    // EXACTLY, and INDEPENDENT OF Dref -- the added and subtracted reference
    // operators cancel discretely, which is what makes the split legitimate
    // rather than an approximation. Dref is a numerical choice for stability,
    // not a physical parameter, and it must not change the answer.
    //
    // The k = 0 mode is untouched by both terms, so composition is conserved BY
    // CONSTRUCTION, independent of dealiasing and of the initial condition.
    N[{c_idx}].get().host(i, j, k) = kM * mu - kDref * c;
  }});
}}
"""

    # The equations paragraph of the .cxx header comment. The constant path's is
    # the M3b text, verbatim.
    if variable_mob:
        equations_doc = (
            " * EQUATIONS. The order parameter is unchanged in form:\n"
            " *\n"
            " *     dphi/dt = L kappa lap phi\n"
            " *               - L [ W g'(phi) + h'(phi) (omega_a(mu) - omega_b(mu)) ]\n"
            " *\n"
            " * The composition's transport carries the DECLARED variable mobility\n"
            " * M(phi) as a FLUX DIVERGENCE (audit F02,\n"
            " * docs/DESIGN_THERMAL_FLUX_TRANSPORT.md section 5):\n"
            " *\n"
            " *     dc/dt = div( M(phi) grad mu )\n"
            " *\n"
            " *     density:  n_c = - Dref lap c\n"
            " *     flux:     J_c = M(phi) grad mu(phi, c)\n"
            " *\n"
            " * with grad mu = mu_c grad c + mu_phi grad phi, pointwise from the\n"
            " * framework's spectral first derivatives. The integrator assembles the\n"
            " * divergence as sum_c i k_c FT(J_c) and adds it AFTER the P_c multiply,\n"
            " * not subject to P_c (D3). The k = 0 symbol of that sum is exactly\n"
            " * zero, so this transport cannot change the total composition on ANY\n"
            " * grid, whatever the aliasing in the flux samples. The density is the\n"
            " * reference split's subtraction half: it cancels the implicit\n"
            " * `-Dref k^2` term below the cut, so Dref stays a numerical choice.\n"
            " *\n"
            " * HISTORY (the pre-2026-10-18 state, kept as the record). This path\n"
            " * used to assemble the EXPANDED pointwise form\n"
            " *\n"
            " *     n_c = M(phi) lap mu + grad M . grad mu - Dref lap c ,  P_c = 1 ,\n"
            " *\n"
            " * whose k = 0 mode moved by exactly the MEAN of the density -- zero only\n"
            " * up to the aliasing of the chain-rule assembly, NOT by construction\n"
            " * (the constant-mobility path has P_c(0) = 0 and could not move mass at\n"
            " * all). F02 documents the same defect on the thermal path; the\n"
            " * conversion above removes it here, and the gate measures the residual\n"
            " * as a structural zero.")
    else:
        equations_doc = (
            " * EQUATIONS, with chi matched across the phases (the M3 restriction, which is\n"
            " * what keeps every operator below constant-coefficient):\n"
            " *\n"
            " *     dphi/dt = L kappa lap phi\n"
            " *               - L [ W g'(phi) + h'(phi) (omega_a(mu) - omega_b(mu)) ]\n"
            " *\n"
            " *     dc/dt   = div( M grad mu )\n"
            " *             = (M/chi) lap c - (M/chi) lap c_eq(phi)\n"
            " *\n"
            " * Both terms of the c equation are constant-coefficient Laplacians, so both are\n"
            " * exactly diagonal in Fourier space and the k = 0 mode is untouched: composition\n"
            " * is conserved BY CONSTRUCTION, independent of dealiasing.")

    h = f"""/**
 * \\file free_energy_{name}.h
 * \\brief Generated grand-potential `Model` subclass for `{name}`.
 * \\author Tommaso Barani
 *
 * AUTO-GENERATED by tools/codegen_free_energy.py -- do not edit by hand; edit
 * free_energies/{name}.json (or the generator) and rebuild.
 *
 * Field layout: index {phi_idx} is the order parameter `{phi_field}`, index {c_idx} is the
 * CONSERVED composition `{comp}`. The chemical potential `mu` is NOT a field --
 * it is recovered pointwise from (phi, c) and is available through
 * `derived_field("mu")`. See the .cxx for the equations and why.
{var_mob_hdr} */
#pragma once

#include "alouette/models/Model.h"

#include <complex>
#include <string>

namespace alouette {{
namespace generated {{

class {cname} final : public Model {{
 public:
  {cname}() = default;

  int n_nonconserved() const override {{ return {nc}; }}
  int n_conserved() const override {{ return {ncon}; }}
{needs_grad_decl}
  void linear_symbol(int field, const SpectralGrid2D& grid,
                     Field<std::complex<double>>& L) const override;
  void explicit_rhs(const ConstFields& u, const Fields& N) const override;
{rhs3_decl}{flux_decl}  void nonlinear_symbol(int field, const SpectralGrid2D& grid,
                        Field<std::complex<double>>& P) const override;
  double stabilization(int field) const override;
  void bulk_density(const ConstFields& u, Field<double>& out) const override;
  double gradient_coeff(int field) const override;
  bool conserves_mass(int field) const override;
  bool derived_field(const std::string& name, const ConstFields& u,
                     Field<double>& out) const override;
{src_decl}

  // ---- thermodynamics, callable ------------------------------------------
  // The verification suite must evaluate these DIRECTLY and compare them against
  // analytic expressions; inlined into the kernels they are unreachable. They
  // are also what the diagnostic layer needs (susceptibility, phase
  // compositions, constitutive residual).
  //
  // Phase index 0 is `{a_name}`, 1 is `{b_name}`.

  /// Number of phases this declaration defines.
  static constexpr int n_phases() {{ return 2; }}
  /// Name of a phase, for messages.
  std::string phase_name(int phase) const;
  /// Interpolation h_alpha(phi). h_beta = 1 - h_alpha.
  double interpolation(double phi) const;
  /// Barrier g(phi), the phi-only part of `helmholtz`.
  double barrier(double phi) const;
  /// g'(phi).
  double barrier_prime(double phi) const;
  /// Phase composition c_p(mu).
  double phase_composition(int phase, double mu) const;
  /// Phase grand-potential density omega_p(mu) = f_p(c_p) - mu c_p.
  double phase_grand_potential(int phase, double mu) const;
  /// Phase susceptibility chi_p = 1/f_p''(c_p). Constant by construction.
  double phase_susceptibility(int phase) const;
  /// Mixture composition c(phi, mu) = sum_p h_p(phi) c_p(mu).
  double composition(double phi, double mu) const;
  /// Mixture susceptibility chi(phi) = sum_p h_p(phi) chi_p.
  double susceptibility(double phi) const;
  /// dc/dphi at fixed mu = h'(phi) (c_alpha - c_beta).
  double composition_phi(double phi, double mu) const;
  /// Inversion: the mu that makes c(phi, mu) = c. Closed form, no iteration.
  double chemical_potential(double phi, double c) const;

  std::string name() const override {{ return "{name}"; }}
}};

}}  // namespace generated
}}  // namespace alouette
"""

    cpp = f"""/**
 * \\file free_energy_{name}.cxx
 * \\brief Implementation of the generated grand-potential `{name}` subclass.
 * \\author Tommaso Barani
 *
 * AUTO-GENERATED by tools/codegen_free_energy.py -- do not edit by hand.
 *
 * STATE: phi (index {phi_idx}) and c (index {c_idx}). `mu` is recovered, not evolved:
 *
 *     mu(phi, c) = [c - c_eq(phi)] / chi ,   c_eq(phi) = h_a ca + h_b cb
 *
{equations_doc}
 *
 * Evolving mu directly instead would need the FULL dphi/dt in the mu equation,
 * and the framework's split only exposes the local part to a model -- the
 * Laplacian is applied separately. At equilibrium that mismatch is maximal, and
 * it is not small: it collapsed an equilibrium interface from sigma = 0.3355 to
 * 0.9991 (tests/test_m3_interface.cxx).
 */
#include "free_energy_{name}.h"

#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"

#include <cmath>
#include <complex>
#include <stdexcept>

namespace alouette {{
namespace generated {{

namespace {{
{km_decl}constexpr double kL = {float(L_mob)!r};
constexpr double kKappa = {float(kappa)!r};
constexpr double kDref = {d_ref!r};   // M / min(chi), a reference diffusivity
}}  // namespace

void {cname}::linear_symbol(int field, const SpectralGrid2D& grid,
                            Field<std::complex<double>>& L) const {{
  Runtime::for_each_3d(L.extent(0), L.extent(1), L.extent(2), [&](Index3D ijk) {{
    const double k2 = grid.ksq(ijk.i, ijk.j, ijk.k);
    double s = 0.0;
    switch (field) {{
      case {phi_idx}: s = {l_phi!r} * k2; break;   // L kappa lap phi
      case {c_idx}: s = -kDref * k2; break;        // reference diffusion, implicit
      default: s = 0.0; break;
    }}
    L.host(ijk.i, ijk.j, ijk.k) = std::complex<double>(s, 0.0);
  }});
}}

{nonlinear_def}
{rhs_defs}
double {cname}::stabilization(int field) const {{
  const double S[{nf}] = {{{", ".join(str(float(s)) for s in stab)}}};
  if (field < 0 || field >= {nf}) {{
    throw std::out_of_range("{cname}::stabilization: field out of range");
  }}
  return S[field];
}}

bool {cname}::conserves_mass(int field) const {{
  if (field < 0 || field >= {nf}) {{
    throw std::out_of_range("{cname}::conserves_mass: field out of range");
  }}
  return field == {c_idx};
}}

void {cname}::bulk_density(const ConstFields& u, Field<double>& out) const {{
  const int Nx = out.extent(0);
  const int Ny = out.extent(1);
  const int Nz = out.extent(2);
  Runtime::for_each_3d(Nx, Ny, Nz, [&](Index3D ijk) {{
    const int i = ijk.i;
    const int j = ijk.j;
    const int k = ijk.k;
    const double phi = u[{phi_idx}].get().host(i, j, k);
    const double c = u[{c_idx}].get().host(i, j, k);
    // The declared Lyapunov functional is the HELMHOLTZ free energy, assembled
    // from the PHASE free energies at their own compositions -- not the grand
    // potential, which is the wrong functional for a closed system (Zhang,
    // Warren & Voorhees, PRE 111, L022104 (2025)).
{bulk_cse_block}
    out.host(i, j, k) = {bulk_expr_cpp};
    (void)mu;
  }});
}}

double {cname}::gradient_coeff(int field) const {{
  (void)field;
  return field == {phi_idx} ? kKappa : 0.0;
}}

bool {cname}::derived_field(const std::string& name, const ConstFields& u,
                            Field<double>& out) const {{
  if (name != "mu") {{
    return false;
  }}
  // The kernel below indexes u[{phi_idx}] and u[{c_idx}]; a shorter vector is
  // out of bounds (the 2026-11-09 audit, A04). The caller validates the count
  // too (Model.derived_field / OutputSeries::add_derived); the generated
  // model refuses it at entry as defence in depth.
  if (u.size() != static_cast<std::size_t>(n_fields())) {{
    throw std::invalid_argument(
        "{cname}::derived_field: expected " +
        std::to_string(n_fields()) + " field(s), got " +
        std::to_string(u.size()));
  }}
  const int Nx = out.extent(0);
  const int Ny = out.extent(1);
  const int Nz = out.extent(2);
  Runtime::for_each_3d(Nx, Ny, Nz, [&](Index3D ijk) {{
    const int i = ijk.i;
    const int j = ijk.j;
    const int k = ijk.k;
    const double phi = u[{phi_idx}].get().host(i, j, k);
    const double c = u[{c_idx}].get().host(i, j, k);
{mu_cse_block}
    out.host(i, j, k) = {mu_expr_cpp};
  }});
  return true;
}}


// ---- thermodynamics, callable ----------------------------------------------
//
// These are the SAME expressions the kernels above use, factored out so the
// verification suite can evaluate them directly. Two of them are worth stating
// because they are what makes the formulation work:
//
//   c(phi, mu) = c_eq(phi) + chi(phi) mu          (LINEAR in mu, for parabolic f)
//   mu(phi, c) = (c - c_eq(phi)) / chi(phi)       (so the inversion is a division)
//
// and the inversion holds for UNEQUAL susceptibilities too: the recovery is
// pointwise exact either way. It is only the OPERATOR that needs matching chi.

std::string {cname}::phase_name(int phase) const {{
  if (phase == 0) return "{a_name}";
  if (phase == 1) return "{b_name}";
  throw std::out_of_range("{cname}::phase_name: phase out of range");
}}

double {cname}::interpolation(double phi) const {{
  return {h_a};
}}

double {cname}::barrier(double phi) const {{
  return {g_c};
}}

double {cname}::barrier_prime(double phi) const {{
  return {dg_c};
}}

double {cname}::phase_composition(int phase, double mu) const {{
  switch (phase) {{
    case 0: return {c_a};
    case 1: return {c_b};
    default: throw std::out_of_range(
                 "{cname}::phase_composition: phase out of range");
  }}
}}

double {cname}::phase_grand_potential(int phase, double mu) const {{
  switch (phase) {{
    case 0: return {w_a};
    case 1: return {w_b};
    default: throw std::out_of_range(
                 "{cname}::phase_grand_potential: phase out of range");
  }}
}}

double {cname}::phase_susceptibility(int phase) const {{
  switch (phase) {{
    case 0: return {chi_a!r};
    case 1: return {chi_b!r};
    default: throw std::out_of_range(
                 "{cname}::phase_susceptibility: phase out of range");
  }}
}}

double {cname}::composition(double phi, double mu) const {{
  const double ha = {h_a};
  const double hb = {h_b};
  return ha * ({c_a}) + hb * ({c_b});
}}

double {cname}::susceptibility(double phi) const {{
  const double ha = {h_a};
  const double hb = {h_b};
  return ha * {chi_a!r} + hb * {chi_b!r};
}}

double {cname}::composition_phi(double phi, double mu) const {{
  const double dha = {dh_a};
  const double dhb = -dha;   // the interpolation is a partition of unity
  return dha * ({c_a}) + dhb * ({c_b});
}}

double {cname}::chemical_potential(double phi, double c) const {{
  const double ha = {h_a};
  const double hb = {h_b};
  const double c_eq = ha * ({ca0}) + hb * ({cb0});
  const double chi = ha * {chi_a!r} + hb * {chi_b!r};
  return (c - c_eq) / chi;
}}
{src_fn}
}}  // namespace generated
}}  // namespace alouette
"""
    return h, cpp


def source_expressions(fields, source):
    """Parse the per-field manufactured expressions for both emitters."""
    x, y, z, t = sp.symbols("x y z t", real=True)
    allowed = {x, y, z, t}
    exprs = {}
    for a, fld in enumerate(fields):
        if fld not in source:
            continue
        try:
            expr = sp.sympify(source[fld],
                              locals={"x": x, "y": y, "z": z, "t": t})
        except (sp.SympifyError, SyntaxError, TypeError, ValueError) as e:
            raise CodegenError(
                "source {!r}: invalid expression {!r} ({}).".format(
                    fld, source[fld], e)) from e
        unknown = expr.free_symbols - allowed
        if unknown:
            raise CodegenError(
                "source {!r}: expression mentions {} which are not coordinate "
                "symbols (x, y, z, t).".format(
                    fld, ", ".join(sorted(str(s) for s in unknown))))
        exprs[a] = expr
    return exprs


def render_source_fn(cname, fields, source):
    r"""Emit the optional manufactured-source member (or nothing).

    Only the coordinates the manufactured expressions actually reference are
    declared, so a time-only source does not leave unused locals behind.

    \param cname Generated C++ class name.
    \param fields Field names in interface order.
    \param source Map of field name to an expression in x, y, z, t, or None.
    \return The C++ definition text, or "" when there is no source.
    """
    if not source:
        return ""
    sym_map = {"x": "x", "y": "y", "z": "z", "t": "t"}

    exprs = source_expressions(fields, source)
    used = {str(s) for expr in exprs.values() for s in expr.free_symbols}

    lines = [
        f"void {cname}::source(int field, const SpectralGrid2D& grid,",
        "                     double t, Field<double>& out) const {",
        "  const int Nx = out.extent(0);",
        "  const int Ny = out.extent(1);",
        "  const int Nz = out.extent(2);",
        "  Runtime::for_each_3d(Nx, Ny, Nz, [&](Index3D ijk) {",
    ]
    # Emit only the coordinates the expressions actually reference: an unused
    # local is a warning, and warnings must stay clean so real ones stand out.
    if "x" in used:
        lines.append(
            "    const double x = static_cast<double>(grid.ox0 + ijk.i) * grid.dx;")
    if "y" in used:
        lines.append(
            "    const double y = static_cast<double>(grid.oy0 + ijk.j) * grid.dy;")
    if "z" in used:
        lines.append(
            "    const double z = static_cast<double>(grid.oz0 + ijk.k) * grid.dz;")
    if not (used & {"x", "y", "z"}):
        lines.append("    (void)grid;  // the source depends on time only")
    lines.append("    double v = 0.0;")
    for a, expr in exprs.items():
        src_lines, src_vals = cse_block([expr], sym_map, "      ")
        lines.append(f"    if (field == {a}) {{")
        lines.extend(src_lines)
        lines.append(f"      v = {src_vals[0]};")
        lines.append("    }")
    lines += [
        "    out.host(ijk.i, ijk.j, ijk.k) = v;",
        "  });",
        "}",
    ]
    return "\n".join(lines) + "\n"


def with_physics_definition(header, spec):
    r"""Attach the declaration to the class emitted by either codegen path.

    \param header Generated class header text.
    \param spec Original JSON declaration (never re-read from disk at runtime).
    \return Header carrying a compiled definition; numerical kernels are unchanged.
    """
    # Ordinary escaped literals avoid raw-string delimiter injection. Keep all
    # keys here; one C++ canonicalizer handles build and runtime definitions.
    literal = json.dumps(json.dumps(spec, ensure_ascii=True, allow_nan=False),
                         ensure_ascii=True)
    marker = f'  std::string name() const override {{ return "{spec["name"]}"; }}'
    if marker not in header:
        raise CodegenError("missing model-name marker for physics identity")
    return header.replace(marker, marker +
                          '\n  std::string physics_definition() const override {\n'
                          f'    return {literal};\n  }}')


def render_header(name, cname, nc, ncon, has_source, spec):
    r"""Render the C++ header text (with physics definition) for one free energy.

    \param name Snake-case free-energy name (from the JSON).
    \param cname Camel-case generated class name.
    \param nc Number of non-conserved fields.
    \param ncon Number of conserved fields.
    \param has_source "true" when the declaration carries a source term.
    \param spec Original JSON declaration to embed in the compiled class.
    \return Rendered header text with embedded physics definition.
    """
    source_decl = ""
    if has_source == "true":
        source_decl = (
            "  void source(int field, const SpectralGrid2D& grid, double t,\n"
            "              Field<double>& out) const override;\n"
        )
    h = f"""/**
 * \\file free_energy_{name}.h
 * \\brief Generated `Model` subclass for the `{name}` free-energy declaration.
 * \\author Tommaso Barani
 *
 * AUTO-GENERATED by tools/codegen_free_energy.py -- do not edit by hand; edit
 * free_energies/{name}.json (or the generator) and rebuild, or the change is
 * silently overwritten on the next configure.
 */
#pragma once

#include "alouette/models/Model.h"

#include <complex>
#include <string>

namespace alouette {{
namespace generated {{

class {cname} final : public Model {{
 public:
  {cname}() = default;

  int n_nonconserved() const override {{ return {nc}; }}
  int n_conserved() const override {{ return {ncon}; }}

  void linear_symbol(int field, const SpectralGrid2D& grid,
                     Field<std::complex<double>>& L) const override;

  void explicit_rhs(const ConstFields& u, const Fields& N) const override;

  void nonlinear_symbol(int field, const SpectralGrid2D& grid,
                        Field<std::complex<double>>& P) const override;

  double stabilization(int field) const override;

  void bulk_density(const ConstFields& u, Field<double>& out) const override;

  double gradient_coeff(int field) const override;

  bool conserves_mass(int field) const override;

  bool has_source() const override {{ return {has_source}; }}

{source_decl}
  std::string name() const override {{ return "{name}"; }}
}};

}}  // namespace generated
}}  // namespace alouette
"""
    return with_physics_definition(h, spec)


def emit_header(out_dir, name, cname, nc, ncon, has_source, spec):
    r"""Generate the C++ header for one free energy.

    \param out_dir Directory the generated sources land in.
    \param name Snake-case free-energy name (from the JSON).
    \param cname Camel-case generated class name.
    \param nc Number of non-conserved fields.
    \param ncon Number of conserved fields.
    \param has_source "true" when the declaration carries a source term.
    \param spec Original JSON declaration to embed in the compiled class.
    \return None (the file is written as a side effect).
    """
    text = render_header(name, cname, nc, ncon, has_source, spec)
    with open(os.path.join(out_dir, f"free_energy_{name}.h"), "w") as f:
        f.write(text)


def explicit_densities(derivs, mobilities, nc):
    """Apply mobility here for AC; for CH it belongs in the nonlinear symbol."""
    return [-sp.Float(mobilities[a]) * d if a < nc else d
            for a, d in enumerate(derivs)]


def render_cuda_source_lines(fields, source, indent="    "):
    r"""Emit CSE-factored device `source` branches for CUDA companions.

    \param fields Field names in interface order.
    \param source Map of field name to manufactured expression, or None.
    \param indent Leading whitespace for each generated `if` branch.
    \return List of C++ lines inside `Pointwise::source`.
    """
    sources = source_expressions(fields, source or {})
    lines = []
    for a, expr in sources.items():
        cse_lines, reduced = cse_block([expr], {}, indent + "  ", device=True)
        if cse_lines:
            lines.append(f"{indent}if (a == {a}) {{")
            lines.extend(cse_lines)
            lines.append(f"{indent}  return {reduced[0]};")
            lines.append(f"{indent}}}")
        else:
            lines.append(f"{indent}if (a == {a}) return {reduced[0]};")
    return lines


def render_cuda(name, fields=None, nc=0, bulk=None, derivs=None,
                kappas=None, mobilities=None, stabilization=None, source=None):
    """Emit an internal CUDA companion, or an unsupported-family entry."""
    body = ""
    result = "nullptr"
    if fields is not None:
        symbols = {field: f"u[{a}]" for a, field in enumerate(fields)}
        rhs_lines, rhs_values = cse_block(
            explicit_densities(derivs, mobilities, nc),
            symbols, "    ", device=True,
        )
        bulk_lines, bulk_values = cse_block(
            [bulk], symbols, "    ", device=True
        )
        source_lines = render_cuda_source_lines(fields, source)
        rhs_lines += [f"    out[{a}] = {v};" for a, v in enumerate(rhs_values)]
        bulk_lines.append(f"    return {bulk_values[0]};")
        lines = [
            "namespace {",
            "struct Pointwise {",
            f"  static constexpr int count = {len(fields)};",
            f"  static constexpr int nc = {nc};",
        ]
        for key, values in (("mobility", mobilities), ("kappa", kappas),
                            ("stabilization", stabilization)):
            lines.append(f"  static constexpr double {key}[count] = "
                         f"{{{', '.join(map(repr, values))}}};")
        lines += [
            "  KOKKOS_INLINE_FUNCTION static void rhs([[maybe_unused]] const double* u, double* out) {",
            *rhs_lines, "  }",
            "  KOKKOS_INLINE_FUNCTION static double bulk([[maybe_unused]] const double* u) {",
            *bulk_lines, "  }",
        ]
        if source:
            lines += [
                "  KOKKOS_INLINE_FUNCTION static double source([[maybe_unused]] int a,",
                "      [[maybe_unused]] double x, [[maybe_unused]] double y,",
                "      [[maybe_unused]] double z, [[maybe_unused]] double t) {",
                *source_lines, "    return 0.0;", "  }",
            ]
        lines += ["};", "}  // namespace", ""]
        body = "\n".join(lines)
        result = "&DeviceThermodynamics::bind<Pointwise>()"
    return f"""
#ifdef ALOUETTE_HAVE_GPU
#include "DeviceThermodynamics.tpp"

#include <Kokkos_MathematicalFunctions.hpp>

namespace alouette::detail {{
{body}
const DeviceThermodynamics* device_{name}() {{
  return {result};
}}
const DeviceThermodynamics* cuda_{name}() {{
  return device_{name}();
}}
}}  // namespace alouette::detail
#endif
"""


def render_cuda_gp(name, gp, params, fields, phi_idx, c_idx, stab, barrier,
                   kappa, L_mob, mob, source=None):
    r"""Emit a CUDA companion for a grand-potential model.

    Constant mobility uses the diagonal reference split. Variable mobility uses
    the device derivative/flux path: density `n_c = -Dref lap c` and flux
    `J_c = M(phi) grad mu(phi,c)`, never the expanded pointwise form.

    \param name Snake-case declaration name.
    \param gp Derived grand-potential dict from `build_grand_potential`.
    \param params Declared parameter table.
    \param fields Field names in interface order (`[phi, c]`).
    \param phi_idx Order-parameter index (0 by the GP layout contract).
    \param c_idx Composition index (1).
    \param stab Per-field stabilization coefficients.
    \param barrier Declared phi-only barrier expression.
    \param kappa Order-parameter gradient coefficient.
    \param L_mob Allen-Cahn mobility.
    \param mob Parsed mobility dict (`{"constant": M}` or `{"expr","max","prime"}`).
    \param source Optional manufactured source map.
    \return Generated `cuda_free_energy_<name>.cxx` text.
    """
    variable = "constant" not in mob
    phase_names = list(gp["phases"])
    a_name, b_name = phase_names[0], phase_names[1]
    phi_field = fields[phi_idx]
    comp = fields[c_idx]
    ca0_expr = gp["phases"][a_name]["c_of_mu"].subs(MU, 0)
    cb0_expr = gp["phases"][b_name]["c_of_mu"].subs(MU, 0)
    chi_a = float(gp["phases"][a_name]["chi"])
    chi_b = float(gp["phases"][b_name]["chi"])
    phi_sym = sp.Symbol(str(phi_field), real=True)
    g_expr = _parse_gp_barrier(barrier, phi_sym, params)

    rhs_cse_lines, rhs_dg_c = _gp_rhs_cse_lines(
        gp, phi_field, g_expr, ca0_expr, cb0_expr, chi_a, chi_b,
        a_name, b_name, "    ", device=True,
    )
    rhs_cse_block = "\n".join(rhs_cse_lines)
    bulk_cse_lines, bulk_expr_cpp = _gp_bulk_cse_lines(
        gp, phi_field, g_expr, ca0_expr, cb0_expr, chi_a, chi_b,
        a_name, b_name, "    ", device=True,
    )
    bulk_cse_block = "\n".join(bulk_cse_lines)
    mu_cse_lines, mu_expr_cpp = _gp_mu_cse_lines(
        gp, phi_field, ca0_expr, cb0_expr, chi_a, chi_b,
        a_name, b_name, "    ", device=True,
    )
    mu_cse_block = "\n".join(mu_cse_lines)

    if variable:
        flux_cse_lines = _gp_flux_cse_lines(
            gp, phi_field, comp, mob, chi_a, chi_b,
            a_name, b_name, "    ", device=True,
        )
        flux_cse_block = "\n".join(flux_cse_lines)
        kM = float(mob["max"])
    else:
        flux_cse_block = ""
        kM = float(mob["constant"])
    d_ref = float(gp.get("reference_diffusivity", kM / min(chi_a, chi_b)))
    kL_rhs = float(L_mob)
    kL_symbol = float(L_mob) * float(kappa)
    source_lines = render_cuda_source_lines(fields, source)
    symbol_c = "1.0" if variable else "-k2"
    body = f"""namespace {{
struct Pointwise {{
  static constexpr int count = {len(fields)};
  static constexpr int nc = 1;
  static constexpr double mobility[count] = {{{float(L_mob)!r}, {kM!r}}};
  static constexpr double kappa[count] = {{{float(kappa)!r}, 0.0}};
  static constexpr double stabilization[count] = {{{', '.join(map(repr, stab))}}};
  KOKKOS_INLINE_FUNCTION static void symbols(int a, double k2, double& L, double& P) {{
    if (a == {phi_idx}) {{ L = -({kL_symbol!r}) * k2; P = 1.0; }}
    else {{ L = -({d_ref!r}) * k2; P = {symbol_c}; }}
  }}
  KOKKOS_INLINE_FUNCTION static void rhs(const double* u, double* out) {{
    const double phi = u[{phi_idx}];
    const double c = u[{c_idx}];
{rhs_cse_block}
    out[{phi_idx}] = -({kL_rhs!r}) * (({rhs_dg_c}) + (dh_a * w_a + dh_b * w_b));
    out[{c_idx}] = {'0.0' if variable else f'({kM!r}) * mu - ({d_ref!r}) * c'};
  }}
"""
    if variable:
        body += f"""  KOKKOS_INLINE_FUNCTION static void rhs3(const double* u, const double* grad,
      const double* lap, double* out, int dim) {{
    (void)grad;
    (void)dim;
    const double phi = u[{phi_idx}];
    const double c = u[{c_idx}];
{rhs_cse_block}
    out[{phi_idx}] = -({kL_rhs!r}) * (({rhs_dg_c}) + (dh_a * w_a + dh_b * w_b));
    out[{c_idx}] = -({d_ref!r}) * lap[{c_idx}];
  }}
  KOKKOS_INLINE_FUNCTION static void flux(const double* u, const double* grad,
      double* J, int dim) {{
    const double phi = u[{phi_idx}];
    [[maybe_unused]] const double c = u[{c_idx}];
{flux_cse_block}
    for (int b = 0; b < count * dim; ++b) J[b] = 0.0;
    for (int cc = 0; cc < dim; ++cc) {{
      J[{c_idx} * dim + cc] = mob * (mu_c * grad[{c_idx} * dim + cc] +
                                      mu_phi * grad[{phi_idx} * dim + cc]);
    }}
  }}
"""
    body += f"""  KOKKOS_INLINE_FUNCTION static double bulk(const double* u) {{
    const double phi = u[{phi_idx}];
    const double c = u[{c_idx}];
{bulk_cse_block}
    (void)mu;
    return {bulk_expr_cpp};
  }}
  KOKKOS_INLINE_FUNCTION static double mu(const double* u) {{
    const double phi = u[{phi_idx}];
    const double c = u[{c_idx}];
{mu_cse_block}
    return {mu_expr_cpp};
  }}
"""
    if source:
        body += f"""  KOKKOS_INLINE_FUNCTION static double source([[maybe_unused]] int a,
      [[maybe_unused]] double x, [[maybe_unused]] double y,
      [[maybe_unused]] double z, [[maybe_unused]] double t) {{
{chr(10).join(source_lines)}
    return 0.0;
  }}
"""
    body += "};\n}  // namespace\n\n"
    result = "&DeviceThermodynamics::bind<Pointwise>()"
    return f"""
#ifdef ALOUETTE_HAVE_GPU
#include "DeviceThermodynamics.tpp"

#include <Kokkos_MathematicalFunctions.hpp>

namespace alouette::detail {{
{body}
const DeviceThermodynamics* device_{name}() {{
  return {result};
}}
const DeviceThermodynamics* cuda_{name}() {{
  return device_{name}();
}}
}}  // namespace alouette::detail
#endif
"""


def render_source(name, cname, fields, nc, ncon, bulk_expr,
                  derivs, kappas, mobilities, Ss, source):
    r"""Render the C++ implementation text for one free energy.

    The derivatives are not hand-written: they come from derivs, which is
    sympy's exact differentiation of the declared free energy. The linear
    symbols are `-M_a kappa_a k^2` (non-conserved) and
    `-M_a kappa_a k^4` (conserved), matching the interface convention.

    \param name Snake-case free-energy name (from the JSON).
    \param cname Camel-case generated class name.
    \param fields Field names in interface order.
    \param nc Number of non-conserved fields.
    \param ncon Number of conserved fields.
    \param bulk_expr Sympy expression for the bulk free-energy density.
    \param derivs Per-field exact derivatives of bulk_expr.
    \param kappas Per-field gradient coefficients kappa_a.
    \param mobilities Per-field mobilities M_a.
    \param Ss Per-field stabilization coefficients S_a.
    \param source Map of field name to a manufactured expression, or None.
    \return The generated `.cxx` text. Nothing is written: the caller writes
            it, and `--check` only skips that write (A07 of the 2026-11-09
            audit).
    """
    nf = len(fields)

    # ---- linear_symbol -----------------------------------------------------
    # Dimension-agnostic: the loop runs over the LOCAL extents (a 2D field has
    # extent(2) == 1) and reads wavenumbers at the GLOBAL index.
    lin = [
        f"void {cname}::linear_symbol(int field, const SpectralGrid2D& grid,",
        "                              Field<std::complex<double>>& L) const {",
        "  Runtime::for_each_3d(L.extent(0), L.extent(1), L.extent(2),",
        "                       [&](Index3D ijk) {",
        "    const double k2 = grid.ksq(ijk.i, ijk.j, ijk.k);",
        "    double s = 0.0;",
        "    switch (field) {",
    ]
    for a, fld in enumerate(fields):
        M, kap = mobilities[a], kappas[a]
        if a < nc:  # non-conserved: -M kappa k^2
            lin.append(f"      case {a}: s = -{M!r} * {kap!r} * k2; break;")
        else:       # conserved: -M kappa k^4
            lin.append(
                f"      case {a}: s = -{M!r} * {kap!r} * k2 * k2; break;")
    lin += [
        "      default: s = 0.0; break;",
        "    }",
        "    L.host(ijk.i, ijk.j, ijk.k) = std::complex<double>(s, 0.0);",
        "  });",
        "}",
    ]

    # ---- nonlinear_symbol --------------------------------------------------
    nls = [
        f"void {cname}::nonlinear_symbol(int field, const SpectralGrid2D& grid,",
        "                              Field<std::complex<double>>& P) const {",
        "  Runtime::for_each_3d(P.extent(0), P.extent(1), P.extent(2),",
        "                       [&](Index3D ijk) {",
    ]
    # k^2 is only needed by a conserved field (P_a = -M k^2); emitting it
    # unconditionally warns for an all-Allen-Cahn model.
    if ncon > 0:
        nls.append("    const double k2 = grid.ksq(ijk.i, ijk.j, ijk.k);")
    if ncon == 0:
        nls.append("    (void)grid;  // no conserved field, so P_a == 1 everywhere")
    nls += [
        "    double s = 1.0;",
        "    switch (field) {",
    ]
    for a, fld in enumerate(fields):
        if a < nc:
            nls.append(f"      case {a}: s = 1.0; break;")
        else:
            nls.append(f"      case {a}: s = -{mobilities[a]!r} * k2; break;")
    nls += [
        "      default: s = 1.0; break;",
        "    }",
        "    P.host(ijk.i, ijk.j, ijk.k) = std::complex<double>(s, 0.0);",
        "  });",
        "}",
    ]

    # ---- explicit_rhs ------------------------------------------------------
    sym_map = {fld: f"u[{a}].get().host(i, j, k)" for a, fld in enumerate(fields)}
    local_exprs = explicit_densities(derivs, mobilities, nc)
    cse_lines, reduced = cse_block(local_exprs, sym_map, "    ")
    er = [
        f"void {cname}::explicit_rhs(const ConstFields& u,",
        "                              const Fields& N) const {",
        "  const int Nx = u[0].get().extent(0);",
        "  const int Ny = u[0].get().extent(1);",
        "  const int Nz = u[0].get().extent(2);",
        "  Runtime::for_each_3d(Nx, Ny, Nz, [&](Index3D ijk) {",
        "    const int i = ijk.i;",
        "    const int j = ijk.j;",
        "    const int k = ijk.k;",
    ]
    er += cse_lines
    for a in range(nf):
        er.append(f"    N[{a}].get().host(i, j, k) = {reduced[a]};")
    er += ["  });", "}"]

    # ---- stabilization -----------------------------------------------------
    st = [
        f"double {cname}::stabilization(int field) const {{",
        f"  const double S[{nf}] = {{{', '.join(repr(s) for s in Ss)}}};",
        f"  if (field < 0 || field >= {nf}) {{",
        f'    throw std::out_of_range("{cname}::stabilization: field out of range");',
        "  }",
        "  return S[field];",
        "}",
    ]

    # ---- gradient_coeff ----------------------------------------------------
    # kappa_a of the (kappa_a/2)|grad u_a|^2 term. The gradient term itself is
    # assembled by the integrator, which owns the spectral operator.
    gc = [
        f"double {cname}::gradient_coeff(int field) const {{",
        f"  const double K[{nf}] = {{{', '.join(repr(k) for k in kappas)}}};",
        f"  if (field < 0 || field >= {nf}) {{",
        f'    throw std::out_of_range("{cname}::gradient_coeff: field out of range");',
        "  }",
        "  return K[field];",
        "}",
    ]

    # ---- conserves_mass ----------------------------------------------------
    cm = [
        f"bool {cname}::conserves_mass(int field) const {{",
        f"  if (field < 0 || field >= {nf}) {{",
        f'    throw std::out_of_range("{cname}::conserves_mass: field out of range");',
        "  }",
        f"  return field >= {nc};",
        "}",
    ]

    # ---- bulk_density ------------------------------------------------------
    # The generated f(u), evaluated at this rank's local cells. This replaces
    # the old generated lyapunov(), which differentiated in real space with a
    # periodic central difference: that is O(dx^2) and carried a wrap-around
    # seam. The functional is now assembled by the integrator with an EXACT
    # spectral gradient (StabilizedSemiImplicit::lyapunov).
    bd_lines, bd_red = cse_block([bulk_expr], sym_map, "    ")
    bd = [
        f"void {cname}::bulk_density(const ConstFields& u,",
        "                          Field<double>& out) const {",
        "  const int Nx = out.extent(0);",
        "  const int Ny = out.extent(1);",
        "  const int Nz = out.extent(2);",
        "  Runtime::for_each_3d(Nx, Ny, Nz, [&](Index3D ijk) {",
        "    const int i = ijk.i;",
        "    const int j = ijk.j;",
        "    const int k = ijk.k;",
    ]
    bd += bd_lines
    bd.append(f"    out.host(i, j, k) = {bd_red[0]};")
    bd += ["  });", "}"]

    parts = [lin, nls, er, st, cm, bd, gc]

    src_fn = render_source_fn(cname, fields, source)
    body = "\n\n".join("\n".join(p) for p in parts)
    if src_fn:
        body += "\n\n" + src_fn.rstrip("\n")

    cpp = f"""/**
 * \\file free_energy_{name}.cxx
 * \\brief Implementation of the generated `{name}` Model subclass.
 * \\author Tommaso Barani
 *
 * AUTO-GENERATED by tools/codegen_free_energy.py -- do not edit by hand; edit
 * free_energies/{name}.json (or the generator) and rebuild.
 */
#include "free_energy_{name}.h"

#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"

#include <cmath>
#include <complex>
#include <stdexcept>

namespace alouette {{
namespace generated {{

{body}

}}  // namespace generated
}}  // namespace alouette
"""
    return cpp


def main():
    r"""Codegen entry point: one JSON in, one generated `.h`/`.cxx` pair out.

    `--check` validates a declaration and reports what would be derived, without
    emitting anything. It exists so the symbolic layer -- and in particular its
    REFUSALS -- can be tested directly.

    \return 0 on success, 1 when the declaration is rejected.
    """
    p = argparse.ArgumentParser(
        description="Generate a C++ `Model` implementation from a free-energy "
                    "JSON declaration.")
    p.add_argument("json_path", help="Input free-energy JSON")
    p.add_argument("out_dir", nargs="?",
                   help="Output directory for generated sources (omitted with "
                        "--check)")
    p.add_argument("--check", action="store_true",
                   help="Validate and report; emit nothing")
    p.add_argument("--cuda", action="store_true",
                   help="Also emit a CUDA companion or unsupported-family entry")
    args = p.parse_args()

    with open(args.json_path) as f:
        spec = json.load(f)

    name = spec["name"]
    params = spec.get("parameters", {})
    nonconserved = list(spec.get("nonconserved", []))
    conserved = list(spec.get("conserved", []))
    fields = nonconserved + conserved
    nc, ncon = len(nonconserved), len(conserved)
    if not fields:
        sys.stderr.write("ERROR: free energy declares no fields.\n")
        return 1
    try:
        validate_field_names(fields, params)
    except CodegenError as e:
        sys.stderr.write("ERROR: free energy {!r}: {}\n".format(name, e))
        return 1

    # Grand-potential declarations are validated here and EMITTED ELSEWHERE --
    # the Model emission for them is not implemented yet, and refusing is the
    # only honest option: a generated subclass that omitted the mu equation
    # would compile and silently solve the wrong problem.
    if "grand_potential" in spec:
        try:
            gp = build_grand_potential(spec, params, fields)
            phi_field = str(gp["interpolation"][
                next(iter(gp["interpolation"]))]["order_parameter"])
            # The mobility is part of the declaration, so `--check` validates it
            # too: a refusal that only fires on EMISSION is a refusal that can be
            # missed, and this one selects between two emitted operators.
            #
            # NOTE: read from the SPEC, not the derived gp dict -- the derived
            # dict does not carry `mobility`, so `gp.get("mobility", ...)` always
            # fell through to params["M"]. The declared value used to be
            # decorative; here it is what selects the constant or variable path.
            mob = parse_grand_potential_mobility(
                spec["grand_potential"].get("mobility", params.get("M", 1.0)),
                params, sp.Symbol(str(phi_field), real=True))
        except (CodegenError, ValueError, KeyError, TypeError,
                sp.SympifyError, SyntaxError) as e:
            sys.stderr.write("ERROR: free energy {!r}: {}\n".format(name, e))
            return 1

        # The barrier is the declared phi-only part of `helmholtz`; the bulk free
        # energy is derived from the phases and the interpolation, so it must not
        # be declared twice. It is checked BEFORE the --check branch: the
        # emitter needs it, so validation must need it too (A07 of the
        # 2026-11-09 audit).
        barrier = spec.get("helmholtz", spec.get("bulk"))
        if barrier is None:
            sys.stderr.write(
                "ERROR: free energy {!r}: a grand-potential declaration needs "
                "'helmholtz' as the phi-only barrier term (the bulk free energy "
                "comes from the phases).\n".format(name))
            return 1
        try:
            grad_spec = spec.get("gradient_coeff", {})
            mob_spec = spec.get("mobility", {})
            stab_spec = spec.get("stabilization", {})
            kappa = resolve(params, grad_spec.get(phi_field,
                                                  params.get("kappa", 1.0)))
            L_mob = resolve(params, mob_spec.get(phi_field,
                                                 params.get("M", 1.0)))
            stab = [resolve(params, stab_spec.get(f, params.get("S", 4.0)))
                    for f in fields]
            kappas_gp = [kappa if f == phi_field else 0.0 for f in fields]
            m_c = float(mob["constant"]) if "constant" in mob else float(mob["max"])
            mobilities_gp = [L_mob if f == phi_field else m_c for f in fields]
            validate_coefficients(fields, kappas_gp, mobilities_gp, stab)
            cname = f"FreeEnergy_{name}"
            # Render BEFORE the --check branch: the emitter is where the
            # two-phase restrictions and the unsupported-node refusals live, so
            # validation and emission run the same code (A07 of the 2026-11-09
            # audit).
            header, cpp = render_grand_potential(
                name, cname, fields, nc, ncon, gp, params, stab, barrier, kappa,
                L_mob, mob, source=spec.get("source"))
            header = with_physics_definition(header, spec)
            cpp += render_cuda_gp(
                name, gp, params, fields, fields.index(phi_field),
                fields.index(gp["composition_field"]), stab, barrier, kappa,
                L_mob, mob, source=spec.get("source"))
        except (CodegenError, ValueError, KeyError, TypeError,
                sp.SympifyError, SyntaxError) as e:
            sys.stderr.write("ERROR: free energy {!r}: {}\n".format(name, e))
            return 1

        # `--check` VALIDATES AND REPORTS, and skips only the write: the texts
        # above were produced by the same code the emitter runs.
        if args.check:
            sys.stdout.write(
                "OK {}: {} phases, chi = {}\n".format(
                    name, len(gp["phases"]), gp["chi"]))
            if "constant" in mob:
                sys.stdout.write("   mobility: constant {}\n".format(
                    mob["constant"]))
            else:
                sys.stdout.write(
                    "   mobility: VARIABLE, M(phi) = {} (max {})\n".format(
                        mob["expr"], mob["max"]))
            for pname, d in gp["phases"].items():
                sys.stdout.write("   {}: c(mu) = {}\n".format(
                    pname, d["c_of_mu"]))
                sys.stdout.write("   {}: omega(mu) = {}\n".format(
                    pname, d["omega"]))
            return 0

        if not args.out_dir:
            sys.stderr.write(
                "ERROR: free energy {!r}: output directory is required unless "
                "--check is set.\n".format(name))
            return 1
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir,
                               f"free_energy_{name}.h"), "w") as f:
            f.write(header)
        with open(os.path.join(args.out_dir,
                               f"free_energy_{name}.cxx"), "w") as f:
            f.write(cpp)
        return 0

    bulk_str = spec.get("helmholtz", spec.get("bulk"))
    if bulk_str is None:
        sys.stderr.write("ERROR: free energy needs 'helmholtz' (or 'bulk').\n")
        return 1

    grad = spec.get("gradient_coeff", {})
    mob = spec.get("mobility", {})
    stab = spec.get("stabilization", {})

    syms = {fld: sp.symbols(fld, real=True) for fld in fields}
    try:
        kappas, mobilities, Ss = [], [], []
        for fld in fields:
            kappas.append(resolve(params, grad.get(fld, params.get("kappa", 1.0))))
            mobilities.append(resolve(params, mob.get(fld, params.get("M", 1.0))))
            Ss.append(resolve(params, stab.get(fld, params.get("S", 4.0))))
        validate_coefficients(fields, kappas, mobilities, Ss)
        bulk_expr = sp.sympify(bulk_str, locals=syms)
    except (CodegenError, ValueError, KeyError, TypeError,
            sp.SympifyError, SyntaxError) as e:
        sys.stderr.write("ERROR: free energy {!r}: {}\n".format(name, e))
        return 1

    # Reject an identifier that is not a declared field.
    #
    # sympify silently accepts an unknown name as a free symbol, and
    # sp.diff(expr, declared_field) then returns 0. So a typo in "helmholtz"
    # ("phii" for "phi") would compile into a model with NO driving force and
    # no error anywhere -- the run would look plausible and be wrong. That is
    # the one failure mode this pipeline must not have, since the whole point
    # is that the derivatives are generated rather than written by hand.
    unknown = bulk_expr.free_symbols - set(syms.values())
    if unknown:
        sys.stderr.write(
            "ERROR: free energy {!r}: 'helmholtz' mentions {} which are not "
            "declared fields {}.\n".format(
                name,
                ", ".join(sorted(str(s) for s in unknown)),
                ", ".join(sorted(syms)),
            )
        )
        return 1

    derivs = [sp.diff(bulk_expr, syms[fld]) for fld in fields]

    cname = f"FreeEnergy_{name}"
    source = spec.get("source")
    # Render BEFORE the --check branch: unsupported SymPy nodes are refused
    # inside the emitter (`to_c` through `render_source_fn` and the bulk
    # density), so validation and emission must run the SAME code path (A07 of
    # the 2026-11-09 audit). Rendering writes nothing, so --check below only
    # skips the write.
    try:
        header = render_header(name, cname, nc, ncon,
                               "true" if source else "false", spec)
        cpp = render_source(name, cname, fields, nc, ncon, bulk_expr, derivs,
                            kappas, mobilities, Ss, source)
        cpp += render_cuda(name, fields, nc, bulk_expr, derivs,
                           kappas, mobilities, Ss, source)
    except (CodegenError, ValueError, KeyError, TypeError,
            sp.SympifyError, SyntaxError) as e:
        sys.stderr.write("ERROR: free energy {!r}: {}\n".format(name, e))
        return 1

    # `--check` VALIDATES AND REPORTS, and skips only the write.
    if args.check:
        sys.stdout.write(
            "OK {}: {} field(s), {} nonconserved + {} conserved\n".format(
                name, len(fields), nc, ncon))
        for fld, d in zip(fields, derivs):
            if d == 0:
                sys.stdout.write(
                    "   WARNING: df/d{} is ZERO -- no driving force for this "
                    "field\n".format(fld))
            else:
                sys.stdout.write("   df/d{} = {}\n".format(fld, d))
        sys.stdout.write(
            "   kappa = {}, mobility = {}, S = {}\n".format(
                kappas, mobilities, Ss))
        return 0

    if not args.out_dir:
        sys.stderr.write(
            "ERROR: free energy {!r}: output directory is required unless "
            "--check is set.\n".format(name))
        return 1
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"free_energy_{name}.h"), "w") as f:
        f.write(header)
    with open(os.path.join(args.out_dir, f"free_energy_{name}.cxx"),
              "w") as f:
        f.write(cpp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
