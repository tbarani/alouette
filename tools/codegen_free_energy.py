#!/usr/bin/env python3
"""
codegen_free_energy.py — generate a C++ `Model` implementation from a
free-energy JSON declaration.

\file codegen_free_energy.py
\brief Generate a C++ `Model` implementation from a free-energy JSON declaration.
\author Tommaso Barani

M1 schema (multi-field, mixed conserved / non-conserved):

  {
    "name": "double_well_ch",
    "nonconserved": [],                       # Allen-Cahn order parameters
    "conserved": ["phi"],                     # Cahn-Hilliard fields
    "parameters": {"kappa": 1.0, "M": 1.0, "S": 4.0},
    "helmholtz": "(phi**2 - 1)**2 / 4",        # bulk free-energy density f(u)
    "gradient_coeff": {"phi": "kappa"},        # kappa_a
    "mobility":       {"phi": "M"},            # M_a
    "stabilization":  {"phi": "S"}             # S_a
  }

Field ordering is `nonconserved` first, then `conserved`, matching the
`Model` interface (alouette/models/Model.h).

Optional keys:

  "bulk"    — alias for "helmholtz" (accepted for backward compatibility).
  "source"  — {"<field>": "<expression in x, y, t>"} manufactured (MMS)
              source term, emitted as the model's optional `source()`.

The script sympy-parses f, differentiates it analytically, applies common
subexpression elimination (CSE), and emits two files under <out_dir>:

  free_energy_<name>.h
  free_energy_<name>.cxx

The generated class `FreeEnergy_<Name>` implements `alouette::Model`. The
generated code is Kokkos-free (it reads/writes through `Field<T>::host`).
"""
import argparse
import json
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


def to_c(expr, sym_map):
    r"""Render a sympy expression as a C++ double expression.

    `sym_map` maps a sympy symbol name to the C++ text that accesses it
    (e.g. "phi" -> "u[0].get().host(i, j)"). Symbol names not in the map
    are emitted verbatim (used for CSE temporaries and x/y/t).

    \param expr Sympy expression to render.
    \param sym_map Symbol name to the C++ text that reads it.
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
        return " + ".join(f"({to_c(a, sym_map)})" for a in expr.args)
    if expr.is_Mul:
        return " * ".join(f"({to_c(a, sym_map)})" for a in expr.args)
    if expr.is_Pow:
        base, exp = expr.as_base_exp()
        if exp.is_Integer and 0 <= int(exp) <= 8:
            return "(" + " * ".join(
                f"({to_c(base, sym_map)})" for _ in range(int(exp))
            ) + ")"
        return f"std::pow({to_c(base, sym_map)}, {to_c(exp, sym_map)})"
    name = type(expr).__name__
    if name in FUNC_MAP:
        return f"{FUNC_MAP[name]}({to_c(expr.args[0], sym_map)})"
    raise ValueError(
        f"codegen: unsupported expression node {name!r} in {expr}. "
        "Simplify the free-energy expression or extend the codegen."
    )


def cse_block(exprs, sym_map, indent):
    r"""Return (declaration_lines, [rendered_exprs]) with shared CSE.

    Common subexpressions are lifted into `const double` temporaries so the
    generated body evaluates each shared subexpression once.

    \param exprs Expressions to share subexpressions across.
    \param sym_map Symbol name to the C++ text that reads it.
    \param indent Leading whitespace for each generated declaration line.
    \return A (declaration_lines, rendered_exprs) pair, one rendered
            expression per entry of exprs.
    """
    reps, reduced = sp.cse(exprs, optimizations="basic")
    if not isinstance(reduced, (list, tuple)):
        reduced = [reduced]
    lines = [
        f"{indent}const double {sym} = {to_c(sub, sym_map)};"
        for sym, sub in reps
    ]
    return lines, [to_c(r, sym_map) for r in reduced]


def resolve(params, value):
    r"""Resolve a coefficient that may be a parameter name or a number.

    \param params Declared parameter table from the JSON.
    \param value Parameter name (a `str` key into params) or a number.
    \return The coefficient as a float.
    """
    if isinstance(value, str):
        if value not in params:
            raise KeyError(f"codegen: unknown parameter {value!r}")
        return float(params[value])
    return float(value)


class CodegenError(Exception):
    r"""A declaration the generator refuses, with a reason to show the user."""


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
    if len(phases) < 2:
        raise CodegenError(
            "grand_potential needs at least two phases, got {}.".format(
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

    # M3 is restricted to matched susceptibilities: that is what keeps the mu
    # operator constant-coefficient, and therefore exactly diagonal in Fourier
    # space. Unequal chi is milestone M3b.
    ref_name = next(iter(derived))
    ref_chi = derived[ref_name]["chi"]
    for pname, d in derived.items():
        if d["chi"].free_symbols:
            raise CodegenError(
                "grand_potential phase {!r}: the susceptibility 1/f'' = {} "
                "depends on the composition, so it is not a constant. Only "
                "constant susceptibilities are supported.".format(
                    pname, d["chi"]))
        if sp.simplify(d["chi"] - ref_chi) != 0:
            raise CodegenError(
                "grand_potential: the phases have UNEQUAL susceptibilities "
                "({} gives {}, {} gives {}). M3 is restricted to matched chi; "
                "unequal chi makes the mu operator variable-coefficient and is "
                "milestone M3b -- see docs/DEVELOPMENT_PLAN.md and "
                "docs/DESIGN_M3_GRAND_POTENTIAL.md section 5.5.".format(
                    ref_name, ref_chi, pname, d["chi"]))

    h_exprs = {p: sp.sympify(h, locals=syms) for p, h in interp.items()}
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

    return {"phases": derived, "interpolation": interp_out,
            "chi": ref_chi,
            "composition_field": gp.get("composition_field", "mu")}


def emit_grand_potential(out_dir, name, cname, fields, gp, params, stab,
                         barrier_str, kappa, L_mob, M):
    r"""Emit the `.h`/`.cxx` for a grand-potential `Model` subclass.

    The equations, and where each term goes (see
    docs/DESIGN_M3_GRAND_POTENTIAL.md section 3):

        dphi/dt = -L [ W g'(phi) + sum_a h_a'(phi) omega_a(mu) ] + kappa lap phi
        chi dmu/dt = div( M grad mu ) - sum_a c_a(mu) h_a'(phi) dphi/dt

    The integrator composes `du/dt = L_a u_a + P_a[FT(n_a)]`, so:

      * `phi`: `L = -L kappa k^2` (the gradient term, implicit and exact),
        `P = 1`, `n = -L [ W g' + sum h_a' omega_a ]` (local, explicit).
      * `mu`:  `L = -(M/chi) k^2` -- the diffusion term, CONSTANT-COEFFICIENT
        because the susceptibility is matched, which is what makes it exactly
        diagonal in Fourier space. `P = 1`, `n = -(1/chi) sum c_a h_a' dphi/dt`.

    Both fields are declared non-conserved: the classification only selects the
    L/P shape and the model writes both symbols explicitly. `mu` is not a
    conserved quantity -- `c` is, and `c` is not a field, which is why
    `derived_field("c")` exists.

    \param out_dir Directory the generated sources land in.
    \param name    Snake-case free-energy name.
    \param cname   Camel-case generated class name.
    \param fields  Field names in interface order.
    \param gp      The derived grand-potential dict from build_grand_potential.
    \param params  Declared parameter table (for the barrier expression).
    \param stab    Per-field stabilization coefficients.
    \param barrier_str The declared phi-only part of `helmholtz`.
    \param kappa   Gradient coefficient of the order parameter.
    \param L_mob   Allen-Cahn mobility.
    \param M       Atomic mobility in the mu equation.
    """
    comp = gp["composition_field"]
    if comp not in fields:
        raise CodegenError(
            "grand_potential: composition_field {!r} is not a declared field "
            "{}.".format(comp, fields))
    phi_field = gp["interpolation"][next(iter(gp["interpolation"]))]["order_parameter"]
    phi_idx = fields.index(str(phi_field))
    mu_idx = fields.index(comp)
    chi = gp["chi"]
    phase_names = list(gp["phases"])
    a_name, b_name = phase_names[0], phase_names[1]

    # sym_map for rendering: only `mu` appears in the derived phase expressions.
    smu = {str(MU): "mu"}

    def render(expr):
        return to_c(expr, smu)

    c_a, c_b = render(gp["phases"][a_name]["c_of_mu"]), render(gp["phases"][b_name]["c_of_mu"])
    w_a, w_b = render(gp["phases"][a_name]["omega"]), render(gp["phases"][b_name]["omega"])
    h_a = render(gp["interpolation"][a_name]["h"])
    h_b = render(gp["interpolation"][b_name]["h"])
    dh_a = render(gp["interpolation"][a_name]["dh"])
    # f_a is a function of the COMPOSITION, not of mu: it must be rendered
    # against the local c_a/c_b, which are themselves functions of mu. Rendering
    # it with the mu symbol map emits a bare `c` and does not compile.
    f_a = to_c(gp["phases"][a_name]["f"], {"c": "c_a"})
    f_b = to_c(gp["phases"][b_name]["f"], {"c": "c_b"})

    # The barrier g(phi) is the declared phi-only part of `helmholtz`. Parameters
    # may be named there, so substitute them the same way the phases are.
    phi_sym = sp.Symbol(str(phi_field), real=True)
    g_expr = sp.sympify(barrier_str, locals={str(phi_field): phi_sym})
    g_expr = g_expr.subs({u: float(params[str(u)]) for u in g_expr.free_symbols
                          if str(u) in params})
    g_c = to_c(g_expr, {str(phi_field): "phi"})
    dg_c = to_c(sp.diff(g_expr, phi_sym), {str(phi_field): "phi"})

    nf = len(fields)
    h = f"""/**
 * \\file free_energy_{name}.h
 * \\brief Generated grand-potential `Model` subclass for `{name}`.
 * \\author Tommaso Barani
 *
 * AUTO-GENERATED by tools/codegen_free_energy.py -- do not edit by hand; edit
 * free_energies/{name}.json (or the generator) and rebuild.
 *
 * Field layout: index {phi_idx} is the order parameter `{phi_field}`, index {mu_idx} is
 * the chemical potential `{comp}`. See the .cxx for the equations.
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

  int n_nonconserved() const override {{ return {nf}; }}
  int n_conserved() const override {{ return 0; }}

  void linear_symbol(int field, const SpectralGrid2D& grid,
                     Field<std::complex<double>>& L) const override;
  void explicit_rhs(const ConstFields& u, const Fields& N) const override;
  void nonlinear_symbol(int field, const SpectralGrid2D& grid,
                        Field<std::complex<double>>& P) const override;
  double stabilization(int field) const override;
  void bulk_density(const ConstFields& u, Field<double>& out) const override;
  double gradient_coeff(int field) const override;
  bool conserves_mass(int field) const override;
  bool derived_field(const std::string& name, const ConstFields& u,
                     Field<double>& out) const override;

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
 * The equations, with `phi` at index {phi_idx} and `mu` at index {mu_idx}:
 *
 *   dphi/dt = -L [ W g'(phi) + sum_a h_a'(phi) omega_a(mu) ] + kappa lap phi
 *   chi dmu/dt = div( M grad mu ) - sum_a c_a(mu) h_a'(phi) dphi/dt
 *
 * `chi` is matched across the phases, which is the M3 restriction: it is what
 * keeps the mu operator CONSTANT-COEFFICIENT and therefore exactly diagonal in
 * Fourier space. Unequal chi is milestone M3b.
 *
 * The local-equilibrium solve is closed-form (no root find): for a parabolic f,
 * `c_a(mu) = ca + chi mu` and `omega_a(mu) = K_a - ca mu - chi mu^2/2`.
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
constexpr double kChi = {float(chi)!r};
constexpr double kM = {float(M)!r};
constexpr double kL = {float(L_mob)!r};
constexpr double kKappa = {float(kappa)!r};
}}  // namespace

void {cname}::linear_symbol(int field, const SpectralGrid2D& grid,
                            Field<std::complex<double>>& L) const {{
  Runtime::for_each_3d(L.extent(0), L.extent(1), L.extent(2), [&](Index3D ijk) {{
    const double k2 = grid.ksq(ijk.i, ijk.j, ijk.k);
    double s = 0.0;
    switch (field) {{
      case {phi_idx}: s = -kL * kKappa * k2; break;   // kappa lap phi
      case {mu_idx}: s = -(kM / kChi) * k2; break;    // (M/chi) lap mu
      default: s = 0.0; break;
    }}
    L.host(ijk.i, ijk.j, ijk.k) = std::complex<double>(s, 0.0);
  }});
}}

void {cname}::nonlinear_symbol(int field, const SpectralGrid2D& grid,
                               Field<std::complex<double>>& P) const {{
  Runtime::for_each_3d(P.extent(0), P.extent(1), P.extent(2), [&](Index3D ijk) {{
    (void)grid;
    double s = 0.0;
    switch (field) {{
      case {phi_idx}: s = 1.0; break;
      case {mu_idx}: s = 1.0; break;
      default: s = 0.0; break;
    }}
    P.host(ijk.i, ijk.j, ijk.k) = std::complex<double>(s, 0.0);
  }});
}}

void {cname}::explicit_rhs(const ConstFields& u, const Fields& N) const {{
  const int Nx = u[0].get().extent(0);
  const int Ny = u[0].get().extent(1);
  const int Nz = u[0].get().extent(2);
  Runtime::for_each_3d(Nx, Ny, Nz, [&](Index3D ijk) {{
    const int i = ijk.i;
    const int j = ijk.j;
    const int k = ijk.k;
    const double phi = u[{phi_idx}].get().host(i, j, k);
    const double mu = u[{mu_idx}].get().host(i, j, k);

    // Local equilibrium, closed form.
    const double c_a = {c_a};
    const double c_b = {c_b};
    const double w_a = {w_a};
    const double w_b = {w_b};
    const double h_a = {h_a};
    const double h_b = {h_b};
    const double dh_a = {dh_a};
    const double dh_b = -dh_a;   // the interpolation is a partition of unity

    // Allen-Cahn rate. Its own gradient term is implicit (linear_symbol), so
    // only the LOCAL part appears here. g'(phi) already carries the barrier
    // height: the declared expression had its parameters substituted.
    const double dphi_dt = -kL * (({dg_c}) + (dh_a * w_a + dh_b * w_b));

    N[{phi_idx}].get().host(i, j, k) = dphi_dt;
    N[{mu_idx}].get().host(i, j, k) =
        -(c_a * dh_a + c_b * dh_b) * dphi_dt / kChi;
    (void)h_a;
    (void)h_b;
  }});
}}

double {cname}::stabilization(int field) const {{
  const double S[{nf}] = {{{", ".join(str(float(s)) for s in stab)}}};
  if (field < 0 || field >= {nf}) {{
    throw std::out_of_range("{cname}::stabilization: field out of range");
  }}
  return S[field];
}}

bool {cname}::conserves_mass(int field) const {{
  (void)field;
  return false;   // neither phi nor mu is a conserved quantity; c is, and c is
                  // not a field -- use derived_field("c")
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
    const double mu = u[{mu_idx}].get().host(i, j, k);
    // The declared Lyapunov functional is the HELMHOLTZ free energy, assembled
    // from the PHASE free energies at their own compositions -- not the grand
    // potential, which is the wrong functional for a closed system (Zhang,
    // Warren & Voorhees, PRE 111, L022104 (2025)).
    const double c_a = {c_a};
    const double c_b = {c_b};
    const double f_a = {f_a};
    const double f_b = {f_b};
    const double h_a = {h_a};
    const double h_b = {h_b};
    out.host(i, j, k) = ({g_c}) + (h_a * f_a + h_b * f_b);
  }});
}}

double {cname}::gradient_coeff(int field) const {{
  (void)field;
  return field == {phi_idx} ? kKappa : 0.0;
}}

bool {cname}::derived_field(const std::string& name, const ConstFields& u,
                            Field<double>& out) const {{
  if (name != "c") {{
    return false;
  }}
  const int Nx = out.extent(0);
  const int Ny = out.extent(1);
  const int Nz = out.extent(2);
  Runtime::for_each_3d(Nx, Ny, Nz, [&](Index3D ijk) {{
    const int i = ijk.i;
    const int j = ijk.j;
    const int k = ijk.k;
    const double phi = u[{phi_idx}].get().host(i, j, k);
    const double mu = u[{mu_idx}].get().host(i, j, k);
    const double c_a = {c_a};
    const double c_b = {c_b};
    const double h_a = {h_a};
    const double h_b = {h_b};
    out.host(i, j, k) = h_a * c_a + h_b * c_b;
  }});
  return true;
}}

}}  // namespace generated
}}  // namespace alouette
"""
    with open(os.path.join(out_dir, f"free_energy_{name}.h"), "w") as f:
        f.write(h)
    with open(os.path.join(out_dir, f"free_energy_{name}.cxx"), "w") as f:
        f.write(cpp)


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
    x, y, z, t = sp.symbols("x y z t", real=True)
    sym_map = {"x": "x", "y": "y", "z": "z", "t": "t"}

    exprs = {}
    used = set()
    for a, fld in enumerate(fields):
        if fld not in source:
            continue
        expr = sp.sympify(source[fld], locals={"x": x, "y": y, "z": z, "t": t})
        exprs[a] = expr
        used |= {str(s) for s in expr.free_symbols}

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
        lines.append(f"    if (field == {a}) {{")
        lines.append(f"      v = {to_c(expr, sym_map)};")
        lines.append("    }")
    lines += [
        "    out.host(ijk.i, ijk.j, ijk.k) = v;",
        "  });",
        "}",
    ]
    return "\n".join(lines) + "\n"


def emit_header(out_dir, name, cname, nc, ncon, has_source):
    r"""Generate the C++ header for one free energy.

    \param out_dir Directory the generated sources land in.
    \param name Snake-case free-energy name (from the JSON).
    \param cname Camel-case generated class name.
    \param nc Number of non-conserved fields.
    \param ncon Number of conserved fields.
    \param has_source "true" when the declaration carries a source term.
    \return None (the file is written as a side effect).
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
    with open(os.path.join(out_dir, f"free_energy_{name}.h"), "w") as f:
        f.write(h)


def emit_source(out_dir, name, cname, fields, nc, ncon, bulk_expr,
                derivs, kappas, mobilities, Ss, source):
    r"""Generate the C++ implementation for one free energy.

    The derivatives are not hand-written: they come from derivs, which is
    sympy's exact differentiation of the declared free energy. The linear
    symbols are `-M_a kappa_a k^2` (non-conserved) and
    `-M_a kappa_a k^4` (conserved), matching the interface convention.

    \param out_dir Directory the generated sources land in.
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
    \return None (the file is written as a side effect).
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
    local_exprs = []
    for a, fld in enumerate(fields):
        d = derivs[a]
        if a < nc:   # non-conserved: -M df/du
            local_exprs.append(-sp.Float(mobilities[a]) * d)
        else:        # conserved: df/du  (the Laplacian is P_a)
            local_exprs.append(d)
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
    with open(os.path.join(out_dir, f"free_energy_{name}.cxx"), "w") as f:
        f.write(cpp)


def main():
    r"""Codegen entry point: one JSON in, one generated `.h`/`.cxx` pair out.

    `--check` validates a declaration and reports what would be derived, without
    emitting anything. It exists so the symbolic layer -- and in particular its
    REFUSALS -- can be tested directly.

    \return 0 on success, 1 when the declaration is rejected.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("json_path", help="Input free-energy JSON")
    p.add_argument("out_dir", nargs="?",
                   help="Output directory for generated sources (omitted with "
                        "--check)")
    p.add_argument("--check", action="store_true",
                   help="Validate and report; emit nothing")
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

    # Grand-potential declarations are validated here and EMITTED ELSEWHERE --
    # the Model emission for them is not implemented yet, and refusing is the
    # only honest option: a generated subclass that omitted the mu equation
    # would compile and silently solve the wrong problem.
    if "grand_potential" in spec:
        try:
            gp = build_grand_potential(spec, params, fields)
        except CodegenError as e:
            sys.stderr.write("ERROR: free energy {!r}: {}\n".format(name, e))
            return 1
        if args.check:
            sys.stdout.write(
                "OK {}: {} phases, chi = {}\n".format(
                    name, len(gp["phases"]), gp["chi"]))
            for pname, d in gp["phases"].items():
                sys.stdout.write("   {}: c(mu) = {}\n".format(
                    pname, d["c_of_mu"]))
                sys.stdout.write("   {}: omega(mu) = {}\n".format(
                    pname, d["omega"]))
            return 0

        # The barrier is the declared phi-only part of `helmholtz`; the bulk free
        # energy is derived from the phases and the interpolation, so it must not
        # be declared twice.
        barrier = spec.get("helmholtz", spec.get("bulk"))
        if barrier is None:
            sys.stderr.write(
                "ERROR: free energy {!r}: a grand-potential declaration needs "
                "'helmholtz' as the phi-only barrier term (the bulk free energy "
                "comes from the phases).\n".format(name))
            return 1
        try:
            phi_field = str(gp["interpolation"][
                next(iter(gp["interpolation"]))]["order_parameter"])
            grad_spec = spec.get("gradient_coeff", {})
            mob_spec = spec.get("mobility", {})
            stab_spec = spec.get("stabilization", {})
            kappa = resolve(params, grad_spec.get(phi_field,
                                                  params.get("kappa", 1.0)))
            L_mob = resolve(params, mob_spec.get(phi_field,
                                                 params.get("M", 1.0)))
            M = resolve(params, gp.get("mobility", params.get("M", 1.0)))
            stab = [resolve(params, stab_spec.get(f, params.get("S", 4.0)))
                    for f in fields]
            cname = f"FreeEnergy_{name}"
            os.makedirs(args.out_dir, exist_ok=True)
            emit_grand_potential(args.out_dir, name, cname, fields, gp, params,
                                 stab, barrier, kappa, L_mob, M)
        except CodegenError as e:
            sys.stderr.write("ERROR: free energy {!r}: {}\n".format(name, e))
            return 1
        return 0

    bulk_str = spec.get("helmholtz", spec.get("bulk"))
    if bulk_str is None:
        sys.stderr.write("ERROR: free energy needs 'helmholtz' (or 'bulk').\n")
        return 1

    grad = spec.get("gradient_coeff", {})
    mob = spec.get("mobility", {})
    stab = spec.get("stabilization", {})

    kappas, mobilities, Ss = [], [], []
    for fld in fields:
        kappas.append(resolve(params, grad.get(fld, params.get("kappa", 1.0))))
        mobilities.append(resolve(params, mob.get(fld, params.get("M", 1.0))))
        Ss.append(resolve(params, stab.get(fld, params.get("S", 4.0))))

    syms = {fld: sp.symbols(fld, real=True) for fld in fields}
    bulk_expr = sp.sympify(bulk_str, locals=syms)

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
    os.makedirs(args.out_dir, exist_ok=True)
    emit_header(args.out_dir, name, cname, nc, ncon,
                "true" if source else "false")
    emit_source(args.out_dir, name, cname, fields, nc, ncon, bulk_expr,
                derivs, kappas, mobilities, Ss, source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
