#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""
\file
\brief Independently verify and compare serial prescribed-endpoint test6 FV exports.
\author Tommaso Barani
"""
import argparse
import copy
import json
import math
from pathlib import Path
import subprocess

import sympy as sp

SCHEMA = "pore-test6-step-v1"
META = ("schema", "fixture", "source_manifest", "discretization", "case",
        "grid", "dt", "boundary", "parameters")
STATE = ("x", "y", "phi", "phi_n", "psi", "psi_n", "T_a", "T_b",
         "direction_phi", "direction_psi")
JOINT = ("phase_mass", "phase_diffusion", "phase_barrier", "phase_driving",
         "potential_capacity", "potential_diffusion", "potential_phase_history",
         "potential_temperature_history", "potential_boundary_rhs", "R_phi", "R_psi")
POST = ("T_new", "rho_raw", "rho_model", "thermal_diffusion",
        "thermal_boundary_rhs", "thermal_latent", "R_heat")
MANIFEST = ("PoroMigration:026b99b737ecd733ef6d2dc3b9f7c9561ad7f71f;"
            "SLOTH:46e7b1179f9652074ec12a23a149221ae4f07929")


def norm(v):
    """Return the maximum absolute component of a finite vector."""
    return max(map(abs, v))


def close(a, b, tol=2e-8, scale=None):
    """Compare vectors using an explicit per-term or supplied residual scale."""
    if len(a) != len(b):
        raise ValueError("array length mismatch")
    scale = norm(b) if scale is None else scale
    error = max(abs(x-y) for x, y in zip(a, b))
    if not math.isfinite(error) or error > tol*scale:
        raise ValueError(f"error {error:.6e} exceeds {tol:.3e} * scale {scale:.6e}")
    return error/scale if scale else 0.0


def validate(d):
    """Refuse incompatible, malformed, nonfinite or incomplete FV exports."""
    if any(k not in d for k in META) or d["schema"] != SCHEMA:
        raise ValueError("missing metadata or unsupported schema")
    if (d["source_manifest"] != MANIFEST or d["fixture"] != "test6-uniform-defaults-v1"
            or d["discretization"] != "cell-centred-FV-harmonic-half-cell-v1"):
        raise ValueError("source/fixture/discretization mismatch (FE arrays cannot be compared here)")
    if d["grid"] != {"nx": 10, "ny": 20, "lx": 5e-5, "ly": 1e-4} or d["dt"] != 1e-9:
        raise ValueError("fixture grid/time mismatch")
    if d["case"] not in ("equilibrium", "barrier", "driving", "coupled"):
        raise ValueError("unknown case")
    expected = 2005 if d["case"] == "coupled" else 2000
    if d["boundary"] != {"bottom": expected, "top": 4000-expected}:
        raise ValueError("boundary mismatch")

    def finite(value):
        if isinstance(value, dict):
            for v in value.values():
                finite(v)
        elif isinstance(value, list):
            for v in value:
                finite(v)
        elif isinstance(value, (float, int)) and not math.isfinite(value):
            raise ValueError("nonfinite value")
    finite(d)

    def arrays(obj, keys):
        for k in keys:
            v = obj[k]
            if not isinstance(v, list) or len(v) != 200:
                raise ValueError(f"missing or malformed array {k}")
            if any(type(x) not in (int, float) for x in v):
                raise ValueError("nonnumeric array")
    arrays(d["states"], STATE)
    arrays(d["joint_terms"], JOINT)
    arrays(d["post_heat"], POST)
    if len(d["perturbations"]) != 4:
        raise ValueError("missing directional probes")
    seen = set()
    for q in d["perturbations"]:
        seen.add((q["field"], q["h"]))
        arrays(q["plus"], JOINT)
        arrays(q["minus"], JOINT)
    if seen != {(f, h) for f in ("phi", "psi") for h in (0.002, 0.001)}:
        raise ValueError("directional probe identity mismatch")


def laws(p):
    """Generate test-only coefficient derivatives from the audited symbolic laws."""
    f, psi, T = sp.symbols("f psi T")
    h = f**3*(6*f**2-15*f+10)
    rv = sp.exp(p["lnp0"]-p["hv"]/(p["R"]*T))/(p["R"]*T)
    thermal = p["H"]**2*p["NA"]**2/(2*sp.pi*p["molar_mass"]*p["R"]*T)
    eq = p["R"]*sp.log(p["NA"]*rv*thermal**sp.Rational(3, 2))
    expr = {
        "C": rv/p["R"]*(1-h+h/p["k"]),
        "m": p["xi"]*p["D"]*(1-h)*rv/p["R"],
        "L": p["xi"]*p["rsl"]*sp.diff(h, f),
        "theta": sp.Rational(3, 2)*(1-h)*rv/T + psi*h*rv/(p["k"]*p["R"]*T),
        "barrier": p["M"]*p["omega"]*sp.factor(sp.diff(f**2*(1-f)**2, f)),
        "driving": -p["M"]*sp.diff(h, f)*p["rs"]*T*(psi-eq),
        "kappa": p["xi"]*(h*p["ks"]+(1-h)*p["kg"]),
        "rho": h*p["rsl"]+(1-h)*rv+(psi-eq)*rv/p["R"]*(1-h+h/p["k"]),
        "peq": eq,
    }
    funcs = {key: sp.lambdify((f, psi, T), v, "math", cse=True) for key, v in expr.items()}
    deriv = {(key, field): sp.lambdify((f, psi, T), sp.diff(v, var), "math", cse=True)
             for key, v in expr.items() for field, var in (("phi", f), ("psi", psi))}
    # The harmonic rule is differentiated symbolically, not by a copied formula.
    a, b = sp.symbols("a b")
    harmonic = 2*a*b/(a+b)
    dh = sp.lambdify((a, b), [sp.diff(harmonic, a), sp.diff(harmonic, b)], "math")
    return funcs, deriv, dh


def flux(k, u, faces, dk=None, du=None, dh=None):
    """Assemble one interior flux per face; optionally return its derivative."""
    n, nx, ny = 200, 10, 20
    out, rhs = [0.0]*n, [0.0]*n
    dk = [0.0]*n if dk is None else dk
    du = [0.0]*n if du is None else du
    for c in range(n):
        i, j = c % nx, c // nx
        for d, h in ((c+1, 5e-6), (c+nx, 5e-6)):
            if d == c+1 and i == nx-1 or d == c+nx and j == ny-1:
                continue
            if k[c]+k[d] == 0:
                face, dface = 0.0, 0.0
            else:
                face = 2*k[c]*k[d]/(k[c]+k[d])
                da, db = dh(k[c], k[d]) if dh else (0.0, 0.0)
                dface = da*dk[c]+db*dk[d]
            val = ((face*(u[c]-u[d])) if dh is None else
                   (dface*(u[c]-u[d])+face*(du[c]-du[d])))/(h*h)
            out[c] += val
            out[d] -= val
        if faces is not None:
            for row, value in ((0, faces[0]), (ny-1, faces[1])):
                if j == row:
                    out[c] += 2*(k[c]*u[c] if dh is None else
                                 dk[c]*u[c]+k[c]*du[c])/(5e-6)**2
                    rhs[c] += 2*(k[c] if dh is None else dk[c])*value/(5e-6)**2
    return out, rhs


def oracle(d, funcs, deriv, dh, field=None):
    """Evaluate separate residual terms or one directional Jacobian column block."""
    s, p, dt = d["states"], d["parameters"], d["dt"]
    f, psi, T = s["phi"], s["psi"], s["T_a"]
    a = s["direction_phi"] if field == "phi" else [0.0]*200
    b = s["direction_psi"] if field == "psi" else [0.0]*200

    def values(key):
        if key == "driving":
            # Every prescribed psi_n is psi_eq(T_a), independently checked
            # below. Use this exact state relation to avoid manufacturing a
            # nonzero driving force from two equivalent log evaluations.
            return [-p["M"]*30*f[c]**2*(1-f[c])**2*p["rs"]*T[c]*
                    (psi[c]-s["psi_n"][c]) for c in range(200)]
        return [funcs[key](f[c], psi[c], T[c]) for c in range(200)]

    def dv(key):
        return [deriv[key, "phi"](f[c], psi[c], T[c])*a[c] +
                deriv[key, "psi"](f[c], psi[c], T[c])*b[c] for c in range(200)]
    cap = [funcs["C"](s["phi_n"][c], s["psi_n"][c], T[c]) for c in range(200)]
    m, L, theta = values("m"), values("L"), values("theta")
    bc = tuple(funcs["peq"](0.0, 0.0, d["boundary"][key]) for key in ("bottom", "top"))
    dphi = [(f[c]-s["phi_n"][c])/dt for c in range(200)]
    dtemp = [(T[c]-s["T_b"][c])/dt for c in range(200)]
    adiff = flux([1.0]*200, a if field else f, None)[0]
    if field:
        diffusion, boundary = flux(m, psi, bc, dv("m"), b, dh)
        dl, dtheta = dv("L"), dv("theta")
        terms = {
            "phase_mass": [v/dt for v in a],
            "phase_barrier": dv("barrier"), "phase_driving": dv("driving"),
            "potential_capacity": [cap[c]*b[c]/dt for c in range(200)],
            "potential_phase_history": [L[c]*a[c]/dt+dl[c]*dphi[c] for c in range(200)],
            "potential_temperature_history": [dtheta[c]*dtemp[c] for c in range(200)],
        }
    else:
        diffusion, boundary = flux(m, psi, bc)
        terms = {
            "phase_mass": dphi, "phase_barrier": values("barrier"),
            "phase_driving": values("driving"),
            "potential_capacity": [cap[c]*(psi[c]-s["psi_n"][c])/dt for c in range(200)],
            "potential_phase_history": [L[c]*dphi[c] for c in range(200)],
            "potential_temperature_history": [theta[c]*dtemp[c] for c in range(200)],
        }
    terms["phase_diffusion"] = [p["M"]*p["lambda"]*x for x in adiff]
    terms["potential_diffusion"], terms["potential_boundary_rhs"] = diffusion, boundary
    terms["R_phi"] = [sum(terms[key][c] for key in
                          ("phase_mass", "phase_barrier", "phase_driving", "phase_diffusion"))
                      for c in range(200)]
    terms["R_psi"] = [sum(terms[key][c] for key in
                          ("potential_capacity", "potential_phase_history",
                           "potential_temperature_history", "potential_diffusion"))
                      - boundary[c] for c in range(200)]
    return terms


def verify(d):
    """Check FV terms, production heat solve and all directional block terms."""
    validate(d)
    p, s = d["parameters"], d["states"]
    fixed = {"R": 8.314462618, "NA": 6.02214076e23, "H": 6.62607015e-34,
             "molar_mass": 0.27003, "lnp0": 32.5081, "hv": 6.17e5, "k": 1e4,
             "xi": 1, "D": 1e-3, "rs": 3.91e4, "rsl": 3.91e4,
             "lambda": 8.55e-7, "omega": 6.84e6, "ks": 2.25, "kg": 0.63}
    rv = math.exp(32.5081-6.17e5/(fixed["R"]*2000))/(fixed["R"]*2000)
    fixed["M"] = 1e-3/1.5/1e-12/(fixed["R"]*2000/rv)/3.91e4/3.91e4
    if set(p) != set(fixed):
        raise ValueError("parameter set mismatch")
    for k, v in fixed.items():
        close([p[k]], [v], 5e-13)
    funcs, deriv, dh = laws(p)
    # Pin prescribed fields independently, not just the exported coefficient values.
    for c in range(200):
        X, Y = ((c % 10)+0.5)/10, ((c//10)+0.5)/20
        mode = math.cos(math.pi*X)*math.cos(2*math.pi*Y)
        bump = math.sin(math.pi*Y)**2*(1+0.2*math.cos(math.pi*X))
        coupled = d["case"] == "coupled"
        fn = 0.5+0.2*mode if coupled else {"equilibrium": 0, "barrier": 0.25, "driving": 0.5}[d["case"]]
        T = 2005-10*Y+0.1*math.cos(math.pi*X)*math.sin(math.pi*Y) if coupled else 2000
        psin = funcs["peq"](fn, 0, T)
        expected = {"x": X*5e-5, "y": Y*1e-4, "phi_n": fn,
                    "phi": fn+(1e-10*mode if coupled else 0), "T_a": T,
                    "T_b": T-(0.5*math.sin(math.pi*Y) if coupled else 0),
                    "psi_n": psin, "psi": psin+(bump if coupled or d["case"] == "driving" else 0),
                    "direction_phi": 1e-7*mode, "direction_psi": bump}
        for key, v in expected.items():
            close([s[key][c]], [v], 2e-12)
    ref = oracle(d, funcs, deriv, dh)
    worst = 0.0
    for key in JOINT:
        scale = None
        if key.startswith("R_"):
            prefix = "phase_" if key == "R_phi" else "potential_"
            scale = sum(norm(v) for k, v in ref.items() if k.startswith(prefix))
        worst = max(worst, close(d["joint_terms"][key], ref[key], scale=scale))
    post = d["post_heat"]
    kv = [funcs["kappa"](s["phi"][c], s["psi"][c], s["T_a"][c]) for c in range(200)]
    diff, bc = flux(kv, post["T_new"], tuple(d["boundary"][key] for key in ("bottom", "top")))
    latent = [p["hv"]*p["xi"]*p["rsl"]*(s["phi"][c]-s["phi_n"][c])/d["dt"] for c in range(200)]
    for key, value in (("thermal_diffusion", diff), ("thermal_boundary_rhs", bc),
                       ("thermal_latent", latent)):
        close(post[key], value)
    scale = norm(diff)+norm(bc)+norm(latent)
    close([diff[c]-bc[c]-latent[c] for c in range(200)], [0.0]*200, 2e-10, scale)
    close(post["R_heat"], [diff[c]-bc[c]-latent[c] for c in range(200)], 2e-10, scale)
    rho = [funcs["rho"](s["phi"][c], s["psi"][c], post["T_new"][c]) for c in range(200)]
    close(post["rho_raw"], rho)
    close(post["rho_model"], rho)
    if any(T <= 0 for T in post["T_new"]):
        raise ValueError("nonpositive heat result")
    jworst = 0.0
    if d["case"] == "coupled":
        for q in d["perturbations"]:
            jac = oracle(d, funcs, deriv, dh, q["field"])
            for key in JOINT:
                fd = [(a-b)/(2*q["h"]) for a, b in zip(q["plus"][key], q["minus"][key])]
                scale = None
                if key.startswith("R_"):
                    prefix = "phase_" if key == "R_phi" else "potential_"
                    scale = sum(norm(v) for k, v in jac.items() if k.startswith(prefix))
                try:
                    jworst = max(jworst, close(fd, jac[key], 2e-4, scale))
                except ValueError as e:
                    raise ValueError(f"{q['field']} h={q['h']} {key}: {e}") from e
        for key in ("potential_phase_history", "potential_temperature_history", "potential_diffusion"):
            if norm(ref[key]) == 0:
                raise ValueError("vacuous active-term probe: "+key)
    if d["case"] == "equilibrium":
        for key in ("R_phi", "R_psi"):
            close(d["joint_terms"][key], [0.0]*200, 2e-12,
                  sum(norm(v) for k, v in ref.items() if not k.startswith("R_")))
    if d["case"] in ("barrier", "driving"):
        if norm(ref["phase_"+d["case"]]) == 0:
            raise ValueError("inactive source probe")
    print(f"PASS {d['case']}: term error={worst:.3e}, spatial/local Jv error={jworst:.3e}")


def compare(a, b):
    """Compare identical FV conventions, refusing FE/FV pointwise residual mixing."""
    validate(a)
    validate(b)
    if any(a[k] != b[k] for k in META):
        raise ValueError("metadata mismatch")
    for group, keys in (("states", STATE), ("joint_terms", JOINT), ("post_heat", POST)):
        for key in keys:
            scale = None
            if key.startswith("R_"):
                prefix = {"R_phi": "phase_", "R_psi": "potential_", "R_heat": "thermal_"}[key]
                scale = sum(norm(b[group][k]) for k in keys if k.startswith(prefix))
            close(a[group][key], b[group][key], scale=scale)
    aq = {(q["field"], q["h"]): q for q in a["perturbations"]}
    for q in b["perturbations"]:
        for side in ("plus", "minus"):
            for key in JOINT:
                scale = None
                if key.startswith("R_"):
                    prefix = "phase_" if key == "R_phi" else "potential_"
                    scale = sum(norm(v) for k, v in q[side].items() if k.startswith(prefix))
                close(aq[q["field"], q["h"]][side][key], q[side][key], scale=scale)


def self_test(exe, directory):
    """Run all cases and ensure altered histories, terms and imports are refused."""
    directory.mkdir(parents=True, exist_ok=True)
    exports = {}
    for case in ("equilibrium", "barrier", "driving", "coupled"):
        path = directory/(case+".json")
        subprocess.run([str(exe.resolve()), case, str(path.resolve())], check=True)
        d = json.loads(path.read_text())
        verify(d)
        compare(d, copy.deepcopy(d))
        exports[case] = d
    d = exports["coupled"]
    failures = []

    def refuses(label, mutant, fn=verify):
        try:
            fn(mutant)
        except (ValueError, KeyError, TypeError):
            failures.append(label)
        else:
            raise ValueError("negative control accepted: "+label)
    for term in ("potential_phase_history", "potential_temperature_history", "phase_driving"):
        q = copy.deepcopy(d)
        q["joint_terms"][term] = [0.0]*200
        refuses("omit_"+term, q)
    for field in ("phi_n", "T_b"):
        q = copy.deepcopy(d)
        q["states"][field] = q["states"]["phi" if field == "phi_n" else "T_a"][:]
        refuses("reset_"+field, q)
    funcs, deriv, dh = laws(d["parameters"])
    for mistake in ("trial_capacity", "new_heat_history", "lagged_theta"):
        q = copy.deepcopy(d)
        s, dt = d["states"], d["dt"]
        if mistake == "trial_capacity":
            key = "potential_capacity"
            value = [funcs["C"](s["phi"][c], s["psi"][c], s["T_a"][c])*
                     (s["psi"][c]-s["psi_n"][c])/dt for c in range(200)]
        else:
            key = "potential_temperature_history"
            value = [
                funcs["theta"](s["phi"][c],
                               s["psi_n"][c] if mistake == "lagged_theta" else s["psi"][c],
                               s["T_a"][c]) *
                ((d["post_heat"]["T_new"][c]-s["T_a"][c]) if mistake == "new_heat_history"
                 else (s["T_a"][c]-s["T_b"][c])) / dt for c in range(200)]
        q["joint_terms"][key] = value
        if mistake == "trial_capacity":
            # The coupled endpoint increment is deliberately tiny to keep
            # its latent heat physical. Its capacity drift alone can be below
            # the value tolerance. The WRONG Jacobian still has a nonzero
            # phi-column; exercise that, rather than weakening tolerances.
            for probe in q["perturbations"]:
                if probe["field"] != "phi":
                    continue
                for side, sign in (("plus", 1), ("minus", -1)):
                    probe[side][key] = [
                        funcs["C"](s["phi"][c]+sign*probe["h"]*s["direction_phi"][c],
                                   s["psi"][c], s["T_a"][c]) *
                        (s["psi"][c]-s["psi_n"][c])/dt for c in range(200)]
        refuses(mistake, q)
    for field in ("phi", "psi"):
        jac = oracle(d, *laws(d["parameters"]), field)
        for key in JOINT:
            if key.startswith("R_") or norm(jac[key]) == 0:
                continue
            q = copy.deepcopy(d)
            probe = next(p for p in q["perturbations"] if p["field"] == field)
            probe["plus"][key] = probe["minus"][key][:]
            refuses("omit_J_"+field+"_"+key, q)
    for change in ("schema", "missing", "nonfinite", "length", "metadata", "term"):
        q = copy.deepcopy(d)
        if change == "schema": q["schema"] = "bad"
        if change == "missing": del q["post_heat"]["rho_raw"]
        if change == "nonfinite": q["states"]["T_a"][0] = float("nan")
        if change == "length": q["joint_terms"]["phase_mass"].pop()
        if change == "metadata": q["dt"] *= 2
        if change == "term": q["joint_terms"]["phase_mass"][0] += 100
        refuses("compare_"+change, q, lambda x: compare(d, x))
    (directory/"results.json").write_text(json.dumps({
        "cases": list(exports), "negative_controls_refused": failures,
        "scope": "alouette FV probe plus independent symbolic/face-flux oracle; no reference execution"
    }, indent=2)+"\n")
    print("PASS negative controls:", len(failures))


def main():
    """Dispatch verification, identical-FV export comparison or end-to-end checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "compare", "self-test"))
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "self-test" and len(args.paths) == 2:
            self_test(*args.paths)
        elif args.mode == "verify" and len(args.paths) == 1:
            verify(json.loads(args.paths[0].read_text()))
        elif args.mode == "compare" and len(args.paths) == 2:
            compare(*(json.loads(p.read_text()) for p in args.paths))
            print("PASS identical-FV convention comparison (not an FE/FV equivalence claim)")
        else:
            parser.error("verify takes one path; compare/self-test take two")
    except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError) as e:
        parser.exit(1, f"FAIL: {e}\n")


if __name__ == "__main__":
    main()
