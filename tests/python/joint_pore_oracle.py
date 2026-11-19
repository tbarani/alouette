#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""
\file
\brief Compare the production test6 SI residual and Jacobian with the W03 oracle.
\author Tommaso Barani
"""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import sympy as sp

root = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("oracle", root / "scripts/compare_pore_sloth_step.py")
oracle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracle)
source = root / "docs/evidence/pore_sloth_alignment/w03_step/coupled.json"
output = Path(sys.argv[2])
mode = "export_cuda" if "--cuda" in sys.argv[3:] else "export"
subprocess.run([sys.argv[1], mode, str(source), str(output)], check=True)
data = json.loads(source.read_text())
production = json.loads(output.read_text())
funcs, deriv, dh = oracle.laws(data["parameters"])
for field, key in ((None, "residual"), ("phi", "phi"), ("psi", "psi")):
    ref = oracle.oracle(data, funcs, deriv, dh, field)
    for eq, prefix, offset in (("R_phi", "phase_", 0), ("R_psi", "potential_", 200)):
        scale = sum(oracle.norm(v) for k, v in ref.items() if k.startswith(prefix))
        error = oracle.close(production[key][offset:offset+200], ref[eq], 2e-8, scale)
        print(f"PASS production {field or 'residual'} {eq}: {error:.3e}")

# High precision independently exposes 1-h(phi) cancellation near pure solid.
rv = sp.exp(sp.Rational("32.5081")-sp.Rational(617000)/(sp.Rational("8.314462618")*2000))/(sp.Rational("8.314462618")*2000)
for sample in production["near_solid"]:
    f = min(sp.Integer(1), max(sp.Integer(0), sp.Rational(sample["phi"])))
    h = f**3*(6*f*f-15*f+10)
    mobility = sp.Rational("1e-3")*rv/sp.Rational("8.314462618")*(1-h)
    capacity = rv/sp.Rational("8.314462618")*(1-h+h/10000)
    dm = -sp.Rational("1e-3")*rv/sp.Rational("8.314462618")*30*f*f*(1-f)**2
    for key, ref in (("m", mobility), ("C", capacity), ("m_f", dm)):
        oracle.close([sample[key]], [float(ref.evalf(80))], 5e-13)
print("PASS generated mobility/capacity/derivative vs 80-digit oracle at pure-phase limits")
