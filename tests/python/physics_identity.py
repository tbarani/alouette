#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file physics_identity.py
# \brief Python and CLI compiled-declaration mismatch regression.
# \author Tommaso Barani

import json
from pathlib import Path
import subprocess
import sys

import alouette


def main():
    model = alouette.Model("spinodal_ch")
    spec = json.loads(model.physics_definition())
    fingerprint = model.physics_fingerprint()
    assert fingerprint.startswith("alouette-physics-v1:fnv1a64:")
    spec["grid"] = {"Nx": 16, "Ny": 12, "Lx": 8.0, "Ly": 6.0}
    spec["initial_condition"] = {"mean": 0.2}
    spec["notes"] = "annotations are not physics"
    assert alouette.Model("spinodal_ch", declaration=spec).physics_fingerprint() == fingerprint
    assert alouette.Model("spinodal_ch", declaration=json.dumps(spec)).physics_fingerprint() == fingerprint
    path = Path("identity_cli.json")
    path.write_text(json.dumps(spec))
    command = [sys.argv[1], "phase_field_run", "--model", str(path),
               "--steps", "0", "--out", "identity_cli_output"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert fingerprint in result.stdout
    parameters = dict(spec["parameters"], kappa=123.0)
    for key, replacement in [("parameters", parameters),
                             ("helmholtz", "phi**2"),
                             ("conserved", ["wrong_semantics"])]:
        changed = dict(spec)
        changed[key] = replacement
        try:
            alouette.Model("spinodal_ch", declaration=changed)
        except ValueError as error:
            assert "compiled physics mismatch" in str(error)
        else:
            raise AssertionError(f"Python accepted changed {key}")
        path.write_text(json.dumps(changed))
        rejected_output = Path(f"identity_rejected_output_{key}")
        command[-1] = str(rejected_output)
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        assert result.returncode != 0
        assert "compiled physics mismatch" in result.stderr, result.stderr
        assert not rejected_output.exists(), "mismatched run created output"
    print("PASS Python/CLI physics identity")


if __name__ == "__main__":
    main()
