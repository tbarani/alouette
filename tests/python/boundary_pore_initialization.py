# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file boundary_pore_initialization.py
\brief Check W06 stage ordering, fixed phase, checkpoint resume and reference refusal.
\author Tommaso Barani
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


def fields(directory, label, step=0):
    frame = ET.parse(directory / f"{label}_{step:06d}.vti")
    return {a.attrib["Name"]: a.text.split() for a in frame.findall(".//DataArray")}


def main():
    exe = sys.argv[1]
    with tempfile.TemporaryDirectory(prefix="alouette_bc_initialization_") as tmp:
        root = Path(tmp)
        ckpt = root / "accepted.h5"
        common = [exe, "boundary_pore_run", "--nx", "12", "--ny", "16",
                  "--scheme", "joint-test6", "--dt", "1e-9",
                  "--initialization-frames", "1", "--snapshot-every", "1"]

        def run(name, *args, steps=0, expected=0):
            out = root / name
            result = subprocess.run(common + ["--steps", str(steps), "--out", str(out), *args],
                                    capture_output=True, text=True, timeout=45)
            assert result.returncode == expected, (result.stdout, result.stderr)
            if expected:
                return out, result.stderr
            return out, json.loads((out / "initialization.json").read_text())

        analytic, report = run("analytic")
        assert report["mode"] == "analytic" and report["steady_heat"] is None
        assert [s["name"] for s in report["stages"]] == ["analytic_ic"]
        assert fields(analytic, "analytic_ic")["phi"] == fields(analytic, "pore_bc")["phi"]

        prepared, report = run("prepared", "--prepare-heat", "1", "--checkpoint", str(ckpt), steps=1)
        assert report["mode"] == "analytic+steady-heat"
        assert report["time"] == 0 and report["phase_iterations"] == 0
        stages = report["stages"]
        order = ["analytic_ic", "after_steady_heat", "after_potential_update"]
        assert [s["name"] for s in stages] == order
        assert stages[0]["thresholded_area"] > 0
        assert all(s["thresholded_area"] == stages[0]["thresholded_area"] for s in stages)
        assert stages[0]["max_psi_departure"] == stages[2]["max_psi_departure"] == 0
        assert stages[1]["max_psi_departure"] > 0
        assert report["steady_heat"]["iterations"] > 0
        before, heated, updated = [fields(prepared, name) for name in order]
        assert before["phi"] == heated["phi"] == updated["phi"]
        assert before["T"] != heated["T"] == updated["T"]
        assert before["psi"] == heated["psi"] != updated["psi"]
        assert all(fields(prepared, "pore_bc")[k] == updated[k] for k in updated)

        restarted, report = run("restart", "--restart", str(ckpt), "--prepare-heat", "1")
        assert report["mode"] == "restart" and report["time"] == 1e-9
        assert report["stages"] == [] and report["steady_heat"] is None
        assert not any((restarted / f"{name}_000000.vti").exists() for name in order)
        assert fields(restarted, "pore_bc") == fields(prepared, "pore_bc", 1)

        continued, _ = run("continued", "--restart", str(ckpt), steps=1)
        uninterrupted, _ = run("uninterrupted", "--prepare-heat", "1", steps=2)
        # The second step also consumes the retained temperature history.
        assert fields(continued, "pore_bc", 1) == fields(uninterrupted, "pore_bc", 2)

        refused, stderr = run("refused", "--initialization", "test5-precalc", expected=2)
        assert "test5-precalc is unavailable pending the W01 reference fixture" in stderr
        assert not refused.exists()


if __name__ == "__main__":
    main()
