#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file cli_contract.py
# \brief All-command usage, strict values, no-side-effect refusals and README smoke.
# \author Tommaso Barani

import json
from pathlib import Path
import subprocess
import sys
import tempfile


def execute(*args):
    return subprocess.run([sys.argv[1], *args], capture_output=True, text=True, timeout=30)


def main():
    periodic_commands = ["phase_field_run", "fission_gas_run"]
    all_commands = [*periodic_commands]
    for prefix in [[], *[[command] for command in all_commands]]:
        for option in ["--help", "-h", "--version"]:
            result = execute(*prefix, option)
            assert result.returncode == 0, result.stderr
            assert result.stdout and not result.stderr, (prefix, option, result.stderr)
            assert ("revision" if option == "--version" else "usage:") in result.stdout
    for command in all_commands:
        for option in ["--help", "-h"]:
            result = execute(command, "--steps", "1", option)
            assert result.returncode == 0, result.stderr
            assert result.stdout and not result.stderr, (command, option, result.stderr)
            assert f"usage: alouette {command}" in result.stdout
        result = execute(command, "--help")
        assert "--format ascii|binary|hdf5" in result.stdout, result.stdout
    assert execute().returncode == 0
    assert execute("--steps", "0").returncode == 2
    assert execute("unknown").returncode == 2
    assert execute("--version", "--typo").returncode == 2

    with tempfile.TemporaryDirectory(prefix="strict_cli_", dir=".") as scratch:
        base = Path(scratch)
        for command in periodic_commands:
            input_flag = "--model" if command == "phase_field_run" else "--params"
            out = base / command
            prefix = [command, input_flag, str(base / "nonexistent.json"), "--out", str(out)]
            flags = ["--steps", "--snapshot-every", "--checkpoint-every"]
            if command == "phase_field_run":
                flags.append("--seed")
            for flag in flags:
                for bad in ["junk", "12tail", "-1", "1.5", "999999999999999999999999", ""]:
                    result = execute(*prefix, flag, bad)
                    assert result.returncode == 2 and flag in result.stderr, (command, flag, bad, result)
                    assert not out.exists(), "invalid arguments created output"
                result = execute(*prefix, flag)
                assert result.returncode == 2 and "missing value" in result.stderr
            for bad in ["abc", "0", "-1", "nan", "inf", "1e309", "1e-999", "0.01tail", " 0.01"]:
                result = execute(*prefix, "--dt", bad)
                assert result.returncode == 2 and "--dt" in result.stderr, (command, bad, result)
                assert not out.exists()
            for bad in ["", "ASCII", "vti", "binary ", "hdf5-xdmf"]:
                result = execute(*prefix, "--format", bad)
                assert result.returncode == 2, (command, bad, result)
                assert "unknown --format value" in result.stderr, (command, bad, result.stderr)
                assert not out.exists(), "invalid format created output"
            for args in [("--format",), ("--format", "--steps", "0")]:
                result = execute(*prefix, *args)
                assert result.returncode == 2, (command, args, result)
                assert "missing value" in result.stderr and "--format" in result.stderr, result.stderr
                assert not out.exists(), "missing format value created output"
            result = execute(command, input_flag, "--out", str(out))
            assert result.returncode == 2 and "missing value" in result.stderr
            assert not out.exists()

        root = Path(sys.argv[2])
        generic = json.loads((root / "free_energies/spinodal_ch.json").read_text())
        bad_grid = dict(generic)
        bad_grid["grid"] = {"Nx": 16, "nx": 16}
        bad_grid_path = base / "bad_grid.json"
        bad_grid_path.write_text(json.dumps(bad_grid))
        bad_grid_out = base / "bad_grid_out"
        result = execute("phase_field_run", "--model", str(bad_grid_path),
                         "--steps", "0", "--dt", "1e-3",
                         "--snapshot-every", "0", "--out", str(bad_grid_out))
        assert result.returncode == 2 and "unknown key" in result.stderr, result
        assert not bad_grid_out.exists(), "invalid grid key created output"

        generic["grid"] = {"Nx": 16, "Ny": 12, "Lx": 8.0, "Ly": 6.0}
        specs = [generic, {
            "grid": {"Nx": 16, "Ny": 12, "Lx": 8e-7, "Ly": 6e-7},
            "params": {}, "output": {},
            "initial_condition": {"kind": "uniform", "values": [0, 1, 0, .1, .1]}}]
        for command, spec in zip(periodic_commands, specs):
            path = base / (command + ".json")
            path.write_text(json.dumps(spec))
            flag = "--model" if command == "phase_field_run" else "--params"
            out = base / (command + "_valid")
            result = execute(command, flag, str(path), "--steps", "0", "--dt", "1e-3",
                             "--snapshot-every", "0", "--out", str(out))
            assert result.returncode == 0, result.stderr
            manifest = json.loads((out / "run_manifest.json").read_text())
            assert manifest["integration"]["dt"] == 0.001
            assert manifest["driver"]["completed_steps"] == 0
            assert manifest["driver"]["output_format"] == "ascii"
            label = "spinodal_ch" if command == "phase_field_run" else "fission_gas"
            for token in ["ascii", "binary", "hdf5"]:
                format_out = base / f"{command}_{token}"
                result = execute(command, flag, str(path), "--steps", "0", "--dt", "1e-3",
                                 "--snapshot-every", "0", "--format", token,
                                 "--out", str(format_out))
                assert result.returncode == 0, (command, token, result.stderr)
                manifest = json.loads((format_out / "run_manifest.json").read_text())
                assert manifest["driver"]["output_format"] == token
                suffix = "xmf" if token == "hdf5" else "pvd"
                assert (format_out / f"{label}.{suffix}").is_file(), (command, token)
    print("PASS all-command strict CLI and informational options")


if __name__ == "__main__":
    main()
