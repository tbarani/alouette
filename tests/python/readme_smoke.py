#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file readme_smoke.py
# \brief Execute the README Python quick start, including clean runtime teardown.
# \author Tommaso Barani

from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    text = (Path(sys.argv[1]) / "README.md").read_text()
    section = text.split("## Python interface", 1)[1]
    snippet = section.split("```python\n", 1)[1].split("```", 1)[0]
    with tempfile.TemporaryDirectory(prefix="readme_smoke_", dir=".") as scratch:
        result = subprocess.run([sys.executable, "-c", snippet], cwd=scratch,
                                capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stderr
        assert "finalize() was skipped" not in result.stderr
        assert (Path(scratch) / "out_py/run.pvd").exists()
    print("PASS README Python quick start and clean finalize")


if __name__ == "__main__":
    main()
