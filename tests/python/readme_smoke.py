#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file readme_smoke.py
# \brief Execute the user manual's Python quick start and check clean teardown.
# \author Tommaso Barani

from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    text = (Path(sys.argv[1]) / "docs" / "USER_MANUAL.md").read_text()
    section = text.split("## 4. Python:", 1)[1]
    snippet = section.split("```python\n", 1)[1].split("```", 1)[0]
    with tempfile.TemporaryDirectory(prefix="readme_smoke_", dir=".") as scratch:
        result = subprocess.run([sys.executable, "-c", snippet], cwd=scratch,
                                capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stderr
        assert "finalize() was skipped" not in result.stderr
        assert (Path(scratch) / "out_py_ch/spinodal.pvd").exists()
    print("PASS user manual Python quick start and clean finalize")


if __name__ == "__main__":
    main()
