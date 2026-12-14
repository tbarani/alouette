#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""
\file examples_smoke.py
\brief The rot alarm for the Python mirrors of the C++ examples.
\author Tommaso Barani

WHY THIS EXISTS. The C++ examples cannot rot against the library because
they are BUILD targets -- a broken API call fails the build. The Python
mirrors have no build step, so they can rot silently (an import error, a
renamed method, a changed convention) until someone runs one by hand.
This check runs every `examples/*/*.py` with a tiny step override and
checks the EXIT CODE only.

What it is NOT: a physics check, and not a substitute for the mirrors
being correct. Mirrors print; the checked equivalents of their workflows
live in `tests/python/m8.*`. This one asserts "the script still runs",
which is exactly the property a build target gives the C++ side for
free.

Usage: examples_smoke.py <repo_root>  (ctest passes CMAKE_SOURCE_DIR).

Each mirror runs with its CWD in a fresh per-mirror scratch dir under the
ctest working directory (build/tests/examples_smoke_scratch/), NOT in the
repo root: mirrors write their out_* dirs relative to the CWD, and running
them from the repo root littered it with out_* on every suite run. The
scratch dir carries symlinks to the repo's `free_energies/` and `examples/`
because a few mirrors read declarations by repo-relative path (09 reads
free_energies/kks_two_phase.json, 10 reads its own declaration under
examples/); the 05 mirror resolves via __file__ and needs neither.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Tiny step override: mirrors accept argv[1] as a step count; scripts that
# do not use it must ignore it (documented in docs/HANDOVER_M8.md section 11).
SMOKE_STEPS = "5"

# Scratch root for the mirrors' CWDs, relative to the ctest working directory
# (build/tests). Everything under build/ is gitignored.
SCRATCH = Path("examples_smoke_scratch")


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: examples_smoke.py <repo_root>")
        return 2
    repo_root = Path(sys.argv[1]).resolve()
    mirrors = sorted((repo_root / "examples").glob("*/*.py"))
    if not mirrors:
        print("FAIL: no Python mirrors found under examples/*/")
        return 1

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"

    # Fresh scratch: one CWD per mirror under the ctest working directory.
    # Each CWD gets symlinks to the repo's `free_energies/` and `examples/`
    # because a few mirrors read declarations by repo-relative path (09 reads
    # free_energies/kks_two_phase.json, 10 reads its own declaration under
    # examples/); the 05 mirror resolves via __file__ and needs neither. The
    # mirror's out_* lands in its own scratch CWD, never in the repo root.
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    SCRATCH.mkdir(parents=True)

    failures = []
    for script in mirrors:
        rel = script.relative_to(repo_root)
        cwd = SCRATCH / script.parent.name
        cwd.mkdir()
        os.symlink(repo_root / "free_energies", cwd / "free_energies")
        os.symlink(repo_root / "examples", cwd / "examples")
        try:
            proc = subprocess.run(
                [sys.executable, str(script), SMOKE_STEPS],
                cwd=str(cwd),
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            print(f"  {str(rel):<62} TIMEOUT")
            failures.append((rel, "timeout"))
            continue
        ok = proc.returncode == 0
        print(f"  {str(rel):<62} {'ok' if ok else 'FAIL'} (rc={proc.returncode})")
        if not ok:
            failures.append((rel, proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "no stderr"))

    if failures:
        print("\nFAILURES:")
        for rel, why in failures:
            print(f"  {rel}: {why}")
        print("FAIL: examples.python_smoke")
        return 1
    print(f"PASS: examples.python_smoke ({len(mirrors)} mirrors ran)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
