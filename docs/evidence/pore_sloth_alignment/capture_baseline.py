# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""
\file
\brief Archive the tested pore-alignment tree and existing baseline test logs.
\author Tommaso Barani
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


def main():
    """Save source identities, toolchain details and unmodified test evidence."""
    repo = Path(__file__).resolve().parents[3]
    base = Path(__file__).resolve().parent / "baseline"
    base.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="run_", dir=base))
    env = os.environ.copy()
    env["PATH"] = str(repo / ".spack-env/view/bin") + ":" + env["PATH"]

    def capture(name, command):
        result = subprocess.run(command, cwd=repo, env=env, capture_output=True,
                                check=False)
        (out / name).write_bytes(result.stdout + result.stderr)
        return {"argv": command, "returncode": result.returncode}

    results = {}
    for name, command in (
        ("head.txt", ["git", "rev-parse", "HEAD"]),
        ("branch.txt", ["git", "branch", "--show-current"]),
        ("status.txt", ["git", "status", "--short"]),
        ("working-tree.patch", ["git", "diff", "--binary", "HEAD"]),
        ("compiler.txt", ["c++", "--version"]),
        ("cmake.txt", ["cmake", "--version"]),
        ("mpi.txt", ["mpirun", "--version"]),
        ("python.txt", ["python3", "-c",
                        "import sys,sympy; print(sys.version); print(sympy.__version__)"]),
        ("linked-libraries.txt", ["ldd", str(repo / "build/src/alouette")]),
        ("docs.log", ["./scripts/check_docs.sh"]),
        ("whitespace.log", ["git", "diff", "--check"]),
    ):
        results[name] = capture(name, command)
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=repo).split(b"\0")
    hashes = {}
    with tarfile.open(out / "sources.tar.gz", "w:gz") as archive:
        for raw in paths:
            if not raw:
                continue
            name = os.fsdecode(raw)
            if name.startswith((".worktrees/", "docs/evidence/")):
                continue
            path = repo / name
            if path.is_file():
                hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
                archive.add(path, arcname=name, recursive=False)
    (out / "source_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    logs = {}
    for name in ("w00-build.log", "w00-focused.log",
                 "w00-full-suite-20261116.log", "w00-mpi-20261116.log",
                 "w00-green-j32-20261116.log"):
        source = Path("/tmp/opencode") / name
        if source.exists():
            shutil.copy2(source, out / name)
            logs[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    shutil.copy2(repo / "build/CMakeCache.txt", out / "CMakeCache.txt")
    manifest = {
        "snapshot_timing": "After tests; not a pre-run frozen-tree capture.",
        "commands": results,
        "log_sha256": logs,
        "limitations": [
            "The older 62-test focused run overlapped source edits and rebuilds.",
            "run-ctest stopped at the serial failure; MPI was launched separately.",
            "SLOTH builds and runs are excluded by user instruction.",
            "No MGIS suite or fresh shared-library build is established by these logs.",
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
