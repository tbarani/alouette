#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file build_provenance.py
# \brief Build-stamp Git-unavailable fallback and timestamp stability regression.
# \author Tommaso Barani

import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(sys.argv[1]).resolve()
    scratch = Path("build_provenance_fixture").resolve()
    scratch.mkdir(exist_ok=True)
    replacements = {
        "PROJECT_VERSION": "test-version",
        "CMAKE_CXX_COMPILER_ID": "test-compiler",
        "CMAKE_CXX_COMPILER_VERSION": "test-compiler-version",
        "CMAKE_VERSION": "test-cmake",
        "Kokkos_VERSION": "", "Heffte_VERSION": "", "HDF5_VERSION": "",
        "ALOUETTE_WITH_MGIS": "OFF", "ALOUETTE_BUILD_PYTHON": "OFF",
        "PROJECT_SOURCE_DIR": root.as_posix(),
        "CMAKE_CURRENT_BINARY_DIR": scratch.as_posix(),
    }
    script = (root / "cmake/BuildStamp.cmake.in").read_text()
    for key, value in replacements.items():
        script = script.replace("@" + key + "@", value)
    path = scratch / "stamp_fixture.cmake"
    path.write_text(script)
    env = dict(os.environ, PATH="")  # Git deliberately unavailable, CMake is absolute.
    command = [str(Path(sys.argv[2]).resolve()), "-P", str(path)]
    subprocess.run(command, env=env, check=True, timeout=30)
    stamp = scratch / "provenance/BuildStamp.h"
    text = stamp.read_text()
    assert 'revision = R"stamp(unknown)stamp"' in text
    assert "git_available = false" in text
    assert 'heffte_version = R"stamp(unknown)stamp"' in text
    assert "mgis = false" in text and "python = false" in text
    timestamp = stamp.stat().st_mtime_ns
    subprocess.run(command, env=env, check=True, timeout=30)
    assert stamp.read_text() == text
    assert stamp.stat().st_mtime_ns == timestamp, "unchanged stamp triggers recompilation"
    print("PASS unavailable-Git provenance fallback and stable header timestamp")


if __name__ == "__main__":
    main()
