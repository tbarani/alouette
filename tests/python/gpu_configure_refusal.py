# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""!
\file gpu_configure_refusal.py
\brief Check unsupported GPU/MGIS configuration refuses before package discovery.
\author Tommaso Barani
"""

import pathlib
import subprocess
import sys
import tempfile


def main():
    """Check the diagnostic and absence of dependency discovery."""
    cmake, source, scratch = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="gpu_configure_", dir=scratch) as build:
        result = subprocess.run(
            [
                cmake, "-S", source, "-B", build,
                "-DALOUETTE_WITH_GPU=ON",
                "-DALOUETTE_WITH_MGIS=ON",
                "-DCMAKE_DISABLE_FIND_PACKAGE_Kokkos=TRUE",
                "-DCMAKE_DISABLE_FIND_PACKAGE_MFrontGenericInterface=TRUE",
            ],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            timeout=90,
        )
        print(result.stdout)
        assert result.returncode != 0, "unsupported configuration succeeded"
        assert "CUDA/MGIS integration" in result.stdout, "missing integration refusal"
        assert "find_package for module" not in result.stdout, "discovered dependencies first"
        cache = pathlib.Path(build, "CMakeCache.txt").read_text()
        assert "Kokkos_DIR:" not in cache, "Kokkos discovery preceded refusal"
    print("PASS unsupported GPU/MGIS configuration refuses before discovery")


if __name__ == "__main__":
    main()
