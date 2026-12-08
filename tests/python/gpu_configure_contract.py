# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""!
\file gpu_configure_contract.py
\brief Check configure wrapper argument handling without installing Spack.
\author Tommaso Barani
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    """Exercise the production wrapper with controlled environment and CMake stubs."""
    source, scratch = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory(prefix="configure_contract_", dir=scratch) as tmp:
        root = Path(tmp)
        repo = root / "source tree"
        repo.mkdir()
        script = repo / "configureAlouette.sh"
        shutil.copy2(source / script.name, script)
        record = root / "cmake.json"
        (repo / "envAlouette.sh").write_text(
            'export CONFIGURE_TEST_BUILD="$1"\n'
            'cmake() { "$CONFIGURE_TEST_PYTHON" "$CONFIGURE_TEST_RECORDER" "$@"; }\n'
        )
        recorder = root / "recorder.py"
        recorder.write_text(
            "import json, os, pathlib, sys\n"
            "pathlib.Path(os.environ['CONFIGURE_TEST_RECORD']).write_text("
            "json.dumps([os.environ['CONFIGURE_TEST_BUILD'], sys.argv[1:]]))\n"
        )
        wrapper = repo / ".spack-env/view/bin/nvcc_wrapper"
        wrapper.parent.mkdir(parents=True)
        wrapper.touch(mode=0o755)
        env = dict(os.environ, CONFIGURE_TEST_PYTHON=sys.executable,
                   CONFIGURE_TEST_RECORD=str(record), CONFIGURE_TEST_RECORDER=str(recorder))
        for key in ("ALOUETTE_BUILD_DIR", "ALOUETTE_BUILD_TYPE"):
            env.pop(key, None)

        def run(*args, code=0, text=None, build_env=None):
            record.unlink(missing_ok=True)
            result = subprocess.run(
                [str(script), *args], cwd=root,
                env=env if build_env is None else dict(env, ALOUETTE_BUILD_DIR=build_env),
                capture_output=True, text=True, timeout=10,
            )
            assert result.returncode == code, result.stdout + result.stderr
            if text:
                assert text in result.stdout + result.stderr, result.stdout + result.stderr
            if code or args == ("--help",):
                assert not record.exists(), "unexpected CMake invocation"
                return None
            build, cmake_args = json.loads(record.read_text())
            assert cmake_args[cmake_args.index("-B") + 1] == build
            return Path(build), cmake_args

        run("--help", text="Usage:")
        run("--gup", code=2, text="unknown option")
        run("one", "two", code=2, text="one nonempty build directory")
        run("--gpu", "--mgis", code=2, text="separate build trees")
        run("--", "-D", "CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/c++",
            code=2, text="cannot forward")
        host, args = run()
        assert host == repo / "build"
        assert "-DALOUETTE_BUILD_PYTHON=ON" in args
        gpu, args = run("--gpu")
        assert gpu == repo / "build-gpu"
        assert f"-DCMAKE_CXX_COMPILER={wrapper}" in args
        assert run("--gpu", build_env="from env")[0] == repo / "from env"
        assert run("build", "--gpu", build_env="from env")[0] == repo / "build"
        assert run("--gpu", "build", build_env="from env")[0] == repo / "build"
        absolute = root / "absolute output"
        build, args = run(str(absolute), "--no-python", "--", "-DOTHER=a b",
                          "-DALOUETTE_BUILD_PYTHON=ON")
        assert build == absolute and "-DOTHER=a b" in args
        assert args.index("-DALOUETTE_BUILD_PYTHON=ON") < args.index("-DALOUETTE_BUILD_PYTHON=OFF")
        build, args = run(str(absolute), "--", "-DALOUETTE_BUILD_PYTHON=OFF")
        assert build == absolute
        assert args.index("-DALOUETTE_BUILD_PYTHON=ON") < args.index("-DALOUETTE_BUILD_PYTHON=OFF")
        absolute.mkdir()
        cache = absolute / "CMakeCache.txt"
        original = "CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/c++\n"
        cache.write_text(original)
        run(str(absolute), "--gpu", code=2, text="choose a fresh GPU build directory")
        assert cache.read_text() == original
        gpu_cached = f"CMAKE_CXX_COMPILER:FILEPATH={wrapper}\n"
        cache.write_text(gpu_cached)
        run(str(absolute), code=2, text="choose a fresh host build directory")
        assert cache.read_text() == gpu_cached
        assert run(str(absolute), "--gpu")[0] == absolute
    print("PASS configure wrapper contract")


if __name__ == "__main__":
    main()
