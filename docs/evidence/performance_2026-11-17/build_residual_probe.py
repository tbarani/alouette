#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file build_residual_probe.py
\brief Build isolated baseline/candidate probes without changing either tree.
\author Tommaso Barani
"""
from pathlib import Path
import hashlib
import json
import shlex
import subprocess
import sys

here = Path(__file__).resolve().parent
candidate = here.parents[2]
baseline = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=False)
files = {
    "ReferenceJointPoreOperator.h": baseline / "include/alouette/time/JointPoreOperator.h",
    "ReferenceJointPoreOperator.cxx": baseline / "src/time/JointPoreOperator.cxx",
    "reference_generated.h": baseline / "build/src/generated/pore_test6_generated.h",
}
manifest = {}
for name, source in files.items():
    text = source.read_text()
    manifest[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    text = text.replace('"alouette/time/JointPoreOperator.h"', '"ReferenceJointPoreOperator.h"')
    text = text.replace("JointPoreOperator", "ReferenceJointPoreOperator")
    text = text.replace("ReferenceReferenceJointPoreOperator", "ReferenceJointPoreOperator")
    text = text.replace('"pore_test6_generated.h"', '"reference_generated.h"')
    text = text.replace("test6_generated", "reference_test6_generated")
    (out / name).write_text(text)
database = json.loads((candidate / "build/compile_commands.json").read_text())
entry = next(x for x in database if x["file"].endswith("/JointPoreOperator.cxx"))
flags = shlex.split(entry["command"])
flags = flags[:flags.index("-o")]
flags += ["-I" + str(out)]
link = shlex.split((candidate / "build/tests/CMakeFiles/test_joint_pore.dir/link.txt").read_text())
start = link.index("-o")
dependencies = link[start+2:]
dependencies = [str((candidate / "build/tests" / x).resolve()) if x == "../src/libalouette_core.a" else x
                for x in dependencies]
for mode in ("default", "no_contract"):
    extra = [] if mode == "default" else ["-ffp-contract=off"]
    objects = []
    for label, source in (
        ("reference", out / "ReferenceJointPoreOperator.cxx"),
        ("candidate", candidate / "src/time/JointPoreOperator.cxx"),
        ("driver", here / "residual_probe.cxx"),
    ):
        obj = out / f"{label}_{mode}.o"
        subprocess.run(flags + extra + ["-c", str(source), "-o", str(obj)], check=True)
        objects.append(str(obj))
    subprocess.run([flags[0], "-fopenmp", *objects, "-o", str(out / mode), *dependencies], check=True)
(out / "source_hashes.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(out)
