#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file launch.py
# \brief Launch the half-x-width 25 um cold-side demonstration and record its state.
# \author Tommaso Barani
"""Launch the 50x600 um Cartesian joint-test6 run, once, with a state record.

The x extent is half the previous 100 um run; the full 25 um-diameter pore stays
centred at x=25 um (12.5 um clearance to each insulated wall). Grid spacing is
unchanged at 0.25 um, so the grid is 200x2400.
"""
from pathlib import Path
import datetime
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time

ROOT = Path("/home/tb263902/projects/alouette")
EVIDENCE = Path(__file__).resolve().parent
OUT = Path(tempfile.mkdtemp(prefix="out_pore_d25_y600_halfx_", dir=ROOT))
LOG = EVIDENCE / "logs/long_run.log"
STATE = EVIDENCE / "long_job.json"

ENV = os.environ.copy()
ENV.update(OMP_NUM_THREADS="1", OMP_PLACES="cores", OMP_PROC_BIND="close")
CMD = [
    "mpirun", "--map-by", "ppr:16:socket", "--bind-to", "core", "-np", "32",
    str(ROOT / "build/src/alouette"), "boundary_pore_run",
    "--scheme", "joint-test6",
    "--nx", "200", "--ny", "2400", "--lx", "5e-5", "--ly", "6e-4",
    "--radius", "1.25e-5", "--center-x-frac", "0.5",
    "--center-y-frac", "0.8333333333333334",
    "--rhos-tilde", "5e-6", "--steps", "10000", "--dt", "1e-8",
    "--prepare-heat", "1", "--newton-atol", "1e-16",
    "--snapshot-every", "250",
    "--checkpoint", str(OUT / "checkpoint.h5"), "--checkpoint-every", "1000",
    "--out", str(OUT),
]

report = {
    "status": "running",
    "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "argv": CMD,
    "env": {k: ENV[k] for k in ("OMP_NUM_THREADS", "OMP_PLACES", "OMP_PROC_BIND")},
    "output": str(OUT.resolve()),
    "domain_m": [5e-5, 6e-4],
    "radius_m": 1.25e-5,
    "diameter_m": 2.5e-5,
    "grid": [200, 2400],
    "center_x_frac": 0.5,
    "center_y_frac": 5 / 6,
    "wall_clearance_m": 1.25e-5,
    "target_final_time_s": 1e-4,
    "steps": 10000,
    "dt_s": 1e-8,
    "executable_sha256": hashlib.sha256((ROOT / "build/src/alouette").read_bytes()).hexdigest(),
    "scope": ("User-requested half-x-width adaptation of the 100x600 um Cartesian "
              "demonstration; full pore centred, script-density physics; "
              "no reference execution or physical validation"),
}


def save():
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(STATE)


if STATE.exists() or LOG.exists():
    raise SystemExit("Refusing to overwrite an existing half-x run record")
LOG.parent.mkdir(parents=True, exist_ok=True)
save()
(EVIDENCE / "long_command.txt").write_text(
    "OMP_NUM_THREADS=1 OMP_PLACES=cores OMP_PROC_BIND=close " + shlex.join(CMD) + "\n")

start = time.monotonic()
with LOG.open("x") as log:
    proc = subprocess.Popen(CMD, env=ENV, stdout=log, stderr=subprocess.STDOUT)
    report["launcher_pid"] = proc.pid
    save()
    rc = proc.wait()
report.update(
    status="completed" if rc == 0 else "failed_or_interrupted",
    returncode=rc,
    elapsed_s=time.monotonic() - start,
    finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
)
save()
print(json.dumps(report, indent=2))
sys.exit(rc)
