#!/usr/bin/env python3
"""Confirmation round for P4: re-run the named triage rows and the
sub-second rows with >10% median deltas, same alternating protocol."""
import csv
import importlib.util
import os
import shutil
import subprocess

VOL2 = "/tmp/opencode/p4_2026-11-10/confirm"
spec = importlib.util.spec_from_file_location(
    "h", "/tmp/opencode/p4_2026-11-10/harness.py")
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
h.VOL = VOL2
h.RUNS = os.path.join(VOL2, "runs")
h.LOGS = os.path.join(VOL2, "logs")
h.TIME = os.path.join(VOL2, "time")

WANT = ["T1_fft_roundtrip", "W5a_checkpoint", "W2a_m4_anderson",
        "W2b_thermal_np4", "W3c_mechanics_np4",
        "W5b_np1_none", "W5b_np4_fresh"]
steps = []
for g in h.GROUPS:
    for st in g["steps"]:
        if st["name"] in WANT:
            steps.append(st)
missing = [w for w in WANT if w not in [s["name"] for s in steps]]
if missing:
    raise SystemExit("missing steps: " + str(missing))

os.makedirs(h.RUNS, exist_ok=True)
os.makedirs(h.LOGS, exist_ok=True)
os.makedirs(h.TIME, exist_ok=True)
for f in ("samples.csv", "run_meta.csv", "checkpoint_files.csv"):
    p = os.path.join(VOL2, f)
    if os.path.exists(p):
        os.remove(p)
with open(os.path.join(VOL2, "samples.csv"), "w", newline="") as f:
    csv.writer(f).writerow(h.ROWS)
with open(os.path.join(VOL2, "run_meta.csv"), "w", newline="") as f:
    csv.writer(f).writerow(["row", "build", "sample", "np", "omp",
                            "launcher_rss_kB", "command", "cwd"])
with open(os.path.join(VOL2, "checkpoint_files.csv"), "w", newline="") as f:
    csv.writer(f).writerow(["row", "build", "sample", "path", "bytes", "exit"])

h.precheck(os.path.join(VOL2, "batch_state.log"))
fails = 0
runs = 0
for build in ("C", "B"):  # alternate the warm-up order vs the main round
    run = os.path.join(h.RUNS, "R1", build, "warmup")
    if os.path.isdir(run):
        shutil.rmtree(run)
    for st in steps:
        runs += 1
        if st["name"].startswith("W5b"):
            subprocess.run(["sync"], check=False)
        fails += h.run_one("R1", st, build, 0, 0, run, run) != 0
for sample in range(1, 6):
    order = ["B", "C"] if sample % 2 == 1 else ["C", "B"]
    for oi, build in enumerate(order, start=1):
        run = os.path.join(h.RUNS, "R1", build, "s" + str(sample))
        if os.path.isdir(run):
            shutil.rmtree(run)
        for st in steps:
            runs += 1
            if st["name"].startswith("W5b"):
                subprocess.run(["sync"], check=False)
            fails += h.run_one("R1", st, build, sample, oi, run, run) != 0
print(f"confirmation done runs={runs} failures={fails}")
