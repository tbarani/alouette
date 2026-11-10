#!/usr/bin/env python3
"""P4 2026-11-10 measurement harness (volatile; archived to the evidence dir).

Runs the frozen workload matrix sequentially, never concurrently, with
/usr/bin/time -v wall/RSS capture, one warm-up per row/config/build and five
measured samples under an alternating baseline/candidate order.

Launched from a shell that has sourced the native envAlouette environment and
exported OMP_NUM_THREADS=1.
"""
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime

ROOT_B = "/tmp/opencode/alouette-baseline-8903118"
ROOT_C = "/home/tommy/projects/alouette"
VOL = "/tmp/opencode/p4_2026-11-10"
EVID = os.path.join(ROOT_C, "docs/evidence/audit_2026-11-09/p4")
MPIRUN = "mpirun"
SAMPLES = 5
RUNS = os.path.join(VOL, "runs")
LOGS = os.path.join(VOL, "logs")
TIME = os.path.join(VOL, "time")

ROWS = [
    "row", "config", "build", "sample", "order_index", "wall_s",
    "rss_kB_per_rank", "sum_rss_kB", "exit",
]


def step(name, np, args, cwd="{run}", omp=1, proc_bind=None, needs=None):
    return {"name": name, "np": np, "args": args, "cwd": cwd, "omp": omp,
            "proc_bind": proc_bind, "needs": needs}


def group(name, builds, steps):
    return {"name": name, "builds": builds, "steps": steps}


GROUPS = [
    group("W1a", ["B", "C"], [
        step("W1a_tcv_np1", 1, ["{root}/build/tests/test_collective_validation"]),
        step("W1a_tcv_np2", 2, ["{root}/build/tests/test_collective_validation"]),
    ]),
    group("W1b", ["C"], [
        step("W1b_iterate_mean", 1,
             ["{root}/build/tests/test_m4_iterate_guards", "mean"]),
        step("W1b_iterate_curl", 1,
             ["{root}/build/tests/test_m4_iterate_guards", "curl"]),
    ]),
    group("W1c", ["B", "C"], [
        step("W1c_np1", 1,
             ["{root}/build/tests/test_m4_rank_invariance", "{run}/anchor",
              "--anchor"], cwd="{run}/anchor_cwd"),
        step("W1c_np2", 2,
             ["{root}/build/tests/test_m4_rank_invariance", "{run}/anchor"],
             cwd="{run}/np2_cwd"),
        step("W1c_np4", 4,
             ["{root}/build/tests/test_m4_rank_invariance", "{run}/anchor"],
             cwd="{run}/np4_cwd"),
    ]),
    group("W1d", ["C"], [
        step("W1d_mechanics_nan", 2,
             ["{root}/build/tests/test_collective_validation",
              "mechanics_nan_coordinated"]),
        step("W1d_mechanics_property", 2,
             ["{root}/build/tests/test_collective_validation",
              "mechanics_property_coordinated"]),
        step("W1d_output_provider_throw", 2,
             ["{root}/build/tests/test_collective_validation",
              "output_provider_throw"]),
        step("W1d_lambda_nan_mpi", 2,
             ["{root}/build/tests/test_m4_lambda_refusals", "nan-mpi"]),
    ]),
    group("W2a", ["B", "C"], [
        step("W2a_m4_contrast_1e4", 1,
             ["{root}/build/tests/test_m4_contrast_1e4"]),
        step("W2a_m4_laminate_2d", 1,
             ["{root}/build/tests/test_m4_laminate_2d"]),
        step("W2a_m4_anderson", 1,
             ["{root}/build/tests/test_m4_anderson"]),
    ]),
    group("W2b", ["B", "C"], [
        step("W2b_thermal_np1", 1,
             ["{root}/build/examples/thermal_cell", "{run}/out_np1"]),
        step("W2b_thermal_np2", 2,
             ["{root}/build/examples/thermal_cell", "{run}/out_np2"],
             cwd="{run}/cwd_np2"),
        step("W2b_thermal_np4", 4,
             ["{root}/build/examples/thermal_cell", "{run}/out_np4"],
             cwd="{run}/cwd_np4"),
    ]),
    group("W3a", ["B", "C"], [
        step("W3a_m5_bounds_contrast", 1,
             ["{root}/build/tests/test_m5_bounds", "contrast"]),
        step("W3a_m5_laminate_exact", 1,
             ["{root}/build/tests/test_m5_laminate", "exact"]),
        step("W3a_m5_laminate_teeth", 1,
             ["{root}/build/tests/test_m5_laminate", "teeth"]),
    ]),
    group("W3b", ["C"], [
        step("W3b_m5_mean_stress_consistent", 1,
             ["{root}/build/tests/test_m5_mean_stress_consistent"]),
        step("W3b_m5_iterate_guards", 1,
             ["{root}/build/tests/test_m5_iterate_guards"]),
    ]),
    group("W3c", ["B", "C"], [
        step("W3c_mechanics_np1", 1,
             ["{root}/build/examples/mechanics_cell"]),
        step("W3c_mechanics_np2", 2,
             ["{root}/build/examples/mechanics_cell"], cwd="{run}/cwd_np2"),
        step("W3c_mechanics_np4", 4,
             ["{root}/build/examples/mechanics_cell"], cwd="{run}/cwd_np4"),
    ]),
    group("W4", ["B", "C"], [
        step("W4_pf256_np1", 1, [
            "{root}/build/src/alouette", "phase_field_run",
            "--model", "{evid}/model_pf_256.json", "--steps", "1000",
            "--dt", "0.05", "--snapshot-every", "1000000", "--seed", "12345",
            "--fft", "r2c", "--out", "{run}/out"]),
        step("W4_pf256_np2", 2, [
            "{root}/build/src/alouette", "phase_field_run",
            "--model", "{evid}/model_pf_256.json", "--steps", "1000",
            "--dt", "0.05", "--snapshot-every", "1000000", "--seed", "12345",
            "--fft", "r2c", "--out", "{run}/out"], cwd="{run}/cwd"),
        step("W4_pf256_np4", 4, [
            "{root}/build/src/alouette", "phase_field_run",
            "--model", "{evid}/model_pf_256.json", "--steps", "1000",
            "--dt", "0.05", "--snapshot-every", "1000000", "--seed", "12345",
            "--fft", "r2c", "--out", "{run}/out"], cwd="{run}/cwd"),
    ]),
    group("W4b", ["B", "C"], [
        step("W4b_r2c_np1_omp4", 1, [
            "{root}/build/src/alouette", "phase_field_run",
            "--model", "{evid}/model_pf_256.json", "--steps", "1000",
            "--dt", "0.05", "--snapshot-every", "1000000", "--seed", "12345",
            "--fft", "r2c", "--out", "{run}/out_r2c"], omp=4,
            proc_bind="false"),
        step("W4b_c2c_np1_omp4", 1, [
            "{root}/build/src/alouette", "phase_field_run",
            "--model", "{evid}/model_pf_256.json", "--steps", "1000",
            "--dt", "0.05", "--snapshot-every", "1000000", "--seed", "12345",
            "--fft", "c2c", "--out", "{run}/out_c2c"], omp=4,
            proc_bind="false"),
    ]),
    group("W5a", ["B", "C"], [
        step("W5a_checkpoint", 1, ["{root}/build/tests/test_checkpoint"]),
    ]),
]


def w5b_steps():
    steps = []
    base = ["{root}/build/src/alouette", "phase_field_run", "--model",
            "{root_c}/free_energies/spinodal_ch.json", "--steps", "200",
            "--dt", "0.05", "--snapshot-every", "1000000", "--seed", "12345",
            "--fft", "r2c"]
    for np in (1, 2, 4):
        for variant in ("none", "warm", "fresh"):
            args = base + ["--out", "{run}/out_" + variant + "_np" + str(np)]
            if variant != "none":
                ck = "{w5warm}" if variant == "warm" else "{run}/ck_s{sample}.h5"
                args = args + ["--checkpoint", ck, "--checkpoint-every", "50"]
            steps.append(step("W5b_np" + str(np) + "_" + variant, np, args,
                              cwd="{run}/cwd_" + variant + "_np" + str(np)))
    return steps


GROUPS.append(group("W5b", ["B", "C"], w5b_steps()))

# Triage group: fft.roundtrip controlled 5-sample comparison, plus a CLI
# --steps 0 launch-floor run (the preliminary +32.4% is sub-second).
GROUPS.append(group("T1", ["B", "C"], [
    step("T1_fft_roundtrip", 1, ["{root}/build/tests/test_fft_roundtrip"]),
    step("T1_cli_steps0", 1, [
        "{root}/build/src/alouette", "phase_field_run",
        "--model", "{evid}/model_pf_256.json", "--steps", "0",
        "--dt", "0.05", "--snapshot-every", "1000000", "--seed", "12345",
        "--fft", "r2c", "--out", "{run}/out"]),
]))


def now():
    return datetime.now().isoformat(timespec="seconds")


def precheck(path):
    ps = subprocess.run(
        ["ps", "-eo", "pid,comm,args"], capture_output=True, text=True,
        check=False).stdout.splitlines()
    bad = [line for line in ps[1:]
           if line.split()[1] in ("mpirun", "mpiexec", "ctest", "cmake",
                                  "make", "gmake")]
    up = subprocess.run(["uptime"], capture_output=True, text=True,
                        check=False).stdout.strip()
    with open(path, "a") as f:
        f.write(now() + " " + up + "\n")
        if bad:
            f.write("COMPETING:\n" + "\n".join(bad) + "\n")
    if bad:
        raise SystemExit("competing build/test process present: " + str(bad))


def parse_time(path):
    elapsed = None
    rss = None
    if not os.path.exists(path):
        return elapsed, rss
    with open(path, errors="replace") as f:
        for line in f:
            if "Elapsed (wall clock)" in line:
                val = line.split("):", 1)[1].strip()
                parts = val.split(":")
                try:
                    if len(parts) == 3:
                        elapsed = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
                    elif len(parts) == 2:
                        elapsed = int(parts[0]) * 60 + float(parts[1])
                    else:
                        elapsed = float(parts[0])
                except ValueError:
                    pass
            if "Maximum resident set size" in line:
                try:
                    rss = int(line.split(":", 1)[1].strip())
                except ValueError:
                    pass
    return elapsed, rss


def expand(text, root, run, sample):
    return (text.replace("{root}", root)
                .replace("{root_c}", ROOT_C)
                .replace("{evid}", EVID)
                .replace("{run}", run)
                .replace("{sample}", str(sample)))


def run_one(gname, st, build, sample, order_index, run, sample_dir):
    root = ROOT_C if build == "C" else ROOT_B
    np = st["np"]
    tag = f"{st['name']}__{build}__s{sample}"
    log = os.path.join(LOGS, tag + ".log")
    tfile = os.path.join(TIME, tag + ".time")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    os.makedirs(os.path.dirname(tfile), exist_ok=True)
    os.makedirs(run, exist_ok=True)
    cwd = expand(st["cwd"], root, run, sample)
    os.makedirs(cwd, exist_ok=True)
    args = [expand(a, root, run, sample) for a in st["args"]]
    # The warm checkpoint path needs the build/np in its name; it is a fixed
    # file reused across samples (the warm-overwrite variant).
    if st["name"].startswith("W5b") and "warm" in st["name"]:
        warm = os.path.join(VOL, "w5b", "warm_ck_%s_np%d.h5" % (build, np))
        args = [warm if a == "{w5warm}" else a for a in args]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(st["omp"])
    if st["proc_bind"] is not None:
        env["OMP_PROC_BIND"] = st["proc_bind"]
    if np == 1 and st["omp"] != 1:
        prefix = ["env", "OMP_NUM_THREADS=" + str(st["omp"]),
                  "OMP_PROC_BIND=" + str(st["proc_bind"])]
        full = ["/usr/bin/time", "-v", "-o", tfile] + prefix + args
        cmd_for_meta = prefix + args
    elif np == 1:
        full = ["/usr/bin/time", "-v", "-o", tfile] + args
        cmd_for_meta = args
    else:
        rundir = os.path.join(run, "rss_" + st["name"] + "_" + build
                              + "_s" + str(sample))
        os.makedirs(rundir, exist_ok=True)
        script = ('d=$1; shift; exec /usr/bin/time -v -o '
                  '"$d/rss.$OMPI_COMM_WORLD_RANK" "$@"')
        inner = ["bash", "-c", script, "_", rundir] + args
        full = ["/usr/bin/time", "-v", "-o", tfile, MPIRUN,
                "-x", "OMP_NUM_THREADS=1", "-np", str(np)] + inner
        cmd_for_meta = inner
    with open(log, "wb") as logf:
        proc = subprocess.run(full, cwd=cwd, stdout=logf,
                              stderr=subprocess.STDOUT, env=env, check=False)
    wall, launcher_rss = parse_time(tfile)
    per_rank = []
    sum_rss = 0
    if np == 1:
        per_rank = [parse_time(tfile)[1]]
        sum_rss = per_rank[0] or 0
    else:
        rd = os.path.join(run, "rss_" + st["name"] + "_" + build
                          + "_s" + str(sample))
        for name in sorted(os.listdir(rd)) if os.path.isdir(rd) else []:
            if name.startswith("rss."):
                _, rss = parse_time(os.path.join(rd, name))
                per_rank.append(rss)
        sum_rss = sum(v for v in per_rank if v)
    max_rank = max((v for v in per_rank if v), default=None)
    with open(os.path.join(VOL, "samples.csv"), "a", newline="") as f:
        csv.writer(f).writerow([st["name"], st["name"], build, sample,
                                order_index,
                                "" if wall is None else "%.6f" % wall,
                                "" if max_rank is None else max_rank,
                                "" if sum_rss is None else sum_rss,
                                proc.returncode])
    with open(os.path.join(VOL, "run_meta.csv"), "a", newline="") as f:
        csv.writer(f).writerow([st["name"], build, sample, np, st["omp"],
                                "" if launcher_rss is None else launcher_rss,
                                " ".join(cmd_for_meta), cwd])
    if st["name"].startswith("W5b") and "none" not in st["name"]:
        ck = None
        for i, a in enumerate(args):
            if a == "--checkpoint":
                ck = args[i + 1]
        if ck is not None:
            try:
                size = os.path.getsize(ck)
            except OSError:
                size = -1
            with open(os.path.join(VOL, "checkpoint_files.csv"), "a",
                      newline="") as f:
                csv.writer(f).writerow([st["name"], build, sample, ck, size,
                                        proc.returncode])
    return proc.returncode


def main():
    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    os.makedirs(TIME, exist_ok=True)
    w5 = os.path.join(VOL, "w5b")
    if os.path.isdir(w5):
        shutil.rmtree(w5)
    os.makedirs(w5, exist_ok=True)
    for f in ("samples.csv", "run_meta.csv", "checkpoint_files.csv"):
        p = os.path.join(VOL, f)
        if os.path.exists(p):
            os.remove(p)
    with open(os.path.join(VOL, "samples.csv"), "w", newline="") as f:
        csv.writer(f).writerow(ROWS)
    with open(os.path.join(VOL, "run_meta.csv"), "w", newline="") as f:
        csv.writer(f).writerow(["row", "build", "sample", "np", "omp",
                                "launcher_rss_kB", "command", "cwd"])
    with open(os.path.join(VOL, "checkpoint_files.csv"), "w", newline="") as f:
        csv.writer(f).writerow(["row", "build", "sample", "path", "bytes",
                                "exit"])
    precheck(os.path.join(VOL, "batch_state.log"))
    total = 0
    failures = 0
    for gi, g in enumerate(GROUPS):
        precheck(os.path.join(VOL, "batch_state.log"))
        with open(os.path.join(VOL, "batch_state.log"), "a") as f:
            f.write(f"GROUP {g['name']} start {now()}\n")
        # warm-up: one unmeasured run per row/config/build, alternating order.
        warm_order = list(g["builds"])
        if len(warm_order) == 2 and gi % 2 == 1:
            warm_order.reverse()
        for build in warm_order:
            run = os.path.join(RUNS, g["name"], build, "warmup")
            if os.path.isdir(run):
                shutil.rmtree(run)
            for st in g["steps"]:
                if g["name"] == "W5b":
                    subprocess.run(["sync"], check=False)
                total += 1
                rc = run_one(g["name"], st, build, 0, 0, run, run)
                if rc != 0:
                    failures += 1
        for sample in range(1, SAMPLES + 1):
            order = list(g["builds"])
            if len(order) == 2 and sample % 2 == 0:
                order.reverse()
            for oi, build in enumerate(order, start=1):
                run = os.path.join(RUNS, g["name"], build, "s" + str(sample))
                if os.path.isdir(run):
                    shutil.rmtree(run)
                for st in g["steps"]:
                    if g["name"] == "W5b":
                        subprocess.run(["sync"], check=False)
                    total += 1
                    rc = run_one(g["name"], st, build, sample, oi, run, run)
                    if rc != 0:
                        failures += 1
        with open(os.path.join(VOL, "batch_state.log"), "a") as f:
            f.write(f"GROUP {g['name']} end {now()} failures={failures}\n")
    with open(os.path.join(VOL, "batch_state.log"), "a") as f:
        f.write(f"HARNESS END {now()} runs={total} failures={failures}\n")
    print(f"harness done: runs={total} failures={failures}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
