#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file report_p1.py
# \brief Run and validate P1 suites against pinned inventories; emit JSON tables.
# \author Tommaso Barani

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

SCHEMA_VERSION = 1

ACCURACY_SUITE = "p1_accuracy_protocol"

# Pinned P1.1 accuracy inventory (docs/P1_VERIFICATION_CATALOGUE.md section 1):
# caseId -> (family, positiveControl, negativeControl). Every family must keep
# at least one effective (true) negative control.
EXPECTED_ACCURACY_CASES = {
    "p1.nonfinite_precheck": ("protocol", True, True),
    "p1.mms_ch_ssi_temporal": ("periodic_phase_field", True, True),
    "p1.mms_ac_ssi_temporal": ("periodic_phase_field", True, False),
    "p1.mms_ac_abm_temporal": ("periodic_phase_field", True, False),
    "p1.abm_explicit_order3": ("periodic_phase_field", True, True),
    "p1.spectral_decay_2d_r2c": ("fft_and_operators", True, True),
    "p1.spectral_decay_2d_c2c": ("fft_and_operators", True, True),
    "p1.spectral_decay_3d_r2c": ("fft_and_operators", True, True),
    "p1.gp_mms_temporal": ("coupled_models", True, True),
    "p1.boundary_fv_2d_refinement": ("mixed_boundaries", True, True),
    "p1.homogenization_contrast_sweep": ("homogenization", True, True),
    "p1.energy_policies": ("periodic_phase_field", True, True),
}

EXPECTED_ENERGY_REGIMES = frozenset(
    {
        "closed_ac",
        "closed_ch",
        "driven_ac_budget",
        "driven_ch_diagnostic",
        "none_refusal",
    }
)

# Coupled grand-potential MMS case: per-field gates pinned by the catalogue
# (global L2/Linf order within [GP_ORDER_MIN, GP_ORDER_MAX] and spatial floor
# below GP_FLOOR_BOUND for each of phi, c, mu across GP_ROW_COUNT dt levels).
GP_CASE_ID = "p1.gp_mms_temporal"
GP_FIELDS = ("phi", "c", "mu")
GP_ORDER_MIN = 0.90
GP_ORDER_MAX = 1.15
GP_FLOOR_BOUND = 1e-3
GP_ROW_COUNT = 4

# P1.2 restart inventory pinned by tests/test_p1_restart_protocol.cxx.
RESTART_SUITE = "p1_restart_protocol"
RESTART_LONG_RUN_CASES = (
    "conserved_double_well_ch",
    "nonconserved_grain_growth",
    "coupled_gp_fixture",
)
RESTART_SCHEMES = ("ssi", "abm3")
RESTART_SPLITS = (1, 5, 25)
RESTART_TOTAL_STEPS = 40
RESTART_PVD_FRAMES = 9
RESTART_FIELD_BOUND = 1e-13
RESTART_MASS_DRIFT_BOUND = 1e-12
RESTART_ENERGY_REL_BOUND = 1e-12
RESTART_CROSS_KINDS = ("ssi", "abm", "fieldstate_ssi")
RESTART_CROSS_PAIRS = ((1, 2), (2, 1), (2, 4))
RESTART_REFUSAL_CASES = frozenset(
    {
        "late_missing_u3",
        "late_nan_u3",
        "late_missing_abm_hist",
        "rank_local_dt_mismatch",
        "rank_local_history_reset_mismatch",
    }
)

# Optional Host<->Device leg merged via --merge-cuda-json.
CUDA_SUITE = "p1_host_device_restart"
CUDA_MODES = ("direct_ssi", "direct_abm3", "fieldstate_ssi")
CUDA_DIRECTIONS = ("host_to_device", "device_to_host")
CUDA_FIELD_BOUND = 1e-12

# Dirty working-tree files larger than this are listed without a hash.
MAX_HASH_BYTES = 16 * 1024 * 1024


def parseArgs(argv=None):
    """Parse CLI arguments for P1 verification recording."""
    parser = argparse.ArgumentParser(
        description="Run P1 verification suites and produce machine-readable tables.",
        allow_abbrev=False,
    )
    parser.add_argument("--build", required=True, help="Host CTest build directory")
    parser.add_argument(
        "--merge-cuda-json",
        help="Optional pre-recorded CUDA Host<->Device JSON from a separate CUDA-view shell",
    )
    parser.add_argument(
        "--summary-out",
        help="Optional path for tracked, machine-local-path-free JSON summary",
    )
    return parser.parse_args(argv)


def requireIgnored(root, path):
    """Ensure evidence directories stay git-ignored."""
    rel = path.relative_to(root)
    proc = subprocess.run(
        ["git", "check-ignore", "-q", "--", str(rel)],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"evidence directory is not git-ignored: {path}")


def readCacheValue(cache_path, key):
    """Read a single CMakeCache entry if present."""
    prefix = key + ":"
    for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(prefix) and "=" in line:
            return line.split("=", 1)[1].strip()
    return None


def validateFinite(obj, path="root"):
    """Recursively reject any NaN or infinite floating-point value."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite value at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            validateFinite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            validateFinite(v, f"{path}[{i}]")


def loadAndValidateJson(path):
    """Load JSON strictly rejecting NaN/Infinity tokens."""
    def rejectConstant(token):
        raise ValueError(f"non-finite JSON token '{token}' in {path}")

    data = json.loads(
        Path(path).read_text(encoding="utf-8"),
        parse_constant=rejectConstant,
    )
    validateFinite(data, str(path))
    if data.get("status") != "pass":
        raise RuntimeError(f"JSON suite did not pass: {path}")
    return data


def runLogged(command, log_path, env):
    """Execute a command capturing stdout/stderr into log_path."""
    proc = subprocess.run(
        command,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    log_path.write_text(proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-30:])
        raise RuntimeError(
            f"command failed (rc={proc.returncode}): {' '.join(command)}\n{tail}"
        )


def gitRevision(root):
    """Return current HEAD SHA or 'unknown'."""
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def isNumber(value):
    """Return True for JSON numbers, excluding booleans."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def requireCondition(condition, message):
    """Raise RuntimeError with message unless condition holds."""
    if not condition:
        raise RuntimeError(message)


def validateGpFields(case, where):
    """Re-verify per-field convergence/floor evidence of the coupled GP case."""
    fields = case.get("fields")
    requireCondition(
        isinstance(fields, list) and len(fields) > 0,
        f"{where}: case {GP_CASE_ID} has no per-field 'fields' evidence "
        "(stale test binary or incomplete run)",
    )
    by_name = {}
    for entry in fields:
        name = entry.get("field") if isinstance(entry, dict) else None
        requireCondition(
            isinstance(name, str) and name not in by_name,
            f"{where}: malformed or duplicate GP field entry {name!r}",
        )
        by_name[name] = entry
    requireCondition(
        set(by_name) == set(GP_FIELDS),
        f"{where}: GP fields {sorted(by_name)} != pinned {sorted(GP_FIELDS)}",
    )
    for name in GP_FIELDS:
        entry = by_name[name]
        fwhere = f"{where}: GP field {name}"
        requireCondition(
            entry.get("status") == "pass",
            f"{fwhere}: status {entry.get('status')!r}",
        )
        floor = entry.get("spatialFloorRel")
        requireCondition(
            isNumber(floor) and math.isfinite(floor) and 0.0 <= floor < GP_FLOOR_BOUND,
            f"{fwhere}: spatialFloorRel {floor!r} outside [0, {GP_FLOOR_BOUND})",
        )
        requireCondition(
            entry.get("orderBounds") == [GP_ORDER_MIN, GP_ORDER_MAX],
            f"{fwhere}: orderBounds {entry.get('orderBounds')!r} != pinned "
            f"[{GP_ORDER_MIN}, {GP_ORDER_MAX}]",
        )
        requireCondition(
            entry.get("floorBound") == GP_FLOOR_BOUND,
            f"{fwhere}: floorBound {entry.get('floorBound')!r} != pinned {GP_FLOOR_BOUND}",
        )
        rows = entry.get("rows")
        requireCondition(
            isinstance(rows, list) and len(rows) == GP_ROW_COUNT,
            f"{fwhere}: expected {GP_ROW_COUNT} refinement rows, got "
            f"{len(rows) if isinstance(rows, list) else rows!r}",
        )
        requireCondition(
            all(isinstance(row, dict) for row in rows),
            f"{fwhere}: malformed refinement row",
        )
        dts = [row.get("dt") for row in rows]
        requireCondition(
            all(isNumber(dt) for dt in dts),
            f"{fwhere}: rows missing numeric dt",
        )
        for index in range(1, len(rows)):
            requireCondition(
                math.isclose(dts[index], dts[index - 1] / 2.0, rel_tol=1e-12),
                f"{fwhere}: dt sequence {dts} is not factor-two refinement",
            )
        l2s = [row.get("l2") for row in rows]
        linfs = [row.get("linf") for row in rows]
        requireCondition(
            all(
                isNumber(value) and math.isfinite(value) and value > 0.0
                for value in l2s + linfs
            ),
            f"{fwhere}: non-finite or non-positive error in rows",
        )
        p_l2 = math.log2(l2s[-2] / l2s[-1])
        p_linf = math.log2(linfs[-2] / linfs[-1])
        requireCondition(
            GP_ORDER_MIN <= p_l2 <= GP_ORDER_MAX,
            f"{fwhere}: recomputed L2 order {p_l2:.6f} outside "
            f"[{GP_ORDER_MIN}, {GP_ORDER_MAX}]",
        )
        requireCondition(
            GP_ORDER_MIN <= p_linf <= GP_ORDER_MAX,
            f"{fwhere}: recomputed Linf order {p_linf:.6f} outside "
            f"[{GP_ORDER_MIN}, {GP_ORDER_MAX}]",
        )
        for key, recomputed in (("orderL2", p_l2), ("orderLinf", p_linf)):
            recorded = rows[-1].get(key)
            requireCondition(
                isNumber(recorded) and GP_ORDER_MIN <= recorded <= GP_ORDER_MAX,
                f"{fwhere}: recorded {key} {recorded!r} outside pinned bounds",
            )
            requireCondition(
                math.isclose(recorded, recomputed, rel_tol=1e-9, abs_tol=1e-12),
                f"{fwhere}: recorded {key} {recorded!r} != recomputed {recomputed!r}",
            )


def validateAccuracySuite(data, expected_ranks, label):
    """Enforce the pinned P1.1 case, control, rank, and GP field inventory."""
    where = f"{label} accuracy suite"
    requireCondition(
        data.get("suite") == ACCURACY_SUITE,
        f"{where}: unexpected suite {data.get('suite')!r}",
    )
    requireCondition(
        data.get("ranks") == expected_ranks,
        f"{where}: ranks {data.get('ranks')!r} != expected {expected_ranks}",
    )
    cases = data.get("cases")
    requireCondition(isinstance(cases, list), f"{where}: missing cases list")
    seen = {}
    for case in cases:
        case_id = case.get("caseId") if isinstance(case, dict) else None
        requireCondition(
            isinstance(case_id, str) and case_id not in seen,
            f"{where}: malformed or duplicate case entry {case_id!r}",
        )
        seen[case_id] = case
    missing = sorted(set(EXPECTED_ACCURACY_CASES) - set(seen))
    extra = sorted(set(seen) - set(EXPECTED_ACCURACY_CASES))
    requireCondition(not missing, f"{where}: missing expected cases {missing}")
    requireCondition(not extra, f"{where}: unexpected cases {extra}")
    families_with_control = set()
    for case_id, (family, positive, negative) in EXPECTED_ACCURACY_CASES.items():
        case = seen[case_id]
        cwhere = f"{where}: case {case_id}"
        requireCondition(
            case.get("family") == family,
            f"{cwhere}: family {case.get('family')!r} != pinned {family!r}",
        )
        requireCondition(
            case.get("status") == "pass", f"{cwhere}: status {case.get('status')!r}"
        )
        requireCondition(
            case.get("positiveControl") is positive,
            f"{cwhere}: positiveControl {case.get('positiveControl')!r} "
            f"!= pinned {positive}",
        )
        requireCondition(
            case.get("negativeControl") is negative,
            f"{cwhere}: negativeControl {case.get('negativeControl')!r} "
            f"!= pinned {negative}",
        )
        if negative:
            families_with_control.add(family)
    for family in {entry[0] for entry in EXPECTED_ACCURACY_CASES.values()}:
        requireCondition(
            family in families_with_control,
            f"{where}: family {family!r} lost its pinned negative control",
        )
    policies = data.get("energyPolicies")
    requireCondition(isinstance(policies, list), f"{where}: missing energyPolicies list")
    regimes = set()
    for entry in policies:
        regime = entry.get("regime") if isinstance(entry, dict) else None
        requireCondition(
            isinstance(entry, dict) and entry.get("passed") is True,
            f"{where}: energy regime {regime!r} did not pass",
        )
        regimes.add(regime)
    requireCondition(
        regimes == EXPECTED_ENERGY_REGIMES,
        f"{where}: energy regimes {sorted(regimes)} != pinned "
        f"{sorted(EXPECTED_ENERGY_REGIMES)}",
    )
    validateGpFields(seen[GP_CASE_ID], where)


def validateRestartSuite(data):
    """Enforce the pinned P1.2 rank, long-run, cross-rank, and refusal inventory."""
    where = "restart suite"
    requireCondition(
        data.get("suite") == RESTART_SUITE,
        f"{where}: unexpected suite {data.get('suite')!r}",
    )
    expected_runs = {
        (case_id, scheme, split)
        for case_id in RESTART_LONG_RUN_CASES
        for scheme in RESTART_SCHEMES
        for split in RESTART_SPLITS
    }
    for key, expected_ranks in (("longRunNp1", 1), ("longRunNp2", 2)):
        leg = data.get(key)
        requireCondition(isinstance(leg, dict), f"{where}: missing {key} object")
        lwhere = f"{where}: {key}"
        requireCondition(
            leg.get("ranks") == expected_ranks,
            f"{lwhere}: ranks {leg.get('ranks')!r} != expected {expected_ranks}",
        )
        runs = leg.get("longRuns")
        requireCondition(isinstance(runs, list), f"{lwhere}: missing longRuns list")
        seen = set()
        for run in runs:
            ident = (
                (run.get("caseId"), run.get("scheme"), run.get("splitStep"))
                if isinstance(run, dict)
                else (None, None, None)
            )
            rwhere = f"{lwhere} run {ident}"
            requireCondition(ident in expected_runs, f"{rwhere}: not in pinned inventory")
            requireCondition(ident not in seen, f"{rwhere}: duplicate")
            seen.add(ident)
            requireCondition(
                run.get("status") == "pass", f"{rwhere}: status {run.get('status')!r}"
            )
            requireCondition(
                run.get("totalSteps") == RESTART_TOTAL_STEPS,
                f"{rwhere}: totalSteps {run.get('totalSteps')!r} != {RESTART_TOTAL_STEPS}",
            )
            requireCondition(
                run.get("pvdFrames") == RESTART_PVD_FRAMES,
                f"{rwhere}: pvdFrames {run.get('pvdFrames')!r} != {RESTART_PVD_FRAMES}",
            )
            for metric, bound in (
                ("linf", RESTART_FIELD_BOUND),
                ("l2", RESTART_FIELD_BOUND),
                ("energyRelDiff", RESTART_ENERGY_REL_BOUND),
            ):
                value = run.get(metric)
                requireCondition(
                    isNumber(value) and math.isfinite(value) and abs(value) <= bound,
                    f"{rwhere}: {metric} {value!r} exceeds {bound}",
                )
            drift = run.get("massDrift")
            requireCondition(
                drift is None
                or (
                    isNumber(drift)
                    and math.isfinite(drift)
                    and abs(drift) <= RESTART_MASS_DRIFT_BOUND
                ),
                f"{rwhere}: massDrift {drift!r} exceeds {RESTART_MASS_DRIFT_BOUND}",
            )
        missing = sorted(expected_runs - seen)
        requireCondition(not missing, f"{lwhere}: missing long runs {missing}")
    expected_cross = {
        (kind, src, dst)
        for kind in RESTART_CROSS_KINDS
        for (src, dst) in RESTART_CROSS_PAIRS
    }
    cross = data.get("crossRank")
    requireCondition(isinstance(cross, list), f"{where}: missing crossRank list")
    seen_cross = set()
    for entry in cross:
        ident = (
            (entry.get("kind"), entry.get("fromRanks"), entry.get("toRanks"))
            if isinstance(entry, dict)
            else (None, None, None)
        )
        requireCondition(
            ident in expected_cross, f"{where}: unexpected cross-rank record {ident}"
        )
        requireCondition(
            ident not in seen_cross, f"{where}: duplicate cross-rank record {ident}"
        )
        seen_cross.add(ident)
        requireCondition(
            entry.get("status") == "pass",
            f"{where}: cross-rank {ident} status {entry.get('status')!r}",
        )
    requireCondition(
        seen_cross == expected_cross,
        f"{where}: cross-rank inventory incomplete: missing "
        f"{sorted(expected_cross - seen_cross)}",
    )
    requireCondition(
        data.get("fieldStateAbmRefused") is True,
        f"{where}: fieldStateAbmRefused {data.get('fieldStateAbmRefused')!r} != true",
    )
    refusals = data.get("refusals")
    requireCondition(isinstance(refusals, list), f"{where}: missing refusals list")
    seen_refusals = set()
    for entry in refusals:
        case_id = entry.get("caseId") if isinstance(entry, dict) else None
        requireCondition(
            case_id in RESTART_REFUSAL_CASES,
            f"{where}: unexpected refusal case {case_id!r}",
        )
        requireCondition(
            case_id not in seen_refusals, f"{where}: duplicate refusal {case_id!r}"
        )
        seen_refusals.add(case_id)
        requireCondition(entry.get("proof") == "direct+behavioral",
                         f"{where}: missing direct history check for {case_id}")
        requireCondition(
            entry.get("ranks") == 2,
            f"{where}: refusal {case_id} ranks {entry.get('ranks')!r} != 2",
        )
        requireCondition(
            entry.get("status") == "pass",
            f"{where}: refusal {case_id} status {entry.get('status')!r}",
        )
    requireCondition(
        seen_refusals == RESTART_REFUSAL_CASES,
        f"{where}: refusals incomplete: missing "
        f"{sorted(RESTART_REFUSAL_CASES - seen_refusals)}",
    )


def validateCudaHostDevice(data):
    """Enforce the pinned Host<->Device restart inventory of a merged CUDA leg."""
    where = "cuda host-device suite"
    requireCondition(
        data.get("suite") == CUDA_SUITE,
        f"{where}: unexpected suite {data.get('suite')!r}",
    )
    requireCondition(
        data.get("fieldStateAbmRefusedOnDevice") is True,
        f"{where}: fieldStateAbmRefusedOnDevice "
        f"{data.get('fieldStateAbmRefusedOnDevice')!r} != true",
    )
    cases = data.get("cases")
    requireCondition(isinstance(cases, list), f"{where}: missing cases list")
    expected = {(mode, direction) for mode in CUDA_MODES for direction in CUDA_DIRECTIONS}
    seen = set()
    for entry in cases:
        ident = (
            (entry.get("mode"), entry.get("direction"))
            if isinstance(entry, dict)
            else (None, None)
        )
        requireCondition(ident in expected, f"{where}: unexpected record {ident}")
        requireCondition(ident not in seen, f"{where}: duplicate record {ident}")
        seen.add(ident)
        requireCondition(
            entry.get("status") == "pass",
            f"{where}: {ident} status {entry.get('status')!r}",
        )
        for metric in ("linf", "l2"):
            value = entry.get(metric)
            requireCondition(
                isNumber(value) and math.isfinite(value) and abs(value) <= CUDA_FIELD_BOUND,
                f"{where}: {ident} {metric} {value!r} exceeds {CUDA_FIELD_BOUND}",
            )
    requireCondition(
        seen == expected,
        f"{where}: inventory incomplete: missing {sorted(expected - seen)}",
    )


def sha256File(path):
    """Return the SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gitProvenance(root):
    """Return precise candidate provenance, hashing dirty files when present."""

    def git(*args):
        proc = subprocess.run(
            ["git", *args],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else None

    status_proc = subprocess.run(
        ["git", "status", "--porcelain=v1", "--", "CMakeLists.txt", "cmake",
         "include", "src", "tests", "tools", "free_energies", "physics",
         "scripts/report_p1.py"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    status = status_proc.stdout if status_proc.returncode == 0 else ""
    dirty = bool(status.strip())
    provenance = {
        "head": git("rev-parse", "HEAD") or "unknown",
        "branch": git("rev-parse", "--abbrev-ref", "HEAD") or "unknown",
        "dirty": dirty,
        "status": status.splitlines(),
        "sources": {},
        "unhashedPaths": [],
    }
    if not dirty:
        return provenance
    for line in status.splitlines():
        if len(line) < 4:
            continue
        code = line[:2]
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        state = "untracked" if code == "??" else ("deleted" if "D" in code else "modified")
        full = root / path
        if path.endswith("/"):
            provenance["unhashedPaths"].append(
                {"path": path, "state": state, "reason": "directory"}
            )
            continue
        entry = {"state": state}
        if full.is_file():
            entry["size"] = full.stat().st_size
            if state == "modified":
                head_blob = git("rev-parse", f"HEAD:{path}")
                if head_blob:
                    entry["headBlob"] = head_blob
            if entry["size"] <= MAX_HASH_BYTES:
                entry["sha256"] = sha256File(full)
            else:
                entry["sha256"] = None
                entry["hashSkipped"] = f"size exceeds {MAX_HASH_BYTES} bytes"
        else:
            entry["sha256"] = None
            entry["hashSkipped"] = "not a regular file in the working tree"
        provenance["sources"][path] = entry
    return provenance


def main(argv=None):
    """Run Host P1 suites, validate JSON, and optionally emit summary tables."""
    args = parseArgs(argv)
    root = Path(__file__).resolve().parent.parent
    build = Path(args.build).resolve()
    cache = build / "CMakeCache.txt"
    if not cache.is_file():
        raise RuntimeError(f"missing CMakeCache.txt in {build}")
    if readCacheValue(cache, "ALOUETTE_WITH_GPU") == "ON":
        raise RuntimeError(
            "refusing ALOUETTE_WITH_GPU=ON build for Host report; run CUDA leg separately and pass --merge-cuda-json"
        )
    mpiexec = readCacheValue(cache, "MPIEXEC_EXECUTABLE")
    if not mpiexec or not Path(mpiexec).is_file():
        raise RuntimeError(f"MPIEXEC_EXECUTABLE not found: {mpiexec}")

    qual_root = root / "out" / "qualification"
    requireIgnored(root, qual_root)
    qual_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    ev_dir = Path(tempfile.mkdtemp(prefix=f"p1-{stamp}-", dir=str(qual_root)))
    requireIgnored(root, ev_dir)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_PROC_BIND"] = "false"

    acc_bin = build / "tests" / "test_p1_accuracy_protocol"
    rst_bin = build / "tests" / "test_p1_restart_protocol"
    acc1_json = ev_dir / "accuracy_np1.json"
    acc2_json = ev_dir / "accuracy_np2.json"
    rst_json = ev_dir / "restart_host.json"

    runLogged([str(acc_bin), "--json", str(acc1_json)], ev_dir / "accuracy_np1.log", env)
    runLogged(
        [mpiexec, "-x", "OMP_NUM_THREADS=1", "-np", "2", str(acc_bin), "--json", str(acc2_json)],
        ev_dir / "accuracy_np2.log",
        env,
    )
    runLogged(
        [str(rst_bin), "--launcher", mpiexec, "--json", str(rst_json)],
        ev_dir / "restart_host.log",
        env,
    )

    acc1 = loadAndValidateJson(acc1_json)
    acc2 = loadAndValidateJson(acc2_json)
    rst = loadAndValidateJson(rst_json)
    validateAccuracySuite(acc1, 1, "np1")
    validateAccuracySuite(acc2, 2, "np2")
    validateRestartSuite(rst)

    cuda_data = None
    if args.merge_cuda_json:
        cuda_data = loadAndValidateJson(args.merge_cuda_json)
        validateCudaHostDevice(cuda_data)

    provenance = gitProvenance(root)

    summary = {
        "schemaVersion": SCHEMA_VERSION,
        "revision": gitRevision(root),
        "provenance": provenance,
        "status": "pass",
        "accuracyNp1": {
            "ranks": acc1["ranks"],
            "cases": acc1["cases"],
            "energyPolicies": acc1["energyPolicies"],
        },
        "accuracyNp2": {
            "ranks": acc2["ranks"],
            "cases": acc2["cases"],
            "energyPolicies": acc2["energyPolicies"],
        },
        "restartMatrix": {
            "longRunNp1": rst["longRunNp1"]["longRuns"],
            "longRunNp2": rst["longRunNp2"]["longRuns"],
            "crossRank": rst["crossRank"],
            "fieldStateAbmRefused": rst["fieldStateAbmRefused"],
            "refusals": rst["refusals"],
        },
        "cudaHostDevice": cuda_data,
    }
    validateFinite(summary, "summary")

    evidence = {
        "schemaVersion": SCHEMA_VERSION,
        "createdUtc": datetime.now(timezone.utc).isoformat(),
        "revision": summary["revision"],
        "provenance": provenance,
        "build": str(build),
        "mpiexec": mpiexec,
        "logs": [
            "accuracy_np1.log",
            "accuracy_np2.log",
            "restart_host.log",
        ],
        "summary": summary,
    }
    (ev_dir / "evidence.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if args.summary_out:
        out_path = Path(args.summary_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print(f"PASS: P1 report recorded at {ev_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
