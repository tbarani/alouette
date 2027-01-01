#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file compare_qualification.py
# \brief Compare compatible qualification summaries and invalidate stale anchors.
# \author Tommaso Barani
#
# Never modifies or overwrites --baseline, --candidate, or --anchor.

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import statistics
import sys

SCHEMA_VERSION = 1
REQUIRED_SUMMARY_KEYS = (
    "schemaVersion",
    "caseId",
    "revision",
    "execution",
    "fftKind",
    "grid",
    "ranks",
    "threadsPerRank",
    "placement",
    "steps",
    "samplesSeconds",
    "peakBytes",
    "reference",
    "errors",
    "limits",
    "status",
    "reason",
)
ALLOW_DIFF_CHOICES = (
    "execution",
    "fftKind",
    "ranks",
    "placement",
    "hardware",
    "steps",
    "grid",
    "threadsPerRank",
)
ANCHOR_FIELDS = ("model", "grid", "initialConditionDigest", "inputDigest", "fftKind")
HOME_PATH_RE = re.compile(r"/home/[^\s\"',:;)]+")


def validateFinite(obj, path="root"):
    if isinstance(obj, bool):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("non-finite value at %s: %r" % (path, obj))
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            validateFinite(value, "%s.%s" % (path, key))
        return
    if isinstance(obj, list):
        for idx, value in enumerate(obj):
            validateFinite(value, "%s[%d]" % (path, idx))


def sanitizeObject(obj, root=None):
    if isinstance(obj, str):
        if root is not None:
            obj = obj.replace(str(root), "<repo>")
        return HOME_PATH_RE.sub("<local-path>", obj)
    if isinstance(obj, list):
        return [sanitizeObject(item, root) for item in obj]
    if isinstance(obj, dict):
        return {key: sanitizeObject(value, root) for key, value in obj.items()}
    return obj


def loadStrictJson(path, label):
    def rejectConstant(token):
        raise ValueError("non-finite JSON constant %s in %s" % (token, label))

    p = Path(path)
    if not p.is_file():
        raise ValueError("%s file not found: %s" % (label, path))
    data = json.loads(p.read_text(encoding="utf-8"), parse_constant=rejectConstant)
    if not isinstance(data, dict):
        raise ValueError("%s must be a JSON object: %s" % (label, path))
    validateFinite(data, label)
    return data


def validateSummary(data, label):
    if data.get("schemaVersion") != SCHEMA_VERSION:
        raise ValueError("%s schemaVersion=%r (expected %d)" % (label, data.get("schemaVersion"), SCHEMA_VERSION))
    missing = [key for key in REQUIRED_SUMMARY_KEYS if key not in data]
    if missing:
        raise ValueError("%s missing required keys: %s" % (label, ", ".join(missing)))


def hardwareSignature(summary, include_gpu=None):
    hw = summary.get("hardware")
    if not isinstance(hw, dict):
        return None
    sig = {
        "system": hw.get("system"),
        "machine": hw.get("machine"),
        "cpuModel": hw.get("cpuModel"),
        "sockets": hw.get("sockets"),
        "physicalCores": hw.get("physicalCores"),
    }
    check_gpu = (summary.get("execution") == "device") if include_gpu is None else include_gpu
    if check_gpu:
        gpu = hw.get("gpu")
        sig["gpuName"] = gpu.get("name") if isinstance(gpu, dict) else None
    return sig


def timingStats(samples):
    if samples is None:
        return None
    if not isinstance(samples, list) or not samples:
        return None
    for idx, val in enumerate(samples):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
            raise ValueError("invalid timing sample at index %d: %r" % (idx, val))
    floats = [float(v) for v in samples]
    med = statistics.median(floats)
    lo = min(floats)
    hi = max(floats)
    spread = (hi - lo) / med if med > 0.0 else 0.0
    return {
        "count": len(floats),
        "medianSeconds": med,
        "minSeconds": lo,
        "maxSeconds": hi,
        "spreadFraction": spread,
    }


def flattenMetrics(obj, prefix=""):
    """Flatten nested JSON metric dicts into dotted keys (preserving scalars/lists)."""
    flat = {}
    if not isinstance(obj, dict):
        return flat
    for key, value in obj.items():
        dotted = "%s.%s" % (prefix, key) if prefix else str(key)
        if isinstance(value, dict) and value:
            flat.update(flattenMetrics(value, dotted))
        else:
            flat[dotted] = value
    return flat


def checkAnchor(anchor, candidate, source_label, rtol, atol):
    """Validate candidate against an anchor dict; detect stale anchors and metric drift."""
    errors = []
    mismatched = []
    cand_ident = candidate.get("caseIdentity") if isinstance(candidate.get("caseIdentity"), dict) else {}
    for field in ANCHOR_FIELDS:
        if field not in anchor or anchor[field] is None:
            continue
        if field in cand_ident and cand_ident[field] is not None:
            cand_val = cand_ident[field]
        else:
            cand_val = candidate.get(field)
        if cand_val != anchor[field]:
            mismatched.append("%s (%r != %r)" % (field, anchor[field], cand_val))
    if mismatched:
        errors.append("stale anchor (%s): %s" % (source_label, ", ".join(mismatched)))
        return errors

    expected_metrics = anchor.get("metrics")
    if isinstance(expected_metrics, dict):
        cand_metrics_wrap = candidate.get("metrics")
        cand_metrics = cand_metrics_wrap.get("finalMetrics") if isinstance(cand_metrics_wrap, dict) else None
        if not isinstance(cand_metrics, dict):
            errors.append("anchor specifies expected metrics but candidate has no metrics.finalMetrics")
            return errors
        flat_exp = flattenMetrics(expected_metrics)
        flat_cand = flattenMetrics(cand_metrics)
        limits = anchor.get("limits") if isinstance(anchor.get("limits"), dict) else {}
        a_rtol = float(limits.get("rtol", rtol))
        a_atol = float(limits.get("atol", atol))
        for key, exp_val in sorted(flat_exp.items()):
            if key not in flat_cand:
                errors.append("anchor metric missing in candidate: %s" % key)
                continue
            got_val = flat_cand[key]
            if isinstance(exp_val, (int, float)) and not isinstance(exp_val, bool):
                if isinstance(got_val, bool) or not isinstance(got_val, (int, float)) or not math.isfinite(got_val):
                    errors.append("candidate metric %s is non-numeric or non-finite: %r" % (key, got_val))
                    continue
                tol = max(a_atol, a_rtol * max(1.0, abs(float(exp_val))))
                diff = abs(float(got_val) - float(exp_val))
                if diff > tol:
                    errors.append("anchor metric %s exceeded tolerance: |%r - %r| = %.3e > %.3e" % (
                        key, got_val, exp_val, diff, tol
                    ))
            elif got_val != exp_val:
                errors.append("anchor metric %s mismatch: %r != %r" % (key, got_val, exp_val))
    return errors


def compareMetrics(baseline, candidate, rtol, atol):
    b_wrap = baseline.get("metrics")
    c_wrap = candidate.get("metrics")
    b_metrics = b_wrap.get("finalMetrics") if isinstance(b_wrap, dict) else None
    c_metrics = c_wrap.get("finalMetrics") if isinstance(c_wrap, dict) else None
    if b_metrics is None and c_metrics is None:
        return {"status": "unavailable", "maxAbsDiff": None, "maxRelDiff": None, "compared": 0}, []
    if not isinstance(b_metrics, dict) or not isinstance(c_metrics, dict):
        return {"status": "fail", "maxAbsDiff": None, "maxRelDiff": None, "compared": 0}, [
            "one record has metrics.finalMetrics and the other does not"
        ]
    flat_b = flattenMetrics(b_metrics)
    flat_c = flattenMetrics(c_metrics)
    errors = []
    b_keys = set(flat_b.keys())
    c_keys = set(flat_c.keys())
    if b_keys != c_keys:
        missing = sorted(b_keys - c_keys)
        extra = sorted(c_keys - b_keys)
        errors.append("finalMetrics keys differ (missing=%s, extra=%s)" % (missing, extra))
    max_abs = 0.0
    max_rel = 0.0
    compared = 0
    for key in sorted(b_keys & c_keys):
        bv = flat_b[key]
        cv = flat_c[key]
        if isinstance(bv, (int, float)) and not isinstance(bv, bool):
            if isinstance(cv, bool) or not isinstance(cv, (int, float)) or not math.isfinite(cv):
                errors.append("candidate metric %s is non-numeric or non-finite: %r" % (key, cv))
                continue
            compared += 1
            diff = abs(float(cv) - float(bv))
            scale = max(1.0, abs(float(bv)))
            rel = diff / scale
            tol = max(atol, rtol * scale)
            max_abs = max(max_abs, diff)
            max_rel = max(max_rel, rel)
            if diff > tol:
                errors.append("metric %s regression: baseline=%r candidate=%r diff=%.3e > tol=%.3e" % (
                    key, bv, cv, diff, tol
                ))
        elif bv != cv:
            compared += 1
            errors.append("metric %s mismatch: baseline=%r candidate=%r" % (key, bv, cv))
    result = {
        "status": "pass" if not errors else "fail",
        "maxAbsDiff": max_abs,
        "maxRelDiff": max_rel,
        "compared": compared,
        "rtol": rtol,
        "atol": atol,
    }
    return result, errors


def compareRecords(
    baseline,
    candidate,
    anchor=None,
    allow_diff=(),
    timing_warn_ratio=1.10,
    fail_on_timing=False,
    metric_rtol=1e-12,
    metric_atol=1e-12,
):
    allowed = set(allow_diff)
    errors = []
    warnings = []
    incompatibilities = []

    validateSummary(baseline, "baseline")
    validateSummary(candidate, "candidate")

    if baseline.get("status") != "pass":
        errors.append("baseline status is %r (expected 'pass')" % baseline.get("status"))
    if candidate.get("status") != "pass":
        errors.append("candidate status is %r (expected 'pass')" % candidate.get("status"))

    if baseline.get("caseId") != candidate.get("caseId"):
        incompatibilities.append("caseId (%r != %r)" % (baseline.get("caseId"), candidate.get("caseId")))
    if baseline.get("units") != candidate.get("units"):
        incompatibilities.append("units (%r != %r)" % (baseline.get("units"), candidate.get("units")))
    if baseline.get("timingScope") != candidate.get("timingScope"):
        incompatibilities.append("timingScope (%r != %r)" % (baseline.get("timingScope"), candidate.get("timingScope")))

    axis_fields = ("execution", "fftKind", "grid", "ranks", "threadsPerRank", "placement", "steps")
    for field in axis_fields:
        if baseline.get(field) != candidate.get(field) and field not in allowed:
            incompatibilities.append("%s (%r != %r)" % (field, baseline.get(field), candidate.get(field)))

    include_gpu = (
        baseline.get("execution") == "device" and candidate.get("execution") == "device"
        if "execution" in allowed
        else None
    )
    b_hw = hardwareSignature(baseline, include_gpu=include_gpu)
    c_hw = hardwareSignature(candidate, include_gpu=include_gpu)
    if b_hw != c_hw and "hardware" not in allowed:
        incompatibilities.append("hardware (%r != %r)" % (b_hw, c_hw))

    b_ident = baseline.get("caseIdentity") if isinstance(baseline.get("caseIdentity"), dict) else {}
    c_ident = candidate.get("caseIdentity") if isinstance(candidate.get("caseIdentity"), dict) else {}
    if b_ident or c_ident:
        if b_ident.get("model") != c_ident.get("model"):
            incompatibilities.append("caseIdentity.model (%r != %r)" % (b_ident.get("model"), c_ident.get("model")))
        if b_ident.get("initialConditionDigest") != c_ident.get("initialConditionDigest"):
            incompatibilities.append(
                "caseIdentity.initialConditionDigest (%r != %r)"
                % (b_ident.get("initialConditionDigest"), c_ident.get("initialConditionDigest"))
            )
        if b_ident.get("inputDigest") != c_ident.get("inputDigest"):
            # Allow inputDigest to differ only when the user explicitly allowed grid or steps experimentation.
            if not (allowed & {"grid", "steps"}):
                incompatibilities.append(
                    "caseIdentity.inputDigest (%r != %r)"
                    % (b_ident.get("inputDigest"), c_ident.get("inputDigest"))
                )
        if b_ident.get("workCount") != c_ident.get("workCount"):
            if not (allowed & {"grid", "steps"}):
                incompatibilities.append(
                    "caseIdentity.workCount (%r != %r)"
                    % (b_ident.get("workCount"), c_ident.get("workCount"))
                )

    errors.extend("incompatible: " + msg for msg in incompatibilities)

    # Stale anchor checks (explicit --anchor and/or embedded candidate.reference).
    anchor_checks = []
    if anchor is not None:
        a_errs = checkAnchor(anchor, candidate, "--anchor", metric_rtol, metric_atol)
        anchor_checks.append({"source": "--anchor", "status": "pass" if not a_errs else "fail", "errors": a_errs})
        errors.extend(a_errs)
    cand_ref = candidate.get("reference")
    if isinstance(cand_ref, dict) and any(k in cand_ref for k in ANCHOR_FIELDS):
        r_errs = checkAnchor(cand_ref, candidate, "candidate.reference", metric_rtol, metric_atol)
        anchor_checks.append({"source": "candidate.reference", "status": "pass" if not r_errs else "fail", "errors": r_errs})
        errors.extend(r_errs)

    # Numerical comparison (when inputs/work match, i.e. not an incompatible grid/steps experiment).
    if incompatibilities or (allowed & {"grid", "steps"}):
        metric_result = {"status": "unavailable", "maxAbsDiff": None, "maxRelDiff": None, "compared": 0}
    else:
        metric_result, m_errs = compareMetrics(baseline, candidate, metric_rtol, metric_atol)
        errors.extend(m_errs)

    # Timing comparison (never conflate null with 0).
    b_tstats = timingStats(baseline.get("samplesSeconds"))
    c_tstats = timingStats(candidate.get("samplesSeconds"))
    if b_tstats is None or c_tstats is None:
        timing_result = {
            "status": "unavailable",
            "baseline": b_tstats,
            "candidate": c_tstats,
            "ratioCandidateOverBaseline": None,
            "speedupBaselineOverCandidate": None,
            "warnRatio": timing_warn_ratio,
        }
    else:
        b_med = b_tstats["medianSeconds"]
        c_med = c_tstats["medianSeconds"]
        if b_med > 0.0 and c_med > 0.0:
            ratio = c_med / b_med
            speedup = b_med / c_med
        elif b_med == 0.0 and c_med == 0.0:
            ratio = 1.0
            speedup = 1.0
        else:
            ratio = None
            speedup = None
        slow = ratio is not None and ratio > timing_warn_ratio
        if slow:
            msg = (
                "timing slowdown %.3fx exceeds warn ratio %.3fx "
                "(shared-machine timing triggers investigation; baseline is never overwritten)"
                % (ratio, timing_warn_ratio)
            )
            if fail_on_timing:
                errors.append(msg)
            else:
                warnings.append(msg)
        timing_result = {
            "status": ("fail" if fail_on_timing else "investigate") if slow else "pass",
            "baseline": b_tstats,
            "candidate": c_tstats,
            "ratioCandidateOverBaseline": ratio,
            "speedupBaselineOverCandidate": speedup,
            "warnRatio": timing_warn_ratio,
        }

    # Memory comparison (never conflate null with 0).
    b_peak = baseline.get("peakBytes")
    c_peak = candidate.get("peakBytes")
    if b_peak is None or c_peak is None:
        memory_result = {
            "status": "unavailable",
            "baselineBytes": b_peak,
            "candidateBytes": c_peak,
            "deltaBytes": None,
            "ratio": None,
        }
    else:
        delta = c_peak - b_peak
        m_ratio = (float(c_peak) / float(b_peak)) if b_peak > 0 else (1.0 if c_peak == 0 else None)
        memory_result = {
            "status": "ok",
            "baselineBytes": b_peak,
            "candidateBytes": c_peak,
            "deltaBytes": delta,
            "ratio": m_ratio,
        }

    if errors:
        status = "fail"
        reason = errors[0]
    elif warnings:
        status = "investigate"
        reason = warnings[0]
    else:
        status = "pass"
        reason = None

    return {
        "schemaVersion": SCHEMA_VERSION,
        "caseId": candidate.get("caseId"),
        "createdUtc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "reason": reason,
        "baselineRevision": baseline.get("revision"),
        "candidateRevision": candidate.get("revision"),
        "allowDiff": sorted(allowed),
        "incompatibilities": incompatibilities,
        "anchorChecks": anchor_checks,
        "metrics": metric_result,
        "timing": timing_result,
        "memory": memory_result,
        "errors": errors,
        "warnings": warnings,
    }


def parseArgs(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare two qualification summary JSON files without modifying them.",
        allow_abbrev=False,
    )
    parser.add_argument("--baseline", required=True, help="baseline summary.json (read-only)")
    parser.add_argument("--candidate", required=True, help="candidate summary.json (read-only)")
    parser.add_argument("--anchor", default=None, help="optional anchor JSON file (read-only)")
    parser.add_argument("--allow-diff", nargs="*", default=[], choices=ALLOW_DIFF_CHOICES,
                        help="explicit experiment axes allowed to differ")
    parser.add_argument("--timing-warn-ratio", type=float, default=1.10,
                        help="candidate/baseline median timing ratio that triggers investigation")
    parser.add_argument("--fail-on-timing", action="store_true",
                        help="return exit code 1 when timing exceeds --timing-warn-ratio")
    parser.add_argument("--metric-rtol", type=float, default=1e-12)
    parser.add_argument("--metric-atol", type=float, default=1e-12)
    parser.add_argument("--out", default=None, help="optional path to write sanitized comparison JSON")
    return parser.parse_args(argv)


def main(argv=None):
    args = parseArgs(argv)
    root = Path(__file__).resolve().parent.parent
    try:
        if not math.isfinite(args.timing_warn_ratio) or args.timing_warn_ratio <= 0.0:
            raise ValueError("--timing-warn-ratio must be positive and finite")
        if not math.isfinite(args.metric_rtol) or args.metric_rtol < 0.0:
            raise ValueError("--metric-rtol must be non-negative and finite")
        if not math.isfinite(args.metric_atol) or args.metric_atol < 0.0:
            raise ValueError("--metric-atol must be non-negative and finite")

        base_path = Path(args.baseline).expanduser().resolve()
        cand_path = Path(args.candidate).expanduser().resolve()
        anchor_path = Path(args.anchor).expanduser().resolve() if args.anchor else None
        if args.out is not None:
            out_path = Path(args.out).expanduser().resolve()
            if out_path == base_path or out_path == cand_path or (anchor_path is not None and out_path == anchor_path):
                raise ValueError("--out must not overwrite --baseline, --candidate, or --anchor")
        else:
            out_path = None

        baseline = loadStrictJson(base_path, "baseline")
        candidate = loadStrictJson(cand_path, "candidate")
        anchor = loadStrictJson(anchor_path, "anchor") if anchor_path is not None else None
        report = compareRecords(
            baseline,
            candidate,
            anchor=anchor,
            allow_diff=args.allow_diff,
            timing_warn_ratio=args.timing_warn_ratio,
            fail_on_timing=args.fail_on_timing,
            metric_rtol=args.metric_rtol,
            metric_atol=args.metric_atol,
        )
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(sanitizeObject(report, root), indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
    except Exception as exc:
        print("fail: %s" % exc, file=sys.stderr)
        return 1

    print("%s: %s" % (report["status"], report["reason"] or "compatible and within tolerance"))
    return 0 if report["status"] in ("pass", "investigate") else 1


if __name__ == "__main__":
    sys.exit(main())
