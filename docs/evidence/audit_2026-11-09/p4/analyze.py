#!/usr/bin/env python3
"""P4 2026-11-10 analysis: medians, B->C deltas, numerical validation."""
import csv
import json
import os
import re
import statistics

VOL = "/tmp/opencode/p4_2026-11-10"
LOGS = os.path.join(VOL, "logs")


def load_samples():
    rows = []
    with open(os.path.join(VOL, "samples.csv")) as f:
        for r in csv.DictReader(f):
            r["sample"] = int(r["sample"])
            r["wall_s"] = float(r["wall_s"]) if r["wall_s"] else None
            r["rss_kB_per_rank"] = (int(r["rss_kB_per_rank"])
                                    if r["rss_kB_per_rank"] else None)
            r["sum_rss_kB"] = int(r["sum_rss_kB"]) if r["sum_rss_kB"] else None
            r["exit"] = int(r["exit"])
            rows.append(r)
    return rows


def stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    med = statistics.median(vals)
    lo, hi = min(vals), max(vals)
    return {"n": len(vals), "median": med, "min": lo, "max": hi,
            "spread": hi - lo,
            "spread_pct": (100.0 * (hi - lo) / med) if med else None}


def logtext(row, build, sample):
    p = os.path.join(LOGS, f"{row}__{build}__s{sample}.log")
    if not os.path.exists(p):
        return ""
    with open(p, errors="replace") as f:
        return f.read()


def rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def parse_w4(row, build, sample):
    t = logtext(row, build, sample)
    f = re.search(r"Lyapunov F\s*=\s*(\S+)", t)
    m = re.search(r"field 0 mean\s*=\s*(\S+)", t)
    if not f or not m:
        return None
    return {"F": float(f.group(1)), "mean": float(m.group(1)),
            "F_str": f.group(1), "mean_str": m.group(1)}


def main():
    rows = load_samples()
    measured = [r for r in rows if r["sample"] >= 1]
    out = {"measured_runs": len(measured),
           "nonzero_exits": [],
           "missing_samples": [],
           "summary": {},
           "w4_numeric": {},
           "w4b_numeric": {},
           "w5b_numeric": {},
           "anderson": {},
           "iterate_guards": {},
           "r2c_thresholds": {},
           "checkpoint": {}}
    for r in measured:
        if r["exit"] != 0:
            out["nonzero_exits"].append({
                "row": r["row"], "build": r["build"], "sample": r["sample"],
                "exit": r["exit"]})
    keys = sorted({(r["row"], r["build"]) for r in measured})
    for row, build in keys:
        sel = [r for r in measured if r["row"] == row and r["build"] == build]
        if len(sel) != 5:
            out["missing_samples"].append({"row": row, "build": build,
                                           "n": len(sel)})
        out["summary"].setdefault(row, {})[build] = {
            "wall": stats([r["wall_s"] for r in sel]),
            "rss_max_rank": stats([r["rss_kB_per_rank"] for r in sel]),
            "rss_sum": stats([r["sum_rss_kB"] for r in sel]),
        }
    # B -> C deltas
    for row, per in out["summary"].items():
        if "B" in per and "C" in per:
            for metric in ("wall", "rss_max_rank", "rss_sum"):
                b = per["B"][metric]["median"] if per["B"][metric] else None
                c = per["C"][metric]["median"] if per["C"][metric] else None
                per.setdefault("B_to_C_pct", {})[metric] = (
                    None if not b or not c else 100.0 * (c - b) / b)

    # ---- W4 / W4b numerical validation -----------------------------------
    def numeric_group(prefix, rows_np):
        result = {"per_build_np": {}, "cross_build": {},
                  "cross_np": []}
        for np in rows_np:
            if prefix == "W4":
                row = f"W4_pf256_np{np}"
            else:
                row = f"W4b_{rows_np[np]}_np1_omp4"
            for build in ("B", "C"):
                vals = [parse_w4(row, build, s) for s in range(1, 6)]
                if any(v is None for v in vals):
                    continue
                result["per_build_np"][f"{build}_np{np}"] = vals
                result["per_build_np"][f"{build}_np{np}_F_median"] = \
                    statistics.median([v["F"] for v in vals])
                result["per_build_np"][f"{build}_np{np}_mean_median"] = \
                    statistics.median([v["mean"] for v in vals])
            bvals = result["per_build_np"].get(f"B_np{np}")
            cvals = result["per_build_np"].get(f"C_np{np}")
            if bvals and cvals:
                result["cross_build"][f"np{np}"] = {
                    "F_max_rel": max(rel(b["F"], c["F"])
                                     for b, c in zip(bvals, cvals)),
                    "mean_max_rel": max(rel(b["mean"], c["mean"])
                                        for b, c in zip(bvals, cvals)),
                    "F_strings_equal": all(b["F_str"] == c["F_str"]
                                           for b, c in zip(bvals, cvals)),
                    "mean_strings_equal": all(b["mean_str"] == c["mean_str"]
                                              for b, c in zip(bvals, cvals)),
                }
        keys_np = sorted(result["per_build_np"].keys())
        for build in ("B", "C"):
            base = [v for k, v in result["per_build_np"].items()
                    if k.startswith(build + "_np") and not k.endswith("median")]
            for np_a in rows_np:
                for np_b in rows_np:
                    if np_a >= np_b:
                        continue
                    a = result["per_build_np"].get(f"{build}_np{np_a}")
                    b = result["per_build_np"].get(f"{build}_np{np_b}")
                    if a and b:
                        result["cross_np"].append({
                            "build": build, "np_a": np_a, "np_b": np_b,
                            "F_max_rel": max(rel(x["F"], y["F"])
                                             for x, y in zip(a, b)),
                            "mean_max_rel": max(rel(x["mean"], y["mean"])
                                                for x, y in zip(a, b)),
                            "F_strings_equal": all(x["F_str"] == y["F_str"]
                                                   for x, y in zip(a, b)),
                            "mean_strings_equal": all(
                                x["mean_str"] == y["mean_str"]
                                for x, y in zip(a, b)),
                        })
        return result

    out["w4_numeric"] = numeric_group("W4", {1: None, 2: None, 4: None})
    out["w4b_numeric"] = numeric_group("W4b", {1: "r2c"})
    # c2c is a separate row; validate it too.
    c2c = {}
    for build in ("B", "C"):
        vals = [parse_w4("W4b_c2c_np1_omp4", build, s) for s in range(1, 6)]
        c2c[build] = vals
    out["w4b_numeric"]["c2c_cross_build"] = {
        "F_max_rel": max(rel(a["F"], b["F"])
                         for a, b in zip(c2c["B"], c2c["C"])),
        "mean_max_rel": max(rel(a["mean"], b["mean"])
                            for a, b in zip(c2c["B"], c2c["C"])),
    }

    # ---- W5b numeric -----------------------------------------------------
    for np in (1, 2, 4):
        for variant in ("none", "warm", "fresh"):
            row = f"W5b_np{np}_{variant}"
            vals = {b: [parse_w4(row, b, s) for s in range(1, 6)]
                    for b in ("B", "C")}
            if any(v is None for b in vals for v in vals[b]):
                continue
            out["w5b_numeric"][row] = {
                "F_max_rel": max(rel(a["F"], c["F"])
                                 for a, c in zip(vals["B"], vals["C"])),
                "mean_max_rel": max(rel(a["mean"], c["mean"])
                                    for a, c in zip(vals["B"], vals["C"])),
            }

    # ---- m4.anderson -----------------------------------------------------
    def anderson(build, sample):
        t = logtext("W2a_m4_anderson", build, sample)
        aa = re.search(r"AA\s+\(use_anderson=true, AA\(5\)\): iterations=(\d+)"
                       r"\s+final_eta=([\d.eE+-]+)", t)
        pl = re.search(r"plain \(use_anderson=false\)\s+: iterations=(\d+)"
                       r"\s+final_eta=([\d.eE+-]+)", t)
        sp = re.search(r"speedup: plain / AA = (\d+) / (\d+) = ([\d.]+)", t)
        lam = re.search(r"lambda\*\(0,0\): AA=([\d.eE+-]+) plain=([\d.eE+-]+)"
                        r" measured_rel=([\d.eE+-]+)", t)
        if not (aa and pl and sp and lam):
            return None
        return {"aa_iter": int(aa.group(1)), "aa_eta": float(aa.group(2)),
                "plain_iter": int(pl.group(1)), "plain_eta": float(pl.group(2)),
                "speedup": float(sp.group(3)),
                "lambda_rel": float(lam.group(3))}
    for build in ("B", "C"):
        vals = [anderson(build, s) for s in range(1, 6)]
        if any(v is None for v in vals):
            continue
        out["anderson"][build] = {
            "samples": vals,
            "aa_iter_median": statistics.median([v["aa_iter"] for v in vals]),
            "plain_iter_median": statistics.median(
                [v["plain_iter"] for v in vals]),
            "speedup_median": statistics.median([v["speedup"] for v in vals]),
            "aa_eta_median": statistics.median([v["aa_eta"] for v in vals]),
            "plain_eta_median": statistics.median(
                [v["plain_eta"] for v in vals]),
            "lambda_rel_max": max(v["lambda_rel"] for v in vals),
        }

    # ---- W1b iterate guards ---------------------------------------------
    for row in ("W1b_iterate_mean", "W1b_iterate_curl"):
        vals = []
        for s in range(1, 6):
            t = logtext(row, "C", s)
            m = re.search(r"iterations=(\d+) residual=([\d.eE+-]+)", t)
            if m:
                vals.append({"iterations": int(m.group(1)),
                             "residual": float(m.group(2))})
        out["iterate_guards"][row] = vals

    # ---- W4b r2c thresholds ---------------------------------------------
    for build in ("B", "C"):
        r = out["summary"].get("W4b_r2c_np1_omp4", {}).get(build)
        c = out["summary"].get("W4b_c2c_np1_omp4", {}).get(build)
        if r and c:
            wr = r["wall"]["median"]
            wc = c["wall"]["median"]
            rr = r["rss_max_rank"]["median"]
            rc = c["rss_max_rank"]["median"]
            out["r2c_thresholds"][build] = {
                "r2c_wall_median": wr, "c2c_wall_median": wc,
                "wall_ratio": wr / wc, "wall_le_0.8": wr <= 0.8 * wc,
                "r2c_rss_median": rr, "c2c_rss_median": rc,
                "rss_ratio": rr / rc, "rss_le_0.75": rr <= 0.75 * rc,
            }

    # ---- checkpoint files -----------------------------------------------
    ck = []
    p = os.path.join(VOL, "checkpoint_files.csv")
    if os.path.exists(p):
        with open(p) as f:
            for r in csv.DictReader(f):
                ck.append({"row": r["row"], "build": r["build"],
                           "sample": int(r["sample"]), "bytes": int(r["bytes"]),
                           "exit": int(r["exit"])})
    out["checkpoint"]["files"] = ck
    sizes = {}
    for r in ck:
        if r["sample"] >= 1:
            sizes.setdefault(r["row"], {}).setdefault(r["build"], set()).add(
                r["bytes"])
    out["checkpoint"]["distinct_bytes"] = {
        row: {b: sorted(v) for b, v in per.items()}
        for row, per in sizes.items()}

    with open(os.path.join(VOL, "validation.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in
                      ("measured_runs", "nonzero_exits", "missing_samples")},
                     indent=2))
    print("validation.json written")


if __name__ == "__main__":
    main()
