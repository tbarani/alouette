#!/usr/bin/env python3
"""P4 2026-11-10 summary: per-row medians, spread and B->C deltas, including
the confirmation round and the triage-specific comparisons."""
import csv
import json
import os
import statistics

VOL = "/tmp/opencode/p4_2026-11-10"


def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            r["sample"] = int(r["sample"])
            r["wall_s"] = float(r["wall_s"]) if r["wall_s"] else None
            r["rss_kB_per_rank"] = (int(r["rss_kB_per_rank"])
                                    if r["rss_kB_per_rank"] else None)
            r["sum_rss_kB"] = int(r["sum_rss_kB"]) if r["sum_rss_kB"] else None
            r["exit"] = int(r["exit"])
            rows.append(r)
    return rows


def st(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    med = statistics.median(vals)
    lo, hi = min(vals), max(vals)
    return {"n": len(vals), "median": med, "min": lo, "max": hi,
            "spread": hi - lo,
            "spread_pct": (100.0 * (hi - lo) / med) if med else None}


def collect(rows, row, build, metric):
    key = {"wall": "wall_s", "rss_max_rank": "rss_kB_per_rank",
           "rss_sum": "sum_rss_kB"}[metric]
    return [r[key] for r in rows
            if r["row"] == row and r["build"] == build and r["sample"] >= 1]


def main():
    main_rows = load(os.path.join(VOL, "samples.csv"))
    conf_rows = load(os.path.join(VOL, "confirm", "samples.csv"))
    out = {"rounds": {"main": {}, "confirm": {}, "pooled": {}},
           "triage": {}, "w4b": {}, "checkpoint": {}}
    names = sorted({r["row"] for r in main_rows if r["sample"] >= 1})
    for name in names:
        entry = {"wall": {}, "rss_max_rank": {}, "rss_sum": {}}
        for build in ("B", "C"):
            for metric in ("wall", "rss_max_rank", "rss_sum"):
                entry[metric][build] = {
                    "main": st(collect(main_rows, name, build, metric)),
                    "confirm": st(collect(conf_rows, name, build, metric)),
                }
                pooled = collect(main_rows, name, build, metric) + \
                    collect(conf_rows, name, build, metric)
                entry[metric][build]["pooled"] = st(pooled)
        for metric in ("wall", "rss_max_rank", "rss_sum"):
            for rnd in ("main", "confirm", "pooled"):
                b = entry[metric].get("B", {}).get(rnd)
                c = entry[metric].get("C", {}).get(rnd)
                if b and c and b["median"]:
                    entry.setdefault("B_to_C_pct", {}).setdefault(rnd, {})[
                        metric] = 100.0 * (c["median"] - b["median"]) / b["median"]
        out["rounds"]["main"][name] = entry
    # The pooled map above duplicates; keep a compact main/confirm table.
    # Triage specifics.
    def med(rows, row, build, metric="wall"):
        return st(collect(rows, row, build, metric))
    for name in ("T1_fft_roundtrip", "W5a_checkpoint", "W2a_m4_anderson"):
        part = {}
        for rnd, rows in (("main", main_rows), ("confirm", conf_rows)):
            part[rnd] = {b: med(rows, name, b) for b in ("B", "C")}
            if part[rnd]["B"] and part[rnd]["C"]:
                part[rnd]["delta_pct"] = 100.0 * (
                    part[rnd]["C"]["median"] - part[rnd]["B"]["median"]) / \
                    part[rnd]["B"]["median"]
        all_b = collect(main_rows, name, "B", "wall") + \
            collect(conf_rows, name, "B", "wall")
        all_c = collect(main_rows, name, "C", "wall") + \
            collect(conf_rows, name, "C", "wall")
        part["pooled"] = {"B": st(all_b), "C": st(all_c),
                          "delta_pct": 100.0 * (statistics.median(all_c)
                                                - statistics.median(all_b))
                          / statistics.median(all_b)}
        out["triage"][name] = part
    # W5b checkpoint write-vs-none.
    for np in (1, 2, 4):
        for build in ("B", "C"):
            part = {}
            for variant in ("none", "warm", "fresh"):
                s = med(main_rows, f"W5b_np{np}_{variant}", build)
                part[variant] = s
            if part["none"]:
                base = part["none"]["median"]
                for variant in ("warm", "fresh"):
                    if part[variant]:
                        part[variant + "_minus_none_pct"] = 100.0 * (
                            part[variant]["median"] - base) / base
            out["checkpoint"][f"np{np}_{build}"] = part
    # W4b ratios.
    for build in ("B", "C"):
        r = med(main_rows, "W4b_r2c_np1_omp4", build)
        c = med(main_rows, "W4b_c2c_np1_omp4", build)
        rr = med(main_rows, "W4b_r2c_np1_omp4", build, "rss_max_rank")
        rc = med(main_rows, "W4b_c2c_np1_omp4", build, "rss_max_rank")
        out["w4b"][build] = {
            "r2c_wall": r, "c2c_wall": c,
            "wall_ratio": r["median"] / c["median"],
            "wall_bar_le_0.8": r["median"] <= 0.8 * c["median"],
            "r2c_rss": rr, "c2c_rss": rc,
            "rss_ratio": rr["median"] / rc["median"],
            "rss_bar_le_0.75": rr["median"] <= 0.75 * rc["median"],
        }
    # W4b fixed-CLI measurement (the c2c flag was unreachable; see the
    # defect note). The instrument builds are measurement-only.
    for tag in ("B", "C"):
        p = os.path.join(VOL, "w4b_fixed", "summary.json")
        if os.path.exists(p):
            out.setdefault("w4b_fixed", {})[tag] = json.load(open(p))[tag]
        p = os.path.join(VOL, "bench_r2c_fixed", f"summary_{tag}.json")
        if os.path.exists(p):
            out.setdefault("bench_r2c_fixed", {})[tag] = json.load(open(p))
    with open(os.path.join(VOL, "summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    lines = ["# P4 summary (2026-11-10)", "",
             "Times in seconds; RSS in kB (max per rank). Deltas are candidate "
             "minus baseline, percent of the baseline median.", "",
             "| row | B median (main) | C median (main) | delta main % | "
             "B pooled | C pooled | delta pooled % | spread C pooled % |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in names:
        e = out["rounds"]["main"][name]
        bm = e["wall"]["B"].get("main")
        cm = e["wall"]["C"].get("main")
        bp = e["wall"]["B"].get("pooled")
        cp = e["wall"]["C"].get("pooled")
        dm = e["B_to_C_pct"].get("main", {}).get("wall") if "B_to_C_pct" in e else None
        dp = e["B_to_C_pct"].get("pooled", {}).get("wall") if "B_to_C_pct" in e else None
        if bm and cm and cp:
            lines.append(
                f"| {name} | {bm['median']:.4f} | {cm['median']:.4f} | "
                f"{dm:+.1f} | {bp['median']:.4f} | {cp['median']:.4f} | "
                f"{dp:+.1f} | {cp['spread_pct']:.1f} |")
        elif cp:
            lines.append(
                f"| {name} | n/a | n/a | n/a | n/a | {cp['median']:.4f} | "
                f"n/a | {cp['spread_pct']:.1f} |")
    lines += ["", "## r2c vs c2c with the measurement-only c2c CLI fix", "",
              "The frozen tree's `--fft c2c` silently selects r2c (defect "
              "recorded in P4_REPORT.md). These rows use a /tmp instrument "
              "with only that one-line selection fix; the source tree is "
              "unchanged.", "",
              "| workload | build | r2c wall s | c2c wall s | wall ratio "
              "(bar <=0.8) | r2c RSS kB | c2c RSS kB | RSS ratio "
              "(bar <=0.75) |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for tag, row_name in (("B", "W4bF_..._np1_omp4"), ("C", "W4bF_..._np1_omp4")):
        w = out.get("w4b_fixed", {}).get(tag)
        if w:
            lines.append(
                f"| W4b pf256 np1 OMP4 | {tag} | {w['r2c_wall_median']:.2f} | "
                f"{w['c2c_wall_median']:.2f} | {w['wall_ratio']:.3f} "
                f"({'PASS' if w['wall_bar_le_0.8'] else 'FAIL'}) | "
                f"{w['r2c_rss_median']:.0f} | {w['c2c_rss_median']:.0f} | "
                f"{w['rss_ratio']:.3f} "
                f"({'PASS' if w['rss_bar_le_0.75'] else 'FAIL'}) |")
    for tag in ("B", "C"):
        b = out.get("bench_r2c_fixed", {}).get(tag)
        if not b:
            continue
        for np in ("1", "4"):
            x = b[f"np{np}"]
            lines.append(
                f"| bench_r2c 512^2 np{np} OMP1 | {tag} | {x['wall']:.2f} | "
                f"{x['c2c_wall']:.2f} | {x['wall_ratio']:.3f} "
                f"({'PASS' if x['wall_ratio'] <= 0.8 else 'FAIL'}) | "
                f"{x['rss']:.0f} | {x['c2c_rss']:.0f} | "
                f"{x['rss_ratio']:.3f} "
                f"({'PASS' if x['rss_ratio'] <= 0.75 else 'FAIL'}) |")
    with open(os.path.join(VOL, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("summary.json / summary.md written")


if __name__ == "__main__":
    main()
