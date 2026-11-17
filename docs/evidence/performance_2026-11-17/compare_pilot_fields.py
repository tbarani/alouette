#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file compare_pilot_fields.py
\brief Numerically compare the saved 32-rank, 200x2400 pilot fields.
\author Tommaso Barani
"""
from pathlib import Path
import csv
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np

root = Path(sys.argv[1])
result = {}
for tag in ("long", "long200"):
    baseline = root / f"perf_{tag}_baseline"
    candidate = root / f"perf_{tag}_candidate"
    fields = {}
    for rank in range(32):
        filename = f"pore_bc_000001_r{rank}.vti"
        arrays = []
        for folder in (baseline, candidate):
            arrays.append({
                x.attrib["Name"]: np.fromstring(x.text, sep=" ")
                for x in ET.parse(folder / filename).findall(".//PointData/DataArray")
            })
        assert arrays[0].keys() == arrays[1].keys()
        for key, x in arrays[0].items():
            y = arrays[1][key]
            assert x.size == y.size
            assert x.size == 200 * (75 + (rank != 31))
            # Omit the duplicated output halo row; each physical cell once.
            x, y = x[:200*75], y[:200*75]
            assert np.isfinite(x).all() and np.isfinite(y).all()
            d = np.abs(x-y)
            z = fields.setdefault(key, {"max_abs": 0., "scale": 0., "sum_squared": 0.,
                                       "different": 0, "count": 0})
            z["max_abs"] = max(z["max_abs"], float(d.max()))
            z["scale"] = max(z["scale"], float(np.abs(x).max()))
            z["sum_squared"] += float(d @ d)
            z["different"] += int(np.count_nonzero(d))
            z["count"] += x.size
    for z in fields.values():
        assert z["count"] == 200*2400
        z["rms"] = (z.pop("sum_squared") / z["count"])**.5
        z["relative_to_max_field"] = z["max_abs"] / z["scale"]
    with (baseline / "diagnostics.csv").open() as f:
        a = list(csv.DictReader(f))
    with (candidate / "diagnostics.csv").open() as f:
        b = list(csv.DictReader(f))
    assert len(a) == len(b)
    assert all(x["time"] == y["time"] for x, y in zip(a, b))
    diagnostics = {}
    for key in a[0]:
        delta = [abs(float(x[key])-float(y[key])) for x, y in zip(a, b)]
        index = max(range(len(delta)), key=delta.__getitem__)
        diagnostics[key] = {"max_abs": delta[index], "step": index+1,
                            "baseline": float(a[index][key]),
                            "candidate": float(b[index][key])}
    result[tag] = {"fields": fields, "diagnostics": diagnostics}
print(json.dumps(result, indent=2))
