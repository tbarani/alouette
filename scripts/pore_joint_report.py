#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""
\file
\brief Read real VTK pore frames, measure reflected closed contours and plot a movie.
\author Tommaso Barani
"""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from pore_contour_metrics import contours, select_pore


def frame(path):
    """Read an actual serial/parallel VTK frame; require complete finite arrays."""
    reader = vtk.vtkXMLPImageDataReader() if path.suffix == ".pvti" else vtk.vtkXMLImageDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    image = reader.GetOutput()
    nx, ny, nz = image.GetDimensions()
    if nz != 1 or nx < 2 or ny < 2 or reader.GetErrorCode():
        raise ValueError(f"invalid VTK geometry: {path}")
    fields = {}
    for key in ("phi", "T", "psi", "rho"):
        array = image.GetPointData().GetArray(key)
        if array is None:
            raise ValueError(f"missing VTK array {key}")
        data = vtk_to_numpy(array).reshape(ny, nx)
        if not np.isfinite(data).all():
            raise ValueError(f"nonfinite {key}")
        fields[key] = data.copy()
    return image.GetOrigin(), image.GetSpacing(), fields


def contour(phi, origin, spacing, reflect=True, seed=None):
    """Reflect cell-centre samples (half-pore) or use a full-pore array as is."""
    ny, nx = phi.shape
    x = origin[0] + spacing[0] * np.arange(nx)
    y = origin[1] + spacing[1] * np.arange(ny)
    return select_pore(contours(phi, x, y, symmetry="cell" if reflect else None), seed=seed)


def self_test():
    """Check translated reflected circles, refinement and open-contour refusal."""
    for offset in (0, .25, .5):
        last = None
        for nx in (32, 64, 128, 256):
            dx = 1/nx
            x = (np.arange(nx)+.5)*dx
            y = (np.arange(2*nx)+.5)*dx
            cx, cy, radius = 1, 1+offset*dx, .35
            r = np.hypot(x[None, :]-cx, y[:, None]-cy)
            phi = .5+.5*np.tanh((r-radius)/.025)
            result, _ = contour(phi, (dx/2, dx/2, 0), (dx, dx, 1))
            error = abs(result["area_m2"]/(np.pi*radius**2)-1)
            if last is not None and not error < last:
                raise ValueError("analytic circle area did not converge")
            last = error
            if abs(result["centroid_y_m"]-cy) > dx**2:
                raise ValueError("translated circle centroid error")
        if last > 1e-4 or abs(result["circularity"]-1) > 1e-4:
            raise ValueError("refined circle contour inaccurate")
    try:
        contour(np.tile(np.linspace(0, 1, 20), (20, 1)), (0, 0, 0), (1, 1, 1))
    except ValueError:
        pass
    else:
        raise ValueError("open contour accepted")
    print("PASS reflected contour circles, translations, refinement and open-loop refusal")


def report(directory, movie=False, reflect=True, seed=None):
    """Write contour CSV/summary and optionally a compact animated contour GIF."""
    records = ET.parse(directory/"pore_bc.pvd").getroot().findall(".//DataSet")
    rows, curves = [], []
    for record in records:
        origin, spacing, fields = frame(directory/record.attrib["file"])
        row, xy = contour(fields["phi"], origin, spacing, reflect=reflect, seed=seed)
        row = {"time_s": float(record.attrib["timestep"]), **row}
        rows.append(row)
        curves.append(xy)
    if len(rows) < 2:
        raise ValueError("need at least initial and final frames")
    with (directory/"contour_metrics.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {"initial": rows[0], "final": rows[-1],
               "displacement_y_m": rows[-1]["centroid_y_m"]-rows[0]["centroid_y_m"],
               "relative_area_change": rows[-1]["area_m2"]/rows[0]["area_m2"]-1,
               "circularity_change": rows[-1]["circularity"]-rows[0]["circularity"],
               "width_height_ratio_change": rows[-1]["width_over_height"]-rows[0]["width_over_height"],
               "frames_read_with_vtk": len(rows),
               "scope": "exploratory contour observations; not physical/reference validation"}
    (directory/"contour_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    for i in np.linspace(0, len(curves)-1, min(6, len(curves)), dtype=int):
        xy = curves[i]*1e6
        ax.plot(xy[:, 0], xy[:, 1], label=f'{rows[i]["time_s"]*1e6:.3g} µs')
    ax.set(xlabel="x [µm] (reflected pore)", ylabel="y [µm]", aspect="equal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory/"pore_contours.png", dpi=160)
    plt.close(fig)
    if movie:
        from matplotlib.animation import FuncAnimation, PillowWriter
        fig, ax = plt.subplots(figsize=(6, 6))
        all_xy = np.concatenate(curves)*1e6
        low, high = all_xy.min(axis=0)-2, all_xy.max(axis=0)+2
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]),
               xlabel="x [µm]", ylabel="y [µm]", aspect="equal")
        line, = ax.plot([], [], lw=2)
        title = ax.set_title("")

        def update(i):
            line.set_data(curves[i][:, 0]*1e6, curves[i][:, 1]*1e6)
            title.set_text(f'Joint script-density demonstration — {rows[i]["time_s"]*1e6:.3f} µs')
            return line, title
        animation = FuncAnimation(fig, update, frames=len(curves), blit=False)
        animation.save(directory/"pore_motion.gif", writer=PillowWriter(fps=8))
        plt.close(fig)


def main():
    """Dispatch analytic self-check or VTK-frame contour reporting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--movie", action="store_true")
    parser.add_argument("--no-reflect", action="store_true",
                        help="full-pore frame; do not mirror across the right wall")
    parser.add_argument("--seed", nargs=2, type=float, metavar=("X", "Y"),
                        help="point in metres inside the tracked loop in every frame")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    if args.directory:
        report(args.directory, args.movie, reflect=not args.no_reflect, seed=args.seed)


if __name__ == "__main__":
    main()
