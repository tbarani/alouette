# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file pore_contour_metrics.py
\brief Measure and select closed pore contours from Cartesian scalar samples.
\author Tommaso Barani
"""
import numpy as np


def contours(phi, x, y, *, symmetry=None, level=0.5):
    """Return (metrics, closed xy polygon) pairs, one per contour loop.

    Coordinates are sample positions, not domain extents. Symmetry is None,
    "cell" (wall half a spacing beyond the last x sample), or "node" (wall
    on the last sample). Areas are enclosed-loop areas, not net areas with
    holes subtracted.
    """
    phi, x, y = (np.asarray(a, dtype=float) for a in (phi, x, y))
    if (x.ndim != 1 or y.ndim != 1 or min(x.size, y.size) < 2
            or phi.shape != (y.size, x.size) or not np.isfinite(level)
            or not all(np.isfinite(a).all() for a in (phi, x, y))
            or not all((np.diff(a) > 0).all() for a in (x, y))):
        raise ValueError("expected finite Cartesian samples on increasing axes")
    if symmetry == "cell":
        wall = x[-1] + (x[-1] - x[-2]) / 2
        x = np.concatenate((x, 2 * wall - x[::-1]))
        phi = np.concatenate((phi, phi[:, ::-1]), axis=1)
    elif symmetry == "node":
        x = np.concatenate((x, 2 * x[-1] - x[-2::-1]))
        phi = np.concatenate((phi, phi[:, -2::-1]), axis=1)
    elif symmetry is not None:
        raise ValueError("symmetry must be None, 'cell' or 'node'")

    f = phi - level
    low = f < 0
    cells = np.argwhere((low[:-1, :-1] != low[:-1, 1:]) |
                        (low[:-1, :-1] != low[1:, :-1]) |
                        (low[:-1, :-1] != low[1:, 1:]))
    points, graph = {}, {}

    def crossing(a, b):
        # Grid indices are exact stitching keys, including crossings at vertices.
        a, b = sorted((a, b))
        fa, fb = f[a], f[b]
        key = (a, a) if fa == 0 else (b, b) if fb == 0 else (a, b)
        if key not in points:
            t = fa / (fa - fb)
            points[key] = (x[a[1]] + t * (x[b[1]] - x[a[1]]),
                           y[a[0]] + t * (y[b[0]] - y[a[0]]))
        return key

    for j, i in cells:
        # Edges 0..3 run around (bottom-left, bottom-right, top-right, top-left).
        corners = ((j, i), (j, i+1), (j+1, i+1), (j+1, i))
        edges = {}
        for e, a in enumerate(corners):
            b = corners[(e+1) % 4]
            if low[a] != low[b]:
                edges[e] = crossing(a, b)
        if len(edges) == 4:
            # Bilinear asymptotic decider: the sign of ac-bd selects the
            # connected diagonal. A level exactly through the saddle has
            # no unique pair of simple contours.
            a, b, c, d = (f[p] for p in corners)
            q = a*c - b*d
            if q == 0:
                raise ValueError("level passes through a bilinear saddle")
            pairs = ((0, 1), (2, 3)) if q > 0 else ((0, 3), (1, 2))
        else:
            pairs = (tuple(edges),)
        for e, g in pairs:
            a, b = edges[e], edges[g]
            if a != b:
                graph.setdefault(a, set()).add(b)
                graph.setdefault(b, set()).add(a)

    if any(len(neighbours) != 2 for neighbours in graph.values()):
        raise ValueError("open or non-manifold pore contour")
    loops = []
    visited = set()
    for start in sorted(graph):
        if start in visited:
            continue
        walk = [start]
        previous, current = start, min(graph[start])
        while current != start:
            walk.append(current)
            previous, current = current, next(p for p in graph[current] if p != previous)
        visited.update(walk)
        xy = np.asarray([points[k] for k in (*walk, start)])
        loops.append((_polygon_metrics(xy), xy))
    return loops


def _polygon_metrics(xy):
    """Use translated polygon arithmetic to avoid cancellation."""
    shift = xy[:-1].mean(axis=0)
    q = xy - shift
    a, b = q[:-1], q[1:]
    cross = a[:, 0]*b[:, 1] - b[:, 0]*a[:, 1]
    signed_area = cross.sum() / 2
    if signed_area == 0:
        raise ValueError("degenerate pore contour")
    centroid = ((a+b)*cross[:, None]).sum(axis=0) / (6*signed_area) + shift
    area = abs(signed_area)
    perimeter = np.linalg.norm(b-a, axis=1).sum()
    width, height = np.ptp(xy, axis=0)
    return {"area_m2": float(area), "centroid_x_m": float(centroid[0]),
            "centroid_y_m": float(centroid[1]), "perimeter_m": float(perimeter),
            "circularity": float(4*np.pi*area/perimeter**2),
            "width_m": float(width), "height_m": float(height),
            "width_over_height": float(width/height)}


def select_pore(loops, *, seed=None):
    """Require one loop, or select the unique loop containing a physical seed."""
    if seed is not None:
        x, y = seed
        if not (np.isfinite(x) and np.isfinite(y)):
            raise ValueError("pore seed must be finite")
        matches = []
        for loop in loops:
            poly = loop[1]
            a, b = poly[:-1], poly[1:]
            mask = (a[:, 1] > y) != (b[:, 1] > y)
            a, b = a[mask], b[mask]
            intersections = a[:, 0] + (y-a[:, 1])*(b[:, 0]-a[:, 0])/(b[:, 1]-a[:, 1])
            if np.count_nonzero(intersections > x) % 2:
                matches.append(loop)
        loops = matches
    if len(loops) != 1:
        raise ValueError(f"expected one selected closed pore contour, found {len(loops)}")
    return loops[0]
