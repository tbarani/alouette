# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file pore_contour_metrics.py
\brief Verify pore contour geometry, topology and selection independently of VTK.
\author Tommaso Barani
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from pore_contour_metrics import contours, select_pore


def analytic_shapes():
    theta = (np.arange(32768) + .5) * (2*np.pi / 32768)
    for symmetry, rx, ry in ((None, .23, .23), (None, .22, .31),
                             ("cell", .23, .23), ("node", .23, .23)):
        area = np.pi * rx * ry
        perimeter = 2*np.pi * np.hypot(rx*np.sin(theta), ry*np.cos(theta)).mean()
        circularity = 4*np.pi * area / perimeter**2
        for offset in (0, .25, .5):
            prev = None
            for n in (32, 64, 128, 256):
                dx = 1/n
                if symmetry == "node":
                    x = np.arange(n + 1)*dx
                else:
                    x = (np.arange(n) + .5)*dx
                y = (np.arange(n) + .5)*dx
                cx = 1 if symmetry else .5 + offset*dx
                cy = .5 + offset*dx
                phi = ((x[None, :] - cx)/rx)**2 + ((y[:, None] - cy)/ry)**2 - 1
                m, _ = select_pore(contours(phi, x, y, symmetry=symmetry, level=0))
                err = np.abs([m["area_m2"]/area-1, m["perimeter_m"]/perimeter-1,
                              m["circularity"]/circularity-1])
                assert abs(m["centroid_x_m"] - cx) < dx**2
                assert abs(m["centroid_y_m"] - cy) < dx**2
                if prev is not None:
                    assert (err < prev).all(), (symmetry, offset, n, err, prev)
                prev = err
            assert max(err) < 5e-4, (symmetry, offset, err)
            print(f"{symmetry=} {rx=} {ry=} {offset=}: final relative errors {err}")


def refuses(fn, message):
    try:
        fn()
    except ValueError as error:
        assert message in str(error)
    else:
        raise AssertionError(f"expected refusal: {message}")


def topology():
    x = np.arange(4.)
    # Opposite signs of ac-bd give one joined low region or two separated ones.
    f = np.ones((4, 4))
    for diag, count in ((-2., 1), (-.5, 2)):
        f[1, 1] = f[2, 2] = diag
        for field in (f, f[:, ::-1]):
            assert len(contours(field, x, x, level=0)) == count
    f[1, 1] = f[2, 2] = -1
    refuses(lambda: contours(f, x, x, level=0), "bilinear saddle")
    refuses(lambda: contours(np.tile(x - 1.5, (4, 1)), x, x, level=0), "open")

    x = np.linspace(0, 1, 64)
    y = x[:, None] - .5
    phi = np.minimum((x-.25)**2+y*y-.1**2, (x-.75)**2+y*y-.14**2)
    loops = contours(phi, x, x, level=0)
    assert len(loops) == 2
    refuses(lambda: select_pore(loops), "found 2")
    refuses(lambda: select_pore(loops, seed=(.5, .5)), "found 0")
    small, _ = select_pore(loops, seed=(.25, .5))
    large, _ = select_pore(loops, seed=(.75, .5))
    assert small["area_m2"] < large["area_m2"]


if __name__ == "__main__":
    analytic_shapes()
    topology()
