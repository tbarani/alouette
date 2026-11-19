# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
## \file
# \brief Check staged CUDA pore fields with the real parallel VTK reader.
# \author Tommaso Barani

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


def verify(work, nz):
    import h5py
    import numpy as np
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    nx, ny = 16, 11
    evolved = ("phi", "T", "rho")
    derived = ("psi", "mu", "rho_eq", "chi", "M_psi")
    modes = ("frozen", "transient", "affine") if nz == 1 else ("frozen", "transient")
    for mode in modes:
        for fft in ("r2c", "c2c"):
            directory = work / mode / fft
            entries = ET.parse(directory / "pore.pvd").findall("./Collection/DataSet")
            np.testing.assert_allclose([float(e.get("timestep")) for e in entries],
                                       [0, 8 * 0.011], rtol=0, atol=1e-15)
            frames = []
            for entry in entries:
                reader = vtk.vtkXMLPImageDataReader()
                reader.SetFileName(str(directory / entry.get("file")))
                reader.Update()
                data = reader.GetOutput()
                if data.GetDimensions() != (nx, ny, nz):
                    raise RuntimeError(f"{mode}/{fft}: wrong dimensions {data.GetDimensions()}")
                point = data.GetPointData()
                names = evolved + derived + (("Theta",) if mode == "affine" else ())
                if set(names) != {point.GetArrayName(i)
                                  for i in range(point.GetNumberOfArrays())}:
                    raise RuntimeError(f"{mode}/{fft}: missing or unexpected frame arrays")
                fields = {a: vtk_to_numpy(point.GetArray(a)).reshape(nz, ny, nx) for a in names}
                if not all(np.isfinite(values).all() for values in fields.values()):
                    raise RuntimeError(f"{mode}/{fft}: non-finite frame")

                # Closed forms at the fixture's nondimensional parameters;
                # no model callable or sidecar supplies a reference value.
                phi, temperature, rho = (fields[a] for a in evolved)
                theta = temperature
                if mode == "affine":
                    y = 0.13 + np.arange(ny)[None, :, None] * (5.3 / ny)
                    theta = temperature - 0.05 * (y - 5.3 / 2)
                    np.testing.assert_allclose(fields["Theta"], theta, rtol=0, atol=2e-14)
                p = np.clip(phi**3 * (10 - 15 * phi + 6 * phi**2), 0, 1)
                vapor = np.exp(-1 / theta) / theta
                rho_eq = p * 1e-3 + (1 - p) * vapor
                chi = (1 - p + p / 1e4) * vapor / theta
                psi_eq = np.log(vapor) - 1.5 * np.log(2 * np.pi * theta)
                psi = psi_eq + (rho - rho_eq) / (theta * chi)
                for name, expected in zip(derived, (psi, theta * psi, rho_eq, chi, (1 - p) * vapor)):
                    np.testing.assert_allclose(fields[name], expected, rtol=0, atol=2e-13,
                                               err_msg=f"{mode}/{fft}: {name}")
                frames.append(fields)

            with h5py.File(directory / "pore.h5", "r") as checkpoint:
                for a, name in enumerate(evolved):
                    if frames[-1][name].tobytes() != checkpoint[f"u{a}"][:].tobytes():
                        raise RuntimeError(f"{mode}/{fft}: final {name} differs from HDF5")
            moved = float(np.max(np.abs(frames[-1]["rho_eq"] - frames[0]["rho_eq"])))
            if moved < 1e-6:
                raise RuntimeError(f"{mode}/{fft}: derived-field freshness fixture did not move")
            print(f"PASS real parallel VTK pore {mode}/{fft}: {len(names)} arrays, "
                  f"frame-local constitutive values, final evolved bytes match HDF5; "
                  f"max change in rho_eq={moved:.3e}")


def main(launcher, executable, dim, ranks):
    with tempfile.TemporaryDirectory(prefix="g8_pore_", dir=Path.cwd()) as work:
        subprocess.run([launcher, "-np", ranks, executable, f"pore_{dim}d", work],
                       check=True, timeout=120)
        clean = {k: v for k, v in os.environ.items()
                 if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")}
        subprocess.run(["/usr/bin/python3", __file__, "verify", work,
                        ranks if dim == "3" else "1"], env=clean, check=True)


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        main(*sys.argv[1:])
