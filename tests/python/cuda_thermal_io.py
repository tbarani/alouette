# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
## \file
# \brief Verify the staged periodic thermal CUDA frames with the real VTK reader.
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

    for fft in ("r2c", "c2c"):
        directory = work / fft
        entries = ET.parse(directory / "thermal.pvd").findall("./Collection/DataSet")
        np.testing.assert_allclose([float(e.get("timestep")) for e in entries],
                                   [0, 8 * 0.011], atol=1e-15, rtol=0)
        for entry in entries:
            reader = vtk.vtkXMLPImageDataReader()
            reader.SetFileName(str(directory / entry.get("file")))
            reader.Update()
            data = reader.GetOutput()
            if data.GetDimensions() != (16, 11, nz):
                raise RuntimeError(f"{fft}: wrong assembled dimensions {data.GetDimensions()}")
            fields = data.GetPointData()
            phi, H, T, alpha = (vtk_to_numpy(fields.GetArray(a))
                                for a in ("phi", "H", "T", "alpha"))
            h = phi**2 * (3 - 2 * phi)
            np.testing.assert_allclose(T, (H + 0.52 * h) / 1.75, atol=1e-13, rtol=0)
            np.testing.assert_allclose(alpha, 1.6 * h + 0.35 * (1 - h), atol=1e-13, rtol=0)
        with h5py.File(directory / "thermal.h5") as f:
            for field, key in ((phi, "u0"), (H, "u1")):
                if field.tobytes() != f[key][:].ravel().tobytes():
                    raise RuntimeError(f"{fft}: assembled final frame differs from {key} in HDF5")
        print(f"PASS real parallel VTK {fft}: fresh T/alpha in both frames, "
              "final phi/H exactly match the checkpoint")


def main(launcher, executable, dim, ranks):
    with tempfile.TemporaryDirectory(prefix="cuda_thermal_", dir=Path.cwd()) as work:
        subprocess.run([launcher, "-np", ranks, executable, f"thermal_{dim}d", work],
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
