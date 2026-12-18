# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
## \file
# \brief Verify the staged FissionGas CUDA frames, derived arrays and restart.
# \author Tommaso Barani

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

NX, NY = 16, 11
ATOMIC_VOLUME = 0.5  # the C++ fixture's value; rho_g/rho_v are c / Va
EVOLVED = tuple(f"u{a}" for a in range(5))
DERIVED = ("mu_g", "mu_v", "chi_g", "chi_v", "h", "rho_g", "rho_v")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read_reference(path, shape):
    """Parse the C++ sidecar: a text header then seven binary double arrays."""
    import numpy as np

    raw = path.read_bytes()
    lines = raw.split(b"\n", 4)
    require(len(lines) == 5, f"{path.name}: truncated reference header")
    require(lines[0] == b"ALOUETTE-FISSION-DERIVED 1",
            f"{path.name}: unexpected reference tag {lines[0]!r}")
    count, nx, ny, nz = (int(value) for value in lines[1].split())
    require((nx, ny, nz) == shape, f"{path.name}: reference shape {(nx, ny, nz)}")
    time = float(lines[2])
    names = tuple(lines[3].decode().split())
    require(names == DERIVED, f"{path.name}: reference names {names}")
    values = np.frombuffer(lines[4], dtype=np.float64)
    require(values.size == count * nx * ny * nz,
            f"{path.name}: {values.size} values for {count} x {nx} x {ny} x {nz}")
    return time, values.reshape(count, nz, ny, nx)


def verify(work, dimension):
    import h5py
    import numpy as np
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    shape = (NX, NY, 1 if dimension == "2" else 5)
    for fft in ("r2c", "c2c"):
        directory = work / fft
        with h5py.File(directory / "fission.h5", "r") as checkpoint:
            require(set(checkpoint) == set(EVOLVED),
                    f"{fft}: datasets {sorted(checkpoint)}")
            require(tuple(int(checkpoint.attrs[f"n{a}"]) for a in "xyz") == shape,
                    f"{fft}: checkpoint shape")
            stored = [checkpoint[name][:] for name in EVOLVED]
            time = float(checkpoint.attrs["time"])
            require(checkpoint.attrs["model"] == "fission_gas",
                    f"{fft}: checkpoint model")

        entries = ET.parse(directory / "fission.pvd").findall("./Collection/DataSet")
        require(len(entries) == 2, f"{fft}: expected two frames")
        require(float(entries[0].get("timestep")) == 0.0, f"{fft}: first frame time")
        require(abs(float(entries[1].get("timestep")) - time) < 1e-15,
                f"{fft}: last frame time is not the checkpoint clock")

        frames = []
        for index, entry in enumerate(entries):
            reader = vtk.vtkXMLImageDataReader()
            reader.SetFileName(str(directory / entry.get("file")))
            reader.Update()
            data = reader.GetOutput()
            require(tuple(data.GetDimensions()) == shape,
                    f"{fft}: frame {index} dimensions {data.GetDimensions()}")
            point = data.GetPointData()
            names = [point.GetArrayName(i) for i in range(point.GetNumberOfArrays())]
            require(names == list(EVOLVED) + list(DERIVED),
                    f"{fft}: frame {index} arrays {names}")
            arrays = {name: vtk_to_numpy(point.GetArray(name)) for name in names}
            for name, values in arrays.items():
                require(np.isfinite(values).all(),
                        f"{fft}: frame {index} {name} is not finite")

            reference_time, reference = read_reference(
                directory / f"derived_f{index}.bin", shape)
            require(abs(reference_time - float(entry.get("timestep"))) < 1e-15,
                    f"{fft}: frame {index} reference clock")
            # Not names only: every derived array must equal the same-step Host
            # callable reference the C++ test wrote for THIS frame.
            for column, name in enumerate(DERIVED):
                require(np.array_equal(arrays[name], reference[column].reshape(-1)),
                        f"{fft}: frame {index} {name} differs from the Host reference")

            # Independent teeth from the frame's own evolved arrays: the
            # switching weight and the two number densities are closed forms.
            eta = np.stack([arrays[f"u{p}"] for p in range(3)])
            q = np.sum(eta**2, axis=0)
            require(np.all(q > 0), f"{fft}: frame {index} switching denominator")
            np.testing.assert_allclose(arrays["h"], eta[0]**2 / q,
                                       rtol=1e-14, atol=1e-14,
                                       err_msg=f"{fft}: frame {index} h weight")
            require(np.array_equal(arrays["rho_g"], arrays["u3"] / ATOMIC_VOLUME),
                    f"{fft}: frame {index} gas number density")
            require(np.array_equal(arrays["rho_v"], arrays["u4"] / ATOMIC_VOLUME),
                    f"{fft}: frame {index} vacancy number density")
            require(np.all(arrays["chi_g"] > 0) and np.all(arrays["chi_v"] > 0),
                    f"{fft}: frame {index} lost positive susceptibility")
            frames.append(arrays)

        # The final frame is the checkpoint state, array for array.
        for name, dataset in zip(EVOLVED, stored):
            require(frames[1][name].tobytes() == np.ascontiguousarray(dataset).ravel().tobytes(),
                    f"{fft}: assembled final {name} differs from the HDF5 checkpoint")

        # The derived buffers are owned by the series and refilled per frame:
        # a stale array would repeat frame 0 and fail the per-frame reference.
        moved = max(float(np.max(np.abs(frames[1][name] - frames[0][name])))
                    for name in DERIVED)
        require(moved > 1e-9, f"{fft}: derived arrays did not move between frames")
        print(f"PASS real VTK {fft}: {len(EVOLVED)} evolved and {len(DERIVED)} fresh "
              "derived arrays in both frames; frame 1 equals the HDF5 checkpoint; "
              f"derived moved by {moved:.3e}")
    print("PASS FissionGas CUDA staged I/O: r2c and c2c frames validated by the real reader")


def main(executable, dimension):
    with tempfile.TemporaryDirectory(prefix="g8_fission_", dir=Path.cwd()) as work:
        subprocess.run([executable, work, dimension], check=True, timeout=120)
        clean = {key: value for key, value in os.environ.items()
                 if key not in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")}
        subprocess.run(["/usr/bin/python3", __file__, "verify", work, dimension],
                       env=clean, check=True)


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify(Path(sys.argv[2]), sys.argv[3])
    else:
        main(*sys.argv[1:])
