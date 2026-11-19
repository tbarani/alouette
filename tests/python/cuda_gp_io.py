# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
## \file
# \brief Verify CUDA grand-potential CLI frames, recovered mu, and restart.
# \author Tommaso Barani

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

DT = 0.02
STEPS = 4
CA, CB, CHI_A, CHI_B = 0.62, 0.08, 0.8, 1.2


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def run(args, out, ckpt, execution, restart=None, steps=STEPS):
    command = [args.cli, "phase_field_run", "--model", str(args.model), "--steps", str(steps),
               "--dt", str(DT), "--out", str(out), "--fft", args.fft,
               "--snapshot-every", "2", "--checkpoint", str(ckpt), "--execution", execution]
    if restart:
        command += ["--restart", str(restart)]
    proc = subprocess.run(command, text=True, capture_output=True, timeout=120)
    require(proc.returncode == 0, f"failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return proc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli")
    parser.add_argument("root", type=Path)
    parser.add_argument("--dimension", type=int, choices=(2, 3), default=2)
    parser.add_argument("--fft", choices=("r2c", "c2c"), default="r2c")
    args = parser.parse_args()
    spec = json.loads((args.root / "free_energies" / "gp_fixture.json").read_text())
    nz = 1 if args.dimension == 2 else 4
    spec["grid"] = {"Nx": 24, "Ny": 18, "Nz": nz, "Lx": 6.0, "Ly": 5.0, "Lz": 3.0 if nz > 1 else 1.0}
    with tempfile.TemporaryDirectory(prefix="g8_gp_", dir=Path.cwd()) as tmp:
        work = Path(tmp)
        args.model = work / "gp.json"
        args.model.write_text(json.dumps(spec))
        run(args, work / "cuda", work / "cuda.h5", "cuda")
        run(args, work / "host_exact", work / "host_exact.h5", "host", restart=work / "cuda.h5", steps=0)
        run(args, work / "cuda_exact", work / "cuda_exact.h5", "cuda", restart=work / "cuda.h5", steps=0)
        env = {k: v for k, v in os.environ.items()
               if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")}
        subprocess.run(["/usr/bin/python3", __file__, "verify", str(work), str(args.dimension)],
                       env=env, check=True)


def verify(work, dimension):
    import h5py
    import numpy as np
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    nz = 1 if dimension == "2" else 4
    shape = (24, 18, nz)

    def read(label):
        with h5py.File(work / f"{label}.h5", "r") as f:
            require(set(f) == {"u0", "u1"}, f"{label}: datasets {set(f)}")
            require(tuple(int(f.attrs[f"n{a}"]) for a in "xyz") == shape, f"{label}: shape")
            require(abs(float(f.attrs["time"]) - STEPS * DT) < 1e-14,
                    f"{label}: time {float(f.attrs['time'])}")
            return np.stack([f["u0"][:], f["u1"][:]])

    cuda = read("cuda")
    require(read("host_exact").tobytes() == cuda.tobytes(), "Host restart changed CUDA GP bits")
    require(read("cuda_exact").tobytes() == cuda.tobytes(), "CUDA GP restart changed bits")
    print("PASS HDF5: GP checkpoint exact across Host and CUDA restarts")

    out = work / "cuda"
    entries = ET.parse(out / "gp_fixture.pvd").findall("./Collection/DataSet")
    require(len(entries) == 2, "expected two frames")
    worst_mu = 0.0
    for entry in entries:
        reader = vtk.vtkXMLImageDataReader()
        reader.SetFileName(str(out / entry.get("file")))
        reader.Update()
        point = reader.GetOutput().GetPointData()
        require(point.GetNumberOfArrays() == 3, "expected u0,u1,mu")
        names = [point.GetArrayName(i) for i in range(3)]
        require(names == ["u0", "u1", "mu"], names)
        u0 = vtk_to_numpy(point.GetArray("u0"))
        u1 = vtk_to_numpy(point.GetArray("u1"))
        mu = vtk_to_numpy(point.GetArray("mu"))
        h = u0 * u0 * (3 - 2 * u0)
        c_eq = h * CA + (1 - h) * CB
        chi = h * CHI_A + (1 - h) * CHI_B
        expected = (u1 - c_eq) / chi
        worst_mu = max(worst_mu, float(np.max(np.abs(mu - expected))))
        require(worst_mu < 1e-12, f"frame mu wrong: {worst_mu:.3e}")
        require(np.isfinite(mu).all(), "nonfinite mu")
    print(f"PASS real VTK: two GP frames carry u0,u1,mu; max mu formula error {worst_mu:.3e}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        verify(Path(sys.argv[2]), sys.argv[3])
    else:
        main()
