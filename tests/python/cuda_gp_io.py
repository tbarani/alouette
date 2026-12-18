# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
## \file
# \brief Verify CUDA grand-potential frames, recovered mu, restart and trajectory.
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
SHORT_STEPS = 6
TOL = 1e-10
MODELS = ("gp_fixture", "gp_varmob")
CA, CB, CHI_A, CHI_B = 0.62, 0.08, 0.8, 1.2


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def command(cli, model, out, ckpt, execution, fft, steps, restart=None):
    args = [cli, "phase_field_run", "--model", str(model), "--steps", str(steps),
            "--dt", str(DT), "--out", str(out), "--fft", fft,
            "--snapshot-every", "2", "--checkpoint", str(ckpt), "--execution", execution]
    if restart:
        args += ["--restart", str(restart)]
    return args


def run(args):
    proc = subprocess.run(args, text=True, capture_output=True, timeout=120)
    require(proc.returncode == 0, f"failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return proc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli")
    parser.add_argument("root", type=Path)
    parser.add_argument("--dimension", type=int, choices=(2, 3), default=2)
    parser.add_argument("--fft", choices=("r2c", "c2c"), default="r2c")
    args = parser.parse_args()
    nz = 1 if args.dimension == 2 else 4
    with tempfile.TemporaryDirectory(prefix="g8_gp_", dir=Path.cwd()) as tmp:
        work = Path(tmp)
        models = {}
        for name in MODELS:
            spec = json.loads((args.root / "free_energies" / f"{name}.json").read_text())
            spec["grid"] = {"Nx": 24, "Ny": 18, "Nz": nz, "Lx": 6.0, "Ly": 5.0,
                            "Lz": 3.0 if nz > 1 else 1.0}
            path = work / f"{name}.json"
            path.write_text(json.dumps(spec))
            models[name] = path
            run(command(args.cli, path, work / f"{name}_cuda", work / f"{name}_cuda.h5",
                        "cuda", args.fft, STEPS))
            run(command(args.cli, path, work / f"{name}_host_exact",
                        work / f"{name}_host_exact.h5", "host", args.fft, 0,
                        restart=work / f"{name}_cuda.h5"))
            run(command(args.cli, path, work / f"{name}_cuda_exact",
                        work / f"{name}_cuda_exact.h5", "cuda", args.fft, 0,
                        restart=work / f"{name}_cuda.h5"))
            # Short trajectory: the same deterministic CLI initial condition on
            # both executors, same clock, compared field by field.
            run(command(args.cli, path, work / f"{name}_traj_cuda", work / f"{name}_traj_cuda.h5",
                        "cuda", args.fft, SHORT_STEPS))
            run(command(args.cli, path, work / f"{name}_traj_host", work / f"{name}_traj_host.h5",
                        "host", args.fft, SHORT_STEPS))
        env = {k: v for k, v in os.environ.items()
               if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")}
        subprocess.run(["/usr/bin/python3", __file__, "verify", str(work), str(args.dimension),
                        *MODELS], env=env, check=True)


def verify(work, dimension, *models):
    import h5py
    import numpy as np
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    nz = 1 if dimension == "2" else 4
    shape = (24, 18, nz)

    def read(label):
        # A --steps 0 --restart run restores the stored clock and does not advance
        # it, so the exact legs carry the checkpoint's time, not zero.
        expected = SHORT_STEPS * DT if "_traj_" in label else STEPS * DT
        with h5py.File(work / f"{label}.h5", "r") as f:
            require(set(f) == {"u0", "u1"}, f"{label}: datasets {set(f)}")
            require(tuple(int(f.attrs[f"n{a}"]) for a in "xyz") == shape, f"{label}: shape")
            require(abs(float(f.attrs["time"]) - expected) < 1e-14, f"{label}: time")
            return np.stack([f["u0"][:], f["u1"][:]])

    worst_traj = 0.0
    worst_mu = 0.0
    for name in models:
        cuda = read(f"{name}_cuda")
        require(read(f"{name}_host_exact").tobytes() == cuda.tobytes(),
                f"{name}: Host restart changed CUDA bits")
        require(read(f"{name}_cuda_exact").tobytes() == cuda.tobytes(),
                f"{name}: CUDA restart changed bits")
        error = float(np.max(np.abs(read(f"{name}_traj_cuda") -
                                    read(f"{name}_traj_host"))))
        require(error < TOL, f"{name}: short trajectory differs by {error:.3e}")
        worst_traj = max(worst_traj, error)

        out = work / f"{name}_cuda"
        entries = ET.parse(out / f"{name}.pvd").findall("./Collection/DataSet")
        require(len(entries) == 2, f"{name}: expected two frames")
        for entry in entries:
            reader = vtk.vtkXMLImageDataReader()
            reader.SetFileName(str(out / entry.get("file")))
            reader.Update()
            point = reader.GetOutput().GetPointData()
            names = [point.GetArrayName(i) for i in range(point.GetNumberOfArrays())]
            require(names == ["u0", "u1", "mu"], f"{name}: arrays {names}")
            u0 = vtk_to_numpy(point.GetArray("u0"))
            u1 = vtk_to_numpy(point.GetArray("u1"))
            mu = vtk_to_numpy(point.GetArray("mu"))
            h = u0 * u0 * (3 - 2 * u0)
            expected = (u1 - (h * CA + (1 - h) * CB)) / (h * CHI_A + (1 - h) * CHI_B)
            frame = float(np.max(np.abs(mu - expected)))
            require(frame < 1e-12, f"{name}: frame mu error {frame:.3e}")
            require(np.isfinite(mu).all(), f"{name}: nonfinite mu")
            worst_mu = max(worst_mu, frame)
    print(f"PASS HDF5: {len(models)} GP model(s) restart bit-exactly on Host and CUDA")
    print(f"PASS trajectory: Host-vs-CUDA field error {worst_traj:.3e} "
          f"(constant and variable mobility, {SHORT_STEPS} steps)")
    print(f"PASS real VTK: every GP frame carries u0,u1,mu; max mu error {worst_mu:.3e}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        verify(Path(sys.argv[2]), sys.argv[3], *sys.argv[4:])
    else:
        main()
