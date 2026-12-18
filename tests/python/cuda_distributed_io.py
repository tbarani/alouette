# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
## \file
# \brief Verify distributed CUDA CLI output, manifests, and rank-count restarts.
# \author Tommaso Barani

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

DT = 0.025
STEPS = 4
SHAPE = (18, 14, 1)
LENGTH = (5.0, 4.0, 1.0)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(args, env=None, np=None, launcher=None):
    command = list(args)
    if np and np > 1:
        require(launcher is not None, "mpirun launcher required for a distributed run")
        command = [launcher, "-x", "OMP_NUM_THREADS=1", "-np", str(np), *command]
    process = subprocess.run(command, text=True, capture_output=True, env=env, timeout=120)
    require(process.returncode == 0,
            f"command failed ({process.returncode}): {' '.join(command)}\n{process.stdout}\n{process.stderr}")
    return process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli")
    parser.add_argument("root", type=Path)
    parser.add_argument("--host-cli")
    parser.add_argument("--launcher", required=True)
    parser.add_argument("--compiled", action="store_true")
    parser.add_argument("--dimension", type=int, choices=(2, 3), default=2)
    parser.add_argument("--fft", choices=("r2c", "c2c"), default="r2c")
    args = parser.parse_args()

    nz = 1 if args.dimension == 2 else 4
    shape = (SHAPE[0], SHAPE[1], nz)
    length = (LENGTH[0], LENGTH[1], 1.0 if nz == 1 else 6.0)
    model_name = "spinodal_ch" if nz == 1 else "grain_growth"
    fields = 1 if nz == 1 else 4
    payload = shape[0] * shape[1] * shape[2] * 8 * fields

    host_cli = Path(args.host_cli).resolve() if args.host_cli else Path(args.cli).resolve()
    separate_host = host_cli != Path(args.cli).resolve()
    hidden = {**os.environ, "CUDA_VISIBLE_DEVICES": ""} if separate_host else None

    with tempfile.TemporaryDirectory(prefix="g7_cli_", dir=Path.cwd()) as tmp:
        work = Path(tmp)
        spec = json.loads((args.root / "free_energies" / f"{model_name}.json").read_text())
        spec["grid"] = dict(zip(("Nx", "Ny", "Nz", "Lx", "Ly", "Lz"),
                                (*shape, *length), strict=True))
        model = work / "model.json"
        model.write_text(json.dumps(spec))

        def base(out, steps=STEPS, extra=()):
            return [args.cli, "phase_field_run", "--model", str(model), "--steps", str(steps),
                    "--dt", str(DT), "--out", str(work / out), "--fft", args.fft,
                    "--snapshot-every", "2", "--checkpoint", str(work / f"{out}.h5"),
                    "--report", *extra]

        def host_base(out, steps=STEPS, extra=()):
            return [str(host_cli) if item == args.cli else item
                    for item in base(out, steps, extra)]

        # Distributed CUDA correctness runs on the one shared GV100. This is a
        # correctness mode only; the test makes no scaling claim.
        for transport in ("staged", "aware"):
            run(base(f"cuda_np4_{transport}", extra=("--execution", "cuda", "--cuda-share-device",
                                                      "--cuda-transport", transport)),
                np=4, launcher=args.launcher)
        run(base("cuda_np4_long", steps=2 * STEPS,
                 extra=("--execution", "cuda", "--cuda-share-device")), np=4, launcher=args.launcher)
        run(host_base("host_np1"))
        run(host_base("host_np1_long", steps=2 * STEPS), env=hidden)
        run(base("cuda_np1", extra=("--execution", "cuda")))
        restart = ("--restart", str(work / "cuda_np4_staged.h5"))
        run(base("cuda_exact_from4", steps=0, extra=("--execution", "cuda", *restart)))
        run(base("cuda_np2_exact_from4", steps=0,
                 extra=("--execution", "cuda", "--cuda-share-device", *restart)),
            np=2, launcher=args.launcher)
        run(host_base("host_exact_from4", steps=0, extra=restart), env=hidden)
        run(base("cuda_from4", extra=("--execution", "cuda", *restart)))
        run(host_base("host_from4", extra=restart), env=hidden)
        run(base("cuda_np2_from4",
                 extra=("--execution", "cuda", "--cuda-share-device", *restart)),
            np=2, launcher=args.launcher)

        env = {k: v for k, v in os.environ.items()
               if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")}
        subprocess.run(["/usr/bin/python3", __file__, "verify", str(work), str(args.dimension),
                        args.fft, str(payload)], env=env, check=True)


def verify(work, dimension, fft, payload):
    import h5py
    import numpy as np
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    nz = 1 if dimension == "2" else 4
    shape = (SHAPE[0], SHAPE[1], nz)
    names = [f"u{a}" for a in range(1 if nz == 1 else 4)]

    def read(label, steps=STEPS):
        with h5py.File(work / f"{label}.h5", "r") as f:
            require(set(f) == set(names), f"{label}: wrong datasets")
            require(tuple(int(f.attrs[f"n{ax}"]) for ax in "xyz") == shape,
                    f"{label}: wrong metadata extents")
            require(abs(float(f.attrs["time"]) - steps * DT) < 1e-14,
                    f"{label}: wrong clock {float(f.attrs['time'])} != {steps * DT}")
            return np.stack([f[a][:] for a in names])

    np4 = read("cuda_np4_staged")
    require(read("cuda_np4_aware").tobytes() == np4.tobytes(),
            "staged and aware reshapes produced different states")
    serial_error = float(np.max(np.abs(read("cuda_np1") - np4)))
    require(serial_error < 1e-11, f"serial CUDA differs from np=4 CUDA by {serial_error:.3e}")
    # Rank-count crossing of the saved state is exact for stored doubles.
    for label in ("cuda_exact_from4", "cuda_np2_exact_from4", "host_exact_from4"):
        require(read(label).tobytes() == np4.tobytes(),
                f"{label} changed bits while crossing rank count or execution backend")
    # A restarted continuation is compared at the same final clock, not against
    # the restart's own t=4dt state.
    np4_long = read("cuda_np4_long", steps=2 * STEPS)
    cuda_cross = np.max(np.abs(read("cuda_from4", steps=2 * STEPS) - np4_long))
    cuda_rank_cross = np.max(np.abs(read("cuda_np2_from4", steps=2 * STEPS) - np4_long))
    host_cross = np.max(np.abs(read("host_from4", steps=2 * STEPS) - read("host_np1_long", steps=2 * STEPS)))
    require(max(cuda_cross, cuda_rank_cross, host_cross) < 1e-10,
            f"continuation exceeded tolerance: CUDA np=1 {cuda_cross:.3e}, "
            f"CUDA np=2 {cuda_rank_cross:.3e}, Host {host_cross:.3e}")
    print(f"PASS HDF5 rank crossing: np=4 state exact at np=1/np=2/Host; "
          f"serial-vs-np=4 field error {serial_error:.3e}; continuations CUDA np=1 "
          f"{cuda_cross:.3e}, np=2 {cuda_rank_cross:.3e}, Host {host_cross:.3e}")

    out = work / "cuda_np4_staged"
    pvd = ET.parse(out / f'{"spinodal_ch" if nz == 1 else "grain_growth"}.pvd')
    entries = pvd.findall("./Collection/DataSet")
    require(all(abs(float(e.get("timestep")) - t) < 1e-14 for e, t in
                zip(entries, (2 * DT, 4 * DT))), "wrong frame times")
    for entry in entries:
        # A distributed run must produce a .pvti mosaic read by the parallel reader.
        piece = out / entry.get("file")
        require(piece.suffix == ".pvti", "distributed CUDA run did not write a .pvti")
        reader = vtk.vtkXMLPImageDataReader()
        reader.SetFileName(str(piece))
        reader.Update()
        mosaic = reader.GetOutput()
        require(tuple(mosaic.GetDimensions()) == shape, "wrong mosaic dimensions")
        point = mosaic.GetPointData()
        require(point.GetNumberOfArrays() == len(names), "wrong mosaic array count")
        for a in names:
            values = vtk_to_numpy(point.GetArray(a))
            require(values.size == shape[0] * shape[1] * shape[2], "wrong mosaic array size")
            require(np.isfinite(values).all(), "nonfinite mosaic value")
    print(f"PASS real VTK: two {fft} .pvti mosaics with {len(names)} complete arrays each")

    def manifest(label, expected_size, transport="none"):
        data = json.loads((work / label / "run_manifest.json").read_text())
        runtime = data["runtime"]
        require(runtime["mpi_size"] == expected_size, f"{label}: wrong rank count")
        require(runtime["execution"] == runtime["field_residency"] == "cuda", "bad residency")
        require(data["fft"]["implementation"] == "heffte_cufft", "bad distributed FFT backend")
        require(data["fft"]["representation"] == fft, "bad FFT kind")
        require(data["fft"]["mpi_transport"] == transport, "bad transport provenance")
        require(all(r.get("cuda_uuid", "").startswith("GPU-") for r in runtime["ranks"]),
                "missing device UUID provenance")
        if expected_size > 1:
            require(all(r["cuda_local_rank"] == r["rank"] for r in runtime["ranks"]),
                    "local rank mapping missing")
            origins = [tuple(r["real_origin_xyz"]) for r in runtime["ranks"]]
            require(len(set(origins)) == expected_size, "ranks share a slab origin")
        require(data["driver"]["status"] == "completed", "manifest not finalized")
        if expected_size == 1:
            io = data["driver"]["field_io"]
            require(io["snapshot_staging_bytes"] == payload and
                    io["host_to_device_bytes"] == (payload if dimension == "2" else payload // 2) and
                    io["device_to_host_bytes"] == 3 * payload,
                    f"unexpected serial transfers {io} for payload {payload}")
        return data

    staged = manifest("cuda_np4_staged", 4, "staged")
    aware = manifest("cuda_np4_aware", 4, "aware")
    require(staged["physics"] == aware["physics"], "transport changed physics identity")
    manifest("cuda_np1", 1, "none")
    restarted = manifest("cuda_np2_from4", 2, "staged")
    require(abs(restarted["restart"]["restored_time"] - STEPS * DT) < 1e-14,
            "wrong restart provenance")
    print(f"PASS manifest: np=4 staged/aware, UUID placement, and payload accounting ({payload} bytes)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        verify(Path(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]))
    else:
        main()
