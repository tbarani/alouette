# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
## \file
# \brief Verify CUDA CLI snapshots, HDF5 restart interoperability, and refusals.
# \author Tommaso Barani

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

DT = 0.03125
TOL = 1e-10


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def fixture(dimension):
    nz = 1 if dimension == 2 else 5
    return {
        "shape": (17, 12, nz),
        "length": (7.25, 6.5, 1.0 if nz == 1 else 9.5),
        "model": "spinodal_ch" if nz == 1 else "grain_growth",
        "fields": 1 if nz == 1 else 4,
    }


def runMatrix(host_cli, cuda_cli, root, dimension, fft):
    cfg = fixture(dimension)
    separate_host = Path(host_cli).resolve() != Path(cuda_cli).resolve()
    hidden = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    with tempfile.TemporaryDirectory(prefix="g6_cli_", dir=Path.cwd()) as tmp:
        work = Path(tmp)
        spec = json.loads((root / "free_energies" / f'{cfg["model"]}.json').read_text())
        spec["grid"] = dict(zip(("Nx", "Ny", "Nz", "Lx", "Ly", "Lz"),
                                (*cfg["shape"], *cfg["length"]), strict=True))
        model = work / "model.json"
        model.write_text(json.dumps(spec))

        def run(label, backend, steps, restart=None, frames=False, periodic=False):
            args = [host_cli if backend == "host" else cuda_cli, "phase_field_run",
                    "--model", str(model), "--steps", str(steps), "--dt", str(DT),
                    "--out", str(work / label), "--checkpoint", str(work / f"{label}.h5"),
                    "--fft", fft]
            if backend == "cuda":
                args += ["--execution", "cuda", "--report"]
            if restart:
                args += ["--restart", str(work / f"{restart}.h5")]
            if frames:
                args += ["--snapshot-every", "2", "--snapshot-bulk-energy"]
            if periodic:
                args += ["--checkpoint-every", "2"]
            env = hidden if backend == "host" and separate_host else None
            p = subprocess.run(args, env=env, text=True, capture_output=True)
            require(p.returncode == 0, f"{label} failed:\n{p.stdout}\n{p.stderr}")
            if backend == "cuda":
                require("execution           = device" in p.stdout and "CUDA FFT scratch" in p.stdout
                        and "CUDA restart extra" in p.stdout, "missing CUDA workload accounting")

        run("host_first", "host", 4)
        run("cuda_first", "cuda", 4, frames=True, periodic=True)
        run("host_all", "host", 7)
        run("cuda_all", "cuda", 7)
        run("cuda_split", "cuda", 3, "cuda_first")
        run("host_from_cuda", "host", 3, "cuda_first")
        run("cuda_from_host", "cuda", 3, "host_first")
        run("host_exact", "host", 0, "cuda_first")
        run("cuda_exact", "cuda", 0, "host_first")
        run("cuda_idle", "cuda", 1, "cuda_first", frames=True)

        # System VTK/h5py are deliberately isolated from the Spack runtime.
        env = {k: v for k, v in os.environ.items()
               if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")}
        subprocess.run(["/usr/bin/python3", __file__, "verify", str(work),
                        str(dimension), fft], env=env, check=True)


def verify(work, dimension, fft):
    import h5py
    import numpy as np
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    cfg = fixture(dimension)
    names = [f"u{a}" for a in range(cfg["fields"])]
    payload = int(np.prod(cfg["shape"])) * 8 * len(names)
    identity = None

    def read(label, steps):
        nonlocal identity
        with h5py.File(work / f"{label}.h5", "r") as f:
            require(set(f) == set(names), f"{label}: wrong datasets")
            require(int(f.attrs["format_version"]) == 5, f"{label}: checkpoint format changed")
            require(float(f.attrs["time"]) == steps*DT, f"{label}: wrong time")
            require(tuple(int(f.attrs[f"n{ax}"]) for ax in "xyz") == cfg["shape"],
                    f"{label}: wrong metadata extents")
            require(tuple(float(f.attrs[f"l{ax}"]) for ax in "xyz") == cfg["length"],
                    f"{label}: wrong domain lengths")
            if identity is None:
                identity = f.attrs["physicsDefinition"]
            require(f.attrs["physicsDefinition"] == identity, "execution changed physics identity")
            for a in names:
                require(f[a].shape == cfg["shape"][::-1], f"{label}: wrong HDF5 layout")
                require(f[a].dtype.kind == "f" and f[a].dtype.itemsize == 8, "wrong HDF5 type")
            values = np.stack([f[a][:] for a in names])
            require(np.isfinite(values).all(), f"{label}: nonfinite checkpoint")
            return values

    host_first, cuda_first = read("host_first", 4), read("cuda_first", 4)
    host_all, cuda_all = read("host_all", 7), read("cuda_all", 7)
    require(read("host_exact", 4).tobytes() == cuda_first.tobytes(), "CUDA→Host transfer changed bits")
    require(read("cuda_exact", 4).tobytes() == host_first.tobytes(), "Host→CUDA transfer changed bits")
    require(read("cuda_split", 7).tobytes() == cuda_all.tobytes(), "same-device split changed bits")
    host_cross = np.max(np.abs(read("host_from_cuda", 7) - host_all))
    cuda_cross = np.max(np.abs(read("cuda_from_host", 7) - cuda_all))
    require(max(host_cross, cuda_cross) < TOL, "cross-device continuation exceeds tolerance")
    print(f"PASS HDF5: exact saved-state transfer and CUDA split; continuation errors "
          f"CUDA→Host={host_cross:.3e}, Host→CUDA={cuda_cross:.3e}")

    out = work / "cuda_first"
    entries = ET.parse(out / f'{cfg["model"]}.pvd').findall("./Collection/DataSet")
    require([float(e.get("timestep")) for e in entries] == [2*DT, 4*DT], "wrong frame times")
    bulk_frames = []
    worst_bulk = 0.0
    for entry in entries:
        reader = vtk.vtkXMLImageDataReader()
        reader.SetFileName(str(out / entry.get("file")))
        reader.Update()
        img = reader.GetOutput()
        require(img.GetDimensions() == cfg["shape"] and img.GetOrigin() == (0.0, 0.0, 0.0),
                "wrong VTK geometry")
        require(img.GetSpacing() == tuple(l/n for l, n in zip(cfg["length"], cfg["shape"])),
                "wrong VTK spacing")
        point = img.GetPointData()
        require(point.GetNumberOfArrays() == len(names)+1, "missing or extra VTK arrays")
        values = np.stack([vtk_to_numpy(point.GetArray(a)) for a in names])
        bulk = vtk_to_numpy(point.GetArray("bulk_energy")).copy()
        expected = np.sum((values**2-1)**2/4, axis=0)
        for i in range(len(names)):
            for j in range(i):
                expected += values[i]**2 * values[j]**2
        worst_bulk = max(worst_bulk, float(np.max(np.abs(expected - bulk))))
        require(np.allclose(bulk, expected, atol=2e-14, rtol=0), "derived array stale or incorrect")
        bulk_frames.append(bulk)
    fresh = float(np.max(np.abs(bulk_frames[1] - bulk_frames[0])))
    require(fresh > 1e-7, "fixture did not distinguish fresh from stale bulk energy")
    require(values.tobytes() == cuda_first.reshape(len(names), -1).tobytes(),
            "VTK final field differs from corresponding HDF5 dataset")
    print(f"PASS real VTK: two fresh frames, bulk error={worst_bulk:.3e}, change={fresh:.3e}")

    def manifest(label, backend):
        data = json.loads((work / label / "runManifest.json").read_text())
        runtime = data["runtime"]
        expected = "device" if backend == "cuda" else "host"
        require(runtime["execution"] == runtime["field_residency"] == expected,
                "bad execution provenance")
        require(runtime["mpi_size"] == 1 and runtime["ranks"][0]["real_origin_xyz"] == [0, 0, 0],
                "bad rank/origin provenance")
        require(runtime["ranks"][0]["real_shape_xyz"] == list(cfg["shape"]), "bad rank box")
        require(data["fft"]["implementation"] == ("heffte_cufft" if backend == "cuda" else "heffte_fftw")
                and data["fft"]["representation"] == fft, "bad FFT provenance")
        require(data["driver"]["status"] == "completed", "manifest not finalized")
        return data

    host_m, cuda_m = manifest("host_first", "host"), manifest("cuda_first", "cuda")
    require(host_m["physics"] == cuda_m["physics"], "manifest changed compiled physics")
    require(cuda_m["build"]["features"]["cudaExecution"], "missing CUDA capability")
    require(cuda_m["runtime"]["execution_space"].endswith("Cuda"), "wrong execution-space name")
    require(cuda_m["driver"]["field_io"] == {
        "snapshot_staging_bytes": payload,
        "host_to_device_bytes": payload if dimension == 2 else payload//2,
        "device_to_host_bytes": 4*payload,
    }, "unexpected transfers for IC, two frames and two checkpoint writes")
    require(manifest("cuda_idle", "cuda")["driver"]["field_io"] == {
        "snapshot_staging_bytes": 0, "host_to_device_bytes": payload, "device_to_host_bytes": payload,
    }, "output-free continuation staged extra data")
    restarted = manifest("cuda_from_host", "cuda")
    require(restarted["restart"]["restored_time"] == 4*DT and restarted["snapshot_time"] == 7*DT,
            "wrong restart clock provenance")
    print(f"PASS manifest: execution, FFT, restart and transfers ({payload} bytes per full state)")


def refusal(cli, root, launcher, compiled):
    with tempfile.TemporaryDirectory(prefix="g6_refusal_", dir=Path.cwd()) as tmp:
        target = Path(tmp) / "must_not_exist"
        hidden = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}

        def check(needle, args, env=None, prefix=()):
            p = subprocess.run([*prefix, cli, "phase_field_run", "--out", str(target), *args],
                               text=True, capture_output=True, env=env, timeout=30)
            # mpiexec reports the failing worker's exit status.
            require(p.returncode == 2 and needle in p.stderr, f"wrong refusal: {p.returncode}\n{p.stderr}")
            require(not target.exists(), "refused run touched output")

        help_text = subprocess.check_output([cli, "phase_field_run", "--help"], env=hidden, text=True)
        require("--execution host|device|cuda" in help_text and
                ("GPU compiled" if compiled else "GPU not compiled") in help_text, "bad runtime-free help")
        base = ["--model", str(root / "free_energies" / "spinodal_ch.json")]
        check("unknown --execution", [*base, "--execution", "gpu"], hidden)
        if not compiled:
            check("requires ALOUETTE_WITH_GPU=ON", [*base, "--execution", "cuda"], hidden)
        else:
            check("requires a visible GPU device", [*base, "--execution", "cuda"], hidden)
            if launcher:
                check("requires a visible GPU device", [*base, "--execution", "cuda"], hidden,
                      [launcher, "-np", "2"])
            unknown = Path(tmp) / "unknown_model.json"
            unknown.write_text(json.dumps({"name": "not_a_declared_model"}))
            check("unknown model name", ["--model", str(unknown), "--execution", "cuda"])
    print("PASS runtime-free help and refusal before output")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        verify(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli")
    parser.add_argument("root", type=Path)
    parser.add_argument("--host-cli")
    parser.add_argument("--dimension", type=int, choices=(2, 3))
    parser.add_argument("--fft", choices=("r2c", "c2c"))
    parser.add_argument("--launcher")
    parser.add_argument("--compiled", action="store_true")
    args = parser.parse_args()
    if args.dimension is None:
        refusal(args.cli, args.root, args.launcher, args.compiled)
    else:
        runMatrix(args.host_cli or args.cli, args.cli, args.root, args.dimension, args.fft)


if __name__ == "__main__":
    main()
