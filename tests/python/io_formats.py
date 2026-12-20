#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file io_formats.py
# \brief Output-format API checks and independent cross-frontend value parity.
# \author Tommaso Barani

import base64
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

import alouette


FORMATS = ("ascii", "binary", "hdf5")
PARITY_GRIDS = ((64, 64), (65, 64))
PARITY_MODEL = "mms_ch"
PARITY_LABEL = "mms_ch"
DT = 0.01
LX = 2.0 * math.pi
LY = 2.0 * math.pi
LEGACY_MODEL = "gp_fixture"
LEGACY_NX = 16
LEGACY_NY = 16
LEGACY_LABEL = "fmt"


def run_checked(args, cwd):
    """Run a real frontend/decoder and include both output streams on failure."""
    command = [str(arg) for arg in args]
    result = subprocess.run(command, cwd=str(cwd), capture_output=True,
                            text=True, timeout=120)
    if result.returncode != 0:
        raise AssertionError(
            f"command exited {result.returncode}: {' '.join(command)}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")
    return result


def expected_paths(directory, token, parallel=False):
    frame_suffix = ".h5" if token == "hdf5" else (".pvti" if parallel else ".vti")
    collector_suffix = ".xmf" if token == "hdf5" else ".pvd"
    directory = Path(directory)
    return (directory / f"{PARITY_LABEL}_000000{frame_suffix}",
            directory / f"{PARITY_LABEL}{collector_suffix}")


def extent(text, attribute, piece=False):
    pattern = (r'<Piece\b[^>]*\bExtent="([^"]+)"' if piece
               else rf'\b{attribute}="([^"]+)"')
    match = re.search(pattern, text)
    if match is None:
        raise AssertionError(f"missing {attribute} in VTI XML")
    values = tuple(int(value) for value in match.group(1).split())
    if len(values) != 6:
        raise AssertionError(f"malformed {attribute}: {match.group(1)!r}")
    return values


def mosaic_pieces(path):
    """Return (extent, source) for every piece in a PVTI mosaic."""
    text = Path(path).read_text(encoding="ascii")
    pieces = []
    for tag in re.findall(r"<Piece\b[^>]*/>", text):
        extent_match = re.search(r'\bExtent="([^"]+)"', tag)
        source_match = re.search(r'\bSource="([^"]+)"', tag)
        if extent_match is None or source_match is None:
            raise AssertionError(f"malformed PVTI piece tag: {tag}")
        box = tuple(int(value) for value in extent_match.group(1).split())
        if len(box) != 6:
            raise AssertionError(f"malformed PVTI extent: {box}")
        pieces.append((box, source_match.group(1)))
    if not pieces:
        raise AssertionError(f"no pieces in {path}")
    return pieces


def decode_u0(path, token):
    """Decode u0 independently; return values, shape, WholeExtent, Piece Extent.

    HDF5 returns shape from h5dump and no VTI extents. VTI shape is derived
    from the Piece Extent, so the same decoder handles full frames and halos.
    """
    path = Path(path)
    if token == "hdf5":
        with tempfile.TemporaryDirectory(prefix="alouette_h5_decode_") as scratch:
            raw_path = Path(scratch) / "u0.raw"
            run_checked(["h5dump", "-d", "/u0", "-b", "LE", "-o",
                         raw_path, path], path.parent)
            payload = raw_path.read_bytes()
        header = run_checked(["h5dump", "-H", path], path.parent).stdout
        match = re.search(
            r'DATASET "u0".*?DATASPACE\s+SIMPLE\s*\{\s*'
            r'\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)', header, re.S)
        if match is None:
            raise AssertionError(f"could not read /u0 dataspace in {path}")
        shape = tuple(int(value) for value in match.groups())
        if len(payload) != math.prod(shape) * 8:
            raise AssertionError(f"wrong HDF5 payload size in {path}")
        values = np.frombuffer(payload, dtype="<f8").astype(np.float64, copy=True)
        return values, shape, None, None

    if token not in ("ascii", "binary"):
        raise ValueError(f"unknown decoder token {token!r}")
    text = path.read_text(encoding="ascii")
    match = re.search(r'<DataArray\b[^>]*\bName="u0"[^>]*>(.*?)</DataArray>',
                      text, re.S)
    if match is None:
        raise AssertionError(f"missing u0 DataArray in {path}")
    tag_end = text.find(">", match.start())
    tag = text[match.start():tag_end + 1]
    payload = match.group(1)
    if token == "ascii":
        if 'format="ascii"' not in tag:
            raise AssertionError(f"u0 is not ASCII in {path}")
        values = np.array([float(value) for value in payload.split()],
                          dtype=np.float64)
    else:
        if 'format="binary"' not in tag or 'header_type="UInt64"' not in text:
            raise AssertionError(f"u0 is not UInt64 binary in {path}")
        if re.search(r"\s", payload.strip()):
            raise AssertionError(f"binary payload is not contiguous in {path}")
        raw = base64.b64decode("".join(payload.split()), validate=True)
        if len(raw) < 8:
            raise AssertionError(f"short binary payload in {path}")
        byte_count = struct.unpack("<Q", raw[:8])[0]
        if byte_count % 8 != 0 or len(raw) != 8 + byte_count:
            raise AssertionError(f"wrong binary byte count in {path}")
        count = byte_count // 8
        values = np.array(struct.unpack(f"<{count}d", raw[8:]),
                          dtype=np.float64)
    whole = extent(text, "WholeExtent")
    piece = extent(text, "Extent", piece=True)
    shape = (piece[5] - piece[4] + 1, piece[3] - piece[2] + 1,
             piece[1] - piece[0] + 1)
    if values.size != math.prod(shape):
        raise AssertionError(f"u0 count/shape mismatch in {path}: "
                             f"{values.size} versus {shape}")
    return values, shape, whole, piece


def assert_same_values(got, expected, label):
    """Compare shape and exact floating-point bytes, not a tolerance."""
    got = np.asarray(got, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if got.shape != expected.shape or got.tobytes() != expected.tobytes():
        raise AssertionError(f"{label}: values differ bit-for-bit "
                             f"(shapes {got.shape} and {expected.shape})")


def check_serial_frame(path, token, nx, ny):
    values, shape, whole, piece = decode_u0(path, token)
    if shape != (1, ny, nx):
        raise AssertionError(f"{path}: shape {shape}, expected {(1, ny, nx)}")
    if token != "hdf5":
        expected_extent = (0, nx - 1, 0, ny - 1, 0, 0)
        if whole != expected_extent or piece != expected_extent:
            raise AssertionError(f"{path}: wrong VTI extents {whole} / {piece}")
    return values


def prepare_parity(base, cli, anchor, repo_root):
    """Run the C++ anchor and real CLI before Python runtime initialization."""
    cases = []
    declaration = json.loads((repo_root / "free_energies/mms_ch.json").read_text())
    for nx, ny in PARITY_GRIDS:
        for token in FORMATS:
            root = base / "parity" / f"{nx}x{ny}" / token
            anchor_dir = root / "anchor"
            cli_dir = root / "cli"
            python_dir = root / "python"
            root.mkdir(parents=True, exist_ok=True)
            spec = dict(declaration)
            spec["grid"] = {"Nx": nx, "Ny": ny, "Nz": 1,
                            "Lx": LX, "Ly": LY, "Lz": 1.0}
            spec["initial_condition"] = {
                "phi": {"kind": "uniform", "value": 0.3}}
            model_path = root / "model.json"
            model_path.write_text(json.dumps(spec))
            run_checked([anchor, "write", anchor_dir, token, nx, ny], repo_root)
            run_checked([cli, "phase_field_run", "--model", model_path,
                         "--steps", "1", "--dt", str(DT),
                         "--snapshot-every", "1", "--format", token,
                         "--out", cli_dir], repo_root)
            anchor_frame, anchor_collector = expected_paths(anchor_dir, token)
            cli_frame, cli_collector = expected_paths(cli_dir, token)
            for path in (anchor_frame, anchor_collector,
                         cli_frame, cli_collector):
                if not path.is_file():
                    raise AssertionError(f"missing parity output {path}")
            cases.append({"nx": nx, "ny": ny, "token": token,
                          "anchor_frame": anchor_frame, "cli_frame": cli_frame,
                          "python_dir": python_dir})
    return cases


def write_python_parity_case(case):
    """Create the identical one-step Python mirror and release all bindings."""
    out = None
    solver = None
    model = None
    grid = None
    try:
        model = alouette.Model(PARITY_MODEL)
        grid = alouette.Grid(nx=case["nx"], ny=case["ny"], lx=LX, ly=LY)
        solver = alouette.Solver(grid, model, dt=DT)
        solver.set_field(0, np.full((1, case["ny"], case["nx"]), 0.3))
        solver.step()
        out = alouette.OutputSeries(str(case["python_dir"]), PARITY_LABEL,
                                    solver, format=case["token"])
        out.add("u0", 0)
        out.write(solver.time())
        frame = Path(out.frame_path(0))
        collector = Path(out.collector_path())
        expected_frame, expected_collector = expected_paths(
            case["python_dir"], case["token"])
        if frame != expected_frame or collector != expected_collector:
            raise AssertionError(f"wrong Python paths: {frame} / {collector}")
        if not frame.is_file() or not collector.is_file():
            raise AssertionError(f"missing Python output for {case['token']}")
        return frame, collector
    finally:
        out = None
        solver = None
        model = None
        grid = None


def run_legacy_checks(base):
    """Retain the Task 3 default/format/refusal checks beside parity."""
    out = None
    solver = None
    model = None
    grid = None
    try:
        model = alouette.Model(LEGACY_MODEL)
        grid = alouette.Grid(nx=LEGACY_NX, ny=LEGACY_NY, lx=LX, ly=LY)
        solver = alouette.Solver(grid, model, dt=DT)
        solver.set_field(0, np.full((1, LEGACY_NY, LEGACY_NX), 0.4))
        solver.set_field(1, np.full((1, LEGACY_NY, LEGACY_NX), 0.6))

        def write_one(name, token=None):
            nonlocal out
            kwargs = {} if token is None else {"format": token}
            out = alouette.OutputSeries(str(base / "legacy" / name),
                                        LEGACY_LABEL, solver, **kwargs)
            out.add("u0", 0)
            out.write(0.0)
            frame = Path(out.frame_path(0))
            collector = Path(out.collector_path())
            out = None
            return frame, collector

        default_frame, default_collector = write_one("default")
        for token in FORMATS:
            frame, collector = write_one(token, token)
            expected_frame_suffix = ".h5" if token == "hdf5" else ".vti"
            expected_collector_suffix = ".xmf" if token == "hdf5" else ".pvd"
            assert frame.suffix == expected_frame_suffix, (token, frame)
            assert collector.suffix == expected_collector_suffix, (token, collector)
            assert frame.is_file(), (token, frame)
            assert collector.is_file(), (token, collector)
            if token == "ascii":
                assert default_frame.read_bytes() == frame.read_bytes()
                assert default_collector.read_bytes() == collector.read_bytes()

        for index, bad in enumerate(["", "ASCII", "vti"]):
            bad_dir = base / "legacy" / f"invalid_{index}"
            try:
                out = alouette.OutputSeries(str(bad_dir), LEGACY_LABEL,
                                            solver, format=bad)
            except ValueError as error:
                assert "unknown output format value" in str(error), str(error)
            else:
                raise AssertionError(f"invalid format {bad!r} was accepted")
            finally:
                out = None
            assert not bad_dir.exists(), (bad, bad_dir)
    finally:
        out = None
        solver = None
        model = None
        grid = None


def main():
    if len(sys.argv) != 5:
        print(f"usage: {sys.argv[0]} <output-directory> <cli-path> "
              "<anchor-path> <repo-root>", file=sys.stderr)
        return 2
    base = Path(sys.argv[1]).resolve()
    cli = Path(sys.argv[2]).resolve()
    anchor = Path(sys.argv[3]).resolve()
    repo_root = Path(sys.argv[4]).resolve()
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)

    # These are real independent processes and deliberately precede init().
    cases = prepare_parity(base, cli, anchor, repo_root)
    alouette.init()
    if alouette.size() != 1:
        alouette.finalize()
        raise RuntimeError("io_formats.py serial parity check requires np=1")
    try:
        for case in cases:
            case["python_frame"], case["python_collector"] = \
                write_python_parity_case(case)
        run_legacy_checks(base)
    finally:
        alouette.finalize()

    for case in cases:
        reference = check_serial_frame(case["anchor_frame"], case["token"],
                                       case["nx"], case["ny"])
        cli_values = check_serial_frame(case["cli_frame"], case["token"],
                                        case["nx"], case["ny"])
        python_values = check_serial_frame(case["python_frame"], case["token"],
                                           case["nx"], case["ny"])
        if not np.any(reference != 0.3):
            raise AssertionError("mms_ch parity state did not leave its uniform IC")
        label = f"{case['nx']}x{case['ny']} {case['token']}"
        assert_same_values(cli_values, reference, label + " CLI vs C++")
        assert_same_values(python_values, reference, label + " Python vs C++")
        assert_same_values(python_values, cli_values, label + " Python vs CLI")
    print("PASS: C++/CLI/Python output parity for ASCII, binary, and HDF5")
    print(f"PARITY_ASCII_DIR={cases[0]['python_dir']}")
    print(f"PARITY_BINARY_DIR={cases[1]['python_dir']}")
    print("PASS: Python OutputSeries formats and default ASCII byte stability")
    return 0


if __name__ == "__main__":
    sys.exit(main())
