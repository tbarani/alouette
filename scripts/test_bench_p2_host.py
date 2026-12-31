#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file test_bench_p2_host.py
# \brief Focused unit tests for the P2 Host benchmark script's audit checks.
# \author Tommaso Barani

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_p2_host as bph


def makeTopology(sockets=2, cores_per_socket=2, hwthreads_per_core=2):
    """Build fake lscpu -e text and its parsed map for a small symmetric node."""
    lines = ["CPU CORE SOCKET NODE"]
    cpu = 0
    for s in range(sockets):
        for c in range(cores_per_socket):
            core_id = s * cores_per_socket + c
            for _ in range(hwthreads_per_core):
                lines.append(f"{cpu} {core_id} {s} 0")
                cpu += 1
    text = "\n".join(lines) + "\n"
    return text, bph.parseLscpuTopology(text)


def bindingLine(rank, socket, core, hwt):
    """Build one Open MPI --report-bindings line."""
    return f"[host:1] MCW rank {rank} bound to socket {socket}[core {core}[hwt {hwt}]]: [BB/..]"


def makeEvidenceDir(tmp_path, revision="revA"):
    """Create an evidence directory with run.json and all stamped stage files."""
    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()
    bph.loadRunIdentity(ev_dir, revision)
    for key, fname in bph.STAGE_FILES:
        obj = {"schemaVersion": 1, "rows": []}
        if key == "meta":
            obj = {
                "schemaVersion": 1,
                "dependencies": {
                    "Heffte_DIR": "/opt/spack/view/lib/cmake/Heffte",
                    "Kokkos_DIR": "/opt/spack/view/lib/cmake/Kokkos",
                },
                "resolvedVersions": {
                    "heffte": {
                        "version": "2.4.1",
                        "resolvedPath": "/opt/spack/opt/heffte-2.4.1-hash/lib/cmake/Heffte",
                    },
                    "compiler": {
                        "version": "11.4.0",
                        "detail": "c++ (Ubuntu 11.4.0) 11.4.0",
                        "resolvedPath": "/usr/bin/g++-11",
                    },
                },
            }
        bph.writeStageJson(ev_dir, fname, obj)
    return ev_dir


def test_parseLscpuTopology():
    text, cpus = makeTopology()
    assert len(cpus) == 8
    assert cpus[0] == (0, 0)
    assert cpus[1] == (0, 0)  # SMT sibling shares socket/core
    assert cpus[4] == (1, 2)
    assert bph.parseLscpuTopology("CPU CORE SOCKET NODE\njunk line\n") == {}


def test_validateBindingLines_1socket_ok():
    _, cpus = makeTopology()
    lines = [bindingLine(0, 0, 0, "0-1"), bindingLine(1, 0, 1, "0-1")]
    rec = bph.validateBindingLines("1socket", 2, lines, cpus)
    assert rec == {"ok": True, "ranks": 2, "sockets": [0], "distinctCores": 2}


def test_validateBindingLines_1socket_spans_sockets_raises():
    _, cpus = makeTopology()
    lines = [bindingLine(0, 0, 0, "0-1"), bindingLine(1, 1, 2, "0-1")]
    with pytest.raises(RuntimeError, match="spans sockets"):
        bph.validateBindingLines("1socket", 2, lines, cpus)


def test_validateBindingLines_1socket_partial_core_raises():
    _, cpus = makeTopology()
    lines = [bindingLine(0, 0, 0, "0"), bindingLine(1, 0, 1, "0-1")]
    with pytest.raises(RuntimeError, match="partial core"):
        bph.validateBindingLines("1socket", 2, lines, cpus)


def test_validateBindingLines_2socket_ok():
    _, cpus = makeTopology()
    lines = [bindingLine(0, 0, 0, "0-1"), bindingLine(1, 1, 2, "0-1")]
    rec = bph.validateBindingLines("2socket", 2, lines, cpus)
    assert rec["ok"] is True
    assert rec["sockets"] == [0, 1]


def test_validateBindingLines_2socket_unbalanced_raises():
    _, cpus = makeTopology(cores_per_socket=4)
    lines = [
        bindingLine(0, 0, 0, "0-1"),
        bindingLine(1, 0, 1, "0-1"),
        bindingLine(2, 0, 2, "0-1"),
        bindingLine(3, 1, 4, "0-1"),
    ]
    with pytest.raises(RuntimeError, match="unbalanced socket spread"):
        bph.validateBindingLines("2socket", 4, lines, cpus)


def test_validateBindingLines_2socket_missing_socket_raises():
    _, cpus = makeTopology()
    lines = [bindingLine(0, 0, 0, "0-1"), bindingLine(1, 0, 1, "0-1")]
    with pytest.raises(RuntimeError, match="uses sockets"):
        bph.validateBindingLines("2socket", 2, lines, cpus)


def test_validateBindingLines_smt_ok():
    _, cpus = makeTopology()  # 8 logical CPUs
    lines = [
        bindingLine(0, 0, 0, "0"),
        bindingLine(1, 0, 0, "1"),
        bindingLine(2, 0, 1, "0"),
        bindingLine(3, 0, 1, "1"),
        bindingLine(4, 1, 2, "0"),
        bindingLine(5, 1, 2, "1"),
        bindingLine(6, 1, 3, "0"),
        bindingLine(7, 1, 3, "1"),
    ]
    rec = bph.validateBindingLines("smt64", 8, lines, cpus)
    assert rec["ok"] is True
    assert rec["distinctCores"] == 4


def test_validateBindingLines_smt_whole_core_raises():
    _, cpus = makeTopology()
    lines = [bindingLine(r, 0, 0, "0-1") for r in range(8)]
    with pytest.raises(RuntimeError, match="whole cores"):
        bph.validateBindingLines("smt64", 8, lines, cpus)


def test_validateBindingLines_rank_count_mismatch_raises():
    _, cpus = makeTopology()
    with pytest.raises(RuntimeError, match="do not match requested"):
        bph.validateBindingLines("1socket", 2, [bindingLine(0, 0, 0, "0-1")], cpus)


def test_validateBindingLines_unparseable_line_raises():
    _, cpus = makeTopology()
    with pytest.raises(RuntimeError, match="unparseable binding line"):
        bph.validateBindingLines("1socket", 1, ["[host:1] bound to nothing"], cpus)


def test_validateBindingLines_unknown_core_raises():
    _, cpus = makeTopology()
    with pytest.raises(RuntimeError, match="unknown socket"):
        bph.validateBindingLines("1socket", 1, [bindingLine(0, 9, 9, "0-1")], cpus)


def test_validateBindingLines_empty_topology_raises():
    with pytest.raises(RuntimeError, match="empty lscpu topology"):
        bph.validateBindingLines("1socket", 1, [bindingLine(0, 0, 0, "0-1")], {})


def test_checkReportedSize():
    bph.checkReportedSize(4, 4, "ctx")
    with pytest.raises(RuntimeError, match="worker size mismatch"):
        bph.checkReportedSize(2, 4, "ctx")


def test_checkM2EnergyEndpoints_ok():
    rows = [
        {"placement": "1socket", "np": 1, "finalEnergy": 4094.11180260122},
        {"placement": "1socket", "np": 4, "finalEnergy": 4094.11180260122},
        {"placement": "2socket", "np": 32, "finalEnergy": 4094.11180260122 + 1e-9},
        {"placement": "smt64", "np": 64, "skipped": True, "reason": "ceiling"},
    ]
    ref = bph.checkM2EnergyEndpoints("ch_256x256", rows)
    assert ref["np"] == 1
    assert ref["finalEnergy"] == 4094.11180260122
    assert ref["relTolerance"] == bph.M2_ENERGY_REF_RTOL
    assert rows[0]["energyRefRelDev"] == 0.0
    assert rows[0]["energyRefOk"] is True
    assert rows[2]["energyRefOk"] is True
    assert rows[2]["energyRefRelDev"] < bph.M2_ENERGY_REF_RTOL
    assert "energyRefOk" not in rows[3]  # skipped rows are not annotated


def test_checkM2EnergyEndpoints_violation_raises():
    rows = [
        {"placement": "1socket", "np": 1, "finalEnergy": 100.0},
        {"placement": "2socket", "np": 8, "finalEnergy": 100.0 + 1e-6},
    ]
    with pytest.raises(RuntimeError, match="outside one-rank reference tolerance"):
        bph.checkM2EnergyEndpoints("ch_256x256", rows)


def test_later_launch_energy_must_match():
    rows = [{"np": 1, "placement": "1socket", "finalEnergy": 1.0,
             "energySamples": [1.0, 1.1, 1.0]}]
    with pytest.raises(RuntimeError, match="outside one-rank"):
        bph.checkM2EnergyEndpoints("ch", rows)


def test_checkM2EnergyEndpoints_missing_reference_raises():
    rows = [{"placement": "1socket", "np": 2, "finalEnergy": 1.0}]
    with pytest.raises(RuntimeError, match="missing one-rank"):
        bph.checkM2EnergyEndpoints("ch_256x256", rows)
    rows = [{"placement": "1socket", "np": 1, "finalEnergy": 1.0, "skipped": True}]
    with pytest.raises(RuntimeError, match="missing one-rank"):
        bph.checkM2EnergyEndpoints("ch_256x256", rows)


def test_checkM2EnergyEndpoints_scale_floor():
    # Near-zero reference energy: tolerance scales with max(1, |E_ref|).
    rows = [
        {"placement": "1socket", "np": 1, "finalEnergy": 0.0},
        {"placement": "1socket", "np": 2, "finalEnergy": 1e-13},
    ]
    bph.checkM2EnergyEndpoints("ac_256x256", rows)
    assert rows[1]["energyRefOk"] is True
    rows[1]["finalEnergy"] = 1e-6
    with pytest.raises(RuntimeError, match="outside one-rank reference tolerance"):
        bph.checkM2EnergyEndpoints("ac_256x256", rows)


def test_resolveSpackVersion(tmp_path):
    opt = tmp_path / "opt" / "spack" / "heffte-2.4.1-abcdef"
    target = opt / "lib" / "cmake" / "Heffte"
    target.mkdir(parents=True)
    view = tmp_path / "view" / "lib" / "cmake" / "Heffte"
    view.parent.mkdir(parents=True)
    view.symlink_to(target)
    info = bph.resolveSpackVersion(str(view), "heffte")
    assert info["version"] == "2.4.1"
    assert info["resolvedPath"] == str(target)
    assert bph.resolveSpackVersion(None, "heffte") == {"version": None, "resolvedPath": None}
    plain = tmp_path / "plain" / "Heffte"
    plain.mkdir(parents=True)
    info = bph.resolveSpackVersion(str(plain), "heffte")
    assert info["version"] is None
    assert info["resolvedPath"] == str(plain)


def test_loadRunIdentity(tmp_path):
    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()
    ident = bph.loadRunIdentity(ev_dir, "revA")
    assert ident["runId"] == "ev"
    assert ident["revision"] == "revA"
    assert (ev_dir / "run.json").is_file()
    again = bph.loadRunIdentity(ev_dir, "revA")
    assert again == ident
    with pytest.raises(RuntimeError, match="mixes source revisions"):
        bph.loadRunIdentity(ev_dir, "revB")


def test_writeStageJson(tmp_path):
    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()
    with pytest.raises(RuntimeError, match="missing run identity"):
        bph.writeStageJson(ev_dir, "m2.json", {"rows": []})
    bph.loadRunIdentity(ev_dir, "revA")
    obj = {"rows": [1, 2]}
    bph.writeStageJson(ev_dir, "m2.json", obj)
    assert "run" not in obj  # caller's dict is not mutated
    written = json.loads((ev_dir / "m2.json").read_text(encoding="utf-8"))
    assert written["rows"] == [1, 2]
    assert written["run"]["runId"] == "ev"
    assert written["run"]["revision"] == "revA"


def test_mergeAll_missing_identity_raises(tmp_path):
    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()
    with pytest.raises(RuntimeError, match="missing run identity"):
        bph.mergeAll(ev_dir, None)


def test_mergeAll_missing_stages_raise(tmp_path):
    ev_dir = makeEvidenceDir(tmp_path)
    (ev_dir / "io.json").unlink()
    (ev_dir / "profile.json").unlink()
    with pytest.raises(RuntimeError, match="missing stages") as excinfo:
        bph.mergeAll(ev_dir, None)
    assert "io.json" in str(excinfo.value)
    assert "profile.json" in str(excinfo.value)


def test_mergeAll_mixed_identity_raises(tmp_path):
    ev_dir = makeEvidenceDir(tmp_path)
    p = ev_dir / "m5.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["run"]["runId"] = "other-run"
    p.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(RuntimeError, match="mixed-identity stages") as excinfo:
        bph.mergeAll(ev_dir, None)
    assert "m5.json" in str(excinfo.value)


def test_mergeAll_unstamped_stage_raises(tmp_path):
    ev_dir = makeEvidenceDir(tmp_path)
    p = ev_dir / "fg.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    del obj["run"]
    p.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(RuntimeError, match="mixed-identity stages"):
        bph.mergeAll(ev_dir, None)


def test_mergeAll_happy_path(tmp_path):
    ev_dir = makeEvidenceDir(tmp_path)
    out = tmp_path / "summary.json"
    bph.mergeAll(ev_dir, out)
    text = out.read_text(encoding="utf-8")
    assert str(tmp_path) not in text
    assert "/opt/spack" not in text
    summary = json.loads(text)
    assert summary["runId"] == "ev"
    assert summary["revision"] == "revA"
    for key, _ in bph.STAGE_FILES:
        assert key in summary
    meta = summary["meta"]
    assert meta["dependencies"]["Heffte_DIR"] == "Heffte"
    heffte = meta["resolvedVersions"]["heffte"]
    assert heffte["version"] == "2.4.1"
    assert heffte["resolvedName"] == "Heffte"
    assert "resolvedPath" not in heffte
    compiler = meta["resolvedVersions"]["compiler"]
    assert compiler["version"] == "11.4.0"
    assert "resolvedPath" not in compiler


def test_memoryFromKv():
    mem = {
        "state_payload": "100",
        "state_real": "200",
        "state_spectral": "300",
        "shared_spectral": "400",
        "deriv": "500",
        "flux": "600",
        "history": "700",
        "solver_total": "800",
        "rss_min": "900",
        "rss_med": "1000",
        "rss_max": "1100",
        "rss_sum": "1200",
        "node_delta": "1300",
    }
    rec = bph.memoryFromKv(mem)
    assert rec["statePayloadBytes"] == 100
    assert rec["solverTotalBytes"] == 800
    assert rec["rssMaxBytes"] == 1100
    assert rec["nodeDeltaBytes"] == 1300
    assert all(isinstance(v, int) for v in rec.values())
