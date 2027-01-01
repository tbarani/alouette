# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file test_bench_p3_gpu.py
# \brief Exercise GPU evidence acceptance without a CUDA runtime.
# \author Tommaso Barani

import json
from pathlib import Path

import pytest

import bench_p3_gpu as gpu


@pytest.fixture
def record():
    """Load a fresh copy so each mutation tests just one condition."""
    return gpu.readJson(Path(__file__).resolve().parents[1] / "docs" / "p3_single_gpu.json")


def test_recorded_inventory(record):
    gpu.validateWorkers(record["workers"])
    assert not gpu.validateAudit(record["audit"])
    assert record["ctest"]["runs_all_passed"]


@pytest.mark.parametrize("family,key,value", [
    ("p4", "exit_code", 1),
    ("p4", "status", "failed"),
    ("m2", "status", "capacity_limited_runtime"),
    ("m2", "energy_samples", [1.0]),
    ("fg", "sec_per_step_samples", [0.1, 0.1]),
    ("m4", "sec_samples", [0.1] * 11),
    ("m5", "sec_samples", [float("nan")] * 12),
])
def test_invalid_worker(record, family, key, value):
    workers = record["workers"]
    next(iter(workers[family].values()))[key] = value
    with pytest.raises(RuntimeError, match=family):
        gpu.validateWorkers(workers)


def test_missing_launch(record):
    audit = record["audit"]
    audit["verify_vram_runs"].pop()
    assert gpu.validateAudit(audit)


def test_skipped_test_is_not_a_pass(tmp_path):
    (tmp_path / "ctest_inventory.json").write_text(json.dumps({"tests": [
        {"name": "eq.boundary_subset"},
        {"name": "device", "properties": [{"name": "LABELS", "value": ["gpu"]}]},
    ]}))
    (tmp_path / "ctest_gpu.log").write_text(
        "1/2 Test #1: eq.boundary_subset .... Passed 0.2 sec\n"
        "2/2 Test #2: device .... ***Skipped 0.0 sec\n"
        "100% tests passed, 0 tests failed out of 2\n"
    )
    with pytest.raises(RuntimeError, match="device"):
        gpu.loadCtestEvidence(tmp_path)
