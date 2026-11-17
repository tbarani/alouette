# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file verify_sources.py
\brief Check W02 source files against their claimed git object revisions.
\author Tommaso Barani
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--poro", type=Path, required=True)
    parser.add_argument("--sloth-repo", type=Path, required=True)
    parser.add_argument("--sloth-tree", type=Path, required=True)
    args = parser.parse_args()
    poro_paths = [
        "tests/ThermalCoupling/2D_amr/test5/main.cpp",
        "tests/ThermalCoupling/2D_amr/test5/coefficients.json",
        "src/TestParameters/TestParameters.hpp",
        "src/TestParameters/TestParameters.cpp",
        "src/Physics/UO2.hpp", "src/Property/ConcUpdate.hpp",
        "src/PoreGeometry/PoreGeometry.hpp",
        "src/Integrators/SolidGasPhaseChangeNLFormIntegrator.tpp",
        "src/Integrators/LatentConcentrationNLFormIntegrator.tpp",
        "src/Integrators/TemperatureTimePotentialNLFormIntegrator.tpp",
        "clusters/run_example_pleiades.sh", "clusters/run_example_topaze.sh",
    ]
    sloth_paths = [
        "kernel/include/Integrators/AllenCahnNLFormIntegrator.tpp",
        "kernel/include/Integrators/MeltingBaseNLFormIntegrator.tpp",
        "kernel/include/Integrators/DiffusionNLFormIntegrator.tpp",
        "kernel/include/Integrators/TimeNLFormIntegrator.tpp",
        "kernel/include/Integrators/SlothNLFormIntegrator.tpp",
        "kernel/include/Operators/TransientOperator.tpp",
        "kernel/include/Operators/OperatorBase.tpp",
        "kernel/include/Couplings/Coupling.tpp",
        "kernel/include/Variables/Variable.tpp",
        "kernel/include/Problems/PropertyProblem.tpp",
        "kernel/include/Options/PhysicalPropertiesOptions.hpp",
    ]
    results = []
    for label, repo, tree, revision, paths in [
        ("PoroMigration", args.poro, args.poro,
         "026b99b737ecd733ef6d2dc3b9f7c9561ad7f71f", poro_paths),
        ("SLOTH", args.sloth_repo, args.sloth_tree, "46e7b11", sloth_paths),
    ]:
        commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", revision + "^{commit}"], text=True
        ).strip()
        for relative in paths:
            expected = subprocess.check_output(
                ["git", "-C", str(repo), "show", f"{commit}:{relative}"])
            actual = (tree / relative).read_bytes()
            results.append({
                "repository": label, "commit": commit, "path": relative,
                "git_blob_sha256": hashlib.sha256(expected).hexdigest(),
                "inspected_file_sha256": hashlib.sha256(actual).hexdigest(),
                "matches": actual == expected,
            })
    print(json.dumps({"files": results, "all_match": all(r["matches"] for r in results)},
                     indent=2, sort_keys=True))
    if not all(r["matches"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
