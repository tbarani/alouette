# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
## \file
# \brief Solve the heat and driven examples using the runtime equation converter.
# \author Tommaso Barani
import json
from pathlib import Path

import alouette as al
import numpy as np


def solve(name, device="host"):
    """Return canonical physics and global snapshots on rank zero."""
    spec = json.loads(Path(__file__).with_name(name + ".json").read_text())
    system = spec["problems"][0]["model"]["equationSystem"]
    model = al.assembleSpectral(al.equationSystemFromJson(json.dumps(system)))
    grid = al.Grid(nx=16, ny=16, lx=16., ly=16.)
    solver = al.Solver(grid, model, 0.01, device=device)
    for field in spec["fields"]:
        values = np.full((1, 16, 16), 0.8)
        if field != "T":
            values[:] = 0.2 + 0.1 * np.cos(np.pi * np.arange(16) / 8)
        solver.setField(model.fieldSlot(field), values)
    frames = []
    for step in range(5):
        if step:
            solver.step()
        frame = {}
        for field in spec["fields"]:
            data = solver.gather(model.fieldSlot(field))
            if data is not None:
                frame[field] = data.ravel().tolist()
        frames.append(frame)
    return {"physics": json.loads(model.physicsDefinition()), "frames": frames,
            "execution": solver.execution(), "transport": solver.transport()}


if __name__ == "__main__":
    with al.session():
        for case in ("heat", "driven"):
            result = solve(case)
            for i, frame in enumerate(result["frames"]):
                if frame:
                    print(case, i, {key: np.mean(val) for key, val in frame.items()})
