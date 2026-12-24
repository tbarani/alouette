#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file abm_controls.py
# \brief Track C C1 task 4: Python Solver ABM order/corrector controls.
# \author Tommaso Barani
#
# Exercise the real binding against hand-derived C++ contract values: defaults
# 2/2/0, orders 1..5, non-negative corrector steps, atomic refusals, and
# wrong-scheme errors. The checkpoint leg advances exactly three steps before
# saving and reloading the SAME solver, then compares stored metadata with the
# live getters. Validation and history policy remain in C++; this test only
# observes their Python-visible behavior.

import gc
import json
import math
from pathlib import Path
import tempfile

import alouette
import numpy as np

NX = 16
NY = 12
LX = 8.0
LY = 6.0
DT = 0.01
CHECKPOINT_STEPS = 3

_checks = 0


def require(condition, message):
    """Require one hand-derived contract expectation."""
    global _checks
    _checks += 1
    if not condition:
        raise AssertionError(message)


def expectException(exception_type, call, label, required_message):
    """Require an exception type and a message naming the refused control."""
    global _checks
    _checks += 1
    try:
        call()
    except exception_type as error:
        if required_message not in str(error):
            raise AssertionError(
                f"{label}: message {str(error)!r} lacks {required_message!r}"
            ) from error
    except Exception as error:
        raise AssertionError(
            f"{label}: expected {exception_type.__name__}, got "
            f"{type(error).__name__}: {error}"
        ) from error
    else:
        raise AssertionError(f"{label}: expected {exception_type.__name__}")


def main():
    grid = None
    model = None
    abm = None
    stabilized = None
    setter = None
    getter = None
    call = None
    wrong_controls = None
    failure = None

    alouette.init()
    try:
        grid = alouette.Grid(nx=NX, ny=NY, lx=LX, ly=LY)
        model = alouette.Model("spinodal_ch")
        abm = alouette.Solver(grid, model, dt=DT, scheme="abm")
        stabilized = alouette.Solver(grid, model, dt=DT)

        # Keep the first missing-method failure in THIS frame so the exception
        # cleanup below can preserve its type and message as the primary RED.
        defaults = (abm.predictorOrder(), abm.correctorOrder(),
                    abm.correctorSteps())
        require(defaults == (2, 2, 0),
                f"ABM defaults: got {defaults}, expected (2, 2, 0)")

        for setter_name, getter_name in (
                ("setPredictorOrder", "predictorOrder"),
                ("setCorrectorOrder", "correctorOrder")):
            setter = getattr(abm, setter_name)
            getter = getattr(abm, getter_name)
            for order in (1, 3, 5):
                setter(order)
                require(getter() == order,
                        f"{getter_name} after set to {order}: got {getter()}")

        for steps in (0, 2):
            abm.setCorrectorSteps(steps)
            require(abm.correctorSteps() == steps,
                    f"correctorSteps after set to {steps}: "
                    f"got {abm.correctorSteps()}")

        # Every refused setter must leave ALL THREE observed values unchanged.
        for setter_name, getter_name, control in (
                ("setPredictorOrder", "predictorOrder", "predictorOrder"),
                ("setCorrectorOrder", "correctorOrder", "correctorOrder")):
            setter = getattr(abm, setter_name)
            getter = getattr(abm, getter_name)
            for order in (0, 6):
                before = (abm.predictorOrder(), abm.correctorOrder(),
                          abm.correctorSteps())
                expectException(ValueError, lambda: setter(order),
                                 f"{control}={order}", control)
                after = (abm.predictorOrder(), abm.correctorOrder(),
                         abm.correctorSteps())
                require(after == before,
                        f"{control}={order} changed state: {before} -> {after}")

        before = (abm.predictorOrder(), abm.correctorOrder(),
                  abm.correctorSteps())
        expectException(ValueError, lambda: abm.setCorrectorSteps(-1),
                         "correctorSteps=-1", "correctorSteps")
        after = (abm.predictorOrder(), abm.correctorOrder(),
                 abm.correctorSteps())
        require(after == before,
                f"correctorSteps=-1 changed state: {before} -> {after}")

        wrong_controls = (
            ("setPredictorOrder", lambda: stabilized.setPredictorOrder(3)),
            ("predictorOrder", lambda: stabilized.predictorOrder()),
            ("setCorrectorOrder", lambda: stabilized.setCorrectorOrder(3)),
            ("correctorOrder", lambda: stabilized.correctorOrder()),
            ("setCorrectorSteps", lambda: stabilized.setCorrectorSteps(2)),
            ("correctorSteps", lambda: stabilized.correctorSteps()),
        )
        for name, call in wrong_controls:
            expectException(RuntimeError, call, f"stabilized.{name}",
                             'scheme="abm"')

        abm.setPredictorOrder(3)
        abm.setCorrectorOrder(4)
        abm.setCorrectorSteps(2)
        abm.setField(0, np.full((1, NY, NX), 0.25, dtype=np.float64))
        for _ in range(CHECKPOINT_STEPS):
            abm.step()
        require(math.isclose(abm.time(), CHECKPOINT_STEPS * DT,
                             rel_tol=0.0, abs_tol=1.0e-15),
                f"checkpoint leg advanced to t={abm.time()}, expected "
                f"{CHECKPOINT_STEPS * DT} after {CHECKPOINT_STEPS} steps")

        with tempfile.TemporaryDirectory(prefix="m8_abm_controls_") as directory:
            checkpoint = Path(directory) / "abm_controls.h5"
            abm.saveCheckpoint(str(checkpoint))
            report = abm.loadCheckpoint(str(checkpoint))

        live = (abm.predictorOrder(), abm.correctorOrder(),
                abm.correctorSteps())
        require(live == (3, 4, 2),
                f"checkpoint getters: got {live}, expected (3, 4, 2)")
        stored = (report["stored_predictor_order"],
                  report["stored_corrector_order"],
                  report["stored_corrector_steps"])
        require(stored == live,
                f"checkpoint metadata {stored} disagrees with getters {live}")
        require(report["stored_history"] == "saved",
                f"three-step checkpoint history: {report['stored_history']!r}")
        require(not report["history_reset"],
                "same-solver strict checkpoint reload unexpectedly reset history")
        print("CHECKPOINT " + json.dumps({
            "steps_advanced": CHECKPOINT_STEPS,
            "time": abm.time(),
            "getters": {
                "predictorOrder": live[0],
                "correctorOrder": live[1],
                "correctorSteps": live[2],
            },
            "stored_predictor_order": report["stored_predictor_order"],
            "stored_corrector_order": report["stored_corrector_order"],
            "stored_corrector_steps": report["stored_corrector_steps"],
            "stored_history": report["stored_history"],
            "history_reset": report["history_reset"],
        }, sort_keys=True), flush=True)
    except Exception as error:
        # Save only the type and message, not a traceback that can keep a
        # solver alive through strict finalize. The same failure is raised
        # after cleanup, so RED still identifies the actual broken contract.
        failure = (type(error), str(error))
    finally:
        # Bound methods and lambdas also own solver references; clear them
        # before the solvers, model, and grid, then call strict finalize().
        call = None
        setter = None
        getter = None
        wrong_controls = None
        abm = None
        stabilized = None
        model = None
        grid = None
        gc.collect()
        alouette.finalize()

    if failure is not None:
        error_type, message = failure
        raise error_type(message) from None
    print(f"PASS m8.abm_controls: {_checks} checks", flush=True)


if __name__ == "__main__":
    main()
