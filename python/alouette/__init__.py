# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""
\\file __init__.py
\\brief Python package wrapper re-exporting `_alouette` and session context.
\\author Tommaso Barani
"""
from contextlib import contextmanager
import gc
import os
import sys

# Expose _alouette's libalouette_core symbols (e.g. alouette::detail::run_3d)
# to dlopen()-loaded physics plugins from compile_physics() / load_physics(),
# then restore Python's default dlopen flags for unrelated imports.
if hasattr(sys, "getdlopenflags") and hasattr(os, "RTLD_GLOBAL"):
    _prev_dlopen_flags = sys.getdlopenflags()
    sys.setdlopenflags(_prev_dlopen_flags | os.RTLD_GLOBAL)
    try:
        from . import _alouette
    finally:
        sys.setdlopenflags(_prev_dlopen_flags)
else:
    from . import _alouette

from ._alouette import *  # noqa: F401,F403

__doc__ = _alouette.__doc__


@contextmanager
def session(allow_shared_gpu=False, device=False):
    """Manage the alouette runtime lifecycle cleanly with a `with` statement.

    \\param allow_shared_gpu Permit shared-GPU placement when `device=True`.
    \\param device Call `configure_device(allow_shared=allow_shared_gpu)`
                   before `init()`.
    \\return Context manager yielding `None` after initialization and
            running `gc.collect()` followed by `finalize()` on exit.
    """
    if device:
        _alouette.configure_device(allow_shared=allow_shared_gpu)
    _alouette.init()
    completed = False
    try:
        yield
        completed = True
    finally:
        gc.collect()
        if completed:
            _alouette.finalize()
        else:
            try:
                _alouette.finalize()
            except RuntimeError:
                pass
