#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file spack-env.sh
# \brief Put the spack-built dependencies for the `alouette` env on PATH /
#        CMAKE_PREFIX_PATH / LD_LIBRARY_PATH / PYTHONPATH.
# \author Tommaso Barani

set -euo pipefail

# school_milano since 2026-10-29 (project_bis was deleted); the env was reinstalled there.
export SPACK_ROOT="${SPACK_ROOT:-/home/tommy/school_milano/spack}"
# shellcheck source=/dev/null
source "$SPACK_ROOT/share/spack/setup-env.sh" >/dev/null 2>&1

ALOUETTE_ENV_DIR="${ALOUETTE_ENV_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
mapfile -t _prefixes \
  < <(spack -e "$ALOUETTE_ENV_DIR" find --format '{prefix}' 2>/dev/null | sort -u)

_pp=""; _bin=""; _lib=""; _py=""
for p in "${_prefixes[@]}"; do
  [ -d "$p" ] || continue
  _pp="${_pp}${p};"
  [ -d "$p/bin" ] && _bin="${p}/bin:${_bin}"
  [ -d "$p/lib" ] && _lib="${p}/lib:${_lib}"
  [ -d "$p/lib64" ] && _lib="${p}/lib64:${_lib}"
  # Python packages (py-sympy) install into a per-package
  # lib/python3.x/site-packages; expose them on PYTHONPATH for the codegen.
  for sp in "$p"/lib/python3.*/site-packages; do
    [ -d "$sp" ] && _py="${sp}:${_py}"
  done
done

export CMAKE_PREFIX_PATH="${_pp}${CMAKE_PREFIX_PATH:-}"
export PATH="${_bin}${PATH}"
export LD_LIBRARY_PATH="${_lib}${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${_py}${PYTHONPATH:-}"
