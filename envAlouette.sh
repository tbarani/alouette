#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file envAlouette.sh
# \brief Sourceable environment setup: activate the Spack environment, prepend
#        the view to CMAKE_PREFIX_PATH, add the built Python module to
#        PYTHONPATH, and default OMP_NUM_THREADS=1.
# \author Tommaso Barani

if [ "${BASH_SOURCE[0]:-}" = "$0" ]; then
  echo "envAlouette: source this file instead of executing it:" >&2
  echo "  source envAlouette.sh [build-dir]" >&2
  exit 2
fi

_ALOUETTE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
_ALOUETTE_BUILD="${1:-${ALOUETTE_BUILD_DIR:-build}}"
[[ "$_ALOUETTE_BUILD" = /* ]] || _ALOUETTE_BUILD="${_ALOUETTE_ROOT}/${_ALOUETTE_BUILD}"

# Locate spack via ALOUETTE_SPACK_ROOT or PATH.
_ALOUETTE_SPACK_BIN=""
if [ -n "${ALOUETTE_SPACK_ROOT:-}" ] && [ -x "${ALOUETTE_SPACK_ROOT}/bin/spack" ]; then
  _ALOUETTE_SPACK_BIN="${ALOUETTE_SPACK_ROOT}/bin/spack"
elif command -v spack >/dev/null 2>&1; then
  _ALOUETTE_SPACK_BIN="$(command -v spack)"
else
  echo "envAlouette: spack not found. Put spack on PATH or set ALOUETTE_SPACK_ROOT." >&2
  return 1 2>/dev/null || exit 1
fi

export ALOUETTE_SPACK_BIN="$_ALOUETTE_SPACK_BIN"

# Keep an already-active Spack environment; otherwise honour ALOUETTE_SPACK_ENV,
# falling back to the directory environment and then the named 'alouette' env.
_ALOUETTE_VIEW=""
if [ -n "${SPACK_ENV:-}" ] && [ -d "${SPACK_ENV}/.spack-env/view" ]; then
  _ALOUETTE_VIEW="${SPACK_ENV}/.spack-env/view"
else
  _ALOUETTE_ENV_NAME="${ALOUETTE_SPACK_ENV:-alouette}"
  _ALOUETTE_ACT=""
  if [ -n "${ALOUETTE_SPACK_ENV:-}" ]; then
    _ALOUETTE_ACT="$("$_ALOUETTE_SPACK_BIN" env activate "$_ALOUETTE_ENV_NAME" --sh 2>/dev/null)" || _ALOUETTE_ACT=""
  fi
  if [ -z "$_ALOUETTE_ACT" ]; then
    _ALOUETTE_ACT="$("$_ALOUETTE_SPACK_BIN" env activate -d "$_ALOUETTE_ROOT" --sh 2>/dev/null)" || _ALOUETTE_ACT=""
  fi
  if [ -z "$_ALOUETTE_ACT" ]; then
    _ALOUETTE_ACT="$("$_ALOUETTE_SPACK_BIN" env activate "$_ALOUETTE_ENV_NAME" --sh 2>/dev/null)" || _ALOUETTE_ACT=""
  fi
  if [ -z "$_ALOUETTE_ACT" ]; then
    echo "envAlouette: could not activate Spack environment (-d '$_ALOUETTE_ROOT' or '$_ALOUETTE_ENV_NAME')." >&2
    return 1 2>/dev/null || exit 1
  fi

  _ALOUETTE_RESTORE_NOUNSET=0
  case "$-" in
    *u*) _ALOUETTE_RESTORE_NOUNSET=1; set +u ;;
  esac
  eval "$_ALOUETTE_ACT"
  if [ "$_ALOUETTE_RESTORE_NOUNSET" -eq 1 ]; then
    set -u
  fi
  unset _ALOUETTE_ACT _ALOUETTE_RESTORE_NOUNSET _ALOUETTE_ENV_NAME
  if [ -n "${SPACK_ENV:-}" ] && [ -d "${SPACK_ENV}/.spack-env/view" ]; then
    _ALOUETTE_VIEW="${SPACK_ENV}/.spack-env/view"
  elif [ -d "${_ALOUETTE_ROOT}/.spack-env/view" ]; then
    _ALOUETTE_VIEW="${_ALOUETTE_ROOT}/.spack-env/view"
  fi
fi

# Keep the Spack view first on CMAKE_PREFIX_PATH so view packages win over /usr.
if [ -n "$_ALOUETTE_VIEW" ]; then
  export CMAKE_PREFIX_PATH="${_ALOUETTE_VIEW}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"
fi
unset _ALOUETTE_VIEW

export PYTHONPATH="${_ALOUETTE_BUILD}/python${PYTHONPATH:+:${PYTHONPATH}}"

_ALOUETTE_OMP_NOTE=""
if [ -z "${OMP_NUM_THREADS:-}" ]; then
  export OMP_NUM_THREADS=1
  _ALOUETTE_OMP_NOTE=" (OMP_NUM_THREADS defaulted to 1)"
fi

if [ ! -e "${_ALOUETTE_ROOT}/.spack-env/view" ]; then
  echo "envAlouette: WARNING: ${_ALOUETTE_ROOT}/.spack-env/view is missing; run 'spack install'." >&2
fi
if [ ! -d "${_ALOUETTE_BUILD}" ]; then
  echo "envAlouette: note: '${_ALOUETTE_BUILD}' does not exist yet; run ./configureAlouette.sh." >&2
fi
echo "envAlouette: ready -- root ${_ALOUETTE_ROOT}, build '${_ALOUETTE_BUILD}', $(python3 --version 2>/dev/null || echo 'python3 not found')${_ALOUETTE_OMP_NOTE}"

unset _ALOUETTE_ROOT _ALOUETTE_BUILD _ALOUETTE_SPACK_BIN _ALOUETTE_OMP_NOTE
