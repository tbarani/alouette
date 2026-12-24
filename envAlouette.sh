#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file envAlouette.sh
# \brief Sourceable environment setup: spack activation + view-first
#        CMAKE_PREFIX_PATH + the built Python module on PYTHONPATH.
# \author Tommaso Barani
#
# WHY THIS FILE EXISTS. The build/test recipe (AGENTS.md, "Build / test
# (verified)") used to be re-typed by hand or regenerated into
# /tmp/alouette_env.sh on every shell, and it is easy to get half right --
# each omission in a measured way:
#   * `spack env activate -d <repo> --sh` ALONE is not enough for a fresh
#     configure: it never sets CMAKE_PREFIX_PATH, so find_package(Heffte 2.4)
#     fails (measured). The repo's `.spack-env/view` must come FIRST on the
#     prefix path -- view-first is load-bearing for zlib too (the view's zlib
#     is zlib-ng in compat mode and must beat /usr/include/zlib.h).
#   * the Python interface (M8) needs the BUILT module: PYTHONPATH must carry
#     <build>/python or `import alouette` fails.
#   * OMP_NUM_THREADS: multi-rank runs and the test suite want 1 (Kokkos
#     would otherwise start one thread per core in EVERY rank -- measured
#     thrash). This script defaults it to 1 only when the caller has not set
#     it, and says so in the status line.
#
# USAGE
#   source envAlouette.sh [build-dir]      # default: build
#   source envAlouette.sh build-mgis       # the ALOUETTE_WITH_MGIS=ON tree
#
#   spack is located as: $ALOUETTE_SPACK_ROOT/bin/spack (if set), else
#   `spack` on PATH, else a checkout at $HOME/school_milano/spack, else the
#   historical $HOME/project_bis/spack (deleted 2026-10-29; the alouette env
#   was reinstalled under school_milano/spack the same day).
#
# WHAT IT DOES NOT DO. It does not install spack, concretize/install the
# environment, or configure the build tree -- it prints soft hints when the
# view or the build directory is missing. Re-sourcing is harmless.
#
# The manual recipe it automates (kept in AGENTS.md as the record):
#   SPACK=<...>/bin/spack
#   $SPACK env activate -d <repo> --sh > /tmp/alouette_env.sh
#   source /tmp/alouette_env.sh
#   export CMAKE_PREFIX_PATH=<repo>/.spack-env/view:$CMAKE_PREFIX_PATH

# Executed instead of sourced: the environment would not persist. Refuse.
if [ "${BASH_SOURCE[0]:-}" = "$0" ]; then
  echo "envAlouette: source this file instead of executing it:" >&2
  echo "  source envAlouette.sh [build-dir]" >&2
  exit 2
fi

# The repo root is this file's directory, whatever the caller's cwd.
_ALOUETTE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"

# The build directory: first argument, else ALOUETTE_BUILD_DIR, else `build`.
_ALOUETTE_BUILD="${1:-${ALOUETTE_BUILD_DIR:-build}}"
[[ "$_ALOUETTE_BUILD" = /* ]] || _ALOUETTE_BUILD="${_ALOUETTE_ROOT}/${_ALOUETTE_BUILD}"

# --- locate spack -----------------------------------------------------------
_ALOUETTE_SPACK_BIN=""
if [ -n "${ALOUETTE_SPACK_ROOT:-}" ] && [ -x "${ALOUETTE_SPACK_ROOT}/bin/spack" ]; then
  _ALOUETTE_SPACK_BIN="${ALOUETTE_SPACK_ROOT}/bin/spack"
elif command -v spack >/dev/null 2>&1; then
  _ALOUETTE_SPACK_BIN="$(command -v spack)"
elif [ -n "${HOME:-}" ] && [ -x "${HOME}/projects/spack/bin/spack" ]; then
  _ALOUETTE_SPACK_BIN="${HOME}/projects/spack/bin/spack"
elif [ -n "${HOME:-}" ] && [ -x "${HOME}/school_milano/spack/bin/spack" ]; then
  _ALOUETTE_SPACK_BIN="${HOME}/school_milano/spack/bin/spack"
elif [ -n "${HOME:-}" ] && [ -x "${HOME}/project_bis/spack/bin/spack" ]; then
  _ALOUETTE_SPACK_BIN="${HOME}/project_bis/spack/bin/spack"
else
  echo "envAlouette: spack not found. Either put it on PATH or set" >&2
  echo "  ALOUETTE_SPACK_ROOT=<spack-root>  (its bin/spack is used)." >&2
  return 1 2>/dev/null || exit 1
fi

# --- activate the environment ----------------------------------------------
# Exported for sibling scripts: configureAlouette.sh --nofftw locates an
# installed ~fftw heFFTe through this spack binary.
export ALOUETTE_SPACK_BIN="$_ALOUETTE_SPACK_BIN"
# `-d <dir>` activates the directory environment (the checked-in spack.yaml).
# The measured-working flag order on spack 1.0.1 is `env activate -d <dir>
# --sh` (the `-e -d <dir> env activate --sh` form errors on 1.0.1).
_ALOUETTE_ACT="$("$_ALOUETTE_SPACK_BIN" env activate -d "$_ALOUETTE_ROOT" --sh 2>/dev/null)" || _ALOUETTE_ACT=""
if [ -z "$_ALOUETTE_ACT" ]; then
  # Fallback for the `spack env create alouette spack.yaml` workflow (the
  # named form; the -d form above is the measured one on this box).
  _ALOUETTE_ACT="$("$_ALOUETTE_SPACK_BIN" env activate alouette --sh 2>/dev/null)" || _ALOUETTE_ACT=""
fi
if [ -z "$_ALOUETTE_ACT" ]; then
  echo "envAlouette: could not activate the spack environment. Tried:" >&2
  echo "  spack env activate -d \"$_ALOUETTE_ROOT\" --sh" >&2
  echo "  spack env activate alouette --sh" >&2
  echo "  check that the environment exists and is installed (spack install)." >&2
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
unset _ALOUETTE_ACT _ALOUETTE_RESTORE_NOUNSET

# --- view-first CMAKE_PREFIX_PATH (configure needs it; zlib must not win) ---
export CMAKE_PREFIX_PATH="${_ALOUETTE_ROOT}/.spack-env/view${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"

# --- the built Python module (M8): `import alouette` from anywhere ----------
export PYTHONPATH="${_ALOUETTE_BUILD}/python${PYTHONPATH:+:${PYTHONPATH}}"

# --- OMP_NUM_THREADS: default 1 only when the caller did not choose ---------
_ALOUETTE_OMP_NOTE=""
if [ -z "${OMP_NUM_THREADS:-}" ]; then
  export OMP_NUM_THREADS=1
  _ALOUETTE_OMP_NOTE=" (OMP_NUM_THREADS defaulted to 1; export it before sourcing for threaded runs)"
fi

# --- soft checks + status ---------------------------------------------------
if [ ! -e "${_ALOUETTE_ROOT}/.spack-env/view" ]; then
  echo "envAlouette: WARNING: ${_ALOUETTE_ROOT}/.spack-env/view is missing;" >&2
  echo "  install the environment first:  cd ${_ALOUETTE_ROOT} && spack install" >&2
fi
if [ ! -d "${_ALOUETTE_BUILD}" ]; then
  echo "envAlouette: note: '${_ALOUETTE_BUILD}' is not configured yet -- configure with:" >&2
  echo "  cmake -S \"${_ALOUETTE_ROOT}\" -B \"${_ALOUETTE_BUILD}\" -DCMAKE_BUILD_TYPE=Release" >&2
fi
echo "envAlouette: ready -- root ${_ALOUETTE_ROOT}, build '${_ALOUETTE_BUILD}', $(python3 --version 2>/dev/null || echo 'python3 not found')${_ALOUETTE_OMP_NOTE}"

unset _ALOUETTE_ROOT _ALOUETTE_BUILD _ALOUETTE_SPACK_BIN _ALOUETTE_OMP_NOTE
