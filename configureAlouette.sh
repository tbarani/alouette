#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file configureAlouette.sh
# \brief One-shot configure: spack activation + view-first CMAKE_PREFIX_PATH
#        + the build options (GPU OFF by default), in the order they need.
# \author Tommaso Barani
#
# WHY THIS FILE EXISTS. A fresh configure needs three things in order, each
# of which fails in a measured way when omitted (see envAlouette.sh's
# header): the spack activation, CMAKE_PREFIX_PATH with the repo's
# .spack-env/view FIRST, and -- only for a GPU build -- nvcc_wrapper as
# CMAKE_CXX_COMPILER (use a fresh directory when changing compilers). This
# script is that sequence plus the option plumbing:
#
#   ./configureAlouette.sh                     # build/      host-only (default)
#   ./configureAlouette.sh build-gpu --gpu     # build-gpu/  CUDA build
#   ./configureAlouette.sh build-mgis --mgis   # build-mgis/ MGIS tree
#
# USAGE
#   ./configureAlouette.sh [build-dir] [--gpu] [--mgis] [--no-python]
#                          [-- <extra cmake args>]
#
# WHAT IT DOES NOT DO. It does not install the spack env (spack install does
# that, under a pty on a GPU host -- AGENTS.md 2026-11-18) and it does not
# build; afterwards: cmake --build <dir> -j8.

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: configureAlouette.sh [build-dir] [--gpu] [--mgis] [--no-python]
                           [-- <extra cmake args>]

Relative build paths resolve from the repository root. The positional path
wins over ALOUETTE_BUILD_DIR; otherwise use build-gpu with --gpu, or build.
ALOUETTE_BUILD_TYPE defaults to Release. Python defaults to ON.
Pass extra CMake arguments after --. Explicit wrapper flags (--gpu, --mgis,
--no-python) take precedence over extra -D settings, while extra -D settings
override wrapper defaults. Use CXX for a custom host compiler in a fresh tree;
--gpu selects the view's nvcc_wrapper.
EOF
}

fail() {
  echo "configureAlouette: $*" >&2
  exit 2
}

_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 1
BUILD_DIR=
GPU=OFF
MGIS=OFF
PYTHON=ON
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)   usage; exit 0 ;;
    --gpu)       GPU=ON; shift ;;
    --mgis)      MGIS=ON; shift ;;
    --no-python) PYTHON=OFF; shift ;;
    --)          shift; EXTRA=("$@"); break ;;
    -*)          fail "unknown option '$1'; use --help or pass CMake options after --" ;;
    *)           [[ -z "$BUILD_DIR" && -n "$1" ]] || fail "expected one nonempty build directory"
                 BUILD_DIR="$1"; shift ;;
  esac
done
[[ "$GPU" != ON || "$MGIS" != ON ]] || fail "--gpu and --mgis require separate build trees"

# Compiler and source/build selection are wrapper-owned. Catch both forms of
# -D assignment (one token and two tokens), before invoking any tools.
for arg in ${EXTRA[@]+"${EXTRA[@]}"}; do
  case "$arg" in
    -S*|-B*|--preset*|--fresh|-DCMAKE_CXX_COMPILER=*|-DCMAKE_CXX_COMPILER:*|\
    CMAKE_CXX_COMPILER=*|CMAKE_CXX_COMPILER:*)
      fail "cannot forward '$arg'; use a dedicated build directory and select the compiler before first configure" ;;
  esac
done

default_dir=build
[[ "$GPU" != ON ]] || default_dir=build-gpu
BUILD_DIR="${BUILD_DIR:-${ALOUETTE_BUILD_DIR:-$default_dir}}"
[[ "$BUILD_DIR" = /* ]] || BUILD_DIR="$_REPO/$BUILD_DIR"

cached_compiler=
if [[ -f "$BUILD_DIR/CMakeCache.txt" ]]; then
  while IFS= read -r line; do
    case "$line" in
      CMAKE_CXX_COMPILER:*=*) cached_compiler="${line#*=}"; break ;;
    esac
  done < "$BUILD_DIR/CMakeCache.txt"
fi

wrapper="$_REPO/.spack-env/view/bin/nvcc_wrapper"
is_nvcc_wrapper=0
if [[ -n "$cached_compiler" ]]; then
  if [[ "$cached_compiler" == "$wrapper" ]] ||
     { [[ -e "$wrapper" ]] && [[ "$cached_compiler" -ef "$wrapper" ]]; } ||
     [[ "$(basename "$cached_compiler")" == "nvcc_wrapper" ]]; then
    is_nvcc_wrapper=1
  fi
fi

COMPILER_ARGS=()
if [[ "$GPU" = ON ]]; then
  if [[ -n "$cached_compiler" && "$is_nvcc_wrapper" -eq 0 ]]; then
    fail "'$BUILD_DIR' uses '$cached_compiler'; choose a fresh GPU build directory"
  fi
  if [[ ! -x "$wrapper" ]]; then
    wrapper="$(command -v nvcc_wrapper 2>/dev/null || true)"
  fi
  [[ -n "$wrapper" && -x "$wrapper" ]] || fail "nvcc_wrapper not found at '$_REPO/.spack-env/view/bin/nvcc_wrapper'; install the GPU Spack environment"
  if [[ -n "$cached_compiler" && "$cached_compiler" != "$wrapper" &&
        ! "$cached_compiler" -ef "$wrapper" ]]; then
    fail "'$BUILD_DIR' uses '$cached_compiler'; choose a fresh GPU build directory"
  fi
  COMPILER_ARGS+=("-DCMAKE_CXX_COMPILER=$wrapper")
else
  if [[ -n "$cached_compiler" && "$is_nvcc_wrapper" -eq 1 ]]; then
    fail "'$BUILD_DIR' uses '$cached_compiler'; choose a fresh host build directory"
  fi
fi

# Env activation + view-first CMAKE_PREFIX_PATH + PYTHONPATH for THIS tree
# (envAlouette.sh takes the build dir as its argument and defaults
# OMP_NUM_THREADS to 1 unless the caller set it).
source "$_REPO/envAlouette.sh" "$BUILD_DIR" || { echo "configureAlouette: envAlouette.sh failed" >&2; exit 1; }

DEFAULT_ARGS=(-DCMAKE_BUILD_TYPE="${ALOUETTE_BUILD_TYPE:-Release}")
EXPLICIT_ARGS=()
if [[ "$GPU" = ON ]]; then
  EXPLICIT_ARGS+=(-DALOUETTE_WITH_GPU=ON)
else
  DEFAULT_ARGS+=(-DALOUETTE_WITH_GPU=OFF)
fi
if [[ "$MGIS" = ON ]]; then
  EXPLICIT_ARGS+=(-DALOUETTE_WITH_MGIS=ON)
else
  DEFAULT_ARGS+=(-DALOUETTE_WITH_MGIS=OFF)
fi
if [[ "$PYTHON" = OFF ]]; then
  EXPLICIT_ARGS+=(-DALOUETTE_BUILD_PYTHON=OFF)
else
  DEFAULT_ARGS+=(-DALOUETTE_BUILD_PYTHON=ON)
fi

CMAKE_ARGS=(
  -S "$_REPO" -B "$BUILD_DIR"
  "${DEFAULT_ARGS[@]}"
  ${EXTRA[@]+"${EXTRA[@]}"}
  ${EXPLICIT_ARGS[@]+"${EXPLICIT_ARGS[@]}"}
  ${COMPILER_ARGS[@]+"${COMPILER_ARGS[@]}"}
)

printf 'configureAlouette: cmake'
printf ' %q' "${CMAKE_ARGS[@]}"
printf '\n'
cmake "${CMAKE_ARGS[@]}" || { echo "configureAlouette: cmake failed" >&2; exit 1; }
echo "configureAlouette: configured '$BUILD_DIR' (GPU=$GPU MGIS=$MGIS python=$PYTHON)"
printf 'configureAlouette: build with:  cmake --build %q -j8\n' "$BUILD_DIR"
