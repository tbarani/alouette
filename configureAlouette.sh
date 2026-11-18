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
# CMAKE_CXX_COMPILER (set at first configure; CMake ignores a changed
# compiler on reconfigure, so a GPU tree must be a FRESH directory). This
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
#   --gpu with no explicit build-dir defaults the directory to build-gpu.
#   ALOUETTE_BUILD_TYPE (default Release) sets CMAKE_BUILD_TYPE.
#   Anything after `--` (or any unrecognized -D... flag) is forwarded to
#   cmake verbatim.
#
# WHAT IT DOES NOT DO. It does not install the spack env (spack install does
# that, under a pty on a GPU host -- AGENTS.md 2026-11-18) and it does not
# build; afterwards: cmake --build <dir> -j8.

_REPO="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"

BUILD_DIR="${ALOUETTE_BUILD_DIR:-build}"
GPU=OFF
MGIS=OFF
PYTHON=ON
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu)       GPU=ON; if [ "$BUILD_DIR" = "build" ]; then BUILD_DIR=build-gpu; fi; shift ;;
    --mgis)      MGIS=ON; shift ;;
    --no-python) PYTHON=OFF; shift ;;
    --)          shift; while [ $# -gt 0 ]; do EXTRA+=("$1"); shift; done ;;
    -*)          EXTRA+=("$1"); shift ;;
    *)           BUILD_DIR="$1"; shift ;;
  esac
done

# Env activation + view-first CMAKE_PREFIX_PATH + PYTHONPATH for THIS tree
# (envAlouette.sh takes the build dir as its argument and defaults
# OMP_NUM_THREADS to 1 unless the caller set it).
source "$_REPO/envAlouette.sh" "$BUILD_DIR" || { echo "configureAlouette: envAlouette.sh failed" >&2; exit 1; }

CMAKE_ARGS=(
  -S "$_REPO" -B "$_REPO/$BUILD_DIR"
  -DCMAKE_BUILD_TYPE="${ALOUETTE_BUILD_TYPE:-Release}"
  -DALOUETTE_WITH_GPU="$GPU"
  -DALOUETTE_WITH_MGIS="$MGIS"
)
if [ "$PYTHON" = OFF ]; then
  CMAKE_ARGS+=(-DALOUETTE_BUILD_PYTHON=OFF)
fi
if [ "$GPU" = ON ]; then
  # Kokkos+CUDA TUs must be compiled through the wrapper; nvcc itself comes
  # from PATH (the activated view's bin). Fresh build dir only: CMake keeps
  # the first CMAKE_CXX_COMPILER, so switching an existing tree needs
  # rm -rf of the tree first.
  CMAKE_ARGS+=(-DCMAKE_CXX_COMPILER="$_REPO/.spack-env/view/bin/nvcc_wrapper")
fi
if [ "${#EXTRA[@]}" -gt 0 ]; then
  CMAKE_ARGS+=("${EXTRA[@]}")
fi

echo "configureAlouette: cmake ${CMAKE_ARGS[*]}"
cmake "${CMAKE_ARGS[@]}" || { echo "configureAlouette: cmake failed" >&2; exit 1; }
echo "configureAlouette: configured '$_REPO/$BUILD_DIR' (GPU=$GPU MGIS=$MGIS python=$PYTHON)"
echo "configureAlouette: build with:  cmake --build '$_REPO/$BUILD_DIR' -j8"
