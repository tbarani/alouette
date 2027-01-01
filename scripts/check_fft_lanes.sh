#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file check_fft_lanes.sh
# \brief Verify the FFTW opt-in lanes on INSTALLED trees (opt-in plan PR 4 §2-§3).
# \author Tommaso Barani
#
# Lane "stock" (default / no-FFTW): stage-install a `--nofftw` build tree and
#   assert zero libfftw3 linkage (readelf / ldd / nm), no FindFFTW3.cmake
#   installed, no FFTW3 target reference in AlouetteTargets.cmake, installed
#   config records WITH_FFTW=OFF / HEFFTE_HAS_FFTW=OFF / ALLOW_FFTW=OFF, an
#   external find_package(Alouette) consumer configures+builds+runs against
#   the matching ~fftw heFFTe, and the SAME consumer is REFUSED at configure
#   time when its heFFTe carries FFTW (ODR/ABI consistency guard).
# Lane "fftw" (opt-in FFTW via heFFTe): stage-install an `--fftw=on` tree,
#   assert libfftw3 IS linked (documented opt-in), config records
#   HEFFTE_HAS_FFTW=ON / ALLOW_FFTW=ON, consumer works against the +fftw
#   heFFTe and is REFUSED against a ~fftw heFFTe.
# Lane "direct" (opt-in FFTW direct host backend, optional): same idea for a
#   tree configured with -DALOUETTE_HOST_FFT_BACKEND=FFTW; asserts
#   FindFFTW3.cmake IS installed and the config activates
#   find_dependency(FFTW3). Skipped when the tree is absent.
# Lane "audit": every `fftw_` / `FFTW3` / `heffte::backend::fftw` reference in
#   src/, include/, cmake/ and the CMakeLists stays inside the reviewed
#   allowlist, and in the critical C++/CMake sources inside the opt-in guard
#   ranges (ALOUETTE_HOST_FFT_FFTW / Heffte_ENABLE_FFTW / if(ALOUETTE_WITH_FFTW)).
# Lane "spack": the candidate no-FFTW env's concretized lock contains heffte
#   and NO fftw node (read-only parse; no env is created or modified).
#
# The script is read-only with respect to the spack envs and the build trees:
# installs go to a staging prefix under STAGE_ROOT (default /tmp) and the only
# spack access is `spack -E find` (discovery) plus lock-file parsing.
#
# Usage: scripts/check_fft_lanes.sh
# Environment overrides:
#   LANES               subset of "stock fftw direct audit spack" (default: all)
#   STOCK_BUILD         no-FFTW build tree      (default <root>/build-stock)
#   FFTW_BUILD          opt-in heFFTe tree      (default <root>/build-fftwon)
#   DIRECT_FFTW_BUILD   direct FFTW host tree   (default <root>/build-direct-fftw)
#   DEPS_PREFIX         merged dependency prefix added to PATH / LD_LIBRARY_PATH
#                       and CMAKE_PREFIX_PATH (default <root>/.spack-env/view)
#   FFTW_HEFFTE         prefix whose heFFTe carries FFTW, used as the mismatch
#                       counterpart in the consumer tests (default DEPS_PREFIX)
#   STOCK_HEFFTE        ~fftw heFFTe prefix     (default: discovered via spack,
#                       AVX-512 preferred)
#   CODEGEN_PYTHON      python with sympy for the consumer codegen
#                       (default $DEPS_PREFIX/bin/python3, else python3)
#   STAGE_ROOT          staging area            (default /tmp/alouette-fft-lanes)
#   NOFFTW_LOCK         candidate env lock file (default the alouette-nofftw env)
#   SKIP_CONSUMER=1     skip the external-consumer configure/build/run tests
#
# CI mapping (hosted runner, deps built from source): DEPS_PREFIX=<deps>,
# FFTW_HEFFTE=<deps>/heffte-fftw, STOCK_HEFFTE=<deps>/heffte-stock,
# CODEGEN_PYTHON=/usr/bin/python3, LANES="stock fftw direct audit".

set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LANES="${LANES:-stock fftw direct audit spack}"
STOCK_BUILD="${STOCK_BUILD:-$ROOT/build-stock}"
FFTW_BUILD="${FFTW_BUILD:-$ROOT/build-fftwon}"
DIRECT_FFTW_BUILD="${DIRECT_FFTW_BUILD:-$ROOT/build-direct-fftw}"
DEPS_PREFIX="${DEPS_PREFIX:-$ROOT/.spack-env/view}"
FFTW_HEFFTE="${FFTW_HEFFTE:-$DEPS_PREFIX}"
STAGE_ROOT="${STAGE_ROOT:-/tmp/alouette-fft-lanes}"
CONSUMER_SRC="$ROOT/examples/16_composable_multiphysics/external_consumer"
NOFFTW_LOCK="${NOFFTW_LOCK:-/home/tb263902/projects/spack/var/spack/environments/alouette-nofftw/spack.lock}"
if [ -z "${CODEGEN_PYTHON:-}" ]; then
  if [ -x "$DEPS_PREFIX/bin/python3" ]; then
    CODEGEN_PYTHON="$DEPS_PREFIX/bin/python3"
  else
    CODEGEN_PYTHON=python3
  fi
fi
SPACK_BIN="${ALOUETTE_SPACK_BIN:-$(command -v spack 2>/dev/null || true)}"
if [ -z "$SPACK_BIN" ] && [ -x /home/tb263902/projects/spack/bin/spack ]; then
  SPACK_BIN=/home/tb263902/projects/spack/bin/spack
fi

PASS=0
FAIL=0
ok()   { PASS=$((PASS + 1)); printf 'PASS: %s\n' "$1"; }
bad()  { FAIL=$((FAIL + 1)); printf 'FAIL: %s\n' "$1"; }
info() { printf 'INFO: %s\n' "$1"; }

want() { case " $LANES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

# check_true <description> <command...>: pass when the command succeeds.
check_true() {
  local desc="$1"; shift
  if "$@" > /dev/null 2>&1; then ok "$desc"; else bad "$desc"; fi
}
# check_false <description> <command...>: pass when the command fails.
check_false() {
  local desc="$1"; shift
  if "$@" > /dev/null 2>&1; then bad "$desc"; else ok "$desc"; fi
}

# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------
check_true "preflight: cmake available" command -v cmake
check_true "preflight: readelf available" command -v readelf
check_true "preflight: deps prefix exists" test -d "$DEPS_PREFIX"
check_true "preflight: consumer source exists" test -f "$CONSUMER_SRC/CMakeLists.txt"

want stock && {
  if [ ! -f "$STOCK_BUILD/CMakeCache.txt" ]; then
    bad "preflight: no-FFTW build tree $STOCK_BUILD missing (configureAlouette.sh build-stock --nofftw)"
  fi
}
want fftw && {
  if [ ! -f "$FFTW_BUILD/CMakeCache.txt" ]; then
    bad "preflight: opt-in build tree $FFTW_BUILD missing (configureAlouette.sh build-fftwon --fftw=on)"
  fi
}

# Discover the ~fftw heFFTe prefix (prefer an AVX-512 stock build) when the
# caller did not pin STOCK_HEFFTE.
if want stock || want fftw; then
  if [ -z "${STOCK_HEFFTE:-}" ]; then
    STOCK_HEFFTE=""
    if [ -n "$SPACK_BIN" ]; then
      while IFS= read -r prefix; do
        [ -d "$prefix" ] || continue
        if [ -z "$STOCK_HEFFTE" ]; then STOCK_HEFFTE="$prefix"; fi
        if grep -q '#define Heffte_ENABLE_AVX512' "$prefix/include/heffte_config.h" 2>/dev/null; then
          STOCK_HEFFTE="$prefix"
          break
        fi
      done < <("$SPACK_BIN" -E find --format '{prefix}' 'heffte~fftw' 2>/dev/null)
    fi
  fi
  if [ -z "$STOCK_HEFFTE" ] || [ ! -d "$STOCK_HEFFTE" ]; then
    bad "preflight: no ~fftw heFFTe prefix found (set STOCK_HEFFTE)"
  else
    ok "preflight: stock heFFTe prefix = $STOCK_HEFFTE"
    check_true "preflight: stock heFFTe is FFTW-free" \
      bash -c "! grep -q '#define Heffte_ENABLE_FFTW' '$STOCK_HEFFTE/include/heffte_config.h'"
  fi
  check_true "preflight: FFTW_HEFFTE heFFTe carries FFTW" \
    grep -q '#define Heffte_ENABLE_FFTW' "$FFTW_HEFFTE/include/heffte_config.h"
fi

if [ "$FAIL" -gt 0 ]; then
  echo "=== RESULT: $PASS passed, $FAIL failed (preflight) ==="
  exit 1
fi

mkdir -p "$STAGE_ROOT"

# ---------------------------------------------------------------------------
# Lane "stock": no-FFTW install tree
# ---------------------------------------------------------------------------
STAGE_STOCK="$STAGE_ROOT/stock"
STAGE_FFTW="$STAGE_ROOT/fftw"
STAGE_DIRECT="$STAGE_ROOT/direct-fftw"

if want stock; then
  rm -rf "$STAGE_STOCK"
  check_true "install: no-FFTW tree stages to $STAGE_STOCK" \
    cmake --install "$STOCK_BUILD" --prefix "$STAGE_STOCK"

  CFG_STOCK="$STAGE_STOCK/lib/cmake/Alouette/AlouetteConfig.cmake"
  TGT_STOCK="$STAGE_STOCK/lib/cmake/Alouette/AlouetteTargets.cmake"
  BIN_STOCK="$STAGE_STOCK/bin/alouette"
  LIB_STOCK="$STAGE_STOCK/lib/libalouette_core.a"

  check_true "stock: installed CLI binary exists" test -f "$BIN_STOCK"
  check_false "stock: readelf -d bin/alouette has no libfftw3 entry" \
    bash -c "readelf -d '$BIN_STOCK' | grep -qi fftw"
  check_false "stock: ldd bin/alouette resolves no libfftw3" \
    bash -c "ldd '$BIN_STOCK' 2>/dev/null | grep -qi fftw"
  if [ -f "$LIB_STOCK" ]; then
    check_false "stock: static libalouette_core.a has no undefined fftw symbols" \
      bash -c "nm -u '$LIB_STOCK' 2>/dev/null | grep -qi fftw"
  else
    SO_STOCK=$(find "$STAGE_STOCK/lib" -name 'libalouette_core.so*' | head -1)
    check_false "stock: shared libalouette_core has no libfftw3 entry" \
      bash -c "readelf -d '$SO_STOCK' | grep -qi fftw"
  fi
  # CMake substitutes boolean variables as TRUE/FALSE or ON/OFF depending on
  # how the build set them; accept both spellings.
  check_true "stock: config records ALOUETTE_WITH_FFTW OFF" \
    grep -qE '^set\(ALOUETTE_WITH_FFTW (OFF|FALSE)\)$' "$CFG_STOCK"
  check_true "stock: config records ALOUETTE_HEFFTE_HAS_FFTW OFF" \
    grep -qE '^set\(ALOUETTE_HEFFTE_HAS_FFTW (OFF|FALSE)\)$' "$CFG_STOCK"
  check_true "stock: config records ALOUETTE_ALLOW_FFTW OFF" \
    grep -qE '^set\(ALOUETTE_ALLOW_FFTW (OFF|FALSE)\)$' "$CFG_STOCK"
  check_true "stock: config records host backend POCKETFFT" \
    grep -q '^set(ALOUETTE_HOST_FFT_BACKEND "POCKETFFT")$' "$CFG_STOCK"
  check_false "stock: FindFFTW3.cmake is NOT installed" \
    test -f "$STAGE_STOCK/lib/cmake/Alouette/FindFFTW3.cmake"
  check_false "stock: AlouetteTargets.cmake references no FFTW3 target" \
    grep -q 'FFTW3' "$TGT_STOCK"
  check_false "stock: installed public headers include no fftw3.h" \
    bash -c "grep -rn 'fftw3.h' '$STAGE_STOCK/include'"
fi

# ---------------------------------------------------------------------------
# Lane "fftw": opt-in FFTW (via heFFTe) install tree
# ---------------------------------------------------------------------------
if want fftw; then
  rm -rf "$STAGE_FFTW"
  check_true "install: opt-in heFFTe tree stages to $STAGE_FFTW" \
    cmake --install "$FFTW_BUILD" --prefix "$STAGE_FFTW"

  CFG_FFTW="$STAGE_FFTW/lib/cmake/Alouette/AlouetteConfig.cmake"
  BIN_FFTW="$STAGE_FFTW/bin/alouette"

  check_true "fftw: installed CLI binary exists" test -f "$BIN_FFTW"
  check_true "fftw: readelf -d bin/alouette DOES link libfftw3 (documented opt-in)" \
    bash -c "readelf -d '$BIN_FFTW' | grep -qi fftw"
  check_true "fftw: config records ALOUETTE_HEFFTE_HAS_FFTW ON" \
    grep -qE '^set\(ALOUETTE_HEFFTE_HAS_FFTW (ON|TRUE)\)$' "$CFG_FFTW"
  check_true "fftw: config records ALOUETTE_ALLOW_FFTW ON" \
    grep -qE '^set\(ALOUETTE_ALLOW_FFTW (ON|TRUE)\)$' "$CFG_FFTW"
fi

# ---------------------------------------------------------------------------
# Lane "direct": opt-in FFTW direct host backend (optional tree)
# ---------------------------------------------------------------------------
HAVE_DIRECT=0
if want direct; then
  if [ -f "$DIRECT_FFTW_BUILD/CMakeCache.txt" ]; then
    HAVE_DIRECT=1
    rm -rf "$STAGE_DIRECT"
    check_true "install: direct-FFTW tree stages to $STAGE_DIRECT" \
      cmake --install "$DIRECT_FFTW_BUILD" --prefix "$STAGE_DIRECT"

    CFG_DIRECT="$STAGE_DIRECT/lib/cmake/Alouette/AlouetteConfig.cmake"
    BIN_DIRECT="$STAGE_DIRECT/bin/alouette"
    check_true "direct: config records host backend FFTW" \
      grep -q '^set(ALOUETTE_HOST_FFT_BACKEND "FFTW")$' "$CFG_DIRECT"
    check_true "direct: config records ALOUETTE_WITH_FFTW ON" \
      grep -qE '^set\(ALOUETTE_WITH_FFTW (ON|TRUE)\)$' "$CFG_DIRECT"
    check_true "direct: FindFFTW3.cmake IS installed for the direct FFTW build" \
      test -f "$STAGE_DIRECT/lib/cmake/Alouette/FindFFTW3.cmake"
    check_true "direct: readelf -d bin/alouette links libfftw3" \
      bash -c "readelf -d '$BIN_DIRECT' | grep -qi fftw"
  else
    info "direct: tree $DIRECT_FFTW_BUILD absent; lane skipped"
  fi
fi

# ---------------------------------------------------------------------------
# External consumer tests (part of lanes stock/fftw/direct; SKIP_CONSUMER=1
# skips them)
# ---------------------------------------------------------------------------
# configure_consumer <name> <stage-prefix> <heffte-provider-prefix> <cxxflags>
# Returns the configure exit code; logs to $STAGE_ROOT/consumer-<name>.log.
configure_consumer() {
  local name="$1" stage="$2" heffte_provider="$3" cxxflags="$4"
  local b="$STAGE_ROOT/consumer-$name"
  rm -rf "$b"
  PATH="$DEPS_PREFIX/bin:$PATH" OMP_NUM_THREADS=1 cmake -S "$CONSUMER_SRC" -B "$b" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$stage;$heffte_provider;$DEPS_PREFIX" \
    -DCMAKE_CXX_FLAGS="$cxxflags" \
    -DALOUETTE_CODEGEN_PYTHON="$CODEGEN_PYTHON" \
    > "$STAGE_ROOT/consumer-$name.log" 2>&1
}

# build_and_run_consumer <name>: build and run a configured consumer.
build_and_run_consumer() {
  local name="$1"
  local b="$STAGE_ROOT/consumer-$name"
  PATH="$DEPS_PREFIX/bin:$PATH" OMP_NUM_THREADS=1 cmake --build "$b" -j8 \
    > "$STAGE_ROOT/consumer-$name.build.log" 2>&1 || return 1
  PATH="$DEPS_PREFIX/bin:$PATH" \
    LD_LIBRARY_PATH="$DEPS_PREFIX/lib:$DEPS_PREFIX/lib64:$STOCK_HEFFTE/lib:$FFTW_HEFFTE/lib:${LD_LIBRARY_PATH:-}" \
    OMP_NUM_THREADS=1 mpirun -np 1 "$b/out_of_tree_app" \
    > "$STAGE_ROOT/consumer-$name.run.log" 2>&1
}

if [ "${SKIP_CONSUMER:-0}" = "1" ]; then
  info "consumer: external consumer tests skipped (SKIP_CONSUMER=1)"
else
  if want stock; then
    # stock-positive: no-FFTW install + matching ~fftw heFFTe -> must work.
    if configure_consumer "stock-positive" "$STAGE_STOCK" "$STOCK_HEFFTE" "-I$STOCK_HEFFTE/include"; then
      ok "stock-consumer: no-FFTW install configures against matching ~fftw heFFTe"
      if build_and_run_consumer "stock-positive"; then
        ok "stock-consumer: external consumer builds and RUNS against no-FFTW install"
        if grep -q 'out_of_tree_app: loaded' "$STAGE_ROOT/consumer-stock-positive.run.log"; then
          ok "stock-consumer: run completed the physics problem"
        else
          bad "stock-consumer: run output missing success line"
        fi
      else
        bad "stock-consumer: external consumer build/run failed (see consumer-stock-positive.*.log)"
      fi
    else
      bad "stock-consumer: no-FFTW install refused the MATCHING ~fftw heFFTe (see consumer-stock-positive.log)"
    fi

    # stock-negative: no-FFTW install + FFTW-carrying heFFTe -> must be REFUSED.
    if configure_consumer "stock-negative" "$STAGE_STOCK" "$FFTW_HEFFTE" ""; then
      bad "stock-consumer: no-FFTW install ACCEPTED an FFTW heFFTe (guard missing)"
    elif grep -q 'ODR/ABI mismatch' "$STAGE_ROOT/consumer-stock-negative.log"; then
      ok "stock-consumer: no-FFTW install REFUSES an FFTW heFFTe (ODR/ABI guard fires)"
    else
      bad "stock-consumer: refusal without the ODR/ABI message (see consumer-stock-negative.log)"
    fi
  fi

  if want fftw; then
    # fftw-positive: opt-in install + matching +fftw heFFTe -> must work.
    if configure_consumer "fftw-positive" "$STAGE_FFTW" "$FFTW_HEFFTE" ""; then
      ok "fftw-consumer: opt-in install configures against matching +fftw heFFTe"
      if build_and_run_consumer "fftw-positive"; then
        ok "fftw-consumer: external consumer builds and RUNS against opt-in install"
      else
        bad "fftw-consumer: external consumer build/run failed (see consumer-fftw-positive.*.log)"
      fi
    else
      bad "fftw-consumer: opt-in install refused the MATCHING +fftw heFFTe (see consumer-fftw-positive.log)"
    fi

    # fftw-negative: opt-in install + ~fftw heFFTe -> must be REFUSED.
    if configure_consumer "fftw-negative" "$STAGE_FFTW" "$STOCK_HEFFTE" "-I$STOCK_HEFFTE/include"; then
      bad "fftw-consumer: opt-in install ACCEPTED a ~fftw heFFTe (guard missing)"
    elif grep -q 'ODR/ABI mismatch' "$STAGE_ROOT/consumer-fftw-negative.log"; then
      ok "fftw-consumer: opt-in install REFUSES a ~fftw heFFTe (ODR/ABI guard fires)"
    else
      bad "fftw-consumer: refusal without the ODR/ABI message (see consumer-fftw-negative.log)"
    fi
  fi

  if [ "$HAVE_DIRECT" -eq 1 ]; then
    # direct-positive: direct FFTW host backend install + matching env.
    if configure_consumer "direct-positive" "$STAGE_DIRECT" "$FFTW_HEFFTE" ""; then
      ok "direct-consumer: direct-FFTW install configures (installed FindFFTW3 resolves)"
      if build_and_run_consumer "direct-positive"; then
        ok "direct-consumer: external consumer builds and RUNS against direct-FFTW install"
      else
        bad "direct-consumer: external consumer build/run failed (see consumer-direct-positive.*.log)"
      fi
    else
      bad "direct-consumer: direct-FFTW install refused the matching env (see consumer-direct-positive.log)"
    fi
  fi
fi

# ---------------------------------------------------------------------------
# Lane "audit": guard audit
# ---------------------------------------------------------------------------
# Files where FFTW references are expected and reviewed: the discovery module
# itself (installed only for FFTW builds), the CMake opt-in wiring, the two
# host-transform implementations behind ALOUETTE_HOST_FFT_FFTW, the heFFTe
# backend tag behind Heffte_ENABLE_FFTW, provenance/key names, and pocketfft
# comments. ANY hit outside this set fails the audit.
ALLOWED=(
  cmake/FindFFTW3.cmake
  cmake/AlouetteConfigTemplate.cmake
  cmake/BuildStamp.cmake.in
  CMakeLists.txt
  src/CMakeLists.txt
  src/fft/BatchedR2C.cxx
  src/fft/RealTransform.cxx
  src/fft/FieldFft.cxx
  src/core/BuildInfo.cxx
  include/alouette/fft/HeffteBackend.h
  include/internal/fft/third_party/pocketfft/README.md
  include/internal/fft/third_party/pocketfft/pocketfft_hdronly.h
)
AUDIT_PATTERN='fftw_|FFTW3|heffte::backend::fftw'

# guard_check_pp <file> <guard-tag>: every non-comment line matching
# AUDIT_PATTERN must sit inside a preprocessor block guarded by <guard-tag>
# (any enclosing #if carrying the tag accepts the hit; #else/#elif neutralize
# the top block).
guard_check_pp() {
  awk -v tag="$2" -v pat="$AUDIT_PATTERN" '
    /^[[:space:]]*#[[:space:]]*if/ {
      if (index($0, tag) > 0) stack[++depth] = tag; else stack[++depth] = "other"
      next
    }
    /^[[:space:]]*#[[:space:]]*(else|elif)/ { if (depth > 0) stack[depth] = "other"; next }
    /^[[:space:]]*#[[:space:]]*endif/ { if (depth > 0) depth--; next }
    /^[[:space:]]*(\/\/|\*|\/\*)/ { next }
    $0 ~ pat {
      guarded = 0
      for (i = 1; i <= depth; i++) if (stack[i] == tag) guarded = 1
      if (!guarded) { print FILENAME ":" FNR ": unguarded: " $0; bad = 1 }
    }
    END { exit bad }
  ' "$1"
}

# guard_check_cmake <file> <guard-tag>: same idea for CMake if()/endif()
# blocks; # comments and option() declarations are skipped (an option()
# declares the guard variable itself, so its docstring legitimately names
# FFTW3 outside any guard).
guard_check_cmake() {
  awk -v tag="$2" -v pat="$AUDIT_PATTERN" '
    /^[[:space:]]*if\(/ {
      if (index($0, tag) > 0) stack[++depth] = tag; else stack[++depth] = "other"
      next
    }
    /^[[:space:]]*(else|elseif)\(/ { if (depth > 0) stack[depth] = "other"; next }
    /^[[:space:]]*endif\(/ { if (depth > 0) depth--; next }
    /^[[:space:]]*#/ { next }
    # option() declares the guard variable itself, so its docstring
    # legitimately names FFTW3 outside any guard; skip the whole call,
    # including continuation lines.
    in_option { if ($0 ~ /\)[[:space:]]*$/) in_option = 0; next }
    /^[[:space:]]*option\(/ { if ($0 !~ /\)[[:space:]]*$/) in_option = 1; next }
    $0 ~ pat {
      guarded = 0
      for (i = 1; i <= depth; i++) if (stack[i] == tag) guarded = 1
      if (!guarded) { print FILENAME ":" FNR ": unguarded: " $0; bad = 1 }
    }
    END { exit bad }
  ' "$1"
}

if want audit; then
  if command -v rg > /dev/null 2>&1; then
    actual_hits=$(cd "$ROOT" && rg -l "$AUDIT_PATTERN" src include cmake CMakeLists.txt 2>/dev/null | sort)
    unexpected=0
    while IFS= read -r f; do
      [ -z "$f" ] && continue
      found=0
      for a in "${ALLOWED[@]}"; do
        if [ "$f" = "$a" ]; then found=1; break; fi
      done
      if [ "$found" -eq 0 ]; then
        bad "audit: unexpected FFTW reference in $f (outside the reviewed allowlist)"
        unexpected=1
      fi
    done <<< "$actual_hits"
    if [ "$unexpected" -eq 0 ]; then
      ok "audit: all FFTW references confined to the reviewed allowlist ($(echo "$actual_hits" | grep -c .) files)"
    fi

    if guard_check_pp "$ROOT/src/fft/BatchedR2C.cxx" 'ALOUETTE_HOST_FFT_FFTW'; then
      ok "audit: BatchedR2C.cxx FFTW code inside ALOUETTE_HOST_FFT_FFTW guards"
    else
      bad "audit: BatchedR2C.cxx has unguarded FFTW references"
    fi
    if guard_check_pp "$ROOT/src/fft/RealTransform.cxx" 'ALOUETTE_HOST_FFT_FFTW'; then
      ok "audit: RealTransform.cxx FFTW code inside ALOUETTE_HOST_FFT_FFTW guards"
    else
      bad "audit: RealTransform.cxx has unguarded FFTW references"
    fi
    if guard_check_pp "$ROOT/include/alouette/fft/HeffteBackend.h" 'Heffte_ENABLE_FFTW'; then
      ok "audit: HeffteBackend.h fftw backend tag inside Heffte_ENABLE_FFTW guard"
    else
      bad "audit: HeffteBackend.h has unguarded FFTW references"
    fi
    if guard_check_cmake "$ROOT/src/CMakeLists.txt" 'ALOUETTE_WITH_FFTW'; then
      ok "audit: src/CMakeLists.txt FFTW wiring inside if(ALOUETTE_WITH_FFTW)"
    else
      bad "audit: src/CMakeLists.txt has unguarded FFTW wiring"
    fi
    if guard_check_cmake "$ROOT/CMakeLists.txt" 'ALOUETTE_WITH_FFTW'; then
      ok "audit: root CMakeLists.txt FFTW wiring inside if(ALOUETTE_WITH_FFTW)"
    else
      bad "audit: root CMakeLists.txt has unguarded FFTW wiring"
    fi
    check_true "audit: HeffteBackend.h still refuses the MKL CPU backend" \
      grep -q 'alouette does not support the heFFTe MKL CPU backend' "$ROOT/include/alouette/fft/HeffteBackend.h"
    check_true "audit: HeffteBackend.h stock fallback is explicit" \
      grep -q 'using heffte_backend_t = heffte::backend::stock;' "$ROOT/include/alouette/fft/HeffteBackend.h"
  else
    info "audit: rg unavailable; guard audit skipped"
  fi
fi

# ---------------------------------------------------------------------------
# Lane "spack": candidate no-FFTW env graph (read-only lock parse)
# ---------------------------------------------------------------------------
if want spack; then
  if [ ! -f "$NOFFTW_LOCK" ]; then
    info "spack: candidate env lock $NOFFTW_LOCK absent; graph check skipped"
  elif python3 - "$NOFFTW_LOCK" <<'PYEOF'
import json, sys
with open(sys.argv[1]) as fh:
    lock = json.load(fh)
specs = lock.get("concrete_specs") or {}
if not specs and isinstance(lock.get("specs"), list):
    specs = {s.get("hash", str(i)): s for i, s in enumerate(lock["specs"])}
names = sorted({v.get("name", "?") for v in specs.values()})
print("INFO: concretized graph nodes: " + ", ".join(names))
if "heffte" not in names:
    print("FAIL: heffte missing from the candidate no-FFTW graph")
    sys.exit(1)
if any(n == "fftw" or n.startswith("fftw-") for n in names):
    print("FAIL: fftw present in the candidate no-FFTW graph")
    sys.exit(1)
print("INFO: heffte present, fftw absent from the concretized graph")
PYEOF
  then
    ok "spack: candidate no-FFTW env graph contains heffte and no fftw node"
  else
    bad "spack: candidate no-FFTW env graph check failed (see output above)"
  fi
fi

# ---------------------------------------------------------------------------
echo "=== RESULT: $PASS passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
