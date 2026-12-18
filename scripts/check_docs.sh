#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file check_docs.sh
# \brief Fail if Doxygen reports a warning for the project's own sources.
# \author Tommaso Barani

set -euo pipefail

cd "$(dirname "$0")/.."

if ! command -v doxygen >/dev/null 2>&1; then
  echo "SKIP: doxygen is not installed; documentation not checked"
  exit 77
fi

warnings="$(doxygen Doxyfile 2>&1 | grep -i 'warning' || true)"

if [ -n "$warnings" ]; then
  echo "FAIL: Doxygen reported warnings:"
  echo "$warnings" | head -40
  echo "..."
  echo "  ($(echo "$warnings" | wc -l) total; see build/doxygen/html/ for what did get documented)"
  exit 1
fi

echo "PASS: doxygen is warning-clean ($(doxygen --version))"
