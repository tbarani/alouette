#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file check_docs.sh
# \brief Fail if Doxygen reports a warning for the project's own sources.
# \author Tommaso Barani
#
# Usage:
#   ./scripts/check_docs.sh
#
# Why this exists: "the docs are warning-clean" is a claim that rots. It was
# true once by hand and would have been silently false the next time a member was
# added. This turns it into a gate.
#
# The Doxyfile sets WARN_NO_PARAMDOC=YES, so this catches a documented function
# that is missing a \param as well as an undocumented one.
#
# Version sensitivity: warnings are Doxygen-version dependent (this project was
# verified with 1.9.8). If a newer Doxygen introduces a warning the fix belongs
# in the source, not in a suppression -- but if the diff is purely a version
# artefact, say so in the commit.
set -euo pipefail

cd "$(dirname "$0")/.."

if ! command -v doxygen >/dev/null 2>&1; then
  echo "SKIP: doxygen is not installed; documentation not checked"
  exit 0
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
