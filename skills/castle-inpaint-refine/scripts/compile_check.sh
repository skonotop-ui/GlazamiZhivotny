#!/usr/bin/env bash
# Pre-commit syntax gate (2026-12-26, after the d096683 tail-corruption
# incident): compile every repository Python tool/script with the same
# file set as CI (.github/workflows/tests.yml) and fail closed.
# Run BEFORE git commit; chain with && so a failure blocks the commit:
#   bash skills/castle-inpaint-refine/scripts/compile_check.sh && git commit ...
set -euo pipefail
cd "$(dirname "$0")/../../.."
python3 -m py_compile tools/*.py audit/*.py \
  skills/castle-banquet-uploads/scripts/*.py \
  skills/castle-inpaint-refine/scripts/*.py
echo "[compile_check] OK"
