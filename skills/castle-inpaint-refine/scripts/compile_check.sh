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
# Smoke gate (with deps available): CLI --help must work and the
# no-weights path must exit 2 (BLOCKED), not crash. Skipped honestly
# when cv2/mediapipe are unavailable (e.g. bare CI runner: compile-only).
if python3 -c "import cv2" 2>/dev/null; then
  python3 skills/castle-inpaint-refine/scripts/arcface_calibrate.py --help >/dev/null
  _model=skills/castle-inpaint-refine/models/arcfaceresnet100-11-int8.onnx
  if [ ! -f "$_model" ]; then
    set +e
    python3 skills/castle-inpaint-refine/scripts/arcface_calibrate.py >/dev/null 2>&1
    _rc=$?
    set -e
    if [ "$_rc" -ne 2 ]; then
      echo "[compile_check] SMOKE FAIL: BLOCKED path exit=$_rc (expected 2)"
      exit 1
    fi
  fi
  echo "[compile_check] smoke OK (--help + BLOCKED exit2)"
else
  echo "[compile_check] smoke SKIP (deps unavailable here; CI is compile-only)"
fi
echo "[compile_check] OK"
