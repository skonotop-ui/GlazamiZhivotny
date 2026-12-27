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
  skills/castle-inpaint-refine/scripts/*.py tests/*.py
# Smoke gate (with deps available): CLI --help must work and the
# no-weights path must exit 2 (BLOCKED), not crash. Skipped honestly
# when cv2/mediapipe are unavailable (e.g. bare CI runner: compile-only).
if python3 -c "import cv2" 2>/dev/null; then
  python3 skills/castle-inpaint-refine/scripts/arcface_calibrate.py --help >/dev/null
  _model=skills/castle-inpaint-refine/models/arcfaceresnet100-11-int8.onnx
  if [ ! -f "$_model" ]; then
    _marker="$(mktemp)"; touch "$_marker"
    trap 'rc=$?; if [ -f "$_marker" ]; then find faces_output -maxdepth 1 -name "arcface_calibration_manifest_*" -newer "$_marker" -delete || echo "[compile_check] WARN cleanup failed: smoke-manifest sweep (rc=$rc preserved)" >&2; rm -f "$_marker" || echo "[compile_check] WARN cleanup failed: marker $_marker (rc=$rc preserved)" >&2; fi; exit "$rc"' EXIT
    set +e
    python3 skills/castle-inpaint-refine/scripts/arcface_calibrate.py >/dev/null 2>&1
    _rc=$?
    set -e
    # BLOCKED now writes a run manifest by design; remove the one from
    # THIS smoke run only (manual BLOCKED runs keep theirs as record).
    find faces_output -maxdepth 1 -name 'arcface_calibration_manifest_*.json' -newer "$_marker" -print -delete 2>/dev/null | sed 's/^/[compile_check] smoke manifest removed: /'
    rm -f "$_marker"
    if [ "$_rc" -ne 2 ]; then
      echo "[compile_check] SMOKE FAIL: BLOCKED path exit=$_rc (expected 2)"
      exit 1
    fi
  fi
  python3 -c "import onnx; print('[compile_check] onnx', onnx.__version__, 'present')" 2>/dev/null || echo "[compile_check] onnx MISSING (run setup_env.sh; opset manifest degrades to unavailable)"
  echo "[compile_check] smoke OK (--help + BLOCKED exit2)"
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    echo "arcface smoke: EXECUTED (--help + BLOCKED exit2) in this runner" >> "$GITHUB_STEP_SUMMARY"
  fi
else
  echo "[compile_check] smoke SKIP — BLOCKED path NOT executed in this runner (deps unavailable; CI is compile-only)"
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    echo "arcface smoke: NOT executed in this runner (deps unavailable; BLOCKED path unverified here)" >> "$GITHUB_STEP_SUMMARY"
  fi
fi
# Raw unittest evidence (v10 audit #2): verbatim output below, never a
# paraphrase. TEST_MODE marker separates runtime-executed (deps present)
# from skipUnless skipped (bare CI). Reports MUST quote this block.
_um="$(mktemp)"
set +e
python3 -m unittest discover -s tests -p 'test_arcface_harness_smoke.py' -v >"$_um" 2>&1
_urc=$?
set -e
echo "[compile_check] unittest raw output begin"
cat "$_um"
echo "[compile_check] unittest raw output end (exit=$_urc)"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  { echo "arcface unittest exit=$_urc (raw output in job log above)"; grep -E "TEST_MODE|OK|skipped" "$_um" | sed 's/^/arcface unittest: /' || true; } >> "$GITHUB_STEP_SUMMARY"
fi
rm -f "$_um"
if [ "$_urc" -ne 0 ]; then echo "[compile_check] UNITTEST FAIL exit=$_urc"; exit 1; fi
echo "[compile_check] OK"
