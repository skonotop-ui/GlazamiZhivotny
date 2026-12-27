#!/usr/bin/env bash
# Bootstrap the sandbox Python stack for this skill (added 2026-12-26).
# Sandbox packages do NOT persist across sessions: cv2/mediapipe/
# onnxruntime/dlib must be reinstalled into /tmp/pylibs + /tmp/idpkgs
# and imported with PYTHONPATH=/tmp/pylibs:/tmp/idpkgs.
# Idempotent: exits immediately when the stack already imports.
set -e
export PYTHONPATH=/tmp/pylibs:/tmp/idpkgs${PYTHONPATH:+:$PYTHONPATH}
if python3 -c "import cv2, mediapipe, onnxruntime, dlib" 2>/dev/null; then
  echo "[setup_env] stack OK (cv2/mediapipe/onnxruntime/dlib importable)"
  exit 0
fi
echo "[setup_env] installing stack into /tmp/pylibs + /tmp/idpkgs ..."
python3 -m pip install -q --target /tmp/pylibs \
  opencv-python-headless==4.10.0.84 numpy==1.26.4 mediapipe==0.10.21 onnxruntime==1.19.2 onnx==1.16.2
# mediapipe transitively installs opencv-contrib (non-headless, needs
# libGL.so.1) which shadows the headless build -> remove and reinstall
# headless with --no-deps (proven fix, 2026-12-26).
rm -rf /tmp/pylibs/cv2
python3 -m pip install -q --force-reinstall --no-deps --target /tmp/pylibs \
  opencv-python-headless==4.10.0.84
python3 -m pip install -q --target /tmp/idpkgs dlib-bin face-recognition-models
python3 -c "import cv2, mediapipe, onnxruntime, dlib; print('[setup_env] stack OK, cv2', cv2.__version__)"
