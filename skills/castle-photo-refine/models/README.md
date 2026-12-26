# Model files (not committed — download and place here)

## lama_wfp16_dyn.onnx (required, stage 3)
- LaMa (big-lama) inpainting, fp16 weights / fp32 compute, dynamic H,W.
  Derived from Carve/LaMa-ONNX (Apache-2.0); original project advimman/lama.
- Source repo (split parts, must be concatenated in order):
  https://github.com/vagenralexx/lama-onnx-fp16-dyn
  (`lama_wfp16_dyn.onnx.part00` + `.part01`), or `git clone` the repo.
- Size 106290278 bytes, sha256
  `7bb5891e8b9a1628180d7ee5ca1278a9ea2729eee36ea67eb776af14fc1d53c2` (verify!).
- Runtime: `pip install onnxruntime==1.19.2`. H,W must be multiples of 32;
  input image float 0-1 RGB, mask float 0-1, output float 0-255.
  Validated in sandbox 2026-12-25 (outside-mask passthrough exact).

## gfpgan-v1.3.onnx (optional, stage 4)
- GFPGAN v1.3 face restoration exported to ONNX, 340 MB.
- Release asset: https://github.com/clibdev/GFPGAN-onnxruntime-demo/releases/download/1.0.0/gfpgan-v1.3.onnx
  (demo code: same repo). NOTE: release-asset CDN hosts
  (`objects.githubusercontent.com`) may be unreachable from restricted
  sandboxes — download in an unrestricted environment and place the file.
- Status: `scripts/restore_faces.py` implemented, not yet validated
  end-to-end. Validate on one seat and inspect identity drift first.
