# Model files (weights NOT committed — download and place here)

Fetch + verify all of these with:

```bash
python3 ../scripts/download_models.py
```

(run from this directory, or anywhere — paths are resolved relative to the script)

## lama_wfp16_dyn.onnx — REQUIRED for the LaMa wall pass (adopted 2026-12-26)

- LaMa (big-lama) large-mask inpainting, fp16 weights / fp32 compute,
  dynamic H,W. Apache-2.0; derived from Carve/LaMa-ONNX, original
  project advimman/lama. Wraps the receptive field over the whole image
  via fast Fourier convolutions: strong on repetitive structures
  (stone/block walls) and large holes where exemplar patch-copy and
  diffusion both degrade.
- Source (split parts in-repo, concatenate in order):
  `https://github.com/vagenralexx/lama-onnx-fp16-dyn`
  (`lama_wfp16_dyn.onnx.part00` + `.part01`), via `git clone`.
- Size 106290278 bytes, sha256
  `7bb5891e8b9a1628180d7ee5ca1278a9ea2729eee36ea67eb776af14fc1d53c2`
  (verify! `download_models.py` does this and refuses a mismatch).
- Runtime: `pip install onnxruntime==1.19.2`. H,W multiples of 32
  (handled by `inpaint_tools.lama_inpaint` crop snapping); input image
  float 0–1 RGB, mask float 0–1, output float 0–255 RGB.
- Validated in sandbox 2026-12-25 (legacy skill) and re-verified
  2026-12-26: clone + concat + sha256 match; pixel-lock composite keeps
  outside-mask pixels bit-exact.

## ArcFace verification (buffalo_s) — OPTIONAL identity gate upgrade

- InsightFace `buffalo_s.zip` (det_500m + w600k_mcb ArcFace embeddings)
  from `https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip`.
- **Blocked in this sandbox**: GitHub release assets redirect to
  `objects.githubusercontent.com`, which returns curl exit 35.
  `scripts/verify_faces.py` therefore gates on MediaPipe geometry
  metrics by default and uses dlib 128-d embeddings only if that
  optional install succeeded. In an unrestricted environment, place
  the unzipped `buffalo_s/` here and the download script will use it.
  dlib 128-d embeddings were also attempted 2026-12-26 (cmake 4.5.1,
  3.31.6 and 3.27.9 via PyPI): dlib 19.24.2's bundled pybind11 fails
  CMake configure in this sandbox (three attempts), so no embedding
  model is installed here; `verify_faces.py` geometry gate is the
  operative identity check, the embedding code path is ready to
  activate where dlib installs cleanly.

## GFPGAN — NOT adopted (do not add)

- `gfpgan-v1.3.onnx` (340 MB, clibdev/GFPGAN-onnxruntime-demo release
  asset) was experimental in the legacy skill: never validated
  end-to-end, CDN unreachable here (same curl-35 block), and it
  hallucinates face detail — identity drift risk at our face sizes
  outweighs any sharpness gain. The legacy experimental script was
  deleted with `castle-photo-refine` (2026-12-26 cleanup).
