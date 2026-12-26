---
name: photo-quality-python
description: Conservative Python (OpenCV) photo quality improvement — analysis-first enhancement pipeline (report -> denoise -> optional Lanczos upscale -> gentle tone/colour -> capped unsharp) with before|after sheets and honest limits. Use when asked to "make/improve/enhance photo quality with Python", fix a soft/noisy/dark photo, upscale for print/screen, or judge whether classical processing can help at all. Classical processing only: it cannot invent detail; AI upscalers/restorers hallucinate and must be labelled as such. For per-face graft work on the castle composite use skills/castle-photo-refine instead.
---

# Photo Quality in Python (conservative enhancement skill)

Improve a photo's technical quality with OpenCV — measurably, reversibly, and
without inventing content. The pipeline is deliberately boring: **analyse ->
denoise -> (optional) upscale -> gentle tone -> mild sharpen -> sheet ->
judge**. Every parameter is capped; the sheet decides acceptance, metrics
only advise.

## Prerequisites

```bash
pip install --break-system-packages opencv-python-headless==4.10.0.84 pillow numpy
# sandbox: PEP668; NEVER opencv-python (non-headless) — libGL conflict
```

## Stage 0 — Intake discipline

- Never overwrite the input (`photo_enhance.py` refuses in-place writes).
  Work on a copy; keep the original untouched.
- Screenshots and viewer-scaled exports are **derivatives**: their pixels are
  already downscaled/compressed. Enhancing them adds sharpness theatre, not
  detail (measured in the S6 audits: screenshot crops lap128 11–13 vs 47.5 for
  the source file). Ask for the original file when the result matters.
- EXIF orientation is applied on load (`photo_report.load_rgb`); phone photos
  often store pixels rotated.

## Stage 1 — Report before touching anything

```bash
python3 skills/photo-quality-python/scripts/photo_report.py <image> --json report_before.json
```

Read: resolution, `laplacian_var` (softness), `noise_sigma_est`, mean luma,
clipped black/white % **per channel** (`clip_by_channel_pct_B_G_R_lo_hi` — a
single-channel clip can hide inside a normal luma mean), `canny_edge_pct` /
`grad_p95` (how much of the frame is high-contrast edge: hair, rims, text),
colourfulness. The `verdict_hint` is a starting point, not a decision.
Compressed JPEGs inflate lapVar with blockiness — treat a high lapVar on a
low-quality JPEG as "texture?" and confirm on the sheet at 100% zoom.

## Stage 2 — Enhance

```bash
# automatic (recommended default): denoise/sharpen/gamma from the report
python3 skills/photo-quality-python/scripts/photo_enhance.py <image> \
    --auto --out <out.jpg> --sheet <sheet.jpg> --report <metrics.json>

# explicit control
python3 skills/photo-quality-python/scripts/photo_enhance.py <image> \
    --denoise 10 --upscale 2 --sharpen 0.3 --clahe 1.5 --saturate 1.05 \
    --out <out.jpg> --sheet <sheet.jpg>
```

Parameter rules (each earned by a failure in the castle audits):

- **Denoise before sharpen/upscale.** Sharpening noise bakes it in; NLM
  (`fastNlMeansDenoisingColored`) first, strength from the noise estimate.
- **Sharpen amount capped at 0.5** (hard cap in code). Above ~0.6, unsharp
  rings visible halos on edges — especially after upscaling.
- **Face/edge protection on by default** (`--no-protect` to disable): unsharp
  is scaled down (×0.35) inside dilated **detected face boxes** and (×0.6) on
  the top-5% gradient edges, where halos and texture-crunch show first
  (hairlines, nasolabial folds); the factor map is blurred so mask borders
  cannot step. The raw YCrCb skin heuristic is reported only as a diagnostic
  (`skin_heuristic_pct_raw`, `skin_outside_face_pct`) — measured on a warm
  castle-source frame it false-positives on 36.5% of the frame (wood/walls/
  costumes), so it must never drive the mask directly. If no faces are
  detected (tiny faces in a wide scene), protection falls back to edges-only
  and `face_zone_protected_pct=0` says so in the run printout. Detection
  escalates honestly: full frame -> 2x upscale -> overlapping tiles, and the
  sheet strip + stats record `faces_detected` and `detection_mode`
  (`full|upscale2x|tiles|none`) so a fallback is never silent about cause.
  Measured: warm castle frame finds 4 faces via tiles (face boxes 3.4%),
  portrait finds 1 via full. Regression guard:
  `scripts/skin_regression_check.py` asserts the mask stays face-driven
  (`skin_outside_face_pct` is a tracked diagnostic baseline, currently
  ~24.9% warm / ~44.3% portrait) — run it after any mask change.
- **Blockiness guard:** `canny_edge_pct > 8` in auto mode caps sharpen at 0.05
  (extreme edge density usually means JPEG/platform texture, not detail;
  unsharp would outline the DCT/platform grid — conservative by design).
- **Per-channel clip warnings + gamma rollback:** after the pipeline, any
  channel whose highlight clip rises >0.05pp or shadow clip >1.0pp vs input is
  listed as a warning (also in JSON). In auto mode gamma additionally gets a
  **rollback guard**: the candidate gamma is simulated on the pre-tone image;
  if any channel's highlight clip would rise >0.10pp, gamma is halved toward
  1.0 (max 3 steps, then disabled) — the run prints each relaxation. Attribution
  matters: on the warm test frame the R-highlight rise (+0.24pp final) traced
  to the **denoise** stage (0.30%->0.51%), not gamma (gamma-only delta 0.00pp,
  shadow clips all improved) — the rollback correctly kept gamma 0.85, and
  gamma-off was strictly worse on shadows. Judge warnings by stage, not headlines.
- **Upscale = Lanczos interpolation only.** It redistributes existing pixels;
  it does not recover detail. State the factor honestly in any report.
- **Tone gentle:** CLAHE on L only (clip ≤ ~2), gamma auto-limited to
  [0.8, 1.25] toward mean luma 0.45, saturation within ±10% unless asked.
- Export JPEG quality 95 (or PNG for intermediates). Re-saving JPEG→JPEG at
  low quality compounds artefacts.

## Stage 3 — Judge on the sheet

Open the `--sheet` before|after image. Acceptance checklist:

- [ ] No halos on high-contrast edges (buildings, text, plate rims, hairlines).
- [ ] Skin/texture not plastic or waxy (over-denoise) and not crunchy (over-sharpen).
- [ ] Fine detail (foliage, fabric, cutlery) not smeared into mush.
- [ ] Colours not clipped or shifted; blacks/whites not crushed.
- [ ] Report metrics moved the right way **and** the sheet looks better —
      lapVar alone proves nothing (sharpening/hallucination inflate it).

The sheet carries a run-metadata strip (input name + md5 prefix + size,
all parameters, lapVar before/after **at input size**, per-channel clipping)
so sheets from a test series cannot be confused. If the sheet regresses,
reduce sharpen/denoise and re-run; never ship a metrics-only win.

## Stage 4 — Report honestly

State: input size/source (original or screenshot-derivative), operations with
parameters, output size factor, before/after metrics, and the sheet path.
Never claim "AI-restored detail" for classical processing, and never present
upscaler-synthesized texture as recovered original detail. See
`references/limits.md`.

## Scripts

- `scripts/photo_report.py` — metrics only (resolution, lapVar, noise, exposure).
- `scripts/photo_enhance.py` — pipeline CLI (`--auto` or explicit flags,
  refuses in-place overwrite, optional `--sheet` and `--report`).

## Related skills

- `skills/castle-photo-refine/` — face-level grafts/inpainting for the castle
  composite specifically (pixel-locked zones, identity gates). This skill is
  whole-frame technical quality only; do not use whole-frame filters there.
