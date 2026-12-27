---
name: castle-inpaint-refine
description: Inpainting toolkit (LaMa ONNX, exemplar, Telea) for castle photos — measured, gated content-aware fills without touching faces' identity. Use when asked to remove/repair regions, clean seams/halos/spots, or fill wall areas. Identity verification lives in castle-banquet-uploads (identity_embeddings.py).
---

# Castle Inpaint Refine — skill

Inpainting-based refinement of the masterpiece built by
`castle-banquet-uploads`. The base builder already uses exemplar fill for
excess-hair removal during compositing; this skill is the controlled
second stage: measured defect spots, seam rings, and a conservative
second-pass wall shave on S2/S3 — each gated numerically and visually
before it ships.

## Inputs / outputs

| Path | Role |
|---|---|
| `faces_output/masterpiece_hall_costumed.jpg` (+ `_2x`) | current final (never modified in place) |
| `faces_input/new_20261226/person_01..12.png`, `person_*_costumed_gen.jpg` | bust sources / landmarks reference |
| per-task inpainted candidates via `scripts/inpaint_tools.py` | output, gated by sibling `identity_embeddings.py` |
| (legacy `masterpiece_faces_castle*.jpg` rows removed — cleared 2026-12-26) | |

Run from repo root (deps: opencv-python-headless, numpy; landmarks reuse
the sibling skill's `face_tools.py` / `build_masterpiece.py`):

```bash
# refine_masterpiece.py was removed 2026-12-26 (its masterpiece_faces_castle*
# inputs/outputs were cleared in the workspace reset; old-scene chain).
# Identity verification for the current clean-hall costume pass:
python3 skills/castle-banquet-uploads/scripts/identity_embeddings.py --final
```

## Technique (decision rules, measured on this image)

Inpainting fills only from priors — inside a hole there is no data.
Pick the prior by mask shape and surrounding texture:

| Situation | Method | Why |
|---|---|---|
| Thin mask (≤ ~14 px wide): seam rings, skin spots, ghost strip | **Telea** fast-marching diffusion, radius 3–4 | every hole pixel has real neighbours a few px away; diffusion interpolates skin/cloth smoothly |
| Textured hole on stone wall / hair volume (excess curls) | **Exemplar** (Criminisi best-first patch copy, P = C·D), patch 13 | structure-then-texture copy preserves masonry grain; diffusion smears it into a flat smudge |
| Skin spot next to hair/clothing | **Telea only — never exemplar** | exemplar matches hair/cloth patches and *reproduces* the defect (measured v1: grey slab on S1 neck, unchanged S10 jaw, stone slab above S2 hairline) |
| Large hole / stone-wall texture | **LaMa ONNX** (big-lama fp16-dyn, pixel-locked composite) | Synthetic stone-hole benchmark 2026-12-26 (15,783 px holes, ground truth known): LaMa PSNR 27.09, MAE 7.25, gradient-energy ratio 0.99 vs Telea 24.07 / 0.38 (smear) and exemplar-13 17.51 / 1.78 (wrong-patch mosaic on large holes). Adopted with pixel-lock + gates after explicit user go-ahead; weights via `scripts/download_models.py` (GitHub clone + sha256 verify, see models/README.md) |

`inpaint_tools.inpaint_auto` encodes the thickness router
(max distance-to-known ≤ 7 px → Telea, else exemplar). All fills are
bit-exact outside the mask (`verify_outside` must print 0).

## Pipeline (default passes: wall,seams,spots)

1. **wall** — S2/S3 second-pass excess shave. Current masterpiece
   grabCut silhouette minus warped source silhouette (dilate 3),
   minus all faces protected at oval×1.12 dilated 5 px, cleaned
   (≥60 px components), filled by **LaMa** on the full frame
   (pixel-locked; `--wall-method auto|lama|exemplar`, auto = LaMa
   when `models/lama_wfp16_dyn.onnx` is present). Exemplar patch=13
   with faces as `source_exclude` remains the model-absent fallback.
   A/B on the real S2/S3 masks: both clean; LaMa chosen by the
   stone-hole benchmark above.
2. **seams** — per seat, ring between face oval ×1.02 and ×1.14;
   pixels with Sobel gradient above max(70, seat p90) form the mask
   (cleaned ≥25 px, dilated 2); Telea radius 4 + 2 px feather blend.
   Interior of every face oval ×1.02 is subtracted — identity pixels
   are never inpainted. Threshold floor 70: at 60 the S12 beard edge
   visibly blurred.
3. **spots** — measured defect ellipses (table in
   `references/defect-log.md`), Telea radius 3, feather 1.2 px.
   The owning seat's eyes/nose/mouth discs (landmark-based, dilated
   8 px) are subtracted from every spot mask.

All work happens in ROIs (LaMa wall excepted — full-frame pixel-locked);
the script prints per-pass pixel counts and the total changed fraction
(final run with LaMa wall: 20,913 px = 0.501% of frame).

## Spot localization rule (learned the hard way)

Spot centres are localized **programmatically**: a colour criterion in
an ROI (bright-desaturated cluster for pale patches, dark cluster for
dark crescents), centroid + bbox, then a mask-overlay visual check.
Eyeballing fractions from scaled previews missed defects by 20–55 px
in v1–v4 (full log in references/defect-log.md). A spot ships only if
the *same* criterion that localized it drops ≥ ~30–50% after the fill
or the full-resolution A/B visibly removes it without new artifacts.

## Quality gates (all must pass)

- `outside-diff=0` printed (nothing outside the union of masks changed).
- `identity_embeddings.py` gate (sibling skill): refined/costumed
  faces must keep dlib 128-d cosine >=0.85 vs sources (measured
  0.942..0.999 source-vs-costumed, >=0.94 at final slots, 2026-12-26)
  plus no new iris-geometry flags (tilt/EAR/gaze/nose/mouth/fw/fh).
- Full-res A/B crop per touched seat viewed; no halos, slabs, teeth
  strips, or beard/hairline blur introduced.
- Numeric defect scores before/after recorded (see defect log).
- Changed-pixel budget stays ≲1% of frame; anything larger is a
  rebuild (castle-banquet-uploads), not a refine.

## Rejected after testing (do not retry)

- **Exemplar on skin spots** — copies clothing/hair texture into skin;
  reproduces or worsens the defect (S1 neck slab, S10 jaw unchanged).
- **Exemplar ghost-column (S2/S3 gap)** — copied window masonry into a
  horizontal slab + toothed strip along S3's hair edge. Telea on the
  same strip halves the gradient energy (4.95 → 2.55) cleanly.
- **S2 forehead band removal** (Telea ellipse and bright-threshold
  Telea) — the ~25 px pale band at (632,780) is a broad forehead
  highlight between dark pulled-back hair and brows; Telea only
  sharpens its lower edge. Removing it would mean inventing a
  hairline. Left as is.
- **S10 chin-seam Telea** — the line is a diffuse graft shadow band,
  not a seam edge; gradient changed only −8%. Dropped.
- **Eyeballed spot centres** (v1–v4) — systematic 20–55 px misses.
- **Seam threshold < 70** — blurs beard/hair edges (S12 at thr=60).
- **GFPGAN face restoration** — 340 MB ONNX, release CDN blocked in
  this sandbox (curl 35), never validated end-to-end, and it
  hallucinates detail (identity drift at 90–160 px faces). Legacy
  experimental script deleted with castle-photo-refine (below).
  LaMa, by contrast, was adopted on 2026-12-26: explicit user
  go-ahead + GitHub-clone recipe with sha256
  `7bb5891e…53c2` verified in-sandbox.
- **Embedding gate ACTIVE (2026-12-26)** — buffalo_s release assets still
  hit the GitHub CDN block, but dlib works via PyPI wheels
  (`dlib-bin` + `face-recognition-models`, weights bundled in the
  wheel): `identity_embeddings.py` in the sibling skill is now the
  operative identity gate (cosine + iris geometry). Recipes in
  models/README.md.

## Known limits

- **S9 identity is not an inpainting problem.** Her face in the
  masterpiece is smeared because `person_09.png` is occluded; no fill
  method can invent her identity. Inpainting the face is forbidden by
  the protection rules. Fix = clean frontal portrait → rebuild via
  castle-banquet-uploads.
- S2 forehead highlight and the remaining S3 red-curl volume inside
  the source silhouette are coverage limits, not fill defects.
- The hall wide-shot (`masterpiece_hall_costumed.jpg`, faces 75–118 px
  at 1×) is out of scope for spot/seam work on faces; `inpaint_tools`
  applies there only to thin non-face fringes if ever needed. Bust-level
  skin spots are handled by sibling `clean_skin_spots.py` instead.

## Skills/models cleanup (2026-12-26, user request)

Deleted as hindering this photo's refinement (git history retains them):

- `skills/castle-photo-refine/` — built around the legacy frozen-final lineage
  (1344×756, old repo crops via `swap_faces`, GFPGAN experimental
  stage). Superseded by castle-banquet-uploads (build) + this skill
  (refine); its conflicting instructions and identity-risk restoration
  stage actively misdirect work on the 2720×1536 uploads masterpiece.
  Salvaged before deletion: LaMa model recipe + sha256 and the
  pixel-lock composite logic (now `inpaint_tools.lama_inpaint`), and
  identity-metric thresholds (now sibling `identity_embeddings.py`,
  which also ports the iris props/gate from the retired verify_faces.py).
- `skills/photo-quality-python/` — generic OpenCV/PIL enhancement
  (PIL not even installed here); unused by this pipeline, its
  upscale/sharpen defaults contradict the no-fake-detail rule.

Kept: `castle-banquet-uploads` (build) + this skill (refine) — the
complete pipeline for this photo. `swap_faces.py`/`faces_scripts/`
(left as legacy archive, not skills/models) untouched.

Models now managed in `models/` (weights gitignored):
**LaMa ONNX** (required, present, sha256-verified) — the only model
`scripts/download_models.py` fetches. ArcFace buffalo_s is NOT
auto-fetched (release CDN blocked; manual recipe + blocker in
models/README.md); the operative identity gate is PyPI dlib.

## End-of-response revision ritual (standing rule, 2026-12-26)

At the end of **every** response/task on this photo, run a skills/models
revision and report it in the final message:

1. **Inventory**: list `skills/` and all model-weight files in the repo
   (`find . -name '*.onnx' -o -name '*.pth' -o -name '*.pt' -o -name
   '*.tflite' -o -name '*.bin'`, excluding `.git`); import-sanity the kept
   pipeline scripts; verify sha256 of managed models.
2. **Delete hindering**: remove skills/models that are superseded by the
   kept pipeline, contradict the gates (identity protection,
   no-fake-detail), depend on unavailable/broken deps, or
   duplicate kept tools. Salvage unique recipes/thresholds into the kept
   skill's docs *before* deleting. Also sweep generated clutter
   (`__pycache__`, stale test outputs in the repo dirs).
3. **Add critically necessary only**: a model/skill is added only if it
   measurably improves this photo's quality/recognizability, is fetchable
   via allowed hosts (github.com / codeload / api.github.com, PyPI),
   sha256/size-verified, weights gitignored under `models/`, benchmarked
   or A/B-gated before becoming default, and documented in
   `models/README.md` + this SKILL.md. Blocked candidates: record the
   recipe + blocker, do not half-install (e.g. ArcFace buffalo_s and
   GFPGAN release assets hit the objects.githubusercontent.com block;
   dlib fails to build on bundled pybind11 — all as of 2026-12-26).
4. **Never delete**: user uploads (`faces_input/new_20261226/`), the
   kept pipeline skills
   (`castle-banquet-uploads`, this skill), sha-verified in-use models
   (`models/lama_wfp16_dyn.onnx`), or git history.
5. **Report**: final message ends with the revision outcome — audited /
   deleted / added / kept, with one-line reasons.

## Files

- `scripts/inpaint_tools.py` — exemplar (windowed search, source
  exclusion), Telea/NS wrappers, thickness router, mask cleaning,
  feather blend, bit-exact verifier. cv2/numpy only.
- `scripts/refine_masterpiece.py`, `scripts/verify_faces.py`,
  `scripts/clean_face_mottle.py`, `scripts/remove_seat_head.py`,
  `scripts/replace_s02_head.py` — REMOVED 2026-12-26 revision: they
  gated/edited the cleared old-hall outputs only (git history has
  them). Identity gating superseded by sibling `identity_embeddings.py`.
- `scripts/download_models.py` — fetch + sha256-verify LaMa weights
  (LaMa only; buffalo_s intentionally not attempted — see models/README.md).
- `models/` — gitignored weights + README (recipes, hashes, blockers).
- `references/defect-log.md` — per-defect localization criteria,
  coordinates, before/after scores, and the v1–v4 miss history.
