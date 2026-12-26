---
name: castle-photo-refine
description: High-quality refinement of the castle banquet face-swap photo (current final faces_output/castle_table_complete_v39.jpg, 1344x756, main-source lineage faces_input/19_castle_main_source.jpg). Detailed per-seat PP0 face grafting from the best source crops (iris-only similarity, gentle luminance, no std-stretch), manual hair work under a forehead-safety rule, S9/S10 half-overlap reconstruction by inverse-shift fill, dense-grid masked tone to lapVar x1.15 with identity gate, pixel-locked LaMa inpainting, identity metrics (tilt/EAR/gaze/geometry), mandatory src|prev|new check sheets with per-seat accept/reject and winner transplant, and strict regression control. Use for any seat that does not look like its person, hairline/part-line/fringe defects, overlap breaks, platform oversharpen, hands/goblets/jug artifacts — without disturbing the rest of the frame.
---

# Castle Photo Refinement Skill (v3)

Refine the castle banquet composite seat by seat. Core guarantee: **pixels outside
the declared edit zones are copied bit-exactly** (asserted in code, control diff
`px>15 outside zones = 0` before JPEG), so a fix can never degrade untouched areas —
the failure mode of whole-frame generative editors, which recompose the scene and
invent new faces. Coordinates in `scripts/seats.json` are reference pixels
(1365x768); scripts scale them to any export (current final is 1344x756).
Mismatched job/image sizes are refused, never silently applied.

Lineage snapshot (2026-12-25): main source `19_castle_main_source.jpg`
(1344x756, platform-resized+sharpened export of the v14 master); current final
**v39** = per-seat selection lineage (stage 8): S1 (v24), S3 (v26), S6 (v29), S7 (v30),
S8 (v31), S9 (v33 corrected-true-position graft, clean-shift sunk behind neighbours
in v39-J; patch variant I superseded after corridor zooms) redone as plain gentle
PP0 regrafts, S12-hand crease ticks (v37);
S5 fringe edge softened (v28, six candidates tested);
S2 (v25) and S4 (v27) checked — no win, kept. Redo proceeding left to right. Per-seat state, defects and next steps:
`references/seat-dossiers.md`. Approaches that failed, with evidence:
`references/rejection-log.md`. Read both before touching a seat.

## Prerequisites & environment recovery

```bash
pip install --break-system-packages opencv-python-headless==4.10.0.84 mediapipe==0.10.21 onnxruntime==1.19.2
# sandbox: PEP668; NEVER opencv-python (non-headless) — libGL conflict
```

Models (not committed; see `models/README.md`):
- `lama_wfp16_dyn.onnx` (106 MB, sha256 `7bb5891e…53c2`) — locked inpainting.
  Clone `https://github.com/vagenralexx/lama-onnx-fp16-dyn`, then
  `cat *.part00 *.part01 > lama_wfp16_dyn.onnx`. Input float 0–1 RGB `[1,3,H,W]`,
  mask `[1,1,H,W]`; output float 0–255; H,W multiples of 32 (scripts snap).
- `gfpgan-v1.3.onnx` — EXPERIMENTAL only (stage 7); release CDN unreachable from sandbox.

**Environment resets wipe** pip packages, `/tmp` models and gitignored dirs
(`versions/`, `tests/`, `crops/`) — castle v1–v13 were lost this way. Ship every
accepted version as `faces_output/castle_table_complete_v<N>.jpg` (root, committed),
record md5 in `FACES.md`, and reinstall from the commands above after a reset.
Rebuild LaMa into `/tmp` with the clone recipe; verify sha256 before use.

## Principles (v3 — each one earned by a failure)

1. **Pixel-lock outside zones.** All edits through `lock_inpaint.py` /
   `masked_tone.py` / graft-mask transplants. Never whole-image filters.
2. **Per-seat best-of, never wholesale.** Any rebuild is a *candidate*: it ships
   only through per-seat A/B sheets, and only winning seats are transplanted into
   the previous final (v23 pattern, stage 8). v22 wholesale regressed 7/12 seats.
3. **Sheets decide; metrics advise.** lapVar/iris numbers passed seats that looked
   wrong (v22 S1 gloomy, S3 plastic). No seat is accepted without a zoomed
   SOURCE|PREV|NEW sheet (`check_sheets.py`) viewed by a human/agent eye.
4. **Identity gate on every face edit.** Iris midpoint drift ≤2.0 ref px and
   eye-distance ratio change ≤0.05 pre/post (enforced in `masked_tone.py`).
   Plus identity-metric budgets vs source (stage 1 table).
- **No audit without a decision it can change.** Every check must name the
  accept/reject/threshold it feeds; measurement-for-its-own-sake (status
  renames, proof-of-obvious commits) is process debt — it freezes the canon
  into a museum piece while real defects wait. One decisive measurement
  beats five ceremonial ones.
5. **Forehead safety.** No graft/hair mask may cross the forehead hairline zone
   with an ellipse/stamp shape — v19 `extra_top` and v22 `top_tangent` both left
   ghost bands/duplicated hairlines. Hair work rules: stage 4.
6. **Gentle luminance only.** Per-channel std-stretch `color_match` blew out teeth
   and mottled skin (pre-v19). The only sanctioned adaptation is the mean-luminance
   factor `(meanBase/meanSrc)**0.3` inside the mask (stage 3).
7. **PP0 pose preservation.** Grafts align by iris centres only (similarity,
   rotation 0) — the *source* head tilt/expression becomes the seat's. If the tilt
   is wrong, you picked the wrong source or an old affine-to-pose graft (S8),
   not a job for warp tweaks.
8. **Finals are committed, not just archived** (see recovery note above).
9. **Document rejections in the same session** (`references/rejection-log.md` +
   `FACES.md`), or they will be retried.

## Workflow

### Stage 0 — Incoming file normalization
Check provenance before editing: dimensions, EXIF software, whole-frame lapVar vs
the previous master. A platform export (resized + sharpened, e.g. `19_` at
lapVar x2.2 of v14) must go through stage 6 before face work; register its
`image_size` in the job/seats it will use.

### Stage 1 — Audit (two scripts, both mandatory for face work)
```bash
PYTHONPATH=. python3 skills/castle-photo-refine/scripts/audit_faces.py \
  --image faces_output/castle_table_complete_v23.jpg
PYTHONPATH=. python3 skills/castle-photo-refine/scripts/identity_metrics.py \
  --image faces_output/castle_table_complete_v23.jpg
```
- `audit_faces.py`: per-seat lapVar ratio vs castle original (target band
  1.15x ±12%) + iris offset/eye-ratio vs original seat position. Seats with
  eye-ratio outside [0.75, 1.30] are UNRELIABLE (S9 occlusion) — judge visually.
- `identity_metrics.py` (new in v3): per-seat **source → final** deltas —
  tilt (deg), EAR L/R, gaze L/R (iris position inside the eye, 0..1),
  noseY/mouthY (depth below iris mid, in eyeDist units), faceW/faceH.
  Budget (warn beyond): tilt 5°, EAR 0.08, gaze 0.12, noseY/mouthY 0.10,
  faceW 0.15, faceH 0.20. Calibrated on v23: healthy seats sit inside;
  known accepted exceptions are listed in `references/seat-dossiers.md`.
  EAR spikes flag teeth-glare/squint artefacts; gaze drift flags face
  re-aiming during grafts. S9 numbers are advisory (occlusion).

### Stage 2 — Source selection per seat (before any graft)
For each seat, print every candidate's eyeDist + tilt and choose deliberately:
```python
import swap_faces as sf, cv2, numpy as np
for p in candidates:
    pts = sf.landmarks(cv2.imread(p)); a, b = np.array(pts[468]), np.array(pts[473])
    print(p, "eyeDist", round(float(np.hypot(*(b-a))),1),
          "tilt", round(float(np.degrees(np.arctan2(b[1]-a[1], b[0]-a[0]))),1))
```
Rules learned the hard way:
- PP0 preserves source tilt/expression → pick the candidate whose tilt and
  expression you actually want at that seat, not just the sharpest file.
- **File size ≠ quality**: S3's 28 close-up is the same photo as 04/27 and measured
  worse on the sheet (cold tint, jaw shadow) — installed only by user order (v16).
  Judge on the A/B sheet + identity metrics.
- Reject candidates with mismatched eyeDist (different angle/framing):
  S4 `24_blonde_alt_angle` 146.5 vs chosen 05 at 175.9; S6
  `23_bald_man_black_direct` 106.6 vs chosen 12 at 155.9; S2 `25_darkwoman_square`
  186.4 vs chosen 03 at 153.7. Current best sources: `seats.json:graft_source`.
- Cross-check identity when in doubt (same person?) via landmark proportions
  faceW/eyeDist, faceH/eyeDist, mouthY — the S2 screenshot matched crop 03 to
  ±0.01 on all three.

### Stage 3 — PP0 face graft protocol (the core transfer; `build_face2/3` lineage)
Reference implementations: `faces_scripts/assemble_v19.py:build_face2`
(gentle regrafts), `assemble_v22.py:build_face3` (+ hair options),
`assemble_v21.py` (assembly pattern). Steps per seat:

1. **Restore the base zone**: scale the castle original (`18_`) into the seat
   ellipse (box +22/+26 px growth, feather σ6) over the current final → `base2`.
   For S9/S10 restore ONE pair ellipse (centre ~974,335 ref, radii 105x72) —
   never two overlapping ellipses (double-fade seam).
2. **Compute landmarks/targets for ALL seats before any `continue`/skip**
   (v22 crash: S10 skipped before storing `tpts_o/tpts_cur/tgp`).
   Target points = original seat landmarks scaled to current size, plus the
   cfg shift for S9 (+20,0) / S10 (−13,0).
3. **PP0 matrix** from iris centres only (landmarks 468/473):
   `scale = |t2−t1|/|s2−s1|`, `M = scale·I | tmid − scale·smid`. No rotation.
4. **Warp** the source by M (`INTER_AREA`, border replicate).
5. **Graft mask** = warped source oval ×`wscale` ∩ target oval ×`tscale`,
   Gaussian feather `blur`. Defaults: gentle regrafts 1.02/1.04/blur5 (v19);
   fresh detailed grafts 1.04/1.06/blur6 (v22). S5 exception (small seat, big
   tilt): 1.15/1.12/blur10 (v21). Hair extensions only per stage 4.
6. **Gentle luminance**: `f = (mean(base)/mean(warped))**0.3` inside mask>128,
   multiply warped by f. No std-stretch, no per-channel matching.
7. **seamlessClone** (NORMAL_CLONE) the tone-matched warp onto `base2`, centre =
   warped-oval centroid. Keep the returned graft mask.
8. **Transplant**: composite candidate onto the *current final* through the
   graft-mask alpha (candidate was built on `base2`; never ship `base2` zones
   wholesale). S9 grafts before S10 (order matters for the overlap).
9. **Fine tone** the seat (stage 6) with identity gate; log lap before/after.
10. **Sheet + metrics** (stage 8) before the seat may enter the final.

Import-map warning: assembly scripts import across files (`build_face2`,
`region_faces`, `pp_M` from v19; `head_mask2` from v20; `fine_tone` from v17).
Parallel edits once caused import/variable loss (v16). Before rerunning an edited
assembly: grep its imports and the functions it calls; run new scripts *without*
`2>/dev/null` on first run so crashes are visible.

### Stage 4 — Manual hair & micro-detail work (forehead-safety rules)
Hair is where most regressions happened (v19/v20/v22). Rules:

- **Never extend a mask over the forehead** with an ellipse/rectangle/tangent
  stamp. Anything crossing the hairline ghosts (double hairline band, S3 twice)
  or blotches (S5 `top_cut`). Extensions, if any, must follow the *actual hair
  silhouette* from a segmentation of the warped source at seat scale.
- **Fresh masks only.** A hair mask is valid only for the exact warp it was drawn
  on. Historical masks (`hairmask_crop8/9.png`) haloed/straw-textured in v22 —
  re-derive per graft: threshold/segment the warped source hair, feather σ≥3,
  composite alpha ≤0.92, then zoom-check for halo (light rim) and straw (directionless
  texture) before accepting.
- **Side extensions** work only against dark/low-contrast backgrounds (S4 curls
  against clothing — kept; S10 against stone wall — ragged edge, rejected).
  Test on sheet at ÷3 zoom; edge quality decides.
- **Fringe band (S5, tested v28 — accepted limit)**: source strands are sparse
  with skin gaps, but at the 44px seat gaps are subpixel and every faithful
  transfer melts them into a solid band. Six candidates tested (sheets
  `v28_s5_zoom*.jpg`): CUBIC warp (ringing dots, lap 4.64x), forehead-zone
  composites (speckles + visible rectangle boundary), heal+redrawn strands
  (bare forehead, stray strokes), scalloped edge (stray ticks) — all rejected.
  Adopted: blur σ1.2 only in the strip along the band's bottom edge (removes the
  ruler-straight edge, no artifacts). Do not retry zone composites/CUBIC on S5.
- **Part lines (S3 crown, S10 crown)**: fill inside the hair area only, with
  strand strokes sampled from the warped source hair (1–2px clone strokes along
  strand direction), stopping ≥3px above the hairline. Ellipse stamps forbidden
  (see above).
- **Beard (S12)**: mask shrunk ~15% inward from the drawn beard, alpha_scale ≤0.7,
  soften σ0.65 max (σ0.9 = plastic). v22's full-size mask at 0.92 came out too
  white/wide.
- **Teeth glare (S2)**: local damp only — teeth ellipse ×~0.9, feather 2, re-gate.
  Never regraft a seat for a teeth tweak.
- **Plastic skin (S3/S11 at zoom)**: prefer a *smaller* replacement (gentle regraft
  or fine-tone soften α≤0.25) over more blur; σ1.2 soften and bilateral both failed.
  If the seat is a user-ordered graft (S3/v16), fix minimally and disclose.

### Stage 5 — S9/S10 half-overlap reconstruction (v21 recipe, `assemble_v21.py`)
Goal geometry (event-photo pose): dx(S10−S9) ≈ 32 ref px, dy ≈ 11–12, S9 visible
fraction ≈0.67, both S9 eyes visible. (The castle original `18_` shows S9 fully —
the overlap is a user instruction from the event photo, not from `18_`.)

1. Localize both faces with **region multi-face** on the S8–S11 crop
   (`assemble_v19.region_faces`, 3x upscale, max 5 faces) — box detection and
   template matching cross-lock on the occluded S9.
2. Silhouette-polygon masks from oval points scaled (S9: 1.30/1.18, bottom ext 14;
   S10: 1.42/1.28, bottom ext 34 — `assemble_v20.head_mask2`).
3. Split shifts: S9 toward its v11 slot (+13,−8) current px, S10 −13px.
4. **Inverse-shift crescent fill** (`shift_fill`): translate the masked layer;
   fill the vacated crescent from the inverse-shifted image (samples ≤|shift| px
   away, on S9's own hair side). Composite S9 before S10.
   Rejected alternatives (see rejection log): Telea (smear), taper-warp of the
   wall (light patch above S9 hair, v18+v20), inverse-shift sampling the
   *neighbour's* head (duplicate face).
5. Verify: region detection dx/dy, visible fraction from layer masks, sheet.
6. **Slot-vs-position trap (v32→v33 correction)**: cfg shifts (+20/−13) are slots
   for grafting BOTH heads from the original. If the neighbour already sits at a
   layer-shifted true position (S10@977.2 in v21 lineage, not slot 992.2), graft
   the partner at neighbour_true + desired dx (S9 irisMid 945.2 = orig + (5,0)),
   NOT at the blind cfg slot — v32 did (960.2, dx_true~17) and coverage silently
   grew. Tell-tale: region detector eyeDist collapses (S9 ed 15.0→12.9) and its
   midpoint biases toward the visible part. Always print region ed before/after;
   ed ≈ graft ed means both eyes visible and position true.
7. **v38/v39 update — event-photo level (supersedes the dx≈32 goal when the user
   orders it):** sink the whole S9 layer (head+torso silhouette) behind BOTH
   neighbours (scale 0.95, shift +22/+14 current px; neighbours restored
   bit-exact on top) and cover the torso corridor with seamless patches of
   the neighbours' dresses (`assemble_v38e.py`). Face = clean sliver, torso
   mostly gone; detector squeeze/irisOff drift is then EXPECTED (legitimate
   occlusion) — distinguish from the v32 trap by layer pixels being a clean
   shifted copy with neighbours bit-exact, never a graft at a slot. Rejected
   en route: inverse-fill ghosting at >15px shifts, face/dress hard clones
   (duplicates/stripes), elastic torso shifts (smear neighbours + tableware).
   **Fork rule (v39):** seamless torso patches (variant I) only survive if the
   seam does not emerge on x3/x4 corridor zooms — I's did (fur/dress patch
   edges, smeared plate edge), so the final is the clean shift with a mask
   top-cut on the hair arc (J): torso remains visible, textures untouched.
   Always take x4-upper / x3-lower corridor zooms before promoting a sunk S9.
   J's status is **accepted_compromise, not resolved**: a small hair arc
   remains visible at x4 and the torso stays visible (clean-edge price).
8. **Input discipline for new branches:** the `--expected-md5` default in
   `assemble_v38c/e/f.py` (`f820d694…`) is valid ONLY for the v37 base file.
   When branching from a new reference (e.g. S6 work starting from a new base
   export), pass `--input` AND `--expected-md5` explicitly — never run new-base
   work on the v37 default. **v39 remains the canonical final** until external
   sources `3417.jpg`/`3417_2.jpg` are supplied and pass the same donor rule;
   S6 diagnostics (`diag_s6_sources.py`) do not alter it (final md5 `5ceb5ac6…`).
   The user-uploaded 3417-path set was re-measured 2026-12-25 (sheet
   `faces_output/diag_s6_uploads.jpg`): duplicate of rejected 16 / ref12-frame
   softer encode / sharp PNG failing tilt+fh / AI-upscaled group crop failing
   EARR — none passes the donor rule; v39 stays canonical (see dossier S6).
   Identity note: the castle seat figure is a different person from the hoodie
   donor — donor sameness is vs crop 12; orig-target comparisons are pose fit.
   New-frames check (2026-12-25, `faces_output/diag_s6_newframes.jpg`): wide group
   face too small for landmarks (ed≈9px); vertical screenshots geometry-clean but
   lap128 13/11 ≪ crop12's 47.5 — no graft branch opened. **S6 donor contour
   is CLOSED (2026-12-25):** the full measured set (12/14/16/23/U1–U4/
   screenshots/wide frames/classical x2) contains no passing candidate;
   reopen only on a non-derivative source (see dossier S6).

### Compositing geometry & light (far row, collars, sunk seats)

Before touching a seat, separate DESIGN geometry from degradation:

- **Head scale by row:** `scripts/composite_geometry_audit.py` reports
  fin/orig faceW/faceH ratios and tilt per seat. A correct far-row seat keeps
  its designed scale (ratios ~0.9-1.1) even when visible fraction drops;
  judge lap/softness only inside the VISIBLE part — never read an occlusion
  lap drop (S9 0.87x) as edge blur without separating mask geometry first.
  Seats the detector squeezes (fw ratio <0.65 or iris drift >30 refpx) are
  UNRELIABLE_TERMINAL for that composite: excluded from scoring, judged
  visually once. Terminal means terminal for METRICS — it is not a standing
  red flag and must not trigger a re-measurement loop. Exception: an obvious
  visual defect at fixed large zoom (seam, ghost, wrong occlusion order)
  overrides the terminal label and reopens that single defect; visual
  evidence outranks a scoring exclusion. Terminal is a stop-rule for
  measurement loops, never an indulgence for visible брак.
- **Collar/neck light:** the audit samples left/right mean luma in the collar
  ROI below the chin, orig vs final. Direction flip or >25 grey-level shift =
  light mismatch flag (catches donor light that fights the scene at the
  neck boundary, where grafts usually show). On v39 all reliable seats pass.
- **Frequency honesty:** `skills/photo-quality-python/scripts/freq_audit.py`
  separates DCT blockiness (8px-grid gradient ratio), sub-Nyquist band shifts
  and per-channel clipping. Clipping has two verdicts: absolute thresholds
  are only the SCENE budget (a dark scene is over budget in orig and final
  alike); the pass/fail DECISION is baseline-relative (`--baseline <orig>`:
  hi Δ>0.10pp or lo Δ>1.0pp vs baseline = FAIL_DEGRADATION, else
  ok_vs_baseline). lapVar alone never accepted as quality evidence (it
  rises with ringing and blockiness alike).
- **Blind revision:** `scripts/blind_ab_sheet.py` shuffles PREV/NEW crops
  (X/Y labels, mapping sealed in a key file). Record the pick BEFORE opening
  the key; use it for seam/identity calls that are easy to anchor on.

### Stage 6 — Masked tone: dense-grid soften/sharpen to lapVar target
```bash
PYTHONPATH=. python3 skills/castle-photo-refine/scripts/masked_tone.py \
  --image <in> --output /tmp/out.jpg --target-ratio 1.15 [--seats 7,8,11,12]
```
Per seat: oval x1.06 feathered mask only; search the **weakest** blend reaching
`orig_lap × 1.15` — soften α from 0.05 in 0.05 steps (dense grid is v3; the v2
coarse α≥0.3 grid overshot S3: needed 0.10, has 0.30 → lap 364 vs target 531) or
unsharp amt from 0.10 (≥0.6 risks halos — sheet-check). Seats within ±12% of
target are skipped. Identity gate after every change (≤2.0 ref px / ≤0.05);
pixels outside zones asserted bit-exact. Importable: `adjust_image(...)`.
Typical uses: platform oversharpen → target 1.1–1.2; grain → ~1.0–1.15;
soft seat (S8/S9 at 0.80x) → sharpen direction, small amt.

### Stage 7 — Locked inpainting (LaMa) & the open hands problem
```bash
python3 skills/castle-photo-refine/scripts/lock_inpaint.py \
  --input <img> --job skills/castle-photo-refine/jobs/<job>.json \
  --model /tmp/lama_wfp16_dyn.onnx --output <out>
# job image_size != input size -> refused; add --scale-to-image to rescale polygons
```
Hands workflow: mask **fingers/palm only, keep the cuff/wrist edge** so skin
context guides regeneration; whole-hand masks yield cuff stubs — reject.
Centre hands (v14, `jobs/center_hands.json`) are acceptable. **Foreground hands
S11/S12 (closed v37)**: LaMa softens fused "paddle" hands into masses but does not
build articulated fingers (v15 jobs/`foreground_hands_19.json` weak — do not rerun
as-is). Diagnosis: the castle-original hands are themselves soft/fused, so there
are no crisp reference fingers to transplant. Full-width painted creases read as
stripes (rejected); adopted: short subtle 1px ticks (skin×0.75, α0.6) at S12
fingertips from the orig separation pattern (`paint_hands_v37b.py`). LaMa is also
ineffective on S5's fist — leave it.
Spot-checked on v39 (`diag_hands_tableware_v39.py`, zones vs orig18): no
actionable defect — S12 finger fusion matches orig18, cutlery is thin at
wide-shot resolution (frame-resolution limit, not a large-print norm),
no artifacts; do not sharpen by default (halo risk).
EXPERIMENTAL GFPGAN (`scripts/experimental/restore_faces.py`): implemented, **not
validated** (weights CDN-blocked; identity-drift risk at 44–94px faces). Never on
finals until weights are placed per `models/README.md` and one seat passes sheet+gate.

### Stage 8 — Assemble, per-seat selection, control, archive
1. Build candidate(s) with a self-contained `faces_scripts/assemble_v<N>.py`
   (denominator: previous accepted final; numerator: your grafts). Record params
   per seat in the docstring — future sessions must be able to reproduce a seat.
2. Sheets (mandatory): triplets SOURCE|PREV|NEW for every touched seat + one
   context sheet (LEFT/CENTER/RIGHT):
   ```bash
   PYTHONPATH=. python3 skills/castle-photo-refine/scripts/check_sheets.py \
     --new <candidate> --prev <final> --seats 2,4,6,7,11 --out faces_output/tests/v<N>_check.jpg
   PYTHONPATH=. python3 skills/castle-photo-refine/scripts/check_sheets.py \
     --new <candidate> --mode context --out faces_output/tests/v<N>_context.jpg
   ```
   View them zoomed. Judge per seat: identity vs SOURCE first, seam/hair second,
   tone third. Metrics (stage 1) must also pass — either can veto.
3. **Winner transplant (v23 pattern)**: composite only accepted seats from the
   candidate into the previous final through seat ellipses (box + growth px,
   feather σ5) or exact graft masks. Everything else stays bit-exact previous final.
4. **Control diff** vs previous final: `px>15 outside zones = 0` (max ≤7 JPEG
   noise), changed-px count logged. Any violation = bug, stop.
5. Re-run `audit_faces.py` + `identity_metrics.py` on the assembled result.
6. Save as `faces_output/castle_table_complete_v<N>.jpg` (JPEG q96), print md5,
   move previous final to `versions/`, delete rejected candidate JPGs (keep scripts),
   update `FACES.md` (final row md5 + changelog + known limits) and, if a seat's
   state changed, `references/seat-dossiers.md`.
7. Present the new final; state plainly what improved, what was rejected, and any
   remaining seat limits. Never claim a wholesale rebuild "improved all faces"
   without the per-seat sheet verdicts.

## Thresholds quick table

| Check | Script / stage | Pass | Warn / reject |
|---|---|---|---|
| Pixel-lock outside zones | control diff (stage 8) | px>15 = 0 | any >0 → bug |
| lapVar vs original | audit_faces | 0.95–1.30x (target 1.15) | <0.85 or >1.35 |
| Iris drift (tone edits) | masked_tone gate | ≤2.0 ref px, eyeΔ ≤0.05 | reject edit |
| Tilt vs source | identity_metrics | Δ ≤3° | >5° flag |
| EAR vs source | identity_metrics | Δ ≤0.05 | >0.08 flag (teeth/squint) |
| Gaze vs source | identity_metrics | Δ ≤0.08 | >0.12 flag |
| noseY/mouthY vs source | identity_metrics | Δ ≤0.06 | >0.10 flag |
| faceW vs source | identity_metrics | Δ ≤0.10 | >0.15 flag |
| faceH vs source | identity_metrics | Δ ≤0.12 | >0.20 flag |
| S9/S10 overlap | stage 5 | dx≈32 ref px, frac≈0.67 (v33 design) or event-photo sunk level (v39-J) | smeared/doubled border; patch seams on x3 corridor zoom (at event level) |

## Per-seat quick reference (v23 state; details in references/seat-dossiers.md)

| Seat | Best source | Best pixels since | Known defect | Priority |
|---|---|---|---|---|
| S1 | 02 | v24 gentle regraft | — (healthy) | OK |
| S2 | 03 | v22→v23 (v25 regrafts tested, no win) | teeth band = source pixels at 68px | OK (closed) |
| S3 | 28 close-up | v26 gentle regraft + mirror crown fill | faint centre part (also in source) | OK |
| S4 | 05 | v22→v23 (side curls) | tilt Δ−2.4° accepted | OK |
| S5 | 06 | v28 (v21 graft + edge soften) | solid hair mass at 44px (subpixel gaps — accepted limit) | OK-accepted |
| S6 | 12 | v29 gentle regraft (A) | source crop itself soft — ceiling | OK |
| S7 | 15 | v30 gentle regraft (A) | mouth/fh flags = crop-15 softness | OK |
| S8 | 11 | v31 plain PP0 regraft | gazeL −0.13 residual flag | OK |
| S9 | 07 | v33 graft at true position (945,322), clean-shift sunk (v39-J) | face sliver by design; torso visible (clean-shift fork) | OK (user) |
| S10 | 08 | v21 overlap v3 | thin crown part line | P3 |
| S11 | 09 | v22→v23 | flattened expression; **fused fingers** | P2 / **P1 hands** |
| S12 | 10 | v21 | **fused fingers**; beard heavy at zoom | **P1 hands** / P3 |

## Known dead ends (summary; evidence in references/rejection-log.md)
Whole-frame `generate_image` (recomposes/invents faces) · erased-base Telea rebuilds ·
face layer-shift pose nudges (ghost chin) · per-channel std-stretch color_match ·
ellipse/top stamps over the forehead (ghost bands, blotches) · historical hair masks
from other warps (halo/straw) · taper-warp crescent fill (wall light patch) and Telea
fills · template-match localization of occluded S9 · coarse masked_tone grid ·
sharpen ≥0.6 / soften σ1.2 / bilateral / beard σ0.9 · "bigger file = better source" ·
LaMa for articulated fingers · cheek-neck & seam-ring audit probes.

## Files
- `scripts/audit_faces.py` — scale-aware lapVar + iris audit.
- `scripts/identity_metrics.py` — source→final tilt/EAR/gaze/geometry deltas (v3).
- `scripts/masked_tone.py` — dense-grid masked soften/sharpen to lapVar target + identity gate.
- `scripts/check_sheets.py` — SOURCE|PREV|NEW seat sheets + context sheet (v3).
- `scripts/lock_inpaint.py` — pixel-locked LaMa inpainting with size guard.
- `scripts/experimental/restore_faces.py` — GFPGAN (experimental, stage 7).
- `scripts/seats.json` — seats in reference_size (1365x768); `graft_source`, candidates, status notes.
- `references/seat-dossiers.md` — per-seat best source/pixels, metrics, defects, next steps.
- `references/rejection-log.md` — tried-and-rejected approaches with evidence; do-not-retry list.
- `jobs/center_hands.json` — 1365-lineage centre hands (v14).
- `jobs/foreground_hands_19.json` — 1344-lineage foreground hands S11/S12 (weak; see stage 7).
- `models/README.md` — model provenance, URLs, hashes.
- Assembly lineage worth reading before a rebuild: `faces_scripts/assemble_v19.py`
  (gentle graft + region faces), `assemble_v20.py` (`head_mask2` polygons),
  `assemble_v17.py` (`fine_tone`), `assemble_v21.py` (overlap v3 + assembly pattern),
  `assemble_v22.py` (all-seat candidate — mostly rejected, instructive),
  `assemble_v23.py` (winner transplant pattern).
