---
name: castle-banquet-uploads
description: Build maximal-quality, maximal-recognizability castle banquet photos purely from the user's uploaded files (person crops + castle photos) — face+hair grafting onto the castle-PNG people and/or seating the 12 people in the empty hall. Use when asked to create/redo the castle banquet masterpiece from those uploads.
---

# Castle Banquet from Uploads — skill

Produce the castle banquet photo(s) from the user's own files only, with the
best achievable identity recognizability and clean integration. No repository
assets (no old portraits, no prior finals) are used as inputs.

## Inputs (exact files)

All in `faces_input/new_20261226/` (copies of the user's chat uploads):

| File | Role |
|---|---|
| `person_01.png` … `person_12.png` | the 12 people; seat N ← person_N (identity order, verified by landmark overlays) |
| `faces_input/clean_start/castle_hall_clean_v7.jpg` | current hall background (1792×1008 receding long-table hall, telephoto ~2.3×; v7 = v6 with shadows lifted (gamma 0.92), AB-adopted 2026-12-26; v6 = v3 edited to widen only the near table end, ~18% side margins; near corners (415,875)/(1377,875), far edge y=645 x715–1077 on the 1792-grid; superseded v1/v2/v3/v6 backgrounds recoverable from git history) |
| `person_NN_seated_gen.jpg` / `person_NN_side_gen.jpg` per seat | accepted generated busts: far row uses seated frontal gens; side seats use turned side gens (torso ~45° to table, head to camera) when present (see `bust_cutout` precedence) |
| `person_02/03/09_restored_gen.png` | generative identity baselines for occluded crops (used by `identity_embeddings.py`) |

## Tools

Run from repo root. Sandbox deps do not persist across sessions —
bootstrap once with `bash skills/castle-banquet-uploads/scripts/setup_env.sh`
(installs into /tmp/pylibs + /tmp/idpkgs; export
PYTHONPATH=/tmp/pylibs:/tmp/idpkgs afterwards):

```bash
bash skills/castle-banquet-uploads/scripts/setup_env.sh
PYTHONPATH=/tmp/pylibs:/tmp/idpkgs python3 skills/castle-banquet-uploads/scripts/seat_receding_hall.py    # 1x (1792x1008)
PYTHONPATH=/tmp/pylibs:/tmp/idpkgs python3 skills/castle-banquet-uploads/scripts/seat_receding_hall.py 2  # 2x (3584x2016)
PYTHONPATH=/tmp/pylibs:/tmp/idpkgs python3 skills/castle-banquet-uploads/scripts/identity_embeddings.py --receding --final-path faces_output/masterpiece_hall_costumed_2x.jpg
```

ArcFace weights are gitignored and absent in a fresh checkout:
reassemble the five delivered parts with
`bash skills/castle-inpaint-refine/scripts/assemble_weights.sh <parts_dir> <manifest.sha256>`
(per-part sha gate; assembled sha256 must equal publisher oid
`c625ca68a422418c48aa84f73341337e0a92b111f327909005d1eec07c95f936`).
Shallow clones: `git fetch --depth=300 origin main` before reading
pre-merge blobs (see defect-log env notes, 2026-12-27).

- `scripts/face_tools.py` — standalone tooling: MediaPipe landmarks (plain,
  tight-ROI multi-face, loose-upscale fallback), selfie-segmentation person
  masks, oval masks, grabCut silhouette, gentle luminance factor,
  guided-filter alpha refinement (`guided_alpha`, added 2026-12-26,
  benchmarked on bust edges; wired into the seater after the
  sigma-1.4 alpha blur).
- `scripts/build_masterpiece.py` — `bust_cutout()` only (the old-hall
  builders + CENTERS seat map were removed 2026-12-26 as hindering
  dead code; git history preserves them).
- `scripts/reconstruct_mirror_face.py` — REMOVED 2026-12-26 (superseded
  by the identity-checked generative `person_09_restored_gen.png`;
  its output `person_09_full.png` was deleted 2026-12-26 as a failed
  mirror ghost; the live builder no longer references it).
  `scripts/seat_hall_chairs.py` likewise removed (superseded by
  `seat_receding_hall.py`). New: `scripts/identity_embeddings.py` —
  dlib 128-d + iris-geometry identity gate for generated busts.

Outputs:

- `faces_output/masterpiece_hall_clean_start.jpg` — plain-clothes seating
  in the clean hall (1792×1184)
- `faces_output/masterpiece_hall_costumed.jpg` — all 12 in 15th-c. costume,
  no headdresses, receding classroom layout (1792×1008);
  `masterpiece_hall_costumed_2x.jpg` — same at 3584×2016 (faces 134–218 px).
  Finals = `seat_receding_hall.py` output + tabletop polish blend
  (`polish_tabletop.py`, source `faces_input/clean_start/polish_tabletop_source.jpg`;
  master prompt in castle-inpaint-refine/references/final-polish-prompt.md)
  then `polish_settings.py` place settings (source
  `polish_settings_source.jpg`), then `far_row_grade.py` far-row
  peer exposure normalization on both scales (acceptance: post
  oval-median spread ≤1.20; run after polish, before gating).
  FG chair backs are drawn by the seater itself
  (`chair_back_cutout.png`, before p02/p11; slats faded below
  tabletop level). Seater warp remap is canvas-padded so sheared
  fingertips are not amputated at the fig edge; p04 alpha is
  erode+steepened (curly-hair halo); p10 shoulder-trim segment is
  clone-patched in `bust_cutout` — rationale and measurements in
  the script docstrings / defect-log (canon v3/v4, 2026-12-27).
  WARNING: re-running the seater alone silently drops the polish
  blend — always re-run `polish_tabletop.py` (then
  `polish_settings.py`, then `far_row_grade.py`) on both finals
  after any seater rebuild (regression shipped in 2fbac72, caught
  by user audit 2026-12-26).
- (legacy `masterpiece_faces_castle*` / `masterpiece_hall_people.jpg`
  outputs were cleared 2026-12-26 — see Pipeline A legacy note)

## Pipeline A — faces+hair onto castle-PNG people

> RETIRED 2026-12-26 — do not revive. The old builder (CENTERS seat
> map, similarity-warp face grafts, hair transfer onto the castle-PNG
> people) and its outputs were cleared; `reconstruct_mirror_face.py`
> and its output `person_09_full.png` (a failed mirror ghost) were
> deleted, and the live `bust_cutout()` no longer references them.
> The current pipeline is `seat_receding_hall.py` (Pipeline B below,
> clean hall) + `identity_embeddings.py`. Git history preserves the
> retired builder for archaeology only.

## Pipeline B — people into the empty hall

Current seating (adopted 2026-12-26, user-approved preview e308994):
`seat_receding_hall.py` seats the 12 along a long table receding from
the camera on `castle_hall_clean_v7.jpg` (left row p01-p04, far-end row p05-p08, right row p09-p12
(4-4-4, after the user-supplied reference-photo seating)). Side
seats use `person_NN_side_gen.jpg` (3/4-profile torso toward the
table, head to camera; source gate worst 0.945) cut via
`bust_cutout(n, side_dir=...)`; alpha clipped by signed distance to
the seat's table-edge line (L/R/F); below-chin warp remap is
canvas-padded on the overflow side(s) so sheared fingertips past
the source bbox are not amputated at the fig edge (v3 fix,
2026-12-27). The former frontal-row seater `seat_clean_hall.py` (v2 hall, R=2.60 /
per-person torso fit / pasted chairs) was REMOVED 2026-12-26 — git
history preserves it; do not revive. Identity gate for the
receding final: `identity_embeddings.py --receding` (2x worst final (frontal scheme, 2026-12-26 - see defect-log)). Steps 1–3 below describe the shared bust/tone
method; step 2's frontal edge measurements are superseded by the
paragraph above.

1. Bust cutouts: selfie-segmentation + component containing the face centre,
   intersected with head+torso ellipses; per-person neighbour trims
   (p03 left cheek, p10 bottom forehead, p07 bottom spikes, p01 sleeve);
   closing + erosion; bbox crop.
2. Placement (table geometry measured on a 5% grid over the upload):
   far edge (10%, 71.5%) → (52%, 66%), near-left edge (0, 84.5%) → (17%, 79.5%).
   Two depth rows along the far edge — back row (p02, p04, p06, p08, p09, p12;
   p09 sits back because her crop is occluded/blurry — smaller, clip line
   shifted up 3.7% of H, depth blur σ0.6, p09 σ0.8) and front row (p03, p05,
   p07, p10, p11, larger, σ0.3) — plus p01 foreground at the
   near-left end. Bodies clipped at the table-edge lines (table occlusion).
3. Tone: gentle luminance to local surroundings (clip [0.88, 1.06]) + slight
   warm candlelight tint (R×1.04, B×0.95); soft contact shadow under each bust.

## Quality rules (hard-won)

- **Recognizability first:** identity comes from the grafted face at seat
  scale. Never std-stretch colour; luminance scalar only.
- **Hair follows the real silhouette** (segmentation), never ellipse stamps
  over the forehead.
- **Per-seat acceptance:** any seat that doesn't read as its person on the
  sheet is redone with different parameters or left, never shipped blind.
- **No fake detail:** don't upscale/sharpen the 900×600 hall to invent faces;
  wide-shot faces are inherently small (see Limits).

## Known limits (honest)

- `person_09` is occluded in her original crop (~half face covered by
  the blonde neighbour). The identity-checked generative restoration
  (`person_09_restored_gen.png`, cosine 0.999 vs her costumed bust)
  supplies the missing half, so her seat is whole. A clean frontal
  portrait would still upgrade it if ever supplied.
- Seats 2–3 of the castle PNG: the generated target hair volume (big white /
  red curls) exceeds the sources' hair (dark, pulled back / dark bob);
  excess removal trades halo vs floating-head artefacts — faces stay correct,
  hair partially remains the target's.
- Hall wide shot (900×600): faces ≈30–45 px — recognizable as people/identity
  at full view, not portrait-sharp. For large faces use Pipeline A.

## Rejected approaches (do not retry)

- Reverse crop→seat mapping (person_13−N): wrong identities (v1 accident).
- Telea/clone excess-hair removal beyond the silhouette method on S2/S3:
  halos and "floating heads" (tested three ways).
- Single row of 11 in the hall: heads merge into a band (spacing < head width).
- Foreground p11/p12 pair in the hall: head-closeup crops overflow the frame.

## Inpainting study (2026-12-26)

Goal: fill excess-hair zones (target silhouette minus source silhouette)
behind heads, where the background is mostly stone wall.

Families considered:

- **Diffusion (Telea fast-marching, Navier-Stokes)** — rim-inward weighted
  averaging / vorticity transport. Good on thin scratches; on large textured
  holes it smears. Measured locally: error grows ~4x from scratches to a
  same-size solid block in OpenCV's own comparison.
- **Exemplar-based (Criminisi et al. 2004)** — patch copy in best-first order
  P = C·D (confidence × isophote data term): structure propagates first,
  then texture. Excels on repetitive textures (stone, brick).
- **PatchMatch (Barnes et al. 2009)** — coherence-propagated approximate
  nearest-patch search; makes exemplar search orders of magnitude faster
  (the lineage behind Photoshop Content-Aware Fill). Not needed yet: our
  ROIs are small (exhaustive masked-SSD search runs 0.2–0.5 s per seat).
- **LaMa (FFC)** — image-wide receptive field in early layers; strong on
  repetitive structures and resolution-robust (trained 256², works at
  1536²), but struggles under strong perspective distortion — which our
  receding stone walls have. Requires downloading a model; not adopted
  under the uploads-only rule. Revisit only with an explicit go-ahead.

Local A/B on the real S2/S3 excess masks (Telea vs Navier-Stokes vs
exemplar-11): zones are thin crescents (0.8–2.6k px, mostly wall/neighbour
hair edges), so methods are within noise of each other; exemplar keeps
stone texture instead of smearing and is bit-exact outside the mask.

Adopted: `face_tools.exemplar_inpaint(..., patch=11)` for all excess fills.

Rejected after testing: hair-silhouette-only excess (fill everything outside
the source *hair*, not the person silhouette) — only +0.6–1.4k px, visually
marginal, and larger removals historically produced halos / floating heads.
The remaining S2/S3 target-curl volume lies *inside* the source silhouette;
that is a coverage limit, not an inpainting problem.

## Refinement pass (inpainting)

For spot cleanup on generated busts use `scripts/clean_skin_spots.py`
(Telea, pixel-locked; optional one-off utility, not in the main
seating pipeline); general inpainting (LaMa ONNX via sibling
`castle-inpaint-refine`, fetch weights with its `scripts/download_models.py`)
applies to non-face regions. Identity preservation is verified with
`identity_embeddings.py` (dlib cosine + iris geometry). (Legacy `castle-photo-refine` and
`photo-quality-python` skills were deleted 2026-12-26 as superseded /
hindering; see castle-inpaint-refine SKILL.md cleanup section.)
Standing rule: castle-inpaint-refine's end-of-response revision ritual
(audit skills/models; delete hindering, add critically necessary) applies
to both skills — see its SKILL.md.
