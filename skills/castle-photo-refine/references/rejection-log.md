# Rejection log — approaches tried and rejected on this photo

Every entry: what was tried, where (version/script), evidence, lesson.
**Do not retry** unless the entry says what changed. Full journal: `FACES.md`.

## Wholesale rebuilds & mask extensions (v19–v22, the expensive lessons)

- **v19 `extra_top` hair ellipse (S3)** — extending the graft mask with an ellipse
  above the oval to cover the crown part line produced a visible **ghost band across
  the forehead** (double hairline). Rejected; S3 kept from v18. Lesson: any mask
  extension that overlaps the forehead hairline region ghosts, because the warped
  source hairline and the base hairline disagree by a few px at seat scale.
- **v22 `top_tangent` ellipses (S1, S3)** — "tangent above hairline" variant of the
  same idea. S1 came out darker/gloomier; S3 ghost band returned. Rejected for both.
  Lesson: tangent ellipses are still ellipses crossing the hairline zone — the
  forehead-safety rule (SKILL.md §Hair) exists because of these two failures.
- **v22 `top_cut` S5** — alpha→0 above a forehead cut line to remove hanging strands
  left a **dark blotch on the face** (the cut also killed legitimate forehead/hair
  pixels and reshaped the zone). Rejected. S5 fringe still needs strand-level work.
- **v22 historical hair masks S8/S9** (`faces_output/masks/hairmask_crop8/9.png`,
  regenerated in an older lineage) — S8: visible **halo** around hair; S9: **straw-like
  texture** (mask taken from a differently-scaled/posed warp, strands smeared).
  Rejected. Lesson: hair masks are only valid for the exact warp they were drawn for;
  a mask from another lineage/scale must be re-derived from the current source warp
  and re-validated at zoom. When in doubt, keep hair inside the face oval.
- **v22 `side_ext` S10** — side hair ellipses produced a **ragged hair edge** against
  the stone wall. Rejected for S10. (Same technique KEPT for S4, where curls against
  dark clothing hide the edge — context decides, sheet decides.)
- **v22 beard mask S12** (`beardmask_crop10.png`, alpha 0.92 + soften) — beard came
  out **too white and too wide**. Rejected; v21 S12 kept.
- **Meta-lesson (v22→v23):** a wholesale all-seats rebuild regressed **7 of 12** seats.
  The adopted standard is per-seat A/B sheets + transplant winners into the previous
  final (`assemble_v23.py` pattern). Budget for ~50% rejection on any fresh rebuild.

## Colour/tone transfer

- **Per-channel std-stretch `color_match`** (pre-v19 grafts) — blew out S2 teeth
  (white glare) and mottled skin. Replaced by **gentle luminance only**
  (`(meanBase/meanSrc)**0.3` inside mask, `assemble_v19.build_face2`). Do not reintroduce
  std-stretch on faces.
- **`masked_tone` coarse alpha grid** (v2 skill: α ∈ {0.3…0.9}) — undershot small
  corrections: S3 needed α=0.10 (lap 647→536, target 531) while α=0.3 overshot to 364.
  Fixed in skill v3: dense grid from α=0.05 / amt=0.10.
- **Sharpen amt ≥0.6** on grainy faces → halos. Working range amt ≤0.5, prefer ≤0.3.
- **Gaussian soften σ1.2** oversoftens; **bilateral** leaves grain. Adopted: σ1.0 alpha-blend
  (tone) / σ0.8 α0.7 for grain soften (v13). **Beard soften σ0.9** = plastic (rejected);
  σ0.65 adopted historically. **S8 jaw-gradient** tweak: no measurable change — do not retry.

## Overlap S9/S10 geometry

- **Telea/clone crescent fill** — smears skin/hair across the vacated strip. Rejected.
- **Inverse-shift fill sampling the neighbour's head** (v18 first test) — duplicated a
  partial face in the crescent. Rejected *in that configuration*. The adopted v21
  inverse-shift fill works because the crescent samples S9's own hair side after the
  split shifts (+13,−8)/(−13,0). Direction/sample-side is everything; verify on sheet.
- **Taper-warp fill** (v18 TAPER=18, v20 taper8) — left a **light patch above S9's hair**
  in both versions (wall pixels warped into the hair zone). Rejected; superseded by v21
  inverse-shift fill (no warp of surrounding wall).
- **Template-match localization of occluded S9** — cross-locked onto S10 (implied +90px).
  Unreliable; use region multi-face (`assemble_v19.region_faces`) for the S8–S11 zone.
- **Head-ellipse visible-fraction** returned 1.00 (metric bug lineage) — the trustworthy
  numbers are from layer/polygon masks: v18 ellipse 0.62, v21 polygon 0.67.
- **Sinking S9 to event-photo level (v38 attempts A–H)** — inverse-warp crescent fill
  ghosts the face at shifts >15px (A); hard clones of neighbour hair/dress duplicate
  faces (B) or stripe the torso corridor (C/D); elastic torso `shift_layer` extension
  smears the neighbours' dresses and nearby tableware/goblets (G/H). Adopted (I):
  clean rigid layer shift/scale behind bit-exact neighbour fronts + small seamless
  dress patches at torso level only (`assemble_v38c.py`, `assemble_v38e.py`).
  Follow-up corridor zooms (x4 upper / x3 lower, `tests/audit38_corridor_zooms.jpg`)
  showed I's patch seams DO emerge at target crop — I superseded by clean shift
  J with mask top-cut (`assemble_v38f.py`, final v39). Rule: no sunk-S9 promotion
  without corridor zooms. J's remaining small hair arc at x4 and visible rust
  torso are recorded as **accepted_compromise** residuals — explicitly not
  "fixed"; revisit only if a clean torso-hiding method appears.
- **Mask/patch prohibition, stated plainly:** a dress/fabric patch is NOT a face
  graft and must never be reported as one. Hard neighbour clones and seamless
  dress patches are prohibited as a final unless x3/x4 corridor zooms show no
  emerging seam. Hiding a torso by patching trades a visible torso for seam
  risk — choose explicitly and record the choice. Build inputs must be explicit
  (`--input`, default `versions/…`) and md5-checked; never resolve inputs
  through a silent fallback path.

## Source selection

- **"Higher resolution = better" (S3 close-28)** — measured objectively WORSE than the
  v15 graft on the A/B sheet (cold eye tint from color_match, heavier jaw shadow,
  lap 222 vs 343) despite coming from a larger file. Installed only by explicit user
  order (v16). Lesson: judge candidates on the sheet + identity metrics, never on
  file size. (04/27/28 are literally the same photo at different sizes.)
- **Alt-angle candidate without checking geometry** — `24_blonde_alt_angle.jpg` (S4) and
  `23_bald_man_black_direct.jpg` (S6) have eyeDist 147/107 vs the chosen 176/156:
  different angle/framing (S6 candidate is effectively a different match). Always print
  candidate eyeDist + tilt before choosing (script snippet in SKILL.md §Sources).

## Generative / global methods

- **Whole-frame `generate_image` cleanup** — recomposes the scene, invents new heads.
  Cannot do locked inpaint. Dead end for this photo (tested twice, v14 era).
- **Face layer-shift for ≤6px pose nudges** — ghost chin at feather 3/6 (S11 test).
  Rejected; PP0 regraft is the correct tool for pose.
- **Erased-base rebuild (Telea-erase heads, then graft)** — inpaint smear under the
  graft; the orig-restored ellipse base (v17+ pattern) is strictly better.
- **LaMa for articulated fingers** — softens paddle hands into plausible masses, does
  not build fingers (foreground S11/S12 still open P1). Also ineffective on S5's fist.
  Use LaMa for structures/props/centre hands only.
- **GFPGAN restore** — weights CDN unreachable from sandbox (curl exit 35); script exists
  (`scripts/experimental/restore_faces.py`) but UNVALIDATED. Do not put on finals until
  weights are placed and one seat passes sheet + gate.

## Metrics that mislead (handle with care)

- **Seam-ring / cheek-neck probes** (skill v1 audit) — probe measured fur collars;
  ring counts meaningless on platform-sharpened files. Removed in v2.
- **`audit_faces` iris metrics for S9** — detector locks onto S10 / squeezes; flagged
  UNRELIABLE outside eye-ratio [0.75, 1.30]. Judge S9 visually + region multi-face.
- **lapVar alone** — a seat can be on-target and still look plastic (S3) or gloomy
  (v22 S1). Always pair with the sheet.

- **S5 fridge-band cures (v28, six candidates)** — CUBIC warp graft: lap 4.64x +
  ringing colour dots. Forehead-zone composites (CUBIC or AREA warped source):
  speckles and a visible rectangle top boundary where the zone cuts the hair mass.
  Heal-band + redrawn strand strokes: bare light forehead, sparse stray strokes.
  Scalloped edge from warped segmentation: better tips but stray ticks above the
  hairline. Adopted instead: σ1.2 blur strip along the band bottom edge only.
  Lesson: at a 44px seat, interventions must be edge-local; any filled zone
  rectangle reads as a stamp.
