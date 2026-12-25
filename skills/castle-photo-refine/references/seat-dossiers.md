# Seat dossiers — castle table (state at v23, 2026-12-25)

Current final: `faces_output/castle_table_complete_v39.jpg`
(md5 `5ceb5ac649965544f2665e54a1809fa7`, 1344x756), built from `19_` lineage:
S1 = v24, S3 = v26, S5 = v28 edge-soften, S6 = v29, S7 = v30, S8 = v31 gentle regrafts;
S9 = v33 graft clean-shift sunk behind S8/S10 (J, v39; no patches); S12 hand ticks v37;
S2/S4/S11 = v22 grafts (via v23); S10/S12 = v21 pixels.
Coordinates/shifts: `scripts/seats.json` (reference 1365x768). Metrics below are
from the v23 quality audit (`identity_metrics.py` deltas + `audit_faces.py` lap).

Priority legend: **P1** fix next, **P2** polish, **P3** cosmetic, OK = leave alone.

## S1 — woman, blue (box 98,359,89,89) ← crop 02
- Best pixels: **v24 plain gentle PP0 regraft** (`assemble_v24.py` variant A:
  wscale1.02/tscale1.04/blur5, fine soften α=0.4; variant B rejected — gaze drift).
  Replaces v21 lineage. (v22 `top_tangent` regraft REJECTED — darker/gloomier.)
- Metrics v24: tilt +1.6→+1.4, EAR 0.22/0.29→0.22/0.30, gaze 0.38/0.54→0.37/0.54,
  lap 1.22x (was 1.26x), cheeks no longer rosier than source. Healthy.
- Defect: none blocking. Priority: OK.
- **v27 redo tested (2026-12-25, `assemble_v27.py`): NO WIN, current pixels kept.**
  A (plain gentle, no side_ext): worse metrics (gazeL +0.13, fw +0.23 flags),
  rejected. B (side_ext, same recipe as v22): reproduces current pixels
  (12px>15 from v26), metrics marginally cleaner (fw/fh flags cleared) but no
  visible difference on sheet — not promoted (version churn for 12px). Do not add hair extensions on this seat.

## S2 — woman, dark skin (233,343,68,68) ← crop 03
- Candidates measured: 03 eyeDist 153.7 (chosen) vs `sources/25_darkwoman_square.jpg`
  eyeDist 186.4 (different framing/photo — not used).
- Best pixels: v22 gentle graft → v23. Open mouth/teeth of source preserved.
- Metrics v23: tilt +2.4→+2.7, EARr 0.29→0.39 (teeth band), gazeR +0.11 drift, lap 1.16x.
- Defect: bright white teeth band at zoom.
- **v25 redo tested (2026-12-25, `assemble_v25.py` + `damp_teeth_v25.py`): NO WIN.**
  Fresh gentle regrafts A (1.02/1.04/blur5) and B (1.04/1.06/blur6) reproduce the
  current v22-lineage pixels (B: 19px>15 from v24); A worsened EARR (+0.12) and
  gazeR. Teeth damp ×0.86 (ellipse 6x4px) changed 12px>15 — invisible. Verdict:
  the teeth band is **source-faithful** (crop 03 teeth are flash-white; at the 68px
  seat they read as a band in every faithful transfer) and gazeR +0.11 drift is a
  downscale landmark artifact (PP0 aligns irises by construction). Current pixels
  kept (v24 final unchanged for S2). Priority: OK — closed unless a better SOURCE
  photo of this person appears (candidate 25 measured, different framing).

## S3 — young dark-haired woman (323,319,60,60) ← close-up 28 (user-ordered v16)
- Candidates: 04 eyeDist 157.4, `27_woman_seat3_wide.jpg` 162.4, `28_woman_seat3_closeup.png`
  162.6 — all the same photo. 28 installed by explicit user order (v16) despite A/B
  sheet judging it objectively worse (colder eye tint, heavier jaw shadow).
- Best pixels: **v26** = fresh gentle PP0 regraft from 28 (variant B
  1.04/1.06/blur6, `assemble_v26.py`) + mirror strand crown fill
  (`fill_crown_s3.py` candidate C: own hair mirrored across head centre in the
  crown band strictly above the hairline, α0.85/feather2.5). Replaces the v16
  close-28 graft (user-ordered then; older color_match lineage).
- Metrics v26: tilt −4.3→−4.4, EAR preserved, gazeR drift halved (0.50→0.42 vs
  source 0.39), fw/fh deltas ≈0.00/−0.01, audit lap 1.30x (fine-tone internal meas. 556 vs target 531 — within warn band <1.35).
- Defects: thin centre part line still faintly visible — it exists in source 28
  too (honest pixels); skin still smooth at zoom (source is a soft PNG).
  Priority: OK.
- REJECTED fixes: v19 `extra_top` ellipse → forehead ghost band; v22 `top_tangent`
  → ghost band again; v26 candidate D (warped-source crown band) — coarser than
  mirror fill C at equal visual result.

## S4 — blonde curly (399,297,64,64) ← crop 05
- Candidates: 05 eyeDist 175.9 (chosen) vs `sources/24_blonde_alt_angle.jpg` 146.5 (aux angle).
- Best pixels: v22 graft with `side_ext` (side curls carried over) → v23.
- Metrics v23: tilt −4.3→−6.7 (Δ−2.4, accepted), fw +0.17 / fh +0.21 (curl mass widens
  landmark bbox), EAR 0.29/0.26→0.23/0.23, lap 1.13x.
- Defect: none blocking. Priority: OK.
- **v27 redo tested (2026-12-25, `assemble_v27.py`): NO WIN, current pixels kept.**
  A (plain gentle, no side_ext): worse metrics (gazeL +0.13, fw +0.23 flags),
  rejected. B (side_ext, same recipe as v22): reproduces current pixels
  (12px>15 from v26), metrics marginally cleaner (fw/fh flags cleared) but no
  visible difference on sheet — not promoted (version churn for 12px).

## S5 — man, glasses-head crop (484,288,44,44) ← crop 06  ★ weakest seat
- Best pixels: **v28** = v26 seat (v21 gentle graft blur10/w1.15/t1.12 + fine tone)
  + candidate F edge-soften only (`assemble_v28c.py`: σ1.2 blur in the strip along
  the band's bottom edge). The ruler-straight edge is gone; no new artifacts.
- Metrics v28: tilt +16.3→+14.5, lap 1.21x, identity ≈ v26 (nose/mouth +0.10 borderline).
- Defect (residual, accepted): solid hair mass across the forehead. Diagnosis
  (`tests/s5_diag.jpg`): source strands are sparse with skin gaps, but at the 44px
  seat the gaps are subpixel — every faithful transfer melts them into a band.
  **Tested and rejected at v28** (sheets `v28_s5_zoom*.jpg`): A CUBIC-warp graft
  (lap 4.64x + ringing dots), A2 +tone (band unchanged, nose flag), B/D forehead-zone
  composites (speckles + visible zone rectangle boundary), C heal+redrawn strands
  (bare forehead + stray strokes), E scalloped edge from warped segmentation
  (better tips but stray ticks in the hair). Do not retry zone composites or CUBIC
  warp on this seat. Priority: OK-accepted-limit (was P1).

## S6 — bald man (602,265,45,45) ← crop 12
- Candidates: 12 eyeDist 155.9 (chosen) vs `sources/23_bald_man_black_direct.jpg` 106.6 (rejected).
- Best pixels: **v29 gentle regraft variant A** (`assemble_v29.py`:
  1.02/1.04/blur5 + fine soften α=0.1). Variant B reproduced the v22 recipe
  bit-exactly (0px>15) — rejected as duplicate. Metrics v29: tilt +9.5→+8.6,
  EAR 0.22/0.29 (closer to source 0.24/0.27 than prev 0.23/0.31), audit lap 1.19x.
- Defect: source crop itself is soft — quality ceiling is the input. Priority: OK.
- **Path-2 diagnostics (2026-12-25, `diag_s6_sources.py`, no grafts):** external
  crops 3417.jpg/3417_2.jpg absent from repo. Donors 12/14/16 measured vs orig
  target (ed14.8ref, tilt+4.9): all same person/pose (tilt +9.3..+9.5, EAR/gaze
  near-identical) — identity sameness is among the donor candidates vs crop 12;
  the castle seat figure (sheet cells 6–7: orig target / v39 seat) is a
  **different person** from the hoodie donor (cells 1–5), per user correction
  2026-12-25; comparisons vs orig are pose-geometry fit only; 14 softer at seat scale (lap128 23.3 vs 12's 47.5), 16 nose
  flag −0.11 and lap128 38.0. Donor 23 (rejected earlier) is the same man and
  far sharper (lap128 448) but flags vs orig target (mouth −0.14, fh −0.36) —
  fails the pre-registered geometry rule. **No donor beats crop 12; S6 pixels
  unchanged (v39 frozen).** Revisit only if 3417 crops are supplied.
  Tilt honesty — chain kept together so it is never recomputed: donor 12 tilt
  **+9.5°** → final v39 tilt **+8.7°** (Δ−0.8° observed donor→final measurement difference — may reflect
  the v29 graft and/or detector variance; not by itself a proven graft error) →
  orig target **+4.9°** (final-vs-target Δ+3.8°; donor-vs-target Δ+4.6°) —
  inside the 5° flag threshold but NOT ideal geometry; accepted deliberately
  (PP0 preserves donor tilt; donors 14/16 share ~+9.4°, only rejected 23 is
  closer at +2.5° but fails fh/mouth). Layer distinction: donor = crop 12;
  actual final layer = v29 graft (`assemble_v29.py` variant A) carried bit-exact
  into v39. Status: **accepted_ceiling**.
- **Uploaded-set re-evaluation (2026-12-25, user-supplied 4 images; sheet
  `faces_output/diag_s6_uploads.jpg`, copies in `faces_input/sources/s6_upload_*`):**
  U1 is byte-identical to `sources/16` (md5 `69ece1ac…`; nose −0.11, lap128 38.0 —
  already rejected). U2 is the same frame as crop 12 (warp MAD 2.5, frac>25 0.001)
  in a softer encode (lap128 24.6 < 47.5). U3 sharp 637px PNG (lap128 451) fails
  geometry: tilt +10.0 (Δ5.1° > 5° threshold), fh −0.34, mouth −0.10/fw −0.15
  borderline flags; pixels differ from ref12 after alignment (MAD 17.8) —
  enhanced/restored appearance, not original pixels. U4 face crop from the
  user-supplied AI-upscaled group photo is closest (tilt +8.6, Δ3.7°; nose −0.03,
  fw −0.05 best-in-set; lap128 147) but EARR −0.082 breaches the 0.08 threshold
  and its sharpness is upscaler-synthesized from the tiny group-photo face —
  not recovered detail. **No candidate passes the pre-registered donor rule;
  no grafts made; v39 unchanged (accepted_ceiling stands).**
- **3129_2 / 3084 formal check (2026-12-25, files received in chat; sheet
  `faces_output/diag_s6_newframes.jpg`, metrics `tests/s6_newframes_metrics.json`):**
  wide group frame (`3119.png` 1408×1056, copy `sources/s6_upload_3119_widegroup.png`)
  — hoodie face native ed≈9px, landmarks unreliable (tilt +20.4° absurd, fw/fh off):
  unusable as donor at native resolution. Docs-viewer vertical screenshot (two bald
  men at table): tilt +8.6 (Δ3.7°), EAR/gaze within thresholds, **no flags vs orig**,
  identity vs crop12 close (nose −0.02, mouth −0.08, fw −0.09, fh −0.05) — BUT
  lap128 13.0 ≪ 47.5 (screenshot softness). Gallery screenshot close crop: tilt +9.1,
  no flags, identity close — lap128 11.3 ≪ 47.5. **Verdict: geometry-clean screenshots
  fail the sharpness criterion; the wide frame is unmeasurable. No test-graft branch
  opened; v39 unchanged (accepted_ceiling stands).** Note: screenshots are viewer-scaled
  derivatives — the underlying frames were already measured as ref12/16/U4.
- **Donor contour CLOSED (2026-12-25, exhausted set):** every candidate ever
  measured against the pre-registered rule — crop 12 (kept, donor+layer v29),
  14 (soft), 16/U1 (nose flag, softer), 23 (sharp, geometry flags), U2 (same
  frame, softer encode), U3 sharp PNG (tilt Δ5.1°/fh −0.34, restored pixels),
  U4 AI-upscaled group crop (EARR −0.082, synthesized sharpness), docs/gallery
  screenshots (geometry-clean, lap128 13.0/11.3), wide frames 3119 + attached
  1797861724757.jpg md5 `ec725460…` 1152×863 (×0.818 linear vs 3119 — secondary
  derivative; face ed≈9.4px, tilt +16.6° landmark collapse, **unmeasurable**),
  classical x2 upscale (deep-audit proven: no new band/information).
  **Opening an S6 graft branch on any of these would violate the protocol.**
  Revisit ONLY on a fundamentally different, non-derivative source (new shoot/
  angle/original close portrait not derived from the current group frame).
  A non-derivative source is necessary but NOT sufficient: it must still pass
  the same pre-registered donor rule (pose geometry vs orig target, identity
  vs crop 12, sharpness at seat scale) before any graft candidate is built —
  a new angle alone grants no admission.
  Until then: **accepted_ceiling, v39 frozen.**

## S7 — bald man, black sweater (716,264,48,48) ← crop 15
- Best pixels: **v30 gentle regraft variant A** (`assemble_v30.py`:
  1.02/1.04/blur5 + fine soften α=0.15) — **laugh with teeth restored** (kept from
  the v22 win; v21 had closed mouth). Variant B reproduced v22 recipe (0px>15).
- Metrics v30: tilt +3.4→+3.2, audit lap **1.15x** (was 1.32x — P3 closed);
  mouth −0.12 / fh −0.20 flags are the same as v22 pixels had (crop 15 is a soft
  enlargement; landmark-10 top differs). Priority: OK.
- Beware confusion with S6 (both bald/laughing in sources) — in-scene they differ
  by side hair and costumes; keep S7's teeth laugh.

## S8 — grey curly woman (830,285,60,60) ← crop 11
- Best pixels: **v31 plain gentle PP0 regraft** (`assemble_v31.py` variant A:
  1.02/1.04/blur5, NO hair mask). Replaces pre-PP0 lineage. (v22 regraft with
  historical `hairmask_crop8.png` REJECTED — halo; hairmask approach abandoned.)
- Metrics v31: tilt +4.2→+3.5 (was −1.1, Δ−5.3 — FIXED), EAR 0.35/0.33 ≈ source
  0.33/0.29 (was squint 0.25/0.22 — FIXED), broad teeth smile restored, audit lap
  1.22x (was 0.81x). Residual flag: gazeL −0.13 (more frontal than source's
  rightward glance once eyes opened) — accepted, identity/expression win dominates.
  Variant B (1.04/1.06) worse on lap/gaze — rejected. Priority: OK.

## S9 — red-haired woman (916,303,48,48, shift +20,0) ← crop 07
- Position: half-covered by S10 in v23 (dx S10−S9 = 32.5 ref px, both S9 eyes visible,
  visible fraction 0.67) — matches the event photo pose per user instruction.
  Note: the castle original `18_` itself shows her fully (dx 64.9); the half-overlap
  geometry comes from the event photo + v11 lineage.
- Best pixels: **v33 fresh gentle PP0 graft at the TRUE position** (`assemble_v33.py`
  variant A: orig landmarks translated (+5,0) ref px → irisMid ~(945,322); sharpen
  amt=0.1), transplanted with S10-silhouette exclusion (S10 bit-exact).
  ⚠ v32 had grafted S9 at the cfg slot (960.2, dx_true~17 vs S10@977) — detector
  squeeze (ed 15.0→12.9) was the tell; corrected in v33 (ed back to 17.4, dx_true=32.0,
  audit eyeRatio x1.02 OK). Lesson: in a placed pair, target = neighbour_true + dx,
  never a blind cfg slot (SKILL.md stage 5).
- Metrics v33: region S9 (943.4,322.6,ed17.4) / S10 (977.2,333.9) — both eyes visible,
  half-cover as ordered; audit lap 0.88x (oval includes covered part).
- Defects: none blocking at the v33 half-overlap design. Priority was OK.
- **v38 sunk to event-photo level (2026-12-25, user choice after external
  verdict):** the v33 graft layer (head+hair+dress silhouette) scaled 0.95 and
  shifted (+22,+14) current px behind the S8/S10 fronts (neighbours bit-exact),
  torso corridor covered by seamless patches of the neighbours' dresses
  (`assemble_v38e.py` variant I). Visible now: a face sliver between S8 and
  S10, rust torso mostly gone — recognizability intentionally lower, matching
  `faces_input/screens/22_original_right_people.jpg`. Rejected en route:
  inverse-fill ghost face (A), face clones duplicating faces (B), dress-clone
  stripes (C/D), elastic torso `shift_layer` smearing neighbours/tableware
  (G/H) — sheets `tests/v38_s9_check_{a,b,c,d,e,f,g,h,i}.jpg`.
  Audit v38: S8/S10 unchanged; S9 box irisOff (+37,+12) expected at this
  occlusion. This supersedes the half-overlap design above.
- **Fork F vs I — accepted_compromise (v39-J, 2026-12-25), NOT a fix:** corridor zooms
  (`tests/audit38_corridor_zooms.jpg` upper x4 / lower x3) showed I's torso
  patch seams emerging at target crop (fur/dress patch edges, smeared plate
  edge) and a shared hair-tuft wedge at x4. Per the fork rule (patches only
  if the seam does not emerge), the final is the clean shift: J = F geometry
  (.95, +22/+14) with mask top-cut on the hair arc (+7px, `assemble_v38f.py`),
  no patches anywhere. Lower junction is clean F texture; upper tuft reduced
  to a small hair arc. Trade-off recorded: the rust torso remains visible
  (clean-shift fork), unlike I where patch seams replaced it. I archived as
  v38 (`versions/`, md5 `ea7bfeb8…`, reproducible via `assemble_v38e.py` on
  v37@38fd261). Note on terms: I was a fabric transplant, not a face graft;
  irisOff proves nothing about this geometry (evidence = layer masks +
  bit-exact neighbours). Residual accepted artifacts (recorded, not fixed):
  small hair arc still visible at x4; rust torso remains visible (clean-edge
  fork price). Zoom evidence: `faces_output/audit39_corridor_zooms.jpg`
  (committed) + `tests/audit38_corridor_J.jpg`.

## S10 — blonde long hair (973,308,59,59, shift −13,0) ← crop 08
- Best pixels: v21 overlap-v3 lineage KEPT. **v34 redo tested (2026-12-25,
  `assemble_v34.py`): NO WIN.** Fresh gentle grafts at the corrected target
  (977.7,333.5) — geometry right (region ed full, S9 bit-exact) — but on sheet
  (`tests/v34_s10_check_a.jpg`) NEW loses to PREV: darker/heavier eye sockets,
  smudge at the S9-exclusion hairline; B metrics worse (fw +0.38, gazeR −0.25).
  Earlier wrong-slot attempt also rejected (smear). v22 `side_ext` rejected too
  (ragged hair edge vs wall).
- Metrics kept pixels: tilt −5.1→−1.5, EAR/gaze preserved, lap 1.12x.
- Defect: thin dark part line on crown — matches source 08's own centre part;
  judged source-faithful. Priority: OK-closed.

## S11 — grey man, blue adidas (1036,343,69,69) ← crop 09
- Best pixels: v22 graft → v23 KEPT. **v35 redo tested (2026-12-25,
  `assemble_v35.py`): NO WIN.** Fresh gentle grafts A/B metrics clean (≈prev) but
  sheet (`tests/v35_s11_check_a.jpg`) shows no visible gain — expression flattening
  persists in every faithful transfer (69px seat + tone-to-target), it is not a
  graft-recipe defect. Metrics kept: tilt −7.1→−6.8, EAR/gaze preserved, lap 1.27x.
- Defects: expression flattened vs source at zoom (accepted seat limit).
  **Foreground hand fingers fused** (see Hands). P1 (hands only).
- Separate eye check history: eyes verified against originals (2026-12-25) — no drift
  beyond seat limits.

## S12 — bearded man (1163,355,94,94) ← crop 10
- Best pixels: v21 KEPT. **v36 redo tested (2026-12-25, `assemble_v36.py`): NO WIN.**
  Plain gentle grafts A/B (no beardmask): metrics clean (tilt/gaze closer to source,
  lap 1.01x) but sheet (`tests/v36_s12_check_a.jpg`) — forced soften α=0.65 melts skin
  texture at the largest, most-scrutinised seat; PREV crisper, beard tone more
  scene-consistent (NEW beard whiter/closer to source but face softer). v22 beardmask
  also rejected earlier (too white/wide).
- Metrics kept: tilt +1.0→−0.3, EAR/gaze preserved, lap 1.20x.
- Defects: **foreground hand fingers fused (P1, with S11)**. Beard mass slight heaviness
  accepted (scene-consistent).

## Hands (cross-seat — addressed v37, residual accepted)
- Centre hands (S5 fist area, S6/S7/S8 hands on table): locked LaMa inpaint v14 — acceptable.
- Foreground hands S11/S12: LaMa pass (v15) softened paddle hands into masses.
  **Diagnosed at v37** (grid sheets vs orig18): the castle-original hands themselves
  are soft/fused (AI-generated base) — there are no crisp fingers in the pose
  reference to transplant or trace. Full-width crease painting (candidates A/B)
  read as dark stripes — rejected. Adopted candidate C (v37): short subtle ticks
  (1px, skin×0.75, α0.6) at S12 fingertips from orig separation pattern; visible
  slight improvement at ×6 zoom, no artifacts, near-invisible at full frame.
  S11 hand is a tiny sliver at the table edge — left as is. Closed as accepted limit:
  do not retry LaMa or strong crease painting on these hands.
- **Spot-check on v39 (2026-12-25, `diag_hands_tableware_v39.py`):** zones S1/S2/
  S11/S12 hands + centre hands + front/mid tableware vs orig18. No actionable
  defect: S1 clasped fingers plausible; S2 zone is mostly cuff/forearm (hand at
  frame edge); S11 hand mostly cropped by plate/table (composition); S12 fingers
  fused as in orig18 (v37 ticks subtle, no stripes). Tableware (plates, goblets,
  pies, roast, bread, jug) reads clean vs orig; knives/forks are thin silhouettes
  whose tines/handles are not resolvable at wide-shot scale — resolution limit,
  same in orig18. Control: diff v39-vs-v37 in all zones 0px>15. No edits made;
  sheet `faces_output/audit39_hands_tableware.jpg`.
  Control semantics (recorded precisely): 0px>15 vs v37 proves only that the
  v39 branch left these zones untouched — it is NOT evidence of improved hand
  anatomy or tableware accuracy vs orig18. S12 finger fusion and thin cutlery
  silhouettes are **frame-resolution limits** (acceptable at full-frame
  viewing; explicitly NOT a norm for large-print crops). Lap/Canny numbers
  are downscale/platform-sharpen noise — never rank them beside visual
  comparison without scale normalization.
