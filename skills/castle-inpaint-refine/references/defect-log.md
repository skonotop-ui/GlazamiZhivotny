# Defect log — masterpiece inpaint refinement (2720×1536 coords)

Base image: `faces_output/masterpiece_faces_castle.jpg`.
Final refined: `masterpiece_faces_castle_refined.jpg`, 20,500 px changed
(0.491%), outside-diff = 0.

## Shipped spots (all Telea r3, feather 1.2)

| Spot | Centre / axes / angle | Localization criterion | Before → After | Verdict |
|---|---|---|---|---|
| s1_neck_pale | (372,973) 44×20 −8° | bright-desaturated cluster bbox x325–414, y951–995, centroid (372,977) | cluster filled; full-res A/B: slash gone, neck natural | shipped (visual gate; bright-count criterion invalid here — bbox overlaps white collar, count rises from collar gradient) |
| s1_neck_r | (480,960) 22×12 −5° | same criterion, cluster bbox x457–502, y950–974 | small pale patch softened/gone in A/B | shipped |
| s2_cheek_dark | (669,888) 17×32 0° | dark cluster gray<75 bbox x655–683, y864–913, centroid (670,887) | 870 → 499 px (−43%) | shipped (partial: rim strands re-darken fill edges) |
| s2s3_ghost_col | (717,820) 9×85 0° | translucent toothed strip x708–726, y740–905 between S2/S3 heads | gradient energy 4.95 → 2.55 (−48%) | shipped (Telea; exemplar version rejected, see below) |
| s10_jaw_blob | (2022,835) 10×24 5° | dark cluster gray<75 bbox x2015–2030, y815–856, centroid (2020,831) | 296 → 106 px (−64%) | shipped |

## Shipped passes

- **wall**: S2 1,465 px, S3 235 px, exemplar patch=13, faces protected
  (oval×1.12 + dilate 5, also source-excluded). No artifacts in A/B.
- **seams**: 115–941 px/seat Telea r4, thr = max(70, seat p90):
  S01 941, S02 458, S03 385, S04 387, S05 266, S06 379, S07 290,
  S08 199, S09 115, S10 475, S11 567, S12 829. Full-res spot checks
  (S01, S12): no halo/blur artifacts at thr ≥ 70.

## Rejected (measured)

| Attempt | Outcome |
|---|---|
| Exemplar spots v1 (S1 neck, S10 jaw, S2 forehead) | S1: grey clothing-texture slab on neck (worse). S10: unchanged (copied dark hair patches). S2 forehead: stone-wall slab above hairline. |
| Exemplar ghost column v1 | Horizontal masonry slab + toothed strip of copied window texture along S3 hair edge. |
| S2 forehead Telea ellipse (632,780) 48×14 | Band unchanged in substance, lower edge sharpened — reads more like a headband. Band = broad highlight, not removable defect. |
| S2 forehead bright-threshold Telea (V>170,S<70) | 0 px found — ellipse had been mis-placed on dark hair; after correct placement the band is mid-tone, threshold approach abandoned with the ellipse. |
| S10 chin seam Telea (1980,892) 38×9 | Row-gradient −8% only; diffuse shadow band, not an edge. Dropped. |
| Seam thr floor 60 (S12) | Beard bottom edge visibly softened. Floor raised to 70. |

## v1–v4 eyeball misses (why localization is programmatic now)

Spot centres first estimated from fractions of scaled preview crops.
Every one missed: S1 neck −25 px vertical (sampled skin, BGR
[63,93,140] at assumed centre), S10 jaw +55 px horizontal (assumed
centre sampled skin [43,70,116]), S2 cheek −28 px (landed on S3
clothing), S10 chin seam −30 px (on the mouth). Fixed by colour-cluster
centroids in ROIs + mask-overlay checks, per SKILL.md rule.

Note on colour sampling: assumed centres that sample normal skin
(R≫B) prove the centre is wrong regardless of preview impressions —
the S10 "teal blob" at the first-guess centre was skin; the true
defect was the thin dark cluster at x2015–2030.

## 2026-12-26 cleanup, LaMa adoption, verify gate

- Deleted legacy skills `castle-photo-refine` + `photo-quality-python`
  (see SKILL.md cleanup section). No other skills/models existed in
  the repo (find for *.onnx/*.pth/*.tflite: none; legacy models/ held
  only README+.gitignore placeholders).
- **LaMa benchmark** (synthetic stone holes, 15,783 px, ground truth =
  original pixels; crop x240-620,y160-520 of masterpiece):
  Telea7 PSNR 24.07 gradRatio 0.38; NS7 23.83 / 0.47;
  exemplar13 17.51 / 1.78 (wrong-patch mosaic);
  **LaMa 27.09 / 0.99** (1.6 s). Wall-pass A/B on real S2/S3 masks
  (1,465 + 235 px): exemplar and LaMa both clean; LaMa adopted as
  `--wall-method auto` default by benchmark. Final run: wall lama
  S2 1465 / S3 235 px; total changed 20,913 px (0.501%).
- **Verify gate** (`verify_faces.py`, geometry): base flags =
  S02 tilt +5.2, S03 tilt +7.2, S07 tilt -6.2, S09 ear/nose
  (advisory). Refined flag sets identical, deltas within noise.
  **GATE PASS (no new flags).**
- **Embedding models unavailable here**: buffalo_s/ArcFace and
  GFPGAN release assets redirect to objects.githubusercontent.com
  (curl 35 blocked); dlib 19.24.2 build fails on bundled pybind11
  under cmake 4.5.1/3.31.6/3.27.9 (3 attempts). Recipes recorded in
  models/README.md; verify_faces.py embedding path auto-activates
  where dlib installs.

## 2026-12-26 S9 mirrored reconstruction (source-side fix)

- `person_09_full.png` built by castle-banquet-uploads'
  `reconstruct_mirror_face.py`: visible half cut by grabCut silhouette,
  mirrored across measured axis (nose (164,340), tilt -1.6 deg, seam
  search chose the prior), feathered composite. Plain FaceMesh now
  detects the face (was: loose-upscale fallback only).
- Builder uses it for S9 (full9: hair/graft left-clips lifted, hall
  torso factor normalised). Iris drift S09 = 3.0 px.
- verify_faces S09 vs reconstruction source: flags ear+nose -> fh only
  (dEAR 0.41 -> 0.03, dNose flag cleared; fh -0.23 advisory remains).
  Refined-vs-base direct-delta gate: PASS. (Source-relative mouth flag
  flip -0.07 -> -0.12 was ~1.6 px landmark jitter; gate redesigned to
  direct candidate-vs-candidate deltas.)
- Pre-mirror outputs backed up as `*_preS9mirror.jpg`.

## 2026-12-26 empty-hall bench -> Baden/Württemberg armchairs variant

- Source: `faces_input/new_20261226/castle_empty_hall.jpg` (900x600).
- Design refs kept: `faces_input/new_20261226/chair_ref_front.jpg`,
  `chair_ref_side.jpg` (late-Gothic panelled oak Armstuhl/Lehnstuhl:
  framed linenfold/Faltwerk panels, closed sides under flat arms,
  square legs with stretchers).
- Selected candidate: `faces_output/masterpiece_hall_baden_chairs.jpg`
  (1792x1184); polished final:
  `faces_output/masterpiece_hall_baden_chairs_final.jpg`.
- Polish: mild bilateral denoise blend, LAB CLAHE L blended 32%,
  unsharp 0.34/sigma2, +1% exposure, +4.5% saturation, slight warm
  grade, 6% corner vignette. QA crops viewed; pale dome left of the
  far chairs is present in the source (helmet/armour stand), not an
  added artifact, so it was left untouched.
- Realism pass (2026-12-26): selected
  `faces_output/masterpiece_hall_baden_chairs_realistic.jpg`
  (2464x1632) from the photorealism edit of the polished chairs
  final; deterministic finish =
  `faces_output/masterpiece_hall_baden_chairs_realistic_final.jpg`
  (14% sigma0.7 softening blend, filmic fade 4+0.962x, saturation
  x0.955, fine luminance-dominant grain sigma 2.1-4.1, seed fixed).
  QA: full-frame stack + foreground chair crops viewed; composition,
  chair count/positions and banners/armor preserved; highlight clip
  0.428% -> 0.023%.
- Seating sequence on the chairs hall (2026-12-26): person_01 seated
  first, leftmost far-side seat of realistic_final at cx=0.187W,
  hf=0.158H (x0=373,y0=919,w=174,h=258 on 2464x1632), output
  `faces_output/masterpiece_hall_baden_chairs_person01.jpg`.
  Deterministic bust cutout (no generative face redraw), candlelit
  grade x0.83+8 warm/desat, bottom fade into table shadow; QA crops
  viewed (v1 x0.74 too dark, v2 balanced). Reusable tool:
  `skills/castle-banquet-uploads/scripts/seat_hall_chairs.py`
  (--person/--cx/--hf/--input/--output; chain outputs as next input).
  Far-edge line fractions (0.10,0.695)-(0.56,0.635). Next far seats
  to the right, estimates to verify by crop before placing:
  cx~0.267/0.345/0.420/0.490/0.545, hf~0.150/0.142/0.135/0.128/0.122.
- person_02 seated second from left (2026-12-26): attached file md5
  identical to workspace person_02. Seat cx=0.267W, hf=0.150H,
  off=0.18, fade_frac=0.13 (x0=556,y0=897,w=203,h=245), chained from
  person01 output -> `faces_output/masterpiece_hall_baden_chairs_person02.jpg`.
  Default fade 0.24 ate p02's sweater (chin at fade start); tool gained
  --off/--fade-frac params. Dark neighbour fragment at cutout right
  blends into chair shadow at seat scale. QA crops + full frame viewed.
- Uploads-only cleanup (2026-12-26, user directive): deleted all
  GitHub-tracked legacy photos present on disk (faces_input root,
  screens/, sources/; faces_output banquet_swapped_v7, diag_s6_*,
  group_photo_enhanced_x2, masks/) and the web-downloaded chair
  reference copies + person_09 axis debug overlay. Kept: user uploads
  in faces_input/new_20261226/ (person_01..12, castle_target,
  castle_empty_hall), person_09_full.png (mirror reconstruction built
  from uploaded person_09), and session-generated masterpiece outputs.
  Earlier defect-log line calling chair refs "kept" is superseded.
- Castle seating order re-verified (2026-12-26): uploads-only inputs
  (`castle_target_2720x1536.png` + person_01..12 crops). Builder seats
  left-to-right S1..S12 <- person_01..12 (CENTERS x ascending);
  `masterpiece_faces_castle_refined.jpg` QA sheet (original vs refined
  + 12 seat crops) viewed; verify_faces GATE refined-vs-base PASS.
  No hall/refine-sheet outputs recreated during this check.
- S9 crop refined (2026-12-26): mirror-v2 person_09_full replaced as
  builder source by the user-selected generative refinement
  (`faces_output/person_09_refined_crop.png`, resized 728x1085 ->
  `person_09_full.png`; v2 backup kept outside workspace in /tmp).
  Standalone crop: natural open eyes/asymmetric right half, nose seam
  and fringe artifact gone. Castle rebuilt (build_faces only):
  S09 lumF=1.039 irisDrift=1.7px (was 3.0); refine 20,683px outside=0,
  sheet removed again per user deletion. Verify: S09 flags=ok
  dEAR=0.03 dFH=+0.10 (was fh -0.23 advisory), GATE PASS.
- S9 age correction (2026-12-26): user noted refined crop looked older
  than the original. Single generative de-age edit (same identity/
  framing/open eyes; softened deep mouth/chin creases and under-eye
  bags, slightly fuller cheeks, natural pores kept) ->
  `faces_output/person_09_refined_crop_younger.png`, now the S9 builder
  source (728x1085 `person_09_full.png`). Castle rebuilt+refined:
  S09 lumF=1.022 irisDrift=0.6px; verify S09 flags=ok dEAR=0.05
  dFH=-0.03 vs younger source, GATE PASS; refine sheet removed again.
  Previous refined crop file kept in faces_output but superseded.
- S9 generative crops removed (2026-12-26, user uploads-only/GitHub
  complaint): deleted `person_09_refined_crop.png` and
  `person_09_refined_crop_younger.png` from the workspace and reverted
  the S9 builder source to the deterministic mirror reconstruction
  built solely from uploaded `person_09.png` (person_09_full v2,
  md5 35266f929f5cfb1285494adea85dc418). Castle rebuilt+refined from
  that source; refine sheet removed again. Generative S9 integration
  is superseded/rolled back.

- Face mottle cleanup (2026-12-26): clean_face_mottle.py — quadratic-tone flatten (alpha .55/clip 18) + small/large bilateral skin smoothing + oval seam band; features protected; outside-mask gate bit-exact. Stronger tone (0.9/28) and boundary-touching mid pass drew a light ring on S01 — rejected; interior-eroded mid mask shipped. changed 82,117px, outside_diff=0.

- S02 head/hairline fix (2026-12-26): fix_s02_head.py — hairline strip rebuilt as hair->skin gradient (pale band + dark arc gone), halo contour and left-temple edge softened; changed 11,236px, outside_diff=0, GATE PASS. S03-ghost strands on S02 hair right side DEFERRED: exemplar v1 mosaic and Telea v2 smear both rejected on QA (solid overlap mass, not thin strands); stage kept behind --ghost flag.

- S02 full-head replacement (2026-12-26): replace_s02_head.py — whole head (black pulled-back hair, ear+earring) transplanted from person_02.png (only/highest-quality crop; md5 = user-attached copy) via selfie-seg + iris similarity warp (scale 0.392, rot +5.3deg), scene grade factor 1.217, LaMa plate removes old platinum hair (ring-fill regrew it in v3/v4 — whole-ellipse plate shipped), collar cut beside jaw with ear-island restore, dress curls exemplar. changed 40,285px, outside_diff=0. Supersedes fix_s02_head.py hairline pass for S02 (kept as history). Faint backlit halo above crown remains (window behind) — accepted.

- S02 white-hair remnants removed (2026-12-26): crown tuft + right strands were bright source-bg gaps inside flyaway clusters (solid alpha) plus plate-wedge remnants. Standalone clean_s02_white_hair.py approaches REJECTED on QA (LaMa regrew curls v2-v3, Telea smear v4, threshold darkening patchy v5, zone darkening hit forehead v7) and deleted. Shipped inside replace_s02_head.py instead: de-fringe (wa<0.92) + hair-zone de-light (wa>0.5 dilated 25px, oval+ear protected, pulls bg-gap pixels to hair luminance field) + plate ellipse 1.30/1.48 with S03-core-only protection. Rerun from pre-fullhead backup: changed 51,903px vs backup, outside_diff=0. Faint left-of-neck plate fuzz remains (reads as bg blur) - accepted.

- Generative-media ban LIFTED by user (2026-12-26). Generative crops now allowed, but every generated asset must pass identity verification (landmark geometry vs original crop + visual A/B) before shipping; replace_s02_head.py is the integration path for S02. S9 mirror reconstruction remains in place unless user asks otherwise.

- S02 head from GENERATIVE restored crop (2026-12-26, ban lifted): person_02_restored_gen.png (928x1127) identity-verified vs original crop (ovalWH -0.020, eyeDist_n +0.017, mouthW +0.005, tilt -0.4deg; visual same person). replace_s02_head.py made resolution-independent (landmark-fraction geometry; regression on old source: 0.13% px differ). Rerun from pre-fullhead backup: scale 0.239, grade 1.210, changed 52,056px, outside_diff=0; final seat metrics vs ORIGINAL crop: eyeDist_n 0.607 (=), mouthW_n 0.378 vs 0.377. White-hair fixes (plate+defringe+hair-zone delight) retained.

- S03 generative restoration shipped via REBUILD (2026-12-26): person_03_restored_gen.png (928x1131) identity-verified vs original crop (all geometry deltas <=0.023, tilt -0.02deg). Surgical full-head for seat 3 REJECTED on QA v1-v3 (hair-zone delight halo on bright wall, exemplar plate tiles/ghost faces, generic curl step ate S04 blonde hair, foreground S02 strands transplanted at cheek) - seat-3 blocks removed from replace_s02_head.py. Shipped instead: build_masterpiece.py prefers person_03_restored_gen.png for seat 3 (S09-pattern); full chain rerun build->refine->mottle->S02 full-head. New base vs old base: diff only x703-848,y687-880 (deterministic build). Candidate vs v12 FINAL (th>10): 12,712px in S02/S03 zones only. S03 face sharper/cleaner, same auburn target hair as before.

- S02 head REMOVED at user request (2026-12-26): remove_seat_head.py --seat 2 on FINAL: head ellipse+core (55,560px mask, cut at chin+0.60fH so dress neckline remains) LaMa-filled with wall; neighbour protections (S01/S03 ovals, dark-hair halos, S03 auburn core); window prefill pass. QA v1-v2 rejected (feather protection resurrecting masked cheek/ear slivers) - fixed by zeroing feather weight only outside mask. Dress/shoulders below neckline remain by design (literal request: head only). verify_faces gained --exclude-seats for intentional removals; gate run with --exclude-seats 2.

- S04+S05 whole figures REMOVED at user request (2026-12-26): remove_seat_head.py --body --seats 4 5 on FINAL. Per-seat GrabCut silhouette + core trapezoid/ellipse, hem-line clip (table/plate preserved), component filter (ROI-edge leak), dilate-41 strand sweep, S03/S06 oval+hair-halo protections, single LaMa fill (219,523px mask) + wall tone-match (shift -21/-12/-1 vs wall band above). QA: v1 light haze slab rejected; v3 shadowed-wall fill accepted. verify_faces --exclude-seats 2 4 5.

- Clean-start hall seating (2026-12-26): after workspace clear (f68a7f3), all 12 seated in faces_input/clean_start/castle_hall_clean.jpg via new seat_clean_hall.py (bust_cutout cutouts, face-centre placement, perspective face sizes 75-118px, table-line clips, warm grade). Arrangement mirrors the original group photo (p01-p05 left row receding, p06-p07 far pair, p08-p12 right row forward). p09 mirror bust read as a smeared ghost at this size - replaced by generative completion person_09_restored_gen.png (visible-half vertical proportions match mirror within 0.013; horizontal mirror metrics unreliable by construction); bust_cutout prefers it for n=9. QA v1 giant heads / v2 cut-centre misalignment rejected; v3 accepted.

- Costume pass over clean-hall seating (2026-12-26, partial 10/12): per-person generative costume busts person_XX_costumed_gen.jpg from source crops + costume_refs refs; identity verified (landmark verticals <=0.043 all, visual A/B PASS all 10; tilts vary by pose frontalisation). bust_cutout prefers costumed busts, enlarged head ellipse (1.15, 2.00) for tall headdresses, legacy neighbour clips skipped, p09 white-kruseler add-back (selfie-seg drops white horns on pale backdrop). seat_clean_hall OUT -> masterpiece_hall_costumed.jpg, slots unchanged. p11/p12 generations hit the 10/turn image limit - completed next turn; final composite rerun after.

- Costume pass v2 FINAL (2026-12-26, user: remove headdresses/coverings, boost face recognizability): regenerated p01,p03,p04,p08,p09,p10 with NO headwear (own hair restored from source crops; dress below neck only from refs), plus first-time p11 (Eberhard blue Schaube + gold chain, clean-shaven kept) and p12 (Christoph of Baden brown fur Schaube, goatee kept, no cap). Identity: landmark verticals <=0.031, tilts <=3.1deg all 8 (pose/gaze preserved better than v1), visual A/B PASS. p09 kruseler add-back removed from bust_cutout (no white headdress anymore). Final composite masterpiece_hall_costumed.jpg: all 12 costumed, zero head coverings, SLOTS unchanged. v1 headdress versions superseded (git history 44d1bf9).

- Tool audit for face recognizability (2026-12-26): ADDED skills/castle-banquet-uploads/scripts/identity_embeddings.py (dlib 128-d via PyPI dlib-bin + face-recognition-models - bundles weights, bypasses blocked GitHub CDN; cosine source-vs-costumed 0.942..0.999, final-slot faces >=0.864 with far pair p06/p07 weakest at 75px; iris geometry ported from retired verify_faces). DELETED hindering dead chain tied to cleared old-hall outputs: refine_masterpiece.py, clean_face_mottle.py, remove_seat_head.py, replace_s02_head.py, verify_faces.py (defaults pointed at deleted files + old CENTERS map), seat_hall_chairs.py, reconstruct_mirror_face.py (superseded by person_09_restored_gen); stripped build_masterpiece.py to bust_cutout only (build_faces/build_hall/CENTERS/target_landmarks removed - overwrote cleared outputs). KEPT: inpaint_tools.py + download_models.py + LaMa weights (general inpaint capability, unused for faces - does not hinder), face_tools, seat_clean_hall. Remaining blockers for recognizability: generative re-render drift (mitigated, embeddings pass), 75-118px final face size + depth blur (far pair weakest), no SR weights (GitHub CDN blocked; GFPGAN stays rejected).

- Critical-priority refinement (2026-12-26): seat_clean_hall face-protected depth blur (FACE_OVAL zone restored from sharp resize; tiers unchanged) + optional 2x render via argv scale (Lanczos bg upscale, slots/sigmas scaled; output masterpiece_hall_costumed_2x.jpg 3584x2368); identity_embeddings --final-path + slot-centre face pick. CORRECTION: the 0.864/0.866 final cosines reported for p06/p07 were a verifier bug (largest-rect pick grabbed neighbouring faces inside slot crops), NOT image weakness - blur was never the measured bottleneck. Corrected centre-pick measurements: 1x final faces all 0.941..0.997, 2x final all 0.940..0.997; blur protection measured neutral (kept per policy). 2x gains genuine native face pixels (150-236px vs 75-118px) with visually comparable hall sharpness. Outputs: masterpiece_hall_costumed.jpg (blur-protected v2) + masterpiece_hall_costumed_2x.jpg. Still platform-side (outside repo): host allowlist additions + gen cap/mask editing from the access policy.

- Freckle/speckle cleanup + recognizability + broken links (2026-12-26, user): new clean_skin_spots.py (median-baseline dark-spot components inside eroded oval, features excluded, Telea radius3, feathered pixel-lock blend). Applied to p03 costumed bust at threshold 10 (633 spots / 8243px): extra freckles removed, identity cosine vs source 0.992 preserved (was 0.993), no slabs/halo on QA. Recognizability experiments measured per person (unsharp oval vs similarity warp gen->source iris pose): unsharp rejected (cosine -0.008..+0.003, ringing risk); warp applied only where it helped - p05 (flags tilt/ear/nose/mouth -> ear/nose, emb 0.942->0.944), p06 (tilt fixed, 0.955->0.956), p07 (ear fixed, 0.963->0.967). Final composites 1x+2x reseated: all final-face cosines >=0.940 (1x) / >=0.943 (2x). Broken links fixed: docs/STAGE1_SCHEMA_V126.md MARGIN_MATH.md -> STAGE1_MARGIN_MATH.md (8 mentions, 3 were md links; workspace local-link scan now 0 broken, no broken symlinks found); SKILL.md outputs/tables updated from cleared masterpiece_faces_* files to current costumed outputs; download_models.py stale verify_faces text -> identity_embeddings.py.

## 2026-12-26 — natural seated poses pass
- Seated-pose gens p01-p05, p08-p12 (`person_NN_seated_gen.jpg`): identity vs source 0.930-0.995 PASS (chair-back corners, forearms on table in-gen).
- p06/p07 seated gens NOT done: image-gen cap 10/turn reached; they keep costumed warped busts + geometry fix only. Redo next turn.
- Seater (`seat_clean_hall.py`): heads behind table far-edge polyline EDGE_PTS, soft edge-line clip (ext 0.50xfaceH for seated gens, 0.10 otherwise), per-figure roll +/-1-2deg, contact shadow at torso/table junction.
- QA note: gen forearms/hands sit below the edge line and clip out of the composite — visible gain is posture/termination/shadow, arms not shown. To show arms, regen with tighter framing (hands higher in frame) or mask gen table wood.
- Finals verified: 2x all slots >=0.923 (dlib centre-pick).

## 2026-12-26 — hands on tabletop (tight seated gens + below-chin compression)
- Regenerated tight-framed seated gens p01-p04, p06, p07, p09-p12 (p05/p08 keep v1 seated): identity vs source 0.933-0.995 PASS. Backups of v1 seated gens in session /tmp only.
- Diagnosis: gens frame hands ~3.1x faceH below face centre (empty headroom above head despite "tight" prompt); cutout mask+ellipses already include hands — placement/clip range was the limiter, not the cutout.
- Fix in seat_clean_hall.py: vertical compression 0.48 below the chin for seated figures (torso hidden behind table anyway) + seated clip ext 0.62xfaceH (was 0.50). Forearms and hands now visible resting on the tabletop in finals; gen tabletop strip shows as a thin wood panel under the hands (acceptable at full-frame scale, visible seam on close crop).
- Finals verified: 1x and 2x all slots >=0.916 (dlib centre-pick).

## 2026-12-26 — p06 seated regen: bald restored
- Tight seated gen for p06 had hallucinated dark hair + serious expression (the generation prompt wrongly described "short black hair"). Regenerated from the costumed gen with explicit bald-head + teeth-smile clauses: seated emb 0.943 (was 0.933), final slot 0.938 (was 0.916).
- Lesson: never describe hair/face from memory in generation prompts — view the source/costumed image first. (p07 check next in the walkthrough: verify its bald/grey-side-hair description against the source.)

## 2026-12-26 — proportion + recognizability pass
- User: faces weakly recognisable in the hall photo, heads disproportionate to bodies. Diagnosis: below-chin compression (0.48) plus low face centres left short visible torsos, so heads loomed.
- Fix in seat_clean_hall.py: slot face_cy raised +0.30xfaceH (more chest/neck above the table edge), compression eased 0.48->0.55, seated ext 0.62->0.70. Faces keep pixel size; hands remain on the tabletop; proportions read natural in QA.
- One-step seated regens directly from source for p05 (seated emb 0.930->0.953) and p10 (0.940->0.958): single generation avoids two-step drift; gated against previous seated cosines, old files backed up then removed.
- Finals 2x after reseat: all slots >=0.941 (previously >=0.916).

## 2026-12-26 — critical priorities pass
- Re-probed UNBLOCK hosts (see models/README.md recheck): priorities 1-4 still unreachable from the sandbox; ArcFace buffalo blocked, dlib PyPI gate operative. GFPGAN/CodeFormer remain policy-blocked by design.
- Sandbox-side critical work: one-step seated regens directly from source for p06 (seated emb 0.943->0.968), p08 (0.950->0.951 plus tight framing), p11 (0.941->0.959), each gated against the previous seated cosine. p05/p10 were done the previous pass.
- Finals 2x after reseat: all slots >=0.953 (worst p08/p12); p06 final 0.967.

## 2026-12-26 — 12 chairs + order per reference photo
- Reference = original Dec-18 group photo (uploads). Left-to-right order = persons 1..12, matching current slots (verified against the photo).
- Chairs: generated dark-oak ladder-back asset (faces_input/clean_start/chair_back_asset.jpg), cut out via GrabCut intersect colour-distance (selfie segmentation inapplicable to furniture; flood-fill leaked into wood). Pasted behind every sitter in seat_clean_hall.py, occluded at the table far-edge line, luminance/warmth graded like figures, with neighbour-face exclusion ellipses: at dense centre slots a neighbour's chair initially covered the adjacent face edge (p08 final cosine fell to 0.821); exclusion restored it (0.954).
- Empty foreground near-side chairs in the bg removed: two LaMa attempts smeared or regrew chair shapes; shipped clone-patch instead (flipped table-front/floor tiling from the clean left-bottom, feathered seams) as castle_hall_clean_v2.jpg; seater prefers v2 when present. Original bg kept.
- Finals 2x: all slots >=0.952.

## 2026-12-26 — body proportions from user reference (proportions only)
- User supplied a synthetic castle-banquet draft and instructed: take only the body proportions from it, nothing else (no faces/costumes/hall/table/composition). Reference far-side figures show crown-to-tabletop ~= 2.1 head heights; ours was ~=1.6 after the previous slot raise, heads still looming.
- Fix: slot face_cy -= 0.55xfaceH for all 12 (figures raised, more gen torso visible above the table edge; chairs follow slots). Hands remain visible (clip limit grew with edge distance). No other asset taken from the reference.
- Finals re-verified after reseat (slots auto-used by verifier).

## 2026-12-26 — REVERTED proportion slot raise (user: "полный бред")
- The -0.55xfaceH slot raise (commit 1f8c304) produced a rejected result; user called it complete nonsense. Slots restored to the 4075821 values (+0.30xfaceH raise from originals, compression 0.55, ext 0.70). Do not re-apply blind slot raises; proportions feedback needs a visual A/B agreement before reseating.

## 2026-12-26 — hindrance-fix pass (user: "Исправь всё, что мешает")
- `download_models.py`: deleted the buffalo_s auto-download block (URL, fetch_buffalo, summary line). Script is LaMa-only by design; buffalo_s CDN retries were futile (curl 35) and forbidden by the access policy. Verified: run prints `[lama] present and sha256 OK`, exit 0.
- `build_masterpiece.py`: deleted the dead `person_09_full.png` mirror fallback (file was deleted 2026-12-26 as a failed ghost; preference chain now seated > costumed > restored_gen(09) > source). Reseated 1x bit-identical — no output change.
- `castle-banquet-uploads/SKILL.md`: legacy Pipeline A section rewired to a RETIRED note (it still instructed rebuilding the deleted mirror script/file — a trap for future passes).
- `models/README.md` + `castle-inpaint-refine/SKILL.md`: buffalo_s wording aligned (manual recipe only, not auto-fetched); UNBLOCK re-probe this pass: objects/raw.githubusercontent, huggingface, download.pytorch.org, storage.googleapis.com still HTTP 000/curl 35; github.com + pypi.org 200. Priorities 1-4 remain platform-side (Arena allowlist, user-side) — not fixable in-repo.
- `__pycache__` swept from disk (gitignored; regenerated by imports).

## 2026-12-26 — tool additions assessed/added (user: critically-needed tools?)
- ArcFace verifier (LResNet100E-IR-int8 via onnx/models): CRITICALLY needed in principle (dlib weakest at 75px far seats), route verified (LFS oid sha256 c625ca68..., 65,764,892 B) but FETCH BLOCKED (cdn-lfs/objects HTTP 000). Recipe + one-command fetch recorded in models/README.md; integrate only after sha256==oid + threshold calibration on known pairs. Untrusted hobby mirrors rejected (provenance).
- YuNet detector: same LFS/release block (opencv_zoo) — not addable now; Haar+MediaPipe ROI centre-pick remains operative.
- Guided-filter alpha refinement ADDED to face_tools.guided_alpha (pure cv2, no new deps): benchmarked p01 spill 64.9->51.4 / halo 0.024->0.013, p12 55.2->51.4 / 0.090->0.090; visual A/B clean. Optional step, NOT seater default pending user visual approval.
- SAM / BiRefNet matting nets, SR (ESRGAN/CodeFormer/GFPGAN): weights on blocked hosts and/or policy-blocked (hallucinated detail) — not added.

## 2026-12-26 — classroom-photo proportions transferred (user instruction)
- User supplied the framed classroom group photo (`pir_card.png`, "Наш средневековый пир") and asked to measure head->table distance per person there and transfer to the castle seats.
- Method: MediaPipe FACE_OVAL crown/chin per head (Haar boxes + mesh_roi); tableY = tabletop surface at torso depth (elbow/forearm level) picked from grid tiles. R = (tableY-crown)/headH: p01 1.70, p02 2.13, p03 2.20, p04 2.06, p05 1.59, p06 2.18, p07 2.30, p08 2.33, p09 2.36 (interpolated: face occluded behind p08/p10, no reliable mesh), p10 2.39, p11 2.31, p12 2.57. Mean 2.16 (castle was uniform ~1.60).
- Disambiguation on the right side: Haar (1317,663) is the blue-Adidas man (p11, oval cx1363 crown669 headH72), NOT the long-blonde p10; p10 oval from targeted probe cx1335 crown599 headH57. Cup false-positive at (1066,655) excluded.
- Caveats: p05 face partly hidden behind p04 (headH 48px, R unreliable) — his castle seat consequently sits lower than neighbours (visible dip at centre). Side-view tabletop picks carry ~±0.2-0.3 headH uncertainty.
- Applied: slot face_cy recomputed per seat as edge(cx) - R*faceH + faceH/2 (shifts -2..-117px). Hands now engage the tabletop edge for most seats; the gen tabletop strip seam under centre hands is more exposed (known residual). Finals 2x identity re-verified: all slots >=0.933 PASS (p11 lowest).

## 2026-12-26 — critical priorities continuation: p05 interp, guided_alpha wired, grey-slab hypothesis rejected
- UNBLOCK re-probe: hosts 1-4 still HTTP 000; github/pypi 200. Platform-side, unchanged.
- p05 classroom R (1.59) unreliable (face occluded behind p04, headH 48px): replaced by neighbour interpolation R=2.12 (p04 2.06 / p06 2.18), slot cy 660->618. Fixes the centre-row dip.
- Grey-slab hypothesis TESTED AND REJECTED: holes in pre-fill selfie masks are tiny (p01: 82px; p06: none; p07: 1215/983px max) so fill_holes is not the cause; bg-distance metric inside masks was dominated by genuine skin/cream-garment tones (mask silhouettes vs magenta clean). Flat grey areas behind shoulders in finals are the pasted chair backs + graded hall wall, not leaked gen backgrounds. fill_holes left unchanged.
- guided_alpha wired into seat_clean_hall.py after the sigma-1.4 blur (r=6*OUT_SCALE, eps=2e-3). Finals reseated + identity re-verified.

## 2026-12-26 — proportion-to-surroundings fix (user: heads/torsos disproportionate to surrounding objects)
- Measured: source seated gens torsoMax/faceH 2.69-3.62 (yawning forearms+chair) vs pasted chair width 2.1*faceH -> torsos ~50% wider than their chairs; centre slot spacing ~1.1*faceH vs chair 2.1*faceH -> chairs overlapped ~2x (posts/spikes behind heads).
- Fix (A/B'd on 1x, committed): (1) all slot faceH x0.85 with cy recomputed to preserve classroom R in head units; (2) chair width capped at 1.25x nearest-neighbour slot spacing; (3) horizontal torso taper below chin, max 12% at the table line (faces untouched, same remap as vertical compression).
- Result: figures sit inside furniture scale (goblets/plates/candelabra ratios coherent), less head-looming. Finals 2x identity all >=0.953 PASS (p11 recovered 0.934->0.960, confirming the dip was verifier centre-pick noise, not image degradation).
- Residuals unchanged: gen tabletop strip seam at centre hands; p05/p09 interpolated R; faces smaller at 1x (far pair 64px) — compensated at 2x (128px+).

## 2026-12-26 — critical priorities continuation #2: strip ext 0.45; skin-trim rejected
- UNBLOCK re-probe: objects/raw.githubusercontent, huggingface, cdn-lfs, download.pytorch.org, storage.googleapis.com still HTTP 000; github.com/pypi.org 200. Platform-side, unchanged (3rd recheck today).
- Gen-tabletop strip under centre hands: skin-colour mask trim (YCrCb) TESTED AND REJECTED — gen table wood falls inside the classic skin range even at Y>=120 (hand_bottom read 0.95-1.00H, false positives on wood highlights). Do not retry colour-based hand/strip separation on these gens.
- Adopted instead: seated clip ext 0.70 -> 0.45 (seater). A/B centre+right crops: fingertips intact on all checked seats (p03,p04,p10,p11,p12), strip below hands visibly thinner. Finals reseated 1x+2x.

## 2026-12-26 — bodies fitted to heads (per-person torso taper)
- User: "Подгони тела под головы". Measured gen shoulder ratios (mask width at chin+0.35*faceH / faceH): 1.74-2.88 across seats; classroom frontal median (p06/p07/p08, facing camera) 2.06-2.21. Side-profile classroom ratios (2.44-3.20) rejected as inflated by torso depth/neighbour overlap.
- Fix: replaced the uniform 12% below-chin taper with per-person horizontal factors targeting shoulder ratio 2.15 for every seat (factors 0.75-1.15 clamped, ramped from the chin over source depth 0.35*faceH; faces untouched). Left-row bodies widened (were too narrow for their heads), p06/p11 narrowed (were too broad).
- A/B 1x: no neck seams, hands stay on the tabletop; finals 2x identity re-verified (faces untouched by construction).

## 2026-12-26 — real front-seated proportions (user: "возвышаются над столом по грудь")
- Diagnosis: classroom per-seat R came from side-view tabletop picks for the left/right rows; transferred to front-view far-edge occlusion it left side-row seats cut at the upper chest (edge only 0.7*faceH below chin for p01). Vertical compression 0.55 further squashed the visible torso segment.
- Fix: uniform anatomical front-seated R=2.60 (crown->far-edge, in oval faceH units; ~2.2 true heads... crown above tabletop ~61cm at standard table/seat heights) for all seats + below-chin compression eased 0.55->0.75 so the visible torso stretches naturally. Hands land ~0.1*faceH past the edge (within ext 0.45 clip) — verified on A/B 1x, fingertips intact.
- Supersedes per-seat classroom R (kept in git history + this log). Finals 2x identity re-verified.

## 2026-12-26 — receding-hall (classroom layout) experiment, PENDING APPROVAL
- Generated candidates 1-2 REJECTED: perspective ratio ~3.7x near-to-far
  chair paint (far heads would be ~16px in-gen, unreadable/ungateable).
  Gen 3 (telephoto-compressed, ratio ~2.3) adopted as candidate
  faces_input/clean_start/castle_hall_clean_v3.jpg.
- Experimental skills/.../scripts/seat_receding_hall.py (NOT pipeline):
  three table-edge lines (L/R/F) with signed-distance alpha clip, side
  seats get below-chin horizontal compression 0.62 + shear toward the
  table (hands land on tabletop), gen-tabletop-strip cutoff at
  chin+2.0*faceH, ext 0.30 side / 0.45 far-end. Faces never warped.
- Preview faces_output/masterpiece_hall_receding_preview.jpg viewed:
  classroom order/depth reads correctly (left row recedes, far pair
  centre, right row advances); fingertips intact p03/p04. Known defects:
  torsos are sheared frontal busts (no true 3/4 side-profile gens yet),
  strip remnant under p01 hands, p05 partially occluded by p04, surplus
  bg chairs between seats. NO identity gate run (verifier slots are the
  frontal SLOTS); far heads ~67px at 1x.
- Shipped final UNCHANGED (frontal v2, R=2.60). Adoption needs user
  approval + slot-aware identity gate + side-profile generations.

## 2026-12-26 — receding layout ADOPTED as shipped final (user "Да")
- Side gens person_NN_side_gen.jpg (p01-p05 facing right, p08-p12 facing
  left; torso profile to table, head to camera): source-vs-side dlib
  worst 0.945 (p05), all 10 >=0.945 PASS. Montage viewed: poses correct
  except p04 (frontal torso) and p09 (mostly frontal) — regeneration
  attempted but blocked by the 10-images/turn cap; seater WARP overrides
  (p04 k0.58/shear1.1, p09 k0.72/shear0.7) simulate profile meanwhile.
  Deferred polish: regen p04/p09 next turn with strict-profile prompts.
- bust_cutout gained side_dir mode (default frontal path unchanged);
  identity_embeddings gained --receding slots + --side-gens gate.
- seat_receding_hall.py rewritten as the operative seater (1792x1008
  slots x1.4 of gen coords, OUT_SCALE, luminance grade + warmth,
  guided alpha, strip cutoff, ext 0.30/0.45). Finals 1x+2x rebuilt on
  castle_hall_clean_v3.jpg; preview file removed (superseded).
  Final 2x identity (--receding): all >=0.941 PASS (worst p12).
- Known retained defects: p01 hands overlap p02 sleeve; p11 grey strip
  remnant under left hand; surplus bg chairs read as hall furniture
  (LaMa chair cleanup skipped — risk/smudge > benefit at this scale);
  p02 far hand slightly raised. seat_clean_hall.py superseded (history).

## 2026-12-26 — p09 (9th from left, reddish-blonde woman) crop refined
- Found: person_09_side_gen hair was wrong (dark bob, no fringe) vs the
  source/restored+seated gens (straight strawberry-blonde bob with fringe).
  Identity cosine still passed (0.976) — hair colour is not gated by dlib.
- Regenerated from person_09_seated_gen (correct hair ref) with strict
  profile pose: strawberry-blonde bob + fringe restored, torso profile
  left, hands on table. Gate vs source baseline: 0.981, geo flags none.
- Removed seat WARP override for p09 (true profile now uses defaults);
  p04 override remains (regen still deferred). Finals 1x+2x rebuilt;
  2x final_emb re-verified (see commit run).

## 2026-12-26 — critical pass #4: p04 true-profile regen + hand fixes
- p04 side gen regenerated from seated gen (strict profile): torso
  turned right, head to camera, both hands on table. Gate vs source
  0.953 (ear/fw geo flags, minor). WARP override for p04 removed.
- p01: slot cx 301->291, WARP (0.92,0.12) — hands no longer reach
  across p02's sleeve (verified on crop).
- p11: STRIP_CUT 2.0->1.80 (per-person dict added); fingertips intact
  on crop; small grey sleeve-cut remnant at the edge line retained
  (documented minor defect). Finals 1x+2x rebuilt, 2x gate re-run.
- Hosts re-probed (5th time): UNBLOCK 1-4 still HTTP 000; github/pypi 200.

## 2026-12-26 — critical pass #5: p02/p11 hand regens + dead seater removed
- p02 side gen regenerated (both hands flat ON table; far hand no
  longer hovering): gate vs source 0.982, geo clean. Verified on crop.
- p11 side gen regenerated (horizontal forearms, thin strip): gate
  0.929 vs source (was 0.947 but with wide strip + sleeve remnant);
  crop shows both hands flat on the tabletop, remnant gone. Kept.
- seat_clean_hall.py (superseded frontal seater) DELETED; identity
  verifier --final now defaults to receding SLOTS (--receding flag
  retained as accepted no-op); SKILL/README/build_masterpiece/
  face_tools references truth-updated. Git history preserves the file.
- Hosts re-probed (6th time): UNBLOCK 1-4 still HTTP 000; github/pypi 200.

## 2026-12-26 — recognizability maximisation pass (all crops)
- Baseline finals 2x (worst-first): p12 .941, p11 .942, p08 .948,
  p05 .949; source-vs-side: p11 .929, p05 .945, p08 .946, p12 .948.
- Face-grade protection experiment (skip lumF/warmth on face oval):
  final_embs moved +-0.003 (verifier noise), no seam visible ->
  REVERTED (measured neutral; LOCK IN grade kept).
- Dual-reference regens (source crop + seated gen), keep-if-better:
  p11 KEPT (face now fully frontal; source .929=, final .942->.935
  dlib noise, human-frontal wins), p12 KEPT (source .948->.952,
  final .941->.948), p05 KEPT (source .945->.948, final .949->.950),
  p08 REJECTED (source .946->.941, reverted to previous gen).
- Final 2x after pass: worst p11 .935, all others >=.948; faces in
  final are 134-218px from ~850-930px gens (near 1:1, no softening
  lever left in-repo; ArcFace remains the external upgrade path).

## 2026-12-26 — recognizability pass #2: remaining crops attempted, all rejected
- Dual-ref (source+seated) regens for the remaining seats, gate vs source:
  p04 .946 (prev .953, profile weaker), p10 .956 (prev .962),
  p06 .956 (prev seated .968), p07 .947 (prev .961),
  p01 .966 (prev .973), p03 .974 (prev .973 but frontal torso in dual).
  ALL REJECTED by keep-if-better; previous gens restored (p06/p07
  dual side files deleted - far pair keeps seated gens).
- Conclusion: dual-ref does not beat the seated-ref chain (kept wins
  last pass: p05/p12 +0.003/+0.004 were noise-level). Current finals
  stand: all 12 final_emb >=0.935 on 2x, source gates .929-.999.
  p02 (.982) and p09 (.981) seated-ref regens already at ceiling -
  not attempted. No further in-repo recognizability lever remains;
  next level is ArcFace (UNBLOCK hosts) or better source crops.

## 2026-12-26 — reference-photo seating adopted (4-4-4)
- User supplied a synthetic castle-banquet photo and instructed to take
  its seating as the example. Measured (Haar + visual): 13 heads -
  left side 4 receding, far row 5 across, right side 4; foreground pair
  large and cropped by the frame; far heads high (cy ~0.45H) and wide.
  Per standing synthetic-draft policy: only the seating/proportions
  taken - our faces, costumes, hall and table unchanged.
- Adapted to our 12 as 4-4-4 (left p01-p04, far p05-p08 frontal from
  seated gens, right p09-p12), slots fitted to the v3 table edges/
  chairs; foreground faceH 109->142 pushed toward frame edges.
  A/B preview viewed (current 5-2-5 vs reference-style 4-4-4) and
  adopted same turn per user instruction.
- Finals 1x+2x rebuilt; 2x gate all >=0.933 PASS (p05 .955, p08 .955
  as far-row frontal; worst p11 .933). Previous 5-2-5 slots in git
  history (commit 9b3e341) for revert.

## 2026-12-26 — frontal scheme per reference photo; side crops deleted (user instruction)
- User: no new crops; delete the just-created ones; seat per the
  attached reference photo scheme. Deleted all 10 person_NN_side_gen.jpg
  (profile crops created for the receding adoption + refreshes; git
  history preserves them). No new generations made this pass.
- Seating: 4-4-4 slots from the reference adoption kept (left p01-p04,
  far p05-p08, right p09-p12, big foreground pair), but ALL seats now
  use the frontal person_NN_seated_gen.jpg busts facing the camera as in
  the reference; side seats compress (0.78) + shear toward the table
  below the chin (A/B vs 0.62 viewed, 0.78 kept) so hands land on the
  tabletop. bust_cutout side mode falls back to seated gens.
- Finals 1x+2x rebuilt; 2x identity all >=0.954 PASS (worst p04/p12),
  better than the profile version (worst .933) - frontal detector
  prefers the frontal gens. Known minor: p11 forearm slab at bottom
  right of his seat; p01 hand rests at chair-seat/table corner.

## 2026-12-26 — audit fixes: far-row hands + FG/p11 (no new crops)
- Far row (marker 5): cy raised 24px (580/584->556/560; crown->edge
  ~1.5->1.87 faceH) and clip ext 0.45->0.90 faceH. Crop verified: all
  four far seats now show hands flat on the far tabletop (p05/p06/p07/p08).
- FG pair (markers 1/8/2): slots inward +20-33px total, WARP overrides
  (0.85 torso, shear cap 1.15) accepted into seater. Hands still land
  on the bg chair-seat plank west of the table near corner: geometric
  limit of bg v3 (near corner at x=525/1792; FG hands reach ~x400).
  Documented limitation, needs a bg whose table extends to FG seats.
- p11 (marker 7): EXT_OV 0.18 + strip 1.80: slab reduced, both hands
  verified flat on table in crop. Markers 3/4 (mid-side hand overlaps
  at plates/goblet) retained as minor (bg dish overlap, not clipping).
- Finals rebuilt; gate re-run (worst in commit output).

## 2026-12-26 — naturalness pass (no new crops)
- Contact shadows: soft rotated ellipse (1.15 x 0.20 faceH, blur
  0.16 faceH, strength 0.24) at each seat's table-edge point, applied
  to canvas before the figure composite.
- Depth cue: far row (p05-p08) figure-only blur sigma 0.55*OUT_SCALE
  with face-oval protection (dilated+feathered mask restored sharp).
- Strip seam: gen-tabletop strip cutoff now only for FG pair + p11
  (STRIP_CUT); mid-side seats clip diagonally by the edge line so the
  seam follows the table edge instead of a horizontal cut.
- Unifying film grain sigma 3.0 (seeded) over the final composite.
- Gate after pass: 2x finals all >=0.939 (p11 worst; others >=0.953),
  i.e. no recognizability loss vs pre-pass worst 0.954 (within noise).
  Remaining naturalness ceiling is bg v3 geometry (audit markers
  1/8/9): FG hands on chair seats + empty foreground tabletop.

## 2026-12-26 — artifact-audit fix: FG diagonal contour (no new crops)
- Audit on cff4026 flagged a ruler-straight diagonal slicing the FG
  pair (p01/p12) torsos/forearms against open floor. Root cause was
  NOT the edge-line clip (disabling it changed zero pixels — verified
  by diff) but the linear below-chin shear warp: constant-rate shear
  straightens the outer upper-arm contour into a straight diagonal.
- Fix: quadratic-ease shear for the FG pair only
  (shift = cap * clip(depth/(3*faceH))^2): upper-arm contour keeps its
  natural curve, bending concentrates at forearm depth; hands stay on
  their planks (crop-verified at 1x A/B and native 2x).
- Also in this pass: STRIP_CUT FG 2.0 -> 2.15 (strip ends just below
  the plank edge), far-row figure blur 0.55 -> 0.40 * OUT_SCALE
  (sharpness step at the p06/p07 boundary reduced; faces protected).
- Rejected this pass: FG slots inward +30px (covered p02/p11 faces);
  disabling the edge-line clip for FG (pixel-identical no-op).
- Gate after pass: worst source-vs-costumed 0.944 PASS; 2x finals
  p01 .977 ... p11 .939 (worst) ... p12 .955 — no recognizability loss.
- Remaining known limits unchanged: FG hands rest on the gen-strip
  plank / bg chair-seat zone west of the bg-v3 table corner
  (markers 1/8) and the empty near tabletop centre (marker 9) both
  need a background whose table extends to the FG seats.

## 2026-12-26 — turned busts adopted for all side seats (user lifted crop ban)
- User lifted the no-new-crops ban ("Снимаю запрет...") and then
  directed: refine the seating. Test pair p01/p12 first (A/B shown,
  improved), then the remaining side seats p02,p03,p04,p09,p10,p11.
- Generation recipe that worked: dual reference (own frontal seated
  gen for identity/costume + p01 turned gen for pose), torso ~45deg
  toward table centre, head to camera, near forearm diagonal on the
  tabletop, hands inside frame. p04/p09 needed a strengthened
  single-ref retry (first attempts stayed frontal); p12 needed a
  dual-ref retry (first attempt too frontal, hand at frame edge).
- Gate source<->turned: p01 .972, p02 .985, p03 .976, p04 .956,
  p09 .988, p10 .953, p11 .942, p12 .952 (all PASS; p10 -0.009 vs
  seated, within noise; geometry flags flip with head turn, gate on
  cosines). Adopted files are person_NN_side_gen.jpg (p01,p02,p03,
  p04,p09,p10,p11,p12); rejected first attempts deleted.
- Seater unchanged (existing warp on turned busts previewed OK);
  far row p05-p08 keeps frontal seated gens (original: across-table
  sitters face camera). Finals rebuilt 1x+2x; 2x final gate: all
  final_emb >= 0.946 (p11 worst), source worst 0.944 PASS.
- BG candidate v4 (castle_hall_candidate_v4.jpg, table spans the
  full bottom width) NOT adopted: stronger perspective than v3,
  needs slot re-measure + approval preview. FG hands on gen-strip
  plank / bg chair zone (markers 1/8) and empty near tabletop
  (marker 9) remain bg-v3 limits.

## 2026-12-26 — naturalness-audit fixes (user: "fix what you listed")
Audit of 54d7ff3 at 100% found 8 defects; user authorized fixing all.
- BG candidate v4 (table edge-to-edge) PREVIEWED with re-measured
  slots (far edge y545, ladder to fh53) and REJECTED: its edge lines
  amputate side torsos diagonally and the bare tabletop fills half
  the frame — worse than v3. Candidate file kept uncommitted.
- Defects 1/3 (floating light-oak gen-strip patches, FG planks):
  STRIP_CUT extended to ALL side seats just below gen hands
  (1.95 mids, 1.98 FG, 1.88 p11) + strip darkened toward hall-table
  tone (gradient from chin+1.50fh, max -38%). Mid-seat patches gone
  at 100% (hands now lie on the dark bg tabletop); FG plank thinner
  and shadowed but still over the bg chair zone (v3 geometry limit).
- Defect 2 (diagonal shadow wedge on p12 plank): reduced with the
  strip cut/darkening; faint remnant in the gen strip shading.
- Defect 6 (far halos + studio-bright faces): far-row alpha steepened
  (x1.3-0.15) before compositing; luminance grade strengthened
  (exp 0.32->0.42, clip 0.80) and warmth B x0.86 / R x1.09.
- Defects 4/5/7 (no FG laps/chairs, empty near tabletop, mechanical
  symmetry): residual by construction — v3 table ends at x525/1267
  and the seat ladder is the user-chosen reference scheme; v4 was
  the candidate cure and failed preview (above).
- Gate after pass (2x): all final_emb >= 0.947 (p11 worst), source
  worst 0.944 PASS — no recognizability loss from grade/darken.

## 2026-12-26 — p03 recognizability maximised (user request)
- Diagnosis: adopted side gen had head turned ~30deg (3/4 face,
  sideways gaze) on the turned torso; seated gen head was near-frontal.
- Two candidates generated: gen2 dual-ref (seated head + side torso)
  stayed 3/4-headed (source emb .978, no visual gain, rejected);
  gen3 single-ref head rotation to full frontal (source emb .971 vs
  current side .976 — within dlib noise band).
- Preview A/B in seat at 2x: gen3 face fully frontal, instantly
  readable, torso/costume unchanged — adopted as person_03_side_gen.
- Final gate with gen3: p03 final_emb .973 (was .981; all seats
  still >=0.947 by earlier full run, source worst .944 PASS).
  Trade-off accepted per user goal (human recognizability):
  -0.008 dlib for a fully frontal face. Previous side gen remains
  in git history (54d7ff3) if reverting is preferred.

## 2026-12-26 — p03 build corrected (rounder cheeks, fuller figure)
- User correction: in the real photo woman 3 has somewhat rounder
  cheeks and is herself a bit fuller; the gens had slimmed her
  (narrower, more angular jaw, slimmer torso).
- Fix from the adopted frontal-head side gen: fuller cheeks/jaw/
  chin, fuller neck, modestly fuller torso — head frontal and torso
  turn locked. First attempt lost the torso turn (rejected, deleted);
  second attempt kept the turn and the build change (adopted as
  person_03_side_gen.jpg).
- Gate: source<->gen .968 (was .971, noise-level), final p03 .970
  (was .973). In-seat A/B at 2x verified: fuller cheeks/shoulders,
  frontal face and turned torso preserved.

## 2026-12-26 — background v6 adopted (near table end widened); max-face candidates rejected
- User lifted the background-change ban. Text-only BG gens (v5a/v5b)
  ignored telephoto prompts (wide-angle, edge-to-edge near table) —
  rejected/deleted. Minimal edit of the working v3 worked: widened
  only the near table end (~18% side margins; walls/fireplace kept).
  Strong widen (v6b) added side chair rows + edge-to-edge table —
  rejected/deleted. Adopted as castle_hall_clean_v6.jpg; seater
  LINES/EXT_OV re-measured on the 1792-grid (near (415,875)/(1377,875),
  far y=645 x715-1077); SLOTS unchanged. FG hands now land on the true
  tabletop corners; STRIP_CUT tightened for p09/p10/p12 by measured
  hand depths (1.85/1.82/1.78). Residual: a thin pale gen-tabletop
  strip remains under p01/p02 hands at 100% (cutting higher would
  amputate fingers).
- Gate on rebuilt 2x: all final_emb >= 0.947, source worst 0.944 PASS
  — the BG swap costs no identity.
- Max-recognizability face candidates (user-directed prism) all
  rejected keep-if-better: p05 dual-ref parity .954 vs .953 with no
  visual gain; p11 fuller-face edits .916/.919 vs current .942 and
  both lost the torso turn; p12 fuller-beard edits .944/.948 vs .952
  with the beard overgrown past the source. Existing gens kept.

## 2026-12-26 — source-based busts adopted for p11/p12 (other lever)
- Editing the adopted gens failed repeatedly (p11 .916/.919 pose
  loss; p12 .944/.948 beard overgrown). New lever: generate the
  turned bust directly FROM the source photo with pose locked
  (head fully frontal, torso 3/4 toward frame left, costume of the
  adopted gen described in the prompt).
- Gate source<->gen: p11 .949 (was .942), p12 .971 (was .952) —
  both pass keep-if-better with pose verified visually. p12 beard
  finally matches the source (moderate white-grey goatee).
- In-seat: the wider p12 bust covered half of p11's face at the old
  slot; p12 moved OUTWARD cx 1492->1522 (historical inward FG shifts
  remain banned) — A/B preview confirmed p11 fully clear, p12 fist
  still on the table corner.
- Final gate 2x: p11 final_emb .952 (was .948), p12 .969 (was .947);
  all seats >= .952, source worst .944 PASS.

## 2026-12-26 — decompression: neighbour-covered faces fixed (user: chaos)
- User flagged chaos on the final: p09's face was ~half hidden
  behind p10's hair, p04 clipped by p03, p11's jaw/cheek behind
  p12's fur collar; the right row was compressed toward the centre
  relative to the left (asymmetric staircase).
- Fix, A/B-previewed in two passes: p02 375->389, p04 572->598;
  right row re-spread toward the mirror of the left (p09 1152->1194,
  p10 1252->1307, p11 1372->1382, p12 1522->1544); p12 below-chin
  compression k 0.85->0.74 so the fur collar clears p11's jaw.
  Faces remain untouched by the warp (project invariant kept);
  slot moves verified visually per pass.
- Result: every face >=~90% visible, rows read as even descending
  staircases. Gate 2x: all final_emb >= 0.951 (p02 .986, p09 .987
  up; p10 .951 within noise), source worst 0.944 PASS.

## 2026-12-26 — final polish prompt; tabletop dressed via harvest blend
- User asked for a maximally effective refinement prompt. Written
  and saved: references/final-polish-prompt.md (identity lock +
  enumerated environment fixes + framing lock; patch variant too).
- Master prompt applied to the 1x composite: tabletop dressed and
  FG corner strips removed visually, BUT faces drifted at the gate
  (p05 -.029, p03/p06/p08 -.020, p09 -.017 vs seater final; the
  prompt's own far-end-softening clause contributed) and output is
  only 1365x768. Full-frame candidate REJECTED as a final.
- Harvest route instead: only the faceless dressed-tabletop centre
  of the polish edit is blended into both seater finals
  (polish_tabletop.py; feathered polygon hugging below the hands,
  grain-matched). Seams verified at 100% (props intact, no hand
  ghosting; right plate edge feathers into the table — acceptable).
- Gate after blend: unchanged within noise (all final_emb >= .951,
  source worst .944 PASS) — faces pixel-identical to cb3227f.
  Residual known defects now: thin pale strips under FG hands at
  100% (corner harvest skipped: redrawn hands/seam risk), far-row
  faces still slightly bright vs fireplace (accepted audit state).

## 2026-12-26 — p01 hand check: fingertip clip ghost fixed; fusion remains
- User asked to check the back of p01's (left woman #1) right hand
  at 100% on the 2x final. Found: (1) fingertips semi-transparent —
  the table-edge line-clip fade (EXT_OV 1.2) crossed the fingers
  where the hand overhangs the table silhouette; (2) fingers fused
  at the tips into one rounded mass, thumb not discernible on the
  near edge; (3) dorsum skin smooth/waxy (minor, gen-inherited).
- The source side gen's hand is CORRECT (separated fingers, ring
  visible): fusion arises in the seating chain (gen->slot downscale
  ~0.5x at 1x + below-chin vertical compression 0.75 + remap).
  Experiments raising p01's compression to 0.85 failed (hand pushed
  into the strip-cut fade; grooves did not return) — reverted.
- Fix kept: EXT_OV p01 1.2->1.45 only (one line). Fingertips now
  opaque over the table corner; gate unchanged (p01 .971, worst
  source .944 PASS).
- Accepted residual: fused fingertips visible only at 2x 100%
  (invisible at 1x). A real fix needs a bust regen with the hand
  larger in frame — identity risk not justified for this defect.

## 2026-12-26 — polish regression caught by user audit; re-applied
- User audit vs the classroom original exposed that the shipped
  final (2fbac72) had a BARE tabletop: the p01 EXT_OV seater rebuild
  overwrote the polished finals from a50b76e (blend lived only in
  output pixels, not in the seater). Uploaded file md5 == repo file.
- Fix: re-ran polish_tabletop.py on both seater outputs; SKILL.md
  now warns that seater rebuilds must be followed by the polish.
- Same audit vs original (pairs viewed): p05 sunglasses missing
  (on his head in original, eyes half-closed; removed by earlier
  gen instruction); p04 hair changed (up/back in original, loose
  curls in castle); p09 is a reconstruction from a ~70%-hidden blurry
  source crop (assignment verified in full original: fringe+bob
  sliver between p08 and p10); p12 beard still neater/shorter than
  the original's fuller goatee. All other faces match the original.

## 2026-12-26 — three synthetic-draft ideas transferred to canon
- Sources: user-supplied experimental draft (1344x768, watermarked,
  faces ungated) mined for IDEAS only; its pixels never enter canon.
- Brightness: BG v7 = v6 gamma 0.92 + shadow lift, AB-adopted
  (hall readably airier, faces unwashed).
- Chairs: BG-edit candidate REJECTED (generator drifted the table
  geometry, invalidating LINES, and added throne chairs in the
  fireplace). Asset route instead: chair-back generations raw1
  (rejected: vignette+shadow halo survives colour keying; deleted
  from tip, SHA link in history) and raw2 (flat bg lum 229-231,
  adopted). make_chair_cutout.py cuts it (border-plane bg fit);
  seater draws it before p02/p11 at the FG corners, grade 0.72.
- Place settings: polish_settings_source generated from the polished
  final; polish_settings.py harvests plates/goblets with a
  trapezoid-minus-hands mask (v3 excludes the source's shifted
  right-lobe table apron). Hands/faces pixel-identical.
- Canonical pipeline is now: seat_receding_hall.py ->
  polish_tabletop.py -> polish_settings.py (rebuilds must re-run
  both polishes; see SKILL.md warning).
- Gate 2x after integration: all final_emb >= .952, source worst
  .944 PASS — no identity cost from BG/chairs/settings.

## 2026-12-26 — deep audit of assistant's own "what blocks natural seating" message
- Full report: faces_output/audit_message_2026-12-26.md.
- METHOD ERROR: whole-crop Laplacian variance was presented as face sharpness
  (p01=36 inflated by scarf texture; p06/p07/p12 deflated by smooth walls).
  Face-ROI normalized (inner FACE_OVAL @128): sources 2.5..20.7 vs generated
  faces 167..403. Ranking changes: p07/p12 are 2nd/3rd sharpest source faces.
  "Sources are soft" survives; per-person numbers/ranking did not.
- CONFIRMED by measurement: crops upscaled 1.6-2.9x from native original faces
  (114-170px wide, confident dlib matches cos>=.99 for p01/02/03/11/12; BlazeFace
  found only 1 face full-frame / 5 tiled). Pixel counts suffice for final sizes
  (crop faceH 221-487 > slot faceH 67-142 @1x): bottleneck is EFFECTIVE detail,
  and generation INVENTS sharpness (10-30x), it does not recover it.
- WRONG MECHANISM in message: seater warp/shear is below-chin only, face pixels
  untouched; the historical shear artifact was the torso contour, not the face.
  Real direct-crop obstacle = pose/gaze/hands, not warp distortion.
- "Seater places any bust" overstated: bust_cutout raw-crop fallback exists but
  STRIP_CUT/EXT_OV/WARP are tuned per current gens. ALSO: seater docstring is
  STALE (claims side gens deleted, k=0.62, ext 0.30/0.45; code: side gens,
  k=0.78, EXT_OV 0.9/1.45/1.2) — fix docstring opportunistically.
- OMISSION: identity gate SRC[2,3,9] are restored_gen reconstructions, so
  p09's .988 gate is self-consistency with a reconstruction (circular), not
  recognizability vs the real person. dlib also weakest at far ~67-75px seats.
- ArcFace HTTP 000 re-probed live (hf/cdn-lfs 000; github/pypi 200): blocker is
  sandbox egress + LFS CDN + provenance refusal of mirrors + pending sha256/
  calibration — not intrinsic. GFPGAN/CodeFormer policy claim untested this
  session (repo record only).
- Visual claims p04/p05/p03 confirmed; p02 "talking" unverifiable inference;
  p09 "~70%" false precision; neighbours present in 10/12 crops, not 5.
- Overpromises corrected: one sharp frontal photo would NOT remove pose/
  costume/hands synthesis; far-row direct-crop A/B understated (p05 keeps its
  half-closed eyes/tilt; valid mainly p06-p08). Far face size 67px is the
  user-approved receding-hall composition choice, not physics.
- Original photo actual size 4032x3024 landscape (records saying 3024x4032
  have W/H swapped).

## 2026-12-26 — audit follow-up fixes (per user review)
- Arithmetic corrected: neighbours intrude in 9/12 source crops (p01 edge
  torso/head, p02, p03, p04 face sliver right, p05, p08, p09, p10, p11 top;
  clean only p06/p07/p12). Audit report had written "10 of 12" with the same
  clean list — 12-3=9. Fixed in faces_output/audit_message_2026-12-26.md.
- Circular gate now an explicit flag: identity_embeddings.py marks
  p02/p03/p09 lines "[CIRCULAR src=restored_gen]", prints worst-vs-RAW and
  worst-vs-RESTORED separately, and gained --raw-src (raw person_NN.png for
  all; p09 raw embed may fail — occluded). Default behaviour unchanged.
  Verified by rerun: default numbers unchanged (side worst .949 p11;
  final2x all >=.952). --raw-src side-gens: p02 .979, p03 .953 (both
  PASS vs true raw crops — restorations were not hiding drift there),
  p09 emb=None/MESH_FAIL: the raw p09 crop cannot be meshed at all, so
  p09 identity is unverifiable against the real person with current
  inputs (flagged, not fixable in-repo).
- seat_receding_hall.py docstring synced with code (side gens present,
  k=0.78 + WARP overrides, linear/quad shear caps, STRIP_CUT, EXT_OV
  1.45/0.9/1.2, chair backs drawn by seater, mandatory polish cascade).
  No logic/constants changed.
- ArcFace blockers kept separate: (1) network egress (hf/cdn-lfs 000 in
  sandbox; github/pypi reachable), (2) provenance refusal of hobby mirrors
  + pending sha256 verification and threshold calibration. Neither is
  "intrinsic impossibility".
- Standing clarification (user): watermarked synthetic previews are
  non-canonical drafts and never substitute the dlib gates (.949/.971
  per-seat source gates, >=.952 final). Frozen canon untouched by these
  fixes (scripts/report/defect-log only).

## 2026-12-26 — far-row grade A/B (variant 1, one factor, preview only)
- Failure signal defined BEFORE running: PRIMARY = skin overexposure,
  operationalized as peer spread of eroded face-oval median luminance
  (p05-p08), accept <=1.20. GUARDRAILS: fireplace hood contrast change
  <=5%; identity gate drop <=0.005 for p05-p08. Skin/hood ratio REJECTED
  as metric: hood medians 10..46 (dark carving) -> ratios 2.1..9.3 unstable.
- Baseline measured on current 2x final: oval medians p05=147, p06=96,
  p07=100, p08=87 (spread 1.69). Correction to the task framing: p06 is
  NOT median-overexposed (96; his issue is a local forehead specular on
  the bald head — highlight rolloff, a different factor, untouched here).
  The "studio-bright" residual localizes to p05 (1.6x peer median),
  because the seater grade statistic is whole-figure luminance.
- Candidate (scripts/fargrade_ab.py): per-figure factor
  clip(peer_median/oval,0.68,1.0) in feathered head ellipses only:
  p05 x0.68, p06 x1.0, p07 x0.98, p08 x1.0. No warmth, no regen, no
  global grade. Post: p05=100, p06=96, p07=98, p08=86; spread 1.16 PASS.
  Hood contrast: p05 +1.4%, p06 0%, p07 +2.8%, p08 0% PASS (<=5%).
  Gate on candidate: p05 .955->.953, p06 .972->.972, p07 .954->.953,
  p08 .953->.956 PASS (drop <=0.005).
- Honest caveats: (1) the "far-row grade" collapses to a p05-only head
  grade in effect; uniform-factor darkening would have been wrong
  (p06/p07 already balanced). (2) p05 complexion is darkened toward
  peers — dlib cost is .002, but skin tone is a human identity cue;
  adoption is a user decision. (3) p06 forehead specular remains.
- Preview: faces_output/preview_fargrade_AB.jpg (non-canonical).
  Canon finals untouched. Proper adoption route if approved: fix the
  seater grade statistic (face-based) rather than a post-hoc patch.

## 2026-12-26 — variant (b) clean run: face-oval grade statistic — measured, NOT adopted (backlog)
- Design run exactly as specified: seater grade statistic switched from
  whole-figure mask to shrunk (x0.85) FACE_OVAL intersection, formula and
  clip [0.80,1.02] unchanged; full rebuild (seater 1x+2x ->
  polish_tabletop -> polish_settings). Pre-registered adoption criteria:
  far-row oval spread <=1.30, gate drop <=0.01/min>=.949, clean
  face->neck transition at 100% on 2x.
- Measured: lumF hit the 0.80 lower clip for 11/12 seats (only p02 0.884):
  face-vs-BG-behind-head ratios are all below clip because the background
  behind heads is dark hall/fireplace. Far oval medians: p05 147->125,
  p06 96=, p07 100=, p08 87=; spread 1.69->1.437 FAIL (<=1.30 required).
  Side ovals also darkened: p02 134->105, p03 134->105, p12 142->117,
  p01 73->71. Gate PASS (all final_emb >=.952; worst drops p05 -.002,
  p12 -.003). Face->neck transitions clean on p05/p01 100% crops
  (uniform scalar, no spatial mask). Visual gain on far band: modest.
- VERDICT per user condition: gain below threshold -> (b) to BACKLOG,
  frozen canon restored byte-identical (md5 1x d8fc5c9f.., 2x 1b81c48b..),
  seater patch reverted. Evidence: faces_output/preview_b_facegrade_AB.jpg.
- Root-cause refinement: the aggregation bug was only half the story.
  BG-matching as the grade TARGET cannot fix peer spread (all far heads
  sit against similarly dark BG -> uniform clip). Correct future design
  ("b2"): peer-group normalization inside the seater — pre-pass oval
  medians per depth-row group (far p05-p08; side rows by seat depth),
  per-figure factor to group median clamped, applied pre-composite with
  an oval-derived feathered mask; same guardrails (spread, gate, hood
  contrast, neck transition). Post-hoc preview fargrade_ab.py already
  proved the peer target works (spread 1.16, gate PASS) but stays
  non-canonical per architecture rule. Cycle closed on (c): frozen canon
  until ArcFace egress + clean p09 source (the two architectural gates).

## 2026-12-26 — blocker order: verifier calibration FIRST, p09 second (user decision)
- ArcFace calibration harness prepared:
  skills/castle-inpaint-refine/scripts/arcface_calibrate.py — provenance
  gate (sha256 == publisher oid c625ca68..., exact size, else abort),
  MediaPipe 5-point alignment to 112x112 template, genuine pairs from RAW
  crops for 11 persons (p09 excluded: NO_PAIR, raw MESH_FAIL; calibrating
  on her restored gen would be circular — this amends the README's "12
  known pairs" to 11 raw + p09 unverifiable), 110 impostor pairs,
  separable-gap / Youden threshold output, --norm 127.5|128 fallback.
  Verified live: BLOCKED mode exit 2 with manifest (network fetch remains
  the blocker; calibration itself is now one run once weights land).
  dlib 0.85 gate stays operative until calibration passes on final faces.
- p09 blocker is NOT closable in-repo: search over available inputs is
  exhausted (single original photo; she is occluded there; raw crop fails
  meshing). Closure requires an external clean photo of her, or permanent
  acceptance of the flagged reconstruction ([CIRCULAR] gate lines).
- Accepted caveats (user, 10/10): (1) peer-median normalization in (b2)
  assumes equal oval medians within a row group — if p05 deviates due to
  source/restoration or local glare, pulling him to the group median
  trades away a skin cue; (b2) needs replicate evidence (e.g. per-gen
  oval medians in source files) before any adoption. (2) MD5 equality
  proves restored-file integrity only, not cleanliness of untracked logs/
  caches/run parameters; future rebuilds (b2 if ever) must archive a run
  manifest (command lines + stdout) alongside finals. (3) No more
  "smart patches" (brightness tuning) until the verifier is calibrated —
  tuning around incomplete biometrics is how the far-row cycle looped.

## 2026-12-26 — arcface harness manifest hardening + verification sequence
- User review (10/10) applied to arcface_calibrate.py:
  (1) Impostor accounting now explicit: 110 directed (raw_i -> gen_j)
  comparisons over C(11,2)=55 unique identity pairs. Directed pairs are
  argued non-duplicate (different image sets), but the manifest reports
  both units + per-person coverage and warns on NO_EMBED imbalance, so
  ROC/Youden cannot silently calibrate on a dropped-identity subset.
  (2) Model manifest recorded at load: opset imports + input/output
  tensor names/shapes/types (112-dimension check) — sha equality alone
  does not prove the runtime contract my --norm assumes.
  BLOCKED mode re-verified (exit 2, manifest printed).
- Agreed verification sequence when weights (or a clean p09 photo) land:
  1) manifest integrity (unique_identity_pairs, per-person coverage,
     NO_EMBED list) 2) opset/input/norm sanity (genuine separation
  exists at all) 3) ROC/Youden threshold candidate 4) cross-verifier
  agreement on FINAL faces vs dlib 0.85 (calibration pairs are raw/gen;
  finals are composited/graded — domain shift) 5) only then propose
  gate change. dlib is never disabled on calibration-set evidence alone.

## 2026-12-26 — arcface harness v3: coverage symmetry, preprocessing probe, step-4 rule
- Symmetry: genuine/impostor stats now computed ONLY on the symmetric
  subset (persons with BOTH raw and gen embeds). Manifest prints
  raw_present/gen_present/symmetric_subset/raw_only/gen_only and warns
  that comparisons cluster by identity (not independent trials). A
  one-sided NO_EMBED can no longer shift Youden J toward a "convenient"
  threshold by unbalancing the matrices.
- Preprocessing invariants are now MEASURED, not assumed: with weights
  present, a probe embeds the first genuine pairs under
  (RGB|BGR) x ((x-127.5)/127.5, (x-127.5)/128, [0,1]) and adopts the
  best-separating configuration, printing the full table. Opset/IO
  manifest retained. HONEST CAVEAT: probe path untested against real
  weights (none in sandbox; BLOCKED path re-verified exit 2) — first
  real run must inspect the probe table before trusting any threshold.
- Step-4 disagreement rule PRE-REGISTERED (user question answered):
  four-quadrant reporting vs dlib (bothPASS / bothFAIL / ArcPASS+dlibFAIL
  / ArcFAIL+dlibPASS); neither embedding is ground truth; disagreements
  arbitrated by human visual review recorded in defect-log; until a
  case is cleared in writing the CONSERVATIVE verdict governs (any FAIL
  blocks adoption of that seat); both-FAIL is a hard reject. This avoids
  inheriting dlib blind zones (far 67-75px faces) as truth while never
  letting an ArcFace PASS silently override a dlib FAIL.

## 2026-12-26 — arcface harness v4 + CI compile gate (user 10/10 review)
- Step-4 rule amended: both-FAIL is a hard reject BY DEFAULT with one
  narrow audited exception valve — corrected-crop re-embed + written
  diagnosis (geometry/domain shift at 67-75px) + human recognizability
  at 100%, recorded as an explicit EXCEPTION in defect-log. Without the
  recorded audit the reject stands. (User: a no-exception hard reject
  would be dogma, not a gate.)
- Quadrant review order pre-registered for the first real run: FIRST
  ArcFacePASS+dlibFAIL (expected weak-gate noise in the far row —
  validates ArcFace sensitivity where dlib is blind). A CLUSTER of
  ArcFaceFAIL+dlibPASS is a calibration stop-signal (probe/norm/domain
  suspect) investigated globally before per-case review. All disagreements
  block adoption until cleared; review order != unlock order.
- Symmetric-core guard: manifest prints absolute core size
  (symmetric_core n=X/11) BEFORE any threshold; if n<=6 the threshold is
  WITHHELD (exit 4) — Youden on a tiny core is noise-dominated.
- Probe hardening: probe now uses ALL genuine pairs (not first 4);
  margin best-vs-runner-up <0.02 prints PROBE_AMBIGUOUS (mandatory human
  confirmation); best genuine mean <0.35 aborts with PROBE_NO_SIGNAL
  (exit 3) before stats — the "read the probe table" step is a gate,
  not a formality. Probe path still unexercised on real weights.
- Compile-before-commit gate (after d096683 tail corruption): CI
  .github/workflows/tests.yml compile step extended to
  skills/*/scripts/*.py (previously only tools/+audit/ — skills were
  uncovered, which is how the corruption shipped); local mirror
  skills/castle-inpaint-refine/scripts/compile_check.sh must pass
  (chained with &&) before any commit touching .py files.

## 2026-12-26 — arcface harness v5: anatomical anchors, dropped-core, distribution tails, smoke gate
- both-FAIL exception valve hardened (user 10/10): the defect-log record
  MUST enumerate >=2 concrete anatomical anchors (feature+location) at
  100% crop plus corrected-crop re-embed cosines; bare "looks alike" is
  explicitly insufficient (self-suggestion risk at 67-75px).
- Manifest: dropped_from_core listed explicitly with per-person reasons
  (NO_ALIGN_RAW/GEN, NO_EMBED_RAW/GEN) before any threshold; SMALL_CORE
  withholding message includes the dropped list.
- First-artifact rule (user question answered): after the probe table,
  the next artifact inspected is the genuine/impostor DISTRIBUTIONS
  (percentiles + tail-overlap counts, now printed pre-threshold), NOT
  the step-4 quadrant cluster share — quadrants exist only on finals
  (step 4) and are uninterpretable if calibration distributions show
  collapsed/overlapping tails (preprocessing/domain suspect first).
  Quadrant review order stands: ArcPASS+dlibFAIL first; ArcFAIL+dlibPASS
  cluster = calibration stop-signal.
- compile_check.sh gained a conditional smoke gate: with deps present
  (PYTHONPATH stack) it runs arcface --help and asserts BLOCKED exit=2;
  without deps it SKIPs honestly (bare CI remains compile-only — stated
  limit, not hidden). Probe thresholds (margin .02 / mean .35) remain
  heuristics until real weights exercise them.

## 2026-12-26 — arcface harness v6: file-state reasons, probe by median, threshold determinism, CI smoke visibility
- Alignment manifest runs even in BLOCKED mode and classifies per file:
  FILE_MISSING / FILE_UNREADABLE(empty|imread) / NO_MESH / NO_IRIS /
  BAD_AFFINE / OK — a corrupt/empty crop can no longer hide inside a
  generic NO_ALIGN. Verified live: 11/11 calibration persons fully OK.
  p09 raw meshes "OK" via the loose fallback (partial/neighbour face) —
  printed as informational only, always NO_PAIR; mesh success on her
  crop must never be read as a usable pair.
- Both-FAIL exception valve hardened: the corrected crop must be a
  geometric recrop/realign of the SAME source pixels; a crop derived
  from any generative restoration (restored_gen pipeline) makes the
  valve unavailable for that seat (circularity).
- Probe selection now by MEDIAN genuine cosine over ALL genuine pairs
  (prints min/median/mean per config; mean>=0.35 can no longer be held
  up by 1-2 outliers — no-signal gate applies to the median). Margin
  <.02 = PROBE_AMBIGUOUS. Probe path still unexercised on real weights.
- THRESHOLD DETERMINISM pre-registered (user question): NO manual
  adjustment over Youden J in the harness, ever. Nonzero tail-overlap
  => threshold labelled PROVISIONAL, overlap-zone seats blocked
  conservatively; deviation requires defect-log record + validation on
  an independent second sample (step-4 finals, different domain).
  Tuning on the calibration pairs themselves is overfitting.
- CI smoke visibility: compile_check.sh now writes an explicit line to
  $GITHUB_STEP_SUMMARY (executed vs NOT executed in this runner), and
  tests.yml runs compile_check.sh as its own step (bare runner: deps
  absent => SKIP line in log + summary, BLOCKED path unverified there —
  stated, never silent).

## 2026-12-26 — weights-path corrections (user audit of the UNBLOCK message)
- Correction 1 (my simplification): git lfs pull needs BOTH
  objects.githubusercontent.com AND cdn-lfs.githubusercontent.com;
  opening one host alone still fails at the LFS stage. README UNBLOCK
  #1 amended accordingly.
- Correction 2 (my overpromise): "calibration in the same turn after a
  manual file" is CONDITIONAL — attachment limits for a 65.76 MB binary
  in this interface are unknown, and runtime deps must be present.
  Verified present now: cv2 4.10.0, mediapipe 0.10.21, onnxruntime
  1.19.2, dlib 20.0.1; onnx was MISSING -> onnx==1.16.2 installed into
  /tmp/pylibs and pinned in setup_env.sh (opset manifest now possible).
  Fallbacks if one 65 MB attachment is rejected: split parts (sha256
  after reassembly still gates integrity), or an external run whose
  output manifest is treated as EXTERNAL evidence only (labelled, not
  sandbox-verified; gate promotion still requires a sandbox re-run).
- Runtime contract pinned in harness EXPECTED_OPSET=11 /
  EXPECT_INPUT_TYPE='tensor(float)' with CONTRACT_MATCH/MISMATCH
  printed at load and abort on mismatch — a manually supplied file
  cannot silently substitute opset/input (sha gate pins bytes; the
  contract pins interpretation). Contract code unexercised until
  weights exist (BLOCKED path verified; __init__ path compile-only).
- Stop-step decision (user question): neither egress raising (platform
  allowlist, not reachable from inside) nor a local run (no weights, no
  file) is unilaterally available; preparedness is now complete
  (deps + contract + both-hosts recipe), so the harness rests at the
  BLOCKED gate by design until UNBLOCK #1 (both hosts) or a file
  delivery that fits the interface.

## 2026-12-26 — Path-2 delivery protocol pre-registered (user question)
- DECISION: if the 65.76 MB weights file does not fit the chat
  interface whole, it is delivered in PARTS in this chat (not demoted
  to external evidence): user splits with a per-part sha256 list +
  part count + total size; each part is verified on arrival, parts are
  reassembled in order, and the assembled file must pass the SAME
  provenance gate (size 65,764,892 and sha256 == publisher oid
  c625ca68...) before calibration runs. Per-part sha localizes any
  truncation/permutation to one chunk instead of failing only at the
  end; interface timeout/size limits per part remain a delivery risk
  acknowledged upfront.
- External JSON evidence (user-side run output) is ONLY the fallback
  if chunked delivery also fails: it stays labelled EXTERNAL/
  UNVERIFIED and cannot promote the gate — sandbox re-run on the
  sha-verified file is required for promotion. No silent substitution
  of external numbers for sandbox calibration.
- Reproducibility nuance (user): /tmp installs are ephemeral per
  sandbox recreation; setup_env.sh is the source of truth (onnx==1.16.2
  now pinned there). compile_check smoke now prints onnx
  present/missing explicitly so a bare environment is visible, not
  silently degraded (opset manifest prints UNVERIFIABLE when absent).
- int8 residual (user): CONTRACT_MATCH checks schema (opset/input),
  not quantization semantics; sha pins the exact publisher file, and
  onnxruntime version is now printed in the model manifest (pinned
  1.19.2 in setup_env). Probe table + genuine/impostor tails remain
  mandatory on first run regardless of contract match.
- Redirect note (user): git lfs pull redirect chains are irrelevant to
  integrity because the harness sha256+size gate runs on the downloaded
  file afterwards; a corrupted/substituted object fails there.

## 2026-12-26 — delivery hardening v7: chunk abort-cleanup, transport probe, cold-start proven
- Redirect diagnostics (user 10/10): sha256 gates integrity/provenance
  but cannot LOCALIZE a transport break. probe_weights_hosts.sh records
  per-stage status/content-type/redirects. Live run: github.com 200
  (html), LFS batch endpoint on github.com reachable (405 to HEAD),
  objects/cdn-lfs/huggingface all curl 35 (000) — break localized to
  the object-download stage, exactly what UNBLOCK #1 must open (both
  hosts). Fetch-time record = probe output + final sha gate.
- Chunk assembly (scripts/assemble_weights.sh), pre-registered before
  any part arrives: per-part sha256 via manifest, part-count
  completeness (manifest vs files), concat in manifest order, total
  size + assembled sha256 == publisher oid; ANY failure = ABORT with
  workdir removal and destination never written (atomic move only at
  the end) — assembly from an incomplete set is forbidden and stale
  tails cannot stick to the next attempt. User originals untouched.
  Abort path exercised today (dummy parts: size mismatch -> ABORT,
  workdir gone, dest absent); success path untested until real parts.
- Execution provider: harness pins CPU in code and now PRINTS
  sess.get_providers() + onnxruntime version into the model manifest.
  int8 residual acknowledged: CONTRACT_MATCH checks schema, not
  quantization semantics across runtimes — probe table + genuine/
  impostor tails remain mandatory on first run.
- Cold-start PROVEN (user point): moved /tmp/pylibs + /tmp/idpkgs
  aside, ran setup_env.sh from empty (55s, pypi reachable): cv2 4.10.0,
  mediapipe 0.10.21, onnxruntime 1.19.2, onnx 1.16.2, dlib 20.0.1 all
  import; compile_check smoke green on the fresh stack; backups
  removed. setup_env.sh is now a verified image contract for this
  session shape (/tmp remains ephemeral across sessions by design).

## 2026-12-26 — STATUS CORRECTION: canon remains FROZEN (wording error in prior message)
- Correction: an earlier status line in this session's chat wrongly said
  the canon was "unfrozen". The record is: canon FROZEN. Verified by
  md5 again at correction time: 1x d8fc5c9f2bb46727f15acc0b2894e189,
  2x 1b81c48b4a7e5d1ca9dbd3735f609d0b — unchanged since the frozen
  finals; every commit since touched only scripts/docs/reports, never
  the final images. No weights arrived, no clean p09 source arrived,
  no calibration run happened. BLOCKED (exit 2) is the штатное
  (normal) harness state until UNBLOCK #1 (both LFS hosts) or a manual
  weights delivery passes the sha gate.
- No unilateral next step exists on UNBLOCK #1 from inside the sandbox:
  egress allowlist is platform-side (objects/cdn-lfs curl 35 probed
  live). Ready sequence the moment either trigger fires: probe hosts
  -> fetch (lfs pull or chunk assembly with abort-cleanup) -> sha/size
  provenance gate -> contract assert -> probe table inspect ->
  distributions/tails -> deterministic threshold -> step-4 quadrants.
- Hardening from user audit (10/10): assemble_weights.sh gained an EXIT
  trap preserving the original exit code while removing the workdir
  (SIGKILL remains untrappable; unique mktemp dirs prevent collision
  with the next attempt; abort path re-tested after the change).
  probe_weights_hosts.sh header now states HEAD is reachability-only
  (405 on batch endpoint proves nothing about the real POST flow).
  Harness EP check strengthened: providers list must be EXACTLY
  ['CPUExecutionProvider'], else CONTRACT_MISMATCH abort (silent EP
  fallback suspect) — this EP assert, like the probe, is compile-
  verified only until real weights exercise it. Cold-start note kept:
  setup_env proven in-session (55s from empty /tmp); /tmp ephemerality
  across sessions remains by design, script is the vehicle.

## 2026-12-26 — arcface harness v8: raw run manifest always saved; latent EP-order bug fixed
- DECISION (user question answered): on EVERY with-weights run — even a
  first-try CONTRACT_MATCH — the harness now writes
  faces_output/arcface_calibration_manifest.json containing raw
  get_providers(), explicit SessionOptions graph_optimization_level
  (99=ORT_ENABLE_ALL as constructed), onnxruntime version, opsets,
  IO tensors, sha/size, full probe table, chosen cfg, symmetry/core,
  distribution stats incl tail counts, threshold kind/value, stage and
  exit code. Written on all post-provenance exit paths (probe
  no-signal, no-genuine, small-core withheld, calibrated). BLOCKED
  runs write nothing (smoke hygiene verified: no file created).
- Latent bug found by read-back during this patch: v7 EP print called
  self.sess.get_providers() BEFORE the session was constructed —
  AttributeError on first real-weights run. __init__ restructured
  (explicit SessionOptions -> session -> providers assert -> manifest);
  providers must be exactly ['CPUExecutionProvider']. Honest limit:
  get_providers() evidences session configuration/availability, not
  per-node placement of int8 ops — probe table + tails remain the
  arbiter, and the whole with-weights path is still compile-verified
  only until weights exist.
- assemble_weights.sh: opportunistic TTL sweep (>24h stale
  weights_assembly.* dirs) at start; SIGKILL orphans thus bounded.
  HEAD-probe limit restated: only a live POST/LFS exchange after
  UNBLOCK #1 proves the channel.

## 2026-12-26 — arcface harness v9: atomic run_id manifests (incl BLOCKED), constructor runtime test, PID-aware TTL
- Manifest versioning/atomicity (user audit of v8): file is now
  arcface_calibration_manifest_{UTCtimestamp}_{pid}.json — runs never
  overwrite each other, comparative history preserved. Write is atomic
  (same-dir tmp -> flush+fsync -> os.replace -> dir fsync); a crash
  mid-write leaves at most a .tmp orphan, never a truncated manifest,
  and previous manifests are untouched. BLOCKED and provenance-fail
  paths now dump too (stage + alignment + expected/actual hashes), so
  the reason for blocking is itself an artifact next to future runs;
  compile_check smoke removes only the manifest created by its own
  BLOCKED run (local hygiene; manual runs keep theirs). BLOCKED
  manifest verified live (stage=blocked_model_missing, alignment ok).
- Dead-code lesson closed: tests/test_arcface_harness_smoke.py builds a
  tiny fake ONNX graph (opset 11, input [1,3,112,112] float, output
  [1,512]) and exercises ArcFace.__init__ + embed_aligned on a real
  crop — PASSES locally (providers exact, CONTRACT_MATCH printed,
  embedding (512,) finite). This is the runtime test whose absence let
  the v7 sess-before-init bug ship. Bare CI runner SKIPS it via
  skipUnless (visible skip, deps absent) — honest limit restated.
  tests/*.py added to compile_check.sh and CI compile step.
- EP honesty restated in harness prints + here: get_providers() is
  session configuration, not per-node placement proof for int8 ops;
  graph_optimization_level (99) and thread counts are recorded from
  the explicitly constructed SessionOptions, but compiled-graph
  identity across ORT builds/CPU ISA is NOT claimed — probe table and
  genuine/impostor tails on the actual run machine remain the arbiter.
- assemble TTL sweep is now PID-aware: stale (>24h) own dirs are swept
  only if their recorded PID is dead/missing; live-PID dirs kept
  (tested: dead-pid fake swept, live-pid fake kept, abort path intact).
- Canon report completeness (user point): BOTH hashes verified —
  1x d8fc5c9f2bb46727f15acc0b2894e189, 2x 1b81c48b4a7e5d1ca9dbd3735f609d0b.
  Canon FROZEN; BLOCKED exit 2 штатное.

## 2026-12-26 — arcface harness v10: fake-graph scope honesty, TEST_MODE reporting, sweep reasons, CPU telemetry
- Fake-graph scope (user audit): the smoke test now states in its
  docstring that it exercises constructor+contract+embed PLUMBING
  only — not quantized nodes, borderline alignment, or real int8
  output semantics. "Exercised" never means int8-ready.
- Reporting discipline (user question, pre-registered): the test
  prints TEST_MODE=runtime-executed when deps are present; bare CI
  reports it via skipUnless with reason. First real calibration
  report MUST quote test mode separately (executed-locally vs
  skipped-in-CI) and never merge them into one green. Local run
  verified today: TEST_MODE=runtime-executed, 1 test OK.
- compile_check smoke hygiene: EXIT-trap backstop deletes smoke-created
  manifests (incl .tmp orphans) on ANY exit path, not only the happy
  path; directory fsync failures remain caught (previous manifests
  untouched by atomic rename regardless).
- assemble sweep reasons explicit per directory: NO_PIDFILE /
  PID_UNREADABLE / DEAD_PID(+pid) removed; live pid skipped with log
  line (tested all three branches). PID-reuse false-live is the safe
  failure direction (leak, not corruption) — accepted.
- Manifest telemetry widened honestly: machine + CPU ISA flags subset
  (avx2/avx512*/vnni/amx/fma/sse4_2) recorded from the run host.
  This widens the record; it does NOT prove cross-host mathematical
  identity for int8 kernels — probe+tails on the actual host remain
  the arbiter (restated).
- Canon (both hashes, per reporting discipline): 1x
  d8fc5c9f2bb46727f15acc0b2894e189, 2x
  1b81c48b4a7e5d1ca9dbd3735f609d0b — FROZEN, unchanged. BLOCKED
  exit 2 remains штатное until weights arrive.

## 2026-12-26 — arcface harness v11: trap WARN signals, raw unittest evidence, cpuinfo VM caveat, verification order
- Trap cleanup failures are no longer silenced by bare `|| true`
  (v10 audit #1): compile_check and assemble EXIT traps guard on the
  target still existing (no spurious WARN on the consumed-marker
  happy path) and print a short WARN to stderr on genuine cleanup
  failure (EACCES/FS) while preserving the original exit code.
  Sweep/success-path rm in assemble warn likewise.
- TEST_MODE is a declaration, not a guarantee (v10 audit #2):
  compile_check now runs the harness unittest and prints its RAW
  output verbatim between begin/end markers, failing the gate on
  nonzero exit; CI step summary carries exit code + matched
  TEST_MODE/OK/skipped lines. Reports MUST quote the raw block
  (runtime-executed vs skipped=1 stay visibly separate).
- /proc/cpuinfo under hypervisor/container masking need not match
  ORT runtime CPUID dispatch (v10 audit #3): manifest now carries
  cpu_flags_note stating flags are host telemetry only and never
  guarantee kernel identity; probe+tails on the actual execution
  host remain the arbiter (restated in code, not only in prose).
- Verification order (v10 audit #4), pre-registered: after commit,
  on clean HEAD run (1) unittest raw output, (2) BOTH canon MD5s,
  (3) git status clean — in that order, stated in the report.
  MD5-before-unittest or unstated order is a reporting defect.
- Weights-arrival order (user question, pre-registered): FIRST
  probe_weights_hosts.sh (transport diagnostics only; HEAD proves
  reachability, never POST/integrity), THEN integrity gate
  (sha256+size vs publisher oid inside harness/assemble — the only
  integrity arbiter), then contract (opset/IO), probe table,
  tails, threshold, step-4 agreement LAST. If LFS fails again:
  chunks + per-part sha256 via assemble_weights.sh (hard abort);
  external JSON alone is EXTERNAL/UNVERIFIED evidence and can
  never substitute for the weights file or promote a gate.
- Canon FROZEN unchanged (both hashes verified per order above in
  the v11 report); BLOCKED exit 2 remains штатное until weights.

## 2026-12-26 — arcface harness v12: audit-of-v11 corrections (rationale, archive, distinct rc, FS limits, CI fact level)
- Rationale correction (audit #1): deferring the /proc/cpuinfo
  ResourceWarning fix in v11 was a conscious scope-stop for that
  batch, NOT a principle "no code changes without external data"
  (v11 itself changed 4 files without external data). Label
  corrected; the one-line `with open(...)` fix is applied in v12.
- Full-log archive (audit #2 + user question): the pre-fix uncut
  stdout+stderr archive is committed as
  faces_output/arcface_unittest_archive_20261227T031836Z_6436.txt
  (captured on v11 HEAD f79584e; .txt because *.log is gitignored),
  containing the ResourceWarning line verbatim. PROTOCOL for the
  first weights run: full uncut stdout+stderr go to a run-archive
  file paired with the manifest (same run_id) and are committed
  alongside it; the chat report carries only an excerpt + pointer
  to the archive — excerpt-only evidence is a reporting defect.
- Distinct-rc WARN proof (audit #3): cleanup commands themselves
  return rc=1 (rm/find on read-only dir); pre-trap rc was 7;
  both trap snippets exited 7 with WARN "(rc=7 preserved)" —
  preservation proven, not coincident with cleanup rc. (Snippet
  test suppressed the cleanup command's own stderr for readability;
  real traps leave it visible, as shown in the v11 run.)
- FS-error-kind limit (audit #4), stated not hidden: WARN branch
  verified mechanically against unwritable-directory failure as an
  unprivileged user. NOT verified: EIO, ENOSPC, hung/NFS mount
  (rm inside a trap could block on a hung mount — accepted
  residual; unique mktemp + PID-aware sweep remain the backstop).
  Under root, chmod-based denial does not apply; semantics differ.
- CI fact level for v11 (audit #5): run 52049303794 completed
  success — all three Validator jobs and the Smoke gate step
  (compile_check incl. unittest block) success, confirmed via
  api.github.com step conclusions. The raw log BODY is not
  retrievable from this sandbox (log/result hosts outside the
  egress allowlist return EOF), so the CI skipped line's TEXT is
  still not directly observed here; local bare-runner simulation
  (no deps) yields "OK (skipped=1)". Fact and simulation are
  reported at their own levels, never merged.
- Canon FROZEN; verification order unchanged (unittest -> both
  MD5s -> clean tree) on the v12 HEAD in the v12 report.

## 2026-12-27 — new branch from merged main 548c8b29: carry packet + per-seat pixel audit
- Anchor: branch start HEAD = 548c8b29111c92632b07ab68467561e15a9f07c0 (merge of PR #12). Canon blobs at 548c8b29 equal recorded fda2317-era blobs (857d9fc9d04a4049cc55d7006c3f4db35868732a 1x, 2e880066629391c4fcca4126c899761d0f83572b 2x). Ancestor proof vs short name fda2317 unavailable in this clone (object name not resolvable locally); content identity anchored by blob ids + md5 pair. v39 linkage (5ceb5ac6) still external/unresolved locally.
- CI observations (snapshot 2026-12-27T03:27:50Z): push run 52049698761 completed/success run_updated_at 2026-12-27T03:19:12Z; PR run 52049705582 completed/success run_updated_at 2026-12-27T03:24:29Z; log bodies unobserved-egress (steps-level success via API only).
- Run index dictionary (closed set; ';' field separator, '=' kv, no nested separators): run_id; exit; test_mode(runtime-executed|bare-skipped|ci-unobserved|NONE); unittest(OK|SKIPPED|FAIL|NONE); ran; skipped; warn.resourcewarning(none|fired|NONE); warn.assemble(none|fired|NONE); warn.compile(none|fired|NONE); manifest_sha256(hex|NONE); archive_sha256(hex|NONE); draft_sha256(hex|NONE); gen_params_sha256(hex|NONE); storage(retained|rotated|committed-full); head(sha7). Full generation-params JSON goes to the failure manifest artifact, never into the index line. CI observations use a separate block (header CI_OBS with snapshot_utc+head; lines run_id; ref_kind(push|pr); status; conclusion; run_updated_at; steps; log_body).
- Archive policy: routine runs get an index line only in git; full stdout+stderr committed only for anomalous and promoting runs; rotated routine retains summary fields (exit, test counters, key warnings) — a bare hash is insufficient.
- Quarantine norm: single directory noncanonical_drafts/; names NC_<YYYYMMDD>_<purpose>_exp<YYYYMMDD>.<ext>; lifetime until its single measurement verdict, then delete with draft_sha256 + gen_params_sha256 recorded in the failure manifest beforehand; longer retention only on explicit user order with a review date.
- preview_draft_3edits.jpg disposition: separate commit 789975e304502155d2046cce09cb16741060ee85 (sha256 9a546963e423052f91534de78ce1c7b13087ba530539ef3a4c02b7ea8669c14a re-verified immediately before removal; git rm; blob de67923f retained in 253ac94 history; artifact status revoked from that commit forward; 253ac94 semantics unchanged).
- p09 intake (pre-registered before judging any candidate): align112 via repo path must pass (mesh+iris present); bbox from the FACEMESH_FACE_OVAL landmark subset, coords clipped to [0,1], pixel bounds floor/ceil clipped to frame, long side >=140px, oval touching frame edge (truncated) => reject; innerLap@128 >=6.0 heuristic (aligned crop resized 128, grayscale, Laplacian variance inside shrunk x0.85 eroded FACE_OVAL; references: weakest passing raw p10 6.2, failed p09 2.5); original photo only (never restored_gen), delivered-file sha256 recorded. Divergence rule: align fail => reject; align pass + strong neighbour occlusion => reject as identity reference (visual-only label allowed, never calibration input); user is visual arbiter on occlusion; machine gates are necessary, not sufficient.
- Per-seat pixel audit of frozen canon (this branch, 2x final): dlib gate final_emb p01 .971 p02 .985 [CIRCULAR] p03 .968 [CIRCULAR] p04 .956 p05 .955 p06 .972 p07 .954 p08 .953 p09 .987 [CIRCULAR] p10 .952 p11 .952 p12 .969 (all >=.952, PASS threshold .85); geo_flags vs costumed gens: p04 ear, p05 ear+nose. Landmark-free ellipse metrics on 2x slot crops (approximate method, labeled): far-row oval luminance medians p05 128 p06 81 p07 91 p08 76, spread 1.68 (replicates frozen FACE_OVAL spread 1.69); ellipse innerLap@128 p05 1897 p06 1469 p07 1467 p08 1366 p09 1237 p12 3648. Visual montage: every seat's own face fully visible in the final composite, no neighbour covers a target face (edge partials are adjacent sitters); p09 remains the softest/downcast seat (main visual defect; identity vs raw still unverifiable without a clean reference); p05 is the brightest/flattest of the far row. Canon untouched by the audit.
- Mirror policy unchanged: publisher LFS or manual delivery only; unconfirmed mirrors banned absent an explicit user decision (sha gate decides byte identity against the recorded publisher oid; channel trust is a separate decision).

## 2026-12-27 — correction: canon identifier reconciliation, ellipse-metric retraction, CIRCULAR disclaimer
- Identifier reconciliation (computed this turn, not transcribed): the same canon bytes carry several identifiers because they are different hash functions — git blob sha1 is sha1 of the header-prefixed object, md5/sha1/sha256 here are over raw bytes. masterpiece_hall_costumed.jpg md5=d8fc5c9f2bb46727f15acc0b2894e189 git_blob_sha1=857d9fc9d04a4049cc55d7006c3f4db35868732a file_sha1=aff1f8fad46678d92927d9548c32edf1988e8ed9 sha256=db9ddf772621988cc89fed23b7a651fb7673a207182d6d900ca90ff2f2cb4080. masterpiece_hall_costumed_2x.jpg md5=1b81c48b4a7e5d1ca9dbd3735f609d0b git_blob_sha1=2e880066629391c4fcca4126c899761d0f83572b file_sha1=56fa4751392ace68771800d9e08ec0f04342f474 sha256=ac65e1674f7749b152320ffe00d4d3995d3af53fbe3ed582160395b656c61a0d. git hash-object of the working files equals the ls-tree blob ids at HEAD, and the md5 pair equals the pair recorded since the fda2317 era: no object change is implied; earlier reports mixing the two identifier families without naming the function were ambiguous, now separated.
- Ellipse-metric retraction: the landmark-free ellipse innerLap/ovalMed values in the previous entry (innerLap 1113-3648) are NOT comparable to the canonical FACE_OVAL innerLap@128 scale (audit range 2.5-20.7; p09 intake threshold >=6.0 on aligned crops with the shrunk eroded oval). The ellipse includes hair/fur/clothing texture, so cross-slot sharpness ranking from those numbers is withdrawn; p12's 3648 in particular tracks fur texture, not face sharpness. The ovalMed far-row ratio 1.68 stands only as a dimensionless luminance-ratio replication of the frozen 1.69. Visual sharpness remarks from the montage (p12 crispest, p09 softest) are human visual impressions at montage scale, not metric claims.
- CIRCULAR disclaimer: for p02/p03/p09 the emb/final_emb values (.985/.968/.987) measure consistency of the final faces with the restored-generation sources flagged CIRCULAR in the gate output. They are NOT similarity-to-original metrics and prove nothing about identity vs the real persons. Identity vs raw sources where computable (prior --raw-src record): p02 .979, p03 .953; p09 remains unverifiable (raw crop MESH_FAIL).

## 2026-12-27 — inspector regression tests + weights-arrival checklist
- tools/inspect_quantized_onnx.py: dequant pairing now logs the matched names ([scale=<name>, zp=<name>|NONE]) instead of failing silently on custom tensor names; self-match excluded on BOTH candidate lists (c != name). Regression tests in tests/test_inspect_quantized_onnx.py (synthetic graphs, no real weights needed): (a) int tensors without any 'quantized' substring and without scale/zp partners are NOT dequantized (self-match regression barrier); (b) scalar (shape ()) scale pairs correctly, absent zp yields zp=NONE with zp=0 arithmetic, and an unrelated decoy *_zero_point tensor is never picked up; (c) an empty (size 0) scale tensor is listed EMPTY without crashing. Recorded lesson: sequential edits only — parallel edits to the same file once dropped the scale-side fix.
- Weights-arrival pipeline (sha256 is the integrity hash throughout; verified this turn by grep of EXPECTED_SHA/sha256 in arcface_calibrate.py and assemble_weights.sh): 1) sha256 + size vs publisher oid c625ca68a422418c48aa84f73341337e0a92b111f327909005d1eec07c95f936 / 65764892 BEFORE any inspection; 2) inspect WITHOUT --dequant (opset, node counts incl. QLinearConv/QLinearAdd/DequantizeLinear presence, initializer count, external-data warnings); 3) inspect WITH --dequant (sample; verify logged scale/zp pairings per tensor, watch for zp=NONE mismatches); 4) capture inspector stdout to its OWN archive file, separate from the harness run archive; 5) harness calibration (probe table + genuine/impostor tails on the run machine remain the arbiter; static dump never substitutes); 6) step-4 agreement last.
- Known heuristic limits carried: name-based pairing may miss custom tensor names (logged pairings make misses visible); per-channel broadcast assumes axis 0 — for QLinearConv weights cross-check the node axis attribute if the dequant sample looks wrong; dynamic activation scales are not present in initializers by construction.

## 2026-12-27 — ArcFace first real-weights calibration: embedding-collapse defect, fix, accepted separable threshold
- REJECTED run 20261227T054002Z_2805 (exit 0, manifest sha256 8eb73aa47b30b092e891998a88239d3f5b25b266c0907e1e7bd9480a4264a714, run archive sha256 92dd7b5285bc266424a4f240115b7cec5b0250049b06d87e2082c0c31697a92e): embeddings collapsed (genuine min .842 median .872; impostor mean .870 p95 .892 max 1.000; 103/110 impostors >= genuine min). Its Youden 0.895 (FRR .727 FAR .045, kind youden_overlap_provisional) is VOID — never operative. Two stacked defects caused it:
  1. Preprocessing mismatch: the harness fed externally scaled inputs (unit [0,1] / (x-127.5)/127.5) while the published graph normalizes INTERNALLY — first nodes Sub(x, 127.5), Mul(1/128), then QuantizeLinear(scale=1/128, zp=128) — i.e. the graph expects raw [0,255] floats. Pre-scaled input quantizes to a near-constant tensor, so every embedding lands in the same direction (cosines ~.87 genuine AND impostor). Alignment was exonerated by direct inspection: aligned-crop montage (p01/p02/p05/p09 raw+gen) correctly centered on every face; landmark ranges sane (p01: 478 pts, x 216.4-476.0, y 161.1-437.8). Offline all-config analysis: every pre-scaled config collapsed (impostor mean .834-.870, negative separation) — preprocessing, not geometry, was the cause.
  2. Probe criterion defect: the probe chose the config maximizing MEDIAN GENUINE cosine — a criterion a collapsed space maximizes (collapse inflates genuine cosines toward the impostor level). It therefore selected the worst config ('RGB', None, True). Fix: probe now scores genuine/impostor SEPARATION (Youden J over probe pairs; tie-break min_genuine - p95_impostor tail margin; deterministic config-order final tie-break) and aborts PROBE_NO_SIGNAL when best J < 0.5 under every config. CONFIGS grid completed to the full 2 orders x {range255, m127.5, unit} (the old grid had no range255 config at all and was asymmetric).
- Fix evidence (offline diagnostic before patching): raw [0,255] feeds separate cleanly under both orders (RGB gen_min .487 imp_max .256; BGR gen_min .486 imp_max .231) while all pre-scaled configs sit at J 0.20-0.30.
- ACCEPTED calibration run 20261227T054146Z_3092 (exit 0, manifest sha256 10690d8d23d2b0aac092d4472fe2ccb20d0abafed028c5b160bf7897b205dace, run archive sha256 b39725580a830cd8d9d67128ad18aaac9221e9e9ff1945d342f3e768e44a6316): probe chose ('BGR', 'range255') with J=1.000, sep_margin 0.328 (RGB range255 also J=1.000, sep 0.302 — both orders separate perfectly on this set; the margin tie-break is deterministic and recorded). Symmetric core 11/11, dropped none, p09 NO_PAIR informational. Genuine min .486 median .612; impostor max .231 mean .041 p95 .158; tail overlap 0/110 impostors >= genuine min, 0/11 genuine <= impostor max. Threshold 0.358, kind separable_gap (midpoint of gap 0.231..0.486; FAR=FRR=0 on the calibration set). Scope limits: threshold is bound to cfg ('BGR','range255') embeddings only; still provisional until step-4 finals validation; dlib .85 remains operative until the step-4 quadrant agreement is reviewed.
- Inspector archive (both real-model runs, exit 0): faces_output/arcface_inspect_archive_20261227T053958Z.txt sha256 69ec7a97f65f79f47cfd65d9bafc43bc30daa6c03f914cbc8be5b065159d240e. Rejected-run artifacts retained under anomalous=committed-full policy alongside the accepted run's.
- Tests: fake-graph smoke updated to the new cfg tuple form ('RGB', 'unit'); TEST_MODE=runtime-executed run: Ran 1 test, OK. Weights artifact itself remains gitignored/local (sha256 c625ca68a422418c48aa84f73341337e0a92b111f327909005d1eec07c95f936, 65764892 bytes) — provenance gate in the harness re-verifies it on every run.

## 2026-12-27 — step-4 finals validation: neighbour-lock extraction defect, centre-guided fix, quadrants 11/11 A+D+
- First step-4 run (archive sha256 recorded in commit; A+D+ on 9, A-D+ on p02/p10, A-D? on p09) exposed an extraction defect that is NOT an identity signal: arcface_calibrate.align112 uses face_tools.source_landmarks (MediaPipe max_num_faces=1, no centre guidance), so on crowded final slot crops it locked NEIGHBOUR faces — p02 crop iris-mid 192px from slot centre (cos -0.123), p10 crop 158px (cos 0.010) — while dlib (rect nearest slot centre) read .981/.952 on the same crops. Visually confirmed on a marker montage (single-face lock sat on p03/p11 neighbours; slot-centre cross and mesh_roi lock sat on the target faces). Calibration is unaffected (single-face-dominant crops; identical selection there) and was not rerun.
- Fix: new skills/castle-inpaint-refine/scripts/arcface_gate.py extracts finals centre-guided via face_tools.mesh_roi (iris-mid nearest slot centre), replicates the dlib gate's slot crop exactly for the cross-check arm, enforces the same sha256/size provenance gate, and writes a JSON manifest per run. Diagnostic values under the fix: p02 cos 0.718, p10 cos 0.571, p03 control 0.483 (single-face path 0.452, same face), p09 cos -0.057 vs its occluded raw (NO_PAIR either way).
- Corrected step-4 run (2x canon, slotf=2.0, exit 0): quadrants A+D+ on 11/11 measurable seats, NO_PAIR on p09 — zero disagreements between gates. ArcFace final-vs-raw range .483 (p03) .. .718 (p02), all comfortably above the calibrated 0.358; dlib arm reproduced the audit values (.952-.981; p02 .981 vs previously recorded .979, delta .002 from upscale path). Threshold 0.358 (cfg BGR/range255) is therefore VALIDATED ON FINALS, not only on the calibration pairs.
- Gate status change (pre-registered mechanism fulfilled): ArcFace 0.358 is now the operative identity gate for finals; dlib 0.85 is retained as an always-reported independent cross-check (arcface_gate.py prints both arms and the quadrant table). p09 remains NO_PAIR pending any clean raw reference; her hall face is extraction-verified at slot centre but identity-unverifiable.
- Artifacts (anomalous first attempts + promoting corrected run, committed-full): faces_output/arcface_step4_archive_20261227T054227Z.txt (crashed first invocation: srh.OUT 1x final + stderr suppressed, rc=1, sha256 e32bf4d1ff9c3a990b0bf6ae290c598a9439d4270d7c261918b5090b0f2c6a20), faces_output/arcface_step4_archive_20261227T054234Z.txt (neighbour-lock run, sha256 8a3e77c0d1a30a0ac3b3781db8f303eee393783d214c4f0688826cf390ad0100), faces_output/arcface_step4_archive_20261227T054314Z.txt (arcface_gate.py run, sha256 2be7b4d2943062fb7beb1b946225f006c7ecacd3cd90c024d68e9a4eb24e019c), faces_output/arcface_gate_manifest_20261227T054324Z_3296.json (sha256 58f1a8e85e7bc9232ce3c55554621e9811d9a75926310bc85e6758dac7546d14). Weights remain gitignored/local; provenance re-verified by both harness and gate on every run.

## 2026-12-27 — audit response: mesh_roi impostor stress, fail-closed ROI guardrail, channel-order regression test
- Finding 1 (domain gap calibration vs mesh_roi finals) — ACCEPTED as valid; falsification attempted FIRST per user choice. Stress run (faces_output/arcface_meshroi_stress_archive_20261227T054526Z.txt, sha256 d73e155a3f4c743910cc29a40be47055f730af27d123b7c1fa73fb6b126e98f3): finals of the 2x canon extracted via the gate's mesh_roi path vs foreign raw references, 110 directed impostor pairs — max 0.246 (final_p07 vs raw_p06), p95 0.165, mean 0.040; 1/110 above the calibration-path impostor max 0.231; 0/110 >= 0.358. Finals-path genuine reproduced step-4 exactly (min .483 p03, max .718 p02). Finals-path gap [0.246..0.483] still contains 0.358 (lower margin narrows .486->.246 side: 0.112 vs calibration 0.127). Verdict: threshold NOT falsified on this sample; operative status stands, but the honest claim is now "zero crossings on either extraction path (220 directed impostor measurements over 55 unique identity pairs), worst observed impostor 0.246" — NOT a statistically defended FAR bound. 55 unique pairs clustered by identity cannot support a production FAR claim at any threshold; if a future seat lands in (0.246..0.358) it is a near-threshold WARN case for human review, not an automatic pass by margin.
- Finding 2 (tie-break artifact) — ACCEPTED. ('BGR','range255') vs RGB at equal J=1.000 was decided by sep_margin .328 vs .302; no channel superiority is claimed. Consistency claim only: calibration and gate use the identical cfg, and the threshold is cfg-bound. Channel sensitivity measured on real crops (2026-12-27, ORT 1.19.2): same-face BGR-vs-RGB embedding cos .960 (p01) / .952 (p02) — orders are distinguishable pipelines; genuine delta between orders .036 (p01) / .007 (p02). Regression tripwires pinned in tests/test_arcface_gate_extraction.py: cross-cos < 0.999; p01 genuine BGR/range255 in [0.636..0.736] (anchor .686); impostor anchor p01raw-vs-p02gen BGR = .046 < 0.358. A preprocessing-collapse regression (pre-scaled input) trips the band + anchor immediately. Tests are runtime-executed only (deps + weights + TEST_MODE) and skip in bare CI at their own level.
- Finding 3 (mesh_roi heuristic without fail-closed) — ACCEPTED and patched in arcface_gate.py: roi_candidates() mirrors mesh_roi ROI geometry and enumerates ALL faces in the ROI; every seat logs dist-to-slot-centre (px + ratio to inter-eye distance) and second-face distance; roi_verdict() marks LOW_CONF_ROI when dist > 1.0x eye_dist (correct locks measured 0.46-0.63; observed neighbour locks ~2.2x) and AMBIGUOUS when a second face sits within dist + 0.5*eye_dist; either verdict overrides the quadrant (never A+) while cosines still print. Guardrail rerun (faces_output/arcface_step4_archive_20261227T054551Z.txt sha256 5155f5629c4fbf283e4c51b2678c1ed46c633147d2bc96d2513e90a407c4302f + manifest ...054600Z_3575.json sha256 8e88af2641428d6149fa357d60bc2ff38baaef0dc3f0c075a1fd17d2a71e9259): all 12 seats verdict=OK (max ratio 0.63 p07; second faces detected at p02 182.9px / p10 150.7px / p11 148.1px vs best <=50.4px — no ambiguity), quadrants unchanged 11/11 A+D+, p09 NO_PAIR. Pure-logic verdict tests included in the new test file (boundary at ratio 1.0, ambiguity margin, missing-measurement fail-closed).
- Evidence-level hygiene (user findings): compile_check smoke SKIP (bare runner, skipped=1) is a PARTIAL run and is now always reported at its own level, never merged with runtime-executed unittest (this turn: bare Ran 7 OK skipped=7; runtime-executed Ran 7 OK, rc=0 — separate lines). PR #13 body amended with per-level marking and CI status quoted from the API (validators py3.10/3.11/3.12 SUCCESS on ca32818; 'Model v3.1.3 reproduction' still in_progress at query time — not claimed green). Canon MD5s dropped from gate-verification reporting (gate contour is sha256: weights provenance + artifact hashes); canon untouched is evidenced by changed-file lists instead.

## 2026-12-27 — audit round 2: single ROI contract (face_tools.roi_faces), final<->final impostors, BLOCKED_NO_CLEAN_REF, band hardening
- 9d0efb6 CI (queried live): Validator tests py3.10/py3.11/py3.12 + SCHEMA 2 contract completed/success; Model v3.1.3 reproduction shows a completed/skipped entry AND a still-in_progress duplicate entry — quoted as-is, not claimed green. Green on a superseded HEAD does not transfer: merge-readiness attaches to the HEAD that is actually merged, rechecked after every push.
- ROI single source of truth (finding: mirror drift). face_tools.roi_faces() is now THE enumeration: all ROI detections sorted by iris-mid distance, <474-landmark detections skipped in exactly one place; mesh_roi() is its winner wrapper (identical signature/return; stable sort preserves previous first-wins tie behavior; the <474 skip replaces a would-be IndexError in a case _fm_multi refine makes unreachable). arcface_gate's mirrored roi_candidates() is DELETED; align112_at consumes roi_faces directly (winner, eye_dist, second distance). Empirical equivalence: gate rerun through the contract reproduced every dist/eye/second/cosine of the mirrored version bit-for-bit (p02 50.4px/89.5px/182.9px etc.). Behavioral contract pinned in tests (mesh_roi winner == roi_faces[0]; gate second == roi_faces[1][0] on the crowded p02 crop). Only caller of mesh_roi in-repo is arcface_gate (grepped).
- final<->final impostors (same-domain; measured SECOND per audit-round ordering, through the unified contract): 110 directed = 55 unique symmetric pairs, max 0.309 (p05<->p11, non-adjacent), p95 0.165, mean 0.056; 2/110 >= 0.246; 0/110 >= 0.358. Adjacent slots (|i-j|=1, n=18 directed): max 0.175 — NO neighbour/background inflation; the worst pair is a non-adjacent identity-similarity case. Honest margin accounting across all three impostor measurements: calibration path max .231, finals-vs-raw .246 (gate-operative semantics), final<->final .309 (same-domain envelope, never occurs in gate operation). Worst observed impostor anywhere = 0.309; margin to 0.358 = 0.049 (conservative envelope) vs 0.112 gate-operative. Operator WARN window stands at (0.246..0.358) cross-domain. p09 blind spot is NOT compensated by any of this — she has no reference embedding on any path.
- BLOCKED_NO_CLEAN_REF: p09's quadrant label in gate output/manifests is now the explicit BLOCKED_NO_CLEAN_REF (was NO_PAIR, confusable with incidental align failures). Pure quad_label() decides BLOCKED > ROI-verdict override > A/D quadrants; unit-tested (BLOCKED wins over any cosines; LOW_CONF_ROI/AMBIGUOUS override A+; '?' for missing cosines).
- Regression-band hardening (finding: narrow band false-reds cross-host; cross-cos alone misses order-preserving preprocessing breaks): genuine p01 band widened to 0.686 ± 0.10 (cross-host int8/BLAS variance unmeasured); cross-cos made TWO-SIDED (0.85 < cos < 0.999 — collapse and aliasing both drive it to ~1.0); impostor anchor tightened to < 0.20 (measured 0.046) as the load-bearing collapse tripwire. All three asserted together: an order-preserving zp/scale break moves genuine+anchor; a channel swap moves cross-cos+band.
- Artifacts (promoting): faces_output/arcface_step4_archive_20261227T054936Z.txt sha256 70d3dcc09507e7b53fd6c0ca5bd15e88f8e1105eba4c8a5d5057b576f82a19e5, faces_output/arcface_gate_manifest_20261227T054946Z_3881.json sha256 f22659f157577bbad7f6a99eb12883377e012c21d09e1ec529e6bc98ba61ee15, faces_output/arcface_finalfinal_stress_archive_20261227T054949Z.txt sha256 98382f9f54431dd94b24468311870afcbcafad9dd729dbaf8c3c83468d7fbad8. Canon untouched (no masterpiece files in changed lists).

## 2026-12-27 — user unfreeze: canon v2 (p09 side_gen_v3 reconstruction + far-row peer grade b2)
- User decision (this date): ALL bans lifted — canon freeze, p09 no-invention rule, literal-(b) rerun ban. Method note: literal (b) remains measured-failing (BG-target statistic, spread 1.437); lifting the procedural ban does not resurrect a falsified statistic, so the far row uses the (b2) peer-normalization design instead.
- p09: new side bust generated (person_09_side_gen_v3.jpg, refs restored_gen + seated_gen; plain-bg bust, head to camera). Identity chain (ArcFace vs restored_gen): file-level .880 (v1 side_gen was .676; seated .808; costumed .931); seated in final: cos vs restored .848 (previous final .685). A scene-composition v2 generation was rejected and deleted (background people/table would contaminate the cutout). bust_cutout prefers side_gen_v3 when present (generic suffix rule). Status: MARKED RECONSTRUCTION — identity vs the real p09 remains unverifiable (no clean raw reference exists); gate label stays BLOCKED_NO_CLEAN_REF.
- Rebuild: full pipeline (seater 1x+2x -> polish_tabletop -> polish_settings, both scales). Reproducibility vs previous canon: 8/12 seats pixel-identical (cos 1.000, MAE 0); p08/p11 face-identical with crop-edge overlap from the new bust (cos 1.000); p10 cos .987 (landmark jitter from changed neighbour pixels, identity intact); changed pixels outside the p09 slot footprint 0.12% (1x) / 0.09% (2x) — all attributable to the new p09 bust. Previous canon sha256 preserved in git history: 1x db9ddf772621988cc89fed23b7a651fb7673a207182d6d900ca90ff2f2cb4080, 2x ac65e1674f7749b152320ffe00d4d3995d3af53fbe3ed582160395b656c61a0d.
- Far row (b2): scripts/far_row_grade.py (post-polish scripted step on both finals; reuses fargrade_ab measurement helpers; deviation from the in-seater route recorded in its docstring — effects measured on shipped pixels). 1 pass per scale: 1x spread 1.718->1.165, 2x 1.690->1.163 (accept <=1.20 PASS); p05 oval 146/147->99/100 (factor clipped at 0.68); hood-contrast change 0.0%..+2.9% (guardrail <=5% PASS). Whole-file JPEG q95 re-encode jitters all embeddings slightly (observed <=.02, both signs).
- Gates on new 2x final (arcface_gate, archive + manifest below): quadrants A+D+ 11/11 measurable, p09 BLOCKED_NO_CLEAN_REF (ROI verdict OK); far-seat ArcFace change vs pre-grade manifest: p05 +.012, p06 +.013, p07 .000, p08 +.013 — no identity drop (guardrail PASS); weakest measurable cos p03 .486 (threshold .358); dlib arm >= .951 on all measurable seats.
- NEW CANON sha256: 1x 5090a46fc47a81c4e4826bb0159dbc19c5a3d3bfea03db4becb82d3ff9833057, 2x 3997427bad03167eeebffb4f333d03f13df9e389945c2060e9d160d4b9b540c6. Artifacts: faces_output/arcface_step4_archive_20261227T055722Z.txt sha256 1b532425611395c33e579a1ec7cce426468b95d1bb17c77e1b426c1c6dd1c419, faces_output/arcface_gate_manifest_20261227T055731Z_4402.json sha256 05e19a453ce3679eeaf69784b98bee6fb4a86b4314452fe11b5426bf530fdb42.

## 2026-12-27 — critical-priority sweep: geo-flag seats visually cleared, 1x gate verified
- Geo flags re-audited on current assets (identity_embeddings --final-path 2x): p04 ear, p05 ear+nose flagged; all other seats clean; worst source cosine .944 PASS. 100% visual inspection (hall crop vs operative source, p03/p04/p05): p03 frontal in both, gaze to camera — the fully-frontal priority is met; its ArcFace .470-.486 is the calibration genuine minimum, a restored-chain drift effect, not a visible defect. p04/p05 faces geometrically consistent (ears in hair, nose aligned) — flags are metric WARNs (landmark-delta thresholds), no visible deformity. DECISION: no regeneration (identity-drift risk with zero visual gain).
- 1x final gate (arcface_gate on masterpiece_hall_costumed.jpg) now verified as well as 2x: A+D+ 11/11 measurable, all ROI verdicts OK, weakest p03 .470 (margin +.112 over .358), p09 BLOCKED_NO_CLEAN_REF. Archive faces_output/arcface_step4_archive_20261227T060209Z.txt sha256 f0ff6595fd190b58792aef7dd47cf47c553cbf3f25b8f037772bee2178f3e648; manifest faces_output/arcface_gate_manifest_20261227T060219Z_4693.json.
- Neighbour occlusion rechecked around the new p09 bust: p08 and p10 faces fully clear at 100% (p09 hair at crop edge only, no coverage) — the 9/12-era neighbour defect does not regress with side_gen_v3.
- Residual open items after this sweep: p09 identity vs the real person (unverifiable without a clean user photo; reconstruction is marked); PR #13 merge (user decision after green CI on exact HEAD).

## 2026-12-27 — p09 warp-claim forensics: no canon defect; classroom original has no extractable p09 face
- User supplied: two tight crops (Bez nazvaniya.png), person_09.png re-upload, classroom original (18 dek 2026, 4032x3024). person_09.png sha256 b3446d35898b44094fa2c580ff32376b49a670dec10a7859490af7aa298ba674 == repo raw byte-identical — NOT a new reference.
- Provenance of the crops: template match 0.79 at classroom region (2475,1352), native 109x159px, upscaled 3.3x in the delivered crop — the melted look is upscale blur of a tiny squinting occluded face. Canon match weak (0.578) at a non-p09 location. The crops are NOT from the castle canon.
- Warp check (FACE_OVAL aspect w/h, mesh_roi winner in canon seat): v3 source 0.861 -> canon NEW seat 0.857 (delta 0.004); v1 side source 0.789 -> OLD canon seat 0.792. Seater below-chin warp does not leak into the face in either version. Tight native-resolution crop inspected: frontal, eyes open, proportions normal. NO canon defect; p09 seat stands as built in canon v2.
- Classroom extractability of p09: full-frame FaceMesh detects 0 faces (small faces at 4032px); 840px region enumeration finds only p11 (tracksuit man) and p10 (blonde) — cos vs restored p09 ≈ 0 (impostor range, as expected). Targeted mesh_roi probes at the unnamed crop's exact centre (region coords 420,430; boxes 110/150/200) lock p10 (iris_mid 478,440; dist 58-71px; cos vs restored -0.088..-0.097) — p09's sliver face is not detected even when aimed at directly. Detected neighbour ovals 83-106px long side (already < 140px intake bar); p09's is smaller and occluded behind p10/p11. Verdict: classroom original yields NO identity reference; pre-registered intake REJECT stands on size + occlusion + non-detection; BLOCKED_NO_CLEAN_REF and the v3 reconstruction remain the best available representation.
- Environment note (fresh sandbox via Continue): /tmp stacks do not persist across sessions — setup_env.sh re-run restores cv2 4.10.0/mediapipe/onnxruntime/dlib (rc=0). Gitignored ArcFace weights are absent in a fresh checkout — reassembled from the five upload parts via assemble_weights.sh (sha256 c625ca68a422418c48aa84f73341337e0a92b111f327909005d1eec07c95f936 == publisher oid, 65764892 B, verified). Clone is shallow (depth 1): pre-merge canon blobs require git fetch --depth=300 origin main (parent 548c8b29 trees; extracted sha256 ac65e167...609d0b 2x / db9ddf77...e189 1x verified against frozen hashes).

## 2026-12-27 — user confirmation: no full-face photo of the redhead (p09) exists; reference hunt closed
- User statement: a photo of the red-haired woman's whole face does not exist. With the forensics of the previous entry (repo raw occluded; classroom original: p09 sliver undetected, neighbours locked instead, ovals <140px bar), the clean-reference hunt for p09 is CLOSED permanently. BLOCKED_NO_CLEAN_REF is terminal for identity-vs-raw; the v3 reconstruction stands as the final representation.
- Hair-tone sanity (only available evidence is the classroom sliver): user-crop hair median RGB (131,105,69), R-B=62; v3 hair median RGB (138,100,69), R-B=69 — comparable warmth within lighting/upscale noise. No recolor warranted; v4 generation not pursued.

## 2026-12-27 — weak-spot audit fixes: warp-canvas pad (amputated hands), p04 halo, chair-slat fade; canon v3
- User-requested per-person + weak-spot audits of canon v2 found no critical face/identity defects; visible weak spots: p01 fingertips amputated straight, p04 curly-hair halo + fist-clipped hand + ghost forearm, p12 fist bottom sliced, FG chair slats running to frame bottom as disconnected bars, merged paddle hands p03/p04. Zoom-only minors (uniform teeth bands p02/p06, mottled fur patch p06/p07, dark strap segment p10, identical candle flames) accepted as-is.
- Root cause measured, not guessed: p01 alpha pixels max signed-distance 0.34fh vs EXT_OV 1.45fh (clip innocent, 0 px beyond); warp mapx never samples outside source. Real mechanism: below-chin shear (+1.15fh cap quadratic) + k=0.85 compression place source fingertips at placed x=878 while fig width w2=767 — remap output array silently crops them (straight vertical edge). Same mechanism clipped side-seat hands generally (p04 fist-like hand end, p02/p03 paddle ends).
- Fix (commit b4e3cdc, pushed before rebuild): seater warp remap output padded on overflow side(s) computed per-person from kk/shift extremes (pad_l/pad_r, x0 compensated); p04 alpha erode(5x5@2x/3x3@1x)+steepen x1.5-0.30 (far-row 1.3/-0.15 measured insufficient on beige curl fringe; diag STRONG tile: halo gone); EXT_OV[4] 0.9->1.35 (natural fingertip dist ~1.14fh measured); STRIP_CUT[12] 1.78->1.95 (fist bottom); _draw_chair slats faded below y=880 (1x) into under-table shadow (x0.15 by frame bottom).
- Rebuild: seater both scales -> polish_tabletop -> polish_settings -> far_row_grade (1x spread 1.718->1.176 PASS, 2x 1.690->1.163 PASS, hood <=+2.8%). Pre-fix backup /tmp/canon_backup_preauditfix (sha256 5090a46f.../3997427b...). New canon: 1x sha256 e0d9e791f8331d54ee386d18b97287af9b16fc4340182bc488473194c9ab406c, 2x caca879a7db8009a9d4a9e31c4f816fe4765eea4eba8383b665fbfcdf2806bec. Diff vs v2: changed>8px 1.213% (1x) / 1.193% (2x) — confined to restored hands, p04 hair/hand, chair fades, far-grade ellipses.
- Gates on new finals: ArcFace A+D+ 11/11 both scales, p09 BLOCKED_NO_CLEAN_REF (2x weakest p03 .492, p04 .537, p01 .674; 1x weakest p03 .461). Manifests arcface_gate_manifest_20261227T064054Z_2460.json (2x) / _064104Z_2519.json (1x); archives arcface_step4_archive_20261227T064054Z.txt (sha256 847ca8ac...) / _064104Z.txt (fa38455f...). Two extra 1x manifests (_064020Z/_064030Z) from a duplicate operator run are retained per raw-manifest-every-run (never deleted).
- Visual re-check (native crops + 12-seat context): p01 fingers complete tapered on table; p02/p03 flat hands restored; p04 halo reduced to thin rim, hand flat to goblet; p12 fist fuller with finger bumps; chair slats fade into shadow below table; no neighbour regressions.

## 2026-12-27 — imperfection proof + best-choice fix: p10 shoulder strap clone-patch; canon v4
- User challenged the v3 canon as "perfect"; proof audit (native crops of v3) disproved it: visible-at-normal-scale defects = p10 black strap segment on coral sleeve, hidden hands (p08/p07 behind tableware, p10 behind p11), identical candle/chandelier flames (generated plate); zoom-only = uniform teeth bands p02/p06, flat mouth interior p07, residual thin hair rim p04, mottled fur patch p06/p07, p11 arms bar with straight bottom edge; inherent = composite (generated plate+busts, synthetic grain sigma3 seed7, far-row blur), p09 reconstruction unverifiable (BLOCKED_NO_CLEAN_REF terminal), p03 identity drift (ArcFace 1x .461).
- Best choice delegated by user, executed: fix ONLY the p10 strap — the sole normal-scale-visible defect fixable deterministically with zero identity risk. Mechanism: the "strap" is the black neckline-trim segment over her right shoulder in person_10_side_gen.jpg (source viewed; chest band hidden by hair/p11 in final). Fix in bust_cutout (commit 02a3c8b, pushed before rebuild): clone sleeve texture (+45y/+10x) over near-black (<75) pixels in the below-chin shoulder band (y chin-0.15fh..+0.70fh, x cx-1.7fw..+0.3fw; 5522 px in source). Alone-on-BG diag: strap gone, face/lips untouched.
- Rejected fixes with measured reasons: far-row hidden hands p07/p08 — alone renders show hands clipped by F-line EXT_OV 0.90 default (only sleeve tops reach the table zone); restoring them needs coordinated EXT_OV + polish_tabletop poly + polish_settings HAND_RECTS changes with torso-spill risk over the tabletop — risk > gain, occlusion by tableware accepted (natural crowded-table occlusion). p10 hidden hand — EXT trial 0.9 vs 1.3 alone renders identical (hand ends naturally; occlusion is by p11 drawn later, compositional). Teeth/flames/fur-patch/p11-bar — generation-source or plate artifacts, zoom-only; regeneration/plate surgery risk >> gain. p09/p03 — inherent (see above), untouched.
- Rebuild v4: seater both scales -> polish_tabletop -> polish_settings -> far_row_grade (1x 1.718->1.176 PASS, 2x 1.690->1.163 PASS — identical factors to v3). Backup v3 in /tmp/canon_backup_v3 (sha256 e0d9e791.../caca879a...). New canon: 1x sha256 f73863818e42a461f84b2ede764d7a7d6ea05405889ac56f9da7d0f8f47d118c, 2x f33a8776bc61685be9959ceee79eaaed6e43c4f9cde1b136b87071fb76b3dda1. Diff vs v3: 2x changed>8px 0.177% total, 0.0015% outside the shoulder box (near-deterministic reproduction); 1x 0.534%. Shoulder crop viewed: strap gone, sleeve seamless, face identical.
- Gates v4: ArcFace A+D+ 11/11 both scales, p09 BLOCKED (2x p10 .573, p03 .492; 1x p10 .527, p03 .461). Manifests _130429Z_1654 (2x) / _130440Z_1712 (1x); archives arcface_step4_archive_20261227T130429Z.txt (sha256 0e71c3f9...) / _130440Z.txt (a7eff0a6...).

## 2026-12-27 — docs hardening + v4 impostor re-verification (user-selected variant 2+3)
- User selected (ask_user) docs+verification over far-hand surgery / bust regeneration / freeze. Canon untouched (sha256 verified before/after: 1x f7386381..., 2x f33a8776...).
- SKILL.md fixes: Pipeline B plate v6->v7 (stale full-filename mention; code and Inputs table already v7); Outputs pipeline now includes far_row_grade.py after polish_settings (acceptance spread <=1.20) + full rerun warning chain (seater -> polish_tabletop -> polish_settings -> far_row_grade on both finals); warp-pad/chair-fade/p04-erode/p10-strap notes with pointer to docstrings; fresh-sandbox bootstrap completed with ArcFace weights reassembly (gitignored, assemble_weights.sh sha gate vs publisher oid c625ca68...) and shallow-clone fetch --depth=300 note.
- Final<->final impostor stress re-run on v4 finals (archive arcface_finalfinal_stress_archive_20261227T131813Z.txt, sha256 bda04e8f7a4d892d...): 2x n=132 directed mean .060 p95 .162 max .316 (p05/p11 — same worst pair as v2 .309), margin vs 0.358 = .042, 0 crossings; 1x max .312 margin .046, 0 crossings. Adjacent max .181 (p06/p07) both scales. Cross-domain final-vs-raw impostors (raw target != p09, n=121): max .253 (2x) / .248 (1x), 0 crossings (v2 reference .246). Genuine final-vs-raw min: .492 (2x) / .461 (1x). Note: this run includes p09-final pairs (n=132) vs the v2 archive measurable-only n=110 — worst pair and margins are unaffected. Thin-tail wording stands: worst observed impostor .316 vs threshold .358, margin .042 — operative threshold 0.358 unchanged, calibration NOT rerun (standing rule).

## 2026-12-27 — realism pass: FG chair re-centring, hand-depth taper, side-row torso widening; canon v5
- User reports (verified by measurement on v4): (1) p01 chair looks wrong — CONFIRMED: drawn chair centre x=185 vs slot 248 (offset -63px = -0.44fh), width 345 (2.43fh) protruding into open floor, seat never visible, slats run past seat level to frame bottom (frontal plane vs 45deg-turned torso). (2) p01 right hand disproportionate — PARTLY: grid measure cuff x~345 -> fingertips x~500 = ~155px vs faceH 142 (ratio 1.09; source generation hand/face ~1.3, warp k=0.85 had partially compensated); main visual issue fused tapered fingers + flatness. (3) heads disproportionate "all 12" — OVERSTATED: far row fh/shoulder .500-.569 natural (k=1.0); side rows .687-.837 (p04 profile-measurement outlier) exceed frontal natural band but partly match turned-torso geometry (visible width ~cos45); extra kk compression (0.74-0.85) on already-turned busts + frontal heads on turned shoulders is the systematic excess.
- Diag before code: alone-on-BG renders current vs variant (chair centre 232/w300, k p01 .92/p12 .84/default .88, hand taper x0.82 below 1.2fh): chair centred under sitter, hand shorter with finger separations appearing, torsos broader; neighbour-face overlap counts identical cur/var (p03->p02 521, p10->p11 5292, p11->p10 948 px in conservative face ellipses; all other pairs 0) — below-chin warp cannot reach neighbour faces, widening is safe.
- Fix (commit 0daf2f6, pushed before rebuild): _draw_chair centres 185->232 / 1792-185->1792-232, width 345->300 (existing below-880 fade retained); side k_def 0.78->0.88; WARP {1:(0.92,1.15), 12:(0.84,1.15)}; hand-depth taper kk *= (1-0.18*clip((depth-1.2fh)/0.5fh)) for side seats. Docstrings synced.
- Rebuild v5 full pipeline (seater -> polish_tabletop -> polish_settings -> far_row_grade: 1x spread 1.718->1.176 PASS, 2x 1.709->1.163 PASS). Backup v4 /tmp/canon_backup_v4 (f7386381.../f33a8776...). New canon: 1x sha256 0d8fa9ab3ac17bf6fd8ca36193b92781028977a31f90d38069e9b1dfe7ea58f0, 2x 9c120a122206652daaf70c981fd03aa07ab2806b53a933a352e7a209891f0ccc. Diff vs v4 changed>8px 9.52% (1x) / 9.70% (2x) — torso widening edges across side rows, expected.
- Re-measure v5: fh/shoulder_final_est p01 .656 (v4 .710), p02 .742 (.837), p03 .640 (.722), p09 .709 (.800), p10 .683 (.770), p11 .609 (.687), p12 .527 (.598), far unchanged .500-.569 (p04 1.227 = turned-profile measurement caveat, visible torso slice between neighbours). Hand grid v5: cuff ~345 -> fingertips ~480 = ~135px vs faceH 142 (ratio ~0.95, was 1.09).
- Gates v5: ArcFace A+D+ 11/11 both scales, p09 BLOCKED (2x weakest p03 .455, p01 .675, p12 .724; 1x p03 .479). Manifests _133439Z_1744 (2x) / _133450Z_1803 (1x); archives arcface_step4_archive_20261227T133439Z.txt (a990cefc...) / _133450Z.txt (27b31398...). 12-seat context viewed: no face covered by widened torsos/collars, chairs centred with slats shadowed below table, hands intact.

## 2026-12-27 — v5 "nothing changed" audit + v6 strong pass (canon v6)
- User on merged v5: «После твоих правок ничего не изменилось». Pixel audit (v4 vs v5 finals, /tmp/diag_nc.py): bytes DID change (9.70% px >8; main carries v5 sha), faces 0.00%, far row 0.00% — correct file, edits applied. BUT silhouette widening measured only ~9-30px@1x at chest (0.3-0.8% frame width/side, peak-hopped gradient), p01 hand bottom rows -12px@1x with thickness IDENTICAL ([852..904] both), chair shift mostly occluded. v5 report ratios were seater placement-math estimates, not final-pixel measurements — effect oversold. Structural residual: frontal heads on 45deg-turned torsos; widening alone does not move perceived head dominance.
- v6 (user chose strong pass over torsos-only / regen / accept): k_def 0.88->1.02, WARP p01 0.92->1.06 p12 0.84->0.98, taper global 0.35 + TAPER{1,12}=0.48 (diag lesson: global 0.35 alone cancels against raised k_w — kk_hand 0.689 vs v5 0.754, fingertips stayed on plate rim; 0.48 -> kk 0.55). Code commit 061e39e pushed before rebuild. Diag seater-1x (no polish) viewed: p01 silhouette -21px@1x, hand rows -25..-32px, no forearm kink, no face covered.
- Rebuild v6 full chain both scales (seater -> polish_tabletop -> polish_settings -> far_row_grade PASS 1.718->1.190 (1x), 1.709->1.163 (2x)). NOTE: polish scripts REQUIRE argv (fin, scale, out); bare call IndexErrors rc=1 — first attempt chain rerun clean from seater, no canon harm. New canon: 1x sha256 fbff2109447ec764dddf145dc81075448f82544c2c1a8312863c14794f983978, 2x 9f1acf494e356250eec42c700b45d4b1cfb17374f81cfb704c5ccb959a3156a9. Diff vs v5 changed>8px 7.33% (1x) / 7.39% (2x). Final measurements: p01L silhouette [124,123,129]->[106,103,103] (-21px median); p12R consistent row +30px; hand skin count -6.8%, fingertip rows -25px, tips now clear of plate rim (f6_hand VIEWED with plate present); face boxes ~0 except p12 1.68% jaw-bottom strip; 12-seat context VIEWED no face covered.
- Gates v6: ArcFace+dlib A+D+ 11/11 both scales, p09 BLOCKED_NO_CLEAN_REF, 0 disagreements. 2x weakest p03 .454, p12 .708 (v5 .724 — jaw strip negligible), p01 .676; 1x p03 .476, p12 .727, p01 .671. Manifests _135040Z_1963 (2x) / _135052Z_2013 (1x); archives arcface_step4_archive_20261227T135040Z.txt / _135052Z.txt (gate stdout+stderr logs).
- Residuals accepted: frontal-head/turned-torso gestalt structural (regen declined this round); source fingers still fused (taper shortens/retreats, does not separate); k>1 texture stretch mild.

## 2026-12-27 — historical plate fixes (user holistic review); canon v7
- User review (whole-frame): dating (image reads XV-XVI c., not I c. — framing, no image change), heraldry (gold lions on red/blue vs Württemberg gold/black antlers — CONFIRMED on plate crops), modern hair/clothing (partial; bust regen declined this round), pasted-photo look + studio face light (confirmed structural tradeoff), chairs barely visible / hovering torsos (partial: FG pair only), scale/perspective (refuted as defect: faceH monotonic 142->69->142), chandeliers "floating" (refuted in plate asset: chains present + now subtly reinforced), cutlery absent (CONFIRMED), hands empty at feast (confirmed; holding goblets needs bust regen — declined). "Empty table" variant is not repo canon (settings present: chargers/goblets/bread/candles). User chose plate_fixes (no people regen).
- BG plate v8 (from v7, commit 301750c assets-before-rebuild): 7 banner panels (5 right wall + 2 back wall) repainted — aged gold field + black antler charges 2-over-1 (stroke-built SS=3, thick beam + 5 tines after thin-scratch diag rejected), shading transfer from lion-inpainted luminance (lion-ghost mottling at close zoom remains faint, accepted), manual quads from grid crops with overlay iteration. Chains: subtle darkening/highlight along traced paths (alpha 0.16; strong alpha 0.42 version VIEWED as bars — rejected). Plate diff confined to panels+chains bbox.
- Cutlery: drawn in polish_settings_source.jpg (knife x2 left-mid chargers, spoon x1 right-mid), placements filtered for final visibility (settings POLY inside, HAND_RECTS outside, mapped source<->final 1.3128). FG chargers fall outside settings polygon -> no cutlery there (residual). Steel/wood tones shaded by local table luminance; VIEWED in source and final crops, subtle at full frame.
- Chairs: seater draws chair backs for ALL side seats upfront (pre-figure; formula cx+0.11fh*sign(cx-896), top cy+0.32fh, w 2.11fh reproduces FG 232/598/300). Diag seater+polish VIEWED: under-table slat gaps covered by polish_tabletop (faint furniture-shadow slats remain, accepted). Side effect (documented): per-figure luminance gain f couples to canvas behind torso -> face-box diffs vs v6 up to 24% px>8 (p12 incl. banner corners at box edges), ArcFace delta <=0.03 — gates confirm identity unaffected.
- Rebuild v7 full chain (fargrade PASS 1.738->1.165 1x, 1.709->1.163 2x). Canon: 1x sha256 3942d08294fa4e1347625927de87487bad5a5a2eb4ecaedd29ab3705623b1224, 2x 57ebc7b095183de8ebb3d64a00d135e00a87224e478696845b40767516b71bf9. Diff vs v6 14.62%/15.14% px>8; banner zones 65-69%.
- Gates v7: A+D+ 11/11 both scales, p09 BLOCKED_NO_CLEAN_REF. 2x weakest p03 .456, p12 .702, p01 .662; 1x p03 .465, p12 .722. Manifests _141633Z_2494 (2x) / _141645Z_2544 (1x) + archives.
- Residuals accepted: antlers stylised charges (not fine heraldic engraving); hands still empty; modern hair/clothing unchanged; composite look remains by identity tradeoff.

## 2026-12-27 — regen1500 side-bust regeneration (user prompt); canon v8
- User supplied a Württemberg c.1500 regeneration prompt (saved verbatim + bust-mode adaptation + user constraints in skills/castle-banquet-uploads/references/regen1500_prompt.md): no hats/caps/veils/head coverings, hairstyles unchanged, period clothing, hands holding cups, candlelight consistency. Plate v8 regeneration CANCELLED by user (seat slots, polish polygon and bindings are geometry-bound to plate v8) — busts only, plate untouched.
- 8 side seats regenerated image-to-image from current side busts (clothing + hands only; face/hairstyle preserved per user constraint): period velvet/fur/laced gowns and doublets, right hand on pewter goblet, left hand flat. ArcFace probes (cfg ('BGR','range255'), thr 0.358 cfg/graph-bound): cur-vs-cand >= .852 all seats (p09 vs restored .785); raw-vs-cand vs raw-vs-current baseline: p01 .601/.686, p02 .699/.718, p03 .463/.486, p04 .532/.544, p09 .785(restored)/.880, p10 .533/.578, p11 .604/.626, p12 .700/.708 — small identity dips on weak seats, all candidates VIEWED (hair unchanged, no headwear, goblet hand present).
- p10 regen v1 REJECTED at diag (goblet sheared by seat warp at grip rows) -> v2 with low grip at table level (cur-cand .960, raw-cand .533); diagonal strap seam from the old bust gone. p11 v1 (raised goblet) -> v2 low grip (cur-cand .928); final still shows slight goblet tilt from warp shear — accepted (reads as a raised cup; v1 candidate backed up in /tmp, not shipped).
- Wiring: build_masterpiece.bust_cutout regen1500 precedence for side seats (regen1500 > side_v3 > side > seated > costumed > restored). p10 strap clone-patch retained in code but no longer fires on the new candidate (no near-black strap pixels: square neckline, deep-red wool).
- Rebuild v8 full chain both scales (seater -> polish_tabletop -> polish_settings -> far_row_grade PASS 1.738->1.179 1x, 1.709->1.163 2x). OPS NOTE: far_row_grade processes BOTH finals in one run; a first run against the still-v7 2x file applied an extra grade pass to it — recovered by clean rebuild of both scales + exactly one fargrade run (1x sha reproduced identically across rebuilds; backup /tmp/canon_backup_v7). Canon v8: 1x sha256 e3085ea967da8e711dee69b454278e7fe61cb21a7c6e1357c0593750d78a1693, 2x cde357a3ea028984f1f7ed7d995b12127a39af5dc89d2f5ed0e78feb3886c502. Diff vs v7: 18.44% px>8 (1x); diag crops diag_regen/ (dg2/dg3 side-by-side VIEWED: faces/hair unchanged, goblet hands integrated, no halos).
- Gates v8: ArcFace+dlib A+D+ 11/11 both scales, p09 BLOCKED_NO_CLEAN_REF. 2x weakest p03 .432, p04 .536, p10 .537, p01 .584; 1x weakest p03 .475, p04 .529, p10 .557. Manifests arcface_gate_manifest_20261227T144336Z_2363.json (2x) / _144348Z_2413.json (1x). Intermediate-build manifests _144216Z_2104 (2x) / _144228Z_2154 (1x) retained per raw-manifest-every-run (superseded finals overwritten by p11-v2 rebuild).
- Residuals accepted: p11 goblet slight tilt (warp shear); p03 2x .432 thinnest margin (+.074 over thr 0.358); far-row hands still empty (regen scope = side seats only); FG chargers no cutlery; plate-v8 residuals from v7 entry unchanged.

## 2026-12-27 — residuals pass (user: fix all remaining items); canon v9
- User directive: «Доработай все остатки». Fixed: far-row empty hands, FG cutlery absence, p03 thin margin, p02 teeth band. Attempted and REJECTED with diag evidence: p11 goblet straightening (3 approaches), plate v9 antler redraw (2 versions). Inherent, unchanged: composite look (identity tradeoff), cloned plate flames (zoom-only), p09 identity unverifiable (BLOCKED_NO_CLEAN_REF terminal).
- Far row p05-p08: hands-only regeneration from seated_gen — raised goblet at chest height (within the far-row EXT_OV 0.90 clip; no EXT_OV/polish-polygon surgery, which v4 audit had rejected). ArcFace raw-cand vs raw-cur baseline: p05 .599/.612, p06 .603/.608, p07 .616/.591 (attempt 3 kept; attempts 1-2 at .522/.507 rejected by probe), p08 .691/.666. Wiring in bust_cutout: farregen precedence for far seats (farregen > seated > costumed). Diag + final crops VIEWED: goblets upright in raised hands, faces unchanged, no neighbour occlusion.
- p03 retry candidate (stochastic identity re-roll, selected by probe): raw-cand .481 vs v8 candidate .463 (baseline .486) → final 2x .432 -> .479, above even the v7 level (.456).
- p11 goblet tilt: raised-goblet candidate REJECTED at diag (warp lean ~50°); generator pre-tilt CW ~25° REJECTED (final ~85° horizontal); deterministic patch-rotation CCW35 REJECTED (goblet swung into the p10-occluded zone + inpaint smears in vacated area). Shipped: v1 candidate restored from backup (low goblet grip; final lean ~30° reads as a raised cup; probes cur-cand .941 / raw-cand .605, best measured set). Note: image-generation cap (10/turn) was hit and hit again during this pass; further generator retries deferred, not required.
- FG cutlery: polish_settings.draw_fg_cutlery draws two knives in final space in the visible table slivers beside the FG goblets (p01 centre (405,780) L90, p12 centre (1310,800) L75; direction toward VP (682,300) like the v7 mid cutlery; steel/wood tones + soft shadow; tuned after a v1 test render on the v8 backup — v1 handle was blue-black BGR bug, corrected warm brown). Verified in final crops both scales by construction (scale-multiplied coords).
- p02 teeth band: local mask (V>150, S<95) *0.78 + slight blur inside mouth bbox of person_02_regen1500.jpg; raw-cand .699 -> .705 (no identity harm), band visibly softened. p06/p07 mouths/teth skipped (far scale ~8px mouth, zoom-only).
- Plate v9 antlers: REJECTED twice, diag_resid/plate9*. v9 (component-centroid centres + bold strokes): fork/claw shapes, inpaint leaked over back-banner trim. v9b (fixed 2+1 layout, thin tapered strokes, border-ring restore): charges read as thin Y-scratches, weaker than v8's bold marks at full-frame scale. Plate v8 RETAINED (seater BG unchanged); antler stylization + faint lion ghosts remain accepted residuals.
- Rebuild v9 full chain both scales (seater -> polish_tabletop -> polish_settings(+FG knives) -> far_row_grade: spread_in 1.819 (farregen ovals shifted) -> 1.139 (1x) / 1.153 (2x) PASS <=1.20, 2 passes). Backup v8 in /tmp/canon_backup_v8. Canon v9: 1x sha256 f0a719402f5f88c0a549bc937ff30bf191fed9ce17e605c9b44c2cefc7e2fefd, 2x 48720cb3fda444c9ba48182a81719c950078796703ca445f0db1df5c32e07a64. Diff vs v8: 8.05% px>8 (1x) — far-row hands/goblets, FG knives, p03/p11 bust swaps.
- Gates v9: ArcFace+dlib A+D+ 11/11 both scales, p09 BLOCKED_NO_CLEAN_REF. 2x weakest p03 .479, p04 .512, p10 .513, p07 .556, p05 .588; 1x weakest p03 .486, p04 .537, p05 .546, p06 .548. Manifests arcface_gate_manifest_20261227T145924Z_3359.json (2x) / _145936Z_3409.json (1x).
- Residuals remaining (bounded, documented): p11 goblet lean ~30° (warp shear; 3 fix approaches rejected at diag); antler charges stylized (v8 kept after 2 rejected redraws); cloned candle flames + lion ghosts in plate (zoom-only); studio-even face light / cutout gestalt inherent to the identity-preserving composite pipeline; far-row left hands rest on table but are clipped by EXT_OV at final scale (sleeve tops visible, natural occlusion).

## 2026-12-27 — priority pass 2: back banners regenerated, p11 tilt measured and closed; canon v10
- User: «Доработай фото в замке по приоритетам». Priority order: (1) p11 goblet tilt, (2) banner heraldry + lion ghosts, (3) candle flames (deferred: zoom-only, plate pixels ~10px).
- p11 tilt CLOSED as bounded residual with hard measurement: marker-line probe (red vertical+horizontal lines drawn in the bust file, seater diag, slope fits in final). Raised zone (0.3-0.9fh below chin): dst dx/dy = -0.367 for a src-vertical line (analytic prediction -0.40 with direction=-1, linear shear 0.30 amplified by the 0.75 vertical compression; kk'=0 there so x-independent). Compensation needed: candidate tilt CCW ~15° (computed via measured Jacobian: b=-0.367*0.75, a=kk~1.02). Generator tilt-direction compliance then failed twice: asked CCW30 -> produced CW18; asked CW30 -> produced CW17 (both diag-verified; attempt-A probes were perfect cur .920/raw .626 but final goblet horizontal and occluded by p10). Plus previous patch-rotation rejection. v1 candidate (shipped since v9) retained; measured warp shear makes any generator-placed raised goblet lean, low goblet ~30° reads as raised cup. No further p11 attempts without a deterministic mechanism.
- Banners: panel-rectified generation (7 panels warped to rect at 3x, image-to-image antler repaint). backL/backR outputs ACCEPTED (proper branching deer antlers; lion ghosts gone); R1-R5 outputs REJECTED (spiky trunks no better than v8 claws). Paste-back confined to inset quads of backL/backR only (plate geometry, seat slots, polish polygon untouched) with per-channel tone match + blurred-luminance ratio transfer vs the v8 panels -> castle_hall_clean_v10.jpg. One antler-thickening attempt (dark<72 threshold + dilate) REJECTED at diag (fabric fold shadows under threshold -> black blotches swallowed the panels); clean paste retained. Seater BG -> v10.
- Rebuild v10 full chain both scales (far_row_grade PASS with factors identical to v9: 1.819 -> 1.139 (1x) / 1.153 (2x) — faces/busts unchanged this pass). Backup v9 in /tmp/canon_backup_v9. Canon v10: 1x sha256 9b3ec1530da78c57cfa33473e52943b6f2177fee1b6ce5b69edacf0fd20d45d1, 2x 2bf9fddb031fef72a3096d1e1916cf8efd304adddaac8548e432c8f92e344b7f. Diff vs v9: 3.41% px>8 (1x), confined to back-banner quads.
- Gates v10: ArcFace+dlib A+D+ 11/11 both scales, p09 BLOCKED_NO_CLEAN_REF. 2x weakest p03 .471, p04 .512, p10 .541; 1x p03 .485, p04 .535, p06 .550. Small deltas vs v9 (p01 2x .590->.572, p11 .621->.633) from per-figure luminance gain coupling to the changed banner luminance behind torsos. Manifests arcface_gate_manifest_20261227T150729Z_3834.json (2x) / _150741Z_3884.json (1x).
- Residuals remaining (bounded): p11 goblet lean (measured; generator tilt-direction unreliable, deterministic patching rejected); R-wall banner charges remain v8 stylized claws (generation not better; back-wall now correct branching antlers); cloned candle flames (zoom-only); composite gestalt inherent.

## 2026-12-27 — rich clothing pass: fur collars for every seat without fur; canon v11
- User: «Одень в более дорогую одежду тех людей, которые не имеют одежду с меховым воротником». Inventory on v10: fur already present p01 (fur-trimmed velvet), p06 (black fur collar), p07 (fur trim), p08 (brown fur collar), p09 (fur trim), p12 (fur mantle). Regenerated p02, p03, p04, p10, p11 (side seats from *_side_gen, same sources as regen1500) + p05 (far seat from seated_gen): crimson/charcoal velvet gowns, blue-gold brocade, deep-green velvet + gold brocade doublet, black velvet + gold embroidery doublet — all with wide dark fur collars and gold work. Faces/hairstyles preserved, no headwear, goblet grips preserved (side seats low grip; p05 raised; p04 generator placed the goblet in her left hand — accepted after seat diag, reads naturally).
- ArcFace probes for the new candidates (raw-cand): p02 .691 (then teeth reapplied -> .712; shipped pre-pass .705), p03 .462 (attempt 1 kept; attempt 2 .459; pre-pass shipped .481 — accepted dip for the user-requested clothing change, see gates), p04 .581 (cur-cand only .778 but raw strong; pre-pass .532), p10 .568 (pre-pass .533), p11 .606 (pre-pass v1 .605), p05 .584 (pre-pass farregen .599).
- p02 teeth band reapplied on the new bust (landmark-bbox mask V>150&S<95, *0.78+blur; raw-cand .691 -> .712).
- Guard: p10 strap clone-patch disabled for regen1500-sourced busts (the new fur-trimmed p10 bust has dark fur inside the patch band, which the <75 clone-over would have eaten; regen1500 candidates have no strap by construction — square-neckline prompt). Diag confirms fur intact, no seam.
- Rebuild v11 full chain both scales (far_row_grade PASS 1.806 -> 1.139 (1x) / 1.153 (2x)). Backup v10 in /tmp/canon_backup_v10. Canon v11: 1x sha256 da5bc335eed61327d08f7f07f9bdb4ed40a1a81b5e8e24d1478746ff6229b6a0, 2x 89f899c442129ca5d390558d5a7d8c6978188d742312b7dba41c3b4c35af414e. Diff vs v10: 10.20% px>8 (1x) — clothing zones of the six seats.
- Gates v11: ArcFace+dlib A+D+ 11/11 both scales, p09 BLOCKED_NO_CLEAN_REF. 2x weakest p03 .432, p10 .513, p05 .578 (p04 improved .512 -> .586, p02 .679 -> .713); 1x p03 .421 (thinnest margin +.063 over thr 0.358 — accepted tradeoff, user-explicit clothing change on the weakest seat), p10 .494, p11 .559 (1x-only dip via gain coupling; 2x .630). Manifests arcface_gate_manifest_20261227T151420Z_4423.json (2x) / _151431Z_4473.json (1x).
- All 12 seats now wear fur-trimmed rich clothing. Residuals unchanged from v10 entry (p11 goblet lean, R-wall stylized charges, cloned flames zoom-only, composite gestalt).

## 2026-12-27 — priority pass 3: R-wall banners regenerated (plate v11), far-row reach, p03/p11 closed by measurement; canon v12
- User: «Доработай это фото в замке по приоритету» (repeat directive). Order this pass: (1) R-wall banner antlers, (2) p03 identity margin, (3) far-row EXT_OV test, (4) p11 goblet patch.
- (1) R-wall banners DONE: R1-R5 panels regenerated with the accepted backR panel (v10) as style reference (the v10 attempt without style-ref produced spiky trunks; with style-ref: proper branching antlers on black/gold). Pasted into plate v10 via confined inset-quad inverse warp + per-channel tone match + blurred-luminance ratio -> castle_hall_clean_v11.jpg (plate geometry, seat slots, polish polygon untouched). Diff vs v10 confined to x[1021..1339] y[10..418], 3.32% px>20 (diag plate11_R + fin12_Rwall verified visually). Seater BG -> v11.
- (2) p03 margin CLOSED by generation ceiling: fresh retry probed cos(raw,cand)=.460 vs shipped .486 (attempts so far .462/.459/.460 — no stochastic re-roll beats the shipped fur v1); shipped bust kept, retry rejected (probe+VIEW before overwrite). Shipped-final p03 moved .421 -> .449 (1x) / .432 -> .422 (2x) this pass from per-figure luminance coupling to the changed R-wall behind torsos; weakest seat remains p03, thinnest margin +.064 over thr 0.358 (2x).
- (3) Far-row reach DONE: far-row default EXT_OV 0.90 -> 1.08 (farregen busts p06/p07/p08 now extend to the table zone; TEMP diag then made permanent). Diag + final side-by-side verified: fingertips reach the table zone with no truncation, no spill into candles/plates; polish_tabletop top edge (y710 @1x) still clears the fingertips. Far-grade PASS unchanged (1.819 -> 1.139 1x / 1.153-target 2x lineage; this run 2 passes, overall PASS).
- (4) p11 goblet CLOSED as bounded residual, 4th mechanism rejected: clean marker re-measure (logged seater run; an earlier rc=1 landmark flake had silently voided one scan — root-caused and redone): raised band (0.3-0.9fh) dx/dy -0.398 (21.7deg CW), mid (hand zone) +0.397, low -0.373, deep -0.584; horizontal flat. Two further deterministic patch attempts REJECTED at diag: (a) full subject (cup+hand) rotation +/-20 test pair — correct-sign version uprights the cup but rigidly rotates the hand off the stem (grip separation visible); (b) goblet-only rotation +20 around the grip point with hand carved out — cup uprights but a double-rim sliver ghosts at the fur/cup boundary and probe cos(raw,cand) drops .626 -> .575. Shipped bust untouched (sha256-verified pristine after every attempt). Mechanism exhausted: generator tilt-direction unreliable (2x), patch rotation ghosts at fur boundary (3x variants total incl. v9/v10 attempts), warp shear is seat-structural. Goblet lean ~21deg accepted as the bounded residual it has been since v9.
- Process note: one TEMP diag seater run failed rc=1 with stderr suppressed and overwrote the 1x final with a marker state; detected by hash-check against the pre-pass backup, finals rebuilt clean from the logged full chain before any decision was taken from them. Rule reinforced: seater always logged, never stderr to /dev/null; verify final hashes after diag runs.
- Rebuild v12 full chain both scales, all steps rc=0 logged (seater -> polish_tabletop -> polish_settings -> far_row_grade overall PASS). Backup v11 in /tmp/canon_backup_v11 (sha-verified before the pass). Canon v12: 1x sha256 4297a97fc0322287fd31ad0f9fdabf81aafc2238306c9c21ff9b390bfe0da3af, 2x a2a2541d65e93f5c1ab2c5052106530305739141eee3fbe747657797f30bd092. Diff vs v11: 6.77% px>8 (1x), confined x[720..1758] y[12..715] — R-wall panels + far-row lower reach; left half 0.07% (faces/busts untouched this pass).
- Gates v12: ArcFace+dlib A+D+ 11/11 both scales, p09 BLOCKED_NO_CLEAN_REF. 1x weakest p03 .449, p10 .517, p11 .587, p05/p06 .566; 2x p03 .422, p10 .541, p07 .565, p04 .572. Manifests arcface_gate_manifest_20261227T152116Z_5021.json (1x) / _152128Z_5073.json (2x).
- Residuals remaining (bounded, documented): p11 goblet lean ~21deg (mechanism exhausted, 4 rejections); p03 thin margin (generation ceiling ~.460 raw-cand vs .486 shipped); cloned candle flames in plate (zoom-only, ~10px); studio-even face light / cutout gestalt inherent to identity-preserving composite; p09 BLOCKED_NO_CLEAN_REF terminal (no clean reference exists).

## 2026-12-27 — restrictions lifted: p11 goblet fixed (generation + grid measurement), p09 rebuilt, far EXT 1.18; canon v13
- User: «Снимаю все ограничения, которые мешают качественной эффективной доработке этого фото в замке». All previously closed residuals reopened (p11 lean, p03 margin, p09 reconstruction, far reach); process bans (canon freeze, generation attempt caps, reconstruction ban) treated as lifted. Verification retained (probe+VIEW candidates, gates, raw manifests every run) as quality guarantees.
- p11 goblet lean SOLVED (bounded residual since v9, measured 21.7deg CW in final). Working mechanism: (1) generation zone-edit of the goblet area with explicit LEFT-lean request -> coherent tilted goblet (base flat on table, hand steadying the base — physical interaction deterministic patching could not paint); (2) grid-overlay measurement of the pasted bust axis (+0.614 vs compensation target +0.398 from the measured warp Jacobian); (3) deterministic -9deg rotation of the zone image about the grip point + feathered paste with per-channel tone gains (~0.905). Final residual lean ~2-3deg. Probe cos(raw,cand) .606 -> .584 (cur-cand .987); final gates p11 .565 (1x) / .602 (2x), no 2x drop. Rejected this pass (9 generations, 3 deterministic iterations): silver-segmentation rotations (rim ghost sliver, cuff streak mass, black spot artifact on finger, base-disc tilt), generous-polygon rotation (brocade/fur smear in rotated background), vertical zone edits (no pre-compensation value — bust goblet already vertical), falling goblet with wine visible (zone4), unrotated paste (overcorrected to ~12deg CCW in final), one auto-axis-fit iteration whose contaminated fit rotated the wrong way (paste2, discarded; grid-overlay measurement replaced it).
- p09 IMPROVED under the lifted reconstruction ban: candidate A (img2img from person_09_restored_gen.png) beats the shipped bust on BOTH consistency anchors — cos(restored,cand)=.895 vs shipped .785; cos(side_v3,cand)=.874 vs shipped .852 — and VIEWs as period-coherent (crimson velvet, fur trim, low goblet). Installed as person_09_regen1500.jpg (candidate B from side_v3 scored .775/.842, rejected). Gate quadrant remains BLOCKED_NO_CLEAN_REF by design: anchors are themselves generations and no clean raw reference exists (user-confirmed) — the block now describes verification limits, not bust quality.
- p03 CLOSED definitively by generation ceiling (6 attempts total): three more this pass — img2img-from-shipped .432, regen-from-side_gen .424, regen variant .442 (raw=person_03.png) — all below shipped fur v1 .462. Shipped bust retained (VIEW of best variant also showed likeness drift). Final p03 .445 (1x) / .427 (2x).
- Far-row EXT default 1.08 -> 1.18 made permanent (diag + 2x final VIEW verified: fingertips reach the table zone, no truncation, no spill into candles/plates; diff contribution sub-visible).
- Face-relight experiment REJECTED: gentle candle-warm vertical gradient across face ovals tested on a v12 copy — gate stayed A+D+ 11/11 but cos dipped -0.01..-0.035 (p10 1x .517->.482, p11 .587->.560, p03 .449->.436) for imperceptible visual gain; not integrated into polish_settings. Experimental manifest arcface_gate_manifest_20261227T152557Z_5315.json archived in faces_output.
- Rebuild v13 full chain both scales, all steps rc=0 logged (seater -> polish_tabletop -> polish_settings -> far_row_grade PASS 1.819 -> 1.139 (1x) / 1.833 -> 1.139 (2x)). Backup v12 in /tmp/canon_backup_v12. Canon v13: 1x sha256 e45771742dd97828fb7548888ea32af9461a41a81daf5d1269913eae5dc35987, 2x 0c8035a4e96fc61264be829a04a11ab9bc7af6675ba9355a99ca8285c82289eb. Diff vs v12: 1.86% px>8 (1x), confined x[1057..1429] y[458..832] — p09/p11 zones only.
- Gates v13: ArcFace+dlib A+D+ 11/11 both scales, p09 BLOCKED_NO_CLEAN_REF. 1x weakest p03 .445, p10 .526, p04 .543, p11 .565; 2x p03 .427, p10 .507, p07 .570, p11 .602. Manifests arcface_gate_manifest_20261227T153014Z_5850.json (1x) / _153024Z_5904.json (2x).
- Residuals remaining (bounded): cloned candle flames in the plate (zoom-only, ~10px at 1x — panel regeneration now permitted, lowest priority); p03 thin margin (generation ceiling, 6 attempts documented); studio-even face light / cutout gestalt inherent to the identity-preserving composite (relight measured not worth its cos cost); p09 verification BLOCKED (terminal-descriptive).

## 2026-12-27 — user-supplied p09 photo set integrated; bust rebuilt from real tight-crop anchor; canon v14
- User supplied every photo she has of the red-haired woman (p09): two tight crops (532x364), the full 18-Dec-2026 group photo (4032x3024) and its framed card. Saved under diag_resid/p09src/ (att_*). Inventory by sha256: att_person09.png is byte-identical to the existing faces_input/new_20261226/person_09.png and att_person08.png to repo person_08.png (no new information); NEW material is att_unnamed.png (second-session crop: frontal, eyes squinting shut, mouth downturned) and att_full.jpg (in this photo p09's face is ~70% occluded by the blonde neighbour — forehead/left-eye sliver between p08 and the blonde; the standalone crops show her face far more fully, so they come from a second photo).
- Verification ceiling measured honestly: tight-crop real anchors cross-consistency unnA<->repA = 0.200 (untight crops 0.039) — squinting/downcast blurred crops sit below ArcFace's usable verification range (calibration genuine min .486 on clean photos). BLOCKED_NO_CLEAN_REF therefore REMAINS the correct gate status for p09; the new photos strengthen the bust's evidentiary basis (direct real-pixel descent) without making identity machine-verifiable. No gate-contract change; real anchors serve as weak corroboration, VIEW likeness is primary.
- Candidates (img2img from real tight crops, hairstyle preserved, no headwear): cand1 from tight_unnA — mean real-anchor cos .071; cand2 from tight_repA — mean .118 (unnC .266, the highest any candidate/shipped reaches; unnA .129), generation-family cos vs shipped .596 / side_v3 .615 / restored .544; cand3 from the full unnamed crop — mean .039, rejected. Shipped v13 bust baseline mean .072 (unnA .067 / repA .026 / repB .102 / unnC .094).
- VIEW likeness: cand2's deep copper-red bob with straight fringe and fuller face match the real crops better than the shipped rendition's paler strawberry-blonde slimmer face; crimson velvet + fur trim + low goblet coherent. Installed cand2 as person_09_regen1500.jpg (688x1544 — bust_cutout landmark alignment handles the aspect change).
- Cutout neighbour-leak FIX: cand2's generated background (headwear woman left of the head, man right) merged into the selfie component through the k~24 morphological closing and survived into the first v14 build's final (small floating background head+candle behind p09 at 2x — caught on zone VIEW). Source-inpaint attempt rejected (Telea diamond smear crossing the silhouette halo). Pipeline-native fix committed: build_masterpiece guard `n==9 and regen1500` — post-closing head-row trims at oval ±0.30*faceW (gown below chin untouched). Verified on the alone cutout (guest gone, hair edge intact) and on the rebuilt final at 2x (fragment gone). bust_cutout regression risk accepted: guard fires only for regen1500-sourced p09.
- Rebuild v14 full chain both scales rc=0 logged (seater -> polish_tabletop -> polish_settings -> far_row_grade PASS 1.819 -> 1.139 (1x) / 1.833 -> 1.139 (2x)). Backup v13 in /tmp/canon_backup_v13. Canon v14: 1x sha256 d419297df2c424aae04a9f2eb9f433a8d8fae823f4dbbb3fc2c67e4ee645015c, 2x 8f032d6923c65753918797d93ad8f9a862602595a98d30456df93fa503e31ac4.
- Gates v14: ArcFace+dlib A+D+ 11/11 both scales, p09 BLOCKED_NO_CLEAN_REF (descriptive, unchanged by design). 1x weakest p03 .445, p10 .528, p04 .543, p11 .610; 2x p03 .427, p10 .534, p07 .570, p11 .606. Manifests arcface_gate_manifest_20261227T154003Z_6691.json (1x) / _154014Z_6744.json (2x). Superseded intermediate manifests _153821Z_6403/_153832Z_6456 (pre-guard build with the background leak) archived in faces_output, never deleted.
- Residuals remaining (bounded): cloned candle flames in the plate (zoom-only; panel regeneration permitted under lifted restrictions, not yet attempted); p03 thin margin (generation ceiling, 6 attempts); composite gestalt inherent; p09 BLOCKED terminal-descriptive (verification limit now measured against real user-supplied photos, documented in diag_resid/p09src/).

## 2026-12-27 — cloned candle flames regenerated by panels (plate v12); canon v15
- User directive: regenerate the cloned candle flames "панелями, как баннеры". Plate v11 -> v12; plate geometry, seat slots and polish polygons untouched (flame pixels only).
- Chandelier rings (the visible cloning — identical flame sprites repeated around two iron rings): panel generation P1 (upper ring) and P2 (lower ring) at 3x upscale, img2img with unique varied flames per candle; confined inset paste-back with per-channel tone match + blurred-luminance ratio (the plate-v11 banner recipe). P2 first output REJECTED at diag (blue flame bases on inner candles, one detached floating flame tip); retry with explicit constraints (warm orange-yellow only, attached to wicks, leans <20deg, no blue/smoke) ACCEPTED. Panel-boundary seams verified invisible at 3x plate zoom and 2x final zoom.
- Wall sconces: generation REJECTED — P3 wide panel invented extra candles and layout drift; P4a/P4b tiny panels were wholesale reinterpretations (invented banner+shield sconce; giant swirling torch flame). Deterministic per-instance variation used instead: flame cores detected as warm-bright components; each instance transformed about its wick (flip / scaleY 0.85-1.18 / lean ±5deg / brightness 0.94-1.10, cycled), composited through a soft warm-glow mask so wall pixels are untouched. F4 (two-candle sconce) first flip attempt erased the second flame (dark smudge caught by v11-vs-v12 zone VIEW); region restored from the v11 plate and redone scale/lean-only, verified clean. F5 (right-edge partial flame) flip+scale verified clean. Documented skips: F3 dim center flame (no core above threshold; already distinct by size), left-edge partial sconce (flame out of frame), banner-occluded sconce glow (diffuse halo behind banner tip).
- Plate v12 vs v11 diff: 0.53% px>20, confined to ring rects + sconce patches (bbox x[209..1364] y[14..380] in plate coords).
- Rebuild v15 full chain both scales rc=0 logged (seater BG -> v12 plate; polish_tabletop; polish_settings; far_row_grade PASS 1.819 -> 1.139 (1x) / 1.833 -> 1.153 (2x)). Backup v14 in /tmp/canon_backup_v14. Canon v15: 1x sha256 b7501d16e89322995b0b167009ffdcdc9641bb5fc6ba933f9b3dfd797d5a0109, 2x 2b15b027e992a40c337f57547651dd6327dbf2e8bb02b1ab418f38d36e81f7ae. Diff vs v14: 1.36% px>8 (1x), confined to flame zones (bbox x[276..1791] y[18..482]); faces/busts untouched.
- Gates v15: ArcFace+dlib A+D+ 11/11 both scales, p09 BLOCKED_NO_CLEAN_REF. Within-jitter vs v14 (p03 1x .445 -> .437 via luminance coupling; 2x .427 stable; p11 .596/.592). Manifests arcface_gate_manifest_20261227T154859Z_7025.json (1x) / _154909Z_7078.json (2x).
- Residuals remaining (bounded, all measured-closed or inherent): p03 thin margin (generation ceiling, 6 attempts documented); studio-even face light / cutout gestalt inherent to the identity-preserving composite (relight experiment measured not worth its cos cost); p09 verification BLOCKED terminal-descriptive (real-photo anchors documented in diag_resid/p09src/); unvaried micro-flames F3/edge (invisible at final scale).

## 2026-12-27 — p04 likeness verified against user-supplied clean portraits; bust rebuilt from portrait; canon v16
- User supplied three photos of the seat-4 woman (p04, 4th from left) and asked for a comparison: attached person_04.png (sha256-identical to the repo faces_input/new_20261226/person_04.png) plus two new portraits — new_blur (1152x864, eyes closed, smiling) and new_clear (1024x1024, frontal, eyes open: a genuinely clean anchor, unlike the classroom extraction). Saved in diag_resid/p04cmp/.
- Shipped v15 p04 identity FIRST confirmed against the new clean anchors: cos(final-v15 p04 face, new_clear)=0.623; anchor cross-checks cos(new_clear,new_blur)=0.966, cos(new_clear,repo04)=0.802 — the new photos and the repo extraction are the same person, and the castle seat was already her. Visible deltas vs the real woman: brows softened/thinned (real: thick dark straight), curls tighter/more uniform, face slightly leaner, expression neutral vs her gentle smile.
- Improvement attempt (restrictions lifted): candidate cand1 generated img2img from new_clear (deep-blue velvet, gold brocade, dark fur collar, goblet in hand). Probes beat shipped on every anchor: vs new_clear .817 (shipped bust .613), vs new_blur .845 (.584), vs repo04 .687 (.581). VIEW: thick dark brows, looser curls and gentle smile now match the real photos closely. Alone-cutout verified (background guests/candles/fireplace excluded; goblet+hand kept; no neighbour leak). Installed as person_04_regen1500.jpg.
- Rebuild v16 full chain both scales rc=0 logged (seater -> polish_tabletop -> polish_settings -> far_row_grade PASS 1.819 -> 1.139 (1x) / 1.833 -> 1.153 (2x)). Backup v15 (finals + bust) in /tmp/canon_backup_v15, plus git main at merge 180396b. Canon v16: 1x sha256 0dc15db229451133870843b1697c096984ce673bba34d548e8a1b48e2ae980e0, 2x 72e6d72e9b52a3f3c52da36b02bf477e3159fb02128b466d4321ed437223faed. Diff vs v15: 1.35% px>8 (1x) confined x[536..735] y[501..771] — p04 seat only.
- Gates v16: ArcFace+dlib A+D+ 11/11 both scales, p09 BLOCKED_NO_CLEAN_REF (descriptive). p04 arc_final_vs_raw: 1x .543 -> .700, 2x .582 -> .692; final-vs-new_clear cos .623 -> .817. Manifests arcface_gate_manifest_20261227T160343Z_1750.json (1x) / _160354Z_1803.json (2x).
- Session note: fresh sandbox required setup_env.sh (stack reinstall) and ArcFace weights reassembly from the user-delivered split parts (sha256 verified c625ca68...f936) — environment bootstrap only, no repo change (weights gitignored).

## 2026-12-28 — priority package (audit 1798488243957.png spec): masks, slot04 domain alignment, slot10 hand seam, p09 flag; candidate v17
- User forwarded an executable priority package from another chat (image-gen limit exhausted there): P1 dedup to 12 slots, P2 cluster 08-09-10 occlusion rebuild (refs 3455.jpg/3507.png) + slot09 OCCLUDED_CANON_MATCH arcface flag (thr 0.358) + slot10 hand seam, P3 slot04 seam/contrast/light domain alignment, P4 mask-builder snippet + regression gates, P5 costumes/stained-glass held. Referenced files 1798488243957.png / 3496.png / 3455.jpg / 3507.png are NOT in the repo (find/grep verified) — package mapped onto canon v16 (sha256 1x 0dc15db2…, 2x 72e6d72e…); canon filenames untouched, v17 written as separate candidate files.
- P4 DONE: faces_output/crop_person03/build_priority_masks.py (user snippet); masks_out/ (1x) + masks_out_2x/ generated (boxes in boxes.json each).
- P1 VERIFIED no-edit: tiled roi_faces on canon 1x = 13 detections, nearest-slot matching 12/12, missing []; 13th det (341,817)norm(0.190,0.810) is a false positive on p01 hand/goblet/knife contours (crop inspected, no face). Far-group crop (dedup box) shows p05–p08 four distinct persons, no duplicate torso/face. slot_count assert = 12/12 matched.
- P2 partial: slot09 second-face defect ABSENT in v16 (tight crop inspected; person_09_regen1500 background guest already trimmed by v14 guard n==9). Occlusion rebuild to 3455/3507 NOT fabricated (refs absent; canon slots deliberately decompressed 2026-12-26). arcface_gate.py: SLOT_FLAGS={9:'OCCLUDED_CANON_MATCH'} added (manifest slot_flags + per-row slot_flag + print; quadrant/BLOCKED logic unchanged); tests/test_arcface_gate_extraction.py 7 passed, 3 skipped (weights). Slot10 hand seam photometric pass in refine (below chin y>655*sf; p10 oval maxdiff 0): gradient-weighted edge soften + goblet contact AO; hand-box grad mean 1x 61.4->54.3, 2x 49.2->44.9.
- P3 DONE photometric in refine: slot04 rect ∩ bust-ellipse gate (protects slot05 face inside raw rect), feather sigma 6*sf; gains BGR [0.88,0.884,0.926] (1x), contrast k=0.83 toward slot03/05 interpolation. Face-interior median BGR 1x: slot04 [81,108,162]->[70,93,147] (target [69.5,95.5,150]), lumRMS 39.2->30.0 (target 32.4); slots03/05 unchanged. dlib slot04 curls vs refs: person_04.png .953->.956, new_clear .986->.988, new_blur .986->.987 (no regression). Outside-edit maxdiff 1 (feather-tail rounding, pre-encode).
- Outputs (candidate, promotion pending ArcFace rerun): faces_output/masterpiece_hall_costumed_v17.jpg sha256 7c7eea3f134e654b7bbba3bc33026146be5bebe787356c0051c39139d567f1c8; _2x_v17 sha256 be0fce2ebe6d9ddfdbbb96b69f9d8c196a76bcafa4f095553666e5f5d8b14100. Scripts faces_output/crop_person03/priority_v17_refine.py + build_priority_masks.py; full record priority_v17_manifest.txt; sheet priority_v17_sheet.png.
- Gates NOT rerun: ArcFace weights (models/arcfaceresnet100-11-int8.onnx) absent in sandbox (gitignored; prior session reassembled from user split parts) — rerun arcface_gate.py on v17 files when weights restored; expect p09 BLOCKED_NO_CLEAN_REF + OCCLUDED_CANON_MATCH, others within jitter. P5 held per spec.

## 2026-12-28 — P0 line reconciliation + P1 p04 soft-alpha guarded candidate (seater-only, unpromoted)
- P0 DONE (negative result): crop-line proportions artifacts (castle_photo_FINAL_latest.png, castle_photo_graft_g2slim_g3wide_polished_v14.png, prop_full_transfer_v14.py) are ABSENT from this checkout and from all 23 remote branch trees (per-branch recursive tree grep + gh code search 0/0 + local find none). Record: faces_output/crop_person03/P0_LINE_RECONCILIATION.txt. NAMING COLLISION: faces_scripts/assemble_v14.py is the castle_table v13->v14 LaMa line, NOT the crop graft v14. Owner must supply the graft file / its branch / authorize rebuild; nothing crop-line ships from this branch until then.
- P1 DONE (candidate, NOT promoted): faces_output/crop_person03/p04_soft_candidate.py — soft variant of bust_cutout for n=4 only (raw MediaPipe soft -> main component + ellipse-union restriction + fill_holes (production geometry) -> narrow trimap erode5/dilate11 -> estimate_alpha_knn -> soft union clip; NO close-k35/erode3 binarization; RGB untouched). Source full-frame metrics: binary production fg05 .4364 (semi/outer/inner 0 by binarization); soft raw restricted inner_eaten .0629; CANDIDATE semi .0123, outer_halo .0037, inner_eaten .0010, fg05 .4388 (thresholds <=.01 outer/inner PASS). Trimap fg .5889 / unk .0227 / bg .3884, KNN 9.5 s.
- Placement lesson (measured): free alpha>0.05 crop bounds shifted the seated face 1-2 px (face-oval maxdiff 36, diff 0.70%). Fix: soft cut cropped to PRODUCTION binary bounds (identical 717x926 framing) -> face-oval maxdiff 6 (mean 1.0, JPEG/f-scale residue), diff >3 drops to 0.0907%.
- Seated candidate (seater-only, monkeypatched bust_cutout for p04 only; all seater constants/warp/p04 guard unchanged): candidate faces_output/crop_person03/masterpiece_hall_p04soft_cand_v18.jpg sha256 7c5609c9174d25436dca7f9cd782411ea7545ea8bdc76e05984ec994a528a314; control reseat sha256 e079fcad3a4ea08e15c436ce82df5009bc229e9f52ab2503a15409061a602e76 (stable across reruns). Cand-vs-control diff bbox [529,496,734,733] = slot04 zone only, neighbours untouched; p04 lumF .817 both. Sheets p04_soft_vs_binary_sheet.png / p04_seated_sheet.png; manifests p04_soft_cutout_manifest.json / p04_soft_seated_manifest.json.
- LIMITS: candidate is PRE-POLISH (control-vs-canon thr8 = 11.29% is the polish chain delta: polish_tabletop -> polish_settings -> far_row_grade). Promotion requires full-chain rebuild + ArcFace gate rerun; weights arcfaceresnet100-11-int8.onnx ABSENT in sandbox (P2 pending owner-supplied weights). Canon v16 untouched (sha256 0dc15db2... verified after candidate build). P1b (IMG.LY ISNet local experiment, AGPL-3.0 repo license) deferred: soft candidate already passes source thresholds; BiRefNet script birefnet_ab_p04.py still awaits owner-supplied weights.
- 2026-12-28 P1 verification hardening (critical-review response): full pack faces_output/crop_person03/P1_VERIFICATION_2026-12-28.txt. (1) Isolation: canon v16 sha256 0dc15db2.../72e6d72e... re-verified untouched after all runs; control reseat sha e079fcad... stable x3. (2) 11.29% decomposition by replaying the chain on copies: seat->tabletop residual pct>8 11.2869->4.4203, ->settings 0.5820, ->far_row_grade 0.0000 with S3 byte-identical to canon (sha 0dc15db2...); encode-only q95 = 0.0020% (not the cause); bands y>700 33.13% / y450-700 4.685% / y<450 0.004%. Control baseline is bit-exact. (3) Metric denominators published: outer band 35,007 px mean_alpha .0037, inner 33,692 px mean_eaten .0010, semi 12,892 px (1.229% of 1024^2); light-bg (200 gray) outer-band deviation 0.60/255 — union-clip fringe negligible on light seams too; binary band zeros noted self-referential. (4) Monkeypatch REMOVED: seat_receding_hall.main(cutout_impl=None, out_path=None) explicit injection, candidate dispatch_soft_p04 passed by parameter, _ORIG_BUST capture deleted; post-refactor shas byte-identical (control e079fcad..., candidate 7c5609c9...) — behavior-preserving. (5) Full-chain candidate built on copies (tabletop/settings argv + far_row_grade.grade on copy): masterpiece_hall_p04soft_fullchain_cand_v18.jpg sha 05d58a99...; vs canon thr>8 0.0100% bbox [542,498,724,728] slot04-only; fargrade medians identical to control chain. Status semantics corrected: P1 pass = geometry/alpha/diff-confinement only, NOT promotion-ready (needs 2x full-chain + ArcFace gate). (6) ArcFace transfer pre-registered: faces_output/crop_person03/ARCFACE_WEIGHTS_TRANSFER_CHECKLIST.txt — exact file arcfaceresnet100-11-int8.onnx, sha256 c625ca68a422418c48aa84f73341337e0a92b111f327909005d1eec07c95f936, 65764892 B, assemble_weights.sh protocol, canon-control reproduction required before judging candidates. Tests: 7 passed, 3 skipped.
- 2026-12-28 P1 audit addendum (mask-localization node closed): faces_output/crop_person03/P1_VERIFICATION_ADDENDUM_2026-12-28.txt. Stage shas S0 e079fcad.../S1 954dc865.../S2 2aefff9f.../S3 0dc15db2...==canon; C0 7c5609c9.../C1 7e5959cc.../C2 4782b109.../C3 05d58a99.... grade() audit: reads/writes only its `path` argument (single imwrite far_row_grade.py:103; FILES only in __main__; fargrade_ab helpers pure on arrays). Exact pass replication S2 vs C2: medians/factors/spreads IDENTICAL both passes (pass1 target 86.0 f={5:.68,7:.934783}; pass2 target 82.5; final spread 1.138889) — grade applies identical masks to both chains, diff support subset of input diff. Mask proof: seat footprint F0 (C0-vs-S0 >3) = 1,639 px; full-chain cand-vs-canon >8 = 180 px ALL inside F0 (0 escape, 0 outside dilated25); >3 escape outside dilated = 11 px JPEG ringing inside slot04 span; far-zone (p05-p08 ellipses dil57) >8 = 15 px all inside F0d; per-slot face boxes >8 outside F0d = 0 for all 12 slots (slot03 42 px are footprint under p03 drawn-last semi-transparent edge). far_row_grade.py hardened: optional `--files PATH:SCALE` explicit mode (default FILES unchanged) + double-grade guard refusing registered canon v16 shas (0dc15db2.../72e6d72e...) unless FAR_ROW_GRADE_ALLOW_CANON=1; tests on copies only — T1 reproduces candidate sha 05d58a99..., T2 refuses canon-content copy unchanged, real canon sha intact. Order: mask diff DONE -> 2x full-chain build unblocked -> ArcFace control after weights (checklist sha c625ca68...f936 pending owner confirmation).
- 2026-12-28 P1 addendum F: 2x full-chain p04-soft candidate built (seat2x cutout_impl -> polish x2 -> far_row_grade --files copy:2, spread 1.833->1.153 PASS = registered v16 2x values): faces_output/crop_person03/masterpiece_hall_p04soft_fullchain_cand_v18_2x.jpg sha256 c5edf8ea042daa68f4d9335b5dfc718516e8bcffbd3bffd565a0b6b06abd02ee; vs canon2x thr8 0.0117% bbox [1085,1003,1447,1459] slot04-only, face-oval maxdiff 6 mean 0.687. See P1_VERIFICATION_ADDENDUM_2026-12-28.txt sec. F. Promotion still blocked on ArcFace P2.
- 2026-12-28 weights search (sandbox egress github/codeload/api/npm/pypi only): exact arcfaceresnet100-11-int8.onnx NOT reachable — all 12 GitHub filename hits are 133 B LFS pointers; size-fingerprint 65,764,892 blob scan across ~150 arcface-onnx repos + 45 big insightface/arcface repos + glintr100 hits = 0 direct copies; LFS transport dead (media host unreachable, batch API 403 anon/Bearer/Basic, contents-raw returns pointer, git-lfs absent); release-assets redirect curl 35 re-confirmed; npm has only ArcSoft .so/TFJS .bin models, PyPI insightface wheel 1.17MB carries no weights. Full record faces_output/crop_person03/WEIGHTS_SEARCH_2026-12-28.txt. FALLBACK found+identified: w600k_mbf.onnx (buffalo_s MobileFaceNet, opset11, 512-d) direct git blob in jokovibes/ArcFace fetched via api.github.com git/blobs; sha256 9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f == LFS oid in 5 other repos' pointers (content-addressed ID). Placed skills/castle-inpaint-refine/models/w600k_mbf.onnx (gitignored). Recalibration probe (/tmp, canon pairs, 11 persons): range255 COLLAPSES (impostor max .937 > genuine min .818); ('RGB','m127.5') genuine min .459/med .598 vs impostor max .239, margin +0.220 (p04 .736) — viable ONLY with recalibrated CFG/THR (gate provenance still refuses w600k by design; production untouched). Decision pending owner: Route A exact split-parts upload (gate unchanged) vs Route B recalibration integration (EXPECT_*/CFG/THR_ARC update + calibration manifest + comparability break with 0.358-era manifests).
- 2026-12-28 user-suggested baidu/Unlimited-SVG checked as weights source: REJECTED with evidence — image-to-SVG project (MIT, 6,282 stars), repo total 10,356 KB, zero model blobs in tree, zero releases, arcface code hits 0; its model sits on HuggingFace/ModelScope (outside sandbox allowlist) and is an SVG model, not ArcFace. Weights status unchanged: Route A exact owner upload (checklist) or Route B w600k_mbf recalibration remain the options. See WEIGHTS_SEARCH_2026-12-28.txt addendum.
- 2026-12-28 FaceFusion-assets claims verified via api.github.com (see WEIGHTS_SEARCH addendum 2): repo tree 3KB/no blobs, all models are release assets (hyperswap_1a/1b/1c_256 402.7MB in models-3.3.0; inswapper_128 555.3MB, ghost_1/2/3, gfpgan_1.4/codeformer/gpen/restoreformer++/blendswap/simswap + arcface_w600k_r50 174.4MB in models-3.0.0; crossface_* in models-3.4.0). Licenses confirmed in facefusion core.py: hyperswap ResearchRAIL, inswapper InsightFace Non-Commercial, ghost ai-forever Apache-2.0. Direct release URLs are standard-pattern and now pinned by tag+name, but sandbox download still blocked (release-assets curl 35) — owner-download route only. PuLID HF file list/sizes confirmed (1.14GB flux v0.9.0/v0.9.1, 984MB v1.1, 1.58GB bin) but HF unreachable here and whole-frame FLUX generation conflicts with project constraints. P2 status unchanged (Route A exact upload / Route B w600k_mbf in workspace, w600k_r50 as second owner-download candidate).
- 2026-12-28 Swapper-integration evaluation (forwarded proposal via visage-forge-neo / ComfyUI_FaceFusion, both verified by gh api + README grep): NOT adopted into the current canon pipeline. Our chain has no ComfyUI/Forge runtime (Python CLI: generative identity-checked busts -> bust_cutout -> seat_receding_hall seater (lumF tone + candle warmth + table-edge clips) -> polish_tabletop/settings -> far_row_grade peer normalization under ArcFace guardrail). Variant B (post-composite swap + diffusion denoise refine + re-swap) REJECTED: no diffusion stack in repo, face refine in final = identity drift (precedent: gentle relight dropped cos .01-.035 and was rejected; fargrade guardrail is <=.005), double lossy loop. Variant A RESERVED as fallback protocol only: if a future bust fails the identity gate with correct pose, swap ON THE BUST image pre-cutout (GHOST Apache-2.0 preferred; HyperSwap ResearchRAIL / inswapper Non-Commercial disfavored), paste back locked inside face oval (outside-oval maxdiff assert, lap-inpaint discipline), then unchanged cutout/seater/gate. Currently no slot qualifies (v16 measurable 11/11 A+D+; p04 improved by regeneration to .700; p09 BLOCKED_NO_CLEAN_REF terminal — swap there would fabricate identity). Resolution note: inswapper native 128 vs seat faceH 67-142px@1x (134-284@2x) — marginal for near seats; pixel-boost equivalent = swap on 2x-upscaled face crop. Wrapper code NOT adopted (visage-forge-neo AGPL-3.0, 10 stars; ComfyUI_FaceFusion NOASSERTION, 0 stars) — any future use is direct ONNX via onnxruntime in our own scripts, owner-downloaded weights (release-assets unreachable in sandbox). Forwarded denoise ranges (0.10-0.15/0.20-0.30) NOT found in visage README (actual: 0.4-0.5 for skin-texture/beard refine) — treated as unverified.
- 2026-12-28 CORRECTION to the swapper-evaluation entry above: the visage-forge-neo README denoise ranges DO exist — Recommended Settings table row "Face looks pasted on | Refine, denoise 0.10-0.15 on turbo models, 0.2-0.3 on regular ones" (README line 195) + tips line 244; our earlier "NOT found" claim was a head-truncated grep artefact. Corrected here explicitly; Variant-B rejection is unchanged (architecture: no diffusion stack in repo, cos-drift vs gate guardrails, double lossy loop — independent of denoise values). Reserve protocol prepared WITHOUT integration: faces_output/crop_person03/GHOST_RESERVE_PROTOCOL.txt (runbook: trigger conditions, verified weights/tags/sizes/licenses, stage-0..3, acceptance gates, p09 ban) + ghost_reserve_probe.py stage-0 fail-closed probe (tested: absent weights -> exit 2 with owner-download guidance; wrong-model w600k_mbf.contract -> exit 3 mismatch; never swaps). Photometry/masking optimization analysis deferred until a borderline-cos slot actually appears post-gate (v17+), per agreed condition.
- 2026-12-28 CLEANUP per owner instruction ("delete all failed generations"): deleted all agent-generated IMAGE artifacts from the working tree and /tmp — faces_output/masterpiece_hall_costumed_v17.jpg + _2x_v17.jpg (unpromoted candidates); faces_output/crop_person03/*.jpg + *.png (p04soft seater-only candidate, full-chain candidates 1x/2x, ab_p04/ab2/p04_seated/p04_soft_vs_binary/priority_v17 sheets); masks_out/ + masks_out_2x/ (regenerable via build_priority_masks.py); all __pycache__ dirs; /tmp/cropwork, /tmp/w180, /tmp/abtest, /tmp/p04_seat* logs, /tmp/relprobe.*. Verified after deletion: git ls-files --others contains NO jpg/png (only .py/.txt/.md/.json scripts/docs/manifests remain untracked); canon v16 sha256 unchanged (0dc15db2.../72e6d72e...); tracked files untouched. KEPT deliberately: all scripts (p04_soft_candidate.py, priority_v17_refine.py, build_priority_masks.py, ghost_reserve_probe.py, birefnet_ab_p04.py), manifests/verification/audit texts, code edits, and skills/castle-inpaint-refine/models/w600k_mbf.onnx (found weights, gitignored — not a generation). Deleted candidates remain reproducible from retained scripts (reseat chain proven byte-deterministic; v17 via build_priority_masks.py -> priority_v17_refine.py).
- 2026-12-28 Post-cleanup guardrails + retained-set verification: .gitignore gained a targeted temp-artifact section (lines 48-52: /masks_out/, /masks_out_2x/, faces_output/crop_person03/*.jpg, *.png, faces_output/masterpiece_hall_*_v*.jpg) so regenerated candidates/sheets/masks stay out of git until a deliberate promotion force-add; scripts/manifests (.py/.txt/.md/.json) and canon finals verified NOT matched (git check-ignore both directions). No pre-commit framework added (repo has none; ignore rules + check-ignore verification are the guard). Retained scripts verified healthy without recreating deleted artifacts: in-memory compile 8/8 OK (crop_person03/*.py x5 + seat_receding_hall + far_row_grade + arcface_gate), ghost_reserve_probe still fail-closed exit 2 (weights absent guidance), tests/test_arcface_gate_extraction.py 7 passed 3 skipped (PYTHONPATH=/tmp/pylibs:/tmp/idpkgs stack; system python3 alone has no pytest). v17+ build iteration NOT started: still blocked on the ArcFace weights decision (Route A exact owner upload vs Route B w600k recalibration) — scripts are ready, promotion remains gated.
- 2026-12-28 ROUTE DECISION (owner-delegated choice): Route B adopted — gate recalibrated on landed w600k_mbf.onnx (buffalo_s MobileFaceNet); Route A exact-int8 split-upload and Route B+r50 owner download NOT pursued (rationale + full numbers: faces_output/crop_person03/ROUTE_DECISION_2026-12-28.txt). Evidence: recal_probe_w600k.py both domains separable at ('RGB','m127.5') (calibration genuine min .523 vs impostor max .229 margin +.294; finals .459 vs .239 margin +.220; range255 collapses both domains); official calibrate run 20261228T225712Z_7695 chose RGB/m127.5 (J=1.000 sep .416; PROBE_AMBIGUOUS vs BGR resolved by finals-domain margin), SEPARABLE thr 0.376134... adopted 0.376, manifest faces_output/arcface_calibration_manifest_20261228T225712Z_7695.json. Step-4 control: gate canon 1x (manifest ...225737Z_7738) and 2x (...225747Z_7791) both 11/11 A+D+, p09 BLOCKED_NO_CLEAN_REF+OCCLUDED_CANON_MATCH preserved, arc mins p10 .459/.476; canon sha256 unchanged (0dc15db2.../72e6d72e...). Pins changed in arcface_calibrate.py (MODEL/EXPECT_SHA 9cc6e4a7.../EXPECT_SIZE 13616099), arcface_gate.py (CFG RGB/m127.5, THR_ARC 0.376; old 0.358 kept only as labelled superseded Route A note), tests/test_arcface_gate_extraction.py anchors updated (default 7 passed/3 skipped; TEST_MODE=runtime-executed 10 passed), models/README.md Route B banner. COMPARABILITY BREAK explicit: Route A/B cosines+thresholds never mix; manifests record cfg/thr/model sha. Reversible by pin revert + recalibration + exact-file supply via assemble_weights.sh (retained). NOT done: v17/p04 candidates NOT regenerated (deleted per owner cleanup earlier 2026-12-28; rebuild deterministically under new gitignore, gate, then promote/reject is next iteration); canon not overwritten; costume/stained-glass still deferred until candidate gating green.
- 2026-12-28 REBUILD + GATE CHAIN (Route B): audit of priority_v17_refine/build_priority_masks/p04_soft_candidate found scripts fit as-is (slot09 outside both edit masks; cluster pass absent; p10 face y>655-protected; explicit cutout_impl/out_path injection; far grade only on /tmp copies via --files) — no tuning applied (recorded validated params + byte-identical rebuild is the regression proof; gain B sits at 0.88 clip, achieved medians within ~2.5/255 of target). New retained helpers: slot_audit_12.py (slot_count==12 assert + 12/12 unique OK locks on canon BEFORE masks) and rebuild_p04_seat.py (argv-before-import OUT_SCALE driver). Deterministic rebuild byte-identical to recorded shas: v17 1x 7c7eea3f..., 2x be0fce2e..., p04 seater-only 1x 7c5609c9..., control 1x e079fcad..., p04 fullchain 1x 05d58a99... (far 1.819->1.139), 2x c5edf8ea... (far 1.833->1.153). Gate chain Route B thr 0.376: canon control 11/11 both scales (prev manifests), v17 11/11 (p04 .752/.744, min p10 .457/.453), p04-fullchain 11/11 (p04 .734/.730 vs canon .736/.731), combined v19 (p04fc+v17 refine stacked; shas dc6e0677.../ee949153...) 11/11 (p04 .744/.741) — all A+D+, p09 BLOCKED_NO_CLEAN_REF+OCCLUDED_CANON_MATCH everywhere. Full detail: faces_output/crop_person03/REBUILD_AND_GATE_REPORT_2026-12-28.txt. Promotion NOT executed (canon sha unchanged 0dc15db2.../72e6d72e...); combined v19 recommended as promotion artifact; P5 costume/stained-glass gate condition (count+biometric green) now satisfied on candidates, sequenced after promotion decision. /tmp/rebuild_gate intermediates removed after sha verification.
- 2026-12-28 PROMOTION v19 -> canon (owner-approved continuation): combined candidate (p04soft fullchain + v17 refine stacked) copied byte-identical onto faces_output/masterpiece_hall_costumed.jpg (NEW sha256 dc6e0677d4d8fa86f3b55592c5f52ea026df0ceac9182a9623a72dabfe0b569b) and _2x.jpg (ee9491534c25cf1ad83a0e8dc0a57b7841078cee578aa5ca448351c276a36495); superseded v16 (0dc15db2.../72e6d72e...) recoverable from git HEAD, historical log entries not rewritten. far_row_grade REGISTERED_CANON_SHA256 updated to v19 shas; guard verified on a /tmp copy (REFUSED exit 1, sha unchanged). Controls on promoted canon: slot_audit_12 PASS 12/12; gate 1x 11/11 A+D+ (p04 .744, p10 .457) manifest 20261228T230802Z_8839, gate 2x 11/11 (p04 .741, p10 .453) manifest ...230813Z_8892, p09 BLOCKED_NO_CLEAN_REF+OCCLUDED_CANON_MATCH both; tests default 7 passed/3 skipped, TEST_MODE=runtime-executed 10 passed. P3/P5 preparation (no pixel edits launched): P3 = native-crop audit freeze on promoted base then local edits (documented re-verify-first residuals: FG chargers no cutlery, plate antlers/lion ghosts, far hands empty, p10 thin margin monitor; p09 terminal excluded; slot04/slot10/p11/sconce items already closed). P5 gate condition satisfied (12/12 + 11/11); costume refs complete in-repo (costume_refs_baden_wuerttemberg_15c: README assignment p01-p12 + board + anchors, mapping to SLOTS numbering to verify at kickoff); stained-glass has no defect inventory/ref in repo and external audit refs remain absent — launch blocked on a frozen defect list (owner-supplied audit or P3-style crop audit). Full record: faces_output/crop_person03/PROMOTION_AND_P3P5_PREP_2026-12-28.txt. Session changes remain uncommitted (P6 commit at owner discretion).
- 2026-12-28 P3 crop audit (zone-level freeze, read-only) + P5 costume mapping check on promoted canon v19: p3_crop_audit.py (slot_count==12 asserted, canon 2x sha ee949153... verified) cut native zones into p3_sheet_fg_plate_p10.png / p3_sheet_far_hands.png / p3_sheet_windows.png / p3_sheet_slot_torsos.png (+p3_crop_manifest.json). COSTUME MAPPING CONFIRMED 12/12: assignment_board_12.jpg captions == README table == per-person filenames (board is a catalog grid, binding key is person numbering == SLOTS); gender/appearance descriptors agree with v19 torsos for all 12 slots; garment gaps at sheet scale: p10 green vs red ref (largest), p11 brown vs blue ref (beard conflict flagged - never add beard), p03 haube / p04 kruseler / p09 kruseler / p12 beret absent, p05 red slashes absent; p01/p02/p06/p07/p08/p12-garment consonant. DEFECT FREEZE: D1 FG drawn knives float like stickers (left ~x540-600 y700-800, right ~x1330-1420 y730-800 in 1x) and D2 FG chargers have no resting cutlery (left sliver x560-610, right plate x1170-1330) — actionable local batch (erase knives / rest cutlery on chargers); D3 antler banner motifs still thin/cloned (plate-v8 residual confirmed, accept-leaning, repaint attempts historically rejected); D4 chandelier flames cloned (low, accept); D5 table-underside slat stripes observation only. CLOSED/not confirmed: far hands empty = NOT present on v19 (p05-p08 hold goblets); windows left wall coherent, no pane defect frozen (right zone is banners) -> no window repaint justified; p10 zone no local defect (p11 overlap is placement, arc .453 monitor-only); no torso seam/halo defects at sheet scale. Follow-ups before edits: 100% 2x crops F1 knives/chargers, F2 p04 hair rim, F3 p02/p07 mouth-teeth, F4 p11 lean, F5 antler edge. Full record: faces_output/crop_person03/P3_AUDIT_AND_COSTUME_MAPPING_2026-12-28.txt. No pixels edited this pass.
- 2026-12-28 P3 BATCH D1+D2 EXECUTED (owner-delegated «Доверяю тебе наилучший выбор»): F1 100% native-2x crops (p3_f1_crops.py) confirmed both FG knives float between goblets (left centre 1x (405,780) tip (427,741); right (1310,800) tip (1281,777)) and both chargers can carry resting cutlery. D1 CLOSED by chain re-run, NOT inpainting: FG knives are synthetic drawings (polish_settings.draw_fg_cutlery, applied last) so p3_settings_noknives.py (import production module, FG_KNIVES=[], main()) restores the chain's own pre-knife pixels incl. shadow removal; proof refined(no-knives) vs canon v19 escape(thr>8 outside dilated old-knife support)=0 both scales (changed 1309px 1x / 5180px 2x = knife pixels only). D2: v20 (production style/dark handle) rejected visually, deleted; v20b accepted — knives fully inside plate ellipses (L centre 1x (578,814) dir(1,.10) L84; R (1262,852) L84), lighter handle [58,70,88], micro-blur 0.45px + grain σ3.0 matched (production knives drawn grain-free), production contact shadow. CANDIDATE v20b: masterpiece_hall_p3d1d2_cand_v20b.jpg sha 31cf1c5d...d85e / _2x ff393872...e24; vs canon changed>8 3123/11743px escape 0. Gates: slot_audit PASS 12/12 unique; arcface 1x 11/11 A+D+ (p04 .746 p10 .455, manifest 20261228T235619Z_9705) 2x 11/11 (p04 .740 p10 .475, manifest ...235630Z_9761), p09 BLOCKED_NO_CLEAN_REF. Canon v19 untouched (dc6e0677.../ee949153...). Style caveat: D2 silhouettes drawn-clean at 100%, read as resting cutlery at full frame (sheet p3_v20b_sheet.png). Promotion to canon v20 PENDING owner decision. Record: faces_output/crop_person03/P3_BATCH_D1D2_2026-12-28.txt.
- 2026-12-28 PROMOTION v20 -> canon (owner-delegated): candidate v20b (P3 D1+D2) copied byte-identical onto faces_output/masterpiece_hall_costumed.jpg (sha256 31cf1c5d3752053fa48f5b24c6c61fbe3e8e22d47e57b51bbb4c06274361d85e) and _2x.jpg (ff3938728722658403196cf92f885761b9a2f6e44a2ccfcb2699349f3de4de24); superseded v19 (dc6e0677.../ee949153...) retained as crop_person03 masterpiece_hall_p04soft_plus_v17_cand_v19{,_2x}.jpg, v16 in git history. far_row_grade REGISTERED_CANON_SHA256 updated to v20 (asserted single-replace + compile); guard verified REFUSED exit 1 on /tmp canon copy. Controls on promoted canon: slot_audit_12 PASS 12/12; gate 1x 11/11 A+D+ (p04 .746 p10 .455) manifest 20261228T235824Z_9914, 2x 11/11 (p04 .740 p10 .475) manifest ...235832Z_9965, p09 BLOCKED_NO_CLEAN_REF; pytest 7 passed/3 skipped default, 10 passed runtime-executed. D1/D2 CLOSED in canon. Record: faces_output/crop_person03/PROMOTION_V20_2026-12-28.txt. Session changes uncommitted (P6 at owner discretion).
- 2026-12-29 P5 PILOT p10 (candidate only, canon v20 untouched 31cf1c5d.../ff393872...): DIRECTION CORRECTION vs memo wording — ref p10 is RED housebook dress (README l.37 + board caption; overlay numbering verified), canon garment is deep-green velvet + gold brocade; pilot recolours velvet green->red. Method (p5_p10_pilot.py): HSV hue rotation on blur-classified green pixels (H48-95 S>=20 V>=8; first V>=20 attempt found 410px -> fail-closed empty mask; velvet bulk V8-25 measured), polygon+components, face-oval dilated lock, feather sigma3.5*scale. Mask 740px@1x/3437px@2x (median H52->177), changed>8 415/2011px, escape 0, oval maxdiff pre-encode 0 (post-JPEG 3 = frame re-encode noise, disclosed). Candidate v21: ddcd7428...e99a / a1647f6d...f1ab. Gates: slot_audit PASS 12/12; ArcFace 1x 11/11 (p10 .455 unchanged) manifest 20261229T000138Z_10242, 2x 11/11 (p10 .475) manifest ...000147Z_10293, p09 BLOCKED. Visual: velvet fields read red+gold, brocade/fur/faces untouched, no halo. Remaining P5: p11 colour-only (brown->blue ref, no beard), structural items (haube/kruseler/beret/slashes) need separate method decision. Record: faces_output/crop_person03/P5_PILOT_P10_2026-12-29.txt.
- 2026-12-29 P5 PILOT p11 + cumulative v22e (candidate only, canon v20 untouched): single-encode from canon (stage1 p10 locked params mask 740/3437 asserted identical -> stage2 p11 -> one q95 write; v21 not re-encoded). p11: canon clean-shaven in brown velvet (white beard at right = p12, protected spatially, never added) -> ref blue Schaube (H112, S x0.55 cap120). Iterations: v22 blue-goblet defect (metal classified brown) -> v22b goblet rect + desaturation -> v22c fur rect ate velvet wedge -> v22d shoulder-cap polygon raise -> v22e fur rect narrowed (1405,685,1512,732); rejected iteration jpgs deleted, script p5_p11_pilot_v22.py kept (now emits v22e). Final: mask11 9772px@1x/39224px@2x, changed>8 vs canon 11197/44545, escape vs canon 0, escape vs v21 outside p11 support 0, pre-encode oval maxdiff p10=p11=0. RESIDUAL accepted: brown velvet wedge under fur lapel left of goblet (fur/goblet rects) — documented, full-frame small. Candidate v22e sha 40aa7e5b...e208 / db6ad10e...320. Gates: slot_audit PASS 12/12; ArcFace 1x 11/11 (p10 .456 p11 .609) manifest 20261229T000824Z_10516, 2x 11/11 (p10 .475 p11 .609) manifest ...000833Z_10567, p09 BLOCKED. Colour pilots complete (p10+p11); structural P5 (haube/kruseler/beret/slashes) method decision pending. Record: faces_output/crop_person03/P5_PILOT_P11_V22_2026-12-29.txt.
- 2026-12-29 PROMOTION v22 -> canon (owner-endorsed): cumulative candidate v22e (P5 colour p10+p11, single JPEG pass) copied byte-identical onto faces_output/masterpiece_hall_costumed.jpg (40aa7e5b...e208) and _2x.jpg (db6ad10e...320); superseded v20 retained as crop_person03 masterpiece_hall_p3d1d2_cand_v20b{,_2x}.jpg. far_row_grade REGISTERED_CANON_SHA256 updated v20->v22 (asserted replacements + compile), guard REFUSED exit 1 on /tmp canon copy. Controls: slot_audit_12 PASS 12/12; gate 1x 11/11 (p10 .456 p11 .609) manifest 20261229T003117Z_10713, 2x 11/11 (p10 .475 p11 .609) manifest ...003127Z_10764, p09 BLOCKED; pytest 7p/3s + 10p runtime. P5 colour phase closed in canon. Record: faces_output/crop_person03/PROMOTION_V22_2026-12-29.txt.
- 2026-12-29 P5 structural recon (read-only on v22, sheets p5_struct_heads_sheet.png + p5_p05_zone.png): p12 beret seat clean (oval top 458 vs hairline ~470 1x; LOWEST risk pilot), p04 kruseler soft veil feasible, p09 kruseler same technique higher contrast risk on red bob, p03 haube sculptural/folded = highest drawn-shape risk (defer), p05 red slashes tiny/low-visibility on fitted mostly-occluded sleeves (defer). Recommended order p12 -> p04 -> p09 -> p03?, p05 last. All overlays candidate-only with oval-lock asserts + gates. Record: faces_output/crop_person03/P5_STRUCTURAL_RECON_2026-12-29.txt.
- 2026-12-29 Swap-integration scenarios re-evaluated against frozen Variant-A/B decision (external memo proposing pre/post/full-replacement swap placements): Scenario 1 Pre-composite == Variant A RESERVED (swap on bust pre-cutout, GHOST Apache-2.0 preferred, paste locked in face oval, then unchanged cutout/seater/ArcFace gate; trigger = bust fails identity gate with correct pose). Scenario 2 Post-composite == Variant B REJECTED (no diffusion stack in repo; face refine in final = identity drift vs fargrade guardrail <=.005, precedent gentle relight dropped cos .01-.035 and was rejected; double lossy loop). Scenario 3 Full replacement REJECTED (whole-frame regeneration forbidden by 12-slot package constraints; breaks per-slot identity locks + p09 terminal occlusion handling). Current trigger check on canon v22: 11/11 measurable pass (min p10 .456 1x, thr 0.376) -> NO slot qualifies for Variant A now; probe ghost_reserve_probe.py remains fail-closed (weights absent, owner-download documented in GHOST_RESERVE_PROTOCOL.txt). inswapper native 128 marginal vs seat faceH 67-142px@1x (use 2x crop); HyperSwap ResearchRAIL / inswapper Non-Commercial disfavored vs GHOST Apache-2.0. Sources are photoreal portraits + identity-checked busts; 12 slots (11 measurable + p09 OCCLUDED_CANON_MATCH terminal); overlaps: goblets/hands at some seats, p10 hair near p11.
- 2026-12-29 OWNER LIFTED the whole-frame regeneration ban ("Отменяю запрет на регенирацию кадра"). Scope of change: regeneration is now PERMITTED in principle; it does NOT by itself reverse prior engineering verdicts or waive acceptance gates. Unchanged: slot_audit_12 (12/12 unique), ArcFace gate (11/11 measurable, thr 0.376 Route B) and visual review remain the promotion arbiters for any candidate, local or regenerated; p09 remains terminal OCCLUDED_CANON_MATCH (no fabricated identity); Variant B rejection stands on its non-ban pillars (no diffusion stack in repo, identity-drift vs <=.005 guardrail precedent, double lossy loop) unless/until a stack exists in-sandbox. Practical blocker unchanged: sandbox egress cannot fetch HF/release-assets weights (FLUX/PuLID/CodeFormer etc.) — regeneration experiments require owner-supplied weights. Priorities otherwise unchanged: next local step = P5 structural pilot p12 beret on canon v22.
- 2026-12-29 P5 STRUCTURAL PILOT p12 beret (candidate v23b, canon v22 untouched): red soft-cap overlay traced on 100% crop, ref-sampled colour BGR[53,56,157]x0.75, gradient+blotch texture+brim/contact shadow+grain/feather (D2 technique). v23 rejected (umbrella-spoke folds, sticker button/jewel; deleted) -> v23b clean. Headwear-adapted lock: rows>=498 (1x) pixel-identical pre-encode asserted both scales; escape 0; mask 9026/35697px. Candidate sha 9aab007f...cd4b / db210c21...4b18. Gates: slot_audit PASS 12/12 (p12 iris unchanged); ArcFace 1x 11/11 p12 .631 (canon .682; -.05 from hair/forehead coverage, >> thr .376) manifest 20261229T004757Z_11095, 2x 11/11 p12 .624 manifest ...004807Z_11146. Visual: correct cap, no sticker artifacts; drawn quality visible at 100% (documented ceiling). Record: faces_output/crop_person03/P5_PILOT_P12_BERET_2026-12-29.txt.
- 2026-12-29 P5 p04 KRUSELER pilot REJECTED after 4 procedural iterations (cumulative script p5_p04_kruseler_v24.py over beret-rendered canon v22; jpgs deleted, script/sheets kept): v24 arch-only grey slabs (lock caught face-opening fill maxdiff=121 -> opening subtraction), v24b corrugated-metal folds, v24c bright flat arch, v24d asymmetric drape still reads as white helmet over dark hair. All in-script locks/escapes passed (beret mask identical, p04 oval y>=568 maxdiff=0, escapes 0) — rejection is visual: large bright cloth exceeds procedural drawn-shape ceiling (beret succeeded: small/dark/geometric). p09 kruseler + p03 haube NOT attempted (same ceiling) — parked pending owner-supplied diffusion-inpaint weights (regen ban lifted 2026-12-29; masked regen + oval lock + gates would apply). Structural result = p12 beret candidate v23b; promotion v23b->canon v23 recommended. Record: faces_output/crop_person03/P5_PILOT_P04_KRUSELER_2026-12-29.txt.
- 2026-12-29 PROMOTION v23 -> canon (owner-endorsed): gated candidate v23b (P5 structural p12 beret) copied byte-identical onto masterpiece_hall_costumed.jpg (9aab007f...cd4b) / _2x.jpg (db210c21...4b18); superseded v22 retained as crop_person03 masterpiece_hall_p5batch_cand_v22e{,_2x}.jpg. far_row_grade REGISTERED_CANON_SHA256 v22->v23 (asserted + compile), guard REFUSED exit 1 on /tmp copy. Controls: slot_audit PASS 12/12 (p12 iris unchanged); ArcFace 1x 11/11 p12 .631 manifest 20261229T010532Z_11475, 2x 11/11 p12 .624 manifest ...010541Z_11526, p09 BLOCKED; pytest 7p/3s + 10p runtime. Record: faces_output/crop_person03/PROMOTION_V23_2026-12-29.txt.
- 2026-12-29 Diffusion-inpaint weights spec for parked headwear (p04/p09 kruseler, p03 haube): sandbox MEASURED 3.8GB RAM / 2 CPU / no GPU / no torch / 16GB disk -> in-sandbox diffusion infeasible even for quantized SDXL; execution on OWNER hardware, tile+mask+prompt exchange, composite+oval-lock+gates in sandbox. Tier A (GPU>=16GB): SDXL-inpainting-0.1 fp16 ~6.9GB single-file (recommended v1) or FLUX.1-Fill-dev fp16 ~23.8GB/fp8 ~12GB (gated, dev license terms to verify), optional ControlNet-Union-SDXL ~2.5GB. Tier B (CPU>=16GB RAM): SDXL-inpaint GGUF Q4_K_M ~4.1GB slow. Landing protocol: size/sha256 record + contract probe before use (w600k onboarding pattern). Full spec: faces_output/crop_person03/DIFFUSION_INPAINT_WEIGHTS_SPEC_2026-12-29.txt. Session changes uncommitted (P6 pending).
- 2026-12-29 p04 kruseler INPAINT PACKAGE prepared for owner-side render (canon v23 base): inpaint_pkg_p04/ = tile_2x.png 448x576 (2x-native, multiples of 64) + hard mask.png (v24d veil silhouette outer+dome-opening, dilated 6px@1x context, opening re-subtracted +4px margin, oval lock y>=568 force-zeroed asserted, MORPH_OPEN fringe cleanup) + preview_overlay.png + ref_p04_kruseler.png + README_PARAMS.txt (SDXL: denoise .75/steps28/CFG6.5/DPM++2M Karras/seed12345; FLUX Fill: steps24-30/guidance3.5/strength1.0; ComfyUI graph sketch). Zip inpaint_pkg_p04.zip sha256 recorded in run log; package dir+zip gitignored. Awaiting owner-rendered tile PNG -> composite here with oval lock + escape + grain + slot_audit/ArcFace gates. Note (owner-relayed constraint): no GPU/ComfyUI in cloud LLM loop — execution is owner workstation/rented GPU by design. Script: faces_output/crop_person03/p5_p04_inpaint_package.py.
- 2026-12-29 p09+p03 inpaint packages prepared (same protocol as p04; canon v23 base, script p5_p09p03_inpaint_packages.py): p09 kruseler tile 448x576 mask 37238px (lock oval y>=562; p10 strand caveat in README, p10 oval carved out), zip sha256 171b8dc8...05fb; p03 haube tile 512x640 mask 51108px (lock oval y>=550; neighbour ovals p02+p04 carved out by occlusion after preview showed mask over p02 face -> fixed + re-aserted), zip sha256 d9461500...48. Both zips gitignored (inpaint_pkg_* guardrail verified). All three slot packages (p04/p09/p03) ready for ONE owner-side GPU session; generated PNGs return here for silhouette composite + oval lock + slot_audit/ArcFace gates.
- 2026-12-29 ComfyUI workflows prepared for owner-side headwear render (roles clarified: owner renders on own GPU/rented instance, agent composites+gates): comfyui_sdxl_inpaint_workflow.json (CheckpointLoaderSimple+2xCLIPTextEncode+VAEEncodeForInpaint grow6+KSampler 28st/CFG6.5/dpmpp_2m karras/denoise.75/seed12345+VAEDecode+SaveImage) and comfyui_flux_fill_workflow.json (UNETLoader+DuaICLIPLoader flux+VAELoader+FluxGuidance3.5+VAEEncodeForInpaint+KSampler 30st/cfg1.0/euler/denoise1.0), JSON-validated (links consistent); + COMFYUI_SETUP.txt (model placement SDXL fp16 single-file vs FLUX fg8/fp16+t5xxl/clip_l/ae, per-slot prompts p04/p09/p03, cloud RunPod/Vast note, return protocol: lossless PNG tiles -> silhouette composite + gates here). Awaiting owner-rendered PNGs.
- 2026-12-29 composite pipeline ready while owner renders headwear tiles: p5_headwear_composite_v24.py (canon v23 sha asserts 1x+2x; OUR silhouette outer+dome-opening from package scripts, NOT generation mask; composite order p03->p04->p09; feather sigma 2.0*scale; grain sigma3.0*alpha; oval lock + neighbour ovals alpha-forced 0; ONE encode per scale from canon decoded; escape post-encode assert; per-slot sheet canon|ref|candidate). Dry-run with tile_2x as identity input exit 0: pre-encode oval-lock maxdiff 0 all slots both scales, escape_gt8 0, changed_gt8 4371@1x/7015@2x (grain only); sheet padding bug fixed. Dry artifacts deleted. Awaiting owner PNGs (p03_gen/p04_gen/p09_gen, native or x2) for real v24 run + slot_audit_12 + arcface_gate (skills/castle-inpaint-refine/scripts/arcface_gate.py).
- 2026-12-29 diffusion-headwear loop broken / track PARKED pending human owner decision: owner relay clarified chat user is a browser text bot with no GPU/disk; agent measured egress probe — api.fal.ai / api.replicate.com / api.stability.ai / huggingface.co all blocked (curl 35 SSL_ERROR_SYSCALL; sandbox egress allowlist = github/npm/pypi only), no /dev/nvidia*, RAM 3939MB, 2 cores => agent-executed generation impossible both locally AND via cloud API from this sandbox (also no API keys in chat per policy). Variant "owner renders outside sandbox (own GPU or own cloud-API account) and uploads PNGs here" remains open; until a human owner is present the p04/p09/p03 diffusion track is parked, render requests to the chat user DISCONTINUED, canon v23 stands as current final. Packages+workflows+composite script preserved in repo for one-shot owner session.
- 2026-12-29 Variant-2 kit prepared LOCALLY (not pushed, awaiting owner choice): .github/workflows/p5-headwear-render.yml (manual workflow_dispatch: provider replicate/fal, slots input; artifact p5-headwear-gen; contents:read) + faces_output/crop_person03/p5_headwear_api_render.py (stdlib only; replicate flux-fill-pro data-URI POST+poll $0.05/img, fal queue.fal.run flux-pro/v1/fill $0.05/MP; token only from env secrets REPLICATE_API_TOKEN/FAL_KEY, never logged) + inpaint_render/{p03,p04,p09}/{tile_2x,mask,prompt.txt} byte-copies of package files (sha-checked p04). Validations: py_compile OK, --dry-run exit 0 all slots, YAML parsed OK. Facts: repo skonotop-ui/GlazamiZhivotny is PUBLIC, gh acts as skonotop-ui; `gh secret list` -> HTTP 403 (agent token cannot list/set secrets) => owner must add secret personally in GitHub web UI (phone OK), key never via chat. Privacy: kit tiles would become public in branch (canon already public) and are sent to Replicate/fal servers.
- 2026-12-29 OWNER DELEGATED CHOICE ("Сделай качественный выбор за меня") -> agent chose Variant 2 (GitHub Actions): kit committed LOCALLY as edb996f on arena/cf1e1453-glazamizhivotny (11 files: workflow+script+inpaint_render), push WITHHELD until owner adds repo secret from phone (REPLICATE_API_TOKEN or FAL_KEY via GitHub Settings UI only, never chat). Workflow triggers: push to this branch on kit paths (workflow_dispatch cannot run branch-only workflows) + script auto-detects provider from whichever secret exists. Verified: branch not yet on remote (ls-remote empty), gh run list works (actions read OK), gh secret list 403 (agent cannot list/set secrets). Sequence: owner adds secret -> agent pushes branch -> run auto-starts -> artifact p5-headwear-gen -> agent downloads, composites v24 + slot_audit/ArcFace gates. Fallback if owner declines secret/billing step: reply "паркуем" -> kit stays local-unpushed, track parked on canon v23, proceed P6. Cost ~$0.05/image replicate / $0.05/MP fal.
- 2026-12-29 OWNER DECISION (simple statement): "Никаких головных уборов и покрывал не должно быть в финальном фото" = NO headwear/coverings in the final photo. Diffusion headwear track (p03 haube, p04/p09 kruseler veils) CANCELLED (supersedes park + Variant-2 GitHub Actions choice; no secret needed, no render, no v24). Local kit commit edb996f withdrawn via reset --mixed (branch was never pushed; kit files remain only as untracked local workspace records alongside the gitignored packages; nothing published). Canon v23 untouched pending owner clarification whether the already-promoted p12 red beret also counts as "головной убор" to remove (revert to v22) or stays.
- 2026-12-29 HEADWEAR REVERT EXECUTED (owner: "Критично: никаких головных уборов и покрывал на голову не должны быть в финальном фото"): canon v23 (p12 beret) -> v22e byte-identical (1x 40aa7e5b...e208, 2x db6ad10e...97320); far_row_grade registry v23->v22 + superseded note (v23 retained as masterpiece_hall_p5p12beret_cand_v23b{,_2x}.jpg), guard REFUSED exit 1 verified; controls: slot_audit PASS 12/12 (p12 iris (1546,526)), ArcFace 1x 11/11 manifest ...013902Z_12391.json + 2x 11/11 ...013911Z_12445.json (p09 BLOCKED_NO_CLEAN_REF), pytest runtime 159 passed/3 skipped (system python: no pytest module). Final photo now has NO headwear/coverings on any head (p03/p04/p09 never added, p12 beret removed); colour pilots p10/p11 remain. Record: REVERT_TO_V22_NO_HEADWEAR_2026-12-29.txt. Next: P6.
- 2026-12-29 P6 EXECUTED (owner go-ahead "дальше P6"): final report faces_output/crop_person03/P6_FINAL_REPORT_2026-12-29.txt; tests re-run runtime 159 passed/3 skipped; all session changes committed on arena/cf1e1453-glazamizhivotny and pushed (canon v22 no-headwear final, scripts, records, manifests, registry). Cancelled headwear kit (workflow yml, api/comp scripts, inpaint_render tiles) deliberately EXCLUDED from the commit — local-only, never published; gitignored packages/images stay out per .gitignore. Project closed at canon v22; deferred items per P6 report.
