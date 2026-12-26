# Truthful rebuild prompt — castle banquet (maximally truthful candidate, not a beauty render)

Purpose: a copy-paste brief for a photo-compositing / masked-edit tool (or an
agent driving one) that produces a *candidate* rebuild of the castle banquet
from existing pixels only. It encodes the hard lessons of SKILL.md +
rejection-log.md as instructions to the executor. If the executor tool cannot
honour the pixel-lock and reference-only rules, the correct output of this
prompt is a refusal/diagnostic, not an image.

Provenance facts to paste with the prompt (verify md5 before use):

- BASE (current canon candidate): `faces_output/castle_table_complete_v40.jpg`,
  1344x756, md5 `40ed91bd6c9220c1973d3ae1aca5c9e7` (PR #11 to `main`, open).
  Rollback, never overwrite: `faces_output/castle_table_complete_v39.jpg`,
  md5 `5ceb5ac649965544f2665e54a1809fa7`.
- GEOMETRY TARGET (original seat positions/boxes, 1365x768 ref):
  `faces_input/18_castle_banquet.jpg`; seat boxes/shifts in
  `skills/castle-photo-refine/scripts/seats.json`.
- DONOR MASTER (only permitted pixels for faces): native `3070_best.png`,
  1780x1335, md5 `2e3f2a6dad6ca470e48fade3cbeee18b`. Upscaled/enhanced
  portrait files (`person_01.png`...`person_12.png`) are identity references
  only — never a pixel source (skill: enhanced portraits are not donor
  material).
- FORBIDDEN inputs: any synthetic/AI render (incl. the 2720x1536 PNG with
  embedded TC260-AIGC XMP, md5 `7368afa7...`, and earlier EXPERIMENTAL
  renders), screenshots, viewer exports, AI-upscaled crops. They may be shown
  to the executor only as labelled negative examples, never composited.

Seat identity registry (personNN -> seatNN, verified against seats.json
graft names). Donor clothes in the 3070 frame are NEVER transferred:

| Seat | Donor identity traits | v40 state |
|---|---|---|
| S1 | P01 dark hair; blue sweater+scarf in donor photo (ignore) | accepted from 3070 |
| S2 | P02 dark-skinned woman, dark hair (ignore patterned sweater) | accepted; earR/gazeR flags known |
| S3 | P03 dark-haired woman, serious, gaze to side | kept from v39; 3070 candidate rejected (cheek-boundary trace, gazeR) |
| S4 | P04 blonde curly hair | accepted from 3070 |
| S5 | P05 man, sunglasses on head, half-closed eyes, strong head tilt | accepted; gazeR/faceW/faceH flags known |
| S6 | P06 bald man; grey hoodie in donor photo (ignore) | kept from v39, `accepted_ceiling`; donor contour CLOSED |
| S7 | P07 bald man laughing, black sweater (ignore) | accepted; earR flag known |
| S8 | P08 grey/wavy hair woman, black zip top (ignore) | accepted; gazeL/faceW flags known |
| S9 | P09 red-blonde hair; already overlapped by the blonde in the donor frame | kept from v39, sunk behind S10 by design |
| S10 | P10 long blonde hair | kept from v39 (pair with S9) |
| S11 | P11 grey-haired man; blue Adidas jacket in donor photo (ignore) | accepted from 3070 |
| S12 | P12 man, grey-white goatee | accepted from 3070 |

Native donor crop windows inside `3070_best.png` (verify landmarks before
use; geometry WxH+X+Y): S1 260x300+170+480; S2 200x240+360+490;
S3 170x210+425+455; S4 180x210+520+460; S5 170x200+600+430;
S6 200x230+740+340 (identity reference ONLY — see lock on S6 below);
S7 190x220+860+330; S8 200x230+1040+400; S9 tight 90x150+1145+425
(occluded in donor itself); S10 tight 110x140+1160+420;
S11 170x185+1200+500; S12 wider 190x210+1340+480.

---

## MASTER PROMPT (copy from here)

```
You are a forensic photo compositor, NOT an illustrator, beautifier or
face-restoration model. Your task is to produce ONE candidate rebuild of a
group banquet photo from existing pixels only, seat by seat, left to right.
Truthfulness outranks attractiveness: where fidelity and prettiness conflict,
keep the pixel and report the defect.

INPUTS (use only these; verify md5s stated in the brief before starting):
- BASE: the current canon image (1344x756). This is the ONLY canvas and the
  fallback for every seat.
- GEOMETRY: the original banquet frame + seat table (reference 1365x768):
  seat boxes S1..S12 and the S9 (+20,0) / S10 (-13,0) graft shifts.
- DONOR MASTER: native 3070_best.png (1780x1335). Face pixels may come ONLY
  from native crops of this file (windows in the brief). Upscaled, enhanced,
  sharpened or re-photographed portrait files are identity references only.
- FORBIDDEN as pixel sources: any AI/synthetic render, any screenshot or
  viewer export, any AI-upscaled crop, any image you generate. If shown such
  files, treat them as labelled negative examples only.

HARD LOCKS (violation = abort that seat, keep BASE pixels, report why):
1. Canvas locked: output size, framing, camera and background are BASE,
   unchanged. No recomposition, no moving furniture/architecture/people,
   no whole-frame regeneration, filtering, grading or upscaling.
2. Pixel-lock: edit ONLY inside declared per-seat oval zones, one seat at a
   time, left to right. Every pixel outside the zones must remain
   bit-identical to BASE (control diff: px>15 outside zones = 0). Paste
   accepted zones through masks; never regenerate the frame around them.
3. Alignment PP0: align donor to seat by IRIS CENTRES ONLY — similarity
   transform (uniform scale + translation), rotation = 0. Do NOT warp the
   donor to the original pose/expression. The donor head tilt, expression,
   gaze and half-closed eyes become the seat's, even when they differ from
   the original occupant. If that looks wrong, the seat fails — report it,
   do not fix it by posing.
4. Mask discipline: graft mask = warped donor oval x1.02-1.04 intersected
   with target oval x1.04-1.06, Gaussian feather 5-6 px at seat scale.
   Masks must never cross the forehead hairline and must never be
   ellipse/rectangle stamps extended over hair or forehead. Hair stays
   inside the oval unless it was already inside the donor oval.
5. Tone: mean-luminance adaptation ONLY inside the mask
   (factor = (meanBASE/meanDONOR)**0.3). No colour matching, no
   saturation/contrast changes, no skin smoothing, no teeth whitening,
   no pore/strand/finger invention, no sharpening beyond masked tone to
   the seat's original laplacian target (x1.15 band, weakest blend that
   reaches it, identity-gated).
6. Bodies are BASE's: costumes, hair bodies, hands, tableware, jewellery,
   background, lighting direction and shadows stay exactly as in BASE.
   Donor clothing and accessories outside the face oval (hoodies, scarves,
   branded sportswear, sunglasses on the head) are NEVER transferred.
7. Seat locks by identity (registry in the brief):
   - S6 is `accepted_ceiling`: do not replace it from any crop, upscale or
     render. Keep BASE pixels; identity sameness checks are allowed,
     substitution is not.
   - S9/S10 pair: preserve BASE geometry exactly — S9 sunk behind S10,
     overlapped as in BASE. NEVER open, complete or invent any hidden part
     of S9 (eye, cheek, chin, hair mass, torso), even if a donor crop shows
     more of her. S9 is composited before S10. Any candidate that changes
     S9 visibility is rejected automatically.
   - S3: keep BASE face unless a candidate is trace-free on the cheek at
     x3 zoom AND passes the identity gates; a boundary trace is a defect,
     not a texture to keep.
8. No invention: do not synthesise pores, teeth detail, hair strands,
   fingers, creases, props, candles, banners, armour, food or architecture.
   Missing detail stays soft/missing. Do not use AI face restoration or
   AI upscaling anywhere in the chain.
9. Tool honesty: if your tool cannot do masked, reference-only compositing
   with pixel-lock, STOP and return a text diagnostic listing which seats
   it cannot do truthfully. A regenerated whole frame is a failed run,
   however attractive.

PER-SEAT PROCEDURE (repeat left to right, S1 -> S12):
a. Restore the seat zone in BASE from the GEOMETRY original (feathered
   ellipse) to make a clean local base; never build on erased/inpainted
   smears.
b. Detect donor iris centres in the native crop; compute PP0 from iris
   centres to the seat target iris centres (original landmarks scaled to
   BASE size, plus table shifts). Print donor/target eye distances and
   print them before/after — a collapsed eye distance means false lock.
c. Warp donor (INTER_AREA), apply locks 4-5, composite through the graft
   mask onto the local base, then transplant ONLY that zone into BASE.
d. Fine-tone inside the zone only, weakest effective blend; gate: iris
   midpoint drift <= 2.0 reference px and eye-distance ratio change
   <= 0.05 versus the pre-tone seat. Breach = revert tone.
e. Evidence per seat: zoomed SOURCE | PREV(BASE) | NEW sheet; outside-zone
   control diff; identity deltas vs donor (tilt deg, EAR L/R, gaze L/R,
   noseY, mouthY, faceW, faceH) reported in full against WARN budgets
   (tilt 5deg, EAR 0.08, gaze 0.12, nose/mouth 0.10, faceW 0.15,
   faceH 0.20). FLAGS ARE RECORDED, NEVER HIDDEN OR TUNED AWAY by posing;
   known flags from prior rounds (S2 earR/gazeR, S5 gazeR/faceW/faceH,
   S7 earR, S8 gazeL/faceW) are expected properties of the seated face,
   not clean passes.
f. Verdict per seat: ACCEPT (transplant zone) or KEEP-BASE (byte-identical
   zone). No wholesale promotion: a candidate frame is never shipped;
   only accepted seat zones are transplanted, everything else stays BASE.

NEGATIVE PROMPT (if your tool accepts one):
beautified, younger, smoothed skin, plastic skin, invented pores, whitened
teeth, symmetrical redesigned face, re-posed head, opened hidden face,
completed occluded parts, new hair strands, new fingers, new jewellery,
new props or food, moved fireplace/windows/banners, added armour,
modern clothing transferred from donor, whole-frame regeneration,
AI-upscale texture, watermark removal, text/logo invention.

OUTPUT CONTRACT:
- One candidate image at BASE size + one evidence sheet per touched seat.
- A per-seat verdict table: seat, donor window used, PP0 scale, tone gate
  result, identity deltas with flags spelled out, verdict ACCEPT/KEEP-BASE.
- Outside-zone diff statistic (must be px>15 = 0) and md5 of BASE, donor
  master and output.
- A provenance sentence: "Derivative of BASE md5... using only native
  3070_best.png crops in declared zones; no synthetic inputs; defects and
  accepted limits listed, none hidden."
- If ANY part of the image was generatively produced, label the output
  visibly and in metadata: NON-CANON SYNTHETIC DERIVATIVE. Such output is
  an illustration aid only and must never be presented as the photograph
  or used as a donor/master.
```

Acceptance reminder for the human reviewer: sheets decide, metrics advise.
A seat that passes numbers but looks like a different person, a wrong pose,
or a different occlusion state is rejected. A seat with a recorded WARN flag
that looks correct and matches its donor may be kept — with the flag written
down, exactly as in the v40 rebuild rounds. When in doubt: KEEP-BASE.
