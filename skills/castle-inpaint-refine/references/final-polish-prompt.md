# Final polish prompt for the castle banquet photo (2026-12-26)

Purpose: one conservative full-frame retouch pass over
`faces_output/masterpiece_hall_costumed.jpg` that fixes the remaining
environment/coherence defects WITHOUT touching any person. Attach the
1x composite as the reference image. After generation, ALWAYS verify:
view full frame + face row + tabletop + both front corners, and run
`identity_embeddings.py --final-path <candidate>` — adopt only if every
final_emb stays within ~0.01 of the current seater final and no face
is visibly morphed. A failed gate means fall back to the patch variant.

## Master prompt (full frame)

```
Edit this exact photo as a conservative photographic retouch — NOT a
regeneration. Keep every person completely unchanged: all twelve
faces, hairstyles, expressions, poses, costumes and hands must stay
identical to the original and instantly recognizable as the same
people in the same positions. Do not beautify, age, slim, sharpen or
redraw any face.

Change only these environment and photographic-coherence points:
1. The long wooden table's centre is bare. Dress its middle with a
   subtle medieval banquet setting — a few pewter plates, goblets, a
   bread loaf and one or two lit candles — placed in the centre of
   the tabletop, well below everyone's hands and chins, dim warm
   candlelight, photorealistic. Add nothing near any face.
2. At both near corners of the table, remove the pale light-wood
   strip ends sticking out from under the two front people's hands,
   so both front hands rest directly on the dark wooden tabletop
   corners.
3. Blend the people into the hall seamlessly: match their sharpness
   and brightness to the background (far-end people slightly softer
   and a touch darker against the dark fireplace), remove bright
   halo fringes around hair against dark areas, and add soft contact
   shadows beneath forearms and hands where they meet the table.
4. Unify the whole frame: warm candlelight colour throughout, gentle
   depth of field (near people crisp, far end of the hall slightly
   soft), fine photographic grain. Keep the identical framing,
   composition, architecture and table geometry.
```

## Patch variant (safe fallback: tabletop only)

Use when the full-frame edit drifts faces. Crop the bare tabletop
centre from the seater final (no faces/hands in frame), edit the crop,
then blend the dressed centre back with a feathered mask. The crop
prompt:

```
Using this crop of a long dark wooden banquet table in a candlelit
castle hall, keep the table's wood, perspective and lighting exactly
the same and only dress the bare centre of the tabletop: add a few
pewter plates, goblets, a bread loaf and a lit candle, arranged
naturally along the table's centre line, dim warm candlelight,
photorealistic, matching the existing wood shadows. Do not add
people, hands or faces; do not change the table edges or background.
```

## Why it is structured this way

- Identity lock first, in absolute terms: generative editors redraw
  faces by default; naming all twelve faces/hands as untouchable is
  the only chance full-frame editing stays safe. The dlib gate is the
  backstop, not the prompt.
- Environment defects are enumerated, not described vaguely ("make it
  better" changes everything). Each item maps to a known audit defect:
  bare tabletop (defect 4), pale strips at FG corners (defect 1),
  figure/background sharpness and halo mismatch (defects 3/6).
- Spatial guardrails ("well below hands and chins", "add nothing near
  any face") keep new props out of the face zones.
- Framing/geometry lock prevents the common failure of recomposing
  the hall or shifting the table.
