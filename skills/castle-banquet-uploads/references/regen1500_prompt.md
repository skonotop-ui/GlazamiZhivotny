# Regeneration prompt (Württemberg banquet, c. 1500) — user-supplied 2026-12-27

Scope decision (user, 2026-12-27): busts only. The BG plate (v8 geometry:
seat slots, polish polygon, bindings) is NOT regenerated. User constraints
on all bust regenerations: **no hats, caps, veils or head coverings;
do not change hairstyles** (same hair: style, parting, length, colour).
Regenerable deltas: period clothing details, hands (holding pewter cups /
bread / knives, natural poses), fabric realism. Each candidate is gated
(ArcFace vs raw reference; see castle-inpaint-refine) before integration.

## Main prompt (English, for the generator)

Interior of a late medieval German castle great hall, Duchy of
Württemberg, around 1500 AD (Swabian region, southwestern Germany). A long
oak banquet table runs across the center of the frame, with a row of
guests seated on carved wooden chairs on the near side of the table.
Every guest is seated: their torsos and arms are fully visible behind and
above the table edge, their chairs and backrests are visible and solid,
and their bodies are in correct scale and perspective with the room.

Heraldry: banners hanging on the stone walls show the coat of arms of
Württemberg, three black stag antlers (deer horns) on a golden field,
with correct heraldic shape and a shield outline. No lions, no other
symbols.

Clothing: early 16th-century German fashion. Men wear doublets with
slashed sleeves, wool or velvet, and fur-trimmed mantles or cloaks, one
or two with a flat velvet cap. Women wear fitted gowns with square
necklines, linen undershirts, laced bodices and fur-trimmed overgowns,
with veils or simple linen headdresses. Fabrics show realistic folds,
weight, and texture. No modern haircuts; hair is long, braided, or
covered by caps and veils; men's hair is shoulder-length or cropped in
period style with beards.

Table setting: pewter plates, pewter goblets and wine cups, a round loaf
of rye bread, wooden trenchers, iron or brass candlesticks with real wax
candles, a few knives placed beside plates. Guests are holding cups,
bread, or knives, with natural hand poses.

Lighting: warm candlelight from the table and the large stone fireplace,
with soft shadows on faces and clothing. Light falls consistently across
all figures from the same sources. Stone walls, stained-glass windows,
and iron chandeliers hang from chains attached to the ceiling beams.

Style: photorealistic, unified color grading across the whole image,
consistent sharpness and depth of field, no cut-out edges, no halos, no
visible compositing.

## Negative prompt

floating people, bodies cut off at table edge, transparent chairs,
cut-out figures, halo around people, mismatched lighting, mismatched
color grading, modern haircuts, modern clothing, lion heraldry, wrong
coat of arms, plain beige banners, distorted perspective, extra limbs,
distorted faces, text, watermark

## Notes (user)

- Duchy of Württemberg dates from 1495, hence "around 1500", not "1st century".
- If the generator draws heraldry badly, drop banners or push them out of
  focus rather than accept a wrong coat of arms. (In this repo banners are
  handled deterministically on plate v8; bust prompts do not need heraldry.)
- "Every guest is seated" + visible torsos/chairs avoids the hovering-people
  failure mode.
- To preserve real people: generate the scene, then insert faces with a
  face-swap tool or re-photograph people at a table; pasted cut-out photos
  almost always show halos and mismatched light. (Repo route instead:
  per-seat bust regeneration from reference photos + ArcFace gates.)
- An empty hall/table can be generated first, guests added after.

## Bust-mode adaptation (this repo)

Per-seat image edit from the current bust reference. Add to the positive
prompt: "seated at a banquet table, head facing the camera, face clearly
visible, hands on the table holding a pewter cup / knife". Add to the
negative prompt: "standing, cropped at the waist, hat, cap, veil,
head covering, different hairstyle, different hair colour". Keep the
person's face and hair identical to the reference photo/bust.
