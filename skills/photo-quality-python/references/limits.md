# Limits — what Python classical processing can and cannot do

- **Interpolation ≠ information.** Lanczos/cubic upscale makes pixels smaller
  on screen; the underlying detail is unchanged. A 2× upscale of a soft photo
  is a bigger soft photo. For print, pair with mild sharpening and say so.
- **Sharpening trades artefacts.** Unsharp mask boosts existing edges; past
  ~0.5 amount it rings halos, past ~0.6 it visibly outlines everything.
  Noise sharpened is noise amplified — denoise first.
- **Denoising trades texture.** NLM/homomorphic smoothing removes grain and
  fine texture together; strong settings turn skin/fabric waxy. Compare
  sheets at 100% zoom, not only full-frame.
- **Metrics can be gamed.** Laplacian variance rises with sharpening and with
  hallucinated texture. Always judge on a before|after sheet; report metrics
  as supporting evidence, never as the verdict.
- **JPEG blockiness masquerades as texture.** On heavily compressed files the
  8×8 block grid and ringing inflate lapVar while real detail is gone;
  sharpening then outlines the blocks. Check per-channel clipping and
  100%-zoom sheet crops before trusting auto parameters on such inputs.
- **Luma clipping hides channel clipping.** A saturated red channel can clip
  while mean luma looks fine. Check `clip_by_channel` before/after tone steps.
- **Screenshots are dead ends for detail.** A photo re-photographed by the
  gallery/docs viewer is scaled and recompressed twice. Its "enhancement"
  ceiling is already spent; request the original camera file.
- **AI upscalers/restorers hallucinate.** GFPGAN/Real-ESRGAN-style outputs
  invent plausible teeth, pores and hair. That may be desirable artistically,
  but it is synthesis, not recovery — label it, and never use it as
  documentary/identity evidence.
- **Colour/exposure fixes are safe but bounded.** Gentle CLAHE/gamma/saturation
  fix casts and flat exposures; they cannot recover clipped highlights or
  crushed shadows (information already discarded at capture/compression).
- **Skin-colour heuristics false-positive on warm scenes.** YCrCb skin ranges
  overlap wood, candlelit walls and beige costumes (36.5% of a castle-source
  frame measured skin-like, vs 0% detected face boxes at wide scale). Use the
  heuristic only as a diagnostic; drive protection from detected face zones.
- **Enhanced portraits are not donor material.** A sharpened/tone-lifted crop
  (e.g. lapVar 31.8→50.2) is a visual upgrade; its landmarks/pixels must not
  feed biometric or graft decisions without re-measuring on the original.
- **Denoise can move channel clipping.** NLM smoothing near bright sources
  (candles, windows) measured R-highlight clip 0.30%->0.51% on a warm frame
  before any tone/sharpen step. Final-vs-input clip warnings therefore need
  stage attribution (simulate gamma-only for the gamma question) — a rising
  warning does not automatically indict the tone stage.
- **Wide-scene face detection needs escalation.** Full-frame FaceMesh misses
  small faces (0 detected on a 12-person wide frame); 2x upscale / overlapping
  tiles found 4. Always print `faces_detected` + detection mode; `none` with
  edges-only protection is an honest state, silent guessing is not.
