# Model files (weights NOT committed — download and place here)

> **Route B status (2026-12-28):** the identity gate is now pinned to
> `w600k_mbf.onnx` (buffalo_s MobileFaceNet) in `arcface_calibrate.py`
> and `arcface_gate.py`; see `ROUTE_DECISION_2026-12-28.txt` in
> `faces_output/crop_person03/`. The Route A exact-int8 recipe below
> (via `assemble_weights.sh`) is retained as a fallback path only:
> using it requires reverting those pins and recalibrating, because
> cfg/threshold/cosines are not comparable across models.

Fetch + verify the LaMa weights with:

```bash
python3 ../scripts/download_models.py
```

(`download_models.py` fetches LaMa only; buffalo_s below is a manual
recipe, intentionally not attempted — see the Access policy BLOCK list.)

(run from this directory, or anywhere — paths are resolved relative to the script)

## lama_wfp16_dyn.onnx — REQUIRED for the LaMa wall pass (adopted 2026-12-26)

- LaMa (big-lama) large-mask inpainting, fp16 weights / fp32 compute,
  dynamic H,W. Apache-2.0; derived from Carve/LaMa-ONNX, original
  project advimman/lama. Wraps the receptive field over the whole image
  via fast Fourier convolutions: strong on repetitive structures
  (stone/block walls) and large holes where exemplar patch-copy and
  diffusion both degrade.
- Source (split parts in-repo, concatenate in order):
  `https://github.com/vagenralexx/lama-onnx-fp16-dyn`
  (`lama_wfp16_dyn.onnx.part00` + `.part01`), via `git clone`.
- Size 106290278 bytes, sha256
  `7bb5891e8b9a1628180d7ee5ca1278a9ea2729eee36ea67eb776af14fc1d53c2`
  (verify! `download_models.py` does this and refuses a mismatch).
- Runtime: `pip install onnxruntime==1.19.2`. H,W multiples of 32
  (handled by `inpaint_tools.lama_inpaint` crop snapping); input image
  float 0–1 RGB, mask float 0–1, output float 0–255 RGB.
- Validated in sandbox 2026-12-25 (legacy skill) and re-verified
  2026-12-26: clone + concat + sha256 match; pixel-lock composite keeps
  outside-mask pixels bit-exact.

## ArcFace verification (buffalo_s) — OPTIONAL identity gate upgrade

- InsightFace `buffalo_s.zip` (det_500m + w600k_mcb ArcFace embeddings)
  from `https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip`.
- **buffalo_s download blocked here** (GitHub release CDN, curl 35),
  but dlib embeddings WORK via PyPI (2026-12-26):
  `pip install dlib-bin face-recognition-models` — prebuilt wheel +
  weights bundled in the models wheel (~100 MB), no GitHub needed.
  Operative gate: sibling skill's `identity_embeddings.py`
  (measured source-vs-costumed cosine 0.942..0.999 on the clean-hall
  costume pass; >=0.94 for faces in the final composite (centre-pick corrected, see defect-log)). The old
  source-build dlib attempts (pybind11/cmake) are obsolete.

### Preferred ArcFace route (added 2026-12-26): onnx/models LResNet100E-IR-int8

- Model: `arcfaceresnet100-11-int8.onnx` (opset 11, 512-d embeddings),
  LFW 99.80% per the ONNX Model Zoo card — a much stronger verifier
  than dlib 128-d, exactly the upgrade needed to gate regenerations
  of the weakest far seats (p06/p07 at 75 px).
- Source: `github.com/onnx/models` ->
  `validated/vision/body_analysis/arcface/model/arcfaceresnet100-11-int8.onnx`,
  stored as Git LFS. Verified pointer (2026-12-26): oid sha256
  `c625ca68a422418c48aa84f73341337e0a92b111f327909005d1eec07c95f936`,
  size 65,764,892 bytes.
- **Fetch blocked here**: LFS objects come from cdn-lfs.github.com /
  objects.githubusercontent.com (both HTTP 000 / curl 35, re-probed
  2026-12-26); the plain git clone only yields the 133-byte pointer.
  Untrusted hobby-repo mirrors of ArcFace weights were deliberately
  NOT adopted (unknown provenance; sha256 must match the publisher
  oid above).
- One-command fetch once UNBLOCK #1 opens:
  `git clone --filter=blob:none --sparse https://github.com/onnx/models`
  then sparse-checkout `validated/vision/body_analysis/arcface/model`,
  `git lfs pull`, and verify sha256 == the oid above. Place the file
  in this `models/` dir (gitignored) as `arcfaceresnet100-11-int8.onnx`.
- Integration contract (do not skip): 5-point alignment from
  MediaPipe landmarks (eyes/nose/mouth corners) via similarity
  transform to the standard 112x112 ArcFace template; calibrate
  thresholds on the 12 known source-vs-costumed pairs + impostor
  separation BEFORE replacing/complementing the dlib 0.85 gate.
  ArcFace cosines are NOT comparable to dlib cosines.

## GFPGAN — NOT adopted (do not add)

- `gfpgan-v1.3.onnx` (340 MB, clibdev/GFPGAN-onnxruntime-demo release
  asset) was experimental in the legacy skill: never validated
  end-to-end, CDN unreachable here (same curl-35 block), and it
  hallucinates face detail — identity drift risk at our face sizes
  outweighs any sharpness gain. The legacy experimental script was
  deleted with `castle-photo-refine` (2026-12-26 cleanup).

## Access policy for maximising refinement of this photo (2026-12-26)

### UNBLOCK — access worth granting
Already open and proven: `pypi.org` + `files.pythonhosted.org` (dlib-bin /
face-recognition-models wheels solved the embedding gate; weights bundled,
no GitHub CDN), `github.com` / `codeload.github.com` / `api.github.com`
(git clone path, e.g. LaMa split repo), `registry.npmjs.org` (unused here).

Worth adding, in priority order:
1. `objects.githubusercontent.com` **and**
   `cdn-lfs.githubusercontent.com` — GitHub release assets + Git LFS
   endpoints (currently curl 35 / HTTP 000). BOTH are required:
   `git lfs pull` for the preferred ArcFace route (onnx/models) talks
   to LFS endpoints, not only the objects host; opening one host
   alone still fails at the LFS stage (audit 2026-12-26). Would also
   allow a manual `buffalo_s.zip` ArcFace fetch (stronger verifier
   than dlib, recipe above) and other release-hosted weights.
   `download_models.py` deliberately does not auto-attempt blocked
   downloads.
2. `huggingface.co` + `cdn-lfs.huggingface.co` — main model-mirror
   ecosystem: InsightFace ArcFace ONNX (buffalo_l), ESRGAN/CodeFormer
   weights, inpainting models. Only embeddings are actually needed now.
3. `raw.githubusercontent.com` — single config/weight files used by
   many model repos.
4. `download.pytorch.org` / `storage.googleapis.com` — torch CPU wheels,
   only if a torch-based model is ever adopted (low priority).
Tool-side (Arena platform limits, not hosts):
5. Raise the 10-images-per-turn generation cap, and/or masked inpaint
   editing + seed control in `generate_image`. Today every costume edit
   is a whole-bust re-render (identity drift risk, gated afterwards by
   embeddings); a mask/seed would make edits pixel-locked outside the
   clothing region.

### BLOCK — keep forbidden for this photo
Procedural/network:
- dlib source builds (bundled pybind11 vs modern cmake — failed 3x);
  wheels only (`dlib-bin`).
- Retrying buffalo_s.zip / GFPGAN downloads while the release CDN is
  blocked (futile; superseded by the PyPI dlib path).
Models/pipeline (policy blocks, regardless of CDN availability):
- GFPGAN / CodeFormer face restoration and generic AI upscale/sharpen:
  hallucinated detail drifts identity at 75-118 px faces. Rejected in
  the GFPGAN section above; do not adopt even if weights become reachable.
- Ungated generative edits: no generated asset ships without
  `identity_embeddings.py` cosine >= 0.85 + geometry flags + visual A/B.
- The deleted old-hall chain (`build_hall`/`build_faces`, CENTERS map,
  refine/mottle/remove-seat/replace-head/verify_faces scripts): removed
  2026-12-26; do not restore into the live pipeline from git history.
- Depth blur sigma 0.35 on faces in `seat_clean_hall.py` (<80 px slots):
  earlier 0.864 readings for p06/p07 were a verifier centre-pick bug
  (neighbour face picked in slot crops); corrected final cosines are
  >=0.941 at 1x and >=0.940 at 2x for all 12. Blur is now face-protected
  in seat_clean_hall.py (effect measured neutral); 2x render available.

### LOCK IN — freeze what is measured to work
- `seat_receding_hall.SLOTS` seating (adopted 2026-12-26 after the
  user-approved preview: receding layout on
  `castle_hall_clean_v3.jpg` (4-4-4 seating after the 2026-12-26
  user-supplied reference photo: big foreground pair, wide far row), three table-edge lines L/R/F with
  signed-distance clip, frontal seated gens for all seats (side-profile gens deleted
  2026-12-26 per user instruction), final 2x gate worst 0.939 (naturalness pass 2026-12-26), face-centre placement).
  Superseded and removed 2026-12-26: the frontal seater
  `seat_clean_hall.py` (R=2.60 set earlier same day) — git history
  preserves it; do not revive.
- Guided-filter alpha snap in the seater (benchmarked spill p01
  64.9->51.4, p12 55.2->51.4).
- Costume v2 prompts (own hair, no headdresses, same angle/gaze).
- Identity thresholds: embedding PASS >= 0.85, geometry WARN set in
  `identity_embeddings.py`; source baselines 2/3/9 = restored gens.

### Recheck 2026-12-26 (later same day)
Re-probed the UNBLOCK list from the sandbox: `objects.githubusercontent.com`,
`raw.githubusercontent.com`, `huggingface.co`, `download.pytorch.org` and
`storage.googleapis.com` still fail (curl 35); `cdn-lfs.huggingface.co`
DNS-fails. `github.com` and `pypi.org` still open. Priorities 1-4 remain
blocked pending Arena allowlist changes (user-side setting); priority 5
(generation cap / masked editing / seed) is platform-side. The dlib-via-PyPI
gate remains operative; GFPGAN/CodeFormer stay policy-blocked regardless
of availability.

### Recheck 2026-12-26 (hindrance-fix pass)
Re-probed again: `objects.githubusercontent.com`,
`raw.githubusercontent.com`, `huggingface.co`,
`download.pytorch.org`, `storage.googleapis.com` still unreachable
(HTTP 000 / curl 35); `github.com` and `pypi.org` return 200. Same
conclusion: priorities 1-4 stay blocked at platform level (Arena
allowlist, user-side); nothing in-repo can open them. In-repo
hindrances removed this pass: the buffalo_s auto-download block in
`download_models.py` (futile CDN retries) is deleted; the script is
LaMa-only.

### Recheck 2026-12-26 (critical-priorities continuation)
Re-probed again: `objects.githubusercontent.com`,
`raw.githubusercontent.com`, `huggingface.co`,
`cdn-lfs.github.com`, `download.pytorch.org`,
`storage.googleapis.com` still HTTP 000 (curl 35); `github.com` and
`pypi.org` 200. Priorities 1-4 unchanged (platform allowlist); the
dlib-via-PyPI gate and LaMa-via-git-clone remain the operative paths.

### Recheck 2026-12-26 (critical-priorities continuation #2)
Hosts re-probed a third time today: priorities 1-4 still HTTP 000
(objects/raw.githubusercontent, huggingface, cdn-lfs,
download.pytorch.org, storage.googleapis.com); github.com/pypi.org
200. No change; platform-side allowlist remains the only path.

### Recheck 2026-12-26 (critical-priorities pass #3, receding-hall experiment)
Hosts re-probed a fourth time: objects/raw.githubusercontent, huggingface,
cdn-lfs, download.pytorch.org, storage.googleapis.com still HTTP 000;
github.com/pypi.org 200. Priorities 1-4 unchanged. Same pass: receding-hall
(classroom-layout) candidate background `castle_hall_clean_v3.jpg` +
experimental seater/preview committed PENDING USER APPROVAL (see defect-log);
the LOCK IN shipped final remains the frontal v2 hall seating.

### Recheck 2026-12-26 (critical-priorities pass #4)
Hosts re-probed a fifth time: objects.githubusercontent.com,
huggingface.co, cdn-lfs.github.com still HTTP 000 (curl 35);
github.com/pypi.org 200. Priorities 1-4 unchanged; dlib gate operative.

### Recheck 2026-12-26 (critical-priorities pass #5)
Hosts re-probed a sixth time: objects/raw.githubusercontent, huggingface,
cdn-lfs, download.pytorch.org, storage.googleapis.com still HTTP 000;
github.com/pypi.org 200. Priorities 1-4 unchanged (platform allowlist).

### Artifact-audit fix 2026-12-26 (no host re-probe this pass)
FG-pair diagonal contour fixed in the seater: quadratic-ease shear
for p01/p12 (linear shear straightened the outer torso contour;
edge-line clip proven a no-op for FG by pixel diff), STRIP_CUT FG
2.15, far-row blur 0.40*OUT_SCALE. Finals rebuilt 1x+2x; 2x gate:
worst source-vs-costumed 0.944 PASS, worst final p11 0.939.
See defect-log "artifact-audit fix" entry.

### Turned-bust seating adoption 2026-12-26
Side seats now use generated three-quarter-turned busts
(person_NN_side_gen.jpg for p01,p02,p03,p04,p09,p10,p11,p12;
dual-reference pose transfer from the seated gens, head to camera).
Source<->turned gate >=0.942 all seats; rebuilt 2x final gate all
final_emb >=0.946 (worst p11). BG candidate v4 (table edge-to-edge)
deferred pending slot re-measure approval. See defect-log entry.

### Naturalness-audit fix pass 2026-12-26
BG v4 candidate previewed with re-measured slots and REJECTED
(edge lines amputate torsos; bare tabletop dominates) — shipped BG
remains castle_hall_clean_v3.jpg. On v3: strip cut at hand depth for
all side seats + strip tone darkening (patches removed at 100%),
far-row alpha steepening (halo), stronger candlelight grade
(exp 0.42). 2x gate all final_emb >= 0.947. See defect-log entry.
