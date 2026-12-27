#!/usr/bin/env python3
"""Identity gate for the clean-hall costume pass (2026-12-26).

Two independent checks per person, source crop vs costumed generation:
  1. dlib 128-d face-recognition embedding cosine (identity texture).
     Install from PyPI (wheels bundle the model weights - no GitHub
     CDN needed, which is blocked in this sandbox):
       pip install dlib-bin face-recognition-models
     Sandbox alternative used here:
       pip install --target /tmp/idpkgs dlib-bin face-recognition-models
       PYTHONPATH=/tmp/idpkgs python3 ... (script also tries /tmp/idpkgs)
     Thresholds (cosine): >=0.85 strong PASS, 0.70-0.85 REVIEW,
     <0.70 FAIL. Measured 2026-12-26 on the 12 costumed busts:
     0.942..0.999 (all PASS).
  2. MediaPipe iris-refined geometry deltas (tilt/EAR/gaze/nose/mouth/
     fw/fh in eye units; thresholds ported from the retired
     verify_faces.py, which gated the deleted old-hall outputs).

Optional --final: also embeds faces cropped from the seated composite
at seat_receding_hall.SLOTS (upscaled 3x; far faces may fail the
dlib frontal detector -> reported NO_DETECT, not a fail).

Run from repo root:
  python3 skills/castle-banquet-uploads/scripts/identity_embeddings.py
  python3 skills/castle-banquet-uploads/scripts/identity_embeddings.py --final
"""
import argparse, os, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
UP = os.path.join(ROOT, 'faces_input', 'new_20261226')

# generation baselines of the costume pass (2/3/9 from restored gens).
# CIRCULARITY (audit 2026-12-26): for p02/p03/p09 the "source" below is a
# restored GENERATION, not the raw crop, so their cosines measure
# consistency with that reconstruction, not identity vs the real person.
# Lines are flagged [CIRCULAR]; use --raw-src to compare vs the raw
# person_NN.png crops instead (p09 raw is occluded/blurry: embed may fail).
SRC = {n: f'person_{n:02d}.png' for n in range(1, 13)}
SRC[2] = 'person_02_restored_gen.png'
SRC[3] = 'person_03_restored_gen.png'
SRC[9] = 'person_09_restored_gen.png'

WARN = {'tilt': 5.0, 'ear': 0.08, 'gaze': 0.12, 'nose': 0.10, 'mouth': 0.10,
        'fw': 0.15, 'fh': 0.20}
EAR_R = [33, 160, 158, 133, 153, 144]
EAR_L = [362, 385, 387, 263, 373, 380]
EMB_PASS, EMB_REVIEW = 0.85, 0.70


def mesh_full(img):
    """Full-frame FaceMesh (refine -> iris landmarks 468/473), Nx2 px."""
    import mediapipe as mp
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1,
            refine_landmarks=True, min_detection_confidence=0.3) as fm:
        r = fm.process(rgb)
    if not r.multi_face_landmarks:
        return None
    lm = r.multi_face_landmarks[0].landmark
    return np.array([(p.x * w, p.y * h) for p in lm], float)


def props(p):
    if p is None or len(p) < 478:
        return None
    a, b = p[468], p[473]
    mid = (a + b) / 2
    ed = float(np.hypot(*(b - a)))
    if ed < 1e-6:
        return None

    def ear(idx):
        q = [p[i] for i in idx]
        return float((np.hypot(*(q[1] - q[5])) + np.hypot(*(q[2] - q[4]))) /
                     (2 * np.hypot(*(q[0] - q[3]))))

    def gaze(idx, iris_i):
        c0, c1, ir = p[idx[0]], p[idx[3]], p[iris_i]
        v = c1 - c0
        return float(np.dot(ir - c0, v) / max(1e-9, float(np.dot(v, v))))

    mouth = (p[13] + p[14]) / 2
    return {
        'tilt': float(np.degrees(np.arctan2((b - a)[1], (b - a)[0]))),
        'ear_r': ear(EAR_R), 'ear_l': ear(EAR_L),
        'gaze': (gaze(EAR_R, 468) + gaze(EAR_L, 473)) / 2,
        'nose': float((p[1][1] - mid[1]) / ed),
        'mouth': float((mouth[1] - mid[1]) / ed),
        'fw': float(np.hypot(*(p[234] - p[454])) / ed),
        'fh': float(np.hypot(*(p[10] - p[152])) / ed),
    }


def geo_flags(ps, pg):
    a, b = props(ps), props(pg)
    if a is None or b is None:
        return None, ['MESH_FAIL']
    d = {'tilt': b['tilt'] - a['tilt'],
         'ear': max(abs(b['ear_r'] - a['ear_r']), abs(b['ear_l'] - a['ear_l'])),
         'gaze': b['gaze'] - a['gaze'], 'nose': b['nose'] - a['nose'],
         'mouth': b['mouth'] - a['mouth'], 'fw': b['fw'] - a['fw'],
         'fh': b['fh'] - a['fh']}
    return d, [k for k in WARN if abs(d[k]) > WARN[k]]


class Embedder:
    def __init__(self):
        try:
            import dlib  # noqa
        except ImportError:
            sys.path.insert(0, '/tmp/idpkgs')  # sandbox --target install
            import dlib  # noqa
        import face_recognition_models as frm
        self.det = dlib.get_frontal_face_detector()
        self.pred = dlib.shape_predictor(frm.pose_predictor_model_location())
        self.enc = dlib.face_recognition_model_v1(
            frm.face_recognition_model_location())

    def embed(self, img_bgr, centre=None):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        rects = self.det(rgb, 1)
        if not rects:
            return None
        if centre is not None:
            c = np.asarray(centre, float)
            rect = min(rects, key=lambda r:
                       ((r.left() + r.right()) / 2 - c[0]) ** 2 +
                       ((r.top() + r.bottom()) / 2 - c[1]) ** 2)
        else:
            rect = max(rects, key=lambda r: (r.right() - r.left()) *
                       (r.bottom() - r.top()))
        sh = self.pred(rgb, rect)
        return np.array(self.enc.compute_face_descriptor(rgb, sh), float)


def cos(a, b):
    if a is None or b is None:
        return None
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def iris_centre(pts):
    return (pts[468] + pts[473]) / 2 if pts is not None and len(pts) > 473 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--final', action='store_true',
                    help='also embed slot faces from the seated composite')
    ap.add_argument('--receding', action='store_true',
                    help='use seat_receding_hall SLOTS for --final crops')
    ap.add_argument('--side-gens', action='store_true',
                    help='compare source vs side_gen (fallback seated_gen)')
    ap.add_argument('--raw-src', action='store_true',
                    help='use raw person_NN.png as source for ALL persons '
                         '(overrides restored-gen baselines for p02/p03/p09)')
    ap.add_argument('--final-path', default=None,
                    help='composite path to check (implies --final; '
                         'slots auto-scaled by image width vs hall bg)')
    args = ap.parse_args()

    try:
        emb = Embedder()
        print('[identity] dlib embeddings ON')
    except Exception as e:
        emb = None
        print(f'[identity] embeddings OFF ({e}); geometry only. '
              f'Install: pip install dlib-bin face-recognition-models')

    final_img, slots, slotf = None, [], 1.0
    do_final = args.final or args.final_path or args.receding
    if do_final:
        # receding layout is the operative final (2026-12-26); the
        # frontal seat_clean_hall seater was removed (git history).
        import seat_receding_hall as srh
        _path = args.final_path or srh.OUT
        final_img = cv2.imread(_path)
        slots = srh.SLOTS
        assert final_img is not None, _path
        slotf = final_img.shape[1] / 1792.0

    worst = 1.0
    worst_raw = worst_rest = None
    for n in range(1, 13):
        src_name = f'person_{n:02d}.png' if args.raw_src else SRC[n]
        _rest = 'restored_gen' in src_name
        sb = cv2.imread(os.path.join(UP, src_name))
        if args.side_gens:
            _sp = os.path.join(UP, f'person_{n:02d}_side_gen.jpg')
            if not os.path.exists(_sp):
                _sp = os.path.join(UP, f'person_{n:02d}_seated_gen.jpg')
            gb = cv2.imread(_sp)
        else:
            gb = cv2.imread(os.path.join(UP, f'person_{n:02d}_costumed_gen.jpg'))
        assert sb is not None and gb is not None, n
        ps, pg = mesh_full(sb), mesh_full(gb)
        _, flags = geo_flags(ps, pg)
        c = None
        if emb is not None:
            c = cos(emb.embed(sb, iris_centre(ps)), emb.embed(gb, iris_centre(pg)))
            if c is not None:
                worst = min(worst, c)
                if _rest:
                    worst_rest = c if worst_rest is None else min(worst_rest, c)
                else:
                    worst_raw = c if worst_raw is None else min(worst_raw, c)
        line = f'p{n:02d} emb={c if c is None else round(c, 3)} geo_flags={flags}'
        if _rest:
            line += ' [CIRCULAR src=restored_gen]'
        if do_final:
            s = next(s for s in slots if s[0] == n)
            _, _fcx, _fcy, _fh = s[0], s[1], s[2], s[3]
            fcx, fcy = int(_fcx * slotf), int(_fcy * slotf)
            half = int(_fh * slotf * 1.3)
            _x0, _y0 = max(0, fcx - half), max(0, fcy - half)
            crop = final_img[_y0:fcy + half, _x0:fcx + half]
            cf = None
            if emb is not None and crop.size:
                _fx = 3.0 if _fh * slotf < 120 else 1.0
                up = cv2.resize(crop, None, fx=_fx, fy=_fx,
                                interpolation=cv2.INTER_CUBIC)
                # pick the face nearest the slot centre (crop may include
                # neighbouring faces at 2x)
                _ctr = ((fcx - _x0) * _fx, (fcy - _y0) * _fx)
                cf = cos(emb.embed(sb, iris_centre(ps)), emb.embed(up, _ctr))
            line += f' final_emb={cf if cf is None else round(cf, 3)}'
        print(line)
    if emb is not None:
        _gl = 'side' if args.side_gens else 'costumed'
        print(f'[identity] worst source-vs-{_gl} cosine = {worst:.3f} '
              f'(PASS>={EMB_PASS}, REVIEW>={EMB_REVIEW})')
        _wr = 'n/a' if worst_raw is None else f'{worst_raw:.3f}'
        _wt = 'n/a' if worst_rest is None else f'{worst_rest:.3f}'
        print(f'[identity] worst vs RAW sources = {_wr}; '
              f'worst vs RESTORED-gen sources (circular p02/p03/p09) = {_wt}')
    print('[identity] done')


if __name__ == '__main__':
    main()
