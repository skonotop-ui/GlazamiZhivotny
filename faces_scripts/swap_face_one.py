import cv2, numpy as np, json, os, mediapipe as mp

GROUP = 'faces_input/01_group_table.jpg'
SRC_DIR = 'faces_input'
BASE = 'faces_output/versions/banquet_swapped.jpg'        # keep other faces from v1
OUT = 'faces_output/versions/banquet_swapped_v2.jpg'

# 36-point face-oval contour (mediapipe landmark indices, ordered)
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
             397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
             172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                     refine_landmarks=True, min_detection_confidence=0.3)

def landmarks(img, roi=None):
    if roi is not None:
        x,y,w,h = roi
        pad = int(max(w,h)*0.4)
        x0=max(0,x-pad); y0=max(0,y-pad)
        x1=min(img.shape[1],x+w+pad); y1=min(img.shape[0],y+h+pad)
        crop = img[y0:y1, x0:x1]
        if crop.size==0: return None
        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        res = fm.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks: return None
        lm = res.multi_face_landmarks[0].landmark
        H,W = crop.shape[:2]
        return [(p.x*W/3 + x0, p.y*H/3 + y0) for p in lm]
    res = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks: return None
    lm = res.multi_face_landmarks[0].landmark
    H,W = img.shape[:2]
    return [(p.x*W, p.y*H) for p in lm]

def oval_points(pts):
    return np.array([[pts[i] for i in FACE_OVAL]], dtype=np.float32)

def color_match(src, dst, mask):
    if mask.sum()==0: return src
    m = mask.astype(bool)
    out = src.copy().astype(float)
    for c in range(3):
        sv = src[:,:,c][m]; dv = dst[:,:,c][m]
        sm,ss = sv.mean(), (sv.std() if sv.std()>1e-6 else 1.0)
        dm,ds = dv.mean(), (dv.std() if dv.std()>1e-6 else 1.0)
        out[:,:,c] = (out[:,:,c]-sm)/ss*ds + dm
    return np.clip(out,0,255).astype(np.uint8)

def swap(group, src_path, tgt_box, params):
    src = cv2.imread(os.path.join(SRC_DIR, src_path))
    spts = landmarks(src)
    tpts = landmarks(group, tgt_box)
    if spts is None or tpts is None:
        print("  skip (no landmarks) src", spts is not None, "tgt", tpts is not None); return group

    sp = oval_points(spts); tp = oval_points(tpts)
    M,_ = cv2.estimateAffinePartial2D(sp, tp)
    Hh,Ww = group.shape[:2]
    warped = cv2.warpAffine(src.astype(np.float32), M, (Ww,Hh),
                            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.uint8)

    # target face mask from oval contour, expanded a little, feathered
    tmask = np.zeros((Hh,Ww), np.uint8)
    poly = tp.reshape(-1,1,2).astype(np.int32)
    cv2.fillPoly(tmask, [poly], 255)
    scale = params.get('mask_scale', 1.08)
    if scale != 1.0:
        cx = int(tp[:,:,0].mean()); cy = int(tp[:,:,1].mean())
        Msc = cv2.getRotationMatrix2D((cx,cy), 0, scale)
        tmask = cv2.warpAffine(tmask, Msc, (Ww,Hh))
    tmask = cv2.GaussianBlur(tmask, (0,0), sigmaX=params.get('blur', 9), sigmaY=params.get('blur', 9))

    warped = color_match(warped, group, tmask)

    cx = int(tp[:,:,0].mean()); cy = int(tp[:,:,1].mean())
    try:
        res = cv2.seamlessClone(warped, group, tmask, (cx,cy), cv2.NORMAL_CLONE)
    except cv2.error:
        a = tmask.astype(float)/255.0
        res = group.copy()
        for c in range(3):
            res[:,:,c] = (group[:,:,c]*(1-a) + warped[:,:,c]*a).astype(np.uint8)
    return res

def main():
    faces = json.load(open('/tmp/faces.json'))
    group = cv2.imread(BASE) if os.path.exists(BASE) else cv2.imread(GROUP)
    # face 0 params (tuned): keep mask close to face oval, soft feather
    params = {'mask_scale': 1.05, 'blur': 10}
    print("replacing face 0 with", '02_woman_blue_scarf.jpg', params)
    out = swap(group, '02_woman_blue_scarf.jpg', faces[0], params)
    cv2.imwrite(OUT, out)
    print("saved", OUT)

if __name__ == '__main__':
    main()
