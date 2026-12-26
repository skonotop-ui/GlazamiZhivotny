import cv2, numpy as np, json, os, mediapipe as mp

GROUP = 'faces_input/00_banquet_original.jpg'   # new castle/table/roses original
SRC_DIR = 'faces_input'
OUT = 'faces_output/banquet_swapped_v3.jpg'
NUM = 'faces_output/banquet_numbered_v3.jpg'
FACES_JSON = '/tmp/faces_new.json'

# 36-point face-oval contour (mediapipe landmark indices, ordered)
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
             397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
             172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                     refine_landmarks=True, min_detection_confidence=0.3)

def landmarks(img, roi=None):
    if roi is not None:
        x,y,w,h = roi
        pad = int(max(w,h)*0.5)
        x0=max(0,x-pad); y0=max(0,y-pad); x1=min(img.shape[1],x+w+pad); y1=min(img.shape[0],y+h+pad)
        crop = img[y0:y1, x0:x1]
        if crop.size==0: return None
        crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        res = fm.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks: return None
        lm = res.multi_face_landmarks[0].landmark
        H,W = crop.shape[:2]
        return [(p.x*W/2 + x0, p.y*H/2 + y0) for p in lm]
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
        sv=src[:,:,c][m]; dv=dst[:,:,c][m]
        sm,ss=sv.mean(),(sv.std() if sv.std()>1e-6 else 1.0)
        dm,ds=dv.mean(),(dv.std() if dv.std()>1e-6 else 1.0)
        out[:,:,c]=(out[:,:,c]-sm)/ss*ds+dm
    return np.clip(out,0,255).astype(np.uint8)

def swap(group, src_path, tgt_box, params):
    src = cv2.imread(os.path.join(SRC_DIR, src_path))
    spts = landmarks(src); tpts = landmarks(group, tgt_box)
    if spts is None or tpts is None:
        print("  skip (no landmarks)"); return group
    sp = oval_points(spts); tp = oval_points(tpts)
    M,_ = cv2.estimateAffinePartial2D(sp, tp)
    Hh,Ww = group.shape[:2]
    warped = cv2.warpAffine(src.astype(np.float32), M, (Ww,Hh),
                            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.uint8)
    tmask = np.zeros((Hh,Ww), np.uint8)
    poly = tp.reshape(-1,1,2).astype(np.int32)
    cv2.fillPoly(tmask, [poly], 255)
    scale = params.get('mask_scale', 1.06)
    if scale != 1.0:
        cx=int(tp[:,:,0].mean()); cy=int(tp[:,:,1].mean())
        tmask = cv2.warpAffine(tmask, cv2.getRotationMatrix2D((cx,cy),0,scale), (Ww,Hh))
    tmask = cv2.GaussianBlur(tmask,(0,0), sigmaX=params.get('blur',9), sigmaY=params.get('blur',9))
    warped = color_match(warped, group, tmask)
    cx=int(tp[:,:,0].mean()); cy=int(tp[:,:,1].mean())
    try:
        return cv2.seamlessClone(warped, group, tmask, (cx,cy), cv2.NORMAL_CLONE)
    except cv2.error:
        a=tmask.astype(float)/255.0; res=group.copy()
        for c in range(3):
            res[:,:,c]=(group[:,:,c]*(1-a)+warped[:,:,c]*a).astype(np.uint8)
        return res

def main():
    faces = json.load(open(FACES_JSON))
    # 10 crops -> first 10 faces left->right; face 10 left original (only 10 crops)
    MAP = {
        0:  '02_woman_blue_scarf.jpg',
        1:  '03_woman_dark_skin_pattern.jpg',
        2:  '04_woman_dark_hair_brown.jpg',
        3:  '05_blonde_curly_nike.jpg',
        4:  '06_man_glasses_head.jpg',
        5:  '07_woman_redblonde_black.jpg',
        6:  '08_blonde_long_blackcardigan.jpg',
        7:  '09_man_grey_blue_adidas.jpg',
        8:  '10_man_beard_green.jpg',
        9:  '11_woman_curly_grey.jpg',
    }
    group = cv2.imread(GROUP)
    # numbered map
    ann = group.copy()
    for i,(x,y,w,h) in enumerate(faces):
        col = (0,255,0) if i in MAP else (0,0,255)
        cv2.rectangle(ann,(x,y),(x+w,y+h),col,3)
        cv2.putText(ann,str(i),(x,y-8),cv2.FONT_HERSHEY_SIMPLEX,1.1,col,3)
        if i in MAP:
            cv2.putText(ann, MAP[i][:2], (x, y+h+26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
    cv2.imwrite(NUM, ann)

    out = group.copy()
    for i, src in MAP.items():
        print("swapping face", i, "<-", src)
        out = swap(out, src, faces[i], {'mask_scale':1.06,'blur':9})
    cv2.imwrite(OUT, out)
    print("saved", OUT)

if __name__ == '__main__':
    main()
