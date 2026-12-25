import cv2, numpy as np
import swap_faces as sf
orig=cv2.imread('faces_input/18_castle_banquet.jpg')
v9=cv2.imread('faces_output/versions/castle_table_complete_v9.jpg')
base=cv2.imread('faces_output/castle_table_complete_v12.jpg')
H,W=orig.shape[:2]
SEATS={1:[98,359,89,89],2:[233,343,68,68],3:[323,319,60,60],4:[399,297,64,64],5:[484,288,44,44],6:[602,265,45,45],7:[716,264,48,48],8:[830,285,60,60],9:[916,303,48,48],10:[973,308,59,59],11:[1036,343,69,69],12:[1163,355,94,94]}
def oval_mask(tp,scale=1.0,feather=0,shift=(0,0)):
    ov=sf.oval_points(tp).reshape(-1,2)+np.array(shift,float)
    m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[ov.reshape(-1,1,2).astype(np.int32)],255)
    if scale!=1.0:
        c=ov.mean(axis=0); m=cv2.warpAffine(m,cv2.getRotationMatrix2D((int(c[0]),int(c[1])),0,scale),(W,H))
    if feather: m=cv2.GaussianBlur(m,(0,0),sigmaX=feather,sigmaY=feather)
    return m
def lapvar(im,tp):
    m=oval_mask(tp,1.0); er=cv2.erode(m,np.ones((7,7),np.uint8))>0
    return float(cv2.Laplacian(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),cv2.CV_64F)[er].var())
def blend(base_img,src,maskf):
    a=maskf[...,None]; return np.clip(src.astype(np.float32)*a+base_img.astype(np.float32)*(1-a),0,255).astype(np.uint8)
out=base.copy(); zones=np.zeros((H,W),bool)
def addzone(m,k=11): 
    global zones; zones|=cv2.dilate((m>0).astype(np.uint8)*255,np.ones((k,k),np.uint8))>0
# ---------- 1) S9 left warp streaks: restore v9 west + crescent from warp(v9,+20) ----------
t9=sf.landmarks(orig,SEATS[9]); t8=sf.landmarks(orig,SEATS[8])
crop07=cv2.imread('faces_input/07_woman_redblonde_black.jpg'); sp9=sf.landmarks(crop07)
M9,_=cv2.estimateAffinePartial2D(sf.oval_points(sp9),sf.oval_points(t9))
hm=cv2.imread('faces_output/masks/hairmask_crop9.png',cv2.IMREAD_GRAYSCALE)
whair=cv2.warpAffine(hm,M9,(W,H),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
mask9=((whair>100)|(oval_mask(t9,1.06)>0)).astype(np.uint8)*255
mask9=np.minimum(mask9,255-oval_mask(t8,1.03))
Mt20=np.array([[1,0,20],[0,1,0]],dtype=np.float32)
mask9s=cv2.warpAffine(mask9,Mt20,(W,H),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
dil=lambda m,k: cv2.dilate(m,np.ones((k,k),np.uint8))
rect=np.zeros((H,W),np.uint8); cv2.fillPoly(rect,[np.array([(878,288),(940,288),(940,374),(878,374)],np.int32)],255)
keep=np.minimum(rect,255-dil(mask9s,5)); keep=np.minimum(keep,255-dil(mask9,5))
mf=cv2.GaussianBlur(keep.astype(np.float32)/255.0,(0,0),sigmaX=2.5,sigmaY=2.5)
before=np.abs(out.astype(int)-v9.astype(int)).max(axis=2)[rect>0].mean()
out=blend(out,v9,mf)
cres=np.zeros((H,W),np.uint8)
cres=cv2.fillPoly(cres,[np.array([(910,300),(934,292),(940,318),(944,344),(950,368),(934,376),(922,358),(914,332)],np.int32)],255)
cres=np.minimum(cres,255-dil(mask9s,2))
srcF=cv2.warpAffine(v9.astype(np.float32),Mt20,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
mfF=cv2.GaussianBlur(cres.astype(np.float32)/255.0,(0,0),sigmaX=2,sigmaY=2)
out=blend(out,srcF,mfF)
after=np.abs(out.astype(int)-v9.astype(int)).max(axis=2)[rect>0].mean()
print(f"1 S9 left restore+crescentWarp: rect meanDiff vs v9 {before:.1f}->{after:.1f}")
addzone(rect); addzone(cres)
# ---------- 2) S11 temple restore from v9 (before softening) ----------
poly=np.array([(1036,336),(1080,336),(1084,364),(1046,370),(1034,354)],np.int32)
pm=np.zeros((H,W),np.uint8); cv2.fillPoly(pm,[poly],255)
b=np.abs(out.astype(int)-v9.astype(int)).max(axis=2)[pm>0].mean()
mfT=cv2.GaussianBlur(pm.astype(np.float32)/255.0,(0,0),sigmaX=2,sigmaY=2)
out=blend(out,v9,mfT)
a=np.abs(out.astype(int)-v9.astype(int)).max(axis=2)[pm>0].mean()
print(f"2 S11 temple restore v9: poly meanDiff {b:.1f}->{a:.1f}")
addzone(pm)
# ---------- 3) grain soften S1,S11,S12: gaussian sigma0.8 blend alpha0.7 in ovalx1.0 feather3 ----------
blur08=cv2.GaussianBlur(out,(0,0),sigmaX=0.8,sigmaY=0.8)
for s in [1,11,12]:
    tp=sf.landmarks(orig,SEATS[s]); mfS=oval_mask(tp,1.0,3).astype(np.float32)/255.0*0.7
    lb,lo,la=lapvar(out,tp),lapvar(orig,tp),None
    out=blend(out,blur08,mfS); la=lapvar(out,tp)
    print(f"3 soften S{s}: lap {lb:.0f}->{la:.0f} (orig {lo:.0f})")
    addzone(oval_mask(tp,1.06))
# ---------- 4) sharpen S7,S8 incremental amt0.30 ----------
for s in [7,8]:
    tp=sf.landmarks(orig,SEATS[s]); mfS=oval_mask(tp,1.06,3).astype(np.float32)/255.0
    blur=cv2.GaussianBlur(out,(0,0),sigmaX=1.2,sigmaY=1.2).astype(np.float32)
    sh=np.clip(out.astype(np.float32)+0.30*(out.astype(np.float32)-blur),0,255).astype(np.uint8)
    lb,lo=lapvar(out,tp),lapvar(orig,tp); out=blend(out,sh,mfS)
    print(f"4 sharpen S{s}: lap {lb:.0f}->{lapvar(out,tp):.0f} (orig {lo:.0f})")
    addzone(oval_mask(tp,1.06))
# ---------- 5) S5 mouth local sharpen amt0.5 sigma0.8 ----------
tp5=sf.landmarks(orig,SEATS[5]); a5=np.array(tp5[468]); b5=np.array(tp5[473]); ed=np.linalg.norm(b5-a5)
mouth_c=(np.array(tp5[13])+np.array(tp5[14]))/2
mm=np.zeros((H,W),np.uint8); cv2.ellipse(mm,(int(mouth_c[0]),int(mouth_c[1])),(int(ed*0.5),int(ed*0.32)),0,0,360,255,-1)
mmf=cv2.GaussianBlur(mm,(0,0),sigmaX=2,sigmaY=2).astype(np.float32)/255.0
def patchlap(im,c,half=5):
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); x,y=int(c[0]),int(c[1])
    p=g[y-half:y+half+1,x-half:x+half+1]; return float(cv2.Laplacian(p,cv2.CV_64F).var())
blur=cv2.GaussianBlur(out,(0,0),sigmaX=0.8,sigmaY=0.8).astype(np.float32)
sh=np.clip(out.astype(np.float32)+0.5*(out.astype(np.float32)-blur),0,255).astype(np.uint8)
pb=patchlap(out,mouth_c); out=blend(out,sh,mmf)
print(f"5 S5 mouth sharpen: patchLap {pb:.0f}->{patchlap(out,mouth_c):.0f}")
addzone(mm)
cv2.imwrite('faces_output/castle_table_complete_v13.jpg',out,[cv2.IMWRITE_JPEG_QUALITY,96])
d=np.abs(out.astype(int)-base.astype(int)).max(axis=2)
print(f"v13 vs v12 outside fix zones: px>15={int((d[~zones]>15).sum())} max={int(d[~zones].max())}")
def reg(im,x,y,w,h,sz=300): return cv2.resize(im[y:y+h,x:x+w],(sz,sz),interpolation=cv2.INTER_CUBIC)
def pair(a,b,label,x,y,w,h):
    p=np.hstack([reg(a,x,y,w,h),reg(b,x,y,w,h)]); cv2.putText(p,label,(8,26),cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,255,0),2); return p
sheet=np.vstack([
 pair(base,out,"S1 grain: v12 | v13",86,347,113,113),
 pair(base,out,"S12 grain: v12 | v13",1151,343,118,118),
 pair(base,out,"S9 left: v12 | v13",872,278,95,110),
 pair(base,out,"S11 temple/grain: v12 | v13",1030,325,95,90),
 pair(base,out,"S7 sharp: v12 | v13",704,252,72,72),
 pair(base,out,"S8 sharp: v12 | v13",818,273,84,84)])
cv2.imwrite('faces_output/tests/castle_v12v13_fixes.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,92])
print("saved v13 + sheet")
