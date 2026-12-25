import cv2, numpy as np
import swap_faces as sf
orig=cv2.imread('faces_input/18_castle_banquet.jpg'); base=cv2.imread('faces_output/castle_table_complete_v11.jpg')
H,W=orig.shape[:2]
SEATS={1:[98,359,89,89],2:[233,343,68,68],3:[323,319,60,60],4:[399,297,64,64],5:[484,288,44,44],6:[602,265,45,45],7:[716,264,48,48],8:[830,285,60,60],9:[916,303,48,48],10:[973,308,59,59],11:[1036,343,69,69],12:[1163,355,94,94]}
def oval_mask(tpts,scale=1.0,feather=0,shift=(0,0)):
    ov=sf.oval_points(tpts).reshape(-1,2)+np.array(shift,dtype=float)
    m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[ov.reshape(-1,1,2).astype(np.int32)],255)
    if scale!=1.0:
        c=ov.mean(axis=0); m=cv2.warpAffine(m,cv2.getRotationMatrix2D((int(c[0]),int(c[1])),0,scale),(W,H))
    if feather: m=cv2.GaussianBlur(m,(0,0),sigmaX=feather,sigmaY=feather)
    return m,ov
def lapvar(im,mask):
    er=cv2.erode(mask,np.ones((7,7),np.uint8))>0
    return float(cv2.Laplacian(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),cv2.CV_64F)[er].var()) if er.sum()>50 else 0.0
def ringcount(im,tp):
    m,_=oval_mask(tp,1.0)
    dil15=cv2.dilate(m,np.ones((31,31),np.uint8))>0; dil3=cv2.dilate(m,np.ones((7,7),np.uint8))>0
    ring=dil15&~dil3; d=np.abs(im.astype(int)-orig.astype(int)).max(axis=2)
    return int((d[ring]>15).sum()),int((d[ring]>40).sum())
out=base.copy()
zones=np.zeros((H,W),bool)
# 1) tuft repaint above S9 dome: wall clone from above-left
poly=np.array([(942,302),(945,284),(958,278),(970,286),(973,300),(962,306),(950,306)],np.int32)
m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[poly],255)
Mt=np.array([[1,0,30],[0,1,35]],dtype=np.float32)
sampled=cv2.warpAffine(out.astype(np.float32),Mt,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
a=cv2.GaussianBlur(m.astype(np.float32)/255.0,(0,0),sigmaX=2,sigmaY=2)[...,None]
out=np.clip(sampled*a+out.astype(np.float32)*(1-a),0,255).astype(np.uint8)
zones|=cv2.dilate(m,np.ones((11,11),np.uint8))>0
print("1 tuft repaint done")
# 2) chest restore (S10 dress+necklace from orig, shifted blonde hair excluded)
t10=sf.landmarks(orig,SEATS[10]); t11=sf.landmarks(orig,SEATS[11]); t8=sf.landmarks(orig,SEATS[8])
outer=np.array([(975,305),(988,296),(1010,291),(1030,298),(1043,318),(1048,348),(1044,378),(1035,400),(1026,405),(1000,408),(986,404),(976,392),(971,368),(970,342),(972,320)],np.int32)
poly10=np.zeros((H,W),np.uint8); cv2.fillPoly(poly10,[outer],255)
neckrect=np.zeros((H,W),np.uint8); cv2.fillPoly(neckrect,[np.array([(995,360),(1024,360),(1024,415),(995,415)],np.int32)],255)
m10o,_=oval_mask(t10,1.18)
hair10=np.minimum(poly10,255-m10o); hair10=np.minimum(hair10,255-neckrect)
mask10=np.maximum(hair10,oval_mask(t10,1.06)[0])
mask10=np.minimum(mask10,255-oval_mask(t11,1.04)[0]); mask10=np.minimum(mask10,255-oval_mask(t8,1.03)[0])
block=np.array([(978,380),(1022,380),(1032,438),(968,438)],np.int32)
bm=np.zeros((H,W),np.uint8); cv2.fillPoly(bm,[block],255)
Mt13=np.array([[1,0,-13],[0,1,0]],dtype=np.float32)
shifted_hair=cv2.warpAffine(mask10,Mt13,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
keep=np.minimum(bm,255-cv2.dilate((shifted_hair>128).astype(np.uint8)*255,np.ones((5,5),np.uint8)))
mf=cv2.GaussianBlur(keep.astype(np.float32)/255.0,(0,0),sigmaX=2.5,sigmaY=2.5); a=mf[...,None]
chest_before=np.abs(base.astype(int)-orig.astype(int)).max(axis=2)[bm>0].mean()
out=np.clip(orig.astype(np.float32)*a+out.astype(np.float32)*(1-a),0,255).astype(np.uint8)
chest_after=np.abs(out.astype(int)-orig.astype(int)).max(axis=2)[bm>0].mean()
print(f"2 chest restore done (block meanDiff vs orig {chest_before:.1f} -> {chest_after:.1f})")
zones|=cv2.dilate(bm,np.ones((11,11),np.uint8))>0
# 3) ring restore S1,S3,S4 (outside oval x1.12 -> orig, feather3, zone dilate51)
for s in [1,3,4]:
    tp=sf.landmarks(orig,SEATS[s]); m112,_=oval_mask(tp,1.12,0)
    rm=255-cv2.GaussianBlur(m112,(0,0),sigmaX=3,sigmaY=3)
    zone=cv2.dilate(m112,np.ones((51,51),np.uint8))
    aa=(rm.astype(np.float32)/255.0*(zone>0))[...,None]
    before=ringcount(out,tp)
    out=np.clip(orig.astype(np.float32)*aa+out.astype(np.float32)*(1-aa),0,255).astype(np.uint8)
    print(f"3 ring S{s}: {before} -> {ringcount(out,tp)}")
    zones|=zone>0
# 4) sharpen soft seats 4,5,6,7,8 (orig ovals) + 9 (shifted +20) amt0.35
for s,shift in [(4,(0,0)),(5,(0,0)),(6,(0,0)),(7,(0,0)),(8,(0,0)),(9,(20,0))]:
    tp=sf.landmarks(orig,SEATS[s]); mf_,_=oval_mask(tp,1.06,3,shift)
    mraw,_=oval_mask(tp,1.0,0,shift)
    before=lapvar(out,(mraw>0).astype(np.uint8)*255)
    blur=cv2.GaussianBlur(out,(0,0),sigmaX=1.2,sigmaY=1.2).astype(np.float32)
    sh=np.clip(out.astype(np.float32)+0.35*(out.astype(np.float32)-blur),0,255)
    aa=(mf_.astype(np.float32)/255.0)[...,None]
    out=np.clip(sh*aa+out.astype(np.float32)*(1-aa),0,255).astype(np.uint8)
    print(f"4 sharpen S{s}: lapVar {before:.0f} -> {lapvar(out,(mraw>0).astype(np.uint8)*255):.0f} (orig {lapvar(orig,(mraw>0).astype(np.uint8)*255):.0f})")
    zones|=cv2.dilate((mf_>10).astype(np.uint8)*255,np.ones((11,11),np.uint8))>0
# 5) S2 gold earrings from crop03 (oval-fit warp, gold pixels only)
crop03=cv2.imread('faces_input/03_woman_dark_skin_pattern.jpg'); sp3=sf.landmarks(crop03); tp2=sf.landmarks(orig,SEATS[2])
M2,_=cv2.estimateAffinePartial2D(sf.oval_points(sp3),sf.oval_points(tp2))
warped03=cv2.warpAffine(crop03.astype(np.float32),M2,(W,H),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE)
we=(M2[:,:2]@np.array(sp3[234]))+M2[:,2]
wimg=warped03.astype(int); b,g,r=wimg[:,:,0],wimg[:,:,1],wimg[:,:,2]
gold=(((r>115)&(g>70)&(b<115)&((r-b)>45))).astype(np.uint8)*255
zone=np.zeros((H,W),np.uint8); cv2.ellipse(zone,(int(we[0]),int(we[1])+4),(15,19),0,0,360,255,-1)
gold=np.minimum(gold,zone)
mf3=cv2.GaussianBlur(gold.astype(np.float32)/255.0,(0,0),sigmaX=1.0,sigmaY=1.0); a=mf3[...,None]
warm=warped03.copy(); warm[:,:,2]*=1.045; warm[:,:,0]*=0.945
out=np.clip(warm*a+out.astype(np.float32)*(1-a),0,255).astype(np.uint8)
print(f"5 earring S2 done (gold px {int((gold>0).sum())})")
zones|=cv2.dilate(zone,np.ones((7,7),np.uint8))>0
# 6) beard soften sigma0.65
im10=cv2.imread('faces_input/10_man_beard_green.jpg'); pts10=sf.landmarks(im10); t12=sf.landmarks(orig,SEATS[12])
INNER=[33,133,362,263,468,473,1,61,291,13,14,199]
sp=sf.oval_points(pts10); tp12o=sf.oval_points(t12)
si=np.array([pts10[i] for i in INNER],dtype=np.float32).reshape(-1,1,2); ti=np.array([t12[i] for i in INNER],dtype=np.float32).reshape(-1,1,2)
M12,_=cv2.estimateAffinePartial2D(np.concatenate([sp.reshape(-1,1,2)]+[si]*4),np.concatenate([tp12o.reshape(-1,1,2)]+[ti]*4))
bm2=cv2.imread('faces_output/masks/beardmask_crop10.png',cv2.IMREAD_GRAYSCALE)
wm=cv2.warpAffine(bm2,M12,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
er=cv2.erode((wm>128).astype(np.uint8)*255,np.ones((5,5),np.uint8))>0
def lapm(im,mask): return float(cv2.Laplacian(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),cv2.CV_64F)[mask].var())
blb=lapm(out,er)
blur=cv2.GaussianBlur(out,(0,0),sigmaX=0.65,sigmaY=0.65).astype(np.float32)
mf4=cv2.GaussianBlur((wm>0).astype(np.float32),(0,0),sigmaX=2,sigmaY=2)[...,None]
alpha=np.clip(mf4*0.65,0,1)
out=np.clip(blur*alpha+out.astype(np.float32)*(1-alpha),0,255).astype(np.uint8)
print(f"6 beard soften: lapVar {blb:.0f} -> {lapm(out,er):.0f}")
zones|=cv2.dilate((wm>0).astype(np.uint8)*255,np.ones((11,11),np.uint8))>0
cv2.imwrite('faces_output/castle_table_complete_v12.jpg',out,[cv2.IMWRITE_JPEG_QUALITY,96])
d=np.abs(out.astype(int)-base.astype(int)).max(axis=2)
print(f"v12 vs v11 outside fix zones: px>15={int((d[~zones]>15).sum())} max={int(d[~zones].max())}")
print(f"inside zones px>15={int((d[zones]>15).sum())}/{int(zones.sum())}")
# sheet
def reg(im,x,y,w,h,sz=300): return cv2.resize(im[y:y+h,x:x+w],(sz,sz),interpolation=cv2.INTER_CUBIC)
def pair(a,b,label,x,y,w,h):
    p=np.hstack([reg(a,x,y,w,h),reg(b,x,y,w,h)]); cv2.putText(p,label,(8,26),cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,255,0),2); return p
sheet=np.vstack([
 pair(base,out,"chest: v11 | v12",945,355,110,90),
 pair(base,out,"peak: v11 | v12",900,260,115,100),
 pair(base,out,"ear/beard-ish S2: v11 | v12",212,350,75,65)])
cv2.imwrite('faces_output/tests/castle_v11v12_fixes.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,92])
print("saved v12 + sheet")
