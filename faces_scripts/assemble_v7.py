import cv2, numpy as np, math
import swap_faces as sf
orig=cv2.imread('faces_input/18_castle_banquet.jpg'); v6=cv2.imread('faces_output/versions/castle_table_complete_v6.jpg'); v5=cv2.imread('faces_output/versions/castle_table_complete_v5.jpg')
H,W=orig.shape[:2]
BOXES={7:[716,264,48,48],8:[830,285,60,60],9:[916,303,48,48],10:[973,308,59,59],11:[1036,343,69,69]}
def scale_mask(mask,pts2,scale):
    if scale==1.0: return mask
    cx,cy=pts2.mean(axis=0); return cv2.warpAffine(mask,cv2.getRotationMatrix2D((int(cx),int(cy)),0,scale),(W,H))
def pp_M(spts,tpts,scale_mode='eye'):
    sp=sf.oval_points(spts); tp=sf.oval_points(tpts)
    Mf,_=cv2.estimateAffinePartial2D(sp,tp)
    si1,si2=np.array(spts[468]),np.array(spts[473]); ti1,ti2=np.array(tpts[468]),np.array(tpts[473])
    smid=(si1+si2)/2; tmid=(ti1+ti2)/2
    if scale_mode=='eye':
        scale=np.hypot(*(ti2-ti1))/max(1e-6,np.hypot(*(si2-si1)))
    else:
        scale=float(np.hypot(Mf[0,0],Mf[1,0]))  # oval-fit scale
    R=scale*np.eye(2)
    return np.hstack([R,(tmid-R@smid).reshape(2,1)])
def masks_for(M,spts,tpts,wscale=1.02,tscale=1.04):
    sp=sf.oval_points(spts); tp=sf.oval_points(tpts)
    wp=(M[:,:2]@sp.reshape(-1,2).astype(np.float64).T).T+M[:,2]; tgp=tp.reshape(-1,2).astype(np.float64)
    mw=np.zeros((H,W),np.uint8); cv2.fillPoly(mw,[wp.reshape(-1,1,2).astype(np.int32)],255); mw=scale_mask(mw,wp,wscale)
    mt=np.zeros((H,W),np.uint8); cv2.fillPoly(mt,[tgp.reshape(-1,1,2).astype(np.int32)],255); mt=scale_mask(mt,tgp,tscale)
    return np.minimum(mw,mt), wp
def fill_holes(mask):
    cnts,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    out=np.zeros_like(mask); cv2.drawContours(out,cnts,-1,255,-1); return out
def adapt(warped,mask01,base,box,amount=0.3):
    tpts=sf.landmarks(orig,box); ov=sf.oval_points(tpts).reshape(-1,2)
    m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[ov.reshape(-1,1,2).astype(np.int32)],255)
    ann=cv2.dilate(m,np.ones((51,51),np.uint8))>0; ann&=~(m>0); ann&=(mask01>0.05)
    out=warped.copy().astype(float); sel=mask01>0.5
    for c in range(3):
        sm=warped[:,:,c][sel].mean(); ss=warped[:,:,c][sel].std()+1e-6
        tm=base[:,:,c][ann].mean() if ann.sum()>50 else sm; ts=base[:,:,c][ann].std() if ann.sum()>50 else ss
        out[:,:,c]=(warped[:,:,c].astype(float)-sm)/ss*(ss*((ts/ss)**amount))+(sm+(tm-sm)*amount)
    return np.clip(out,0,255).astype(np.uint8)
def apply_hair(base,src,M,maskpng,box,neigh,blur,fill):
    smask=cv2.imread(maskpng,cv2.IMREAD_GRAYSCALE)
    if fill: smask=fill_holes(smask)
    warped=cv2.warpAffine(src.astype(np.float32),M,(W,H),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE).astype(np.uint8)
    warped=cv2.GaussianBlur(warped,(0,0),sigmaX=0.8,sigmaY=0.8)
    wmask=cv2.warpAffine(smask,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    for (bx,by,bw,bh) in neigh: wmask[max(0,by-1):by+bh+1,max(0,bx-1):bx+bw+1]=0
    warped=adapt(warped,wmask,base,box,0.3)
    mf=cv2.GaussianBlur(wmask.astype(np.float32)/255.0,(0,0),sigmaX=blur,sigmaY=blur); a=mf[...,None]
    return np.clip(warped.astype(np.float32)*a+base.astype(np.float32)*(1-a),0,255).astype(np.uint8)
def restore(base,box,pad=16,x1max=None):
    x,y,w,h=box; out=base.copy()
    x0=max(0,x-pad); y0=max(0,y-pad); x1=min(W,x+w+pad); y1=min(H,y+h+pad)
    if x1max: x1=min(x1,x1max)
    out[y0:y1,x0:x1]=orig[y0:y1,x0:x1]; return out

out=v6.copy()
# ---- Seat8 alpha-composite tone fix ----
box=BOXES[8]; src=cv2.imread('faces_input/11_woman_curly_grey.jpg')
spts=sf.landmarks(src); tpts=sf.landmarks(orig,box); M=pp_M(spts,tpts,'eye')
out=restore(out,box,16)
warped=cv2.warpAffine(src.astype(np.float32),M,(W,H),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE).astype(np.uint8)
mask,wp=masks_for(M,spts,tpts,1.02,1.04)
sel=mask>128
sl=warped.astype(float).mean(axis=2); bl=out.astype(float).mean(axis=2)
f=(bl[sel].mean()/max(1e-6,sl[sel].mean()))**0.3
warped_g=np.clip(warped.astype(float)*f,0,255).astype(np.uint8)
print(f"S8 gentle lum factor={f:.3f}")
mf=cv2.GaussianBlur(mask.astype(np.float32)/255.0,(0,0),sigmaX=5,sigmaY=5); a=mf[...,None]
out=np.clip(warped_g.astype(np.float32)*a+out.astype(np.float32)*(1-a),0,255).astype(np.uint8)
out=apply_hair(out,src,M,'faces_output/masks/hairmask_crop8.png',box,[BOXES[7],BOXES[9]],1.6,True)
print("S8 alpha done")
# ---- Seat10 size back to v5 (oval scale, PP rotation 0) ----
box=BOXES[10]; src10=cv2.imread('faces_input/08_blonde_long_blackcardigan.jpg')
s10=sf.landmarks(src10); t10=sf.landmarks(orig,box); M10=pp_M(s10,t10,'oval')
out=restore(out,box,16,x1max=1035)
warped10=cv2.warpAffine(src10.astype(np.float32),M10,(W,H),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE).astype(np.uint8)
mask10,wp10=masks_for(M10,s10,t10,1.02,1.04)
mask10=cv2.GaussianBlur(mask10,(0,0),sigmaX=5,sigmaY=5)
w2=sf.color_match(warped10,out,mask10)
cx,cy=wp10.mean(axis=0).astype(int)
out=cv2.seamlessClone(w2,out,mask10,(cx,cy),cv2.NORMAL_CLONE)
print("S10 oval-scale done")
cv2.imwrite('faces_output/versions/castle_table_complete_v7.jpg',out,[cv2.IMWRITE_JPEG_QUALITY,96])
print("saved v7")
