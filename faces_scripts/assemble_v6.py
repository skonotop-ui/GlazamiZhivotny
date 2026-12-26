import cv2, numpy as np, math
import swap_faces as sf
orig=cv2.imread('faces_input/18_castle_banquet.jpg'); v5=cv2.imread('faces_output/versions/castle_table_complete_v5.jpg')
src13=cv2.imread('faces_input/13_group_table_original.jpg')
H,W=orig.shape[:2]
BOXES={7:[716,264,48,48],8:[830,285,60,60],9:[916,303,48,48],10:[973,308,59,59],11:[1036,343,69,69],12:[1163,355,94,94]}
def scale_mask(mask,pts2,scale):
    if scale==1.0: return mask
    cx,cy=pts2.mean(axis=0); return cv2.warpAffine(mask,cv2.getRotationMatrix2D((int(cx),int(cy)),0,scale),(W,H))
def pp_M(spts,tpts,rf=0.0,scale_mul=1.0,shift=(0,0)):
    sp=sf.oval_points(spts); tp=sf.oval_points(tpts)
    Mf,_=cv2.estimateAffinePartial2D(sp,tp)
    theta=math.atan2(Mf[1,0],Mf[0,0])*rf
    si1,si2=np.array(spts[468]),np.array(spts[473]); ti1,ti2=np.array(tpts[468]),np.array(tpts[473])
    smid=(si1+si2)/2; tmid=(ti1+ti2)/2+np.array(shift,dtype=float)
    scale=np.hypot(*(ti2-ti1))/max(1e-6,np.hypot(*(si2-si1)))*scale_mul
    R=scale*np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
    return np.hstack([R,(tmid-R@smid).reshape(2,1)])
def gentle_lum(warped,base,mask):
    m=mask>128
    if m.sum()<100: return warped
    sl=warped.astype(float).mean(axis=2); bl=base.astype(float).mean(axis=2)
    f=(bl[m].mean()/max(1e-6,sl[m].mean()))**0.3
    return np.clip(warped.astype(float)*f,0,255).astype(np.uint8)
def build_face(base,src,M,spts,tpts,gentle=False,wscale=1.02,tscale=1.04,blur=5):
    sp=sf.oval_points(spts); tp=sf.oval_points(tpts)
    wp=(M[:,:2]@sp.reshape(-1,2).astype(np.float64).T).T+M[:,2]; tgp=tp.reshape(-1,2).astype(np.float64)
    warped=cv2.warpAffine(src.astype(np.float32),M,(W,H),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE).astype(np.uint8)
    mw=np.zeros((H,W),np.uint8); cv2.fillPoly(mw,[wp.reshape(-1,1,2).astype(np.int32)],255); mw=scale_mask(mw,wp,wscale)
    mt=np.zeros((H,W),np.uint8); cv2.fillPoly(mt,[tgp.reshape(-1,1,2).astype(np.int32)],255); mt=scale_mask(mt,tgp,tscale)
    mask=np.minimum(mw,mt); mask=cv2.GaussianBlur(mask,(0,0),sigmaX=blur,sigmaY=blur)
    w2=gentle_lum(warped,base,mask) if gentle else sf.color_match(warped,base,mask)
    cx,cy=wp.mean(axis=0).astype(int)
    return cv2.seamlessClone(w2,base,mask,(cx,cy),cv2.NORMAL_CLONE)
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
def restore(base,box,pad=16,x0min=0):
    x,y,w,h=box; out=base.copy()
    x0=max(x0min,x-pad); y0=max(0,y-pad); x1=min(W,x+w+pad); y1=min(H,y+h+pad)
    out[y0:y1,x0:x1]=orig[y0:y1,x0:x1]; return out

out=v5.copy()
# Seat8 PP0 + hair
box=BOXES[8]; src=cv2.imread('faces_input/11_woman_curly_grey.jpg')
spts=sf.landmarks(src); tpts=sf.landmarks(orig,box); M=pp_M(spts,tpts,0.0)
out=restore(out,box,16); out=build_face(out,src,M,spts,tpts,gentle=True)
out=apply_hair(out,src,M,'faces_output/masks/hairmask_crop8.png',box,[BOXES[7],BOXES[9]],1.6,True)
print("S8 done")
# Seat9 PP0 + hair
box=BOXES[9]; src=cv2.imread('faces_input/07_woman_redblonde_black.jpg')
spts=sf.landmarks(src); tpts=sf.landmarks(orig,box); M=pp_M(spts,tpts,0.0)
out=restore(out,box,16); out=build_face(out,src,M,spts,tpts,gentle=False)
out=apply_hair(out,src,M,'faces_output/masks/hairmask_crop9.png',box,[BOXES[8],BOXES[10]],2.0,False)
print("S9 done")
# Seat10 PP0
box=BOXES[10]; src=cv2.imread('faces_input/08_blonde_long_blackcardigan.jpg')
spts=sf.landmarks(src); tpts=sf.landmarks(orig,box); M=pp_M(spts,tpts,0.0)
out=restore(out,box,16); out=build_face(out,src,M,spts,tpts,gentle=False)
print("S10 done")
# Seat11 PP0 enlarged lean-in
box=BOXES[11]; src=cv2.imread('faces_input/09_man_grey_blue_adidas.jpg')
spts=sf.landmarks(src); tpts=sf.landmarks(orig,box); M11=pp_M(spts,tpts,0.0,scale_mul=1.12,shift=(-2,3))
out=restore(out,box,30,x0min=1033)
out=build_face(out,src,M11,spts,tpts,gentle=False,wscale=1.03,tscale=1.18,blur=6)
print("S11 face done")
# Hand transplant (thumbs-up fist from original group photo)
bpts=sf.landmarks(src13,[967,202,61,69])
print("banquet P10 landmarks:",bpts is not None)
bsmid=(np.array(bpts[468])+np.array(bpts[473]))/2; bed=np.hypot(*(np.array(bpts[473])-np.array(bpts[468])))
tsmid=(np.array(tpts[468])+np.array(tpts[473]))/2+np.array([-2,3]); ted=np.hypot(*(np.array(tpts[473])-np.array(tpts[468])))
scaleH=ted/bed*1.12
Mh=np.hstack([scaleH*np.eye(2),(tsmid-scaleH*bsmid).reshape(2,1)])
poly=np.array([[916,285],[908,262],[915,240],[930,232],[939,238],[939,228],[942,218],[950,220],[953,245],[950,268],[944,292],[930,305],[914,300]],np.int32)
cuff=np.array([[914,298],[942,300],[944,316],[916,314]],np.int32)
hm=np.zeros(src13.shape[:2],np.uint8); cv2.fillPoly(hm,[poly,cuff],255)
warpedH=cv2.warpAffine(src13.astype(np.float32),Mh,(W,H),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE).astype(np.uint8)
wmaskH=cv2.warpAffine(hm,Mh,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
# gentle luminance toward target area
sel=wmaskH>128
f=(out.astype(float).mean(axis=2)[sel].mean()/max(1e-6,warpedH.astype(float).mean(axis=2)[sel].mean()))**0.3
f=0.88; warpedH=np.clip(warpedH.astype(float)*f,0,255).astype(np.uint8)
print("hand lum factor",round(f,3),"scale",round(float(scaleH),2))
mf=cv2.GaussianBlur(wmaskH.astype(np.float32)/255.0,(0,0),sigmaX=1.6,sigmaY=1.6); a=mf[...,None]
out=np.clip(warpedH.astype(np.float32)*a+out.astype(np.float32)*(1-a),0,255).astype(np.uint8)
print("hand done")
cv2.imwrite('faces_output/versions/castle_table_complete_v6.jpg',out,[cv2.IMWRITE_JPEG_QUALITY,96])
d=np.abs(out.astype(int)-v5.astype(int)).max(axis=2)
m=np.ones(d.shape,bool)
for (x,y,w,h) in [BOXES[8],BOXES[9],BOXES[10],BOXES[11]]:
    p=60; m[max(0,y-p):y+h+p,max(0,x-p):x+w+p]=False
print("v6 vs v5 px>15 outside S8-S11(pad60):",int((d[m]>15).sum()))
def zoom(im,box,pad,sz=420):
    x,y,w,h=box; z=im[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
    return cv2.resize(z,(sz,sz),interpolation=cv2.INTER_CUBIC)
panels=[]
for s in (8,11):
    box=BOXES[s]; pad=int(max(box[2],box[3])*1.15)
    pair=np.hstack([zoom(v5,box,pad),zoom(out,box,pad)])
    cv2.putText(pair,f"S{s} v5 -> v6 pose",(10,34),cv2.FONT_HERSHEY_SIMPLEX,0.95,(0,255,0),2); panels.append(pair)
sheet=np.vstack(panels); cv2.imwrite('faces_output/tests/castle_v5v6_pose_strips.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,92])
print("saved v6 + strips")
