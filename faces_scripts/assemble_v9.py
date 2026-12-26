import cv2, numpy as np
import swap_faces as sf
from swap_faces import FACE_OVAL
orig=cv2.imread('faces_input/18_castle_banquet.jpg'); v8=cv2.imread('faces_output/versions/castle_table_complete_v8.jpg')
src13=cv2.imread('faces_input/13_group_table_original.jpg')
H,W=orig.shape[:2]
def scale_mask(mask,pts2,scale):
    cx,cy=pts2.mean(axis=0); return cv2.warpAffine(mask,cv2.getRotationMatrix2D((int(cx),int(cy)),0,scale),(W,H))
def pp_M(spts,tpts):
    si1,si2=np.array(spts[468]),np.array(spts[473]); ti1,ti2=np.array(tpts[468]),np.array(tpts[473])
    smid=(si1+si2)/2; tmid=(ti1+ti2)/2
    scale=np.hypot(*(ti2-ti1))/max(1e-6,np.hypot(*(si2-si1)))
    R=scale*np.eye(2); return np.hstack([R,(tmid-R@smid).reshape(2,1)])
def build_face_pp(base,src,M,spts,tpts):
    sp=sf.oval_points(spts); tp=sf.oval_points(tpts)
    wp=(M[:,:2]@sp.reshape(-1,2).astype(np.float64).T).T+M[:,2]; tgp=tp.reshape(-1,2).astype(np.float64)
    warped=cv2.warpAffine(src.astype(np.float32),M,(W,H),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE).astype(np.uint8)
    mw=np.zeros((H,W),np.uint8); cv2.fillPoly(mw,[wp.reshape(-1,1,2).astype(np.int32)],255); mw=scale_mask(mw,wp,1.02)
    mt=np.zeros((H,W),np.uint8); cv2.fillPoly(mt,[tgp.reshape(-1,1,2).astype(np.int32)],255); mt=scale_mask(mt,tgp,1.04)
    mask=cv2.GaussianBlur(np.minimum(mw,mt),(0,0),sigmaX=5,sigmaY=5)
    w2=sf.color_match(warped,base,mask)
    cx,cy=wp.mean(axis=0).astype(int)
    return cv2.seamlessClone(w2,base,mask,(cx,cy),cv2.NORMAL_CLONE),mask
def restore(base,box,pad=16):
    x,y,w,h=box; out=base.copy()
    out[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]=orig[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
    return out
rng=np.random.default_rng(7); grain_mono=rng.normal(0,3.2,(H,W)).astype(np.float32); grain_col=rng.normal(0,1.0,(H,W,3)).astype(np.float32)
def grade_seat(base,img,box,blur_sig):
    tp=sf.landmarks(orig,box); ov=sf.oval_points(tp).reshape(-1,2)
    m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[ov.reshape(-1,1,2).astype(np.int32)],255)
    m=scale_mask(m,ov,1.06)
    mf=cv2.GaussianBlur(m.astype(np.float32)/255.0,(0,0),sigmaX=4,sigmaY=4); a=mf[...,None]
    blurred=cv2.GaussianBlur(img,(0,0),sigmaX=blur_sig,sigmaY=blur_sig).astype(np.float32)
    warm=blurred.copy(); warm[:,:,2]*=1.045; warm[:,:,0]*=0.945
    graded=np.clip(warm+grain_mono[...,None]+grain_col,0,255)
    return np.clip(graded*a+base.astype(np.float32)*(1-a),0,255).astype(np.uint8)

out=v8.copy()
# --- Seats 5,6 PP0 rebuild + grading to match v8 ---
for seat,box,cn,bsig in [(5,[484,288,44,44],'06_man_glasses_head.jpg',0.7),(6,[602,265,45,45],'12_man_bald_grey_hoodie.jpg',0.8)]:
    src=cv2.imread('faces_input/'+cn); spts=sf.landmarks(src); tpts=sf.landmarks(orig,box)
    M=pp_M(spts,tpts)
    out=restore(out,box,16)
    out,_m=build_face_pp(out,src,M,spts,tpts)
    out=grade_seat(out,out,box,bsig)
    print(f"S{seat} PP0+grade done")
# --- Beard 12 transfer ---
im10=cv2.imread('faces_input/10_man_beard_green.jpg'); pts10=sf.landmarks(im10)
ov10=sf.oval_points(pts10).reshape(-1,2)
x0,y0=ov10.min(axis=0); x1,y1=ov10.max(axis=0); Wf,Hf=x1-x0,y1-y0
hsv=cv2.cvtColor(im10,cv2.COLOR_BGR2HSV); h,s,v=cv2.split(hsv)
i234=FACE_OVAL.index(234); i454=FACE_OVAL.index(454); p152=FACE_OVAL.index(152)
def arc(a,b):
    o=[]; i=a
    while True:
        o.append(i)
        if i==b: break
        i=(i+1)%len(FACE_OVAL)
    return o
a1=arc(i234,i454)
if p152 not in a1: a1=arc(i454,i234)
mouth=np.array(pts10[13]); arc_pts=[]
for i in a1:
    p=ov10[i].astype(float); d=p-mouth; n=np.hypot(*d); arc_pts.append(p+d/max(1,n)*Hf*0.11)
mcR=np.array(pts10[61]); mcL=np.array(pts10[291])
p_out_R=mcR+np.array([-Wf*0.10,Hf*0.10]); p_out_L=mcL+np.array([Wf*0.10,Hf*0.10]); p_mid=mouth+np.array([0,Hf*0.13])
inner=[arc_pts[0],p_out_R,p_mid,p_out_L,arc_pts[-1]]
zone_poly=np.array([p for p in arc_pts]+[p for p in reversed(inner[1:-1])],np.int32)
zone=np.zeros(im10.shape[:2],np.uint8); cv2.fillPoly(zone,[zone_poly],255)
mz=np.zeros(im10.shape[:2],np.uint8); cv2.ellipse(mz,(int(mouth[0]),int(mouth[1]-Hf*0.045)),(int(Wf*0.20),int(Hf*0.085)),0,0,360,255,-1)
zone=np.maximum(zone,mz)
beardcol=(((s<75)&(v>60))|((v<165)&(s<105))).astype(np.uint8)*255
closed=cv2.morphologyEx(beardcol,cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))
dil=cv2.dilate(closed,np.ones((15,15),np.uint8))
beard=np.minimum(zone,dil)
cv2.ellipse(beard,(int(mouth[0]),int(mouth[1])),(int(Wf*0.13),int(Hf*0.035)),0,0,360,0,-1)
cv2.imwrite('faces_output/masks/beardmask_crop10.png',beard)
box12=[1163,355,94,94]; t12=sf.landmarks(orig,box12)
INNER=[33,133,362,263,468,473,1,61,291,13,14,199]
sp=sf.oval_points(pts10); tp=sf.oval_points(t12)
si=np.array([pts10[i] for i in INNER],dtype=np.float32).reshape(-1,1,2); ti=np.array([t12[i] for i in INNER],dtype=np.float32).reshape(-1,1,2)
M12,_=cv2.estimateAffinePartial2D(np.concatenate([sp.reshape(-1,1,2)]+[si]*4),np.concatenate([tp.reshape(-1,1,2)]+[ti]*4))
warpedB=cv2.warpAffine(im10.astype(np.float32),M12,(W,H),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE).astype(np.uint8)
wmaskB=cv2.warpAffine(beard,M12,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
# clip to target oval scaled 1.18
ovt=tp.reshape(-1,2); clipm=np.zeros((H,W),np.uint8); cv2.fillPoly(clipm,[ovt.reshape(-1,1,2).astype(np.int32)],255)
clipm=scale_mask(clipm,ovt,1.18)
wmaskB=np.minimum(wmaskB,clipm)
mm=np.zeros((H,W),np.uint8); cv2.fillPoly(mm,[ovt.reshape(-1,1,2).astype(np.int32)],255)
ann=cv2.dilate(mm,np.ones((31,31),np.uint8))>0; ann&=~(mm>0); sel=wmaskB>128
wo=warpedB.copy().astype(float)
for c in range(3):
    sm=warpedB[:,:,c][sel].mean(); ss=warpedB[:,:,c][sel].std()+1e-6
    tm=out[:,:,c][ann].mean() if ann.sum()>50 else sm; ts=out[:,:,c][ann].std() if ann.sum()>50 else ss
    amt=0.4
    wo[:,:,c]=(warpedB[:,:,c].astype(float)-sm)/ss*(ss*((ts/ss)**amt))+(sm+(tm-sm)*amt)
warpedB=np.clip(wo,0,255).astype(np.uint8)
mf=cv2.GaussianBlur(wmaskB.astype(np.float32)/255.0,(0,0),sigmaX=2,sigmaY=2); a=mf[...,None]
out=np.clip(warpedB.astype(np.float32)*a+out.astype(np.float32)*(1-a),0,255).astype(np.uint8)
print("beard12 done")
# --- Forearm 11 ---
bpts=sf.landmarks(src13,[967,202,61,69]); t11=sf.landmarks(orig,[1036,343,69,69])
bsmid=(np.array(bpts[468])+np.array(bpts[473]))/2; bed=np.hypot(*(np.array(bpts[473])-np.array(bpts[468])))
tsmid=(np.array(t11[468])+np.array(t11[473]))/2+np.array([-2,3]); ted=np.hypot(*(np.array(t11[473])-np.array(t11[468])))
scaleH=ted/bed*1.12; Mh=np.hstack([scaleH*np.eye(2),(tsmid-scaleH*bsmid).reshape(2,1)])
fore_poly=np.array([[939,309],[948,345],[952,372],[930,388],[905,360],[895,335],[918,330],[912,318],[914,300]],np.int32)
fm=np.zeros(src13.shape[:2],np.uint8); cv2.fillPoly(fm,[fore_poly],255)
warpedF=cv2.warpAffine(src13.astype(np.float32),Mh,(W,H),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
wmaskF=cv2.warpAffine(fm,Mh,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
warm=warpedF.copy(); warm[:,:,2]*=1.045; warm[:,:,0]*=0.945
warpedF=np.clip(warm*0.92+grain_mono[...,None]+grain_col,0,255)
mf=cv2.GaussianBlur(wmaskF.astype(np.float32)/255.0,(0,0),sigmaX=3,sigmaY=3); a=mf[...,None]
out=np.clip(warpedF*a+out.astype(np.float32)*(1-a),0,255).astype(np.uint8)
print("forearm done")
# --- Fringe9 soften + rim darken ---
src9=cv2.imread('faces_input/07_woman_redblonde_black.jpg'); s9=sf.landmarks(src9); t9=sf.landmarks(orig,[916,303,48,48])
M9=pp_M(s9,t9)
hm=cv2.imread('faces_output/masks/hairmask_crop9.png',cv2.IMREAD_GRAYSCALE)
whm=cv2.warpAffine(hm,M9,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
brow_idx=[70,63,105,66,107,336,296,334,293,300,383]
bw=(M9[:,:2]@np.array([s9[i] for i in brow_idx]).T).T+M9[:,2]
A=np.vstack([bw[:,0],np.ones(len(bw))]).T; mm_,cc_=np.linalg.lstsq(A,bw[:,1],rcond=None)[0]
yy,xx=np.mgrid[0:H,0:W]; line_y=mm_*xx+cc_
ov9=sf.oval_points(t9).reshape(-1,2); Hf9=ov9[:,1].max()-ov9[:,1].min()
rim=(cv2.dilate(whm,np.ones((9,9),np.uint8))>0)&(whm<=0)&(yy<line_y+0.55*Hf9)
rimf=cv2.GaussianBlur(rim.astype(np.float32),(0,0),sigmaX=2,sigmaY=2)
f=np.clip(rimf*1.4,0,1)
adj=out.astype(np.float32).copy(); adj[:,:,2]*=1.06; adj[:,:,0]*=0.80; adj[:,:,1]*=0.85
out=np.clip(adj*f[...,None]+out.astype(np.float32)*(1-f[...,None]),0,255).astype(np.uint8)
band=(whm>0)&(np.abs(yy-line_y)<7)&(yy<line_y)
bandf=cv2.GaussianBlur(band.astype(np.float32),(0,0),sigmaX=2.5,sigmaY=2.5)
blurred=cv2.GaussianBlur(out,(0,0),sigmaX=2.5,sigmaY=2.5).astype(np.float32)
out=np.clip(blurred*bandf[...,None]+out.astype(np.float32)*(1-bandf[...,None]),0,255).astype(np.uint8)
print("fringe done")
cv2.imwrite('faces_output/versions/castle_table_complete_v9.jpg',out,[cv2.IMWRITE_JPEG_QUALITY,96])
d=np.abs(out.astype(int)-v8.astype(int)).max(axis=2)
mm=np.ones(d.shape,bool)
for (x,y,w,h) in [[484,288,44,44],[602,265,45,45],[916,303,48,48],[1036,343,69,69],[1163,355,94,94]]:
    p=60; mm[max(0,y-p):y+h+p,max(0,x-p):x+w+p]=False
print("v9 vs v8 px>15 outside zones(5,6,9,11,12 pad60):",int((d[mm]>15).sum()),"max",int(d[mm].max()))
def zoom(im,box,pad,sz=420):
    x,y,w,h=box; z=im[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
    return cv2.resize(z,(sz,sz),interpolation=cv2.INTER_CUBIC)
panels=[]
for s,box in [(5,[484,288,44,44]),(12,[1163,355,94,94])]:
    pad=int(max(box[2],box[3])*1.05)
    pair=np.hstack([zoom(v8,box,pad),zoom(out,box,pad)])
    cv2.putText(pair,f"S{s} v8 -> v9",(10,34),cv2.FONT_HERSHEY_SIMPLEX,0.95,(0,255,0),2); panels.append(pair)
sheet=np.vstack(panels); cv2.imwrite('faces_output/tests/castle_v8v9_strips.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,92])
print("saved v9 + strips")
