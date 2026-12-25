import cv2, numpy as np, math
import swap_faces as sf
orig=cv2.imread('faces_input/18_castle_banquet.jpg'); v7=cv2.imread('faces_output/cascade_table_complete_v7.jpg'.replace('cascade','castle')) if False else cv2.imread('faces_output/versions/castle_table_complete_v7.jpg')
H,W=orig.shape[:2]
SEATS={1:[98,359,89,89],2:[233,343,68,68],3:[323,319,60,60],4:[399,297,64,64],5:[484,288,44,44],6:[602,265,45,45],
7:[716,264,48,48],8:[830,285,60,60],9:[916,303,48,48],10:[973,308,59,59],11:[1036,343,69,69],12:[1163,355,94,94]}
BLUR={1:0.3,2:0.4,3:0.5,4:0.6,5:0.7,6:0.8,7:0.8,8:0.7,9:0.65,10:0.5,11:0.35,12:0.3}
def oval_mask(img,box,scale=1.06):
    tp=sf.landmarks(img,box); ov=sf.oval_points(tp).reshape(-1,2)
    m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[ov.reshape(-1,1,2).astype(np.int32)],255)
    if scale!=1.0:
        c=ov.mean(axis=0); m=cv2.warpAffine(m,cv2.getRotationMatrix2D((int(c[0]),int(c[1])),0,scale),(W,H))
    return m,tp,ov
def pp_M(spts,tpts):
    si1,si2=np.array(spts[468]),np.array(spts[473]); ti1,ti2=np.array(tpts[468]),np.array(tpts[473])
    smid=(si1+si2)/2; tmid=(ti1+ti2)/2
    scale=np.hypot(*(ti2-ti1))/max(1e-6,np.hypot(*(si2-si1)))
    R=scale*np.eye(2); return np.hstack([R,(tmid-R@smid).reshape(2,1)])
def hair_warped_mask(cropname,maskpng,box):
    src=cv2.imread('faces_input/'+cropname); spts=sf.landmarks(src); tpts=sf.landmarks(orig,box)
    M=pp_M(spts,tpts); sm=cv2.imread(maskpng,cv2.IMREAD_GRAYSCALE)
    return cv2.warpAffine(sm,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
def hand_mask_warped():
    src13=cv2.imread('faces_input/13_group_table_original.jpg')
    bpts=sf.landmarks(src13,[967,202,61,69]); tpts=sf.landmarks(orig,[1036,343,69,69])
    bsmid=(np.array(bpts[468])+np.array(bpts[473]))/2; bed=np.hypot(*(np.array(bpts[473])-np.array(bpts[468])))
    tsmid=(np.array(tpts[468])+np.array(tpts[473]))/2+np.array([-2,3]); ted=np.hypot(*(np.array(tpts[473])-np.array(tpts[468])))
    scaleH=ted/bed*1.12; Mh=np.hstack([scaleH*np.eye(2),(tsmid-scaleH*bsmid).reshape(2,1)])
    poly=np.array([[916,285],[908,262],[915,240],[930,232],[939,238],[939,228],[942,218],[950,220],[953,245],[950,268],[944,292],[930,305],[914,300]],np.int32)
    cuff=np.array([[914,298],[942,300],[944,316],[916,314]],np.int32)
    hm=np.zeros(src13.shape[:2],np.uint8); cv2.fillPoly(hm,[poly,cuff],255)
    return cv2.warpAffine(hm,Mh,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)

# grain field (same for whole image, blended in by masks)
rng=np.random.default_rng(7)
grain_mono=rng.normal(0,3.2,(H,W)).astype(np.float32)
grain_col=rng.normal(0,1.0,(H,W,3)).astype(np.float32)
out=v7.astype(np.float32)
for seat,box in SEATS.items():
    ref=v7 if seat==11 else orig
    m,tp,ov=oval_mask(ref,box,1.06)
    if seat==8: m=np.maximum(m,hair_warped_mask('11_woman_curly_grey.jpg','faces_output/masks/hairmask_crop8.png',box))
    if seat==9: m=np.maximum(m,hair_warped_mask('07_woman_redblonde_black.jpg','faces_output/masks/hairmask_crop9.png',box))
    if seat==11: m=np.maximum(m,hand_mask_warped())
    mf=cv2.GaussianBlur(m.astype(np.float32)/255.0,(0,0),sigmaX=4,sigmaY=4)
    a=mf[...,None]
    sig=BLUR[seat]
    blurred=cv2.GaussianBlur(v7,(0,0),sigmaX=sig,sigmaY=sig).astype(np.float32) if sig>0 else v7.astype(np.float32)
    warm=blurred.copy(); warm[:,:,2]*=1.045; warm[:,:,0]*=0.945
    graded=np.clip(warm+grain_mono[...,None]+grain_col,0,255)
    out=np.clip(graded*a+out*(1-a),0,255)
    print(f"S{seat} graded blur{sig} maskpx={int((m>0).sum())}")
out=np.clip(out,0,255).astype(np.uint8)

# ---- neck/jaw junction fix for seats with cheek-neck diff>25 (measured on graded) ----
def lum_patch(im,cx,cy,r=3):
    cx,cy=int(round(cx)),int(round(cy))
    return float(im[max(0,cy-r):cy+r+1,max(0,cx-r):cx+r+1].astype(float).mean())
def cheek_neck(im,box):
    tp=sf.landmarks(im,box)
    if tp is None: return None
    cheeks=np.mean([lum_patch(im,tp[117][0],tp[117][1]),lum_patch(im,tp[340][0],tp[340][1])])
    neck=lum_patch(im,tp[152][0],tp[152][1]+11)
    return cheeks,neck,tp
print("\nCheek-neck diffs on graded:")
fix=[]
for seat,box in SEATS.items():
    r=cheek_neck(out,box)
    if r: print(f"S{seat}: cheek={r[0]:.1f} neck={r[1]:.1f} diff={r[0]-r[1]:+.1f}"); 
    if r and r[0]-r[1]>25: fix.append(seat)
print("fix seats:",fix)
for seat in fix:
    box=SEATS[seat]; cheeks,neck,tp=cheek_neck(out,box)
    ov=sf.oval_points(tp).reshape(-1,2)
    x0,y0=ov.min(axis=0); x1,y1=ov.max(axis=0); Wf,Hf=x1-x0,y1-y0
    chin=np.array(tp[152])
    # 1) jaw underside shading inside oval: darken lower face ramp
    om=np.zeros((H,W),np.float32); cv2.fillPoly(om,[ov.reshape(-1,1,2).astype(np.float32).astype(np.int32)],255)
    om=cv2.GaussianBlur(om,(0,0),sigmaX=3,sigmaY=3)/255.0
    yy=np.arange(H)[:,None].astype(np.float32)
    ramp=np.clip((yy-(chin[1]-0.38*Hf))/(0.38*Hf),0,1)
    factor=(1-0.18*ramp)
    outf=out.astype(np.float32)
    outf*= (1-om[...,None]) + om[...,None]*factor[...,None]
    out=np.clip(outf,0,255).astype(np.uint8)
    # 2) neck lightening trapezoid below chin, feathered, fading downward
    top_y=chin[1]-0.04*Hf; bot_y=chin[1]+0.32*Hf
    poly=np.array([[chin[0]-0.30*Wf,top_y],[chin[0]+0.30*Wf,top_y],[chin[0]+0.26*Wf,bot_y],[chin[0]-0.26*Wf,bot_y]],np.int32)
    nm=np.zeros((H,W),np.uint8); cv2.fillPoly(nm,[poly],255)
    nm=cv2.GaussianBlur(nm,(0,0),sigmaX=3,sigmaY=3).astype(np.float32)/255.0
    # vertical fade: strongest at top
    vfade=np.clip(1-(yy-top_y)/max(1,(bot_y-top_y)),0,1)
    a=(nm*vfade)
    light=(cheeks/max(1.0,neck))**0.5
    light=float(np.clip(light,1.0,1.45))
    outf=out.astype(np.float32)*(1-a[...,None]) + (out.astype(np.float32)*light)*a[...,None]
    out=np.clip(outf,0,255).astype(np.uint8)
    r2=cheek_neck(out,box)
    print(f"S{seat} fixed: light={light:.2f} -> cheek={r2[0]:.1f} neck={r2[1]:.1f} diff={r2[0]-r2[1]:+.1f}")
cv2.imwrite('faces_output/versions/castle_table_complete_v8.jpg',out,[cv2.IMWRITE_JPEG_QUALITY,96])
print("saved v8")
# diff outside all seat zones pad60 vs v7
d=np.abs(out.astype(int)-v7.astype(int)).max(axis=2)
mm=np.ones(d.shape,bool)
for (x,y,w,h) in SEATS.values():
    p=60; mm[max(0,y-p):y+h+p,max(0,x-p):x+w+p]=False
print("v8 vs v7 px>15 outside all seats(pad60):",int((d[mm]>15).sum()),"max",int(d[mm].max()))
# strips
def zoom(im,box,pad,sz=420):
    x,y,w,h=box; z=im[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
    return cv2.resize(z,(sz,sz),interpolation=cv2.INTER_CUBIC)
panels=[]
for s in (8,11,6,1):
    box=SEATS[s]; pad=int(max(box[2],box[3])*1.15)
    pair=np.hstack([zoom(v7,box,pad),zoom(out,box,pad)])
    cv2.putText(pair,f"S{s} v7 -> v8 priority1+2",(10,34),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,0),2); panels.append(pair)
sheet=np.vstack(panels); cv2.imwrite('faces_output/tests/castle_v7v8_strips.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,92])
print("strips",sheet.shape)
